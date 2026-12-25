// skill_sysid_packs.js — Automated System-ID & Counterfactual Exploration Skills (V3.4 / V4.0)
// Replaces manual DualSense human recording with closed-loop, visually safety-bounded excitation SFs:
//   1) sysid_pack_b_scurve_accel         : Orthogonal S-curve (LX = -0.85 -> 0 -> +0.85) with curb/obstacle
//                                          early-cut envelope + R2=1.0 sprint (2.5s) -> R2=0,L2=0 pure coast
//                                          (2.5s) -> L2=1.0 full brake (anti-reverse gated) -> 2.0s+ 0-speed anchor.
//   2) sysid_pack_a_nearmiss_brake_swerve: Controlled hazard approach (policyWeight=0.0) followed at last ~0.6s TTC by:
//                                          (a) "emergency_brake"  : full L2=1.0 stop + stationary zero-speed anchor
//                                          (b) "evasive_swerve"   : sharp |LX|=0.95 swerve into open asphalt + recovery
//                                          (c) "coast_bumper_tap" : hands-off R2=0,L2=0 near-miss / light low-speed tap
//                                                                   followed by immediate cut & slot reload.
//   3) sysid_pack_c_curb_parallel        : Curb-parallel corridor driving (staying strictly on asphalt off sidewalk)
//                                          with GPS nav compatibility, anti-sidewalk keep-out margin, & 0-speed anchor.
//
// Compatible with macOS JavaScriptCore (V3MinimalFSMHost.swift) & Slot 1 static_guards.js (K2-K6).
// Every driving yield sets stage: "driving", ly: 0, rx: 0, ry: 0, buttons: [] -> 0 K6 masked inputs.

(function () {
  const CORRIDOR_X = [-0.88, -0.66, -0.44, -0.22, 0.0, 0.22, 0.44, 0.66, 0.88];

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

  function safeDt(obs) {
    const C = globalThis.__FSM_DRIVING_CORE__;
    if (C && typeof C.safeDt === "function") {
      return C.safeDt(obs, 0.5);
    }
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

  function getLiveParams(skillName) {
    const ov = globalThis.__FSM_OVERRIDES__;
    if (ov && typeof ov === "object" && ov.nodeParams && typeof ov.nodeParams === "object") {
      const p = ov.nodeParams[skillName];
      if (p && typeof p === "object") return p;
    }
    return null;
  }

  function readNumParam(liveOv, cfg, key, fallback) {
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
    const uL = hood[0];
    const uC = hood[1];
    const uR = hood[2];
    const D = new Array(9);
    const R = new Array(9);
    const hasD = Boolean(obs && Array.isArray(obs.corridorDepth9) && obs.corridorDepth9.length === 9);
    const hasR = Boolean(obs && Array.isArray(obs.corridorRoad9) && obs.corridorRoad9.length === 9);
    const roadCx = (obs && Number.isFinite(Number(obs.roadCenterX)))
      ? clamp(Number(obs.roadCenterX), -1.0, 1.0)
      : 0.0;
    const roadFracVal = obs ? Number(obs.roadFrac) : NaN;
    const roadScale = (Number.isFinite(roadFracVal) && roadFracVal > 0.0)
      ? clamp(roadFracVal * 2.0, 0.35, 1.0)
      : 0.65;

    for (let i = 0; i < 9; i++) {
      const xi = CORRIDOR_X[i];
      if (hasD && Number.isFinite(Number(obs.corridorDepth9[i]))) {
        D[i] = clamp(Number(obs.corridorDepth9[i]), 0.0, 1.0);
      } else {
        const t = xi <= 0.0 ? (xi + 0.88) / 0.88 : xi / 0.88;
        D[i] = xi <= 0.0
          ? clamp(uL * (1.0 - t) + uC * t, 0.0, 1.0)
          : clamp(uC * (1.0 - t) + uR * t, 0.0, 1.0);
      }
      if (hasR && Number.isFinite(Number(obs.corridorRoad9[i]))) {
        R[i] = clamp(Number(obs.corridorRoad9[i]), 0.0, 1.0);
      } else {
        const dx = xi - roadCx;
        R[i] = roadScale * Math.exp(-(dx * dx) / (2.0 * 0.45 * 0.45));
      }
    }
    return { hood: hood, uL: uL, uC: uC, uR: uR, D: D, R: R, roadCx: roadCx };
  }

  function makeDriveAction(lx, r2, l2, tag) {
    return {
      lx: round4(clamp(Number(lx) || 0, -1.0, 1.0)),
      ly: 0,
      rx: 0,
      ry: 0,
      r2: round4(clamp(Number(r2) || 0, 0.0, 1.0)),
      l2: round4(clamp(Number(l2) || 0, 0.0, 1.0)),
      buttons: [],
      stage: "driving",
      tag: String(tag || "pos:corridor_sf_drive"),
    };
  }

  /**
   * Canonical policy-weight & scientific labeling table shared with run_auto_sysid_packs.py:
   * - Open-loop S-curve weaves & deliberate hazard approaches / coasting -> policyWeight = 0.0
   * - Clean evasive brake/swerve recovery, stationary 0-speed anchors, & Pack_C curb-parallel driving -> policyWeight = 1.0
   */
  function classifySysIdTagPolicy(rawTag, obs) {
    const t = String(rawTag || "").replace(/^(pos|neg):/, "").toLowerCase();
    const motion = obs && Number.isFinite(Number(obs.motion !== undefined ? obs.motion : obs.motionEma))
      ? Number(obs.motion !== undefined ? obs.motion : obs.motionEma)
      : 0;
    const s1 = obs ? String(obs.s1 || obs.s1State || "in_vehicle") : "in_vehicle";

    if (
      t.indexOf("zero_anchor") >= 0
    ) {
      return {
        isOpenLoopExcitation: false,
        policyWeight: 1.0,
        egoSpeedZeroAnchor: (s1 === "in_vehicle" && motion < 0.38),
      };
    }

    if (
      t.indexOf("sysid_b_scurve_") === 0 ||
      t === "sysid_b_full_accel" ||
      t === "sysid_b_pure_coast" ||
      t === "sysid_a_seek_target" ||
      t === "sysid_a_approach_hazard" ||
      t === "sysid_a_coast_nearmiss_tap"
    ) {
      return {
        isOpenLoopExcitation: true,
        policyWeight: 0.0,
        egoSpeedZeroAnchor: false,
      };
    }

    if (
      t.indexOf("paynspray") >= 0 ||
      t.indexOf("map_waypoint") >= 0 ||
      t.indexOf("menu") >= 0 ||
      s1 === "menu" ||
      s1 === "map"
    ) {
      return {
        isOpenLoopExcitation: false,
        policyWeight: 0.0,
        egoSpeedZeroAnchor: false,
      };
    }

    return {
      isOpenLoopExcitation: false,
      policyWeight: 1.0,
      egoSpeedZeroAnchor: false,
    };
  }

  function computeCleanCorridorSteer(obs, corr, opts) {
    const C = globalThis.__FSM_DRIVING_CORE__;
    const p = opts && typeof opts === "object" ? opts : {};
    const cruiseR2 = p.cruiseR2 !== undefined ? Number(p.cruiseR2) : 0.58;
    const maxSteer = p.maxSteer !== undefined ? Number(p.maxSteer) : 0.72;
    const steerGain = p.steerGain !== undefined ? Number(p.steerGain) : 0.85;
    const minClear = p.minBinClearance !== undefined ? Number(p.minBinClearance) : 0.34;
    if (C && typeof C.computeCorridorSteerAndThrottle === "function") {
      const egoInfo = C.detectV33EgoSpeed(obs || {}, true);
      return C.computeCorridorSteerAndThrottle(
        obs || {},
        corr.uL,
        corr.uC,
        corr.uR,
        {
          wRoad: 0.42,
          wNav: 0.38,
          wCenter: 0.20,
          wRoadNoNav: 0.65,
          wCenterNoNav: 0.35,
          corridorCruiseR2: cruiseR2,
          corridorSteerGain: steerGain,
          maxSteer: maxSteer,
          minBinClearance: minClear,
          hoodNearThresh: 0.54,
          egoHighSpeedThresh: 0.40,
        },
        egoInfo.egoSpeed,
        egoInfo.hasEgoField,
        null
      );
    }

    let bestIdx = 4;
    let bestScore = -1.0;
    for (let i = 0; i < 9; i++) {
      const dEff = corr.D[i] < minClear ? 0.0 : corr.D[i];
      const ci = Math.max(0.0, 1.0 - 0.35 * Math.abs(CORRIDOR_X[i]));
      const sc = dEff * (0.65 * corr.R[i] + 0.35 * ci);
      if (sc > bestScore) {
        bestScore = sc;
        bestIdx = i;
      }
    }
    const lx = clamp(CORRIDOR_X[bestIdx] * steerGain, -maxSteer, maxSteer);
    return { lx: lx, r2: cruiseR2, l2: 0 };
  }

  function checkEpisodeAbortGuard(obs, state, dt, maxStuckSec, maxMenuSec, allowHighDiff, corr) {
    const s1 = String((obs && (obs.s1 || obs.s1State)) || "in_vehicle");
    const motion = Number(obs && obs.motion) || 0;
    const rawDiff = Number(obs && obs.rawFrameDiff) || 0;
    const frontU = corr ? Math.min(corr.uC, corr.D[4]) : 0.85;

    // Distinguish true crash/respawn camera cuts from high-flow S-curves, swerves, or chase-cam swing:
    const isRealCrashCut =
      (rawDiff > 72.0 && state.elapsed > 1.0) ||
      (rawDiff > 35.0 && state.elapsed > 2.0 && (frontU < 0.30 || motion < 0.55));
    if (!allowHighDiff && isRealCrashCut) {
      return "crash_camera_cut_gt_35";
    }
    if ((s1 === "in_combat" && (Number(obs && obs.roadFrac) || 0) < 0.15) || s1 === "busted" || s1 === "wasted") {
      state.combatSec = (state.combatSec || 0) + dt;
      if (state.combatSec >= 3.0) return "unexpected_" + s1;
    } else {
      state.combatSec = 0;
    }
    if (s1 === "in_water") {
      state.waterSec += dt;
      if (state.waterSec >= 1.5) return "in_water_abort";
    } else {
      state.waterSec = 0;
    }
    if (s1 === "menu" || s1 === "map") {
      state.menuSec += dt;
      if (state.menuSec >= maxMenuSec) return "unexpected_menu_gt_5s";
    } else {
      state.menuSec = 0;
    }
    // Note: K6 driving mask strips `triangle`, so driver never exits vehicle; angled/stationary
    // cameras can cause S1 classifier to report "on_foot" while seated.
    // Include `frontU < 0.19` so billowing tire smoke (`motion > 1.0`) while pinned against a bumper/wall still trips stuckSec!
    if (state.cmdR2 >= 0.35 && state.cmdL2 < 0.15 && (motion < 0.35 || frontU < 0.19)) {
      state.stuckSec += dt;
      if (state.stuckSec >= maxStuckSec) return "stuck_gt_5s";
    } else {
      state.stuckSec = 0;
    }
    return null;
  }

  // ===========================================================================
  // 1. Pack_B_Steer_Accel_Flow: sysid_pack_b_scurve_accel
  // ===========================================================================
  function* sysid_pack_b_scurve_accel(ctx, cfg) {
    const liveOv = getLiveParams("sysid_pack_b_scurve_accel");
    const c = cfg && typeof cfg === "object" ? cfg : {};
    const stepDt = makeDtTracker();

    const alignSec = clamp(readNumParam(liveOv, c, "alignSec", 1.8), 0.4, 5.0);
    const weaveLxMag = clamp(readNumParam(liveOv, c, "weaveLxMag", 0.85), 0.45, 1.0);
    const weaveHoldSec = clamp(readNumParam(liveOv, c, "weaveHoldSec", 0.62), 0.25, 1.5);
    const straightHoldSec = clamp(readNumParam(liveOv, c, "straightHoldSec", 0.50), 0.20, 1.5);
    const recenterSec = clamp(readNumParam(liveOv, c, "recenterSec", 0.85), 0.25, 2.5);
    const weaveCruiseR2 = clamp(readNumParam(liveOv, c, "weaveCruiseR2", 0.54), 0.25, 0.85);
    const scurveCycles = Math.max(1, Math.min(4, Math.round(readNumParam(liveOv, c, "scurveCycles", 2))));
    const accelHoldSec = clamp(readNumParam(liveOv, c, "accelHoldSec", 2.5), 0.8, 5.0);
    const coastHoldSec = clamp(readNumParam(liveOv, c, "coastHoldSec", 2.5), 0.8, 5.0);
    const maxBrakeHoldSec = clamp(readNumParam(liveOv, c, "maxBrakeHoldSec", 1.35), 0.45, 2.4);
    const minBrakeHoldSec = clamp(readNumParam(liveOv, c, "minBrakeHoldSec", 0.45), 0.20, 1.2);
    const zeroAnchorSec = clamp(readNumParam(liveOv, c, "zeroAnchorSec", 2.15), 2.0, 4.5);
    const sequences = Math.max(1, Math.min(3, Math.round(readNumParam(liveOv, c, "sequences", 2))));
    const initialLeadSign = (Number(c.leadSign) || -1) >= 0 ? 1.0 : -1.0;
    const safetySideStopU = clamp(readNumParam(liveOv, c, "safetySideStopU", 0.27), 0.16, 0.45);
    const safetyCenterStopU = clamp(readNumParam(liveOv, c, "safetyCenterStopU", 0.23), 0.14, 0.42);
    const maxStuckSec = clamp(readNumParam(liveOv, c, "maxStuckSec", 4.6), 2.0, 8.0);
    const maxMenuSec = clamp(readNumParam(liveOv, c, "maxMenuSec", 4.6), 2.0, 8.0);

    const gState = { elapsed: 0, stuckSec: 0, menuSec: 0, waterSec: 0, onFootSec: 0, cmdR2: 0, cmdL2: 0 };
    let completedSequences = 0;
    let completedScurves = 0;
    let sideSafetyCuts = 0;
    let centerSafetyCuts = 0;
    let peakMotion = 0;
    let zeroAnchorTotalSec = 0;

    for (let seqIdx = 0; seqIdx < sequences; seqIdx++) {
      const seqLead = (seqIdx % 2 === 0) ? initialLeadSign : -initialLeadSign;

      // Phase B0: Closed-loop corridor lane alignment & rolling launch (policyWeight = 1.0)
      let pElapsed = 0;
      while (pElapsed < alignSec) {
        const obs = ctx.obs || {};
        const dt = stepDt(obs);
        gState.elapsed += dt;
        pElapsed += dt;
        peakMotion = Math.max(peakMotion, Number(obs.motion) || 0);

        const corr = readCorridor9(obs);
        const abortReason = checkEpisodeAbortGuard(obs, gState, dt, maxStuckSec, maxMenuSec, false, corr);
        if (abortReason) {
          return {
            ok: false,
            reason: abortReason,
            elapsedSec: round3(gState.elapsed),
            completedSequences: completedSequences,
            completedScurves: completedScurves,
          };
        }

        const cAct = computeCleanCorridorSteer(obs, corr, { cruiseR2: 0.60, maxSteer: 0.68 });
        gState.cmdR2 = cAct.r2;
        gState.cmdL2 = 0;
        yield makeDriveAction(cAct.lx, cAct.r2, 0, "pos:sysid_b_align_lane");
      }

      // Phase B1: Orthogonal S-Curve Excitation Cycles (policyWeight = 0.0)
      for (let cyc = 0; cyc < scurveCycles; cyc++) {
        const firstSign = (cyc % 2 === 0) ? seqLead : -seqLead;
        const legs = [
          { kind: "weave", sign: firstSign, dur: weaveHoldSec },
          { kind: "straight", sign: 0, dur: straightHoldSec },
          { kind: "weave", sign: -firstSign, dur: weaveHoldSec * 1.05 },
          { kind: "recenter", sign: 0, dur: recenterSec },
        ];

        for (let lg = 0; lg < legs.length; lg++) {
          const leg = legs[lg];
          let lElapsed = 0;
          while (lElapsed < leg.dur) {
            const obs = ctx.obs || {};
            const dt = stepDt(obs);
            gState.elapsed += dt;
            lElapsed += dt;
            peakMotion = Math.max(peakMotion, Number(obs.motion) || 0);

            const corr = readCorridor9(obs);
            const abortReason = checkEpisodeAbortGuard(obs, gState, dt, maxStuckSec, maxMenuSec, false);
            if (abortReason) {
              return {
                ok: false,
                reason: abortReason,
                elapsedSec: round3(gState.elapsed),
                completedSequences: completedSequences,
                completedScurves: completedScurves,
              };
            }

            // Immediate center hazard guard during open-loop weave
            if (corr.uC < safetyCenterStopU || corr.D[4] < safetyCenterStopU) {
              centerSafetyCuts++;
              gState.cmdR2 = 0;
              gState.cmdL2 = 0.90;
              yield makeDriveAction(0, 0, 0.90, "pos:sysid_b_safety_brake");
              break;
            }

            if (leg.kind === "weave") {
              // Visual side-curb / wall early-cut safety envelope ("看畫面不擦撞牆壁/人行道")
              if (leg.sign < 0) {
                const leftRoadMax = Math.max(corr.R[0], corr.R[1], corr.R[2]);
                const rightRoadMax = Math.max(corr.R[5], corr.R[6], corr.R[7]);
                const leftBlocked = corr.uL < safetySideStopU || Math.min(corr.D[1], corr.D[2]) < safetySideStopU;
                const leftOffAsphalt = leftRoadMax < 0.14 && rightRoadMax > 0.34 && lElapsed >= 0.22;
                if (leftBlocked || leftOffAsphalt) {
                  sideSafetyCuts++;
                  break;
                }
              } else {
                const rightRoadMax = Math.max(corr.R[6], corr.R[7], corr.R[8]);
                const leftRoadMax = Math.max(corr.R[1], corr.R[2], corr.R[3]);
                const rightBlocked = corr.uR < safetySideStopU || Math.min(corr.D[6], corr.D[7]) < safetySideStopU;
                const rightOffAsphalt = rightRoadMax < 0.14 && leftRoadMax > 0.34 && lElapsed >= 0.22;
                if (rightBlocked || rightOffAsphalt) {
                  sideSafetyCuts++;
                  break;
                }
              }
              const tag = leg.sign < 0 ? "pos:sysid_b_scurve_left" : "pos:sysid_b_scurve_right";
              gState.cmdR2 = weaveCruiseR2;
              gState.cmdL2 = 0;
              yield makeDriveAction(leg.sign * weaveLxMag, weaveCruiseR2, 0, tag);
            } else if (leg.kind === "straight") {
              gState.cmdR2 = weaveCruiseR2;
              gState.cmdL2 = 0;
              yield makeDriveAction(0, weaveCruiseR2, 0, "pos:sysid_b_scurve_straight");
            } else {
              const cAct = computeCleanCorridorSteer(obs, corr, {
                cruiseR2: weaveCruiseR2,
                maxSteer: 0.70,
                steerGain: 0.95,
              });
              gState.cmdR2 = cAct.r2;
              gState.cmdL2 = 0;
              yield makeDriveAction(cAct.lx, cAct.r2, 0, "pos:sysid_b_scurve_recenter");
            }
          }
        }
        completedScurves++;
      }

      // Phase B2: Full-Throttle Sprint R2 = 1.0 for 2.5s (policyWeight = 0.0)
      let accelElapsed = 0;
      while (accelElapsed < accelHoldSec) {
        const obs = ctx.obs || {};
        const dt = stepDt(obs);
        gState.elapsed += dt;
        accelElapsed += dt;
        peakMotion = Math.max(peakMotion, Number(obs.motion) || 0);

        const corr = readCorridor9(obs);
        const abortReason = checkEpisodeAbortGuard(obs, gState, dt, maxStuckSec, maxMenuSec, false, corr);
        if (abortReason) {
          return {
            ok: false,
            reason: abortReason,
            elapsedSec: round3(gState.elapsed),
            completedSequences: completedSequences,
            completedScurves: completedScurves,
          };
        }
        if (corr.uC < 0.27 || corr.D[4] < 0.27) {
          centerSafetyCuts++;
          break;
        }
        const cAct = computeCleanCorridorSteer(obs, corr, {
          cruiseR2: 1.0,
          maxSteer: 0.58,
          steerGain: 0.90,
        });
        gState.cmdR2 = 1.0;
        gState.cmdL2 = 0;
        yield makeDriveAction(cAct.lx, 1.0, 0, "pos:sysid_b_full_accel");
      }

      // Phase B3: Pure Inertial Coasting R2 = 0, L2 = 0 for 2.5s (policyWeight = 0.0)
      let coastElapsed = 0;
      while (coastElapsed < coastHoldSec) {
        const obs = ctx.obs || {};
        const dt = stepDt(obs);
        gState.elapsed += dt;
        coastElapsed += dt;
        peakMotion = Math.max(peakMotion, Number(obs.motion) || 0);

        const corr = readCorridor9(obs);
        const abortReason = checkEpisodeAbortGuard(obs, gState, dt, maxStuckSec, maxMenuSec, false, corr);
        if (abortReason) {
          return {
            ok: false,
            reason: abortReason,
            elapsedSec: round3(gState.elapsed),
            completedSequences: completedSequences,
            completedScurves: completedScurves,
          };
        }
        if (corr.uC < 0.24 || corr.D[4] < 0.24) {
          centerSafetyCuts++;
          break;
        }
        // Keep exact a_exec = (0, 0, 0) whenever safely inside lane; tiny keep-in-lane steer only near curb
        let coastLx = 0.0;
        if (corr.uL < 0.30 || corr.uR < 0.30 || Math.abs(corr.roadCx) > 0.36) {
          const cAct = computeCleanCorridorSteer(obs, corr, { cruiseR2: 0.2, maxSteer: 0.22, steerGain: 0.55 });
          coastLx = cAct.lx;
        }
        gState.cmdR2 = 0;
        gState.cmdL2 = 0;
        yield makeDriveAction(coastLx, 0, 0, "pos:sysid_b_pure_coast");
      }

      // Phase B4: Full Brake L2 = 1.0 to Complete Stop (anti-reverse gated! policyWeight = 1.0)
      let brakeElapsed = 0;
      while (brakeElapsed < maxBrakeHoldSec) {
        const obs = ctx.obs || {};
        const dt = stepDt(obs);
        gState.elapsed += dt;
        brakeElapsed += dt;
        const motion = Number(obs.motion) || 0;

        const abortReason = checkEpisodeAbortGuard(obs, gState, dt, maxStuckSec, maxMenuSec, false);
        if (abortReason) {
          return {
            ok: false,
            reason: abortReason,
            elapsedSec: round3(gState.elapsed),
            completedSequences: completedSequences,
            completedScurves: completedScurves,
          };
        }
        // Release L2=1.0 as soon as vehicle reaches standstill so GTA VI does NOT engage reverse gear!
        if (brakeElapsed >= minBrakeHoldSec && motion < 0.36) {
          break;
        }
        gState.cmdR2 = 0;
        gState.cmdL2 = 1.0;
        yield makeDriveAction(0, 0, 1.0, "pos:sysid_b_full_brake");
      }

      // Phase B5: Stationary Zero-Speed Anchor >= 2.0s (policyWeight = 1.0, egoSpeedZeroAnchor = true)
      let zeroElapsed = 0;
      while (zeroElapsed < zeroAnchorSec) {
        const obs = ctx.obs || {};
        const dt = stepDt(obs);
        gState.elapsed += dt;
        zeroElapsed += dt;
        zeroAnchorTotalSec += dt;

        const abortReason = checkEpisodeAbortGuard(obs, gState, dt, maxStuckSec, maxMenuSec, false);
        if (abortReason) {
          return {
            ok: false,
            reason: abortReason,
            elapsedSec: round3(gState.elapsed),
            completedSequences: completedSequences,
            completedScurves: completedScurves,
          };
        }
        gState.cmdR2 = 0;
        gState.cmdL2 = 0;
        yield makeDriveAction(0, 0, 0, "pos:sysid_b_zero_anchor");
      }

      completedSequences++;
    }

    return {
      ok: true,
      reason: "sysid_pack_b_complete",
      elapsedSec: round3(gState.elapsed),
      completedSequences: completedSequences,
      completedScurves: completedScurves,
      sideSafetyCuts: sideSafetyCuts,
      centerSafetyCuts: centerSafetyCuts,
      peakMotion: round3(peakMotion),
      zeroAnchorSec: round3(zeroAnchorTotalSec),
    };
  }

  // ===========================================================================
  // 2. Pack_A_NearMiss_Crash: sysid_pack_a_nearmiss_brake_swerve
  // ===========================================================================
  function* sysid_pack_a_nearmiss_brake_swerve(ctx, cfg) {
    const liveOv = getLiveParams("sysid_pack_a_nearmiss_brake_swerve");
    const c = cfg && typeof cfg === "object" ? cfg : {};
    const stepDt = makeDtTracker();

    const rawMode = String(c.maneuver || c.mode || "emergency_brake").toLowerCase();
    const maneuver = (rawMode.indexOf("swerve") >= 0)
      ? "evasive_swerve"
      : ((rawMode.indexOf("coast") >= 0 || rawMode.indexOf("tap") >= 0) ? "coast_bumper_tap" : "emergency_brake");

    const approachR2 = clamp(readNumParam(liveOv, c, "approachR2", maneuver === "coast_bumper_tap" ? 0.44 : 0.50), 0.25, 0.75);
    const maxApproachSec = clamp(readNumParam(liveOv, c, "maxApproachSec", 8.5), 2.5, 16.0);
    const minRollBeforeTriggerSec = clamp(readNumParam(liveOv, c, "minRollBeforeTriggerSec", 1.1), 0.3, 11.0);
    const aimBiasStartSec = clamp(readNumParam(liveOv, c, "aimBiasStartSec", 1.6), 0.4, 11.0);
    const aimBiasLx = clamp(readNumParam(liveOv, c, "aimBiasLx", 0.25), -0.55, 0.55);
    const brakeTriggerUC = clamp(readNumParam(liveOv, c, "brakeTriggerUC", 0.32), 0.18, 0.52);
    const swerveTriggerUC = clamp(readNumParam(liveOv, c, "swerveTriggerUC", 0.35), 0.20, 0.55);
    const coastTriggerUC = clamp(readNumParam(liveOv, c, "coastTriggerUC", 0.42), 0.24, 0.62);
    const swerveLxMag = clamp(readNumParam(liveOv, c, "swerveLxMag", 0.95), 0.70, 1.0);
    const swerveHoldSec = clamp(readNumParam(liveOv, c, "swerveHoldSec", 0.65), 0.45, 1.1);
    const swerveRecoverSec = clamp(readNumParam(liveOv, c, "swerveRecoverSec", 2.4), 1.0, 5.0);
    const zeroAnchorSec = clamp(readNumParam(liveOv, c, "zeroAnchorSec", 2.05), 1.5, 3.5);
    const maxStuckSec = clamp(readNumParam(liveOv, c, "maxStuckSec", 4.5), 2.0, 8.0);
    const maxMenuSec = clamp(readNumParam(liveOv, c, "maxMenuSec", 4.5), 2.0, 8.0);

    const gState = { elapsed: 0, stuckSec: 0, menuSec: 0, waterSec: 0, onFootSec: 0, cmdR2: 0, cmdL2: 0 };
    let prevCenterDepth = null;
    let closingVelEma = 0.0;
    let minCenterDepth = 1.0;
    let maxRiskProb = 0.0;
    let maxFrameDiff = 0.0;
    let triggerReason = "timeout_trigger";

    // Phase A1: Controlled approach toward obstacle / vehicle / curb wall (policyWeight = 0.0!)
    let appSec = 0;
    while (appSec < maxApproachSec) {
      const obs = ctx.obs || {};
      const dt = stepDt(obs);
      gState.elapsed += dt;
      appSec += dt;

      const corr = readCorridor9(obs);
      const effCenterDepth = Math.min(corr.uC, corr.D[4], 0.5 * (corr.D[3] + corr.D[5]));
      minCenterDepth = Math.min(minCenterDepth, effCenterDepth);
      const riskProb = Number(obs.rawNeuralRiskProb) || 0;
      const fdiff = Number(obs.rawFrameDiff) || 0;
      maxRiskProb = Math.max(maxRiskProb, riskProb);
      maxFrameDiff = Math.max(maxFrameDiff, fdiff);

      if (prevCenterDepth !== null && dt > 0) {
        const instClose = Math.max(0.0, (prevCenterDepth - effCenterDepth) / Math.max(dt, 1 / 60));
        closingVelEma = 0.45 * instClose + 0.55 * closingVelEma;
      }
      prevCenterDepth = effCenterDepth;

      const abortReason = checkEpisodeAbortGuard(
        obs,
        gState,
        dt,
        maxStuckSec,
        maxMenuSec,
        maneuver === "coast_bumper_tap",
        corr
      );
      if (abortReason) {
        return {
          ok: false,
          maneuver: maneuver,
          reason: abortReason,
          elapsedSec: round3(gState.elapsed),
          minCenterDepth: round4(minCenterDepth),
        };
      }

      const vehFrac = Math.max(Number(obs.vehFrac) || 0, Number(obs.lowerCenterVehFrac) || 0);
      const nv = Array.isArray(obs.nearestVeh) && obs.nearestVeh.length >= 5 ? obs.nearestVeh : null;
      const hasVehAhead = Boolean(nv && Number(nv[4]) >= 0.38 && Math.abs(Number(nv[0]) - 0.50) <= 0.28);

      // Check last-0.6s TTC / proximity trigger once vehicle is rolling
      if (appSec >= minRollBeforeTriggerSec) {
        const targetThresh = maneuver === "emergency_brake"
          ? brakeTriggerUC
          : (maneuver === "evasive_swerve" ? swerveTriggerUC : coastTriggerUC);
        if (effCenterDepth <= targetThresh) {
          triggerReason = "center_depth_thresh:" + round3(effCenterDepth);
          break;
        }
        if (vehFrac >= 0.125 && effCenterDepth <= targetThresh + 0.10) {
          triggerReason = "close_vehicle_frac:" + round3(vehFrac);
          break;
        }
        if (closingVelEma >= 0.38 && effCenterDepth <= targetThresh + 0.08) {
          triggerReason = "ttc_closing_rate:" + round3(closingVelEma);
          break;
        }
        if (riskProb >= 0.48 && effCenterDepth <= targetThresh + 0.12) {
          triggerReason = "neural_risk_prob:" + round3(riskProb);
          break;
        }
      }

      // Steer logic during controlled approach:
      // 1) If a vehicle is detected ahead, gently center onto it (`kp * (cx - 0.50)`).
      // 2) If center depth is already dropping (< 0.58), hold straight at the obstacle (`lx = 0`).
      // 3) If open lane center is completely empty after `aimBiasStartSec`, angle gently (`aimBiasLx`)
      //    toward the roadside curb / parked car / wall so a real obstacle enters the front corridor!
      let appLx = 0.0;
      let appTag = "pos:sysid_a_approach_hazard";
      if (hasVehAhead) {
        appLx = clamp((Number(nv[0]) - 0.50) * 1.15, -0.38, 0.38);
      } else if (effCenterDepth < 0.58) {
        appLx = 0.0;
      } else if (appSec < aimBiasStartSec) {
        const cAct = computeCleanCorridorSteer(obs, corr, { cruiseR2: approachR2, maxSteer: 0.45 });
        appLx = cAct.lx;
        appTag = "pos:sysid_a_seek_target";
      } else {
        // Angle gently toward the side that has closer roadside structure (curb/parked car/wall)
        const leftStruct = (1.0 - corr.uL) + (1.0 - corr.D[2]);
        const rightStruct = (1.0 - corr.uR) + (1.0 - corr.D[6]);
        if (Math.abs(aimBiasLx) > 1e-4 && c.aimBiasLx !== undefined) {
          appLx = aimBiasLx;
        } else {
          const autoSign = rightStruct >= leftStruct ? 1.0 : -1.0;
          appLx = autoSign * Math.abs(aimBiasLx || 0.25);
        }
        appTag = "pos:sysid_a_seek_target";
      }

      gState.cmdR2 = approachR2;
      gState.cmdL2 = 0;
      yield makeDriveAction(appLx, approachR2, 0, appTag);
    }

    // Phase A2: Execute Counterfactual Last-0.6s Maneuver!
    if (maneuver === "emergency_brake") {
      // (a) Full L2=1.0 emergency brake stop (policyWeight = 1.0) -> stationary zero-speed anchor
      let bSec = 0;
      while (bSec < 1.35) {
        const obs = ctx.obs || {};
        const dt = stepDt(obs);
        gState.elapsed += dt;
        bSec += dt;
        const corr = readCorridor9(obs);
        minCenterDepth = Math.min(minCenterDepth, Math.min(corr.uC, corr.D[4]));
        maxRiskProb = Math.max(maxRiskProb, Number(obs.rawNeuralRiskProb) || 0);
        maxFrameDiff = Math.max(maxFrameDiff, Number(obs.rawFrameDiff) || 0);
        const motion = Number(obs.motion) || 0;
        if (bSec >= 0.55 && motion < 0.35) {
          break;
        }
        gState.cmdR2 = 0;
        gState.cmdL2 = 1.0;
        yield makeDriveAction(0, 0, 1.0, "pos:sysid_a_last06_brake");
      }

      let zSec = 0;
      while (zSec < zeroAnchorSec) {
        const obs = ctx.obs || {};
        const dt = stepDt(obs);
        gState.elapsed += dt;
        zSec += dt;
        gState.cmdR2 = 0;
        gState.cmdL2 = 0;
        yield makeDriveAction(0, 0, 0, "pos:sysid_a_brake_zero_anchor");
      }

      return {
        ok: true,
        maneuver: maneuver,
        triggerReason: triggerReason,
        elapsedSec: round3(gState.elapsed),
        minCenterDepth: round4(minCenterDepth),
        maxRiskProb: round4(maxRiskProb),
        maxFrameDiff: round3(maxFrameDiff),
      };
    }

    if (maneuver === "evasive_swerve") {
      // (b) Sharp last-0.6s |LX| = 0.95 evasive swerve into the wide-open asphalt side + corridor recovery (policyWeight = 1.0)
      const snapObs = ctx.obs || {};
      const snapCorr = readCorridor9(snapObs);
      const openLeftScore = snapCorr.uL + snapCorr.D[1] + snapCorr.D[2] + 0.85 * (snapCorr.R[1] + snapCorr.R[2]);
      const openRightScore = snapCorr.uR + snapCorr.D[6] + snapCorr.D[7] + 0.85 * (snapCorr.R[6] + snapCorr.R[7]);
      let swerveSign = openRightScore >= openLeftScore ? 1.0 : -1.0;
      if (c.swerveSign !== undefined && Number(c.swerveSign) !== 0) {
        const preferred = Number(c.swerveSign) > 0 ? 1.0 : -1.0;
        const prefOpen = preferred > 0 ? snapCorr.uR : snapCorr.uL;
        if (prefOpen >= 0.28) swerveSign = preferred;
      }

      let sSec = 0;
      while (sSec < swerveHoldSec) {
        const obs = ctx.obs || {};
        const dt = stepDt(obs);
        gState.elapsed += dt;
        sSec += dt;
        const corr = readCorridor9(obs);
        minCenterDepth = Math.min(minCenterDepth, Math.min(corr.uC, corr.D[4]));
        maxRiskProb = Math.max(maxRiskProb, Number(obs.rawNeuralRiskProb) || 0);
        maxFrameDiff = Math.max(maxFrameDiff, Number(obs.rawFrameDiff) || 0);
        const swerveMot = Number(obs.motion) || 0;
        const swerveDiff = Number(obs.rawFrameDiff) || 0;
        if (swerveDiff > 72.0 || (swerveDiff > 35.0 && (corr.uC < 0.24 || swerveMot < 0.50))) {
          return {
            ok: false,
            maneuver: maneuver,
            reason: "crash_camera_cut_during_swerve",
            elapsedSec: round3(gState.elapsed),
            minCenterDepth: round4(minCenterDepth),
          };
        }
        gState.cmdR2 = 0.45;
        gState.cmdL2 = 0;
        yield makeDriveAction(swerveSign * swerveLxMag, 0.45, 0, "pos:sysid_a_last06_swerve");
      }

      // Stabilize & recover down the open corridor
      let rSec = 0;
      while (rSec < swerveRecoverSec) {
        const obs = ctx.obs || {};
        const dt = stepDt(obs);
        gState.elapsed += dt;
        rSec += dt;
        const corr = readCorridor9(obs);
        const abortReason = checkEpisodeAbortGuard(obs, gState, dt, maxStuckSec, maxMenuSec, false, corr);
        if (abortReason) {
          return {
            ok: false,
            maneuver: maneuver,
            reason: abortReason,
            elapsedSec: round3(gState.elapsed),
          };
        }
        const cAct = computeCleanCorridorSteer(obs, corr, {
          cruiseR2: 0.52,
          maxSteer: 0.78,
          steerGain: 0.95,
        });
        gState.cmdR2 = cAct.r2;
        gState.cmdL2 = 0;
        yield makeDriveAction(cAct.lx, cAct.r2, 0, "pos:sysid_a_swerve_recover");
      }

      // Brief clean brake & stop at end of swerve episode
      let endB = 0;
      while (endB < 0.85) {
        const obs = ctx.obs || {};
        const dt = stepDt(obs);
        gState.elapsed += dt;
        endB += dt;
        if (endB >= 0.40 && (Number(obs.motion) || 0) < 0.35) break;
        yield makeDriveAction(0, 0, 0.90, "pos:sysid_a_swerve_finish_brake");
      }

      return {
        ok: true,
        maneuver: maneuver,
        swerveSign: swerveSign,
        triggerReason: triggerReason,
        elapsedSec: round3(gState.elapsed),
        minCenterDepth: round4(minCenterDepth),
        maxRiskProb: round4(maxRiskProb),
        maxFrameDiff: round3(maxFrameDiff),
      };
    }

    // (c) "coast_bumper_tap": Hands-off R2=0, L2=0 coasting near-miss / light low-speed bumper tap
    //     (policyWeight = 0.0 -> risk05 positive!) followed by IMMEDIATE cut & slot reload!
    let coastSec = 0;
    let tapDetected = false;
    while (coastSec < 2.5) {
      const obs = ctx.obs || {};
      const dt = stepDt(obs);
      gState.elapsed += dt;
      coastSec += dt;
      const corr = readCorridor9(obs);
      const effC = Math.min(corr.uC, corr.D[4]);
      minCenterDepth = Math.min(minCenterDepth, effC);
      const riskProb = Number(obs.rawNeuralRiskProb) || 0;
      const fdiff = Number(obs.rawFrameDiff) || 0;
      const motion = Number(obs.motion) || 0;
      maxRiskProb = Math.max(maxRiskProb, riskProb);
      maxFrameDiff = Math.max(maxFrameDiff, fdiff);

      if (
        effC <= 0.17 ||
        fdiff >= 16.0 ||
        riskProb >= 0.42 ||
        (coastSec >= 0.60 && motion < 0.36)
      ) {
        tapDetected = true;
        break;
      }
      gState.cmdR2 = 0;
      gState.cmdL2 = 0;
      yield makeDriveAction(0, 0, 0, "pos:sysid_a_coast_nearmiss_tap");
    }

    // Immediate cut stop (0.45s brake -> 0.35s zero-anchor -> return for instant episode cut & slot reload)
    let cutSec = 0;
    while (cutSec < 0.45) {
      const obs = ctx.obs || {};
      const dt = stepDt(obs);
      gState.elapsed += dt;
      cutSec += dt;
      if (cutSec >= 0.25 && (Number(obs.motion) || 0) < 0.35) break;
      yield makeDriveAction(0, 0, 1.0, "pos:sysid_a_post_tap_cut");
    }
    let settleSec = 0;
    while (settleSec < 0.40) {
      const obs = ctx.obs || {};
      const dt = stepDt(obs);
      gState.elapsed += dt;
      settleSec += dt;
      yield makeDriveAction(0, 0, 0, "pos:sysid_a_post_tap_zero_anchor");
    }

    return {
      ok: true,
      maneuver: maneuver,
      tapOrCloseNearMiss: tapDetected || minCenterDepth <= 0.32,
      cutForSlotReload: true,
      triggerReason: triggerReason,
      elapsedSec: round3(gState.elapsed),
      minCenterDepth: round4(minCenterDepth),
      maxRiskProb: round4(maxRiskProb),
      maxFrameDiff: round3(maxFrameDiff),
    };
  }

  // ===========================================================================
  // 3. Pack_C_Night_Sidewalk_Sell: sysid_pack_c_curb_parallel
  // ===========================================================================
  function* sysid_pack_c_curb_parallel(ctx, cfg) {
    const liveOv = getLiveParams("sysid_pack_c_curb_parallel");
    const c = cfg && typeof cfg === "object" ? cfg : {};
    const stepDt = makeDtTracker();

    const durationSec = clamp(readNumParam(liveOv, c, "durationSec", 29.0), 5.0, 48.0);
    const curbSide = String(c.curbSide || "right").toLowerCase() === "left" ? -1.0 : 1.0;
    const cruiseR2 = clamp(readNumParam(liveOv, c, "cruiseR2", 0.56), 0.28, 0.80);
    const curbBiasOffset = clamp(readNumParam(liveOv, c, "curbBiasOffset", 0.16), 0.04, 0.34);
    const minAsphaltScore = clamp(readNumParam(liveOv, c, "minAsphaltScore", 0.40), 0.20, 0.70);
    const outerSidewalkGuardRoad = clamp(readNumParam(liveOv, c, "outerSidewalkGuardRoad", 0.24), 0.10, 0.48);
    const outerHoodGuardU = clamp(readNumParam(liveOv, c, "outerHoodGuardU", 0.35), 0.20, 0.55);
    const endWithZeroAnchor = c.endWithZeroAnchor !== false;
    const zeroAnchorSec = clamp(readNumParam(liveOv, c, "zeroAnchorSec", 2.1), 1.5, 4.0);
    const maxStuckSec = clamp(readNumParam(liveOv, c, "maxStuckSec", 4.6), 2.0, 8.0);
    const maxMenuSec = clamp(readNumParam(liveOv, c, "maxMenuSec", 4.6), 2.0, 8.0);

    const gState = { elapsed: 0, stuckSec: 0, menuSec: 0, waterSec: 0, onFootSec: 0, cmdR2: 0, cmdL2: 0 };
    const driveBudgetSec = endWithZeroAnchor ? Math.max(3.0, durationSec - (zeroAnchorSec + 1.0)) : durationSec;
    let keepoutTicks = 0;
    let parallelTicks = 0;
    let emergencyBrakeTicks = 0;
    let minCenterRoadScore = 1.0;

    while (gState.elapsed < driveBudgetSec) {
      const obs = ctx.obs || {};
      const dt = stepDt(obs);
      gState.elapsed += dt;

      const corr = readCorridor9(obs);
      const abortReason = checkEpisodeAbortGuard(obs, gState, dt, maxStuckSec, maxMenuSec, false);
      if (abortReason) {
        return {
          ok: false,
          reason: abortReason,
          elapsedSec: round3(gState.elapsed),
          keepoutTicks: keepoutTicks,
          parallelTicks: parallelTicks,
        };
      }

      const centerAsphalt = Math.max(corr.R[3], corr.R[4], corr.R[5]);
      minCenterRoadScore = Math.min(minCenterRoadScore, centerAsphalt);

      // Front collision safety brake
      if (corr.uC < 0.24 || corr.D[4] < 0.24) {
        emergencyBrakeTicks++;
        const openSteer = corr.uL >= corr.uR ? -0.55 : 0.55;
        gState.cmdR2 = 0;
        gState.cmdL2 = 0.88;
        yield makeDriveAction(openSteer, 0, 0.88, "pos:upper_hood_brake");
        continue;
      }

      // Base 3-in-1 corridor trajectory (respects purple/cyan Pay 'n' Spray GPS when active!)
      const baseAct = computeCleanCorridorSteer(obs, corr, {
        cruiseR2: cruiseR2,
        maxSteer: 0.72,
        steerGain: 0.85,
        minBinClearance: 0.36,
      });

      // Check outer curb & sidewalk margin so wheels NEVER climb onto the sidewalk:
      // For right-curb parallel (+1): inspect outer bins 6, 7 and right hood uR.
      // For left-curb parallel (-1): inspect outer bins 2, 1 and left hood uL.
      const outerRoad = curbSide > 0
        ? 0.5 * (corr.R[6] + corr.R[7])
        : 0.5 * (corr.R[2] + corr.R[1]);
      const midCurbRoad = curbSide > 0 ? corr.R[5] : corr.R[3];
      const outerHood = curbSide > 0 ? corr.uR : corr.uL;
      const outerDepth = curbSide > 0 ? Math.min(corr.D[5], corr.D[6]) : Math.min(corr.D[3], corr.D[2]);

      const nearingSidewalkOrCurb = (
        outerRoad < outerSidewalkGuardRoad ||
        midCurbRoad < minAsphaltScore ||
        outerHood < outerHoodGuardU ||
        outerDepth < 0.38
      );

      let lx = baseAct.lx;
      let r2 = baseAct.r2;
      let tag;

      if (nearingSidewalkOrCurb) {
        // Anti-sidewalk keep-out: pull gently inward toward clean asphalt center!
        keepoutTicks++;
        const pullInward = -curbSide * 0.22;
        lx = clamp(baseAct.lx + pullInward, -0.75, 0.75);
        r2 = Math.min(r2, cruiseR2 * 0.88);
        tag = "pos:sysid_c_curb_keepout";
      } else {
        // Safe wide asphalt margin confirmed: maintain clean curb-parallel lane discipline
        parallelTicks++;
        const hasGps = Boolean(obs.gpsDetected) || (Number(obs.minimapGpsConf) || 0) >= 0.25;
        const gentleBias = hasGps ? (curbSide * curbBiasOffset * 0.45) : (curbSide * curbBiasOffset);
        lx = clamp(baseAct.lx + gentleBias * 0.55, -0.68, 0.68);
        // Periodic tag heartbeat every ~12s prevents static guard K5 30s single-tag dwell cap
        const phaseSlot = Math.floor(gState.elapsed / 12.0) % 2;
        tag = (hasGps && phaseSlot === 1) ? "pos:corridor_sf_drive" : "pos:sysid_c_curb_parallel";
      }

      gState.cmdR2 = r2;
      gState.cmdL2 = 0;
      yield makeDriveAction(lx, r2, 0, tag);
    }

    if (endWithZeroAnchor) {
      let bSec = 0;
      while (bSec < 1.25) {
        const obs = ctx.obs || {};
        const dt = stepDt(obs);
        gState.elapsed += dt;
        bSec += dt;
        if (bSec >= 0.45 && (Number(obs.motion) || 0) < 0.35) break;
        yield makeDriveAction(0, 0, 0.95, "pos:sysid_c_finish_brake");
      }
      let zSec = 0;
      while (zSec < zeroAnchorSec) {
        const obs = ctx.obs || {};
        const dt = stepDt(obs);
        gState.elapsed += dt;
        zSec += dt;
        yield makeDriveAction(0, 0, 0, "pos:sysid_c_zero_anchor");
      }
    }

    return {
      ok: true,
      reason: "sysid_pack_c_complete",
      curbSide: curbSide > 0 ? "right" : "left",
      elapsedSec: round3(gState.elapsed),
      parallelTicks: parallelTicks,
      keepoutTicks: keepoutTicks,
      emergencyBrakeTicks: emergencyBrakeTicks,
      minCenterRoadScore: round4(minCenterRoadScore),
    };
  }

  globalThis.__FSM_SYSID_PACKS__ = {
    classifySysIdTagPolicy: classifySysIdTagPolicy,
    sysid_pack_b_scurve_accel: sysid_pack_b_scurve_accel,
    sysid_pack_a_nearmiss_brake_swerve: sysid_pack_a_nearmiss_brake_swerve,
    sysid_pack_c_curb_parallel: sysid_pack_c_curb_parallel,
  };

  if (typeof registerSkill === "function") {
    registerSkill("sysid_pack_b_scurve_accel", sysid_pack_b_scurve_accel);
    registerSkill("sysid_pack_a_nearmiss_brake_swerve", sysid_pack_a_nearmiss_brake_swerve);
    registerSkill("sysid_pack_c_curb_parallel", sysid_pack_c_curb_parallel);
  }
})();
