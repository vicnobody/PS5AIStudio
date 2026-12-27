// opt_a_driving_shield.js — 方案 A 熱插拔駕駛護盾 + 3-in-1 走廊駕駛 SF（Minimal Core v0.1 Slot 2, 60Hz, 0% Metal GPU）
// 與 opt_a_toggle_shield.js 共用 rule_toggles.js 內之 globalThis.__FSM_DRIVING_CORE__ 核心演算法；
// 亦保留輕量 fallback 以相容僅載入 static_guards.js + opt_a_driving_shield.js 之獨立單測。

(function () {
  function clamp(v, lo, hi) {
    return v < lo ? lo : (v > hi ? hi : v);
  }

  function copyML(ml, overrides) {
    if (typeof globalThis.cloneMlAct === "function") {
      const tag = (ml && ml.tag) ? String(ml.tag) : "neural";
      return globalThis.cloneMlAct(ml, Object.assign({ tag: tag }, overrides || {}));
    }
    const src = (ml && typeof ml === "object") ? ml : {};
    return Object.assign({
      lx: Number(src.lx) || 0,
      ly: Number(src.ly) || 0,
      rx: Number(src.rx) || 0,
      ry: Number(src.ry) || 0,
      r2: Number(src.r2) || 0,
      l2: Number(src.l2) || 0,
      buttons: Array.isArray(src.buttons) ? src.buttons.slice() : [],
      tag: src.tag ? String(src.tag) : "neural",
    }, overrides || {});
  }

  function* opt_a_driving_shield(ctx, cfg) {
    const C = globalThis.__FSM_DRIVING_CORE__ || null;
    const o = Object.assign({
      // 1. Upper-Hood 3-Sector Collision Shield
      crashGraceSec: 3.5,
      crashDiffThresh: 35.0,
      crashCutLatchSec: 0.65,
      riskTrigger: 0.52,
      closeCenterUC: 0.30,
      hardCenterUC: 0.16,
      closeSideU: 0.20,
      sideKeepoutU: 0.32,
      pulloutMotionMax: 2.6,
      pulloutR2Min: 0.34,
      pulloutR2Max: 0.42,
      brakeL2Min: 0.85,

      // 2. Open-Highway Phantom L2=93% Interceptor
      openRoadUC: 0.55,
      openRoadSideU: 0.40,
      openRoadMaxRisk: 0.28,
      straightSteerMax: 0.35,
      phantomL2Min: 0.05,
      cruiseRestoreR2: 0.65,

      // 3. 3-in-1 Corridor Driving SF (100% SF default; live-tunable via __FSM_OVERRIDES__)
      takeoverActConf: 1.01,
      takeoverOodConf: 1.01,
      wRoad: 0.34,
      wNav: 0.52,
      wCenter: 0.14,
      wRoadNoNav: 0.60,
      wCenterNoNav: 0.40,
      corridorCruiseR2: 0.44,
      corridorSteerGain: 0.85,
      maxSteer: 0.85,
      minBinClearance: 0.35,
      hoodNearThresh: 0.56,
      egoHighSpeedThresh: cfg && cfg.egoHighSpeedThresh !== undefined ? Number(cfg.egoHighSpeedThresh) : (cfg && cfg.highSpeedSteerThresh !== undefined ? Number(cfg.highSpeedSteerThresh) : 0.35),
      oodCautionThresh: 0.55,
      actConfCautionThresh: 0.45,
      oodThrottleScale: 0.65,

      // 4. V3.3 egoSpeed High-Speed Steering Clamp & Stuck Recovery + Zero TriLeak
      highSpeedSteerClamp: true,
      highSpeedSteerThresh: 0.35,
      highSpeedSteerTightenAt: 0.65,
      highSpeedMaxLx: 0.45,
      highSpeedMinLx: 0.30,
      egoStuckRecovery: true,
      egoStuckSpeedMax: 0.24,
      egoStuckMotionMax: 1.2,
      egoStuckR2Thresh: 0.50,
      egoStuckSec: 2.0,
      egoUnstuckSec: 1.6,
      egoUnstuckCooldownSec: 1.2,
      wallWedgeR2Thresh: 0.18,
      wallWedgeMotionMax: 0.35,
      wallWedgeSec: 1.5,
      blockExitTriangle: true,
    }, cfg || {});

    function capHighSpeedLx(spd, thresh) {
      const th = thresh !== undefined ? thresh : o.highSpeedSteerThresh;
      if (C) {
        return C.computeHighSpeedLxCap(spd, th, o.highSpeedSteerTightenAt, o.highSpeedMaxLx, o.highSpeedMinLx);
      }
      const t = clamp((spd - th) / Math.max(0.05, o.highSpeedSteerTightenAt - th), 0.0, 1.0);
      return o.highSpeedMaxLx - t * (o.highSpeedMaxLx - o.highSpeedMinLx);
    }

    let everInVeh = false;
    let causalVehicleLatched = Boolean(o.causalVehicleLatch || o.assumeInVehicle);
    let lastInVehSec = causalVehicleLatched ? 0.0 : 999.0;
    let crashLatchSec = 0.0;
    let everPositiveEgoSpeed = false;
    let egoStuckTimer = 0.0;
    let wallWedgeTimer = 0.0;
    let unstuckCount = 0;
    let egoUnstuckLeftSec = 0.0;
    let egoUnstuckCooldownSec = 0.0;
    let egoUnstuckSteer = 0.45;
    let switchSeatProbeCooldownSec = 0.0;
    let prevU = null;
    let accumDt = 0.0;
    let vEma = [0.0, 0.0, 0.0];

    while (true) {
      const obs = ctx.obs || {};
      const ml = obs.mlAct || {};
      const forceCorridorSF = Boolean(ctx.flags && ctx.flags.forceCorridorSF);
      const liveCfg = C
        ? C.readCorridorLiveConfig("opt_a_driving_shield", o, cfg, forceCorridorSF)
        : {
          takeoverActConf: o.takeoverActConf,
          takeoverOodConf: o.takeoverOodConf,
          egoHighSpeedThresh: o.egoHighSpeedThresh,
          corridorParams: o,
          fullCorridorSF: o.takeoverActConf >= 1.01,
          corridorTakeoverDisabled: o.takeoverActConf <= 0.0 && o.takeoverOodConf <= 0.0,
          hasExplicitTakeoverCfg: Boolean(forceCorridorSF || (cfg && (cfg.takeoverActConf !== undefined || cfg.takeoverOodConf !== undefined))),
        };

      const s1 = String(obs.s1 || "unknown");
      const dt = C ? C.safeDt(obs, 0.5) : ((Number(obs.dt) > 0 && Number(obs.dt) <= 0.5) ? Number(obs.dt) : (1.0 / 60.0));
      const motion = Number(obs.motion) || 0.0;
      const fdiff = Number(obs.rawFrameDiff) || 0.0;
      const ood = (obs.oodConf === undefined || obs.oodConf === null) ? 1.0 : Number(obs.oodConf);
      const actConf = (obs.actConf === undefined || obs.actConf === null) ? 1.0 : Number(obs.actConf);

      const egoInfo = C
        ? C.detectV33EgoSpeed(obs, everPositiveEgoSpeed)
        : (function () {
          const hasEgo = obs.egoSpeed !== undefined && obs.egoSpeed !== null && Number.isFinite(Number(obs.egoSpeed));
          const spd = hasEgo ? Number(obs.egoSpeed) : 0.0;
          const everPos = everPositiveEgoSpeed || (hasEgo && spd > 0.0);
          const verStr = String(obs.modelVersion || "");
          const isV33Plus = Boolean(
            (obs.caps && obs.caps.egoSpeedV33 === true) ||
            verStr.indexOf("V3.3") >= 0 ||
            verStr.indexOf("V4.") >= 0 || verStr.indexOf("V4-") >= 0 ||
            verStr.indexOf("V5.") >= 0 || verStr.indexOf("V5-") >= 0
          );
          return {
            hasEgoField: hasEgo,
            egoSpeed: spd,
            everPositiveEgoSpeed: everPos,
            isV33Active: Boolean(hasEgo && (isV33Plus || everPos)),
            isV40Active: Boolean(verStr.indexOf("V4.") >= 0 || verStr.indexOf("V4-") >= 0 || verStr.indexOf("V5.") >= 0 || verStr.indexOf("V5-") >= 0 || (obs.caps && obs.caps.actChunk4 === true)),
          };
        })();
      everPositiveEgoSpeed = egoInfo.everPositiveEgoSpeed;

      const rawU = Array.isArray(obs.upperHoodLCR) && obs.upperHoodLCR.length >= 3
        ? obs.upperHoodLCR
        : [0.85, 0.85, 0.85];
      const uL = clamp(Number(rawU[0]), 0.0, 1.0);
      const uC = clamp(Number(rawU[1]), 0.0, 1.0);
      const uR = clamp(Number(rawU[2]), 0.0, 1.0);

      const gpsActiveNow = Boolean(obs.gpsDetected) || (Number(obs.minimapGpsConf) || 0) >= 0.35;
      if (s1 === "in_vehicle" || (s1 !== "menu" && gpsActiveNow)) {
        everInVeh = true;
        lastInVehSec = 0.0;
        if (gpsActiveNow) causalVehicleLatched = true;
      } else if (everInVeh || causalVehicleLatched) {
        lastInVehSec += dt;
        if (causalVehicleLatched && !gpsActiveNow && lastInVehSec >= 3.5) {
          causalVehicleLatched = false;
        }
      }
      const baseGraceSec = Boolean(obs.engineRunning) ? o.crashGraceSec : Math.min(o.crashGraceSec, 1.2);
      const effCrashGraceSec = causalVehicleLatched ? Math.max(baseGraceSec, 3.5) : baseGraceSec;
      const inCrashGrace = (everInVeh || causalVehicleLatched) && s1 !== "menu" && lastInVehSec <= effCrashGraceSec;
      const driveGate = (s1 === "in_vehicle" || (s1 !== "menu" && gpsActiveNow) || inCrashGrace) ? 1.0 : 0.0;

      if (egoUnstuckCooldownSec > 0.0) {
        egoUnstuckCooldownSec = Math.max(0.0, egoUnstuckCooldownSec - dt);
      }
      if (switchSeatProbeCooldownSec > 0.0) {
        switchSeatProbeCooldownSec = Math.max(0.0, switchSeatProbeCooldownSec - dt);
      }

      // Frame-updated closing velocity EMA
      accumDt += dt;
      if (prevU === null) {
        prevU = [uL, uC, uR];
        accumDt = 0.0;
      } else {
        const uChanged = (Math.abs(uL - prevU[0]) + Math.abs(uC - prevU[1]) + Math.abs(uR - prevU[2])) > 1e-5;
        if (uChanged) {
          const dtEff = clamp(accumDt, 1.0 / 60.0, 0.5);
          vEma[0] = 0.55 * Math.max(0.0, (prevU[0] - uL) / dtEff) + 0.45 * vEma[0];
          vEma[1] = 0.55 * Math.max(0.0, (prevU[1] - uC) / dtEff) + 0.45 * vEma[1];
          vEma[2] = 0.55 * Math.max(0.0, (prevU[2] - uR) / dtEff) + 0.45 * vEma[2];
          prevU = [uL, uC, uR];
          accumDt = 0.0;
        } else if (accumDt > 0.25) {
          vEma[0] *= 0.85;
          vEma[1] *= 0.85;
          vEma[2] *= 0.85;
        }
      }

      if (driveGate > 0.0 && fdiff > o.crashDiffThresh) {
        crashLatchSec = o.crashCutLatchSec;
      } else if (crashLatchSec > 0.0) {
        crashLatchSec = Math.max(0.0, crashLatchSec - dt);
      }

      // Branch 1: outside driving gate
      if (driveGate <= 0.0) {
        crashLatchSec = 0.0;
        egoStuckTimer = 0.0;
        wallWedgeTimer = 0.0;
        egoUnstuckLeftSec = 0.0;
        if ((s1 === "on_foot" || s1 === "unknown") && Number(obs.qteCls) === 1) {
          yield {
            lx: 0,
            ly: 0,
            rx: 0,
            ry: 0,
            r2: 0,
            l2: 0,
            buttons: ["triangle"],
            stage: "door_prompt_triangle",
            tag: "opt_a_door_prompt_triangle",
          };
          continue;
        }
        const passStage = s1 === "menu" ? "sell_car_menu" : "on_foot";
        yield copyML(ml, { stage: passStage, tag: "opt_a_pass_" + s1 });
        continue;
      }

      function finalizeDriveAction(act, isEmergency) {
        act.stage = "driving";
        act.rx = 0;
        act.ry = 0;
        act.ly = 0;
        if (o.blockExitTriangle) {
          if (Array.isArray(act.buttons) && act.buttons.indexOf("triangle") >= 0) {
            if (act.tag === "opt_a_drive_pass") {
              act.tag = "opt_a_block_bailout";
            }
          }
          act.buttons = [];
        } else {
          act.allowUnmaskedNegSample = true;
        }
        if (!isEmergency && o.highSpeedSteerClamp && egoInfo.hasEgoField && egoInfo.egoSpeed > liveCfg.egoHighSpeedThresh) {
          const lxCap = capHighSpeedLx(egoInfo.egoSpeed, liveCfg.egoHighSpeedThresh);
          if (Math.abs(act.lx) > lxCap) {
            act.lx = clamp(act.lx, -lxCap, lxCap);
            if (act.tag === "opt_a_drive_pass" || act.tag === "opt_a_block_bailout") {
              act.tag = "opt_a_highspeed_steer";
            }
          }
        }
        return act;
      }

      const proxC = clamp((0.34 - uC) / 0.24, 0.0, 1.0);
      const proxSide = clamp((0.24 - Math.min(uL, uR)) / 0.18, 0.0, 1.0);
      const closeC = clamp(vEma[1] / 0.55, 0.0, 1.0);
      const closeSide = clamp(Math.max(vEma[0], vEma[2]) / 0.65, 0.0, 1.0);
      const oodS = clamp((0.55 - ood) / 0.35, 0.0, 1.0);
      const crashCutS = crashLatchSec > 0.0 ? 0.65 : 0.0;
      const optARisk = driveGate * clamp(
        0.85 * proxC + 0.50 * proxSide + 0.38 * closeC + 0.25 * closeSide + 0.45 * oodS + crashCutS,
        0.0,
        1.0
      );

      const lrDiff = uR - uL;
      const steerOpen = C
        ? C.computeOpenSteer(uL, uR, ml.lx)
        : (Math.abs(lrDiff) >= 0.04 ? clamp(lrDiff * 1.8, -0.85, 0.85) : clamp(Number(ml.lx) || (uR >= uL ? 0.45 : -0.45), -0.85, 0.85));

      const shieldHit =
        (optARisk >= o.riskTrigger && (uC < o.closeCenterUC || Math.min(uL, uR) < o.closeSideU || crashLatchSec > 0.0)) ||
        uC < o.hardCenterUC;
      const isStationaryPulloutHit = shieldHit && (motion < o.pulloutMotionMax && crashLatchSec <= 0.0 && uC >= 0.12);

      // Active reverse unstuck takes priority over stationary pullout creep (never let forward creep cancel reverse!)
      if (egoUnstuckLeftSec > 0.0 && (!shieldHit || isStationaryPulloutHit)) {
        egoUnstuckLeftSec -= dt;
        if (egoUnstuckLeftSec <= 0.0) {
          egoUnstuckLeftSec = 0.0;
          egoUnstuckCooldownSec = o.egoUnstuckCooldownSec;
          wallWedgeTimer = 0.0;
        }
        yield finalizeDriveAction(copyML(ml, {
          lx: egoUnstuckSteer,
          r2: 0.0,
          l2: 0.85,
          tag: "opt_a_ego_stuck_rev",
        }), true);
        continue;
      }

      // Branch 2: Upper-Hood collision shield / crash-cut latch
      if (shieldHit) {
        egoStuckTimer = 0.0;
        if (isStationaryPulloutHit) {
          const pullR2 = clamp(Math.max(Number(ml.r2) || 0.0, o.pulloutR2Min), o.pulloutR2Min, o.pulloutR2Max);
          const k3OffPull = Boolean(ctx.flags && ctx.flags.k3NeedsHotwire && !obs.engineRunning);
          const deadIgnPull = !obs.engineRunning && motion <= 0.001 && egoInfo.egoSpeed <= 0.01;
          if (o.egoStuckRecovery && !k3OffPull && !deadIgnPull && egoUnstuckCooldownSec <= 0.0 && pullR2 >= o.wallWedgeR2Thresh && motion < o.wallWedgeMotionMax) {
            wallWedgeTimer += dt;
            if (wallWedgeTimer >= o.wallWedgeSec) {
              wallWedgeTimer = 0.0;
              egoUnstuckSteer = C
                ? C.computeAwayFromCloserHoodSteer(uL, uR, obs.corridorDepth9, (unstuckCount % 2 === 0) ? -1 : 1)
                : (Math.abs(uR - uL) >= 0.04 ? (uR > uL ? -0.75 : 0.75) : ((unstuckCount % 2 === 0) ? -0.75 : 0.75));
              unstuckCount++;
              egoUnstuckLeftSec = Math.max(0.0, o.egoUnstuckSec - dt);
              if (egoUnstuckLeftSec <= 0.0) egoUnstuckCooldownSec = o.egoUnstuckCooldownSec;
              yield finalizeDriveAction(copyML(ml, {
                lx: egoUnstuckSteer,
                r2: 0.0,
                l2: 0.85,
                tag: "opt_a_ego_stuck_rev",
              }), true);
              continue;
            }
          } else {
            wallWedgeTimer = 0.0;
          }
          yield finalizeDriveAction(copyML(ml, {
            lx: steerOpen,
            r2: pullR2,
            l2: 0.0,
            tag: "opt_a_pullout_creep",
          }), true);
        } else {
          wallWedgeTimer = 0.0;
          yield finalizeDriveAction(copyML(ml, {
            lx: steerOpen,
            r2: 0.0,
            l2: Math.max(Number(ml.l2) || 0.0, o.brakeL2Min),
            tag: crashLatchSec > 0.0 ? "opt_a_crash_cut_brake" : "opt_a_upper_hood_brake",
          }), true);
        }
        continue;
      }

      // Stationary passenger-seat check: strictly s1 === "in_vehicle" (never during crashGrace or crashLatch) && motion < 1.5
      const canProbeSeat = C
        ? C.canProbeSwitchSeat(obs, motion, switchSeatProbeCooldownSec, crashLatchSec > 0.0 || egoUnstuckLeftSec > 0.0)
        : (s1 === "in_vehicle" && crashLatchSec <= 0.0 && egoUnstuckLeftSec <= 0.0 && motion < 1.5 && switchSeatProbeCooldownSec <= 0.0 && typeof detectSwitchSeatPrompt === "function");
      if (canProbeSeat) {
        switchSeatProbeCooldownSec = 0.45;
        if (detectSwitchSeatPrompt(ctx, obs)) {
          egoStuckTimer = 0.0;
          wallWedgeTimer = 0.0;
          egoUnstuckLeftSec = 0.0;
          yield* ctx.call("switch_seat", { skipInitialCheck: true });
          causalVehicleLatched = true;
          egoStuckTimer = 0.0;
          wallWedgeTimer = 0.0;
          egoUnstuckLeftSec = 0.0;
          switchSeatProbeCooldownSec = 1.5;
          continue;
        }
      }

      const k3EngineOff = Boolean(ctx.flags && ctx.flags.k3NeedsHotwire && !obs.engineRunning);
      if (k3EngineOff) {
        egoStuckTimer = 0.0;
        wallWedgeTimer = 0.0;
        egoUnstuckLeftSec = 0.0;
        yield finalizeDriveAction(copyML(ml, { tag: "opt_a_k3_engine_off" }), false);
        continue;
      }

      // Compute candidate normal driving action first so stuck check uses actual commanded act.r2 / act.l2
      const mlR2 = Number(ml.r2) || 0.0;
      const mlL2 = Number(ml.l2) || 0.0;
      const mlLX = Number(ml.lx) || 0.0;
      const hasCorridorInputs = C ? C.hasActiveCorridorSensors(obs) : false;
      const fullCorridorNow = Boolean(C) && (forceCorridorSF || (liveCfg.fullCorridorSF && (hasCorridorInputs || liveCfg.hasExplicitTakeoverCfg)));
      const lowConfCorridorSF =
        Boolean(C) &&
        !liveCfg.corridorTakeoverDisabled &&
        (hasCorridorInputs || liveCfg.hasExplicitTakeoverCfg) &&
        (actConf < liveCfg.takeoverActConf || ood < liveCfg.takeoverOodConf);
      const willCorridorTakeover = fullCorridorNow || lowConfCorridorSF;

      let candidateAct;
      if (willCorridorTakeover) {
        const cAct = C.computeCorridorSteerAndThrottle(
          obs, uL, uC, uR, liveCfg.corridorParams, egoInfo.egoSpeed, egoInfo.hasEgoField, capHighSpeedLx
        );
        candidateAct = Object.assign({}, cAct, { tag: "corridor_sf_drive" });
      } else if (
        s1 === "in_vehicle" &&
        uC >= 0.34 &&
        ((uL < o.sideKeepoutU && uR >= 0.55) || (uR < o.sideKeepoutU && uL >= 0.55))
      ) {
        const pushDir = (uL < uR) ? 1.0 : -1.0;
        candidateAct = copyML(ml, {
          lx: clamp(mlLX * 0.4 + pushDir * 0.55, -0.80, 0.80),
          r2: Math.min(mlR2, 0.52),
          tag: "opt_a_side_keepout",
        });
      } else if (
        s1 === "in_vehicle" &&
        String(ml.tag || "") === "CORRIDOR_CRASH_REVERSE" &&
        Math.min(uL, uC, uR) >= 0.68 &&
        optARisk < 0.25 &&
        motion < 4.0
      ) {
        candidateAct = copyML(ml, {
          lx: clamp(lrDiff * 1.2, -0.35, 0.35),
          r2: 0.55,
          l2: 0.0,
          tag: "opt_a_drop_false_reverse",
        });
      } else if (
        s1 === "in_vehicle" &&
        uC >= o.openRoadUC &&
        Math.min(uL, uR) >= o.openRoadSideU &&
        optARisk < o.openRoadMaxRisk &&
        Math.abs(mlLX) < o.straightSteerMax &&
        mlL2 > o.phantomL2Min
      ) {
        candidateAct = copyML(ml, {
          l2: 0.0,
          r2: Math.max(mlR2, o.cruiseRestoreR2),
          tag: "opt_a_drop_phantom_l2",
        });
      } else if (
        !(hasCorridorInputs || liveCfg.hasExplicitTakeoverCfg) &&
        !liveCfg.corridorTakeoverDisabled &&
        (ood < o.oodCautionThresh || (actConf < o.actConfCautionThresh && ood < 0.72))
      ) {
        candidateAct = copyML(ml, {
          r2: mlR2 * o.oodThrottleScale,
          tag: "opt_a_ood_caution",
        });
      } else {
        candidateAct = copyML(ml, { tag: "opt_a_drive_pass" });
      }

      // Branch 2.3: strict V3.3 egoSpeed stuck check (ONLY when commanded candidateAct.r2 >= 0.50 && motion < 1.2)
      const egoStuckCond = o.egoStuckRecovery && (C
        ? C.isEgoStuckFrame({
          inDriving: driveGate > 0.0,
          isV33Active: egoInfo.isV33Active,
          cooldownSec: egoUnstuckCooldownSec,
          k3EngineOff: k3EngineOff,
          cmdR2: candidateAct.r2,
          cmdL2: candidateAct.l2,
          r2Thresh: o.egoStuckR2Thresh,
          motion: motion,
          motionMax: o.egoStuckMotionMax,
          egoSpeed: egoInfo.egoSpeed,
          speedMax: o.egoStuckSpeedMax,
        })
        : (driveGate > 0.0 && egoInfo.isV33Active && egoUnstuckCooldownSec <= 0.0 &&
           candidateAct.l2 < 0.20 && candidateAct.r2 >= o.egoStuckR2Thresh &&
           motion < o.egoStuckMotionMax && egoInfo.egoSpeed < o.egoStuckSpeedMax));

      if (egoStuckCond) {
        egoStuckTimer += dt;
        if (egoStuckTimer >= o.egoStuckSec) {
          egoStuckTimer = 0.0;
          wallWedgeTimer = 0.0;
          egoUnstuckSteer = C && typeof C.computeAwayFromCloserHoodSteer === "function"
            ? C.computeAwayFromCloserHoodSteer(uL, uR, obs.corridorDepth9, -1)
            : -steerOpen;
          egoUnstuckLeftSec = Math.max(0.0, o.egoUnstuckSec - dt);
          if (egoUnstuckLeftSec <= 0.0) {
            egoUnstuckCooldownSec = o.egoUnstuckCooldownSec;
          }
          yield finalizeDriveAction(copyML(ml, {
            lx: egoUnstuckSteer,
            r2: 0.0,
            l2: 0.85,
            tag: "opt_a_ego_stuck_rev",
          }), true);
          continue;
        }
      } else {
        egoStuckTimer = 0.0;
      }

      // Branch 2.4: Zero-Motion Wall-Wedge Reverse (even if passing traffic inflates egoSpeed > 0.05 or close depth lowers cmdR2 < 0.50!)
      const wallWedgeCond = o.egoStuckRecovery && (C
        ? C.isWallWedgeFrame({
          inDriving: driveGate > 0.0,
          cooldownSec: egoUnstuckCooldownSec,
          k3EngineOff: k3EngineOff,
          engineRunning: Boolean(obs.engineRunning),
          egoSpeed: egoInfo.egoSpeed,
          cmdR2: candidateAct.r2,
          cmdL2: candidateAct.l2,
          r2Thresh: o.wallWedgeR2Thresh,
          motion: motion,
          motionMax: o.wallWedgeMotionMax,
        })
        : (driveGate > 0.0 && egoUnstuckCooldownSec <= 0.0 && !k3EngineOff &&
           !(!obs.engineRunning && motion <= 0.001 && egoInfo.egoSpeed <= 0.01) &&
           candidateAct.l2 < 0.20 && candidateAct.r2 >= o.wallWedgeR2Thresh &&
           motion < o.wallWedgeMotionMax));
      if (wallWedgeCond) {
        wallWedgeTimer += dt;
        if (wallWedgeTimer >= o.wallWedgeSec) {
          wallWedgeTimer = 0.0;
          egoStuckTimer = 0.0;
          egoUnstuckSteer = C
            ? C.computeAwayFromCloserHoodSteer(uL, uR, obs.corridorDepth9, (unstuckCount % 2 === 0) ? -1 : 1)
            : (Math.abs(uR - uL) >= 0.04 ? (uR > uL ? -0.75 : 0.75) : ((unstuckCount % 2 === 0) ? -0.75 : 0.75));
          unstuckCount++;
          egoUnstuckLeftSec = Math.max(0.0, o.egoUnstuckSec - dt);
          if (egoUnstuckLeftSec <= 0.0) {
            egoUnstuckCooldownSec = o.egoUnstuckCooldownSec;
          }
          yield finalizeDriveAction(copyML(ml, {
            lx: egoUnstuckSteer,
            r2: 0.0,
            l2: 0.85,
            tag: "opt_a_ego_stuck_rev",
          }), true);
          continue;
        }
      } else {
        wallWedgeTimer = 0.0;
      }

      yield finalizeDriveAction(candidateAct, false);
    }
  }

  if (typeof registerSkill === "function") {
    registerSkill("opt_a_driving_shield", opt_a_driving_shield);
  }
})();
