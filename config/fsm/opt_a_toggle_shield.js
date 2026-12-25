// opt_a_toggle_shield.js — Toggleable Option A driving safety shield for Minimal Core v0.1
// Delegates shared 3-in-1 corridor fusion, egoSpeed stuck predicate, high-speed steer cap & switch-seat gating
// to globalThis.__FSM_DRIVING_CORE__ (defined in rule_toggles.js).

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

  function core() {
    return globalThis.__FSM_DRIVING_CORE__;
  }

  function clamp(v, lo, hi) {
    return v < lo ? lo : (v > hi ? hi : v);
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
    const C = core();
    const c = cfg && typeof cfg === "object" ? cfg : {};
    const toggles = getToggles(c);
    const allDrivingOff = !anyDrivingToggleOn(toggles);
    const durationSec = Math.max(Number(c.durationSec) || 28.0, 0.1);
    const exitOnStateChange = Boolean(c.exitOnStateChange);
    const exitOnFootFrames = Math.max(0, Math.floor(Number(c.exitOnFootFrames) || 0));
    const exitOnFootSec = c.exitOnFootSec !== undefined ? Math.max(0, Number(c.exitOnFootSec) || 0) : 0;
    const exitOnK3 = Boolean(c.exitOnK3);
    const bumperStuckMotionThresh = c.bumperStuckMotionThresh !== undefined ? Number(c.bumperStuckMotionThresh) : 3.0;
    const bumperStuckBlockedSec = c.bumperStuckBlockedSec !== undefined ? Number(c.bumperStuckBlockedSec) : 1.8;
    const bumperStuckSec = c.bumperStuckSec !== undefined ? Number(c.bumperStuckSec) : 2.5;
    const bumperUnstuckSec = c.bumperUnstuckSec !== undefined ? Number(c.bumperUnstuckSec) : 1.6;
    const bumperUnstuckCooldownSec = c.bumperUnstuckCooldownSec !== undefined ? Number(c.bumperUnstuckCooldownSec) : 1.2;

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
    const egoStuckSpeedMax = c.egoStuckSpeedMax !== undefined ? Number(c.egoStuckSpeedMax) : 0.24;
    const egoStuckMotionMax = c.egoStuckMotionMax !== undefined ? Number(c.egoStuckMotionMax) : 1.2;
    const egoStuckR2Thresh = c.egoStuckR2Thresh !== undefined ? Number(c.egoStuckR2Thresh) : 0.50;
    const egoStuckSec = c.egoStuckSec !== undefined ? Number(c.egoStuckSec) : 2.0;
    const egoUnstuckSec = c.egoUnstuckSec !== undefined ? Number(c.egoUnstuckSec) : 1.6;
    const egoUnstuckCooldownCfg = c.egoUnstuckCooldownSec !== undefined ? Number(c.egoUnstuckCooldownSec) : 1.2;
    const wallWedgeR2Thresh = c.wallWedgeR2Thresh !== undefined ? Number(c.wallWedgeR2Thresh) : 0.18;
    const wallWedgeMotionMax = c.wallWedgeMotionMax !== undefined ? Number(c.wallWedgeMotionMax) : 0.35;
    const wallWedgeSec = c.wallWedgeSec !== undefined ? Number(c.wallWedgeSec) : 1.5;

    const corridorDefaults = {
      takeoverActConf: c.takeoverActConf !== undefined ? Number(c.takeoverActConf) : 1.01,
      takeoverOodConf: c.takeoverOodConf !== undefined ? Number(c.takeoverOodConf) : 1.01,
      wRoad: c.wRoad !== undefined ? Number(c.wRoad) : 0.40,
      wNav: c.wNav !== undefined ? Number(c.wNav) : 0.40,
      wCenter: c.wCenter !== undefined ? Number(c.wCenter) : 0.20,
      wRoadNoNav: c.wRoadNoNav !== undefined ? Number(c.wRoadNoNav) : 0.60,
      wCenterNoNav: c.wCenterNoNav !== undefined ? Number(c.wCenterNoNav) : 0.40,
      corridorCruiseR2: c.corridorCruiseR2 !== undefined ? Number(c.corridorCruiseR2) : 0.65,
      corridorSteerGain: c.corridorSteerGain !== undefined ? Number(c.corridorSteerGain) : 0.85,
      maxSteer: c.maxSteer !== undefined ? Number(c.maxSteer) : 0.85,
      minBinClearance: c.minBinClearance !== undefined ? Number(c.minBinClearance) : 0.35,
      hoodNearThresh: c.hoodNearThresh !== undefined ? Number(c.hoodNearThresh) : 0.56,
      egoHighSpeedThresh: c.egoHighSpeedThresh !== undefined ? Number(c.egoHighSpeedThresh) : highSpeedSteerThresh,
    };

    function capHighSpeedLx(spd, thresh) {
      const th = thresh !== undefined ? thresh : highSpeedSteerThresh;
      return C.computeHighSpeedLxCap(spd, th, highSpeedSteerTightenAt, highSpeedMaxLx, highSpeedMinLx);
    }

    let elapsed = 0;
    let sawK3 = false;
    let interventions = 0;
    let nonVehicleStreak = 0;
    let nonVehicleSec = Math.max(0, Number(c.initialNonVehicleSec) || 0);
    let inVehicleConfirmSec = 0;
    let everInVehicle = false;
    let causalVehicleLatched = Boolean(c.causalVehicleLatch || c.assumeInVehicle);
    const latchedExitOnFootSec = Math.max(exitOnFootSec, 3.5);
    let stuckThrottleSec = 0;
    let unstuckLeftSec = 0;
    let unstuckCooldownSec = 0;
    let unstuckSteer = -0.75;
    let unstuckCount = 0;
    let everPositiveEgoSpeed = false;
    let egoStuckTimer = 0;
    let wallWedgeTimer = 0;
    let egoUnstuckLeftSec = 0;
    let egoUnstuckCooldownSec = 0;
    let egoUnstuckSteer = 0.45;
    let switchSeatProbeCooldownSec = 0;

    while (elapsed < durationSec) {
      const obs = ctx.obs || {};
      const dt = C.safeDt(obs);
      const forceCorridorSF = Boolean(ctx.flags && ctx.flags.forceCorridorSF);
      const liveCfg = C.readCorridorLiveConfig("opt_a_toggle_shield", corridorDefaults, c, forceCorridorSF);

      if (ctx.flags && ctx.flags.k3NeedsHotwire) {
        sawK3 = true;
        if (exitOnK3) {
          return {
            ok: true,
            reason: "k3_needs_hotwire",
            needsHotwire: true,
            causalVehicleLatched: causalVehicleLatched,
            interventions: interventions,
            elapsed: elapsed,
          };
        }
      }

      const gpsActiveNow = Boolean(obs.gpsDetected) || (Number(obs.minimapGpsConf) || 0) >= 0.35;
      const effectiveInVeh = obs.s1 === "in_vehicle" || (obs.s1 !== "menu" && gpsActiveNow);
      if (gpsActiveNow) {
        causalVehicleLatched = true;
      }
      if (effectiveInVeh) {
        everInVehicle = true;
        inVehicleConfirmSec += dt;
        if (nonVehicleSec < 0.40 || inVehicleConfirmSec >= 0.25 || Boolean(obs.engineRunning) || gpsActiveNow) {
          nonVehicleStreak = 0;
          nonVehicleSec = 0;
        } else {
          // Decay rather than hard-zero on a single 1-frame S1 in_vehicle roof-reflection blip while on foot
          nonVehicleSec = Math.max(0, nonVehicleSec - dt * 2.0);
        }
      } else {
        inVehicleConfirmSec = 0;
        nonVehicleStreak++;
        nonVehicleSec += dt;
      }

      if (exitOnStateChange) {
        if (effectiveInVeh) {
          // stay in driving slice (GTA VI only draws minimap GPS route line when seated inside a vehicle!)
        } else if (obs.s1 === "menu") {
          return {
            ok: true,
            reason: "state_changed:menu",
            s1: obs.s1,
            needsHotwire: sawK3,
            causalVehicleLatched: causalVehicleLatched,
            interventions: interventions,
            elapsed: elapsed,
          };
        } else if (causalVehicleLatched) {
          // Causal Vehicle Latch: dark-overpass s1="on_foot" flickers MUST persist >= 3.5s with gpsDetected === false before exiting driving!
          if (!gpsActiveNow && (nonVehicleSec + 1e-6) >= latchedExitOnFootSec) {
            causalVehicleLatched = false;
            return {
              ok: true,
              reason: "state_changed:" + String(obs.s1 || "unknown"),
              s1: obs.s1,
              needsHotwire: sawK3,
              causalVehicleLatched: false,
              interventions: interventions,
              elapsed: elapsed,
            };
          }
        } else if (
          (exitOnFootFrames <= 0 && exitOnFootSec <= 0) ||
          (exitOnFootFrames > 0 && nonVehicleStreak >= exitOnFootFrames) ||
          (exitOnFootSec > 0 && (nonVehicleSec + 1e-6) >= exitOnFootSec)
        ) {
          return {
            ok: true,
            reason: "state_changed:" + String(obs.s1 || "unknown"),
            s1: obs.s1,
            needsHotwire: sawK3,
            causalVehicleLatched: false,
            interventions: interventions,
            elapsed: elapsed,
          };
        }
      }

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
      const egoInfo = C.detectV33EgoSpeed(obs, everPositiveEgoSpeed);
      everPositiveEgoSpeed = egoInfo.everPositiveEgoSpeed;

      const act = copyMlAct(obs.mlAct);
      const rawR2 = act.r2;
      const rawL2 = act.l2;
      const steerOpen = C.computeOpenSteer(uL, uR, act.lx);
      let activeTag = null;
      let shadowTag = null;
      let emergencyShieldActive = false;

      // Rule A: crashCutBrake
      if (rawDiff > 35.0) {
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

      // Rule B: upperHoodShield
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

      const flickerDebounceCap = exitOnFootFrames > 0 ? exitOnFootFrames : 30;
      const inDrivingContext =
        (Boolean(c.assumeInVehicle) && obs.s1 !== "menu") ||
        effectiveInVeh ||
        (causalVehicleLatched && obs.s1 !== "menu" && nonVehicleSec < latchedExitOnFootSec) ||
        (everInVehicle && obs.s1 !== "menu" && (
          nonVehicleStreak < flickerDebounceCap ||
          (exitOnFootSec > 0 && nonVehicleSec < exitOnFootSec)
        ));

      // Strict △ door prompt lock on foot outside driving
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

      // Stationary passenger-seat check: strictly obs.s1 === "in_vehicle" && motion < 1.5 (never during flicker/crash or while moving)
      if (switchSeatProbeCooldownSec > 0) {
        switchSeatProbeCooldownSec = Math.max(0, switchSeatProbeCooldownSec - dt);
      }
      if (C.canProbeSwitchSeat(obs, motion, switchSeatProbeCooldownSec, emergencyShieldActive || egoUnstuckLeftSec > 0 || unstuckLeftSec > 0)) {
        switchSeatProbeCooldownSec = 0.45;
        if (detectSwitchSeatPrompt(ctx, obs)) {
          egoStuckTimer = 0;
          wallWedgeTimer = 0;
          egoUnstuckLeftSec = 0;
          stuckThrottleSec = 0;
          unstuckLeftSec = 0;
          yield* ctx.call("switch_seat", { skipInitialCheck: true });
          causalVehicleLatched = true;
          egoStuckTimer = 0;
          wallWedgeTimer = 0;
          egoUnstuckLeftSec = 0;
          stuckThrottleSec = 0;
          unstuckLeftSec = 0;
          switchSeatProbeCooldownSec = 1.5;
          elapsed += dt;
          continue;
        }
      }

      // Active V3.3 / Wall-Wedge reverse unstuck maneuver (never cancelled by stationary upper_hood_pullout)
      const activeIsStationaryPullout = activeTag === "pos:upper_hood_pullout";
      if (egoUnstuckCooldownSec > 0) {
        egoUnstuckCooldownSec = Math.max(0, egoUnstuckCooldownSec - dt);
      }
      if (egoUnstuckLeftSec > 0) {
        if (!inDrivingContext) {
          egoUnstuckLeftSec = 0;
          egoStuckTimer = 0;
          wallWedgeTimer = 0;
        } else if (!activeTag || activeIsStationaryPullout) {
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
            wallWedgeTimer = 0;
          }
        }
      }

      // Active fallback bumper-unstuck reverse maneuver (never cancelled by stationary upper_hood_pullout)
      if (unstuckCooldownSec > 0) {
        unstuckCooldownSec = Math.max(0, unstuckCooldownSec - dt);
      }
      if (unstuckLeftSec > 0) {
        if (!inDrivingContext) {
          unstuckLeftSec = 0;
          stuckThrottleSec = 0;
          wallWedgeTimer = 0;
        } else if (!activeTag || activeIsStationaryPullout) {
          act.l2 = 0.85;
          act.r2 = 0;
          act.lx = unstuckSteer;
          activeTag = makeTag("bumper_unstuck", toggles, true);
          emergencyShieldActive = true;
          unstuckLeftSec -= dt;
          if (unstuckLeftSec <= 0) {
            unstuckLeftSec = 0;
            unstuckCooldownSec = bumperUnstuckCooldownSec;
            wallWedgeTimer = 0;
          }
        }
      }

      const k3EngineOff = Boolean(ctx.flags && ctx.flags.k3NeedsHotwire && !obs.engineRunning);

      // Normal cruise / 3-in-1 Corridor SF / stuck recovery
      if (!activeTag) {
        let oodIntervened = false;
        const hasCorridorInputs = C.hasActiveCorridorSensors(obs);
        const fullCorridorNow = Boolean(
          forceCorridorSF ||
          (liveCfg.fullCorridorSF && (hasCorridorInputs || liveCfg.hasExplicitTakeoverCfg))
        );
        const lowConfCorridorCond =
          !liveCfg.corridorTakeoverDisabled &&
          (hasCorridorInputs || liveCfg.hasExplicitTakeoverCfg) &&
          (actConf < liveCfg.takeoverActConf || oodConf < liveCfg.takeoverOodConf);

        let corridorTookOver = false;
        if (inDrivingContext && !k3EngineOff && fullCorridorNow) {
          const cAct = C.computeCorridorSteerAndThrottle(
            obs, uL, uC, uR, liveCfg.corridorParams, egoInfo.egoSpeed, egoInfo.hasEgoField, capHighSpeedLx
          );
          Object.assign(act, cAct);
          activeTag = makeTag("corridor_sf_drive", toggles, true);
          corridorTookOver = true;
        } else if (inDrivingContext && !k3EngineOff && lowConfCorridorCond) {
          if (toggles.oodCaution) {
            const cAct = C.computeCorridorSteerAndThrottle(
              obs, uL, uC, uR, liveCfg.corridorParams, egoInfo.egoSpeed, egoInfo.hasEgoField, capHighSpeedLx
            );
            Object.assign(act, cAct);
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

          // Rule D: legacy OOD caution slowdown when corridor sensors & overrides are absent
          if (!(hasCorridorInputs || liveCfg.hasExplicitTakeoverCfg) && !liveCfg.corridorTakeoverDisabled) {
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

          // Rule E: throttleFloor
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

        // Rule G0 (V3.3): strict egoSpeed stuck recovery (ONLY when commanded act.r2 >= 0.50 && act.l2 < 0.20 && motion < 1.2)
        const egoStuckCond = C.isEgoStuckFrame({
          inDriving: inDrivingContext,
          isV33Active: egoInfo.isV33Active,
          cooldownSec: egoUnstuckCooldownSec,
          k3EngineOff: k3EngineOff,
          cmdR2: act.r2,
          cmdL2: act.l2,
          r2Thresh: egoStuckR2Thresh,
          motion: motion,
          motionMax: egoStuckMotionMax,
          egoSpeed: egoInfo.egoSpeed,
          speedMax: egoStuckSpeedMax,
        });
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
              wallWedgeTimer = 0;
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

        // Rule G: bumperUnstuck (V3.0 fallback ONLY when V3.3 egoStuckRecovery is not active — prevents false reverse at motion 1.2..3.0!)
        const useLegacyBumperFallback = !(egoInfo.isV33Active && egoStuckRecoveryOn);
        const pinnedThrottle =
          useLegacyBumperFallback &&
          !egoStuckCond &&
          inDrivingContext &&
          unstuckCooldownSec <= 0 &&
          egoUnstuckCooldownSec <= 0 &&
          act.l2 < 0.2 &&
          act.r2 > 0.2 &&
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
              wallWedgeTimer = 0;
              act.l2 = 0.85;
              act.r2 = 0;
              act.lx = unstuckSteer;
              activeTag = makeTag("bumper_unstuck", toggles, true);
              emergencyShieldActive = true;
            } else if (!shadowTag) {
              shadowTag = makeTag("bumper_unstuck", toggles, false);
            }
          }
        } else if (!useLegacyBumperFallback || motion >= bumperStuckMotionThresh || !inDrivingContext || act.l2 >= 0.2 || act.r2 <= 0.2) {
          stuckThrottleSec = 0;
        }
      } else {
        egoStuckTimer = 0;
        if (motion >= bumperStuckMotionThresh || !inDrivingContext) {
          stuckThrottleSec = 0;
        }
      }

      // Rule G1: Zero-Motion Wall-Wedge Reverse (triggers even if passing traffic inflates egoSpeed > 0.05,
      // even if close pillar lowers corridor cmdR2 below 0.50, and even if stationary upper_hood_pullout is pushing into a pillar!)
      const isActiveReverseNow = activeTag === "pos:ego_stuck_rev" || activeTag === "pos:bumper_unstuck";
      const wallWedgeCond = !isActiveReverseNow && C.isWallWedgeFrame({
        inDriving: inDrivingContext,
        cooldownSec: Math.max(egoUnstuckCooldownSec, unstuckCooldownSec),
        k3EngineOff: k3EngineOff,
        engineRunning: Boolean(obs.engineRunning),
        egoSpeed: egoInfo.egoSpeed,
        cmdR2: act.r2,
        cmdL2: act.l2,
        r2Thresh: wallWedgeR2Thresh,
        motion: motion,
        motionMax: wallWedgeMotionMax,
      });
      if (wallWedgeCond) {
        wallWedgeTimer += dt;
        if (wallWedgeTimer >= wallWedgeSec) {
          if (egoStuckRecoveryOn || toggles.bumperUnstuck) {
            const awaySteer = C.computeAwayFromCloserHoodSteer(
              uL, uR, obs.corridorDepth9, (unstuckCount % 2 === 0) ? -1 : 1
            );
            unstuckCount++;
            wallWedgeTimer = 0;
            egoStuckTimer = 0;
            stuckThrottleSec = 0;
            if (egoInfo.isV33Active && egoStuckRecoveryOn) {
              egoUnstuckSteer = awaySteer;
              egoUnstuckLeftSec = Math.max(0, egoUnstuckSec - dt);
              if (egoUnstuckLeftSec <= 0) egoUnstuckCooldownSec = egoUnstuckCooldownCfg;
              activeTag = makeTag("ego_stuck_rev", toggles, true);
            } else {
              unstuckSteer = awaySteer;
              unstuckLeftSec = Math.max(0, bumperUnstuckSec - dt);
              if (unstuckLeftSec <= 0) unstuckCooldownSec = bumperUnstuckCooldownSec;
              activeTag = makeTag("bumper_unstuck", toggles, true);
            }
            act.l2 = 0.85;
            act.r2 = 0;
            act.lx = awaySteer;
            emergencyShieldActive = true;
          } else if (!shadowTag) {
            shadowTag = makeTag(egoInfo.isV33Active ? "ego_stuck_rev" : "bumper_unstuck", toggles, false);
          }
        }
      } else {
        wallWedgeTimer = 0;
      }

      // Rule H (V3.3): high-speed steering clamp
      if (!emergencyShieldActive && inDrivingContext && egoInfo.hasEgoField && egoInfo.egoSpeed > liveCfg.egoHighSpeedThresh) {
        const lxCap = capHighSpeedLx(egoInfo.egoSpeed, liveCfg.egoHighSpeedThresh);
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

      // Rule F: blockVehicleBailout & strict driving action-space lock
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
      causalVehicleLatched: causalVehicleLatched,
      nonVehicleSec: nonVehicleSec,
      interventions: interventions,
      elapsed: elapsed,
    };
  }

  if (typeof registerSkill === "function") {
    registerSkill("opt_a_toggle_shield", opt_a_toggle_shield);
  }
})();
