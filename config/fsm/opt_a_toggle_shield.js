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

    while (elapsed < durationSec) {
      const obs = ctx.obs || {};
      const dt = safeDt(obs);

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
        yield copyMlAct(obs.mlAct, { tag: "neg:neural_passthrough" });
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

      const act = copyMlAct(obs.mlAct);
      const rawR2 = act.r2;
      const rawL2 = act.l2;
      let activeTag = null;
      let shadowTag = null;

      // Rule A: crashCutBrake
      const crashCutCond = rawDiff > 35.0;
      if (crashCutCond) {
        if (toggles.crashCutBrake) {
          act.l2 = 0.88;
          act.r2 = 0;
          act.lx = uR > uL ? 0.65 : -0.65;
          activeTag = makeTag("crash_cut_brake", toggles, true);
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
          unstuckLeftSec -= dt;
          if (unstuckLeftSec <= 0) {
            unstuckLeftSec = 0;
            unstuckCooldownSec = bumperUnstuckCooldownSec;
          }
        }
      }

      // Rules C, D, E (normal cruise / filter / caution rules when emergency A/B or unstuck did not take over)
      if (!activeTag) {
        let oodIntervened = false;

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

        // Rule D: oodCaution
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

        // Rule G: bumperUnstuck (Trial #24b/#25 fix — detects pinned bumper burning rubber with r2>0.2 & low motionEma,
        // even when tall van hood uC>=0.45 looks over a low parked car OR S1 flickers on_foot within debounce!
        // Require engineRunning || motion>=0.20 so a motionless dead engine (<0.15) still lets static_guards K3 hotwire trigger.)
        const pinnedThrottle =
          inDrivingContext &&
          unstuckCooldownSec <= 0 &&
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
            } else if (!shadowTag) {
              shadowTag = makeTag("bumper_unstuck", toggles, false);
            }
          }
        } else if (motion >= bumperStuckMotionThresh || !inDrivingContext || rawL2 >= 0.2) {
          stuckThrottleSec = 0;
        }
      } else if (motion >= bumperStuckMotionThresh || !inDrivingContext) {
        stuckThrottleSec = 0;
      }

      // Rule F: blockVehicleBailout (Trial #24b/#25 fix — strip "triangle" mid-drive so V3 never ejects Jason
      // out of a running vehicle, even when another rule like cruise_floor or ood_caution fires on the same frame!)
      if (inDrivingContext && Array.isArray(act.buttons) && act.buttons.indexOf("triangle") >= 0) {
        if (toggles.blockVehicleBailout) {
          act.buttons = act.buttons.filter(function (b) { return b !== "triangle"; });
          if (!activeTag) {
            activeTag = makeTag("block_bailout", toggles, true);
          }
        } else if (!shadowTag) {
          shadowTag = makeTag("block_bailout", toggles, false);
        }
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
