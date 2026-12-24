// steal_car.js — Composable car-theft skill for Minimal Core v0.1
// Phases:
//   1) steal_wake_cam (0.25s tap triangle + 1.2s wait, skippable via cfg.skipWake)
//   2) steal_hold_tri (1.35s hold triangle + 0.6s settle; skipped when cfg.preferBreakWindow)
//   3) qte_lockpick   (via ctx.call("qte_lockpick", ...), toggleable via toggles.doorLockpickQTE; 4.0s no-ring cap; skipped when cfg.preferBreakWindow)
//   3b) steal_break_window (when preferBreakWindow OR qte_lockpick exits timeout_no_ring/lockpick_timeout, gated by toggles.breakWindowFallback:
//       if coming from qte_lockpick, first tap circle 0.2s + 0.7s settle to exit any active (R) lockpick UI,
//       then hold square 1.4s + wait board 4.5s -> if still not seated, fast circle-mash hotwire QTE via k3_hotwire 5.0s)
//   4) steal_wait_seated (up to 4.5s wait for s1 === "in_vehicle" or seated motion confirmation)
//   5) steal_k3_hotwire  (if ctx.flags.k3NeedsHotwire && toggles.hotwireK3 -> fast circle mash + ignition sweep / r2 pulse)

(function () {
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
    return {
      doorLockpickQTE: off ? false : (t.doorLockpickQTE !== undefined ? Boolean(t.doorLockpickQTE) : true),
      breakWindowFallback: off ? false : (t.breakWindowFallback !== undefined ? Boolean(t.breakWindowFallback) : true),
      hotwireK3: off ? false : (t.hotwireK3 !== undefined ? Boolean(t.hotwireK3) : true),
    };
  }

  function makeTag(base, toggles, intervened) {
    if (typeof globalThis.tagWithSampleMode === "function") {
      return globalThis.tagWithSampleMode(base, toggles, intervened);
    }
    return (intervened ? "pos:" : "neg:") + base;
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

  function isSeated(obs) {
    if (!obs) return false;
    if (obs.s1 === "in_vehicle") return true;
    return Boolean(obs.engineRunning) && (Number(obs.motion) || 0) >= 0.5;
  }

  function* k3_hotwire(ctx, cfg) {
    const c = cfg && typeof cfg === "object" ? cfg : {};
    const toggles = getToggles(c);
    const durationSec = Math.min(Math.max(Number(c.hotwireSec) || 2.8, 0.5), 10.0);
    const circleOnSec = Math.max(Number(c.circleOnSec) || 0.08, 0.02);
    const circleOffSec = Math.max(Number(c.circleOffSec) || 0.06, 0.02);
    const circleCycleSec = circleOnSec + circleOffSec;
    const stopOnInVehicle = Boolean(c.stopOnInVehicle);

    if (!toggles.hotwireK3) {
      let elapsed = 0;
      const shadowSec = Math.min(Number(c.shadowHotwireSec) || 1.5, durationSec);
      const tag = makeTag("hotwire_k3", toggles, false);
      while (elapsed < shadowSec) {
        if (
          (stopOnInVehicle && ctx.obs.s1 === "in_vehicle") ||
          ctx.obs.engineRunning ||
          (!stopOnInVehicle && (Number(ctx.obs.motion) || 0) >= 0.8)
        ) {
          return { ok: true, reason: "hotwire_shadow_started", hotwired: false, bypassed: true, elapsed: elapsed };
        }
        yield copyMlAct(ctx.obs.mlAct, tag);
        elapsed += safeDt(ctx.obs);
      }
      return { ok: false, reason: "hotwire_shadow_bypass", hotwired: false, bypassed: true, elapsed: elapsed };
    }

    let elapsed = 0;
    let angle = 0;
    const sweepSec = Math.min(1.0, durationSec * 0.4);
    const tag = makeTag("steal_k3_hotwire", toggles, true);

    while (elapsed < durationSec) {
      const dt = safeDt(ctx.obs);
      if (stopOnInVehicle) {
        if (elapsed > 0.35 && (ctx.obs.s1 === "in_vehicle" || ctx.obs.engineRunning)) {
          return { ok: true, reason: "engine_started", hotwired: true, elapsed: elapsed };
        }
      } else if (elapsed > 0.25 && (ctx.obs.engineRunning || (Number(ctx.obs.motion) || 0) >= 0.8)) {
        return { ok: true, reason: "engine_started", hotwired: true, elapsed: elapsed };
      }

      // Interleave fast circle-mash QTE pulses (0.08s press / 0.06s release) for GTA VI hotwire ring
      const circleOn = (elapsed % circleCycleSec) < circleOnSec;
      const buttons = circleOn ? ["circle"] : [];

      if (elapsed < sweepSec) {
        angle += (240 * Math.PI / 180) * dt;
        yield {
          rx: Math.cos(angle),
          ry: Math.sin(angle),
          r2: 0.35,
          buttons: buttons,
          tag: tag,
        };
      } else {
        const pulsePhase = (elapsed - sweepSec) % 0.40;
        const pulseOn = pulsePhase < 0.25;
        yield {
          r2: pulseOn ? 0.75 : 0.0,
          buttons: buttons,
          tag: tag,
        };
      }
      elapsed += dt;
    }

    return {
      ok: true,
      reason: "hotwire_completed",
      hotwired: true,
      engineRunning: Boolean(ctx.obs.engineRunning),
      elapsed: elapsed,
    };
  }

  function* steal_car(ctx, cfg) {
    const c = cfg && typeof cfg === "object" ? cfg : {};
    const toggles = getToggles(c);
    const globalShadow =
      typeof globalThis.isGlobalShadowMode === "function"
        ? globalThis.isGlobalShadowMode(c)
        : !!(c.allOff || c.dryRun || c.mode === "shadow" || c.mode === "off");

    const o = Object.assign({
      skipWake: false,
      preferBreakWindow: false,
      wakeTapSec: 0.25,
      wakeWaitSec: 1.2,
      holdTriSec: 1.35,
      holdSettleSec: 0.6,
      lockpickWaitSec: 4.0,
      cancelLockpickTapSec: 0.2,
      cancelLockpickSettleSec: 0.7,
      breakWindowHoldSec: 1.4,
      breakWindowSettleSec: 4.5,
      breakWindowHotwireSec: 5.0,
      waitSeatedSec: 4.5,
      shadowLockpickSec: 3.0,
      hotwireSec: 2.8,
      forceHotwire: false,
      lockpick: {},
    }, c);

    // Global allOff / dryRun shadow mode: full passthrough without button injection
    if (globalShadow) {
      let elapsed = 0;
      while (elapsed < o.shadowLockpickSec) {
        if (isSeated(ctx.obs)) {
          return { ok: true, reason: "shadow_already_seated", bypassed: true, elapsed: elapsed };
        }
        yield copyMlAct(ctx.obs.mlAct, "neg:steal_car_shadow");
        elapsed += safeDt(ctx.obs);
      }
      return { ok: false, reason: "steal_car_shadow_bypass", bypassed: true, elapsed: elapsed };
    }

    // Phase 1: steal_wake_cam (0.25s tap triangle + 1.2s wait, skippable via cfg.skipWake)
    if (!o.skipWake && !isSeated(ctx.obs)) {
      let t = 0;
      while (t < o.wakeTapSec && !isSeated(ctx.obs)) {
        yield { buttons: ["triangle"], tag: "steal_wake_cam" };
        t += safeDt(ctx.obs);
      }
      t = 0;
      while (t < o.wakeWaitSec && !isSeated(ctx.obs)) {
        yield { tag: "steal_wake_cam_wait" };
        t += safeDt(ctx.obs);
      }
    }

    // Phase 2: steal_hold_tri (1.35s hold triangle to trigger door lockpick + 0.6s settle)
    // Skipped when preferBreakWindow === true (goes directly to □ 破窗 -> hotwire).
    const skipLockpickForBreakWindow = Boolean(o.preferBreakWindow && toggles.breakWindowFallback);
    if (!skipLockpickForBreakWindow && !isSeated(ctx.obs)) {
      let t = 0;
      while (t < o.holdTriSec && !isSeated(ctx.obs)) {
        yield { buttons: ["triangle"], tag: "steal_hold_tri" };
        t += safeDt(ctx.obs);
      }
      t = 0;
      while (t < o.holdSettleSec && !isSeated(ctx.obs)) {
        yield { tag: "steal_hold_tri_settle" };
        t += safeDt(ctx.obs);
      }
    }

    // Phase 3: qte_lockpick (active when doorLockpickQTE === true, shadow negative-sample mode when false)
    let lockpickRes = skipLockpickForBreakWindow
      ? { ok: false, reason: "skipped_prefer_break_window" }
      : { ok: true, reason: "skipped_already_seated" };
    if (!skipLockpickForBreakWindow && !isSeated(ctx.obs)) {
      if (toggles.doorLockpickQTE) {
        const lockpickCfg = Object.assign(
          { waitRingTimeoutSec: o.lockpickWaitSec },
          o.lockpick || {}
        );
        lockpickRes = yield* ctx.call("qte_lockpick", lockpickCfg);
      } else {
        let elapsed = 0;
        let maxScore = 0;
        const sig = globalThis.LOCKPICK_RING_SIG || null;
        const bypassTag = makeTag("door_lockpick_qte", toggles, false);
        while (elapsed < o.shadowLockpickSec && !isSeated(ctx.obs)) {
          if (sig && Array.isArray(sig.roi)) {
            const sc = Number(ctx.cv.match(sig.roi, sig)) || 0;
            if (sc > maxScore) maxScore = sc;
          }
          yield copyMlAct(ctx.obs.mlAct, bypassTag);
          elapsed += safeDt(ctx.obs);
        }
        lockpickRes = {
          ok: isSeated(ctx.obs),
          reason: isSeated(ctx.obs) ? "shadow_entered_vehicle" : "lockpick_shadow_bypass",
          bypassed: true,
          maxScore: maxScore,
          elapsed: elapsed,
        };
      }
    }

    // Phase 3b: steal_break_window (□ 破窗 fallback when preferBreakWindow OR qte_lockpick timed out)
    // IMPORTANT: When triggered after qte_lockpick timeout, tap circle (0.2s) + settle (0.7s) first
    // to exit any active (R) lockpick minigame UI back to the △/□ prompt before holding square!
    // Followed by fast circle-mash hotwire QTE (○) if boarding triggers hotwire before s1 === "in_vehicle".
    let brokeWindow = false;
    let breakWindowBypassed = false;
    let canceledLockpickUI = false;
    let breakWindowHotwireRes = null;
    const lockpickTimedOut = Boolean(
      lockpickRes &&
      !lockpickRes.ok &&
      !lockpickRes.bypassed &&
      (lockpickRes.reason === "timeout_no_ring" || lockpickRes.reason === "lockpick_timeout")
    );
    if (!isSeated(ctx.obs) && (skipLockpickForBreakWindow || lockpickTimedOut)) {
      if (toggles.breakWindowFallback) {
        if (lockpickTimedOut) {
          canceledLockpickUI = true;
          let tCancel = 0;
          while (tCancel < o.cancelLockpickTapSec && !isSeated(ctx.obs)) {
            yield { buttons: ["circle"], tag: "steal_cancel_lockpick" };
            tCancel += safeDt(ctx.obs);
          }
          tCancel = 0;
          while (tCancel < o.cancelLockpickSettleSec && !isSeated(ctx.obs)) {
            yield { tag: "steal_cancel_lockpick_settle" };
            tCancel += safeDt(ctx.obs);
          }
        }
        brokeWindow = true;
        let t = 0;
        while (t < o.breakWindowHoldSec && !isSeated(ctx.obs)) {
          yield { buttons: ["square"], tag: "steal_break_window" };
          t += safeDt(ctx.obs);
        }
        t = 0;
        while (t < o.breakWindowSettleSec && !isSeated(ctx.obs)) {
          yield { tag: "steal_break_window_settle" };
          t += safeDt(ctx.obs);
        }
        // Locked vehicles entered via □ 破窗 pop up a center ○ hotwire QTE ring prior to s1 === "in_vehicle"
        if (!isSeated(ctx.obs)) {
          breakWindowHotwireRes = yield* ctx.call("k3_hotwire", {
            toggles: toggles,
            hotwireSec: o.breakWindowHotwireSec,
            stopOnInVehicle: true,
          });
        }
      } else {
        breakWindowBypassed = true;
      }
    }

    // Phase 4: steal_wait_seated (up to 4.5s wait for s1 === "in_vehicle" or motion confirmation)
    let seated = isSeated(ctx.obs);
    if (!seated) {
      let waitSec = 0;
      let movingConfirmSec = 0;
      while (waitSec < o.waitSeatedSec) {
        if (isSeated(ctx.obs)) {
          seated = true;
          break;
        }
        if ((Number(ctx.obs.motion) || 0) >= 0.8 && ctx.obs.s1 !== "on_foot" && ctx.obs.s1 !== "menu") {
          movingConfirmSec += safeDt(ctx.obs);
          if (movingConfirmSec >= 0.5) {
            seated = true;
            break;
          }
        } else {
          movingConfirmSec = 0;
        }
        yield { tag: "steal_wait_seated" };
        waitSec += safeDt(ctx.obs);
      }
      if (!seated) seated = isSeated(ctx.obs);
    }

    if (!seated) {
      return {
        ok: false,
        reason: lockpickRes && lockpickRes.bypassed ? "lockpick_shadow_bypass" : "steal_not_seated",
        lockpick: lockpickRes,
        canceledLockpickUI: canceledLockpickUI,
        brokeWindow: brokeWindow,
        breakWindowBypassed: breakWindowBypassed,
        hotwired: Boolean(breakWindowHotwireRes && breakWindowHotwireRes.hotwired),
        hotwire: breakWindowHotwireRes,
      };
    }

    // Phase 5: steal_k3_hotwire (if ctx.flags.k3NeedsHotwire && toggles.hotwireK3)
    const needsK3 = Boolean((ctx.flags && ctx.flags.k3NeedsHotwire) || o.forceHotwire);
    if (needsK3) {
      const hwRes = yield* ctx.call("k3_hotwire", {
        toggles: toggles,
        hotwireSec: o.hotwireSec,
      });
      return {
        ok: true,
        reason: hwRes && hwRes.bypassed ? "car_stolen_k3_shadow" : "car_stolen",
        hotwired: Boolean((hwRes && hwRes.hotwired) || (breakWindowHotwireRes && breakWindowHotwireRes.hotwired)),
        canceledLockpickUI: canceledLockpickUI,
        brokeWindow: brokeWindow,
        hotwire: hwRes,
        lockpick: lockpickRes,
      };
    }

    return {
      ok: true,
      reason: "car_stolen",
      hotwired: Boolean(breakWindowHotwireRes && breakWindowHotwireRes.hotwired),
      canceledLockpickUI: canceledLockpickUI,
      brokeWindow: brokeWindow,
      hotwire: breakWindowHotwireRes,
      lockpick: lockpickRes,
    };
  }

  if (typeof registerSkill === "function") {
    registerSkill("k3_hotwire", k3_hotwire);
    registerSkill("steal_car", steal_car);
  }
})();
