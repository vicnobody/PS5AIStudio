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
    return (dt > 0 && dt <= 0.25) ? dt : 1 / 60;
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

  function getLiveStealParams() {
    const ovRoot = globalThis.__FSM_OVERRIDES__;
    if (ovRoot && typeof ovRoot === "object" && ovRoot.nodeParams && typeof ovRoot.nodeParams === "object") {
      const p = ovRoot.nodeParams.steal_car;
      if (p && typeof p === "object") return p;
    }
    return null;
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
        yield Object.assign(copyMlAct(ctx.obs.mlAct, tag), { allowUnmaskedNegSample: true });
        elapsed += safeDt(ctx.obs);
      }
      return { ok: false, reason: "hotwire_shadow_bypass", hotwired: false, bypassed: true, elapsed: elapsed };
    }

    let elapsed = 0;
    const tag = makeTag("steal_k3_hotwire", toggles, true);

    while (elapsed < durationSec) {
      if (ctx.obs && ctx.obs.s1 === "menu") {
        return { ok: false, reason: "aborted_in_menu", hotwired: false, elapsed: elapsed };
      }
      const dt = safeDt(ctx.obs);
      if (stopOnInVehicle) {
        if (elapsed > 0.35 && (ctx.obs.s1 === "in_vehicle" || ctx.obs.engineRunning)) {
          return { ok: true, reason: "engine_started", hotwired: true, elapsed: elapsed };
        }
      } else if (elapsed > 0.25 && (ctx.obs.engineRunning || (Number(ctx.obs.motion) || 0) >= 0.8)) {
        return { ok: true, reason: "engine_started", hotwired: true, elapsed: elapsed };
      }

      // Strict circle-mash QTE pulses (default 0.08s press / 0.06s release = ~7.14 Hz, live-tunable via hotwireHz)
      // Hard action space lock: ONLY ["circle"] allowed, zero all sticks & triggers.
      const liveStealOv = getLiveStealParams();
      let liveCycleSec = circleCycleSec;
      let liveOnSec = circleOnSec;
      if (liveStealOv && liveStealOv.hotwireHz !== undefined && liveStealOv.hotwireHz !== null) {
        const hz = Number(liveStealOv.hotwireHz);
        if (Number.isFinite(hz) && hz > 0.2) {
          liveCycleSec = Math.min(Math.max(1.0 / hz, 0.04), 1.0);
          liveOnSec = liveCycleSec * (0.08 / 0.14);
        }
      }
      const circleOn = (elapsed % liveCycleSec) < liveOnSec;
      const buttons = circleOn ? ["circle"] : [];

      yield {
        lx: 0,
        ly: 0,
        rx: 0,
        ry: 0,
        r2: 0,
        l2: 0,
        buttons: buttons,
        stage: "qte_mash_circle",
        tag: tag,
      };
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
      breakWindowIgnitionRingSec: 3.0,
      breakWindowHotwireSec: 5.0,
      postLockpickBoardSec: 2.2,
      postLockpickHotwireSec: 3.2,
      breakWindowOnlyOnRing: false,
      forceBreakWindowHotwire: false,
      emptyAirWaitSeatedSec: 1.0,
      waitSeatedSec: 4.5,
      shadowLockpickSec: 3.0,
      hotwireSec: 2.8,
      forceHotwire: false,
      lockpick: {},
    }, c);

    if (ctx.obs && ctx.obs.s1 === "menu") {
      return { ok: false, reason: "aborted_in_menu", bypassed: false, elapsed: 0 };
    }

    // Global allOff / dryRun shadow mode: full passthrough without button injection
    if (globalShadow) {
      let elapsed = 0;
      while (elapsed < o.shadowLockpickSec) {
        if (isSeated(ctx.obs)) {
          return { ok: true, reason: "shadow_already_seated", bypassed: true, elapsed: elapsed };
        }
        yield Object.assign(copyMlAct(ctx.obs.mlAct, "neg:steal_car_shadow"), { allowUnmaskedNegSample: true });
        elapsed += safeDt(ctx.obs);
      }
      return { ok: false, reason: "steal_car_shadow_bypass", bypassed: true, elapsed: elapsed };
    }

    // Phase 1: steal_wake_cam (0.25s tap triangle + 1.2s wait; skipped via cfg.skipWake OR when △ door prompt qteCls===1 is already awake)
    const promptAlreadyAwake = Number(ctx.obs && ctx.obs.qteCls) === 1;
    if (!o.skipWake && !promptAlreadyAwake && !isSeated(ctx.obs) && ctx.obs.s1 !== "menu") {
      let t = 0;
      while (t < o.wakeTapSec && !isSeated(ctx.obs) && ctx.obs.s1 !== "menu") {
        yield { buttons: ["triangle"], stage: "door_prompt_triangle", tag: "steal_wake_cam" };
        t += safeDt(ctx.obs);
      }
      t = 0;
      while (t < o.wakeWaitSec && !isSeated(ctx.obs) && ctx.obs.s1 !== "menu") {
        yield { buttons: [], stage: "door_prompt_triangle", tag: "steal_wake_cam_wait" };
        t += safeDt(ctx.obs);
      }
    }

    if (ctx.obs && ctx.obs.s1 === "menu") {
      return { ok: false, reason: "aborted_in_menu" };
    }

    // Phase 2: steal_hold_tri (1.35s hold triangle to trigger door lockpick + 0.6s settle)
    // Skipped when preferBreakWindow === true (goes directly to □ 破窗 -> hotwire).
    const skipLockpickForBreakWindow = Boolean(o.preferBreakWindow && toggles.breakWindowFallback);
    let maxMotionAfterHoldTri = 0;
    if (!skipLockpickForBreakWindow && !isSeated(ctx.obs)) {
      let t = 0;
      while (!isSeated(ctx.obs) && ctx.obs.s1 !== "menu") {
        const liveStealOv = getLiveStealParams();
        const liveTriHoldSec = (liveStealOv && liveStealOv.triHoldSec !== undefined && Number.isFinite(Number(liveStealOv.triHoldSec)))
          ? Math.max(0.05, Number(liveStealOv.triHoldSec))
          : ((liveStealOv && liveStealOv.holdTriSec !== undefined && Number.isFinite(Number(liveStealOv.holdTriSec)))
            ? Math.max(0.05, Number(liveStealOv.holdTriSec))
            : o.holdTriSec);
        if (t >= liveTriHoldSec) break;
        yield { buttons: ["triangle"], stage: "door_prompt_triangle", tag: "steal_hold_tri" };
        t += safeDt(ctx.obs);
      }
      t = 0;
      while (t < o.holdSettleSec && !isSeated(ctx.obs) && ctx.obs.s1 !== "menu") {
        const m = Number(ctx.obs.motion) || 0;
        if (m > maxMotionAfterHoldTri) maxMotionAfterHoldTri = m;
        yield { buttons: [], stage: "door_prompt_triangle", tag: "steal_hold_tri_settle" };
        t += safeDt(ctx.obs);
      }
    }

    if (ctx.obs && ctx.obs.s1 === "menu") {
      return { ok: false, reason: "aborted_in_menu" };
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
          yield Object.assign(copyMlAct(ctx.obs.mlAct, bypassTag), { allowUnmaskedNegSample: true });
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

    // Phase 3a: Trial #21 fix — when qte_lockpick genuinely unlocked/held a real (R) door peak
    // (100% vehicle confirmed!), some vans (e.g. DTH 威皮 瀾波) pop an in-cab ○ ignition ring
    // while S1 still reads the parked interior as on_foot. Run k3_hotwire (circle mash) BEFORE
    // falling back to retry triangle so Jason never exits & re-enters the passenger seat!
    let postLockpickHotwireRes = null;
    const lockpickConfirmedPeak = Boolean(
      lockpickRes &&
      !lockpickRes.bypassed &&
      (lockpickRes.reason === "unlocked" || lockpickRes.heldPeakOnce === true)
    );
    if (lockpickConfirmedPeak && !ctx.obs.engineRunning && toggles.hotwireK3) {
      let bt = 0;
      const boardCap = Math.max(0, Number(o.postLockpickBoardSec) || 0);
      while (bt < boardCap && !ctx.obs.engineRunning && ctx.obs.s1 !== "in_vehicle" && ctx.obs.s1 !== "menu") {
        yield { buttons: [], stage: "qte_mash_circle", tag: "steal_post_lockpick_board" };
        bt += safeDt(ctx.obs);
      }
      const alreadyDriving = ctx.obs.s1 === "in_vehicle" && (Number(ctx.obs.motion) || 0) >= 1.2;
      if (!ctx.obs.engineRunning && !alreadyDriving && ctx.obs.s1 !== "menu") {
        postLockpickHotwireRes = yield* ctx.call("k3_hotwire", {
          toggles: toggles,
          hotwireSec: o.postLockpickHotwireSec,
          stopOnInVehicle: ctx.obs.s1 !== "in_vehicle",
        });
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
    let breakWindowHotwireSkippedEmptyAir = false;
    const noRingReason = Boolean(
      lockpickRes &&
      (lockpickRes.reason === "timeout_no_ring" || lockpickRes.reason === "false_ring_camera_spun")
    );
    const lockpickTimedOut = Boolean(
      lockpickRes &&
      !lockpickRes.ok &&
      !lockpickRes.bypassed &&
      !postLockpickHotwireRes &&
      (lockpickRes.reason === "lockpick_timeout" ||
        (!o.breakWindowOnlyOnRing && noRingReason))
    );
    const needsCancelCircle = Boolean(
      lockpickTimedOut && lockpickRes.reason !== "false_ring_camera_spun"
    );
    if (!isSeated(ctx.obs) && (skipLockpickForBreakWindow || lockpickTimedOut)) {
      if (toggles.breakWindowFallback) {
        if (needsCancelCircle) {
          canceledLockpickUI = true;
          let tCancel = 0;
          while (tCancel < o.cancelLockpickTapSec && !isSeated(ctx.obs)) {
            yield { buttons: ["circle"], stage: "qte_mash_circle", tag: "steal_cancel_lockpick" };
            tCancel += safeDt(ctx.obs);
          }
          tCancel = 0;
          while (tCancel < o.cancelLockpickSettleSec && !isSeated(ctx.obs)) {
            yield { buttons: [], stage: "qte_mash_circle", tag: "steal_cancel_lockpick_settle" };
            tCancel += safeDt(ctx.obs);
          }
        }
        brokeWindow = true;
        let sawInVehicleDuringBreak = false;
        let t = 0;
        while (t < o.breakWindowHoldSec && !isSeated(ctx.obs)) {
          yield { buttons: ["square"], stage: "qte_mash_square", tag: "steal_break_window" };
          t += safeDt(ctx.obs);
        }
        if (ctx.obs.s1 === "in_vehicle") sawInVehicleDuringBreak = true;
        t = 0;
        while (t < o.breakWindowSettleSec && !isSeated(ctx.obs)) {
          yield { buttons: [], stage: "qte_mash_square", tag: "steal_break_window_settle" };
          t += safeDt(ctx.obs);
        }
        if (ctx.obs.s1 === "in_vehicle") sawInVehicleDuringBreak = true;
        // Trial #4 fix: broken-into luxury cars (e.g. G-Wagon 貝飛特 迪布達) show a center (R) ignition ring
        // while S1 is still on_foot — run a short qte_lockpick (default 3.0s wait) BEFORE k3_hotwire / retry
        // so the (R) ignition completes in-place without pressing triangle to exit & re-enter the car!
        let breakWindowIgnitionRes = null;
        if (!isSeated(ctx.obs) && toggles.doorLockpickQTE && o.breakWindowIgnitionRingSec > 0) {
          const ignCfg = Object.assign(
            { waitRingTimeoutSec: o.breakWindowIgnitionRingSec, timeoutSec: 8.0 },
            o.lockpick || {}
          );
          breakWindowIgnitionRes = yield* ctx.call("qte_lockpick", ignCfg);
          if (ctx.obs.s1 === "in_vehicle") sawInVehicleDuringBreak = true;
        }
        // Trial #2 fix: NEVER gate post-break-window k3_hotwire on raw camera motion alone
        // (empty-air crouch/melee spikes motion to 13.17!). Gate strictly on s1 === "in_vehicle"
        // (while engine is not yet running -> ○ hotwire ring active!) or explicit cfg.forceBreakWindowHotwire.
        const needInVehHotwire = sawInVehicleDuringBreak && !ctx.obs.engineRunning && !(breakWindowIgnitionRes && breakWindowIgnitionRes.ok);
        const needForcedHotwire = Boolean(o.forceBreakWindowHotwire) && !isSeated(ctx.obs);
        if (needInVehHotwire || needForcedHotwire) {
          breakWindowHotwireRes = yield* ctx.call("k3_hotwire", {
            toggles: toggles,
            hotwireSec: o.breakWindowHotwireSec,
            stopOnInVehicle: needForcedHotwire && !sawInVehicleDuringBreak,
          });
        } else if (!sawInVehicleDuringBreak && !isSeated(ctx.obs)) {
          breakWindowHotwireSkippedEmptyAir = true;
        }
      } else {
        breakWindowBypassed = true;
      }
    }

    // Phase 4: steal_wait_seated (cut short to emptyAirWaitSeatedSec when empty-air break-window OR
    // unconfirmed free-roam timeout_no_ring had low motion < 1.5 -> Trial #7 speedup 12s -> ~4s!)
    let seated = isSeated(ctx.obs);
    if (!seated) {
      let waitSec = 0;
      let movingConfirmSec = 0;
      const isIdleFreeRoamMiss = Boolean(
        o.breakWindowOnlyOnRing &&
        !brokeWindow &&
        noRingReason &&
        maxMotionAfterHoldTri < 1.5
      );
      const waitCap = (breakWindowHotwireSkippedEmptyAir || isIdleFreeRoamMiss)
        ? Math.min(o.waitSeatedSec, Math.max(0.2, Number(o.emptyAirWaitSeatedSec) || 1.0))
        : o.waitSeatedSec;
      while (waitSec < waitCap) {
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
        yield { buttons: [], stage: "on_foot", tag: "steal_wait_seated" };
        waitSec += safeDt(ctx.obs);
      }
      if (!seated) seated = isSeated(ctx.obs);
    }

    const priorHotwired = Boolean(
      (postLockpickHotwireRes && postLockpickHotwireRes.hotwired) ||
      (breakWindowHotwireRes && breakWindowHotwireRes.hotwired)
    );
    const priorHotwireRes = breakWindowHotwireRes || postLockpickHotwireRes;

    if (!seated) {
      return {
        ok: false,
        reason: lockpickRes && lockpickRes.bypassed ? "lockpick_shadow_bypass" : "steal_not_seated",
        lockpick: lockpickRes,
        canceledLockpickUI: canceledLockpickUI,
        brokeWindow: brokeWindow,
        breakWindowBypassed: breakWindowBypassed,
        breakWindowHotwireSkippedEmptyAir: breakWindowHotwireSkippedEmptyAir,
        hotwired: priorHotwired,
        hotwire: priorHotwireRes,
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
        hotwired: Boolean((hwRes && hwRes.hotwired) || priorHotwired),
        canceledLockpickUI: canceledLockpickUI,
        brokeWindow: brokeWindow,
        hotwire: hwRes,
        lockpick: lockpickRes,
      };
    }

    return {
      ok: true,
      reason: "car_stolen",
      hotwired: priorHotwired,
      canceledLockpickUI: canceledLockpickUI,
      brokeWindow: brokeWindow,
      hotwire: priorHotwireRes,
      lockpick: lockpickRes,
    };
  }

  if (typeof registerSkill === "function") {
    registerSkill("k3_hotwire", k3_hotwire);
    registerSkill("steal_car", steal_car);
  }
})();
