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

  function makeStealDtTracker() {
    const C = globalThis.__FSM_DRIVING_CORE__;
    if (C && typeof C.createStepDtTracker === "function") {
      return C.createStepDtTracker(0.5);
    }
    return safeDt;
  }

  const BLIND_MATCHER_PROBE_SIG = {
    id: "__blind_matcher_probe_v1",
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

  function hasLivePerceptionContext(obs) {
    if (!obs || typeof obs !== "object") return false;
    if (obs.gpsDetected !== undefined || obs.minimapGpsConf !== undefined) return true;
    const C = globalThis.__FSM_DRIVING_CORE__;
    return Boolean(C && typeof C.hasActiveOnFootCorridorSensors === "function" && C.hasActiveOnFootCorridorSensors(obs));
  }

  function matchTopdownHotwireSig(ctx) {
    if (!ctx || !ctx.obs || !ctx.cv || typeof ctx.cv.match !== "function") return 0.0;
    if (!hasLivePerceptionContext(ctx.obs)) return 0.0;
    try {
      const tdSig = globalThis.HOTWIRE_TOPDOWN_R_RING_SIG;
      const fhSig = globalThis.HOTWIRE_FRONTHOOD_R_RING_SIG;
      const hrSig = globalThis.HOTWIRE_HIGHROOF_R_RING_SIG;
      const s1 = tdSig ? Number(ctx.cv.match(tdSig.roi || tdSig.defaultRoi, tdSig)) : 0.0;
      const s2 = fhSig ? Number(ctx.cv.match(fhSig.roi || fhSig.defaultRoi, fhSig)) : 0.0;
      const s3 = hrSig ? Number(ctx.cv.match(hrSig.roi || hrSig.defaultRoi, hrSig)) : 0.0;
      const sc = Math.max(
        Number.isFinite(s1) ? s1 : 0.0,
        Number.isFinite(s2) ? s2 : 0.0,
        Number.isFinite(s3) ? s3 : 0.0
      );
      if (sc < 0.50) return 0.0;
      const probeSc = Number(ctx.cv.match(BLIND_MATCHER_PROBE_SIG.roi, BLIND_MATCHER_PROBE_SIG));
      if (Number.isFinite(probeSc) && Math.abs(sc - probeSc) <= 0.15) return 0.0;
      return sc;
    } catch (err) {
      if (typeof globalThis.__FSM_IS_FATAL_WATCHDOG_ERROR__ === "function" ? globalThis.__FSM_IS_FATAL_WATCHDOG_ERROR__(err) : (err && /K7_NATIVE_MATCH_BUDGET_EXCEEDED|FSM_ZERO_YIELD_WATCHDOG/.test(String(err.message || err)))) throw err;
      return 0.0;
    }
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

  // Pit Stop 75 (#808 Epoch 75 c07 98s brick-plaza AIR_STL fix):
  // When Stage-5.3 `obs.traffic` is present and proves NO seated car (`!egoCarVisible`, `s1 !== "in_vehicle"`),
  // NO nearby parked car (`!parkedCarTarget?.present` or tiny speck `area < 0.015`), and low `vehFrac < 0.06`,
  // veto empty-air `steal_car` / `qte_lockpick` / `steal_break_window` immediately!
  function isStage53EmptyAirNoCar(obs) {
    if (!obs || typeof obs !== "object" || !obs.traffic || typeof obs.traffic !== "object") return false;
    if (obs.s1 === "in_vehicle" || obs.traffic.egoCarVisible === true) return false;
    const pk = obs.traffic.parkedCarTarget;
    const hasParked = Boolean(pk && pk.present === true && (Number(pk.area) || 0) >= 0.015);
    const vf = Number(obs.vehFrac);
    if (!Number.isFinite(vf)) return false;
    return vf < 0.06 && !hasParked;
  }

  function* k3_hotwire(ctx, cfg) {
    const stepDt = makeStealDtTracker();
    const c = cfg && typeof cfg === "object" ? cfg : {};
    const toggles = getToggles(c);
    const durationSec = Math.min(Math.max(Number(c.hotwireSec) || 2.8, 0.5), 10.0);
    const circleOnSec = Math.max(Number(c.circleOnSec) || 0.08, 0.02);
    const circleOffSec = Math.max(Number(c.circleOffSec) || 0.06, 0.02);
    const circleCycleSec = circleOnSec + circleOffSec;
    const stopOnInVehicle = Boolean(c.stopOnInVehicle);
    const ignoreStaleEngineRunning = Boolean(c.ignoreStaleEngineRunning);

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
      const C_hwKd = globalThis.__FSM_DRIVING_CORE__;
      if (C_hwKd && typeof C_hwKd.detectKnockdownStandUpOcr === "function" && C_hwKd.detectKnockdownStandUpOcr(ctx.obs)) {
        return { ok: false, reason: "aborted_knockdown_standup", knockdownDetected: true, inCombat: true, hotwired: false, elapsed: elapsed };
      }
      // FSM v233b P1 #4 (#3209 E363 c04/c05 `威皮 守護者 TX2` instant commercial-banner veto during hotwire!):
      if (C_hwKd && typeof C_hwKd.inspectEgoVehicleClass === "function") {
        const clsHw = C_hwKd.inspectEgoVehicleClass(ctx.obs);
        if (clsHw && (clsHw.ownRedSuv || clsHw.heavyWorkPrompt || clsHw.trailerDetachPrompt)) {
          const isOwnHw = Boolean(clsHw.ownRedSuv && !clsHw.heavyWorkPrompt && !clsHw.trailerDetachPrompt);
          return {
            ok: false,
            reason: isOwnHw ? "own_red_suv_hotwire_veto" : "unsellable_commercial_hotwire_veto",
            ownRedSuvVetoed: isOwnHw,
            unsellableCommercialVetoed: !isOwnHw,
            hotwired: false,
            elapsed: elapsed,
          };
        }
      }
      if (ctx.obs && ctx.obs.s1 === "in_combat") {
        return { ok: false, reason: "aborted_in_combat", inCombat: true, hotwired: false, elapsed: elapsed };
      }
      const dt = stepDt(ctx.obs);
      if (ignoreStaleEngineRunning) {
        const hasFlowHw = Boolean(
          ctx.obs && ctx.obs.flowMagMean !== undefined && ctx.obs.flowMagMean !== null && Number.isFinite(Number(ctx.obs.flowMagMean))
        );
        if (elapsed > 0.35 && hasFlowHw && Number(ctx.obs.flowMagMean) >= 0.025) {
          return { ok: true, reason: "engine_started_flow", hotwired: true, elapsed: elapsed };
        }
      } else if (stopOnInVehicle) {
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
    if (cfg && cfg.__warmupOnly === true) return { ok: true, warmup: true };
    const stepDt = makeStealDtTracker();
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
      cancelLockpickTapSec: 0.22,
      cancelLockpickSettleSec: 0.65,
      breakWindowHoldSec: 1.4,
      breakWindowSettleSec: 3.4,
      breakWindowIgnitionRingSec: 0.6,
      breakWindowIgnitionTimeoutSec: 15.0,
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

    // Pit Stop 87 (#850) + Pit Stop 90 (#868 E90 c09 `△ 打開` behind black SUV!) + v187 (#1583 E217 c14 purple sedan trunk):
    // Immediately abort if live OCR reports `撬開` / `打開` / `關閉` (excluding Pause/Map `關閉選單`!) / `pry` / `open trunk`!
    function hasCargoPryPromptOcr(obs) {
      if (!obs || typeof obs !== "object") return false;
      if (obs.s1 === "menu" || obs.s1 === "map") return false;
      const fields = [obs.v3LiveOCRSample, obs.ocrText, obs.hudText];
      for (let i = 0; i < fields.length; i++) {
        const val = fields[i];
        if (!val) continue;
        const txt = Array.isArray(val) ? val.join(" ") : String(val);
        const low = txt.toLowerCase();
        const isMenuOrMapClose = Boolean(
          txt.indexOf("關閉選單") >= 0 ||
          txt.indexOf("儲存遊戲") >= 0 ||
          txt.indexOf("設定目的地") >= 0 ||
          txt.indexOf("給點顏色噴漆店") >= 0
        );
        if (
          txt.indexOf("撬開") >= 0 ||
          txt.indexOf("打開") >= 0 ||
          (!isMenuOrMapClose && txt.indexOf("關閉") >= 0) ||
          low.indexOf("pry") >= 0 ||
          low.indexOf("open trunk") >= 0
        ) {
          return true;
        }
      }
      return false;
    }

    function makeCargoPryVetoRes(obsPry) {
      const trP = (obsPry && obsPry.traffic && typeof obsPry.traffic === "object") ? obsPry.traffic : null;
      const evP = (trP && trP.egoVehicle && typeof trP.egoVehicle === "object") ? trP.egoVehicle : null;
      const C_p = globalThis.__FSM_DRIVING_CORE__;
      const clsP = (C_p && typeof C_p.inspectEgoVehicleClass === "function") ? C_p.inspectEgoVehicleClass(obsPry) : null;
      // FSM v232n (#3073 E348 c02 Silver Passenger SUV Rear Tailgate `9R 撬開`):
      // Standing directly behind a sellable passenger SUV rear tailgate sets `egoTallBoxy=true` with
      // `egoTopY=0.431, egoHeightFrac=0.431` (far below a tall commercial box-truck roof `topY<=0.30` / `h>=0.575`).
      // Match `inspectEgoVehicleClass`'s geometry parity so passenger SUV rear tailgates return
      // `trunkFlankCandidate: true` -> crisp `pos:trunk_to_driver_door_flank` instead of 30s blacklist + escape,
      // while genuine box trucks (`egoTallBoxy: true` without low topY, `egoTopY <= 0.30`, `egoOversizedCommercial`,
      // `egoYellowHeavy`, or `clsP.unsellableCommercial/ownRedSuv`) remain `trunkFlankCandidate: false`!
      const hasTopYP = Boolean(evP && evP.egoTopY !== undefined && evP.egoTopY !== null && Number.isFinite(Number(evP.egoTopY)));
      const hasHFracP = Boolean(evP && evP.egoHeightFrac !== undefined && evP.egoHeightFrac !== null && Number.isFinite(Number(evP.egoHeightFrac)));
      const trueTallBoxTruckPry = Boolean(
        evP && evP.egoTallBoxy === true && (
          (!hasTopYP && !hasHFracP) ||
          (hasTopYP && Number(evP.egoTopY) <= 0.30) ||
          (hasTopYP && hasHFracP && Number(evP.egoTopY) <= 0.34 && Number(evP.egoHeightFrac) >= 0.575)
        )
      );
      const isCommercialPry = Boolean(
        (evP && (trueTallBoxTruckPry || evP.egoOversizedCommercial === true || evP.egoYellowHeavy === true)) ||
        (clsP && (clsP.unsellableCommercial || clsP.heavyWorkPrompt || clsP.trailerDetachPrompt || clsP.ownRedSuv))
      );
      return {
        ok: false,
        reason: "cargo_door_pry_veto",
        cargoDoorVetoed: true,
        trunkFlankCandidate: !isCommercialPry,
        airStealVetoed: true,
        bypassed: false,
        elapsed: 0,
      };
    }

    if (ctx.obs && ctx.obs.s1 === "menu") {
      return { ok: false, reason: "aborted_in_menu", bypassed: false, elapsed: 0 };
    }
    // v153-pit180 (#1227/#1228 E180 c06->c07) + v194 + FSM v230y (#2756 P0 #1b):
    // Fresh vehicle boarding (`!alreadySeatedAtEntry`) ALWAYS clears any previous car's dead-engine & stuck accumulators
    // (Gate #65 Car #1 -> Car #2!), while preserving dead-engine counters if `steal_car` was entered while ALREADY seated
    // (`s1 === "in_vehicle"`, e.g. `E326 c02` row 489 overhead-cam `on_foot -> in_vehicle` bounce inside `lock_and_approach_target`)!
    const alreadySeatedAtEntry = Boolean(ctx.obs && ctx.obs.s1 === "in_vehicle");
    globalThis.__FSM_HIGH_CENTERED_STATE__ = { zeroFlowSec: 0, failedUnstucks: 0, moveResetSec: 0, evadeInterrupted: false };
    globalThis.__FSM_CANOPY_STUCK_STATE__ = { stuckSec: 0, trapCycles: 0, progressSec: 0, anchorHudMiles: null };
    globalThis.__FSM_VEHICLE_EVER_MOVED__ = false;
    if (!alreadySeatedAtEntry) {
      globalThis.__V230_DEAD_ENGINE_IGN_ATTEMPTS__ = 0;
      globalThis.__V230_DEAD_ENGINE_TOTAL_SEC__ = 0.0;
      globalThis.__V230_FAST_DEAD_ENGINE_ATTEMPTS__ = 0;
      globalThis.__V230_NEVER_MOVED_DEAD_SEC__ = 0.0;
      globalThis.__FSM_MAP_CHECKED_UNMOVED_CAR__ = false;
      globalThis.__DEAD_STOPPED_LOCKPICK_STREAK__ = 0;
    }
    globalThis.__V230_ALL_AROUND_BOXED_SEC__ = 0.0;
    globalThis.__V230_HOLD_FREEZE_SEC__ = 0.0;
    globalThis.__V230_HOLD_REV_ATTEMPTS__ = 0;
    globalThis.__POST_REJECT_WALK_CLEAR_SEC__ = 0.0;
    globalThis.__FSM_HUD_DIST_STATE__ = null;
    // Time-based s1==="in_vehicle" debounce to reject brief <=0.25s false-positives next to cars on foot
    // FSM v230h.4 (Gate #51 — E310 c04/c05/c01 0.02s..0.25s false `car_stolen` cure!):
    // Never let stale `obs.engineRunning === true` (already true while `on_foot` at entry!) instantaneously
    // bypass sustained seated confirmation (`>= 0.75s` continuous `s1 === "in_vehicle"`, OR `>= 0.45s` with
    // `egoCarVisible && egoCarCoverage >= 0.45`, OR a genuine fresh `false -> true` `engineRunning` ignition!).
    const hasLiveStealTelemetry = Boolean(
      ctx.obs && (
        ctx.obs.minimapDiff !== undefined ||
        ctx.obs.flowMagMean !== undefined ||
        ctx.obs.egoSpeed !== undefined ||
        (ctx.obs.bev25cm && typeof ctx.obs.bev25cm === "object") ||
        (ctx.obs.bev && typeof ctx.obs.bev === "object") ||
        (ctx.obs.traffic && typeof ctx.obs.traffic === "object")
      )
    );
    let staleEngineAtOnFootStart = Boolean(
      ctx.obs && ctx.obs.s1 !== "in_vehicle" && ctx.obs.engineRunning === true
    );
    const effectiveSeatedConfirmSec = c.seatedConfirmSec !== undefined
      ? Math.max(0, Number(c.seatedConfirmSec) || 0)
      : Math.min(0.75, Math.max(0.18, Number(o.breakWindowSettleSec || 3.4) * 0.75));
    let inVehStreakSec = (ctx.obs && ctx.obs.s1 === "in_vehicle") ? 99.0 : 0.0;

    // Pit Stop 120 (#978 v113-pit120) + v151-pit178 (#1216 E178 c06):
    // NEVER stand still in `steal_hold_tri` / `lockpick` / `steal_post_lockpick_board` while under melee attack (`in_combat` or `警告 本地人`)!
    function isStealKnockdownNow(obsK) {
      if (!obsK || typeof obsK !== "object") return false;
      const C_sk = globalThis.__FSM_DRIVING_CORE__;
      return Boolean(C_sk && typeof C_sk.detectKnockdownStandUpOcr === "function" && C_sk.detectKnockdownStandUpOcr(obsK));
    }
    function isStealGrappleOcrNow(obsG) {
      if (!obsG || typeof obsG !== "object") return false;
      const G_sc = globalThis.__FSM_GRAPPLE_MASH__;
      return Boolean(G_sc && typeof G_sc.detectGrappleMashSquareOcr === "function" && G_sc.detectGrappleMashSquareOcr(obsG));
    }
    function isStealCombatNow(obsC) {
      if (!obsC || typeof obsC !== "object") return false;
      if (isStealKnockdownNow(obsC)) return true;
      if (isStealGrappleOcrNow(obsC)) return true;
      if (obsC.s1 === "in_combat") return true;
      if (obsC.s1 === "on_foot") {
        const C_sc = globalThis.__FSM_DRIVING_CORE__;
        if (C_sc && typeof C_sc.detectHostileNpcCombatOcr === "function" && C_sc.detectHostileNpcCombatOcr(obsC)) return true;
      }
      return false;
    }
    // FSM v232 (#2824 — Stage `3e 搶車反抗 □ QTE`):
    // Direct mid-steal grapple `□` QTE handoff inside `steal_car.js` -> `qte_mash_square` (`hfsm: 3e`)!
    // If Jason breaks free while seated (`s1 === "in_vehicle"` / `physSeatedInCar === true`), returns `car_stolen_after_grapple_3e`
    // so `steal_and_sell_car.js` proceeds straight to `4a`; if pulled on foot / still in combat, returns `aborted_in_combat`
    // (`inCombat: true`) so Gate #54 passes cleanly & `steal_and_sell_car` escapes back to `1b`!
    const runMidStealGrappleQte3e = function* (extraRet) {
      const hasGrappleNow = isStealGrappleOcrNow(ctx.obs);
      const allowBlind3e = Boolean(o.enableBlindCombatGrapple3e === true && ctx.obs && ctx.obs.s1 === "in_combat");
      if (!globalShadow && o.enableMidStealGrappleQte !== false && (hasGrappleNow || allowBlind3e)) {
        const max3eSec = Number.isFinite(Number(o.midStealGrappleMaxSec)) ? Math.max(0.25, Number(o.midStealGrappleMaxSec)) : 0.50;
        const grRes3e = yield* ctx.call("qte_mash_square", {
          grappleMode: true,
          blindMode: !hasGrappleNow && allowBlind3e,
          timeoutSec: max3eSec,
          maxDurationSec: max3eSec,
          blindBurstSec: max3eSec,
          tag: "pos:steal_grapple_mash_square",
          hfsmCode: "3e",
        });
        const dt3e = (ctx.obs && ctx.obs.dynamicTruth && typeof ctx.obs.dynamicTruth === "object") ? ctx.obs.dynamicTruth : null;
        const seatedAfter3e = Boolean(
          checkSeatedNow(ctx.obs) ||
          (ctx.obs && ctx.obs.s1 === "in_vehicle") ||
          (dt3e && dt3e.physSeatedInCar === true)
        );
        if (seatedAfter3e) {
          return Object.assign({
            ok: true,
            reason: "car_stolen_after_grapple_3e",
            stolen: true,
            inVehicle: true,
            grappleEscaped3e: true,
            grappleQteRes: grRes3e,
            hotwired: Boolean(ctx.obs && ctx.obs.engineRunning),
            canceledLockpickUI: false,
            brokeWindow: false,
          }, extraRet || {});
        }
        const kd3e = isStealKnockdownNow(ctx.obs);
        return Object.assign({
          ok: false,
          reason: kd3e ? "aborted_knockdown_standup" : "aborted_in_combat",
          knockdownDetected: kd3e,
          inCombat: true,
          grappleQteAttempted3e: true,
          grappleEscapedOnFoot3e: Boolean(grRes3e && (grRes3e.reason === "grapple_mash_cleared" || grRes3e.reason === "grapple_blind_freed")),
          grappleQteRes: grRes3e,
          hotwired: false,
          canceledLockpickUI: false,
          brokeWindow: false,
        }, extraRet || {});
      }
      return null;
    };
    // v195 (E226 c09 & c13@3719 -> c14 `落網` BUSTED mid-steal):
    // Never stand still holding △ or waiting for lockpick ring on foot while 1★+ police pursuit / siren flash is active!
    function isStealWantedOnFootNow(obsW) {
      if (globalShadow || !obsW || typeof obsW !== "object") return false;
      if (checkSeatedNow(obsW) || obsW.s1 !== "on_foot") return false;
      const S_st = globalThis.__FSM_SURVIVAL_SF__;
      return Boolean(S_st && typeof S_st.isOnFootPoliceStealVetoNow === "function" && S_st.isOnFootPoliceStealVetoNow(obsW, ctx));
    }
    if (!globalShadow && isStealCombatNow(ctx.obs)) {
      const kdInit = isStealKnockdownNow(ctx.obs);
      return { ok: false, reason: kdInit ? "aborted_knockdown_standup" : "aborted_in_combat", knockdownDetected: kdInit, inCombat: true, bypassed: false, elapsed: 0 };
    }
    function isStealRcDroneVanNow(obsR) {
      const C_rc = globalThis.__FSM_DRIVING_CORE__;
      return Boolean(C_rc && typeof C_rc.detectRcDroneVanOcr === "function" && C_rc.detectRcDroneVanOcr(obsR));
    }
    if (!globalShadow && isStealRcDroneVanNow(ctx.obs)) {
      return {
        ok: false,
        reason: "aborted_rc_drone_van",
        rcDroneVan: true,
        hotwired: false,
        canceledLockpickUI: false,
        brokeWindow: false,
      };
    }
    if (!globalShadow && isStealWantedOnFootNow(ctx.obs)) {
      return {
        ok: false,
        reason: "aborted_wanted_on_foot",
        wantedOnFoot: true,
        hotwired: false,
        canceledLockpickUI: false,
        brokeWindow: false,
      };
    }
    if (!globalShadow && hasCargoPryPromptOcr(ctx.obs)) {
      return makeCargoPryVetoRes(ctx.obs);
    }
    // v166-pit194 (#1328/#1330 E194 c01 `[△] 租賃（免費）` / `LOMBIKE` / `LOMB/KE` street bicycle rack):
    // Veto boarding BEFORE `steal_wake_cam` presses `△` so Jason NEVER rents a free LOMBIKE bicycle on foot!
    const C_bikeSt = globalThis.__FSM_DRIVING_CORE__;
    if (!globalShadow && ctx.obs && ctx.obs.s1 === "on_foot" && C_bikeSt && typeof C_bikeSt.detectBicycleOcr === "function" && C_bikeSt.detectBicycleOcr(ctx.obs)) {
      return { ok: false, reason: "bicycle_rental_kiosk_veto", bicycleVetoed: true, airStealVetoed: true, triAttempted: false, lockpickAttempted: false, bypassed: false, elapsed: 0 };
    }
    // FSM v232 (#2827/#2830 E330 P0 #2 — `2c -> 3a` Point-Blank Dock Guaranteed △):
    // Track whether `steal_car` actually pressed △ (`triAttempted`) or entered lockpick (`lockpickAttempted`) so
    // `steal_and_sell_car` NEVER fires `3f` `pos:lockpick_fail_cancel_circle` when 0 △ presses occurred!
    // And when `c.justDockedAtDoor === true` (`2c` `lock_dock_at_door` JUST docked <= 2.2m on a real car), do NOT
    // abort with `0` △ presses on a 0.2s YOLO `parkedCarTarget.present=false` point-blank flicker!
    let triAttempted = false;
    let lockpickAttempted = false;
    function hasAnyDoorPromptOcrEntry(obsE) {
      if (!obsE || typeof obsE !== "object") return false;
      const fields = [obsE.v3LiveOCRSample, obsE.ocrText, obsE.hudText];
      for (let i = 0; i < fields.length; i++) {
        const val = fields[i];
        if (!val) continue;
        const txt = Array.isArray(val) ? val.join(" ") : String(val);
        if (
          txt.indexOf("勾門鎖") >= 0 ||
          txt.indexOf("勾車鎖") >= 0 ||
          txt.indexOf("撬鎖") >= 0 ||
          txt.indexOf("解鎖車門") >= 0 ||
          txt.indexOf("破窗") >= 0 ||
          txt.indexOf("複製鑰匙") >= 0 ||
          txt.indexOf("鑰匙複製器") >= 0 ||
          txt.indexOf("复制钥匙") >= 0 ||
          txt.indexOf("钥匙复制器") >= 0
        ) return true;
      }
      return false;
    }
    // FSM v235d (E415 c05 1.28km G-Wagon portico watchdog-reset anti-self-eject cure!):
    // If a mid-run watchdog reload drops us into `steal_car` while Jason is ALREADY seated inside a GPS-locked car
    // under a dark portico (`minimapGpsConf >= 0.75 && route.active && egoCarVisible && egoCarCoverage >= 0.55`,
    // not own red SUV, no door prompt OCR, no `qteCls=1`), NEVER press `△` (`steal_wake_cam`) which ejects him!
    // Run a safe `0.80s` `l2=0.55` reverse-snap probe (`0% r2+l2`, `0` triangle); if the car moves or snaps back
    // to `in_vehicle` / `physSeatedInCar`, return `car_stolen` immediately (else fall through cleanly to steal)!
    if (!globalShadow && !c.assumeAtDoor && ctx.obs && ctx.obs.s1 === "on_foot" && !hasAnyDoorPromptOcrEntry(ctx.obs)) {
      const trPort = (ctx.obs.traffic && typeof ctx.obs.traffic === "object") ? ctx.obs.traffic : null;
      const evPort = (trPort && trPort.egoVehicle && typeof trPort.egoVehicle === "object") ? trPort.egoVehicle : null;
      const ownRedPort = Boolean(evPort && (evPort.egoOwnRedSuvRisk === true || (Number(evPort.egoRedFrac) || 0) >= 0.12));
      const rtPort = (ctx.obs.route && typeof ctx.obs.route === "object") ? ctx.obs.route : null;
      const strongPorticoGpsCar = Boolean(
        Number(ctx.obs.minimapGpsConf || 0) >= 0.75 &&
        rtPort && rtPort.active === true &&
        trPort && trPort.egoCarVisible === true &&
        (Number(trPort.egoCarCoverage) || 0) >= 0.55 &&
        !ownRedPort &&
        ctx.obs.protagonistStandingVisible !== true &&
        Number(ctx.obs.qteCls || 0) !== 1
      );
      if (strongPorticoGpsCar) {
        let portProbeSec = 0.0;
        let portSeatedOk = false;
        while (portProbeSec < 0.80 && ctx.obs && ctx.obs.s1 !== "menu" && ctx.obs.s1 !== "map" && !isStealCombatNow(ctx.obs)) {
          const dtP = (ctx.obs.dynamicTruth && typeof ctx.obs.dynamicTruth === "object") ? ctx.obs.dynamicTruth : null;
          if (
            ctx.obs.s1 === "in_vehicle" ||
            (dtP && (dtP.physSeatedInCar === true || (dtP.physMoving === true && Number(dtP.physSpeedMps || 0) >= 1.2)))
          ) {
            portSeatedOk = true;
            break;
          }
          yield { lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0.55, buttons: [], stage: "driving", tag: "pos:gps_portico_seated_probe" };
          portProbeSec += stepDt(ctx.obs);
        }
        const dtPPost = (ctx.obs && ctx.obs.dynamicTruth && typeof ctx.obs.dynamicTruth === "object") ? ctx.obs.dynamicTruth : null;
        if (
          portSeatedOk ||
          (ctx.obs && ctx.obs.s1 === "in_vehicle") ||
          (dtPPost && (dtPPost.physSeatedInCar === true || (dtPPost.physMoving === true && Number(dtPPost.physSpeedMps || 0) >= 1.2)))
        ) {
          return {
            ok: true,
            reason: "car_stolen",
            alreadySeatedGpsPorticoGuard: true,
            triAttempted: false,
            lockpickAttempted: false,
            hotwired: false,
            canceledLockpickUI: false,
            brokeWindow: false,
          };
        }
      }
    }
    if (!globalShadow && !c.assumeAtDoor && ctx.obs && ctx.obs.s1 === "on_foot" && !hasAnyDoorPromptOcrEntry(ctx.obs)) {
      const trEnt = (ctx.obs.traffic && typeof ctx.obs.traffic === "object") ? ctx.obs.traffic : null;
      const egoVisEnt = Boolean(trEnt && trEnt.egoCarVisible === true);
      const pkEnt = (trEnt && trEnt.parkedCarTarget && trEnt.parkedCarTarget.present === true) ? trEnt.parkedCarTarget : null;
      const vfEnt = (ctx.obs.vehFrac !== undefined && ctx.obs.vehFrac !== null && Number.isFinite(Number(ctx.obs.vehFrac)))
        ? Number(ctx.obs.vehFrac) : 99.0;
      const bevTgtEnt = (
        globalThis.__FSM_BEV_TARGET__ &&
        typeof globalThis.__FSM_BEV_TARGET__ === "object" &&
        globalThis.__FSM_BEV_TARGET__.active === true &&
        globalThis.__FSM_BEV_TARGET__.kind === "car"
      ) ? globalThis.__FSM_BEV_TARGET__ : null;
      // FSM v232e (#2894 E334 P0 #2): Hard-veto phantom alcove steals (even when `justDockedAtDoor`) when
      // target is behind Jason (`fwdM < 0`) OR empty zero-road loading dock confirms `!pct.present && !egoVis && vehFrac < 0.03`
      // (strictly preserving Gate #72 `E330 c07` street point-blank `qteCls=1, roadFrac=0.249` flicker!).
      const rfEnt = (ctx.obs.roadFrac !== undefined && ctx.obs.roadFrac !== null && Number.isFinite(Number(ctx.obs.roadFrac)))
        ? Number(ctx.obs.roadFrac) : -1.0;
      const behindJasonEnt = Boolean(bevTgtEnt && Number(bevTgtEnt.fwdM) < 0 && !pkEnt && !egoVisEnt);
      const zeroVehWallEnt = Boolean(
        trEnt && !pkEnt && !egoVisEnt && vfEnt < 0.03 &&
        (Number(ctx.obs.qteCls || 0) !== 1 || (rfEnt >= 0 && rfEnt < 0.08))
      );
      const dtPalmByp = (ctx.obs && ctx.obs.dynamicTruth && typeof ctx.obs.dynamicTruth === "object") ? ctx.obs.dynamicTruth : null;
      const hasMmPalmByp = Boolean(ctx.obs && ctx.obs.minimapDiff !== undefined && ctx.obs.minimapDiff !== null && Number.isFinite(Number(ctx.obs.minimapDiff)));
      const hasFlPalmByp = Boolean(ctx.obs && ctx.obs.flowMagMean !== undefined && ctx.obs.flowMagMean !== null && Number.isFinite(Number(ctx.obs.flowMagMean)));
      const palmSeatedEntryMatchByp = Boolean(
        (dtPalmByp && dtPalmByp.physSeatedInCar === true && dtPalmByp.physEngineActive === false) ||
        (hasMmPalmByp && Number(ctx.obs.minimapDiff) < 0.45 && (!hasFlPalmByp || Number(ctx.obs.flowMagMean) < 0.012) && (dtPalmByp === null || Number(dtPalmByp.physSpeedMps || 0) < 0.30))
      );
      const palmSeatedEntryBypass = Boolean(
        !globalShadow &&
        ctx.obs &&
        ctx.obs.s1 === "on_foot" &&
        ctx.obs.protagonistStandingVisible !== true &&
        ctx.obs.isWanted !== true &&
        !(Number(ctx.obs.wantedLevel) > 0) &&
        Number(globalThis.__FSM_RECENT_BOARDING_NO_EXIT_SEC__) > 0.0 &&
        !(Number(globalThis.__FSM_PALM_SEATED_IGN_PROBES_USED__) >= 1) &&
        !(Number(globalThis.__FSM_PALM_SEATED_IGN_COOLDOWN_SEC__) > 0.0) &&
        palmSeatedEntryMatchByp
      );
      if (!palmSeatedEntryBypass && (behindJasonEnt || zeroVehWallEnt)) {
        return { ok: false, reason: "empty_air_no_car_veto", airStealVetoed: true, triAttempted: false, lockpickAttempted: false, bypassed: false, elapsed: 0 };
      }
      // FSM v232e + FSM v232f (#2894/#2907 E334/E335 P0 — Unified Distance Contract `<= 4.8m` dock / `> 5.2m` steal veto):
      // Reject `steal_wake_cam` / `steal_hold_tri` on real corridor telemetry when explicit pinned target is `> 5.2m`
      // (strictly >= `skill_lock_and_approach.js`'s `4.8m` dock gate so `lock_dock_at_door <-> steal_car` can NEVER livelock,
      // AND eliminates `E335 c08` `5.41m` `d4a=2`!) without door OCR (`!egoCarVisible`, `uC>=0.40`, `d4>=0.40`, `vf<0.24`).
      const hasRealCorridorD9Ent = Boolean(Array.isArray(ctx.obs.corridorDepth9) && ctx.obs.corridorDepth9.length >= 9);
      const bevDistEnt = (bevTgtEnt && Number(bevTgtEnt.fwdM) > 0 && Number.isFinite(Number(bevTgtEnt.latM)))
        ? Math.hypot(Number(bevTgtEnt.fwdM), Number(bevTgtEnt.latM)) : NaN;
      const pkDistEnt = (pkEnt && Number.isFinite(Number(pkEnt.dist)))
        ? (2.0 + Math.max(0.0, Math.min(1.0, Number(pkEnt.dist))) * 20.0) : NaN;
      const pkAreaEnt = pkEnt ? (Number(pkEnt.area) || 0.0) : 0.0;
      const uCEnt = (Array.isArray(ctx.obs.upperHoodLCR) && ctx.obs.upperHoodLCR.length >= 3 && Number.isFinite(Number(ctx.obs.upperHoodLCR[1])))
        ? Number(ctx.obs.upperHoodLCR[1]) : 1.0;
      const d4Ent = hasRealCorridorD9Ent && Number.isFinite(Number(ctx.obs.corridorDepth9[4]))
        ? Number(ctx.obs.corridorDepth9[4]) : 1.0;
      const farCarD4aEnt = Number.isFinite(bevDistEnt)
        ? (bevDistEnt > 5.2)
        : (Number.isFinite(pkDistEnt) && pkDistEnt > 5.2);
      if (!palmSeatedEntryBypass && trEnt && !egoVisEnt && uCEnt >= 0.40 && d4Ent >= 0.40 && vfEnt < 0.24 && pkAreaEnt < 0.12 && farCarD4aEnt) {
        return { ok: false, reason: "target_too_far_empty_air_veto", tooFarForSteal: true, airStealVetoed: true, triAttempted: false, lockpickAttempted: false, bypassed: false, elapsed: 0 };
      }
    }
    const dtPalmByp2 = (ctx.obs && ctx.obs.dynamicTruth && typeof ctx.obs.dynamicTruth === "object") ? ctx.obs.dynamicTruth : null;
    const hasMmPalmByp2 = Boolean(ctx.obs && ctx.obs.minimapDiff !== undefined && ctx.obs.minimapDiff !== null && Number.isFinite(Number(ctx.obs.minimapDiff)));
    const hasFlPalmByp2 = Boolean(ctx.obs && ctx.obs.flowMagMean !== undefined && ctx.obs.flowMagMean !== null && Number.isFinite(Number(ctx.obs.flowMagMean)));
    const palmSeatedEntryBypassEmptyAir = Boolean(
      !globalShadow &&
      ctx.obs &&
      ctx.obs.s1 === "on_foot" &&
      ctx.obs.protagonistStandingVisible !== true &&
      ctx.obs.isWanted !== true &&
      !(Number(ctx.obs.wantedLevel) > 0) &&
      Number(globalThis.__FSM_RECENT_BOARDING_NO_EXIT_SEC__) > 0.0 &&
      !(Number(globalThis.__FSM_PALM_SEATED_IGN_PROBES_USED__) >= 1) &&
      !(Number(globalThis.__FSM_PALM_SEATED_IGN_COOLDOWN_SEC__) > 0.0) &&
      (
        (dtPalmByp2 && dtPalmByp2.physSeatedInCar === true && dtPalmByp2.physEngineActive === false) ||
        (hasMmPalmByp2 && Number(ctx.obs.minimapDiff) < 0.45 && (!hasFlPalmByp2 || Number(ctx.obs.flowMagMean) < 0.012) && (dtPalmByp2 === null || Number(dtPalmByp2.physSpeedMps || 0) < 0.30))
      )
    );
    if (!globalShadow && !c.assumeAtDoor && !c.justDockedAtDoor && !palmSeatedEntryBypassEmptyAir && isStage53EmptyAirNoCar(ctx.obs)) {
      return { ok: false, reason: "empty_air_no_car_veto", airStealVetoed: true, triAttempted: false, lockpickAttempted: false, bypassed: false, elapsed: 0 };
    }

    // v144-pit170 (#1173 E170 c02 f=2574..2855 Iron Law #1 & #2 Pre-Board / Mid-Board Veto!):
    // Track towering commercial box-truck silhouette (`egoTallBoxy && topY<=0.36 && hF>=0.55 && cov>=0.45` >= 1.20s)
    // and Own Red SUV / yellow heavy equipment (`>= 0.35s`) across steal_wake_cam / steal_hold_tri / lockpick so we
    // abort BEFORE smashing the window or climbing into an unsellable truck! Also reports `sawTallBoxyDuringBoard`
    // (`egoTallBoxy` >= 0.60s) so `steal_and_sell_car` forces a Map-Card verification even if stale GPS=1.00 lingered!
    let boardExtremeBoxSec = 0;
    let boardOwnOrHeavySec = 0;
    let boardTallHintSec = 0;
    let sawKeyClonePrompt = false;
    function hasCommercialTruckLiveryOcrSteal(obsO) {
      if (!obsO || typeof obsO !== "object") return false;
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

    // FSM v232g (#2917 E336 P0 #1 — Perspective-Blind `isOversizedCommercial` Luxury SUV/Sedan Cure):
    // Close luxury SUVs/sedans (`c02` Escalade `ar=2.49, topY=0.29`, `c03` Black SUV `ar=2.12, topY=0.32`,
    // `c03` G-Wagon `ar=2.31, topY=0.24`, `c04` merged sedans `ar=3.00, topY=0.32`) MUST NEVER be aborted by
    // `isOversizedCommercial` / `egoTallBoxy` when live door-unlock OCR (`複製鑰匙`/`勾門鎖`/`撬鎖`) is present
    // without commercial livery OR when `cars[0]` has wide passenger proportions (`aspectRatio >= 1.85 && topY > 0.16`)!
    // Preserves 100% of Iron Law #1/#2 gates (real PHANTOM/18-wheeler semis have `ar <= 1.65` or `topY <= 0.15`,
    // commercial livery OCR, yellow heavy equip, and Own Red SUV).
    function isTopDownCameraSteal(obsTd) {
      if (!obsTd || typeof obsTd !== "object") return false;
      return Boolean(
        obsTd.topDownActive === true ||
        (obsTd.bev && obsTd.bev.topDownActive === true) ||
        (obsTd.bev25cm && obsTd.bev25cm.topDownActive === true) ||
        (obsTd.dynamicTruth && obsTd.dynamicTruth.topDownActive === true)
      );
    }

    function hasLiveDoorUnlockOcrStealGuard(obsD) {
      if (!obsD || typeof obsD !== "object") return false;
      const fieldsD = [obsD.v3LiveOCRSample, obsD.ocrText, obsD.hudText];
      for (let fi = 0; fi < fieldsD.length; fi++) {
        const valD = fieldsD[fi];
        if (!valD) continue;
        const txtD = Array.isArray(valD) ? valD.join(" ") : String(valD);
        if (
          txtD.indexOf("複製鑰匙") >= 0 ||
          txtD.indexOf("鑰匙複製器") >= 0 ||
          txtD.indexOf("鑰匙複製") >= 0 ||
          txtD.indexOf("复制钥匙") >= 0 ||
          txtD.indexOf("钥匙复制器") >= 0 ||
          txtD.indexOf("钥匙复制") >= 0 ||
          txtD.indexOf("勾門鎖") >= 0 ||
          txtD.indexOf("勾車鎖") >= 0 ||
          txtD.indexOf("撬鎖") >= 0 ||
          txtD.indexOf("撬開") >= 0 ||
          txtD.indexOf("解鎖車門") >= 0 ||
          txtD.indexOf("破窗") >= 0
        ) {
          return true;
        }
      }
      return false;
    }

    // FSM v232k R2 (#2990/#2997 E341 P0 #1 — Top-Down Camera & Live Door-Unlock OCR Commercial Seal Exemption, 1:1 w/ BEV V3.8w!):
    // Require `dist < 0.35` on BOTH exemptions (matching V3MetalLaneCurbSensor.swift:185-190):
    //   (a) live door-unlock OCR (`複製鑰匙`/`勾門鎖`/`撬鎖`/`破窗`) without commercial livery AND `dist < 0.35`, OR
    //   (b) `topDownActive === true` without commercial livery AND `dist < 0.35 && area >= 0.15` (E341 c05 Macan
    //       `dist=0.03..0.22, area=0.169..0.370`, preserving 100% of E339 EV3 c06 18-wheeler belly & distant `dist>=0.35` semis)!
    function isCloseDistUnder35Steal(objD) {
      if (!objD || typeof objD !== "object") return true;
      if (objD.dist === undefined || objD.dist === null || !Number.isFinite(Number(objD.dist))) return true;
      return Number(objD.dist) < 0.35;
    }

    function isTopEdgeSemiTrailerShapeSteal(cb, obsCtx) {
      if (!cb || typeof cb !== "object") return false;
      const hasTopT = cb.topY !== undefined && cb.topY !== null && Number.isFinite(Number(cb.topY));
      const cTopY = hasTopT ? Number(cb.topY) : 1.0;
      const cH = Number(cb.h !== undefined ? cb.h : cb.heightFrac) || 0.0;
      const cW = Number(cb.w) || 0.0;
      const cArea = Number(cb.area) || (cW * cH);
      if (obsCtx && typeof obsCtx === "object" && isCloseDistUnder35Steal(cb) && !hasCommercialTruckLiveryOcrSteal(obsCtx)) {
        if (hasLiveDoorUnlockOcrStealGuard(obsCtx)) return false;
        if (isTopDownCameraSteal(obsCtx) && cArea >= 0.15) return false;
      }
      return Boolean(hasTopT && cTopY <= 0.02 && cH >= 0.40 && (cArea === 0 || cArea >= 0.08));
    }

    function isWidePassengerCarShapeSteal(cb, obsCtx) {
      if (!cb || typeof cb !== "object") return false;
      if (isTopEdgeSemiTrailerShapeSteal(cb, obsCtx)) return false;
      if (cb.isYellowHeavyEquip === true || cb.isOwnRedSuvRisk === true) return false;
      const hasArW = cb.aspectRatio !== undefined && cb.aspectRatio !== null && Number.isFinite(Number(cb.aspectRatio));
      const hasTopW = cb.topY !== undefined && cb.topY !== null && Number.isFinite(Number(cb.topY));
      if (!hasArW || !hasTopW) return false;
      return Boolean(Number(cb.aspectRatio) >= 1.85 && Number(cb.topY) > 0.16);
    }

    function updateBoardCommercialGuard(obsB, dtB) {
      if (globalShadow || !obsB) return null;
      const trB = (obsB.traffic && typeof obsB.traffic === "object") ? obsB.traffic : null;
      const evB = (trB && trB.egoVehicle && typeof trB.egoVehicle === "object") ? trB.egoVehicle : null;
      const covB = trB ? (Number(trB.egoCarCoverage) || 0) : 0;
      const C_st = globalThis.__FSM_DRIVING_CORE__;
      const clsB = (C_st && typeof C_st.inspectEgoVehicleClass === "function") ? C_st.inspectEgoVehicleClass(obsB) : null;
      const hasLiveryOcrB = hasCommercialTruckLiveryOcrSteal(obsB);
      const hasHeavyPromptB = Boolean(clsB && (clsB.heavyWorkPrompt || clsB.trailerDetachPrompt));
      let maxCloseCarAreaB = 0.0;
      let hasCloseDistCarB = false;
      if (trB && Array.isArray(trB.cars)) {
        for (let ciA = 0; ciA < trB.cars.length; ciA++) {
          const ca = trB.cars[ciA];
          if (!ca || typeof ca !== "object") continue;
          if (!isCloseDistUnder35Steal(ca)) continue;
          hasCloseDistCarB = true;
          const aVal = Number(ca.area) || ((Number(ca.w) || 0) * (Number(ca.h !== undefined ? ca.h : ca.heightFrac) || 0));
          if (aVal > maxCloseCarAreaB) maxCloseCarAreaB = aVal;
        }
      }
      if (trB && trB.parkedCarTarget && trB.parkedCarTarget.present === true && isCloseDistUnder35Steal(trB.parkedCarTarget)) {
        hasCloseDistCarB = true;
        const pkA = Number(trB.parkedCarTarget.area) || 0;
        if (pkA > maxCloseCarAreaB) maxCloseCarAreaB = pkA;
      }
      const hasOnlyDistantCarsB = Boolean(trB && Array.isArray(trB.cars) && trB.cars.length > 0 && !hasCloseDistCarB);
      const topDownCloseSuvB = Boolean(isTopDownCameraSteal(obsB) && maxCloseCarAreaB >= 0.15);
      const doorUnlockCloseB = Boolean((hasLiveDoorUnlockOcrStealGuard(obsB) || sawKeyClonePrompt) && !hasOnlyDistantCarsB);
      const topDownOrDoorNoLiveryB = Boolean(
        (topDownCloseSuvB || doorUnlockCloseB) &&
        !hasLiveryOcrB &&
        !hasHeavyPromptB
      );
      const hasTopEdgeSemiInCarsB = Boolean(
        !topDownOrDoorNoLiveryB &&
        trB && Array.isArray(trB.cars) && trB.cars.some((cb) => {
          if (!cb || typeof cb !== "object") return false;
          if (isTopEdgeSemiTrailerShapeSteal(cb, obsB)) return true;
          const hasTopC = cb.topY !== undefined && cb.topY !== null && Number.isFinite(Number(cb.topY));
          const cTopC = hasTopC ? Number(cb.topY) : 1.0;
          const cHC = Number(cb.h !== undefined ? cb.h : cb.heightFrac) || 0.0;
          const cDistC = Number.isFinite(Number(cb.dist)) ? Number(cb.dist) : 0.30;
          return Boolean(cb.isOversizedCommercial === true && hasTopC && cTopC <= 0.05 && cHC >= 0.42 && cDistC <= 0.50);
        })
      );
      const hasTopEdgeSemiNowB = Boolean(
        !topDownOrDoorNoLiveryB && (
          hasTopEdgeSemiInCarsB ||
          (trB && trB.parkedCarTarget && trB.parkedCarTarget.present === true && isTopEdgeSemiTrailerShapeSteal(trB.parkedCarTarget, obsB))
        )
      );
      const liveDoorNoCommercialOcrB = Boolean(
        !hasTopEdgeSemiNowB &&
        topDownOrDoorNoLiveryB
      );
      const primaryWidePassengerB = Boolean(
        !hasTopEdgeSemiNowB &&
        trB && Array.isArray(trB.cars) && trB.cars.length > 0 &&
        isWidePassengerCarShapeSteal(trB.cars[0], obsB) &&
        !hasLiveryOcrB &&
        !hasHeavyPromptB
      );
      const exemptOversizedPassengerB = Boolean(liveDoorNoCommercialOcrB || primaryWidePassengerB);
      if (evB && evB.egoTallBoxy === true && !exemptOversizedPassengerB) {
        boardTallHintSec += dtB;
      }
      const extremeBoxB = Boolean(
        !exemptOversizedPassengerB &&
        evB &&
        evB.egoTallBoxy === true &&
        Number(evB.egoTopY) > 0 && Number(evB.egoTopY) <= 0.36 &&
        Number(evB.egoHeightFrac) >= 0.55 &&
        covB >= 0.45
      );
      if (extremeBoxB) boardExtremeBoxSec += dtB;
      else boardExtremeBoxSec = Math.max(0, boardExtremeBoxSec - dtB * 0.5);
      // FSM v230g (#2449 — Pre-entry Own Red SUV filter in `steal_car.js`!):
      // Reject Jason's own Red SUV BEFORE pressing `triangle` when parkedCarTarget / egoVehicle / cars[]
      // indicates Own Red SUV with no competing non-red sedan!
      let ownRedCarPreBoardB = false;
      if (trB && obsB.s1 !== "in_vehicle") {
        if (trB.parkedCarTarget && trB.parkedCarTarget.present === true && trB.parkedCarTarget.isOwnRedSuvRisk === true) {
          ownRedCarPreBoardB = true;
        } else if (evB && (evB.egoOwnRedSuvRisk === true || ((Number(evB.egoRedFrac) || 0) >= 0.18 && covB >= 0.20))) {
          ownRedCarPreBoardB = true;
        } else if (Array.isArray(trB.cars) && trB.cars.length > 0) {
          let hasNonRedSedanB = false;
          let hasCloseOwnRedB = false;
          for (let ciR = 0; ciR < trB.cars.length; ciR++) {
            const cr = trB.cars[ciR];
            if (!cr) continue;
            if (cr.isSedanCandidate === true && cr.isOwnRedSuvRisk !== true && cr.isOversizedCommercial !== true && (Number(cr.area) || 0) >= 0.03) {
              hasNonRedSedanB = true;
            }
            if (cr.isOwnRedSuvRisk === true && (Number(cr.area) || 0) >= 0.06 && (Number.isFinite(Number(cr.dist)) ? Number(cr.dist) : 1.0) <= 0.40) {
              hasCloseOwnRedB = true;
            }
          }
          if (hasCloseOwnRedB && !hasNonRedSedanB) ownRedCarPreBoardB = true;
        }
      }
      const isOwnB = Boolean((clsB && clsB.ownRedSuv) || ownRedCarPreBoardB);
      // FSM v225c (#2276 P1 — E287 c06..c07 18-wheeler semi-truck cab pre-board reject!):
      // Detect close towering semi-truck cabs (`isOversizedCommercial && !isSedanCandidate && area>=0.14 && h>=0.55 && topY<=0.08 && dist<=0.40`,
      // with no competing sedan box) BEFORE boarding & wasting 105s in a loading bay!
      let semiCabPreBoardB = false;
      if (!exemptOversizedPassengerB && trB && Array.isArray(trB.cars) && trB.cars.length > 0 && obsB.s1 !== "in_vehicle") {
        let hasSedanCompetingB = false;
        for (let ciB = 0; ciB < trB.cars.length; ciB++) {
          const cb = trB.cars[ciB];
          if (!cb) continue;
          if (isTopEdgeSemiTrailerShapeSteal(cb, obsB)) continue;
          if (cb.isSedanCandidate === true && cb.isOversizedCommercial !== true && (Number(cb.area) || 0) >= 0.03) {
            hasSedanCompetingB = true;
            break;
          }
        }
        if (!hasSedanCompetingB) {
          for (let ciB = 0; ciB < trB.cars.length; ciB++) {
            const cb = trB.cars[ciB];
            if (!cb) continue;
            if (isTopEdgeSemiTrailerShapeSteal(cb, obsB)) {
              semiCabPreBoardB = true;
              break;
            }
            if (isWidePassengerCarShapeSteal(cb, obsB)) continue;
            const cH = Number(cb.h !== undefined ? cb.h : cb.heightFrac) || 0;
            const cW = Number(cb.w) || 0;
            const cTopY = (cb.topY !== undefined && cb.topY !== null && Number.isFinite(Number(cb.topY))) ? Number(cb.topY) : 1.0;
            const cAr = (cb.aspectRatio !== undefined && cb.aspectRatio !== null && Number.isFinite(Number(cb.aspectRatio))) ? Number(cb.aspectRatio) : 1.0;
            const cDist = Number.isFinite(Number(cb.dist)) ? Number(cb.dist) : 0.30;
            const cAreaB = Number(cb.area) || (cW * cH);
            if (
              cb.isOversizedCommercial === true &&
              cb.isSedanCandidate !== true &&
              cDist <= 0.50 && (
                (cTopY <= 0.05 && cH >= 0.42) ||
                (cAreaB >= 0.14 && cH >= 0.55 && cTopY <= 0.08) ||
                (cAreaB >= 0.16 && cH >= 0.54 && cW >= 0.49) ||
                (cAreaB >= 0.09 && cH >= 0.68 && cTopY <= 0.24 && cAr <= 1.2)
              )
            ) {
              semiCabPreBoardB = true;
              break;
            }
          }
        }
      }
      const isHeavyB = Boolean(
        semiCabPreBoardB ||
        hasLiveryOcrB ||
        hasHeavyPromptB ||
        (evB && (
          evB.egoYellowHeavy === true ||
          (evB.egoOversizedCommercial === true && !exemptOversizedPassengerB) ||
          (Number(evB.egoYellowFrac) || 0) >= 0.18
        ))
      );
      if (isOwnB || isHeavyB) boardOwnOrHeavySec += dtB;
      else boardOwnOrHeavySec = Math.max(0, boardOwnOrHeavySec - dtB * 0.5);
      if ((boardOwnOrHeavySec + 1e-6) >= 0.35) {
        // FSM v230p (#2648 #3): Blacklist vetoed own-Red-SUV / commercial vehicle for 15s & prune spatial memory
        // so `lock_and_approach_target` NEVER ping-pongs back onto the exact same vetoed car!
        const curTgtVeto = (
          globalThis.__FSM_BEV_TARGET__ &&
          typeof globalThis.__FSM_BEV_TARGET__ === "object" &&
          globalThis.__FSM_BEV_TARGET__.active === true &&
          globalThis.__FSM_BEV_TARGET__.kind === "car"
        ) ? globalThis.__FSM_BEV_TARGET__ : null;
        const blFwdV = (curTgtVeto && Number.isFinite(Number(curTgtVeto.fwdM))) ? Number(curTgtVeto.fwdM) : 2.2;
        const blLatV = (curTgtVeto && Number.isFinite(Number(curTgtVeto.latM))) ? Number(curTgtVeto.latM) : 0.0;
        if (!Array.isArray(globalThis.__FSM_BLACKLISTED_CARS__)) globalThis.__FSM_BLACKLISTED_CARS__ = [];
        const blArrV = globalThis.__FSM_BLACKLISTED_CARS__;
        let updatedBlV = false;
        for (let bi = 0; bi < blArrV.length; bi++) {
          if (blArrV[bi] && Math.hypot(blArrV[bi].fwdM - blFwdV, blArrV[bi].latM - blLatV) <= 3.5) {
            blArrV[bi].fwdM = blFwdV;
            blArrV[bi].latM = blLatV;
            blArrV[bi].ttlSec = 15.0;
            updatedBlV = true;
            break;
          }
        }
        if (!updatedBlV) {
          blArrV.push({ fwdM: blFwdV, latM: blLatV, ttlSec: 15.0 });
          if (blArrV.length > 8) blArrV.shift();
        }
        if (Array.isArray(globalThis.__FSM_REMEMBERED_CARS__)) {
          const remArrV = globalThis.__FSM_REMEMBERED_CARS__;
          for (let ri = remArrV.length - 1; ri >= 0; ri--) {
            if (remArrV[ri] && Math.hypot(remArrV[ri].fwdM - blFwdV, remArrV[ri].latM - blLatV) <= 4.5) {
              remArrV.splice(ri, 1);
            }
          }
        }
        globalThis.__FSM_BEV_TARGET__ = null;
        return {
          ok: false,
          reason: isOwnB ? "own_red_suv_steal_veto" : "unsellable_commercial_steal_veto",
          unsellableCommercialVetoed: !isOwnB,
          ownRedSuvVetoed: isOwnB,
          airStealVetoed: true,
          sawTallBoxyDuringBoard: boardTallHintSec >= 0.60,
          hotwired: false,
          canceledLockpickUI: false,
          brokeWindow: false,
        };
      }
      if ((boardExtremeBoxSec + 1e-6) >= 1.20) {
        return {
          ok: false,
          reason: "unsellable_commercial_steal_veto",
          unsellableCommercialVetoed: true,
          ownRedSuvVetoed: false,
          airStealVetoed: true,
          sawTallBoxyDuringBoard: true,
          hotwired: false,
          canceledLockpickUI: false,
          brokeWindow: false,
        };
      }
      return null;
    }

    // FSM v235v (E439 c01 f=2761..2785 exterior `勾門鎖`/`破窗` S1 `in_vehicle` false-seated break-window skip cure):
    // When Jason is standing OUTSIDE a locked car door with live exterior prompt OCR (`勾門鎖`/`破窗`/`複製鑰匙`/`撬鎖`)
    // and the engine is NOT genuinely running (`!genuineEngineNow && !physEngineActive && !lockpickUnlockedSeatedTrust`),
    // a 0.45s S1 `in_vehicle` flicker right after camera re-level MUST NOT satisfy `checkSeatedNow` and skip
    // `steal_break_window` (`□`) into blind `steal_k3_hotwire` while standing outside!
    var lockpickUnlockedSeatedTrust = false;
    function hasExteriorDoorLockpickOcr(obs) {
      if (!obs || typeof obs !== "object") return false;
      const arr = Array.isArray(obs.v3LiveOCRSample) ? obs.v3LiveOCRSample : [];
      if (arr.length === 0) return false;
      const raw = arr.join(" ");
      const cmp = raw.replace(/\s+/g, "");
      return Boolean(
        cmp.indexOf("勾門鎖") >= 0 ||
        cmp.indexOf("破窗") >= 0 ||
        cmp.indexOf("複製鑰匙") >= 0 ||
        cmp.indexOf("撬鎖") >= 0 ||
        /pick\s*lock|break\s*window|clone\s*key/i.test(raw)
      );
    }

    function computeNeedSeatedConfirmSec(obs) {
      if (c.seatedConfirmSec !== undefined) return effectiveSeatedConfirmSec;
      const trS = (obs && obs.traffic && typeof obs.traffic === "object") ? obs.traffic : null;
      const visS = Boolean(trS && trS.egoCarVisible === true);
      const covS = trS && Number.isFinite(Number(trS.egoCarCoverage)) ? Number(trS.egoCarCoverage) : 0.0;
      if (visS && covS >= 0.45) return Math.min(effectiveSeatedConfirmSec, 0.45);
      return effectiveSeatedConfirmSec;
    }

    function updateSeatedDebounce(obs, dtStep) {
      if (!obs) {
        inVehStreakSec = 0.0;
        return false;
      }
      if (obs.engineRunning === false) staleEngineAtOnFootStart = false;
      else if (obs.s1 === "on_foot" && obs.engineRunning === true) staleEngineAtOnFootStart = true;
      const genuineEngineNow = Boolean(obs.engineRunning === true && !staleEngineAtOnFootStart);
      const dtSeat = (obs.dynamicTruth && typeof obs.dynamicTruth === "object") ? obs.dynamicTruth : null;
      if (
        !genuineEngineNow &&
        !(dtSeat && dtSeat.physEngineActive === true) &&
        !lockpickUnlockedSeatedTrust &&
        hasExteriorDoorLockpickOcr(obs)
      ) {
        inVehStreakSec = 0.0;
        return false;
      }
      const needSec = computeNeedSeatedConfirmSec(obs);
      if (obs.s1 === "in_vehicle") {
        if (genuineEngineNow) {
          inVehStreakSec = Math.max(inVehStreakSec, effectiveSeatedConfirmSec);
          return true;
        }
        inVehStreakSec += (dtStep > 0 ? dtStep : stepDt(obs));
      } else {
        inVehStreakSec = 0.0;
      }
      if (obs.s1 === "in_vehicle" && (inVehStreakSec + 1e-6) >= needSec) return true;
      return genuineEngineNow && (Number(obs.motion) || 0) >= 0.5 && obs.s1 !== "on_foot" && obs.s1 !== "menu";
    }

    function isImmediatelySeatedForTriRelease(obs) {
      if (!obs) return false;
      if (obs.s1 === "in_vehicle") return true;
      const dtS = (obs.dynamicTruth && typeof obs.dynamicTruth === "object") ? obs.dynamicTruth : null;
      if (dtS && dtS.physSeatedInCar === true) return true;
      return false;
    }

    function checkSeatedNow(obs) {
      if (!obs) return false;
      if (obs.engineRunning === false) staleEngineAtOnFootStart = false;
      else if (obs.s1 === "on_foot" && obs.engineRunning === true) staleEngineAtOnFootStart = true;
      const genuineEngineNow = Boolean(obs.engineRunning === true && !staleEngineAtOnFootStart);
      const dtSeatC = (obs.dynamicTruth && typeof obs.dynamicTruth === "object") ? obs.dynamicTruth : null;
      if (
        !genuineEngineNow &&
        !(dtSeatC && dtSeatC.physEngineActive === true) &&
        !lockpickUnlockedSeatedTrust &&
        hasExteriorDoorLockpickOcr(obs)
      ) {
        return false;
      }
      const needSec = computeNeedSeatedConfirmSec(obs);
      if (obs.s1 === "in_vehicle" && (genuineEngineNow || (inVehStreakSec + 1e-6) >= needSec)) return true;
      return genuineEngineNow && (Number(obs.motion) || 0) >= 0.5 && obs.s1 !== "on_foot" && obs.s1 !== "menu";
    }

    // Global allOff / dryRun shadow mode: full passthrough without button injection
    if (globalShadow) {
      let elapsed = 0;
      while (elapsed < o.shadowLockpickSec) {
        if (isSeated(ctx.obs)) {
          return { ok: true, reason: "shadow_already_seated", bypassed: true, elapsed: elapsed };
        }
        yield Object.assign(copyMlAct(ctx.obs.mlAct, "neg:steal_car_shadow"), { allowUnmaskedNegSample: true });
        elapsed += stepDt(ctx.obs);
      }
      return { ok: false, reason: "steal_car_shadow_bypass", bypassed: true, elapsed: elapsed };
    }

    // Pit Stop 58 (#721 Epoch 58 c04/c06/c07 24/7 convenience store candy-rack lockpick & indoor back-room veto):
    // HARD VETO entering steal_car / qte_lockpick when `s1 === "indoors"` OR when explicit road+vehicle semseg
    // BOTH confirm zero road & zero vehicle (`roadFrac < 0.02 && vehFrac < 0.02`) while not seated in a vehicle!
    const hasExplicitRoadVehIndoor = Boolean(
      ctx.obs &&
      ctx.obs.roadFrac !== undefined && ctx.obs.roadFrac !== null && Number.isFinite(Number(ctx.obs.roadFrac)) &&
      ctx.obs.vehFrac !== undefined && ctx.obs.vehFrac !== null && Number.isFinite(Number(ctx.obs.vehFrac))
    );
    const indoorNoCarStealVeto = Boolean(
      ctx.obs &&
      !o.allowIndoorSteal &&
      (
        ctx.obs.s1 === "indoors" ||
        (!c.justDockedAtDoor && hasExplicitRoadVehIndoor && Number(ctx.obs.roadFrac) < 0.02 && Number(ctx.obs.vehFrac) < 0.02 && ctx.obs.s1 !== "in_vehicle")
      )
    );
    if (indoorNoCarStealVeto) {
      return {
        ok: false,
        reason: ctx.obs.s1 === "indoors" ? "indoor_steal_vetoed" : "zero_road_veh_steal_vetoed",
        triAttempted: false,
        lockpickAttempted: false,
        hotwired: false,
        canceledLockpickUI: false,
        brokeWindow: false,
      };
    }

    // FSM v232l (#3014 E344 c08 P0 #1 — Post-Bailout Close-Car Reboard Lockout Belt-and-Suspenders):
    // Refuse to press `triangle` on a close car (`dist < 0.35` or `vehFrac >= 0.08`) while the 18s post-bailout
    // reboard lockout is still active (cleared early once measured walk-away >= 6.0m or `vehFrac < 0.08` >= 2.0s).
    if (!globalShadow && ctx.obs && ctx.obs.s1 === "on_foot") {
      const lockSp = globalThis.__FSM_LOCK_SPATIAL__;
      const blockedReboardNow = Boolean(
        globalThis.__FSM_POST_BAILOUT_REBOARD_LOCKOUT__ &&
        globalThis.__FSM_POST_BAILOUT_REBOARD_LOCKOUT__.active === true &&
        Number(globalThis.__FSM_POST_BAILOUT_REBOARD_LOCKOUT__.ttlSec) > 0.0 && (
          (lockSp && typeof lockSp.isBlockedByPostBailoutLockout === "function")
            ? lockSp.isBlockedByPostBailoutLockout(ctx.obs, null)
            : true
        )
      );
      if (blockedReboardNow) {
        return {
          ok: false,
          reason: "post_bailout_reboard_lockout_veto",
          airStealVetoed: true,
          triAttempted: false,
          lockpickAttempted: false,
          hotwired: false,
          canceledLockpickUI: false,
          brokeWindow: false,
        };
      }
    }

    // FSM v230g (#2449) + FSM v230x (#2745 P0 #2b — E325 c04 PHANTOM semi pre-triangle reject!):
    // Immediate pre-entry own-Red-SUV & oversized commercial semi-cab/livery veto BEFORE pressing `triangle` once on foot!
    if (!globalShadow && ctx.obs && ctx.obs.s1 === "on_foot") {
      const preOwnVeto = updateBoardCommercialGuard(ctx.obs, 0.40);
      if (preOwnVeto && (preOwnVeto.ownRedSuvVetoed || preOwnVeto.unsellableCommercialVetoed)) {
        return preOwnVeto;
      }
      boardOwnOrHeavySec = 0;
    }

    // FSM v230o (#2630) + FSM v230p (#2649/#2651 D4A): Pin active `"car"` bevTarget beacon stably across
    // `steal_wake_cam` / `steal_wake_cam_wait` / `steal_hold_tri` / `lockpick_wait_ring` / `steal_hold_tri_retry` /
    // `pos:steal_key_clone_tri` so `bevTarget` NEVER flickers to a 12m background car mid-steal!
    // Also clamp beacon <= 2.2m when physically touching the car (`vf >= 0.25 && cov >= 0.45`), and veto genuine
    // empty-air `△` when target is > 3.2m away with no door prompt and `vf < 0.12 && cov < 0.25`!
    let pinnedStealBevTarget = (
      globalThis.__FSM_BEV_TARGET__ &&
      typeof globalThis.__FSM_BEV_TARGET__ === "object" &&
      globalThis.__FSM_BEV_TARGET__.active === true &&
      globalThis.__FSM_BEV_TARGET__.kind === "car"
    ) ? Object.assign({}, globalThis.__FSM_BEV_TARGET__) : null;
    if (ctx.obs && ctx.obs.s1 === "on_foot" && !globalShadow) {
      const trPin = (ctx.obs.traffic && typeof ctx.obs.traffic === "object") ? ctx.obs.traffic : null;
      const vfPin = (ctx.obs.vehFrac !== undefined && ctx.obs.vehFrac !== null && Number.isFinite(Number(ctx.obs.vehFrac))) ? Number(ctx.obs.vehFrac) : -1.0;
      const covPin = (trPin && Number.isFinite(Number(trPin.egoCarCoverage))) ? Number(trPin.egoCarCoverage) : 0.0;
      const hasPromptPin = Boolean(
        Number(ctx.obs.qteCls) === 1 ||
        isKeyClonePromptNow(ctx.obs) ||
        hasBreakWindowPromptOcr(ctx.obs) ||
        hasHookLockPromptOcr(ctx.obs)
      );
      if (pinnedStealBevTarget) {
        const pDist = Math.hypot(Number(pinnedStealBevTarget.fwdM) || 0, Number(pinnedStealBevTarget.latM) || 0);
        if (vfPin >= 0.25 && covPin >= 0.45 && pDist > 2.5) {
          const scPin = 2.2 / Math.max(2.5, pDist);
          pinnedStealBevTarget.fwdM = Number(((Number(pinnedStealBevTarget.fwdM) || 2.0) * scPin).toFixed(2));
          pinnedStealBevTarget.latM = Number(((Number(pinnedStealBevTarget.latM) || 0.0) * scPin).toFixed(2));
        } else if (!c.assumeAtDoor && !c.justDockedAtDoor && !hasPromptPin && vfPin >= 0 && vfPin < 0.12 && covPin < 0.25 && pDist > 3.2) {
          return {
            ok: false,
            reason: "target_too_far_empty_air_veto",
            airStealVetoed: true,
            triAttempted: false,
            lockpickAttempted: false,
            hotwired: false,
            canceledLockpickUI: false,
            brokeWindow: false,
          };
        }
      } else if (!c.assumeAtDoor && !c.justDockedAtDoor && !hasPromptPin && vfPin >= 0 && vfPin < 0.12 && covPin < 0.25 && trPin && trPin.parkedCarTarget && trPin.parkedCarTarget.present === true) {
        const pkDistM = 2.0 + Math.max(0, Math.min(1, Number(trPin.parkedCarTarget.dist) || 0)) * 20.0;
        if (pkDistM > 3.2) {
          return {
            ok: false,
            reason: "target_too_far_empty_air_veto",
            airStealVetoed: true,
            triAttempted: false,
            lockpickAttempted: false,
            hotwired: false,
            canceledLockpickUI: false,
            brokeWindow: false,
          };
        }
      }
    }
    function withPinnedStealTarget(actObj) {
      if (pinnedStealBevTarget && (!ctx.obs || ctx.obs.s1 !== "in_vehicle")) {
        globalThis.__FSM_BEV_TARGET__ = pinnedStealBevTarget;
        actObj.bevTarget = pinnedStealBevTarget;
      }
      return actObj;
    }

    // v170-keyclone-rring (#1369/#1372/#1373) + FSM v225l (#2375 P0 #1 — E296 c01 Macan `△ 複製鑰匙` cure!):
    // Whenever `複製鑰匙` / `鑰匙複製器` is detected, ALWAYS use `△` (`triangle`) ONLY and HARD-VETO `□` (`steal_break_window`)!
    // Right after `pos:steal_key_clone_tri` opens the `(R)` lockpick ring (`LOCKPICK_RING_SIG >= 0.45 || tdScore >= 0.55 || qteCls >= 1`),
    // ALWAYS invoke `qte_lockpick` (`isKeyCloneAttempt: true`) to sweep & solve the open `(R)` ring instead of returning `ok: false`!
    function isKeyClonePromptNow(obsK) {
      const C_kc = globalThis.__FSM_DRIVING_CORE__;
      return Boolean(C_kc && typeof C_kc.detectKeyClonePromptOcr === "function" && C_kc.detectKeyClonePromptOcr(obsK));
    }
    function hasBreakWindowPromptOcr(obsB) {
      if (!obsB || typeof obsB !== "object") return false;
      if (obsB.s1 === "menu" || obsB.s1 === "map") return false;
      const fields = [obsB.v3LiveOCRSample, obsB.ocrText, obsB.hudText];
      for (let i = 0; i < fields.length; i++) {
        const val = fields[i];
        if (!val) continue;
        const txt = Array.isArray(val) ? val.join(" ") : String(val);
        if (txt.indexOf("破窗") >= 0) return true;
      }
      return false;
    }
    function hasHookLockPromptOcr(obsH) {
      if (!obsH || typeof obsH !== "object") return false;
      if (obsH.s1 === "menu" || obsH.s1 === "map") return false;
      const fields = [obsH.v3LiveOCRSample, obsH.ocrText, obsH.hudText];
      for (let i = 0; i < fields.length; i++) {
        const val = fields[i];
        if (!val) continue;
        const txt = Array.isArray(val) ? val.join(" ") : String(val);
        if (txt.indexOf("勾門鎖") >= 0 || txt.indexOf("勾車鎖") >= 0 || txt.indexOf("撬開") >= 0 || txt.indexOf("撬鎖") >= 0 || txt.indexOf("解鎖車門") >= 0) return true;
      }
      return false;
    }
    let sawBreakWindowPrompt = hasBreakWindowPromptOcr(ctx.obs);
    let sawHookLockPrompt = hasHookLockPromptOcr(ctx.obs);
    function sampleKeyCloneOcrFlags(obsK) {
      if (isKeyClonePromptNow(obsK)) sawKeyClonePrompt = true;
      if (hasBreakWindowPromptOcr(obsK)) sawBreakWindowPrompt = true;
      if (hasHookLockPromptOcr(obsK)) sawHookLockPrompt = true;
    }
    function hasKeyCloneRingNow(cObj) {
      const ob = cObj && cObj.obs ? cObj.obs : null;
      const lpSig = globalThis.LOCKPICK_RING_SIG || null;
      const lpSc = (lpSig && Array.isArray(lpSig.roi) && cObj && cObj.cv && typeof cObj.cv.match === "function")
        ? (Number(cObj.cv.match(lpSig.roi, lpSig)) || 0.0) : 0.0;
      const tdSc = matchTopdownHotwireSig(cObj);
      const qteClsV = ob ? (Number(ob.qteCls) || 0) : 0;
      // FSM v232r (E352 c01 Silver G-Wagon cure): An exterior `on_foot` door prompt (`複製鑰匙 / 破窗`)
      // is NEVER an in-cab top-down ignition screen (`3d`). Suppress false `tdSc >= 0.55` roof glare matches
      // while standing outside with the door prompt visible so `qte_lockpick` does not exit in 0.67s via `ignition_ring_cleared`!
      const exteriorDoorPromptOnFoot = Boolean(
        ob && ob.s1 === "on_foot" && (isKeyClonePromptNow(ob) || hasBreakWindowPromptOcr(ob))
      );
      const isTopdownNow = Boolean(tdSc >= 0.55 && !exteriorDoorPromptOnFoot);
      return {
        open: Boolean(lpSc >= 0.45 || isTopdownNow || qteClsV >= 1),
        isTopdown: isTopdownNow,
        lpSc: lpSc,
        tdSc: tdSc,
        qteClsV: qteClsV,
      };
    }
    function* trySolveKeyCloneRingAndSeat() {
      if (checkSeatedNow(ctx.obs) || !toggles.doorLockpickQTE) return null;
      const kcRing = hasKeyCloneRingNow(ctx);
      if (!kcRing.open) return null;
      const kcLpRes = yield* ctx.call("qte_lockpick", Object.assign(
        {
          isKeyCloneAttempt: true,
          isIgnitionAttempt: kcRing.isTopdown,
          waitRingTimeoutSec: 0.8,
          timeoutSec: o.breakWindowIgnitionTimeoutSec,
        },
        o.lockpick || {}
      ));
      if (kcLpRes && (kcLpRes.inCombat || kcLpRes.knockdownDetected || kcLpRes.reason === "aborted_in_combat" || kcLpRes.reason === "aborted_knockdown_standup")) {
        const kdKc = Boolean(kcLpRes.knockdownDetected);
        return {
          ok: false,
          reason: kdKc ? "aborted_knockdown_standup" : "aborted_in_combat",
          knockdownDetected: kdKc,
          inCombat: true,
          keyCloneDetected: true,
          hotwired: false,
          canceledLockpickUI: false,
          brokeWindow: false,
          lockpick: kcLpRes,
        };
      }
      if (kcLpRes && (kcLpRes.wantedOnFoot || kcLpRes.reason === "aborted_wanted_on_foot")) {
        return {
          ok: false,
          reason: "aborted_wanted_on_foot",
          wantedOnFoot: true,
          keyCloneDetected: true,
          hotwired: false,
          canceledLockpickUI: false,
          brokeWindow: false,
          lockpick: kcLpRes,
        };
      }
      if (kcLpRes && (kcLpRes.unsellableCommercialVetoed || kcLpRes.ownRedSuvVetoed)) {
        return {
          ok: false,
          reason: kcLpRes.reason || "unsellable_commercial_lockpick_veto",
          unsellableCommercialVetoed: Boolean(kcLpRes.unsellableCommercialVetoed),
          ownRedSuvVetoed: Boolean(kcLpRes.ownRedSuvVetoed),
          keyCloneDetected: true,
          hotwired: false,
          canceledLockpickUI: false,
          brokeWindow: false,
          lockpick: kcLpRes,
        };
      }
      if (kcLpRes && kcLpRes.ok) {
        let settleKc = 0;
        let topDownCanopyWaitKc = 0;
        let sawTopDownDuringWaitKc = false;
        while (settleKc < 2.2 && !checkSeatedNow(ctx.obs) && ctx.obs && ctx.obs.s1 !== "menu") {
          yield { buttons: [], stage: "on_foot", tag: "steal_wait_seated" };
          const dtKc = stepDt(ctx.obs);
          settleKc += dtKc;
          sampleKeyCloneOcrFlags(ctx.obs);
          if (updateSeatedDebounce(ctx.obs, dtKc)) break;
          if (isTopDownCameraSteal(ctx.obs)) sawTopDownDuringWaitKc = true;
          if ((isTopDownCameraSteal(ctx.obs) || sawTopDownDuringWaitKc) && ctx.obs.s1 === "on_foot" && ctx.obs.protagonistStandingVisible !== true) {
            topDownCanopyWaitKc += dtKc;
            if ((topDownCanopyWaitKc + 1e-6) >= 1.0) break;
          } else {
            topDownCanopyWaitKc = 0;
          }
        }
        // FSM v232k R2 (#2990/#2997 E341 P0 #2 — Post-(R) lockpick_hold_peak Canopy/Top-Down `r2`/`l2` Vehicle Probe):
        // Under tree canopies (`topDownActive === true` latched across single-frame flickers via `sawTopDownDuringWaitKc`,
        // `s1 === "on_foot"` without `protagonistStandingVisible`), run K6-clean `pos:seated_vehicle_probe_fwd` (`r2=0.55`, 1.4s)
        // -> `pos:seated_vehicle_probe_rev` (`l2=0.85`, 1.2s) BEFORE bailing out of `steal_wait_seated`!
        let kcSeatedByProbe = false;
        if (
          !checkSeatedNow(ctx.obs) &&
          !globalShadow &&
          ctx.obs &&
          ctx.obs.s1 === "on_foot" &&
          ctx.obs.protagonistStandingVisible !== true &&
          (isTopDownCameraSteal(ctx.obs) || sawTopDownDuringWaitKc) &&
          !isStealCombatNow(ctx.obs) &&
          !isStealWantedOnFootNow(ctx.obs)
        ) {
          const C_kcp = globalThis.__FSM_DRIVING_CORE__;
          const optHelpersKcp = globalThis.__FSM_BEV_CBF__ || globalThis.__FSM_OPT_A_HELPERS__;
          const preEgoVisKcp = Boolean(ctx.obs.traffic && ctx.obs.traffic.egoCarVisible === true);
          const kcpCbfState = {};
          let fwdKcpT = 0.0;
          while (
            fwdKcpT < 1.4 &&
            ctx.obs &&
            ctx.obs.s1 !== "menu" &&
            ctx.obs.s1 !== "map" &&
            ctx.obs.s1 !== "in_combat" &&
            ctx.obs.s1 !== "in_water" &&
            ctx.obs.protagonistStandingVisible !== true &&
            !(C_kcp && typeof C_kcp.isOnFootDoorPromptVisible === "function" && C_kcp.isOnFootDoorPromptVisible(ctx.obs))
          ) {
            const pObsK = ctx.obs || {};
            let pLxK = 0.0, pR2K = 0.55, pL2K = 0.0, pTagK = "pos:seated_vehicle_probe_fwd";
            const bevK = (pObsK.bev && typeof pObsK.bev === "object")
              ? pObsK.bev
              : ((pObsK.bev25cm && typeof pObsK.bev25cm === "object") ? pObsK.bev25cm : null);
            if (bevK && optHelpersKcp && typeof optHelpersKcp.computeFinalBevSafetyCBF === "function") {
              const cbfK = optHelpersKcp.computeFinalBevSafetyCBF({
                bev: bevK, state: kcpCbfState, dt: Math.min(Math.max(stepDt(pObsK), 0.005), 0.10),
                hasEgoField: Number.isFinite(Number(pObsK.egoSpeed)), egoSpeed: Math.max(0, Number(pObsK.egoSpeed) || 0),
                actLx: pLxK, actR2: pR2K, actL2: 0.0, canBrakeFwd: false, fwdBrakeCooldownSec: 0.0, isExempt: false,
              });
              if (cbfK && cbfK.applied) { pLxK = cbfK.lx; pR2K = cbfK.r2; pL2K = cbfK.l2; if (cbfK.tag) pTagK = cbfK.tag; }
            }
            yield { lx: pLxK, ly: 0, rx: 0, ry: 0, r2: pR2K, l2: pL2K, buttons: [], stage: "driving", tag: pTagK };
            const dtFk = stepDt(ctx.obs);
            fwdKcpT += dtFk;
            const curK = ctx.obs || {};
            const dtCurK = (curK.dynamicTruth && typeof curK.dynamicTruth === "object") ? curK.dynamicTruth : null;
            const mmCurK = (curK.minimapDiff !== undefined && curK.minimapDiff !== null && Number.isFinite(Number(curK.minimapDiff))) ? Number(curK.minimapDiff) : null;
            if (
              updateSeatedDebounce(curK, dtFk) ||
              checkSeatedNow(curK) ||
              curK.s1 === "in_vehicle" ||
              (dtCurK && dtCurK.physMoving === true) ||
              (!preEgoVisKcp && curK.traffic && curK.traffic.egoCarVisible === true) ||
              (mmCurK !== null && mmCurK >= 0.8)
            ) {
              kcSeatedByProbe = true;
              break;
            }
          }
          if (
            !kcSeatedByProbe &&
            ctx.obs &&
            ctx.obs.s1 !== "menu" &&
            ctx.obs.s1 !== "map" &&
            ctx.obs.s1 !== "in_combat" &&
            ctx.obs.s1 !== "in_water" &&
            ctx.obs.protagonistStandingVisible !== true &&
            !(C_kcp && typeof C_kcp.isOnFootDoorPromptVisible === "function" && C_kcp.isOnFootDoorPromptVisible(ctx.obs))
          ) {
            let revKcpT = 0.0;
            while (
              revKcpT < 1.2 &&
              ctx.obs &&
              ctx.obs.s1 !== "menu" &&
              ctx.obs.s1 !== "map" &&
              ctx.obs.s1 !== "in_combat" &&
              ctx.obs.s1 !== "in_water" &&
              ctx.obs.protagonistStandingVisible !== true &&
              !(C_kcp && typeof C_kcp.isOnFootDoorPromptVisible === "function" && C_kcp.isOnFootDoorPromptVisible(ctx.obs))
            ) {
              yield { lx: 0.55, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0.85, buttons: [], stage: "driving", tag: "pos:seated_vehicle_probe_rev" };
              const dtRk = stepDt(ctx.obs);
              revKcpT += dtRk;
              const curKr = ctx.obs || {};
              const dtCurKr = (curKr.dynamicTruth && typeof curKr.dynamicTruth === "object") ? curKr.dynamicTruth : null;
              const mmCurKr = (curKr.minimapDiff !== undefined && curKr.minimapDiff !== null && Number.isFinite(Number(curKr.minimapDiff))) ? Number(curKr.minimapDiff) : null;
              if (
                updateSeatedDebounce(curKr, dtRk) ||
                checkSeatedNow(curKr) ||
                curKr.s1 === "in_vehicle" ||
                (dtCurKr && dtCurKr.physMoving === true) ||
                (!preEgoVisKcp && curKr.traffic && curKr.traffic.egoCarVisible === true) ||
                (mmCurKr !== null && mmCurKr >= 0.8)
              ) {
                kcSeatedByProbe = true;
                break;
              }
            }
          }
        }
        if (checkSeatedNow(ctx.obs) || kcSeatedByProbe || !hasLiveStealTelemetry) {
          return {
            ok: true,
            reason: "car_stolen",
            keyCloneDetected: true,
            seatedByDriveProbe: kcSeatedByProbe,
            hotwired: kcRing.isTopdown,
            canceledLockpickUI: false,
            brokeWindow: false,
            breakWindowBypassed: false,
            lockpick: kcLpRes,
          };
        }
      }
      // FSM v230h.4 (Gate #51 — E310 c05 silver Mercedes `複製鑰匙 / ◎ 破窗` still-on-foot cure!):
      // After `qte_lockpick` actually engaged a key-clone `(R)` ring and exited while Jason is STILL `on_foot`
      // right beside the sellable sedan (door unlocked or camera swung -> `false_ring_camera_spun`), NEVER bail
      // into false `car_stolen` -> `walk_off_false_vehicle`! Retry clean `△` board first, and if still `on_foot`
      // with explicit `破窗` prompt + `toggles.breakWindowFallback`, execute clean `□ 破窗` window-break fallback!
      if (
        !checkSeatedNow(ctx.obs) &&
        ctx.obs &&
        ctx.obs.s1 === "on_foot" &&
        !isStealCombatNow(ctx.obs) &&
        !isStealWantedOnFootNow(ctx.obs) &&
        !hasCargoPryPromptOcr(ctx.obs)
      ) {
        sampleKeyCloneOcrFlags(ctx.obs);
        const trKcAfter = (ctx.obs.traffic && typeof ctx.obs.traffic === "object") ? ctx.obs.traffic : null;
        const besideCarAfterKc = Boolean(
          isKeyClonePromptNow(ctx.obs) ||
          hasBreakWindowPromptOcr(ctx.obs) ||
          Number(ctx.obs.qteCls) === 1 ||
          (trKcAfter && trKcAfter.egoCarVisible === true && (Number(trKcAfter.egoCarCoverage) || 0) >= 0.30) ||
          (Number(ctx.obs.vehFrac) || 0) >= 0.16
        );
        if (besideCarAfterKc) {
          // FSM v232r (E352 c01 Silver G-Wagon cure) + FSM v235d (E415 c01 dark-blue sedan t=33.6s self-eject cure):
          // Hold `△` long enough (`2.2s`) when `複製鑰匙` prompt is active, BUT release `△` IMMEDIATELY on tick 1
          // whenever `s1 === "in_vehicle"` or `dynamicTruth.physSeatedInCar === true` (NEVER keep holding `△` during
          // `checkSeatedNow` debounce and eject Jason right back out of the car he just boarded!).
          let triBoardKc = 0;
          let triBoardCap = (isKeyClonePromptNow(ctx.obs) || sawKeyClonePrompt) ? 2.2 : 1.2;
          while (triBoardKc < triBoardCap && !checkSeatedNow(ctx.obs) && !isImmediatelySeatedForTriRelease(ctx.obs) && ctx.obs && ctx.obs.s1 !== "menu" && !isStealCombatNow(ctx.obs) && !isStealWantedOnFootNow(ctx.obs)) {
            if (!globalShadow && hasCargoPryPromptOcr(ctx.obs)) return makeCargoPryVetoRes(ctx.obs);
            yield { buttons: ["triangle"], stage: "door_prompt_triangle", tag: "pos:steal_key_clone_board_tri" };
            const dtKb1 = stepDt(ctx.obs);
            triBoardKc += dtKb1;
            sampleKeyCloneOcrFlags(ctx.obs);
            if (isKeyClonePromptNow(ctx.obs)) triBoardCap = 2.2;
            const vKb1 = updateBoardCommercialGuard(ctx.obs, dtKb1);
            if (vKb1) return vKb1;
            updateSeatedDebounce(ctx.obs, dtKb1);
          }
          let setBoardKc = 0;
          while (setBoardKc < 1.6 && !checkSeatedNow(ctx.obs) && ctx.obs && ctx.obs.s1 !== "menu" && !isStealCombatNow(ctx.obs) && !isStealWantedOnFootNow(ctx.obs)) {
            if (!globalShadow && hasCargoPryPromptOcr(ctx.obs)) return makeCargoPryVetoRes(ctx.obs);
            yield { buttons: [], stage: "on_foot", tag: "steal_wait_seated" };
            const dtKb2 = stepDt(ctx.obs);
            setBoardKc += dtKb2;
            sampleKeyCloneOcrFlags(ctx.obs);
            const vKb2 = updateBoardCommercialGuard(ctx.obs, dtKb2);
            if (vKb2) return vKb2;
            if (updateSeatedDebounce(ctx.obs, dtKb2)) break;
          }
          if (checkSeatedNow(ctx.obs)) {
            return {
              ok: true,
              reason: "car_stolen",
              keyCloneDetected: true,
              hotwired: false,
              canceledLockpickUI: false,
              brokeWindow: false,
              breakWindowBypassed: false,
              lockpick: kcLpRes,
            };
          }
          if (
            sawBreakWindowPrompt &&
            toggles.breakWindowFallback &&
            ctx.obs &&
            ctx.obs.s1 === "on_foot" &&
            !isStealCombatNow(ctx.obs) &&
            !isStealWantedOnFootNow(ctx.obs)
          ) {
            let bwKc = 0;
            while (bwKc < o.breakWindowHoldSec && !checkSeatedNow(ctx.obs) && ctx.obs && ctx.obs.s1 !== "menu" && !isStealCombatNow(ctx.obs) && !isStealWantedOnFootNow(ctx.obs)) {
              if (!globalShadow && hasCargoPryPromptOcr(ctx.obs)) return makeCargoPryVetoRes(ctx.obs);
              yield { buttons: ["square"], stage: "qte_mash_square", tag: "steal_break_window" };
              const dtBw1 = stepDt(ctx.obs);
              bwKc += dtBw1;
              const vBw1 = updateBoardCommercialGuard(ctx.obs, dtBw1);
              if (vBw1) return vBw1;
              updateSeatedDebounce(ctx.obs, dtBw1);
            }
            let bwSetKc = 0;
            let bwSawTopdownRing = false;
            let bwLivePromptReappearSec = 0;
            let sawLivePromptAfterBwKc = false;
            while (bwSetKc < Math.min(o.breakWindowSettleSec, 2.6) && !checkSeatedNow(ctx.obs) && ctx.obs && ctx.obs.s1 !== "menu" && !isStealCombatNow(ctx.obs) && !isStealWantedOnFootNow(ctx.obs)) {
              sampleKeyCloneOcrFlags(ctx.obs);
              if (bwSetKc >= 0.8 && (matchTopdownHotwireSig(ctx) >= 0.60 || (ctx.obs.s1 === "in_vehicle" && Number(ctx.obs.qteCls) === 2 && !ctx.obs.engineRunning))) {
                bwSawTopdownRing = true;
                break;
              }
              // FSM v232r (E352 c01 `i=186..200` `['彡複製鑰匙', '◎ 破窗']` live prompt reappearing during settle):
              // Never sit idle and exit `steal_not_seated` -> `3f` walkaway while the door prompt is LIVE on screen!
              if (
                !globalShadow &&
                bwSetKc >= 0.45 &&
                ctx.obs.s1 === "on_foot" &&
                (isKeyClonePromptNow(ctx.obs) || hasBreakWindowPromptOcr(ctx.obs))
              ) {
                bwLivePromptReappearSec += safeDt(ctx.obs);
                if ((bwLivePromptReappearSec + 1e-6) >= 0.25) {
                  sawLivePromptAfterBwKc = true;
                  break;
                }
              } else {
                bwLivePromptReappearSec = 0;
              }
              yield { buttons: [], stage: "qte_mash_square", tag: "steal_break_window_settle" };
              const dtBw2 = stepDt(ctx.obs);
              bwSetKc += dtBw2;
              const vBw2 = updateBoardCommercialGuard(ctx.obs, dtBw2);
              if (vBw2) return vBw2;
              if (updateSeatedDebounce(ctx.obs, dtBw2)) break;
            }
            // FSM v232r: Bounded 1-shot live-prompt completion pass when `複製鑰匙 / 破窗` reappeared right beside
            // the luxury door during `steal_break_window_settle` (`△` full 2.4s hold -> real `(R)` ring if opened ->
            // full 2.2s `□ 破窗` hold if still on foot with live `破窗`). Strictly bounded (runs at most once)!
            if (
              sawLivePromptAfterBwKc &&
              !bwSawTopdownRing &&
              !checkSeatedNow(ctx.obs) &&
              ctx.obs &&
              ctx.obs.s1 === "on_foot" &&
              !isStealCombatNow(ctx.obs) &&
              !isStealWantedOnFootNow(ctx.obs) &&
              !hasCargoPryPromptOcr(ctx.obs)
            ) {
              if (isKeyClonePromptNow(ctx.obs)) {
                let kcRecHold = 0;
                while (kcRecHold < 2.4 && !checkSeatedNow(ctx.obs) && !isImmediatelySeatedForTriRelease(ctx.obs) && ctx.obs && ctx.obs.s1 !== "menu" && !isStealCombatNow(ctx.obs) && !isStealWantedOnFootNow(ctx.obs)) {
                  if (!globalShadow && hasCargoPryPromptOcr(ctx.obs)) return makeCargoPryVetoRes(ctx.obs);
                  yield withPinnedStealTarget({ buttons: ["triangle"], stage: "door_prompt_triangle", tag: "pos:steal_key_clone_tri" });
                  const dtKr1 = stepDt(ctx.obs);
                  kcRecHold += dtKr1;
                  sampleKeyCloneOcrFlags(ctx.obs);
                  const vKr1 = updateBoardCommercialGuard(ctx.obs, dtKr1);
                  if (vKr1) return vKr1;
                  updateSeatedDebounce(ctx.obs, dtKr1);
                }
                let kcRecSettle = 0;
                while (kcRecSettle < 1.2 && !checkSeatedNow(ctx.obs) && ctx.obs && ctx.obs.s1 !== "menu" && !isStealCombatNow(ctx.obs) && !isStealWantedOnFootNow(ctx.obs)) {
                  const rRec = hasKeyCloneRingNow(ctx);
                  if (rRec.lpSc >= 0.45 || rRec.qteClsV === 2) break;
                  yield withPinnedStealTarget({ buttons: [], stage: "door_prompt_triangle", tag: "pos:steal_key_clone_settle" });
                  const dtKr2 = stepDt(ctx.obs);
                  kcRecSettle += dtKr2;
                  sampleKeyCloneOcrFlags(ctx.obs);
                  const vKr2 = updateBoardCommercialGuard(ctx.obs, dtKr2);
                  if (vKr2) return vKr2;
                  if (updateSeatedDebounce(ctx.obs, dtKr2)) break;
                }
                if (checkSeatedNow(ctx.obs)) {
                  return {
                    ok: true,
                    reason: "car_stolen",
                    keyCloneDetected: true,
                    keyCloneLiveRetrySucceeded: true,
                    hotwired: false,
                    canceledLockpickUI: false,
                    brokeWindow: false,
                    breakWindowBypassed: false,
                    lockpick: kcLpRes,
                  };
                }
                const rRecAfter = hasKeyCloneRingNow(ctx);
                if (toggles.doorLockpickQTE && (rRecAfter.lpSc >= 0.45 || rRecAfter.qteClsV === 2) && !isStealCombatNow(ctx.obs) && !isStealWantedOnFootNow(ctx.obs)) {
                  const kcRecLp = yield* ctx.call("qte_lockpick", Object.assign(
                    {
                      isKeyCloneAttempt: true,
                      isIgnitionAttempt: false,
                      waitRingTimeoutSec: 0.8,
                      timeoutSec: o.breakWindowIgnitionTimeoutSec,
                    },
                    o.lockpick || {}
                  ));
                  if (kcRecLp && (kcRecLp.inCombat || kcRecLp.knockdownDetected || kcRecLp.reason === "aborted_in_combat" || kcRecLp.reason === "aborted_knockdown_standup")) {
                    const kdKr = Boolean(kcRecLp.knockdownDetected);
                    return { ok: false, reason: kdKr ? "aborted_knockdown_standup" : "aborted_in_combat", knockdownDetected: kdKr, inCombat: true, keyCloneDetected: true, hotwired: false, canceledLockpickUI: false, brokeWindow: false, lockpick: kcRecLp };
                  }
                  if (kcRecLp && (kcRecLp.wantedOnFoot || kcRecLp.reason === "aborted_wanted_on_foot")) {
                    return { ok: false, reason: "aborted_wanted_on_foot", wantedOnFoot: true, keyCloneDetected: true, hotwired: false, canceledLockpickUI: false, brokeWindow: false, lockpick: kcRecLp };
                  }
                  if (kcRecLp && (kcRecLp.unsellableCommercialVetoed || kcRecLp.ownRedSuvVetoed)) {
                    return { ok: false, reason: kcRecLp.reason || "unsellable_commercial_lockpick_veto", unsellableCommercialVetoed: Boolean(kcRecLp.unsellableCommercialVetoed), ownRedSuvVetoed: Boolean(kcRecLp.ownRedSuvVetoed), keyCloneDetected: true, hotwired: false, canceledLockpickUI: false, brokeWindow: false, lockpick: kcRecLp };
                  }
                  if (kcRecLp && kcRecLp.ok) {
                    let kcRecWait = 0;
                    while (kcRecWait < 1.8 && !checkSeatedNow(ctx.obs) && ctx.obs && ctx.obs.s1 !== "menu") {
                      yield { buttons: [], stage: "on_foot", tag: "steal_wait_seated" };
                      const dtKw = stepDt(ctx.obs);
                      kcRecWait += dtKw;
                      if (updateSeatedDebounce(ctx.obs, dtKw)) break;
                    }
                    if (checkSeatedNow(ctx.obs)) {
                      return {
                        ok: true,
                        reason: "car_stolen",
                        keyCloneDetected: true,
                        keyCloneLiveRetrySucceeded: true,
                        hotwired: false,
                        canceledLockpickUI: false,
                        brokeWindow: false,
                        breakWindowBypassed: false,
                        lockpick: kcRecLp,
                      };
                    }
                  }
                }
              }
              if (
                !checkSeatedNow(ctx.obs) &&
                ctx.obs &&
                ctx.obs.s1 === "on_foot" &&
                hasBreakWindowPromptOcr(ctx.obs) &&
                toggles.breakWindowFallback &&
                !isStealCombatNow(ctx.obs) &&
                !isStealWantedOnFootNow(ctx.obs) &&
                !hasCargoPryPromptOcr(ctx.obs)
              ) {
                const bwRecHoldCap = Math.max(Number(o.breakWindowHoldSec) || 1.4, 2.2);
                let bwRecT = 0;
                while (bwRecT < bwRecHoldCap && !checkSeatedNow(ctx.obs) && ctx.obs && ctx.obs.s1 !== "menu" && !isStealCombatNow(ctx.obs) && !isStealWantedOnFootNow(ctx.obs)) {
                  if (!globalShadow && hasCargoPryPromptOcr(ctx.obs)) return makeCargoPryVetoRes(ctx.obs);
                  yield { buttons: ["square"], stage: "qte_mash_square", tag: "steal_break_window" };
                  const dtBr1 = stepDt(ctx.obs);
                  bwRecT += dtBr1;
                  const vBr1 = updateBoardCommercialGuard(ctx.obs, dtBr1);
                  if (vBr1) return vBr1;
                  updateSeatedDebounce(ctx.obs, dtBr1);
                }
                let bwRecSet = 0;
                while (bwRecSet < Math.min(o.breakWindowSettleSec, 2.4) && !checkSeatedNow(ctx.obs) && ctx.obs && ctx.obs.s1 !== "menu" && !isStealCombatNow(ctx.obs) && !isStealWantedOnFootNow(ctx.obs)) {
                  if (bwRecSet >= 0.8 && (matchTopdownHotwireSig(ctx) >= 0.60 || (ctx.obs.s1 === "in_vehicle" && Number(ctx.obs.qteCls) === 2 && !ctx.obs.engineRunning))) {
                    bwSawTopdownRing = true;
                    break;
                  }
                  yield { buttons: [], stage: "qte_mash_square", tag: "steal_break_window_settle" };
                  const dtBr2 = stepDt(ctx.obs);
                  bwRecSet += dtBr2;
                  const vBr2 = updateBoardCommercialGuard(ctx.obs, dtBr2);
                  if (vBr2) return vBr2;
                  if (updateSeatedDebounce(ctx.obs, dtBr2)) break;
                }
                if (checkSeatedNow(ctx.obs) && !bwSawTopdownRing) {
                  return {
                    ok: true,
                    reason: "car_stolen",
                    keyCloneDetected: true,
                    keyCloneLiveRetrySucceeded: true,
                    hotwired: false,
                    canceledLockpickUI: false,
                    brokeWindow: true,
                    breakWindowBypassed: false,
                    lockpick: kcLpRes,
                  };
                }
              }
            }
            // Red-Team P1 #1 (#2525): If smashing the window opened an in-cab top-down `(R)` ignition ring
            // (`matchTopdownHotwireSig >= 0.60` or `qteCls === 2` while unignited), solve it via `qte_lockpick`
            // instead of dropping the live ring and returning `steal_not_seated`!
            const bwIgnRingNow = Boolean(
              bwSawTopdownRing ||
              matchTopdownHotwireSig(ctx) >= 0.60 ||
              (ctx.obs && ctx.obs.s1 === "in_vehicle" && Number(ctx.obs.qteCls) === 2 && !ctx.obs.engineRunning)
            );
            let bwIgnRes = null;
            if (bwIgnRingNow && toggles.doorLockpickQTE && ctx.obs && ctx.obs.s1 !== "menu" && !isStealCombatNow(ctx.obs) && !isStealWantedOnFootNow(ctx.obs)) {
              bwIgnRes = yield* ctx.call("qte_lockpick", Object.assign(
                {
                  isIgnitionAttempt: true,
                  exitOnInVehicle: false,
                  allowBlindIgnitionSweep: false,
                  falseRingAbortSec: 0.25,
                  waitRingTimeoutSec: o.breakWindowIgnitionRingSec,
                  timeoutSec: o.breakWindowIgnitionTimeoutSec,
                },
                o.lockpick || {}
              ));
              if ((bwIgnRes && (bwIgnRes.inCombat || bwIgnRes.knockdownDetected || bwIgnRes.reason === "aborted_in_combat" || bwIgnRes.reason === "aborted_knockdown_standup")) || isStealKnockdownNow(ctx.obs)) {
                const kdBwI = Boolean((bwIgnRes && bwIgnRes.knockdownDetected) || isStealKnockdownNow(ctx.obs));
                return {
                  ok: false,
                  reason: kdBwI ? "aborted_knockdown_standup" : "aborted_in_combat",
                  knockdownDetected: kdBwI,
                  inCombat: true,
                  keyCloneDetected: true,
                  hotwired: false,
                  canceledLockpickUI: false,
                  brokeWindow: true,
                  lockpick: bwIgnRes,
                };
              }
              if (bwIgnRes && (bwIgnRes.wantedOnFoot || bwIgnRes.reason === "aborted_wanted_on_foot")) {
                return {
                  ok: false,
                  reason: "aborted_wanted_on_foot",
                  wantedOnFoot: true,
                  keyCloneDetected: true,
                  hotwired: false,
                  canceledLockpickUI: false,
                  brokeWindow: true,
                  lockpick: bwIgnRes,
                };
              }
              if (bwIgnRes && (bwIgnRes.unsellableCommercialVetoed || bwIgnRes.ownRedSuvVetoed)) {
                return {
                  ok: false,
                  reason: bwIgnRes.reason || "unsellable_commercial_lockpick_veto",
                  unsellableCommercialVetoed: Boolean(bwIgnRes.unsellableCommercialVetoed),
                  ownRedSuvVetoed: Boolean(bwIgnRes.ownRedSuvVetoed),
                  keyCloneDetected: true,
                  hotwired: false,
                  canceledLockpickUI: false,
                  brokeWindow: true,
                  lockpick: bwIgnRes,
                };
              }
              if (bwIgnRes && bwIgnRes.ok) {
                let bwIgnSettle = 0;
                while (bwIgnSettle < 1.8 && !checkSeatedNow(ctx.obs) && ctx.obs && ctx.obs.s1 !== "menu") {
                  yield { buttons: [], stage: "on_foot", tag: "steal_wait_seated" };
                  const dtBwI = stepDt(ctx.obs);
                  bwIgnSettle += dtBwI;
                  if (updateSeatedDebounce(ctx.obs, dtBwI)) break;
                }
                if (checkSeatedNow(ctx.obs) || (ctx.obs && ctx.obs.s1 === "in_vehicle")) {
                  return {
                    ok: true,
                    reason: "car_stolen",
                    keyCloneDetected: true,
                    hotwired: true,
                    canceledLockpickUI: false,
                    brokeWindow: true,
                    breakWindowBypassed: false,
                    lockpick: bwIgnRes,
                  };
                }
              }
            }
            return {
              ok: checkSeatedNow(ctx.obs),
              reason: checkSeatedNow(ctx.obs) ? "car_stolen" : "steal_not_seated",
              keyCloneDetected: true,
              hotwired: Boolean(bwIgnRes && bwIgnRes.ok),
              canceledLockpickUI: false,
              brokeWindow: true,
              breakWindowBypassed: false,
              lockpick: bwIgnRes || kcLpRes,
            };
          }
        }
      }
      return {
        ok: checkSeatedNow(ctx.obs),
        reason: checkSeatedNow(ctx.obs) ? "car_stolen" : "key_clone_triangle_only_no_smash",
        keyCloneDetected: true,
        hotwired: false,
        canceledLockpickUI: false,
        brokeWindow: false,
        breakWindowBypassed: false,
        lockpick: kcLpRes,
      };
    }
    if (isKeyClonePromptNow(ctx.obs)) sawKeyClonePrompt = true;
    if (!globalShadow && sawKeyClonePrompt && !checkSeatedNow(ctx.obs) && ctx.obs && ctx.obs.s1 !== "menu" && ctx.obs.s1 !== "in_combat") {
      for (let kcTry = 0; kcTry < 2 && !checkSeatedNow(ctx.obs) && ctx.obs.s1 !== "menu" && ctx.obs.s1 !== "in_combat"; kcTry++) {
        let kcHold = 0;
        const kcHoldCap = kcTry === 0 ? 2.4 : 1.8;
        while (kcHold < kcHoldCap && !checkSeatedNow(ctx.obs) && ctx.obs.s1 !== "menu" && ctx.obs.s1 !== "in_combat") {
          yield withPinnedStealTarget({ buttons: ["triangle"], stage: "door_prompt_triangle", tag: "pos:steal_key_clone_tri" });
          const dtK = stepDt(ctx.obs);
          kcHold += dtK;
          sampleKeyCloneOcrFlags(ctx.obs);
          const vKc1 = updateBoardCommercialGuard(ctx.obs, dtK);
          if (vKc1) return vKc1;
          updateSeatedDebounce(ctx.obs, dtK);
        }
        let kcSettle = 0;
        while (kcSettle < 1.6 && !checkSeatedNow(ctx.obs) && ctx.obs.s1 !== "menu" && ctx.obs.s1 !== "in_combat") {
          if (hasKeyCloneRingNow(ctx).open) break;
          yield withPinnedStealTarget({ buttons: [], stage: "door_prompt_triangle", tag: "pos:steal_key_clone_settle" });
          const dtK2 = stepDt(ctx.obs);
          kcSettle += dtK2;
          sampleKeyCloneOcrFlags(ctx.obs);
          const vKc2 = updateBoardCommercialGuard(ctx.obs, dtK2);
          if (vKc2) return vKc2;
          updateSeatedDebounce(ctx.obs, dtK2);
        }
        if (checkSeatedNow(ctx.obs) || hasKeyCloneRingNow(ctx).open) break;
        if (!isKeyClonePromptNow(ctx.obs)) break;
      }
      if (checkSeatedNow(ctx.obs)) {
        return {
          ok: true,
          reason: "car_stolen",
          keyCloneDetected: true,
          hotwired: false,
          canceledLockpickUI: false,
          brokeWindow: false,
        };
      }
      // FSM v225l (#2375 P0 #1): If `複製鑰匙` opened an exterior OR in-cab `(R)` ring, solve it immediately via `qte_lockpick`!
      const kcSolvedEntry = yield* trySolveKeyCloneRingAndSeat();
      if (kcSolvedEntry) return kcSolvedEntry;
      // FSM v232b (#2846 E331 P1 #1 — `△ 複製鑰匙 / □ 破窗` dual prompt):
      // Preserves Pit Stop 199's default △-only silent key-clone rule (`key_clone_triangle_only_no_smash`), while
      // allowing explicit `□ steal_break_window` fallback when `o.allowKeyCloneBreakFallback === true` and `破窗` is visible!
      if (o.allowKeyCloneBreakFallback === true && sawBreakWindowPrompt && toggles.breakWindowFallback && ctx.obs && ctx.obs.s1 === "on_foot" && !isStealCombatNow(ctx.obs) && !isStealWantedOnFootNow(ctx.obs) && !hasCargoPryPromptOcr(ctx.obs)) {
        const bwEntryHoldCap = (c.breakWindowHoldSec !== undefined && c.breakWindowHoldSec !== null)
          ? o.breakWindowHoldSec
          : Math.max(o.breakWindowHoldSec, 2.2);
        let bwKcFb = 0;
        while (bwKcFb < bwEntryHoldCap && !checkSeatedNow(ctx.obs) && ctx.obs && ctx.obs.s1 !== "menu" && !isStealCombatNow(ctx.obs) && !isStealWantedOnFootNow(ctx.obs)) {
          if (!globalShadow && hasCargoPryPromptOcr(ctx.obs)) return makeCargoPryVetoRes(ctx.obs);
          yield { buttons: ["square"], stage: "qte_mash_square", tag: "steal_break_window" };
          const dtFb = stepDt(ctx.obs);
          bwKcFb += dtFb;
          const vFb1 = updateBoardCommercialGuard(ctx.obs, dtFb);
          if (vFb1) return vFb1;
          updateSeatedDebounce(ctx.obs, dtFb);
        }
        let bwKcFbSettle = 0;
        const bwFbSettleCap = Math.min(o.breakWindowSettleSec, 2.2);
        while (bwKcFbSettle < bwFbSettleCap && !checkSeatedNow(ctx.obs) && ctx.obs && ctx.obs.s1 !== "menu" && !isStealCombatNow(ctx.obs) && !isStealWantedOnFootNow(ctx.obs)) {
          yield { buttons: [], stage: "qte_mash_square", tag: "steal_break_window_settle" };
          const dtFb2 = stepDt(ctx.obs);
          bwKcFbSettle += dtFb2;
          const vFb2 = updateBoardCommercialGuard(ctx.obs, dtFb2);
          if (vFb2) return vFb2;
          if (updateSeatedDebounce(ctx.obs, dtFb2)) break;
        }
        return {
          ok: checkSeatedNow(ctx.obs),
          reason: checkSeatedNow(ctx.obs) ? "car_stolen" : "key_clone_fallback_break_window",
          keyCloneDetected: true,
          hotwired: false,
          canceledLockpickUI: false,
          brokeWindow: true,
        };
      }
      return {
        ok: false,
        reason: "key_clone_triangle_only_no_smash",
        keyCloneDetected: true,
        hotwired: false,
        canceledLockpickUI: false,
        brokeWindow: false,
      };
    }

    // Fast-path if already inside on top-down (R) hotwire screen!
    if (!checkSeatedNow(ctx.obs) && toggles.doorLockpickQTE && matchTopdownHotwireSig(ctx) >= 0.60) {
      const tdRes = yield* ctx.call("qte_lockpick", Object.assign(
        { isIgnitionAttempt: true, exitOnInVehicle: false, waitRingTimeoutSec: 0.6, timeoutSec: o.breakWindowIgnitionTimeoutSec },
        o.lockpick || {}
      ));
      if (tdRes && tdRes.ok) {
        let settleTd = 0;
        while (settleTd < 2.2 && !checkSeatedNow(ctx.obs) && ctx.obs.s1 !== "menu") {
          yield { buttons: [], stage: "on_foot", tag: "steal_wait_seated" };
          const dt = stepDt(ctx.obs);
          settleTd += dt;
          if (updateSeatedDebounce(ctx.obs, dt)) break;
        }
        return {
          ok: true,
          reason: "car_stolen",
          hotwired: true,
          canceledLockpickUI: false,
          brokeWindow: false,
          lockpick: tdRes,
        };
      }
    }

    // FSM v232h R2 (#2933/#2938 E337 P0 #1A & #1B — Seated Engine-Off High-`egoCov` & Post-`3b` `switch_seat` No-Self-Eject Guard):
    // 1:1 exterior door OCR parity with `BEV V3.8s` (`門鎖`/`鑰匙複製`/`打開`/`關閉`/`引擎蓋`/`後車廂`/`lockpick`/`break window`),
    // plus clean `0.80s` neutral debounce hold on cold `steal_car` entry (ZERO 1-frame `egoCov>=0.65` hijack when standing outside!).
    function hasDoorExteriorPromptStealGuard(obsDe) {
      if (!obsDe || typeof obsDe !== "object") return false;
      if (hasAnyDoorPromptOcrEntry(obsDe)) return true;
      const fieldsDe = [obsDe.v3LiveOCRSample, obsDe.ocrText, obsDe.hudText];
      for (let fi = 0; fi < fieldsDe.length; fi++) {
        const valDe = fieldsDe[fi];
        if (!valDe) continue;
        const txtDe = Array.isArray(valDe) ? valDe.join(" ") : String(valDe);
        const lowDe = txtDe.toLowerCase();
        if (
          txtDe.indexOf("門鎖") >= 0 ||
          txtDe.indexOf("鑰匙複製") >= 0 ||
          txtDe.indexOf("钥匙复制") >= 0 ||
          txtDe.indexOf("打開") >= 0 ||
          txtDe.indexOf("關閉") >= 0 ||
          txtDe.indexOf("引擎蓋") >= 0 ||
          txtDe.indexOf("後車廂") >= 0 ||
          lowDe.indexOf("lockpick") >= 0 ||
          lowDe.indexOf("break window") >= 0
        ) {
          return true;
        }
      }
      return false;
    }

    function isSeatedEngineOffHighEgoStealFrame(obsSe) {
      if (!obsSe || typeof obsSe !== "object" || obsSe.s1 !== "on_foot") return false;
      if (obsSe.protagonistStandingVisible === true) return false;
      if (hasDoorExteriorPromptStealGuard(obsSe)) return false;
      const trSe = (obsSe.traffic && typeof obsSe.traffic === "object") ? obsSe.traffic : null;
      if (!trSe || trSe.egoCarVisible !== true || (Number(trSe.egoCarCoverage) || 0) < 0.60) return false;
      const hasMmSe = obsSe.minimapDiff !== undefined && obsSe.minimapDiff !== null && Number.isFinite(Number(obsSe.minimapDiff));
      const hasFlSe = obsSe.flowMagMean !== undefined && obsSe.flowMagMean !== null && Number.isFinite(Number(obsSe.flowMagMean));
      const motSe = Number(obsSe.motionEma !== undefined && obsSe.motionEma !== null ? obsSe.motionEma : obsSe.motion) || 0;
      return Boolean((!hasMmSe || Number(obsSe.minimapDiff) < 0.50) && (!hasFlSe || Number(obsSe.flowMagMean) < 0.018) && motSe < 1.2);
    }

    function* runSeatedEngineOffIgnitionRescueSteal() {
      const lpIgnRes = yield* ctx.call("qte_lockpick", Object.assign(
        {
          isIgnitionAttempt: true,
          exitOnInVehicle: false,
          allowBlindIgnitionSweep: true,
          waitRingTimeoutSec: 0.45,
          timeoutSec: Math.min(8.5, Number(o.breakWindowIgnitionTimeoutSec) || 8.5),
        },
        o.lockpick || {}
      ));
      const lpIgnEl = (lpIgnRes && Number.isFinite(Number(lpIgnRes.elapsed)) && Number(lpIgnRes.elapsed) > 0)
        ? Number(lpIgnRes.elapsed)
        : 0.0;
      if (lpIgnEl > 0.0 && Number(globalThis.__FSM_POST_SWITCH_SEAT_IGNITION_SEC__) > 0.0) {
        globalThis.__FSM_POST_SWITCH_SEAT_IGNITION_SEC__ = Math.max(0.0, Number(globalThis.__FSM_POST_SWITCH_SEAT_IGNITION_SEC__) - lpIgnEl);
      }
      let crankMoved = Boolean(lpIgnRes && lpIgnRes.ok === true);
      let crankT = 0.0;
      let crankMoveSec = 0.0;
      while (
        crankT < 1.20 &&
        ctx.obs &&
        ctx.obs.s1 !== "menu" &&
        ctx.obs.s1 !== "map" &&
        ctx.obs.s1 !== "in_water" &&
        ctx.obs.protagonistStandingVisible !== true &&
        !hasDoorExteriorPromptStealGuard(ctx.obs)
      ) {
        const dtCr = (ctx.obs.dynamicTruth && typeof ctx.obs.dynamicTruth === "object") ? ctx.obs.dynamicTruth : null;
        const crankLx = (dtCr && Number.isFinite(Number(dtCr.physBestOpenSteer)))
          ? Math.max(-1.0, Math.min(1.0, Number(dtCr.physBestOpenSteer)))
          : 0.0;
        const crankAct = {
          lx: crankLx,
          ly: 0,
          rx: 0,
          ry: 0,
          r2: 0.55,
          l2: 0,
          buttons: [],
          stage: "driving",
          tag: "pos:seated_vehicle_probe_fwd",
        };
        if (globalThis.__FSM_HFSM__ && typeof globalThis.__FSM_HFSM__.stamp === "function") {
          globalThis.__FSM_HFSM__.stamp(crankAct, "5a");
        }
        yield crankAct;
        const cdt = stepDt(ctx.obs);
        crankT += cdt;
        const curCr = ctx.obs || {};
        const dtPostCr = (curCr.dynamicTruth && typeof curCr.dynamicTruth === "object") ? curCr.dynamicTruth : null;
        if (
          curCr.engineRunning === true ||
          (dtPostCr && (dtPostCr.physEngineActive === true || (dtPostCr.physSeatedInCar === true && dtPostCr.physMoving === true))) ||
          updateSeatedDebounce(curCr, cdt) ||
          checkSeatedNow(curCr)
        ) {
          crankMoved = true;
          break;
        }
        const hasMmCr = curCr.minimapDiff !== undefined && curCr.minimapDiff !== null && Number.isFinite(Number(curCr.minimapDiff));
        const hasFlCr = curCr.flowMagMean !== undefined && curCr.flowMagMean !== null && Number.isFinite(Number(curCr.flowMagMean));
        if ((hasMmCr && Number(curCr.minimapDiff) >= 2.0) || (hasFlCr && Number(curCr.flowMagMean) >= 0.025)) {
          crankMoveSec += cdt;
          if (crankMoveSec >= 0.20) {
            crankMoved = true;
            break;
          }
        }
      }
      if (crankMoved) {
        globalThis.__FSM_POST_SWITCH_SEAT_IGNITION_SEC__ = 0.0;
        globalThis.__FSM_SEATED_HIGH_EGOCOV_SEC__ = 0.0;
        return {
          ok: true,
          reason: "car_stolen",
          hotwired: true,
          seatedEngineOffRescued: true,
          canceledLockpickUI: false,
          brokeWindow: false,
          lockpick: lpIgnRes,
        };
      }
      return {
        ok: false,
        reason: "seated_engine_off_ignition_retry",
        seatedEngineOffRescued: true,
        triAttempted: false,
        canceledLockpickUI: false,
        brokeWindow: false,
        lockpick: lpIgnRes,
      };
    }

    // FSM v233g (E370 c06 -> c07 Palm-Occluded Fresh-Boarding Seated-Car Ignition Rescue):
    // Strictly bounded max-1× K6-clean camera level probe (<=0.35s) + (R) ignition sweep (`allowPalmOccludedBlindSweep`)
    // + BEV-CBF-safe crank check (<=0.85s, 0% r2+l2) so freshly boarded unignited cars hidden behind palm fronds
    // NEVER press `triangle` to self-eject or wander in `mouse_maze` for 2 minutes!
    function* runPalmOccludedSeatedIgnitionRescueSteal() {
      if (
        (Number(globalThis.__FSM_PALM_SEATED_IGN_PROBES_USED__) || 0) >= 1 ||
        (Number(globalThis.__FSM_PALM_SEATED_IGN_COOLDOWN_SEC__) || 0) > 0.0
      ) {
        return { ok: false, reason: "palm_seated_ign_exhausted", palmOccludedExhausted: true, triAttempted: false };
      }
      globalThis.__FSM_PALM_SEATED_IGN_PROBES_USED__ = 1;
      let camT = 0.0;
      while (
        camT < 0.35 &&
        ctx.obs &&
        ctx.obs.s1 !== "menu" &&
        ctx.obs.s1 !== "map" &&
        ctx.obs.s1 !== "loading" &&
        ctx.obs.s1 !== "in_water" &&
        ctx.obs.s1 !== "in_combat" &&
        ctx.obs.protagonistStandingVisible !== true &&
        !hasDoorExteriorPromptStealGuard(ctx.obs) &&
        !isStealWantedOnFootNow(ctx.obs)
      ) {
        const dtCamP = (ctx.obs.dynamicTruth && typeof ctx.obs.dynamicTruth === "object") ? ctx.obs.dynamicTruth : null;
        if (ctx.obs.engineRunning === true || (dtCamP && dtCamP.physEngineActive === true)) break;
        const camActP = {
          lx: 0, ly: 0, rx: 0.35, ry: -0.35, r2: 0, l2: 0,
          buttons: [], stage: "qte_lockpick", tag: "pos:palm_seated_cam_level_probe",
        };
        if (globalThis.__FSM_HFSM__ && typeof globalThis.__FSM_HFSM__.stamp === "function") {
          globalThis.__FSM_HFSM__.stamp(camActP, "3d");
        }
        yield camActP;
        camT += stepDt(ctx.obs);
      }
      let lpPalm = null;
      if (
        toggles.doorLockpickQTE &&
        ctx.obs &&
        ctx.obs.s1 !== "menu" &&
        ctx.obs.s1 !== "map" &&
        ctx.obs.s1 !== "loading" &&
        ctx.obs.s1 !== "in_water" &&
        ctx.obs.s1 !== "in_combat" &&
        ctx.obs.protagonistStandingVisible !== true &&
        !hasDoorExteriorPromptStealGuard(ctx.obs) &&
        !isStealWantedOnFootNow(ctx.obs)
      ) {
        lpPalm = yield* ctx.call("qte_lockpick", Object.assign(
          {
            isIgnitionAttempt: true,
            exitOnInVehicle: false,
            allowBlindIgnitionSweep: true,
            allowPalmOccludedBlindSweep: true,
            falseRingMotionThresh: 20.0,
            falseRingAbortSec: 0.30,
            waitRingTimeoutSec: 0.35,
            timeoutSec: 6.5,
          },
          o.lockpick || {}
        ));
      }
      let palmIgnited = Boolean(
        (lpPalm && lpPalm.ok === true) ||
        (ctx.obs && ctx.obs.engineRunning === true) ||
        (ctx.obs && ctx.obs.dynamicTruth && ctx.obs.dynamicTruth.physEngineActive === true)
      );
      const palmAbortedHard = Boolean(
        lpPalm && (
          lpPalm.reason === "false_ring_camera_spun" ||
          lpPalm.reason === "aborted_standing_on_foot" ||
          lpPalm.reason === "aborted_in_menu" ||
          lpPalm.reason === "aborted_in_loading" ||
          lpPalm.reason === "aborted_in_combat" ||
          lpPalm.reason === "aborted_knockdown_standup" ||
          lpPalm.reason === "aborted_wanted_on_foot"
        )
      );
      if (!palmIgnited && !palmAbortedHard) {
        let crT = 0.0;
        let crMoveSec = 0.0;
        while (
          crT < 0.85 &&
          ctx.obs &&
          ctx.obs.s1 !== "menu" &&
          ctx.obs.s1 !== "map" &&
          ctx.obs.s1 !== "loading" &&
          ctx.obs.s1 !== "in_water" &&
          ctx.obs.s1 !== "in_combat" &&
          ctx.obs.protagonistStandingVisible !== true &&
          !hasDoorExteriorPromptStealGuard(ctx.obs) &&
          !isStealWantedOnFootNow(ctx.obs)
        ) {
          const bevCr = (ctx.obs.bev && typeof ctx.obs.bev === "object")
            ? ctx.obs.bev
            : ((ctx.obs.bev25cm && typeof ctx.obs.bev25cm === "object") ? ctx.obs.bev25cm : null);
          const cCCr = (bevCr && Number.isFinite(Number(bevCr.cmdArcClearM))) ? Number(bevCr.cmdArcClearM) : 7.5;
          let maxRevCr = 4.0;
          if (bevCr && Array.isArray(bevCr.revArcClearM) && bevCr.revArcClearM.length >= 3) {
            maxRevCr = Math.max(Number(bevCr.revArcClearM[0]) || 0, Number(bevCr.revArcClearM[1]) || 0, Number(bevCr.revArcClearM[2]) || 0);
          } else if (bevCr && Number.isFinite(Number(bevCr.bestRevClearM))) {
            maxRevCr = Number(bevCr.bestRevClearM);
          }
          const l5Cr = Boolean(bevCr && bevCr.l5ContactLocked === true);
          let outR2Cr = 0.0, outL2Cr = 0.0;
          if (!l5Cr && cCCr > 2.25) {
            outR2Cr = 0.45;
          } else if (maxRevCr >= 1.5) {
            outL2Cr = 0.45;
          } else {
            break;
          }
          const dtCrP = (ctx.obs.dynamicTruth && typeof ctx.obs.dynamicTruth === "object") ? ctx.obs.dynamicTruth : null;
          const outLxCr = (dtCrP && Number.isFinite(Number(dtCrP.physBestOpenSteer)))
            ? Math.max(-0.55, Math.min(0.55, Number(dtCrP.physBestOpenSteer)))
            : 0.0;
          const crActP = {
            lx: outLxCr, ly: 0, rx: 0, ry: 0, r2: outR2Cr, l2: outL2Cr,
            buttons: [], stage: "driving", tag: "pos:palm_seated_crank_probe",
          };
          if (globalThis.__FSM_HFSM__ && typeof globalThis.__FSM_HFSM__.stamp === "function") {
            globalThis.__FSM_HFSM__.stamp(crActP, "5a");
          }
          yield crActP;
          const cdtP = stepDt(ctx.obs);
          crT += cdtP;
          const curP = ctx.obs || {};
          const dtPostP = (curP.dynamicTruth && typeof curP.dynamicTruth === "object") ? curP.dynamicTruth : null;
          if (
            curP.engineRunning === true ||
            (dtPostP && (dtPostP.physEngineActive === true || (dtPostP.physSeatedInCar === true && dtPostP.physMoving === true))) ||
            updateSeatedDebounce(curP, cdtP) ||
            checkSeatedNow(curP)
          ) {
            palmIgnited = true;
            break;
          }
          const hasMmP = curP.minimapDiff !== undefined && curP.minimapDiff !== null && Number.isFinite(Number(curP.minimapDiff));
          const hasFlP = curP.flowMagMean !== undefined && curP.flowMagMean !== null && Number.isFinite(Number(curP.flowMagMean));
          if (hasMmP && Number(curP.minimapDiff) >= 2.0 && (!hasFlP || Number(curP.flowMagMean) >= 0.020)) {
            crMoveSec += cdtP;
            if (crMoveSec >= 0.20) {
              palmIgnited = true;
              break;
            }
          }
        }
      }
      if (palmIgnited) {
        globalThis.__FSM_RECENT_BOARDING_NO_EXIT_SEC__ = 0.0;
        globalThis.__FSM_PALM_SEATED_IGN_COOLDOWN_SEC__ = 0.0;
        globalThis.__FSM_PALM_SEATED_IGN_PROBES_USED__ = 0;
        return {
          ok: true,
          reason: "car_stolen",
          hotwired: true,
          ignitionConfirmed: true,
          palmSeatedRescued: true,
          triAttempted: false,
          canceledLockpickUI: false,
          brokeWindow: false,
          lockpick: lpPalm,
        };
      }
      globalThis.__FSM_RECENT_BOARDING_NO_EXIT_SEC__ = 0.0;
      globalThis.__FSM_PALM_SEATED_IGN_COOLDOWN_SEC__ = 20.0;
      return {
        ok: false,
        reason: "palm_seated_ign_exhausted",
        palmOccludedExhausted: true,
        triAttempted: false,
        canceledLockpickUI: false,
        brokeWindow: false,
        lockpick: lpPalm,
      };
    }

    const hasLiveDynTruthSteal = Boolean(
      ctx.obs && ctx.obs.dynamicTruth && typeof ctx.obs.dynamicTruth === "object"
    );
    if (
      !globalShadow &&
      !checkSeatedNow(ctx.obs) &&
      ctx.obs &&
      ctx.obs.s1 === "on_foot" &&
      ctx.obs.protagonistStandingVisible !== true &&
      !hasDoorExteriorPromptStealGuard(ctx.obs)
    ) {
      // FSM v233a P0 #1c (#3201 E362 c07->c08 Defense-in-Depth Anti-Self-Ejection Guard):
      // Right after exiting Pay 'n' Spray Map inside an ignited, waypoint-locked vehicle, NEVER press `triangle`
      // (`steal_hold_tri`) while top-down/windshield camera hides `s1="in_vehicle"` without standing/door-prompt proof!
      const postMapNoEjectGraceNow = Number(globalThis.__FSM_POST_MAP_NO_EJECT_GRACE_SEC__) || 0;
      if (
        postMapNoEjectGraceNow > 0 &&
        !isStealCombatNow(ctx.obs) &&
        !isStealKnockdownNow(ctx.obs) && (
          Number(ctx.obs.minimapGpsConf || 0) >= 0.50 ||
          Boolean(ctx.obs.gpsDetected) ||
          (ctx.obs.traffic && ctx.obs.traffic.egoCarVisible === true && Number(ctx.obs.traffic.egoCarCoverage || 0) >= 0.55)
        )
      ) {
        return {
          ok: true,
          alreadySeatedAtEntry: true,
          antiSelfEjectVetoed: true,
          reason: "anti_self_eject_seated_post_map",
          triAttempted: false,
          lockpickAttempted: false,
          hotwired: false,
          canceledLockpickUI: false,
          brokeWindow: false,
        };
      }
      if (
        Number(globalThis.__FSM_POST_SWITCH_SEAT_IGNITION_SEC__) > 0.0 ||
        Number(globalThis.__FSM_SEATED_HIGH_EGOCOV_SEC__) >= 1.5
      ) {
        return yield* runSeatedEngineOffIgnitionRescueSteal();
      }
      // FSM v233g (E370 c06 -> c07): Anti-self-ejection guard when freshly boarded behind palm fronds
      // (`__FSM_RECENT_BOARDING_NO_EXIT_SEC__ > 0`, max-1×): NEVER press `triangle` (`steal_wake_cam`/`steal_hold_tri`)
      // to eject Jason — run bounded camera level + `(R)` ignition sweep instead!
      if (
        !isStealCombatNow(ctx.obs) &&
        !isStealKnockdownNow(ctx.obs) &&
        !isStealWantedOnFootNow(ctx.obs) &&
        Number(globalThis.__FSM_RECENT_BOARDING_NO_EXIT_SEC__) > 0.0 &&
        !(Number(globalThis.__FSM_PALM_SEATED_IGN_PROBES_USED__) >= 1) &&
        !(Number(globalThis.__FSM_PALM_SEATED_IGN_COOLDOWN_SEC__) > 0.0)
      ) {
        const dtPalmE = (ctx.obs.dynamicTruth && typeof ctx.obs.dynamicTruth === "object") ? ctx.obs.dynamicTruth : null;
        const hasMmPalmE = ctx.obs.minimapDiff !== undefined && ctx.obs.minimapDiff !== null && Number.isFinite(Number(ctx.obs.minimapDiff));
        const hasFlPalmE = ctx.obs.flowMagMean !== undefined && ctx.obs.flowMagMean !== null && Number.isFinite(Number(ctx.obs.flowMagMean));
        const palmSeatedEntryMatch = Boolean(
          (dtPalmE && dtPalmE.physSeatedInCar === true && dtPalmE.physEngineActive === false) ||
          (hasMmPalmE && Number(ctx.obs.minimapDiff) < 0.45 && (!hasFlPalmE || Number(ctx.obs.flowMagMean) < 0.012) && (dtPalmE === null || Number(dtPalmE.physSpeedMps || 0) < 0.30))
        );
        if (palmSeatedEntryMatch) {
          return yield* runPalmOccludedSeatedIgnitionRescueSteal();
        }
      }
      // FSM v232h R2 (#2938 Proof #4): Replace 0.0s 1-frame `egoCov >= 0.65` hijack with a clean `0.80s`
      // neutral debounce hold (0 triangle, 0 stick): immediately breaks into normal `steal_wake_cam`/`steal_hold_tri`
      // if `protagonistStandingVisible`, door OCR, `egoCov < 0.60`, or motion >= 1.2 returns on ANY tick!
      if (toggles.doorLockpickQTE && hasLiveDynTruthSteal && isSeatedEngineOffHighEgoStealFrame(ctx.obs)) {
        let debSec = 0.0;
        let debBroken = false;
        while (debSec < 0.80 && !checkSeatedNow(ctx.obs) && ctx.obs && ctx.obs.s1 !== "menu" && !isStealCombatNow(ctx.obs)) {
          if (!isSeatedEngineOffHighEgoStealFrame(ctx.obs)) {
            globalThis.__FSM_SEATED_HIGH_EGOCOV_SEC__ = 0.0;
            debBroken = true;
            break;
          }
          yield withPinnedStealTarget({ lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0, buttons: [], stage: "on_foot", tag: "pos:seated_engine_off_debounce" });
          const ddt = stepDt(ctx.obs);
          debSec += ddt;
          globalThis.__FSM_SEATED_HIGH_EGOCOV_SEC__ = (Number(globalThis.__FSM_SEATED_HIGH_EGOCOV_SEC__) || 0.0) + ddt;
          updateSeatedDebounce(ctx.obs, ddt);
        }
        if (!debBroken && !checkSeatedNow(ctx.obs) && debSec >= 0.80 && isSeatedEngineOffHighEgoStealFrame(ctx.obs)) {
          return yield* runSeatedEngineOffIgnitionRescueSteal();
        }
      }
    }

    // Phase 1: steal_wake_cam (0.25s tap triangle + 1.2s wait; skipped via cfg.skipWake OR when △ door prompt qteCls===1 is already awake)
    const promptAlreadyAwake = Number(ctx.obs && ctx.obs.qteCls) === 1;
    let maxDoorApproachMotion = 0;
    if (!o.skipWake && !promptAlreadyAwake && !checkSeatedNow(ctx.obs) && ctx.obs.s1 !== "menu" && !isStealCombatNow(ctx.obs) && !isStealWantedOnFootNow(ctx.obs)) {
      let t = 0;
      while (t < o.wakeTapSec && !checkSeatedNow(ctx.obs) && ctx.obs.s1 !== "menu" && !isStealCombatNow(ctx.obs) && !isStealWantedOnFootNow(ctx.obs)) {
        if (isSeatedEngineOffHighEgoStealFrame(ctx.obs)) {
          globalThis.__FSM_SEATED_HIGH_EGOCOV_SEC__ = (Number(globalThis.__FSM_SEATED_HIGH_EGOCOV_SEC__) || 0.0) + stepDt(ctx.obs);
          if (Number(globalThis.__FSM_SEATED_HIGH_EGOCOV_SEC__) >= 1.5) {
            return yield* runSeatedEngineOffIgnitionRescueSteal();
          }
        } else {
          globalThis.__FSM_SEATED_HIGH_EGOCOV_SEC__ = 0.0;
        }
        yield withPinnedStealTarget({ buttons: ["triangle"], stage: "door_prompt_triangle", tag: "steal_wake_cam" });
        const dt = stepDt(ctx.obs);
        t += dt;
        if (!globalShadow && hasCargoPryPromptOcr(ctx.obs)) return makeCargoPryVetoRes(ctx.obs);
        if (isKeyClonePromptNow(ctx.obs)) sawKeyClonePrompt = true;
        if (hasBreakWindowPromptOcr(ctx.obs)) sawBreakWindowPrompt = true;
        const vWk1 = updateBoardCommercialGuard(ctx.obs, dt);
        if (vWk1) return vWk1;
        updateSeatedDebounce(ctx.obs, dt);
      }
      t = 0;
      while (t < o.wakeWaitSec && !checkSeatedNow(ctx.obs) && ctx.obs.s1 !== "menu" && !isStealCombatNow(ctx.obs) && !isStealWantedOnFootNow(ctx.obs)) {
        if (!globalShadow && hasCargoPryPromptOcr(ctx.obs)) return makeCargoPryVetoRes(ctx.obs);
        const mw = Number(ctx.obs.motion) || 0;
        if (mw > maxDoorApproachMotion) maxDoorApproachMotion = mw;
        yield withPinnedStealTarget({ buttons: [], stage: "door_prompt_triangle", tag: "steal_wake_cam_wait" });
        const dt = stepDt(ctx.obs);
        t += dt;
        if (!globalShadow && hasCargoPryPromptOcr(ctx.obs)) return makeCargoPryVetoRes(ctx.obs);
        if (isKeyClonePromptNow(ctx.obs)) sawKeyClonePrompt = true;
        if (hasBreakWindowPromptOcr(ctx.obs)) sawBreakWindowPrompt = true;
        const vWk2 = updateBoardCommercialGuard(ctx.obs, dt);
        if (vWk2) return vWk2;
        updateSeatedDebounce(ctx.obs, dt);
      }
    }

    if (ctx.obs && ctx.obs.s1 === "menu") {
      return { ok: false, reason: "aborted_in_menu" };
    }
    if (isStealCombatNow(ctx.obs)) {
      const qte3eWk = yield* runMidStealGrappleQte3e();
      if (qte3eWk) return qte3eWk;
      const kdWk = isStealKnockdownNow(ctx.obs);
      return { ok: false, reason: kdWk ? "aborted_knockdown_standup" : "aborted_in_combat", knockdownDetected: kdWk, inCombat: true };
    }
    if (isStealRcDroneVanNow(ctx.obs)) {
      return { ok: false, reason: "aborted_rc_drone_van", rcDroneVan: true, hotwired: false, canceledLockpickUI: false, brokeWindow: false };
    }
    if (isStealWantedOnFootNow(ctx.obs)) {
      return { ok: false, reason: "aborted_wanted_on_foot", wantedOnFoot: true, hotwired: false, canceledLockpickUI: false, brokeWindow: false };
    }

    // Phase 2: steal_hold_tri (1.35s+ hold triangle to trigger door lockpick / smart-key cloner + 0.6s settle)
    // Never abort mid-hold on a 1-frame S1 in_vehicle roof flicker!
    // Skipped when preferBreakWindow === true (goes directly to □ 破窗 -> hotwire).
    const skipLockpickForBreakWindow = Boolean(o.preferBreakWindow && toggles.breakWindowFallback);
    let maxMotionAfterHoldTri = 0;
    // v211 Fix 2B (#2027/#2028 E267 EV2 un-enterable bus/fence dead-still steal fast-abort):
    // Track explicit live `rawFrameDiff`, `motion`, and genuine door prompt OCR (`勾門鎖`/`破窗`/`複製鑰匙`)
    // across `steal_hold_tri` + `steal_hold_tri_settle`. Only activates when `rawFrameDiff` is explicitly emitted!
    let hasTriRfd = false;
    let maxTriRfd = 0;
    let maxTriMot = 0;
    let sawDoorActionOcr = false;
    let sawStrongCarDuringBoard = false;
    let maxBoardMm = 0.0;
    let maxBoardMot = 0.0;
    function sampleBoardPalmEvidence(obsB) {
      if (!obsB || typeof obsB !== "object") return;
      if (obsB.traffic && typeof obsB.traffic === "object" && obsB.traffic.egoCarVisible === true && (Number(obsB.traffic.egoCarCoverage) || 0) >= 0.45) {
        sawStrongCarDuringBoard = true;
      }
      if (obsB.minimapDiff !== undefined && obsB.minimapDiff !== null && Number.isFinite(Number(obsB.minimapDiff))) {
        const mmB = Number(obsB.minimapDiff);
        if (mmB > maxBoardMm) maxBoardMm = mmB;
      }
      const mB = Number(obsB.motionEma !== undefined && obsB.motionEma !== null ? obsB.motionEma : obsB.motion) || 0;
      if (mB > maxBoardMot) maxBoardMot = mB;
    }
    function checkDoorActionOcrNow(obsD) {
      if (!obsD || typeof obsD !== "object") return false;
      const fields = [obsD.v3LiveOCRSample, obsD.ocrText, obsD.hudText];
      for (let i = 0; i < fields.length; i++) {
        const val = fields[i];
        if (!val) continue;
        const txt = Array.isArray(val) ? val.join(" ") : String(val);
        if (
          txt.indexOf("勾門鎖") >= 0 ||
          txt.indexOf("破窗") >= 0 ||
          txt.indexOf("複製鑰匙") >= 0 ||
          txt.indexOf("鑰匙複製器") >= 0 ||
          txt.indexOf("复制钥匙") >= 0 ||
          txt.indexOf("钥匙复制器") >= 0
        ) {
          return true;
        }
      }
      return false;
    }
    function sampleTriMotion(obsT) {
      if (!obsT || typeof obsT !== "object") return;
      sampleBoardPalmEvidence(obsT);
      if (checkDoorActionOcrNow(obsT)) sawDoorActionOcr = true;
      if (obsT.rawFrameDiff !== undefined && obsT.rawFrameDiff !== null && Number.isFinite(Number(obsT.rawFrameDiff))) {
        hasTriRfd = true;
        const rT = Number(obsT.rawFrameDiff);
        if (rT > maxTriRfd) maxTriRfd = rT;
      }
      const mT = Number(obsT.motionEma !== undefined && obsT.motionEma !== null ? obsT.motionEma : obsT.motion) || 0;
      if (mT > maxTriMot) maxTriMot = mT;
    }
    if (!skipLockpickForBreakWindow && !checkSeatedNow(ctx.obs)) {
      let t = 0;
      while (!checkSeatedNow(ctx.obs) && ctx.obs.s1 !== "menu" && !isStealCombatNow(ctx.obs) && !isStealWantedOnFootNow(ctx.obs)) {
        if (!globalShadow && toggles.doorLockpickQTE && ctx.obs && ctx.obs.dynamicTruth && typeof ctx.obs.dynamicTruth === "object" && isSeatedEngineOffHighEgoStealFrame(ctx.obs)) {
          globalThis.__FSM_SEATED_HIGH_EGOCOV_SEC__ = (Number(globalThis.__FSM_SEATED_HIGH_EGOCOV_SEC__) || 0.0) + stepDt(ctx.obs);
          if (Number(globalThis.__FSM_SEATED_HIGH_EGOCOV_SEC__) >= 1.5) {
            return yield* runSeatedEngineOffIgnitionRescueSteal();
          }
        } else if (ctx.obs && !isSeatedEngineOffHighEgoStealFrame(ctx.obs)) {
          globalThis.__FSM_SEATED_HIGH_EGOCOV_SEC__ = 0.0;
        }
        const liveStealOv = getLiveStealParams();
        const baseTriHoldSec = (liveStealOv && liveStealOv.triHoldSec !== undefined && Number.isFinite(Number(liveStealOv.triHoldSec)))
          ? Math.max(0.05, Number(liveStealOv.triHoldSec))
          : ((liveStealOv && liveStealOv.holdTriSec !== undefined && Number.isFinite(Number(liveStealOv.holdTriSec)))
            ? Math.max(0.05, Number(liveStealOv.holdTriSec))
            : o.holdTriSec);
        // FSM v225l (#2375 P0 #1): If `複製鑰匙` appears during standard `steal_hold_tri` (default 1.35s, too short
        // to pop the `(R)` ring on Try 1!), extend the △ hold to 2.2s (when caller didn't set a tiny custom holdTriSec)!
        const liveTriHoldSec = (sawKeyClonePrompt && c.holdTriSec === undefined && baseTriHoldSec < 2.2)
          ? 2.2
          : baseTriHoldSec;
        if (t >= liveTriHoldSec) break;
        triAttempted = true;
        globalThis.__FSM_CONSEC_LOCK_DOCK_SEC__ = 0.0;
        const mh = Number(ctx.obs.motion) || 0;
        if (mh > maxDoorApproachMotion) maxDoorApproachMotion = mh;
        sampleTriMotion(ctx.obs);
        yield withPinnedStealTarget({ buttons: ["triangle"], stage: "door_prompt_triangle", tag: "steal_hold_tri" });
        const dt = stepDt(ctx.obs);
        t += dt;
        sampleTriMotion(ctx.obs);
        if (!globalShadow && hasCargoPryPromptOcr(ctx.obs)) return makeCargoPryVetoRes(ctx.obs);
        if (isKeyClonePromptNow(ctx.obs)) sawKeyClonePrompt = true;
        if (hasBreakWindowPromptOcr(ctx.obs)) sawBreakWindowPrompt = true;
        const vHt1 = updateBoardCommercialGuard(ctx.obs, dt);
        if (vHt1) return vHt1;
        updateSeatedDebounce(ctx.obs, dt);
      }
      t = 0;
      while (t < o.holdSettleSec && !checkSeatedNow(ctx.obs) && ctx.obs.s1 !== "menu" && !isStealCombatNow(ctx.obs) && !isStealWantedOnFootNow(ctx.obs)) {
        if (!globalShadow && hasCargoPryPromptOcr(ctx.obs)) return makeCargoPryVetoRes(ctx.obs);
        const m = Number(ctx.obs.motion) || 0;
        if (m > maxMotionAfterHoldTri) maxMotionAfterHoldTri = m;
        if (m > maxDoorApproachMotion) maxDoorApproachMotion = m;
        sampleTriMotion(ctx.obs);
        yield withPinnedStealTarget({ buttons: [], stage: "door_prompt_triangle", tag: "steal_hold_tri_settle" });
        const dt = stepDt(ctx.obs);
        t += dt;
        sampleTriMotion(ctx.obs);
        if (!globalShadow && hasCargoPryPromptOcr(ctx.obs)) return makeCargoPryVetoRes(ctx.obs);
        if (isKeyClonePromptNow(ctx.obs)) sawKeyClonePrompt = true;
        if (hasBreakWindowPromptOcr(ctx.obs)) sawBreakWindowPrompt = true;
        const vHt2 = updateBoardCommercialGuard(ctx.obs, dt);
        if (vHt2) return vHt2;
        updateSeatedDebounce(ctx.obs, dt);
      }
    }

    if (ctx.obs && ctx.obs.s1 === "menu") {
      return { ok: false, reason: "aborted_in_menu" };
    }
    if (isStealCombatNow(ctx.obs)) {
      const qte3eHt = yield* runMidStealGrappleQte3e();
      if (qte3eHt) return qte3eHt;
      const kdHt = isStealKnockdownNow(ctx.obs);
      return { ok: false, reason: kdHt ? "aborted_knockdown_standup" : "aborted_in_combat", knockdownDetected: kdHt, inCombat: true };
    }
    if (isStealRcDroneVanNow(ctx.obs)) {
      return { ok: false, reason: "aborted_rc_drone_van", rcDroneVan: true, hotwired: false, canceledLockpickUI: false, brokeWindow: false };
    }
    if (isStealWantedOnFootNow(ctx.obs)) {
      return { ok: false, reason: "aborted_wanted_on_foot", wantedOnFoot: true, hotwired: false, canceledLockpickUI: false, brokeWindow: false };
    }

    // v150-pit177 (#1209/#1210 E177 c01 f=2150..2485 & f=3177..3515 dark reflective glass alcove veto):
    // Right after `steal_hold_tri_settle`, if Stage-5.3 `obs.traffic` confirms ZERO car (`!egoCarVisible`,
    // `!parkedCarTarget >= 0.025`, `s1 !== "in_vehicle"`) AND no lockpick/hotwire CV ring appeared AND either
    // `vehFrac < 0.04` OR zero-road glass reflection (`maxRoad9 < 0.10 && vehFrac < 0.10`), abort immediately
    // BEFORE wasting 4.0s in `lockpick_wait_ring` + 9.3s in `steal_break_window` (even if glass hallucinates `qteCls=1`!)!
    if (!globalShadow && !c.assumeAtDoor && !skipLockpickForBreakWindow && !checkSeatedNow(ctx.obs) && ctx.obs && ctx.obs.traffic && typeof ctx.obs.traffic === "object" && ctx.obs.s1 !== "in_vehicle" && ctx.obs.traffic.egoCarVisible !== true) {
      const pkPostTri = ctx.obs.traffic.parkedCarTarget;
      const hasParkedPostTri = Boolean(pkPostTri && pkPostTri.present === true && (Number(pkPostTri.area) || 0) >= 0.025);
      const vfPostTri = (ctx.obs.vehFrac !== undefined && ctx.obs.vehFrac !== null && Number.isFinite(Number(ctx.obs.vehFrac)))
        ? Number(ctx.obs.vehFrac) : 99.0;
      const r9PostTri = Array.isArray(ctx.obs.corridorRoad9) && ctx.obs.corridorRoad9.length >= 9 ? ctx.obs.corridorRoad9 : null;
      let maxRPostTri = -1.0;
      if (r9PostTri) {
        maxRPostTri = 0.0;
        for (let ri = 0; ri < 9; ri++) {
          const rv = Number(r9PostTri[ri]) || 0.0;
          if (rv > maxRPostTri) maxRPostTri = rv;
        }
      }
      const lpSigPostTri = globalThis.LOCKPICK_RING_SIG || null;
      const lpScorePostTri = (lpSigPostTri && Array.isArray(lpSigPostTri.roi) && ctx.cv && typeof ctx.cv.match === "function")
        ? (Number(ctx.cv.match(lpSigPostTri.roi, lpSigPostTri)) || 0.0) : 0.0;
      // FSM v233d P1 #3 (#3230 E365 c06 Painted Mural/Graffiti Wall False Lockpick Veto):
      // Extend post-settle veto to painted concrete murals (`!hasParkedPostTri`, `!sawDoorActionOcr`, `!sawKeyClonePrompt`,
      // dead-still post-settle `rfd < 2.2 && mot < 2.2`) when EITHER zero-road (`maxR < 0.10, vf < 0.14, cov < 0.16`)
      // OR zero-egoCov edge-blob wall (`cov < 0.02, vf < 0.10`) so we NEVER waste 4.0s in `lockpick_wait_ring` + walkaway!
      const egoCovPostTri = Number(ctx.obs.traffic.egoCarCoverage) || 0.0;
      const hasPostTriRfd = ctx.obs.rawFrameDiff !== undefined && ctx.obs.rawFrameDiff !== null && Number.isFinite(Number(ctx.obs.rawFrameDiff));
      const postTriRfdVal = hasPostTriRfd ? Number(ctx.obs.rawFrameDiff) : 99.0;
      const postTriMotVal = Number(ctx.obs.motionEma !== undefined && ctx.obs.motionEma !== null ? ctx.obs.motionEma : ctx.obs.motion) || 0.0;
      const deadStillPostSettleWall = Boolean(
        !sawDoorActionOcr &&
        !sawKeyClonePrompt &&
        hasPostTriRfd &&
        postTriRfdVal < 2.2 &&
        postTriMotVal < 2.2 && (
          (maxRPostTri >= 0 && maxRPostTri < 0.10 && vfPostTri < 0.14 && egoCovPostTri < 0.16) ||
          (egoCovPostTri < 0.02 && vfPostTri < 0.10)
        )
      );
      const emptyOrGlassAfterTri = Boolean(
        !hasParkedPostTri &&
        lpScorePostTri < 0.50 &&
        matchTopdownHotwireSig(ctx) < 0.58 &&
        (vfPostTri < 0.04 || (maxRPostTri >= 0 && maxRPostTri < 0.10 && vfPostTri < 0.10) || deadStillPostSettleWall)
      );
      if (emptyOrGlassAfterTri) {
        return {
          ok: false,
          reason: "empty_air_no_car_veto",
          airStealVetoed: true,
          triAttempted: triAttempted,
          lockpickAttempted: lockpickAttempted,
          hotwired: false,
          canceledLockpickUI: false,
          brokeWindow: false,
          breakWindowBypassed: false,
        };
      }
    }

    // Phase 3: qte_lockpick (active when doorLockpickQTE === true, shadow negative-sample mode when false)
    let lockpickRes = skipLockpickForBreakWindow
      ? { ok: false, reason: "skipped_prefer_break_window" }
      : { ok: true, reason: "skipped_already_seated" };
    if (!skipLockpickForBreakWindow && !checkSeatedNow(ctx.obs)) {
      if (toggles.doorLockpickQTE) {
        const lockpickCfg = Object.assign(
          { waitRingTimeoutSec: o.lockpickWaitSec, isKeyCloneAttempt: sawKeyClonePrompt },
          o.lockpick || {}
        );
        lockpickRes = yield* ctx.call("qte_lockpick", lockpickCfg);
        // FSM v232e (#2894 E334 P1 #3 — Late `△ 勾門鎖` / `撬鎖` / `破窗` prompt inside `lockpick_wait_ring`):
        // Earlier `steal_hold_tri` fired before Jason finished walking to the door; immediately re-hold `△`
        // (`steal_hold_tri_retry` + settle, early-breaking on `(R)` ring or seated) and re-run `qte_lockpick` ONCE!
        if (
          lockpickRes &&
          (lockpickRes.reason === "late_door_prompt_interrupt" || lockpickRes.lateDoorPromptDetected === true) &&
          !checkSeatedNow(ctx.obs) &&
          ctx.obs &&
          ctx.obs.s1 === "on_foot" &&
          !isStealCombatNow(ctx.obs) &&
          !isStealWantedOnFootNow(ctx.obs)
        ) {
          let lateTri = 0;
          const lateTriCap = Math.min(1.45, Math.max(0.25, Number(o.holdTriSec) || 1.35));
          while (lateTri < lateTriCap && !checkSeatedNow(ctx.obs) && ctx.obs && ctx.obs.s1 !== "menu" && !isStealCombatNow(ctx.obs) && !isStealWantedOnFootNow(ctx.obs)) {
            triAttempted = true;
            yield withPinnedStealTarget({ buttons: ["triangle"], stage: "door_prompt_triangle", tag: "steal_hold_tri_retry" });
            const dtLt1 = stepDt(ctx.obs);
            lateTri += dtLt1;
            if (!globalShadow && hasCargoPryPromptOcr(ctx.obs)) return makeCargoPryVetoRes(ctx.obs);
            if (isKeyClonePromptNow(ctx.obs)) sawKeyClonePrompt = true;
            const vLt1 = updateBoardCommercialGuard(ctx.obs, dtLt1);
            if (vLt1) return vLt1;
            updateSeatedDebounce(ctx.obs, dtLt1);
            const qLtNow = Number((ctx.obs && ctx.obs.qteCls) || 0);
            if (qLtNow === 2) break;
          }
          let lateSet = 0;
          const lateSetCap = Math.min(0.55, Math.max(0.10, Number(o.holdSettleSec) || 0.55));
          while (lateSet < lateSetCap && !checkSeatedNow(ctx.obs) && ctx.obs && ctx.obs.s1 !== "menu" && !isStealCombatNow(ctx.obs) && !isStealWantedOnFootNow(ctx.obs)) {
            if (Number((ctx.obs && ctx.obs.qteCls) || 0) === 2) break;
            yield withPinnedStealTarget({ buttons: [], stage: "door_prompt_triangle", tag: "steal_hold_tri_retry_settle" });
            const dtLt2 = stepDt(ctx.obs);
            lateSet += dtLt2;
            if (!globalShadow && hasCargoPryPromptOcr(ctx.obs)) return makeCargoPryVetoRes(ctx.obs);
            if (isKeyClonePromptNow(ctx.obs)) sawKeyClonePrompt = true;
            const vLt2 = updateBoardCommercialGuard(ctx.obs, dtLt2);
            if (vLt2) return vLt2;
            updateSeatedDebounce(ctx.obs, dtLt2);
          }
          if (!checkSeatedNow(ctx.obs) && ctx.obs && ctx.obs.s1 !== "menu" && !isStealCombatNow(ctx.obs) && !isStealWantedOnFootNow(ctx.obs)) {
            lockpickRes = yield* ctx.call("qte_lockpick", Object.assign(
              { waitRingTimeoutSec: Math.max(2.0, Number(o.lockpickWaitSec) || 2.0), isKeyCloneAttempt: sawKeyClonePrompt, disableLateDoorInterrupt: true },
              o.lockpick || {}
            ));
          }
        }
        if (lockpickRes && lockpickRes.reason === "phantom_wall_zero_veh_veto") {
          return {
            ok: false,
            reason: "phantom_wall_zero_veh_veto",
            airStealVetoed: true,
            triAttempted: triAttempted,
            lockpickAttempted: lockpickAttempted,
            hotwired: false,
            canceledLockpickUI: false,
            brokeWindow: false,
            lockpick: lockpickRes,
          };
        }
        if (lockpickRes && (lockpickRes.inCombat || lockpickRes.knockdownDetected || lockpickRes.reason === "aborted_in_combat" || lockpickRes.reason === "aborted_knockdown_standup") || isStealKnockdownNow(ctx.obs)) {
          const qte3eLp = yield* runMidStealGrappleQte3e({ lockpick: lockpickRes });
          if (qte3eLp) return qte3eLp;
          const kdLp = Boolean((lockpickRes && lockpickRes.knockdownDetected) || isStealKnockdownNow(ctx.obs));
          return {
            ok: false,
            reason: kdLp ? "aborted_knockdown_standup" : "aborted_in_combat",
            knockdownDetected: kdLp,
            inCombat: true,
            hotwired: false,
            canceledLockpickUI: false,
            brokeWindow: false,
            lockpick: lockpickRes,
          };
        }
        if ((lockpickRes && (lockpickRes.rcDroneVan || lockpickRes.reason === "aborted_rc_drone_van")) || isStealRcDroneVanNow(ctx.obs)) {
          return {
            ok: false,
            reason: "aborted_rc_drone_van",
            rcDroneVan: true,
            hotwired: false,
            canceledLockpickUI: false,
            brokeWindow: false,
            lockpick: lockpickRes,
          };
        }
        if ((lockpickRes && (lockpickRes.wantedOnFoot || lockpickRes.reason === "aborted_wanted_on_foot")) || isStealWantedOnFootNow(ctx.obs)) {
          return {
            ok: false,
            reason: "aborted_wanted_on_foot",
            wantedOnFoot: true,
            hotwired: false,
            canceledLockpickUI: false,
            brokeWindow: false,
            lockpick: lockpickRes,
          };
        }
        if (lockpickRes && (lockpickRes.unsellableCommercialVetoed || lockpickRes.ownRedSuvVetoed)) {
          // v144-pit170: Dismiss door lockpick UI cleanly (`circle`) and immediately abort BEFORE breaking window!
          let cLp = 0;
          while (cLp < o.cancelLockpickTapSec && ctx.obs && ctx.obs.s1 !== "menu") {
            yield { buttons: ["circle"], stage: "qte_mash_circle", tag: "steal_cancel_lockpick" };
            cLp += stepDt(ctx.obs);
          }
          let cLpW = 0;
          while (cLpW < 0.45 && ctx.obs && ctx.obs.s1 !== "menu") {
            yield { buttons: [], stage: "qte_mash_circle", tag: "steal_cancel_lockpick_settle" };
            cLpW += stepDt(ctx.obs);
          }
          return {
            ok: false,
            reason: lockpickRes.reason || "unsellable_commercial_lockpick_veto",
            unsellableCommercialVetoed: Boolean(lockpickRes.unsellableCommercialVetoed),
            ownRedSuvVetoed: Boolean(lockpickRes.ownRedSuvVetoed),
            airStealVetoed: true,
            sawTallBoxyDuringBoard: true,
            hotwired: false,
            canceledLockpickUI: true,
            brokeWindow: false,
            lockpick: lockpickRes,
          };
        }
        if (lockpickRes && lockpickRes.ok && (lockpickRes.reason === "unlocked" || lockpickRes.reason === "already_in_vehicle") && ctx.obs && ctx.obs.s1 === "in_vehicle") {
          lockpickUnlockedSeatedTrust = true;
          inVehStreakSec = Math.max(inVehStreakSec, effectiveSeatedConfirmSec);
        } else {
          updateSeatedDebounce(ctx.obs, safeDt(ctx.obs));
        }
      } else {
        let elapsed = 0;
        let maxScore = 0;
        const sig = globalThis.LOCKPICK_RING_SIG || null;
        const bypassTag = makeTag("door_lockpick_qte", toggles, false);
        while (elapsed < o.shadowLockpickSec && !checkSeatedNow(ctx.obs)) {
          if (sig && Array.isArray(sig.roi)) {
            const sc = Number(ctx.cv.match(sig.roi, sig)) || 0;
            if (sc > maxScore) maxScore = sc;
          }
          yield Object.assign(copyMlAct(ctx.obs.mlAct, bypassTag), { allowUnmaskedNegSample: true });
          const dt = safeDt(ctx.obs);
          elapsed += dt;
          updateSeatedDebounce(ctx.obs, dt);
        }
        lockpickRes = {
          ok: checkSeatedNow(ctx.obs),
          reason: checkSeatedNow(ctx.obs) ? "shadow_entered_vehicle" : "lockpick_shadow_bypass",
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
      while (bt < boardCap && !checkSeatedNow(ctx.obs) && ctx.obs.s1 !== "menu" && !isStealCombatNow(ctx.obs)) {
        yield { buttons: [], stage: "qte_mash_circle", tag: "steal_post_lockpick_board" };
        const bdt = stepDt(ctx.obs);
        bt += bdt;
        updateSeatedDebounce(ctx.obs, bdt);
      }
      if (isStealCombatNow(ctx.obs)) {
        const qte3ePb = yield* runMidStealGrappleQte3e({ lockpick: lockpickRes });
        if (qte3ePb) return qte3ePb;
        return {
          ok: false,
          reason: "aborted_in_combat",
          inCombat: true,
          hotwired: false,
          canceledLockpickUI: false,
          brokeWindow: false,
          lockpick: lockpickRes,
        };
      }
      const alreadyDriving = ctx.obs.s1 === "in_vehicle" && (Number(ctx.obs.motion) || 0) >= 1.2;
      if (!ctx.obs.engineRunning && !alreadyDriving && ctx.obs.s1 !== "menu") {
        postLockpickHotwireRes = yield* ctx.call("k3_hotwire", {
          toggles: toggles,
          hotwireSec: o.postLockpickHotwireSec,
          stopOnInVehicle: ctx.obs.s1 !== "in_vehicle",
        });
        if (postLockpickHotwireRes && (postLockpickHotwireRes.inCombat || postLockpickHotwireRes.knockdownDetected || postLockpickHotwireRes.reason === "aborted_in_combat" || postLockpickHotwireRes.reason === "aborted_knockdown_standup") || isStealKnockdownNow(ctx.obs)) {
          const kdHw1 = Boolean((postLockpickHotwireRes && postLockpickHotwireRes.knockdownDetected) || isStealKnockdownNow(ctx.obs));
          return {
            ok: false,
            reason: kdHw1 ? "aborted_knockdown_standup" : "aborted_in_combat",
            knockdownDetected: kdHw1,
            inCombat: true,
            hotwired: false,
            canceledLockpickUI: false,
            brokeWindow: false,
            lockpick: lockpickRes,
            hotwire: postLockpickHotwireRes,
          };
        }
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
    let breakWindowIgnitionRes = null;
    let breakWindowIgnitionSeatedProof = false;
    let breakWindowHotwireSkippedEmptyAir = false;
    if (lockpickRes && (lockpickRes.reason === "key_clone_prompt_interrupt" || lockpickRes.keyClonePromptDetected === true)) {
      sawKeyClonePrompt = true;
    }
    const noRingReason = Boolean(
      lockpickRes &&
      (lockpickRes.reason === "timeout_no_ring" ||
        lockpickRes.reason === "false_ring_camera_spun" ||
        lockpickRes.reason === "false_ring_nadir_pitch_slam" ||
        lockpickRes.reason === "false_ring_sky_pitch_slam" ||
        lockpickRes.reason === "key_clone_prompt_interrupt")
    );
    const curHood = Array.isArray(ctx.obs && ctx.obs.upperHoodLCR) && ctx.obs.upperHoodLCR.length >= 3
      ? ctx.obs.upperHoodLCR
      : [0.85, 0.85, 0.85];
    const hasLiveCorridor = Boolean(
      globalThis.__FSM_DRIVING_CORE__ &&
      typeof globalThis.__FSM_DRIVING_CORE__.hasActiveOnFootCorridorSensors === "function" &&
      globalThis.__FSM_DRIVING_CORE__.hasActiveOnFootCorridorSensors(ctx.obs)
    );
    // Require genuine vehicle evidence (vehFrac >= 0.11, close bbox w >= 0.18 || area >= 0.035, qteCls === 1, or active door-grab motion >= 1.5 when vehFrac is absent)
    // so concrete pillars (uC=0.115, vehFrac=0.049, motion<0.5) NEVER trigger □ 破窗!
    const liveDoorOcrPreBreak = Boolean(
      hasBreakWindowPromptOcr(ctx.obs) ||
      hasExteriorDoorLockpickOcr(ctx.obs)
    );
    const closeDoorProximityConfirmed = Boolean(
      liveDoorOcrPreBreak ||
      Number(ctx.obs && ctx.obs.qteCls) === 1 ||
      (ctx.obs && ctx.obs.vehFrac !== undefined && Number(ctx.obs.vehFrac) >= 0.11) ||
      (ctx.obs && ctx.obs.lowerCenterVehFrac !== undefined && Number(ctx.obs.lowerCenterVehFrac) >= 0.08) ||
      (ctx.obs && Array.isArray(ctx.obs.nearestVeh) && ctx.obs.nearestVeh.length >= 4 &&
        (Number(ctx.obs.nearestVeh[2]) >= 0.18 || (Number(ctx.obs.nearestVeh[2]) * Number(ctx.obs.nearestVeh[3])) >= 0.035)) ||
      (ctx.obs && ctx.obs.vehFrac === undefined && hasLiveCorridor && maxDoorApproachMotion >= 1.5 &&
        Math.min(Number(curHood[0]), Number(curHood[1]), Number(curHood[2])) <= 0.42 && Number(curHood[1]) <= 0.48)
    );
    const lockpickTimedOut = Boolean(
      lockpickRes &&
      !lockpickRes.ok &&
      !lockpickRes.bypassed &&
      !postLockpickHotwireRes &&
      (lockpickRes.reason === "lockpick_timeout" ||
        ((!o.breakWindowOnlyOnRing || closeDoorProximityConfirmed) && noRingReason))
    );
    const needsCancelCircle = Boolean(
      lockpickTimedOut &&
      lockpickRes.reason !== "false_ring_camera_spun" &&
      lockpickRes.reason !== "false_ring_nadir_pitch_slam" &&
      lockpickRes.reason !== "false_ring_sky_pitch_slam" &&
      lockpickRes.reason !== "key_clone_prompt_interrupt"
    );
    // v146-pit173 (#1187 E173 c02) + v150-pit177 (#1209/#1210 E177 c01 dark glass stale `qteCls=1` cure):
    // After `lockpickTimedOut` (no `(R)` ring ever appeared!), veto empty-air `steal_break_window` when
    // `!egoCarVisible && !hasParkedPreBreak` and EITHER `vf < 0.04` (even with stale glass `qteCls=1`!),
    // `vf < 0.06 && qteCls !== 1`, OR zero-road reflective glass (`maxR < 0.10 && vf < 0.10`)!
    const hasTrafficPreBreak = Boolean(ctx.obs && ctx.obs.traffic && typeof ctx.obs.traffic === "object");
    const pkPreBreak = hasTrafficPreBreak ? ctx.obs.traffic.parkedCarTarget : null;
    const hasParkedPreBreak = Boolean(pkPreBreak && pkPreBreak.present === true && (Number(pkPreBreak.area) || 0) >= 0.025);
    const vfPreBreak = (ctx.obs && ctx.obs.vehFrac !== undefined && ctx.obs.vehFrac !== null && Number.isFinite(Number(ctx.obs.vehFrac)))
      ? Number(ctx.obs.vehFrac)
      : 99.0;
    const r9PreBreak = Array.isArray(ctx.obs && ctx.obs.corridorRoad9) && ctx.obs.corridorRoad9.length >= 9
      ? ctx.obs.corridorRoad9 : null;
    let maxRPreBreak = -1.0;
    if (r9PreBreak) {
      maxRPreBreak = 0.0;
      for (let ri = 0; ri < 9; ri++) {
        const rv = Number(r9PreBreak[ri]) || 0.0;
        if (rv > maxRPreBreak) maxRPreBreak = rv;
      }
    }
    const emptyOrGlassPreBreak = Boolean(
      vfPreBreak < 0.04 ||
      (vfPreBreak < 0.06 && Number(ctx.obs && ctx.obs.qteCls) !== 1) ||
      (maxRPreBreak >= 0 && maxRPreBreak < 0.10 && vfPreBreak < 0.10)
    );
    const emptyAirBeforeBreak = Boolean(
      !skipLockpickForBreakWindow &&
      !liveDoorOcrPreBreak &&
      lockpickTimedOut &&
      hasTrafficPreBreak &&
      ctx.obs.s1 !== "in_vehicle" &&
      ctx.obs.traffic.egoCarVisible !== true &&
      !hasParkedPreBreak &&
      emptyOrGlassPreBreak &&
      matchTopdownHotwireSig(ctx) < 0.58
    );
    if (emptyAirBeforeBreak) {
      const accRyPreBreak = (lockpickRes && !lockpickRes.relevelDone && Number.isFinite(Number(lockpickRes.totalAccRy)))
        ? Number(lockpickRes.totalAccRy)
        : 0;
      if (accRyPreBreak > 0.14 && ctx.obs && ctx.obs.s1 !== "in_vehicle" && ctx.obs.s1 !== "menu" && ctx.obs.s1 !== "map" && ctx.obs.s1 !== "in_combat") {
        const undoSecPre = Math.min(4.50, Math.max(0.20, (accRyPreBreak * 0.92) / 0.48));
        let rlPre = 0;
        while (rlPre < undoSecPre && ctx.obs && ctx.obs.s1 !== "in_vehicle" && ctx.obs.s1 !== "menu" && ctx.obs.s1 !== "map" && ctx.obs.s1 !== "in_combat") {
          yield { lx: 0, ly: 0, rx: 0, ry: -0.48, r2: 0, l2: 0, buttons: [], stage: "qte_lockpick", tag: "pos:lockpick_relevel_horizon" };
          rlPre += stepDt(ctx.obs);
        }
      }
      // FSM v233g (E370 c06[873..970]): When a real car was JUST boarded (`ego>=0.45` + live pullback motion
      // or `sawPalmOcclusionDropInWait`) before palm fronds dropped `ego/vf` to `0`, arm the <=12.0s fresh-boarding
      // latch BEFORE returning `steal_not_seated` so `steal_fail_backout`/`mouse_maze` rescues via `(R)` ignition!
      const palmDropPreBrk = Boolean(lockpickRes && lockpickRes.sawPalmOcclusionDropInWait === true);
      const strongEgoPreBrk = Boolean(sawStrongCarDuringBoard || (lockpickRes && lockpickRes.sawStrongEgoCarInWait === true));
      const realBoardPreBrk = Boolean(
        !globalShadow &&
        (triAttempted || brokeWindow) &&
        (palmDropPreBrk || (strongEgoPreBrk && maxBoardMm >= 4.0 && maxBoardMot >= 6.0)) &&
        ctx.obs &&
        ctx.obs.s1 === "on_foot" &&
        ctx.obs.protagonistStandingVisible !== true &&
        !hasDoorExteriorPromptStealGuard(ctx.obs) &&
        !isStealCombatNow(ctx.obs) &&
        !isStealWantedOnFootNow(ctx.obs)
      );
      if (realBoardPreBrk) {
        globalThis.__FSM_RECENT_BOARDING_NO_EXIT_SEC__ = 12.0;
        if (!(Number(globalThis.__FSM_PALM_SEATED_IGN_COOLDOWN_SEC__) > 0.0)) {
          globalThis.__FSM_PALM_SEATED_IGN_PROBES_USED__ = 0;
        }
      }
      if (!globalShadow && (triAttempted || brokeWindow) && ctx.obs && ctx.obs.protagonistStandingVisible !== true && !isStealCombatNow(ctx.obs) && !isStealWantedOnFootNow(ctx.obs)) {
        globalThis.__FSM_RECENT_STEAL_ATTEMPT_SEC__ = 120.0;
      }
      return {
        ok: false,
        reason: "steal_not_seated",
        airStealVetoed: true,
        palmOcclusionFreshBoarded: realBoardPreBrk,
        lockpick: lockpickRes,
        canceledLockpickUI: false,
        brokeWindow: false,
        breakWindowBypassed: false,
        breakWindowHotwireSkippedEmptyAir: true,
        hotwired: false,
        hotwire: null,
      };
    }
    // v211 Fix 2B (#2027/#2028 E267 EV2 un-enterable airport tour bus / fence dead-still steal fast-abort):
    // If `steal_hold_tri` + `settle` + `lockpick_wait_ring` produced ZERO interaction animation (`maxTriRfd < 2.8 &&
    // maxTriMot < 2.5`) and `timeout_no_ring` (with no `勾門鎖`/`破窗`/`複製鑰匙` OCR):
    //   1) Skip redundant 1.9s `steal_hold_tri_retry`, AND
    //   2) If ultra-dead-still (`maxTriRfd < 1.5 && maxTriMot < 1.5`) with NO live `parkedCarTarget` (`!hasParkedPreBreak`),
    //      abort immediately BEFORE wasting 10+s in `steal_cancel_lockpick` -> `steal_break_window` -> blind hotwire!
    const deadStillTriNoRing = Boolean(
      !skipLockpickForBreakWindow &&
      lockpickRes &&
      lockpickRes.reason === "timeout_no_ring" &&
      hasTriRfd &&
      maxTriRfd < 2.8 &&
      maxTriMot < 2.5 &&
      !sawDoorActionOcr &&
      !sawKeyClonePrompt &&
      (lockpickRes.deadStillNoRing === true || maxTriRfd < 1.5)
    );
    const egoCarSeatedHintPreBreak = Boolean(
      ctx.obs && ctx.obs.traffic && typeof ctx.obs.traffic === "object" && ctx.obs.traffic.egoCarVisible === true
    );
    if (
      deadStillTriNoRing &&
      !checkSeatedNow(ctx.obs) &&
      !egoCarSeatedHintPreBreak &&
      !hasParkedPreBreak &&
      maxTriRfd < 1.5 &&
      maxTriMot < 1.5 &&
      matchTopdownHotwireSig(ctx) < 0.58 &&
      ctx.obs &&
      ctx.obs.s1 !== "in_vehicle"
    ) {
      return {
        ok: false,
        reason: "steal_dead_still_no_interaction",
        deadStillNoInteraction: true,
        airStealVetoed: true,
        lockpick: lockpickRes,
        canceledLockpickUI: false,
        brokeWindow: false,
        breakWindowBypassed: false,
        breakWindowHotwireSkippedEmptyAir: true,
        hotwired: false,
        hotwire: null,
      };
    }
    // v171 (#1389/#1392): Before falling into `□ steal_break_window` on `timeout_no_ring` in live play,
    // retry `△` (`steal_hold_tri_retry` 1.35s + 0.55s settle) ONCE so slightly offset approaches or late-appearing
    // `複製鑰匙` / `(R)` lockpick prompts cleanly open via `△` instead of immediately smashing glass with `□`!
    if (isKeyClonePromptNow(ctx.obs)) sawKeyClonePrompt = true;
    if (
      !checkSeatedNow(ctx.obs) &&
      !sawKeyClonePrompt &&
      !deadStillTriNoRing &&
      !skipLockpickForBreakWindow &&
      !(lockpickRes && lockpickRes.sawPalmOcclusionDropInWait === true) &&
      hasLiveCorridor &&
      closeDoorProximityConfirmed &&
      o.retryTriBeforeBreak !== false &&
      lockpickRes &&
      lockpickRes.reason === "timeout_no_ring" &&
      ctx.obs &&
      ctx.obs.s1 !== "menu" &&
      ctx.obs.s1 !== "in_combat"
    ) {
      let rtTri = 0;
      const rtTriCap = Math.min(1.35, Math.max(0.05, Number(o.holdTriSec) || 1.35));
      while (rtTri < rtTriCap && !checkSeatedNow(ctx.obs) && ctx.obs.s1 !== "menu" && ctx.obs.s1 !== "in_combat") {
        yield withPinnedStealTarget({ buttons: ["triangle"], stage: "door_prompt_triangle", tag: "steal_hold_tri_retry" });
        const dtr1 = stepDt(ctx.obs);
        rtTri += dtr1;
        if (!globalShadow && hasCargoPryPromptOcr(ctx.obs)) return makeCargoPryVetoRes(ctx.obs);
        if (isKeyClonePromptNow(ctx.obs)) sawKeyClonePrompt = true;
        const vRt1 = updateBoardCommercialGuard(ctx.obs, dtr1);
        if (vRt1) return vRt1;
        updateSeatedDebounce(ctx.obs, dtr1);
      }
      let rtSet = 0;
      const rtSetCap = Math.min(0.55, Math.max(0.05, Number(o.holdSettleSec) || 0.55));
      while (rtSet < rtSetCap && !checkSeatedNow(ctx.obs) && ctx.obs.s1 !== "menu" && ctx.obs.s1 !== "in_combat") {
        if (!globalShadow && hasCargoPryPromptOcr(ctx.obs)) return makeCargoPryVetoRes(ctx.obs);
        yield withPinnedStealTarget({ buttons: [], stage: "door_prompt_triangle", tag: "steal_hold_tri_retry_settle" });
        const dtr2 = stepDt(ctx.obs);
        rtSet += dtr2;
        if (!globalShadow && hasCargoPryPromptOcr(ctx.obs)) return makeCargoPryVetoRes(ctx.obs);
        if (isKeyClonePromptNow(ctx.obs)) sawKeyClonePrompt = true;
        const vRt2 = updateBoardCommercialGuard(ctx.obs, dtr2);
        if (vRt2) return vRt2;
        updateSeatedDebounce(ctx.obs, dtr2);
      }
      if (!checkSeatedNow(ctx.obs) && !sawKeyClonePrompt && toggles.doorLockpickQTE) {
        const lpSigRt = globalThis.LOCKPICK_RING_SIG || null;
        const lpScRt = (lpSigRt && Array.isArray(lpSigRt.roi) && ctx.cv && typeof ctx.cv.match === "function")
          ? (Number(ctx.cv.match(lpSigRt.roi, lpSigRt)) || 0.0) : 0.0;
        if (lpScRt >= 0.58 || matchTopdownHotwireSig(ctx) >= 0.58) {
          lockpickRes = yield* ctx.call("qte_lockpick", Object.assign(
            { waitRingTimeoutSec: 1.0 },
            o.lockpick || {}
          ));
          if (lockpickRes && lockpickRes.ok && ctx.obs && ctx.obs.s1 === "in_vehicle") {
            inVehStreakSec = Math.max(inVehStreakSec, effectiveSeatedConfirmSec);
          }
        }
      }
    }
    // v170-keyclone-rring (#1369/#1372/#1373) + FSM v225l (#2375 P0 #1 — E296 c01 Macan `(R)` ring solve!):
    // Hard `□` break-window veto whenever `複製鑰匙` / `鑰匙複製器` was seen at any point during wake/hold/lockpick!
    // Retry `△` (`pos:steal_key_clone_tri`, 2.2s) -> break settle as soon as `(R)` ring opens -> ALWAYS call `qte_lockpick`!
    if (isKeyClonePromptNow(ctx.obs)) sawKeyClonePrompt = true;
    if (hasBreakWindowPromptOcr(ctx.obs)) sawBreakWindowPrompt = true;
    if (hasHookLockPromptOcr(ctx.obs)) sawHookLockPrompt = true;
    // FSM v230n (#2604 #2 — Vic: "我剛剛看你破車窗，不是三角形勾車鎖"):
    // When `prioritizeTriangleLockpick === true` (all live `steal_and_sell_car` approaches!), NEVER fall into
    // `□ steal_break_window` on the 1st/2nd `timeout_no_ring` unless OCR explicitly shows `破窗` WITHOUT
    // `勾門鎖`/`複製鑰匙`! Keep `△` 勾車鎖 / 複製鑰匙 strictly primary!
    const prioritizeTriNow = Boolean(o.prioritizeTriangleLockpick === true);
    const triAttemptsPrior = Number.isFinite(Number(o.triNoRingAttempts)) ? Number(o.triNoRingAttempts) : 0;
    const explicitBreakOnlyOcr = Boolean(sawBreakWindowPrompt && !sawKeyClonePrompt && !sawHookLockPrompt);
    const hasLockpickDoorEvidence = Boolean(
      sawHookLockPrompt ||
      Number((ctx.obs && ctx.obs.qteCls) || 0) === 1 ||
      Number((ctx.obs && ctx.obs.qteCls) || 0) === 2 ||
      hasParkedPreBreak
    );
    // FSM v231b (#2791 — Hard-Lock `3. 勾鎖上車` Once Active):
    // NEVER bounce out with `triangle_lockpick_retry_needed` while an `(R)` lockpick ring is actively displayed
    // on screen (`LOCKPICK_RING_SIG >= 0.58 || topdown >= 0.58`)! Lock directly back into `qte_lockpick` to complete!
    const checkLiveDoorRingNow = () => {
      const lpSigChk = globalThis.LOCKPICK_RING_SIG || null;
      const lpScChk = (lpSigChk && Array.isArray(lpSigChk.roi) && ctx.cv && typeof ctx.cv.match === "function")
        ? (Number(ctx.cv.match(lpSigChk.roi, lpSigChk)) || 0.0) : 0.0;
      return Boolean(lpScChk >= 0.58 || matchTopdownHotwireSig(ctx) >= 0.58);
    };
    if (
      !checkSeatedNow(ctx.obs) &&
      !sawKeyClonePrompt &&
      toggles.doorLockpickQTE &&
      lockpickRes &&
      lockpickRes.reason === "timeout_no_ring" &&
      checkLiveDoorRingNow()
    ) {
      lockpickRes = yield* ctx.call("qte_lockpick", Object.assign(
        { waitRingTimeoutSec: 2.6 },
        o.lockpick || {}
      ));
      if (lockpickRes && lockpickRes.ok && ctx.obs && ctx.obs.s1 === "in_vehicle") {
        inVehStreakSec = Math.max(inVehStreakSec, effectiveSeatedConfirmSec);
      }
    }
    const failedCarTargetSnapshot = pinnedStealBevTarget
      ? { fwdM: Number(pinnedStealBevTarget.fwdM) || 2.0, latM: Number(pinnedStealBevTarget.latM) || 0.0 }
      : null;
    if (
      !checkSeatedNow(ctx.obs) &&
      !sawKeyClonePrompt &&
      prioritizeTriNow &&
      hasLockpickDoorEvidence &&
      !skipLockpickForBreakWindow &&
      lockpickRes &&
      lockpickRes.reason === "timeout_no_ring" &&
      !checkLiveDoorRingNow() &&
      !explicitBreakOnlyOcr &&
      triAttemptsPrior < 2
    ) {
      return {
        ok: false,
        reason: "triangle_lockpick_retry_needed",
        triRetryNeeded: true,
        failedCarTarget: failedCarTargetSnapshot,
        lockpick: lockpickRes,
        canceledLockpickUI: false,
        brokeWindow: false,
        breakWindowBypassed: false,
        breakWindowHotwireSkippedEmptyAir: true,
        hotwired: Boolean(postLockpickHotwireRes && postLockpickHotwireRes.hotwired),
      };
    }
    if (!checkSeatedNow(ctx.obs) && sawKeyClonePrompt && (skipLockpickForBreakWindow || lockpickTimedOut)) {
      let kcRetryHold = 0;
      const kcRetryHoldCap = 2.2;
      while (kcRetryHold < kcRetryHoldCap && !checkSeatedNow(ctx.obs) && ctx.obs && ctx.obs.s1 !== "menu" && ctx.obs.s1 !== "in_combat") {
        yield withPinnedStealTarget({ buttons: ["triangle"], stage: "door_prompt_triangle", tag: "pos:steal_key_clone_tri" });
        const dtKr = stepDt(ctx.obs);
        kcRetryHold += dtKr;
        sampleKeyCloneOcrFlags(ctx.obs);
        updateSeatedDebounce(ctx.obs, dtKr);
      }
      let kcRetrySettle = 0;
      while (kcRetrySettle < 1.5 && !checkSeatedNow(ctx.obs) && ctx.obs && ctx.obs.s1 !== "menu" && ctx.obs.s1 !== "in_combat") {
        if (hasKeyCloneRingNow(ctx).open) break;
        yield withPinnedStealTarget({ buttons: [], stage: "door_prompt_triangle", tag: "pos:steal_key_clone_settle" });
        const dtKs = stepDt(ctx.obs);
        kcRetrySettle += dtKs;
        sampleKeyCloneOcrFlags(ctx.obs);
        updateSeatedDebounce(ctx.obs, dtKs);
      }
      const kcSolvedRetry = yield* trySolveKeyCloneRingAndSeat();
      if (kcSolvedRetry) return kcSolvedRetry;
      if (!(o.allowKeyCloneBreakFallback === true && sawBreakWindowPrompt && toggles.breakWindowFallback && ctx.obs && ctx.obs.s1 === "on_foot")) {
        return {
          ok: checkSeatedNow(ctx.obs),
          reason: checkSeatedNow(ctx.obs) ? "car_stolen" : "key_clone_triangle_only_no_smash",
          keyCloneDetected: true,
          lockpick: lockpickRes,
          canceledLockpickUI: false,
          brokeWindow: false,
          breakWindowBypassed: false,
          hotwired: Boolean(postLockpickHotwireRes && postLockpickHotwireRes.hotwired),
        };
      }
    }
    let deadStillBreakWindow = false;
    let emptyAirPostBreak = false;
    if (!checkSeatedNow(ctx.obs) && (skipLockpickForBreakWindow || lockpickTimedOut)) {
      if (toggles.breakWindowFallback) {
        if (needsCancelCircle) {
          canceledLockpickUI = true;
          let tCancel = 0;
          while (tCancel < o.cancelLockpickTapSec && !checkSeatedNow(ctx.obs)) {
            yield { buttons: ["circle"], stage: "qte_mash_circle", tag: "steal_cancel_lockpick" };
            const dt = stepDt(ctx.obs);
            tCancel += dt;
            updateSeatedDebounce(ctx.obs, dt);
          }
          tCancel = 0;
          while (tCancel < o.cancelLockpickSettleSec && !checkSeatedNow(ctx.obs)) {
            yield { buttons: [], stage: "qte_mash_circle", tag: "steal_cancel_lockpick_settle" };
            const dt = stepDt(ctx.obs);
            tCancel += dt;
            updateSeatedDebounce(ctx.obs, dt);
          }
        }
        if (!globalShadow && hasCargoPryPromptOcr(ctx.obs)) return makeCargoPryVetoRes(ctx.obs);
        brokeWindow = true;
        let sawInVehicleDuringBreak = false;
        // v211 Fix 2C (#2027/#2028 E267 c03_ep06 / c04_ep08 / c15_ep20 dead-still break-window fast-abort):
        // Genuine `□` window-smash + climb-in ALWAYS animates with `rfd >= 12.7 && mot >= 17.1` across all 4/4 GOLD
        // break-window sells (`SELL #1/#3/#8/#11`). If explicit live `rawFrameDiff` & `motion` remain `< 3.0` through
        // `1.4s` hold + `1.1s` settle with no vehicle entry / no in-cab ring, abort settle early & skip blind hotwire!
        let hasBwRfd = false;
        let maxBwRfd = 0;
        let maxBwMot = 0;
        deadStillBreakWindow = false;
        function sampleBwMotion(obsBw) {
          if (!obsBw || typeof obsBw !== "object") return;
          if (obsBw.rawFrameDiff !== undefined && obsBw.rawFrameDiff !== null && Number.isFinite(Number(obsBw.rawFrameDiff))) {
            hasBwRfd = true;
            const rB = Number(obsBw.rawFrameDiff);
            if (rB > maxBwRfd) maxBwRfd = rB;
          }
          const mB = Number(obsBw.motionEma !== undefined && obsBw.motionEma !== null ? obsBw.motionEma : obsBw.motion) || 0;
          if (mB > maxBwMot) maxBwMot = mB;
        }
        let t = 0;
        const effBwHoldSec = (sawKeyClonePrompt && sawBreakWindowPrompt && o.allowKeyCloneBreakFallback === true && (c.breakWindowHoldSec === undefined || c.breakWindowHoldSec === null))
          ? Math.max(o.breakWindowHoldSec, 2.2)
          : o.breakWindowHoldSec;
        while (t < effBwHoldSec && !checkSeatedNow(ctx.obs)) {
          if (!globalShadow && hasCargoPryPromptOcr(ctx.obs)) return makeCargoPryVetoRes(ctx.obs);
          sampleBwMotion(ctx.obs);
          yield { buttons: ["square"], stage: "qte_mash_square", tag: "steal_break_window" };
          const dt = stepDt(ctx.obs);
          t += dt;
          sampleBwMotion(ctx.obs);
          if (updateSeatedDebounce(ctx.obs, dt)) sawInVehicleDuringBreak = true;
        }
        if (checkSeatedNow(ctx.obs)) sawInVehicleDuringBreak = true;
        t = 0;
        let sawCloneKeyDuringBreakSettle = false;
        while (t < o.breakWindowSettleSec && !checkSeatedNow(ctx.obs)) {
          if (!globalShadow && hasCargoPryPromptOcr(ctx.obs)) return makeCargoPryVetoRes(ctx.obs);
          sampleBwMotion(ctx.obs);
          sampleKeyCloneOcrFlags(ctx.obs);
          if (t >= 0.8 && matchTopdownHotwireSig(ctx) >= 0.60) {
            break;
          }
          // FSM v232b (#2846 E331 c05 `["⑤複製鑰匙","破窗"]` appearing during `steal_break_window_settle` while `on_foot`):
          // Exit idle settle cleanly & execute a fresh `△` key-clone hold (`pos:steal_key_clone_tri`) instead of
          // falsely dropping into blind `qte_lockpick` / `seated_vehicle_probe_fwd` while still `on_foot`!
          if (
            !globalShadow &&
            t >= 0.55 &&
            ctx.obs &&
            ctx.obs.s1 === "on_foot" &&
            !sawInVehicleDuringBreak &&
            isKeyClonePromptNow(ctx.obs) &&
            Number(ctx.obs.qteCls || 0) === 0
          ) {
            sawCloneKeyDuringBreakSettle = true;
            break;
          }
          const ocrBwNow = (ctx.obs && Array.isArray(ctx.obs.v3LiveOCRSample)) ? ctx.obs.v3LiveOCRSample : [];
          const hasRingOcrBwNow = ocrBwNow.some((s) => String(s || "").indexOf("®") >= 0);
          if (
            t >= 1.10 &&
            hasBwRfd &&
            !sawInVehicleDuringBreak &&
            maxBwRfd < 3.0 &&
            maxBwMot < 3.0 &&
            !hasRingOcrBwNow &&
            matchTopdownHotwireSig(ctx) < 0.58
          ) {
            deadStillBreakWindow = true;
            break;
          }
          yield { buttons: [], stage: "qte_mash_square", tag: "steal_break_window_settle" };
          const dt = stepDt(ctx.obs);
          t += dt;
          sampleBwMotion(ctx.obs);
          if (updateSeatedDebounce(ctx.obs, dt)) sawInVehicleDuringBreak = true;
        }
        if (sawCloneKeyDuringBreakSettle && !checkSeatedNow(ctx.obs) && ctx.obs && ctx.obs.s1 === "on_foot") {
          let kcMidHold = 0;
          while (kcMidHold < 1.8 && !checkSeatedNow(ctx.obs) && ctx.obs && ctx.obs.s1 !== "menu" && !isStealCombatNow(ctx.obs)) {
            triAttempted = true;
            yield withPinnedStealTarget({ buttons: ["triangle"], stage: "door_prompt_triangle", tag: "pos:steal_key_clone_tri" });
            const dtKm = stepDt(ctx.obs);
            kcMidHold += dtKm;
            sampleKeyCloneOcrFlags(ctx.obs);
            updateSeatedDebounce(ctx.obs, dtKm);
          }
          let kcMidSettle = 0;
          while (kcMidSettle < 1.2 && !checkSeatedNow(ctx.obs) && ctx.obs && ctx.obs.s1 !== "menu" && !isStealCombatNow(ctx.obs)) {
            if (hasKeyCloneRingNow(ctx).open) break;
            yield withPinnedStealTarget({ buttons: [], stage: "door_prompt_triangle", tag: "pos:steal_key_clone_settle" });
            const dtKm2 = stepDt(ctx.obs);
            kcMidSettle += dtKm2;
            sampleKeyCloneOcrFlags(ctx.obs);
            updateSeatedDebounce(ctx.obs, dtKm2);
          }
          const kcMidRes = yield* trySolveKeyCloneRingAndSeat();
          if (kcMidRes) return kcMidRes;
          if (!checkSeatedNow(ctx.obs) && ctx.obs && ctx.obs.s1 === "on_foot" && matchTopdownHotwireSig(ctx) < 0.58) {
            return {
              ok: false,
              reason: "key_clone_triangle_only_no_smash",
              keyCloneDetected: true,
              hotwired: false,
              canceledLockpickUI: canceledLockpickUI,
              brokeWindow: true,
              breakWindowBypassed: false,
              lockpick: lockpickRes,
            };
          }
        }
        if (checkSeatedNow(ctx.obs)) sawInVehicleDuringBreak = true;
        if (
          deadStillBreakWindow &&
          !checkSeatedNow(ctx.obs) &&
          !sawInVehicleDuringBreak &&
          !(ctx.obs && ctx.obs.traffic && typeof ctx.obs.traffic === "object" && ctx.obs.traffic.egoCarVisible === true) &&
          matchTopdownHotwireSig(ctx) < 0.58
        ) {
          const accRyDeadBw = (lockpickRes && !lockpickRes.relevelDone && Number.isFinite(Number(lockpickRes.totalAccRy)))
            ? Number(lockpickRes.totalAccRy)
            : 0;
          if (accRyDeadBw > 0.14 && ctx.obs && ctx.obs.s1 !== "in_vehicle" && ctx.obs.s1 !== "menu" && ctx.obs.s1 !== "map" && ctx.obs.s1 !== "in_combat") {
            const undoSecDeadBw = Math.min(1.20, Math.max(0.20, (accRyDeadBw * 0.90) / 0.48));
            let rlDeadBw = 0;
            while (rlDeadBw < undoSecDeadBw && ctx.obs && ctx.obs.s1 !== "in_vehicle" && ctx.obs.s1 !== "menu" && ctx.obs.s1 !== "map" && ctx.obs.s1 !== "in_combat") {
              yield { lx: 0, ly: 0, rx: 0, ry: -0.48, r2: 0, l2: 0, buttons: [], stage: "qte_lockpick", tag: "pos:lockpick_relevel_horizon" };
              rlDeadBw += stepDt(ctx.obs);
            }
          }
          return {
            ok: false,
            reason: "steal_dead_still_no_interaction",
            deadStillNoInteraction: true,
            airStealVetoed: true,
            lockpick: lockpickRes,
            canceledLockpickUI: canceledLockpickUI,
            brokeWindow: true,
            breakWindowBypassed: false,
            breakWindowHotwireSkippedEmptyAir: true,
            hotwired: false,
            hotwire: null,
          };
        }
        // Trial #4 + Round 2 + Round 3 + v145-pit172 (#1181 E172 c01 f=584 un-ignited `$9,590` `亞班尼 騎兵 XL`!):
        // Broken-into locked cars NEVER start with a running engine on tick 0 — Swift's noisy `obs.engineRunning`
        // heuristic can falsely read `true` from camera-settle speed/siren audio (`f=584: spd=0.507, flw=0.015..0.022`).
        // Whenever `flowMagMean` is reported and `< 0.024` (car not rolling!) OR `®` ring OCR appears on screen,
        // ALWAYS run `qte_lockpick(isIgnitionAttempt: true)` -> `k3_hotwire` fallback BEFORE opening the Pause Map!
        breakWindowIgnitionRes = null;
        const alreadySeatedPostBreak = checkSeatedNow(ctx.obs);
        const inCabRingVisibleNow = matchTopdownHotwireSig(ctx) >= 0.58;
        const hasFlowPostBreak = Boolean(
          ctx.obs && ctx.obs.flowMagMean !== undefined && ctx.obs.flowMagMean !== null && Number.isFinite(Number(ctx.obs.flowMagMean))
        );
        const flowPostBreak = hasFlowPostBreak ? Number(ctx.obs.flowMagMean) : 99.0;
        const ocrArrPostBreak = (ctx.obs && Array.isArray(ctx.obs.v3LiveOCRSample)) ? ctx.obs.v3LiveOCRSample : [];
        const hasRingOcrPostBreak = ocrArrPostBreak.some((s) => String(s || "").indexOf("®") >= 0);
        const stationaryPostBreak = Boolean((hasFlowPostBreak && flowPostBreak < 0.024) || hasRingOcrPostBreak);
        // v146-pit173 (#1187 E173 c02 f=324..398 & f=1393..1487 empty-asphalt blind lockpick pitch-down cure!):
        // After 1.4s `□` smash + 3.4s settle, if Jason NEVER boarded (`!alreadySeatedPostBreak && !sawInVehicleDuringBreak`),
        // Stage-5.3 traffic confirms `!egoCarVisible`, `vehFrac < 0.10`, no nearby parked car (`area < 0.025`),
        // and no `(R)` ring / `®` OCR is visible -> we smashed EMPTY AIR! NEVER run blind `qte_lockpick` on foot
        // (which spun `ry=+0.67` on warm asphalt and pitched the camera 90° straight down at the manhole cover!).
        const hasTrafficPostBreak = Boolean(ctx.obs && ctx.obs.traffic && typeof ctx.obs.traffic === "object");
        const pkPostBreak = hasTrafficPostBreak ? ctx.obs.traffic.parkedCarTarget : null;
        const hasParkedPostBreak = Boolean(pkPostBreak && pkPostBreak.present === true && (Number(pkPostBreak.area) || 0) >= 0.025);
        const vfPostBreak = (ctx.obs && ctx.obs.vehFrac !== undefined && ctx.obs.vehFrac !== null && Number.isFinite(Number(ctx.obs.vehFrac)))
          ? Number(ctx.obs.vehFrac)
          : 99.0;
        emptyAirPostBreak = Boolean(
          !alreadySeatedPostBreak &&
          !sawInVehicleDuringBreak &&
          !inCabRingVisibleNow &&
          !hasRingOcrPostBreak &&
          hasTrafficPostBreak &&
          ctx.obs.traffic.egoCarVisible !== true &&
          vfPostBreak < 0.10 &&
          !hasParkedPostBreak
        );
        if (emptyAirPostBreak) {
          breakWindowHotwireSkippedEmptyAir = true;
          const accRyAfterBreak = (lockpickRes && !lockpickRes.relevelDone && Number.isFinite(Number(lockpickRes.totalAccRy)))
            ? Number(lockpickRes.totalAccRy)
            : 0;
          if (accRyAfterBreak > 0.14 && ctx.obs && ctx.obs.s1 !== "in_vehicle" && ctx.obs.s1 !== "menu" && ctx.obs.s1 !== "map") {
            const undoSecPost = Math.min(1.20, Math.max(0.20, (accRyAfterBreak * 0.90) / 0.48));
            let rlPost = 0;
            while (rlPost < undoSecPost && ctx.obs && ctx.obs.s1 !== "in_vehicle" && ctx.obs.s1 !== "menu" && ctx.obs.s1 !== "map") {
              yield { lx: 0, ly: 0, rx: 0, ry: -0.48, r2: 0, l2: 0, buttons: [], stage: "qte_lockpick", tag: "pos:lockpick_relevel_horizon" };
              rlPost += stepDt(ctx.obs);
            }
          }
        }
        const hasMmPostBreak = Boolean(
          ctx.obs && ctx.obs.minimapDiff !== undefined && ctx.obs.minimapDiff !== null && Number.isFinite(Number(ctx.obs.minimapDiff))
        );
        const mmPostBreak = hasMmPostBreak ? Number(ctx.obs.minimapDiff) : 99.0;
        const motPostBreak = Number(
          ctx.obs && (ctx.obs.motionEma !== undefined && ctx.obs.motionEma !== null ? ctx.obs.motionEma : ctx.obs.motion)
        ) || 0;
        // FSM v230x (#2745 P0 #1 — E325 c02 seated dead-engine minivan `s1=on_foot, egoCarCoverage=0.56` cure!)
        // + FSM v232z (#3192 P0 #1 — E361 c06/c09 post-break-window unignited `(R)` skip cure!):
        // When broken-into (`brokeWindow===true`), GTA VI's minimap zoom-out & boarding camera settle leave
        // `mm=7..13` and `mot=4.6..11.2` even while the car is dead-stationary (`flow<0.012`, `physSeatedInCar=true`,
        // `physEngineActive=false`, `physMoving=false`). Trust Tier-2 GPU `physSeatedInCar && !physEngineActive &&
        // !physMoving` + low optical flow `< 0.012` to enable `allowBlindIgnitionSweep:true` (guarded by
        // `falseRingMotionThresh:20.0, falseRingAbortSec:0.25`) so `qte_lockpick` sweeps & solves the `(R)` ring
        // BEFORE exiting `steal_car` instead of timing out in 0.35s into 5s of useless `circle` mashing!
        // Strictly preserves Gate #56 (`spin=0` on normal non-break-window boarding & moving cars)!
        const dtPostBreak = (ctx.obs && ctx.obs.dynamicTruth && typeof ctx.obs.dynamicTruth === "object")
          ? ctx.obs.dynamicTruth
          : null;
        const gpuSeatedUnignitedPostBreak = Boolean(
          brokeWindow &&
          dtPostBreak !== null &&
          dtPostBreak.physSeatedInCar === true &&
          dtPostBreak.physEngineActive === false &&
          dtPostBreak.physMoving !== true &&
          (!hasFlowPostBreak || flowPostBreak < 0.012)
        );
        const seatedRearQuarterBlindIgn = Boolean(
          gpuSeatedUnignitedPostBreak || (
            brokeWindow &&
            hasTrafficPostBreak &&
            ctx.obs.traffic.egoCarVisible === true &&
            (Number(ctx.obs.traffic.egoCarCoverage) || 0) >= 0.40 &&
            (!hasFlowPostBreak || flowPostBreak < 0.010) &&
            (!hasMmPostBreak || mmPostBreak < 2.2) &&
            motPostBreak < 4.5 &&
            (!ctx.obs.engineRunning || ctx.obs.s1 !== "in_vehicle")
          )
        );
        if (
          !emptyAirPostBreak &&
          (!skipLockpickForBreakWindow || seatedRearQuarterBlindIgn) &&
          (!alreadySeatedPostBreak || !ctx.obs.engineRunning || inCabRingVisibleNow || stationaryPostBreak) &&
          toggles.doorLockpickQTE &&
          o.breakWindowIgnitionRingSec > 0
        ) {
          const ignCfg = Object.assign(
            {
              isIgnitionAttempt: true,
              exitOnInVehicle: false,
              allowBlindIgnitionSweep: seatedRearQuarterBlindIgn,
              falseRingMotionThresh: seatedRearQuarterBlindIgn ? 20.0 : 6.5,
              falseRingAbortSec: 0.25,
              waitRingTimeoutSec: o.breakWindowIgnitionRingSec,
              timeoutSec: o.breakWindowIgnitionTimeoutSec,
            },
            o.lockpick || {}
          );
          breakWindowIgnitionRes = yield* ctx.call("qte_lockpick", ignCfg);
          if ((breakWindowIgnitionRes && (breakWindowIgnitionRes.inCombat || breakWindowIgnitionRes.knockdownDetected || breakWindowIgnitionRes.reason === "aborted_knockdown_standup")) || isStealKnockdownNow(ctx.obs)) {
            const kdIgn = Boolean((breakWindowIgnitionRes && breakWindowIgnitionRes.knockdownDetected) || isStealKnockdownNow(ctx.obs));
            return {
              ok: false,
              reason: kdIgn ? "aborted_knockdown_standup" : "aborted_in_combat",
              knockdownDetected: kdIgn,
              inCombat: true,
              hotwired: false,
              canceledLockpickUI: canceledLockpickUI,
              brokeWindow: brokeWindow,
              lockpick: lockpickRes,
            };
          }
          if (breakWindowIgnitionRes && breakWindowIgnitionRes.ok) {
            sawInVehicleDuringBreak = true;
            if (ctx.obs && (ctx.obs.s1 === "in_vehicle" || (ctx.obs.traffic && ctx.obs.traffic.egoCarVisible === true && (Number(ctx.obs.traffic.egoCarCoverage) || 0) >= 0.40))) {
              inVehStreakSec = Math.max(inVehStreakSec, effectiveSeatedConfirmSec);
              breakWindowIgnitionSeatedProof = true;
            }
          } else if (updateSeatedDebounce(ctx.obs, stepDt(ctx.obs))) {
            sawInVehicleDuringBreak = true;
          }
        }
        // Trial #2 fix + v145-pit172: Gate post-break-window k3_hotwire on confirmed `s1 === "in_vehicle"`
        // while engine is not running OR car is still dead-stationary (`flowMagMean < 0.018`), or explicit force!
        const hasFlowPostIgn = Boolean(
          ctx.obs && ctx.obs.flowMagMean !== undefined && ctx.obs.flowMagMean !== null && Number.isFinite(Number(ctx.obs.flowMagMean))
        );
        const stillDeadFlowPostIgn = Boolean(hasFlowPostIgn && Number(ctx.obs.flowMagMean) < 0.018);
        const needInVehHotwire = sawInVehicleDuringBreak && (!ctx.obs.engineRunning || stillDeadFlowPostIgn) && !(breakWindowIgnitionRes && breakWindowIgnitionRes.ok);
        const needForcedHotwire = Boolean(o.forceBreakWindowHotwire) && !checkSeatedNow(ctx.obs);
        if (needInVehHotwire || needForcedHotwire) {
          breakWindowHotwireRes = yield* ctx.call("k3_hotwire", {
            toggles: toggles,
            hotwireSec: o.breakWindowHotwireSec,
            stopOnInVehicle: needForcedHotwire && !sawInVehicleDuringBreak,
            ignoreStaleEngineRunning: stillDeadFlowPostIgn,
          });
          if ((breakWindowHotwireRes && (breakWindowHotwireRes.inCombat || breakWindowHotwireRes.knockdownDetected || breakWindowHotwireRes.reason === "aborted_knockdown_standup")) || isStealKnockdownNow(ctx.obs)) {
            const kdHw2 = Boolean((breakWindowHotwireRes && breakWindowHotwireRes.knockdownDetected) || isStealKnockdownNow(ctx.obs));
            return {
              ok: false,
              reason: kdHw2 ? "aborted_knockdown_standup" : "aborted_in_combat",
              knockdownDetected: kdHw2,
              inCombat: true,
              hotwired: false,
              canceledLockpickUI: canceledLockpickUI,
              brokeWindow: brokeWindow,
              lockpick: lockpickRes,
              hotwire: breakWindowHotwireRes,
            };
          }
          if (breakWindowHotwireRes && (breakWindowHotwireRes.unsellableCommercialVetoed || breakWindowHotwireRes.ownRedSuvVetoed)) {
            if (ctx.obs && ctx.obs.s1 === "in_vehicle") {
              let bwBailT = 0;
              while (bwBailT < 0.35 && ctx.obs && ctx.obs.s1 === "in_vehicle") {
                yield { lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0, buttons: ["triangle"], stage: "door_prompt_triangle", tag: "pos:own_car_or_nonsedan_bailout" };
                bwBailT += stepDt(ctx.obs);
              }
            }
            return {
              ok: false,
              reason: breakWindowHotwireRes.reason || "unsellable_commercial_hotwire_veto",
              ownRedSuvVetoed: Boolean(breakWindowHotwireRes.ownRedSuvVetoed),
              unsellableCommercialVetoed: Boolean(breakWindowHotwireRes.unsellableCommercialVetoed),
              hotwired: false,
              canceledLockpickUI: canceledLockpickUI,
              brokeWindow: brokeWindow,
              lockpick: lockpickRes,
              hotwire: breakWindowHotwireRes,
            };
          }
          if (ctx.obs && ctx.obs.s1 === "in_vehicle") {
            inVehStreakSec = Math.max(inVehStreakSec, effectiveSeatedConfirmSec);
          }
        } else if (!sawInVehicleDuringBreak && !checkSeatedNow(ctx.obs)) {
          breakWindowHotwireSkippedEmptyAir = true;
        }
      } else {
        breakWindowBypassed = true;
      }
    }

    // Phase 4: steal_wait_seated (cut short to emptyAirWaitSeatedSec when empty-air break-window OR
    // unconfirmed free-roam timeout_no_ring had low motion < 1.5 -> Trial #7 speedup 12s -> ~4s!)
    // + Pit Stop 140 (#1037 v124-pit140 E140 c09 overhead tree-canopy s1=on_foot stall):
    // After confirmed lockpick/hotwire/boarding (`hasPostBoardCarEvidence`), if GTA VI keeps an overhead
    // camera so `s1` stays `"on_foot"` with dead-flat stationary telemetry, emit a crisp K6-clean
    // `0.22s` horizon level-up (`ry=-0.35`, stage="qte_lockpick") + `1.5s` `pos:seated_vehicle_probe_fwd`
    // (`r2=0.55`, stage="driving", 0 K6 masks) to roll out from under the canopy and latch driving!
    const priorHotwired = Boolean(
      (postLockpickHotwireRes && postLockpickHotwireRes.hotwired) ||
      (breakWindowHotwireRes && breakWindowHotwireRes.hotwired) ||
      (breakWindowIgnitionRes && breakWindowIgnitionRes.ok)
    );
    const priorHotwireRes = breakWindowHotwireRes || postLockpickHotwireRes;

    function checkHasPostBoardCarEvidence(obs) {
      const hasRouteGpsNow = Boolean(
        obs && obs.route && typeof obs.route === "object" &&
        obs.route.active === true && Number(obs.minimapGpsConf || 0) >= 0.25
      );
      const hasEgoCarCenteredNow = Boolean(
        obs && obs.traffic && typeof obs.traffic === "object" &&
        obs.traffic.egoCarVisible === true && Number(obs.traffic.egoCarCoverage || 0) >= 0.22
      );
      return Boolean(
        lockpickConfirmedPeak ||
        priorHotwired ||
        breakWindowIgnitionSeatedProof ||
        (brokeWindow && !breakWindowHotwireSkippedEmptyAir) ||
        hasRouteGpsNow ||
        hasEgoCarCenteredNow
      );
    }

    let seated = checkSeatedNow(ctx.obs) || breakWindowIgnitionSeatedProof;
    let seatedByDriveProbe = false;
    let sawTopDownDuringWaitSeated = false;
    if (!seated) {
      let waitSec = 0;
      let movingConfirmSec = 0;
      let deadFlatWaitSec = 0;
      let phantomSeatedZeroVehSec = 0;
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
        if (isStealKnockdownNow(ctx.obs)) {
          return {
            ok: false,
            reason: "aborted_knockdown_standup",
            knockdownDetected: true,
            inCombat: true,
            hotwired: priorHotwired,
            canceledLockpickUI: canceledLockpickUI,
            brokeWindow: brokeWindow,
            lockpick: lockpickRes,
          };
        }
        if (checkSeatedNow(ctx.obs)) {
          seated = true;
          break;
        }
        const obsW = ctx.obs || {};
        const dt = stepDt(obsW);
        // FSM v232e (#2894 E334 P0 #2 — Phantom `WARNING DO NOT PARK HERE` `steal_wait_seated` zero-veh fast-abort):
        if (
          !globalShadow &&
          !priorHotwired &&
          !lockpickConfirmedPeak &&
          obsW.s1 === "on_foot" &&
          obsW.traffic && typeof obsW.traffic === "object" &&
          obsW.traffic.egoCarVisible !== true &&
          !(obsW.traffic.parkedCarTarget && obsW.traffic.parkedCarTarget.present === true) &&
          obsW.vehFrac !== undefined && obsW.vehFrac !== null && Number.isFinite(Number(obsW.vehFrac)) &&
          Number(obsW.vehFrac) < 0.03 &&
          !checkDoorActionOcrNow(obsW)
        ) {
          phantomSeatedZeroVehSec += dt;
          if ((phantomSeatedZeroVehSec + 1e-6) >= 0.25) {
            return {
              ok: false,
              reason: "phantom_wall_zero_veh_veto",
              airStealVetoed: true,
              triAttempted: triAttempted,
              lockpickAttempted: lockpickAttempted,
              hotwired: false,
              canceledLockpickUI: canceledLockpickUI,
              brokeWindow: brokeWindow,
              lockpick: lockpickRes,
            };
          }
        } else {
          phantomSeatedZeroVehSec = 0;
        }
        if ((Number(obsW.motion) || 0) >= 0.8 && obsW.s1 !== "on_foot" && obsW.s1 !== "menu") {
          movingConfirmSec += dt;
          if (movingConfirmSec >= 0.5) {
            seated = true;
            break;
          }
        } else {
          movingConfirmSec = 0;
        }
        const hasMmW = obsW.minimapDiff !== undefined && obsW.minimapDiff !== null && Number.isFinite(Number(obsW.minimapDiff));
        const hasFlowW = obsW.flowMagMean !== undefined && obsW.flowMagMean !== null && Number.isFinite(Number(obsW.flowMagMean));
        const canopyTopDownPostPeakW = Boolean(
          (lockpickConfirmedPeak || priorHotwired) &&
          isTopDownCameraSteal(obsW) &&
          obsW.s1 === "on_foot" &&
          obsW.protagonistStandingVisible !== true
        );
        if (canopyTopDownPostPeakW) {
          sawTopDownDuringWaitSeated = true;
        }
        if (canopyTopDownPostPeakW && (waitSec + 1e-6) >= 1.0) {
          break;
        }
        if (hasMmW && hasFlowW && Number(obsW.minimapDiff) < 0.50 && Number(obsW.flowMagMean) < 0.015) {
          deadFlatWaitSec += dt;
          if (deadFlatWaitSec >= 1.5 && checkHasPostBoardCarEvidence(obsW)) {
            break;
          }
        } else {
          deadFlatWaitSec = 0;
        }
        yield { buttons: [], stage: "on_foot", tag: "steal_wait_seated" };
        sampleBoardPalmEvidence(ctx.obs);
        waitSec += dt;
        if (updateSeatedDebounce(ctx.obs, dt)) {
          seated = true;
          break;
        }
      }
      if (!seated) seated = checkSeatedNow(ctx.obs);

      // FSM v233a P1 #3 (#3201 E362 c03 Food Mart Open Olive SUV `steal_wait_seated` Timeout Cure):
      // After `steal_break_window` (`brokeWindow===true`, NOT empty-air, NOT dead-still) when Jason is STILL
      // outside beside a live door prompt (`qteCls === 1`, `egoCarVisible`, `cov >= 0.25`, `vf >= 0.20`, NOT
      // combat/wanted/cargo-pry/commercial/own-red), execute AT MOST ONE bounded micro-square-up toward `pkCx`
      // (`<= 0.30s` if `|pkCx| >= 0.18`) + crisp `0.35s` `triangle` door-board tap (`pos:steal_post_break_board_tri`)
      // + `2.2s` settle (+ `(R)` ignition sweep if seated unignited!), instead of cancelling with `circle` & walking away!
      const pbRetryObs = ctx.obs || {};
      const pbRetryTr = (pbRetryObs.traffic && typeof pbRetryObs.traffic === "object") ? pbRetryObs.traffic : null;
      const pbRetryEv = (pbRetryTr && pbRetryTr.egoVehicle && typeof pbRetryTr.egoVehicle === "object") ? pbRetryTr.egoVehicle : null;
      const pbRetryPk = (pbRetryTr && pbRetryTr.parkedCarTarget && typeof pbRetryTr.parkedCarTarget === "object") ? pbRetryTr.parkedCarTarget : null;
      const pbRetryOwnOrComm = Boolean(
        (pbRetryEv && (pbRetryEv.egoOwnRedSuvRisk === true || (Number(pbRetryEv.egoRedFrac) || 0) >= 0.14 || pbRetryEv.egoYellowHeavy === true)) ||
        (pbRetryPk && (pbRetryPk.isOwnRedSuvRisk === true || pbRetryPk.isOversizedCommercial === true || pbRetryPk.isYellowHeavyEquip === true)) ||
        hasCommercialTruckLiveryOcrSteal(pbRetryObs) ||
        hasCargoPryPromptOcr(pbRetryObs)
      );
      if (
        !seated &&
        !globalShadow &&
        brokeWindow &&
        !emptyAirPostBreak &&
        !deadStillBreakWindow &&
        pbRetryObs.s1 === "on_foot" &&
        Number(pbRetryObs.qteCls || 0) === 1 &&
        pbRetryTr && pbRetryTr.egoCarVisible === true &&
        (Number(pbRetryTr.egoCarCoverage) || 0) >= 0.25 &&
        (Number(pbRetryObs.vehFrac) || 0) >= 0.20 &&
        !isStealCombatNow(pbRetryObs) &&
        !isStealKnockdownNow(pbRetryObs) &&
        !isStealWantedOnFootNow(pbRetryObs) &&
        !pbRetryOwnOrComm
      ) {
        const pkCxPb = (pbRetryPk && pbRetryPk.present === true && Number.isFinite(Number(pbRetryPk.cx)))
          ? Number(pbRetryPk.cx) : 0.0;
        if (Math.abs(pkCxPb) >= 0.18) {
          const C_pbGeo = globalThis.__FSM_DRIVING_CORE__;
          let sqT = 0.0;
          while (sqT < 0.30 && ctx.obs && ctx.obs.s1 === "on_foot" && !checkSeatedNow(ctx.obs) && !isStealCombatNow(ctx.obs) && !isStealWantedOnFootNow(ctx.obs)) {
            const geoPb = (C_pbGeo && typeof C_pbGeo.readMinimapGeoShield === "function") ? C_pbGeo.readMinimapGeoShield(ctx.obs) : null;
            if (geoPb && (geoPb.cliffActive || geoPb.waterAhead >= 0.25)) break;
            const sqLx = Number(Math.max(-0.55, Math.min(0.55, pkCxPb * 1.4)).toFixed(3));
            const sqRx = Number(Math.max(-0.30, Math.min(0.30, pkCxPb * 0.7)).toFixed(3));
            yield withPinnedStealTarget({ lx: sqLx, ly: -0.35, rx: sqRx, ry: 0, r2: 0, l2: 0, buttons: [], stage: "on_foot", tag: "pos:steal_post_break_square_door" });
            const sdtPb = stepDt(ctx.obs);
            sqT += sdtPb;
            if (updateSeatedDebounce(ctx.obs, sdtPb)) { seated = true; break; }
          }
        }
        if (!seated && ctx.obs && ctx.obs.s1 === "on_foot" && !isStealCombatNow(ctx.obs) && !isStealWantedOnFootNow(ctx.obs)) {
          let triPbT = 0.0;
          while (triPbT < 0.35 && ctx.obs && ctx.obs.s1 !== "menu" && ctx.obs.s1 !== "map" && !checkSeatedNow(ctx.obs) && !isStealCombatNow(ctx.obs) && !isStealWantedOnFootNow(ctx.obs)) {
            triAttempted = true;
            yield withPinnedStealTarget({ lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0, buttons: ["triangle"], stage: "door_prompt_triangle", tag: "pos:steal_post_break_board_tri" });
            const tdtPb = stepDt(ctx.obs);
            triPbT += tdtPb;
            if (updateSeatedDebounce(ctx.obs, tdtPb)) { seated = true; break; }
          }
          let setPbT = 0.0;
          while (!seated && setPbT < 2.20 && ctx.obs && ctx.obs.s1 !== "menu" && ctx.obs.s1 !== "map" && !isStealCombatNow(ctx.obs) && !isStealKnockdownNow(ctx.obs) && !isStealWantedOnFootNow(ctx.obs)) {
            if (checkSeatedNow(ctx.obs)) { seated = true; break; }
            yield { buttons: [], stage: "on_foot", tag: "steal_wait_seated" };
            sampleBoardPalmEvidence(ctx.obs);
            const sdtPb2 = stepDt(ctx.obs);
            setPbT += sdtPb2;
            if (updateSeatedDebounce(ctx.obs, sdtPb2)) { seated = true; break; }
          }
          if (seated && ctx.obs && !ctx.obs.engineRunning && toggles.doorLockpickQTE) {
            const dtPbIgn = (ctx.obs.dynamicTruth && typeof ctx.obs.dynamicTruth === "object") ? ctx.obs.dynamicTruth : null;
            if (dtPbIgn === null || dtPbIgn.physEngineActive !== true) {
              const pbIgnRes = yield* ctx.call("qte_lockpick", Object.assign(
                {
                  isIgnitionAttempt: true,
                  exitOnInVehicle: false,
                  allowBlindIgnitionSweep: true,
                  falseRingMotionThresh: 20.0,
                  falseRingAbortSec: 0.25,
                  waitRingTimeoutSec: o.breakWindowIgnitionRingSec,
                  timeoutSec: o.breakWindowIgnitionTimeoutSec,
                },
                o.lockpick || {}
              ));
              if (pbIgnRes && pbIgnRes.ok) {
                breakWindowIgnitionRes = pbIgnRes;
                breakWindowIgnitionSeatedProof = true;
              }
            }
          }
        }
      }

      // Phase 4b (Pit Stop 140 #1037 v124-pit140): Overhead-Camera Seated-Car Forward Probe!
      if (
        !seated &&
        !globalShadow &&
        ctx.obs &&
        ctx.obs.s1 !== "menu" &&
        ctx.obs.s1 !== "map" &&
        ctx.obs.s1 !== "in_combat" &&
        ctx.obs.s1 !== "in_water" &&
        checkHasPostBoardCarEvidence(ctx.obs)
      ) {
        // 1) Crisp 0.22s K6-clean camera level-up nudge (`stage: "qte_lockpick"` allows `rx`/`ry` with 0 K6 masks!)
        let rlP = 0;
        while (rlP < 0.22 && ctx.obs && ctx.obs.s1 !== "menu" && ctx.obs.s1 !== "map" && ctx.obs.s1 !== "in_combat" && ctx.obs.s1 !== "in_water") {
          if (checkSeatedNow(ctx.obs)) {
            seated = true;
            break;
          }
          yield { lx: 0, ly: 0, rx: 0, ry: -0.35, r2: 0, l2: 0, buttons: [], stage: "qte_lockpick", tag: "pos:lockpick_relevel_horizon" };
          const rdt = stepDt(ctx.obs);
          rlP += rdt;
          if (updateSeatedDebounce(ctx.obs, rdt)) {
            seated = true;
            break;
          }
        }

        // 2) Crisp 1.5s K6-clean forward throttle probe (`r2: 0.55`, `stage: "driving"`, 0 K6 masks, 0% simultaneous r2+l2)
        // v158-pit185 (#1266 E185 c01 tree-canopy `貝飛特 XLS` cure):
        // Chiaki streams video at ~15-20 Hz while FSM ticks at 40 Hz, so `rawFrameDiff` alternates between fresh
        // bursts (`3.1..15.9`) and duplicate frames (`0.00..0.42`). Latch `hasCarBeforeProbe` before probing,
        // NEVER hard-zero `probeMoveSec`/`revMoveSec` on single duplicate frames, and count >= 2 distinct burst
        // frames (`rfd >= 1.5 && mot >= 2.5 && mm >= 1.5`) so dark canopy low-flow reversals confirm seated immediately!
        const preProbeObs = ctx.obs || {};
        const preProbeR9 = Array.isArray(preProbeObs.corridorRoad9) && preProbeObs.corridorRoad9.length >= 9 ? preProbeObs.corridorRoad9 : null;
        let preProbeMaxR9 = -1.0;
        if (preProbeR9) {
          preProbeMaxR9 = 0.0;
          for (let pri = 0; pri < 9; pri++) {
            const prv = Number(preProbeR9[pri]) || 0;
            if (prv > preProbeMaxR9) preProbeMaxR9 = prv;
          }
        }
        const preProbeEgoVis = Boolean(preProbeObs.traffic && preProbeObs.traffic.egoCarVisible === true);
        const preProbeVf = Number(preProbeObs.vehFrac) || 0;
        const preProbeRoute = Boolean(
          preProbeObs.route && typeof preProbeObs.route === "object" &&
          preProbeObs.route.active === true && Number(preProbeObs.minimapGpsConf || 0) >= 0.25
        );
        const preProbeIndoorZeroCar = Boolean(
          preProbeMaxR9 >= 0 && preProbeMaxR9 < 0.10 && !preProbeEgoVis && preProbeVf < 0.12 && !preProbeRoute
        );
        const hasCarBeforeProbe = Boolean(
          !preProbeIndoorZeroCar && (preProbeEgoVis || preProbeVf >= 0.10 || preProbeMaxR9 >= 0.25 || preProbeRoute)
        );
        // FSM v232k (#2990 E341 P0 #2 — Post-(R) lockpick_hold_peak Canopy/Top-Down `r2`/`l2` Vehicle Probe):
        // Under tree canopies (`topDownActive === true && s1 === "on_foot"` after confirmed `(R)` lockpick peak,
        // without `protagonistStandingVisible`), NEVER let `preProbeNadirNoCar` or low `vehFrac < 0.18` skip
        // `pos:seated_vehicle_probe_fwd` (`r2=0.55`, 1.4s) -> `pos:seated_vehicle_probe_rev` (`l2=0.85`, 1.2s)!
        const canopyTopDownPostPeakProbe = Boolean(
          (lockpickConfirmedPeak || priorHotwired) &&
          (isTopDownCameraSteal(preProbeObs) || sawTopDownDuringWaitSeated) &&
          preProbeObs.s1 === "on_foot" &&
          preProbeObs.protagonistStandingVisible !== true
        );
        // FSM v224 (#2169 E286 c08): Never run `seated_vehicle_probe_fwd` when clearly on foot with camera slammed
        // to floor nadir (`pitchDeg < -35°`) and zero visible car (`!preProbeEgoVis && cov < 0.20`)!
        const preProbeBev = (preProbeObs.bev && typeof preProbeObs.bev === "object")
          ? preProbeObs.bev
          : ((preProbeObs.bev25cm && typeof preProbeObs.bev25cm === "object") ? preProbeObs.bev25cm : null);
        const preProbeCov = (preProbeObs.traffic && Number.isFinite(Number(preProbeObs.traffic.egoCarCoverage)))
          ? Number(preProbeObs.traffic.egoCarCoverage) : 0;
        const preProbeNadirNoCar = Boolean(
          !canopyTopDownPostPeakProbe &&
          preProbeObs.s1 === "on_foot" &&
          preProbeBev && Number.isFinite(Number(preProbeBev.pitchDeg)) && Number(preProbeBev.pitchDeg) < -35.0 &&
          !preProbeEgoVis && preProbeCov < 0.20
        );
        const C_spPre = globalThis.__FSM_DRIVING_CORE__;
        const doorPromptBeforeFwd = Boolean(C_spPre && typeof C_spPre.isOnFootDoorPromptVisible === "function" && C_spPre.isOnFootDoorPromptVisible(ctx.obs));
        if (!seated && !preProbeNadirNoCar && !doorPromptBeforeFwd && ctx.obs && ctx.obs.s1 !== "menu" && ctx.obs.s1 !== "map" && ctx.obs.s1 !== "in_combat" && ctx.obs.s1 !== "in_water" && ctx.obs.protagonistStandingVisible !== true) {
          let probeT = 0;
          let probeMoveSec = 0;
          let probeBurstCount = 0;
          let probePrevWasBurst = false;
          const probeCbfState = {};
          const fwdProbeCapSec = canopyTopDownPostPeakProbe ? 1.4 : 1.5;
          while (
            probeT < fwdProbeCapSec &&
            ctx.obs &&
            ctx.obs.s1 !== "menu" &&
            ctx.obs.s1 !== "map" &&
            ctx.obs.s1 !== "in_combat" &&
            ctx.obs.s1 !== "in_water" &&
            ctx.obs.protagonistStandingVisible !== true &&
            !(C_spPre && typeof C_spPre.isOnFootDoorPromptVisible === "function" && C_spPre.isOnFootDoorPromptVisible(ctx.obs))
          ) {
            const pObs = ctx.obs || {};
            const pHood = Array.isArray(pObs.upperHoodLCR) && pObs.upperHoodLCR.length >= 3
              ? pObs.upperHoodLCR
              : [0.85, 0.85, 0.85];
            const pLx = Number(pHood[1]) < 0.35 ? (Number(pHood[2]) >= Number(pHood[0]) ? 0.35 : -0.35) : 0;
            // FSM v224 (#2169 E286 c01): Route `pos:seated_vehicle_probe_fwd` through unified `__FSM_OPT_A_HELPERS__.computeFinalBevSafetyCBF`
            // so blocked BEV walls (`cC < 5.5m` / `< 2.25m`) NEVER receive un-gated `r2 = 0.55`!
            let pOutLx = pLx;
            let pOutR2 = 0.55;
            let pOutL2 = 0;
            let pOutTag = "pos:seated_vehicle_probe_fwd";
            const optHelpersPr = globalThis.__FSM_BEV_CBF__ || globalThis.__FSM_OPT_A_HELPERS__;
            const bevPr = (pObs.bev && typeof pObs.bev === "object")
              ? pObs.bev
              : ((pObs.bev25cm && typeof pObs.bev25cm === "object") ? pObs.bev25cm : null);
            if (bevPr && optHelpersPr && typeof optHelpersPr.computeFinalBevSafetyCBF === "function") {
              const pDtPre = Math.min(Math.max(stepDt(pObs), 0.005), 0.10);
              const pHasEgo = pObs.egoSpeed !== undefined && pObs.egoSpeed !== null && Number.isFinite(Number(pObs.egoSpeed));
              const pEgoSpd = pHasEgo ? Math.max(0.0, Number(pObs.egoSpeed)) : 0.0;
              const cbfPr = optHelpersPr.computeFinalBevSafetyCBF({
                bev: bevPr,
                state: probeCbfState,
                dt: pDtPre,
                hasEgoField: pHasEgo,
                egoSpeed: pEgoSpd,
                actLx: pOutLx,
                actR2: pOutR2,
                actL2: 0.0,
                canBrakeFwd: false,
                fwdBrakeCooldownSec: 0.0,
                isExempt: false,
              });
              if (cbfPr && cbfPr.applied) {
                pOutLx = cbfPr.lx;
                pOutR2 = cbfPr.r2;
                pOutL2 = cbfPr.l2;
                if (cbfPr.tag) pOutTag = cbfPr.tag;
              }
            }
            yield {
              lx: pOutLx,
              ly: 0,
              rx: 0,
              ry: 0,
              r2: pOutR2,
              l2: pOutL2,
              buttons: [],
              stage: "driving",
              tag: pOutTag,
            };
            const pdt = stepDt(ctx.obs);
            probeT += pdt;
            if (updateSeatedDebounce(ctx.obs, pdt) || checkSeatedNow(ctx.obs)) {
              seated = true;
              seatedByDriveProbe = true;
              break;
            }
            const curObs = ctx.obs || {};
            const C_sp = globalThis.__FSM_DRIVING_CORE__;
            if (C_sp && typeof C_sp.isOnFootDoorPromptVisible === "function" && C_sp.isOnFootDoorPromptVisible(curObs)) {
              break;
            }
            const hasMmP = curObs.minimapDiff !== undefined && curObs.minimapDiff !== null && Number.isFinite(Number(curObs.minimapDiff));
            const hasFlowP = curObs.flowMagMean !== undefined && curObs.flowMagMean !== null && Number.isFinite(Number(curObs.flowMagMean));
            const hasRfdP = curObs.rawFrameDiff !== undefined && curObs.rawFrameDiff !== null && Number.isFinite(Number(curObs.rawFrameDiff));
            const mmP = hasMmP ? Number(curObs.minimapDiff) : null;
            const flowP = hasFlowP ? Number(curObs.flowMagMean) : null;
            const rfdP = hasRfdP ? Number(curObs.rawFrameDiff) : null;
            const motP = Number(curObs.motionEma !== undefined && curObs.motionEma !== null ? curObs.motionEma : curObs.motion) || 0;
            const dtCurP = (curObs.dynamicTruth && typeof curObs.dynamicTruth === "object") ? curObs.dynamicTruth : null;
            if (
              canopyTopDownPostPeakProbe && (
                curObs.s1 === "in_vehicle" ||
                (dtCurP && dtCurP.physMoving === true) ||
                (!preProbeEgoVis && curObs.traffic && curObs.traffic.egoCarVisible === true) ||
                (mmP !== null && mmP >= 0.8)
              )
            ) {
              seated = true;
              seatedByDriveProbe = true;
              break;
            }
            const dupFrameP = Boolean(hasRfdP && rfdP < 0.50);
            const burstFwdNow = Boolean(hasCarBeforeProbe && hasRfdP && rfdP >= 1.8 && motP >= 2.5 && (!hasMmP || mmP >= 2.0));
            if (burstFwdNow && !probePrevWasBurst) {
              probeBurstCount++;
            }
            probePrevWasBurst = burstFwdNow;
            const rolledNow = (hasMmP || hasFlowP)
              ? Boolean((hasMmP && mmP >= 2.0 && (!hasFlowP || flowP >= 0.018)) || (hasFlowP && flowP >= 0.025) || burstFwdNow)
              : Boolean(motP >= 0.85);
            if (rolledNow) {
              probeMoveSec += pdt;
              if (probeMoveSec >= 0.25 || probeBurstCount >= 2) {
                seated = true;
                seatedByDriveProbe = true;
                break;
              }
            } else if (!dupFrameP) {
              probeMoveSec = Math.max(0, probeMoveSec - 0.5 * pdt);
            }
          }

          // 3) Nose-in fallback (Pit Stop 140 + v143-pit168 #1160/#1162 E168 c01 + v158-pit185 #1266 E185 c01!):
          //    If forward R2 probe yielded zero displacement while seated evidence is present (`hasRouteRev`,
          //    `egoCarVisible && egoCarCoverage >= 0.20`, `vehFrac >= 0.18`, OR nose-against-obstacle `uC < 0.32`),
          //    emit a crisp 1.15s K6-clean reverse probe (`l2: 0.85`, `r2: 0`, `stage: "driving"`, 0% r2+l2)
          //    to back cleanly off the sidewalk tree/curb before giving up!
          const curHoodRev = Array.isArray(ctx.obs && ctx.obs.upperHoodLCR) && ctx.obs.upperHoodLCR.length >= 3
            ? ctx.obs.upperHoodLCR
            : [0.85, 0.85, 0.85];
          const hasRouteRev = Boolean(
            ctx.obs && ctx.obs.route && typeof ctx.obs.route === "object" &&
            ctx.obs.route.active === true && Number(ctx.obs.minimapGpsConf || 0) >= 0.25
          );
          const hasSeatedEvidenceRev = Boolean(
            canopyTopDownPostPeakProbe ||
            hasRouteRev ||
            (ctx.obs && ctx.obs.traffic && ctx.obs.traffic.egoCarVisible === true && Number(ctx.obs.traffic.egoCarCoverage || 0) >= 0.20) ||
            (Number(ctx.obs && ctx.obs.vehFrac) || 0) >= 0.18
          );
          const C_spr = globalThis.__FSM_DRIVING_CORE__;
          const doorPromptBeforeRev = Boolean(C_spr && typeof C_spr.isOnFootDoorPromptVisible === "function" && C_spr.isOnFootDoorPromptVisible(ctx.obs));
          if (!seated && !doorPromptBeforeRev && (hasSeatedEvidenceRev || Number(curHoodRev[1]) < 0.32) && ctx.obs && ctx.obs.s1 !== "menu" && ctx.obs.s1 !== "map" && ctx.obs.s1 !== "in_combat" && ctx.obs.s1 !== "in_water" && ctx.obs.protagonistStandingVisible !== true) {
            let revT = 0;
            let revMoveSec = 0;
            let revBurstCount = 0;
            let revPrevWasBurst = false;
            const revLx = Number(curHoodRev[2]) >= Number(curHoodRev[0]) ? -0.55 : 0.55;
            const revProbeCapSec = canopyTopDownPostPeakProbe ? 1.2 : 1.15;
            while (revT < revProbeCapSec && ctx.obs && ctx.obs.s1 !== "menu" && ctx.obs.s1 !== "map" && ctx.obs.s1 !== "in_combat" && ctx.obs.s1 !== "in_water" && ctx.obs.protagonistStandingVisible !== true) {
              if (C_spr && typeof C_spr.isOnFootDoorPromptVisible === "function" && C_spr.isOnFootDoorPromptVisible(ctx.obs)) {
                break;
              }
              yield {
                lx: revLx,
                ly: 0,
                rx: 0,
                ry: 0,
                r2: 0,
                l2: 0.85,
                buttons: [],
                stage: "driving",
                tag: "pos:seated_vehicle_probe_rev",
              };
              const rdt = stepDt(ctx.obs);
              revT += rdt;
              if (C_spr && typeof C_spr.isOnFootDoorPromptVisible === "function" && C_spr.isOnFootDoorPromptVisible(ctx.obs)) {
                break;
              }
              if (updateSeatedDebounce(ctx.obs, rdt) || checkSeatedNow(ctx.obs)) {
                seated = true;
                seatedByDriveProbe = true;
                break;
              }
              const rObs = ctx.obs || {};
              const hasMmR = rObs.minimapDiff !== undefined && rObs.minimapDiff !== null && Number.isFinite(Number(rObs.minimapDiff));
              const hasFlowR = rObs.flowMagMean !== undefined && rObs.flowMagMean !== null && Number.isFinite(Number(rObs.flowMagMean));
              const hasRfdR = rObs.rawFrameDiff !== undefined && rObs.rawFrameDiff !== null && Number.isFinite(Number(rObs.rawFrameDiff));
              const mmR = hasMmR ? Number(rObs.minimapDiff) : null;
              const flowR = hasFlowR ? Number(rObs.flowMagMean) : null;
              const rfdR = hasRfdR ? Number(rObs.rawFrameDiff) : null;
              const motR = Number(rObs.motionEma !== undefined && rObs.motionEma !== null ? rObs.motionEma : rObs.motion) || 0;
              const dtCurR = (rObs.dynamicTruth && typeof rObs.dynamicTruth === "object") ? rObs.dynamicTruth : null;
              if (
                canopyTopDownPostPeakProbe && (
                  rObs.s1 === "in_vehicle" ||
                  (dtCurR && dtCurR.physMoving === true) ||
                  (!preProbeEgoVis && rObs.traffic && rObs.traffic.egoCarVisible === true) ||
                  (mmR !== null && mmR >= 0.8)
                )
              ) {
                seated = true;
                seatedByDriveProbe = true;
                break;
              }
              const dupFrameR = Boolean(hasRfdR && rfdR < 0.50);
              const burstRevNow = Boolean(
                (hasCarBeforeProbe || hasSeatedEvidenceRev) &&
                hasRfdR && rfdR >= 1.5 && motR >= 2.5 && (!hasMmR || mmR >= 1.5)
              );
              if (burstRevNow && !revPrevWasBurst) {
                revBurstCount++;
              }
              revPrevWasBurst = burstRevNow;
              const revMovedNow = (hasMmR || hasFlowR)
                ? Boolean(
                    (hasMmR && mmR >= 2.0 && (!hasFlowR || flowR >= 0.018)) ||
                    (hasFlowR && flowR >= 0.025) ||
                    (hasRfdR && rfdR >= 1.5 && motR >= 1.8 && (!hasMmR || mmR >= 1.5))
                  )
                : Boolean(motR >= 0.65);
              if (revMovedNow) {
                revMoveSec += rdt;
                if (revMoveSec >= 0.16 || revBurstCount >= 2) {
                  seated = true;
                  seatedByDriveProbe = true;
                  break;
                }
              } else if (dupFrameR) {
                // Chiaki 15-20Hz duplicate frame inside 40Hz tick loop: gentle decay only (NEVER wipe revMoveSec=0!)
                revMoveSec = Math.max(0, revMoveSec - 0.15 * rdt);
              } else {
                revMoveSec = Math.max(0, revMoveSec - 0.50 * rdt);
              }
            }
          }
        }
      }
    }

    if (!seated) {
      // FSM v233g (E370 c06 -> c07): Arm <=12.0s fresh-boarding palm-occlusion latch when real car boarding
      // animation occurred (`ego >= 0.45` + camera pullback `mm >= 4.0 && mot >= 6.0`, or palm occlusion drop
      // during `lockpick_wait_ring`) without ignition & without standing protagonist/door prompt!
      const palmDropFromLp = Boolean(lockpickRes && lockpickRes.sawPalmOcclusionDropInWait === true);
      const strongBoardFromLp = Boolean(lockpickRes && lockpickRes.sawStrongEgoCarInWait === true);
      const realBoardAnimOccurred = Boolean(
        !globalShadow &&
        (triAttempted || brokeWindow) &&
        (palmDropFromLp || ((sawStrongCarDuringBoard || strongBoardFromLp) && maxBoardMm >= 4.0 && maxBoardMot >= 6.0)) &&
        ctx.obs &&
        ctx.obs.s1 === "on_foot" &&
        ctx.obs.protagonistStandingVisible !== true &&
        !hasDoorExteriorPromptStealGuard(ctx.obs) &&
        !isStealCombatNow(ctx.obs) &&
        !isStealWantedOnFootNow(ctx.obs)
      );
      if (!globalShadow && (triAttempted || brokeWindow) && ctx.obs && ctx.obs.protagonistStandingVisible !== true && !isStealCombatNow(ctx.obs) && !isStealWantedOnFootNow(ctx.obs)) {
        globalThis.__FSM_RECENT_STEAL_ATTEMPT_SEC__ = 120.0;
      }
      if (realBoardAnimOccurred) {
        globalThis.__FSM_RECENT_BOARDING_NO_EXIT_SEC__ = 12.0;
        if (!(Number(globalThis.__FSM_PALM_SEATED_IGN_COOLDOWN_SEC__) > 0.0)) {
          globalThis.__FSM_PALM_SEATED_IGN_PROBES_USED__ = 0;
        }
        const hasMmEnd = ctx.obs.minimapDiff !== undefined && ctx.obs.minimapDiff !== null && Number.isFinite(Number(ctx.obs.minimapDiff));
        const hasFlEnd = ctx.obs.flowMagMean !== undefined && ctx.obs.flowMagMean !== null && Number.isFinite(Number(ctx.obs.flowMagMean));
        const dtEndPalm = (ctx.obs.dynamicTruth && typeof ctx.obs.dynamicTruth === "object") ? ctx.obs.dynamicTruth : null;
        if (
          palmDropFromLp &&
          !(Number(globalThis.__FSM_PALM_SEATED_IGN_PROBES_USED__) >= 1) &&
          !(Number(globalThis.__FSM_PALM_SEATED_IGN_COOLDOWN_SEC__) > 0.0) &&
          hasMmEnd && Number(ctx.obs.minimapDiff) < 0.45 &&
          (!hasFlEnd || Number(ctx.obs.flowMagMean) < 0.012) &&
          (dtEndPalm === null || Number(dtEndPalm.physSpeedMps || 0) < 0.30)
        ) {
          const palmEndRes = yield* runPalmOccludedSeatedIgnitionRescueSteal();
          if (palmEndRes && palmEndRes.ok === true) {
            return palmEndRes;
          }
        }
      }
      return {
        ok: false,
        reason: lockpickRes && lockpickRes.bypassed ? "lockpick_shadow_bypass" : "steal_not_seated",
        failedCarTarget: failedCarTargetSnapshot,
        palmOcclusionFreshBoarded: realBoardAnimOccurred,
        lockpick: lockpickRes,
        canceledLockpickUI: canceledLockpickUI,
        brokeWindow: brokeWindow,
        breakWindowBypassed: breakWindowBypassed,
        breakWindowHotwireSkippedEmptyAir: breakWindowHotwireSkippedEmptyAir,
        hotwired: priorHotwired,
        hotwire: priorHotwireRes,
      };
    }

    // Clear on-foot spatial memory & car beacon cleanly upon boarding (`car_stolen`)!
    globalThis.__FSM_BEV_TARGET__ = null;
    globalThis.__FSM_REMEMBERED_CARS__ = [];
    globalThis.__FSM_BLACKLISTED_CARS__ = [];
    const sawTallBoxyBoardOut = Boolean(boardTallHintSec >= 0.60 || (lockpickRes && lockpickRes.sawTallBoxyDuringBoard));
    const dtStealEnd = (ctx.obs && ctx.obs.dynamicTruth && typeof ctx.obs.dynamicTruth === "object")
      ? ctx.obs.dynamicTruth
      : null;
    const ignitionConfirmedOut = Boolean(
      (breakWindowIgnitionRes && breakWindowIgnitionRes.ok) ||
      (breakWindowHotwireRes && breakWindowHotwireRes.hotwired) ||
      (dtStealEnd !== null && dtStealEnd.physEngineActive === true) ||
      (dtStealEnd === null && ctx.obs && ctx.obs.engineRunning === true)
    );
    const unignitedAfterBreakOut = Boolean(
      brokeWindow &&
      dtStealEnd !== null &&
      dtStealEnd.physSeatedInCar === true &&
      dtStealEnd.physEngineActive === false &&
      !(breakWindowIgnitionRes && breakWindowIgnitionRes.ok)
    );
    // Phase 5: steal_k3_hotwire (if ctx.flags.k3NeedsHotwire && toggles.hotwireK3)
    const needsK3 = Boolean((ctx.flags && ctx.flags.k3NeedsHotwire) || o.forceHotwire);
    if (needsK3) {
      const hwRes = yield* ctx.call("k3_hotwire", {
        toggles: toggles,
        hotwireSec: o.hotwireSec,
      });
      if (hwRes && (hwRes.unsellableCommercialVetoed || hwRes.ownRedSuvVetoed)) {
        if (ctx.obs && ctx.obs.s1 === "in_vehicle") {
          let hwBailT = 0;
          while (hwBailT < 0.35 && ctx.obs && ctx.obs.s1 === "in_vehicle") {
            yield { lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0, buttons: ["triangle"], stage: "door_prompt_triangle", tag: "pos:own_car_or_nonsedan_bailout" };
            hwBailT += stepDt(ctx.obs);
          }
        }
        return {
          ok: false,
          reason: hwRes.reason || "unsellable_commercial_hotwire_veto",
          ownRedSuvVetoed: Boolean(hwRes.ownRedSuvVetoed),
          unsellableCommercialVetoed: Boolean(hwRes.unsellableCommercialVetoed),
          hotwired: false,
          canceledLockpickUI: canceledLockpickUI,
          brokeWindow: brokeWindow,
          hotwire: hwRes,
          lockpick: lockpickRes,
        };
      }
      return {
        ok: true,
        reason: hwRes && hwRes.bypassed ? "car_stolen_k3_shadow" : "car_stolen",
        alreadySeatedAtEntry: alreadySeatedAtEntry,
        seatedByDriveProbe: seatedByDriveProbe,
        sawTallBoxyDuringBoard: sawTallBoxyBoardOut,
        ignitionConfirmed: Boolean(ignitionConfirmedOut || (hwRes && hwRes.hotwired)),
        unignitedAfterBreak: Boolean(unignitedAfterBreakOut && !(hwRes && hwRes.hotwired)),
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
      alreadySeatedAtEntry: alreadySeatedAtEntry,
      seatedByDriveProbe: seatedByDriveProbe,
      sawTallBoxyDuringBoard: sawTallBoxyBoardOut,
      ignitionConfirmed: ignitionConfirmedOut,
      unignitedAfterBreak: unignitedAfterBreakOut,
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
  // FSM v235f: Pre-compile steal_car generator bytecode at load time!
  try { steal_car({}, { __warmupOnly: true }).next(); } catch (_) {}
})();
