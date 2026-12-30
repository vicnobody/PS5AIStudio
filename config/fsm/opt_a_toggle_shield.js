// opt_a_toggle_shield.js — FSM v230 Strangler-Fig Driving Router (Skill ID: "opt_a_toggle_shield")
// Routes 100% of live BEV V3.6/V3.7/V3.8a driving cleanly through `v230_driving_supervisor.js`
// (`bev_topo_planner.js` -> `unified_lattice_mpc.js` -> `bev_safety_cbf.js` -> K6 `driving` lock),
// while preserving zero-regression compatibility for pre-BEV / BEV V3.5 / toggle-ablation unit tests
// via frozen `opt_a_legacy_fallback.js`.
(function () {
  function getLegacy() {
    return globalThis.__FSM_OPT_A_LEGACY__ || null;
  }

  function getSupervisor() {
    return globalThis.__FSM_V230_DRIVING_SUPERVISOR__ || null;
  }

  function getCbf() {
    return globalThis.__FSM_BEV_CBF__ || null;
  }

  // Re-export legacy helper contract backed by single-source-of-truth `bev_safety_cbf.js`
  const leg = getLegacy();
  const cbf = getCbf();
  if (leg && leg.PHONE_BACK_CIRCLE_SIG) {
    globalThis.PHONE_BACK_CIRCLE_SIG = leg.PHONE_BACK_CIRCLE_SIG;
  }
  if (leg && typeof leg.matchPhoneBackCircle === "function") {
    globalThis.matchPhoneBackCircle = leg.matchPhoneBackCircle;
  }
  const mergedHelpers = Object.assign({}, (leg && leg.helpers) ? leg.helpers : {});
  if (cbf && typeof cbf.computeFinalBevSafetyCBF === "function") {
    mergedHelpers.computeFinalBevSafetyCBF = cbf.computeFinalBevSafetyCBF;
  }
  if (cbf && typeof cbf.clampRelayForwardActionByBev === "function") {
    mergedHelpers.clampRelayForwardActionByBev = cbf.clampRelayForwardActionByBev;
  }
  globalThis.__FSM_OPT_A_HELPERS__ = mergedHelpers;

  function* opt_a_toggle_shield(ctx, cfg) {
    const c = cfg && typeof cfg === "object" ? cfg : {};
    // FSM v230p (#2648 #2 + #2658 Red-Team P1 #2): Clear any stale on-foot `"car"` beacon immediately
    // upon entering driving AND arm pending explicit `bevTarget: null` emission for V3MinimalFSMHost 0ms TTL clear!
    if (globalThis.__FSM_BEV_TARGET__ && globalThis.__FSM_BEV_TARGET__.kind === "car") {
      globalThis.__FSM_BEV_TARGET__ = null;
      globalThis.__FSM_CLEAR_CAR_TARGET_PENDING__ = true;
    }
    const sup = getSupervisor();
    const obs0 = (ctx && ctx.obs && typeof ctx.obs === "object") ? ctx.obs : {};
    const legacyForced = Boolean(sup && typeof sup.isLegacyExplicitlyForced === "function" && sup.isLegacyExplicitlyForced(c));
    const useV230Now = Boolean(
      sup &&
      !legacyForced &&
      typeof sup.isLiveBevV230 === "function" &&
      typeof sup.runV230DrivingSupervisor === "function" &&
      (sup.isLiveBevV230(obs0, c) || globalThis.__FSM_SEEN_LIVE_BEV_V230__ === true)
    );
    if (useV230Now) {
      return yield* sup.runV230DrivingSupervisor(ctx, c);
    }
    const legNow = getLegacy();
    if (legNow && typeof legNow.opt_a_toggle_shield === "function") {
      // Strangler-Fig mid-slice Tick-0 `map`/`menu`/`loading` (`bev: null`) promotion guard:
      // If Tick 0 starts on a null-BEV transition screen before `__FSM_SEEN_LIVE_BEV_V230__` is latched,
      // step legacy until the first live BEV V3.6+ frame arrives, then promote seamlessly into `v230_driving_supervisor.js`!
      const s10 = String(obs0.s1 || obs0.s1State || "");
      const canPromoteFromModalTick0 = Boolean(
        sup &&
        !legacyForced &&
        typeof sup.isLiveBevV230 === "function" &&
        typeof sup.runV230DrivingSupervisor === "function" &&
        !(obs0.bev || obs0.bev25cm) &&
        (s10 === "map" || s10 === "menu" || s10 === "loading" || s10 === "cutscene" || s10 === "")
      );
      if (!canPromoteFromModalTick0) {
        return yield* legNow.opt_a_toggle_shield(ctx, c);
      }
      const legGen = legNow.opt_a_toggle_shield(ctx, c);
      const totalDur = (c.durationSec !== undefined && Number.isFinite(Number(c.durationSec))) ? Number(c.durationSec) : 12.0;
      let legElapsed = 0.0;
      while (true) {
        const curObs = (ctx && ctx.obs && typeof ctx.obs === "object") ? ctx.obs : {};
        if (sup.isLiveBevV230(curObs, c)) {
          const remDur = Math.max(0.5, totalDur - legElapsed);
          const promCfg = Object.assign({}, c, {
            durationSec: remDur,
            postMapCloseDriveawaySec: Math.max(Number(c.postMapCloseDriveawaySec) || 0.0, (s10 === "map" || s10 === "menu") ? 4.0 : 0.0),
          });
          return yield* sup.runV230DrivingSupervisor(ctx, promCfg);
        }
        const st = legGen.next();
        if (st.done) return st.value;
        const dtTick = (curObs.dt !== undefined && Number.isFinite(Number(curObs.dt))) ? Math.min(0.25, Math.max(0.005, Number(curObs.dt))) : 0.05;
        legElapsed += dtTick;
        yield st.value;
      }
    }
    if (sup && typeof sup.runV230DrivingSupervisor === "function") {
      return yield* sup.runV230DrivingSupervisor(ctx, c);
    }
    return { ok: false, reason: "missing_driving_supervisor", elapsed: 0 };
  }

  if (typeof registerSkill === "function") {
    registerSkill("opt_a_toggle_shield", opt_a_toggle_shield);
  }
})();
