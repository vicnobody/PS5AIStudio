// steal_and_sell_car.js — Composable 4-stage mission skill:
//   Stage 1: approach_car        (on_foot neural passthrough / gentle walk until near car)
//   Stage 2: steal_car           (ctx.call("steal_car", ...))
//   Stage 3: drive_to_paynspray  (ctx.call("opt_a_toggle_shield", ...) in 20s slices + K3 hotwire check)
//   Stage 4: sell_car_menu       (Pay 'n' Spray menu pulses bounded to 15s, toggleable via sellCarMenu)
// Obeys Slot 1 static_guards.js 30s single-state hard cap across every stage.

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
      sellCarMenu: off ? false : (t.sellCarMenu !== undefined ? Boolean(t.sellCarMenu) : true),
      hotwireK3: off ? false : (t.hotwireK3 !== undefined ? Boolean(t.hotwireK3) : true),
    };
  }

  function makeTag(base, toggles, intervened) {
    if (typeof globalThis.tagWithSampleMode === "function") {
      return globalThis.tagWithSampleMode(base, toggles, intervened);
    }
    return (intervened ? "pos:" : "neg:") + base;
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

  function* sell_car_menu(ctx, cfg) {
    const c = cfg && typeof cfg === "object" ? cfg : {};
    const toggles = getToggles(c);
    const globalShadow =
      typeof globalThis.isGlobalShadowMode === "function"
        ? globalThis.isGlobalShadowMode(c)
        : !!(c.allOff || c.dryRun || c.mode === "shadow" || c.mode === "off");

    // Strictly bounded <= 15s (well under static_guards 30s single-state hard cap)
    const timeoutSec = Math.min(Math.max(Number(c.sellMenuTimeoutSec) || 15.0, 1.0), 25.0);
    const downSteps = c.sellMenuDownSteps !== undefined ? Math.max(0, Number(c.sellMenuDownSteps)) : 1;
    const pulseSec = 0.20;
    const settleSec = 0.65;

    let elapsed = 0;

    if (!toggles.sellCarMenu || globalShadow) {
      const shadowTag = globalShadow ? "neg:neural_passthrough" : makeTag("sell_car_menu", toggles, false);
      while (elapsed < timeoutSec && ctx.obs.s1 === "menu") {
        yield copyMlAct(ctx.obs.mlAct, { tag: shadowTag });
        elapsed += safeDt(ctx.obs);
      }
      return {
        ok: ctx.obs.s1 !== "menu",
        reason: ctx.obs.s1 === "on_foot" ? "car_sold_shadow" : "sell_menu_shadow_bypass",
        sold: ctx.obs.s1 === "on_foot",
        bypassed: true,
        elapsed: elapsed,
      };
    }

    const navTag = makeTag("sell_menu_nav", toggles, true);
    const confirmTag = makeTag("sell_menu_confirm", toggles, true);
    const waitTag = makeTag("sell_menu_wait", toggles, true);

    // Optional dpad_down navigation steps to highlight Sell option
    for (let step = 0; step < downSteps && elapsed < timeoutSec && ctx.obs.s1 === "menu"; step++) {
      let t = 0;
      while (t < pulseSec && elapsed < timeoutSec && ctx.obs.s1 === "menu") {
        yield { buttons: ["dpad_down"], tag: navTag };
        const dt = safeDt(ctx.obs);
        t += dt;
        elapsed += dt;
      }
      t = 0;
      while (t < settleSec && elapsed < timeoutSec && ctx.obs.s1 === "menu") {
        yield { tag: waitTag };
        const dt = safeDt(ctx.obs);
        t += dt;
        elapsed += dt;
      }
    }

    // Pulse cross carefully until vehicle sold (exits menu -> on_foot) or 15s cap
    let confirms = 0;
    while (elapsed < timeoutSec && ctx.obs.s1 === "menu") {
      let t = 0;
      while (t < pulseSec && elapsed < timeoutSec && ctx.obs.s1 === "menu") {
        yield { buttons: ["cross"], tag: confirmTag };
        const dt = safeDt(ctx.obs);
        t += dt;
        elapsed += dt;
      }
      confirms++;
      t = 0;
      while (t < settleSec && elapsed < timeoutSec && ctx.obs.s1 === "menu") {
        yield { tag: waitTag };
        const dt = safeDt(ctx.obs);
        t += dt;
        elapsed += dt;
      }
    }

    const exitedMenu = ctx.obs.s1 !== "menu";
    return {
      ok: exitedMenu,
      reason: ctx.obs.s1 === "on_foot" ? "car_sold" : (exitedMenu ? "menu_exited" : "sell_menu_timeout"),
      sold: ctx.obs.s1 === "on_foot",
      confirms: confirms,
      elapsed: elapsed,
    };
  }

  function* steal_and_sell_car(ctx, cfg) {
    const c = cfg && typeof cfg === "object" ? cfg : {};
    const globalShadow =
      typeof globalThis.isGlobalShadowMode === "function"
        ? globalThis.isGlobalShadowMode(c)
        : !!(c.allOff || c.dryRun || c.mode === "shadow" || c.mode === "off");
    const passToggleCfg = {
      toggles: c.toggles,
      allOff: c.allOff,
      dryRun: c.dryRun,
      mode: c.mode,
    };

    const o = Object.assign({
      assumeAtDoor: false,
      approachSec: 2.0,
      approachMaxSec: 24.0,
      approachWalkFallback: true,
      doorPromptSig: null,
      doorPromptThreshold: 0.70,
      skipWake: false,
      driveSliceSec: 20.0,
      maxDriveSlices: 12,
      sellMenuTimeoutSec: 15.0,
      sellMenuDownSteps: 1,
    }, c);

    const summary = {
      approached: false,
      stolen: false,
      driveSlices: 0,
      hotwireCount: 0,
      sold: false,
    };

    // Stage 1: approach_car (on_foot neural passthrough / gentle walk until near car)
    if (ctx.obs.s1 === "on_foot" || ctx.obs.s1 === "unknown") {
      if (!o.assumeAtDoor) {
        const capSec = Math.min(Math.max(Number(o.approachMaxSec) || 24.0, 0.5), 25.0);
        const targetSec = Math.min(Math.max(Number(o.approachSec) || 0, 0), capSec);
        let elapsed = 0;

        while (elapsed < capSec && ctx.obs.s1 !== "in_vehicle" && ctx.obs.s1 !== "menu") {
          if (o.doorPromptSig && Array.isArray(o.doorPromptSig.roi)) {
            const sc = Number(ctx.cv.match(o.doorPromptSig.roi, o.doorPromptSig)) || 0;
            if (sc >= o.doorPromptThreshold) break;
          } else if (targetSec > 0 && elapsed >= targetSec) {
            break;
          }

          const act = copyMlAct(ctx.obs.mlAct, {
            tag: globalShadow ? "neg:neural_passthrough" : "mission_approach_car",
          });
          if (!globalShadow && o.approachWalkFallback && Math.abs(act.lx) < 0.1 && Math.abs(act.ly) < 0.1) {
            act.ly = 0.65;
          }
          yield act;
          elapsed += safeDt(ctx.obs);
        }
        summary.approached = true;
      }

      // Stage 2: steal_car
      if (ctx.obs.s1 !== "in_vehicle" && ctx.obs.s1 !== "menu") {
        const stealRes = yield* ctx.call(
          "steal_car",
          Object.assign({}, passToggleCfg, c.steal || {}, { skipWake: o.skipWake })
        );
        summary.steal = stealRes;
        if (stealRes && stealRes.hotwired) summary.hotwireCount++;
        if (!stealRes || (!stealRes.ok && ctx.obs.s1 !== "in_vehicle")) {
          return {
            ok: false,
            stage: "steal_car",
            reason: (stealRes && stealRes.reason) || "steal_failed",
            summary: summary,
          };
        }
        summary.stolen = true;
      }
    }

    // Stage 3: drive_to_paynspray (clean 20s slices via opt_a_toggle_shield + K3 checks between slices)
    const sliceSec = Math.min(Math.max(Number(o.driveSliceSec) || 20.0, 1.0), 25.0);
    for (let slice = 1; slice <= o.maxDriveSlices && ctx.obs.s1 === "in_vehicle"; slice++) {
      if (ctx.flags && ctx.flags.k3NeedsHotwire) {
        const hwPre = yield* ctx.call("k3_hotwire", Object.assign({}, passToggleCfg, c.hotwire || {}));
        if (hwPre && hwPre.hotwired) summary.hotwireCount++;
      }

      const driveRes = yield* ctx.call(
        "opt_a_toggle_shield",
        Object.assign({}, passToggleCfg, c.drive || {}, {
          durationSec: sliceSec,
          exitOnStateChange: true,
          exitOnK3: true,
        })
      );
      summary.driveSlices++;
      summary.lastDrive = driveRes;

      if (ctx.obs.s1 === "menu") break;

      const needsK3 = Boolean((ctx.flags && ctx.flags.k3NeedsHotwire) || (driveRes && driveRes.needsHotwire));
      if (needsK3 && ctx.obs.s1 === "in_vehicle") {
        const hwPost = yield* ctx.call("k3_hotwire", Object.assign({}, passToggleCfg, c.hotwire || {}));
        if (hwPost && hwPost.hotwired) summary.hotwireCount++;
      }
    }

    // Stage 4: sell_car_menu (Pay 'n' Spray menu bounded to 15s)
    if (ctx.obs.s1 === "menu") {
      const sellRes = yield* ctx.call(
        "sell_car_menu",
        Object.assign({}, passToggleCfg, {
          sellMenuTimeoutSec: o.sellMenuTimeoutSec,
          sellMenuDownSteps: o.sellMenuDownSteps,
        })
      );
      summary.sell = sellRes;
      summary.sold = Boolean(sellRes && sellRes.sold);
      return {
        ok: Boolean(sellRes && sellRes.ok),
        stage: "sell_car_menu",
        reason: (sellRes && sellRes.reason) || "sell_menu_finished",
        summary: summary,
      };
    }

    return {
      ok: ctx.obs.s1 === "in_vehicle" || summary.stolen,
      stage: "drive_to_paynspray",
      reason: ctx.obs.s1 === "in_vehicle" ? "drive_slices_completed" : "exited_vehicle_before_menu",
      summary: summary,
    };
  }

  if (typeof registerSkill === "function") {
    registerSkill("sell_car_menu", sell_car_menu);
    registerSkill("steal_and_sell_car", steal_and_sell_car);
  }
})();
