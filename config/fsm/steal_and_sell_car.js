// steal_and_sell_car.js — Composable 4-stage mission skill:
//   Stage 1a: scan_for_car       (pan camera rx=0.38 while on_foot until car spotted via vehFrac/detections/doorPrompt/hoodDrop)
//   Stage 1b: move_to_car        (visual servo lx toward vehicle cx or mlAct + ly=-0.65 until close-to-door)
//   Stage 2:  steal_car          (ctx.call("steal_car", ...); on miss while on_foot, retries Stage 1a->1b->2 up to maxSearchAttempts)
//   Stage 3:  drive_to_paynspray (ctx.call("opt_a_toggle_shield", ...) in 20s slices + K3 hotwire check)
//   Stage 4:  sell_car_menu      (Pay 'n' Spray menu pulses bounded to 15s, toggleable via sellCarMenu)
// Obeys Slot 1 static_guards.js 30s single-state hard cap across every stage.

(function () {
  function getLiveMissionParams() {
    const ovRoot = globalThis.__FSM_OVERRIDES__;
    if (ovRoot && typeof ovRoot === "object" && ovRoot.nodeParams && typeof ovRoot.nodeParams === "object") {
      const p = ovRoot.nodeParams.steal_and_sell_car;
      if (p && typeof p === "object") return p;
    }
    return null;
  }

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
        yield copyMlAct(ctx.obs.mlAct, { tag: shadowTag, allowUnmaskedNegSample: true });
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
        yield { buttons: ["dpad_down"], stage: "sell_car_menu", tag: navTag };
        const dt = safeDt(ctx.obs);
        t += dt;
        elapsed += dt;
      }
      t = 0;
      while (t < settleSec && elapsed < timeoutSec && ctx.obs.s1 === "menu") {
        yield { buttons: [], stage: "sell_car_menu", tag: waitTag };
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
        yield { buttons: ["cross"], stage: "sell_car_menu", tag: confirmTag };
        const dt = safeDt(ctx.obs);
        t += dt;
        elapsed += dt;
      }
      confirms++;
      t = 0;
      while (t < settleSec && elapsed < timeoutSec && ctx.obs.s1 === "menu") {
        yield { buttons: [], stage: "sell_car_menu", tag: waitTag };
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

  /**
   * Deterministic zero-VLM GPS waypoint skill for the nearest `給點顏色噴漆店` (Pay 'n' Spray, sorted nearest-first):
   *   options -> cross (地圖, settle 2.00s past black fade) -> dpad_down×4 (default 🗺 -> 💰 -> 🏋 -> 🔍 -> 🚗 載具)
   *   -> dpad_right -> dpad_down (給點顏色噴漆店, 2/12) -> dpad_right (#1 nearest) -> cross (設定目的地) -> options (exit map).
   */
  function* set_paynspray_waypoint(ctx, cfg) {
    const c = cfg && typeof cfg === "object" ? cfg : {};
    const globalShadow =
      typeof globalThis.isGlobalShadowMode === "function"
        ? globalThis.isGlobalShadowMode(c)
        : !!(c.allOff || c.dryRun || c.mode === "shadow" || c.mode === "off");
    if (globalShadow) {
      return { ok: false, reason: "waypoint_shadow_bypass", bypassed: true };
    }

    const seq = [
      { buttons: ["options"], sec: 0.22 },
      { buttons: [], sec: 1.10 },
      { buttons: ["cross"], sec: 0.20 },
      { buttons: [], sec: 2.00 }, // Wait past GTA VI map fade-in (visually verified in map_09_car_list.jpg + Trial #12)
      { buttons: ["dpad_down"], sec: 0.16 }, // -> 💰
      { buttons: [], sec: 0.22 },
      { buttons: ["dpad_down"], sec: 0.16 }, // -> 🏋
      { buttons: [], sec: 0.22 },
      { buttons: ["dpad_down"], sec: 0.16 }, // -> 🔍 探索
      { buttons: [], sec: 0.22 },
      { buttons: ["dpad_down"], sec: 0.16 }, // -> 🚗 載具 (4× down from default 🗺!)
      { buttons: [], sec: 0.22 },
      { buttons: ["dpad_right"], sec: 0.18 },
      { buttons: [], sec: 0.30 },
      { buttons: ["dpad_down"], sec: 0.18 }, // -> 給點顏色噴漆店 (2/12)
      { buttons: [], sec: 0.30 },
      { buttons: ["dpad_right"], sec: 0.18 }, // -> #1 nearest shop
      { buttons: [], sec: 0.35 },
      { buttons: ["cross"], sec: 0.22 },     // -> 設定目的地
      { buttons: [], sec: 0.50 },
      { buttons: ["options"], sec: 0.22 },
    ];

    let elapsed = 0;
    for (let i = 0; i < seq.length; i++) {
      const step = seq[i];
      let t = 0;
      const tag = step.buttons.length > 0 ? "pos:set_paynspray_waypoint" : "pos:set_paynspray_waypoint_wait";
      while (t < step.sec) {
        yield { buttons: step.buttons, stage: "map_waypoint", tag: tag };
        const dt = safeDt(ctx.obs);
        t += dt;
        elapsed += dt;
      }
    }
    return { ok: true, reason: "paynspray_waypoint_set", elapsed: elapsed };
  }

  const VEHICLE_LABEL_RE = /^(car|truck|vehicle|bus|suv|van|sedan|coupe|pickup|motorcycle|bike)$/i;

  function findVehicleDetection(obs) {
    if (!obs || !Array.isArray(obs.detections) || obs.detections.length === 0) return null;
    let best = null;
    let bestScore = -1;
    for (let i = 0; i < obs.detections.length; i++) {
      const d = obs.detections[i];
      if (!d || typeof d !== "object") continue;
      const isVeh =
        d.isVehicle === true ||
        (typeof d.label === "string" && VEHICLE_LABEL_RE.test(d.label.trim()));
      if (!isVeh) continue;

      let cx = null;
      if (d.cx !== undefined && Number.isFinite(Number(d.cx))) {
        cx = Number(d.cx);
      } else if (d.x !== undefined && d.w !== undefined && Number.isFinite(Number(d.x)) && Number.isFinite(Number(d.w))) {
        cx = Number(d.x) + Number(d.w) * 0.5;
      } else if (Array.isArray(d.bbox) && d.bbox.length >= 4) {
        const x0 = Number(d.bbox[0]);
        const x1 = Number(d.bbox[2]);
        if (Number.isFinite(x0) && Number.isFinite(x1)) cx = (x0 + x1) * 0.5;
      }
      const area =
        d.area !== undefined && Number.isFinite(Number(d.area))
          ? Number(d.area)
          : (Number(d.w) || 0.1) * (Number(d.h) || 0.1);
      const conf = d.conf !== undefined && Number.isFinite(Number(d.conf)) ? Number(d.conf) : 1.0;
      const score = area * conf;
      if (!best || score > bestScore) {
        best = { det: d, cx: cx };
        bestScore = score;
      }
    }
    return best;
  }

  function hasExplicitVehicleObs(obs) {
    if (!obs || typeof obs !== "object") return false;
    return (
      obs.vehFrac !== undefined ||
      obs.lowerCenterVehFrac !== undefined ||
      Array.isArray(obs.detections)
    );
  }

  function mlHasDoorButton(obs) {
    const btns = obs && obs.mlAct && Array.isArray(obs.mlAct.buttons) ? obs.mlAct.buttons : null;
    if (!btns || btns.length === 0) return false;
    for (let i = 0; i < btns.length; i++) {
      const b = String(btns[i] || "").toLowerCase();
      if (b === "triangle" || b === "square") return true;
    }
    return false;
  }

  function spotCarReason(obs, ctx, o) {
    if (Number(obs && obs.qteCls) === 1) {
      return "door_prompt";
    }
    if (o.doorPromptSig && Array.isArray(o.doorPromptSig.roi)) {
      const sc = Number(ctx.cv.match(o.doorPromptSig.roi, o.doorPromptSig)) || 0;
      if (sc >= o.doorPromptThreshold) return "door_prompt";
    }
    if (obs.vehFrac !== undefined && Number(obs.vehFrac) >= o.scanVehFracMin) {
      return "veh_frac";
    }
    if (obs.lowerCenterVehFrac !== undefined && Number(obs.lowerCenterVehFrac) >= o.scanLowerVehMin) {
      return "lower_veh_frac";
    }
    if (findVehicleDetection(obs)) {
      return "detection";
    }
    // NOTE: Do NOT trigger car-spotted from upperHoodLCR[1] < 0.45 (building shadows, Trial #1)
    // or 1-frame mlAct triangle hallucinations (empty courtyard/bushes, Trial #2).
    return null;
  }

  function nearDoorReason(obs, ctx, o, elapsed, mlDoorStreak) {
    if (Number(obs && obs.qteCls) === 1) {
      return "door_prompt";
    }
    if (o.doorPromptSig && Array.isArray(o.doorPromptSig.roi)) {
      const sc = Number(ctx.cv.match(o.doorPromptSig.roi, o.doorPromptSig)) || 0;
      if (sc >= o.doorPromptThreshold) return "door_prompt";
    }
    if (obs.lowerCenterVehFrac !== undefined && Number(obs.lowerCenterVehFrac) >= o.nearDoorLowerVehMin) {
      return "lower_veh_near";
    }
    if (obs.vehFrac !== undefined && Number(obs.vehFrac) >= o.nearDoorVehFracMin) {
      return "veh_frac_near";
    }
    // Require >= mlDoorConfirmFrames (default 24 consecutive frames) to ignore V3 1-frame triangle hallucinations (Trial #2)
    if (o.mlDoorConfirmFrames > 0 && mlDoorStreak >= o.mlDoorConfirmFrames) {
      return "ml_door_button";
    }
    if (obs.vehFrac === undefined && obs.lowerCenterVehFrac === undefined) {
      if (o.approachSec > 0 && elapsed >= o.approachSec) {
        return "approach_timer";
      }
    }
    return null;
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
      continuous: true,
      assumeAtDoor: false,
      // Stage 1a: scan_for_car (rx=0.72 overcomes GTA VI right-stick deadzone/curve for ~180deg sweep)
      // Trial #8 insight: when explicit vehFrac/detections are absent, let V3 neural ONFOOT_APPROACH_CAR
      // lead attempt 1 via move_to_car without spinning away from visible cars; scan on retry attempt >= 2.
      scanSec: 3.5,
      scanOnFirstAttempt: undefined,
      scanRx: 0.45,
      scanGentleWalk: false,
      scanWalkLy: -0.25,
      scanVehFracMin: 0.06,
      scanLowerVehMin: 0.04,
      // Stage 1b: move_to_car (walk 7s via mlAct / ly=-0.65 fallback when vehFrac absent, or exit early on sustained >=24f ml triangle)
      approachSec: 7.0,
      moveToCarMaxSec: 12.0,
      approachMaxSec: 24.0,
      approachWalkFallback: true,
      mlDoorConfirmFrames: 24,
      nearDoorLowerVehMin: 0.16,
      nearDoorVehFracMin: 0.22,
      steerGain: 1.8,
      doorPromptSig: null,
      doorPromptThreshold: 0.70,
      // Retry loop
      maxSearchAttempts: 2,
      maxDriveRetries: undefined, // defaults to 1 when mission started on_foot (NPC pullout recovery), 0 if started in_vehicle
      // Stages 2..4
      skipWake: false,
      postStealGetawaySec: 1.2,
      postStealGetawayR2: 0.65,
      autoMarkPayNSpray: false,
      driveSliceSec: 20.0,
      driveExitOnFootFrames: 150,
      maxDriveSlices: 12,
      sellMenuTimeoutSec: 15.0,
      sellMenuDownSteps: 1,
    }, c);

    const continuous = c.continuous !== false && !globalShadow;

    const summary = {
      cycles: 0,
      approached: false,
      searchAttempts: 0,
      driveRetries: 0,
      lastCarSpotReason: null,
      lastNearDoorReason: null,
      stolen: false,
      payNSprayMarked: false,
      driveSlices: 0,
      hotwireCount: 0,
      sold: false,
    };

    const startedOnFoot = ctx.obs.s1 === "on_foot" || ctx.obs.s1 === "unknown";
    const maxDriveRetries = o.maxDriveRetries !== undefined
      ? Math.min(Math.max(Math.floor(Number(o.maxDriveRetries) || 0), 0), 3)
      : (startedOnFoot && !globalShadow ? 1 : 0);

    const maxAttempts = o.assumeAtDoor && c.maxSearchAttempts === undefined
      ? 1
      : Math.min(Math.max(Math.floor(Number(o.maxSearchAttempts) || 2), 1), 5);
    const scanCap = Math.min(Math.max(Number(o.scanSec !== undefined ? o.scanSec : 3.5), 0), 10.0);
    const rawMoveCap = c.moveToCarMaxSec !== undefined
      ? Number(c.moveToCarMaxSec)
      : (c.approachMaxSec !== undefined ? Number(c.approachMaxSec) : Number(o.moveToCarMaxSec));
    const moveCap = Math.min(Math.max(rawMoveCap || 12.0, 0.5), 24.0);
    const sliceSec = Math.min(Math.max(Number(o.driveSliceSec) || 20.0, 1.0), 25.0);

    while (true) {
      summary.cycles++;
      let cycleYielded = false;
      let cycleMissedSteal = false;

      for (let driveCycle = 0; driveCycle <= maxDriveRetries; driveCycle++) {
        if (driveCycle > 0) {
          summary.driveRetries++;
        }

        // Stages 1a -> 1b -> 2: fine-grained on_foot sub-FSM with retry loop
        let stoleThisCycle = false;
        if (ctx.obs.s1 === "on_foot" || ctx.obs.s1 === "unknown") {
          const useAssumeAtDoor = o.assumeAtDoor && driveCycle === 0 && summary.cycles === 1;

          for (let attempt = 1; attempt <= maxAttempts; attempt++) {
            if (ctx.obs.s1 === "in_vehicle" || ctx.obs.s1 === "menu") break;
            summary.searchAttempts++;

            if (!useAssumeAtDoor) {
              // Stage 1a: scan_for_car (strictly <= 10s under K5 30s single-state cap)
              const shouldScanThisAttempt =
                scanCap > 0 &&
                (summary.searchAttempts > 1 ||
                  o.scanOnFirstAttempt === true ||
                  (o.scanOnFirstAttempt !== false &&
                    (hasExplicitVehicleObs(ctx.obs) || c.scanSec !== undefined)));
              if (shouldScanThisAttempt) {
                let scanElapsed = 0;
                const panSign = summary.searchAttempts % 2 === 1 ? 1 : -1;
                const scanLy = o.scanGentleWalk ? -Math.abs(Number(o.scanWalkLy) || 0.25) : 0;

                while (scanElapsed < scanCap && ctx.obs.s1 !== "in_vehicle" && ctx.obs.s1 !== "menu") {
                  const spotReason = spotCarReason(ctx.obs, ctx, o);
                  if (spotReason) {
                    summary.lastCarSpotReason = spotReason;
                    break;
                  }
                  cycleYielded = true;
                  if (globalShadow) {
                    yield copyMlAct(ctx.obs.mlAct, { tag: "neg:neural_passthrough", allowUnmaskedNegSample: true });
                  } else {
                    const liveOv = getLiveMissionParams();
                    const rawScanRx = (liveOv && liveOv.scanRx !== undefined && Number.isFinite(Number(liveOv.scanRx)))
                      ? Number(liveOv.scanRx)
                      : (Number(o.scanRx) || 0.45);
                    const panRx = panSign * Math.min(Math.max(Math.abs(rawScanRx), 0.05), 1.0);
                    yield {
                      lx: 0,
                      ly: scanLy,
                      rx: panRx,
                      ry: 0,
                      r2: 0,
                      l2: 0,
                      buttons: [],
                      stage: "on_foot",
                      tag: "mission_scan_for_car",
                    };
                  }
                  scanElapsed += safeDt(ctx.obs);
                }
              }

              // Stage 1b: move_to_car (strictly <= 24s under K5 30s single-state cap)
              let moveElapsed = 0;
              let mlDoorStreak = 0;
              while (moveElapsed < moveCap && ctx.obs.s1 !== "in_vehicle" && ctx.obs.s1 !== "menu") {
                mlDoorStreak = mlHasDoorButton(ctx.obs) ? (mlDoorStreak + 1) : 0;
                const near = nearDoorReason(ctx.obs, ctx, o, moveElapsed, mlDoorStreak);
                if (near) {
                  summary.lastNearDoorReason = near;
                  break;
                }
                const act = copyMlAct(ctx.obs.mlAct, {
                  tag: globalShadow ? "neg:neural_passthrough" : "mission_move_to_car",
                });
                if (globalShadow) {
                  act.allowUnmaskedNegSample = true;
                } else {
                  act.stage = "on_foot";
                  act.ry = 0;
                  act.r2 = 0;
                  act.l2 = 0;
                  act.rx = Math.max(-0.45, Math.min(0.45, Number(act.rx) || 0));
                  act.buttons = Array.isArray(act.buttons)
                    ? act.buttons.filter(function (b) { return String(b || "").toLowerCase() === "cross"; })
                    : [];
                  const vehDet = findVehicleDetection(ctx.obs);
                  if (vehDet && vehDet.cx !== null) {
                    const steer = (vehDet.cx - 0.5) * (Number(o.steerGain) || 1.8);
                    act.lx = Math.max(-0.85, Math.min(0.85, steer));
                    if (act.ly > -0.35) {
                      // DualSense / VisionV3 left-stick Y polarity: negative ly = push UP = walk forward
                      act.ly = -0.65;
                    }
                  } else if (o.approachWalkFallback && Math.abs(act.lx) < 0.1 && Math.abs(act.ly) < 0.1) {
                    // DualSense / VisionV3 left-stick Y polarity: negative ly = push UP = walk forward
                    act.ly = -0.65;
                  }
                }
                cycleYielded = true;
                yield act;
                moveElapsed += safeDt(ctx.obs);
              }
              summary.approached = true;
            }

            // Stage 2: steal_car
            // Trial #3 safety fix: in unconfirmed free-roam (!assumeAtDoor & no vehicle/door confirmation),
            // pass breakWindowOnlyOnRing: true so square/circle melee buttons NEVER fire on NPCs/empty park grass!
            if (ctx.obs.s1 !== "in_vehicle" && ctx.obs.s1 !== "menu") {
              const vehicleConfirmed = Boolean(
                useAssumeAtDoor ||
                summary.lastCarSpotReason ||
                (summary.lastNearDoorReason && summary.lastNearDoorReason !== "approach_timer")
              );
              const stealCallCfg = Object.assign(
                vehicleConfirmed
                  ? { breakWindowOnlyOnRing: false }
                  : { breakWindowOnlyOnRing: true, lockpickWaitSec: 1.8, emptyAirWaitSeatedSec: 1.0 },
                passToggleCfg,
                c.steal || {},
                { skipWake: o.skipWake }
              );
              cycleYielded = true;
              const stealRes = yield* ctx.call("steal_car", stealCallCfg);
              summary.steal = stealRes;
              if (stealRes && stealRes.hotwired) summary.hotwireCount++;
              if (ctx.obs.s1 === "in_vehicle" || ctx.obs.s1 === "menu" || (stealRes && stealRes.ok)) {
                summary.stolen = true;
                stoleThisCycle = true;
                break;
              }
              // Shadow/bypass mode or final attempt exhausted
              if (globalShadow || (stealRes && stealRes.bypassed)) {
                return {
                  ok: false,
                  stage: "steal_car",
                  reason: (stealRes && stealRes.reason) || "steal_failed",
                  summary: summary,
                };
              }
              if (attempt >= maxAttempts) {
                if (!continuous) {
                  return {
                    ok: false,
                    stage: "steal_car",
                    reason: (stealRes && stealRes.reason) || "steal_failed",
                    summary: summary,
                  };
                }
                // Continuous mode: loop cleanly back to top of mission instead of exiting taskDone:true!
                cycleMissedSteal = true;
                break;
              }
              // Otherwise still on_foot after miss -> loop back to Stage 1a scan_for_car!
            } else {
              summary.stolen = true;
              break;
            }
          }
          if (cycleMissedSteal) break;
        }

        // Stage 3a: post-steal getaway burst (1.2s r2=0.65 right after a fresh steal so an angry NPC
        // cannot yank Jason back out while stationary; skipped in shadow mode or if obstacle uC < 0.25)
        if (
          stoleThisCycle &&
          !globalShadow &&
          ctx.obs.s1 === "in_vehicle" &&
          Number(o.postStealGetawaySec) > 0
        ) {
          const getawayCap = Math.min(Math.max(Number(o.postStealGetawaySec), 0), 4.0);
          const getawayR2 = Math.min(Math.max(Number(o.postStealGetawayR2) || 0.65, 0.2), 1.0);
          let gt = 0;
          while (gt < getawayCap && ctx.obs.s1 === "in_vehicle") {
            const hood = Array.isArray(ctx.obs.upperHoodLCR) && ctx.obs.upperHoodLCR.length >= 3
              ? ctx.obs.upperHoodLCR
              : [0.85, 0.85, 0.85];
            if (Number(hood[1]) < 0.25) break;
            cycleYielded = true;
            yield copyMlAct(ctx.obs.mlAct, {
              ly: 0,
              rx: 0,
              ry: 0,
              r2: getawayR2,
              l2: 0,
              buttons: [],
              stage: "driving",
              tag: "pos:steal_getaway",
            });
            gt += safeDt(ctx.obs);
          }
        }

        // Stage 3b (optional, opt-in): deterministic zero-VLM Pay 'n' Spray GPS waypoint
        if (o.autoMarkPayNSpray && !globalShadow && !summary.payNSprayMarked && ctx.obs.s1 === "in_vehicle") {
          cycleYielded = true;
          const wpRes = yield* ctx.call("set_paynspray_waypoint", passToggleCfg);
          if (wpRes && wpRes.ok) summary.payNSprayMarked = true;
        }

        // Stage 3: drive_to_paynspray (clean 20s slices via opt_a_toggle_shield + K3 checks between slices)
        for (let slice = 1; slice <= o.maxDriveSlices && ctx.obs.s1 === "in_vehicle"; slice++) {
          if (ctx.flags && ctx.flags.k3NeedsHotwire) {
            cycleYielded = true;
            const hwPre = yield* ctx.call("k3_hotwire", Object.assign({}, passToggleCfg, c.hotwire || {}));
            if (hwPre && hwPre.hotwired) summary.hotwireCount++;
          }

          const liveOvSlice = getLiveMissionParams();
          const liveDriveSliceSec = (liveOvSlice && liveOvSlice.driveSliceSec !== undefined && Number.isFinite(Number(liveOvSlice.driveSliceSec)))
            ? Math.min(Math.max(Number(liveOvSlice.driveSliceSec), 1.0), 25.0)
            : sliceSec;

          cycleYielded = true;
          const driveRes = yield* ctx.call(
            "opt_a_toggle_shield",
            Object.assign({ exitOnFootFrames: o.driveExitOnFootFrames }, passToggleCfg, c.drive || {}, {
              durationSec: liveDriveSliceSec,
              exitOnStateChange: true,
              exitOnK3: true,
            })
          );
          summary.driveSlices++;
          summary.lastDrive = driveRes;

          if (ctx.obs.s1 === "menu") break;

          const needsK3 = Boolean((ctx.flags && ctx.flags.k3NeedsHotwire) || (driveRes && driveRes.needsHotwire));
          if (needsK3 && ctx.obs.s1 === "in_vehicle") {
            cycleYielded = true;
            const hwPost = yield* ctx.call("k3_hotwire", Object.assign({}, passToggleCfg, c.hotwire || {}));
            if (hwPost && hwPost.hotwired) summary.hotwireCount++;
          }
        }

        // If we reached Stage 4 menu OR still in_vehicle (slices completed cleanly), stop retrying
        if (ctx.obs.s1 === "menu" || ctx.obs.s1 === "in_vehicle") {
          break;
        }
        // Trial #5 fix: if NPC yanked Jason out (exited_vehicle_before_menu while on_foot),
        // loop back to Stage 1a->1b->2 if driveCycle < maxDriveRetries!
        if (globalShadow || driveCycle >= maxDriveRetries) {
          break;
        }
        summary.lastCarSpotReason = null;
        summary.lastNearDoorReason = null;
      }

      // Stage 4: sell_car_menu (Pay 'n' Spray menu bounded to 15s)
      if (ctx.obs.s1 === "menu") {
        cycleYielded = true;
        const sellRes = yield* ctx.call(
          "sell_car_menu",
          Object.assign({}, passToggleCfg, {
            sellMenuTimeoutSec: o.sellMenuTimeoutSec,
            sellMenuDownSteps: o.sellMenuDownSteps,
          })
        );
        summary.sell = sellRes;
        summary.sold = Boolean(sellRes && sellRes.sold);
        if (summary.sold || (sellRes && sellRes.bypassed) || !continuous) {
          return {
            ok: Boolean(sellRes && sellRes.ok),
            stage: "sell_car_menu",
            reason: (sellRes && sellRes.reason) || "sell_menu_finished",
            summary: summary,
          };
        }
      }

      if (!continuous) {
        return {
          ok: ctx.obs.s1 === "in_vehicle" || summary.stolen,
          stage: "drive_to_paynspray",
          reason: ctx.obs.s1 === "in_vehicle" ? "drive_slices_completed" : "exited_vehicle_before_menu",
          summary: summary,
        };
      }

      // Continuous mode: reset transient search state and loop cleanly back to the top
      // (yield 1 safe tick if no sub-stage yielded to prevent any tight loop on unexpected s1)
      summary.lastCarSpotReason = null;
      summary.lastNearDoorReason = null;
      if (!cycleYielded) {
        yield copyMlAct(ctx.obs.mlAct, { stage: "on_foot", tag: "mission_continuous_idle" });
      }
    }
  }

  /**
   * Top-level continuous outer intent loop (`main_loop`).
   * Currently wraps only the `steal_and_sell_car` intent chain; loops indefinitely
   * across completed sales (`car_sold`) or any early returns with a 1-tick neutral yield
   * between rounds so it can never spin synchronously or drop out of MinimalFSM.
   * Pass `cfg.maxRounds` (> 0) for bounded unit tests.
   */
  function* main_loop(ctx, cfg) {
    const c = cfg && typeof cfg === "object" ? cfg : {};
    const maxRounds = (c.maxRounds !== undefined && c.maxRounds !== null && Number(c.maxRounds) > 0)
      ? Math.floor(Number(c.maxRounds))
      : Infinity;

    let rounds = 0;
    let salesCount = 0;
    let lastResult = null;

    while (rounds < maxRounds) {
      rounds++;
      lastResult = yield* ctx.call("steal_and_sell_car", c);
      if (lastResult && lastResult.summary && lastResult.summary.sold) {
        salesCount++;
      }
      if (rounds >= maxRounds) {
        break;
      }
      const s1 = String((ctx.obs && ctx.obs.s1) || "on_foot");
      const nextStage = s1 === "in_vehicle" ? "driving" : (s1 === "menu" ? "sell_car_menu" : "on_foot");
      yield {
        lx: 0,
        ly: 0,
        rx: 0,
        ry: 0,
        r2: 0,
        l2: 0,
        buttons: [],
        stage: nextStage,
        tag: "main_loop_next_round",
      };
    }

    return {
      ok: true,
      reason: "main_loop_completed",
      rounds: rounds,
      salesCount: salesCount,
      lastResult: lastResult,
    };
  }

  if (typeof registerSkill === "function") {
    registerSkill("sell_car_menu", sell_car_menu);
    registerSkill("set_paynspray_waypoint", set_paynspray_waypoint);
    registerSkill("steal_and_sell_car", steal_and_sell_car);
    registerSkill("main_loop", main_loop);
  }
})();
