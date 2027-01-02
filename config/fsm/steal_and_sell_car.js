// steal_and_sell_car.js — Composable 4-stage mission skill:
//   Stage 1a: scan_for_car       (pan camera while on_foot until car spotted via vehFrac/detections/doorPrompt)
//   Stage 1b: move_to_car        (visual servo lx toward vehicle cx or mlAct + ly=-0.65 until close-to-door)
//   Stage 2:  steal_car          (ctx.call("steal_car", ...); skipped completely when already s1 === "in_vehicle")
//   Stage 3:  drive_to_paynspray (optional GPS check skipping set_paynspray_waypoint if purple GPS already active + 20s driving slices)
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

  function rethrowIfFatalWatchdog(err) {
    if (!err) return;
    if (typeof globalThis.__FSM_IS_FATAL_WATCHDOG_ERROR__ === "function") {
      if (globalThis.__FSM_IS_FATAL_WATCHDOG_ERROR__(err)) throw err;
      return;
    }
    const msg = (err && err.message) ? String(err.message) : String(err);
    if (msg.indexOf("K7_NATIVE_MATCH_BUDGET_EXCEEDED") >= 0 || msg.indexOf("FSM_ZERO_YIELD_WATCHDOG") >= 0) {
      throw err;
    }
  }

  let _safeCallLastYielded = false;
  let _safeCallZeroYieldStreak = 0;
  let _safeCallLastYieldSeq = -1;

  // Pit Stop 74 (#804) + FSM v232d (#2878/#2885 E333 c06 P0): Immortal Sub-Skill Call Guard with
  // real yield tracking, fatal K7/Watchdog propagation, and hard zero-yield spin backstop (<= 5 calls/tick)!
  function* safeCall(ctx, skillName, arg, onTick) {
    const entryYieldSeq = Number(globalThis.__FSM_YIELD_SEQ__) || 0;
    if (entryYieldSeq !== _safeCallLastYieldSeq) {
      _safeCallZeroYieldStreak = 0;
      _safeCallLastYieldSeq = entryYieldSeq;
    }
    let yielded = 0;
    try {
      const iter = ctx.call(skillName, arg);
      if (iter && typeof iter.next === "function") {
        let sent = undefined;
        while (true) {
          const step = iter.next(sent);
          if (step.done) {
            _safeCallLastYielded = yielded > 0;
            if (yielded > 0) {
              _safeCallZeroYieldStreak = 0;
              _safeCallLastYieldSeq = Number(globalThis.__FSM_YIELD_SEQ__) || 0;
            } else {
              _safeCallZeroYieldStreak++;
              if (_safeCallZeroYieldStreak >= 5) {
                _safeCallZeroYieldStreak = 0;
                const s1G = String((ctx && ctx.obs && (ctx.obs.s1 || ctx.obs.s1State)) || "on_foot");
                const stageG = s1G === "in_vehicle" ? "driving" : (s1G === "menu" ? "sell_car_menu" : "on_foot");
                globalThis.__FSM_YIELD_SEQ__ = (Number(globalThis.__FSM_YIELD_SEQ__) || 0) + 1;
                _safeCallLastYieldSeq = globalThis.__FSM_YIELD_SEQ__;
                yield {
                  lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0,
                  buttons: [], stage: stageG, tag: "pos:fsm_zero_yield_guard",
                };
                _safeCallLastYielded = true;
              }
            }
            return step.value;
          }
          if (typeof onTick === "function") {
            try { onTick(ctx.obs, step.value); } catch (_eTick) {}
          }
          // FSM v232z (P1 #3): Track recent seated state without intentional exit across ALL sub-skill ticks
          // (e.g., `steal_car`/`qte_lockpick`/`opt_a_toggle_shield`) so top-down wall-pin `s1="on_foot"` flips
          // immediately after seated (`E361 c02 i=1067->1073`) trigger our K6-clean 2-phase chase-cam snap probe!
          const scObs = ctx && ctx.obs;
          if (scObs && typeof scObs === "object") {
            const scDt = (scObs.dt !== undefined && scObs.dt !== null && Number.isFinite(Number(scObs.dt)))
              ? Math.min(Math.max(Number(scObs.dt), 0.005), 0.15)
              : 0.033;
            const scDyn = (scObs.dynamicTruth && typeof scObs.dynamicTruth === "object") ? scObs.dynamicTruth : null;
            const scSeated = Boolean(
              scObs.s1 !== "loading" && scObs.s1 !== "in_water" && scObs.s1 !== "in_combat" &&
              scObs.protagonistStandingVisible !== true && (
                (scDyn !== null && scDyn.physSeatedInCar === true) ||
                (scDyn === null && scObs.s1 === "in_vehicle")
              )
            );
            const scBtns = (step.value && Array.isArray(step.value.buttons)) ? step.value.buttons : null;
            const scTag = String((step.value && step.value.tag) || "");
            const scStage = String((step.value && step.value.stage) || "");
            const C_sc = globalThis.__FSM_DRIVING_CORE__;
            const scPauseMapOcr = Boolean(C_sc && typeof C_sc.detectPauseOrMapMenuOcr === "function" && C_sc.detectPauseOrMapMenuOcr(scObs));
            // FSM v233a P0 #1 (#3201 E362 c07->c08): Freeze `__FSM_RECENT_SEATED_NO_EXIT_SEC__` across
            // Map/Menu/Cutscene AND Pause/Map-fade `s1="loading"` (`c07_slice[734..752]`) so spending 11.4s
            // selecting a >=1km Pay 'n' Spray branch NEVER expires our seated latch!
            const scMapMenuFreeze = Boolean(
              scObs.s1 === "map" || scObs.s1 === "menu" || scObs.s1 === "cutscene" ||
              (scObs.s1 === "loading" && (
                scStage === "map_waypoint" ||
                scTag.indexOf("menu_atlas") >= 0 ||
                scTag.indexOf("paynspray") >= 0 ||
                scTag.indexOf("post_map_") >= 0 ||
                scPauseMapOcr
              ))
            );
            const scTriExit = Boolean(
              scBtns && scBtns.indexOf("triangle") >= 0 &&
              (scTag.indexOf("bailout") >= 0 || scTag.indexOf("abandon") >= 0 || scTag.indexOf("exit") >= 0)
            );
            if (scTriExit || (!scMapMenuFreeze && scObs.s1 === "loading") || scObs.s1 === "in_water" || scObs.s1 === "in_combat" || scObs.protagonistStandingVisible === true) {
              globalThis.__FSM_RECENT_SEATED_NO_EXIT_SEC__ = 999.0;
              globalThis.__FSM_POST_MAP_NO_EJECT_GRACE_SEC__ = 0.0;
              globalThis.__FSM_SINCE_REAL_MAP_CLOSED_SEC__ = 999.0;
              globalThis.__FSM_RECENT_BOARDING_NO_EXIT_SEC__ = 0.0;
              globalThis.__FSM_MOTO_TRAP_ZERO_MM_SEC__ = 0.0;
              globalThis.__FSM_MOTO_TRAP_PIVOTS__ = 0;
              if (scTriExit || scObs.protagonistStandingVisible === true) {
                globalThis.__FSM_RECENT_STEAL_ATTEMPT_SEC__ = 0.0;
              }
              if (scTriExit) {
                globalThis.__FSM_PALM_SEATED_IGN_PROBES_USED__ = 0;
                globalThis.__FSM_PALM_SEATED_IGN_COOLDOWN_SEC__ = 0.0;
              }
            } else if (scSeated) {
              globalThis.__FSM_RECENT_SEATED_NO_EXIT_SEC__ = 0.0;
              globalThis.__FSM_MOTO_TRAP_ZERO_MM_SEC__ = 0.0;
              globalThis.__FSM_MOTO_TRAP_PIVOTS__ = 0;
              if (scDyn && scDyn.physEngineActive === false && scObs.engineRunning !== true && !(Number(globalThis.__FSM_PALM_SEATED_IGN_COOLDOWN_SEC__) > 0.0)) {
                globalThis.__FSM_RECENT_BOARDING_NO_EXIT_SEC__ = Math.max(Number(globalThis.__FSM_RECENT_BOARDING_NO_EXIT_SEC__) || 0.0, 12.0);
              } else if (scObs.engineRunning === true || (scDyn && scDyn.physEngineActive === true)) {
                globalThis.__FSM_RECENT_BOARDING_NO_EXIT_SEC__ = 0.0;
                globalThis.__FSM_RECENT_STEAL_ATTEMPT_SEC__ = 0.0;
                globalThis.__FSM_PALM_SEATED_IGN_PROBES_USED__ = 0;
                globalThis.__FSM_PALM_SEATED_IGN_COOLDOWN_SEC__ = 0.0;
              }
            } else if (!scMapMenuFreeze && Number.isFinite(Number(globalThis.__FSM_RECENT_SEATED_NO_EXIT_SEC__))) {
              globalThis.__FSM_RECENT_SEATED_NO_EXIT_SEC__ = Math.min(999.0, Number(globalThis.__FSM_RECENT_SEATED_NO_EXIT_SEC__) + scDt);
            }
            if (!scMapMenuFreeze) {
              if (Number.isFinite(Number(globalThis.__FSM_SINCE_REAL_MAP_CLOSED_SEC__))) {
                globalThis.__FSM_SINCE_REAL_MAP_CLOSED_SEC__ = Math.min(999.0, Number(globalThis.__FSM_SINCE_REAL_MAP_CLOSED_SEC__) + scDt);
              }
              if (Number(globalThis.__FSM_POST_MAP_NO_EJECT_GRACE_SEC__) > 0) {
                globalThis.__FSM_POST_MAP_NO_EJECT_GRACE_SEC__ = Math.max(0.0, Number(globalThis.__FSM_POST_MAP_NO_EJECT_GRACE_SEC__) - scDt);
              }
              if (Number(globalThis.__FSM_RECENT_BOARDING_NO_EXIT_SEC__) > 0 && skillName !== "lock_and_approach_target" && skillName !== "mouse_maze_escape") {
                globalThis.__FSM_RECENT_BOARDING_NO_EXIT_SEC__ = Math.max(0.0, Number(globalThis.__FSM_RECENT_BOARDING_NO_EXIT_SEC__) - scDt);
              }
              if (Number(globalThis.__FSM_PALM_SEATED_IGN_COOLDOWN_SEC__) > 0 && skillName !== "lock_and_approach_target" && skillName !== "mouse_maze_escape") {
                globalThis.__FSM_PALM_SEATED_IGN_COOLDOWN_SEC__ = Math.max(0.0, Number(globalThis.__FSM_PALM_SEATED_IGN_COOLDOWN_SEC__) - scDt);
              }
              if (Number(globalThis.__FSM_MOTO_DISMOUNT_COOLDOWN_SEC__) > 0 && skillName !== "lock_and_approach_target" && skillName !== "mouse_maze_escape") {
                globalThis.__FSM_MOTO_DISMOUNT_COOLDOWN_SEC__ = Math.max(0.0, Number(globalThis.__FSM_MOTO_DISMOUNT_COOLDOWN_SEC__) - scDt);
              }
              if (Number(globalThis.__FSM_RECENT_STEAL_ATTEMPT_SEC__) > 0 && skillName !== "lock_and_approach_target" && skillName !== "mouse_maze_escape") {
                globalThis.__FSM_RECENT_STEAL_ATTEMPT_SEC__ = Math.max(0.0, Number(globalThis.__FSM_RECENT_STEAL_ATTEMPT_SEC__) - scDt);
              }
            }
          }
          yielded++;
          _safeCallZeroYieldStreak = 0;
          sent = yield step.value;
        }
      }
      _safeCallLastYielded = false;
      return iter;
    } catch (err) {
      rethrowIfFatalWatchdog(err);
      const msg = (err && err.message) ? String(err.message) : String(err || "unknown_error");
      _safeCallLastYielded = yielded > 0;
      return {
        ok: false,
        reason: "subskill_exception:" + String(skillName) + ":" + msg.slice(0, 80),
        caughtException: true,
        error: msg,
        elapsed: 0,
      };
    }
  }

  function safeDt(obs) {
    const dt = obs && Number(obs.dt);
    return (dt > 0 && dt <= 0.5) ? dt : 1 / 60;
  }

  function makeMissionDtTracker() {
    const C = globalThis.__FSM_DRIVING_CORE__;
    if (C && typeof C.createStepDtTracker === "function") {
      return C.createStepDtTracker(0.5);
    }
    return safeDt;
  }

  function isFalseMenuLiveDriveMission(obs, shopOcr) {
    const C_fm = globalThis.__FSM_DRIVING_CORE__;
    return Boolean(
      C_fm && typeof C_fm.isFalseMenuInLiveDriving === "function" &&
      C_fm.isFalseMenuInLiveDriving(obs, shopOcr)
    );
  }

  function hasSwimOcrInMission(obs) {
    if (!obs || typeof obs !== "object") return false;
    const S_sw = globalThis.__FSM_SURVIVAL_SF__;
    if (S_sw && typeof S_sw.detectSwimOcrPrompt === "function") {
      return Boolean(S_sw.detectSwimOcrPrompt(obs));
    }
    const flds = [obs.v3LiveOCRSample, obs.ocrText, obs.hudText];
    for (let i = 0; i < flds.length; i++) {
      const v = flds[i];
      if (!v) continue;
      const txt = Array.isArray(v) ? v.join(" ") : String(v);
      const compact = txt.replace(/\s+/g, "");
      if (compact.indexOf("儲存遊戲") >= 0 || compact.indexOf("載入遊戲") >= 0 || compact.indexOf("移除目的地") >= 0) return false;
      if (compact.indexOf("潛水") >= 0 || compact.indexOf("浮上") >= 0 || compact.indexOf("上浮") >= 0 || compact.indexOf("游泳") >= 0) {
        return true;
      }
    }
    return false;
  }

  // FSM v230p (#2648 #1 — Vic's 23:40 E316 screenshot cure):
  // Hard-veto false `in_vehicle` when GTA VI on-foot NPC OCR (`平息`/`警告`/`遊客`/...) or standing foreground
  // protagonist (`人 96`, `h>=0.35, |cx-0.5|<=0.25, y2>=0.72`) is present without real driving GPS!
  function isOnFootFalseInVehicleVetoMission(obs) {
    if (!obs || typeof obs !== "object") return false;
    const V230_m = globalThis.__FSM_V230_DRIVING_SUPERVISOR__;
    if (V230_m && typeof V230_m.isOnFootFalseInVehicleVeto === "function") {
      return Boolean(V230_m.isOnFootFalseInVehicleVeto(obs));
    }
    if (obs.s1 === "menu" || obs.s1 === "map") return false;
    if (hasRealGps(obs, 0.35)) return false;
    const hasFlowM = obs.flowMagMean !== undefined && obs.flowMagMean !== null && Number.isFinite(Number(obs.flowMagMean));
    const flowM = hasFlowM ? Number(obs.flowMagMean) : 0.0;
    const hasMmM = obs.minimapDiff !== undefined && obs.minimapDiff !== null && Number.isFinite(Number(obs.minimapDiff));
    const mmM = hasMmM ? Number(obs.minimapDiff) : 0.0;
    const flds = [obs.v3LiveOCRSample, obs.ocrText, obs.hudText];
    for (let i = 0; i < flds.length; i++) {
      const v = flds[i];
      if (!v) continue;
      const compact = (Array.isArray(v) ? v.join(" ") : String(v)).replace(/\s+/g, "");
      if (/儲存遊戲|載入遊戲|移除目的地|設定目的地/.test(compact)) continue;
      if (/平息|警告|遊客|問候|挑釁|威脅|對峙|搶劫/.test(compact)) {
        return true;
      }
    }
    if (obs.protagonistStandingVisible === true && (!hasFlowM || flowM < 0.015) && (!hasMmM || mmM < 1.0)) {
      return true;
    }
    return false;
  }

  // FSM v232p (#3090 E350 c06): Bounded 8s cross-cycle override set ONLY when `v230_driving_supervisor.js`
  // confirms `>= 2.50s` continuous unobstructed sunny on-foot (`s1=on_foot, validRatio>=0.65, vf<=0.03, !topDown,
  // egoMask<=0, !egoCarVis`) so stale Swift `physSeatedInCar=true` doesn't ping-pong back into driving!
  // Self-clears immediately on real `s1="in_vehicle"`, `physSeatedInCar===false`, canopy (`validRatio<0.45`),
  // `topDownActive`, `egoMask>0`, `egoCarCov>=0.45`, high RPM (`>=0.45`), or `ttlSec<=0`!
  function isSunnyFalseSeatedOverrideActive(obs, dtTick, stepId) {
    const ov = globalThis.__FSM_SUNNY_FALSE_SEATED_OVERRIDE__;
    if (!ov || ov.active !== true || !(Number(ov.ttlSec) > 0)) return false;
    if (obs && typeof obs === "object") {
      const dtRaw = (obs.dynamicTruth && typeof obs.dynamicTruth === "object") ? obs.dynamicTruth : null;
      const bevO = (obs.bev && typeof obs.bev === "object")
        ? obs.bev
        : ((obs.bev25cm && typeof obs.bev25cm === "object") ? obs.bev25cm : null);
      const rawVr = (bevO && bevO.sharpDepthV2ValidRatio != null)
        ? bevO.sharpDepthV2ValidRatio
        : (obs.sharpDepthV2ValidRatio != null
          ? obs.sharpDepthV2ValidRatio
          : ((bevO && bevO.validRatio != null) ? bevO.validRatio : obs.validRatio));
      const hasVr = rawVr !== undefined && rawVr !== null && Number.isFinite(Number(rawVr));
      const rawEm = (bevO && bevO.egoMaskActiveCells != null) ? bevO.egoMaskActiveCells : obs.egoMaskActiveCells;
      const hasEm = rawEm !== undefined && rawEm !== null && Number.isFinite(Number(rawEm));
      const trO = (obs.traffic && typeof obs.traffic === "object") ? obs.traffic : null;
      const egoVisO = Boolean(trO && trO.egoCarVisible === true);
      const egoCovO = (trO && Number.isFinite(Number(trO.egoCarCoverage))) ? Number(trO.egoCarCoverage) : 0.0;
      const audO = (obs.audio && typeof obs.audio === "object") ? obs.audio : null;
      const rpmO = (audO && audO.engineRpm != null && Number.isFinite(Number(audO.engineRpm))) ? Number(audO.engineRpm) : -1.0;
      const topDownO = Boolean(obs.topDownActive === true || (bevO && bevO.topDownActive === true));
      if (
        obs.s1 === "in_vehicle" ||
        (dtRaw && dtRaw.physSeatedInCar === false) ||
        (hasVr && Number(rawVr) < 0.45) ||
        topDownO ||
        (hasEm && Number(rawEm) > 0) ||
        (egoVisO && egoCovO >= 0.45) ||
        rpmO >= 0.45
      ) {
        ov.active = false;
        ov.ttlSec = 0.0;
        return false;
      }
      if (dtTick > 0 && (stepId === undefined || stepId <= 0 || stepId !== ov.lastStep)) {
        ov.ttlSec = Math.max(0.0, Number(ov.ttlSec) - dtTick);
        if (stepId !== undefined && stepId > 0) ov.lastStep = stepId;
        if (ov.ttlSec <= 0.0) {
          ov.active = false;
          return false;
        }
      }
    }
    return true;
  }

  function readDynTruthMission(obs) {
    if (!obs || typeof obs !== "object") return null;
    const V230_d = globalThis.__FSM_V230_DRIVING_SUPERVISOR__;
    const res = (V230_d && typeof V230_d.readDynamicTruth === "function")
      ? V230_d.readDynamicTruth(obs)
      : (() => {
          const dt = obs.dynamicTruth;
          if (!dt || typeof dt !== "object") return null;
          const num = (v, fb) => (v !== undefined && v !== null && Number.isFinite(Number(v))) ? Number(v) : fb;
          const revDirRaw = Math.round(num(dt.physBestRevDir, 0));
          return {
            physMoving: dt.physMoving === true,
            physSpeedMps: Math.max(0.0, num(dt.physSpeedMps, 0.0)),
            physSignedSpeedMps: num(dt.physSignedSpeedMps, 0.0),
            physStuckPushing: dt.physStuckPushing === true,
            physStuckSec: Math.max(0.0, num(dt.physStuckSec, 0.0)),
            physEngineActive: dt.physEngineActive === true,
            physDeadEngineSec: Math.max(0.0, num(dt.physDeadEngineSec, 0.0)),
            physSeatedInCar: dt.physSeatedInCar === true,
            physInWater: dt.physInWater === true,
            physCameraHorizonOk: dt.physCameraHorizonOk !== false,
            physPitchDeg: num(dt.physPitchDeg, 0.0),
            physBestOpenSteer: Math.max(-1.0, Math.min(1.0, num(dt.physBestOpenSteer, 0.0))),
            physBestClearM: Math.max(0.0, num(dt.physBestClearM, 0.0)),
            physBestRevDir: revDirRaw > 0 ? 1 : (revDirRaw < 0 ? -1 : 0),
          };
        })();
    if (res && isSunnyFalseSeatedOverrideActive(obs, 0)) {
      return Object.assign({}, res, { physSeatedInCar: false, physEngineActive: false });
    }
    return res;
  }

  function isAlreadyInVehicle(obs) {
    if (!obs) return false;
    if (isSunnyFalseSeatedOverrideActive(obs, 0)) return false;
    // FSM v231 (#2771 — GPU > ML): Authoritative Tier-2 GPU `obs.dynamicTruth.physSeatedInCar` overrides raw ML `s1`!
    const dtSeat = (obs.dynamicTruth && typeof obs.dynamicTruth === "object") ? obs.dynamicTruth : null;
    if (dtSeat && typeof dtSeat.physSeatedInCar === "boolean") {
      if (obs.s1 === "menu" || obs.s1 === "map") return false;
      return dtSeat.physSeatedInCar === true;
    }
    // v193 (E224 c10..c14 dark-water `s1="in_vehicle"` spoof while `潛水 R1` is on screen!):
    // Explicit swim HUD OCR (`潛水`/`上浮`/`浮上`/`游泳`) WITHOUT active driving GPS hard-vetoes `in_vehicle`!
    if (hasSwimOcrInMission(obs) && !hasRealGps(obs, 0.35)) return false;
    // FSM v230p (#2648 #1): Explicit on-foot NPC OCR or standing protagonist without GPS hard-vetoes `in_vehicle`!
    if (isOnFootFalseInVehicleVetoMission(obs) && !hasRealGps(obs, 0.35)) return false;
    return Boolean(obs.s1 === "in_vehicle" || isFalseMenuLiveDriveMission(obs));
  }

  function isPersonalCarSpoofingGpsMission(obs) {
    const C_m = globalThis.__FSM_DRIVING_CORE__;
    return Boolean(C_m && typeof C_m.isPersonalCarSpoofingGps === "function" && C_m.isPersonalCarSpoofingGps(obs));
  }

  // Pit Stop 19 (#531) + v206 (#1910/#1918 Slot-6 personal-car GPS spoof -> NO_GPS):
  // When `obs.minimapGpsConf` is reported (always present on live Swift `:8766`), require `minimapGpsConf >= th`
  // AND NOT personal-car cyan icon spoofing (`gpsConf < 0.70`, no top-compass HUD banner, personalCar visible/latched)!
  function hasRealGps(obs, minConf) {
    if (!obs || typeof obs !== "object") return false;
    if (isPersonalCarSpoofingGpsMission(obs)) return false;
    const th = (minConf !== undefined && Number.isFinite(Number(minConf))) ? Number(minConf) : 0.35;
    if (obs.minimapGpsConf !== undefined && obs.minimapGpsConf !== null && Number.isFinite(Number(obs.minimapGpsConf))) {
      return Number(obs.minimapGpsConf) >= th;
    }
    return obs.gpsDetected === true;
  }

  function hasActiveGpsRoute(obs, minConf) {
    return hasRealGps(obs, minConf !== undefined ? minConf : 0.35);
  }

  function hasVerifiedPurpleGpsRoute(obs, minConf) {
    return hasRealGps(obs, minConf !== undefined ? minConf : 0.35);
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
    if (cfg && cfg.__warmupOnly === true) return { ok: true, warmup: true };
    const c = cfg && typeof cfg === "object" ? cfg : {};
    const stepDtSell = makeMissionDtTracker();
    const toggles = getToggles(c);
    const globalShadow =
      typeof globalThis.isGlobalShadowMode === "function"
        ? globalThis.isGlobalShadowMode(c)
        : !!(c.allOff || c.dryRun || c.mode === "shadow" || c.mode === "off");

    const timeoutSec = Math.min(Math.max(Number(c.sellMenuTimeoutSec) || 18.0, 1.0), 30.0);
    // v107-sell-menu-calibrated (#936 verified real GTA VI Pay 'n' Spray interior layout `/tmp/shop_menu_3.jpg`):
    // Row 0 = `修理` (highlighted on entry), Row 1 = `重新噴漆`, Row 2 = `登記`, Row 3 = `出售` -> default `downSteps = 3`!
    const downSteps = c.sellMenuDownSteps !== undefined ? Math.max(0, Number(c.sellMenuDownSteps)) : 3;
    const pulseSec = 0.20;
    const dpadPulseSec = 0.14;
    const settleSec = 0.55;
    const confirmSettleSec = 0.85;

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
    const allowShopOverlay = Boolean(c.allowShopOverlayInVehicle);
    const C_sell = globalThis.__FSM_DRIVING_CORE__;
    let sawStrongShopMenu = false;
    let sawPayoutToast = false;
    let sawConfirmModal = false;
    let sawStolenCarRegisterOffer = false;
    function readShopOcrSell(obs) {
      if (C_sell && typeof C_sell.detectPayNSprayShopOcr === "function") {
        const res = C_sell.detectPayNSprayShopOcr(obs);
        if (res && res.strongShopMenu) sawStrongShopMenu = true;
        if (res && res.payoutToast) sawPayoutToast = true;
        if (res && res.sellConfirmModal) sawConfirmModal = true;
        if (res && res.canRegisterStolenCar) {
          sawStolenCarRegisterOffer = true;
          globalThis.__SHOP_STOLEN_CAR_VERIFIED__ = true;
        }
        return res;
      }
      return { shopOpen: false, strongShopMenu: false, respraySubMenu: false, pauseOrSettingsUi: false, rejected: false, ownCarProtected: false, noSellOptionInShop: false, canRegisterStolenCar: false, sellVisible: false, sellRowDesc: false, nonSellRowDesc: false, sellConfirmModal: false, payoutToast: false, text: "" };
    }
    function isStrongShopSell(obs) {
      const r = readShopOcrSell(obs);
      return Boolean(r && (r.strongShopMenu || r.sellConfirmModal));
    }
    function isSellMenuOpenNow() {
      if (!ctx.obs) return false;
      const ocrNow = readShopOcrSell(ctx.obs);
      if (ocrNow && ocrNow.payoutToast) return false;
      if (ocrNow && (ocrNow.strongShopMenu || ocrNow.sellConfirmModal)) {
        sawStrongShopMenu = true;
        return true;
      }
      if (ctx.obs.s1 === "menu") {
        if (C_sell && typeof C_sell.isFalseMenuInLiveDriving === "function" && C_sell.isFalseMenuInLiveDriving(ctx.obs, ocrNow)) {
          return false;
        }
        return true;
      }
      // v175 (#1468): NEVER keep sell_car_menu alive on weak `shopOpen` while `s1 === "on_foot"`!
      if (allowShopOverlay && ctx.obs.s1 !== "on_foot" && ocrNow && ocrNow.shopOpen) return true;
      return false;
    }

    function* exitAccidentalPauseMenu() {
      let escSec = 0;
      while (escSec < 5.0 && (ctx.obs.s1 === "menu" || isPauseOrMapUiVisible(ctx))) {
        // v107-sell-menu-calibrated (#936 Bug #4) + v175 (#1468): only reveal shop under Pause on genuine
        // `strongShopMenu || sellConfirmModal` (NEVER on weak tooltip/toast OCR!).
        if (isStrongShopSell(ctx.obs)) {
          return { revealedShop: true };
        }
        let t = 0;
        while (t < pulseSec && escSec < 5.0) {
          if (isStrongShopSell(ctx.obs)) {
            return { revealedShop: true };
          }
          yield { buttons: ["circle"], stage: "sell_car_menu", tag: "pos:sell_menu_exit_pause" };
          const dt = stepDtSell(ctx.obs);
          t += dt;
          escSec += dt;
        }
        t = 0;
        while (t < settleSec && escSec < 5.0) {
          if (isStrongShopSell(ctx.obs)) {
            return { revealedShop: true };
          }
          yield { buttons: [], stage: "sell_car_menu", tag: waitTag };
          const dt = stepDtSell(ctx.obs);
          t += dt;
          escSec += dt;
        }
        if (isStrongShopSell(ctx.obs)) {
          return { revealedShop: true };
        }
      }
      if (isStrongShopSell(ctx.obs)) {
        return { revealedShop: true };
      }
      return {
        ok: false,
        reason: "aborted_pause_menu_not_paynspray",
        sold: false,
        confirms: 0,
        elapsed: elapsed + escSec,
      };
    }

    function isOwnRegisteredVehicleInSellMenu(obs) {
      if (!obs) return false;
      const ocrS = readShopOcrSell(obs);
      // Hard Iron Law #2: explicit shop OCR proof of own/registered vehicle ALWAYS aborts & protects unconditionally!
      if (ocrS && (ocrS.ownCarProtected || ocrS.noSellOptionInShop)) return true;
      // v191-red-sports-sell-park-exit-and-getaway-settle (E222 c09@2746..3130 $11,885 Crimson Red Pfister Growler):
      // Suppress ONLY the visual-only pixel fallback `ec.ownRedSuv` when EITHER:
      //  (a) current Pay 'n' Spray shop session explicitly displayed Row 2 `更換車牌並將此載具登記在您名下`
      //      (`sawStolenCarRegisterOffer`, impossible on an already-registered personal vehicle!), OR
      //  (b) Pay 'n' Spray Map Card explicitly confirmed `出售價值` + `註冊費` (`confirmedStolenSedan`)
      //      for this seated vehicle AND current shop OCR shows `sellVisible || sellConfirmModal` with zero own-car text!
      const confirmedStolenByMapCard = Boolean(
        (c && c.confirmedStolenSedan === true) ||
        globalThis.__CONFIRMED_STOLEN_SEDAN_IN_SEAT__ === true
      );
      if (
        sawStolenCarRegisterOffer ||
        globalThis.__SHOP_STOLEN_CAR_VERIFIED__ === true ||
        (confirmedStolenByMapCard && ocrS && (ocrS.sellVisible || ocrS.sellConfirmModal))
      ) {
        return false;
      }
      if (C_sell && typeof C_sell.inspectEgoVehicleClass === "function") {
        const ec = C_sell.inspectEgoVehicleClass(obs);
        if (ec && ec.ownRedSuv) return true;
      }
      return false;
    }

    // v212 Fix 4 (#2039 E270 c04/c05): If cursor ever enters `服務 / 重新噴漆` paint-picker sub-menu,
    // immediately press `circle` (`返回◎`) to back out to the main shop menu — NEVER press `cross`!
    function* exitRespraySubMenu() {
      let escSub = 0;
      while (escSub < 3.5 && elapsed < timeoutSec && readShopOcrSell(ctx.obs).respraySubMenu) {
        let t = 0;
        while (t < pulseSec && escSub < 3.5 && elapsed < timeoutSec && readShopOcrSell(ctx.obs).respraySubMenu) {
          yield { buttons: ["circle"], stage: "sell_car_menu", tag: "pos:sell_menu_exit_respray_sub" };
          const dt = stepDtSell(ctx.obs);
          t += dt;
          escSub += dt;
          elapsed += dt;
        }
        t = 0;
        while (t < settleSec && escSub < 3.5 && elapsed < timeoutSec && readShopOcrSell(ctx.obs).respraySubMenu) {
          yield { buttons: [], stage: "sell_car_menu", tag: waitTag };
          const dt = stepDtSell(ctx.obs);
          t += dt;
          escSub += dt;
          elapsed += dt;
        }
      }
    }

    function* cancelOwnCarSellMenu() {
      // v212 Fix 4D (#2039 E270 c05): Main Pay 'n' Spray shop `離開 ◎` is a HOLD-circle ring (`~1.15s`),
      // whereas `服務 / 重新噴漆` `返回 ◎` is a crisp `0.20s` tap! Exit sub-menu with tap, then HOLD circle
      // cleanly until `!isSellMenuOpenNow()` (breaking immediately on first closed frame!).
      globalThis.__SHOP_STOLEN_CAR_VERIFIED__ = false;
      let escOwn = 0;
      while (escOwn < 3.8 && isSellMenuOpenNow()) {
        const inSubOwn = Boolean(readShopOcrSell(ctx.obs).respraySubMenu);
        const holdDurOwn = inSubOwn ? pulseSec : 1.15;
        const settleDurOwn = inSubOwn ? settleSec : 0.65;
        let t = 0;
        while (t < holdDurOwn && escOwn < 3.8 && isSellMenuOpenNow()) {
          yield { buttons: ["circle"], stage: "sell_car_menu", tag: "pos:sell_menu_protect_own_car" };
          const dt = stepDtSell(ctx.obs);
          t += dt;
          escOwn += dt;
        }
        t = 0;
        while (t < settleDurOwn && escOwn < 3.8 && isSellMenuOpenNow()) {
          yield { buttons: [], stage: "sell_car_menu", tag: waitTag };
          const dt = stepDtSell(ctx.obs);
          t += dt;
          escOwn += dt;
        }
      }
      return {
        ok: false,
        reason: "aborted_own_registered_vehicle_protected",
        ownCarProtected: true,
        sold: false,
        confirms: 0,
        elapsed: elapsed + escOwn,
      };
    }

    // v132-pit157 (#1107 E156 c03 116s false s1="menu" loop fix):
    // If VisionV31 misclassified a dark live driving interior as `s1 === "menu"` far from Pay 'n' Spray,
    // abort IMMEDIATELY on tick 0 with 0 circle presses and 0 `sell_menu_wait` so driving resumes!
    const entryShopOcrSell = readShopOcrSell(ctx.obs);
    if (C_sell && typeof C_sell.isFalseMenuInLiveDriving === "function" && C_sell.isFalseMenuInLiveDriving(ctx.obs, entryShopOcrSell)) {
      return {
        ok: false,
        reason: "false_menu_live_driving_aborted",
        falseMenuLiveDriving: true,
        sold: false,
        confirms: 0,
        elapsed: elapsed,
      };
    }
    // v175-map-rail-and-tooltip-cure (#1465/#1466/#1468 E205 c17 post-busted false car_sold cure):
    // NEVER execute `sell_car_menu` while `s1 === "on_foot"` without genuine `strongShopMenu || sellConfirmModal || payoutToast`!
    if (
      ctx.obs &&
      ctx.obs.s1 === "on_foot" &&
      !(entryShopOcrSell && (entryShopOcrSell.strongShopMenu || entryShopOcrSell.sellConfirmModal || entryShopOcrSell.payoutToast))
    ) {
      return {
        ok: false,
        reason: "aborted_on_foot_without_strong_shop",
        sold: false,
        confirms: 0,
        elapsed: elapsed,
      };
    }

    // Hard safety guard #1: NEVER press dpad_down + cross if Pause Menu ("VI" logo / Map rail / 儲存遊戲 Save Game) is visible!
    if (isPauseOrMapUiVisible(ctx)) {
      const escPauseRes = yield* exitAccidentalPauseMenu();
      if (!escPauseRes || !escPauseRes.revealedShop) {
        return escPauseRes;
      }
    }
    // Hard safety guard #2 (Pit Stop 90 Direct User Iron Law #2): NEVER sell the user's own registered Red SUV!
    if (isOwnRegisteredVehicleInSellMenu(ctx.obs)) {
      return yield* cancelOwnCarSellMenu();
    }
    if (readShopOcrSell(ctx.obs).respraySubMenu) {
      yield* exitRespraySubMenu();
    }
    if (readShopOcrSell(ctx.obs).rejected) {
      return {
        ok: false,
        reason: "paynspray_vehicle_rejected",
        vehicleRejected: true,
        sold: false,
        confirms: 0,
        elapsed: elapsed,
      };
    }

    function getSellRowKey(obs, ocrR) {
      if (ocrR && ocrR.payoutToast) return "payout";
      if (ocrR && ocrR.sellConfirmModal) return "modal";
      if (ocrR && ocrR.sellRowDesc && !ocrR.nonSellRowDesc) return "row3";
      const arr = (obs && Array.isArray(obs.v3LiveOCRSample)) ? obs.v3LiveOCRSample : [];
      if (arr.length === 0) return "";
      const cmp = arr.join(" ").replace(/\s+/g, "");
      if (cmp.indexOf("更換車牌") >= 0 || cmp.indexOf("登記在您名下") >= 0) return "row2";
      if (cmp.indexOf("變更載具的顏色") >= 0 || cmp.indexOf("降低辨識度") >= 0) return "row1";
      if (cmp.indexOf("修復引擎") >= 0 || cmp.indexOf("碰撞損傷") >= 0) return "row0";
      return "";
    }

    for (let step = 0; step < downSteps && elapsed < timeoutSec && isSellMenuOpenNow(); step++) {
      const preStepOcr = readShopOcrSell(ctx.obs);
      const preStepRowKey = getSellRowKey(ctx.obs, preStepOcr);
      // v108-user-driving-polish (#941 Item 1) + v128-pit150 (#1076): If already on Row 3 `出售` (`出售載具賺錢` / `可出售`)
      // OR the 2nd-step `要以$...出售嗎？ | 此操作無法復原。` confirmation modal is already open, stop stepping down immediately!
      if (preStepOcr && (preStepOcr.sellConfirmModal || (preStepOcr.sellRowDesc && !preStepOcr.nonSellRowDesc))) {
        break;
      }
      if (isPauseOrMapUiVisible(ctx)) {
        const escPauseRes = yield* exitAccidentalPauseMenu();
        if (!escPauseRes || !escPauseRes.revealedShop) {
          return escPauseRes;
        }
      }
      if (isOwnRegisteredVehicleInSellMenu(ctx.obs)) {
        return yield* cancelOwnCarSellMenu();
      }
      if (preStepOcr && preStepOcr.respraySubMenu) {
        yield* exitRespraySubMenu();
        continue;
      }
      if (preStepOcr.rejected) {
        return { ok: false, reason: "paynspray_vehicle_rejected", vehicleRejected: true, sold: false, confirms: 0, elapsed: elapsed };
      }
      let t = 0;
      let landedOnSellMidStep = false;
      let landedDuringPulse = false;
      while (t < dpadPulseSec && elapsed < timeoutSec && isSellMenuOpenNow()) {
        if (isPauseOrMapUiVisible(ctx)) {
          const escPauseRes = yield* exitAccidentalPauseMenu();
          if (!escPauseRes || !escPauseRes.revealedShop) {
            return escPauseRes;
          }
          break;
        }
        if (isOwnRegisteredVehicleInSellMenu(ctx.obs)) {
          return yield* cancelOwnCarSellMenu();
        }
        const midPulseOcr = readShopOcrSell(ctx.obs);
        if (midPulseOcr && midPulseOcr.respraySubMenu) {
          yield* exitRespraySubMenu();
          break;
        }
        if (midPulseOcr && (midPulseOcr.sellConfirmModal || (midPulseOcr.sellRowDesc && !midPulseOcr.nonSellRowDesc))) {
          landedOnSellMidStep = true;
          landedDuringPulse = true;
          break;
        }
        yield { buttons: ["dpad_down"], stage: "sell_car_menu", tag: navTag };
        const dt = stepDtSell(ctx.obs);
        t += dt;
        elapsed += dt;
      }
      if (landedDuringPulse) {
        // v212 Fix 4B (#2039 E270 c04): Wait 0.45s neutral after breaking out mid-dpad_down pulse so lagged OCR
        // from Row 3 NEVER triggers a `cross` press after a trailing D-pad step wraps onto Row 0/1 (`重新噴漆`)!
        let tsLag = 0;
        while (tsLag < 0.45 && elapsed < timeoutSec && isSellMenuOpenNow()) {
          const lagOcr = readShopOcrSell(ctx.obs);
          if (lagOcr && (lagOcr.sellConfirmModal || lagOcr.payoutToast)) break;
          yield { buttons: [], stage: "sell_car_menu", tag: waitTag };
          const dt = stepDtSell(ctx.obs);
          tsLag += dt;
          elapsed += dt;
        }
      }
      if (landedOnSellMidStep) break;
      // v128-pit150 (#1076 E149 c04 Row-3 OCR-lag wrap cure) + v188 (#1601 Event-Driven Fast Sell Menu):
      // Keep `0.55s` (`0.85s` on final Row-3 step) as MAX safety timeout, while breaking early once `t >= 0.22s`
      // as soon as live OCR confirms the highlight moved to the next row (`curRowKey !== preStepRowKey`)!
      const stepSettleTarget = (step === downSteps - 1) ? Math.max(settleSec, 0.85) : settleSec;
      t = 0;
      while (t < stepSettleTarget && elapsed < timeoutSec && isSellMenuOpenNow()) {
        const settleOcr = readShopOcrSell(ctx.obs);
        if (settleOcr && (settleOcr.sellConfirmModal || (settleOcr.sellRowDesc && !settleOcr.nonSellRowDesc))) {
          landedOnSellMidStep = true;
          break;
        }
        if (step < downSteps - 1 && (t + 1e-6) >= 0.22 && preStepRowKey) {
          const curRowKey = getSellRowKey(ctx.obs, settleOcr);
          if (curRowKey && curRowKey !== preStepRowKey) {
            break;
          }
        }
        yield { buttons: [], stage: "sell_car_menu", tag: waitTag };
        const dt = stepDtSell(ctx.obs);
        t += dt;
        elapsed += dt;
      }
      if (landedOnSellMidStep) break;
    }

    let confirms = 0;
    let guardedExtraDowns = 0;
    while (elapsed < timeoutSec && isSellMenuOpenNow()) {
      const preConfirmOcr = readShopOcrSell(ctx.obs);
      if (preConfirmOcr && preConfirmOcr.payoutToast) {
        sawPayoutToast = true;
        break;
      }
      if (isPauseOrMapUiVisible(ctx)) {
        const escPauseRes = yield* exitAccidentalPauseMenu();
        if (!escPauseRes || !escPauseRes.revealedShop) {
          return escPauseRes;
        }
      }
      if (isOwnRegisteredVehicleInSellMenu(ctx.obs)) {
        return yield* cancelOwnCarSellMenu();
      }
      if (preConfirmOcr && preConfirmOcr.respraySubMenu) {
        yield* exitRespraySubMenu();
        continue;
      }
      if (preConfirmOcr.rejected) {
        return { ok: false, reason: "paynspray_vehicle_rejected", vehicleRejected: true, sold: false, confirms: confirms, elapsed: elapsed };
      }
      // v108-user-driving-polish (#941 Item 1 — OCR-Verified Row-3 `出售` Lock!) + v128-pit150 (#1076):
      // NEVER press `cross` while bottom-left description shows Row 0/1/2 (unless `sellConfirmModal` is open!).
      // Step `dpad_down` up to 6 guarded times with `0.80s` OCR-aware settle (breaking immediately on Row 3 / modal!),
      // and NEVER falsely fire `pos:sell_menu_protect_own_car` on a stolen vehicle that has `出售` visible!
      if (preConfirmOcr && !preConfirmOcr.sellConfirmModal && preConfirmOcr.nonSellRowDesc && !preConfirmOcr.sellRowDesc) {
        if (guardedExtraDowns < 6) {
          guardedExtraDowns++;
          const preExtraRowKey = getSellRowKey(ctx.obs, preConfirmOcr);
          let td = 0;
          let extraLanded = false;
          while (td < dpadPulseSec && elapsed < timeoutSec && isSellMenuOpenNow()) {
            const exPulseOcr = readShopOcrSell(ctx.obs);
            if (exPulseOcr && exPulseOcr.respraySubMenu) {
              yield* exitRespraySubMenu();
              extraLanded = true;
              break;
            }
            if (exPulseOcr && (exPulseOcr.sellConfirmModal || (exPulseOcr.sellRowDesc && !exPulseOcr.nonSellRowDesc))) {
              extraLanded = true;
              break;
            }
            yield { buttons: ["dpad_down"], stage: "sell_car_menu", tag: navTag };
            const dt = stepDtSell(ctx.obs);
            td += dt;
            elapsed += dt;
          }
          if (extraLanded) {
            let tdLag = 0;
            while (tdLag < 0.45 && elapsed < timeoutSec && isSellMenuOpenNow()) {
              const exLagOcr = readShopOcrSell(ctx.obs);
              if (exLagOcr && (exLagOcr.sellConfirmModal || exLagOcr.payoutToast)) break;
              yield { buttons: [], stage: "sell_car_menu", tag: waitTag };
              const dt = stepDtSell(ctx.obs);
              tdLag += dt;
              elapsed += dt;
            }
            continue;
          }
          td = 0;
          const extraSettleTarget = Math.max(settleSec, 0.80);
          while (td < extraSettleTarget && elapsed < timeoutSec && isSellMenuOpenNow()) {
            const exSettleOcr = readShopOcrSell(ctx.obs);
            if (exSettleOcr && (exSettleOcr.sellConfirmModal || (exSettleOcr.sellRowDesc && !exSettleOcr.nonSellRowDesc))) {
              break;
            }
            if ((td + 1e-6) >= 0.22 && preExtraRowKey) {
              const curExKey = getSellRowKey(ctx.obs, exSettleOcr);
              if (curExKey && curExKey !== preExtraRowKey) {
                break;
              }
            }
            yield { buttons: [], stage: "sell_car_menu", tag: waitTag };
            const dt = stepDtSell(ctx.obs);
            td += dt;
            elapsed += dt;
          }
          continue;
        } else {
          if (isOwnRegisteredVehicleInSellMenu(ctx.obs)) {
            return yield* cancelOwnCarSellMenu();
          }
          return { ok: false, reason: "sell_row_not_reached", sold: false, confirms: confirms, elapsed: elapsed };
        }
      }
      const confirmModalActiveNow = Boolean(preConfirmOcr && preConfirmOcr.sellConfirmModal);
      let t = 0;
      while (t < pulseSec && elapsed < timeoutSec && isSellMenuOpenNow()) {
        const tickOcr = readShopOcrSell(ctx.obs);
        if (tickOcr && tickOcr.payoutToast) {
          sawPayoutToast = true;
          break;
        }
        if (tickOcr && (tickOcr.respraySubMenu || (!tickOcr.sellConfirmModal && tickOcr.nonSellRowDesc && !tickOcr.sellRowDesc))) {
          break;
        }
        if (isPauseOrMapUiVisible(ctx)) {
          const escPauseRes = yield* exitAccidentalPauseMenu();
          if (!escPauseRes || !escPauseRes.revealedShop) {
            return escPauseRes;
          }
          break;
        }
        if (isOwnRegisteredVehicleInSellMenu(ctx.obs)) {
          return yield* cancelOwnCarSellMenu();
        }
        yield { buttons: ["cross"], stage: "sell_car_menu", tag: confirmTag };
        const dt = stepDtSell(ctx.obs);
        t += dt;
        elapsed += dt;
      }
      if (sawPayoutToast) break;
      confirms++;
      t = 0;
      const effConfirmSettleSec = confirmModalActiveNow ? 0.65 : confirmSettleSec;
      while (t < effConfirmSettleSec && elapsed < timeoutSec && isSellMenuOpenNow()) {
        const postConfOcr = readShopOcrSell(ctx.obs);
        if (postConfOcr && postConfOcr.payoutToast) {
          sawPayoutToast = true;
          break;
        }
        // As soon as 1st press on Row 3 opens the `要以$...出售嗎？` modal, confirm `是` right after brief 0.25s settle!
        if (!confirmModalActiveNow && postConfOcr && postConfOcr.sellConfirmModal && t >= 0.25) {
          break;
        }
        yield { buttons: [], stage: "sell_car_menu", tag: waitTag };
        const dt = stepDtSell(ctx.obs);
        t += dt;
        elapsed += dt;
      }
      if (sawPayoutToast) break;
    }

    // Pay 'n' Spray sell fade-out guard: if menu exited into cutscene/loading (or in-garage vehicle animation
    // right after shop overlay closed with GPS cleared!), wait up to 7.5s (5.0s legacy) neutral for spawn outside garage
    // (`s1 === "on_foot"`) or official payout toast (`已元交您`/`已轉交您`/`已交付您`/`已支付您`) so `sold: true` is captured!
    const needSellFadeWait = () => {
      if (!ctx.obs || isPauseOrMapUiVisible(ctx)) return false;
      if (readShopOcrSell(ctx.obs).payoutToast) {
        sawPayoutToast = true;
        return false;
      }
      if (ctx.obs.s1 === "cutscene" || ctx.obs.s1 === "loading") return true;
      if ((allowShopOverlay || sawStrongShopMenu || sawConfirmModal) && ctx.obs.s1 !== "on_foot" && !(Number(ctx.obs.minimapGpsConf) >= 0.45)) return true;
      return false;
    };
    const maxFadeWaitSec = sawConfirmModal ? 7.5 : 5.0;
    if (confirms > 0 && !sawPayoutToast && needSellFadeWait()) {
      let postFadeSec = 0;
      while (postFadeSec < maxFadeWaitSec && elapsed < timeoutSec && needSellFadeWait()) {
        yield { buttons: [], stage: "sell_car_menu", tag: waitTag };
        const dt = stepDtSell(ctx.obs);
        postFadeSec += dt;
        elapsed += dt;
      }
    }

    const finalOcrSell = readShopOcrSell(ctx.obs);
    if (finalOcrSell && finalOcrSell.payoutToast) sawPayoutToast = true;
    const exitedMenu = !isSellMenuOpenNow();
    const gpsStillSeated = Number(ctx.obs && ctx.obs.minimapGpsConf) >= 0.45;
    const pauseVisible = isPauseOrMapUiVisible(ctx);
    // v175-map-rail-and-tooltip-cure (#1465/#1466/#1468 E205 c17 false car_sold cure):
    // NEVER return `sellReason = "car_sold"` (or `sold: true`) without genuine Pay 'n' Spray corroboration
    // (`sawStrongShopMenu || sawConfirmModal || sawPayoutToast`)! Prevents post-busted tooltips, Pause flickers,
    // or OCR-empty dark screens from ever emitting a false `car_sold`!
    const sawVerifiedShopEvidence = Boolean(sawStrongShopMenu || sawConfirmModal || sawPayoutToast);
    const verifiedSold =
      (sawPayoutToast && !pauseVisible) ||
      (sawVerifiedShopEvidence &&
        confirms >= 1 &&
        ctx.obs.s1 === "on_foot" &&
        !gpsStillSeated &&
        !pauseVisible);
    let sellReason = "sell_menu_timeout";
    if (verifiedSold) {
      sellReason = "car_sold";
    } else if (exitedMenu) {
      if (confirms === 0) {
        sellReason = "menu_flicker_aborted";
      } else if (gpsStillSeated) {
        sellReason = "menu_exited_still_in_vehicle_gps";
      } else if (!sawVerifiedShopEvidence) {
        sellReason = "menu_exited_uncorroborated_no_shop_ocr";
      } else {
        sellReason = "menu_exited";
      }
    }
    return {
      ok: verifiedSold || (sawVerifiedShopEvidence && exitedMenu && confirms >= 1 && !gpsStillSeated && !pauseVisible),
      reason: sellReason,
      sold: verifiedSold,
      payoutToast: sawPayoutToast,
      confirms: confirms,
      elapsed: elapsed,
    };
  }

  // Pure-CPU (0.17ms, 0% GPU) signatures extracted from real PS5 GTA VI Pause Menu & Map Category Rail (`data/shop_icons/`):
  // 1) PAUSE_MENU_MAP_ROW_SIG: POS=0.8283 on Pause Menu ("地圖" white highlight bar) vs NEG=0.008..0.261 across map & gameplay
  const PAUSE_MENU_MAP_ROW_SIG = {
    id: "pause_menu_map_row_v1",
    version: 1,
    roi: [0.015, 0.195, 0.140, 0.265],
    defaultRoi: [0.015, 0.195, 0.140, 0.265],
    peakNorm: [0.1083, 0.2444],
    brightCoreThreshold: 0.72,
    brightCoreTarget: 0.35,
    gateBase: 0.65,
    weakThreshold: 0.58,
    matchThreshold: 0.58,
    lockThreshold: 0.80,
    patchSize: 12,
    weights: { patchNCC: 0.70, brightCore: 0.30, radialContrast: 0.0, chromaTint: 0.0 },
    chromaTint: { minLuma: 0.30, minRG: 9, minBG: -4, hotRedMinLuma: 0.25, hotRedMinR: 135, hotRedMinRG: 24, refRatio: 0, targetRatio: 0.20 },
    radialContrast: { rCoreFracH: 0.02, rMidFracH: 0.05, rOuterFracH: 0.08, outerWeight: 0.60, midWeight: 0.40, refContrast: 0.1089, refInnerLuma: 0.8867, refMidLuma: 0.8854, refOuterLuma: 0.7060, targetContrast: 0.42 },
    patchLuma: [
      -0.8524, -0.8524, -0.8336, -0.8306, -0.8306, -0.8206, -0.8206, -0.8206, -0.8106, -0.8106, -0.8106, -0.8106,
      -0.8524, -0.8524, -0.8336, -0.8306, -0.8306, -0.8206, -0.8206, -0.8206, -0.8106, -0.8106, -0.8106, -0.8106,
       0.5229,  0.5229,  0.5259,  0.5259,  0.5259,  0.5018,  0.5018,  0.5018,  0.5118,  0.5118,  0.5118,  0.5118,
       0.7339,  0.7739,  1.3989,  1.3889,  1.3889,  1.3889,  1.3889,  1.3889,  1.3889,  1.3889,  1.3889,  1.3889,
       0.5440,  0.6540,  1.4089,  1.3889,  1.3889,  1.3889,  1.3889,  1.3889,  1.3889,  1.3889,  1.3889,  1.3889,
       0.2243,  0.4218,  1.4089,  1.3889,  1.3889,  1.3889,  1.3889,  1.3889,  1.3889,  1.3889,  1.3889,  1.3889,
       1.4388,  1.4388,  1.4388,  1.4388,  1.4388,  1.4388,  1.4388,  1.4388,  1.4388,  1.4388,  1.4377,  1.4377,
      -0.8259, -0.8129, -0.8070, -0.8070, -0.8070, -0.8259, -0.8259, -0.8070, -0.8129, -0.8029, -0.8029, -0.8029,
      -0.8259, -0.8129, -0.8070, -0.8070, -0.8070, -0.8259, -0.8259, -0.8070, -0.8129, -0.8029, -0.8029, -0.8029,
      -0.8259, -0.8129, -0.8070, -0.8070, -0.8070, -0.8259, -0.8259, -0.8070, -0.8129, -0.8029, -0.8029, -0.8029,
      -0.8259, -0.8129, -0.8070, -0.8070, -0.8070, -0.8259, -0.8259, -0.8070, -0.8129, -0.8029, -0.8029, -0.8029,
      -0.8259, -0.8129, -0.8070, -0.8070, -0.8070, -0.8259, -0.8259, -0.8070, -0.8129, -0.8029, -0.8029, -0.8029,
    ],
  };

  // 2) MAP_CAT5_VEHICLES_RAIL_SIG: POS=0.8500 when left 9-icon map rail highlights Cat 5 "🚗 載具"
  //    vs NEG=0.1755..0.2708 across ALL 8 other categories (cat_0..4, 6..8) and 0.00..0.25 on gameplay!
  const MAP_CAT5_VEHICLES_RAIL_SIG = {
    id: "map_cat5_vehicles_rail_v1",
    version: 1,
    roi: [0.008, 0.370, 0.055, 0.465],
    defaultRoi: [0.008, 0.370, 0.055, 0.465],
    peakNorm: [0.0365, 0.4204],
    brightCoreThreshold: 0.72,
    brightCoreTarget: 0.085,
    gateBase: 0.85,
    weakThreshold: 0.56,
    matchThreshold: 0.56,
    lockThreshold: 0.80,
    patchSize: 12,
    weights: { patchNCC: 0.85, brightCore: 0.15, radialContrast: 0.0, chromaTint: 0.0 },
    chromaTint: { minLuma: 0.30, minRG: 9, minBG: -4, hotRedMinLuma: 0.25, hotRedMinR: 135, hotRedMinRG: 24, refRatio: 0, targetRatio: 0.20 },
    radialContrast: { rCoreFracH: 0.02, rMidFracH: 0.05, rOuterFracH: 0.08, outerWeight: 0.60, midWeight: 0.40, refContrast: 0, refInnerLuma: 0.2811, refMidLuma: 0.3079, refOuterLuma: 0.3184, targetContrast: 0.42 },
    patchLuma: [
      -0.4181, -0.4181, -0.3582,  3.1056,  3.0141,  2.8544,  0.4109, -0.3624, -0.3876, -0.3876, -0.3876, -0.3876,
      -0.4181, -0.4181, -0.3582,  3.1056,  3.0141,  2.8544,  0.4109, -0.3624, -0.3876, -0.3876, -0.3876, -0.3876,
      -0.4324, -0.4324, -0.3982,  3.1056,  3.0427,  2.9494,  0.2037, -0.3732, -0.3876, -0.3876, -0.3876, -0.3876,
      -0.4324, -0.4324, -0.3839,  3.1056,  0.3618,  0.0743,  0.2498, -0.3876, -0.3876, -0.3876, -0.3876, -0.3876,
      -0.4324, -0.4324, -0.3839,  3.1056,  2.9960,  1.6287,  0.2737, -0.3876, -0.3714, -0.3714, -0.3714, -0.3714,
      -0.4324, -0.4324, -0.4162,  1.1473,  0.9827,  0.7305, -0.0461, -0.3857, -0.3876, -0.3876, -0.3876, -0.3876,
      -0.4324, -0.4324, -0.4324, -0.3964, -0.5151, -0.4865, -0.3859, -0.4037, -0.3876, -0.3876, -0.3876, -0.3876,
      -0.4324, -0.4324, -0.4324, -0.3377,  3.1056,  0.2873, -0.4037, -0.3876, -0.3876, -0.3876, -0.3876, -0.3876,
      -0.4324, -0.4324, -0.4324, -0.3876, -0.4181, -0.3809, -0.4019, -0.3876, -0.2905, -0.2905, -0.2905, -0.2905,
      -0.4324, -0.4324, -0.4324, -0.4336, -0.4144, -0.4086, -0.0229, -0.3751, -0.4037, -0.4037, -0.4037, -0.4037,
      -0.4324, -0.4324, -0.4324, -0.4336, -0.4144, -0.4086, -0.0229, -0.3751, -0.4037, -0.4037, -0.4037, -0.4037,
      -0.4324, -0.4324, -0.4324, -0.4336, -0.4144, -0.4086, -0.0229, -0.3751, -0.4037, -0.4037, -0.4037, -0.4037,
    ],
  };

  // 2b) MAP_CAT5_COLLAPSED_RAIL_SIG: extracted directly from live PS5 collapsed 9-icon left rail (`frame_0011.jpg` in `120419_window30s`)
  //     when focus is on the collapsed rail highlighting Cat 5 `🚗 載具` (NCC=1.000 on `🚗` vs <=0.282 on `🔍 探索` `frame_0010.jpg` & all other categories!).
  const MAP_CAT5_COLLAPSED_RAIL_SIG = {
    id: "map_cat5_collapsed_rail_v1",
    version: 1,
    roi: [0.014, 0.372, 0.043, 0.432],
    defaultRoi: [0.014, 0.372, 0.043, 0.432],
    peakNorm: [0.0423, 0.4208],
    brightCoreThreshold: 0.72,
    brightCoreTarget: 0.45,
    gateBase: 0.85,
    weakThreshold: 0.56,
    matchThreshold: 0.56,
    lockThreshold: 0.80,
    patchSize: 12,
    weights: { patchNCC: 1.0, brightCore: 0.0, radialContrast: 0.0, chromaTint: 0.0 },
    chromaTint: { minLuma: 0.30, minRG: 9, minBG: -4, hotRedMinLuma: 0.25, hotRedMinR: 135, hotRedMinRG: 24, refRatio: 0, targetRatio: 0.20 },
    radialContrast: { rCoreFracH: 0.02, rMidFracH: 0.05, rOuterFracH: 0.08, outerWeight: 0.60, midWeight: 0.40, refContrast: 0, refInnerLuma: 0.2971, refMidLuma: 0.4786, refOuterLuma: 0.6237, targetContrast: 0.42 },
    patchLuma: [
      -0.9812, -0.9812,  0.9587,  2.6235,  2.6453,  1.4409,  1.0819,  1.0819,  1.0819,  1.0819,  1.0819,  1.0819,
      -0.9812, -0.9812,  0.9587,  2.6235,  2.6453,  1.4409,  1.0819,  1.0819,  1.0819,  1.0819,  1.0819,  1.0819,
      -0.8297, -0.8297,  1.2849,  2.7490,  2.7691,  1.5376,  1.0593,  1.0593,  1.0593,  1.0593,  1.0593,  1.0593,
      -0.9980, -0.9980,  1.2450, -0.7355, -0.0660,  0.9394,  0.9929,  0.9929,  0.9929,  0.9929,  0.9929,  0.9929,
      -1.1564, -1.1564,  1.2269,  2.0267,  1.9500,  0.4656,  0.6486,  0.6486,  0.6486,  0.6486,  0.6486,  0.6486,
      -0.8506, -0.8506, -0.1475,  0.1168,  0.4221,  0.1033,  0.2561,  0.2561,  0.2561,  0.2561,  0.2561,  0.2561,
      -0.9492, -0.9492, -0.8870, -0.5394, -0.3194, -0.6993, -0.6748, -0.6748, -0.6748, -0.6748, -0.6748, -0.6748,
      -0.9492, -0.9492, -0.8870, -0.5394, -0.3194, -0.6993, -0.6748, -0.6748, -0.6748, -0.6748, -0.6748, -0.6748,
      -0.9492, -0.9492, -0.8870, -0.5394, -0.3194, -0.6993, -0.6748, -0.6748, -0.6748, -0.6748, -0.6748, -0.6748,
      -0.9492, -0.9492, -0.8870, -0.5394, -0.3194, -0.6993, -0.6748, -0.6748, -0.6748, -0.6748, -0.6748, -0.6748,
      -0.9492, -0.9492, -0.8870, -0.5394, -0.3194, -0.6993, -0.6748, -0.6748, -0.6748, -0.6748, -0.6748, -0.6748,
      -0.9492, -0.9492, -0.8870, -0.5394, -0.3194, -0.6993, -0.6748, -0.6748, -0.6748, -0.6748, -0.6748, -0.6748,
    ],
  };

  // 2c) MAP_CAT5_8ICON_SLOT4_SIG: extracted directly from live PS5 8-icon left rail (`final_proof1_of_3_wp_t06s.jpg`)
  //     when `📖 故事` disappears from the rail, shifting `🚗 載具` UP from slot 5 to slot 4 (`[0.012, 0.325, 0.044, 0.385]`):
  //     POS = 0.8500 on 8-icon slot 4 `🚗` vs NEG = 0.2930..0.3093 on `🔍` (slot 3), `🔫` (slot 5), `💰` (slot 1), `🏋` (slot 2)!
  const MAP_CAT5_8ICON_SLOT4_SIG = {
    id: "map_cat_vehicles_8icon_slot4_v1",
    version: 1,
    roi: [0.012, 0.325, 0.044, 0.385],
    defaultRoi: [0.012, 0.325, 0.044, 0.385],
    peakNorm: [0.0399, 0.3750],
    brightCoreThreshold: 0.72,
    brightCoreTarget: 0.50,
    gateBase: 0.85,
    weakThreshold: 0.58,
    matchThreshold: 0.56,
    lockThreshold: 0.80,
    patchSize: 12,
    weights: { patchNCC: 1.0, brightCore: 0.0, radialContrast: 0.0, chromaTint: 0.0 },
    chromaTint: { minLuma: 0.30, minRG: 9, minBG: -4, hotRedMinLuma: 0.25, hotRedMinR: 135, hotRedMinRG: 24, refRatio: 0, targetRatio: 0.20 },
    radialContrast: { rCoreFracH: 0.02, rMidFracH: 0.05, rOuterFracH: 0.08, outerWeight: 0.60, midWeight: 0.40, refContrast: 0, refInnerLuma: 0.2232, refMidLuma: 0.4362, refOuterLuma: 0.4798, targetContrast: 0.42 },
    patchLuma: [
      -0.4920, -0.4920, -0.9848,  3.3150,  2.7095,  2.4536,  0.1419,  0.1419,  0.1419,  0.1419,  0.1419,  0.1419,
      -0.4920, -0.4920, -0.9848,  3.3150,  2.7095,  2.4536,  0.1419,  0.1419,  0.1419,  0.1419,  0.1419,  0.1419,
      -0.7981, -0.7981, -0.4682,  3.1236,  1.9398,  1.9369, -0.0325, -0.0325, -0.0325, -0.0325, -0.0325, -0.0325,
      -0.6938, -0.6938, -0.7791,  1.3288, -1.0426, -0.2975,  0.2184,  0.2184,  0.2184,  0.2184,  0.2184,  0.2184,
      -0.7321, -0.7321, -0.7217,  3.4375,  3.0714,  0.9463,  0.0289,  0.0289,  0.0289,  0.0289,  0.0289,  0.0289,
      -0.6747, -0.6747, -0.6834, -0.6421, -0.7173, -0.8524, -0.7512, -0.7512, -0.7512, -0.7512, -0.7512, -0.7512,
      -0.7321, -0.7321, -0.6834, -0.2977,  1.5406,  1.0802, -0.4538, -0.4538, -0.4538, -0.4538, -0.4538, -0.4538,
      -0.7321, -0.7321, -0.6834, -0.2977,  1.5406,  1.0802, -0.4538, -0.4538, -0.4538, -0.4538, -0.4538, -0.4538,
      -0.7321, -0.7321, -0.6834, -0.2977,  1.5406,  1.0802, -0.4538, -0.4538, -0.4538, -0.4538, -0.4538, -0.4538,
      -0.7321, -0.7321, -0.6834, -0.2977,  1.5406,  1.0802, -0.4538, -0.4538, -0.4538, -0.4538, -0.4538, -0.4538,
      -0.7321, -0.7321, -0.6834, -0.2977,  1.5406,  1.0802, -0.4538, -0.4538, -0.4538, -0.4538, -0.4538, -0.4538,
      -0.7321, -0.7321, -0.6834, -0.2977,  1.5406,  1.0802, -0.4538, -0.4538, -0.4538, -0.4538, -0.4538, -0.4538,
    ],
  };

  // Dynamic 8-icon vs 9-icon left rail layout discriminators (verified 1.000 vs 0.000/0.397 across all live frames!):
  // - 9-icon rail (`📖 故事` active): has pink story bar at `[0.001, 0.150, 0.020, 0.220]` (1.00 vs 0.00) AND 9th `🍴` icon at `[0.010, 0.518, 0.044, 0.572]` (1.00 vs 0.397)!
  // - 8-icon rail (`📖 故事` absent): both drop below threshold so `🚗 載具` is matched at slot 4 (`MAP_CAT5_8ICON_SLOT4_SIG`) instead of slot 5 (`🔫`)!
  const RAIL_9ICON_PINK_STORY_BAR_SIG = {
    id: "rail_9icon_pink_story_bar_v1",
    roi: [0.001, 0.150, 0.020, 0.220],
    chromaTint: { minLuma: 0.25, minRG: 35.0, minBG: 5.0, hotRedMinLuma: 0.25, hotRedMinR: 145.0, hotRedMinRG: 35.0, targetRatio: 0.06 },
    radialContrast: { rCoreFracH: 0.010, rMidFracH: 0.018, rOuterFracH: 0.026, outerWeight: 0.6, midWeight: 0.4, targetContrast: 0.2 },
    weights: { chromaTint: 1.0, brightCore: 0.0, radialContrast: 0.0, patchNCC: 0.0 },
    gateBase: 1.0,
  };
  const RAIL_9ICON_BOTTOM_FORK_SIG = {
    id: "rail_9icon_bottom_fork_v1",
    roi: [0.010, 0.518, 0.044, 0.572],
    brightCoreThreshold: 0.65,
    brightCoreTarget: 0.12,
    radialContrast: { rCoreFracH: 0.010, rMidFracH: 0.016, rOuterFracH: 0.024, outerWeight: 0.6, midWeight: 0.4, targetContrast: 0.2 },
    weights: { brightCore: 1.0, chromaTint: 0.0, radialContrast: 0.0, patchNCC: 0.0 },
    gateBase: 1.0,
  };

  // Expanded Category Panel Self-Healing Discriminators (100% order-independent fallback after `dpad_right`!):
  // - `載具`: `PANEL_LOWER_ITEMS_SIG = 1.000` (投放點/運輸 at y=0.45..0.72) AND `PANEL_EXPLORE_BOTTOM_SIG = 0.000`!
  // - `武裝國度` (1 row BELOW `載具`): `PANEL_LOWER_ITEMS_SIG = 0.000` (only 5 items!) -> `dpad_left -> dpad_up -> dpad_right`!
  // - `探索` (1 row ABOVE `載具`): `PANEL_LOWER_ITEMS_SIG = 1.000` AND `PANEL_EXPLORE_BOTTOM_SIG = 1.000` (特殊地點 at y=0.81..0.88) -> `dpad_left -> dpad_down -> dpad_right`!
  const PANEL_LOWER_ITEMS_SIG = {
    id: "panel_lower_items_v1",
    roi: [0.050, 0.450, 0.220, 0.720],
    brightCoreThreshold: 0.65,
    brightCoreTarget: 0.12,
    radialContrast: { rCoreFracH: 0.015, rMidFracH: 0.025, rOuterFracH: 0.040, outerWeight: 0.6, midWeight: 0.4, targetContrast: 0.2 },
    weights: { brightCore: 1.0, chromaTint: 0.0, radialContrast: 0.0, patchNCC: 0.0 },
    gateBase: 1.0,
  };
  const PANEL_EXPLORE_BOTTOM_SIG = {
    id: "panel_explore_bottom_v1",
    roi: [0.045, 0.810, 0.175, 0.875],
    brightCoreThreshold: 0.65,
    brightCoreTarget: 0.12,
    radialContrast: { rCoreFracH: 0.012, rMidFracH: 0.020, rOuterFracH: 0.032, outerWeight: 0.6, midWeight: 0.4, targetContrast: 0.2 },
    weights: { brightCore: 1.0, chromaTint: 0.0, radialContrast: 0.0, patchNCC: 0.0 },
    gateBase: 1.0,
  };

  // Order-Independent Multi-Row `給點顏色噴漆店` 7-Character Tail Detector (`x = [0.150, 0.208]`):
  // Inside `載具`, `給點顏色噴漆店` (7 chars) is the ONLY item whose text extends across `x = 0.150..0.208`
  // (`br = 0.444 -> score = 1.000` when unselected, vs `0.000` on 4-char `改裝商店`, 3-char `加油站`, 4-char `洗車中心`, 3-char `充電站`!).
  const PAYNSPRAY_7CHAR_TAIL_BASE_SIG = {
    id: "paynspray_7char_tail_v1",
    brightCoreThreshold: 0.55,
    brightCoreTarget: 0.15,
    radialContrast: { rCoreFracH: 0.008, rMidFracH: 0.012, rOuterFracH: 0.018, outerWeight: 0.6, midWeight: 0.4, targetContrast: 0.2 },
    weights: { brightCore: 1.0, chromaTint: 0.0, radialContrast: 0.0, patchNCC: 0.0 },
    gateBase: 1.0,
  };

  // Pure-luma highlight-bar probes (>=5% width & height so V3MinimalCPUFeatureMatcher never clamps ROI)
  // for bidirectional closed-loop D-pad servoing on BOTH the 9-icon rail and the `載具` item list (Row 1 = `給點顏色噴漆店`):
  const MAP_RAIL_ABOVE_CAT5_SIG = {
    id: "map_rail_above_cat5_probe_v1",
    roi: [0.006, 0.125, 0.056, 0.365],
    brightCoreThreshold: 0.75,
    brightCoreTarget: 0.16,
    weights: { brightCore: 1.0, chromaTint: 0.0, radialContrast: 0.0, patchNCC: 0.0 },
    gateBase: 0.0,
  };
  const MAP_RAIL_BELOW_CAT5_SIG = {
    id: "map_rail_below_cat5_probe_v1",
    roi: [0.006, 0.436, 0.056, 0.580],
    brightCoreThreshold: 0.75,
    brightCoreTarget: 0.22,
    weights: { brightCore: 1.0, chromaTint: 0.0, radialContrast: 0.0, patchNCC: 0.0 },
    gateBase: 0.0,
  };
  const MAP_ITEM_ROW0_SIG = {
    id: "map_item_row0_probe_v1",
    roi: [0.180, 0.102, 0.260, 0.158],
    brightCoreThreshold: 0.72,
    brightCoreTarget: 0.38,
    weights: { brightCore: 1.0, chromaTint: 0.0, radialContrast: 0.0, patchNCC: 0.0 },
    gateBase: 0.0,
  };
  const MAP_ITEM_ROW1_PAYNSPRAY_SIG = {
    id: "map_item_row1_paynspray_probe_v1",
    roi: [0.180, 0.162, 0.260, 0.218],
    brightCoreThreshold: 0.72,
    brightCoreTarget: 0.38,
    weights: { brightCore: 1.0, chromaTint: 0.0, radialContrast: 0.0, patchNCC: 0.0 },
    gateBase: 0.0,
  };
  const MAP_ITEM_ROW2_SIG = {
    id: "map_item_row2_probe_v1",
    roi: [0.180, 0.222, 0.260, 0.278],
    brightCoreThreshold: 0.72,
    brightCoreTarget: 0.38,
    weights: { brightCore: 1.0, chromaTint: 0.0, radialContrast: 0.0, patchNCC: 0.0 },
    gateBase: 0.0,
  };
  const MAP_ITEM_ROW3PLUS_SIG = {
    id: "map_item_row3plus_probe_v1",
    roi: [0.180, 0.280, 0.260, 0.370],
    brightCoreThreshold: 0.72,
    brightCoreTarget: 0.28,
    weights: { brightCore: 1.0, chromaTint: 0.0, radialContrast: 0.0, patchNCC: 0.0 },
    gateBase: 0.0,
  };

  // Bottom-Right Map Action Prompt Discriminators (`移除目的地 ✕` vs `設定目的地 ✕`):
  // Audited across all 260 real 1080p + 180p frames on disk (daytime, nighttime, dark shadow, green marsh, bright highway):
  // - `移`'s thick solid `禾` vertical stem (`[0.857, 0.879, 0.871, 0.909]`) + `除`'s `余` vertical stem (`[0.883, 0.880, 0.895, 0.908]`)
  //   achieve AUC = 1.0000 (`joint = Math.min(yi, chu)` = `0.5304..0.8971` on 11/11 `移除目的地 ✕` frames vs `<= 0.2474` on all 249 non-`移除` frames,
  //   and `<= 0.1156` on `設定目的地 ✕`!).
  // Guarantees:
  //   (a) Idempotency: if `移除目的地 ✕` is ALREADY active BEFORE `cross`, skip `cross` so we NEVER toggle an active Pay 'n' Spray waypoint OFF!
  //   (b) 1-Star Police Red Minimap Immunity: if `移除目的地 ✕` matches AFTER `cross`, confirm `verifiedOnMap = true` on Attempt 1 even when
  //       a 1-star wanted red minimap flash temporarily hides the gameplay cyan route (`obs.gpsDetected === false`).
  const MAP_REMOVE_DEST_YI_SIG = {
    id: "map_remove_dest_yi_v1",
    roi: [0.857, 0.879, 0.871, 0.909],
    defaultRoi: [0.857, 0.879, 0.871, 0.909],
    brightCoreThreshold: 0.84,
    brightCoreTarget: 0.25,
    gateBase: 0.20,
    weights: { brightCore: 0.65, radialContrast: 0.35, patchNCC: 0.0, chromaTint: 0.0 },
    radialContrast: {
      rCoreFracH: 0.006,
      rMidFracH: 0.010,
      rOuterFracH: 0.016,
      outerWeight: 0.70,
      midWeight: 0.30,
      targetContrast: 0.22,
    },
  };
  const MAP_REMOVE_DEST_CHU_SIG = {
    id: "map_remove_dest_chu_v1",
    roi: [0.883, 0.880, 0.895, 0.908],
    defaultRoi: [0.883, 0.880, 0.895, 0.908],
    brightCoreThreshold: 0.84,
    brightCoreTarget: 0.25,
    gateBase: 0.20,
    weights: { brightCore: 0.65, radialContrast: 0.35, patchNCC: 0.0, chromaTint: 0.0 },
    radialContrast: {
      rCoreFracH: 0.006,
      rMidFracH: 0.010,
      rOuterFracH: 0.016,
      outerWeight: 0.70,
      midWeight: 0.30,
      targetContrast: 0.22,
    },
  };

  function matchCvSig(ctx, sig) {
    if (!ctx || !ctx.cv || typeof ctx.cv.match !== "function" || !sig) return 0.0;
    try {
      const sc = Number(ctx.cv.match(sig.roi || sig.defaultRoi, sig));
      return Number.isFinite(sc) ? sc : 0.0;
    } catch (err) {
      rethrowIfFatalWatchdog(err);
      return 0.0;
    }
  }

  const PAUSE_VI_PINK_LOGO_SIG = {
    id: "pause_vi_pink_logo_v1",
    roi: [0.012, 0.030, 0.092, 0.145],
    defaultRoi: [0.012, 0.030, 0.092, 0.145],
    chromaTint: {
      minLuma: 0.25,
      minRG: 35.0,
      minBG: 8.0,
      hotRedMinLuma: 0.25,
      hotRedMinR: 150.0,
      hotRedMinRG: 40.0,
      targetRatio: 0.05,
    },
    radialContrast: { rCoreFracH: 0.012, rMidFracH: 0.022, rOuterFracH: 0.035, outerWeight: 0.6, midWeight: 0.4, targetContrast: 0.2 },
    weights: { chromaTint: 1.0, brightCore: 0.0, radialContrast: 0.0, patchNCC: 0.0 },
    gateBase: 1.0,
  };

  function isPauseLogoVisible(ctx, probeBaseline) {
    const sc = matchCvSig(ctx, PAUSE_VI_PINK_LOGO_SIG);
    const pb = probeBaseline !== undefined ? probeBaseline : 0.0;
    return sc >= 0.55 && Math.abs(sc - pb) > 0.15;
  }

  function isPauseOrMapUiVisible(ctx) {
    if (!ctx) return false;
    const C_p = globalThis.__FSM_DRIVING_CORE__;
    if (C_p && typeof C_p.detectPayNSprayShopOcr === "function") {
      const pShopOcr = C_p.detectPayNSprayShopOcr(ctx.obs);
      // v107-sell-menu-calibrated (#936 Bug #4): NEVER mis-flag dark Pay 'n' Spray shop header as Pause Menu!
      if (pShopOcr && pShopOcr.strongShopMenu) return false;
      // v190 (#1620/#1621 E221 c10@2866..3029): Ignore stale 1Hz Pause OCR (`攝影工坊 | ◎商店`) once car is
      // actively rolling in live driving (`s1 === "in_vehicle"` & moving, ZERO `儲存遊戲`, ZERO VI logo)!
      const staleMovingPauseOcr = Boolean(
        ctx.obs &&
        ctx.obs.s1 === "in_vehicle" &&
        ((Number(ctx.obs.minimapDiff) || 0) >= 1.5 || (Number(ctx.obs.egoSpeed) || 0) >= 0.12) &&
        !(pShopOcr && pShopOcr.text && String(pShopOcr.text).indexOf("儲存遊戲") >= 0) &&
        !isPauseLogoVisible(ctx, matchCvSig(ctx, BLIND_MATCHER_PROBE_MISSION_SIG))
      );
      // Pause/Settings/Save OCR (`儲存遊戲`/`控制模式`/`陸上/水上載具`/`攝影工坊`/`協助`/`商店`) is ALWAYS Pause/Map UI!
      if (pShopOcr && pShopOcr.pauseOrSettingsUi && !staleMovingPauseOcr) return true;
    }
    const pb = matchCvSig(ctx, BLIND_MATCHER_PROBE_MISSION_SIG);
    if (isPauseLogoVisible(ctx, pb)) return true;
    const pRow = matchCvSig(ctx, PAUSE_MENU_MAP_ROW_SIG);
    if (pRow >= 0.52 && Math.abs(pRow - pb) > 0.15) return true;
    const cRail = matchCat5RailSig(ctx, pb);
    if (cRail >= 0.52 && Math.abs(cRail - pb) > 0.15) return true;
    if (typeof globalThis.identifyVisibleMenuState === "function") {
      try {
        const vis = globalThis.identifyVisibleMenuState(ctx);
        if (vis && vis.forbiddenSaveVisible === true) {
          return true;
        }
        const visScore = vis
          ? (Number.isFinite(Number(vis.activeScore)) ? Number(vis.activeScore) : Number(vis.confidence))
          : 0;
        const hasValidMatch = (Number.isFinite(visScore) && visScore >= 0.55) || (vis && Number(vis.highlightedSlot) >= 0);
        if (
          vis &&
          hasValidMatch &&
          (vis.screen === "pause_menu" ||
            vis.screen === "pause_game_submenu" ||
            vis.screen === "pause_game_submenu_danger" ||
            vis.screen === "map_collapsed_rail" ||
            vis.screen === "map_expanded_list" ||
            vis.screen === "map_rail" ||
            vis.screen === "map_submenu")
        ) {
          return true;
        }
      } catch (err) {
        rethrowIfFatalWatchdog(err);
      }
    }
    return false;
  }

  function matchMapRemoveDestScore(ctx, probeBaseline) {
    const yiSc = matchCvSig(ctx, MAP_REMOVE_DEST_YI_SIG);
    const chuSc = matchCvSig(ctx, MAP_REMOVE_DEST_CHU_SIG);
    const joint = Math.min(yiSc, chuSc);
    const pb = probeBaseline !== undefined ? probeBaseline : 0.0;
    if (Math.abs(joint - pb) <= 0.15) return 0.0;
    return joint;
  }

  function isMapRemoveDestPromptActive(ctx, probeBaseline, thresh) {
    const th = thresh !== undefined ? Number(thresh) : 0.45;
    return matchMapRemoveDestScore(ctx, probeBaseline) >= th;
  }

  function detectRailLayoutMode(ctx, probeBaseline) {
    const pinkSc = matchCvSig(ctx, RAIL_9ICON_PINK_STORY_BAR_SIG);
    const forkSc = matchCvSig(ctx, RAIL_9ICON_BOTTOM_FORK_SIG);
    const pb = probeBaseline !== undefined ? probeBaseline : 0.0;
    const hasLayoutSignal = Math.abs(Math.max(pinkSc, forkSc) - pb) > 0.15 && (pinkSc > 0.05 || forkSc > 0.15);
    if (!hasLayoutSignal) return "unknown"; // synthetic unit test mock -> allow any Cat5 sig
    return (pinkSc >= 0.55 || forkSc >= 0.65) ? "9icon" : "8icon";
  }

  function matchCat5RailSig(ctx, probeBaseline) {
    const mode = detectRailLayoutMode(ctx, probeBaseline);
    if (mode === "8icon") {
      return matchCvSig(ctx, MAP_CAT5_8ICON_SLOT4_SIG);
    }
    if (mode === "9icon") {
      return Math.max(matchCvSig(ctx, MAP_CAT5_VEHICLES_RAIL_SIG), matchCvSig(ctx, MAP_CAT5_COLLAPSED_RAIL_SIG));
    }
    return Math.max(
      matchCvSig(ctx, MAP_CAT5_VEHICLES_RAIL_SIG),
      matchCvSig(ctx, MAP_CAT5_COLLAPSED_RAIL_SIG),
      matchCvSig(ctx, MAP_CAT5_8ICON_SLOT4_SIG)
    );
  }

  function matchPayNSprayTailAtRow(ctx, rowIdx) {
    const y0 = 0.104 + rowIdx * 0.058;
    const sig = Object.assign({}, PAYNSPRAY_7CHAR_TAIL_BASE_SIG, {
      id: "paynspray_7char_tail_r" + rowIdx,
      roi: [0.150, y0, 0.208, y0 + 0.052],
    });
    return matchCvSig(ctx, sig);
  }

  function isMapOrPauseObs(obs) {
    const s1 = obs ? String(obs.s1 || obs.s1State || "") : "";
    return s1 === "menu" || s1 === "map";
  }

  /**
   * Closed-Loop Verified Zero-VLM GPS Waypoint Skill for the nearest `給點顏色噴漆店` (Pay 'n' Spray).
   * - Skips opening the map when a purple GPS route is already visible (`gpsDetected` or `minimapGpsConf >= 0.30`).
   * - In closed-loop live environments (where `s1` transitions, `cv.match`, or GPS sensors are active):
   *   1) Verifies Pause/Map actually opened (retrying `options` / `touchpad` if swallowed while coasting).
   *   2) Uses 0.17ms `MAP_CAT5_VEHICLES_RAIL_SIG` (`cv.match >= 0.56`) to stop on `🚗 載具` whether the rail
   *      starts on `▲ 個人` (5 downs), `📖 故事` (4 downs), or wraps around from a remembered category!
   *   3) Enters `載具` -> `給點顏色噴漆店` -> `#1` nearest branch -> `cross` (`設定目的地`) -> exits map cleanly.
   *   4) Verifies post-exit purple GPS route (`gpsDetected === true || minimapGpsConf >= 0.30`) within 1.3s,
   *      retrying up to `maxWaypointRetries` (bounded under 24s total to obey GF K2 30s zero-motion guard).
   * - Preserves deterministic 11-step fallback when invoked in bare open-loop unit tests (`cv.match === 0` and no GPS fields).
   */
  // Pit Stop 43 (#652) + Pit Stop 121 (#981 v114) + Pit Stop 137 (#1028 v123-pit137 E137 c02..c05 night water!):
  // Hard-veto opening Pause Map / `set_paynspray_waypoint` whenever swimming (`s1 === "in_water"`, `is_in_water`,
  // `潛水`/`上浮`/`游泳`/`dive`/`surface` OCR, `waterFrac >= 0.18`, `isInWaterNow`), OR surrounded by water on
  // `minimapGeo` (`wA + wL + wR >= 1.35 && landConf >= 0.50 && roadAhead < 0.30` — immune to pitch-black night water!),
  // OR within the post-water-exit window (`__FSM_RECENT_WATER_EXIT_REMAIN_SEC__ > 0`) before stealing a sedan!
  function isInWaterForMapVeto(obs, ctx, opts) {
    if (!obs || typeof obs !== "object") return false;
    if (obs.s1 === "in_water") return true;
    if (Array.isArray(obs.s1ActiveStates) && obs.s1ActiveStates.indexOf("is_in_water") >= 0) return true;
    if (obs.waterFrac !== undefined && obs.waterFrac !== null && Number.isFinite(Number(obs.waterFrac)) && Number(obs.waterFrac) >= 0.18) {
      return true;
    }
    const mgW = (obs.minimapGeo && typeof obs.minimapGeo === "object") ? obs.minimapGeo : null;
    if (mgW) {
      const wConf = Number(mgW.landConf) || 0;
      const wSum = (Number(mgW.waterAhead) || 0) + (Number(mgW.waterLeft) || 0) + (Number(mgW.waterRight) || 0);
      const wRoad = Number(mgW.roadAhead) || 0;
      if (wConf >= 0.50 && wSum >= 1.35 && wRoad < 0.30) {
        return true;
      }
    }
    const confirmedSedanNow = Boolean(opts && opts.confirmedStolenSedan);
    const forceNowW = Boolean(opts && opts.force);
    if (
      !confirmedSedanNow &&
      Number.isFinite(globalThis.__FSM_RECENT_WATER_EXIT_REMAIN_SEC__) &&
      globalThis.__FSM_RECENT_WATER_EXIT_REMAIN_SEC__ > 0
    ) {
      return true;
    }
    // v149-pit176 (#1201/#1202 E176 c05 f=2420..2495 waterfront cafe post-swim false Map open!):
    // During the 35s post-swim waterfront guard without a newly stolen car (`!force && !confirmedSedanNow && gps < 0.25`),
    // hard-veto Pause Map so waterfront cafe leather sofas flickering `s1="in_vehicle"` NEVER trap Jason in Map!
    if (
      !confirmedSedanNow &&
      !forceNowW &&
      Number.isFinite(globalThis.__POST_SWIM_WATERFRONT_GUARD_SEC__) &&
      globalThis.__POST_SWIM_WATERFRONT_GUARD_SEC__ > 0 &&
      (Number(obs.minimapGpsConf) || 0) < 0.25
    ) {
      return true;
    }
    // v193 (E224 c13@1773..1779 mid-swim Pause Map open during 4-frame 1Hz OCR dropout!):
    // Bridge brief 1Hz OCR gaps after seeing `潛水` OCR whenever no driving GPS or confirmed egoCar is present!
    if (
      Number.isFinite(globalThis.__RECENT_SWIM_OCR_SEC__) &&
      globalThis.__RECENT_SWIM_OCR_SEC__ > 0 &&
      (Number(obs.minimapGpsConf) || 0) < 0.35 &&
      !(obs.traffic && obs.traffic.egoCarVisible === true && (Number(obs.traffic.egoCarCoverage) || 0) >= 0.35)
    ) {
      return true;
    }
    const flds = [obs.v3LiveOCRSample, obs.ocrText, obs.hudText];
    for (let i = 0; i < flds.length; i++) {
      const v = flds[i];
      if (!v) continue;
      const txt = Array.isArray(v) ? v.join(" ") : String(v);
      const compact = txt.replace(/\s+/g, "");
      const low = txt.toLowerCase();
      if (
        compact.indexOf("潛水") >= 0 ||
        compact.indexOf("浮上") >= 0 ||
        compact.indexOf("上浮") >= 0 ||
        compact.indexOf("游泳") >= 0 ||
        low.indexOf("dive") >= 0 ||
        low.indexOf("surface") >= 0
      ) {
        return true;
      }
    }
    const S_wp = globalThis.__FSM_SURVIVAL_SF__;
    if (S_wp && typeof S_wp.isInWaterNow === "function" && S_wp.isInWaterNow(obs, ctx)) return true;
    return false;
  }

  function* set_paynspray_waypoint(ctx, cfg) {
    if (cfg && cfg.__warmupOnly === true) return { ok: true, warmup: true };
    const c = cfg && typeof cfg === "object" ? cfg : {};
    const liveOv = getLiveMissionParams();
    const globalShadow =
      typeof globalThis.isGlobalShadowMode === "function"
        ? globalThis.isGlobalShadowMode(c)
        : !!(c.allOff || c.dryRun || c.mode === "shadow" || c.mode === "off");
    if (globalShadow) {
      return { ok: false, reason: "waypoint_shadow_bypass", bypassed: true };
    }

    const checkConf = c.gpsAlreadyActiveConf !== undefined ? Number(c.gpsAlreadyActiveConf) : 0.30;
    const verifyConf = c.gpsVerifyConf !== undefined ? Number(c.gpsVerifyConf) : 0.30;
    // Pit Stop 30 (#585 c08) + v136-pit161 (#1122 E161 c02 dark-hatchback `s1="on_foot"` GPS relock!):
    // NEVER open Pause/Map while genuinely standing on foot (GTA VI hides Pay 'n' Spray!).
    // When explicitly authorized by seated driving relock (`allowSeatedCrossModal: true`) AND strong
    // cross-modal vehicle proof holds (`egoCarVisible === true && egoCarCoverage >= 0.35 && vehFrac >= 0.08`),
    // permit opening the Pause Map even if VisionV31 flickers `s1 === "on_foot"` inside a dark sedan!
    const isDoorPromptOnFootWp = function (curO) {
      const C_dp = globalThis.__FSM_DRIVING_CORE__;
      return Boolean(C_dp && typeof C_dp.isOnFootDoorPromptVisible === "function" && C_dp.isOnFootDoorPromptVisible(curO));
    };
    const isSeatedCrossModalWp = function (curO) {
      if (c.allowSeatedCrossModal !== true || !curO || isDoorPromptOnFootWp(curO)) return false;
      if (curO.s1 === "in_combat" || curO.isWanted === true || Number(curO.wantedLevel) > 0) return false;
      const wpEgoVis = Boolean(curO.traffic && curO.traffic.egoCarVisible === true);
      const wpCov = (curO.traffic && Number.isFinite(Number(curO.traffic.egoCarCoverage)))
        ? Number(curO.traffic.egoCarCoverage) : 0;
      const wpBev = (curO.bev && typeof curO.bev === "object")
        ? curO.bev
        : ((curO.bev25cm && typeof curO.bev25cm === "object") ? curO.bev25cm : null);
      const wpPitchNadir = Boolean(
        curO.s1 === "on_foot" &&
        wpBev && Number.isFinite(Number(wpBev.pitchDeg)) && Number(wpBev.pitchDeg) < -32.0 &&
        wpCov < 0.35
      );
      if (wpPitchNadir) return false;
      if (wpEgoVis && wpCov >= 0.35 && (curO.vehFrac === undefined || Number(curO.vehFrac) >= 0.08)) return true;
      // v186 (#1575 E216 c12 Giant White Coach Bus) + FSM v224/v225e (#2169/#2297 E289 c08 t=14.42s):
      // Require genuine visual car proof (`cov >= 0.20`), AND NEVER open Pause Map while dead-stopped `on_foot`
      // next to an idling car (`cov < 0.35 && gps < 0.10 && egoSpeed < 0.015 && flowMagMean < 0.004 && mmDiff < 1.2`)!
      const hasWpCov = Boolean(curO.traffic && curO.traffic.egoCarCoverage !== undefined && curO.traffic.egoCarCoverage !== null && Number.isFinite(Number(curO.traffic.egoCarCoverage)));
      const wpDeadStoppedNearIdlingCar = Boolean(
        curO.s1 === "on_foot" &&
        wpCov < 0.35 &&
        (Number(curO.minimapGpsConf) || 0) < 0.10 &&
        Number.isFinite(Number(curO.egoSpeed)) && Number(curO.egoSpeed) < 0.015 &&
        Number.isFinite(Number(curO.flowMagMean)) && Number(curO.flowMagMean) < 0.004 &&
        (!Number.isFinite(Number(curO.minimapDiff)) || Number(curO.minimapDiff) < 1.2)
      );
      if (wpDeadStoppedNearIdlingCar) return false;
      return Boolean(
        globalThis.__FSM_VEHICLE_EVER_MOVED__ === true &&
        (hasWpCov ? wpCov >= 0.20 : wpEgoVis)
      );
    };
    const dtWpGuard = (ctx.obs && ctx.obs.dynamicTruth && typeof ctx.obs.dynamicTruth === "object") ? ctx.obs.dynamicTruth : null;
    // FSM v232j (#2965 P1 #4 — E339 c05 On-Foot `topDownActive` False-Seated Opens Atlas Map Cure):
    // Hard-gate `4b` Atlas Map open on `physEngineActive || s1 === "in_vehicle"` whenever `dynamicTruth` is present —
    // NEVER open Atlas Map when `s1 === "on_foot" && !physEngineActive`!
    if (!c.allowOnFoot && dtWpGuard !== null && ctx.obs && ctx.obs.s1 === "on_foot" && dtWpGuard.physEngineActive !== true) {
      return { ok: false, reason: "skipped_on_foot_not_in_vehicle", skipped: true, elapsed: 0 };
    }
    const seatedCrossModalOk = isSeatedCrossModalWp(ctx.obs);
    const startedInVehicleWp = Boolean(
      ctx.obs && (ctx.obs.s1 === "in_vehicle" || seatedCrossModalOk)
    );
    if (!c.allowOnFoot && !seatedCrossModalOk && ctx.obs && ctx.obs.s1 === "on_foot") {
      return { ok: false, reason: "skipped_on_foot_not_in_vehicle", skipped: true, elapsed: 0 };
    }
    // v149-pit176 (#1201/#1202) + v179-flicker-debounce-and-garage-wall-cure (#1506 E209 c09/c15/c17):
    // Refuse Pause Map on uncorroborated `s1 === "in_vehicle"` flickers when `!allowOnFoot && !force && !confirmedStolenSedan
    // && !stoleThisCycle && gps < 0.25 && traffic.egoCarVisible !== true && (cov < 0.20 || vehFrac < 0.08)` — EVEN IF
    // a passing car on a night bridge pushes `vehFrac >= 0.08` (`c15 f=1405` `egoVis=false, cov=0.02, vf=0.185`)!
    const isFalseInVehCafeBlip = function (curO) {
      if (!curO || curO.s1 !== "in_vehicle") return false;
      if (c.allowOnFoot || c.force || c.confirmedStolenSedan || c.stoleThisCycle) return false;
      if ((Number(curO.minimapGpsConf) || 0) >= 0.25) return false;
      if (!curO.traffic || typeof curO.traffic !== "object") return false;
      if (curO.traffic.egoCarVisible === true) return false;
      const hasCovBlip = curO.traffic.egoCarCoverage !== undefined && curO.traffic.egoCarCoverage !== null && Number.isFinite(Number(curO.traffic.egoCarCoverage));
      const lowCovBlip = hasCovBlip && Number(curO.traffic.egoCarCoverage) < 0.30;
      const hasVfBlip = curO.vehFrac !== undefined && curO.vehFrac !== null && Number.isFinite(Number(curO.vehFrac));
      const lowVfBlip = hasVfBlip && Number(curO.vehFrac) < 0.08;
      return Boolean(lowCovBlip || lowVfBlip);
    };
    if (isFalseInVehCafeBlip(ctx.obs)) {
      return { ok: false, reason: "skipped_on_foot_not_in_vehicle", skipped: true, elapsed: 0 };
    }
    // Pit Stop 43 (#652 Fix B) + Pit Stop 121 (#981 v114) + Pit Stop 137 (#1028 v123-pit137) + v149-pit176:
    // Hard-veto Pause Map whenever `s1 === "in_water"`, `潛水` OCR, `waterFrac >= 0.18`, `minimapGeo` waterSum>=1.35, or post-swim guard!
    if (isInWaterForMapVeto(ctx.obs, ctx, { confirmedStolenSedan: Boolean(c.confirmedStolenSedan), force: Boolean(c.force) })) {
      return { ok: false, reason: "skipped_in_water_not_in_vehicle", skipped: true, elapsed: 0 };
    }
    // Pit Stop 73 (#801 Epoch 73 c08 NPC pullout -> unintended Map re-open) + FSM v230s (#2693 P0 #2b — E320 c03..c05 4.5-min GPS-blind cure!):
    // Require genuine `minimapGpsConf >= Math.max(0.35, effAlreadyConf)` for `route.active` (NEVER hardcoded `0.15`!)
    // AND when live `obs.route` explicitly reports `destInMinimap === false`, require `>= 0.35` so low-conf `0.20..0.25`
    // ambient minimap cyan noise NEVER skips `set_paynspray_waypoint` via `gps_already_active`!
    const effAlreadyConf = c.gpsAlreadyActiveConf !== undefined ? checkConf : 0.18;
    const pCarSpoofSkipMap = isPersonalCarSpoofingGpsMission(ctx.obs);
    const hasExplicitNoDestRoute = Boolean(ctx.obs && ctx.obs.route && typeof ctx.obs.route === "object" && ctx.obs.route.destInMinimap === false);
    const liveSkipConf = hasExplicitNoDestRoute ? Math.max(0.35, effAlreadyConf) : effAlreadyConf;
    const routeActiveGps = Boolean(
      !pCarSpoofSkipMap &&
      ctx.obs && ctx.obs.route && ctx.obs.route.active === true &&
      Number(ctx.obs.minimapGpsConf || 0) >= Math.max(0.35, effAlreadyConf)
    );
    if (!c.force && !pCarSpoofSkipMap && (hasActiveGpsRoute(ctx.obs, liveSkipConf) || routeActiveGps)) {
      return { ok: true, reason: "gps_already_active", skipped: true, verifiedGps: true, elapsed: 0 };
    }

    // Pit Stop 52 (#694 Fix #2 — Epoch 52 c06 opening Map at egoSpeed=0.34 on waterfront bridge):
    // When cruising fast in a vehicle (`egoSpeed > 0.28`), apply a clean 0.40s straight preventive brake/coast
    // (`stage: "driving"`, `l2: 0.45, lx: 0, r2: 0`) BEFORE pressing `options` so the car doesn't careen off a bridge!
    if (ctx.obs && ctx.obs.s1 === "in_vehicle" && Number(ctx.obs.egoSpeed) > 0.28) {
      const preBrakeDt = makeMissionDtTracker();
      let pb = 0;
      while (pb < 0.40 && ctx.obs && ctx.obs.s1 === "in_vehicle") {
        yield { lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0.45, buttons: [], stage: "driving", tag: "pos:pre_map_speed_brake" };
        pb += preBrakeDt(ctx.obs);
      }
      // v149-pit176 (#1201/#1202 E176 c05 f=2443->2444!): Re-verify seated/water state AFTER pre_map_speed_brake!
      // If `s1` already dropped back to `"on_foot"` or `"in_water"` during braking, abort immediately WITHOUT pressing `options`!
      const seatedCrossModalPostPb = isSeatedCrossModalWp(ctx.obs);
      if (!c.allowOnFoot && !seatedCrossModalPostPb && ctx.obs && ctx.obs.s1 === "on_foot") {
        return { ok: false, reason: "skipped_on_foot_not_in_vehicle", skipped: true, elapsed: pb };
      }
      if (isFalseInVehCafeBlip(ctx.obs)) {
        return { ok: false, reason: "skipped_on_foot_not_in_vehicle", skipped: true, elapsed: pb };
      }
      if (isInWaterForMapVeto(ctx.obs, ctx, { confirmedStolenSedan: Boolean(c.confirmedStolenSedan), force: Boolean(c.force) })) {
        return { ok: false, reason: "skipped_in_water_not_in_vehicle", skipped: true, elapsed: pb };
      }
    }

    // FSM v232v (#3153) + FSM v232y (#3184 P0 #2 — Shared Atlas + Non-Atlas Distant Pay 'n' Spray Helpers):
    // Hoist distant-shop configuration & right-hand card OCR helpers above `if (useAtlas)` so BOTH Atlas and
    // Non-Atlas closed-loop `set_paynspray_waypoint` paths wait for the right-hand detail card (`出售價值`/`有興趣`/
    // header) and NEVER confirm Row 0 (`巴爾塞羅`) when `minSellShopDistM >= 1000` (or `minBranchIndex >= 1`)!
    const C_mc = globalThis.__FSM_DRIVING_CORE__;
    const minSellShopDistM = (c.minSellShopDistM !== undefined && Number.isFinite(Number(c.minSellShopDistM)))
      ? Math.max(0.0, Number(c.minSellShopDistM))
      : 0.0;
    const minBranchIndexCfg = (c.minBranchIndex !== undefined && Number.isFinite(Number(c.minBranchIndex)))
      ? Math.max(0, Math.min(5, Math.floor(Number(c.minBranchIndex))))
      : 0;
    const skipBranchNamesArr = Array.isArray(c.skipBranchNames) ? c.skipBranchNames : [];
    const skipBranchNamesMap = {};
    for (let sbi = 0; sbi < skipBranchNamesArr.length; sbi++) {
      if (skipBranchNamesArr[sbi]) skipBranchNamesMap[String(skipBranchNamesArr[sbi]).trim()] = true;
    }
    const minSellBranchMiles = (c.minSellBranchMiles !== undefined && Number.isFinite(Number(c.minSellBranchMiles)))
      ? Math.max(0.0, Number(c.minSellBranchMiles))
      : (minSellShopDistM > 0
        ? (minSellShopDistM / 1609.344)
        : ((C_mc && Number.isFinite(Number(C_mc.MIN_SELL_BRANCH_MILES))) ? Number(C_mc.MIN_SELL_BRANCH_MILES) : 0.0));
    const enforceMin1Km = Boolean(c.enforceMin1Km === true || minSellShopDistM >= 1000.0);
    const isParentVehicleListOcrWp = (oW) => {
      const arrW = (oW && Array.isArray(oW.v3LiveOCRSample)) ? oW.v3LiveOCRSample : [];
      if (arrW.length === 0) return false;
      const cmpW = arrW.join(" ").replace(/\s+/g, "");
      const hasSibW = cmpW.indexOf("加油站") >= 0 && (
        cmpW.indexOf("改裝商店") >= 0 || cmpW.indexOf("洗車中心") >= 0 || cmpW.indexOf("充電站") >= 0 || cmpW.indexOf("車庫") >= 0
      );
      if (!hasSibW) return false;
      return !(
        /給點顏色噴漆店[-–—:：•·・‧∙●.]/.test(cmpW) ||
        cmpW.indexOf("出售價值") >= 0 ||
        cmpW.indexOf("註冊費") >= 0 ||
        cmpW.indexOf("沒有興趣") >= 0 ||
        cmpW.indexOf("有興趣") >= 0 ||
        cmpW.indexOf("提供載具維修") >= 0
      );
    };
    const extractBranchNameCardWp = (oChk) => {
      if (!oChk || typeof oChk !== "object") return null;
      const lines = [];
      if (Array.isArray(oChk.v3LiveOCRSample) && oChk.v3LiveOCRSample.length > 0) {
        for (let i = 0; i < oChk.v3LiveOCRSample.length; i++) {
          if (oChk.v3LiveOCRSample[i] !== null && oChk.v3LiveOCRSample[i] !== undefined) {
            lines.push(String(oChk.v3LiveOCRSample[i]));
          }
        }
      } else {
        const flds = [oChk.ocrText, oChk.hudText];
        for (let fi = 0; fi < flds.length; fi++) {
          if (!flds[fi]) continue;
          const parts = String(flds[fi]).split(/[\r\n|]+/);
          for (let pi = 0; pi < parts.length; pi++) {
            if (parts[pi]) lines.push(parts[pi]);
          }
        }
      }
      for (let li = 0; li < lines.length; li++) {
        const rawLine = String(lines[li]).trim();
        if (!rawLine) continue;
        const cmpLine = rawLine.replace(/\s+/g, "");
        // FSM v232v R2 (#3155 P1 #1 — Verbatim E357 f=853 bullet-card + left-rail guard):
        // Stop strictly before left-rail markers (`重新置`, `載具`, standalone `給點顏色噴漆店`)
        // and require an EXPLICIT separator (including bullets `•·・.`) so static left-rail rows
        // (`日 給點顏色噴漆店- 巴爾暑`, `給點顏色噴漆店-珍珠`) NEVER spoof the active card!
        if (
          cmpLine.indexOf("重新置") >= 0 ||
          cmpLine === "載具" ||
          /^[\d/]*載具$/.test(cmpLine) ||
          cmpLine === "給點顏色噴漆店" ||
          /^[\W\dA-Za-z日口回]?給點顏色噴漆店$/.test(cmpLine)
        ) {
          break;
        }
        const mCard = rawLine.match(/給點顏色噴漆店\s*[-–—:：•·・‧∙●.]+\s*([\u4e00-\u9fff]{2,5})/);
        if (mCard && mCard[1]) {
          const cand = mCard[1].trim();
          if (cand && !/給點|噴漆/.test(cand)) return cand;
        }
      }
      return null;
    };
    const hasRightHandPayNSprayCardOcrWp = (oChk) => {
      if (!oChk || typeof oChk !== "object") return false;
      if (extractBranchNameCardWp(oChk) !== null) return true;
      if (C_mc && typeof C_mc.inspectPayNSprayMapCardOcr === "function") {
        const rCard = C_mc.inspectPayNSprayMapCardOcr(oChk);
        if (rCard && rCard.hasCard) return true;
      }
      const arrH = [];
      const fldsH = [oChk.v3LiveOCRSample, oChk.ocrText, oChk.hudText];
      for (let hi = 0; hi < fldsH.length; hi++) {
        if (!fldsH[hi]) continue;
        arrH.push(Array.isArray(fldsH[hi]) ? fldsH[hi].join(" ") : String(fldsH[hi]));
      }
      if (arrH.length === 0) return false;
      const cmpH = arrH.join(" ").replace(/\s+/g, "");
      return Boolean(
        cmpH.indexOf("出售價值") >= 0 ||
        /[註注][冊册][費員買賣資]/.test(cmpH) ||
        cmpH.indexOf("沒有興趣") >= 0 ||
        /有[興具]趣/.test(cmpH) ||
        cmpH.indexOf("無載具可出售") >= 0 ||
        cmpH.indexOf("提供載具維修") >= 0 ||
        cmpH.indexOf("已登記") >= 0
      );
    };

    // Optional composable delegation to `@menu-atlas`'s 38-entry pure-CPU visual menu atlas navigator (`menu_visual_atlas.js`)
    // paired with our 260-frame AUC=1.0000 `MAP_REMOVE_DEST` idempotent `cross` & 1-star red minimap guard:
    const useAtlas = c.useMenuVisualAtlas !== undefined ? Boolean(c.useMenuVisualAtlas) : Boolean(liveOv && liveOv.useMenuVisualAtlas);
    if (useAtlas && ctx && typeof ctx.call === "function" && typeof globalThis.navigate_menu_atlas === "function") {
      const maxAtlasSec = c.maxWaypointSec !== undefined ? Number(c.maxWaypointSec) : 24.0;
      const atlasGapSec = Math.max(0.18, Number(c.waypointGapSec) || 0.65);
      // FSM v232w (#3162/#3163 E358 c08 0.07s 1.6Hz OCR phase-lag race cure!):
      // Branch-down & parent-list OCR waits must comfortably span >= 1.25s (~2x 1.6Hz OCR period)
      // while breaking immediately on `isTransitioned` once fresh OCR arrives (~0.65s).
      const branchDownSettleSec = (c.branchDownSettleSec !== undefined && Number.isFinite(Number(c.branchDownSettleSec)))
        ? Math.max(0.20, Number(c.branchDownSettleSec))
        : Math.max(atlasGapSec, 2.20);
      const atlasDt = makeMissionDtTracker();
      function* atlasWait(sec, waitOpts) {
        let t = 0;
        const wo = (waitOpts && typeof waitOpts === "object") ? waitOpts : null;
        const hasEv = Boolean(wo && typeof wo.isTransitioned === "function");
        const minW = hasEv ? Math.min(sec, Math.max(0.0, wo.minWaitSec !== undefined ? Number(wo.minWaitSec) : 0.20)) : sec;
        const stableW = hasEv ? Math.max(0.0, wo.stableSec !== undefined ? Number(wo.stableSec) : 0.08) : 0.0;
        let stableFor = 0;
        while (t < sec) {
          const t0 = (typeof Date !== "undefined" && Date.now) ? Date.now() : 0;
          yield { buttons: [], stage: "map_waypoint", tag: "pos:set_paynspray_waypoint_wait" };
          const t1 = (typeof Date !== "undefined" && Date.now) ? Date.now() : 0;
          const wallSec = (t0 > 0 && t1 >= t0) ? ((t1 - t0) / 1000.0) : 0;
          const stepW = (wallSec >= 0.06 && wallSec <= 2.5) ? wallSec : atlasDt(ctx.obs);
          t += stepW;
          if (hasEv && (t + 1e-6) >= minW) {
            let okNow = false;
            try { okNow = Boolean(wo.isTransitioned()); } catch (err) { rethrowIfFatalWatchdog(err); okNow = false; }
            if (okNow) {
              stableFor += stepW;
              if ((stableFor + 1e-6) >= stableW) break;
            } else {
              stableFor = 0;
            }
          }
        }
      }
      function* atlasTap(btns, customTag) {
        let held = 0;
        let ticks = 0;
        const obsDtNow = atlasDt(ctx.obs);
        const minTicks = obsDtNow < 0.05 ? 5 : 1;
        const tapTag = customTag ? String(customTag) : "pos:set_paynspray_waypoint";
        while (true) {
          const t0 = (typeof Date !== "undefined" && Date.now) ? Date.now() : 0;
          yield { buttons: btns, stage: "map_waypoint", tag: tapTag };
          ticks++;
          const t1 = (typeof Date !== "undefined" && Date.now) ? Date.now() : 0;
          const wallSec = (t0 > 0 && t1 >= t0) ? ((t1 - t0) / 1000.0) : 0;
          const dt = (wallSec >= 0.05 && wallSec <= 2.5) ? wallSec : atlasDt(ctx.obs);
          held += dt;
          if (ticks >= 8) break;
          if (ticks >= minTicks && (wallSec >= 0.09 || dt >= 0.09 || held >= 0.11)) break;
        }
      }

      const branchIndex = Math.max(0, Math.min(5, Math.floor(Number(c.branchIndex) || 0)));
      // FSM v224 (#2169 E286 c08): Final live on-foot guard right before opening Pause Menu via navigate_menu_atlas!
      const liveSeatedCrossOk = isSeatedCrossModalWp(ctx.obs);
      if (!c.allowOnFoot && !liveSeatedCrossOk && ctx.obs && ctx.obs.s1 === "on_foot") {
        return { ok: false, reason: "skipped_on_foot_not_in_vehicle", skipped: true, elapsed: 0 };
      }
      const cardScanOut = { confirmedSellable: false, abortOwnCar: false, abortUnsellable: false, noVehicleOnFoot: false };
      let atlasRes = yield* safeCall(ctx, "navigate_menu_atlas", {
        target: c.target || "給點顏色噴漆店",
        action: "expand",
        branchIndex: branchIndex,
        exitAfter: false,
        maxTotalSec: maxAtlasSec,
        cardScanOut: cardScanOut,
        requireSeatedOrExplicit: true,
        allowSeatedCrossModal: liveSeatedCrossOk,
        allowOnFoot: Boolean(c.allowOnFoot),
      });
      // FSM v232w (#3162/#3163 E358 c08 defense-in-depth): If `navigate_menu_atlas` reported `stayedOnParentList`
      // right before 1.6Hz OCR refreshed to the already-open Pay 'n' Spray branch sub-list, wait briefly (`<=0.85s`)
      // and recover straight into branch selection instead of mashing `circle` on top of the valid branch card!
      if (atlasRes && !atlasRes.ok && atlasRes.stayedOnParentList === true && ctx.obs && (ctx.obs.s1 === "map" || ctx.obs.s1 === "menu")) {
        if (isParentVehicleListOcrWp(ctx.obs)) {
          yield* atlasWait(0.85, {
            minWaitSec: 0.15,
            stableSec: 0.08,
            isTransitioned: function () {
              return !isParentVehicleListOcrWp(ctx.obs);
            },
          });
        }
        const hasFreshNonParentOcr = Boolean(
          ctx.obs &&
          (ctx.obs.s1 === "map" || ctx.obs.s1 === "menu") &&
          Array.isArray(ctx.obs.v3LiveOCRSample) &&
          ctx.obs.v3LiveOCRSample.length > 0 &&
          !isParentVehicleListOcrWp(ctx.obs)
        );
        if (hasFreshNonParentOcr) {
          atlasRes = Object.assign({}, atlasRes, { ok: true, recoveredFromStaleParentOcr: true });
        }
      }
      if (!atlasRes || !atlasRes.ok) {
        // v160-pit187 (#1284 E187 c04 f=960..1580 Vehicle Map Card capture before closing Map!):
        // If Map OCR explicitly displayed `已登記` (own car) -> immediately abort (100% Iron Law #2!).
        // If Map opened WHILE SEATED IN VEHICLE (`startedInVehicleWp`) and explicitly showed `出售價值 + 註冊費 + $`
        // (ZERO `已登記`/`沒有興趣`/`無載具可出售`/heavy truck) -> preserve `stolenSedanConfirmed: true`!
        const C_af = globalThis.__FSM_DRIVING_CORE__;
        const finalCardAf = (C_af && typeof C_af.inspectPayNSprayMapCardOcr === "function" && ctx.obs && ctx.obs.s1 === "map")
          ? C_af.inspectPayNSprayMapCardOcr(ctx.obs)
          : null;
        const sawOwnCarAf = Boolean(cardScanOut.abortOwnCar || (finalCardAf && finalCardAf.abortOwnCar));
        const sawNoVehAf = Boolean(cardScanOut.noVehicleOnFoot || (finalCardAf && finalCardAf.noVehicleOnFoot));
        const sawUnsellableAf = Boolean(cardScanOut.abortUnsellable || (finalCardAf && finalCardAf.abortUnsellable));
        const sawSellableCardAf = Boolean(
          startedInVehicleWp &&
          !sawOwnCarAf &&
          !sawNoVehAf &&
          !sawUnsellableAf &&
          (cardScanOut.confirmedSellable || (finalCardAf && finalCardAf.confirmedStolenSedan && (finalCardAf.vehicleMapCardSellable || finalCardAf.isPayNSprayCard)))
        );
        // Pit Stop 29: Ensure Map is closed cleanly via K6-clean `circle` taps before returning atlas failure!
        for (let mc = 0; mc < 3 && ctx.obs && (ctx.obs.s1 === "map" || ctx.obs.s1 === "menu"); mc++) {
          yield* atlasTap(["circle"]);
          yield* atlasWait(0.45);
        }
        if (sawOwnCarAf) {
          return {
            ok: false,
            reason: "mapcard_own_registered_car_abort",
            abortVehicle: true,
            ownCarProtected: true,
            atlasFailed: true,
          };
        }
        const failOut = Object.assign({}, atlasRes || { ok: false, reason: "atlas_navigation_failed" });
        if (sawSellableCardAf) {
          failOut.stolenSedanConfirmed = true;
        }
        return failOut;
      }
      if (atlasRes.reason === "waypoint_set") {
        return atlasRes;
      }

      // Pit Stop 90 (#865/#868) + Pit Stop 91 (#872 Stage-5.6.1 1.6Hz Map-Card OCR 0.95s Read Window!)
      // + v108-addendum (#945 Branch-Cooldown Skip!)
      // + v129-pit151 (#1081 Direct User Requirement — Strictly > 1.0 km / >= 0.65 mi Steal-to-Sell Distance!):
      // Inspect Pay 'n' Spray branches (sorted nearest -> farthest, up to 6 rows):
      //   1) If `distMiles < MIN_SELL_BRANCH_MILES (0.65 mi / 1.046 km)`: mark `tooClose` and step `dpad_down`
      //      to the next farther branch WITHOUT counting toward `distinctRejectedBranches >= 2` vehicle abort!
      //   2) Prefer the first interested branch (`confirmedStolenSedan` / not `noInterestBranch` / not cooldown)
      //      with `0.65 <= distMiles <= 1.65` (and still accept `distMiles > 1.65` if no closer `>= 0.65` branch exists!).
      //   3) If Row 0 has a loaded card whose OCR failed to parse distance (`distMiles === null`), step down 1 row
      //      past Row 0 (without counting as rejected!) so dense downtown steals still exceed `1.0 km`!
      //   4) Genuine `沒有興趣` / unsellable rejections STILL count toward `>= 2` vehicle abort; Red SUV & heavy trucks STILL abort immediately!
      // v173 (#1433 Direct User Directive — "策略先求有，不管要多遠，只要近的賣得掉就好"):
      // Default to NEAREST open non-cooldown Pay 'n' Spray (`minSellBranchMiles = 0.0`, `enforceMin1Km = false`),
      // while strictly keeping cooldown-clock / `沒有興趣` skips, Own Red SUV protection, and heavy-vehicle aborts!
      const isCardDecisive = (r, alreadyConfirmed) => Boolean(r && (
        r.noVehicleOnFoot ||
        r.explicitOwnText ||
        r.heavyUnsellableCard ||
        r.explicitUnsellableText ||
        r.confirmedStolenSedan ||
        (r.abortUnsellable && !(alreadyConfirmed && r.missingSellValOnFullDetailCard && !r.explicitUnsellableText))
      ));
      const extractBranchKey = (o, idx) => {
        const name = extractBranchNameCardWp(o);
        return name || ("branch_" + idx);
      };
      if (!globalThis.__PAYNSPRAY_REJECTED_BRANCHES__ || typeof globalThis.__PAYNSPRAY_REJECTED_BRANCHES__ !== "object") {
        globalThis.__PAYNSPRAY_REJECTED_BRANCHES__ = {};
      }
      let activeBranchIdx = branchIndex;
      let activeBranchName = null;
      let mapCardRes = { hasCard: false, noVehicleOnFoot: false, abortOwnCar: false, abortUnsellable: false, confirmedStolenSedan: false, distMiles: null, tooClose: false, preferredRange: false };
      let rejectedBranches = 0;
      let skippedCooldownBranch = false;
      let skippedTooCloseBranches = 0;
      let skippedUnparsedRow0 = false;
      let everConfirmedStolenSedanThisMap = Boolean(cardScanOut && cardScanOut.confirmedSellable);
      const seenBranchScanKeys = {};
      let prevBranchScanOcr = "";
      let dupBranchScanStreak = 0;
      // v157-pit184 (#1258/#1259 E184 c07 f=1267..1365 `3/12 加油站` gas-station guard):
      // `isParentVehicleListOcrWp` (defined above) detects the parent `載具` list (`加油站` + `改裝商店`/`洗車中心`/`充電站`).
      // Recover BEFORE `branchTry` so a newly expanded branch still gets full Map-Card sellability + `>=1.0 km` audit!
      // v193 (E224 c18@557..662 `故事 | 1 前往古董店 | 邀請露西亞 | 非強制` 3.76 mi Story Mission waypoint lock!):
      // Hard-veto pressing `cross` when Map Card OCR explicitly proves we navigated into Story Missions (`故事`,
      // `非強制`, `邀請露西亞`, `僅限露西亞`, `前往古董店`, `搶劫販毒`, `儲蓄未來`, `開始搶劫`, `差事`) or a
      // non-Pay'n'Spray venue list (`改裝商店`/`加油站`/`洗車中心`/`充電站`/`渡輪碼頭`/`列車站`/`武裝國度`)
      // WITHOUT any Pay 'n' Spray card text (`給點顏色噴漆店`/`噴漆店`/`出售價值`/`註冊費`/`無載具可出售`/`有興趣`)!
      const isNonPayNSprayStoryOrOtherMapCardWp = (oChk) => {
        if (!oChk || typeof oChk !== "object") return false;
        const arrO = [];
        const fldsO = [oChk.v3LiveOCRSample, oChk.ocrText, oChk.hudText];
        for (let fi = 0; fi < fldsO.length; fi++) {
          const fv = fldsO[fi];
          if (!fv) continue;
          arrO.push(Array.isArray(fv) ? fv.join(" ") : String(fv));
        }
        if (arrO.length === 0) return false;
        const rawO = arrO.join(" ");
        const cmpO = rawO.replace(/\s+/g, "");
        if (
          cmpO.indexOf("給點顏色噴漆店") >= 0 ||
          cmpO.indexOf("噴漆店") >= 0 ||
          cmpO.indexOf("出售價值") >= 0 ||
          /[註注][冊册][費員買賣資]/.test(cmpO) ||
          cmpO.indexOf("無載具可出售") >= 0 ||
          cmpO.indexOf("提供載具維修") >= 0 ||
          cmpO.indexOf("沒有興趣") >= 0 ||
          /有[興具]趣/.test(cmpO)
        ) {
          return false;
        }
        return Boolean(
          cmpO.indexOf("故事") >= 0 ||
          cmpO.indexOf("非強制") >= 0 ||
          cmpO.indexOf("邀請露西亞") >= 0 ||
          cmpO.indexOf("僅限露西亞") >= 0 ||
          cmpO.indexOf("前往古董店") >= 0 ||
          cmpO.indexOf("搶劫販毒") >= 0 ||
          cmpO.indexOf("開始搶劫") >= 0 ||
          cmpO.indexOf("儲蓄未來") >= 0 ||
          cmpO.indexOf("支援雅高") >= 0 ||
          cmpO.indexOf("取回彼特") >= 0 ||
          cmpO.indexOf("進行差事") >= 0 ||
          cmpO.indexOf("武裝國度") >= 0 ||
          cmpO.indexOf("服裝店") >= 0 ||
          cmpO.indexOf("理髮店") >= 0 ||
          /story\s*mission|optional\s*mission/i.test(rawO)
        );
      };
      if (isParentVehicleListOcrWp(ctx.obs) && ctx.obs && (ctx.obs.s1 === "map" || ctx.obs.s1 === "menu")) {
        // FSM v232w (#3162/#3163 E358 c08 0.07s 1.6Hz OCR phase-lag race cure!):
        // Poll neutrally up to 1.20s (breaking immediately once `!isParentVehicleListOcrWp(ctx.obs)`) BEFORE
        // retrying `dpad_right` or mashing `circle` so 1.6Hz stale parent OCR NEVER aborts an open branch list!
        const parentPollSec = (c.parentListPollSec !== undefined && Number.isFinite(Number(c.parentListPollSec)))
          ? Math.max(0.0, Number(c.parentListPollSec))
          : 1.20;
        if (parentPollSec > 0) {
          yield* atlasWait(parentPollSec, {
            minWaitSec: 0.15,
            stableSec: 0.08,
            isTransitioned: function () {
              return !isParentVehicleListOcrWp(ctx.obs);
            },
          });
        }
      }
      if (isParentVehicleListOcrWp(ctx.obs) && ctx.obs && (ctx.obs.s1 === "map" || ctx.obs.s1 === "menu")) {
        const cmpPre = (Array.isArray(ctx.obs.v3LiveOCRSample) ? ctx.obs.v3LiveOCRSample.join(" ") : "").replace(/\s+/g, "");
        if (cmpPre.indexOf("3/12") >= 0) {
          yield* atlasTap(["dpad_up"]);
          yield* atlasWait(0.45);
        }
        const retryParentSettleSec = Math.max(atlasGapSec, 1.20);
        for (let wr = 0; wr < 2 && isParentVehicleListOcrWp(ctx.obs) && ctx.obs && (ctx.obs.s1 === "map" || ctx.obs.s1 === "menu"); wr++) {
          yield* atlasTap(["dpad_right"]);
          yield* atlasWait(retryParentSettleSec, {
            minWaitSec: 0.18,
            stableSec: 0.08,
            isTransitioned: function () {
              return !isParentVehicleListOcrWp(ctx.obs);
            },
          });
        }
        if (isParentVehicleListOcrWp(ctx.obs)) {
          for (let mcP = 0; mcP < 4 && ctx.obs && (ctx.obs.s1 === "map" || ctx.obs.s1 === "menu"); mcP++) {
            yield* atlasTap(["circle"]);
            yield* atlasWait(0.45);
          }
          return {
            ok: false,
            reason: "map_stayed_on_vehicle_parent_list",
            stayedOnParentList: true,
            abortVehicle: false,
          };
        }
      }
      const maxBranchTries = 6;
      let lastSkippedFromNameWp = null;
      for (let branchTry = 0; branchTry < maxBranchTries; branchTry++) {
        // FSM v233b P0 #3a (#3209 E363 c09): After `set_paynspray_skip_branch` (`dpad_down`), if 1.6Hz OCR
        // still displays the previous skipped branch name (`巴爾塞羅`), wait up to 0.90s more for the new card
        // (`珍珠區`) BEFORE inspecting or running wraparound detection so `cross` NEVER locks stale Row 0!
        if (branchTry > 0 && lastSkippedFromNameWp && extractBranchNameCardWp(ctx.obs) === lastSkippedFromNameWp && ctx.obs && (ctx.obs.s1 === "map" || ctx.obs.s1 === "menu")) {
          const prevStaleWp = lastSkippedFromNameWp;
          yield* atlasWait(0.90, {
            minWaitSec: 0.12,
            stableSec: 0.08,
            isTransitioned: function () {
              const curNmWp = extractBranchNameCardWp(ctx.obs);
              return Boolean(curNmWp && curNmWp !== prevStaleWp);
            },
          });
        }
        mapCardRes = (C_mc && typeof C_mc.inspectPayNSprayMapCardOcr === "function")
          ? C_mc.inspectPayNSprayMapCardOcr(ctx.obs)
          : { hasCard: false, noVehicleOnFoot: false, explicitOwnText: false, explicitUnsellableText: false, missingSellValOnFullDetailCard: false, abortOwnCar: false, abortUnsellable: false, confirmedStolenSedan: false, distMiles: null, tooClose: false, preferredRange: false };
        // v169-pit197 (#1354 E197 c01 f=2026..2050 `$2,490` `奧北 艾尼牧斯`):
        // Keep `explicitOwnText` (`已登記`/`個人載具`/`你的載具`) INSTANT tick-0 abort (Iron Law #2!), while requiring
        // `>= 0.70s` continuous persistence before trusting implicit `!explicitOwnText && abortOwnCar` (curing delayed
        // col-2 `註冊費` / `$8,650` OCR settle!).
        const isImplicitOwnNow = (r) => Boolean(r && r.abortOwnCar && !r.explicitOwnText);
        let implicitOwnHoldSec = isImplicitOwnNow(mapCardRes) ? 0.0 : 0.0;
        const needWaitCardSettle = Boolean(
          (!isCardDecisive(mapCardRes, everConfirmedStolenSedanThisMap) || isImplicitOwnNow(mapCardRes)) &&
          c.skipMapCardWait !== true &&
          ctx.obs &&
          (ctx.obs.s1 === "map" || ctx.obs.s1 === "menu")
        );
        if (needWaitCardSettle) {
          let mcWaitT = 0;
          // v148-pit175 (#1195/#1196 E175 c01 f=2835->2857): Wait up to 1.55s ONLY when OCR has not yet settled
          // (`!isCardDecisive`), breaking immediately on tick 1 once `出售價值+註冊費` or `沒有興趣`/`已登記` settles!
          const mcWindowSec = c.mapCardOcrWaitSec !== undefined ? Math.max(0.0, Number(c.mapCardOcrWaitSec)) : 1.55;
          while (mcWaitT < mcWindowSec && ctx.obs && (ctx.obs.s1 === "map" || ctx.obs.s1 === "menu")) {
            if (isNonPayNSprayStoryOrOtherMapCardWp(ctx.obs)) break;
            const t0m = (typeof Date !== "undefined" && Date.now) ? Date.now() : 0;
            yield { buttons: [], stage: "map_waypoint", tag: "pos:menu_atlas_mapcard_ocr_read" };
            const t1m = (typeof Date !== "undefined" && Date.now) ? Date.now() : 0;
            const wallM = (t0m > 0 && t1m >= t0m) ? ((t1m - t0m) / 1000.0) : 0;
            const stepM = (wallM >= 0.06 && wallM <= 2.5) ? wallM : atlasDt(ctx.obs);
            mcWaitT += stepM;
            if (C_mc && typeof C_mc.inspectPayNSprayMapCardOcr === "function") {
              mapCardRes = C_mc.inspectPayNSprayMapCardOcr(ctx.obs);
              if (isImplicitOwnNow(mapCardRes)) {
                implicitOwnHoldSec += stepM;
                if ((implicitOwnHoldSec + 1e-6) >= 0.70) break;
              } else {
                implicitOwnHoldSec = 0;
                if (isCardDecisive(mapCardRes, everConfirmedStolenSedanThisMap)) break;
              }
            }
          }
        }
        if (mapCardRes.confirmedStolenSedan) {
          everConfirmedStolenSedanThisMap = true;
          globalThis.__PAYNSPRAY_REJECTED_BRANCHES__ = {};
          globalThis.__PAYNSPRAY_REJECTED_TOTAL__ = 0;
        }
        if (isNonPayNSprayStoryOrOtherMapCardWp(ctx.obs)) {
          break;
        }
        // Immediate hard aborts (on-foot, own Red SUV, heavy unsellable commercial vehicle) ALWAYS take priority over distance!
        const ownCarConfirmedNow = Boolean(
          mapCardRes.explicitOwnText ||
          (mapCardRes.abortOwnCar && !everConfirmedStolenSedanThisMap && (c.skipMapCardWait === true || (implicitOwnHoldSec + 1e-6) >= 0.70))
        );
        if (mapCardRes.noVehicleOnFoot || ownCarConfirmedNow || mapCardRes.heavyUnsellableCard) {
          if (ownCarConfirmedNow) mapCardRes = Object.assign({}, mapCardRes, { abortOwnCar: true });
          break;
        }
        const routeBranchCooldown = Boolean(ctx.obs && ctx.obs.route && ctx.obs.route.destOnCooldown === true);
        const branchCooldownCandidate = Boolean(mapCardRes.noInterestBranch || routeBranchCooldown);
        if (branchCooldownCandidate) {
          rejectedBranches++;
          globalThis.__PAYNSPRAY_REJECTED_TOTAL__ = (Number(globalThis.__PAYNSPRAY_REJECTED_TOTAL__) || 0) + 1;
          globalThis.__PAYNSPRAY_REJECTED_BRANCHES__[extractBranchKey(ctx.obs, activeBranchIdx)] = true;
          const distinctRejNow = Object.keys(globalThis.__PAYNSPRAY_REJECTED_BRANCHES__).length;
          if (distinctRejNow >= 2 || Number(globalThis.__PAYNSPRAY_REJECTED_TOTAL__) >= 2) {
            rejectedBranches = Math.max(rejectedBranches, distinctRejNow, Number(globalThis.__PAYNSPRAY_REJECTED_TOTAL__) || 0);
            break;
          }
          if (branchTry + 1 < maxBranchTries && ctx.obs && (ctx.obs.s1 === "map" || ctx.obs.s1 === "menu")) {
            const preSkipOcr = (Array.isArray(ctx.obs.v3LiveOCRSample) ? ctx.obs.v3LiveOCRSample.join(" ") : "").replace(/\s+/g, "");
            const preSkipName = extractBranchNameCardWp(ctx.obs);
            lastSkippedFromNameWp = preSkipName;
            skippedCooldownBranch = true;
            activeBranchIdx = (activeBranchIdx + 1) % 6;
            yield* atlasTap(["dpad_down"], "pos:set_paynspray_skip_branch");
            yield* atlasWait(branchDownSettleSec, {
              minWaitSec: 0.20,
              stableSec: 0.08,
              isTransitioned: function () {
                const curNmS = extractBranchNameCardWp(ctx.obs);
                if (preSkipName) {
                  if (curNmS && curNmS !== preSkipName) return true;
                  if (curNmS === preSkipName) return false;
                }
                const curO = (ctx.obs && Array.isArray(ctx.obs.v3LiveOCRSample) ? ctx.obs.v3LiveOCRSample.join(" ") : "").replace(/\s+/g, "");
                return Boolean(curO && preSkipOcr && curO !== preSkipOcr);
              },
            });
            continue;
          }
          break;
        }
        // Other hard unsellable text (not noInterestBranch) -> abort immediately (ignore mid-pan fade if already confirmed!)
        const hardUnsellableBranchNow = Boolean(
          mapCardRes.abortUnsellable &&
          !(everConfirmedStolenSedanThisMap && mapCardRes.missingSellValOnFullDetailCard && !mapCardRes.explicitUnsellableText)
        );
        if (hardUnsellableBranchNow) {
          break;
        }
        // v129-pit151 (#1081) + FSM v232v (#3153 Option 1 `1.0 - 2.0 km` Distant Pay 'n' Spray Selector):
        // NEVER count `tooClose` / `skipBranchNames` / `unparsedRow0` skips toward `distinctRejectedBranches`!
        // Break cleanly on wrap/duplicate branch OCR so scanning is strictly bounded (<= 6 rows).
        const curBranchOcrScan = (ctx.obs && Array.isArray(ctx.obs.v3LiveOCRSample) ? ctx.obs.v3LiveOCRSample.join(" ") : "").replace(/\s+/g, "");
        activeBranchName = extractBranchNameCardWp(ctx.obs);
        const distinctSeenWpCount = Object.keys(seenBranchScanKeys).length;
        if (branchTry > 0) {
          const staleImmediateWp = Boolean(activeBranchName && lastSkippedFromNameWp && activeBranchName === lastSkippedFromNameWp);
          if ((activeBranchName && seenBranchScanKeys[activeBranchName]) || (curBranchOcrScan && prevBranchScanOcr && curBranchOcrScan === prevBranchScanOcr)) {
            dupBranchScanStreak++;
            if ((activeBranchName && seenBranchScanKeys[activeBranchName] && (!staleImmediateWp || distinctSeenWpCount >= 2)) || dupBranchScanStreak >= 2) {
              break;
            }
          } else {
            dupBranchScanStreak = 0;
          }
        }
        if (activeBranchName) seenBranchScanKeys[activeBranchName] = true;
        prevBranchScanOcr = curBranchOcrScan;

        const parsedDist = (mapCardRes.distMiles !== undefined && mapCardRes.distMiles !== null && Number.isFinite(Number(mapCardRes.distMiles)))
          ? Number(mapCardRes.distMiles)
          : null;
        const parsedDistM = parsedDist !== null ? (parsedDist * 1609.344) : null;
        const isTooCloseNow = Boolean(
          enforceMin1Km && parsedDist !== null && (
            minSellShopDistM > 0 ? (parsedDistM < minSellShopDistM) : (parsedDist < minSellBranchMiles)
          )
        );
        const isTriedNearbyNameNow = Boolean(activeBranchName && skipBranchNamesMap[activeBranchName]);
        // FSM v232v R2 (#3155 P1 #2): Gate multi-row stepping on `activeBranchIdx < targetMinIdxNoDist && branchTry < targetMinIdxNoDist`
        // (instead of `!skippedUnparsedRow0`) so `branchIndex === 0 && minBranchIndex >= 2` cleanly steps Row 0 -> Row 1 -> Row 2!
        const targetMinIdxNoDist = Math.max(enforceMin1Km && minSellBranchMiles > 0 ? 1 : 0, minBranchIndexCfg);
        const needSkipUnparsedRow0 = Boolean(
          targetMinIdxNoDist > 0 &&
          parsedDist === null &&
          activeBranchIdx < targetMinIdxNoDist &&
          branchTry < targetMinIdxNoDist &&
          (mapCardRes.hasCard || minSellShopDistM >= 1000.0 || minBranchIndexCfg >= 1)
        );
        // FSM v233b P0 #3c (#3209 E363 c01/c02): On Rows 0..1 (`activeBranchIdx <= 1`) with `minSellShopDistM >= 1000`
        // and no explicit card distance (`parsedDist === null`), also skip known Brickell/Downtown `< 1.0 km` branches
        // (`巴爾塞羅` & `市中心`) so we lock Row 2 `珍珠區` (`1.19–1.42 km`) on the FIRST Map open!
        const isKnownCloseBrickellBranchWp = Boolean(
          enforceMin1Km &&
          minSellShopDistM >= 1000.0 &&
          parsedDist === null &&
          activeBranchIdx <= 1 &&
          activeBranchName &&
          /^(?:巴爾|市中心)/.test(activeBranchName)
        );
        if ((isTooCloseNow || needSkipUnparsedRow0 || isTriedNearbyNameNow || isKnownCloseBrickellBranchWp) && branchTry + 1 < maxBranchTries && ctx.obs && (ctx.obs.s1 === "map" || ctx.obs.s1 === "menu")) {
          const preCloseOcr = curBranchOcrScan;
          const preCloseName = activeBranchName;
          lastSkippedFromNameWp = preCloseName;
          if (isTooCloseNow || isTriedNearbyNameNow || isKnownCloseBrickellBranchWp || (needSkipUnparsedRow0 && activeBranchIdx > 0)) skippedTooCloseBranches++;
          if ((needSkipUnparsedRow0 || isKnownCloseBrickellBranchWp) && activeBranchIdx === 0) skippedUnparsedRow0 = true;
          activeBranchIdx = (activeBranchIdx + 1) % 6;
          yield* atlasTap(["dpad_down"], "pos:set_paynspray_skip_branch");
          yield* atlasWait(branchDownSettleSec, {
            minWaitSec: 0.20,
            stableSec: 0.08,
            isTransitioned: function () {
              const curNmC = extractBranchNameCardWp(ctx.obs);
              if (preCloseName) {
                if (curNmC && curNmC !== preCloseName) return true;
                if (curNmC === preCloseName) return false;
              }
              const curO = (ctx.obs && Array.isArray(ctx.obs.v3LiveOCRSample) ? ctx.obs.v3LiveOCRSample.join(" ") : "").replace(/\s+/g, "");
              return Boolean(curO && preCloseOcr && curO !== preCloseOcr);
            },
          });
          continue;
        }
        break;
      }
      const distinctRejectedCount = Object.keys(globalThis.__PAYNSPRAY_REJECTED_BRANCHES__ || {}).length;
      const totalRejectedChecks = Number(globalThis.__PAYNSPRAY_REJECTED_TOTAL__) || 0;
      const hardAbortUnsellable = Boolean(
        mapCardRes.heavyUnsellableCard ||
        rejectedBranches >= 2 ||
        distinctRejectedCount >= 2 ||
        totalRejectedChecks >= 2 ||
        (mapCardRes.abortUnsellable && !mapCardRes.noInterestBranch && !(everConfirmedStolenSedanThisMap && mapCardRes.missingSellValOnFullDetailCard && !mapCardRes.explicitUnsellableText))
      );
      const finalAbortOwnCar = Boolean(
        mapCardRes.explicitOwnText ||
        (mapCardRes.abortOwnCar && !everConfirmedStolenSedanThisMap)
      );
      if (mapCardRes.noVehicleOnFoot || finalAbortOwnCar || hardAbortUnsellable) {
        if (hardAbortUnsellable || finalAbortOwnCar) {
          globalThis.__PAYNSPRAY_REJECTED_BRANCHES__ = {};
          globalThis.__PAYNSPRAY_REJECTED_TOTAL__ = 0;
        }
        // Pit Stop 134 (#1021) + v179 (#1506 E209 c16 f=3161..3233 `$ 無載具可出售` Pause Menu leak!):
        // Close BOTH Map AND top-level Pause Menu bar (`VI | 地圖 | 遊戲 | 商店 | 設定 | 協助`, NOT stale Map Card OCR!)
        // EVEN WHEN `s1 === "loading"` or `"on_foot"` so we NEVER leave Pause Menu open behind `corridor_sf_drive`!
        const isTopPauseBarExit = (oCheck) => {
          if (!oCheck || typeof oCheck !== "object") return false;
          if (C_mc && typeof C_mc.detectSmartphoneOcr === "function" && C_mc.detectSmartphoneOcr(oCheck)) return false;
          const rawO = [oCheck.v3LiveOCRSample, oCheck.ocrText, oCheck.hudText];
          const p = [];
          for (let pi = 0; pi < rawO.length; pi++) {
            if (!rawO[pi]) continue;
            p.push(Array.isArray(rawO[pi]) ? rawO[pi].join(" ") : String(rawO[pi]));
          }
          if (p.length === 0) return false;
          const cmp = p.join(" ").replace(/\s+/g, "");
          if (cmp.indexOf("關閉選單") >= 0) return true;
          return Boolean(
            cmp.indexOf("地圖") >= 0 &&
            (cmp.indexOf("遊戲") >= 0 || cmp.indexOf("設定") >= 0 || cmp.indexOf("攝影工坊") >= 0 || cmp.indexOf("商店") >= 0 || cmp.indexOf("協助") >= 0)
          );
        };
        const isMenuOrMapExitNow = (oCheck) => Boolean(
          oCheck && (oCheck.s1 === "map" || oCheck.s1 === "menu" || isTopPauseBarExit(oCheck))
        );
        for (let mcA = 0; mcA < 8 && ctx.obs && (ctx.obs.s1 === "loading" || isMenuOrMapExitNow(ctx.obs)); mcA++) {
          if (ctx.obs.s1 === "loading" && !isTopPauseBarExit(ctx.obs)) {
            yield* atlasWait(0.35);
            continue;
          }
          let at = 0;
          while (at < 0.20 && ctx.obs && isMenuOrMapExitNow(ctx.obs)) {
            yield { buttons: ["circle"], stage: "map_waypoint", tag: "pos:mapcard_unsellable_or_own_car_abort" };
            at += atlasDt(ctx.obs);
          }
          yield* atlasWait(0.40);
        }
        if (mapCardRes.noVehicleOnFoot) {
          return {
            ok: false,
            reason: "mapcard_no_vehicle_on_foot",
            noVehicleOnFoot: true,
            abortVehicle: false,
          };
        }
        return {
          ok: false,
          reason: finalAbortOwnCar ? "mapcard_own_registered_car_abort" : "mapcard_unsellable_vehicle_abort",
          abortVehicle: true,
          ownCarProtected: finalAbortOwnCar,
          unsellableVehicle: hardAbortUnsellable,
          rejectedBranches: rejectedBranches,
        };
      }
      const stolenSedanConfirmedAtlas = Boolean(mapCardRes.confirmedStolenSedan || everConfirmedStolenSedanThisMap);

      // v193 (E224 c18@557..662): Hard-veto pressing `cross` on Story Missions (`故事 | 前往古董店 | 邀請露西亞 | 非強制`)!
      if (isNonPayNSprayStoryOrOtherMapCardWp(ctx.obs) && ctx.obs && (ctx.obs.s1 === "map" || ctx.obs.s1 === "menu")) {
        for (let mcSt = 0; mcSt < 6 && ctx.obs && (ctx.obs.s1 === "map" || ctx.obs.s1 === "menu" || ctx.obs.s1 === "loading"); mcSt++) {
          if (ctx.obs.s1 === "loading") {
            yield* atlasWait(0.35);
            continue;
          }
          let stP = 0;
          while (stP < 0.20 && ctx.obs && (ctx.obs.s1 === "map" || ctx.obs.s1 === "menu")) {
            yield { buttons: ["circle"], stage: "map_waypoint", tag: "pos:mapcard_non_paynspray_story_abort" };
            stP += atlasDt(ctx.obs);
          }
          yield* atlasWait(0.40);
        }
        return {
          ok: false,
          reason: "aborted_non_paynspray_story_card",
          nonPayNSprayCard: true,
          abortVehicle: false,
        };
      }

      // Final belt-and-suspenders guard: NEVER press `cross` if Map OCR is still on parent `載具` list (`3/12 加油站`)!
      if (isParentVehicleListOcrWp(ctx.obs) && ctx.obs && (ctx.obs.s1 === "map" || ctx.obs.s1 === "menu")) {
        for (let mcP2 = 0; mcP2 < 4 && ctx.obs && (ctx.obs.s1 === "map" || ctx.obs.s1 === "menu"); mcP2++) {
          yield* atlasTap(["circle"]);
          yield* atlasWait(0.45);
        }
        return {
          ok: false,
          reason: "map_stayed_on_vehicle_parent_list",
          stayedOnParentList: true,
          abortVehicle: false,
        };
      }

      const pbAtlas = matchCvSig(ctx, BLIND_MATCHER_PROBE_MISSION_SIG);
      // FSM v233b P0 #3a (#3209 E363 c09): Belt-and-suspenders guard before `cross` — if OCR STILL shows the
      // exact branch name we skipped via `dpad_down`, wait briefly for the target branch card to render first!
      if (lastSkippedFromNameWp && extractBranchNameCardWp(ctx.obs) === lastSkippedFromNameWp && ctx.obs && (ctx.obs.s1 === "map" || ctx.obs.s1 === "menu")) {
        const preXSkipName = lastSkippedFromNameWp;
        yield* atlasWait(0.90, {
          minWaitSec: 0.12,
          stableSec: 0.08,
          isTransitioned: function () {
            const curNmX = extractBranchNameCardWp(ctx.obs);
            return Boolean(curNmX && curNmX !== preXSkipName);
          },
        });
        const refreshedNmX = extractBranchNameCardWp(ctx.obs);
        if (refreshedNmX) activeBranchName = refreshedNmX;
      }
      const alreadyMarkedAtlas = !c.allowToggleOff && isMapRemoveDestPromptActive(ctx, pbAtlas);
      let verifiedAtlas = alreadyMarkedAtlas;
      if (!alreadyMarkedAtlas) {
        yield* atlasTap(["cross"]);
        yield* atlasWait(atlasGapSec, {
          minWaitSec: 0.22,
          stableSec: 0.08,
          isTransitioned: function () {
            return isMapRemoveDestPromptActive(ctx, pbAtlas);
          },
        });
        // v148-pit175 (#1195/#1196 E175 c01 f=2857) + v169-pit197 (#1354 E197 c05 f=3372..3385 `$1,530` `賽樂斯特 PMP 700`):
        // Belt-and-suspenders post-`X` Map-Card OCR check! Once a stolen sedan was ALREADY confirmed on this Map open
        // (`stolenSedanConfirmedAtlas || everConfirmedStolenSedanThisMap`), NEVER abort on a transient Row-0->Row-1 pan
        // fade (`missingSellValOnFullDetailCard` without `explicitUnsellableText` / `explicitOwnText`)!
        const postCardRes = (C_mc && typeof C_mc.inspectPayNSprayMapCardOcr === "function")
          ? C_mc.inspectPayNSprayMapCardOcr(ctx.obs)
          : null;
        const postCardAbortOwn = Boolean(
          postCardRes && (
            postCardRes.explicitOwnText ||
            (postCardRes.abortOwnCar && !stolenSedanConfirmedAtlas)
          )
        );
        const postCardAbortUnsell = Boolean(
          postCardRes && (
            postCardRes.heavyUnsellableCard ||
            (postCardRes.abortUnsellable && !postCardRes.noInterestBranch && !(stolenSedanConfirmedAtlas && postCardRes.missingSellValOnFullDetailCard && !postCardRes.explicitUnsellableText))
          )
        );
        if (postCardRes && (postCardRes.noVehicleOnFoot || postCardAbortOwn || postCardAbortUnsell)) {
          globalThis.__PAYNSPRAY_REJECTED_BRANCHES__ = {};
          globalThis.__PAYNSPRAY_REJECTED_TOTAL__ = 0;
          for (let mcP = 0; mcP < 6 && ctx.obs && (ctx.obs.s1 === "map" || ctx.obs.s1 === "menu" || ctx.obs.s1 === "loading"); mcP++) {
            if (ctx.obs.s1 === "loading") {
              yield* atlasWait(0.35);
              continue;
            }
            let atP = 0;
            while (atP < 0.20 && ctx.obs && (ctx.obs.s1 === "map" || ctx.obs.s1 === "menu")) {
              yield { buttons: ["circle"], stage: "map_waypoint", tag: "pos:mapcard_unsellable_or_own_car_abort" };
              atP += atlasDt(ctx.obs);
            }
            yield* atlasWait(0.40);
          }
          if (postCardRes.noVehicleOnFoot) {
            return { ok: false, reason: "mapcard_no_vehicle_on_foot", noVehicleOnFoot: true, abortVehicle: false };
          }
          return {
            ok: false,
            reason: postCardAbortOwn ? "mapcard_own_registered_car_abort" : "mapcard_unsellable_vehicle_abort",
            abortVehicle: true,
            ownCarProtected: postCardAbortOwn,
            unsellableVehicle: postCardAbortUnsell,
            detectedPostTap: true,
          };
        }
        if (isMapRemoveDestPromptActive(ctx, pbAtlas)) {
          verifiedAtlas = true;
        } else if (matchMapRemoveDestScore(ctx, pbAtlas) >= 0.28) {
          yield* atlasWait(0.25);
          if (isMapRemoveDestPromptActive(ctx, pbAtlas)) verifiedAtlas = true;
        }
      }

      yield* atlasTap(["options"]);
      yield* atlasWait(1.05, {
        minWaitSec: 0.28,
        stableSec: 0.10,
        isTransitioned: function () {
          if (!ctx.obs || ctx.obs.s1 === "map" || ctx.obs.s1 === "menu" || ctx.obs.s1 === "loading") return false;
          const visExit = typeof globalThis.identifyVisibleMenuState === "function"
            ? globalThis.identifyVisibleMenuState(ctx, { screenOnly: true })
            : null;
          return !visExit || visExit.screen === "gameplay";
        },
      });
      for (let bt = 0; bt < 3; bt++) {
        const visNow = typeof globalThis.identifyVisibleMenuState === "function"
          ? globalThis.identifyVisibleMenuState(ctx, { screenOnly: true })
          : null;
        const stillInUi = (visNow && visNow.screen !== "gameplay") ||
          isMapOrPauseObs(ctx.obs) ||
          isPauseLogoVisible(ctx, pbAtlas) ||
          matchCvSig(ctx, PAUSE_MENU_MAP_ROW_SIG) >= 0.50 ||
          matchCat5RailSig(ctx, pbAtlas) >= 0.50;
        if (!stillInUi) break;
        yield* atlasTap(["circle"]);
        yield* atlasWait(0.55);
      }
      if (!verifiedAtlas) {
        let gw = 0;
        while (gw < 1.20) {
          if (hasVerifiedPurpleGpsRoute(ctx.obs, verifyConf)) {
            verifiedAtlas = true;
            break;
          }
          yield* atlasWait(0.20);
          gw += 0.20;
        }
      }
      return {
        ok: Boolean(verifiedAtlas || hasVerifiedPurpleGpsRoute(ctx.obs, verifyConf)),
        reason: alreadyMarkedAtlas ? "paynspray_waypoint_already_set_on_map" : "paynspray_waypoint_set",
        target: c.target || "給點顏色噴漆店",
        branchIndex: activeBranchIdx,
        branchName: activeBranchName,
        distMiles: mapCardRes.distMiles !== undefined ? mapCardRes.distMiles : null,
        distM: (mapCardRes.distMiles !== undefined && mapCardRes.distMiles !== null && Number.isFinite(Number(mapCardRes.distMiles)))
          ? Math.round(Number(mapCardRes.distMiles) * 1609.344)
          : null,
        skippedCooldownBranch: skippedCooldownBranch,
        skippedTooCloseBranches: skippedTooCloseBranches,
        skippedUnparsedRow0: skippedUnparsedRow0,
        stolenSedanConfirmed: stolenSedanConfirmedAtlas,
        verifiedGps: Boolean(verifiedAtlas || hasVerifiedPurpleGpsRoute(ctx.obs, verifyConf)),
        verifiedOnMap: verifiedAtlas,
        alreadySetOnMap: alreadyMarkedAtlas,
        viaAtlas: true,
        atlasSteps: atlasRes.stepsUsed || 0,
      };
    }

    const hasExplicitGpsTelemetry = Boolean(
      ctx.obs && (ctx.obs.gpsDetected !== undefined || ctx.obs.minimapGpsConf !== undefined)
    );
    const initialHasLiveSensors = Boolean(
      c.closedLoop === true ||
      (c.closedLoop !== false && (
        hasExplicitGpsTelemetry ||
        isMapOrPauseObs(ctx.obs)
      ))
    );

    // Pure open-loop legacy mock mode (when no live GPS/menu fields are present and closedLoop !== true)
    if (!initialHasLiveSensors) {
      const seq = [
        { buttons: ["options"], sec: 0.22 },
        { buttons: [], sec: 1.10 },
        { buttons: ["cross"], sec: 0.20 },
        { buttons: [], sec: 2.00 },
        { buttons: ["dpad_down"], sec: 0.16 },
        { buttons: [], sec: 0.22 },
        { buttons: ["dpad_down"], sec: 0.16 },
        { buttons: [], sec: 0.22 },
        { buttons: ["dpad_down"], sec: 0.16 },
        { buttons: [], sec: 0.22 },
        { buttons: ["dpad_down"], sec: 0.16 },
        { buttons: [], sec: 0.22 },
        { buttons: ["dpad_right"], sec: 0.18 },
        { buttons: [], sec: 0.30 },
        { buttons: ["dpad_down"], sec: 0.18 },
        { buttons: [], sec: 0.30 },
        { buttons: ["dpad_right"], sec: 0.18 },
        { buttons: [], sec: 0.35 },
        { buttons: ["cross"], sec: 0.22 },
        { buttons: [], sec: 0.50 },
        { buttons: ["options"], sec: 0.22 },
      ];
      let elapsedOpen = 0;
      for (let i = 0; i < seq.length; i++) {
        const step = seq[i];
        let t = 0;
        const tag = step.buttons.length > 0 ? "pos:set_paynspray_waypoint" : "pos:set_paynspray_waypoint_wait";
        while (t < step.sec) {
          yield { buttons: step.buttons, stage: "map_waypoint", tag: tag };
          const dt = safeDt(ctx.obs);
          t += dt;
          elapsedOpen += dt;
        }
      }
      return { ok: true, reason: "paynspray_waypoint_set", elapsed: elapsedOpen };
    }

    const stepDtWp = makeMissionDtTracker();
    const maxRetries = Math.min(Math.max(Math.floor(Number(c.maxWaypointRetries !== undefined ? c.maxWaypointRetries : 2)), 1), 3);
    const maxTotalSec = Math.min(Math.max(Number(c.maxWaypointTotalSec) || 26.5, 6.0), 28.0);
    const pauseMatchThresh = Number(c.pauseMatchThresh) || PAUSE_MENU_MAP_ROW_SIG.matchThreshold;
    const cat5MatchThresh = Number(c.cat5MatchThresh) || MAP_CAT5_VEHICLES_RAIL_SIG.matchThreshold;
    const stepGapSec = Math.max(0.18, Number(c.waypointGapSec) || 0.65);
    const mapFadeSettleSec = Math.max(0.45, Number(c.mapFadeSettleSec !== undefined ? c.mapFadeSettleSec : 1.60));
    const configuredRailDowns = (liveOv && liveOv.waypointRailDowns !== undefined && Number.isFinite(Number(liveOv.waypointRailDowns)))
      ? Math.max(0, Math.min(8, Math.round(Number(liveOv.waypointRailDowns))))
      : (c.waypointRailDowns !== undefined ? Math.max(0, Math.min(8, Math.round(Number(c.waypointRailDowns)))) : null);
    const expandRailFirst = (liveOv && liveOv.waypointExpandRailFirst !== undefined)
      ? Boolean(liveOv.waypointExpandRailFirst)
      : (c.waypointExpandRailFirst !== undefined ? Boolean(c.waypointExpandRailFirst) : false);

    let elapsed = 0;
    let sawCat5Match = false;
    let lastDownsUsed = 0;
    let pauseUpStepsUsed = 0;
    let dpadUpBlockedByPhoneGuard = false;
    let phoneDetectedInWaypoint = false;
    let mainPauseDpadBlocked = false;
    let photoModeDetectedInWaypoint = false;

    function isMainPauseOcrWp(obsCheck) {
      const C_mp = globalThis.__FSM_DRIVING_CORE__;
      return Boolean(C_mp && typeof C_mp.detectMainPauseMenuOcr === "function" && C_mp.detectMainPauseMenuOcr(obsCheck));
    }

    function isPhotoModeOcrWp(obsCheck) {
      const C_pm = globalThis.__FSM_DRIVING_CORE__;
      return Boolean(C_pm && typeof C_pm.detectPhotoModeOcr === "function" && C_pm.detectPhotoModeOcr(obsCheck));
    }

    function isMovingGameplayWaitWp(obsCheck) {
      if (!obsCheck || typeof obsCheck !== "object") return false;
      const s1W = String(obsCheck.s1 || obsCheck.s1State || "");
      if (s1W === "menu" || s1W === "map") return false;
      const C_mw = globalThis.__FSM_DRIVING_CORE__;
      if (C_mw && typeof C_mw.detectPauseOrMapMenuOcr === "function" && C_mw.detectPauseOrMapMenuOcr(obsCheck)) return false;
      const mmW = (obsCheck.minimapDiff !== undefined && obsCheck.minimapDiff !== null && Number.isFinite(Number(obsCheck.minimapDiff)))
        ? Number(obsCheck.minimapDiff) : 0;
      const egoW = (obsCheck.egoSpeed !== undefined && obsCheck.egoSpeed !== null && Number.isFinite(Number(obsCheck.egoSpeed)))
        ? Number(obsCheck.egoSpeed) : 0;
      const dtW = (obsCheck.dynamicTruth && typeof obsCheck.dynamicTruth === "object") ? obsCheck.dynamicTruth : null;
      return Boolean(mmW >= 1.5 || egoW >= 0.12 || (dtW && dtW.physMoving === true));
    }

    function* bailOutMainPauseMenuWp() {
      for (let mpC = 0; mpC < 3 && elapsed < maxTotalSec; mpC++) {
        const s1Mp = String((ctx.obs && (ctx.obs.s1 || ctx.obs.s1State)) || "");
        if (!isMainPauseOcrWp(ctx.obs) && s1Mp !== "menu") break;
        yield* tapMapBtn(["circle"]);
        yield* waitNeutral(0.45);
      }
    }

    function* escapePhotoModeWp() {
      photoModeDetectedInWaypoint = true;
      for (let pmC = 0; pmC < 3 && elapsed < maxTotalSec; pmC++) {
        if (pmC > 0 && !isPhotoModeOcrWp(ctx.obs)) break;
        let h = 0;
        while (h < 0.16 && elapsed < maxTotalSec) {
          yield { lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0, buttons: ["circle"], stage: "dismiss_phone", tag: "pos:photo_mode_escape_circle" };
          const dt = stepDtWp(ctx.obs);
          h += dt;
          elapsed += dt;
        }
        let w = 0;
        while (w < 0.36 && elapsed < maxTotalSec) {
          if (!isPhotoModeOcrWp(ctx.obs)) break;
          yield { lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0, buttons: [], stage: "dismiss_phone", tag: "pos:photo_mode_escape_wait" };
          const dt2 = stepDtWp(ctx.obs);
          w += dt2;
          elapsed += dt2;
        }
      }
    }

    function isSmartphoneOpenWp() {
      const C_w = globalThis.__FSM_DRIVING_CORE__;
      return Boolean(C_w && typeof C_w.detectSmartphoneOcr === "function" && C_w.detectSmartphoneOcr(ctx.obs));
    }

    function* dismissSmartphoneWp() {
      for (let ip = 0; ip < 5 && elapsed < maxTotalSec; ip++) {
        if (ip > 0 && !isSmartphoneOpenWp()) break;
        let h = 0;
        while (h < 0.18 && elapsed < maxTotalSec) {
          yield { lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0, buttons: ["circle"], stage: "dismiss_phone", tag: "pos:dismiss_ifruit_phone" };
          const dt = stepDtWp(ctx.obs);
          h += dt;
          elapsed += dt;
        }
        let w = 0;
        while (w < 0.40 && elapsed < maxTotalSec) {
          if (!isSmartphoneOpenWp()) break;
          yield { lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0, buttons: [], stage: "dismiss_phone", tag: "pos:dismiss_ifruit_phone_wait" };
          const dt2 = stepDtWp(ctx.obs);
          w += dt2;
          elapsed += dt2;
        }
      }
    }

    // Neutral wait helper (measures real wall-clock across yield suspension so low-Hz V3 ticks always settle >= sec!)
    function* waitNeutral(sec) {
      let t = 0;
      while (t < sec && elapsed < maxTotalSec) {
        const t0 = (typeof Date !== "undefined" && Date.now) ? Date.now() : 0;
        yield { buttons: [], stage: "map_waypoint", tag: "pos:set_paynspray_waypoint_wait" };
        const t1 = (typeof Date !== "undefined" && Date.now) ? Date.now() : 0;
        const wallSec = (t0 > 0 && t1 >= t0) ? ((t1 - t0) / 1000.0) : 0;
        const dt = (wallSec >= 0.06 && wallSec <= 2.5) ? wallSec : stepDtWp(ctx.obs);
        t += dt;
        elapsed += dt;
      }
    }

    // Single-tick discrete Map button tap (#334 Fix #1) + v133-pit158 (#1110) Strict `dpad_up` Anti-Smartphone Guard:
    // - On live V3 (~1.5–10 Hz, wallSec >= 0.05s), yields `{buttons: btns}` for EXACTLY 1 FSM TICK so `dpad_right`
    //   NEVER holds across 2 ticks or auto-repeats into `改裝商店` sub-folder!
    // - In 60Hz synchronous unit tests (wallSec < 2ms), holds ~0.08s (<=5 ticks).
    // - NEVER emits `dpad_up` unless Pause Menu / Full-Screen Map is genuinely verified open!
    function* tapMapBtn(btns) {
      if (isPhotoModeOcrWp(ctx.obs)) {
        yield* escapePhotoModeWp();
        return;
      }
      if (isSmartphoneOpenWp()) {
        phoneDetectedInWaypoint = true;
        yield* dismissSmartphoneWp();
        return;
      }
      // FSM v234i Layer 1 (#3440/#3442 E406 c03): NEVER emit `dpad_down` or `dpad_right` while Main Pause Menu OCR
      // (`地圖 | 遊戲 | 商店 | 協助 | 攝影工坊 | 設定` without Map sidebar) is visible — otherwise we walk down into `攝影工坊`!
      if (
        Array.isArray(btns) &&
        (btns.indexOf("dpad_down") >= 0 || btns.indexOf("dpad_right") >= 0) &&
        isMainPauseOcrWp(ctx.obs)
      ) {
        mainPauseDpadBlocked = true;
        return;
      }
      if (Array.isArray(btns) && btns.indexOf("dpad_up") >= 0) {
        const C_w = globalThis.__FSM_DRIVING_CORE__;
        const pbW = matchCvSig(ctx, BLIND_MATCHER_PROBE_MISSION_SIG);
        const cvMenuOk = Boolean(
          isPauseLogoVisible(ctx, pbW) ||
          matchCvSig(ctx, PAUSE_MENU_MAP_ROW_SIG) >= pauseMatchThresh ||
          matchCat5RailSig(ctx, pbW) >= cat5MatchThresh
        );
        const allowedUp = (C_w && typeof C_w.isPauseOrMapVerifiedForDpadUp === "function")
          ? C_w.isPauseOrMapVerifiedForDpadUp(ctx.obs, { cvPauseOrMapConfirmed: cvMenuOk })
          : (String((ctx.obs && ctx.obs.s1) || "") === "map" || String((ctx.obs && ctx.obs.s1) || "") === "menu" || cvMenuOk);
        if (!allowedUp) {
          dpadUpBlockedByPhoneGuard = true;
          return;
        }
      }
      let held = 0;
      let ticks = 0;
      const maxHold = c.waypointPressSec !== undefined ? Math.min(0.18, Math.max(0.04, Number(c.waypointPressSec))) : 0.11;
      while (elapsed < maxTotalSec) {
        const t0 = (typeof Date !== "undefined" && Date.now) ? Date.now() : 0;
        yield { buttons: btns, stage: "map_waypoint", tag: "pos:set_paynspray_waypoint" };
        ticks++;
        const t1 = (typeof Date !== "undefined" && Date.now) ? Date.now() : 0;
        const wallSec = (t0 > 0 && t1 >= t0) ? ((t1 - t0) / 1000.0) : 0;
        const dt = (wallSec >= 0.05 && wallSec <= 2.5) ? wallSec : stepDtWp(ctx.obs);
        held += dt;
        elapsed += dt;
        if (wallSec >= 0.09 || dt >= 0.09 || held >= maxHold || ticks >= 7) {
          break;
        }
      }
    }

    // Multi-second continuous hold ONLY for touchpad long-press
    function* holdMapBtn(btns, sec) {
      let t = 0;
      while (t < sec && elapsed < maxTotalSec) {
        const t0 = (typeof Date !== "undefined" && Date.now) ? Date.now() : 0;
        yield { buttons: btns, stage: "map_waypoint", tag: "pos:set_paynspray_waypoint" };
        const t1 = (typeof Date !== "undefined" && Date.now) ? Date.now() : 0;
        const wallSec = (t0 > 0 && t1 >= t0) ? ((t1 - t0) / 1000.0) : 0;
        const dt = (wallSec >= 0.06 && wallSec <= 2.5) ? wallSec : stepDtWp(ctx.obs);
        t += dt;
        elapsed += dt;
      }
    }

    for (let attempt = 1; attempt <= maxRetries && elapsed < maxTotalSec - 2.0; attempt++) {
      // 1) Closed-loop Open Pause Menu / Map check (retry opening if still in gameplay; works even when s1 is stale in_vehicle!)
      // v136-pit161 (#1122 E161 c03 f=88 sunset false `isPauseLogoVisible` skipping `options`!):
      // If vehicle is actively rolling in 3D gameplay (`minimapDiff >= 1.5 || egoSpeed >= 0.12` while not `menu`/`map`),
      // NEVER let noisy sunset CV matches claim `menuOpened = true` — ALWAYS press `options` first!
      const probeBaseline = matchCvSig(ctx, BLIND_MATCHER_PROBE_MISSION_SIG);
      const moving3dVehiclePreOpen = Boolean(
        ctx.obs &&
        ctx.obs.s1 !== "menu" &&
        ctx.obs.s1 !== "map" && (
          (ctx.obs.minimapDiff !== undefined && ctx.obs.minimapDiff !== null && Number.isFinite(Number(ctx.obs.minimapDiff)) && Number(ctx.obs.minimapDiff) >= 1.5) ||
          (ctx.obs.egoSpeed !== undefined && ctx.obs.egoSpeed !== null && Number.isFinite(Number(ctx.obs.egoSpeed)) && Number(ctx.obs.egoSpeed) >= 0.12)
        )
      );
      let menuOpened = isMapOrPauseObs(ctx.obs) || (
        !moving3dVehiclePreOpen && (
          isPauseLogoVisible(ctx, probeBaseline) ||
          matchCvSig(ctx, PAUSE_MENU_MAP_ROW_SIG) >= pauseMatchThresh ||
          matchCat5RailSig(ctx, probeBaseline) >= cat5MatchThresh
        )
      );
      let alreadyInFullMap = String((ctx.obs && ctx.obs.s1) || "") === "map" || (!moving3dVehiclePreOpen && matchCat5RailSig(ctx, probeBaseline) >= cat5MatchThresh);

      for (let openTry = 1; openTry <= 2 && !menuOpened && elapsed < maxTotalSec - 2.0; openTry++) {
        if (isPhotoModeOcrWp(ctx.obs)) {
          yield* escapePhotoModeWp();
          return { ok: false, reason: "aborted_photo_mode_detected", photoModeDetected: true, elapsed: elapsed };
        }
        const useTouchpad = Boolean(c.preferTouchpadMap) || (!c.disableTouchpadRetry && attempt >= 2 && openTry >= 2);
        if (useTouchpad) {
          yield* holdMapBtn(["touchpad"], Math.max(1.95, Number(c.touchpadHoldSec) || 2.10));
        } else {
          yield* tapMapBtn(["options"]);
        }
        if (photoModeDetectedInWaypoint) {
          return { ok: false, reason: "aborted_photo_mode_detected", photoModeDetected: true, elapsed: elapsed };
        }
        let waitOpen = 0;
        const waitOpenCap = useTouchpad ? 1.45 : 1.55;
        while (waitOpen < waitOpenCap && elapsed < maxTotalSec) {
          if (isPhotoModeOcrWp(ctx.obs)) {
            yield* escapePhotoModeWp();
            return { ok: false, reason: "aborted_photo_mode_detected", photoModeDetected: true, elapsed: elapsed };
          }
          const pSc = matchCvSig(ctx, PAUSE_MENU_MAP_ROW_SIG);
          const viVisible = isPauseLogoVisible(ctx, probeBaseline);
          const cSc = matchCat5RailSig(ctx, probeBaseline);
          const movingNowOpen = isMovingGameplayWaitWp(ctx.obs);
          const ocrMenuOpen = Boolean(
            C_mc && typeof C_mc.detectPauseOrMapMenuOcr === "function" && C_mc.detectPauseOrMapMenuOcr(ctx.obs)
          );
          const s1OpenNow = String((ctx.obs && (ctx.obs.s1 || ctx.obs.s1State)) || "");
          // FSM v234i Layer 1 (#3440/#3442 E406 c03): Gate noisy CV Pause/Map matches on `!movingNowOpen` so
          // moving 3D gameplay frames right after `options` NEVER prematurely exit `waitOpen` and fire blind `cross`
          // 0.6s before Pause Menu finishes opening!
          const cvOpenNow = !movingNowOpen && (pSc >= pauseMatchThresh || viVisible || cSc >= cat5MatchThresh);
          if (cvOpenNow || ocrMenuOpen || isMapOrPauseObs(ctx.obs)) {
            menuOpened = true;
            if (s1OpenNow === "map" || useTouchpad || (!movingNowOpen && cSc >= cat5MatchThresh && !isMainPauseOcrWp(ctx.obs))) {
              alreadyInFullMap = true;
            }
            break;
          }
          const t0 = (typeof Date !== "undefined" && Date.now) ? Date.now() : 0;
          yield { buttons: [], stage: "map_waypoint", tag: "pos:set_paynspray_waypoint_wait" };
          const t1 = (typeof Date !== "undefined" && Date.now) ? Date.now() : 0;
          const wallSec = (t0 > 0 && t1 >= t0) ? ((t1 - t0) / 1000.0) : 0;
          const dt = (wallSec >= 0.06 && wallSec <= 2.5) ? wallSec : stepDtWp(ctx.obs);
          waitOpen += dt;
          elapsed += dt;
        }
      }

      if (!menuOpened && !isMapOrPauseObs(ctx.obs)) {
        continue;
      }

      // 1b) Sticky Pause Menu Top-Level Cursor Fix (`pause_back_from_store.jpg` & `g1446_t2_5.jpg` even when `obs.s1` is stale `"in_vehicle"`!):
      if (!alreadyInFullMap && elapsed < maxTotalSec) {
        yield* waitNeutral(0.30);
        if (String((ctx.obs && ctx.obs.s1) || "") !== "map") {
          let pRowScore = matchCvSig(ctx, PAUSE_MENU_MAP_ROW_SIG);
          let upSteps = 0;
          // FSM v234i Layer 1: Only run sticky-row `dpad_up` alignment when CV actually differentiates Pause Menu
          // (`pRowScore > 0.02 || isPauseLogoVisible`) — when CV is blind (`0.0`), freshly opened Pause Menu starts
          // on Row 0 (`地圖`), so blind 5x `dpad_up` wraparound would walk off `地圖` onto `遊戲`!
          while (
            pRowScore < pauseMatchThresh &&
            upSteps < 5 &&
            elapsed < maxTotalSec &&
            String((ctx.obs && ctx.obs.s1) || "") !== "map" &&
            (pRowScore > 0.02 || isPauseLogoVisible(ctx, probeBaseline))
          ) {
            yield* tapMapBtn(["dpad_up"]);
            if (photoModeDetectedInWaypoint) {
              return { ok: false, reason: "aborted_photo_mode_detected", photoModeDetected: true, elapsed: elapsed };
            }
            if (phoneDetectedInWaypoint || dpadUpBlockedByPhoneGuard) {
              return {
                ok: false,
                reason: phoneDetectedInWaypoint ? "aborted_ifruit_smartphone_detected" : "aborted_dpad_up_not_in_pause_or_map",
                phoneDetected: phoneDetectedInWaypoint,
                abortedDpadUp: dpadUpBlockedByPhoneGuard,
                elapsed: elapsed,
              };
            }
            upSteps++;
            pauseUpStepsUsed++;
            yield* waitNeutral(stepGapSec);
            pRowScore = matchCvSig(ctx, PAUSE_MENU_MAP_ROW_SIG);
          }
          if (String((ctx.obs && ctx.obs.s1) || "") !== "map") {
            yield* tapMapBtn(["cross"]);
            yield* waitNeutral(mapFadeSettleSec);
          }
          // FSM v234i Layer 1 (#3440/#3442 E406 c03): Post-`cross` Main Pause Menu verification!
          // If 1.6Hz OCR is briefly stale while `s1 === "map"`, settle up to 0.65s first. If Main Pause Menu OCR
          // (`地圖 | 遊戲 | 商店 | 協助 | 攝影工坊 | 設定` without Map sidebar) is STILL visible, retry `cross` on `地圖`
          // ONCE cleanly (NEVER `dpad_down`/`dpad_right`!); if still stuck on Main Pause Menu, bail cleanly with `circle`!
          if (isMainPauseOcrWp(ctx.obs) && String((ctx.obs && (ctx.obs.s1 || ctx.obs.s1State)) || "") === "map") {
            let staleMapW = 0;
            while (staleMapW < 0.65 && elapsed < maxTotalSec && isMainPauseOcrWp(ctx.obs)) {
              yield* waitNeutral(0.10);
              staleMapW += 0.10;
            }
          }
          if (isMainPauseOcrWp(ctx.obs) && elapsed < maxTotalSec - 1.0) {
            yield* tapMapBtn(["cross"]);
            yield* waitNeutral(Math.min(mapFadeSettleSec, 0.90));
            if (isMainPauseOcrWp(ctx.obs)) {
              yield* bailOutMainPauseMenuWp();
              return {
                ok: false,
                reason: "aborted_stuck_on_main_pause_menu",
                mainPauseAborted: true,
                elapsed: elapsed,
              };
            }
          }
        }
      } else {
        yield* waitNeutral(Math.min(0.80, mapFadeSettleSec));
      }

      if (photoModeDetectedInWaypoint || isPhotoModeOcrWp(ctx.obs)) {
        if (!photoModeDetectedInWaypoint) yield* escapePhotoModeWp();
        return { ok: false, reason: "aborted_photo_mode_detected", photoModeDetected: true, elapsed: elapsed };
      }
      if (isMainPauseOcrWp(ctx.obs)) {
        yield* bailOutMainPauseMenuWp();
        return {
          ok: false,
          reason: "aborted_stuck_on_main_pause_menu",
          mainPauseAborted: true,
          elapsed: elapsed,
        };
      }

      // 2) Optional dpad_right -> dpad_left handshake (disabled by default since live PS5 opens focused on collapsed rail)
      if (expandRailFirst && elapsed < maxTotalSec) {
        if (matchCat5RailSig(ctx, probeBaseline) < cat5MatchThresh) {
          yield* tapMapBtn(["dpad_right"]);
          yield* waitNeutral(stepGapSec);
          yield* tapMapBtn(["dpad_left"]);
          yield* waitNeutral(stepGapSec);
        }
      }

      // 3) Order-Independent Closed-Loop Seek to `🚗 載具` (supports both 8-icon rail where `📖 故事` disappears & 9-icon rail!)
      const layoutModeInit = detectRailLayoutMode(ctx, probeBaseline);
      const fallbackDowns = configuredRailDowns !== null
        ? configuredRailDowns
        : (layoutModeInit === "8icon" ? 3 : (attempt === 1 ? 4 : 5));
      const maxScanSteps = 10;
      let downs = 0;
      let railSteps = 0;
      let maxCat5Seen = matchCat5RailSig(ctx, probeBaseline);
      if (maxCat5Seen >= cat5MatchThresh) {
        sawCat5Match = true;
      } else {
        while (railSteps < maxScanSteps && elapsed < maxTotalSec - 3.5) {
          if (downs >= fallbackDowns && maxCat5Seen < 0.08) {
            break;
          }
          const curMode = detectRailLayoutMode(ctx, probeBaseline);
          const aboveRoiSig = curMode === "8icon"
            ? Object.assign({}, MAP_RAIL_ABOVE_CAT5_SIG, { roi: [0.006, 0.125, 0.056, 0.322] })
            : MAP_RAIL_ABOVE_CAT5_SIG;
          const belowRoiSig = curMode === "8icon"
            ? Object.assign({}, MAP_RAIL_BELOW_CAT5_SIG, { roi: [0.006, 0.388, 0.056, 0.530] })
            : MAP_RAIL_BELOW_CAT5_SIG;
          const aboveSc = matchCvSig(ctx, aboveRoiSig);
          const belowSc = matchCvSig(ctx, belowRoiSig);
          const hasRealRailLuma = Math.abs(Math.max(aboveSc, belowSc) - probeBaseline) > 0.15;
          const stepUp = hasRealRailLuma && railSteps >= 1 && belowSc >= 0.42 && belowSc > aboveSc + 0.15;
          if (stepUp) {
            yield* tapMapBtn(["dpad_up"]);
          } else {
            yield* tapMapBtn(["dpad_down"]);
            downs++;
          }
          if (mainPauseDpadBlocked || isMainPauseOcrWp(ctx.obs)) {
            yield* bailOutMainPauseMenuWp();
            return { ok: false, reason: "aborted_main_pause_menu_dpad_blocked", mainPauseAborted: true, elapsed: elapsed };
          }
          if (photoModeDetectedInWaypoint) {
            return { ok: false, reason: "aborted_photo_mode_detected", photoModeDetected: true, elapsed: elapsed };
          }
          railSteps++;
          yield* waitNeutral(stepGapSec);
          const curCat5 = matchCat5RailSig(ctx, probeBaseline);
          if (curCat5 > maxCat5Seen) maxCat5Seen = curCat5;
          if (curCat5 >= cat5MatchThresh) {
            sawCat5Match = true;
            break;
          }
          if (downs >= fallbackDowns && configuredRailDowns !== null) {
            break;
          }
        }
      }
      lastDownsUsed = downs;

      // 4) Open category panel & verify we are inside `🚗 載具` (auto-healing if rail order ever shifted to `武裝國度` or `探索`!)
      if (mainPauseDpadBlocked || isMainPauseOcrWp(ctx.obs)) {
        yield* bailOutMainPauseMenuWp();
        return { ok: false, reason: "aborted_main_pause_menu_dpad_blocked", mainPauseAborted: true, elapsed: elapsed };
      }
      yield* tapMapBtn(["dpad_right"]);
      if (mainPauseDpadBlocked || isMainPauseOcrWp(ctx.obs)) {
        yield* bailOutMainPauseMenuWp();
        return { ok: false, reason: "aborted_main_pause_menu_dpad_blocked", mainPauseAborted: true, elapsed: elapsed };
      }
      yield* waitNeutral(stepGapSec);

      // Sub-folder auto-repeat guard (`frame_0005` vs `frame_0006`)
      let r0Init = matchCvSig(ctx, MAP_ITEM_ROW0_SIG);
      let r1Init = matchCvSig(ctx, MAP_ITEM_ROW1_PAYNSPRAY_SIG);
      if (Math.abs(Math.max(r0Init, r1Init) - probeBaseline) > 0.15 && r0Init < 0.18 && r1Init >= 0.45) {
        yield* tapMapBtn(["dpad_left"]);
        yield* waitNeutral(stepGapSec);
        if (matchCat5RailSig(ctx, probeBaseline) >= cat5MatchThresh) {
          yield* tapMapBtn(["dpad_right"]);
          yield* waitNeutral(stepGapSec);
        }
        r0Init = matchCvSig(ctx, MAP_ITEM_ROW0_SIG);
        r1Init = matchCvSig(ctx, MAP_ITEM_ROW1_PAYNSPRAY_SIG);
      }

      // Expanded Category Panel Self-Healing (up to 2 category corrections if rail order ever shifted!):
      // - `武裝國度` (below `載具`): r0Init >= 0.45 (panel open) && lowerBright < 0.35 (only 5 items!) -> dpad_left -> dpad_up -> dpad_right!
      // - `探索` (above `載具`): r0Init >= 0.45 && lowerBright >= 0.65 && expBottom >= 0.65 -> dpad_left -> dpad_down -> dpad_right!
      for (let catHeal = 0; catHeal < 2 && elapsed < maxTotalSec - 4.0; catHeal++) {
        const curR0 = matchCvSig(ctx, MAP_ITEM_ROW0_SIG);
        const lowItemsSc = matchCvSig(ctx, PANEL_LOWER_ITEMS_SIG);
        const expBotSc = matchCvSig(ctx, PANEL_EXPLORE_BOTTOM_SIG);
        const hasPanelContrast = curR0 >= 0.45 && Math.abs(curR0 - probeBaseline) > 0.20 &&
          (Math.abs(lowItemsSc - probeBaseline) > 0.15 || Math.abs(expBotSc - probeBaseline) > 0.15 || lowItemsSc > 0.01);
        if (!hasPanelContrast) break;
        if (lowItemsSc < 0.35 && expBotSc < 0.35 && (matchPayNSprayTailAtRow(ctx, 1) > 0.01 || matchPayNSprayTailAtRow(ctx, 0) > 0.01)) {
          // Opened 武裝國度 (1 category below 載具) -> back out, step UP 1 category, re-open!
          yield* tapMapBtn(["dpad_left"]);
          yield* waitNeutral(stepGapSec);
          yield* tapMapBtn(["dpad_up"]);
          yield* waitNeutral(stepGapSec);
          yield* tapMapBtn(["dpad_right"]);
          yield* waitNeutral(stepGapSec);
          sawCat5Match = true;
        } else if (lowItemsSc >= 0.65 && expBotSc >= 0.65) {
          // Opened 探索 (1 category above 載具) -> back out, step DOWN 1 category, re-open!
          yield* tapMapBtn(["dpad_left"]);
          yield* waitNeutral(stepGapSec);
          yield* tapMapBtn(["dpad_down"]);
          downs++;
          lastDownsUsed = downs;
          yield* waitNeutral(stepGapSec);
          yield* tapMapBtn(["dpad_right"]);
          yield* waitNeutral(stepGapSec);
          sawCat5Match = true;
        } else {
          break; // Confirmed inside `載具`!
        }
      }

      // 4b) Order-Independent Multi-Row `給點顏色噴漆店` Scan (`row_0 .. row_3`):
      //     Detect which unselected row `k ∈ {1, 2, 3}` has the unique 7-char `給點顏色噴漆店` tail (`x=0.150..0.208`).
      //     If none of rows 1..3 has a 7-char tail while row 0 is highlighted (e.g. `改裝商店` absent so `給點顏色噴漆店` is row 0!), check if row 0 tail has dark text strokes (`< 0.95`).
      const rowProbes = [MAP_ITEM_ROW0_SIG, MAP_ITEM_ROW1_PAYNSPRAY_SIG, MAP_ITEM_ROW2_SIG, MAP_ITEM_ROW3PLUS_SIG];
      let targetItemRow = 1; // standard GTA VI position (`2/12 給點顏色噴漆店 >`)
      const tail1 = matchPayNSprayTailAtRow(ctx, 1);
      const tail2 = matchPayNSprayTailAtRow(ctx, 2);
      const tail3 = matchPayNSprayTailAtRow(ctx, 3);
      const r0Pre = matchCvSig(ctx, MAP_ITEM_ROW0_SIG);
      const hasTailContrast = r0Pre >= 0.45 && Math.abs(r0Pre - probeBaseline) > 0.20 &&
        (Math.max(tail1, tail2, tail3) - Math.min(tail1, tail2, tail3) > 0.25);
      if (hasTailContrast) {
        if (tail1 >= 0.60 && tail1 >= tail2 && tail1 >= tail3) {
          targetItemRow = 1;
        } else if (tail2 >= 0.60 && tail2 >= tail1 && tail2 >= tail3) {
          targetItemRow = 2;
        } else if (tail3 >= 0.60 && tail3 >= tail1 && tail3 >= tail2) {
          targetItemRow = 3;
        }
      }

      for (let dStep = 0; dStep < targetItemRow; dStep++) {
        yield* tapMapBtn(["dpad_down"]);
        yield* waitNeutral(stepGapSec);
      }

      // Closed-loop alignment onto `targetItemRow` (`給點顏色噴漆店`)
      let bouncedZero = 0;
      for (let itemStep = 0; itemStep < 5 && elapsed < maxTotalSec - 2.2; itemStep++) {
        const scores = [
          matchCvSig(ctx, rowProbes[0]),
          matchCvSig(ctx, rowProbes[1]),
          matchCvSig(ctx, rowProbes[2]),
          matchCvSig(ctx, rowProbes[3]),
        ];
        const maxR = Math.max(scores[0], scores[1], scores[2], scores[3]);
        const minR = Math.min(scores[0], scores[1], scores[2], scores[3]);
        if (maxR < 0.35 || (maxR - minR) < 0.18 || Math.abs(maxR - probeBaseline) <= 0.15) {
          break;
        }
        const tSc = scores[Math.min(3, Math.max(0, targetItemRow))];
        if (tSc >= 0.40 && tSc >= maxR - 0.02) {
          break;
        }
        let curHighlightRow = 0;
        for (let k = 1; k < 4; k++) {
          if (scores[k] > scores[curHighlightRow]) curHighlightRow = k;
        }
        if (curHighlightRow < targetItemRow) {
          if (curHighlightRow === 0) bouncedZero++;
          yield* tapMapBtn(["dpad_down"]);
        } else if (bouncedZero >= 2) {
          bouncedZero = 0;
          yield* tapMapBtn(["dpad_down"]);
        } else {
          yield* tapMapBtn(["dpad_up"]);
        }
        yield* waitNeutral(stepGapSec);
      }

      yield* tapMapBtn(["dpad_right"]);
      yield* waitNeutral(stepGapSec);

      // FSM v232y (#3184 P0 #2 — E360 c03 Non-Atlas Rail-Before-Card Row 0 `巴爾塞羅` Cure):
      // When `minSellShopDistM >= 1000` (or `minBranchIndex >= 1` / `skipBranchNames` / `branchIndex >= 1`),
      // NEVER blindly press `cross` on Row 0 while only the `1/17` left rail is visible!
      // 1) Wait up to `1.35s` for the right-hand detail card OCR (breaking immediately on tick 1 when it arrives).
      // 2) Run a bounded wrap-safe distant-shop scan (`<= 6` rows, `dpad_down` + `1.25s` OCR-transition settle),
      //    skipping `沒有興趣`, `< minSellShopDistM`, `skipBranchNames`, AND unconditionally stepping past Row 0
      //    whenever `parsedDist === null` so `巴爾塞羅` (`152m`) is NEVER confirmed under `minSellShopDistM >= 1000`!
      // 3) Preserves `0` extra ticks when `minSellShopDistM === 0 && minBranchIndex === 0 && skipBranchNames.length === 0`.
      const nonAtlasBranchIdxInit = Math.max(0, Math.min(5, Math.floor(Number(c.branchIndex) || 0)));
      const nonAtlasSmartScan = Boolean(
        enforceMin1Km ||
        minSellShopDistM >= 1000.0 ||
        minBranchIndexCfg >= 1 ||
        skipBranchNamesArr.length > 0 ||
        nonAtlasBranchIdxInit >= 1
      );
      let nonAtlasBranchIdx = 0;
      let nonAtlasBranchName = extractBranchNameCardWp(ctx.obs);
      let nonAtlasBranchDistM = null;
      let nonAtlasSkippedUnparsedRow0 = false;
      let nonAtlasSkippedTooClose = 0;
      let nonAtlasStolenSedanConfirmed = false;
      if (nonAtlasSmartScan && elapsed < maxTotalSec - 1.5) {
        const readCompactOcrNa = (oNa) => {
          if (!oNa || typeof oNa !== "object") return "";
          const partsNa = [];
          const fldsNa = [oNa.v3LiveOCRSample, oNa.ocrText, oNa.hudText];
          for (let fi = 0; fi < fldsNa.length; fi++) {
            if (!fldsNa[fi]) continue;
            partsNa.push(Array.isArray(fldsNa[fi]) ? fldsNa[fi].join(" ") : String(fldsNa[fi]));
          }
          return partsNa.join(" ").replace(/\s+/g, "");
        };
        const nonAtlasCardWaitSec = (c.mapCardOcrWaitSec !== undefined && Number.isFinite(Number(c.mapCardOcrWaitSec)))
          ? Math.max(0.0, Math.min(2.0, Number(c.mapCardOcrWaitSec)))
          : 1.35;
        const nonAtlasDownSettleSec = (c.branchDownSettleSec !== undefined && Number.isFinite(Number(c.branchDownSettleSec)))
          ? Math.max(0.20, Number(c.branchDownSettleSec))
          : Math.max(stepGapSec, 2.20);

        // Wait neutrally for right-hand detail card if rail-only OCR (`1/17`) is currently displayed
        if (
          nonAtlasCardWaitSec > 0 &&
          readCompactOcrNa(ctx.obs) &&
          !hasRightHandPayNSprayCardOcrWp(ctx.obs) &&
          ctx.obs && (ctx.obs.s1 === "map" || ctx.obs.s1 === "menu")
        ) {
          let cwNa = 0.0;
          while (
            cwNa < nonAtlasCardWaitSec &&
            elapsed < maxTotalSec - 1.5 &&
            ctx.obs && (ctx.obs.s1 === "map" || ctx.obs.s1 === "menu") &&
            !hasRightHandPayNSprayCardOcrWp(ctx.obs)
          ) {
            const t0c = (typeof Date !== "undefined" && Date.now) ? Date.now() : 0;
            yield { buttons: [], stage: "map_waypoint", tag: "pos:set_paynspray_waypoint_wait" };
            const t1c = (typeof Date !== "undefined" && Date.now) ? Date.now() : 0;
            const wallC = (t0c > 0 && t1c >= t0c) ? ((t1c - t0c) / 1000.0) : 0;
            const dtC = (wallC >= 0.06 && wallC <= 2.5) ? wallC : stepDtWp(ctx.obs);
            cwNa += dtC;
            elapsed += dtC;
          }
        }

        // Helper: step down one branch row and settle up to `nonAtlasDownSettleSec` (breaking immediately on branch-name/OCR change!)
        function* stepDownBranchNonAtlas() {
          const preNaOcr = readCompactOcrNa(ctx.obs);
          const preNaName = extractBranchNameCardWp(ctx.obs);
          yield* tapMapBtn(["dpad_down"]);
          let swNa = 0.0;
          const settleCapNa = preNaOcr ? nonAtlasDownSettleSec : stepGapSec;
          while (swNa < settleCapNa && elapsed < maxTotalSec - 1.2) {
            const t0s = (typeof Date !== "undefined" && Date.now) ? Date.now() : 0;
            yield { buttons: [], stage: "map_waypoint", tag: "pos:set_paynspray_waypoint_wait" };
            const t1s = (typeof Date !== "undefined" && Date.now) ? Date.now() : 0;
            const wallS = (t0s > 0 && t1s >= t0s) ? ((t1s - t0s) / 1000.0) : 0;
            const dtS = (wallS >= 0.06 && wallS <= 2.5) ? wallS : stepDtWp(ctx.obs);
            swNa += dtS;
            elapsed += dtS;
            if ((swNa + 1e-6) >= 0.18) {
              const curNaName = extractBranchNameCardWp(ctx.obs);
              if (preNaName) {
                if (curNaName && curNaName !== preNaName) break;
                if (curNaName === preNaName) continue;
              }
              if (preNaOcr) {
                const curNaOcr = readCompactOcrNa(ctx.obs);
                if (curNaOcr && curNaOcr !== preNaOcr) break;
              }
            }
          }
        }

        let curIdxNa = 0;
        for (let bInit = 0; bInit < nonAtlasBranchIdxInit && elapsed < maxTotalSec - 1.5; bInit++) {
          yield* stepDownBranchNonAtlas();
          curIdxNa++;
        }

        const targetMinIdxNa = Math.max((enforceMin1Km && minSellBranchMiles > 0) ? 1 : 0, minBranchIndexCfg);
        const seenKeysNa = {};
        let prevOcrNa = "";
        let dupStreakNa = 0;
        const maxScanNa = Math.min(6, Math.max(1, 6 - curIdxNa));
        let hardAbortNa = null;
        for (let sNa = 0; sNa < maxScanNa && elapsed < maxTotalSec - 1.5; sNa++) {
          const cardNa = (C_mc && typeof C_mc.inspectPayNSprayMapCardOcr === "function")
            ? C_mc.inspectPayNSprayMapCardOcr(ctx.obs)
            : { hasCard: false, noVehicleOnFoot: false, explicitOwnText: false, heavyUnsellableCard: false, noInterestBranch: false, confirmedStolenSedan: false, distMiles: null };
          if (cardNa && cardNa.confirmedStolenSedan) {
            nonAtlasStolenSedanConfirmed = true;
          }
          if (cardNa && (cardNa.noVehicleOnFoot || cardNa.explicitOwnText || cardNa.heavyUnsellableCard)) {
            hardAbortNa = cardNa;
            break;
          }
          const curOcrNa = readCompactOcrNa(ctx.obs);
          const curNameNa = extractBranchNameCardWp(ctx.obs);
          const parsedDistMiNa = (cardNa && cardNa.distMiles !== undefined && cardNa.distMiles !== null && Number.isFinite(Number(cardNa.distMiles)))
            ? Number(cardNa.distMiles)
            : null;
          const parsedDistMNa = parsedDistMiNa !== null ? (parsedDistMiNa * 1609.344) : null;
          if (sNa > 0) {
            if ((curNameNa && seenKeysNa[curNameNa]) || (curOcrNa && prevOcrNa && curOcrNa === prevOcrNa)) {
              dupStreakNa++;
              if ((curNameNa && seenKeysNa[curNameNa]) || dupStreakNa >= 2) {
                nonAtlasBranchIdx = curIdxNa;
                nonAtlasBranchName = curNameNa;
                nonAtlasBranchDistM = parsedDistMNa !== null ? Math.round(parsedDistMNa) : null;
                break;
              }
            } else {
              dupStreakNa = 0;
            }
          }
          if (curNameNa) seenKeysNa[curNameNa] = true;
          prevOcrNa = curOcrNa;

          const noInterestNa = Boolean(cardNa && cardNa.noInterestBranch);
          const tooCloseNa = Boolean(
            enforceMin1Km && parsedDistMiNa !== null && (
              minSellShopDistM > 0 ? (parsedDistMNa < minSellShopDistM) : (parsedDistMiNa < minSellBranchMiles)
            )
          );
          const inSkipNameNa = Boolean(curNameNa && skipBranchNamesMap[curNameNa]);
          const needSkipRow0Na = Boolean(
            targetMinIdxNa > 0 &&
            parsedDistMiNa === null &&
            curIdxNa < targetMinIdxNa
          );
          const knownCloseBrickellNa = Boolean(
            enforceMin1Km &&
            minSellShopDistM >= 1000.0 &&
            parsedDistMiNa === null &&
            curIdxNa <= 1 &&
            curNameNa &&
            /^(?:巴爾|市中心)/.test(curNameNa)
          );
          nonAtlasBranchIdx = curIdxNa;
          nonAtlasBranchName = curNameNa;
          nonAtlasBranchDistM = parsedDistMNa !== null ? Math.round(parsedDistMNa) : null;

          if ((noInterestNa || tooCloseNa || inSkipNameNa || needSkipRow0Na || knownCloseBrickellNa) && sNa + 1 < maxScanNa && elapsed < maxTotalSec - 1.5) {
            if (tooCloseNa || inSkipNameNa || knownCloseBrickellNa || (needSkipRow0Na && curIdxNa > 0)) nonAtlasSkippedTooClose++;
            if ((needSkipRow0Na || knownCloseBrickellNa) && curIdxNa === 0) nonAtlasSkippedUnparsedRow0 = true;
            yield* stepDownBranchNonAtlas();
            curIdxNa++;
            continue;
          }
          break;
        }

        if (hardAbortNa) {
          for (let abC = 0; abC < 4 && elapsed < maxTotalSec && ctx.obs && (ctx.obs.s1 === "map" || ctx.obs.s1 === "menu"); abC++) {
            yield* tapMapBtn(["circle"]);
            yield* waitNeutral(0.40);
          }
          if (hardAbortNa.noVehicleOnFoot) {
            return { ok: false, reason: "mapcard_no_vehicle_on_foot", noVehicleOnFoot: true, abortVehicle: false, elapsed: elapsed };
          }
          return {
            ok: false,
            reason: hardAbortNa.explicitOwnText ? "mapcard_own_registered_car_abort" : "mapcard_unsellable_vehicle_abort",
            abortVehicle: true,
            ownCarProtected: Boolean(hardAbortNa.explicitOwnText),
            unsellableVehicle: Boolean(hardAbortNa.heavyUnsellableCard),
            elapsed: elapsed,
          };
        }
      }

      // 4c) Idempotent `移除目的地 ✕` Check & On-Map Post-`cross` Verification:
      //     (a) If `移除目的地 ✕` is ALREADY active BEFORE `cross`, skip `cross` so we NEVER toggle an existing Pay 'n' Spray waypoint OFF!
      //     (b) After pressing `cross`, verify `移除目的地 ✕` flipped active (`verifiedOnMap = true`) so a 1-star red police minimap flash
      //         in gameplay (`obs.gpsDetected === false`) never triggers Attempt 2 double-toggle!
      if (mainPauseDpadBlocked || isMainPauseOcrWp(ctx.obs)) {
        yield* bailOutMainPauseMenuWp();
        return { ok: false, reason: "aborted_main_pause_menu_cross_blocked", mainPauseAborted: true, elapsed: elapsed };
      }
      if (photoModeDetectedInWaypoint || isPhotoModeOcrWp(ctx.obs)) {
        if (!photoModeDetectedInWaypoint) yield* escapePhotoModeWp();
        return { ok: false, reason: "aborted_photo_mode_detected", photoModeDetected: true, elapsed: elapsed };
      }
      const alreadyMarkedOnMap = !c.allowToggleOff && isMapRemoveDestPromptActive(ctx, probeBaseline);
      let verifiedOnMap = alreadyMarkedOnMap;
      if (!alreadyMarkedOnMap) {
        yield* tapMapBtn(["cross"]);
        yield* waitNeutral(stepGapSec);
        if (isMapRemoveDestPromptActive(ctx, probeBaseline)) {
          verifiedOnMap = true;
        } else if (matchMapRemoveDestScore(ctx, probeBaseline) >= 0.28 && elapsed < maxTotalSec - 1.5) {
          yield* waitNeutral(0.25);
          if (isMapRemoveDestPromptActive(ctx, probeBaseline)) {
            verifiedOnMap = true;
          }
        }
      }

      // 5) Exit Map cleanly back to gameplay (ONLY press `options` if menu/map actually opened — NEVER toggle Pause ON from 3D gameplay!)
      const wasMenuOpenAtExit = Boolean(
        menuOpened ||
        isMapOrPauseObs(ctx.obs) ||
        isPauseLogoVisible(ctx, probeBaseline) ||
        matchCvSig(ctx, PAUSE_MENU_MAP_ROW_SIG) >= 0.48 ||
        matchCat5RailSig(ctx, probeBaseline) >= 0.48
      );
      if (wasMenuOpenAtExit) {
        yield* tapMapBtn(["options"]);
      }
      let exitWait = 0;
      while (exitWait < 1.25 && elapsed < maxTotalSec) {
        const stillMenu = isMapOrPauseObs(ctx.obs) ||
          isPauseLogoVisible(ctx, probeBaseline) ||
          matchCvSig(ctx, PAUSE_MENU_MAP_ROW_SIG) >= 0.50 ||
          matchCat5RailSig(ctx, probeBaseline) >= 0.50;
        if (!stillMenu) break;
        const t0 = (typeof Date !== "undefined" && Date.now) ? Date.now() : 0;
        yield { buttons: [], stage: "map_waypoint", tag: "pos:set_paynspray_waypoint_wait" };
        const t1 = (typeof Date !== "undefined" && Date.now) ? Date.now() : 0;
        const wallSec = (t0 > 0 && t1 >= t0) ? ((t1 - t0) / 1000.0) : 0;
        const dt = (wallSec >= 0.06 && wallSec <= 2.5) ? wallSec : stepDtWp(ctx.obs);
        exitWait += dt;
        elapsed += dt;
      }
      for (let backTry = 0; backTry < 4 && elapsed < maxTotalSec; backTry++) {
        const stillMenu = isMapOrPauseObs(ctx.obs) ||
          isPauseLogoVisible(ctx, probeBaseline) ||
          matchCvSig(ctx, PAUSE_MENU_MAP_ROW_SIG) >= 0.50 ||
          matchCat5RailSig(ctx, probeBaseline) >= 0.50;
        if (!stillMenu) break;
        yield* tapMapBtn(["circle"]);
        yield* waitNeutral(stepGapSec);
      }

      // 6) Closed-loop post-exit GPS verification (`verifiedOnMap === true || gpsDetected === true || minimapGpsConf >= 0.25`)
      let verifyWait = 0;
      const rawVerifyCap = Math.max(0.30, Number(c.gpsVerifyWaitSec !== undefined ? c.gpsVerifyWaitSec : 1.60));
      const verifyCap = verifiedOnMap ? Math.min(0.40, rawVerifyCap) : rawVerifyCap;
      while (verifyWait < verifyCap && elapsed < maxTotalSec) {
        if (hasVerifiedPurpleGpsRoute(ctx.obs, verifyConf)) {
          return {
            ok: true,
            reason: alreadyMarkedOnMap ? "paynspray_waypoint_already_set_on_map" : "paynspray_waypoint_set",
            verifiedGps: true,
            verifiedOnMap: verifiedOnMap,
            alreadySetOnMap: alreadyMarkedOnMap,
            branchIndex: nonAtlasBranchIdx,
            branchName: nonAtlasBranchName,
            distM: nonAtlasBranchDistM,
            skippedUnparsedRow0: nonAtlasSkippedUnparsedRow0,
            skippedTooCloseBranches: nonAtlasSkippedTooClose,
            stolenSedanConfirmed: nonAtlasStolenSedanConfirmed,
            cat5Matched: sawCat5Match,
            railDowns: lastDownsUsed,
            pauseUpSteps: pauseUpStepsUsed,
            attempts: attempt,
            elapsed: elapsed,
          };
        }
        const t0 = (typeof Date !== "undefined" && Date.now) ? Date.now() : 0;
        yield { buttons: [], stage: "map_waypoint", tag: "pos:set_paynspray_waypoint_wait" };
        const t1 = (typeof Date !== "undefined" && Date.now) ? Date.now() : 0;
        const wallSec = (t0 > 0 && t1 >= t0) ? ((t1 - t0) / 1000.0) : 0;
        const dt = (wallSec >= 0.06 && wallSec <= 2.5) ? wallSec : stepDtWp(ctx.obs);
        verifyWait += dt;
        elapsed += dt;
      }
      if (verifiedOnMap || hasVerifiedPurpleGpsRoute(ctx.obs, verifyConf)) {
        return {
          ok: true,
          reason: alreadyMarkedOnMap ? "paynspray_waypoint_already_set_on_map" : "paynspray_waypoint_set",
          verifiedGps: true,
          verifiedOnMap: verifiedOnMap,
          alreadySetOnMap: alreadyMarkedOnMap,
          branchIndex: nonAtlasBranchIdx,
          branchName: nonAtlasBranchName,
          distM: nonAtlasBranchDistM,
          skippedUnparsedRow0: nonAtlasSkippedUnparsedRow0,
          skippedTooCloseBranches: nonAtlasSkippedTooClose,
          stolenSedanConfirmed: nonAtlasStolenSedanConfirmed,
          cat5Matched: sawCat5Match,
          railDowns: lastDownsUsed,
          pauseUpSteps: pauseUpStepsUsed,
          attempts: attempt,
          elapsed: elapsed,
        };
      }
    }

    return {
      ok: false,
      reason: "paynspray_gps_not_confirmed",
      verifiedGps: false,
      cat5Matched: sawCat5Match,
      railDowns: lastDownsUsed,
      pauseUpSteps: pauseUpStepsUsed,
      attempts: maxRetries,
      elapsed: elapsed,
    };
  }

  const VEHICLE_LABEL_RE = /^(car|truck|vehicle|bus|suv|van|sedan|coupe|pickup|motorcycle|bike)$/i;

  function findVehicleDetection(obs) {
    if (!obs || typeof obs !== "object") return null;

    // 1) Fast-path: MinimalObs.nearestVeh [cx, cy, w, h, conf] from VisionV2.2 nearest non-minimap vehicle box
    if (Array.isArray(obs.nearestVeh) && obs.nearestVeh.length >= 4) {
      const cx = Number(obs.nearestVeh[0]);
      const cy = Number(obs.nearestVeh[1]);
      const w = Math.max(0, Number(obs.nearestVeh[2]) || 0);
      const h = Math.max(0, Number(obs.nearestVeh[3]) || 0);
      const conf = obs.nearestVeh.length >= 5 && Number.isFinite(Number(obs.nearestVeh[4]))
        ? Number(obs.nearestVeh[4])
        : 1.0;
      if (Number.isFinite(cx) && conf >= 0.25 && w > 0.01 && h > 0.01) {
        return {
          det: { label: "vehicle", cx: cx, cy: cy, w: w, h: h, conf: conf },
          cx: cx,
          cy: Number.isFinite(cy) ? cy : 0.6,
          w: w,
          h: h,
          area: w * h,
          conf: conf,
          source: "nearest_veh",
        };
      }
    }

    // 2) Full detections array fallback
    if (!Array.isArray(obs.detections) || obs.detections.length === 0) return null;
    let best = null;
    let bestScore = -1;
    for (let i = 0; i < obs.detections.length; i++) {
      const d = obs.detections[i];
      if (!d || typeof d !== "object") continue;
      if (d.isEgo === true) continue;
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
      const cy = d.cy !== undefined && Number.isFinite(Number(d.cy)) ? Number(d.cy) : 0.6;
      const w = Number(d.w) || 0.1;
      const h = Number(d.h) || 0.1;
      const area =
        d.area !== undefined && Number.isFinite(Number(d.area))
          ? Number(d.area)
          : w * h;
      const conf = d.conf !== undefined && Number.isFinite(Number(d.conf)) ? Number(d.conf) : 1.0;
      const score = area * conf;
      if (!best || score > bestScore) {
        best = { det: d, cx: cx, cy: cy, w: w, h: h, area: area, conf: conf, source: "detection" };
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
      (Array.isArray(obs.nearestVeh) && obs.nearestVeh.length >= 4) ||
      Array.isArray(obs.detections)
    );
  }

  // Pit Stop 55 (#708 Epoch 55 c06/c07 54s swimming `corridor_sf_drive` leak):
  // True whenever `潛水 R1` CV prompt is active OR `s1 === "in_water"` without seated vehicle proof
  // (`vehFrac < 0.08 && minimapGpsConf < 0.35 && !engineRunning`). Prevents `steal_car`, `pos:steal_getaway`,
  // and `opt_a_toggle_shield` (`pos:corridor_sf_drive`) from ever running while Jason is swimming!
  function isSwimmingWithoutCar(obs, ctx) {
    if (!obs || obs.s1 === "menu" || obs.s1 === "map") return false;
    const S_sw = globalThis.__FSM_SURVIVAL_SF__;
    if (S_sw && typeof S_sw.updateDryRoadAheadTracker === "function") {
      S_sw.updateDryRoadAheadTracker(obs, ctx);
    }
    // FSM v231 (#2771 — GPU > ML) + FSM v231d R2 (#2815 Red-Team) + FSM v232g (#2917 E336 wanted blue-flash veto)
    // + FSM v232l (#3014 E343 c04..c05 + E344 c01..c02 murky olive canal sustained dual-flank rescue):
    // Authoritative Tier-2 GPU `obs.dynamicTruth.physInWater` overrides raw ML `in_water`,
    // guarded by strict dry-concrete + flashing wanted-minimap belt-and-suspenders vetoes!
    const dtSw = (obs.dynamicTruth && typeof obs.dynamicTruth === "object") ? obs.dynamicTruth : null;
    if (dtSw && typeof dtSw.physInWater === "boolean") {
      // FSM v232d (#2878 E333 c06 P0): Explicit GTA VI swim HUD OCR (`潛水`/`浮上水面`/`上浮`/`游泳`)
      // ALWAYS proves swimming even when underwater pitch=+15° triggers GPU `skyZenithNotWater` (`physInWater=false`)!
      if ((Number(obs.minimapGpsConf) || 0) < 0.35 && hasSwimOcrInMission(obs)) {
        globalThis.__RECENT_SWIM_OCR_SEC__ = 3.0;
        return true;
      }
      if (S_sw && typeof S_sw.isDualFlankCanalWaterNow === "function" && S_sw.isDualFlankCanalWaterNow(obs, ctx)) {
        return true;
      }
      const dryConcreteSw = Boolean(S_sw && typeof S_sw.isStrictDryConcreteWaterVeto === "function" && S_sw.isStrictDryConcreteWaterVeto(obs));
      const wantedFlashDrySw = Boolean(S_sw && typeof S_sw.isWantedFlashAllWaterDryTarmacVeto === "function" && S_sw.isWantedFlashAllWaterDryTarmacVeto(obs, ctx));
      return Boolean(dtSw.physInWater === true && dtSw.physSeatedInCar !== true && !dryConcreteSw && !wantedFlashDrySw);
    }
    if ((Number(obs.minimapGpsConf) || 0) >= 0.35) return false;
    // v193 (E224 c10..c14): Explicit `潛水` OCR without active driving GPS ALWAYS proves swimming — EVEN when
    // dark water reflections spoof `s1 === "in_vehicle"`!
    if (hasSwimOcrInMission(obs)) {
      globalThis.__RECENT_SWIM_OCR_SEC__ = 3.0;
      return true;
    }
    if (obs.s1 === "in_vehicle") return false;
    const S = S_sw;
    const diveSc = (S && typeof S.matchSwimDivePromptCv === "function") ? S.matchSwimDivePromptCv(obs, ctx) : 0.0;
    // Pit Stop 75 (#808): Dry-land `minimapGeo` veto blocks false green-foliage `s1="in_water"`!
    if (S && typeof S.isDryLandMinimapVeto === "function" && S.isDryLandMinimapVeto(obs) && diveSc < 0.78) {
      return false;
    }
    // v211 Fix 1 (#2028 E267 EV1) + FSM v232g (#2917 E336 c07): Dry-asphalt blue-flash radar washout / all-1.0 flash veto.
    if (S && typeof S.isDryPoliceBlueFlashWaterVeto === "function" && S.isDryPoliceBlueFlashWaterVeto(obs, ctx, { divePromptSc: diveSc })) {
      return false;
    }
    if (S && typeof S.isWantedFlashAllWaterDryTarmacVeto === "function" && S.isWantedFlashAllWaterDryTarmacVeto(obs, ctx, { divePromptSc: diveSc })) {
      return false;
    }
    if (diveSc >= 0.66) {
      return true;
    }
    const noVehProof = (Number(obs.vehFrac) || 0) < 0.08 && !Boolean(obs.engineRunning);
    return Boolean(obs.s1 === "in_water" && noVehProof);
  }

  function hasOnFootCorridorObs(obs) {
    const C = globalThis.__FSM_DRIVING_CORE__;
    if (C && typeof C.hasActiveOnFootCorridorSensors === "function") {
      return C.hasActiveOnFootCorridorSensors(obs);
    }
    if (!obs || typeof obs !== "object") return false;
    if (Math.abs(Number(obs.roadFrac) || 0) > 1e-6) return true;
    if (Math.abs(Number(obs.roadCenterX) || 0) > 1e-6) return true;
    if (Array.isArray(obs.corridorRoad9)) {
      for (let i = 0; i < obs.corridorRoad9.length; i++) {
        if (Math.abs(Number(obs.corridorRoad9[i]) - 0.5) > 1e-6) return true;
      }
    }
    if (Array.isArray(obs.corridorDepth9)) {
      for (let i = 0; i < obs.corridorDepth9.length; i++) {
        if (Math.abs(Number(obs.corridorDepth9[i]) - 0.85) > 1e-6) return true;
      }
    }
    return false;
  }

  function isCenterBlockedOnFoot(obs, thresh) {
    const th = thresh !== undefined ? Number(thresh) : 0.30;
    const uC = (Array.isArray(obs && obs.upperHoodLCR) && obs.upperHoodLCR.length >= 2)
      ? Number(obs.upperHoodLCR[1])
      : 0.85;
    const d4 = (Array.isArray(obs && obs.corridorDepth9) && obs.corridorDepth9.length >= 5)
      ? Number(obs.corridorDepth9[4])
      : 0.85;
    return (Number.isFinite(uC) && uC < th) || (Number.isFinite(d4) && d4 < th);
  }

  function computePreferredScanSign(obs) {
    if (!obs || !Array.isArray(obs.corridorRoad9) || obs.corridorRoad9.length < 9) return 1;
    const leftR = (Number(obs.corridorRoad9[0]) || 0) + (Number(obs.corridorRoad9[1]) || 0) + (Number(obs.corridorRoad9[2]) || 0);
    const rightR = (Number(obs.corridorRoad9[6]) || 0) + (Number(obs.corridorRoad9[7]) || 0) + (Number(obs.corridorRoad9[8]) || 0);
    if (leftR > rightR + 0.30) return -1;
    if (rightR > leftR + 0.30) return 1;
    return 1;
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
    const nearVeh = findVehicleDetection(obs);
    if (
      nearVeh &&
      nearVeh.source === "nearest_veh" &&
      (nearVeh.w >= 0.24 || nearVeh.area >= (Number(o.nearDoorBoxAreaMin) || 0.16)) &&
      nearVeh.cx !== null &&
      Math.abs(nearVeh.cx - 0.5) <= 0.30
    ) {
      return "nearest_veh_near";
    }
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

  const BLIND_MATCHER_PROBE_MISSION_SIG = {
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

  function isTopdownHotwireActive(ctx) {
    if (!ctx || !ctx.obs || ctx.obs.s1 === "menu") return false;
    const obs = ctx.obs;
    const hasLiveObs = obs.gpsDetected !== undefined || obs.minimapGpsConf !== undefined || hasOnFootCorridorObs(obs);
    if (!hasLiveObs) return false;
    const tdSig = globalThis.HOTWIRE_TOPDOWN_R_RING_SIG;
    const fhSig = globalThis.HOTWIRE_FRONTHOOD_R_RING_SIG;
    const hrSig = globalThis.HOTWIRE_HIGHROOF_R_RING_SIG;
    const s1 = tdSig ? matchCvSig(ctx, tdSig) : 0.0;
    const s2 = fhSig ? matchCvSig(ctx, fhSig) : 0.0;
    const s3 = hrSig ? matchCvSig(ctx, hrSig) : 0.0;
    const sc = Math.max(s1, s2, s3);
    if (sc < 0.60) return false;
    const probeSc = matchCvSig(ctx, BLIND_MATCHER_PROBE_MISSION_SIG);
    if (Math.abs(sc - probeSc) <= 0.15) return false;
    return true;
  }

  function* steal_and_sell_car(ctx, cfg) {
    if (cfg && cfg.__warmupOnly === true) return { ok: true, warmup: true };
    const rawStepDt = makeMissionDtTracker();
    // v186 (#1575 E216 c17 f=262..296 `AIR_STL` cure): Track a 3.0s post-`loading` respawn grace timer so
    // brief `< 1.0s` respawn-blur `s1 === "in_vehicle"` flickers (no GPS/driving confirmation) NEVER abort
    // `runCombatEscapeSprint` or open an on-foot Pause Map (`$ 無載具可出售`)!
    let postLoadingGraceLeftSec = 0;
    let postLoadingInVehStreakSec = 0;
    let intentionalExitOrDragoutSinceSeat = false;
    let topDownOnFootProbeUsedThisPin = false;
    let tdWpCarryPedalSeated = false;
    let postMapAntiEjectProbesUsed = 0;
    globalThis.__FSM_RECENT_SEATED_NO_EXIT_SEC__ = isAlreadyInVehicle(ctx.obs) ? 0.0 : 999.0;
    globalThis.__FSM_SINCE_REAL_MAP_CLOSED_SEC__ = 999.0;
    globalThis.__FSM_POST_MAP_NO_EJECT_GRACE_SEC__ = 0.0;
    if (!(cfg && typeof cfg === "object" && cfg.preserveDistantWaypointLock === true)) {
      globalThis.__FSM_DISTANT_WAYPOINT_LOCKED__ = null;
    }
    function markIntentionalExitOrDragout() {
      intentionalExitOrDragoutSinceSeat = true;
      topDownOnFootProbeUsedThisPin = false;
      postMapAntiEjectProbesUsed = 0;
      globalThis.__FSM_RECENT_SEATED_NO_EXIT_SEC__ = 999.0;
      globalThis.__FSM_POST_MAP_NO_EJECT_GRACE_SEC__ = 0.0;
      globalThis.__FSM_SINCE_REAL_MAP_CLOSED_SEC__ = 999.0;
      globalThis.__FSM_RECENT_BOARDING_NO_EXIT_SEC__ = 0.0;
      globalThis.__FSM_PALM_SEATED_IGN_PROBES_USED__ = 0;
      globalThis.__FSM_PALM_SEATED_IGN_COOLDOWN_SEC__ = 0.0;
      globalThis.__FSM_MOTO_TRAP_ZERO_MM_SEC__ = 0.0;
      globalThis.__FSM_MOTO_TRAP_PIVOTS__ = 0;
      globalThis.__FSM_RECENT_STEAL_ATTEMPT_SEC__ = 0.0;
    }
    function clearDistantWaypointLock() {
      globalThis.__FSM_DISTANT_WAYPOINT_LOCKED__ = null;
    }
    function isMapMenuLoadingFadeObs(obsMml) {
      if (!obsMml || typeof obsMml !== "object") return false;
      if (obsMml.s1 === "map" || obsMml.s1 === "menu" || obsMml.s1 === "cutscene") return true;
      if (obsMml.s1 === "loading") {
        const C_mml = globalThis.__FSM_DRIVING_CORE__;
        if (C_mml && typeof C_mml.detectPauseOrMapMenuOcr === "function" && C_mml.detectPauseOrMapMenuOcr(obsMml)) {
          return true;
        }
      }
      return false;
    }
    function updatePostLoadingGrace(obsPl, dtPl) {
      if (!obsPl) return;
      const d = (dtPl !== undefined && Number.isFinite(dtPl) && dtPl >= 0) ? dtPl : 0;
      if (obsPl.s1 === "loading") {
        if (isMapMenuLoadingFadeObs(obsPl)) {
          return;
        }
        postLoadingGraceLeftSec = 3.0;
        postLoadingInVehStreakSec = 0;
        markIntentionalExitOrDragout();
        clearDistantWaypointLock();
        globalThis.__FSM_VEHICLE_EVER_MOVED__ = false;
        globalThis.__BOARDED_NON_RED_CAR_SEC__ = 0;
        globalThis.__FSM_CONTINUOUS_SEATED_DRIVE_SEC__ = 0;
        globalThis.__FSM_REV_WIN_STATE__ = null;
        globalThis.__FSM_FENCE_DETOUR_STATE__ = null;
        return;
      }
      if (postLoadingGraceLeftSec > 0) {
        postLoadingGraceLeftSec = Math.max(0, postLoadingGraceLeftSec - d);
        if (obsPl.s1 === "in_vehicle") {
          postLoadingInVehStreakSec += d;
        } else {
          postLoadingInVehStreakSec = 0;
        }
      } else {
        postLoadingInVehStreakSec = 0;
      }
    }
    const stepDt = function (obsDt) {
      const d = rawStepDt(obsDt);
      updatePostLoadingGrace(obsDt, d);
      isSunnyFalseSeatedOverrideActive(obsDt, d, ctx && ctx.stepCount);
      if (obsDt && typeof obsDt === "object") {
        const dtSeatedStep = readDynTruthMission(obsDt);
        const mapMenuFreezeStep = isMapMenuLoadingFadeObs(obsDt);
        const seatedStepNow = Boolean(
          obsDt.s1 !== "loading" && obsDt.s1 !== "in_water" && obsDt.s1 !== "in_combat" &&
          obsDt.protagonistStandingVisible !== true && (
            (dtSeatedStep !== null && dtSeatedStep.physSeatedInCar === true) ||
            (dtSeatedStep === null && obsDt.s1 === "in_vehicle")
          )
        );
        if (obsDt.s1 === "in_water" || obsDt.s1 === "in_combat" || obsDt.protagonistStandingVisible === true) {
          markIntentionalExitOrDragout();
        } else if (seatedStepNow) {
          globalThis.__FSM_RECENT_SEATED_NO_EXIT_SEC__ = 0.0;
          intentionalExitOrDragoutSinceSeat = false;
          topDownOnFootProbeUsedThisPin = false;
        } else if (!mapMenuFreezeStep && Number.isFinite(Number(globalThis.__FSM_RECENT_SEATED_NO_EXIT_SEC__))) {
          globalThis.__FSM_RECENT_SEATED_NO_EXIT_SEC__ = Math.min(999.0, Number(globalThis.__FSM_RECENT_SEATED_NO_EXIT_SEC__) + d);
        }
        if (!mapMenuFreezeStep) {
          if (Number.isFinite(Number(globalThis.__FSM_SINCE_REAL_MAP_CLOSED_SEC__))) {
            globalThis.__FSM_SINCE_REAL_MAP_CLOSED_SEC__ = Math.min(999.0, Number(globalThis.__FSM_SINCE_REAL_MAP_CLOSED_SEC__) + d);
          }
          if (Number(globalThis.__FSM_POST_MAP_NO_EJECT_GRACE_SEC__) > 0) {
            globalThis.__FSM_POST_MAP_NO_EJECT_GRACE_SEC__ = Math.max(0.0, Number(globalThis.__FSM_POST_MAP_NO_EJECT_GRACE_SEC__) - d);
          }
          if (Number(globalThis.__FSM_RECENT_BOARDING_NO_EXIT_SEC__) > 0) {
            globalThis.__FSM_RECENT_BOARDING_NO_EXIT_SEC__ = Math.max(0.0, Number(globalThis.__FSM_RECENT_BOARDING_NO_EXIT_SEC__) - d);
          }
          if (Number(globalThis.__FSM_PALM_SEATED_IGN_COOLDOWN_SEC__) > 0) {
            globalThis.__FSM_PALM_SEATED_IGN_COOLDOWN_SEC__ = Math.max(0.0, Number(globalThis.__FSM_PALM_SEATED_IGN_COOLDOWN_SEC__) - d);
          }
        }
        if (obsDt.engineRunning === true || (dtSeatedStep && dtSeatedStep.physEngineActive === true)) {
          globalThis.__FSM_RECENT_BOARDING_NO_EXIT_SEC__ = 0.0;
          globalThis.__FSM_PALM_SEATED_IGN_PROBES_USED__ = 0;
          globalThis.__FSM_PALM_SEATED_IGN_COOLDOWN_SEC__ = 0.0;
        } else if (dtSeatedStep && dtSeatedStep.physSeatedInCar === true && dtSeatedStep.physEngineActive === false && obsDt.protagonistStandingVisible !== true && !(Number(globalThis.__FSM_PALM_SEATED_IGN_COOLDOWN_SEC__) > 0.0)) {
          globalThis.__FSM_RECENT_BOARDING_NO_EXIT_SEC__ = Math.max(Number(globalThis.__FSM_RECENT_BOARDING_NO_EXIT_SEC__) || 0.0, 12.0);
        }
      }
      return d;
    };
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
      scanSec: 3.5,
      scanOnFirstAttempt: undefined,
      scanRx: 0.45,
      scanGentleWalk: false,
      scanWalkLy: -0.25,
      scanVehFracMin: 0.06,
      scanLowerVehMin: 0.04,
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
      maxSearchAttempts: 2,
      maxDriveRetries: undefined,
      skipWake: false,
      postStealGetawaySec: 1.2,
      postStealGetawayR2: 0.65,
      autoMarkPayNSpray: false,
      gpsAlreadyActiveConf: 0.35,
      driveSliceSec: 20.0,
      driveExitOnFootFrames: 150,
      driveExitOnFootSec: 3.5,
      onFootBlockThresh: 0.30,
      nearDoorBoxAreaMin: 0.20,
      maxDriveSlices: 12,
      sellMenuTimeoutSec: 18.0,
      sellMenuDownSteps: 3,
    }, c);

    const continuous = c.continuous !== false && !globalShadow;

    const summary = {
      cycles: 0,
      alreadyInVehicle: isAlreadyInVehicle(ctx.obs),
      approached: false,
      searchAttempts: 0,
      driveRetries: 0,
      lastCarSpotReason: null,
      lastNearDoorReason: null,
      stolen: false,
      payNSprayMarked: false,
      payNSpraySkippedAlreadyActive: false,
      driveSlices: 0,
      hotwireCount: 0,
      survivalRecoveries: 0,
      sold: false,
    };

    const startedOnFoot =
      ctx.obs.s1 === "on_foot" ||
      ctx.obs.s1 === "unknown" ||
      ctx.obs.s1 === "in_combat" ||
      ctx.obs.s1 === "indoors";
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

    function hasCredibleVehicleGps(obs) {
      if (!obs || obs.s1 === "map" || (obs.s1 === "menu" && !isFalseMenuLiveDriveMission(obs))) return false;
      // FSM v231b (#2794/#2796 E328 c08 34.0s mission_continuous_idle P0 cure):
      // GPU V3DynamicTruth `physSeatedInCar === false` strictly overrides faint minimap GPS shimmer while on foot!
      if (obs.dynamicTruth && typeof obs.dynamicTruth === "object" && obs.dynamicTruth.physSeatedInCar === false) {
        return false;
      }
      if (obs.s1 === "on_foot" && onFootSettleGpsCooldownSec > 0) return false;
      const gpsRaw = hasRealGps(obs, 0.35);
      if (!gpsRaw) return false;
      // Reject cyan water pool / shop icon / stale outside-door GPS when on foot with no ego vehicle!
      if (obs.s1 === "on_foot") {
        const hasVehSeg = obs.vehFrac !== undefined && Number(obs.vehFrac) >= 0 &&
          obs.lowerCenterVehFrac !== undefined && Number(obs.lowerCenterVehFrac) >= 0;
        if (hasVehSeg && Number(obs.vehFrac) < 0.08 && Number(obs.lowerCenterVehFrac) < 0.08) {
          return false;
        }
        // v177 (#1490 E207 c16) + v225h (#2325 E292 c01): Live Swift omits `lowerCenterVehFrac`; check live Stage-5.3 `obs.traffic`
        // AND NEVER treat standing on foot next to our Own Red Personal SUV (`ownRedSuvRisk || redFrac>=0.12`) as seated GPS!
        const trGps = (obs.traffic && typeof obs.traffic === "object") ? obs.traffic : null;
        const evGps = (trGps && trGps.egoVehicle && typeof trGps.egoVehicle === "object") ? trGps.egoVehicle : null;
        if (evGps && (evGps.egoOwnRedSuvRisk === true || (Number(evGps.egoRedFrac) || 0) >= 0.12)) {
          return false;
        }
        if (
          trGps &&
          trGps.egoCarVisible === false &&
          (!Number.isFinite(Number(trGps.egoCarCoverage)) || Number(trGps.egoCarCoverage) <= 0.08) &&
          (!evGps || !Number.isFinite(Number(evGps.egoHeightFrac)) || Number(evGps.egoHeightFrac) <= 0.05) &&
          (obs.vehFrac === undefined || obs.vehFrac === null || Number(obs.vehFrac) < 0.08)
        ) {
          return false;
        }
      }
      return true;
    }

    let onFootSettleGpsCooldownSec = 0.0;
    let causalVehicleLatched = hasCredibleVehicleGps(ctx.obs);
    let sinceLastGpsTopSec = causalVehicleLatched ? 0.0 : 999.0;
    let waypointFailCooldownSec = 0;
    let consecutiveApproachTimeouts = 0;
    let railingUturnCount = 0;
    let consecutiveStealFails = 0;
    let consecutiveKeyCloneLiveRetries = 0;
    let skipApproachForKeyCloneRetry = false;
    let consecutivePhantomStealAborts = 0;
    let consecutiveTooFarAborts = 0;
    let failedWalkawayCount = 0;
    let trunkFlankAttempts = 0;
    let suppressFlankingNext = false;
    let relevelHorizonTotalSec = 0;
    let relevelAltPitchSign = -1.0;
    let onFootNoVehicleSec = 0;
    let switchSeatFailCooldownSec = 0;
    let missionWreckedFrozenSec = 0;
    let missionWreckedTriTried = false;
    let courtyardBreakouts = 0;
    // v143-pit168 (#1167 hot-load hygiene) + v146-pit173 (#1187 high-centered state hygiene):
    // Clear cross-call accumulators on skill entry so live hot-load is 100% self-contained!
    globalThis.__FSM_SEATED_FROZEN_WALK_SEC__ = 0;
    globalThis.__FSM_HIGH_CENTERED_STATE__ = { zeroFlowSec: 0, failedUnstucks: 0, moveResetSec: 0, evadeInterrupted: false };
    globalThis.__FSM_CANOPY_STUCK_STATE__ = { stuckSec: 0, trapCycles: 0, progressSec: 0, anchorHudMiles: null };
    globalThis.__FSM_VEHICLE_EVER_MOVED__ = false;
    globalThis.__V230_DEAD_ENGINE_IGN_ATTEMPTS__ = 0;
    globalThis.__V230_DEAD_ENGINE_TOTAL_SEC__ = 0.0;
    globalThis.__V230_FAST_DEAD_ENGINE_ATTEMPTS__ = 0;
    globalThis.__V230_NEVER_MOVED_DEAD_SEC__ = 0.0;
    globalThis.__V233F_CAM_SPUN_REVERSE_PROBE__ = false;
    globalThis.__FSM_MAP_CHECKED_UNMOVED_CAR__ = false;
    globalThis.__V230_ALL_AROUND_BOXED_SEC__ = 0.0;
    globalThis.__POST_REJECT_WALK_CLEAR_SEC__ = 0.0;
    globalThis.__SWIM_SEAWALL_LADDER_CLIMB_LOCK_SEC__ = 0.0;
    globalThis.__SWIM_LADDER_POST_GRACE_SEC__ = 0.0;
    globalThis.__DEAD_STOPPED_LOCKPICK_STREAK__ = 0;
    globalThis.__FSM_HUD_DIST_STATE__ = null;
    globalThis.__SHOP_STOLEN_CAR_VERIFIED__ = false;
    function didMapActuallyCheckUnmovedCar(wpRes) {
      return Boolean(
        wpRes &&
        !wpRes.skipped &&
        !wpRes.bypassed &&
        wpRes.phoneDetected !== true &&
        wpRes.reason !== "skipped_on_foot_not_in_vehicle" &&
        wpRes.reason !== "skipped_in_water_not_in_vehicle" &&
        wpRes.reason !== "aborted_on_foot_no_pause" &&
        wpRes.reason !== "aborted_ifruit_smartphone_detected" &&
        wpRes.reason !== "map_did_not_open_from_pause" &&
        wpRes.reason !== "waypoint_shadow_bypass"
      );
    }
    function clearDeadEngineAndEverMovedMissionGlobals() {
      globalThis.__FSM_VEHICLE_EVER_MOVED__ = false;
      globalThis.__V230_DEAD_ENGINE_IGN_ATTEMPTS__ = 0;
      globalThis.__V230_DEAD_ENGINE_TOTAL_SEC__ = 0.0;
      globalThis.__V230_FAST_DEAD_ENGINE_ATTEMPTS__ = 0;
      globalThis.__V230_NEVER_MOVED_DEAD_SEC__ = 0.0;
      globalThis.__V233F_CAM_SPUN_REVERSE_PROBE__ = false;
      globalThis.__FSM_MAP_CHECKED_UNMOVED_CAR__ = false;
      globalThis.__V230_ALL_AROUND_BOXED_SEC__ = 0.0;
      globalThis.__POST_REJECT_WALK_CLEAR_SEC__ = 0.0;
      globalThis.__DEAD_STOPPED_LOCKPICK_STREAK__ = 0;
    }
    // FSM v232i (#2951 P0 #1A + P1 #1B):
    // 1) Track recently driven running car without intentional `△` exit (`__FSM_RECENT_RUNNING_CAR_NO_TRI_SEC__`),
    //    so dense tree canopy occlusion (`E338 c07..c10`) can recover via K6-clean reverse/gas probe inside `mouse_maze_escape`.
    // 2) Enforce `>= 3` ticks AND `>= 0.15s` `1b` barrier after EVERY `3f` exit (`0` `3f -> 2*` in both 60Hz & 30fps logs!).
    function armRecentRunningCarNoTri() {
      globalThis.__FSM_RECENT_RUNNING_CAR_NO_TRI_SEC__ = 45.0;
    }
    function clearRecentRunningCarNoTri() {
      globalThis.__FSM_RECENT_RUNNING_CAR_NO_TRI_SEC__ = 0.0;
    }
    function armPost3f1bBarrier(ticks, sec) {
      const tReq = Math.max(3, Math.floor(Number(ticks) || 3));
      const sReq = Math.max(0.15, Number(sec) || 0.15);
      globalThis.__FSM_REQUIRE_1B_SCAN_TICKS__ = Math.max(Number(globalThis.__FSM_REQUIRE_1B_SCAN_TICKS__) || 0, tReq);
      globalThis.__FSM_REQUIRE_1B_SCAN_SEC__ = Math.max(Number(globalThis.__FSM_REQUIRE_1B_SCAN_SEC__) || 0.0, sReq);
    }
    // FSM v232j (#2965 P1 #4 — Post-Bailout `20s` Spatial Blacklist):
    // Push `{ fwdM: 0, latM: 0, ttlSec: 20.0, radiusM: 5.5 }` into `__FSM_BLACKLISTED_CARS__` and prune
    // `__FSM_REMEMBERED_CARS__` within `6.0m` on EVERY intentional car bailout so Jason never re-locks the same pinned car!
    function blacklistBailedOutCarMission(ttlSec, radiusM) {
      const dur = Number.isFinite(Number(ttlSec)) ? Math.max(15.0, Number(ttlSec)) : 20.0;
      const rad = Number.isFinite(Number(radiusM)) ? Math.max(4.0, Number(radiusM)) : 5.5;
      if (!Array.isArray(globalThis.__FSM_BLACKLISTED_CARS__)) globalThis.__FSM_BLACKLISTED_CARS__ = [];
      const blArr = globalThis.__FSM_BLACKLISTED_CARS__;
      let merged = false;
      for (let bi = 0; bi < blArr.length; bi++) {
        if (blArr[bi] && Math.hypot(Number(blArr[bi].fwdM) || 0, Number(blArr[bi].latM) || 0) <= 3.5) {
          blArr[bi].fwdM = 0.0;
          blArr[bi].latM = 0.0;
          blArr[bi].ttlSec = Math.max(Number(blArr[bi].ttlSec) || 0, dur);
          blArr[bi].radiusM = Math.max(Number(blArr[bi].radiusM) || 0, rad);
          merged = true;
          break;
        }
      }
      if (!merged) {
        blArr.push({ fwdM: 0.0, latM: 0.0, ttlSec: dur, radiusM: rad });
        if (blArr.length > 8) blArr.shift();
      }
      if (Array.isArray(globalThis.__FSM_REMEMBERED_CARS__)) {
        const remArr = globalThis.__FSM_REMEMBERED_CARS__;
        for (let ri = remArr.length - 1; ri >= 0; ri--) {
          if (remArr[ri] && Math.hypot(Number(remArr[ri].fwdM) || 0, Number(remArr[ri].latM) || 0) <= 6.0) {
            remArr.splice(ri, 1);
          }
        }
      }
      globalThis.__FSM_BEV_TARGET__ = null;
      globalThis.__FSM_FORCE_ACQUIRE_SEARCH__ = true;
      if (globalThis.__FSM_LOCK_SPATIAL__ && typeof globalThis.__FSM_LOCK_SPATIAL__.armPostBailoutReboardLockout === "function") {
        globalThis.__FSM_LOCK_SPATIAL__.armPostBailoutReboardLockout(18.0);
      } else {
        globalThis.__FSM_POST_BAILOUT_REBOARD_LOCKOUT__ = { active: true, ttlSec: 18.0, walkedM: 0.0, lowVehSec: 0.0, lastStep: -1 };
      }
    }
    function isTransientOverheadOrSeatedOnFootMission(obsT) {
      if (!obsT || typeof obsT !== "object") return false;
      if (obsT.s1 !== "on_foot") return false;
      if (globalThis.__FSM_VEHICLE_EVER_MOVED__ === true) return false;
      const trT = (obsT.traffic && typeof obsT.traffic === "object") ? obsT.traffic : null;
      const ownRedT = Boolean(
        (obsT.egoVehicle && obsT.egoVehicle.egoOwnRedSuvRisk === true) ||
        (trT && trT.egoOwnRedSuvRisk === true) ||
        (trT && trT.egoVehicle && trT.egoVehicle.egoOwnRedSuvRisk === true) ||
        obsT.egoOwnRedSuvRisk === true
      );
      if (ownRedT) return false;
      if (trT && trT.egoCarVisible === true && (Number(trT.egoCarCoverage) || 0) >= 0.35) {
        return true;
      }
      const bevT = (obsT.bev && typeof obsT.bev === "object")
        ? obsT.bev
        : ((obsT.bev25cm && typeof obsT.bev25cm === "object") ? obsT.bev25cm : null);
      const pitT = (bevT && Number.isFinite(Number(bevT.pitchDeg))) ? Number(bevT.pitchDeg) : 0.0;
      const hasMmT = obsT.minimapDiff !== undefined && obsT.minimapDiff !== null && Number.isFinite(Number(obsT.minimapDiff));
      const mmT = hasMmT ? Number(obsT.minimapDiff) : 99.0;
      const hasFlwT = obsT.flowMagMean !== undefined && obsT.flowMagMean !== null && Number.isFinite(Number(obsT.flowMagMean));
      const flwT = hasFlwT ? Number(obsT.flowMagMean) : 99.0;
      return Boolean(pitT <= -28.0 && (!hasMmT || mmT < 1.0) && (!hasFlwT || flwT < 0.006));
    }
    function clearStolenSedanConfirmation(preserveDeadEngineCounters) {
      summary.stolenSedanConfirmed = false;
      globalThis.__CONFIRMED_STOLEN_SEDAN_IN_SEAT__ = false;
      globalThis.__FSM_VERIFIED_CAR_MAP_OK__ = false;
      globalThis.__SHOP_STOLEN_CAR_VERIFIED__ = false;
      globalThis.__FSM_HIGH_CENTERED_STATE__ = { zeroFlowSec: 0, failedUnstucks: 0, moveResetSec: 0, evadeInterrupted: false };
      globalThis.__FSM_CANOPY_STUCK_STATE__ = { stuckSec: 0, trapCycles: 0, progressSec: 0, anchorHudMiles: null };
      if (preserveDeadEngineCounters !== true) {
        clearDeadEngineAndEverMovedMissionGlobals();
      }
      globalThis.__BOARDED_NON_RED_CAR_SEC__ = 0;
      globalThis.__FSM_CONTINUOUS_SEATED_DRIVE_SEC__ = 0;
      globalThis.__FSM_REV_WIN_STATE__ = null;
      globalThis.__FSM_FENCE_DETOUR_STATE__ = null;
      globalThis.__FSM_HUD_DIST_STATE__ = null;
    }
    // v194 (E225 c11/c14/c15): Shared mission-level Mid-Drive Lockpick Hard-Veto & Police-Bailout Hard-Veto helpers!
    function getActiveHudDistMilesMission(obsM) {
      const C_hd = globalThis.__FSM_DRIVING_CORE__;
      if (obsM && obsM.s1 !== "map" && obsM.s1 !== "menu" && C_hd && typeof C_hd.parsePayNSprayDistanceMiles === "function") {
        const rawM = C_hd.parsePayNSprayDistanceMiles(obsM);
        const valM = (typeof rawM === "number" && Number.isFinite(rawM))
          ? rawM
          : (rawM && Number.isFinite(Number(rawM.miles)) ? Number(rawM.miles) : null);
        if (valM !== null) {
          globalThis.__FSM_HUD_DIST_STATE__ = { miles: valM, staleSec: 0 };
          return valM;
        }
      }
      const stM = (globalThis.__FSM_HUD_DIST_STATE__ && typeof globalThis.__FSM_HUD_DIST_STATE__ === "object")
        ? globalThis.__FSM_HUD_DIST_STATE__
        : null;
      if (stM && Number.isFinite(Number(stM.miles)) && Number(stM.staleSec) <= 40.0) {
        return Number(stM.miles);
      }
      return null;
    }
    function isMidDriveLockpickVetoedMission(obsM, payNSprayMarkedFlag) {
      if (Number(obsM && obsM.qteCls) === 2) return false;
      if (globalThis.__FSM_VEHICLE_EVER_MOVED__ === true) return true;
      const hudM = getActiveHudDistMilesMission(obsM);
      const gpsM = Boolean(hasCredibleVehicleGps(obsM) || payNSprayMarkedFlag);
      return Boolean(gpsM && hudM !== null && hudM < 0.50);
    }
    function isPoliceActiveForBailoutMission(obsM, ctxM) {
      if (!obsM || typeof obsM !== "object") return false;
      const S_pb = globalThis.__FSM_SURVIVAL_SF__;
      if (S_pb && typeof S_pb.isWantedNow === "function" && S_pb.isWantedNow(obsM, ctxM)) return true;
      if (S_pb && typeof S_pb.isWantedForMapGuard === "function" && S_pb.isWantedForMapGuard(obsM, ctxM)) return true;
      if (obsM.isWanted === true || Number(obsM.wantedLevel) > 0) return true;
      if (Array.isArray(obsM.s1ActiveStates) && obsM.s1ActiveStates.some((st) => String(st || "").toLowerCase() === "is_wanted")) return true;
      if (obsM.audio && Number.isFinite(Number(obsM.audio.siren)) && Number(obsM.audio.siren) >= 0.35) return true;
      const mgPb = (obsM.minimapGeo && typeof obsM.minimapGeo === "object") ? obsM.minimapGeo : null;
      if (mgPb && mgPb.landConf !== undefined && mgPb.landConf !== null && Number(mgPb.landConf) === 0 && (hasCredibleVehicleGps(obsM) || obsM.s1 === "in_vehicle")) {
        return true;
      }
      // v198 P1 (E229 c14..c15@712 pillar camera-clip `s1="on_foot"` + `w=[1,1,1]` -> `abandon_stubborn_car_tri` BUSTED!):
      // Hard-veto `abandon_stubborn_car_tri`/`exit`/`walk` on live `w111` solid royal-blue 1★ minimap flash (even during
      // pillar camera-clip `s1="on_foot"` flickers!) AND on non-zombie step-decayed `__INVEH_POLICE_BLUE_FLASH_SEC__` /
      // `__INVEH_POLICE_FLASH_VETO_SEC__` latches from `opt_a_toggle_shield`!
      const stepM = (ctxM && ctxM.stepCount !== undefined && ctxM.stepCount !== null && Number.isFinite(Number(ctxM.stepCount)))
        ? Number(ctxM.stepCount)
        : ((typeof __stepCount === "number" && Number.isFinite(__stepCount)) ? __stepCount : NaN);
      const tSecM = (obsM.tSec !== undefined && obsM.tSec !== null && Number.isFinite(Number(obsM.tSec))) ? Number(obsM.tSec) : NaN;
      const solidBlueMissionNow = Boolean(
        obsM.s1 !== "in_water" &&
        obsM.s1 !== "loading" &&
        obsM.s1 !== "cutscene" &&
        obsM.s1 !== "menu" &&
        obsM.s1 !== "map" &&
        mgPb &&
        (Number(mgPb.waterAhead) || 0) >= 0.90 &&
        (Number(mgPb.waterLeft) || 0) >= 0.90 &&
        (Number(mgPb.waterRight) || 0) >= 0.90 &&
        (Number(obsM.waterFrac) || 0) < 0.08
      );
      if (solidBlueMissionNow) {
        globalThis.__INVEH_POLICE_BLUE_FLASH_SEC__ = 6.0;
        globalThis.__INVEH_POLICE_FLASH_VETO_SEC__ = 6.0;
        globalThis.__INVEH_POLICE_ONFOOT_CLEAR_SEC__ = 0;
        if (Number.isFinite(stepM)) globalThis.__INVEH_POLICE_LAST_STEP__ = stepM;
        if (Number.isFinite(tSecM)) globalThis.__INVEH_POLICE_LAST_TSEC__ = tSecM;
        return true;
      }
      // Decay cross-slice latches by stepDelta*dt / tSec (live-Swift `__stepCount` parity!) before reading them
      const curBlueM = Number(globalThis.__INVEH_POLICE_BLUE_FLASH_SEC__) || 0;
      const curFlashM = Number(globalThis.__INVEH_POLICE_FLASH_VETO_SEC__) || 0;
      if (curBlueM > 0 || curFlashM > 0) {
        const dtM = stepDt(obsM);
        const lastStepM = Number.isFinite(Number(globalThis.__INVEH_POLICE_LAST_STEP__)) ? Number(globalThis.__INVEH_POLICE_LAST_STEP__) : -1;
        const lastTSecM = Number.isFinite(Number(globalThis.__INVEH_POLICE_LAST_TSEC__)) ? Number(globalThis.__INVEH_POLICE_LAST_TSEC__) : -1;
        let decM = 0;
        if (Number.isFinite(stepM) && stepM !== lastStepM) {
          decM = (lastStepM >= 0 && stepM > lastStepM) ? Math.min(stepM - lastStepM, 10000) * dtM : dtM;
          globalThis.__INVEH_POLICE_LAST_STEP__ = stepM;
        }
        if (Number.isFinite(tSecM)) {
          if (lastTSecM >= 0 && tSecM > lastTSecM) {
            decM = Math.max(decM, Math.min(tSecM - lastTSecM, 60.0));
          }
          globalThis.__INVEH_POLICE_LAST_TSEC__ = tSecM;
        }
        if (decM > 0) {
          globalThis.__INVEH_POLICE_BLUE_FLASH_SEC__ = Math.max(0, curBlueM - decM);
          globalThis.__INVEH_POLICE_FLASH_VETO_SEC__ = Math.max(0, curFlashM - decM);
        }
        if ((Number(globalThis.__INVEH_POLICE_BLUE_FLASH_SEC__) || 0) > 0 || (Number(globalThis.__INVEH_POLICE_FLASH_VETO_SEC__) || 0) > 0) {
          return true;
        }
      }
      const ocrPb = Array.isArray(obsM.v3LiveOCRSample) ? obsM.v3LiveOCRSample.join(" ") : "";
      if (/犯罪行為遭通報|通緝|警方/.test(ocrPb)) return true;
      return false;
    }
    // v154-pit181 (#1234/#1235 E181 c05->c07): Road-guided, water-safe post-bailout walkaway!
    // Replaces blind constant `{lx:0.45, rx:0.25}` (which arced 180° into the boatyard dumpster!) with
    // `minimapGeo` water-cliff shield -> `corridorRoad9`-weighted asphalt escape (`|rx| <= 0.40`, `buttons: ["cross"]`,
    // sidestepping front walls when `d9[4] < 0.26`) so Jason cleanly exits commercial yards onto the main sedan avenue!
    function computeRoadGuidedWalkawayAction(obs, fallbackSign) {
      const sign = (fallbackSign !== undefined && Number(fallbackSign) < 0) ? -1.0 : 1.0;
      const C_wa = globalThis.__FSM_DRIVING_CORE__;
      const geoWa = (C_wa && typeof C_wa.readMinimapGeoShield === "function") ? C_wa.readMinimapGeoShield(obs) : null;
      if (geoWa && (geoWa.cliffActive || geoWa.waterAhead >= 0.15 || (geoWa.waterLeft + geoWa.waterRight) >= 0.70)) {
        const safeS = geoWa.safeSign >= 0 ? 1.0 : -1.0;
        return {
          lx: Number((0.80 * safeS).toFixed(2)),
          ly: geoWa.waterAhead >= 0.15 ? 0.0 : -0.35,
          rx: Number((0.40 * safeS).toFixed(2)),
          ry: 0, r2: 0, l2: 0,
          buttons: [],
          stage: "on_foot",
          tag: "pos:own_car_or_nonsedan_walkaway",
        };
      }
      const r9 = Array.isArray(obs && obs.corridorRoad9) && obs.corridorRoad9.length >= 9 ? obs.corridorRoad9 : null;
      const d9 = Array.isArray(obs && obs.corridorDepth9) && obs.corridorDepth9.length >= 9 ? obs.corridorDepth9 : null;
      const dC = d9 ? (Number(d9[4]) || 0.5) : 0.85;
      if (r9) {
        let maxR = 0;
        let bestI = 4;
        let bestScore = -1;
        for (let i = 0; i < 9; i++) {
          const rv = Number(r9[i]) || 0;
          if (rv > maxR) maxR = rv;
          const dv = d9 ? (Number(d9[i]) || 0.5) : 0.7;
          const sc = rv * (0.40 + 0.60 * dv);
          if (sc > bestScore) {
            bestScore = sc;
            bestI = i;
          }
        }
        if (maxR >= 0.30) {
          const err = (bestI - 4) / 4.0;
          if (dC < 0.26) {
            const side = Math.abs(err) >= 0.15 ? (err >= 0 ? 1.0 : -1.0) : sign;
            return {
              lx: Number((0.75 * side).toFixed(2)),
              ly: -0.35,
              rx: Number((0.40 * side).toFixed(2)),
              ry: 0, r2: 0, l2: 0,
              buttons: [],
              stage: "on_foot",
              tag: "pos:own_car_or_nonsedan_walkaway",
            };
          }
          return {
            lx: Number(Math.max(-0.45, Math.min(0.45, err * 0.45)).toFixed(2)),
            ly: -1.0,
            rx: Number(Math.max(-0.40, Math.min(0.40, err * 0.40)).toFixed(2)),
            ry: 0, r2: 0, l2: 0,
            buttons: ["cross"],
            stage: "on_foot",
            tag: "pos:own_car_or_nonsedan_walkaway",
          };
        }
      }
      if (d9) {
        const dL = ((Number(d9[0]) || 0) + (Number(d9[1]) || 0) + (Number(d9[2]) || 0)) / 3.0;
        const dR = ((Number(d9[6]) || 0) + (Number(d9[7]) || 0) + (Number(d9[8]) || 0)) / 3.0;
        const openSide = Math.abs(dR - dL) >= 0.06 ? (dR > dL ? 1.0 : -1.0) : sign;
        if (dC < 0.26) {
          return {
            lx: Number((0.75 * openSide).toFixed(2)),
            ly: -0.25,
            rx: Number((0.40 * openSide).toFixed(2)),
            ry: 0, r2: 0, l2: 0,
            buttons: [],
            stage: "on_foot",
            tag: "pos:own_car_or_nonsedan_walkaway",
          };
        }
        return {
          lx: Number((0.45 * openSide).toFixed(2)),
          ly: -1.0,
          rx: Number((0.25 * openSide).toFixed(2)),
          ry: 0, r2: 0, l2: 0,
          buttons: ["cross"],
          stage: "on_foot",
          tag: "pos:own_car_or_nonsedan_walkaway",
        };
      }
      return {
        lx: Number((0.45 * sign).toFixed(2)),
        ly: -1.0,
        rx: Number((0.25 * sign).toFixed(2)),
        ry: 0, r2: 0, l2: 0,
        buttons: ["cross"],
        stage: "on_foot",
        tag: "pos:own_car_or_nonsedan_walkaway",
      };
    }
    const courtyardEscapeAfterSec = (c.courtyardEscapeAfterSec !== undefined && Number.isFinite(Number(c.courtyardEscapeAfterSec)))
      ? Math.max(1.0, Number(c.courtyardEscapeAfterSec))
      : 45.0;
    const courtyardEscapeSprintSec = (c.courtyardEscapeSprintSec !== undefined && Number.isFinite(Number(c.courtyardEscapeSprintSec)))
      ? Math.max(1.0, Number(c.courtyardEscapeSprintSec))
      : 8.0;
    // User Game-Mechanic Insight (#494): Pay 'n' Spray shops enter cooldown after buying a car -> rotate branchIndex (0..5) on every verified sale!
    let payNSprayBranchIndex = Math.max(0, Math.min(5, Math.floor(Number(c.payNSprayBranchIndex !== undefined ? c.payNSprayBranchIndex : c.branchIndex) || 0)));
    summary.payNSprayBranchIndex = payNSprayBranchIndex;
    // FSM v232v (#3153 Option 1 Distant Pay 'n' Spray `1.0 - 2.0 km` Selector):
    // Standalone `steal_and_sell_car` defaults `minSellShopDistM` to `0` (preserving all 679 legacy tests!),
    // while live `main_loop` passes `minSellShopDistM = 1000` (and explicit `c.minSellShopDistM` always wins!).
    const minSellShopDistM = (c.minSellShopDistM !== undefined && Number.isFinite(Number(c.minSellShopDistM)))
      ? Math.max(0.0, Number(c.minSellShopDistM))
      : 0.0;
    function readLiveGpsDistMMission(oG) {
      if (!oG || typeof oG !== "object") return null;
      if (oG.gpsDistM !== undefined && oG.gpsDistM !== null && Number.isFinite(Number(oG.gpsDistM)) && Number(oG.gpsDistM) > 0) {
        return Number(oG.gpsDistM);
      }
      if (oG.hudDistM !== undefined && oG.hudDistM !== null && Number.isFinite(Number(oG.hudDistM)) && Number(oG.hudDistM) > 0) {
        return Number(oG.hudDistM);
      }
      if (oG.route && typeof oG.route === "object" && oG.route.gpsDistM !== undefined && Number.isFinite(Number(oG.route.gpsDistM)) && Number(oG.route.gpsDistM) > 0) {
        return Number(oG.route.gpsDistM);
      }
      const flds = [oG.v3LiveOCRSample, oG.ocrText, oG.hudText];
      const lines = [];
      for (let i = 0; i < flds.length; i++) {
        if (!flds[i]) continue;
        if (Array.isArray(flds[i])) {
          for (let j = 0; j < flds[i].length; j++) { if (flds[i][j]) lines.push(String(flds[i][j])); }
        } else {
          lines.push(String(flds[i]));
        }
      }
      let bestM = null;
      for (let li = 0; li < lines.length; li++) {
        const cleaned = String(lines[li])
          .replace(/[０-９]/g, (ch) => String.fromCharCode(ch.charCodeAt(0) - 0xFEE0))
          .replace(/\$\s*[\d,.]+/g, " ")
          .replace(/(?:左轉|右轉|迴轉|直行|靠左|靠右|turn\s*left|turn\s*right|u-?turn)\s*\d+(?:[.,]\d+)?\s*(?:公里|公尺|米|km|m|英里|英尺|mi|ft)/gi, " ");
        if (/^(?:\s*)(?:左轉|右轉|迴轉|直行|靠左|靠右)/i.test(String(lines[li]))) continue;
        let mKm = cleaned.match(/(\d+(?:[.,]\d+)?)\s*(?:公里|km)(?![a-z])/i);
        if (mKm) {
          const v = Number(mKm[1].replace(",", ".")) * 1000.0;
          if (Number.isFinite(v) && v >= 50 && v <= 25000 && (bestM === null || v > bestM)) bestM = v;
          continue;
        }
        let mM = cleaned.match(/(\d+(?:,\d{3})*(?:\.\d+)?)\s*(?:公尺|米)/) || cleaned.match(/(\d+(?:,\d{3})*)\s*m(?![a-z])/i);
        if (mM) {
          const v = Number(mM[1].replace(/,/g, ""));
          if (Number.isFinite(v) && v >= 30 && v <= 25000 && (bestM === null || v > bestM)) bestM = v;
          continue;
        }
        let mMi = cleaned.match(/(\d+(?:[.,]\d+)?)\s*(?:英里|哩|mi(?:les?)?)(?![a-z])/i);
        if (mMi) {
          const v = Number(mMi[1].replace(",", ".")) * 1609.344;
          if (Number.isFinite(v) && v >= 50 && v <= 25000 && (bestM === null || v > bestM)) bestM = v;
        }
      }
      return bestM;
    }
    // Pit Stop 120 (#978 v113-pit120):
    // - `combatVetoLeftSec`: 8s veto on `steal_hold_tri`/`qte_lockpick` with `pos:combat_escape_sprint` when attacked on foot (`s1 === "in_combat"`).
    // - `postStealWindowLeftSec`: 35s anti-carjack getaway boost window carried into `opt_a_toggle_shield` after stealing a car!
    let combatVetoLeftSec = 0;
    let ocrGrappleCdSec = 0.0;
    let consecutiveTriNoRingFails = 0;
    let postStealWindowLeftSec = 0;
    // FSM v225h (#2325 P0 #2 — E292 c01 1-frame `s1=in_vehicle` flicker after `own_car_or_nonsedan_walkaway` cure):
    // Require `>= 0.35s` continuous `s1 === "in_vehicle"` (and reject red-SUV flickers during walkaway cooldown)
    // before jumping into Stage 3 `opt_a_toggle_shield`!
    let postWalkawayInVehCooldownSec = 0;
    // FSM v230p (#2648 #1): Track when the previous cycle ran on foot without returning `car_stolen`,
    // so a 1-tick false `s1 === "in_vehicle"` glitch at top-of-cycle NEVER jumps straight into Stage 3 driving!
    let lastCycleWasOnFoot = false;

    function isOnFootCombatAttack(obs) {
      if (!obs) return false;
      const activeArr = Array.isArray(obs.s1ActiveStates) ? obs.s1ActiveStates : [];
      if (activeArr.indexOf("is_in_vehicle") >= 0) return false;
      if (isAlreadyInVehicle(obs) || causalVehicleLatched) return false;
      const C_cb = globalThis.__FSM_DRIVING_CORE__;
      if (C_cb && typeof C_cb.detectKnockdownStandUpOcr === "function" && C_cb.detectKnockdownStandUpOcr(obs)) {
        return true;
      }
      const G_cb = globalThis.__FSM_GRAPPLE_MASH__;
      if (G_cb && typeof G_cb.detectGrappleMashSquareOcr === "function" && G_cb.detectGrappleMashSquareOcr(obs)) {
        return true;
      }
      if (obs.s1 === "in_combat") return true;
      if (obs.s1 === "on_foot") {
        if (C_cb && typeof C_cb.detectHostileNpcCombatOcr === "function" && C_cb.detectHostileNpcCombatOcr(obs)) {
          return true;
        }
      }
      return false;
    }

    // FSM v230g (#2449 — E303 c04 t=9.15s respawn-loading accidental `pos:escape_flipped_car_tri` cure!):
    // Never fire blind `pos:escape_flipped_car_tri` (`triangle`!) during loading/cutscene/menu/map, during post-loading
    // police/hospital respawn grace (`postLoadingGraceLeftSec > 0`, where Jason's Red SUV sits right beside him!),
    // or when Jason's own Red SUV is visibly adjacent on foot (pressing `triangle` on foot BOARDS the Red SUV!).
    function isOwnRedSuvNearbyOnFootMission(obsR) {
      if (!obsR || typeof obsR !== "object") return false;
      const trR = (obsR.traffic && typeof obsR.traffic === "object") ? obsR.traffic : null;
      if (!trR) return false;
      if (trR.egoVehicle && (trR.egoVehicle.egoOwnRedSuvRisk === true || (Number(trR.egoVehicle.egoRedFrac) || 0) >= 0.18)) return true;
      if (trR.parkedCarTarget && trR.parkedCarTarget.present === true && trR.parkedCarTarget.isOwnRedSuvRisk === true) return true;
      if (Array.isArray(trR.cars)) {
        for (let ri = 0; ri < trR.cars.length; ri++) {
          const cr = trR.cars[ri];
          if (cr && cr.isOwnRedSuvRisk === true && (Number(cr.area) || 0) >= 0.05 && (Number.isFinite(Number(cr.dist)) ? Number(cr.dist) : 1.0) <= 0.45) {
            return true;
          }
        }
      }
      return false;
    }
    function hasDoorExteriorPromptOcrMission(obsD) {
      if (!obsD || typeof obsD !== "object") return false;
      const fieldsD = [obsD.v3LiveOCRSample, obsD.ocrText, obsD.hudText];
      for (let fi = 0; fi < fieldsD.length; fi++) {
        const valD = fieldsD[fi];
        if (!valD) continue;
        const txtD = Array.isArray(valD) ? valD.join(" ") : String(valD);
        const lowD = txtD.toLowerCase();
        if (
          txtD.indexOf("複製鑰匙") >= 0 ||
          txtD.indexOf("鑰匙複製") >= 0 ||
          txtD.indexOf("复制钥匙") >= 0 ||
          txtD.indexOf("钥匙复制") >= 0 ||
          txtD.indexOf("勾門鎖") >= 0 ||
          txtD.indexOf("勾車鎖") >= 0 ||
          txtD.indexOf("門鎖") >= 0 ||
          txtD.indexOf("撬鎖") >= 0 ||
          txtD.indexOf("解鎖車門") >= 0 ||
          txtD.indexOf("破窗") >= 0 ||
          txtD.indexOf("打開") >= 0 ||
          txtD.indexOf("關閉") >= 0 ||
          txtD.indexOf("引擎蓋") >= 0 ||
          txtD.indexOf("後車廂") >= 0 ||
          lowD.indexOf("lockpick") >= 0 ||
          lowD.indexOf("break window") >= 0
        ) {
          return true;
        }
      }
      return false;
    }
    function isSeatedHighEgoFrameMission(obsH) {
      if (!obsH || typeof obsH !== "object" || obsH.s1 !== "on_foot") return false;
      if (obsH.protagonistStandingVisible === true) return false;
      if (hasDoorExteriorPromptOcrMission(obsH)) return false;
      const trH = (obsH.traffic && typeof obsH.traffic === "object") ? obsH.traffic : null;
      if (!trH || trH.egoCarVisible !== true || (Number(trH.egoCarCoverage) || 0) < 0.60) return false;
      const hasMmH = obsH.minimapDiff !== undefined && obsH.minimapDiff !== null && Number.isFinite(Number(obsH.minimapDiff));
      const hasFlH = obsH.flowMagMean !== undefined && obsH.flowMagMean !== null && Number.isFinite(Number(obsH.flowMagMean));
      const motH = Number(obsH.motionEma !== undefined && obsH.motionEma !== null ? obsH.motionEma : obsH.motion) || 0;
      return Boolean((!hasMmH || Number(obsH.minimapDiff) < 0.50) && (!hasFlH || Number(obsH.flowMagMean) < 0.018) && motH < 1.2);
    }
    let seatedEngineOffIgnAttempts = 0;
    let standingOnFootResetSec = 0.0;
    function updatePostSwitchSeatAndHighEgoLatchMission(obsU, dtU) {
      if (!obsU || typeof obsU !== "object") return;
      const dtM = readDynTruthMission(obsU);
      const engActiveM = Boolean(obsU.engineRunning === true || (dtM && dtM.physEngineActive === true));
      if (engActiveM || obsU.s1 === "menu" || obsU.s1 === "map" || obsU.s1 === "loading" || obsU.s1 === "cutscene") {
        globalThis.__FSM_POST_SWITCH_SEAT_IGNITION_SEC__ = 0.0;
        globalThis.__FSM_POST_SWITCH_SEAT_STAND_SEC__ = 0.0;
        globalThis.__FSM_SEATED_HIGH_EGOCOV_SEC__ = 0.0;
        if (engActiveM) seatedEngineOffIgnAttempts = 0;
        return;
      }
      const d = Number(dtU) > 0 ? Number(dtU) : 0;
      if (d > 0 && Number(globalThis.__FSM_SEATED_HIGH_EGOCOV_COOLDOWN_SEC__) > 0.0) {
        globalThis.__FSM_SEATED_HIGH_EGOCOV_COOLDOWN_SEC__ = Math.max(0.0, Number(globalThis.__FSM_SEATED_HIGH_EGOCOV_COOLDOWN_SEC__) - d);
      }
      if (obsU.protagonistStandingVisible === true) {
        standingOnFootResetSec += d;
        if ((standingOnFootResetSec + 1e-6) >= 1.0) {
          seatedEngineOffIgnAttempts = 0;
          globalThis.__FSM_POST_SWITCH_SEAT_IGNITION_SEC__ = 0.0;
          globalThis.__FSM_POST_SWITCH_SEAT_STAND_SEC__ = 0.0;
          globalThis.__FSM_SEATED_HIGH_EGOCOV_COOLDOWN_SEC__ = 0.0;
        }
      } else {
        standingOnFootResetSec = 0.0;
      }
      if (Number(globalThis.__FSM_POST_SWITCH_SEAT_IGNITION_SEC__) > 0.0) {
        if (d > 0) globalThis.__FSM_POST_SWITCH_SEAT_IGNITION_SEC__ = Math.max(0.0, Number(globalThis.__FSM_POST_SWITCH_SEAT_IGNITION_SEC__) - d);
        if (obsU.protagonistStandingVisible === true) {
          globalThis.__FSM_POST_SWITCH_SEAT_STAND_SEC__ = (Number(globalThis.__FSM_POST_SWITCH_SEAT_STAND_SEC__) || 0.0) + d;
          if ((Number(globalThis.__FSM_POST_SWITCH_SEAT_STAND_SEC__) + 1e-6) >= 1.0) {
            globalThis.__FSM_POST_SWITCH_SEAT_IGNITION_SEC__ = 0.0;
            globalThis.__FSM_POST_SWITCH_SEAT_STAND_SEC__ = 0.0;
            seatedEngineOffIgnAttempts = 0;
          }
        } else {
          globalThis.__FSM_POST_SWITCH_SEAT_STAND_SEC__ = 0.0;
        }
      }
      if (isSeatedHighEgoFrameMission(obsU) && !(Number(globalThis.__FSM_SEATED_HIGH_EGOCOV_COOLDOWN_SEC__) > 0.0)) {
        if (d > 0) globalThis.__FSM_SEATED_HIGH_EGOCOV_SEC__ = (Number(globalThis.__FSM_SEATED_HIGH_EGOCOV_SEC__) || 0.0) + d;
      } else if (obsU.protagonistStandingVisible === true || hasDoorExteriorPromptOcrMission(obsU) || obsU.s1 === "in_vehicle") {
        globalThis.__FSM_SEATED_HIGH_EGOCOV_SEC__ = 0.0;
      }
    }
    function* runSeatedEngineOffIgnitionAndCrankMission() {
      seatedEngineOffIgnAttempts += 1;
      const lpIgnM = yield* safeCall(ctx, "qte_lockpick", {
        isIgnitionAttempt: true,
        exitOnInVehicle: false,
        allowBlindIgnitionSweep: true,
        waitRingTimeoutSec: 0.45,
        timeoutSec: 8.5,
      });
      if (_safeCallLastYielded) cycleYielded = true;
      // FSM v232h R2 (#2938 Proof #1): Decay `__FSM_POST_SWITCH_SEAT_IGNITION_SEC__` by actual `lpIgnM.elapsed`!
      const lpIgnElM = (lpIgnM && Number.isFinite(Number(lpIgnM.elapsed)) && Number(lpIgnM.elapsed) > 0)
        ? Number(lpIgnM.elapsed)
        : 0.0;
      if (lpIgnElM > 0.0 && Number(globalThis.__FSM_POST_SWITCH_SEAT_IGNITION_SEC__) > 0.0) {
        globalThis.__FSM_POST_SWITCH_SEAT_IGNITION_SEC__ = Math.max(0.0, Number(globalThis.__FSM_POST_SWITCH_SEAT_IGNITION_SEC__) - lpIgnElM);
      }
      let crankOk = Boolean(lpIgnM && lpIgnM.ok === true);
      let ct = 0.0;
      let moveAcc = 0.0;
      while (
        ct < 1.20 &&
        ctx.obs &&
        ctx.obs.s1 !== "menu" &&
        ctx.obs.s1 !== "map" &&
        !isSwimmingWithoutCar(ctx.obs, ctx) &&
        ctx.obs.protagonistStandingVisible !== true &&
        !hasDoorExteriorPromptOcrMission(ctx.obs)
      ) {
        const dtCrM = readDynTruthMission(ctx.obs);
        const crLx = (dtCrM && Number.isFinite(Number(dtCrM.physBestOpenSteer)))
          ? Math.max(-1.0, Math.min(1.0, Number(dtCrM.physBestOpenSteer)))
          : 0.0;
        const crAct = {
          lx: crLx,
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
          globalThis.__FSM_HFSM__.stamp(crAct, "5a");
        }
        cycleYielded = true;
        yield crAct;
        const cdtM = stepDt(ctx.obs);
        ct += cdtM;
        updatePostSwitchSeatAndHighEgoLatchMission(ctx.obs, cdtM);
        const dtPostM = readDynTruthMission(ctx.obs);
        if (
          (ctx.obs && ctx.obs.engineRunning === true) ||
          (dtPostM && (dtPostM.physEngineActive === true || (dtPostM.physSeatedInCar === true && dtPostM.physMoving === true))) ||
          (ctx.obs && ctx.obs.s1 === "in_vehicle" && !isUncorroboratedIndoorInVehFlicker(ctx.obs))
        ) {
          crankOk = true;
          break;
        }
        const hasMmCrM = ctx.obs && ctx.obs.minimapDiff !== undefined && ctx.obs.minimapDiff !== null && Number.isFinite(Number(ctx.obs.minimapDiff));
        const hasFlCrM = ctx.obs && ctx.obs.flowMagMean !== undefined && ctx.obs.flowMagMean !== null && Number.isFinite(Number(ctx.obs.flowMagMean));
        if ((hasMmCrM && Number(ctx.obs.minimapDiff) >= 2.0) || (hasFlCrM && Number(ctx.obs.flowMagMean) >= 0.025)) {
          moveAcc += cdtM;
          if (moveAcc >= 0.18) {
            crankOk = true;
            break;
          }
        }
      }
      if (crankOk) {
        globalThis.__FSM_POST_SWITCH_SEAT_IGNITION_SEC__ = 0.0;
        globalThis.__FSM_POST_SWITCH_SEAT_STAND_SEC__ = 0.0;
        globalThis.__FSM_SEATED_HIGH_EGOCOV_SEC__ = 0.0;
        globalThis.__FSM_SEATED_HIGH_EGOCOV_COOLDOWN_SEC__ = 0.0;
        seatedEngineOffIgnAttempts = 0;
        summary.stolen = true;
        stoleThisCycle = true;
        summary.alreadyInVehicle = true;
        causalVehicleLatched = true;
        return true;
      }
      // FSM v232h R2 (#2938 Proof #1): Once cap (>= 2 attempts) is exhausted without crankOk, clear BOTH
      // latches & arm a 10s cooldown so `skill_lock_and_approach` NEVER bounces into a 334s `probe_rev` livelock!
      if (seatedEngineOffIgnAttempts >= 2) {
        globalThis.__FSM_POST_SWITCH_SEAT_IGNITION_SEC__ = 0.0;
        globalThis.__FSM_POST_SWITCH_SEAT_STAND_SEC__ = 0.0;
        globalThis.__FSM_SEATED_HIGH_EGOCOV_SEC__ = 0.0;
        globalThis.__FSM_SEATED_HIGH_EGOCOV_COOLDOWN_SEC__ = 10.0;
      }
      return false;
    }

    // FSM v233g (E370 c06 -> c07 Palm-Occluded Fresh-Boarding Seated-Car Ignition Rescue):
    // Strictly bounded max-1× K6-clean camera level probe (<=0.35s) + (R) ignition sweep (`allowPalmOccludedBlindSweep`)
    // + BEV-CBF-safe crank check (<=0.85s, 0% r2+l2) so freshly boarded unignited cars hidden behind palm fronds
    // ignite cleanly instead of looping 2 minutes in `mouse_maze` and self-ejecting with `triangle`!
    function* runPalmOccludedSeatedIgnitionProbeMission() {
      const isWantedPalmM = (obsW) => Boolean(
        obsW && (
          obsW.isWanted === true ||
          Number(obsW.wantedLevel) > 0 ||
          (Array.isArray(obsW.s1ActiveStates) && obsW.s1ActiveStates.indexOf("is_wanted") >= 0)
        )
      );
      if (
        globalShadow ||
        intentionalExitOrDragoutSinceSeat ||
        (Number(globalThis.__FSM_PALM_SEATED_IGN_PROBES_USED__) || 0) >= 1 ||
        (Number(globalThis.__FSM_PALM_SEATED_IGN_COOLDOWN_SEC__) || 0) > 0.0 ||
        !ctx.obs ||
        ctx.obs.protagonistStandingVisible === true ||
        hasDoorExteriorPromptOcrMission(ctx.obs) ||
        isOnFootCombatAttack(ctx.obs) ||
        combatVetoLeftSec > 0 ||
        isSwimmingWithoutCar(ctx.obs, ctx) ||
        isWantedPalmM(ctx.obs)
      ) {
        return false;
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
        !hasDoorExteriorPromptOcrMission(ctx.obs) &&
        !isOnFootCombatAttack(ctx.obs) &&
        !isSwimmingWithoutCar(ctx.obs, ctx) &&
        !isWantedPalmM(ctx.obs)
      ) {
        const dtCamM = readDynTruthMission(ctx.obs);
        if (ctx.obs.engineRunning === true || (dtCamM && dtCamM.physEngineActive === true)) break;
        const camActM = {
          lx: 0, ly: 0, rx: 0.35, ry: -0.35, r2: 0, l2: 0,
          buttons: [], stage: "qte_lockpick", tag: "pos:palm_seated_cam_level_probe",
        };
        if (globalThis.__FSM_HFSM__ && typeof globalThis.__FSM_HFSM__.stamp === "function") {
          globalThis.__FSM_HFSM__.stamp(camActM, "3d");
        }
        cycleYielded = true;
        yield camActM;
        camT += stepDt(ctx.obs);
      }
      let lpPalmM = null;
      if (
        ctx.obs &&
        ctx.obs.s1 !== "menu" &&
        ctx.obs.s1 !== "map" &&
        ctx.obs.s1 !== "loading" &&
        ctx.obs.s1 !== "in_water" &&
        ctx.obs.s1 !== "in_combat" &&
        ctx.obs.protagonistStandingVisible !== true &&
        !hasDoorExteriorPromptOcrMission(ctx.obs) &&
        !isOnFootCombatAttack(ctx.obs) &&
        !isSwimmingWithoutCar(ctx.obs, ctx) &&
        !isWantedPalmM(ctx.obs)
      ) {
        lpPalmM = yield* safeCall(ctx, "qte_lockpick", {
          isIgnitionAttempt: true,
          exitOnInVehicle: false,
          allowBlindIgnitionSweep: true,
          allowPalmOccludedBlindSweep: true,
          falseRingMotionThresh: 20.0,
          falseRingAbortSec: 0.30,
          waitRingTimeoutSec: 0.35,
          timeoutSec: 6.5,
        });
        if (_safeCallLastYielded) cycleYielded = true;
      }
      let palmOkM = Boolean(
        (lpPalmM && lpPalmM.ok === true) ||
        (ctx.obs && ctx.obs.engineRunning === true) ||
        (ctx.obs && ctx.obs.dynamicTruth && ctx.obs.dynamicTruth.physEngineActive === true)
      );
      const palmHardAbortM = Boolean(
        lpPalmM && (
          lpPalmM.reason === "false_ring_camera_spun" ||
          lpPalmM.reason === "aborted_standing_on_foot" ||
          lpPalmM.reason === "aborted_in_menu" ||
          lpPalmM.reason === "aborted_in_loading" ||
          lpPalmM.reason === "aborted_in_combat" ||
          lpPalmM.reason === "aborted_knockdown_standup" ||
          lpPalmM.reason === "aborted_wanted_on_foot"
        )
      );
      if (!palmOkM && !palmHardAbortM) {
        let crT = 0.0;
        let moveAccP = 0.0;
        while (
          crT < 0.85 &&
          ctx.obs &&
          ctx.obs.s1 !== "menu" &&
          ctx.obs.s1 !== "map" &&
          ctx.obs.s1 !== "loading" &&
          ctx.obs.s1 !== "in_water" &&
          ctx.obs.s1 !== "in_combat" &&
          ctx.obs.protagonistStandingVisible !== true &&
          !hasDoorExteriorPromptOcrMission(ctx.obs) &&
          !isOnFootCombatAttack(ctx.obs) &&
          !isSwimmingWithoutCar(ctx.obs, ctx) &&
          !isWantedPalmM(ctx.obs)
        ) {
          const bevP = (ctx.obs.bev && typeof ctx.obs.bev === "object")
            ? ctx.obs.bev
            : ((ctx.obs.bev25cm && typeof ctx.obs.bev25cm === "object") ? ctx.obs.bev25cm : null);
          const cCP = (bevP && Number.isFinite(Number(bevP.cmdArcClearM))) ? Number(bevP.cmdArcClearM) : 7.5;
          let maxRevP = 4.0;
          if (bevP && Array.isArray(bevP.revArcClearM) && bevP.revArcClearM.length >= 3) {
            maxRevP = Math.max(Number(bevP.revArcClearM[0]) || 0, Number(bevP.revArcClearM[1]) || 0, Number(bevP.revArcClearM[2]) || 0);
          } else if (bevP && Number.isFinite(Number(bevP.bestRevClearM))) {
            maxRevP = Number(bevP.bestRevClearM);
          }
          const l5P = Boolean(bevP && bevP.l5ContactLocked === true);
          let outR2P = 0.0, outL2P = 0.0;
          if (!l5P && cCP > 2.25) {
            outR2P = 0.45;
          } else if (maxRevP >= 1.5) {
            outL2P = 0.45;
          } else {
            break;
          }
          const dtCrM = readDynTruthMission(ctx.obs);
          const crLxP = (dtCrM && Number.isFinite(Number(dtCrM.physBestOpenSteer)))
            ? Math.max(-0.55, Math.min(0.55, Number(dtCrM.physBestOpenSteer)))
            : 0.0;
          const crActP = {
            lx: crLxP, ly: 0, rx: 0, ry: 0, r2: outR2P, l2: outL2P,
            buttons: [], stage: "driving", tag: "pos:palm_seated_crank_probe",
          };
          if (globalThis.__FSM_HFSM__ && typeof globalThis.__FSM_HFSM__.stamp === "function") {
            globalThis.__FSM_HFSM__.stamp(crActP, "5a");
          }
          cycleYielded = true;
          yield crActP;
          const cdtP = stepDt(ctx.obs);
          crT += cdtP;
          const dtPostP = readDynTruthMission(ctx.obs);
          if (
            (ctx.obs && ctx.obs.engineRunning === true) ||
            (dtPostP && (dtPostP.physEngineActive === true || (dtPostP.physSeatedInCar === true && dtPostP.physMoving === true))) ||
            (ctx.obs && ctx.obs.s1 === "in_vehicle" && !isUncorroboratedIndoorInVehFlicker(ctx.obs))
          ) {
            palmOkM = true;
            break;
          }
          const hasMmP = ctx.obs && ctx.obs.minimapDiff !== undefined && ctx.obs.minimapDiff !== null && Number.isFinite(Number(ctx.obs.minimapDiff));
          const hasFlP = ctx.obs && ctx.obs.flowMagMean !== undefined && ctx.obs.flowMagMean !== null && Number.isFinite(Number(ctx.obs.flowMagMean));
          if (hasMmP && Number(ctx.obs.minimapDiff) >= 2.0 && (!hasFlP || Number(ctx.obs.flowMagMean) >= 0.020)) {
            moveAccP += cdtP;
            if (moveAccP >= 0.20) {
              palmOkM = true;
              break;
            }
          }
        }
      }
      if (palmOkM) {
        globalThis.__FSM_RECENT_BOARDING_NO_EXIT_SEC__ = 0.0;
        globalThis.__FSM_PALM_SEATED_IGN_COOLDOWN_SEC__ = 0.0;
        globalThis.__FSM_PALM_SEATED_IGN_PROBES_USED__ = 0;
        summary.stolen = true;
        stoleThisCycle = true;
        summary.alreadyInVehicle = true;
        causalVehicleLatched = true;
        return true;
      }
      globalThis.__FSM_RECENT_BOARDING_NO_EXIT_SEC__ = 0.0;
      globalThis.__FSM_PALM_SEATED_IGN_COOLDOWN_SEC__ = 20.0;
      return false;
    }
    function canFireFlippedCarTriMission(obsF) {
      if (!obsF || typeof obsF !== "object") return false;
      if (obsF.s1 === "loading" || obsF.s1 === "cutscene" || obsF.s1 === "menu" || obsF.s1 === "map") return false;
      if (postLoadingGraceLeftSec > 0) return false;
      if (isOwnRedSuvNearbyOnFootMission(obsF)) return false;
      // FSM v232h (#2933 E337 P0 #1A/#1B) + FSM v233g (E370 c06): NEVER self-eject from a post-switch_seat,
      // high-egoCov, or freshly-boarded palm-occluded engine-off seated car!
      if (Number(globalThis.__FSM_POST_SWITCH_SEAT_IGNITION_SEC__) > 0.0) return false;
      if (Number(globalThis.__FSM_RECENT_BOARDING_NO_EXIT_SEC__) > 0.0 && !(Number(globalThis.__FSM_PALM_SEATED_IGN_PROBES_USED__) >= 1)) return false;
      if (isSeatedHighEgoFrameMission(obsF) && seatedEngineOffIgnAttempts < 2) return false;
      // FSM v230h.3 (#2503 P1 #2 — E308 c05 t=52.4s `pos:escape_flipped_car_tri` on foot beside parked pickup cure!):
      // When genuinely on foot (`s1 === "on_foot"`, `!causalVehicleLatched`, `!engineRunning`) right beside a close
      // parked vehicle (`egoCarVisible === true && egoCarCoverage >= 0.25`), NEVER emit blind `pos:escape_flipped_car_tri`!
      // Preserves genuine dark-car/upside-down/e-scooter traps (`egoCarVisible === false`).
      if (obsF.s1 === "on_foot" && !causalVehicleLatched && obsF.engineRunning !== true) {
        const trF = (obsF.traffic && typeof obsF.traffic === "object") ? obsF.traffic : null;
        if (trF && trF.egoCarVisible === true && (Number(trF.egoCarCoverage) || 0) >= 0.25) {
          return false;
        }
      }
      return true;
    }
    function isPostLoadingRespawnInVehFlicker(obsPl) {
      if (!obsPl || obsPl.s1 !== "in_vehicle") return false;
      if (postLoadingGraceLeftSec <= 0) return false;
      if (causalVehicleLatched || globalThis.__FSM_VEHICLE_EVER_MOVED__ === true) return false;
      if (hasCredibleVehicleGps(obsPl)) return false;
      if (obsPl.engineRunning === true && postLoadingInVehStreakSec >= 0.8) return false;
      return postLoadingInVehStreakSec < 1.0;
    }

    function* runCombatEscapeSprint() {
      let burstSec = 0;
      let openEscapeMovingSec = 0.0;
      let blockedPinSec = 0.0;
      let grapplePinSec = 0.0;
      let blindGrappleCdSec = 0.0;
      let combatLoadingSec = 0.0;
      let sawInCombatBurst = Boolean(ctx.obs && ctx.obs.s1 === "in_combat");
      const isDeathOrBustedLoadingOcr = (oL) => {
        if (!oL || (oL.s1 !== "loading" && oL.s1 !== "cutscene")) return false;
        const rawL = [oL.v3LiveOCRSample, oL.ocrText, oL.hudText];
        let txt = "";
        for (let i = 0; i < rawL.length; i++) {
          if (!rawL[i]) continue;
          txt += " " + (Array.isArray(rawL[i]) ? rawL[i].join(" ") : String(rawL[i]));
        }
        return /死亡|落網|wasted|busted/i.test(txt);
      };
      updatePostLoadingGrace(ctx.obs, 0);
      while (
        combatVetoLeftSec > 0 &&
        burstSec < 14.0 &&
        ctx.obs &&
        (ctx.obs.s1 !== "in_vehicle" || isPostLoadingRespawnInVehFlicker(ctx.obs)) &&
        ctx.obs.s1 !== "menu" &&
        ctx.obs.s1 !== "map" &&
        ctx.obs.s1 !== "in_water"
      ) {
        const obsC = ctx.obs;
        // FSM v232t (#3124 E354 c06 `死亡` hospital loading screen): Break immediately on `死亡`/`落網` loading OCR
        // OR sustained `>= 0.50s` `loading`/`cutscene` (strictly preserving Pit Stop 217 0.20s respawn-blur continuity!).
        if (obsC.s1 === "loading" || obsC.s1 === "cutscene") {
          if (isDeathOrBustedLoadingOcr(obsC) || (combatLoadingSec + 1e-6) >= 0.50) {
            break;
          }
        } else {
          combatLoadingSec = 0.0;
        }
        if (obsC.s1 === "in_combat") {
          sawInCombatBurst = true;
          if (burstSec < 6.0) combatVetoLeftSec = Math.max(combatVetoLeftSec, 8.0);
        }
        const C_kdRun = globalThis.__FSM_DRIVING_CORE__;
        const isKnockedDownNow = Boolean(
          C_kdRun && typeof C_kdRun.detectKnockdownStandUpOcr === "function" && C_kdRun.detectKnockdownStandUpOcr(obsC)
        );
        // FSM v230k (Gate #54 — Vic #2563 `人物「連按 □ 掙脫」` grapple escape!):
        // (1) Immediate OCR grapple mash (`掙脫`/`連按 □`/`拉扯`/`struggle`/`break free`) -> `qte_mash_square` (~9Hz pulses)
        //     with explicit cooldown `ocrGrappleCdSec` (`2.0s` after timeout, `0.8s` after clear) + fall-through to sprint
        //     so persistent/cached OCR NEVER triggers K5_STATE_OVER_30S and Jason actually sprints away between bursts!
        // (2) Blind grapple-pinned safety net: while `in_combat` (or post-scuffle <=5s) with live `minimapDiff < 0.80`
        //     and zero walking speed (`egoSpeed < 0.05`) for >= 0.80s -> crisp `1.6s` `qte_mash_square` burst -> sprint!
        const G_run = globalThis.__FSM_GRAPPLE_MASH__;
        const ocrGrappleNow = Boolean(
          !isKnockedDownNow &&
          ocrGrappleCdSec <= 0 &&
          G_run && typeof G_run.detectGrappleMashSquareOcr === "function" &&
          G_run.detectGrappleMashSquareOcr(obsC)
        );
        if (ocrGrappleNow) {
          grapplePinSec = 0.0;
          const gRes = yield* safeCall(ctx, "qte_mash_square", {
            grappleMode: true,
            timeoutSec: 6.0,
            clearHoldSec: 0.45,
          });
          if (_safeCallLastYielded) cycleYielded = true;
          const gEl = (gRes && Number(gRes.elapsed) > 0) ? Number(gRes.elapsed) : 0.10;
          burstSec += gEl;
          combatVetoLeftSec = Math.max(combatVetoLeftSec, 3.0);
          ocrGrappleCdSec = (gRes && gRes.reason === "grapple_mash_cleared") ? 0.80 : 2.0;
          if (
            !ctx.obs ||
            ctx.obs.s1 === "menu" ||
            ctx.obs.s1 === "map" ||
            ctx.obs.s1 === "in_water" ||
            isDeathOrBustedLoadingOcr(ctx.obs) ||
            (ctx.obs.s1 === "in_vehicle" && !isPostLoadingRespawnInVehFlicker(ctx.obs))
          ) {
            if (ctx.obs && ctx.obs.s1 === "in_vehicle" && !isPostLoadingRespawnInVehFlicker(ctx.obs)) {
              ocrGrappleCdSec = 0.0;
            }
            break;
          }
          // Fall through directly into `pos:combat_escape_sprint` so `st.currentTag` always rotates (0 K5!) and Jason flees!
        }
        const obsSpr = ctx.obs || obsC;
        const S_flSpr = globalThis.__FSM_SURVIVAL_SF__;
        if (S_flSpr && typeof S_flSpr.detectFloodedSubmergedCarNow === "function") {
          const flSpr = S_flSpr.detectFloodedSubmergedCarNow(obsSpr, ctx, safeDt(obsSpr));
          if (flSpr && flSpr.triggered) {
            for (let fbS = 0; fbS < 4 && ctx.obs && ctx.obs.s1 !== "menu" && ctx.obs.s1 !== "map"; fbS++) {
              cycleYielded = true;
              yield {
                lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0,
                buttons: ["triangle"],
                stage: "door_prompt_triangle",
                tag: "pos:flooded_car_bailout_tri",
              };
              stepDt(ctx.obs);
            }
            if (typeof S_flSpr.markFloodedCarBailoutDone === "function") S_flSpr.markFloodedCarBailoutDone();
            causalVehicleLatched = false;
            clearDeadEngineAndEverMovedMissionGlobals();
            break;
          }
        }
        const isKnockedDownSpr = Boolean(
          C_kdRun && typeof C_kdRun.detectKnockdownStandUpOcr === "function" && C_kdRun.detectKnockdownStandUpOcr(obsSpr)
        );
        // FSM v230n (#2605 #3 — Vic: "不要打架，儘量逃跑"):
        // Pick the widest open escape corridor from live BEV `fwdArcClearM` (preferred) or `corridorDepth9`/`upperHoodLCR`
        // and flee immediately (`ly = -1.0, buttons: ["cross"]`, ZERO melee inputs!).
        let escLx = 0.25;
        let escRx = 0.14;
        let bestClrSpr = 9.0;
        const bevSpr = obsSpr && ((obsSpr.bev && typeof obsSpr.bev === "object") ? obsSpr.bev : ((obsSpr.bev25cm && typeof obsSpr.bev25cm === "object") ? obsSpr.bev25cm : null));
        const arcsSpr = bevSpr && Array.isArray(bevSpr.fwdArcClearM) && bevSpr.fwdArcClearM.length >= 7 ? bevSpr.fwdArcClearM : null;
        if (arcsSpr) {
          const arcSteer7Spr = [-0.75, -0.52, -0.26, 0.0, 0.26, 0.52, 0.75];
          let bestASpr = 3;
          bestClrSpr = -1.0;
          for (let ai = 0; ai < 7; ai++) {
            const cV = Number(arcsSpr[ai]);
            if (Number.isFinite(cV) && cV > bestClrSpr) { bestClrSpr = cV; bestASpr = ai; }
          }
          if (bestClrSpr >= 2.0) {
            escLx = arcSteer7Spr[bestASpr];
            escRx = Math.max(-0.42, Math.min(0.42, escLx * 0.45));
          } else {
            // FSM v232q (#3097 E351 c07) + FSM v232t (#3124 E354 c05/c06): When attacker/SUV occludes forward arcs
            // (`bestClrSpr < 2.0m`), IMMEDIATELY (0.0s delay!) sprint sharply laterally (`|lx|=0.85, ly=-1.0, cross`)
            // toward the wider dry escape corridor (corridorRoad9 / outer BEV / corridorDepth9) and flip sign every 1.2s
            // if still pinned — zero slow straight-into-attacker jog!
            let peelSignSpr = 0;
            const r9Spr = Array.isArray(obsSpr.corridorRoad9) && obsSpr.corridorRoad9.length >= 9 ? obsSpr.corridorRoad9 : null;
            if (r9Spr) {
              const rLSpr = ((Number(r9Spr[0]) || 0) + (Number(r9Spr[1]) || 0) + (Number(r9Spr[2]) || 0)) / 3.0;
              const rRSpr = ((Number(r9Spr[6]) || 0) + (Number(r9Spr[7]) || 0) + (Number(r9Spr[8]) || 0)) / 3.0;
              if (Math.abs(rRSpr - rLSpr) >= 0.15) peelSignSpr = rRSpr > rLSpr ? 1 : -1;
            }
            if (peelSignSpr === 0) {
              const outerLSpr = Math.max(Number(arcsSpr[0]) || 0, Number(arcsSpr[1]) || 0);
              const outerRSpr = Math.max(Number(arcsSpr[5]) || 0, Number(arcsSpr[6]) || 0);
              if (Math.abs(outerRSpr - outerLSpr) >= 0.25) peelSignSpr = outerRSpr > outerLSpr ? 1 : -1;
            }
            if (peelSignSpr === 0 && Array.isArray(obsSpr.corridorDepth9) && obsSpr.corridorDepth9.length === 9) {
              const dLSpr = ((Number(obsSpr.corridorDepth9[0]) || 0) + (Number(obsSpr.corridorDepth9[1]) || 0) + (Number(obsSpr.corridorDepth9[2]) || 0)) / 3.0;
              const dRSpr = ((Number(obsSpr.corridorDepth9[6]) || 0) + (Number(obsSpr.corridorDepth9[7]) || 0) + (Number(obsSpr.corridorDepth9[8]) || 0)) / 3.0;
              if (Math.abs(dRSpr - dLSpr) >= 0.05) peelSignSpr = dRSpr > dLSpr ? 1 : -1;
            }
            if (peelSignSpr === 0) peelSignSpr = -1;
            if ((Math.floor(blockedPinSec / 1.2) % 2) === 1) peelSignSpr = -peelSignSpr;
            escLx = peelSignSpr * 0.85;
            escRx = peelSignSpr * 0.42;
          }
        } else {
          let leftD = 0.60;
          let rightD = 0.60;
          if (Array.isArray(obsSpr.corridorDepth9) && obsSpr.corridorDepth9.length === 9) {
            leftD = ((Number(obsSpr.corridorDepth9[0]) || 0) + (Number(obsSpr.corridorDepth9[1]) || 0) + (Number(obsSpr.corridorDepth9[2]) || 0)) / 3.0;
            rightD = ((Number(obsSpr.corridorDepth9[6]) || 0) + (Number(obsSpr.corridorDepth9[7]) || 0) + (Number(obsSpr.corridorDepth9[8]) || 0)) / 3.0;
          } else if (Array.isArray(obsSpr.upperHoodLCR) && obsSpr.upperHoodLCR.length >= 3) {
            leftD = Number(obsSpr.upperHoodLCR[0]) || 0.60;
            rightD = Number(obsSpr.upperHoodLCR[2]) || 0.60;
          }
          if (leftD < rightD - 0.05) {
            escLx = 0.35;
            escRx = 0.20;
          } else if (rightD < leftD - 0.05) {
            escLx = -0.35;
            escRx = -0.20;
          }
        }
        cycleYielded = true;
        // v190 (#1620/#1621 E221 c12@799..921 -> c13 BUSTED fix):
        // When knocked down (`X | 起身`), pulse rising-edge `cross` (0.18s on / 0.12s off) to stand up immediately
        // while holding full flee sprint direction (`pos:knockdown_standup_flee`, K6 on_foot clean, 0 masks)!
        const escBtns = isKnockedDownSpr
          ? (((burstSec % 0.30) < 0.18) ? ["cross"] : [])
          : ["cross"];
        yield {
          lx: escLx,
          ly: -1.0,
          rx: escRx,
          ry: 0,
          r2: 0,
          l2: 0,
          buttons: escBtns,
          stage: "on_foot",
          tag: isKnockedDownSpr ? "pos:knockdown_standup_flee" : "pos:combat_escape_sprint",
        };
        const dtC = stepDt(ctx.obs);
        combatVetoLeftSec = Math.max(0, combatVetoLeftSec - dtC);
        burstSec += dtC;
        if (obsSpr && (obsSpr.s1 === "loading" || obsSpr.s1 === "cutscene")) {
          combatLoadingSec += dtC;
        } else {
          combatLoadingSec = 0.0;
        }
        if (arcsSpr && bestClrSpr < 2.0) {
          blockedPinSec += dtC;
        } else {
          blockedPinSec = 0.0;
        }
        // FSM v232q (#3097 E351 c07): Guarantee a full `>= 5.5s` of ACTUAL open-corridor moving sprint away from
        // the attacker (strictly bounded at `burstSec < 12.0` / `14.0` ceiling!) so 4.5s spent trapped in the car-door
        // pullout animation doesn't burn the entire `8.0s` combat timer and drop Jason `2m` from the angry driver!
        const dtSprNow = readDynTruthMission(ctx.obs || obsSpr);
        const curObsMove = ctx.obs || obsSpr;
        const hasMmEsc = curObsMove && curObsMove.minimapDiff !== undefined && curObsMove.minimapDiff !== null && Number.isFinite(Number(curObsMove.minimapDiff));
        const hasEgoEsc = curObsMove && curObsMove.egoSpeed !== undefined && curObsMove.egoSpeed !== null && Number.isFinite(Number(curObsMove.egoSpeed));
        const openEscMovingNow = Boolean(
          !isKnockedDownSpr &&
          (!arcsSpr || bestClrSpr >= 3.5) && (
            dtSprNow
              ? (dtSprNow.physMoving === true && dtSprNow.physSpeedMps >= 1.5)
              : ((!hasMmEsc || Number(curObsMove.minimapDiff) >= 0.80) && (!hasEgoEsc || Number(curObsMove.egoSpeed) >= 0.06))
          )
        );
        if (openEscMovingNow) {
          openEscapeMovingSec += dtC;
        }
        if (combatVetoLeftSec <= 0.25 && openEscapeMovingSec < 5.5 && burstSec < 12.0) {
          combatVetoLeftSec = Math.max(combatVetoLeftSec, 0.50);
        }
        if (ocrGrappleCdSec > 0) ocrGrappleCdSec = Math.max(0.0, ocrGrappleCdSec - dtC);
        if (blindGrappleCdSec > 0) blindGrappleCdSec = Math.max(0.0, blindGrappleCdSec - dtC);

        // FSM v230n (#2605 #3): Keep `qte_mash_square` strictly instant for explicit `"掙脫"` / `activeQTEType === "mash_square"`,
        // and raise blind zero-motion fallback to `1.80s` (`mmG < 0.25 && flowG < 0.004`) so brief punch staggers NEVER interrupt fleeing!
        const curObsG = ctx.obs || obsSpr;
        const postYieldSafeFootG = Boolean(curObsG && (curObsG.s1 === "in_combat" || curObsG.s1 === "on_foot"));
        const postYieldKnockedDownG = Boolean(
          C_kdRun && typeof C_kdRun.detectKnockdownStandUpOcr === "function" && C_kdRun.detectKnockdownStandUpOcr(curObsG)
        );
        const hasMmG = curObsG.minimapDiff !== undefined && curObsG.minimapDiff !== null && Number.isFinite(Number(curObsG.minimapDiff));
        const mmG = hasMmG ? Number(curObsG.minimapDiff) : 99.0;
        const hasFlowG = curObsG.flowMagMean !== undefined && curObsG.flowMagMean !== null && Number.isFinite(Number(curObsG.flowMagMean));
        const flowG = hasFlowG ? Math.max(0.0, Number(curObsG.flowMagMean)) : 0.0;
        const hasEgoG = curObsG.egoSpeed !== undefined && curObsG.egoSpeed !== null && Number.isFinite(Number(curObsG.egoSpeed));
        const egoG = hasEgoG ? Math.max(0.0, Number(curObsG.egoSpeed)) : 0.0;
        const inCombatContextG = Boolean(postYieldSafeFootG && (curObsG.s1 === "in_combat" || (sawInCombatBurst && burstSec <= 5.0)));
        if (!postYieldKnockedDownG && blindGrappleCdSec <= 0 && ocrGrappleCdSec <= 0 && inCombatContextG && hasMmG && mmG < 0.25 && (!hasFlowG || flowG < 0.004) && (!hasEgoG || egoG < 0.03)) {
          grapplePinSec += dtC;
          if ((grapplePinSec + 1e-6) >= 1.80) {
            grapplePinSec = 0.0;
            blindGrappleCdSec = 2.4;
            const gBlindRes = yield* safeCall(ctx, "qte_mash_square", {
              grappleMode: true,
              blindMode: true,
              blindBurstSec: 1.6,
              timeoutSec: 6.0,
              clearHoldSec: 0.45,
            });
            const gbEl = (gBlindRes && Number(gBlindRes.elapsed) > 0) ? Number(gBlindRes.elapsed) : 0.10;
            burstSec += gbEl;
            combatVetoLeftSec = Math.max(combatVetoLeftSec, 3.0);
          }
        } else if (hasMmG && mmG >= 0.80) {
          grapplePinSec = 0.0;
        } else {
          grapplePinSec = Math.max(0.0, grapplePinSec - dtC * 1.5);
        }
      }
      // FSM v232t (#3124 E354 c06 `死亡` hospital loading screen): Exit combat sprint cleanly on `死亡`/`落網`
      // loading OCR or sustained `>= 0.50s` `loading`/`cutscene`, clear stale `combatVetoLeftSec`, and yield neutral
      // `pos:combat_loading_wait` (strictly K5-bounded <= 12s & preserving Pit Stop 217 0.20s respawn blur)!
      if (ctx.obs && (ctx.obs.s1 === "loading" || ctx.obs.s1 === "cutscene") && (isDeathOrBustedLoadingOcr(ctx.obs) || (combatLoadingSec + 1e-6) >= 0.50)) {
        combatVetoLeftSec = 0;
        let combatLoadWaitSec = 0.0;
        while (combatLoadWaitSec < 12.0 && ctx.obs && (ctx.obs.s1 === "loading" || ctx.obs.s1 === "cutscene")) {
          cycleYielded = true;
          yield {
            lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0,
            buttons: [],
            stage: "on_foot",
            tag: "pos:combat_loading_wait",
          };
          combatLoadWaitSec += stepDt(ctx.obs);
        }
      }
    }

    let consecutiveMissionIdleTicks = 0;
    let consecutiveTopDownInVehProbes = 0;
    // FSM v234d (#3343/#3345 E384 c07 Hospital-Respawn Wall-Lean `s1="cutscene"` `30s` K5 Cure):
    let staticCutsceneIdleSec = 0.0;
    let cutsceneLeanNudgeCdSec = 0.0;
    // FSM v233h P0 #3 (#3277 E372 c01->c02 72s Semi-Truck `topdown_seat_cam_relevel <-> idle_camera_probe_recover` Cure):
    // Non-resetting escalation counter capped strictly at `<= 2×` (`<= 4s`) before forcing Map sell-check (Iron Law #1
    // rejects `卡特萊特搬運者` semi-truck!) or clean K6-safe `△` bailout + cliff-safe walkaway + 20s spatial blacklist!
    let splitBrainInVehEscCount = 0;
    let splitBrainMapCheckTried = false;

    function isExplicitWantedForUnseatedBail(obsW) {
      if (!obsW || typeof obsW !== "object") return false;
      if (obsW.isWanted === true || Number(obsW.wantedLevel) > 0) return true;
      if (Array.isArray(obsW.s1ActiveStates) && obsW.s1ActiveStates.some((st) => String(st || "").toLowerCase() === "is_wanted")) return true;
      return false;
    }

    function* runSplitBrainUnseatedCabBailout() {
      if (globalShadow) return { bailed: false, yielded: false };
      if (!ctx.obs || ctx.obs.s1 === "menu" || ctx.obs.s1 === "map" || ctx.obs.s1 === "loading" || ctx.obs.s1 === "cutscene" || ctx.obs.s1 === "in_water") {
        return { bailed: false, yielded: false };
      }
      if (isAlreadyInVehicle(ctx.obs) || ctx.obs.protagonistStandingVisible === true || isExplicitWantedForUnseatedBail(ctx.obs)) {
        return { bailed: false, yielded: false };
      }
      let yieldedAny = false;
      let triT = 0.0;
      while (triT < 0.35 && ctx.obs && ctx.obs.s1 !== "menu" && ctx.obs.s1 !== "map" && ctx.obs.s1 !== "in_water" && !isExplicitWantedForUnseatedBail(ctx.obs)) {
        const triAct = {
          lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0,
          buttons: ["triangle"], stage: "door_prompt_triangle", tag: "pos:splitbrain_unseated_cab_bailout_tri",
        };
        if (globalThis.__FSM_HFSM__ && typeof globalThis.__FSM_HFSM__.stamp === "function") {
          globalThis.__FSM_HFSM__.stamp(triAct, "5d");
        }
        yieldedAny = true;
        yield triAct;
        triT += stepDt(ctx.obs);
      }
      markIntentionalExitOrDragout();
      blacklistBailedOutCarMission(20.0, 5.5);
      postWalkawayInVehCooldownSec = Math.max(postWalkawayInVehCooldownSec, 4.0);
      const waSign = (summary.cycles % 2 === 0) ? 1.0 : -1.0;
      let waT = 0.0;
      while (waT < 2.00 && ctx.obs && ctx.obs.s1 !== "menu" && ctx.obs.s1 !== "map" && ctx.obs.s1 !== "in_water" && !isExplicitWantedForUnseatedBail(ctx.obs)) {
        const C_wa = globalThis.__FSM_DRIVING_CORE__;
        const geoWa = (C_wa && typeof C_wa.readMinimapGeoShield === "function") ? C_wa.readMinimapGeoShield(ctx.obs) : null;
        let waLx = Number((0.45 * waSign).toFixed(2));
        let waLy = -0.90;
        let waRx = Number((0.35 * waSign).toFixed(2));
        let waBtns = ((waT % 0.40) < 0.16) ? ["cross"] : [];
        if (geoWa && (geoWa.cliffActive || geoWa.waterAhead >= 0.25 || geoWa.waterLeft >= 0.40 || geoWa.waterRight >= 0.40)) {
          waLx = Number(geoWa.cliffLx) || Number((0.75 * (geoWa.safeSign || waSign)).toFixed(2));
          waLy = Math.max(0.0, Number(geoWa.cliffLy) || 0.0);
          waRx = Math.max(-0.42, Math.min(0.42, Number(geoWa.cliffRx) || (0.35 * (geoWa.safeSign || waSign))));
          waBtns = [];
        }
        const waAct = {
          lx: waLx, ly: waLy, rx: waRx, ry: 0, r2: 0, l2: 0,
          buttons: waBtns, stage: "on_foot", tag: "pos:splitbrain_unseated_cab_walkaway",
        };
        if (globalThis.__FSM_HFSM__ && typeof globalThis.__FSM_HFSM__.stamp === "function") {
          globalThis.__FSM_HFSM__.stamp(waAct, "1b");
        }
        yieldedAny = true;
        yield waAct;
        waT += stepDt(ctx.obs);
      }
      splitBrainInVehEscCount = 0;
      splitBrainMapCheckTried = false;
      consecutiveTopDownInVehProbes = 0;
      lastCycleWasOnFoot = true;
      causalVehicleLatched = false;
      summary.alreadyInVehicle = false;
      return { bailed: true, yielded: yieldedAny };
    }

    function* runSplitBrainInVehEscalation() {
      let yieldedAny = false;
      if (
        !splitBrainMapCheckTried &&
        !globalShadow &&
        !isExplicitWantedForUnseatedBail(ctx.obs) &&
        ctx.obs &&
        ctx.obs.s1 === "in_vehicle"
      ) {
        splitBrainMapCheckTried = true;
        const wpSb = yield* safeCall(ctx, "set_paynspray_waypoint", Object.assign(
          { force: true, maxWaypointTotalSec: 7.0, maxWaypointRetries: 1, minSellShopDistM: o.minSellShopDistM, branchIndex: payNSprayBranchIndex },
          passToggleCfg,
          c.waypoint || {}
        ));
        if (_safeCallLastYielded) yieldedAny = true;
        if (wpSb && wpSb.ownCarOrNonSedanRejected) {
          const bResSb = yield* runSplitBrainUnseatedCabBailout();
          if (bResSb && bResSb.yielded) yieldedAny = true;
          return { handled: true, bailed: true, mapRejected: true, yielded: yieldedAny };
        }
        if (wpSb && wpSb.ok) {
          const snapSb = yield* runPostMapSettleAndSnap(wpSb, { afterStepUp: false });
          if (snapSb && snapSb.yielded) yieldedAny = true;
          if (isAlreadyInVehicle(ctx.obs)) {
            splitBrainInVehEscCount = 0;
            splitBrainMapCheckTried = false;
            consecutiveTopDownInVehProbes = 0;
            lastCycleWasOnFoot = false;
            causalVehicleLatched = true;
            summary.alreadyInVehicle = true;
            return { handled: true, seatedNow: true, yielded: yieldedAny };
          }
        }
      }
      // Still trapped unseated in `s1 === "in_vehicle"` after Map sell-check (or Map unavailable) -> clean `△` exit + walkaway!
      if (
        ctx.obs &&
        ctx.obs.s1 === "in_vehicle" &&
        !isAlreadyInVehicle(ctx.obs) &&
        !globalShadow &&
        !isExplicitWantedForUnseatedBail(ctx.obs) &&
        ctx.obs.protagonistStandingVisible !== true
      ) {
        const bResSb2 = yield* runSplitBrainUnseatedCabBailout();
        if (bResSb2 && bResSb2.yielded) yieldedAny = true;
        return { handled: true, bailed: true, mapRejected: false, yielded: yieldedAny };
      }
      splitBrainInVehEscCount = 0;
      splitBrainMapCheckTried = false;
      consecutiveTopDownInVehProbes = 0;
      return { handled: true, bailed: false, yielded: yieldedAny };
    }

    // FSM v233h P0 #2 (#3277 E372 c08->c09 Iron Law #1 Motorcycle 95s Freeze Escape):
    // Bounded max-1× per 25s K6-clean `0.25s` `△` dismount tap + `0.60s` settle + `3.0s` cliff-safe walkaway + 25s blacklist!
    function* runMotoMountTrapDismountMission() {
      if (globalShadow) return false;
      if (Number(globalThis.__FSM_MOTO_DISMOUNT_COOLDOWN_SEC__) > 0.0) return false;
      const obsMt = ctx.obs || {};
      if (
        obsMt.s1 !== "on_foot" ||
        obsMt.protagonistStandingVisible === true ||
        isExplicitWantedForUnseatedBail(obsMt) ||
        isOnFootCombatAttack(obsMt) ||
        isSwimmingWithoutCar(obsMt, ctx) ||
        hasDoorExteriorPromptOcrMission(obsMt)
      ) {
        return false;
      }
      globalThis.__FSM_MOTO_DISMOUNT_COOLDOWN_SEC__ = 25.0;
      globalThis.__FSM_MOTO_TRAP_ZERO_MM_SEC__ = 0.0;
      globalThis.__FSM_MOTO_TRAP_PIVOTS__ = 0;
      globalThis.__FSM_RECENT_STEAL_ATTEMPT_SEC__ = 0.0;
      let triT = 0.0;
      while (triT < 0.25 && ctx.obs && ctx.obs.s1 === "on_foot" && ctx.obs.protagonistStandingVisible !== true && !isExplicitWantedForUnseatedBail(ctx.obs)) {
        const triAct = {
          lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0,
          buttons: ["triangle"], stage: "door_prompt_triangle", tag: "pos:moto_trap_dismount_tri",
        };
        if (globalThis.__FSM_HFSM__ && typeof globalThis.__FSM_HFSM__.stamp === "function") {
          globalThis.__FSM_HFSM__.stamp(triAct, "5d");
        }
        cycleYielded = true;
        yield triAct;
        triT += stepDt(ctx.obs);
      }
      markIntentionalExitOrDragout();
      blacklistBailedOutCarMission(25.0, 6.0);
      let setT = 0.0;
      while (setT < 0.60 && ctx.obs && ctx.obs.s1 === "on_foot" && !isExplicitWantedForUnseatedBail(ctx.obs)) {
        const setAct = {
          lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0,
          buttons: [], stage: "on_foot", tag: "pos:moto_trap_dismount_settle",
        };
        if (globalThis.__FSM_HFSM__ && typeof globalThis.__FSM_HFSM__.stamp === "function") {
          globalThis.__FSM_HFSM__.stamp(setAct, "1b");
        }
        cycleYielded = true;
        yield setAct;
        setT += stepDt(ctx.obs);
      }
      const waSignM = (summary.cycles % 2 === 0) ? 1.0 : -1.0;
      let waT = 0.0;
      while (waT < 3.00 && ctx.obs && ctx.obs.s1 === "on_foot" && !isExplicitWantedForUnseatedBail(ctx.obs) && !isSwimmingWithoutCar(ctx.obs, ctx)) {
        const C_mtW = globalThis.__FSM_DRIVING_CORE__;
        const geoMtW = (C_mtW && typeof C_mtW.readMinimapGeoShield === "function") ? C_mtW.readMinimapGeoShield(ctx.obs) : null;
        let waLx = Number((0.45 * waSignM).toFixed(2));
        let waLy = -0.90;
        let waRx = Number((0.35 * waSignM).toFixed(2));
        let waBtns = ((waT % 0.40) < 0.16) ? ["cross"] : [];
        if (geoMtW && (geoMtW.cliffActive || geoMtW.waterAhead >= 0.25 || geoMtW.waterLeft >= 0.40 || geoMtW.waterRight >= 0.40)) {
          waLx = Number(geoMtW.cliffLx) || Number((0.75 * (geoMtW.safeSign || waSignM)).toFixed(2));
          waLy = Math.max(0.0, Number(geoMtW.cliffLy) || 0.0);
          waRx = Math.max(-0.42, Math.min(0.42, Number(geoMtW.cliffRx) || (0.35 * (geoMtW.safeSign || waSignM))));
          waBtns = [];
        }
        const waAct = {
          lx: waLx, ly: waLy, rx: waRx, ry: 0, r2: 0, l2: 0,
          buttons: waBtns, stage: "on_foot", tag: "pos:moto_trap_dismount_walkaway",
        };
        if (globalThis.__FSM_HFSM__ && typeof globalThis.__FSM_HFSM__.stamp === "function") {
          globalThis.__FSM_HFSM__.stamp(waAct, "1b");
        }
        cycleYielded = true;
        yield waAct;
        waT += stepDt(ctx.obs);
      }
      return true;
    }

    // FSM v232x (#3171/#3172 E359 c02/c03 Top-Down Seated-Car `mission_continuous_idle` -> `K5_STATE_OVER_30S` Cure):
    // 2-phase 100% K6-clean chase-camera relevel (`stage: "qte_lockpick"`, `ry = ±0.50`, `<=0.35s`) + gentle throttle
    // snap (`stage: "driving"`, `r2 = 0.34`, strictly `0% r2+l2`, `<=0.45s`), breaking immediately once seated confirms!
    function* runTopDownSeatCamRelevelProbe() {
      let yieldedAny = false;
      const isSafeInVehObs = (oChk) => Boolean(
        oChk &&
        oChk.s1 === "in_vehicle" &&
        !isOnFootFalseInVehicleVetoMission(oChk) &&
        !isSwimmingWithoutCar(oChk, ctx) &&
        !isSunnyFalseSeatedOverrideActive(oChk, 0)
      );
      const isConfirmedSeatedNow = (oChk) => Boolean(
        oChk && (
          isAlreadyInVehicle(oChk) ||
          (oChk.traffic && oChk.traffic.egoCarVisible === true && (Number(oChk.traffic.egoCarCoverage) || 0) >= 0.25 && oChk.s1 === "in_vehicle")
        )
      );
      let camT = 0.0;
      while (camT < 0.35 && isSafeInVehObs(ctx.obs) && !isConfirmedSeatedNow(ctx.obs)) {
        const bevTd = (ctx.obs.bev && typeof ctx.obs.bev === "object")
          ? ctx.obs.bev
          : ((ctx.obs.bev25cm && typeof ctx.obs.bev25cm === "object") ? ctx.obs.bev25cm : null);
        const dtTd = readDynTruthMission(ctx.obs);
        const pitTd = (bevTd && bevTd.pitchDeg !== undefined && bevTd.pitchDeg !== null && Number.isFinite(Number(bevTd.pitchDeg)))
          ? Number(bevTd.pitchDeg)
          : ((dtTd && Number.isFinite(dtTd.physPitchDeg)) ? dtTd.physPitchDeg : NaN);
        if (Number.isFinite(pitTd) && pitTd > -14.0 && pitTd < 8.0 && camT >= 0.15) break;
        const camRy = (Number.isFinite(pitTd) && pitTd >= 10.0) ? 0.50 : -0.50;
        const camAct = {
          lx: 0, ly: 0, rx: 0, ry: camRy, r2: 0, l2: 0,
          buttons: [], stage: "qte_lockpick", tag: "pos:topdown_seat_cam_relevel",
        };
        if (globalThis.__FSM_HFSM__ && typeof globalThis.__FSM_HFSM__.stamp === "function") {
          globalThis.__FSM_HFSM__.stamp(camAct, "3b");
        }
        yieldedAny = true;
        yield camAct;
        camT += stepDt(ctx.obs);
      }
      let thrT = 0.0;
      while (thrT < 0.45 && isSafeInVehObs(ctx.obs) && !isConfirmedSeatedNow(ctx.obs)) {
        const bevPr = (ctx.obs.bev && typeof ctx.obs.bev === "object")
          ? ctx.obs.bev
          : ((ctx.obs.bev25cm && typeof ctx.obs.bev25cm === "object") ? ctx.obs.bev25cm : null);
        let maxFwdM = 9.0;
        let maxRevM = 4.0;
        if (bevPr && Array.isArray(bevPr.fwdArcClearM) && bevPr.fwdArcClearM.length >= 7) {
          maxFwdM = 0.0;
          for (let fi = 0; fi < bevPr.fwdArcClearM.length; fi++) {
            const v = Number(bevPr.fwdArcClearM[fi]);
            if (Number.isFinite(v) && v > maxFwdM) maxFwdM = v;
          }
        } else if (bevPr && Number.isFinite(Number(bevPr.bestFwdClearM))) {
          maxFwdM = Number(bevPr.bestFwdClearM);
        }
        if (bevPr && Array.isArray(bevPr.revArcClearM) && bevPr.revArcClearM.length >= 3) {
          maxRevM = 0.0;
          for (let ri = 0; ri < bevPr.revArcClearM.length; ri++) {
            const v = Number(bevPr.revArcClearM[ri]);
            if (Number.isFinite(v) && v > maxRevM) maxRevM = v;
          }
        }
        const fwdSafe = Boolean(maxFwdM >= 2.25 && !(bevPr && bevPr.l5ContactLocked === true));
        const revSafe = Boolean(!fwdSafe && maxRevM >= 2.0);
        const outR2 = fwdSafe ? 0.34 : 0.0;
        const outL2 = revSafe ? 0.42 : 0.0;
        const drvAct = {
          lx: 0, ly: 0, rx: 0, ry: 0, r2: outR2, l2: outL2,
          buttons: [], stage: "driving", tag: "pos:topdown_seat_cam_relevel",
        };
        if (globalThis.__FSM_HFSM__ && typeof globalThis.__FSM_HFSM__.stamp === "function") {
          globalThis.__FSM_HFSM__.stamp(drvAct, "5a");
        }
        yieldedAny = true;
        yield drvAct;
        thrT += stepDt(ctx.obs);
      }
      return { yielded: yieldedAny, seatedNow: isConfirmedSeatedNow(ctx.obs) };
    }

    // FSM v232y (#3184 P0 #1 — E360 c07 1.19km `珍珠區` Post-Map High-Angle `s1="on_foot"` Chase-Cam Snap Cure):
    // Right after `set_paynspray_waypoint` exits map, a high-angle camera (`pit=-15°..-31°`) can make VisionV31 &
    // dynamicTruth report `s1="on_foot", physSeatedInCar=false` even while seated inside the verified stolen car!
    // Emit a K6-clean 2-phase chase-cam snap probe (`stage:"qte_lockpick"`, `ry=±0.50`, `<=0.30s` -> `stage:"driving"`,
    // `r2=0.36`, strictly `0% r2+l2`, `<=0.65s`), breaking immediately on tick 1 once seated confirms!
    function* runPostMapCamSnapProbe(sawHighAngleInit) {
      let yieldedAny = false;
      let sawHighAngle = Boolean(sawHighAngleInit);
      const readPitchPm = (oChk) => {
        if (!oChk || typeof oChk !== "object") return NaN;
        const bPm = (oChk.bev && typeof oChk.bev === "object")
          ? oChk.bev
          : ((oChk.bev25cm && typeof oChk.bev25cm === "object") ? oChk.bev25cm : null);
        if (bPm && bPm.pitchDeg !== undefined && bPm.pitchDeg !== null && Number.isFinite(Number(bPm.pitchDeg))) {
          return Number(bPm.pitchDeg);
        }
        const dtPm = readDynTruthMission(oChk);
        return (dtPm && Number.isFinite(dtPm.physPitchDeg)) ? dtPm.physPitchDeg : NaN;
      };
      const isSafePostMapSnapObs = (oChk) => Boolean(
        oChk &&
        oChk.s1 !== "menu" &&
        oChk.s1 !== "map" &&
        oChk.s1 !== "in_water" &&
        oChk.s1 !== "in_combat" &&
        oChk.protagonistStandingVisible !== true &&
        !isOnFootFalseInVehicleVetoMission(oChk) &&
        !isSwimmingWithoutCar(oChk, ctx) &&
        !isSunnyFalseSeatedOverrideActive(oChk, 0)
      );
      let camT = 0.0;
      // FSM v233a P0 #1 (#3201 E362 c07->c08): Strengthen Phase A pitch-level (`ry=-0.85` up to `0.75s` when
      // topDownActive / deep pitch `<= -18°`, vs old `ry=-0.50` / `0.30s` which left camera at `-38°` -> front windshield!)
      const initBevPm = (ctx.obs && ctx.obs.bev && typeof ctx.obs.bev === "object")
        ? ctx.obs.bev
        : ((ctx.obs && ctx.obs.bev25cm && typeof ctx.obs.bev25cm === "object") ? ctx.obs.bev25cm : null);
      const initPitPm = readPitchPm(ctx.obs);
      const deepTopDownPm = Boolean(
        (initBevPm && initBevPm.topDownActive === true) ||
        (Number.isFinite(initPitPm) && initPitPm <= -25.0)
      );
      const phaseACapSec = deepTopDownPm ? 0.60 : (sawHighAngle ? 0.35 : 0.30);
      while (camT < phaseACapSec && isSafePostMapSnapObs(ctx.obs) && !isAlreadyInVehicle(ctx.obs)) {
        const pitP = readPitchPm(ctx.obs);
        const curBevPm = (ctx.obs && ctx.obs.bev && typeof ctx.obs.bev === "object")
          ? ctx.obs.bev
          : ((ctx.obs && ctx.obs.bev25cm && typeof ctx.obs.bev25cm === "object") ? ctx.obs.bev25cm : null);
        const curTdPm = Boolean(curBevPm && curBevPm.topDownActive === true);
        if (Number.isFinite(pitP) && pitP <= -12.0) sawHighAngle = true;
        if (Number.isFinite(pitP) && pitP > -12.0 && pitP < 8.0 && !curTdPm && camT >= 0.20) break;
        const camRy = (Number.isFinite(pitP) && pitP >= 10.0) ? 0.50 : -0.85;
        const camAct = {
          lx: 0, ly: 0, rx: 0, ry: camRy, r2: 0, l2: 0,
          buttons: [], stage: "qte_lockpick", tag: "pos:post_map_cam_snap_probe",
        };
        if (globalThis.__FSM_HFSM__ && typeof globalThis.__FSM_HFSM__.stamp === "function") {
          globalThis.__FSM_HFSM__.stamp(camAct, "4e");
        }
        yieldedAny = true;
        yield camAct;
        camT += stepDt(ctx.obs);
      }
      let thrT = 0.0;
      while (thrT < 0.65 && isSafePostMapSnapObs(ctx.obs) && !isAlreadyInVehicle(ctx.obs)) {
        const pitP = readPitchPm(ctx.obs);
        if (Number.isFinite(pitP) && pitP <= -12.0) sawHighAngle = true;
        const bevPm = (ctx.obs.bev && typeof ctx.obs.bev === "object")
          ? ctx.obs.bev
          : ((ctx.obs.bev25cm && typeof ctx.obs.bev25cm === "object") ? ctx.obs.bev25cm : null);
        let maxFwdM = 9.0;
        let maxRevM = 4.0;
        if (bevPm && Array.isArray(bevPm.fwdArcClearM) && bevPm.fwdArcClearM.length >= 7) {
          maxFwdM = 0.0;
          for (let fi = 0; fi < bevPm.fwdArcClearM.length; fi++) {
            const v = Number(bevPm.fwdArcClearM[fi]);
            if (Number.isFinite(v) && v > maxFwdM) maxFwdM = v;
          }
        } else if (bevPm && Number.isFinite(Number(bevPm.bestFwdClearM))) {
          maxFwdM = Number(bevPm.bestFwdClearM);
        }
        if (bevPm && Array.isArray(bevPm.revArcClearM) && bevPm.revArcClearM.length >= 3) {
          maxRevM = 0.0;
          for (let ri = 0; ri < bevPm.revArcClearM.length; ri++) {
            const v = Number(bevPm.revArcClearM[ri]);
            if (Number.isFinite(v) && v > maxRevM) maxRevM = v;
          }
        }
        const l5BlockedPm = Boolean(bevPm && bevPm.l5ContactLocked === true);
        const fwdSafePm = Boolean(!l5BlockedPm && (maxFwdM >= 2.25 || sawHighAngle));
        const revSafePm = Boolean(!fwdSafePm && maxRevM >= 2.0);
        const outR2Pm = fwdSafePm ? 0.36 : 0.0;
        const outL2Pm = revSafePm ? 0.42 : 0.0;
        const drvAct = {
          lx: 0, ly: 0, rx: 0, ry: 0, r2: outR2Pm, l2: outL2Pm,
          buttons: [], stage: "driving", tag: "pos:post_map_cam_snap_probe",
        };
        if (globalThis.__FSM_HFSM__ && typeof globalThis.__FSM_HFSM__.stamp === "function") {
          globalThis.__FSM_HFSM__.stamp(drvAct, "5a");
        }
        yieldedAny = true;
        yield drvAct;
        thrT += stepDt(ctx.obs);
      }
      return { yielded: yieldedAny, seatedNow: isAlreadyInVehicle(ctx.obs) };
    }

    // FSM v232z (P1 #3 — E361 c02/c03 Top-Down Wall-Pin `s1="on_foot"` Seated/Wanted Snap Cure):
    // When Jason is seated inside a vehicle (no intentional `△` exit or dragout) and a top-down/wall-pin camera
    // (`topDownActive || pit <= -18° || l5ContactLocked || (egoCarVisible && cov >= 0.25)`) flips `s1="on_foot"` &
    // `physSeatedInCar=false`, fire AT MOST ONE bounded K6-clean 2-phase probe (`qte_lockpick` `ry=-0.45` `<=0.30s`
    // -> `driving` `l2=0.55` when rear open `>=1.5m` else `r2=0.36`, strictly `0% r2+l2`, `<=0.45s`) BEFORE
    // falling into on-foot `evade_police_sf` / `lock_and_approach` / `mouse_maze_escape`!
    function isTopDownWallPinSeatedFlipCandidate(obsTd) {
      if (globalShadow || !obsTd || typeof obsTd !== "object") return false;
      if (topDownOnFootProbeUsedThisPin || intentionalExitOrDragoutSinceSeat) return false;
      if (obsTd.s1 !== "on_foot") return false;
      if (obsTd.protagonistStandingVisible === true) return false;
      if (isOnFootCombatAttack(obsTd) || combatVetoLeftSec > 0) return false;
      if (postWalkawayInVehCooldownSec > 3.0 || onFootSettleGpsCooldownSec > 0) return false;
      if (isSwimmingWithoutCar(obsTd, ctx) || isSunnyFalseSeatedOverrideActive(obsTd, 0)) return false;
      if (isPostLoadingRespawnInVehFlicker(obsTd)) return false;
      if (hasDoorExteriorPromptOcrMission(obsTd)) return false;
      const recentSeatedSec = Number(globalThis.__FSM_RECENT_SEATED_NO_EXIT_SEC__);
      const hasRecentSeated = Boolean(causalVehicleLatched || (Number.isFinite(recentSeatedSec) && recentSeatedSec <= 4.0));
      if (!hasRecentSeated) return false;
      const bevTd = (obsTd.bev && typeof obsTd.bev === "object")
        ? obsTd.bev
        : ((obsTd.bev25cm && typeof obsTd.bev25cm === "object") ? obsTd.bev25cm : null);
      const dtTd = readDynTruthMission(obsTd);
      const pitTd = (bevTd && bevTd.pitchDeg !== undefined && bevTd.pitchDeg !== null && Number.isFinite(Number(bevTd.pitchDeg)))
        ? Number(bevTd.pitchDeg)
        : ((dtTd && Number.isFinite(dtTd.physPitchDeg)) ? dtTd.physPitchDeg : NaN);
      const topDownCamTd = Boolean(
        (bevTd && bevTd.topDownActive === true) ||
        (Number.isFinite(pitTd) && pitTd <= -18.0)
      );
      const wallPinTd = Boolean(bevTd && bevTd.l5ContactLocked === true);
      const trTd = (obsTd.traffic && typeof obsTd.traffic === "object") ? obsTd.traffic : null;
      const egoCovTd = (trTd && Number.isFinite(Number(trTd.egoCarCoverage))) ? Number(trTd.egoCarCoverage) : 0.0;
      const egoVisStrongTd = Boolean(trTd && trTd.egoCarVisible === true && egoCovTd >= 0.25);
      return Boolean(topDownCamTd || wallPinTd || egoVisStrongTd);
    }

    function* runTopDownWallPinOnFootProbe() {
      let yieldedAny = false;
      const isSeatedSnapWp = (oChk) => {
        if (!oChk || typeof oChk !== "object") return false;
        const dtS = readDynTruthMission(oChk);
        if (dtS !== null) return dtS.physSeatedInCar === true;
        return isAlreadyInVehicle(oChk);
      };
      const isSafeWallPinObs = (oChk) => Boolean(
        oChk &&
        oChk.s1 !== "menu" &&
        oChk.s1 !== "map" &&
        oChk.s1 !== "loading" &&
        oChk.s1 !== "in_water" &&
        oChk.s1 !== "in_combat" &&
        oChk.protagonistStandingVisible !== true &&
        !isOnFootCombatAttack(oChk) &&
        !hasDoorExteriorPromptOcrMission(oChk) &&
        !isSwimmingWithoutCar(oChk, ctx) &&
        !isSunnyFalseSeatedOverrideActive(oChk, 0)
      );
      let camT = 0.0;
      while (camT < 0.30 && isSafeWallPinObs(ctx.obs) && !isSeatedSnapWp(ctx.obs)) {
        const camAct = {
          lx: 0, ly: 0, rx: 0, ry: -0.45, r2: 0, l2: 0,
          buttons: [], stage: "qte_lockpick", tag: "pos:topdown_wallpin_onfoot_probe",
        };
        if (globalThis.__FSM_HFSM__ && typeof globalThis.__FSM_HFSM__.stamp === "function") {
          globalThis.__FSM_HFSM__.stamp(camAct, "5a");
        }
        yieldedAny = true;
        yield camAct;
        camT += stepDt(ctx.obs);
      }
      let drvT = 0.0;
      const baseMmWp = Math.max(0.0, Number(ctx.obs && ctx.obs.minimapDiff) || 0.0);
      let minProbeMm = baseMmWp;
      let pedalMotionSec = 0.0;
      let peakProbeMm = 0.0;
      // FSM v235k (E422 c01 f=4283..4335) + FSM v235p (E431 c07 f=2380..2470 Low-vehFrac Tan Van Seated Proof Cure):
      // `l2=0.55` / `r2=0.36` with `lx=0, ly=0` CANNOT move an on-foot character on the minimap. Track `minProbeMm`
      // so residual `ry=-0.45` camera-pitch `mm` never inflates the surge baseline, dynamically extend the probe to
      // `1.35s` when `minimapDiff` genuinely rises (`>= max(1.8, refBaseMm + 1.1)` with `motion >= 2.5`), and accept
      // `vehFrac >= 0.12 || hasRealGps(0.35) || (egoCarVisible && egoCarCoverage >= 0.25)` so tan/white vans with
      // `vehFrac = 0.01` on gravel (`E431 c07`) transition cleanly into driving instead of stalling 47s on foot!
      while (drvT < (pedalMotionSec > 0.0 ? 1.35 : 0.45) && isSafeWallPinObs(ctx.obs) && !isSeatedSnapWp(ctx.obs)) {
        const bevWp = (ctx.obs.bev && typeof ctx.obs.bev === "object")
          ? ctx.obs.bev
          : ((ctx.obs.bev25cm && typeof ctx.obs.bev25cm === "object") ? ctx.obs.bev25cm : null);
        let maxRevM = 4.0;
        let maxFwdM = 7.5;
        if (bevWp && Array.isArray(bevWp.revArcClearM) && bevWp.revArcClearM.length >= 3) {
          maxRevM = 0.0;
          for (let ri = 0; ri < bevWp.revArcClearM.length; ri++) {
            const rv = Number(bevWp.revArcClearM[ri]);
            if (Number.isFinite(rv) && rv > maxRevM) maxRevM = rv;
          }
        } else if (bevWp && Number.isFinite(Number(bevWp.bestRevClearM))) {
          maxRevM = Number(bevWp.bestRevClearM);
        }
        if (bevWp && Array.isArray(bevWp.fwdArcClearM) && bevWp.fwdArcClearM.length >= 7) {
          maxFwdM = 0.0;
          for (let fi = 0; fi < bevWp.fwdArcClearM.length; fi++) {
            const fv = Number(bevWp.fwdArcClearM[fi]);
            if (Number.isFinite(fv) && fv > maxFwdM) maxFwdM = fv;
          }
        } else if (bevWp && Number.isFinite(Number(bevWp.bestFwdClearM))) {
          maxFwdM = Number(bevWp.bestFwdClearM);
        }
        const l5Wp = Boolean(bevWp && bevWp.l5ContactLocked === true);
        let outL2Wp = 0.0;
        let outR2Wp = 0.0;
        if (maxRevM >= 1.5) {
          outL2Wp = 0.55;
        } else if (!l5Wp && maxFwdM >= 2.25) {
          outR2Wp = 0.36;
        } else {
          break;
        }
        const drvAct = {
          lx: 0, ly: 0, rx: 0, ry: 0, r2: outR2Wp, l2: outL2Wp,
          buttons: [], stage: "driving", tag: "pos:topdown_wallpin_onfoot_probe",
        };
        if (globalThis.__FSM_HFSM__ && typeof globalThis.__FSM_HFSM__.stamp === "function") {
          globalThis.__FSM_HFSM__.stamp(drvAct, "5a");
        }
        yieldedAny = true;
        yield drvAct;
        const dStepWp = stepDt(ctx.obs);
        drvT += dStepWp;
        const mmWpNow = Number(ctx.obs && ctx.obs.minimapDiff) || 0.0;
        if (mmWpNow < minProbeMm) minProbeMm = mmWpNow;
        const refBaseMmWp = drvT >= 0.25 ? Math.min(baseMmWp, minProbeMm) : baseMmWp;
        const motWpNow = Math.max(
          Number(ctx.obs && ctx.obs.motionEma) || 0.0,
          Number(ctx.obs && ctx.obs.motion) || 0.0
        );
        if (mmWpNow >= Math.max(1.8, refBaseMmWp + 1.1) && motWpNow >= 2.5) {
          pedalMotionSec += dStepWp;
          if (mmWpNow > peakProbeMm) peakProbeMm = mmWpNow;
        }
      }
      topDownOnFootProbeUsedThisPin = true;
      const vfPostWp = Number(ctx.obs && ctx.obs.vehFrac) || 0.0;
      const trPostWp = (ctx.obs && ctx.obs.traffic && typeof ctx.obs.traffic === "object") ? ctx.obs.traffic : null;
      const vehVisualOrGpsWp = Boolean(
        vfPostWp >= 0.12 ||
        hasRealGps(ctx.obs, 0.35) ||
        (trPostWp && trPostWp.egoCarVisible === true && Number(trPostWp.egoCarCoverage) >= 0.25)
      );
      const pedalMotionProofWp = Boolean(
        pedalMotionSec >= 0.20 &&
        peakProbeMm >= 2.5 &&
        vehVisualOrGpsWp &&
        isSafeWallPinObs(ctx.obs)
      );
      const seatedNowWp = Boolean(isSeatedSnapWp(ctx.obs) || pedalMotionProofWp);
      if (seatedNowWp) {
        topDownOnFootProbeUsedThisPin = false;
        intentionalExitOrDragoutSinceSeat = false;
        globalThis.__FSM_RECENT_SEATED_NO_EXIT_SEC__ = 0.0;
      }
      return { yielded: yieldedAny, seatedNow: seatedNowWp, pedalMotionProof: pedalMotionProofWp };
    }

    // FSM v232z (P0 #2 — E361 c10 Layer 2 Step-Up Post-Map Settle + Snap Parity):
    // Shared post-map settle (`<= 0.50s` absorbing `map`/`menu`/`cutscene`/unseated fade) + K6-clean 2-phase
    // `runPostMapCamSnapProbe()` helper invoked after BOTH Map #1 AND Layer 2 `wpStepUp` / `wpEarlyStep`!
    function* runPostMapSettleAndSnap(wpObj, snapOpts) {
      let yieldedAny = false;
      let ranSnap = false;
      const afterStepUp = Boolean(snapOpts && snapOpts.afterStepUp);
      let postMapSettleT = 0;
      let sawHighAnglePostMap = false;
      let sawCutscenePostMap = false;
      while (postMapSettleT < 0.50 && ctx.obs && ctx.obs.s1 !== "in_water" && ctx.obs.s1 !== "in_combat") {
        const dtPm = readDynTruthMission(ctx.obs);
        const bevPmS = (ctx.obs.bev && typeof ctx.obs.bev === "object")
          ? ctx.obs.bev
          : ((ctx.obs.bev25cm && typeof ctx.obs.bev25cm === "object") ? ctx.obs.bev25cm : null);
        const pitPmS = (bevPmS && bevPmS.pitchDeg !== undefined && bevPmS.pitchDeg !== null && Number.isFinite(Number(bevPmS.pitchDeg)))
          ? Number(bevPmS.pitchDeg)
          : ((dtPm && Number.isFinite(dtPm.physPitchDeg)) ? dtPm.physPitchDeg : NaN);
        if (Number.isFinite(pitPmS) && pitPmS <= -12.0) sawHighAnglePostMap = true;
        if (ctx.obs.s1 === "cutscene") sawCutscenePostMap = true;
        const mapFadeNow = Boolean(
          ctx.obs.s1 === "map" ||
          ctx.obs.s1 === "menu" ||
          ctx.obs.s1 === "cutscene" ||
          (dtPm !== null && (dtPm.physSeatedInCar === false || dtPm.physEngineActive === false))
        );
        if (!mapFadeNow) break;
        yieldedAny = true;
        const pmAct = { lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0, buttons: [], stage: "driving", tag: "pos:post_map_close_settle" };
        if (globalThis.__FSM_HFSM__ && typeof globalThis.__FSM_HFSM__.stamp === "function") globalThis.__FSM_HFSM__.stamp(pmAct, "4e");
        yield pmAct;
        postMapSettleT += stepDt(ctx.obs);
      }
      const dtPostMapSnap = readDynTruthMission(ctx.obs);
      const needPostMapCamSnapNow = Boolean(
        !globalShadow &&
        !(wpObj && wpObj.skipped) &&
        !isAlreadyInVehicle(ctx.obs) &&
        (sawHighAnglePostMap || sawCutscenePostMap || afterStepUp || (wpObj && wpObj.stolenSedanConfirmed) || (dtPostMapSnap !== null && hasActiveGpsRoute(ctx.obs, 0.35))) &&
        ctx.obs &&
        ctx.obs.s1 !== "menu" &&
        ctx.obs.s1 !== "map" &&
        ctx.obs.s1 !== "in_water" &&
        ctx.obs.s1 !== "in_combat" &&
        ctx.obs.protagonistStandingVisible !== true &&
        !isOnFootFalseInVehicleVetoMission(ctx.obs) &&
        !isSwimmingWithoutCar(ctx.obs, ctx) &&
        !isSunnyFalseSeatedOverrideActive(ctx.obs, 0)
      );
      if (needPostMapCamSnapNow) {
        const snapRes = yield* runPostMapCamSnapProbe(sawHighAnglePostMap || sawCutscenePostMap || afterStepUp);
        if (snapRes && snapRes.yielded) yieldedAny = true;
        ranSnap = true;
      }
      return { yielded: yieldedAny, ranSnap: ranSnap };
    }

    // FSM v232x (#3172 Hard Anti-K5 Invariant): Bounded K6-clean on-foot / camera nudge (`<=0.55s`) guarded against
    // waterfront cliffs so `mission_continuous_idle` can NEVER dwell > 4 ticks or trip `K5_STATE_OVER_30S`!
    function* runIdleCameraProbeRecover() {
      let yieldedAny = false;
      const probeSign = (summary.cycles % 2 === 0) ? 1.0 : -1.0;
      let recT = 0.0;
      while (
        recT < 0.55 &&
        ctx.obs &&
        ctx.obs.s1 !== "menu" &&
        ctx.obs.s1 !== "map" &&
        ctx.obs.s1 !== "loading" &&
        ctx.obs.s1 !== "cutscene" &&
        ctx.obs.s1 !== "in_water" &&
        !isAlreadyInVehicle(ctx.obs)
      ) {
        const C_rec = globalThis.__FSM_DRIVING_CORE__;
        const geoRec = (C_rec && typeof C_rec.readMinimapGeoShield === "function")
          ? C_rec.readMinimapGeoShield(ctx.obs)
          : null;
        let recLx = Number((0.40 * probeSign).toFixed(2));
        let recLy = -0.65;
        let recRx = Number((0.35 * probeSign).toFixed(2));
        if (geoRec && (geoRec.cliffActive || geoRec.waterAhead >= 0.20 || geoRec.waterLeft >= 0.40 || geoRec.waterRight >= 0.40)) {
          recLx = Number(geoRec.cliffLx) || Number((0.75 * (geoRec.safeSign || probeSign)).toFixed(2));
          recLy = Math.max(0.0, Number(geoRec.cliffLy) || 0.0);
          recRx = Math.max(-0.42, Math.min(0.42, Number(geoRec.cliffRx) || (0.35 * (geoRec.safeSign || probeSign))));
        }
        const recAct = {
          lx: recLx, ly: recLy, rx: recRx, ry: 0, r2: 0, l2: 0,
          buttons: [], stage: "on_foot", tag: "pos:idle_camera_probe_recover",
        };
        if (globalThis.__FSM_HFSM__ && typeof globalThis.__FSM_HFSM__.stamp === "function") {
          globalThis.__FSM_HFSM__.stamp(recAct, "1b");
        }
        yieldedAny = true;
        yield recAct;
        recT += stepDt(ctx.obs);
      }
      return { yielded: yieldedAny };
    }

    // FSM v234c (#3325 E379 c06 Van-Roof Camera-Clip False `s1="menu"` Unclip Cure):
    // Strict context-aware check ensuring ZERO Pause/Map/Shop UI (`!isPauseOrMapUiVisible`, VI logo < 0.45)
    // before running a bounded K6-clean camera orbit/pitch unclip (`qte_lockpick`, `<= 0.35s`) + optional
    // BEV-CBF-safe gentle forward roll (`driving`, `r2=0.34`, `0% r2+l2`, `<= 0.30s`) instead of looping `○`!
    let falseMenuUnclipSign = 1;
    function isFalseMenuCamClipWithCtx(cChk, shopOcr) {
      if (!cChk || !cChk.obs || cChk.obs.s1 !== "menu") return false;
      if (!isFalseMenuLiveDriveMission(cChk.obs, shopOcr)) return false;
      if (isPauseOrMapUiVisible(cChk)) return false;
      const pbFm = matchCvSig(cChk, BLIND_MATCHER_PROBE_MISSION_SIG);
      const viFm = matchCvSig(cChk, PAUSE_VI_PINK_LOGO_SIG);
      if (viFm >= 0.45 && Math.abs(viFm - pbFm) > 0.15) return false;
      return true;
    }

    function* runFalseMenuCamUnclipProbe() {
      let yieldedAny = false;
      falseMenuUnclipSign = -falseMenuUnclipSign;
      const rxUnclip = Number((0.55 * falseMenuUnclipSign).toFixed(2));
      // Phase 1 (`<= 0.35s`): K6-clean `qte_lockpick` camera pitch-up + orbit nudge (`0` buttons, `0% r2+l2`)
      let uCamT = 0.0;
      while (
        uCamT < 0.35 &&
        ctx.obs &&
        isFalseMenuCamClipWithCtx(ctx) &&
        !(ctx.obs.dynamicTruth && ctx.obs.dynamicTruth.physSeatedInCar === true)
      ) {
        const uAct = {
          lx: 0, ly: 0, rx: rxUnclip, ry: -0.55, r2: 0, l2: 0,
          buttons: [], stage: "qte_lockpick", tag: "pos:false_menu_cam_unclip",
        };
        if (globalThis.__FSM_HFSM__ && typeof globalThis.__FSM_HFSM__.stamp === "function") {
          globalThis.__FSM_HFSM__.stamp(uAct, "5a");
        }
        yieldedAny = true;
        yield uAct;
        uCamT += stepDt(ctx.obs);
      }
      // Phase 2 (`<= 0.30s`): BEV-CBF-safe gentle forward nudge (`r2=0.34`, `0% r2+l2`) to pop chase cam out of van roof
      let uDrvT = 0.0;
      while (
        uDrvT < 0.30 &&
        ctx.obs &&
        isFalseMenuCamClipWithCtx(ctx) &&
        !(ctx.obs.dynamicTruth && ctx.obs.dynamicTruth.physSeatedInCar === true)
      ) {
        const bU = (ctx.obs.bev && typeof ctx.obs.bev === "object")
          ? ctx.obs.bev
          : ((ctx.obs.bev25cm && typeof ctx.obs.bev25cm === "object") ? ctx.obs.bev25cm : null);
        const l5U = Boolean(bU && bU.l5ContactLocked === true);
        const fwdClrU = (bU && Number.isFinite(Number(bU.bestFwdClearM))) ? Number(bU.bestFwdClearM) : 0.0;
        const cmdBlkCloseU = Boolean(bU && bU.cmdArcBlocked === true && Number.isFinite(Number(bU.cmdArcClearM)) && Number(bU.cmdArcClearM) <= 2.25);
        if (l5U || cmdBlkCloseU || fwdClrU < 2.25) break;
        const dAct = {
          lx: 0, ly: 0, rx: 0, ry: 0, r2: 0.34, l2: 0,
          buttons: [], stage: "driving", tag: "pos:false_menu_cam_unclip_drive",
        };
        if (globalThis.__FSM_HFSM__ && typeof globalThis.__FSM_HFSM__.stamp === "function") {
          globalThis.__FSM_HFSM__.stamp(dAct, "5a");
        }
        yieldedAny = true;
        yield dAct;
        uDrvT += stepDt(ctx.obs);
      }
      const unclipped = Boolean(
        ctx.obs && (
          ctx.obs.s1 === "in_vehicle" ||
          (ctx.obs.dynamicTruth && ctx.obs.dynamicTruth.physSeatedInCar === true)
        )
      );
      return { yielded: yieldedAny, unclipped: unclipped };
    }

    // FSM v234d (#3343/#3345 E384 c07 Hospital-Respawn Wall-Lean `s1="cutscene"` `30s` K5 Cure):
    // After WASTED (`死亡`), GTA VI can spawn Jason in a static no-HUD hospital wall-lean idle pose
    // (`s1="cutscene"`, `mm < 1.0`, `mot < 2.0`, `spd < 0.2`, ZERO OCR). Strictly verify ZERO Pause /
    // Map / Loading / Sell-Shop / Death / Busted / In-Vehicle cues before emitting a brief K6-clean
    // `0.35s` walk-step nudge (`stage: "on_foot"`, `ly: -0.60`, `0% r2+l2`, HFSM `"1b"`) after `>= 8.0s`
    // continuous static wall-lean (repeated at most every `4.0s`) so Jason breaks the lean pose in `~8s`
    // instead of freezing for `30s` into `K5_STATE_OVER_30S:mission_continuous_idle`!
    function isStaticCutsceneLeanIdle(cChk) {
      if (globalShadow || !cChk || !cChk.obs || cChk.obs.s1 !== "cutscene") return false;
      const oC = cChk.obs;
      if (oC.cvIsPausedMenu === true || (Number(oC.viLogoSc) || 0) >= 0.45) return false;
      if (oC.engineRunning === true) return false;
      if (oC.isWanted === true || Number(oC.wantedLevel) > 0) return false;
      if (Array.isArray(oC.s1ActiveStates) && oC.s1ActiveStates.some((st) => String(st || "").toLowerCase() === "is_wanted")) return false;
      if (oC.route && oC.route.destInMinimap === true) return false;
      const dtC = readDynTruthMission(oC);
      if (dtC && (dtC.physSeatedInCar === true || dtC.physEngineActive === true)) return false;
      // Static motion gate (`mm < 1.0`, `mot < 2.0`, `spd < 0.2`) — NEVER disturb active cutscenes!
      const rawMm = (oC.minimapDiff !== undefined && oC.minimapDiff !== null) ? Number(oC.minimapDiff) : NaN;
      if (Number.isFinite(rawMm) && rawMm >= 1.0) return false;
      const rawMotEma = (oC.motionEma !== undefined && oC.motionEma !== null) ? Number(oC.motionEma) : NaN;
      const rawMot = (oC.motion !== undefined && oC.motion !== null) ? Number(oC.motion) : NaN;
      const motC = Number.isFinite(rawMotEma)
        ? (Number.isFinite(rawMot) ? Math.max(rawMotEma, rawMot) : rawMotEma)
        : (Number.isFinite(rawMot) ? rawMot : 0.0);
      if (motC >= 2.0) return false;
      const spdPhys = (dtC && Number.isFinite(Number(dtC.physSpeedMps))) ? Number(dtC.physSpeedMps) : 0.0;
      const spdEgo = Number.isFinite(Number(oC.egoSpeed)) ? Number(oC.egoSpeed) : 0.0;
      if (Math.max(spdPhys, spdEgo) >= 0.2) return false;
      // Reject Pause / Map / Loading / Sell-Shop / Death / Busted UI & OCR tokens
      if (isPauseOrMapUiVisible(cChk)) return false;
      const C_cut = globalThis.__FSM_DRIVING_CORE__;
      if (C_cut && typeof C_cut.detectPayNSprayShopOcr === "function") {
        const sCut = C_cut.detectPayNSprayShopOcr(oC);
        if (sCut && (sCut.shopOpen || sCut.strongShopMenu || sCut.sellConfirmModal || sCut.payoutToast || sCut.pauseOrSettingsUi || sCut.rejected || sCut.policeBlocked)) {
          return false;
        }
      }
      const ocrFields = [oC.v3LiveOCRSample, oC.ocrText, oC.hudText];
      let ocrRaw = "";
      for (let i = 0; i < ocrFields.length; i++) {
        if (!ocrFields[i]) continue;
        ocrRaw += " " + (Array.isArray(ocrFields[i]) ? ocrFields[i].join(" ") : String(ocrFields[i]));
      }
      if (ocrRaw) {
        const compact = ocrRaw.replace(/\s+/g, "");
        if (/儲存遊戲|載入遊戲|繼續遊戲|地圖|設定|遊戲|移除目的地|重新置中|離開|選項|控制模式|攝影工坊|協助|商店|載入中|讀取中|正在載入|請稍候|死亡|落網|出售|賣出|免費維修|修理|重新噴漆|給點顏色|噴漆店|已支付|已交付|已轉交|已元交|登記|服務|存放的載具|無法替此載具/.test(compact)) {
          return false;
        }
        if (/\b(pause|save game|load game|settings|resume|map|loading|wasted|busted|please wait|sell vehicle|sell car|respray|repair)\b|pay\s*'?n'?\s*spray/i.test(ocrRaw)) {
          return false;
        }
      }
      return true;
    }

    function* runStaticCutsceneLeanNudge() {
      let yieldedAny = false;
      let nudgeT = 0.0;
      while (nudgeT + 1e-6 < 0.35 && isStaticCutsceneLeanIdle(ctx)) {
        const nAct = {
          lx: 0, ly: -0.60, rx: 0, ry: 0, r2: 0, l2: 0,
          buttons: [], stage: "on_foot", tag: "pos:cutscene_idle_lean_nudge",
        };
        if (globalThis.__FSM_HFSM__ && typeof globalThis.__FSM_HFSM__.stamp === "function") {
          globalThis.__FSM_HFSM__.stamp(nAct, "1b");
        }
        yieldedAny = true;
        yield nAct;
        nudgeT += stepDt(ctx.obs);
      }
      return { yielded: yieldedAny, stillStaticCutscene: isStaticCutsceneLeanIdle(ctx) };
    }

    while (true) {
      summary.cycles++;
      updatePostLoadingGrace(ctx.obs, 0);
      if (ctx.obs && ctx.obs.s1 === "in_vehicle" && !isPostLoadingRespawnInVehFlicker(ctx.obs)) {
        ocrGrappleCdSec = 0.0;
        consecutiveTriNoRingFails = 0;
      }
      let cycleYielded = false;
      let cycleMissedSteal = false;
      let shopOverlayFromDrive = false;
      let preserveDeadEngineAcrossCycle = false;

      // v107-sell-menu-calibrated (#936 Bugs #2 & #3): Top-of-loop unconditional Pay 'n' Spray Shop Menu intercept!
      // VisionV31 often classifies the dark Pay 'n' Spray UI as `s1 === "map"`. Check `detectPayNSprayShopOcr` FIRST
      // BEFORE `exit_orphaned_map` or `find_and_steal_car` so we NEVER press `options`/`circle` on top of the shop!
      const C_topShop = globalThis.__FSM_DRIVING_CORE__;
      const topShopOcr = (C_topShop && typeof C_topShop.detectPayNSprayShopOcr === "function")
        ? C_topShop.detectPayNSprayShopOcr(ctx.obs)
        : null;
      // v175-map-rail-and-tooltip-cure (#1465/#1466/#1468): NEVER enter `sell_car_menu` on `s1 === "on_foot"`
      // without `strongShopMenu || sellConfirmModal`, and require sell-corroborated prior vehicle/drive context
      // before weak `shopOpen` on `s1 === "map" | "menu"` can enter `sell_car_menu`!
      const topHasStrongShop = Boolean(topShopOcr && (topShopOcr.strongShopMenu || topShopOcr.sellConfirmModal));
      const topHasWeakMenuShop = Boolean(
        topShopOcr &&
        topShopOcr.shopOpen &&
        topShopOcr.sellVisible &&
        ctx.obs &&
        ctx.obs.s1 !== "on_foot" &&
        (ctx.obs.s1 === "map" || ctx.obs.s1 === "menu") &&
        (summary.driveSlices > 0 || causalVehicleLatched || summary.alreadyInVehicle || summary.stolen)
      );
      if (!globalShadow && (topHasStrongShop || topHasWeakMenuShop)) {
        const sellTopRes = yield* safeCall(ctx,
          "sell_car_menu",
          Object.assign({}, passToggleCfg, {
            sellMenuTimeoutSec: o.sellMenuTimeoutSec,
            sellMenuDownSteps: o.sellMenuDownSteps,
            allowShopOverlayInVehicle: true,
            confirmedStolenSedan: Boolean(summary.stolenSedanConfirmed || globalThis.__CONFIRMED_STOLEN_SEDAN_IN_SEAT__),
          })
        );
        if (_safeCallLastYielded) cycleYielded = true;
        summary.sell = sellTopRes;
        const verifiedTopSale = Boolean(
          sellTopRes &&
          sellTopRes.ok === true &&
          sellTopRes.sold === true &&
          sellTopRes.reason === "car_sold" &&
          (sellTopRes.payoutToast === true || Number(sellTopRes.confirms || 0) >= 1) &&
          !(Number(ctx.obs && ctx.obs.minimapGpsConf) >= 0.45)
        );
        summary.sold = verifiedTopSale;
        if (summary.sold) {
          causalVehicleLatched = false;
          globalThis.__PAYNSPRAY_REJECTED_BRANCHES__ = {};
          summary.payNSprayMarked = false;
          summary.payNSpraySkippedAlreadyActive = false;
          summary.alreadyInVehicle = false;
          summary.stolen = false;
          clearStolenSedanConfirmation();
          payNSprayBranchIndex = (payNSprayBranchIndex + 1) % 6;
          summary.payNSprayBranchIndex = payNSprayBranchIndex;
        }
        if (summary.sold || (sellTopRes && sellTopRes.bypassed) || !continuous) {
          const safeTopSellReason = summary.sold
            ? "car_sold"
            : ((sellTopRes && sellTopRes.reason && sellTopRes.reason !== "car_sold") ? sellTopRes.reason : "sell_menu_finished");
          return {
            ok: Boolean(summary.sold || (sellTopRes && sellTopRes.ok && sellTopRes.bypassed)),
            stage: "sell_car_menu",
            reason: safeTopSellReason,
            summary: summary,
          };
        }
        continue;
      }

      // Epoch 8 Mid-Run Hotfix #2: Orphaned Full-Screen Map Auto-Closer (0s Unintended Pause even across mid-run hot-reloads!).
      // If steal_and_sell_car enters a cycle while Full-Screen Map is open (`s1 === "map"`), close it cleanly via K6 `map_waypoint`
      // (`options` then `circle` fallback) so we NEVER stall in `mission_continuous_idle` with the map open!
      // v107-sell-menu-calibrated (#936 Bug #2): ALWAYS check `detectPayNSprayShopOcr(ctx.obs).shopOpen` first — NEVER press `options` on the shop!
      const isShopOpenTop = () => Boolean(
        C_topShop && typeof C_topShop.detectPayNSprayShopOcr === "function" && C_topShop.detectPayNSprayShopOcr(ctx.obs).shopOpen
      );
      if (!globalShadow && ctx.obs && ctx.obs.s1 === "map" && !isShopOpenTop()) {
        let mapEscTries = 0;
        while (mapEscTries < 3 && ctx.obs && (ctx.obs.s1 === "map" || ctx.obs.s1 === "menu") && !isShopOpenTop()) {
          const btn = mapEscTries === 0 ? "options" : "circle";
          let pt = 0;
          let pticks = 0;
          const minT = stepDt(ctx.obs) < 0.05 ? 5 : 1;
          while ((pt < 0.12 || pticks < minT) && pticks < 8 && !isShopOpenTop()) {
            cycleYielded = true;
            yield { buttons: [btn], stage: "map_waypoint", tag: "pos:exit_orphaned_map" };
            pt += stepDt(ctx.obs);
            pticks++;
          }
          let wt = 0;
          while (wt < 0.85 && ctx.obs && (ctx.obs.s1 === "map" || ctx.obs.s1 === "menu") && !isShopOpenTop()) {
            cycleYielded = true;
            yield { buttons: [], stage: "map_waypoint", tag: "pos:exit_orphaned_map_wait" };
            wt += stepDt(ctx.obs);
          }
          mapEscTries++;
        }
        if (isShopOpenTop()) {
          continue;
        }
      }

      // v133-pit158 (#1110 E157 c02..c07 8-min iFruit Smartphone Auto-Dismiss):
      // Top-of-loop unconditional iFruit phone dismiss across BOTH on_foot & in_vehicle & unknown states!
      if (!globalShadow && C_topShop && typeof C_topShop.detectSmartphoneOcr === "function" && C_topShop.detectSmartphoneOcr(ctx.obs)) {
        for (let ipTop = 0; ipTop < 5; ipTop++) {
          if (ipTop > 0 && (!ctx.obs || !C_topShop.detectSmartphoneOcr(ctx.obs))) break;
          let ipH = 0;
          while (ipH < 0.18 && ctx.obs && ctx.obs.s1 !== "map") {
            cycleYielded = true;
            yield { lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0, buttons: ["circle"], stage: "dismiss_phone", tag: "pos:dismiss_ifruit_phone" };
            ipH += stepDt(ctx.obs);
          }
          let ipW = 0;
          while (ipW < 0.40 && ctx.obs && ctx.obs.s1 !== "map" && C_topShop.detectSmartphoneOcr(ctx.obs)) {
            cycleYielded = true;
            yield { lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0, buttons: [], stage: "dismiss_phone", tag: "pos:dismiss_ifruit_phone_wait" };
            ipW += stepDt(ctx.obs);
          }
        }
        summary.dismissedIFruitPhones = (summary.dismissedIFruitPhones || 0) + 1;
        continue;
      }

      for (let driveCycle = 0; driveCycle <= maxDriveRetries; driveCycle++) {
        if (driveCycle > 0) {
          summary.driveRetries++;
          summary.payNSprayMarked = false;
        }

        // Epoch 39 Mid-Run Hotfix #1 (live_t2m.jpg & live_t5m.jpg): Auto-dismiss accidental on-foot `返回 ○`
        // (`望尻` collectible scanner / smartphone overlay) using K6-clean `dismiss_phone` circle tap!
        // v208 (#1950 E254) + FSM v230g.1 (#2455 E304 c05/c06): Never fire `circle` (`dismiss_onfoot_back_circle`)
        // while climbing a seawall ladder, topping out (`__SWIM_LADDER_POST_GRACE_SEC__`), under dark-pier `潛水 R1`
        // continuity (`__RECENT_SWIM_OCR_SEC__`), or facing open canal water (`waterAhead >= 0.30`)!
        if (ctx.obs && (ctx.obs.s1 === "in_vehicle" || ctx.obs.s1 === "menu" || ctx.obs.s1 === "map" || ctx.obs.s1 === "loading")) {
          globalThis.__SWIM_SEAWALL_LADDER_CLIMB_LOCK_SEC__ = 0.0;
          globalThis.__SWIM_LADDER_POST_GRACE_SEC__ = 0.0;
          if (ctx.obs.s1 === "loading" || ctx.obs.s1 === "in_vehicle") {
            globalThis.__RECENT_SWIM_OCR_SEC__ = 0.0;
          }
        } else if (Number(globalThis.__SWIM_LADDER_POST_GRACE_SEC__) > 0) {
          globalThis.__SWIM_LADDER_POST_GRACE_SEC__ = Math.max(0.0, Number(globalThis.__SWIM_LADDER_POST_GRACE_SEC__) - stepDt(ctx.obs));
        }
        const mgBackCirc = (ctx.obs && ctx.obs.minimapGeo && typeof ctx.obs.minimapGeo === "object") ? ctx.obs.minimapGeo : null;
        const facingWaterBackCirc = Boolean(
          mgBackCirc && (Number(mgBackCirc.landConf) || 0) >= 0.35 && (Number(mgBackCirc.waterAhead) || 0) >= 0.30
        );
        const postSwimOrPromActiveNow = Boolean(
          (Number(globalThis.__POST_SWIM_INLAND_SPRINT_SEC__) || 0) > 0 ||
          (Number(globalThis.__WATERFRONT_PROMENADE_ESCAPE_LEFT_SEC__) || 0) > 0 ||
          (Number(globalThis.__SWIM_SEAWALL_LADDER_CLIMB_LOCK_SEC__) || 0) > 0 ||
          (Number(globalThis.__SWIM_LADDER_POST_GRACE_SEC__) || 0) > 0 ||
          (Number(globalThis.__RECENT_SWIM_OCR_SEC__) || 0) > 0 ||
          facingWaterBackCirc
        );
        const isTopLevelPauseBarOcr = function (oChk) {
          if (!oChk || typeof oChk !== "object") return false;
          const C_tpb = globalThis.__FSM_DRIVING_CORE__;
          if (C_tpb && typeof C_tpb.detectSmartphoneOcr === "function" && C_tpb.detectSmartphoneOcr(oChk)) return false;
          const rawT = [oChk.v3LiveOCRSample, oChk.ocrText, oChk.hudText];
          const pT = [];
          for (let ti = 0; ti < rawT.length; ti++) {
            if (!rawT[ti]) continue;
            pT.push(Array.isArray(rawT[ti]) ? rawT[ti].join(" ") : String(rawT[ti]));
          }
          if (pT.length === 0) return false;
          const cmpT = pT.join(" ").replace(/\s+/g, "");
          if (cmpT.indexOf("關閉選單") >= 0) return true;
          return Boolean(
            cmpT.indexOf("地圖") >= 0 &&
            (cmpT.indexOf("遊戲") >= 0 || cmpT.indexOf("設定") >= 0 || cmpT.indexOf("攝影工坊") >= 0 || cmpT.indexOf("商店") >= 0 || cmpT.indexOf("協助") >= 0)
          );
        };

        // FSM v230s (#2693 P0 #2a — E320 c03 t=11.87..12.07s Pause-open `s1="on_foot"` `dismiss_onfoot_back_circle` cure!):
        // Never fire `circle` (`pos:dismiss_onfoot_back_circle`) when Pause/Map menu OCR (`地圖`/`遊戲`/`商店`/`設定`/`攝影工坊`)
        // is visible without smartphone OCR, OR during a brief post-steal `causalVehicleLatched` `s1="on_foot"` Pause-fade flicker!
        const C_bc = globalThis.__FSM_DRIVING_CORE__;
        const isPhoneOcrBackCirc = Boolean(C_bc && typeof C_bc.detectSmartphoneOcr === "function" && C_bc.detectSmartphoneOcr(ctx.obs));
        const isPauseOrMapMenuBackCirc = Boolean(
          !isPhoneOcrBackCirc && (
            isTopLevelPauseBarOcr(ctx.obs) ||
            (C_bc && typeof C_bc.detectPauseOrMapMenuOcr === "function" && C_bc.detectPauseOrMapMenuOcr(ctx.obs))
          )
        );
        if (!globalShadow && !postSwimOrPromActiveNow && !isPauseOrMapMenuBackCirc && ctx.obs && ctx.obs.s1 === "on_foot" && typeof globalThis.matchPhoneBackCircle === "function" && globalThis.matchPhoneBackCircle(ctx, ctx.obs)) {
          let dtP = 0;
          let pticks = 0;
          while ((dtP < 0.16 || pticks < 3) && pticks < 9 && ctx.obs && ctx.obs.s1 === "on_foot" && !isTopLevelPauseBarOcr(ctx.obs)) {
            cycleYielded = true;
            yield { lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0, buttons: ["circle"], stage: "dismiss_phone", tag: "pos:dismiss_onfoot_back_circle" };
            dtP += stepDt(ctx.obs);
            pticks++;
          }
          let wtP = 0;
          while (wtP < 0.35 && ctx.obs && ctx.obs.s1 === "on_foot" && !isTopLevelPauseBarOcr(ctx.obs)) {
            cycleYielded = true;
            yield { lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0, buttons: [], stage: "dismiss_phone", tag: "pos:dismiss_onfoot_back_wait" };
            wtP += stepDt(ctx.obs);
          }
        }

        const isUncorroboratedIndoorInVehFlicker = function (obs) {
          // v158-pit185 (#1266 E185 c04/c05) + v179 (#1506 E209 c10/c14/c15/c17 night-bridge passing-car `s1="in_vehicle"` flicker!):
          // 0) Never mask confirmed bicycles/two-wheelers/own-car/unsellable-heavy banners (`Pit Stop 160` LOMBIKE dismount!).
          // 1) If live Stage-5.3 `obs.traffic` explicitly confirms `!egoCarVisible && (cov < 0.30 || vf < 0.08)` with `gps < 0.25`
          //    (even if ambient street traffic sets `engineRunning === true`!), treat as an uncorroborated on-foot flicker!
          // 2) Reject indoor zero-road lobby/hallway `s1 === "in_vehicle"` flickers (`!engineRunning`, `maxRoad9 < 0.10`).
          if (!obs || obs.s1 !== "in_vehicle") return false;
          if (hasRealGps(obs, 0.25) || Boolean(obs.gpsDetected)) return false;
          const C_u = globalThis.__FSM_DRIVING_CORE__;
          if (C_u && typeof C_u.detectBicycleOcr === "function" && C_u.detectBicycleOcr(obs)) {
            return false;
          }
          if (C_u && typeof C_u.inspectEgoVehicleClass === "function") {
            const clsU = C_u.inspectEgoVehicleClass(obs);
            if (clsU && (clsU.isBicycle || clsU.isTwoWheeler || clsU.isOwnCar || clsU.unsellableCommercial)) {
              return false;
            }
          }
          const hasTrafficU = Boolean(obs.traffic && typeof obs.traffic === "object" && obs.traffic.egoCarVisible !== undefined);
          if (hasTrafficU && obs.traffic.egoCarVisible !== true) {
            const hasCovU = obs.traffic.egoCarCoverage !== undefined && obs.traffic.egoCarCoverage !== null && Number.isFinite(Number(obs.traffic.egoCarCoverage));
            const hasVfU0 = obs.vehFrac !== undefined && obs.vehFrac !== null && Number.isFinite(Number(obs.vehFrac));
            if ((hasCovU && Number(obs.traffic.egoCarCoverage) < 0.30) || (hasVfU0 && Number(obs.vehFrac) < 0.08)) {
              return true;
            }
          }
          if (obs.engineRunning === true) return false;
          if (!hasOnFootCorridorObs(obs)) return false;
          const hasVfU = obs.vehFrac !== undefined && obs.vehFrac !== null && Number.isFinite(Number(obs.vehFrac));
          if (!hasVfU) return false;
          const vfU = Number(obs.vehFrac);
          const rfU = (obs.roadFrac !== undefined && obs.roadFrac !== null && Number.isFinite(Number(obs.roadFrac)))
            ? Number(obs.roadFrac) : -1.0;
          const r9U = Array.isArray(obs.corridorRoad9) && obs.corridorRoad9.length >= 9 ? obs.corridorRoad9 : null;
          let maxR9U = -1.0;
          if (r9U) {
            maxR9U = 0.0;
            for (let ui = 0; ui < 9; ui++) {
              const urv = Number(r9U[ui]) || 0;
              if (urv > maxR9U) maxR9U = urv;
            }
          }
          const egoVisStrongU = Boolean(
            obs.traffic && obs.traffic.egoCarVisible === true &&
            (Number(obs.traffic.egoCarCoverage) || 0) >= 0.35
          );
          const egoVisAnyU = Boolean(obs.traffic && obs.traffic.egoCarVisible === true);
          if (maxR9U >= 0 && maxR9U < 0.10 && (rfU < 0 || rfU < 0.15) && vfU < 0.15 && !egoVisStrongU) {
            return true;
          }
          if (vfU < 0.08 && !egoVisAnyU && rfU >= 0 && rfU < 0.12 && (maxR9U < 0 || maxR9U < 0.15)) {
            return true;
          }
          return false;
        };
        const isIndoorZeroRoadNoCarLobby = function (obs) {
          // v158-pit185 (#1266 E185 c04..c06 `PEACOCK BAY` hotel lobby `[△] 現金` & checkered tile steal veto!):
          if (!obs || obs.s1 === "menu" || obs.s1 === "map" || obs.s1 === "in_vehicle") return false;
          const rawOcrL = obs.v3LiveOCRSample || obs.ocrText || obs.hudText;
          const ocrLStr = Array.isArray(rawOcrL) ? rawOcrL.join(" ")
            : (rawOcrL && typeof rawOcrL === "object" ? JSON.stringify(rawOcrL) : String(rawOcrL || ""));
          const egoVisL = Boolean(obs.traffic && obs.traffic.egoCarVisible === true);
          const egoCovL = (obs.traffic && Number.isFinite(Number(obs.traffic.egoCarCoverage)))
            ? Number(obs.traffic.egoCarCoverage) : 0.0;
          const r9L = Array.isArray(obs.corridorRoad9) && obs.corridorRoad9.length >= 9 ? obs.corridorRoad9 : null;
          let maxR9L = -1.0;
          if (r9L) {
            maxR9L = 0.0;
            for (let li = 0; li < 9; li++) {
              const lrv = Number(r9L[li]) || 0;
              if (lrv > maxR9L) maxR9L = lrv;
            }
          }
          const hasVfL = obs.vehFrac !== undefined && obs.vehFrac !== null && Number.isFinite(Number(obs.vehFrac));
          const vfL = hasVfL ? Number(obs.vehFrac) : -1.0;
          const realIndoorEgoCarL = Boolean(egoVisL && egoCovL >= 0.50 && (!hasVfL || vfL >= 0.12));
          if (ocrLStr && /現金|收銀|櫃檯|cash\s*register|\bcash\b/i.test(ocrLStr) && !realIndoorEgoCarL && (maxR9L < 0 || maxR9L < 0.15) && (vfL < 0 || vfL < 0.15)) {
            return true;
          }
          if (maxR9L < 0 || maxR9L >= 0.10 || realIndoorEgoCarL || !hasVfL) return false;
          const rfL = (obs.roadFrac !== undefined && obs.roadFrac !== null && Number.isFinite(Number(obs.roadFrac)))
            ? Number(obs.roadFrac) : 0;
          const vfIndoorCap = rfL < 0.06 ? 0.22 : 0.12;
          if (rfL >= 0.14 || vfL >= vfIndoorCap) return false;
          const pkL = obs.traffic && obs.traffic.parkedCarTarget;
          if (pkL && pkL.present === true && (Number(pkL.area) || 0) >= 0.06) return false;
          const carsL = (obs.traffic && Array.isArray(obs.traffic.cars)) ? obs.traffic.cars : [];
          for (let ci = 0; ci < carsL.length; ci++) {
            const cItem = carsL[ci];
            if (cItem && !cItem.isOversizedCommercial && (Number(cItem.area) || 0) >= 0.06) return false;
          }
          return true;
        };

        // High-priority Survival Reflex Interrupts (flooded_car_bailout_tri -> swim_to_shore_sf -> evade_police_sf) before any mission stage
        const S = globalThis.__FSM_SURVIVAL_SF__;
        if (!globalShadow && c.disableSurvivalReflex !== true && S && ctx.obs && ctx.obs.s1 !== "menu" && ctx.obs.s1 !== "map") {
          if (typeof S.detectFloodedSubmergedCarNow === "function") {
            const floodResMission = S.detectFloodedSubmergedCarNow(ctx.obs, ctx, safeDt(ctx.obs));
            if (floodResMission && floodResMission.triggered) {
              cycleYielded = true;
              summary.survivalRecoveries++;
              for (let fbM = 0; fbM < 4 && ctx.obs && ctx.obs.s1 !== "menu" && ctx.obs.s1 !== "map"; fbM++) {
                yield {
                  lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0,
                  buttons: ["triangle"],
                  stage: "door_prompt_triangle",
                  tag: "pos:flooded_car_bailout_tri",
                };
                stepDt(ctx.obs);
              }
              if (typeof S.markFloodedCarBailoutDone === "function") S.markFloodedCarBailoutDone();
              markIntentionalExitOrDragout();
              clearDistantWaypointLock();
              causalVehicleLatched = false;
              clearRecentRunningCarNoTri();
              blacklistBailedOutCarMission(20.0, 5.5);
              clearDeadEngineAndEverMovedMissionGlobals();
              if (typeof S.isInWaterNow === "function" && S.isInWaterNow(ctx.obs, ctx)) {
                const swimResFl = yield* safeCall(ctx, "swim_to_shore_sf", Object.assign({ maxDurationSec: 18.0 }, c.swim || {}));
                summary.lastSurvival = { skill: "swim_to_shore_sf", result: swimResFl };
              }
              continue;
            }
          }
          if (typeof S.isInWaterNow === "function" && S.isInWaterNow(ctx.obs, ctx)) {
            summary.survivalRecoveries++;
            const swimRes = yield* safeCall(ctx, "swim_to_shore_sf", Object.assign({ maxDurationSec: 18.0 }, c.swim || {}));
            if (_safeCallLastYielded) cycleYielded = true;
            summary.lastSurvival = { skill: "swim_to_shore_sf", result: swimRes };
            if (ctx.obs.s1 !== "in_vehicle" && ctx.obs.s1 !== "in_water") {
              markIntentionalExitOrDragout();
              clearDistantWaypointLock();
              causalVehicleLatched = false;
              clearRecentRunningCarNoTri();
              clearDeadEngineAndEverMovedMissionGlobals();
            }
            // Epoch 9 Mid-Run Hotfix #1 + FSM v232d (#2878 E333 c06 P0):
            // NEVER fall through to lock_and_approach_target while STILL swimming in water, AND NEVER
            // `continue` without yielding >= 1 frame if `swim_to_shore_sf` exited with 0 yields!
            if (S.isInWaterNow(ctx.obs, ctx)) {
              if (!_safeCallLastYielded) {
                yield { lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0, buttons: [], stage: "on_foot", tag: "pos:fsm_zero_yield_guard" };
                cycleYielded = true;
              }
              continue;
            }
          }
          if (typeof S.isWantedNow === "function" && S.isWantedNow(ctx.obs, ctx)) {
            // FSM v232i (#2951 P2 #1C — E338 c04 t=49.67..53.13s Pay 'n' Spray Menu Priority Over INT-2):
            // If genuine Pay 'n' Spray shop menu OCR is ALREADY live on screen (and NOT police-blocked or Pause Menu),
            // NEVER run `evade_police_sf` on top of the open shop menu — jump straight to Stage 4 `sell_car_menu` (`6b`)!
            const C_evTop = globalThis.__FSM_DRIVING_CORE__;
            const shopEvTopOcr = (C_evTop && typeof C_evTop.detectPayNSprayShopOcr === "function")
              ? C_evTop.detectPayNSprayShopOcr(ctx.obs)
              : null;
            const payNSprayShopOpenOverWanted = Boolean(
              shopEvTopOcr &&
              (shopEvTopOcr.shopOpen === true || shopEvTopOcr.strongShopMenu === true || shopEvTopOcr.sellConfirmModal === true) &&
              shopEvTopOcr.policeBlocked !== true &&
              shopEvTopOcr.pauseOrSettingsUi !== true &&
              !isPauseOrMapUiVisible(ctx) &&
              (shopEvTopOcr.strongShopMenu === true || shopEvTopOcr.sellConfirmModal === true || ctx.obs.s1 === "in_vehicle" || ctx.obs.s1 === "menu" || causalVehicleLatched)
            );
            if (payNSprayShopOpenOverWanted) {
              shopOverlayFromDrive = true;
              break;
            }
            // v173 (#1433/#1434 Pay 'n' Spray Stealth-First Direct Drive-Through):
            // When seated in vehicle with active Pay 'n' Spray GPS/dest (`gpsDetected`/`minimapGpsConf>=0.35`/`destInMinimap`)
            // and `wantedLevel <= 2`, do NOT divert across main avenues into `evade_police_sf` — keep driving straight
            // into `opt_a_toggle_shield` toward the hidden Pay 'n' Spray (still evades on >=3★, on foot, or no GPS yet)!
            // v173 (#1433/#1434) + v177 (#1490 E207 c09 f=3992 map-close GPS repaint & c07 1★ flash washout):
            // Honor `summary.payNSprayMarked` + 12.0s `sinceLastGpsTopSec` grace so a 1-frame GPS repaint or red
            // siren flash NEVER hijacks a marked Pay 'n' Spray drive into `evade_police_sf`!
            if (hasCredibleVehicleGps(ctx.obs) || Boolean(ctx.obs.route && ctx.obs.route.destInMinimap === true && ctx.obs.route.destOnCooldown !== true)) {
              sinceLastGpsTopSec = 0.0;
            }
            // FSM v232z (P1 #3 — E361 c02/c03): Before running on-foot `evade_police_sf`, snap top-down wall-pin
            // `s1="on_foot"` flips back into seated chase-cam driving if Jason never left the vehicle!
            if (isTopDownWallPinSeatedFlipCandidate(ctx.obs)) {
              const tdWpEvRes = yield* runTopDownWallPinOnFootProbe();
              if (tdWpEvRes && tdWpEvRes.yielded) cycleYielded = true;
              if (tdWpEvRes && tdWpEvRes.seatedNow) {
                causalVehicleLatched = true;
                lastCycleWasOnFoot = false;
              }
            }
            const wantedLvlTop = Number(ctx.obs.wantedLevel) || 0;
            const explicitOnFootNoCarTopEv = Boolean(
              ctx.obs.s1 === "on_foot" &&
              ctx.obs.traffic && typeof ctx.obs.traffic === "object" &&
              ctx.obs.traffic.egoCarVisible !== true &&
              (Number(ctx.obs.traffic.egoCarCoverage) || 0) < 0.15 &&
              !hasCredibleVehicleGps(ctx.obs)
            );
            const inVehTopStealth = Boolean(
              !explicitOnFootNoCarTopEv && (
                causalVehicleLatched ||
                (ctx.obs.s1 === "in_vehicle" && !isUncorroboratedIndoorInVehFlicker(ctx.obs))
              )
            );
            const hasPayNSprayRouteTop = Boolean(
              (Number(ctx.obs.minimapGpsConf) || 0) >= 0.35 ||
              Boolean(ctx.obs.gpsDetected) ||
              Boolean(ctx.obs.route && ctx.obs.route.destInMinimap === true && ctx.obs.route.destOnCooldown !== true) ||
              Boolean(summary.payNSprayMarked) ||
              sinceLastGpsTopSec <= 12.0
            );
            const surrenderTopEv = Boolean(
              S && typeof S.detectSurrenderGunpointOcr === "function" && S.detectSurrenderGunpointOcr(ctx.obs)
            );
            const dtTopEv = readDynTruthMission(ctx.obs);
            const uprightRunningWantedTop = Boolean(
              dtTopEv !== null &&
              dtTopEv.physSeatedInCar === true &&
              dtTopEv.physEngineActive === true &&
              dtTopEv.physFlipped !== true
            );
            const keepDirectPayNSprayTop = Boolean(!uprightRunningWantedTop && !surrenderTopEv && inVehTopStealth && hasPayNSprayRouteTop && wantedLvlTop <= 2);
            if (!keepDirectPayNSprayTop) {
              summary.survivalRecoveries++;
              const evRes = yield* safeCall(ctx, "evade_police_sf", Object.assign({
                maxDurationSec: 18.0,
                continueWhileWantedOnDynTruth: true,
                causalVehicleLatch: inVehTopStealth,
              }, c.evadePolice || {}));
              if (_safeCallLastYielded) cycleYielded = true;
              summary.lastSurvival = { skill: "evade_police_sf", result: evRes };
              if (evRes && (evRes.reason === "paynspray_shop_menu_opened" || evRes.shopOverlayDetected === true)) {
                shopOverlayFromDrive = true;
                break;
              }
              if (evRes && (evRes.reason === "anti_theft_trap_escaped" || evRes.antiTheftEscaped === true)) {
                let evWalkTop = 0;
                while (evWalkTop < 4.5 && ctx.obs && ctx.obs.s1 !== "menu" && ctx.obs.s1 !== "map" && ctx.obs.s1 !== "in_water") {
                  cycleYielded = true;
                  yield { lx: 0.40, ly: -1.0, rx: 0.22, ry: 0, r2: 0, l2: 0, buttons: ["cross"], stage: "on_foot", tag: "pos:anti_theft_ev_walkaway" };
                  evWalkTop += stepDt(ctx.obs);
                }
                summary.antiTheftEscapes = (summary.antiTheftEscapes || 0) + 1;
                markIntentionalExitOrDragout();
                clearDistantWaypointLock();
                causalVehicleLatched = false;
                summary.payNSprayMarked = false;
                summary.payNSpraySkippedAlreadyActive = false;
                summary.alreadyInVehicle = false;
                summary.stolen = false;
                clearStolenSedanConfirmation();
                continue;
              }
              if (evRes && evRes.inVehicle === true) {
                causalVehicleLatched = true;
              } else if (evRes && evRes.inVehicle === false) {
                // v187 (#1583 E217 c09/c10): Clear stale vehicle latch when evade_police_sf confirms we are on foot!
                markIntentionalExitOrDragout();
                clearDistantWaypointLock();
                causalVehicleLatched = false;
                clearDeadEngineAndEverMovedMissionGlobals();
              }
            }
          }
        }

        // Pit Stop 120 (#978 v113-pit120 E120 c04) + v186 (#1575 E216 c17 post-loading respawn blur):
        // On-foot melee/attack (`s1 === "in_combat"`) -> veto `steal_hold_tri` / `lockpick` for 8s and sprint away
        // (`pos:combat_escape_sprint`, `ly: -1.0`, `cross`), ignoring `< 1.0s` post-`loading` `in_vehicle` flickers!
        if (!globalShadow && ctx.obs && (isOnFootCombatAttack(ctx.obs) || (combatVetoLeftSec > 0 && (ctx.obs.s1 !== "in_vehicle" || isPostLoadingRespawnInVehFlicker(ctx.obs)) && ctx.obs.s1 !== "menu" && ctx.obs.s1 !== "map" && ctx.obs.s1 !== "in_water"))) {
          if (isOnFootCombatAttack(ctx.obs)) {
            combatVetoLeftSec = Math.max(combatVetoLeftSec, 8.0);
            markIntentionalExitOrDragout();
            clearDistantWaypointLock();
            causalVehicleLatched = false;
            clearRecentRunningCarNoTri();
            clearDeadEngineAndEverMovedMissionGlobals();
          }
          yield* runCombatEscapeSprint();
          if (combatVetoLeftSec > 0 || isOnFootCombatAttack(ctx.obs)) {
            continue;
          }
        }

        // Fast-forward bypass when already inside a vehicle (solving front-hood/top-down (R) hotwire first if engine is off & ring is active!)
        // OR when Causal Vehicle Latch confirms we are seated inside a vehicle (survives dark-overpass s1="on_foot" flickers!)
        let stoleThisCycle = false;
        let stoleViaAlreadySeatedReentry = false;
        let antiSelfEjectRecoveredThisCycle = false;
        seatedEngineOffIgnAttempts = 0;
        standingOnFootResetSec = 0.0;
        let stoleAfterOnFootSec = 0;
        let stoleSawTallBoxy = false;
        let stoleSawRedHue = false;
        let bailedOutOwnOrNonSedanThisDriveCycle = false;
        if (ctx.obs && ctx.obs.s1 === "in_vehicle" && onFootSettleGpsCooldownSec > 0) {
          onFootSettleGpsCooldownSec = 0.0;
        }
        // FSM v232z (P1 #3 — E361 c02/c03): Before clearing `causalVehicleLatched` and dropping into on-foot
        // `lock_and_approach` / `mouse_maze_escape`, fire max-1× K6-clean 2-phase top-down wall-pin snap probe!
        // (Yield priority to the post-map Anti-Self-Ejection Gate when active right after Map close!)
        const postMapAntiEjectPriorityTop = Boolean(
          !globalShadow &&
          Number(globalThis.__FSM_POST_MAP_NO_EJECT_GRACE_SEC__) > 0.0 &&
          !intentionalExitOrDragoutSinceSeat &&
          postMapAntiEjectProbesUsed < 1
        );
        let tdWpTopPedalSeated = tdWpCarryPedalSeated;
        tdWpCarryPedalSeated = false;
        if (!tdWpTopPedalSeated && !postMapAntiEjectPriorityTop && isTopDownWallPinSeatedFlipCandidate(ctx.obs)) {
          const tdWpTopRes = yield* runTopDownWallPinOnFootProbe();
          if (tdWpTopRes && tdWpTopRes.yielded) cycleYielded = true;
          if (tdWpTopRes && tdWpTopRes.seatedNow) {
            causalVehicleLatched = true;
            lastCycleWasOnFoot = false;
            if (tdWpTopRes.pedalMotionProof) {
              tdWpTopPedalSeated = true;
              armRecentRunningCarNoTri();
            }
          }
        }
        const dtTopLatch = readDynTruthMission(ctx.obs);
        if (!tdWpTopPedalSeated && dtTopLatch !== null && dtTopLatch.physSeatedInCar === false && ctx.obs && ctx.obs.s1 === "on_foot") {
          causalVehicleLatched = false;
        }
        if (hasCredibleVehicleGps(ctx.obs)) {
          causalVehicleLatched = true;
        }
        const postLoadingVehFlickerTop = isPostLoadingRespawnInVehFlicker(ctx.obs);
        if (!globalShadow && postLoadingVehFlickerTop) {
          cycleYielded = true;
          yield { lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0, buttons: [], stage: "on_foot", tag: "pos:post_loading_respawn_settle" };
          stepDt(ctx.obs);
          continue;
        }
        const indoorVehFlickerTop = !causalVehicleLatched && isUncorroboratedIndoorInVehFlicker(ctx.obs);
        const isDryLandFakeWaterOnFoot = (obsD) => {
          if (!obsD || obsD.s1 !== "in_water") return false;
          const wfD = (obsD.waterFrac !== undefined && obsD.waterFrac !== null && Number.isFinite(Number(obsD.waterFrac)))
            ? Number(obsD.waterFrac) : 0.0;
          if (wfD >= 0.12) return false;
          const S_dryM = globalThis.__FSM_SURVIVAL_SF__;
          if (S_dryM && typeof S_dryM.isDryLandMinimapVeto === "function" && S_dryM.isDryLandMinimapVeto(obsD)) {
            return true;
          }
          const mgD = (obsD.minimapGeo && typeof obsD.minimapGeo === "object") ? obsD.minimapGeo : null;
          return Boolean(
            mgD &&
            (Number(mgD.landConf) || 0) >= 0.35 &&
            (Number(mgD.waterAhead) || 0) < 0.08 &&
            (Number(mgD.waterLeft) || 0) < 0.08 &&
            (Number(mgD.waterRight) || 0) < 0.08
          );
        };
        const walkawayGuardTop = Boolean(postWalkawayInVehCooldownSec > 0 && !causalVehicleLatched);
        const bevTdTop = (ctx.obs && ctx.obs.bev && typeof ctx.obs.bev === "object")
          ? ctx.obs.bev
          : ((ctx.obs && ctx.obs.bev25cm && typeof ctx.obs.bev25cm === "object") ? ctx.obs.bev25cm : null);
        const pitTdTop = (bevTdTop && bevTdTop.pitchDeg !== undefined && bevTdTop.pitchDeg !== null && Number.isFinite(Number(bevTdTop.pitchDeg)))
          ? Number(bevTdTop.pitchDeg)
          : ((dtTopLatch && Number.isFinite(dtTopLatch.physPitchDeg)) ? dtTopLatch.physPitchDeg : NaN);
        const trTdTop = (ctx.obs && ctx.obs.traffic && typeof ctx.obs.traffic === "object") ? ctx.obs.traffic : null;
        const covTdTop = trTdTop && Number.isFinite(Number(trTdTop.egoCarCoverage)) ? Number(trTdTop.egoCarCoverage) : 0.0;
        const vfTdTop = ctx.obs && Number.isFinite(Number(ctx.obs.vehFrac)) ? Number(ctx.obs.vehFrac) : 0.0;
        const isTopDownSeatedSplitBrainTop = Boolean(
          !globalShadow &&
          ctx.obs &&
          ctx.obs.s1 === "in_vehicle" &&
          !isAlreadyInVehicle(ctx.obs) &&
          !walkawayGuardTop &&
          !isOnFootFalseInVehicleVetoMission(ctx.obs) &&
          !isSwimmingWithoutCar(ctx.obs, ctx) &&
          !isSunnyFalseSeatedOverrideActive(ctx.obs, 0) &&
          !isPostLoadingRespawnInVehFlicker(ctx.obs) && (
            (Number.isFinite(pitTdTop) && pitTdTop <= -20.0) ||
            (!indoorVehFlickerTop && (vfTdTop >= 0.04 || covTdTop >= 0.02 || (trTdTop && trTdTop.egoCarVisible === true)))
          )
        );
        // FSM v230p (#2648 #1): When the previous cycle was on foot (did NOT return `car_stolen` from `steal_car`),
        // require >= 0.45s consecutive un-vetoed `isAlreadyInVehicle(ctx.obs)` before jumping straight to Stage 3 driving!
        let topDebounceFailedToOnFoot = false;
        if (lastCycleWasOnFoot && !causalVehicleLatched && !globalShadow && isAlreadyInVehicle(ctx.obs) && !indoorVehFlickerTop && !walkawayGuardTop) {
          let debSec = 0.0;
          while (debSec + 1e-6 < 0.45) {
            if (!isAlreadyInVehicle(ctx.obs) || isUncorroboratedIndoorInVehFlicker(ctx.obs)) {
              topDebounceFailedToOnFoot = true;
              break;
            }
            cycleYielded = true;
            yield {
              lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0, buttons: [],
              stage: "on_foot",
              tag: "pos:onfoot_inveh_debounce",
            };
            debSec += stepDt(ctx.obs);
          }
          if (!topDebounceFailedToOnFoot && (!isAlreadyInVehicle(ctx.obs) || isUncorroboratedIndoorInVehFlicker(ctx.obs))) {
            topDebounceFailedToOnFoot = true;
          }
        }
        if ((isAlreadyInVehicle(ctx.obs) || tdWpTopPedalSeated) && !indoorVehFlickerTop && !walkawayGuardTop && !topDebounceFailedToOnFoot) {
          consecutiveTopDownInVehProbes = 0;
          splitBrainInVehEscCount = 0;
          splitBrainMapCheckTried = false;
          if (ctx.obs.engineRunning === true || (dtTopLatch !== null && (dtTopLatch.physEngineActive === true || dtTopLatch.physSpeedMps >= 1.5))) {
            armRecentRunningCarNoTri();
          }
          lastCycleWasOnFoot = false;
          summary.alreadyInVehicle = true;
          consecutiveApproachTimeouts = 0;
          consecutiveStealFails = 0;
          consecutiveKeyCloneLiveRetries = 0;
          skipApproachForKeyCloneRetry = false;
          consecutivePhantomStealAborts = 0;
          consecutiveTooFarAborts = 0;
          failedWalkawayCount = 0;
          suppressFlankingNext = false;
          relevelHorizonTotalSec = 0;
          onFootNoVehicleSec = 0;
          globalThis.__SWIM_REENTRY_STREAK__ = 0;
          globalThis.__SWIM_REENTRY_WINDOW_SEC__ = 0;
          globalThis.__SEAWALL_PARALLEL_SWEEPS__ = 0;
          if (!globalShadow && !ctx.obs.engineRunning && !isMidDriveLockpickVetoedMission(ctx.obs, summary.payNSprayMarked) && isTopdownHotwireActive(ctx)) {
            const fhRes = yield* safeCall(ctx, "qte_lockpick", Object.assign(
              { isIgnitionAttempt: true, exitOnInVehicle: false, waitRingTimeoutSec: 0.6, timeoutSec: 15.0 },
              (c.steal && c.steal.lockpick) || {}
            ));
            if (_safeCallLastYielded) cycleYielded = true;
            summary.steal = { ok: Boolean(fhRes && fhRes.ok), reason: "fronthood_hotwire_direct", lockpick: fhRes, hotwired: true };
            summary.hotwireCount++;
            if (fhRes && fhRes.ok) causalVehicleLatched = true;
          }
        } else if (!globalShadow && !isMidDriveLockpickVetoedMission(ctx.obs, summary.payNSprayMarked) && isTopdownHotwireActive(ctx)) {
          // FSM v230r (#2684 P0 #2 — E319 c04 post-Map `s1` fade cure): Always pass `exitOnInVehicle: false` on
          // in-cab `(R)` ignition so `s1: on_foot -> in_vehicle` never aborts `lockpick_hold_peak` into `circle` mash,
          // and skip redundant `k3_hotwire` whenever `qte_lockpick` already confirmed `ignition_started`/`ignition_ring_cleared`!
          const hwRingRes = yield* safeCall(ctx, "qte_lockpick", Object.assign(
            { isIgnitionAttempt: true, topdownRingConfirmed: true, exitOnInVehicle: false, waitRingTimeoutSec: 0.6, timeoutSec: 12.0 },
            (c.steal && c.steal.lockpick) || {}
          ));
          if (_safeCallLastYielded) cycleYielded = true;
          summary.steal = { ok: Boolean(hwRingRes && hwRingRes.ok), reason: "topdown_hotwire_direct", lockpick: hwRingRes, hotwired: true };
          summary.hotwireCount++;
          let swoopWait = 0;
          while (swoopWait < 2.5 && !isAlreadyInVehicle(ctx.obs) && ctx.obs.s1 !== "menu") {
            yield { buttons: [], stage: "on_foot", tag: "steal_wait_seated" };
            swoopWait += stepDt(ctx.obs);
          }
          const hwRingSolvedIgn = Boolean(
            hwRingRes &&
            hwRingRes.ok &&
            (hwRingRes.reason === "ignition_started" || hwRingRes.reason === "ignition_ring_cleared")
          );
          if (!hwRingSolvedIgn && isAlreadyInVehicle(ctx.obs) && !ctx.obs.engineRunning && getToggles(c).hotwireK3) {
            yield* safeCall(ctx, "k3_hotwire", Object.assign({}, passToggleCfg, c.hotwire || {}));
          }
          if (isAlreadyInVehicle(ctx.obs) || (hwRingRes && hwRingRes.ok)) {
            clearDeadEngineAndEverMovedMissionGlobals();
            clearDistantWaypointLock();
            summary.stolen = true;
            stoleThisCycle = true;
            causalVehicleLatched = true;
            postStealWindowLeftSec = 35.0;
          }
        } else if (causalVehicleLatched && (ctx.obs.s1 !== "menu" || isFalseMenuLiveDriveMission(ctx.obs))) {
          summary.alreadyInVehicle = true;
        } else if (
          // FSM v233a P0 #1 (#3201 E362 c07->c08 Anti-Self-Ejection Gate):
          // NEVER drop into Stage 1 `lock_and_approach` -> `steal_hold_tri` (`△`) right after closing Map on a
          // running, ignited, waypoint-locked vehicle while top-down/windshield camera hides `s1="in_vehicle"`!
          // Re-level chase cam + snap throttle (bounded max 1×, 0 livelock) & stay in Stage 3 driving (0 `△` self-ejection)!
          !globalShadow &&
          Number(globalThis.__FSM_POST_MAP_NO_EJECT_GRACE_SEC__) > 0.0 &&
          !intentionalExitOrDragoutSinceSeat &&
          postMapAntiEjectProbesUsed < 1 &&
          ctx.obs &&
          ctx.obs.s1 === "on_foot" &&
          ctx.obs.protagonistStandingVisible !== true &&
          !isOnFootCombatAttack(ctx.obs) &&
          combatVetoLeftSec <= 0 &&
          !hasDoorExteriorPromptOcrMission(ctx.obs) &&
          !isSwimmingWithoutCar(ctx.obs, ctx) &&
          !isSunnyFalseSeatedOverrideActive(ctx.obs, 0) && (
            Number(ctx.obs.minimapGpsConf || 0) >= 0.45 ||
            Boolean(ctx.obs.gpsDetected) ||
            (covTdTop >= 0.35 && ((bevTdTop && bevTdTop.topDownActive === true) || (Number.isFinite(pitTdTop) && pitTdTop <= -18.0)))
          )
        ) {
          postMapAntiEjectProbesUsed++;
          const antiEjSnap = yield* runPostMapCamSnapProbe(true);
          if (antiEjSnap && antiEjSnap.yielded) cycleYielded = true;
          const gpsStillActiveAntiEj = Boolean(
            Number(ctx.obs && ctx.obs.minimapGpsConf || 0) >= 0.45 ||
            Boolean(ctx.obs && ctx.obs.gpsDetected)
          );
          if ((antiEjSnap && antiEjSnap.seatedNow) || gpsStillActiveAntiEj) {
            antiSelfEjectRecoveredThisCycle = true;
            causalVehicleLatched = true;
            lastCycleWasOnFoot = false;
            summary.alreadyInVehicle = true;
            if (gpsStillActiveAntiEj) {
              summary.payNSprayMarked = true;
              summary.stolenSedanConfirmed = true;
              globalThis.__CONFIRMED_STOLEN_SEDAN_IN_SEAT__ = true;
              globalThis.__FSM_VERIFIED_CAR_MAP_OK__ = true;
            }
          } else {
            globalThis.__FSM_POST_MAP_NO_EJECT_GRACE_SEC__ = 0.0;
          }
        } else if (isTopDownSeatedSplitBrainTop && !topDebounceFailedToOnFoot) {
          // FSM v232x (#3171/#3172 E359 c02/c03) + FSM v233h P0 #3 (#3277 E372 c01->c02 72s Semi-Truck Cap):
          // Cap `topdown_seat_cam_relevel <-> idle_camera_probe_recover` strictly at `<= 2×` (`<= 4s`)!
          // Valid sedans (Gate #95 E359 c02) recover on Probe #1 (`seatedNow=true`); unseated tall semi-truck cabs
          // (`卡特萊特搬運者`) escalate immediately after 2 failed probes to Map sell-check (Iron Law #1 reject!) or `△` bailout!
          if (splitBrainInVehEscCount >= 2) {
            const escResTop = yield* runSplitBrainInVehEscalation();
            if (escResTop && escResTop.yielded) cycleYielded = true;
            if (!continuous) {
              return {
                ok: Boolean(escResTop && escResTop.seatedNow),
                stage: escResTop && escResTop.bailed ? "splitbrain_unseated_cab_bailout" : "topdown_seat_cam_relevel",
                reason: escResTop && escResTop.bailed ? "splitbrain_unseated_cab_bailed" : "topdown_in_vehicle_unseated_probe",
                splitBrainBailed: Boolean(escResTop && escResTop.bailed),
                mapRejected: Boolean(escResTop && escResTop.mapRejected),
                summary: summary,
              };
            }
            continue;
          }
          const tdTopRes = yield* runTopDownSeatCamRelevelProbe();
          if (tdTopRes && tdTopRes.yielded) cycleYielded = true;
          if (tdTopRes && tdTopRes.seatedNow) {
            consecutiveTopDownInVehProbes = 0;
            splitBrainInVehEscCount = 0;
            splitBrainMapCheckTried = false;
            consecutiveMissionIdleTicks = 0;
            lastCycleWasOnFoot = false;
            causalVehicleLatched = true;
            summary.alreadyInVehicle = true;
          } else {
            consecutiveTopDownInVehProbes++;
            splitBrainInVehEscCount++;
            if (consecutiveTopDownInVehProbes >= 2) {
              consecutiveTopDownInVehProbes = 0;
              const recTd = yield* runIdleCameraProbeRecover();
              if (recTd && recTd.yielded) cycleYielded = true;
            }
            if (!continuous) {
              return { ok: false, stage: "topdown_seat_cam_relevel", reason: "topdown_in_vehicle_unseated_probe", summary: summary };
            }
            continue;
          }
        } else if (
          ctx.obs.s1 === "on_foot" ||
          ctx.obs.s1 === "unknown" ||
          ctx.obs.s1 === "in_combat" ||
          ctx.obs.s1 === "indoors" ||
          indoorVehFlickerTop ||
          walkawayGuardTop ||
          topDebounceFailedToOnFoot ||
          isOnFootFalseInVehicleVetoMission(ctx.obs) ||
          isDryLandFakeWaterOnFoot(ctx.obs) ||
          (ctx.obs.s1 === "in_vehicle" && !isAlreadyInVehicle(ctx.obs))
        ) {
          if (ctx.obs && ctx.obs.s1 === "on_foot" && !isTopDownSeatedSplitBrainTop) {
            splitBrainInVehEscCount = 0;
            splitBrainMapCheckTried = false;
            consecutiveTopDownInVehProbes = 0;
          }
          lastCycleWasOnFoot = true;
          const useAssumeAtDoor = o.assumeAtDoor && driveCycle === 0 && summary.cycles === 1;
          let sawOnFootThisSearch =
            ctx.obs.s1 === "on_foot" ||
            ctx.obs.s1 === "in_combat" ||
            ctx.obs.s1 === "indoors" ||
            walkawayGuardTop ||
            isDryLandFakeWaterOnFoot(ctx.obs);
          let onFootInVehStreakSec = 0;
          const initialScanSign = computePreferredScanSign(ctx.obs);
          let indoorCircleCooldownSec = 0;
          let indoorExitSweeps = 0;
          let indoorNonIndoorsSweeps = 0;
          let indoorCanopyCooldownSec = 0;
          let indoorCanopyPitchSign = -1.0;
          let indoorZeroMmSec = 0;
          let indoorFoliageRevTried = false;

          function isIndoorZeroCarContext(obs) {
            if (!obs || obs.s1 === "menu" || obs.s1 === "map" || obs.s1 === "in_vehicle") return false;
            if (obs.s1 === "indoors") return true;
            const hasRfVf = obs.roadFrac !== undefined && obs.roadFrac !== null && Number.isFinite(Number(obs.roadFrac)) &&
              obs.vehFrac !== undefined && obs.vehFrac !== null && Number.isFinite(Number(obs.vehFrac));
            return Boolean((obs.s1 === "on_foot" || isDryLandFakeWaterOnFoot(obs)) && hasRfVf && Number(obs.roadFrac) < 0.02 && Number(obs.vehFrac) < 0.02);
          }

          // v212 Fix 2A (#2033/#2034 E268 EV1): Shared sheer concrete abutment / overhead viaduct seawall detector!
          function inspectSeawallWaterBlock(obsW) {
            const mgW = (obsW && obsW.minimapGeo && typeof obsW.minimapGeo === "object") ? obsW.minimapGeo : null;
            const bevW = (obsW && obsW.bev && typeof obsW.bev === "object")
              ? obsW.bev
              : ((obsW && obsW.bev25cm && typeof obsW.bev25cm === "object") ? obsW.bev25cm : null);
            const fsW = (bevW && bevW.frontStaticMax !== undefined && bevW.frontStaticMax !== null && Number.isFinite(Number(bevW.frontStaticMax)))
              ? Number(bevW.frontStaticMax) : 0.0;
            const hasBfcW = Boolean(bevW && bevW.bestFwdClearM !== undefined && bevW.bestFwdClearM !== null && Number.isFinite(Number(bevW.bestFwdClearM)));
            const bfcW = hasBfcW ? Number(bevW.bestFwdClearM) : 99.0;
            const r9W = Array.isArray(obsW && obsW.corridorRoad9) && obsW.corridorRoad9.length >= 9 ? obsW.corridorRoad9 : null;
            let maxR9W = 0.0;
            if (r9W) {
              for (let ri = 0; ri < 9; ri++) {
                const rv = Number(r9W[ri]) || 0;
                if (rv > maxR9W) maxR9W = rv;
              }
            }
            const centerR4W = r9W ? (Number(r9W[4]) || 0) : 0.0;
            const centerAvgW = r9W ? (((Number(r9W[3]) || 0) + (Number(r9W[4]) || 0) + (Number(r9W[5]) || 0)) / 3.0) : 0.0;
            const bevWallW = Boolean(
              (fsW >= 0.65 || (hasBfcW && bfcW <= 1.0 && fsW >= 0.45)) &&
              (!r9W || (centerR4W < 0.15 && centerAvgW < 0.15))
            );
            const lConfW = mgW ? (Number(mgW.landConf) || 0) : 0;
            const lRoadW = mgW ? (Number(mgW.roadAhead) || 0) : 0;
            const lWAW = mgW ? (Number(mgW.waterAhead) || 0) : 0;
            const lWLW = mgW ? (Number(mgW.waterLeft) || 0) : 0;
            const lWRW = mgW ? (Number(mgW.waterRight) || 0) : 0;
            const stillWaterW = Boolean(
              mgW && lConfW >= 0.50 && (
                (lWLW >= 0.40 && lWRW >= 0.40 && (lRoadW < 0.70 || bevWallW)) ||
                ((lRoadW < 0.25 || bevWallW) && (lWAW + lWLW + lWRW) >= 0.65)
              )
            );
            const genuineRoadClearW = Boolean(
              !stillWaterW && !bevWallW && (
                maxR9W >= 0.12 ||
                ((Number(obsW && obsW.roadFrac) || 0) >= 0.08 && (!r9W || maxR9W >= 0.08)) ||
                (mgW && lConfW >= 0.50 && lRoadW >= 0.25)
              )
            );
            return { stillWaterW: stillWaterW, bevWallW: bevWallW, genuineRoadClearW: genuineRoadClearW, maxR9W: maxR9W };
          }

          function isInVehicleOrGpsActive(obs) {
            if (!obs) return false;
            if (obs.s1 === "in_vehicle") return true;
            // GTA VI renders the minimap GPS route line (gpsDetected===true) ONLY when seated inside a vehicle!
            if (obs.s1 === "on_foot" && Boolean(obs.gpsDetected)) return true;
            return false;
          }

          function confirmedInVehicleDuringSearch(obs, dtStep) {
            if (!obs) return false;
            const dStepC = dtStep > 0 ? dtStep : safeDt(obs);
            if (dtStep > 0) {
              isSunnyFalseSeatedOverrideActive(obs, dStepC, ctx && ctx.stepCount);
            }
            if (postWalkawayInVehCooldownSec > 0 && dtStep > 0) {
              postWalkawayInVehCooldownSec = Math.max(0, postWalkawayInVehCooldownSec - dStepC);
            }
            if (onFootSettleGpsCooldownSec > 0 && dtStep > 0) {
              if (obs.s1 === "in_vehicle") onFootSettleGpsCooldownSec = 0.0;
              else onFootSettleGpsCooldownSec = Math.max(0, onFootSettleGpsCooldownSec - dStepC);
            }
            const evSearch = (obs.traffic && obs.traffic.egoVehicle && typeof obs.traffic.egoVehicle === "object")
              ? obs.traffic.egoVehicle
              : null;
            const redSuvFlickerSearch = Boolean(
              evSearch && (evSearch.egoOwnRedSuvRisk === true || (Number(evSearch.egoRedFrac) || 0) >= 0.12)
            );
            // Cyan minimap pool / shop icon / standing-outside-door guard (v177/v179 + v225h post-walkaway guard):
            if (postWalkawayInVehCooldownSec <= 0 && obs.s1 !== "menu" && hasCredibleVehicleGps(obs)) {
              causalVehicleLatched = true;
              return true;
            }
            if (obs.s1 === "on_foot") {
              sawOnFootThisSearch = true;
              onFootInVehStreakSec = 0;
              return false;
            }
            if (obs.s1 !== "in_vehicle") {
              onFootInVehStreakSec = 0;
              return false;
            }
            if (isUncorroboratedIndoorInVehFlicker(obs)) {
              onFootInVehStreakSec = 0;
              return false;
            }
            const hasLiveTrS = Boolean(obs.traffic && typeof obs.traffic === "object" && obs.traffic.egoCarVisible !== undefined);
            if (postWalkawayInVehCooldownSec > 0) {
              if (redSuvFlickerSearch) {
                onFootInVehStreakSec = 0;
                return false;
              }
              if (hasLiveTrS && !(obs.traffic.egoCarVisible === true && (Number(obs.traffic.egoCarCoverage) || 0) >= 0.45)) {
                onFootInVehStreakSec = 0;
                return false;
              }
              if (dtStep > 0) onFootInVehStreakSec += dStepC;
              return (onFootInVehStreakSec + 1e-6) >= 1.60;
            }
            // v179 (#1506) + v225h (#2325) + FSM v230g (#2449 — E303 c03/c05 0.3..1.5s walk-past-car flicker cure!):
            // When live Stage-5.3 `obs.traffic` is present and we already saw `on_foot` in this search, require
            // sustained `>= 1.60s` continuous `s1="in_vehicle"` corroborated by `egoCarVisible && cov >= 0.45`!
            if (hasLiveTrS && sawOnFootThisSearch && (Number(obs.minimapGpsConf) || 0) < 0.35) {
              const seatedCorroboratedS = Boolean(
                obs.traffic.egoCarVisible === true &&
                (Number(obs.traffic.egoCarCoverage) || 0) >= 0.45
              );
              if (!seatedCorroboratedS || redSuvFlickerSearch) {
                onFootInVehStreakSec = 0;
                return false;
              }
              if (Boolean(obs.engineRunning) && isTopLevelPauseBarOcr(obs)) {
                return true;
              }
              if (dtStep > 0) onFootInVehStreakSec += dStepC;
              return (onFootInVehStreakSec + 1e-6) >= 1.60;
            }
            // Immediate fast-forward for cold-boot unknown -> in_vehicle OR when engine is confirmed running (synthetic/non-traffic)
            if (!sawOnFootThisSearch || (Boolean(obs.engineRunning) && !redSuvFlickerSearch)) {
              return true;
            }
            if (dtStep > 0) onFootInVehStreakSec += dStepC;
            return (onFootInVehStreakSec + 1e-6) >= 0.65;
          }

          for (let attempt = 1; attempt <= maxAttempts; attempt++) {
            updatePostSwitchSeatAndHighEgoLatchMission(ctx.obs, 0);
            if (confirmedInVehicleDuringSearch(ctx.obs, 0)) {
              summary.alreadyInVehicle = true;
              break;
            }
            if (ctx.obs.s1 === "menu" && !isFalseMenuLiveDriveMission(ctx.obs)) break;
            if (
              !globalShadow &&
              seatedEngineOffIgnAttempts < 2 &&
              ctx.obs &&
              ctx.obs.s1 === "on_foot" &&
              ctx.obs.protagonistStandingVisible !== true &&
              !hasDoorExteriorPromptOcrMission(ctx.obs) && (
                Number(globalThis.__FSM_POST_SWITCH_SEAT_IGNITION_SEC__) > 0.0 ||
                Number(globalThis.__FSM_SEATED_HIGH_EGOCOV_SEC__) >= 1.5
              )
            ) {
              const preRescued = yield* runSeatedEngineOffIgnitionAndCrankMission();
              if (preRescued) break;
              continue;
            }

            // Live passenger-seat side-camera rescue (`換座位 ◀`) + Pit Stop 78 (#818 `重設 [TOUCHPAD]` wrecked-car escape):
            if (switchSeatFailCooldownSec > 0) {
              switchSeatFailCooldownSec = Math.max(0, switchSeatFailCooldownSec - 2.0);
            }
            const hasMmMisW = ctx.obs && ctx.obs.minimapDiff !== undefined && ctx.obs.minimapDiff !== null && Number.isFinite(Number(ctx.obs.minimapDiff));
            const mmMisW = hasMmMisW ? Number(ctx.obs.minimapDiff) : 99.0;
            const motMisW = Number((ctx.obs && ctx.obs.motion) || 0);
            if (hasMmMisW && mmMisW < 0.35 && motMisW < 0.50 && ctx.obs.s1 !== "menu" && ctx.obs.s1 !== "map") {
              if (missionWreckedFrozenSec >= 8.0 && !missionWreckedTriTried) {
                missionWreckedTriTried = true;
                let mt = 0;
                while (mt < 0.35 && ctx.obs && ctx.obs.s1 !== "menu" && ctx.obs.s1 !== "map") {
                  cycleYielded = true;
                  yield { lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0, buttons: ["triangle"], stage: "door_prompt_triangle", tag: "pos:wrecked_car_tri_exit" };
                  mt += stepDt(ctx.obs);
                }
                causalVehicleLatched = false;
                clearDeadEngineAndEverMovedMissionGlobals();
              } else if (missionWreckedFrozenSec >= 14.0) {
                missionWreckedFrozenSec = 0;
                missionWreckedTriTried = false;
                let mtp = 0;
                while (mtp < 0.35 && ctx.obs && ctx.obs.s1 !== "menu" && ctx.obs.s1 !== "map") {
                  cycleYielded = true;
                  yield { lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0, buttons: ["touchpad"], stage: "map_waypoint", tag: "pos:wrecked_car_touchpad_reset" };
                  mtp += stepDt(ctx.obs);
                }
                causalVehicleLatched = false;
                clearDeadEngineAndEverMovedMissionGlobals();
              }
            } else if ((hasMmMisW && mmMisW >= 1.2) || motMisW >= 1.0) {
              missionWreckedFrozenSec = 0;
              missionWreckedTriTried = false;
            }
            if (
              !globalShadow &&
              switchSeatFailCooldownSec <= 0 &&
              hasOnFootCorridorObs(ctx.obs) &&
              globalThis.SWITCH_SEAT_ROI &&
              globalThis.SWITCH_SEAT_SIG &&
              (Number(ctx.obs && ctx.obs.motion) || 0) < 1.8
            ) {
              const pbSw = matchCvSig(ctx, BLIND_MATCHER_PROBE_MISSION_SIG);
              let swSc = 0;
              try {
                swSc = Number(ctx.cv.match(globalThis.SWITCH_SEAT_ROI, globalThis.SWITCH_SEAT_SIG)) || 0;
              } catch (errSw) {
                rethrowIfFatalWatchdog(errSw);
                swSc = 0;
              }
              if (swSc >= 0.62 && Math.abs(swSc - pbSw) > 0.20) {
                const swRes = yield* safeCall(ctx, "switch_seat", { allowStaleOnFoot: true });
                if (_safeCallLastYielded) cycleYielded = true;
                summary.switchSeat = swRes;
                const swEl = (swRes && Number(swRes.elapsed) > 0) ? Number(swRes.elapsed) : 2.5;
                if (hasMmMisW && Number(ctx.obs && ctx.obs.minimapDiff) < 0.35 && Number((ctx.obs && ctx.obs.motion) || 0) < 0.50) {
                  missionWreckedFrozenSec += swEl;
                }
                if (swRes && swRes.ok === false) {
                  switchSeatFailCooldownSec = 20.0;
                  globalThis.__FSM_POST_SWITCH_SEAT_IGNITION_SEC__ = 0.0;
                  globalThis.__FSM_POST_SWITCH_SEAT_STAND_SEC__ = 0.0;
                } else {
                  clearDeadEngineAndEverMovedMissionGlobals();
                  // FSM v232h R2 (#2933/#2938): Reset ignition attempt cap on fresh Car #2 `3b` switch_seat!
                  seatedEngineOffIgnAttempts = 0;
                  globalThis.__FSM_SEATED_HIGH_EGOCOV_COOLDOWN_SEC__ = 0.0;
                  globalThis.__FSM_POST_SWITCH_SEAT_IGNITION_SEC__ = 12.0;
                  globalThis.__FSM_POST_SWITCH_SEAT_STAND_SEC__ = 0.0;
                  const dtAfterSw = readDynTruthMission(ctx.obs);
                  const engOnAfterSw = Boolean((ctx.obs && ctx.obs.engineRunning === true) || (dtAfterSw && dtAfterSw.physEngineActive === true));
                  if (!engOnAfterSw && ctx.obs && ctx.obs.s1 !== "menu" && ctx.obs.s1 !== "map") {
                    yield* runSeatedEngineOffIgnitionAndCrankMission();
                  }
                  summary.stolen = true;
                  stoleThisCycle = true;
                  causalVehicleLatched = true;
                  break;
                }
              }
            }

            summary.searchAttempts++;
            // Epoch 11 Mid-Run Hotfix #1: ALWAYS clear stale spot/dock state at start of every attempt
            // so a failed lock_and_approach_target on attempt >= 2 NEVER inherits a previous attempt's target_docked!
            summary.lastCarSpotReason = null;
            summary.lastNearDoorReason = null;

            // Pit Stop 58 (#721 Epoch 58 c04/c06/c07 24/7 convenience store candy-rack & indoor back-room escape):
            // When `s1 === "indoors"` OR (`roadFrac < 0.02 && vehFrac < 0.02` with store `返回 ◯` prompt OR enclosed
            // walls `min(uL,uC,uR) < 0.60` — preserving open-horizon outdoor brick plazas for `pos:phantom_steal_road_escape`):
            //   1) If store browsing overlay (`返回 ◯` via `bottomRightPromptBrightFrac >= 0.03` or `matchPhoneBackCircle` or `s1 === "indoors"`)
            //      is active and cooldown expired (3.0s), tap K6-clean `circle` (`stage: "dismiss_phone"`) once to close shelf UI.
            //   2) Navigate along deepest open `corridorDepth9` bin + doorway wall-turn sweep until outdoors (`roadFrac >= 0.05`)!
            const obsInPre = ctx.obs || {};
            const mgInPre = (obsInPre.minimapGeo && typeof obsInPre.minimapGeo === "object") ? obsInPre.minimapGeo : null;
            const hoodInPre = Array.isArray(obsInPre.upperHoodLCR) && obsInPre.upperHoodLCR.length >= 3
              ? obsInPre.upperHoodLCR : [0.85, 0.85, 0.85];
            const hasStoreBackPromptPre = Boolean(
              obsInPre.s1 === "indoors" ||
              (Number(obsInPre.bottomRightPromptBrightFrac) || 0) >= 0.03 ||
              (typeof globalThis.matchPhoneBackCircle === "function" && globalThis.matchPhoneBackCircle(ctx, obsInPre))
            );
            // v212 Fix 3A (#2036 E269 c08 西溪道 boatyard wharf-edge walk-off):
            // NEVER enter `indoor_exit_corridor_walk` on an outdoor waterfront/wharf (`wA>=0.25 || wSum>=0.55`) or
            // while waterfront/post-swim retreat is active (excluding 1★ blue all-3 police siren flash)!
            const wAPreIn = mgInPre ? (Number(mgInPre.waterAhead) || 0) : 0;
            const wLPreIn = mgInPre ? (Number(mgInPre.waterLeft) || 0) : 0;
            const wRPreIn = mgInPre ? (Number(mgInPre.waterRight) || 0) : 0;
            const lcPreIn = mgInPre ? (Number(mgInPre.landConf) || 0) : 0;
            const sirenAll3PreIn = Boolean(wAPreIn >= 0.85 && wLPreIn >= 0.85 && wRPreIn >= 0.85 && (Number(obsInPre.waterFrac) || 0) < 0.08);
            const onWaterfrontSeawallPre = Boolean(
              obsInPre.s1 === "on_foot" && !hasStoreBackPromptPre && (
                (Number(globalThis.__WATERFRONT_PROMENADE_ESCAPE_LEFT_SEC__) || 0) > 0 ||
                (Number(globalThis.__POST_SWIM_INLAND_SPRINT_SEC__) || 0) > 0 ||
                (mgInPre && !sirenAll3PreIn && (
                  (wLPreIn >= 0.40 && wRPreIn >= 0.40) ||
                  (lcPreIn >= 0.30 && (wAPreIn >= 0.25 || (wAPreIn + wLPreIn + wRPreIn) >= 0.55))
                ))
              )
            );
            if (obsInPre.s1 === "indoors" || !isIndoorZeroCarContext(obsInPre)) {
              indoorNonIndoorsSweeps = 0;
            }
            const enclosedOrStoreUi = Boolean(
              obsInPre.s1 === "indoors" ||
              (!onWaterfrontSeawallPre && (
                (Number(obsInPre.bottomRightPromptBrightFrac) || 0) >= 0.03 ||
                (typeof globalThis.matchPhoneBackCircle === "function" && globalThis.matchPhoneBackCircle(ctx, obsInPre)) ||
                Math.min(Number(hoodInPre[0]) || 0.85, Number(hoodInPre[1]) || 0.85, Number(hoodInPre[2]) || 0.85) < 0.60
              ))
            );
            if (!globalShadow && !useAssumeAtDoor && hasOnFootCorridorObs(ctx.obs) && isIndoorZeroCarContext(ctx.obs) && enclosedOrStoreUi && (hasStoreBackPromptPre || indoorCanopyCooldownSec <= 0)) {
              const obsIn0 = ctx.obs || {};
              const hasStoreBackPrompt = Boolean(
                obsIn0.s1 === "indoors" ||
                (Number(obsIn0.bottomRightPromptBrightFrac) || 0) >= 0.03 ||
                (typeof globalThis.matchPhoneBackCircle === "function" && globalThis.matchPhoneBackCircle(ctx, obsIn0))
              );
              if (indoorCircleCooldownSec <= 0 && hasStoreBackPrompt) {
                indoorCircleCooldownSec = 3.0;
                let ct = 0;
                while (ct < 0.18 && ctx.obs && ctx.obs.s1 !== "menu" && ctx.obs.s1 !== "map") {
                  cycleYielded = true;
                  yield { lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0, buttons: ["circle"], stage: "dismiss_phone", tag: "pos:indoor_store_back_circle" };
                  const cdt = stepDt(ctx.obs);
                  ct += cdt;
                  onFootNoVehicleSec += cdt;
                }
                let cw = 0;
                while (cw < 0.25 && ctx.obs && ctx.obs.s1 !== "menu" && ctx.obs.s1 !== "map") {
                  cycleYielded = true;
                  yield { lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0, buttons: [], stage: "on_foot", tag: "pos:indoor_store_back_wait" };
                  const wdt = stepDt(ctx.obs);
                  cw += wdt;
                  onFootNoVehicleSec += wdt;
                }
              }
              indoorExitSweeps++;
              let doorSweepSign = (indoorExitSweeps % 2 === 1) ? 1.0 : -1.0;
              let inNav = 0;
              let inStallSec = 0;
              let inStallCount = 0;
              let inTurnLeftSec = 0;
              while (inNav < 5.5 && ctx.obs && ctx.obs.s1 !== "menu" && ctx.obs.s1 !== "map" && (ctx.obs.s1 !== "in_vehicle" || isUncorroboratedIndoorInVehFlicker(ctx.obs))) {
                const curIn = ctx.obs || {};
                const d9In = Array.isArray(curIn.corridorDepth9) && curIn.corridorDepth9.length >= 9 ? curIn.corridorDepth9 : null;
                const r9In = Array.isArray(curIn.corridorRoad9) && curIn.corridorRoad9.length >= 9 ? curIn.corridorRoad9 : null;
                let maxR9In = -1.0;
                if (r9In) {
                  maxR9In = 0.0;
                  for (let ri = 0; ri < 9; ri++) {
                    const rrv = Number(r9In[ri]) || 0;
                    if (rrv > maxR9In) maxR9In = rrv;
                  }
                }
                const rfInNow = Number(curIn.roadFrac) || 0;
                const vfInNow = Number(curIn.vehFrac) || 0;
                if (vfInNow >= 0.08 || (rfInNow >= 0.05 && (maxR9In < 0 || maxR9In >= 0.10)) || rfInNow >= 0.14) break;
                if (!isIndoorZeroCarContext(curIn) && curIn.s1 === "on_foot" && rfInNow >= 0.05 && (maxR9In < 0 || maxR9In >= 0.10)) break;
                const hoodIn = Array.isArray(curIn.upperHoodLCR) && curIn.upperHoodLCR.length >= 3 ? curIn.upperHoodLCR : [0.7, 0.7, 0.7];
                // v158-pit185 (#1266 E185 c04/c05 glass-wall stall cure in indoor_exit_corridor_walk):
                // Read live `motionEma` + `flowMagMean`; glass-wall sliding yields `mot=0.5..1.1, flw=0.008..0.012`
                // without hitting `mot < 0.45`. Trigger 1.45s alternating 90°-135° sweep after >= 1.15s low-flow stall!
                const motIn = Number(curIn.motionEma !== undefined && curIn.motionEma !== null ? curIn.motionEma : curIn.motion) || 0;
                const hasFlowIn = curIn.flowMagMean !== undefined && curIn.flowMagMean !== null && Number.isFinite(Number(curIn.flowMagMean));
                const flowIn = hasFlowIn ? Number(curIn.flowMagMean) : 99.0;
                const glassWallStallNow = Boolean(
                  motIn < 0.45 ||
                  (hasFlowIn && flowIn < 0.012) ||
                  (hasFlowIn && motIn < 0.95 && flowIn < 0.015)
                );
                const stepInEst = safeDt(curIn);
                if (glassWallStallNow && inTurnLeftSec <= 0) {
                  inStallSec += stepInEst;
                  if ((inStallSec + 1e-6) >= 1.15) {
                    inStallSec = 0;
                    inStallCount++;
                    if (inStallCount >= 2) {
                      doorSweepSign = -doorSweepSign;
                    }
                    inTurnLeftSec = 1.45;
                  }
                } else if ((!hasFlowIn && motIn >= 0.90) || (hasFlowIn && flowIn >= 0.020 && motIn >= 0.90)) {
                  inStallSec = 0;
                }
                let ix = 0.0;
                let iy = -0.95;
                let irx = 0.0;
                let itag = "pos:indoor_exit_corridor_walk";
                // v212 Fix 3A (#2036 E269 c08): Per-tick wharf/water-cliff shield inside `indoor_exit_corridor_walk`!
                const C_inGeo = globalThis.__FSM_DRIVING_CORE__;
                const geoInRaw = (C_inGeo && typeof C_inGeo.readMinimapGeoShield === "function") ? C_inGeo.readMinimapGeoShield(curIn) : null;
                const sirenAll3InNow = Boolean(
                  geoInRaw && geoInRaw.waterAhead >= 0.80 && geoInRaw.waterLeft >= 0.80 && geoInRaw.waterRight >= 0.80 &&
                  (Number(curIn.waterFrac) || 0) < 0.08
                );
                const effGeoIn = sirenAll3InNow ? null : geoInRaw;
                const waterCliffInNow = Boolean(effGeoIn && (effGeoIn.cliffActive || effGeoIn.waterAhead >= 0.25));
                const nearWaterEdgeInNow = Boolean(effGeoIn && (effGeoIn.waterAhead >= 0.15 || effGeoIn.waterLeft >= 0.35 || effGeoIn.waterRight >= 0.35));
                if (waterCliffInNow) {
                  ix = effGeoIn.cliffLx;
                  iy = Math.max(0.0, effGeoIn.cliffLy);
                  irx = effGeoIn.cliffRx;
                  itag = "pos:indoor_exit_door_sweep";
                } else if (inTurnLeftSec > 0 || Number(hoodIn[1]) < 0.34) {
                  const openInDir = nearWaterEdgeInNow
                    ? effGeoIn.safeSign
                    : ((inStallCount >= 1)
                      ? doorSweepSign
                      : (Math.abs(Number(hoodIn[2]) - Number(hoodIn[0])) >= 0.06
                        ? (Number(hoodIn[2]) >= Number(hoodIn[0]) ? 1.0 : -1.0)
                        : doorSweepSign));
                  ix = 0.80 * openInDir;
                  iy = nearWaterEdgeInNow ? 0.0 : ((Number(hoodIn[1]) < 0.28 || inStallCount >= 1) ? 0.35 : -0.35);
                  irx = 0.42 * openInDir;
                  itag = "pos:indoor_exit_door_sweep";
                } else if (d9In) {
                  let bestInIdx = 4;
                  let bestInSc = -1;
                  for (let bi = 0; bi < 9; bi++) {
                    const dv = Number(d9In[bi]) || 0;
                    const rv = r9In ? (Number(r9In[bi]) || 0) : 0;
                    const sc = dv >= 0.30 ? (3.0 * rv + 1.0 * dv) : (dv * 0.25);
                    if (sc > bestInSc) { bestInSc = sc; bestInIdx = bi; }
                  }
                  const CORR_IN = [-0.88, -0.66, -0.44, -0.22, 0.0, 0.22, 0.44, 0.66, 0.88];
                  ix = Math.max(-0.85, Math.min(0.85, CORR_IN[bestInIdx] * 0.88));
                  if (nearWaterEdgeInNow) {
                    ix = Math.max(-0.85, Math.min(0.85, 0.45 * ix + 0.55 * effGeoIn.safeSign));
                  }
                  irx = Math.max(-0.42, Math.min(0.42, ix * 0.48));
                }
                cycleYielded = true;
                yield {
                  lx: Number(ix.toFixed(3)),
                  ly: iy,
                  rx: Number(irx.toFixed(3)),
                  ry: 0,
                  r2: 0,
                  l2: 0,
                  buttons: (itag === "pos:indoor_exit_corridor_walk" && !nearWaterEdgeInNow && Number(hoodIn[1]) >= 0.48) ? ["cross"] : [],
                  stage: "on_foot",
                  tag: itag,
                };
                const idt = stepDt(ctx.obs);
                inNav += idt;
                onFootNoVehicleSec += idt;
                if (indoorCircleCooldownSec > 0) indoorCircleCooldownSec = Math.max(0, indoorCircleCooldownSec - idt);
                if (inTurnLeftSec > 0) inTurnLeftSec = Math.max(0, inTurnLeftSec - idt);
                // Pit Stop 84 (#837 E84 c07 `63s` palm-frond-buried box truck stall in indoor_exit_corridor_walk):
                // When `minimapDiff < 0.5` persists >= 6.0s (especially while `minimapGpsConf >= 0.15` = seated in a car
                // buried in palm fronds so `egoCarVisible=0, s1="on_foot"`!), try 2.0s K6-clean reverse (`l2=0.72, lx=0.35`,
                // `pos:foliage_car_escape`); if still `mm < 0.5` after 3.5s more (or gps < 0.15), tap K6-clean `△` (`pos:foliage_car_exit`)!
                const hasMmInNow = curIn.minimapDiff !== undefined && curIn.minimapDiff !== null && Number.isFinite(Number(curIn.minimapDiff));
                const mmInNow = hasMmInNow ? Number(curIn.minimapDiff) : 99.0;
                if (hasMmInNow && mmInNow < 0.5) {
                  indoorZeroMmSec += idt;
                  if ((indoorZeroMmSec + 1e-6) >= 6.0) {
                    if (!indoorFoliageRevTried && (Number(curIn.minimapGpsConf) || 0) >= 0.15) {
                      indoorFoliageRevTried = true;
                      indoorZeroMmSec = 2.5; // 3.5s more at mm < 0.5 triggers △ exit inside this same sweep!
                      let frt = 0;
                      while (frt < 2.0 && ctx.obs && ctx.obs.s1 !== "menu" && ctx.obs.s1 !== "map") {
                        cycleYielded = true;
                        yield {
                          lx: 0.35, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0.72,
                          buttons: [], stage: "driving", tag: "pos:foliage_car_escape",
                        };
                        const frdt = stepDt(ctx.obs);
                        frt += frdt;
                      }
                      inNav = Math.min(inNav, 1.5);
                    } else {
                      indoorZeroMmSec = 0;
                      indoorFoliageRevTried = false;
                      let fxt = 0;
                      clearRecentRunningCarNoTri();
                      while (fxt < 0.30 && ctx.obs && ctx.obs.s1 !== "menu" && ctx.obs.s1 !== "map") {
                        cycleYielded = true;
                        yield {
                          lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0,
                          buttons: ["triangle"], stage: "door_prompt_triangle", tag: "pos:foliage_car_exit",
                        };
                        const fxdt = stepDt(ctx.obs);
                        fxt += fxdt;
                        inNav += fxdt;
                      }
                      break;
                    }
                  }
                } else if (hasMmInNow && mmInNow >= 1.5) {
                  indoorZeroMmSec = 0;
                  indoorFoliageRevTried = false;
                }
              }
              // v176-onfoot-canopy-marina-alcove-cure (#1479 E206 c17..c19 184s outdoor tree-canopy indoor_exit loop!):
              // When `s1 !== "indoors"` (no store UI) and we either hit >=2 consecutive sweeps OR minimap confirms outdoor
              // road ahead (`roadAhead >= 0.15 && roadFrac < 0.02`, camera pitched 90° down into tree foliage!), inject a
              // K6-clean `0.80s` `qte_lockpick` pitch re-level (`ry = ±0.65`, alternating each cycle!) + `2.2s` horizon-jog
              // sprint, and cap consecutive non-indoors sweeps at `2` (10s cooldown -> falls through to street search!).
              const obsInEnd = ctx.obs || {};
              const mgInEnd = (obsInEnd.minimapGeo && typeof obsInEnd.minimapGeo === "object") ? obsInEnd.minimapGeo : null;
              if (obsInEnd.s1 === "indoors") {
                indoorNonIndoorsSweeps = 0;
              } else if (!hasStoreBackPrompt) {
                indoorNonIndoorsSweeps++;
                const outdoorRoadOnMinimap = Boolean(
                  mgInEnd &&
                  (Number(mgInEnd.roadAhead) || 0) >= 0.15 &&
                  (Number(obsInEnd.roadFrac) || 0) < 0.02
                );
                if (
                  obsInEnd.s1 === "on_foot" &&
                  isIndoorZeroCarContext(obsInEnd) &&
                  (indoorNonIndoorsSweeps >= 2 || outdoorRoadOnMinimap)
                ) {
                  let canopyRy = Number((0.65 * indoorCanopyPitchSign).toFixed(2));
                  indoorCanopyPitchSign = -indoorCanopyPitchSign;
                  // FSM v230t (#2703 E321 c04 Sky-Zenith Overpass Cure): NEVER pitch UP (`canopyRy < 0`) when
                  // `cd4 < 0.15` (close wall/overpass/sky), `bev.pitchDeg >= -5.0°`, or post-sky-down `3.0s` cooldown
                  // is active — flip to downward pitch (`+0.65`) toward horizon/road instead!
                  const bevCanopy = (obsInEnd.bev && typeof obsInEnd.bev === "object")
                    ? obsInEnd.bev
                    : ((obsInEnd.bev25cm && typeof obsInEnd.bev25cm === "object") ? obsInEnd.bev25cm : null);
                  const pDegCanopy = (bevCanopy && bevCanopy.pitchDeg !== undefined && bevCanopy.pitchDeg !== null && Number.isFinite(Number(bevCanopy.pitchDeg)))
                    ? Number(bevCanopy.pitchDeg)
                    : NaN;
                  const hasCd4Canopy = Boolean(Array.isArray(obsInEnd.corridorDepth9) && obsInEnd.corridorDepth9.length >= 9 && Number.isFinite(Number(obsInEnd.corridorDepth9[4])));
                  const cd4Canopy = hasCd4Canopy ? Number(obsInEnd.corridorDepth9[4]) : 1.0;
                  const suppressCanopyUp = Boolean(
                    (Number(globalThis.__SKY_DOWN_NO_UP_COOLDOWN_SEC__) || 0.0) > 0.0 ||
                    (hasCd4Canopy && cd4Canopy < 0.15) ||
                    (Number.isFinite(pDegCanopy) && pDegCanopy >= -5.0)
                  );
                  if (canopyRy < 0 && suppressCanopyUp) {
                    canopyRy = Math.abs(canopyRy);
                  }
                  let cpr = 0;
                  while (cpr < 0.80 && ctx.obs && ctx.obs.s1 === "on_foot") {
                    cycleYielded = true;
                    let stepCanopyRy = canopyRy;
                    if (stepCanopyRy < 0) {
                      const oLiveC = ctx.obs || {};
                      const bLiveC = (oLiveC.bev && typeof oLiveC.bev === "object")
                        ? oLiveC.bev
                        : ((oLiveC.bev25cm && typeof oLiveC.bev25cm === "object") ? oLiveC.bev25cm : null);
                      const pLiveC = (bLiveC && bLiveC.pitchDeg !== undefined && bLiveC.pitchDeg !== null && Number.isFinite(Number(bLiveC.pitchDeg)))
                        ? Number(bLiveC.pitchDeg) : NaN;
                      const hCdC = Boolean(Array.isArray(oLiveC.corridorDepth9) && oLiveC.corridorDepth9.length >= 9 && Number.isFinite(Number(oLiveC.corridorDepth9[4])));
                      if (
                        (Number(globalThis.__SKY_DOWN_NO_UP_COOLDOWN_SEC__) || 0.0) > 0.0 ||
                        (hCdC && Number(oLiveC.corridorDepth9[4]) < 0.15) ||
                        (Number.isFinite(pLiveC) && pLiveC >= -5.0)
                      ) {
                        stepCanopyRy = Math.abs(stepCanopyRy);
                      }
                    }
                    yield {
                      lx: 0, ly: 0, rx: 0, ry: stepCanopyRy, r2: 0, l2: 0,
                      buttons: [], stage: "qte_lockpick", tag: "pos:indoor_canopy_relevel_pitch",
                    };
                    const cpdt = stepDt(ctx.obs);
                    if ((Number(globalThis.__SKY_DOWN_NO_UP_COOLDOWN_SEC__) || 0.0) > 0.0) {
                      globalThis.__SKY_DOWN_NO_UP_COOLDOWN_SEC__ = Math.max(0.0, Number(globalThis.__SKY_DOWN_NO_UP_COOLDOWN_SEC__) - cpdt);
                    }
                    cpr += cpdt;
                    onFootNoVehicleSec += cpdt;
                  }
                  // Follow with 2.2s GTA native horizon-leveling forward jog (strictly water-shielded!)
                  let cjg = 0;
                  while (cjg < 2.2 && ctx.obs && ctx.obs.s1 === "on_foot") {
                    const oCj = ctx.obs || {};
                    if ((Number(oCj.roadFrac) || 0) >= 0.05 || (Number(oCj.vehFrac) || 0) >= 0.08) break;
                    const C_cj = globalThis.__FSM_DRIVING_CORE__;
                    const geoCj = (C_cj && typeof C_cj.readMinimapGeoShield === "function") ? C_cj.readMinimapGeoShield(oCj) : null;
                    cycleYielded = true;
                    if (geoCj && (geoCj.cliffActive || geoCj.waterAhead >= 0.20 || geoCj.waterLeft >= 0.40 || geoCj.waterRight >= 0.40)) {
                      yield { lx: geoCj.cliffLx, ly: Math.max(0.0, geoCj.cliffLy), rx: geoCj.cliffRx, ry: 0, r2: 0, l2: 0, buttons: [], stage: "on_foot", tag: "pos:relevel_horizon_jog" };
                    } else {
                      const d9Cj = Array.isArray(oCj.corridorDepth9) && oCj.corridorDepth9.length >= 9 ? oCj.corridorDepth9 : null;
                      let jLxCj = 0.0;
                      let jRxCj = 0.0;
                      if (d9Cj) {
                        let bIdxCj = 4, bValCj = -1;
                        for (let bi = 0; bi < 9; bi++) {
                          const dv = Number(d9Cj[bi]) || 0;
                          if (dv > bValCj) { bValCj = dv; bIdxCj = bi; }
                        }
                        const CORR_CJ = [-0.88, -0.66, -0.44, -0.22, 0.0, 0.22, 0.44, 0.66, 0.88];
                        jLxCj = Number(Math.max(-0.65, Math.min(0.65, CORR_CJ[bIdxCj] * 0.70)).toFixed(3));
                        jRxCj = Number(Math.max(-0.35, Math.min(0.35, jLxCj * 0.45)).toFixed(3));
                      }
                      yield { lx: jLxCj, ly: -0.95, rx: jRxCj, ry: 0, r2: 0, l2: 0, buttons: ["cross"], stage: "on_foot", tag: "pos:relevel_horizon_jog" };
                    }
                    const cjdt = stepDt(ctx.obs);
                    cjg += cjdt;
                    onFootNoVehicleSec += cjdt;
                  }
                  if (indoorNonIndoorsSweeps >= 2) {
                    indoorNonIndoorsSweeps = 0;
                    indoorCanopyCooldownSec = 10.0;
                  }
                }
              }
              if (ctx.obs && isIndoorZeroCarContext(ctx.obs) && (ctx.obs.s1 === "indoors" || hasStoreBackPrompt || indoorCanopyCooldownSec <= 0)) {
                continue;
              }
            }
            if (indoorCanopyCooldownSec > 0) {
              indoorCanopyCooldownSec = Math.max(0, indoorCanopyCooldownSec - 2.0);
            }

            // Pit Stop 34 (#603 Fix B — Zero-Car Pedestrian Courtyard Escape):
            // If on_foot goes > 45s without boarding any vehicle, commit to an 8.0s straight sprint toward
            // the deepest horizon depth bin (or road bin if visible) with ZERO radar oscillation to break out
            // of pedestrian malls / restaurants back onto open streets!
            let courtyardSuspectedInVeh = false;
            const promEscActiveNow = Number(globalThis.__WATERFRONT_PROMENADE_ESCAPE_LEFT_SEC__) > 0 || Number(globalThis.__PARK_ROAD_EXIT_LEFT_SEC__) > 0;
            if (!globalShadow && !useAssumeAtDoor && !promEscActiveNow && onFootNoVehicleSec >= courtyardEscapeAfterSec && ctx.obs && ctx.obs.s1 === "on_foot" && hasOnFootCorridorObs(ctx.obs)) {
              onFootNoVehicleSec = 0;
              courtyardBreakouts++;
              const tieSign = (courtyardBreakouts % 2 === 1) ? 1.0 : -1.0;
              let cs = 0;
              let csWallPinSec = 0;
              let csLadderClimbSec = 0;
              let scooterFrozenMmSec = 0;
              let scooterTriFiredInCs = false;
              while (cs < courtyardEscapeSprintSec && ctx.obs && ctx.obs.s1 === "on_foot") {
                const vfNow = Number((ctx.obs && ctx.obs.vehFrac) || 0);
                if (vfNow >= 0.08 || findVehicleDetection(ctx.obs)) break;
                const d9c = Array.isArray(ctx.obs && ctx.obs.corridorDepth9) && ctx.obs.corridorDepth9.length >= 9
                  ? ctx.obs.corridorDepth9 : null;
                const r9c = Array.isArray(ctx.obs && ctx.obs.corridorRoad9) && ctx.obs.corridorRoad9.length >= 9
                  ? ctx.obs.corridorRoad9 : null;
                const hoodC = Array.isArray(ctx.obs && ctx.obs.upperHoodLCR) && ctx.obs.upperHoodLCR.length >= 3
                  ? ctx.obs.upperHoodLCR : [0.85, 0.85, 0.85];
                let sprLx = 0.0;
                let sprLy = -1.0;
                let sprRx = 0.0;
                if (Number(hoodC[1]) < 0.28) {
                  const openDir = Math.abs(Number(hoodC[2]) - Number(hoodC[0])) >= 0.04
                    ? (Number(hoodC[2]) >= Number(hoodC[0]) ? 1.0 : -1.0)
                    : tieSign;
                  sprLx = 0.78 * openDir;
                  sprLy = 0.35;
                  sprRx = 0.42 * openDir;
                } else if (d9c) {
                  let bestSc = -1.0;
                  let bestBi = 4;
                  for (let bi = 0; bi < 9; bi++) {
                    const dv = Number(d9c[bi]) || 0;
                    const rv = r9c ? (Number(r9c[bi]) || 0) : 0;
                    const sc = dv + (rv >= 0.15 ? 1.5 * rv : 0.0);
                    if (sc > bestSc) { bestSc = sc; bestBi = bi; }
                  }
                  const xDeep = (bestBi - 4) * 0.22;
                  sprLx = Math.max(-0.80, Math.min(0.80, xDeep * 0.80));
                  sprRx = Math.max(-0.35, Math.min(0.35, xDeep * 0.35));
                }
                cycleYielded = true;
                // Pit Stop 125 (#996 + #997 v117) + Pit Stop 127 (#1004 v118-pit127) + v184 (E214 c17/c18/c19):
                // Hard-veto ladder climb if swim HUD OCR (`潛水`/`上浮`/`浮上`/`游泳`) is onscreen, cap at 1 burst (<=4.0s)
                // into __SEAWALL_LADDER_UP_FAILS__ (then pivot 90° parallel along seawall instead of pushing rubber tires!),
                // AND guard `courtyard_exit_sprint` against sprinting off seawalls when `minimapGeo.waterAhead >= 0.30`!
                const obsCs = ctx.obs || {};
                const S_cs = globalThis.__FSM_SURVIVAL_SF__;
                const swimOcrCs = Boolean(S_cs && typeof S_cs.detectSwimOcrPrompt === "function" && S_cs.detectSwimOcrPrompt(obsCs));
                if (swimOcrCs) break;
                const mgCs = (obsCs.minimapGeo && typeof obsCs.minimapGeo === "object") ? obsCs.minimapGeo : null;
                const recentWCs = Number.isFinite(globalThis.__FSM_RECENT_WATER_EXIT_REMAIN_SEC__) && globalThis.__FSM_RECENT_WATER_EXIT_REMAIN_SEC__ > 0;
                const lConfCs = mgCs ? (Number(mgCs.landConf) || 0) : 0;
                const lWACs = mgCs ? (Number(mgCs.waterAhead) || 0) : 0;
                const lWLCs = mgCs ? (Number(mgCs.waterLeft) || 0) : 0;
                const lWRCs = mgCs ? (Number(mgCs.waterRight) || 0) : 0;
                const motCs = Number(obsCs.motionEma !== undefined && obsCs.motionEma !== null ? obsCs.motionEma : obsCs.motion) || 0;
                const hasFlowCs = obsCs.flowMagMean !== undefined && obsCs.flowMagMean !== null && Number.isFinite(Number(obsCs.flowMagMean));
                const flowCs = hasFlowCs ? Number(obsCs.flowMagMean) : 99;
                const minUCs = Math.min(Number(hoodC[0]) || 0.85, Number(hoodC[1]) || 0.85, Number(hoodC[2]) || 0.85);
                const swBlkCs = inspectSeawallWaterBlock(obsCs);
                const stillInWaterCs = swBlkCs.stillWaterW;
                const maxR9Cs = swBlkCs.maxR9W;
                if (swBlkCs.genuineRoadClearW) {
                  globalThis.__SEAWALL_LADDER_UP_FAILS__ = 0;
                  globalThis.__SEAWALL_PARALLEL_SWEEPS__ = 0;
                  csLadderClimbSec = 0;
                }
                const onLadderCsRaw = Boolean(
                  !swimOcrCs &&
                  obsCs.s1 === "on_foot" && (
                    (mgCs && lWACs <= 0.05 && lWLCs >= 0.45 && lWRCs >= 0.45 && lConfCs >= 0.80 && Math.abs(Number(mgCs.landBearing) || 0) <= 0.35) ||
                    (recentWCs && mgCs && lConfCs >= 0.30 && lWACs <= 0.15 && Math.max(lWLCs, lWRCs) >= 0.45 && (Number(hoodC[1]) < 0.45 || minUCs < 0.35 || motCs < 1.2 || (hasFlowCs && flowCs < 0.025))) ||
                    (recentWCs && lConfCs < 0.30 && vfNow < 0.04 && ((Number(obsCs.waterFrac) || 0) >= 0.10 || minUCs < 0.35) && (motCs < 1.2 || (hasFlowCs && flowCs < 0.025)))
                  )
                );
                const csLadderFails = Number(globalThis.__SEAWALL_LADDER_UP_FAILS__) || 0;
                const onLadderCs = Boolean(onLadderCsRaw && csLadderFails === 0 && csLadderClimbSec < 4.0);
                const C_geoCs = globalThis.__FSM_DRIVING_CORE__;
                const geoCs = (C_geoCs && typeof C_geoCs.readMinimapGeoShield === "function") ? C_geoCs.readMinimapGeoShield(obsCs) : null;
                if (onLadderCs) {
                  yield {
                    lx: 0,
                    ly: -0.95,
                    rx: 0,
                    ry: 0,
                    r2: 0,
                    l2: 0,
                    buttons: [],
                    stage: "on_foot",
                    tag: "pos:swim_to_shore_seawall_ladder_climb_up",
                  };
                } else if (onLadderCsRaw) {
                  // Already failed 1 full 4.0s ladder climb burst against seawall/tire -> pivot 90° parallel or rev180 if >=2!
                  const csSweepsDone = Number(globalThis.__SEAWALL_PARALLEL_SWEEPS__) || 0;
                  const csParSign = lWLCs >= lWRCs ? -1.0 : 1.0;
                  if (csLadderFails >= 2 || csSweepsDone >= 2) {
                    yield {
                      lx: Number((csParSign * 0.35).toFixed(3)),
                      ly: 1.0,
                      rx: Number((csParSign * 0.42).toFixed(3)),
                      ry: 0, r2: 0, l2: 0, buttons: [],
                      stage: "on_foot",
                      tag: "pos:swim_to_shore_reverse_180",
                    };
                  } else {
                    const csParTap = (cs % 0.36) < 0.16;
                    yield {
                      lx: Number((csParSign * 0.75).toFixed(3)),
                      ly: -0.55,
                      rx: Number((csParSign * 0.42).toFixed(3)),
                      ry: 0,
                      r2: 0,
                      l2: 0,
                      buttons: csParTap ? ["cross"] : [],
                      stage: "on_foot",
                      tag: "pos:swim_to_shore_wall_follow",
                    };
                  }
                } else if (geoCs && geoCs.waterAhead >= 0.30) {
                  // v184 (E214 c17 f=1754): NEVER sprint forward off a waterfront park seawall during courtyard_exit_sprint!
                  yield {
                    lx: Number((geoCs.safeSign * 0.85).toFixed(3)),
                    ly: geoCs.waterAhead >= 0.50 ? 0.50 : 0.0,
                    rx: Number((geoCs.safeSign * 0.42).toFixed(3)),
                    ry: 0,
                    r2: 0,
                    l2: 0,
                    buttons: [],
                    stage: "on_foot",
                    tag: "pos:courtyard_exit_sprint",
                  };
                } else {
                  yield {
                    lx: Number(sprLx.toFixed(3)),
                    ly: sprLy,
                    rx: Number(sprRx.toFixed(3)),
                    ry: 0,
                    r2: 0,
                    l2: 0,
                    buttons: ["cross"],
                    stage: "on_foot",
                    tag: "pos:courtyard_exit_sprint",
                  };
                }
                const csDt = stepDt(ctx.obs);
                cs += csDt;
                if (onLadderCs) {
                  csLadderClimbSec += csDt;
                  if (csLadderClimbSec >= 4.0 && (stillInWaterCs || swBlkCs.bevWallW || (maxR9Cs < 0.08 && (Number(obsCs.roadFrac) || 0) < 0.05))) {
                    globalThis.__SEAWALL_LADDER_UP_FAILS__ = (Number(globalThis.__SEAWALL_LADDER_UP_FAILS__) || 0) + 1;
                  }
                } else if (!onLadderCsRaw) {
                  csLadderClimbSec = 0;
                }
                // v143-pit168 (#1160/#1162 E168 c04 f=1224..1547): Detect seated-under-tree-canopy frozen body
                // during `courtyard_exit_sprint` (`rfd<0.25 && mot<0.45 && mmd<0.25 && flw<0.018 && uC>=0.32`)!
                // v165-pit193 (#1322 E193 c01..c04 purple LOMBIKE e-scooter 3-min stall): Also track parallel
                // `scooterFrozenMmSec` (`mm < 0.35 && uC >= 0.45 && !onLadderCs && !waterfront`), immune to
                // handlebar/pedestrian `mot >= 1.2`, firing 1 K6-clean `triangle` dismount tap at `>= 5.0s`!
                const csObsNow = ctx.obs || {};
                const csHasMm = csObsNow.minimapDiff !== undefined && csObsNow.minimapDiff !== null && Number.isFinite(Number(csObsNow.minimapDiff));
                const csMm = csHasMm ? Number(csObsNow.minimapDiff) : 99;
                const csUC = Number(hoodC[1]);
                const vetoTriOnWaterfrontCs = Boolean(
                  mgCs && (Number(mgCs.waterLeft) || 0) >= 0.40 && (Number(mgCs.waterRight) || 0) >= 0.40
                );
                // v179 (#1506 E209 c07 f=2250 underground concrete garage wall-pin in courtyard_exit_sprint!)
                // + v202 Change 2b (E238/E239/E240 reflective glass & chain-link fence 8s wall-ram cure!):
                // Reflections & passing cars behind fences keep `rawFrameDiff >= 0.05` (`0.65..2.21`) while optical flow
                // proves Jason is dead-stopped (`flow < 0.012`). Abort in `1.8s` (preserving Pit Stop 193 e-scooter
                // handlebar-rock `mm < 0.35 && mot >= 1.2` dismount!) and hand off to our consistent-hand wall-follower!
                const csHasRfd = csObsNow.rawFrameDiff !== undefined && csObsNow.rawFrameDiff !== null && Number.isFinite(Number(csObsNow.rawFrameDiff));
                const csRfd = csHasRfd ? Number(csObsNow.rawFrameDiff) : 99;
                const csFlatWallPinNow = Boolean(
                  !onLadderCs && Math.abs(sprLy) >= 0.30 &&
                  csHasRfd && csRfd < 0.05 && vfNow < 0.03 &&
                  (motCs < 1.0 || (hasFlowCs && flowCs < 0.016)) &&
                  (Number(globalThis.__FSM_SEATED_FROZEN_WALK_SEC__) || 0) < 1.2
                );
                const csFlowGlassFencePinNow = Boolean(
                  !onLadderCs && sprLy <= -0.30 &&
                  hasFlowCs && flowCs < 0.012 && vfNow < 0.06 &&
                  (!csHasMm || csMm >= 0.35 || motCs < 1.2) &&
                  (Number(globalThis.__FSM_SEATED_FROZEN_WALK_SEC__) || 0) < 1.2
                );
                if (csFlatWallPinNow || csFlowGlassFencePinNow) {
                  csWallPinSec += csDt;
                  const csPinThresh = csFlatWallPinNow ? 1.5 : 1.8;
                  if ((csWallPinSec + 1e-6) >= csPinThresh) {
                    csWallPinSec = 0;
                    let csHand = Number(globalThis.__ENCLOSURE_WALL_FOLLOW_HAND__) || 0;
                    if (csHand === 0) {
                      csHand = tieSign;
                      globalThis.__ENCLOSURE_WALL_FOLLOW_HAND__ = csHand;
                      globalThis.__ENCLOSURE_WALL_FOLLOW_AGE_SEC__ = 0.0;
                    }
                    csHand = csHand >= 0 ? 1.0 : -1.0;
                    // v208 (#1950 E254 c12 t=45.9s): Near a canal bank (`wL/wR >= 0.20 || wA >= 0.15`), ALWAYS turn away from water!
                    const mgGc0 = (csObsNow.minimapGeo && typeof csObsNow.minimapGeo === "object") ? csObsNow.minimapGeo : null;
                    const sirenAll3Gc0 = Boolean(
                      mgGc0 && (Number(mgGc0.waterAhead) || 0) >= 0.85 && (Number(mgGc0.waterLeft) || 0) >= 0.85 &&
                      (Number(mgGc0.waterRight) || 0) >= 0.85 && (Number(csObsNow.waterFrac) || 0) < 0.08
                    );
                    if (mgGc0 && !sirenAll3Gc0 && (Number(mgGc0.landConf) || 0) >= 0.30) {
                      const gWA0 = Number(mgGc0.waterAhead) || 0;
                      const gWL0 = Number(mgGc0.waterLeft) || 0;
                      const gWR0 = Number(mgGc0.waterRight) || 0;
                      const gLB0 = Number.isFinite(Number(mgGc0.landBearing)) ? Number(mgGc0.landBearing) : 0;
                      if (gWA0 >= 0.15 || gWL0 >= 0.20 || gWR0 >= 0.20) {
                        csHand = Math.abs(gLB0) >= 0.15 ? (gLB0 >= 0 ? 1.0 : -1.0) : (gWL0 >= gWR0 ? 1.0 : -1.0);
                      }
                    }
                    if ((Number(csObsNow.roadFrac) || 0) < 0.15) {
                      globalThis.__PATIO_ROAD_EXIT_LEFT_SEC__ = Math.max(Number(globalThis.__PATIO_ROAD_EXIT_LEFT_SEC__) || 0.0, 10.0);
                      globalThis.__PATIO_ROAD_EXIT_SIGN__ = csHand;
                      globalThis.__PATIO_ROAD_EXIT_PIVOT_SEC__ = 0.0;
                      globalThis.__PATIO_ROAD_EXIT_SLIDE_SEC__ = 2.2;
                      globalThis.__PATIO_ROAD_EXIT_FLOW_OK_SEC__ = 0.0;
                      globalThis.__PATIO_ROAD_EXIT_STALL_SEC__ = 0.0;
                    }
                    let gct = 0;
                    while (gct < 2.0 && ctx.obs && ctx.obs.s1 === "on_foot") {
                      const C_gc = globalThis.__FSM_DRIVING_CORE__;
                      const geoGc = (C_gc && typeof C_gc.readMinimapGeoShield === "function") ? C_gc.readMinimapGeoShield(ctx.obs) : null;
                      const mgGc = (ctx.obs.minimapGeo && typeof ctx.obs.minimapGeo === "object") ? ctx.obs.minimapGeo : null;
                      const sirenAll3Gc = Boolean(
                        mgGc && (Number(mgGc.waterAhead) || 0) >= 0.85 && (Number(mgGc.waterLeft) || 0) >= 0.85 &&
                        (Number(mgGc.waterRight) || 0) >= 0.85 && (Number(ctx.obs.waterFrac) || 0) < 0.08
                      );
                      const nearWaterGc = Boolean(
                        mgGc && !sirenAll3Gc && (Number(mgGc.landConf) || 0) >= 0.30 &&
                        ((Number(mgGc.waterAhead) || 0) >= 0.15 || (Number(mgGc.waterLeft) || 0) >= 0.20 || (Number(mgGc.waterRight) || 0) >= 0.20)
                      );
                      let gcLx = Number((0.85 * csHand).toFixed(3));
                      let gcLy = gct < 1.1 - 1e-6 ? (nearWaterGc ? 0.0 : 0.70) : -0.95;
                      let gcRx = Number((0.45 * csHand).toFixed(3));
                      let gcBtns = (gct < 1.1 - 1e-6 || nearWaterGc) ? [] : ["cross"];
                      if (geoGc && (geoGc.cliffActive || geoGc.waterAhead >= 0.35)) {
                        gcLx = Number(geoGc.cliffLx.toFixed(3));
                        gcLy = Number(Math.max(0.0, geoGc.cliffLy).toFixed(3));
                        gcRx = Number(geoGc.cliffRx.toFixed(3));
                        gcBtns = [];
                      }
                      yield { lx: gcLx, ly: gcLy, rx: gcRx, ry: 0, r2: 0, l2: 0, buttons: gcBtns, stage: "on_foot", tag: "pos:garage_wall_pin_uturn" };
                      const gcdt = stepDt(ctx.obs);
                      gct += gcdt;
                      cs += gcdt;
                    }
                    break;
                  }
                } else if (vfNow >= 0.06 || (hasFlowCs && flowCs >= 0.022) || (!hasFlowCs && csRfd >= 0.25 && motCs >= 2.2)) {
                  csWallPinSec = 0;
                } else if (csRfd >= 0.12 && (!hasFlowCs || flowCs >= 0.015)) {
                  csWallPinSec = Math.max(0, csWallPinSec - csDt * 1.5);
                }
                if ((csHasMm && csMm >= 1.2) || !canFireFlippedCarTriMission(ctx.obs)) {
                  scooterFrozenMmSec = 0;
                } else if (!onLadderCs && !vetoTriOnWaterfrontCs && csHasMm && csMm < 0.35 && csUC >= 0.45) {
                  scooterFrozenMmSec += csDt;
                  if (!scooterTriFiredInCs && (scooterFrozenMmSec + 1e-6) >= 5.0 && canFireFlippedCarTriMission(ctx.obs)) {
                    scooterTriFiredInCs = true;
                    scooterFrozenMmSec = 0;
                    let sft = 0;
                    while (sft < 0.35 && ctx.obs && ctx.obs.s1 !== "menu" && ctx.obs.s1 !== "map") {
                      yield { lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0, buttons: ["triangle"], stage: "door_prompt_triangle", tag: "pos:escape_flipped_car_tri" };
                      const sfdt = stepDt(ctx.obs);
                      sft += sfdt;
                      cs += sfdt;
                    }
                    let sfw = 0;
                    while (sfw < 1.0 && ctx.obs && ctx.obs.s1 !== "menu" && ctx.obs.s1 !== "map") {
                      yield { lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0, buttons: [], stage: "on_foot", tag: "pos:escape_flipped_car_wait" };
                      const sfwdt = stepDt(ctx.obs);
                      sfw += sfwdt;
                      cs += sfwdt;
                    }
                    continue;
                  }
                }
                const csCalm = !onLadderCs && Math.abs(sprRx) <= 0.20 && Math.abs(sprLy) >= 0.35;
                if (csCalm) {
                  if (!Number.isFinite(globalThis.__FSM_SEATED_FROZEN_WALK_SEC__)) globalThis.__FSM_SEATED_FROZEN_WALK_SEC__ = 0;
                  const csHasRfd = csObsNow.rawFrameDiff !== undefined && csObsNow.rawFrameDiff !== null && Number.isFinite(Number(csObsNow.rawFrameDiff));
                  const csHasFlow = csObsNow.flowMagMean !== undefined && csObsNow.flowMagMean !== null && Number.isFinite(Number(csObsNow.flowMagMean));
                  const csRfd = csHasRfd ? Number(csObsNow.rawFrameDiff) : 99;
                  const csFlow = csHasFlow ? Number(csObsNow.flowMagMean) : 0;
                  const csMot = Number(csObsNow.motionEma !== undefined && csObsNow.motionEma !== null ? csObsNow.motionEma : csObsNow.motion) || 0;
                  if ((csHasMm && csMm >= 1.2) || (csHasRfd && csRfd >= 1.2 && csMot >= 1.8) || (csHasFlow && csFlow >= 0.028)) {
                    globalThis.__FSM_SEATED_FROZEN_WALK_SEC__ = 0;
                  } else if (csHasMm && csMm < 0.25 && csHasRfd && csRfd < 0.25 && csMot < 0.45 && (!csHasFlow || csFlow < 0.018) && csUC >= 0.32) {
                    globalThis.__FSM_SEATED_FROZEN_WALK_SEC__ += csDt;
                    if ((globalThis.__FSM_SEATED_FROZEN_WALK_SEC__ + 1e-6) >= 3.8) {
                      courtyardSuspectedInVeh = true;
                      break;
                    }
                  }
                }
              }
            }

            const skipApproachForKcRetryNow = Boolean(skipApproachForKeyCloneRetry);
            skipApproachForKeyCloneRetry = false;
            if (skipApproachForKcRetryNow) {
              summary.lastNearDoorReason = "door_prompt";
            }
            if (!useAssumeAtDoor && !skipApproachForKcRetryNow) {
              // Optional composable delegation to @target-approach's 3-phase PD visual target lock & door dock SF (`skill_lock_and_approach.js`)
              const liveOvLock = getLiveMissionParams();
              const useLockSkill = !globalShadow &&
                Boolean(globalThis.__FSM_TARGET_APPROACH__) &&
                Boolean((liveOvLock && liveOvLock.useLockAndApproachSkill) || o.useLockAndApproachSkill);
              if (useLockSkill) {
                const lockCallCfg = Object.assign(
                  {
                    timeoutSec: Math.min(24.0, scanCap + moveCap + 4.0),
                    suppressFlankingDockSec: suppressFlankingNext ? 7.0 : 0,
                  },
                  c.targetApproach || {}
                );
                suppressFlankingNext = false;
                // v143-pit168 (#1167 single-shot local handoff — NEVER read stale summary.targetApproach.suspectedInVehicle!)
                const fromCourtyardSeated = Boolean(courtyardSuspectedInVeh);
                courtyardSuspectedInVeh = false;
                const lockRes = fromCourtyardSeated
                  ? { ok: false, reason: "suspected_seated_in_vehicle", suspectedInVehicle: true }
                  : (yield* safeCall(ctx, "lock_and_approach_target", lockCallCfg));
                if (!fromCourtyardSeated && _safeCallLastYielded) {
                  cycleYielded = true;
                }
                summary.targetApproach = lockRes;
                if (lockRes && lockRes.stats && Number(lockRes.stats.elapsedSec) > 0) {
                  onFootNoVehicleSec += Number(lockRes.stats.elapsedSec);
                  if (onFootSettleGpsCooldownSec > 0) {
                    onFootSettleGpsCooldownSec = Math.max(0.0, onFootSettleGpsCooldownSec - Number(lockRes.stats.elapsedSec));
                  }
                }
                // FSM v232d R2 (#2885 E333 c06): Immediately rescue mid-approach canal falls BEFORE
                // `emptyBrickGroundNoCar` (`L5846`), because `lock_and_approach_target` just cleared
                // `__WATERFRONT_PROMENADE_ESCAPE_LEFT_SEC__ = 0` on `interrupt_in_water`!
                if (!globalShadow && ((lockRes && lockRes.reason === "interrupt_in_water") || isSwimmingWithoutCar(ctx.obs, ctx))) {
                  causalVehicleLatched = false;
                  clearDeadEngineAndEverMovedMissionGlobals();
                  yield* safeCall(ctx, "swim_to_shore_sf", Object.assign({ maxDurationSec: 22.0 }, c.swim || {}));
                  if (_safeCallLastYielded) cycleYielded = true;
                  cycleMissedSteal = true;
                  break;
                }
                if (lockRes && (lockRes.grappleDetected || lockRes.inCombat || lockRes.reason === "aborted_in_combat" || lockRes.reason === "aborted_in_combat_grapple")) {
                  combatVetoLeftSec = 8.0;
                  causalVehicleLatched = false;
                  clearDeadEngineAndEverMovedMissionGlobals();
                  yield* runCombatEscapeSprint();
                  break;
                }
                if (lockRes && lockRes.motoTrapDismount === true) {
                  summary.targetApproach = null;
                  const dismountedMt = yield* runMotoMountTrapDismountMission();
                  if (dismountedMt) {
                    summary.motoTrapDismounts = (summary.motoTrapDismounts || 0) + 1;
                    continue;
                  }
                }
                if (lockRes && lockRes.suspectedInVehicle) {
                  summary.targetApproach = null;
                  globalThis.__FSM_SEATED_FROZEN_WALK_SEC__ = 0;
                  // FSM v232i (#2951 P0 #1A — E338 c07..c10 Tree-Canopy Occluded Seated-Car Rescue):
                  // `mouse_maze_escape` ALREADY executed a K6-clean reverse/gas probe and confirmed live vehicle
                  // response (`foliageVehicleRecovered: true`) — jump straight into Stage 3 driving!
                  if (lockRes.foliageVehicleRecovered === true) {
                    summary.alreadyInVehicle = true;
                    causalVehicleLatched = true;
                    postWalkawayInVehCooldownSec = 0.0;
                    armRecentRunningCarNoTri();
                    break;
                  }
                  // FSM v233g (E370 c06 -> c07): Bounded max-1× palm-occluded fresh-boarding `(R)` ignition sweep
                  // + camera level probe (0% r2+l2) BEFORE falling into `seated_vehicle_probe_fwd` or `mouse_maze`!
                  if (lockRes.palmOccludedSeated === true) {
                    const rescuedPalm = yield* runPalmOccludedSeatedIgnitionProbeMission();
                    if (rescuedPalm) break;
                    continue;
                  }
                  // FSM v232h (#2933 E337 P0 #1A/#1B): If seated inside an engine-off car (`suspectedEngineOffSeated`,
                  // post-`3b` `switch_seat`, or sustained high-`egoCov >= 0.60`), ALWAYS run `3d` (R) ignition
                  // (`>= 2.2s` peak hold) + `r2=0.55` crank probe FIRST before any reverse probe or triangle bailout!
                  if (
                    !globalShadow &&
                    seatedEngineOffIgnAttempts < 2 &&
                    ctx.obs &&
                    ctx.obs.protagonistStandingVisible !== true &&
                    !hasDoorExteriorPromptOcrMission(ctx.obs) && (
                      lockRes.suspectedEngineOffSeated === true ||
                      Number(globalThis.__FSM_POST_SWITCH_SEAT_IGNITION_SEC__) > 0.0 ||
                      isSeatedHighEgoFrameMission(ctx.obs)
                    )
                  ) {
                    const rescuedLock = yield* runSeatedEngineOffIgnitionAndCrankMission();
                    if (rescuedLock) break;
                    continue;
                  }
                  // First-Principles Seated-In-Vehicle Probe + Pit Stop 140 + v143-pit168 (#1160/#1162):
                  // Zero displacement on foot walk stick (e.g. dark garage or overhanging tree canopy with S1="on_foot"
                  // while actually seated inside car!). First emit crisp 0.22s K6-clean camera level-up (`ry=-0.35`,
                  // stage="qte_lockpick"), then 1.2s `pos:seated_vehicle_probe_fwd` (`r2=0.55`, stage="driving",
                  // 0 K6 masks), then 1.4s `pos:seated_vehicle_probe_rev` (`l2=0.88`, `r2=0`, alternating steer)
                  // to cleanly back off sidewalk trees/curbs before giving up!
                  let probeMoved = false;
                  let rlPr = 0;
                  while (rlPr < 0.22 && ctx.obs && ctx.obs.s1 !== "menu" && ctx.obs.s1 !== "map") {
                    if (ctx.obs.s1 === "in_vehicle") {
                      probeMoved = true;
                      break;
                    }
                    yield { lx: 0, ly: 0, rx: 0, ry: -0.35, r2: 0, l2: 0, buttons: [], stage: "qte_lockpick", tag: "pos:lockpick_relevel_horizon" };
                    rlPr += stepDt(ctx.obs);
                  }
                  let pt = 0;
                  let fwdMoveSec = 0;
                  let fwdBurstCount = 0;
                  let fwdPrevWasBurst = false;
                  const prePrS = ctx.obs || {};
                  const prePrIndoorZero = isIndoorZeroRoadNoCarLobby(prePrS);
                  const isDoorPromptProbeNow = (curO) => {
                    const C_pr = globalThis.__FSM_DRIVING_CORE__;
                    return Boolean(C_pr && typeof C_pr.isOnFootDoorPromptVisible === "function" && C_pr.isOnFootDoorPromptVisible(curO));
                  };
                  let abortedProbeDoorPrompt = isDoorPromptProbeNow(ctx.obs);
                  const probeCbfStateM = {};
                  while (!probeMoved && !abortedProbeDoorPrompt && pt < 1.2 && ctx.obs && ctx.obs.s1 !== "menu" && ctx.obs.s1 !== "map") {
                    const dynTruthPr = readDynTruthMission(ctx.obs);
                    if (dynTruthPr !== null && dynTruthPr.physSeatedInCar === false) {
                      break;
                    }
                    const pHood = Array.isArray(ctx.obs.upperHoodLCR) && ctx.obs.upperHoodLCR.length >= 3
                      ? ctx.obs.upperHoodLCR
                      : [0.85, 0.85, 0.85];
                    const fwdLx = dynTruthPr !== null
                      ? Math.max(-1.0, Math.min(1.0, dynTruthPr.physBestOpenSteer))
                      : (Number(pHood[1]) < 0.35 ? (Number(pHood[2]) >= Number(pHood[0]) ? 0.35 : -0.35) : 0);
                    // FSM v224 (#2169 E286 c01): Route `pos:seated_vehicle_probe_fwd` through unified `__FSM_OPT_A_HELPERS__.computeFinalBevSafetyCBF`!
                    // FSM v231 (#2780): Bypass timid CBF when GPU `obs.dynamicTruth` is present.
                    let mOutLx = fwdLx;
                    let mOutR2 = 0.55;
                    let mOutL2 = 0;
                    let mOutTag = "pos:seated_vehicle_probe_fwd";
                    const optHelpersMp = globalThis.__FSM_BEV_CBF__ || globalThis.__FSM_OPT_A_HELPERS__;
                    const bevMp = (ctx.obs.bev && typeof ctx.obs.bev === "object")
                      ? ctx.obs.bev
                      : ((ctx.obs.bev25cm && typeof ctx.obs.bev25cm === "object") ? ctx.obs.bev25cm : null);
                    if (dynTruthPr === null && bevMp && optHelpersMp && typeof optHelpersMp.computeFinalBevSafetyCBF === "function") {
                      const mDtPre = Math.min(Math.max(stepDt(ctx.obs), 0.005), 0.10);
                      const mHasEgo = ctx.obs.egoSpeed !== undefined && ctx.obs.egoSpeed !== null && Number.isFinite(Number(ctx.obs.egoSpeed));
                      const mEgoSpd = mHasEgo ? Math.max(0.0, Number(ctx.obs.egoSpeed)) : 0.0;
                      const cbfMp = optHelpersMp.computeFinalBevSafetyCBF({
                        bev: bevMp,
                        state: probeCbfStateM,
                        dt: mDtPre,
                        hasEgoField: mHasEgo,
                        egoSpeed: mEgoSpd,
                        actLx: mOutLx,
                        actR2: mOutR2,
                        actL2: 0.0,
                        canBrakeFwd: false,
                        fwdBrakeCooldownSec: 0.0,
                        isExempt: false,
                      });
                      if (cbfMp && cbfMp.applied) {
                        mOutLx = cbfMp.lx;
                        mOutR2 = cbfMp.r2;
                        mOutL2 = cbfMp.l2;
                        if (cbfMp.tag) mOutTag = cbfMp.tag;
                      }
                    }
                    yield { lx: mOutLx, ly: 0, rx: 0, ry: 0, r2: mOutR2, l2: mOutL2, buttons: [], stage: "driving", tag: mOutTag };
                    const pdt = stepDt(ctx.obs);
                    pt += pdt;
                    if (isDoorPromptProbeNow(ctx.obs)) {
                      abortedProbeDoorPrompt = true;
                      break;
                    }
                    if (ctx.obs.s1 === "in_vehicle" && !isUncorroboratedIndoorInVehFlicker(ctx.obs)) {
                      probeMoved = true;
                      break;
                    }
                    const hasMmP = ctx.obs.minimapDiff !== undefined && ctx.obs.minimapDiff !== null && Number.isFinite(Number(ctx.obs.minimapDiff));
                    const hasFlowP = ctx.obs.flowMagMean !== undefined && ctx.obs.flowMagMean !== null && Number.isFinite(Number(ctx.obs.flowMagMean));
                    const hasRfdP = ctx.obs.rawFrameDiff !== undefined && ctx.obs.rawFrameDiff !== null && Number.isFinite(Number(ctx.obs.rawFrameDiff));
                    const mmP = hasMmP ? Number(ctx.obs.minimapDiff) : null;
                    const flowP = hasFlowP ? Number(ctx.obs.flowMagMean) : null;
                    const rfdP = hasRfdP ? Number(ctx.obs.rawFrameDiff) : null;
                    const motP = Number(ctx.obs.motionEma !== undefined && ctx.obs.motionEma !== null ? ctx.obs.motionEma : ctx.obs.motion) || 0;
                    const dupP = Boolean(hasRfdP && rfdP < 0.50);
                    const burstP = Boolean(!prePrIndoorZero && hasRfdP && rfdP >= 1.5 && motP >= 2.5 && (!hasMmP || mmP >= 1.5));
                    if (burstP && !fwdPrevWasBurst) fwdBurstCount++;
                    fwdPrevWasBurst = burstP;
                    if (hasMmP || hasFlowP) {
                      if ((hasMmP && mmP >= 2.0 && (!hasFlowP || flowP >= 0.018)) || (hasFlowP && flowP >= 0.025) || (hasRfdP && rfdP >= 1.5 && motP >= 1.8 && !prePrIndoorZero)) {
                        fwdMoveSec += pdt;
                        if (fwdMoveSec >= 0.18 || fwdBurstCount >= 2) {
                          probeMoved = true;
                          break;
                        }
                      } else if (dupP) {
                        fwdMoveSec = Math.max(0, fwdMoveSec - 0.15 * pdt);
                      } else {
                        fwdMoveSec = Math.max(0, fwdMoveSec - 0.50 * pdt);
                      }
                    } else if (motP >= 0.85) {
                      probeMoved = true;
                      break;
                    }
                  }
                  if (!probeMoved && !abortedProbeDoorPrompt) {
                    pt = 0;
                    let revMoveSec = 0;
                    let revBurstCount = 0;
                    let revPrevWasBurst = false;
                    const revProbeSign = ((summary.searchAttempts || 0) % 2 === 0) ? 1.0 : -1.0;
                    while (pt < 1.40 && ctx.obs && ctx.obs.s1 !== "menu" && ctx.obs.s1 !== "map") {
                      if (isDoorPromptProbeNow(ctx.obs)) {
                        abortedProbeDoorPrompt = true;
                        break;
                      }
                      yield { lx: Number((0.70 * revProbeSign).toFixed(2)), ly: 0, rx: 0, ry: 0, r2: 0, l2: 0.88, buttons: [], stage: "driving", tag: "pos:seated_vehicle_probe_rev" };
                      const rdt = stepDt(ctx.obs);
                      pt += rdt;
                      if (isDoorPromptProbeNow(ctx.obs)) {
                        abortedProbeDoorPrompt = true;
                        break;
                      }
                      if (ctx.obs.s1 === "in_vehicle" && !isUncorroboratedIndoorInVehFlicker(ctx.obs)) {
                        probeMoved = true;
                        break;
                      }
                      const hasMmR = ctx.obs.minimapDiff !== undefined && ctx.obs.minimapDiff !== null && Number.isFinite(Number(ctx.obs.minimapDiff));
                      const hasFlowR = ctx.obs.flowMagMean !== undefined && ctx.obs.flowMagMean !== null && Number.isFinite(Number(ctx.obs.flowMagMean));
                      const hasRfdR = ctx.obs.rawFrameDiff !== undefined && ctx.obs.rawFrameDiff !== null && Number.isFinite(Number(ctx.obs.rawFrameDiff));
                      const mmR = hasMmR ? Number(ctx.obs.minimapDiff) : null;
                      const flowR = hasFlowR ? Number(ctx.obs.flowMagMean) : null;
                      const rfdR = hasRfdR ? Number(ctx.obs.rawFrameDiff) : null;
                      const motR = Number(ctx.obs.motionEma !== undefined && ctx.obs.motionEma !== null ? ctx.obs.motionEma : ctx.obs.motion) || 0;
                      const dupR = Boolean(hasRfdR && rfdR < 0.50);
                      const burstR = Boolean(!prePrIndoorZero && hasRfdR && rfdR >= 1.5 && motR >= 2.5 && (!hasMmR || mmR >= 1.5));
                      if (burstR && !revPrevWasBurst) revBurstCount++;
                      revPrevWasBurst = burstR;
                      if (hasMmR || hasFlowR) {
                        if ((hasMmR && mmR >= 2.0 && (!hasFlowR || flowR >= 0.018)) || (hasFlowR && flowR >= 0.025) || (hasRfdR && rfdR >= 1.5 && motR >= 1.8 && !prePrIndoorZero)) {
                          revMoveSec += rdt;
                          if (revMoveSec >= 0.16 || revBurstCount >= 2) {
                            probeMoved = true;
                            break;
                          }
                        } else if (dupR) {
                          revMoveSec = Math.max(0, revMoveSec - 0.15 * rdt);
                        } else {
                          revMoveSec = Math.max(0, revMoveSec - 0.50 * rdt);
                        }
                      } else if (motR >= 0.65) {
                        probeMoved = true;
                        break;
                      }
                    }
                  }
                  if (probeMoved) {
                    summary.alreadyInVehicle = true;
                    causalVehicleLatched = true;
                    globalThis.__POST_SWIM_INLAND_SPRINT_SEC__ = 0;
                    globalThis.__POST_SWIM_WATERFRONT_GUARD_SEC__ = 0;
                    globalThis.__POST_SWIM_INLAND_HOLD_TOTAL_SEC__ = 0;
                    globalThis.__POST_SWIM_CAM_TURN_LEFT_SEC__ = 0;
                    globalThis.__MARINA_PIER_STALL_SEC__ = 0;
                    globalThis.__MARINA_PIER_CAM_TURN_LEFT_SEC__ = 0;
                    globalThis.__MARINA_PIER_VAULT_LEFT_SEC__ = 0;
                    globalThis.__MARINA_PIER_DETOUR_LEFT_SEC__ = 0;
                    globalThis.__MARINA_PIER_RECENT_SEC__ = 0;
                    globalThis.__FSM_SEATED_FROZEN_WALK_SEC__ = 0;
                    globalThis.__SWIM_REENTRY_STREAK__ = 0;
                    globalThis.__SWIM_REENTRY_WINDOW_SEC__ = 0;
                    globalThis.__SEAWALL_PARALLEL_SWEEPS__ = 0;
                    break;
                  }
                  // Still zero motion -> dismiss any accidental smartphone/overlay with 1 safe circle tap,
                  // then tap K6-clean `triangle` ONLY when NOT on a seawall ladder/pier (`wL>=0.40 && wR>=0.40`, Pit Stop 125 #996)!
                  const mgTri1 = (ctx.obs && ctx.obs.minimapGeo && typeof ctx.obs.minimapGeo === "object") ? ctx.obs.minimapGeo : null;
                  const S_tri1 = globalThis.__FSM_SURVIVAL_SF__;
                  const swimOcrTri1 = Boolean(S_tri1 && typeof S_tri1.detectSwimOcrPrompt === "function" && S_tri1.detectSwimOcrPrompt(ctx.obs));
                  const vetoTriOnWaterfront1 = Boolean(
                    ctx.obs && ctx.obs.s1 === "on_foot" && mgTri1 &&
                    (Number(mgTri1.waterLeft) || 0) >= 0.40 && (Number(mgTri1.waterRight) || 0) >= 0.40
                  );
                  if (swimOcrTri1) {
                    continue;
                  }
                  if (vetoTriOnWaterfront1) {
                    const fTri1 = Number(globalThis.__SEAWALL_LADDER_UP_FAILS__) || 0;
                    const swTri1 = Number(globalThis.__SEAWALL_PARALLEL_SWEEPS__) || 0;
                    if (fTri1 === 0) {
                      let lt1 = 0;
                      while (lt1 < 4.0 && ctx.obs && ctx.obs.s1 === "on_foot") {
                        if (S_tri1 && typeof S_tri1.detectSwimOcrPrompt === "function" && S_tri1.detectSwimOcrPrompt(ctx.obs)) break;
                        yield { lx: 0, ly: -0.95, rx: 0, ry: 0, r2: 0, l2: 0, buttons: [], stage: "on_foot", tag: "pos:swim_to_shore_seawall_ladder_climb_up" };
                        lt1 += stepDt(ctx.obs);
                      }
                      if (lt1 >= 3.8) {
                        const blk1 = inspectSeawallWaterBlock(ctx.obs);
                        if (blk1.stillWaterW || blk1.bevWallW || (Number(ctx.obs && ctx.obs.roadFrac) || 0) < 0.05) {
                          globalThis.__SEAWALL_LADDER_UP_FAILS__ = fTri1 + 1;
                        }
                      }
                    } else if (fTri1 >= 2 || swTri1 >= 2) {
                      const pSign1R = (Number(mgTri1.waterLeft) || 0) >= (Number(mgTri1.waterRight) || 0) ? -1.0 : 1.0;
                      globalThis.__SWIM_REV180_TURN_SIGN__ = pSign1R;
                      globalThis.__SWIM_REV180_PHASEA_SEC__ = 3.0;
                      globalThis.__SWIM_REV180_LEFT_SEC__ = 10.0;
                      let rt1 = 0;
                      while (rt1 < 6.0 && ctx.obs && ctx.obs.s1 === "on_foot") {
                        if (S_tri1 && typeof S_tri1.detectSwimOcrPrompt === "function" && S_tri1.detectSwimOcrPrompt(ctx.obs)) break;
                        const inA1 = rt1 < 3.0;
                        yield { lx: pSign1R * (inA1 ? 0.35 : 0.18), ly: inA1 ? 1.0 : -1.0, rx: inA1 ? pSign1R * 0.42 : 0, ry: 0, r2: 0, l2: 0, buttons: (!inA1 && (rt1 % 0.36) < 0.16) ? ["cross"] : [], stage: "on_foot", tag: "pos:swim_to_shore_reverse_180" };
                        rt1 += stepDt(ctx.obs);
                      }
                      globalThis.__SEAWALL_LADDER_UP_FAILS__ = 0;
                      globalThis.__SEAWALL_PARALLEL_SWEEPS__ = 0;
                    } else {
                      // v184 + v212 Fix 2B: Failed 1 full 4.0s ladder climb -> pivot 90° parallel 7.5s with rhythmic cross stroke!
                      const pPh1 = Number(globalThis.__SWIM_SEAWALL_SWEEP_PHASE__) || 0;
                      globalThis.__SWIM_SEAWALL_SWEEP_PHASE__ = (pPh1 + 1) % 2;
                      const pSign1 = (pPh1 % 2 === 0)
                        ? ((Number(mgTri1.waterLeft) || 0) >= (Number(mgTri1.waterRight) || 0) ? -1.0 : 1.0)
                        : ((Number(mgTri1.waterLeft) || 0) >= (Number(mgTri1.waterRight) || 0) ? 1.0 : -1.0);
                      let pt1 = 0;
                      while (pt1 < 7.5 && ctx.obs && ctx.obs.s1 === "on_foot") {
                        if (S_tri1 && typeof S_tri1.detectSwimOcrPrompt === "function" && S_tri1.detectSwimOcrPrompt(ctx.obs)) break;
                        const turn1 = pt1 < 1.8;
                        yield { lx: turn1 ? pSign1 * 0.75 : 0, ly: turn1 ? -0.55 : -0.90, rx: turn1 ? pSign1 * 0.42 : 0, ry: 0, r2: 0, l2: 0, buttons: (!turn1 && (pt1 % 0.36) < 0.16) ? ["cross"] : [], stage: "on_foot", tag: "pos:swim_to_shore_wall_follow" };
                        pt1 += stepDt(ctx.obs);
                      }
                      if (pt1 >= 7.2) {
                        const nextSw1 = swTri1 + 1;
                        globalThis.__SEAWALL_PARALLEL_SWEEPS__ = nextSw1;
                        if (nextSw1 < 2) globalThis.__SEAWALL_LADDER_UP_FAILS__ = 0;
                      }
                    }
                    continue;
                  }
                  yield { lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0, buttons: ["circle"], stage: "sell_car_menu", tag: "pos:dismiss_phone_overlay" };
                  yield { lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0, buttons: [], stage: "on_foot", tag: "pos:dismiss_phone_wait" };
                  if (canFireFlippedCarTriMission(ctx.obs)) {
                    let ft = 0;
                    while (ft < 0.35 && ctx.obs && canFireFlippedCarTriMission(ctx.obs)) {
                      yield { lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0, buttons: ["triangle"], stage: "door_prompt_triangle", tag: "pos:escape_flipped_car_tri" };
                      ft += stepDt(ctx.obs);
                    }
                    let fw = 0;
                    while (fw < 1.0 && ctx.obs && ctx.obs.s1 !== "menu" && ctx.obs.s1 !== "map") {
                      yield { lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0, buttons: [], stage: "on_foot", tag: "pos:escape_flipped_car_wait" };
                      fw += stepDt(ctx.obs);
                    }
                  }
                  continue;
                }
                if (lockRes && lockRes.ok) {
                  consecutiveApproachTimeouts = 0;
                  railingUturnCount = 0;
                  summary.lastCarSpotReason = (lockRes.trackedTarget && lockRes.trackedTarget.source) || "lock_and_approach";
                  summary.lastNearDoorReason = lockRes.reason || "target_docked";
                } else if (lockRes && (lockRes.reason === "approach_timeout" || lockRes.reason === "acquire_timeout" || lockRes.reason === "railing_trap_escaped")) {
                  consecutiveApproachTimeouts++;
                  const turnSign = (consecutiveApproachTimeouts % 2 === 1) ? 1.0 : -1.0;
                  if (consecutiveApproachTimeouts === 1 && lockRes.reason !== "railing_trap_escaped") {
                    // Pit Stop 107b (#930 Direct User Teaching): Vault/Jump via ✕ (`cross`, 0.22s, ly=-0.95) over waist-high railing/planter!
                    let ut = 0;
                    while (ut < 0.22 && ctx.obs.s1 !== "menu") {
                      yield { lx: 0, ly: -0.95, rx: 0, ry: 0, r2: 0, l2: 0, buttons: ["cross"], stage: "on_foot", tag: "pos:lock_vault_railing_cross" };
                      ut += stepDt(ctx.obs);
                    }
                    ut = 0;
                    while (ut < 0.70 && ctx.obs.s1 !== "menu") {
                      yield { lx: 0, ly: -0.95, rx: 0, ry: 0, r2: 0, l2: 0, buttons: ut < 0.22 ? ["cross"] : [], stage: "on_foot", tag: "pos:lock_vault_railing_step" };
                      ut += stepDt(ctx.obs);
                    }
                  } else {
                    // Pit Stop 45 (#661 e45_end_frame.jpg): Dry-Street Guardrail Vault!
                    // When `railing_uturn_escape` has fired >= 2 times (note: `railing_trap_escaped` already executed
                    // one `railing_uturn_escape` inside `skill_lock_and_approach`!) on a sunny dry downtown sidewalk
                    // separated from busy traffic by a waist-high guardrail (`maxRoad9 >= 0.15 && vehFrac >= 0.04 && !isInWaterNow`),
                    // execute a K6-clean forward jog -> `square` (0.16s) vault -> sprint onto the asphalt avenue!
                    railingUturnCount += (lockRes.reason === "railing_trap_escaped") ? 2 : 1;
                    const obsV = ctx.obs || {};
                    const S_v = globalThis.__FSM_SURVIVAL_SF__;
                    const inWaterV = Boolean(
                      obsV.s1 === "in_water" ||
                      (Array.isArray(obsV.s1ActiveStates) && obsV.s1ActiveStates.indexOf("is_in_water") >= 0) ||
                      (S_v && typeof S_v.isInWaterNow === "function" && S_v.isInWaterNow(obsV, ctx))
                    );
                    let maxRoad9V = 0.0;
                    let bestRoadIdxV = 4;
                    if (Array.isArray(obsV.corridorRoad9) && obsV.corridorRoad9.length === 9) {
                      let nonDefR9 = false;
                      for (let ri = 0; ri < 9; ri++) {
                        const rv = Number(obsV.corridorRoad9[ri]);
                        if (Number.isFinite(rv) && Math.abs(rv - 0.50) > 1e-6) nonDefR9 = true;
                      }
                      if (nonDefR9) {
                        for (let ri = 0; ri < 9; ri++) {
                          const rv = Number(obsV.corridorRoad9[ri]);
                          if (Number.isFinite(rv) && rv > maxRoad9V) {
                            maxRoad9V = rv;
                            bestRoadIdxV = ri;
                          }
                        }
                      }
                    }
                    // v165-pit193 (#1322 E193 c01..c04 purple LOMBIKE e-scooter 3-min trap):
                    // Riding an electric scooter / bicycle reads `s1="on_foot"` with `motion >= 1.2` (handlebar/camera rock!)
                    // while `minimapDiff < 0.6` (or `< 0.8` on `railingUturnCount >= 2`) & open `uC >= 0.45` — `ly`/`cross`
                    // NEVER dismount; ONLY K6-clean `triangle` dismounts! Fire `pos:escape_flipped_car_tri` + settle
                    // BEFORE `canDryStreetVault` / `railing_uturn_escape` (strictly preserving seawall ladder veto!).
                    const mgTri2 = (obsV.minimapGeo && typeof obsV.minimapGeo === "object") ? obsV.minimapGeo : null;
                    const vetoTriOnWaterfront2 = Boolean(
                      obsV.s1 === "on_foot" && mgTri2 &&
                      (Number(mgTri2.waterLeft) || 0) >= 0.40 && (Number(mgTri2.waterRight) || 0) >= 0.40
                    );
                    const hasMmV = obsV.minimapDiff !== undefined && obsV.minimapDiff !== null && Number.isFinite(Number(obsV.minimapDiff));
                    const mmV = hasMmV ? Number(obsV.minimapDiff) : 99.0;
                    const uCV = (Array.isArray(obsV.upperHoodLCR) && obsV.upperHoodLCR.length >= 2 && Number.isFinite(Number(obsV.upperHoodLCR[1])))
                      ? Number(obsV.upperHoodLCR[1])
                      : 0.85;
                    const mmZeroMountedScooter = Boolean(
                      !inWaterV &&
                      !vetoTriOnWaterfront2 &&
                      canFireFlippedCarTriMission(obsV) &&
                      hasMmV &&
                      uCV >= 0.45 &&
                      (mmV < 0.6 || (railingUturnCount >= 2 && mmV < 0.8))
                    );
                    let didTriDismountV = false;
                    if (mmZeroMountedScooter) {
                      didTriDismountV = true;
                      let ftSc = 0;
                      while (ftSc < 0.35 && ctx.obs && ctx.obs.s1 !== "menu" && ctx.obs.s1 !== "map") {
                        yield { lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0, buttons: ["triangle"], stage: "door_prompt_triangle", tag: "pos:escape_flipped_car_tri" };
                        ftSc += stepDt(ctx.obs);
                      }
                      let fwSc = 0;
                      while (fwSc < 1.0 && ctx.obs && ctx.obs.s1 !== "menu" && ctx.obs.s1 !== "map") {
                        yield { lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0, buttons: [], stage: "on_foot", tag: "pos:escape_flipped_car_wait" };
                        fwSc += stepDt(ctx.obs);
                      }
                    }
                    const sirenAll3V = Boolean(
                      mgTri2 &&
                      (Number(mgTri2.waterAhead) || 0) >= 0.85 &&
                      (Number(mgTri2.waterLeft) || 0) >= 0.85 &&
                      (Number(mgTri2.waterRight) || 0) >= 0.85 &&
                      (Number(obsV.waterFrac) || 0) < 0.08
                    );
                    const mgWaterCliffVaultVeto = Boolean(
                      mgTri2 &&
                      !sirenAll3V &&
                      (Number(mgTri2.landConf) || 0) >= 0.25 &&
                      ((Number(mgTri2.waterAhead) || 0) >= 0.25 || (Number(mgTri2.waterLeft) || 0) >= 0.45 || (Number(mgTri2.waterRight) || 0) >= 0.45)
                    );
                    const mzVaultChkDry = globalThis.__FSM_MOUSE_MAZE__;
                    const bevVaultSafeDry = !(mzVaultChkDry && typeof mzVaultChkDry.canSafelyVaultFence === "function") || mzVaultChkDry.canSafelyVaultFence(obsV);
                    const canDryStreetVault = Boolean(
                      railingUturnCount >= 2 &&
                      !inWaterV &&
                      !mgWaterCliffVaultVeto &&
                      bevVaultSafeDry &&
                      maxRoad9V >= 0.15 &&
                      (Number(obsV.vehFrac) || 0) >= 0.04
                    );
                    if (canDryStreetVault) {
                      railingUturnCount = 0;
                      const CORR_X_V = [-0.88, -0.66, -0.44, -0.22, 0.0, 0.22, 0.44, 0.66, 0.88];
                      const roadLxV = Math.max(-0.75, Math.min(0.75, CORR_X_V[bestRoadIdxV] * 0.85));
                      let vt = 0;
                      while (vt < 0.25 && ctx.obs && ctx.obs.s1 !== "menu" && ctx.obs.s1 !== "map") {
                        yield { lx: roadLxV, ly: -1.0, rx: 0, ry: 0, r2: 0, l2: 0, buttons: [], stage: "on_foot", tag: "pos:dry_street_guardrail_vault" };
                        vt += stepDt(ctx.obs);
                      }
                      vt = 0;
                      while (vt < 0.22 && ctx.obs && ctx.obs.s1 !== "menu" && ctx.obs.s1 !== "map") {
                        yield { lx: roadLxV * 0.5, ly: -0.95, rx: 0, ry: 0, r2: 0, l2: 0, buttons: ["cross"], stage: "on_foot", tag: "pos:dry_street_guardrail_vault" };
                        vt += stepDt(ctx.obs);
                      }
                      vt = 0;
                      while (vt < 0.85 && ctx.obs && ctx.obs.s1 !== "menu" && ctx.obs.s1 !== "map") {
                        yield { lx: roadLxV * 0.5, ly: -1.0, rx: 0, ry: 0, r2: 0, l2: 0, buttons: ["cross"], stage: "on_foot", tag: "pos:dry_street_guardrail_vault" };
                        vt += stepDt(ctx.obs);
                      }
                    } else {
                      // Timeout >= 2 (or railing_trap_escaped): if completely motionless (< 1.2) and NOT on a seawall ladder/pier
                      // (`wL >= 0.40 && wR >= 0.40`, Pit Stop 125 #996), first tap K6-clean `triangle` to crawl out of a flipped car!
                      const swimOcrTri2 = Boolean(S_v && typeof S_v.detectSwimOcrPrompt === "function" && S_v.detectSwimOcrPrompt(ctx.obs));
                      if (swimOcrTri2) {
                        // Still swimming (`潛水 R1` onscreen!) — let swim_to_shore_sf handle immediately!
                      } else if (vetoTriOnWaterfront2 && (Number(mgTri2.waterAhead) || 0) <= 0.05 && (Number(mgTri2.landConf) || 0) >= 0.80 && Math.abs(Number(mgTri2.landBearing) || 0) <= 0.35) {
                        const fTri2 = Number(globalThis.__SEAWALL_LADDER_UP_FAILS__) || 0;
                        const swTri2 = Number(globalThis.__SEAWALL_PARALLEL_SWEEPS__) || 0;
                        if (fTri2 === 0) {
                          let lt2 = 0;
                          while (lt2 < 4.0 && ctx.obs && ctx.obs.s1 === "on_foot") {
                            if (S_v && typeof S_v.detectSwimOcrPrompt === "function" && S_v.detectSwimOcrPrompt(ctx.obs)) break;
                            yield { lx: 0, ly: -0.95, rx: 0, ry: 0, r2: 0, l2: 0, buttons: [], stage: "on_foot", tag: "pos:swim_to_shore_seawall_ladder_climb_up" };
                            lt2 += stepDt(ctx.obs);
                          }
                          if (lt2 >= 3.8) {
                            const blk2 = inspectSeawallWaterBlock(ctx.obs);
                            if (blk2.stillWaterW || blk2.bevWallW || (Number(ctx.obs && ctx.obs.roadFrac) || 0) < 0.05) {
                              globalThis.__SEAWALL_LADDER_UP_FAILS__ = fTri2 + 1;
                            }
                          }
                        } else if (fTri2 >= 2 || swTri2 >= 2) {
                          const pSign2R = (Number(mgTri2.waterLeft) || 0) >= (Number(mgTri2.waterRight) || 0) ? -1.0 : 1.0;
                          globalThis.__SWIM_REV180_TURN_SIGN__ = pSign2R;
                          globalThis.__SWIM_REV180_PHASEA_SEC__ = 3.0;
                          globalThis.__SWIM_REV180_LEFT_SEC__ = 10.0;
                          let rt2 = 0;
                          while (rt2 < 6.0 && ctx.obs && ctx.obs.s1 === "on_foot") {
                            if (S_v && typeof S_v.detectSwimOcrPrompt === "function" && S_v.detectSwimOcrPrompt(ctx.obs)) break;
                            const inA2 = rt2 < 3.0;
                            yield { lx: pSign2R * (inA2 ? 0.35 : 0.18), ly: inA2 ? 1.0 : -1.0, rx: inA2 ? pSign2R * 0.42 : 0, ry: 0, r2: 0, l2: 0, buttons: (!inA2 && (rt2 % 0.36) < 0.16) ? ["cross"] : [], stage: "on_foot", tag: "pos:swim_to_shore_reverse_180" };
                            rt2 += stepDt(ctx.obs);
                          }
                          globalThis.__SEAWALL_LADDER_UP_FAILS__ = 0;
                          globalThis.__SEAWALL_PARALLEL_SWEEPS__ = 0;
                        } else {
                          const pPh2 = Number(globalThis.__SWIM_SEAWALL_SWEEP_PHASE__) || 0;
                          globalThis.__SWIM_SEAWALL_SWEEP_PHASE__ = (pPh2 + 1) % 2;
                          const pSign2 = (pPh2 % 2 === 0)
                            ? ((Number(mgTri2.waterLeft) || 0) >= (Number(mgTri2.waterRight) || 0) ? -1.0 : 1.0)
                            : ((Number(mgTri2.waterLeft) || 0) >= (Number(mgTri2.waterRight) || 0) ? 1.0 : -1.0);
                          let pt2 = 0;
                          while (pt2 < 7.5 && ctx.obs && ctx.obs.s1 === "on_foot") {
                            if (S_v && typeof S_v.detectSwimOcrPrompt === "function" && S_v.detectSwimOcrPrompt(ctx.obs)) break;
                            const turn2 = pt2 < 1.8;
                            yield { lx: turn2 ? pSign2 * 0.75 : 0, ly: turn2 ? -0.55 : -0.90, rx: turn2 ? pSign2 * 0.42 : 0, ry: 0, r2: 0, l2: 0, buttons: (!turn2 && (pt2 % 0.36) < 0.16) ? ["cross"] : [], stage: "on_foot", tag: "pos:swim_to_shore_wall_follow" };
                            pt2 += stepDt(ctx.obs);
                          }
                          if (pt2 >= 7.2) {
                            const nextSw2 = swTri2 + 1;
                            globalThis.__SEAWALL_PARALLEL_SWEEPS__ = nextSw2;
                            if (nextSw2 < 2) globalThis.__SEAWALL_LADDER_UP_FAILS__ = 0;
                          }
                        }
                      } else {
                        if (!didTriDismountV && !vetoTriOnWaterfront2 && canFireFlippedCarTriMission(ctx.obs) && Number((ctx.obs && ctx.obs.motion) || 0) < 1.2) {
                          let ft2 = 0;
                          while (ft2 < 0.35 && ctx.obs && ctx.obs.s1 !== "menu" && ctx.obs.s1 !== "map") {
                            yield { lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0, buttons: ["triangle"], stage: "door_prompt_triangle", tag: "pos:escape_flipped_car_tri" };
                            ft2 += stepDt(ctx.obs);
                          }
                          let fw2 = 0;
                          while (fw2 < 1.0 && ctx.obs && ctx.obs.s1 !== "menu" && ctx.obs.s1 !== "map") {
                            yield { lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0, buttons: [], stage: "on_foot", tag: "pos:escape_flipped_car_wait" };
                            fw2 += stepDt(ctx.obs);
                          }
                        }
                        // v202 Change 2a (E238/E239/E240 `railing_uturn_escape` self-fighting `rx=+0.45` & blind 3.5s spin cure!):
                        // 1) Fix hardcoded `rx: 0.45` -> `0.45 * turnSign` so left-stick and camera ALWAYS turn coherently!
                        // 2) Cap blind turn at `2.0s` (~160-180° instead of 3.50s full circle!) AND early-exit at `>= 0.70s`
                        //    the instant open street (`minimapGeo.roadAhead >= 0.15 && waterAhead < 0.20` or `maxRoad9 >= 0.25`)
                        //    aligns ahead with clear `uC >= 0.45`!
                        let ut = 0;
                        while (ut < 2.00 && ctx.obs && ctx.obs.s1 !== "menu") {
                          // v208 (#1950 E254/E256): NEVER walk full backward (`ly=1.0`) off a canal/marina pier rim during `railing_uturn_escape`!
                          const mgRu0 = (ctx.obs && ctx.obs.minimapGeo && typeof ctx.obs.minimapGeo === "object") ? ctx.obs.minimapGeo : null;
                          const ruConf0 = mgRu0 ? (Number(mgRu0.landConf) || 0) : 0;
                          const ruWA0 = mgRu0 ? (Number(mgRu0.waterAhead) || 0) : 0;
                          const ruWL0 = mgRu0 ? (Number(mgRu0.waterLeft) || 0) : 0;
                          const ruWR0 = mgRu0 ? (Number(mgRu0.waterRight) || 0) : 0;
                          const ruLB0 = (mgRu0 && Number.isFinite(Number(mgRu0.landBearing))) ? Number(mgRu0.landBearing) : 0;
                          const ruSiren3 = Boolean(ruWA0 >= 0.85 && ruWL0 >= 0.85 && ruWR0 >= 0.85 && (Number(ctx.obs && ctx.obs.waterFrac) || 0) < 0.08);
                          const ruNearWater = Boolean(ruConf0 >= 0.30 && !ruSiren3 && (ruWA0 >= 0.15 || ruWL0 >= 0.25 || ruWR0 >= 0.25));
                          const effRuSign = ruNearWater
                            ? (Math.abs(ruLB0) >= 0.15 ? (ruLB0 >= 0 ? 1.0 : -1.0) : (ruWL0 >= ruWR0 ? 1.0 : -1.0))
                            : turnSign;
                          yield { lx: Number((0.85 * effRuSign).toFixed(2)), ly: ruNearWater ? 0.0 : 1.0, rx: Number((0.45 * effRuSign).toFixed(2)), ry: 0, r2: 0, l2: 0, buttons: [], stage: "on_foot", tag: "pos:railing_uturn_escape" };
                          ut += stepDt(ctx.obs);
                          if ((ut + 1e-6) >= 0.70 && ctx.obs) {
                            const mgRu = (ctx.obs.minimapGeo && typeof ctx.obs.minimapGeo === "object") ? ctx.obs.minimapGeo : null;
                            const hRu = Array.isArray(ctx.obs.upperHoodLCR) && ctx.obs.upperHoodLCR.length >= 3 ? ctx.obs.upperHoodLCR : [0.85, 0.85, 0.85];
                            const r9Ru = Array.isArray(ctx.obs.corridorRoad9) && ctx.obs.corridorRoad9.length === 9 ? ctx.obs.corridorRoad9 : null;
                            let maxR9Ru = 0.0;
                            if (r9Ru) {
                              let nonDefRu = false;
                              for (let ri = 0; ri < 9; ri++) {
                                const rv = Number(r9Ru[ri]);
                                if (Number.isFinite(rv) && Math.abs(rv - 0.50) > 1e-6) nonDefRu = true;
                              }
                              if (nonDefRu) {
                                for (let ri = 0; ri < 9; ri++) {
                                  const rv = Number(r9Ru[ri]) || 0.0;
                                  if (rv > maxR9Ru) maxR9Ru = rv;
                                }
                              }
                            }
                            const clearAheadRu = Number(hRu[1]) >= 0.45;
                            const geoRoadExitRu = Boolean(mgRu && (Number(mgRu.landConf) || 0) >= 0.35 && (Number(mgRu.roadAhead) || 0) >= 0.15 && (Number(mgRu.waterAhead) || 0) < 0.20);
                            if (clearAheadRu && (geoRoadExitRu || maxR9Ru >= 0.25)) break;
                          }
                        }
                      }
                    }
                  }
                }
                if (lockRes && lockRes.reason !== "already_in_vehicle") {
                  sawOnFootThisSearch = true;
                }
                const dockedOnFootAtDoor = Boolean(
                  lockRes && lockRes.ok && lockRes.reason !== "already_in_vehicle" && (
                    ctx.obs.s1 === "on_foot" ||
                    lockRes.reason === "target_docked"
                  )
                );
                if (!dockedOnFootAtDoor && confirmedInVehicleDuringSearch(ctx.obs, 0)) {
                  summary.alreadyInVehicle = true;
                  break;
                }
                if (ctx.obs.s1 === "menu" && !isFalseMenuLiveDriveMission(ctx.obs)) break;
                summary.approached = Boolean(lockRes && lockRes.ok);
              } else {
              // Stage 1a: scan_for_car
              const shouldScanThisAttempt =
                scanCap > 0 &&
                (summary.searchAttempts > 1 ||
                  o.scanOnFirstAttempt === true ||
                  (o.scanOnFirstAttempt !== false &&
                    (hasExplicitVehicleObs(ctx.obs) || c.scanSec !== undefined)));
              if (shouldScanThisAttempt) {
                let scanElapsed = 0;
                const panSign = initialScanSign * (summary.searchAttempts % 2 === 1 ? 1 : -1);
                const baseScanLy = o.scanGentleWalk ? -Math.abs(Number(o.scanWalkLy) || 0.25) : 0;

                while (scanElapsed < scanCap && !confirmedInVehicleDuringSearch(ctx.obs, 0) && ctx.obs.s1 !== "menu") {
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
                    const scanLy = isCenterBlockedOnFoot(ctx.obs, o.onFootBlockThresh) ? 0 : baseScanLy;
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
                  const sdt = stepDt(ctx.obs);
                  scanElapsed += sdt;
                  if (confirmedInVehicleDuringSearch(ctx.obs, sdt)) break;
                }
              }

              // If S1 resolved to in_vehicle mid-scan (e.g. cold-boot unknown -> in_vehicle), jump straight to driving!
              if (confirmedInVehicleDuringSearch(ctx.obs, 0)) {
                summary.alreadyInVehicle = true;
                break;
              }
              if (ctx.obs.s1 === "menu" && !isFalseMenuLiveDriveMission(ctx.obs)) break;

              // Stage 1b: move_to_car (corridor-guided asphalt walk + obstacle/bush pivot + vehicle box servo)
              const liveOvMove = getLiveMissionParams();
              const effMoveCap = (liveOvMove && liveOvMove.moveToCarMaxSec !== undefined && Number.isFinite(Number(liveOvMove.moveToCarMaxSec)))
                ? Math.min(Math.max(Number(liveOvMove.moveToCarMaxSec), 0.5), 24.0)
                : moveCap;
              let moveSlicesDone = 0;
              while (moveSlicesDone < 2 && !confirmedInVehicleDuringSearch(ctx.obs, 0) && ctx.obs.s1 !== "menu") {
                moveSlicesDone++;
                let moveElapsed = 0;
                let mlDoorStreak = 0;
                const pivotSign = summary.searchAttempts % 2 === 1 ? 1 : -1;
                const oMove = (liveOvMove && liveOvMove.approachSec !== undefined && Number.isFinite(Number(liveOvMove.approachSec)))
                  ? Object.assign({}, o, { approachSec: Number(liveOvMove.approachSec) })
                  : o;
                while (moveElapsed < effMoveCap && !confirmedInVehicleDuringSearch(ctx.obs, 0) && ctx.obs.s1 !== "menu") {
                  if (!globalShadow && isTopdownHotwireActive(ctx)) break;
                  mlDoorStreak = mlHasDoorButton(ctx.obs) ? (mlDoorStreak + 1) : 0;
                  const near = nearDoorReason(ctx.obs, ctx, oMove, moveElapsed, mlDoorStreak);
                  if (near) {
                    summary.lastNearDoorReason = near;
                    break;
                  }
                  let act;
                  if (globalShadow) {
                    act = copyMlAct(ctx.obs.mlAct, {
                      tag: "neg:neural_passthrough",
                      allowUnmaskedNegSample: true,
                    });
                  } else {
                    act = {
                      lx: 0,
                      ly: 0,
                      rx: 0,
                      ry: 0,
                      r2: 0,
                      l2: 0,
                      buttons: [],
                      stage: "on_foot",
                      tag: "mission_move_to_car",
                    };
                    const vehDet = findVehicleDetection(ctx.obs);
                    const C = globalThis.__FSM_DRIVING_CORE__;
                    const uCNow = (Array.isArray(ctx.obs.upperHoodLCR) && ctx.obs.upperHoodLCR.length >= 2)
                      ? Number(ctx.obs.upperHoodLCR[1])
                      : 0.85;
                    const hasCorridorNow = hasOnFootCorridorObs(ctx.obs);
                    const fastWalkLy = (hasCorridorNow && uCNow >= 0.45) ? -0.95 : -0.65;
                    if (vehDet && vehDet.cx !== null) {
                      const errX = vehDet.cx - 0.5;
                      const steer = errX * (Number(o.steerGain) || 1.8);
                      act.lx = Math.max(-0.85, Math.min(0.85, steer));
                      const targetLy = (hasCorridorNow && vehDet.area < 0.06 && uCNow >= 0.45) ? -0.95 : -0.65;
                      act.ly = targetLy;
                      if (Math.abs(errX) > 0.28 && uCNow >= 0.45) {
                        act.rx = Math.max(-0.20, Math.min(0.20, errX * 0.28));
                      }
                    } else if (
                      C &&
                      typeof C.computeOnFootCorridorWalk === "function" &&
                      (hasCorridorNow || isCenterBlockedOnFoot(ctx.obs, o.onFootBlockThresh))
                    ) {
                      const cw = C.computeOnFootCorridorWalk(ctx.obs, {
                        blockThresh: o.onFootBlockThresh,
                        minClearance: o.onFootBlockThresh,
                        walkLy: fastWalkLy,
                        pivotSign: pivotSign,
                      });
                      act.lx = cw.lx;
                      act.ly = cw.ly;
                      act.rx = cw.rx;
                    } else if (o.approachWalkFallback) {
                      act.ly = -0.65;
                    }
                  }
                  cycleYielded = true;
                  yield act;
                  const mdt = stepDt(ctx.obs);
                  moveElapsed += mdt;
                  if (confirmedInVehicleDuringSearch(ctx.obs, mdt)) break;
                }

                // If slice timed out while distant cars are still 15-25m ahead (vehFrac in 0.01..0.10 or small bbox < 0.035),
                // take 1 extra move_to_car slice instead of stopping in open asphalt to press triangle!
                const farDet = findVehicleDetection(ctx.obs);
                const farCarVisible = !summary.lastNearDoorReason && (
                  (ctx.obs && ctx.obs.vehFrac !== undefined && Number(ctx.obs.vehFrac) >= 0.010 && Number(ctx.obs.vehFrac) < 0.11) ||
                  (farDet && farDet.area > 0.003 && farDet.area < 0.035 && farDet.w < 0.18)
                );
                if (!farCarVisible || moveSlicesDone >= 2) {
                  break;
                }
              }

              if (confirmedInVehicleDuringSearch(ctx.obs, 0)) {
                summary.alreadyInVehicle = true;
                break;
              }
              if (ctx.obs.s1 === "menu" && !isFalseMenuLiveDriveMission(ctx.obs)) break;
              summary.approached = true;
              }
            }

            // Stage 2: steal_car (Skip empty-air / empty-brick-sidewalk lockpick freeze when live sensors show NO car!)
            // Pit Stop 33 (#599 Fix A.2 — c04 empty brick sidewalk): NEVER enter steal_car (`steal_hold_tri`) when
            // live vehicle segmentation confirms `vehFrac < 0.05 && lowerCenterVehFrac < 0.05 && qteCls !== 1`
            // without an explicit door prompt! Instead lift camera off brick sidewalk (`ry = -0.85` K6-clean) & keep searching!
            const explicitDoorPromptNow = Boolean(
              Number(ctx.obs && ctx.obs.qteCls) === 1 ||
              summary.lastNearDoorReason === "door_prompt" ||
              summary.lastNearDoorReason === "cv_door_prompt_sig" ||
              summary.lastNearDoorReason === "qte_door_prompt"
            );
            const noVehPixelsLive = Boolean(
              hasExplicitVehicleObs(ctx.obs) &&
              (Number(ctx.obs && ctx.obs.vehFrac) || 0) < 0.05 &&
              (Number(ctx.obs && ctx.obs.lowerCenterVehFrac) || 0) < 0.05
            );
            const emptyBrickGroundNoCar = Boolean(
              !globalShadow &&
              !useAssumeAtDoor &&
              hasOnFootCorridorObs(ctx.obs) &&
              noVehPixelsLive &&
              !explicitDoorPromptNow &&
              !isTopdownHotwireActive(ctx)
            );
            const indoorHardVetoSteal = Boolean(!globalShadow && !useAssumeAtDoor && (isIndoorZeroCarContext(ctx.obs) || isIndoorZeroRoadNoCarLobby(ctx.obs)));
            const emptyAirNoDoorOnLive = Boolean(
              indoorHardVetoSteal ||
              emptyBrickGroundNoCar ||
              (
                !globalShadow &&
                !useAssumeAtDoor &&
                hasOnFootCorridorObs(ctx.obs) &&
                hasExplicitVehicleObs(ctx.obs) &&
                !summary.lastNearDoorReason &&
                (Number(ctx.obs && ctx.obs.qteCls) !== 1 || noVehPixelsLive) &&
                (Number(ctx.obs && ctx.obs.lowerCenterVehFrac) || 0) < 0.14 &&
                !isTopdownHotwireActive(ctx)
              )
            );
            const postSwimInlandGuardVeto = Boolean(
              (Number(globalThis.__POST_SWIM_INLAND_SPRINT_SEC__) || 0) > 0 ||
              (Number(globalThis.__WATERFRONT_PROMENADE_ESCAPE_LEFT_SEC__) || 0) > 0 ||
              (Number(globalThis.__MARINA_PIER_RECENT_SEC__) || 0) > 0
            );
            if (emptyBrickGroundNoCar && !postSwimInlandGuardVeto && !isSwimmingWithoutCar(ctx.obs, ctx) && ctx.obs && ctx.obs.s1 === "on_foot") {
              summary.lastNearDoorReason = null;
              // Pit Stop 71 (#794 Epoch 71 c03/c04 1,782-frame top-down `relevel_horizon_jog` loop fix!):
              // 1) If a car is already right beside/under player (`vehFrac >= 0.20`), tap K6-clean △ to board & auto-reset GTA camera!
              // 2) Cap total `relevel_horizon_jog` to <= 4.0s; on repeats (`relevelHorizonTotalSec >= 1.0`), emit alternating
              //    pitch pulse (`ry = ±0.55`, K6-clean `qte_lockpick`) so both normal & inverted camera pitch axes recover!
              // 3) Once cap (>= 4.0s) reached, break away cleanly (`pos:relevel_cap_breakaway`) instead of looping into K2!
              if (relevelHorizonTotalSec >= 1.0 && (Number(ctx.obs && ctx.obs.vehFrac) || 0) >= 0.20) {
                let btri = 0;
                while (btri < 0.28 && ctx.obs && ctx.obs.s1 === "on_foot") {
                  cycleYielded = true;
                  yield { lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0, buttons: ["triangle"], stage: "door_prompt_triangle", tag: "pos:relevel_car_board_tri" };
                  const bdt = stepDt(ctx.obs);
                  btri += bdt;
                  onFootNoVehicleSec += bdt;
                }
                relevelHorizonTotalSec = 0;
              } else if (relevelHorizonTotalSec >= 4.0) {
                const brkSign = relevelAltPitchSign;
                relevelAltPitchSign = -relevelAltPitchSign;
                relevelHorizonTotalSec = 0;
                let brk = 0;
                while (brk < 1.6 && ctx.obs && ctx.obs.s1 === "on_foot") {
                  cycleYielded = true;
                  // v208 (#1950 E254 c15/c16/c18): NEVER walk backward (`ly=+0.55`) off a canal/pier rim during `relevel_cap_breakaway`!
                  const mgBk = (ctx.obs && ctx.obs.minimapGeo && typeof ctx.obs.minimapGeo === "object") ? ctx.obs.minimapGeo : null;
                  const bkConf = mgBk ? (Number(mgBk.landConf) || 0) : 0;
                  const bkWA = mgBk ? (Number(mgBk.waterAhead) || 0) : 0;
                  const bkWL = mgBk ? (Number(mgBk.waterLeft) || 0) : 0;
                  const bkWR = mgBk ? (Number(mgBk.waterRight) || 0) : 0;
                  const bkLB = (mgBk && Number.isFinite(Number(mgBk.landBearing))) ? Number(mgBk.landBearing) : 0;
                  const bkSirenAll3 = Boolean(bkWA >= 0.85 && bkWL >= 0.85 && bkWR >= 0.85 && (Number(ctx.obs && ctx.obs.waterFrac) || 0) < 0.08);
                  if (bkConf >= 0.30 && !bkSirenAll3 && (bkWA >= 0.18 || bkWL >= 0.25 || bkWR >= 0.25)) {
                    const safeBkSign = Math.abs(bkLB) >= 0.15 ? (bkLB >= 0 ? 1.0 : -1.0) : (bkWL >= bkWR ? 1.0 : -1.0);
                    yield { lx: Number((0.80 * safeBkSign).toFixed(2)), ly: 0.0, rx: Number((0.42 * safeBkSign).toFixed(2)), ry: 0, r2: 0, l2: 0, buttons: [], stage: "on_foot", tag: "pos:relevel_cap_breakaway" };
                  } else {
                    yield { lx: Number((0.80 * brkSign).toFixed(2)), ly: 0.55, rx: Number((0.42 * brkSign).toFixed(2)), ry: 0, r2: 0, l2: 0, buttons: [], stage: "on_foot", tag: "pos:relevel_cap_breakaway" };
                  }
                  const bkdt = stepDt(ctx.obs);
                  brk += bkdt;
                  onFootNoVehicleSec += bkdt;
                }
              } else {
                if (relevelHorizonTotalSec >= 1.0) {
                  let pitchRy = Number((0.38 * relevelAltPitchSign).toFixed(2));
                  relevelAltPitchSign = -relevelAltPitchSign;
                  const oAltP = ctx.obs || {};
                  const bAltP = (oAltP.bev && typeof oAltP.bev === "object")
                    ? oAltP.bev
                    : ((oAltP.bev25cm && typeof oAltP.bev25cm === "object") ? oAltP.bev25cm : null);
                  const pAltP = (bAltP && bAltP.pitchDeg !== undefined && bAltP.pitchDeg !== null && Number.isFinite(Number(bAltP.pitchDeg)))
                    ? Number(bAltP.pitchDeg) : NaN;
                  const hasCdAlt = Boolean(Array.isArray(oAltP.corridorDepth9) && oAltP.corridorDepth9.length >= 9 && Number.isFinite(Number(oAltP.corridorDepth9[4])));
                  if (
                    pitchRy < 0 && (
                      (Number(globalThis.__SKY_DOWN_NO_UP_COOLDOWN_SEC__) || 0.0) > 0.0 ||
                      (hasCdAlt && Number(oAltP.corridorDepth9[4]) < 0.15) ||
                      (Number.isFinite(pAltP) && pAltP >= -5.0)
                    )
                  ) {
                    pitchRy = Math.abs(pitchRy);
                  }
                  let pr = 0;
                  while (pr < 0.45 && ctx.obs && ctx.obs.s1 === "on_foot") {
                    cycleYielded = true;
                    yield { lx: 0, ly: 0, rx: 0, ry: pitchRy, r2: 0, l2: 0, buttons: [], stage: "qte_lockpick", tag: "pos:relevel_alt_pitch" };
                    const prdt = stepDt(ctx.obs);
                    if ((Number(globalThis.__SKY_DOWN_NO_UP_COOLDOWN_SEC__) || 0.0) > 0.0) {
                      globalThis.__SKY_DOWN_NO_UP_COOLDOWN_SEC__ = Math.max(0.0, Number(globalThis.__SKY_DOWN_NO_UP_COOLDOWN_SEC__) - prdt);
                    }
                    pr += prdt;
                    onFootNoVehicleSec += prdt;
                  }
                }
                // Pit Stop 34 (#603 Fix A) + Pit Stop 123 (#989 v116-pit123 E123 c01 seawall guard):
                // GTA native auto-horizon forward jog (`ly = -0.95`), strictly guarded against waterfront seawalls!
                let jogBrick = 0;
                while (jogBrick < 1.0 - 1e-6 && relevelHorizonTotalSec < 4.0 - 1e-6 && ctx.obs && ctx.obs.s1 === "on_foot") {
                  cycleYielded = true;
                  const C_jg = globalThis.__FSM_DRIVING_CORE__;
                  const geoJg = (C_jg && typeof C_jg.readMinimapGeoShield === "function") ? C_jg.readMinimapGeoShield(ctx.obs) : null;
                  if (geoJg && (geoJg.cliffActive || geoJg.waterAhead >= 0.20 || geoJg.waterLeft >= 0.40 || geoJg.waterRight >= 0.40)) {
                    yield { lx: geoJg.cliffLx, ly: Math.max(0.0, geoJg.cliffLy), rx: geoJg.cliffRx, ry: 0, r2: 0, l2: 0, buttons: [], stage: "on_foot", tag: "pos:relevel_horizon_jog" };
                  } else {
                    const hoodJ = Array.isArray(ctx.obs && ctx.obs.upperHoodLCR) && ctx.obs.upperHoodLCR.length >= 3
                      ? ctx.obs.upperHoodLCR : [0.85, 0.85, 0.85];
                    const jLx = Number(hoodJ[1]) < 0.30 ? (Number(hoodJ[2]) >= Number(hoodJ[0]) ? 0.55 : -0.55) : 0;
                    yield { lx: jLx, ly: -0.95, rx: 0, ry: 0, r2: 0, l2: 0, buttons: [], stage: "on_foot", tag: "pos:relevel_horizon_jog" };
                  }
                  const jdt = stepDt(ctx.obs);
                  jogBrick += jdt;
                  relevelHorizonTotalSec += jdt;
                  onFootNoVehicleSec += jdt;
                }
              }
              // Pit Stop 56 (#712 Epoch 56 c05/c06 metro turnstile brick-tile plaza `3x AIR_STL` fix):
              // When still inside a zero-vehicle, zero-road brick-tile plaza (`vehFrac < 0.03 && roadFrac < 0.05
              // && maxRoad9 < 0.08`), sprint briskly out (4.5s `pos:phantom_steal_road_escape`, `cross`, K6-clean)
              // toward deepest open corridor / road asphalt instead of looping `AIR_STL` on empty tiles!
              const r9Plaza = Array.isArray(ctx.obs && ctx.obs.corridorRoad9) && ctx.obs.corridorRoad9.length >= 9
                ? ctx.obs.corridorRoad9 : null;
              let maxRPlaza = Number(ctx.obs && ctx.obs.roadFrac) || 0.0;
              if (r9Plaza) {
                for (let pi = 0; pi < 9; pi++) {
                  const rv = Number(r9Plaza[pi]) || 0.0;
                  if (rv > maxRPlaza) maxRPlaza = rv;
                }
              }
              const hasExplicitRoadFracPlaza = Boolean(
                ctx.obs &&
                ctx.obs.roadFrac !== undefined &&
                ctx.obs.roadFrac !== null &&
                Number.isFinite(Number(ctx.obs.roadFrac))
              );
              const inZeroVehTilePlaza = Boolean(
                ctx.obs &&
                ctx.obs.s1 === "on_foot" &&
                hasExplicitVehicleObs(ctx.obs) &&
                hasExplicitRoadFracPlaza &&
                (Number(ctx.obs.vehFrac) || 0) < 0.03 &&
                (Number(ctx.obs.roadFrac) || 0) < 0.05 &&
                maxRPlaza < 0.08
              );
              if (inZeroVehTilePlaza) {
                const plazaSign = (summary.searchAttempts % 2 === 0) ? 1.0 : -1.0;
                let ptEsc = 0;
                let ptSkyFixSec = 0;
                let ptSkyFixActive = false;
                while (ptEsc < 4.5 && ctx.obs && ctx.obs.s1 === "on_foot") {
                  // FSM v232c (#2864 E332 P0 #3): Pull sky-zenith camera (`physPitchDeg >= 10°` -> `< 5°` hysteresis)
                  // back to horizon via K6-clean `stage: "qte_lockpick", ry: +0.55` before continuing road escape!
                  const dtEscP = readDynTruthMission(ctx.obs);
                  const bEscP = (ctx.obs.bev && typeof ctx.obs.bev === "object") ? ctx.obs.bev : ((ctx.obs.bev25cm && typeof ctx.obs.bev25cm === "object") ? ctx.obs.bev25cm : null);
                  const pitchEsc = (dtEscP && Number.isFinite(dtEscP.physPitchDeg))
                    ? dtEscP.physPitchDeg
                    : ((bEscP && Number.isFinite(Number(bEscP.pitchDeg))) ? Number(bEscP.pitchDeg) : NaN);
                  if (Number.isFinite(pitchEsc) && pitchEsc >= 10.0) ptSkyFixActive = true;
                  else if (!Number.isFinite(pitchEsc) || pitchEsc < 5.0) ptSkyFixActive = false;
                  if (ptSkyFixActive && ptSkyFixSec < 1.20) {
                    globalThis.__SKY_DOWN_NO_UP_COOLDOWN_SEC__ = Math.max(Number(globalThis.__SKY_DOWN_NO_UP_COOLDOWN_SEC__) || 0.0, 3.0);
                    const skyEscAct = { lx: 0, ly: 0, rx: 0, ry: 0.55, r2: 0, l2: 0, buttons: [], stage: "qte_lockpick", tag: "pos:relevel_sky_camera_down" };
                    if (globalThis.__FSM_HFSM__ && typeof globalThis.__FSM_HFSM__.stamp === "function") globalThis.__FSM_HFSM__.stamp(skyEscAct, "1b");
                    cycleYielded = true;
                    yield skyEscAct;
                    const pdtS = stepDt(ctx.obs);
                    ptEsc += pdtS;
                    ptSkyFixSec += pdtS;
                    onFootNoVehicleSec += pdtS;
                    continue;
                  }
                  if ((Number(ctx.obs.vehFrac) || 0) >= 0.08 || (Number(ctx.obs.roadFrac) || 0) >= 0.18) break;
                  cycleYielded = true;
                  const d9p = Array.isArray(ctx.obs.corridorDepth9) && ctx.obs.corridorDepth9.length >= 9 ? ctx.obs.corridorDepth9 : null;
                  const r9p = Array.isArray(ctx.obs.corridorRoad9) && ctx.obs.corridorRoad9.length >= 9 ? ctx.obs.corridorRoad9 : null;
                  const hoodP = Array.isArray(ctx.obs.upperHoodLCR) && ctx.obs.upperHoodLCR.length >= 3 ? ctx.obs.upperHoodLCR : [0.85, 0.85, 0.85];
                  let pLx = 0.45 * plazaSign;
                  let pRx = 0.35 * plazaSign;
                  let pLy = -1.0;
                  if (d9p) {
                    let bestPSc = -1;
                    let bestPBi = 4;
                    for (let bi = 0; bi < 9; bi++) {
                      const dv = Number(d9p[bi]) || 0;
                      const rv = r9p ? (Number(r9p[bi]) || 0) : 0;
                      const sc = dv >= 0.30 ? (3.5 * rv + 0.8 * dv) : (dv * 0.25);
                      if (sc > bestPSc) { bestPSc = sc; bestPBi = bi; }
                    }
                    pLx = Math.max(-0.85, Math.min(0.85, (bestPBi - 4) * 0.22));
                    pRx = Math.max(-0.42, Math.min(0.42, pLx * 0.50));
                  }
                  const C_geoPl = globalThis.__FSM_DRIVING_CORE__;
                  const geoPl = (C_geoPl && typeof C_geoPl.readMinimapGeoShield === "function") ? C_geoPl.readMinimapGeoShield(ctx.obs) : null;
                  const mgPlRaw = (ctx.obs && ctx.obs.minimapGeo && typeof ctx.obs.minimapGeo === "object") ? ctx.obs.minimapGeo : null;
                  const plConf = mgPlRaw ? (Number(mgPlRaw.landConf) || 0) : 0;
                  const plWA = mgPlRaw ? (Number(mgPlRaw.waterAhead) || 0) : 0;
                  const plWL = mgPlRaw ? (Number(mgPlRaw.waterLeft) || 0) : 0;
                  const plWR = mgPlRaw ? (Number(mgPlRaw.waterRight) || 0) : 0;
                  const plLB = (mgPlRaw && Number.isFinite(Number(mgPlRaw.landBearing))) ? Number(mgPlRaw.landBearing) : 0;
                  const plSeawallGuard = Boolean(plConf >= 0.25 && (plWA >= 0.15 || (plWL + plWR) >= 0.70));
                  let pBtns = ((ptEsc % 0.36) < 0.18) ? ["cross"] : [];
                  if (geoPl && geoPl.cliffActive) {
                    pLx = geoPl.cliffLx;
                    pRx = geoPl.cliffRx;
                    pLy = geoPl.cliffLy;
                    pBtns = [];
                  } else if (plSeawallGuard) {
                    // Pit Stop 105 (#918 E105 c05) + Pit Stop 123 (#989 v116-pit123): Never sprint straight over waterfront seawall!
                    const plSafeSign = (geoPl && geoPl.safeSign) ? geoPl.safeSign : (Math.abs(plLB) >= 0.15 ? (plLB >= 0 ? 1.0 : -1.0) : (plWR >= plWL ? -1.0 : 1.0));
                    pLx = plSafeSign * 0.80;
                    pRx = plSafeSign * 0.40;
                    pLy = plWA >= 0.50 ? 0.50 : (plWA >= 0.15 ? 0.0 : -0.35);
                    pBtns = [];
                  } else if (Number(hoodP[1]) < 0.32) {
                    const openP = Number(hoodP[2]) >= Number(hoodP[0]) ? 1.0 : -1.0;
                    pLx = 0.85 * openP;
                    pRx = 0.42 * openP;
                    pLy = 0.55;
                    pBtns = [];
                  }
                  const phEscAct1 = {
                    lx: Number(pLx.toFixed(3)),
                    ly: pLy,
                    rx: Number(pRx.toFixed(3)),
                    ry: 0,
                    r2: 0,
                    l2: 0,
                    buttons: pBtns,
                    stage: "on_foot",
                    tag: "pos:phantom_steal_road_escape",
                  };
                  if (globalThis.__FSM_HFSM__ && typeof globalThis.__FSM_HFSM__.stamp === "function") {
                    globalThis.__FSM_HFSM__.stamp(phEscAct1, "3f");
                  }
                  yield phEscAct1;
                  const pdt = stepDt(ctx.obs);
                  ptEsc += pdt;
                  onFootNoVehicleSec += pdt;
                }
                // FSM v232b + FSM v232i (#2951 P1 #1B): Guarantee `>= 3` ticks & `>= 0.15s` `1b` scan after `3f` (`0` `3f->2*`)!
                armPost3f1bBarrier(3, 0.15);
              }
            }
            if (!globalShadow && isSwimmingWithoutCar(ctx.obs, ctx)) {
              causalVehicleLatched = false;
              clearDeadEngineAndEverMovedMissionGlobals();
              yield* safeCall(ctx, "swim_to_shore_sf", Object.assign({ maxDurationSec: 22.0 }, c.swim || {}));
              if (_safeCallLastYielded) cycleYielded = true;
              cycleMissedSteal = true;
              break;
            }
            const justDockedOnFoot = Boolean(summary.lastNearDoorReason === "target_docked" && ctx.obs.s1 === "on_foot");
            // Pit Stop 127 (#1004 v118-pit127 E127 c09): Veto steal_car / steal_break_window / lockpick while
            // within 12s of exiting water and clung to a seawall ladder with no real vehicle (`vehFrac<0.04 && qteCls===0`)!
            const obsStV = ctx.obs || {};
            const recentWaterVetoSteal = Number.isFinite(globalThis.__FSM_RECENT_WATER_EXIT_REMAIN_SEC__) && globalThis.__FSM_RECENT_WATER_EXIT_REMAIN_SEC__ > 0;
            const mgStV = (obsStV.minimapGeo && typeof obsStV.minimapGeo === "object") ? obsStV.minimapGeo : null;
            const hoodStV = Array.isArray(obsStV.upperHoodLCR) && obsStV.upperHoodLCR.length >= 3 ? obsStV.upperHoodLCR : [0.85, 0.85, 0.85];
            const minUStV = Math.min(Number(hoodStV[0]) || 0.85, Number(hoodStV[1]) || 0.85, Number(hoodStV[2]) || 0.85);
            const motStV = Number(obsStV.motionEma !== undefined && obsStV.motionEma !== null ? obsStV.motionEma : obsStV.motion) || 0;
            const hasFlowStV = obsStV.flowMagMean !== undefined && obsStV.flowMagMean !== null && Number.isFinite(Number(obsStV.flowMagMean));
            const flowStV = hasFlowStV ? Number(obsStV.flowMagMean) : 99;
            const lConfStV = mgStV ? (Number(mgStV.landConf) || 0) : 0;
            const S_stV = globalThis.__FSM_SURVIVAL_SF__;
            const swimOcrStV = Boolean(S_stV && typeof S_stV.detectSwimOcrPrompt === "function" && S_stV.detectSwimOcrPrompt(obsStV));
            const hasWfStV = obsStV.waterFrac !== undefined && obsStV.waterFrac !== null && Number.isFinite(Number(obsStV.waterFrac));
            const dryAsphaltWashedOutStV = Boolean(
              hasWfStV && Number(obsStV.waterFrac) < 0.02 && (Number(obsStV.roadFrac) || 0) >= 0.08
            );
            const ladderVetoStealNow = Boolean(
              !useAssumeAtDoor &&
              !swimOcrStV &&
              recentWaterVetoSteal &&
              obsStV.s1 === "on_foot" &&
              (Number(obsStV.vehFrac) || 0) < 0.04 &&
              (Number(obsStV.qteCls) || 0) === 0 && (
                (mgStV && lConfStV >= 0.30 && (Number(mgStV.waterAhead) || 0) <= 0.15 && Math.max(Number(mgStV.waterLeft) || 0, Number(mgStV.waterRight) || 0) >= 0.45 && (Number(hoodStV[1]) < 0.45 || minUStV < 0.35 || motStV < 1.2 || (hasFlowStV && flowStV < 0.025))) ||
                (lConfStV < 0.30 && !dryAsphaltWashedOutStV && ((Number(obsStV.waterFrac) || 0) >= 0.10 || Number(hoodStV[1]) < 0.45 || minUStV < 0.35) && (motStV < 1.2 || (hasFlowStV && flowStV < 0.025)))
              )
            );
            if (ladderVetoStealNow) {
              const fStV = Number(globalThis.__SEAWALL_LADDER_UP_FAILS__) || 0;
              const swStV = Number(globalThis.__SEAWALL_PARALLEL_SWEEPS__) || 0;
              if (fStV === 0) {
                let lvT = 0;
                while (lvT < 3.5 && ctx.obs && ctx.obs.s1 === "on_foot") {
                  if (S_stV && typeof S_stV.detectSwimOcrPrompt === "function" && S_stV.detectSwimOcrPrompt(ctx.obs)) break;
                  cycleYielded = true;
                  yield {
                    lx: 0, ly: -0.95, rx: 0, ry: 0, r2: 0, l2: 0,
                    buttons: [], stage: "on_foot", tag: "pos:swim_to_shore_seawall_ladder_climb_up",
                  };
                  const lvdt = stepDt(ctx.obs);
                  lvT += lvdt;
                  if (Number.isFinite(globalThis.__FSM_RECENT_WATER_EXIT_REMAIN_SEC__) && globalThis.__FSM_RECENT_WATER_EXIT_REMAIN_SEC__ > 0) {
                    globalThis.__FSM_RECENT_WATER_EXIT_REMAIN_SEC__ = Math.max(0, globalThis.__FSM_RECENT_WATER_EXIT_REMAIN_SEC__ - lvdt);
                  }
                }
                if (lvT >= 3.3) {
                  const blkV = inspectSeawallWaterBlock(ctx.obs);
                  if (blkV.stillWaterW || blkV.bevWallW || (Number(ctx.obs && ctx.obs.roadFrac) || 0) < 0.05) {
                    globalThis.__SEAWALL_LADDER_UP_FAILS__ = fStV + 1;
                  }
                }
              } else if (fStV >= 2 || swStV >= 2) {
                const wLVR = mgStV ? (Number(mgStV.waterLeft) || 0) : 0;
                const wRVR = mgStV ? (Number(mgStV.waterRight) || 0) : 0;
                const pSignVR = wLVR >= wRVR ? -1.0 : 1.0;
                globalThis.__SWIM_REV180_TURN_SIGN__ = pSignVR;
                globalThis.__SWIM_REV180_PHASEA_SEC__ = 3.0;
                globalThis.__SWIM_REV180_LEFT_SEC__ = 10.0;
                let rtV = 0;
                while (rtV < 6.0 && ctx.obs && ctx.obs.s1 === "on_foot") {
                  if (S_stV && typeof S_stV.detectSwimOcrPrompt === "function" && S_stV.detectSwimOcrPrompt(ctx.obs)) break;
                  cycleYielded = true;
                  const inAV = rtV < 3.0;
                  yield {
                    lx: pSignVR * (inAV ? 0.35 : 0.18), ly: inAV ? 1.0 : -1.0, rx: inAV ? pSignVR * 0.42 : 0, ry: 0, r2: 0, l2: 0,
                    buttons: (!inAV && (rtV % 0.36) < 0.16) ? ["cross"] : [], stage: "on_foot", tag: "pos:swim_to_shore_reverse_180",
                  };
                  const lvdtR = stepDt(ctx.obs);
                  rtV += lvdtR;
                  if (Number.isFinite(globalThis.__FSM_RECENT_WATER_EXIT_REMAIN_SEC__) && globalThis.__FSM_RECENT_WATER_EXIT_REMAIN_SEC__ > 0) {
                    globalThis.__FSM_RECENT_WATER_EXIT_REMAIN_SEC__ = Math.max(0, globalThis.__FSM_RECENT_WATER_EXIT_REMAIN_SEC__ - lvdtR);
                  }
                }
                globalThis.__SEAWALL_LADDER_UP_FAILS__ = 0;
                globalThis.__SEAWALL_PARALLEL_SWEEPS__ = 0;
              } else {
                const pPhV = Number(globalThis.__SWIM_SEAWALL_SWEEP_PHASE__) || 0;
                globalThis.__SWIM_SEAWALL_SWEEP_PHASE__ = (pPhV + 1) % 2;
                const wLV = mgStV ? (Number(mgStV.waterLeft) || 0) : 0;
                const wRV = mgStV ? (Number(mgStV.waterRight) || 0) : 0;
                const pSignV = (pPhV % 2 === 0) ? (wLV >= wRV ? -1.0 : 1.0) : (wLV >= wRV ? 1.0 : -1.0);
                let ptV = 0;
                while (ptV < 7.5 && ctx.obs && ctx.obs.s1 === "on_foot") {
                  if (S_stV && typeof S_stV.detectSwimOcrPrompt === "function" && S_stV.detectSwimOcrPrompt(ctx.obs)) break;
                  cycleYielded = true;
                  const turnV = ptV < 1.8;
                  yield {
                    lx: turnV ? pSignV * 0.75 : 0, ly: turnV ? -0.55 : -0.90, rx: turnV ? pSignV * 0.42 : 0, ry: 0, r2: 0, l2: 0,
                    buttons: (!turnV && (ptV % 0.36) < 0.16) ? ["cross"] : [], stage: "on_foot", tag: "pos:swim_to_shore_wall_follow",
                  };
                  const lvdt2 = stepDt(ctx.obs);
                  ptV += lvdt2;
                  if (Number.isFinite(globalThis.__FSM_RECENT_WATER_EXIT_REMAIN_SEC__) && globalThis.__FSM_RECENT_WATER_EXIT_REMAIN_SEC__ > 0) {
                    globalThis.__FSM_RECENT_WATER_EXIT_REMAIN_SEC__ = Math.max(0, globalThis.__FSM_RECENT_WATER_EXIT_REMAIN_SEC__ - lvdt2);
                  }
                }
                if (ptV >= 7.2) {
                  const nextSwV = swStV + 1;
                  globalThis.__SEAWALL_PARALLEL_SWEEPS__ = nextSwV;
                  if (nextSwV < 2) globalThis.__SEAWALL_LADDER_UP_FAILS__ = 0;
                }
              }
              continue;
            }
            // v208 (#1950 E256 c13/c14) + v212 Fix 1C (#2036 E269 c16 f=1887..2665 in-water rubber-tire phantom steal_car veto!):
            // Never call `steal_car` (when `!explicitDoorPromptNow && !useAssumeAtDoor`) while on a marina pier facing
            // open basin water, during active post-swim retreat, OR within 30s of swimming (`__SWIM_REENTRY_STREAK__>=1`)
            // on low-`vehFrac < 0.14` non-door-prompt rubber fenders!
            const mgYachtVetoSt = (ctx.obs && ctx.obs.minimapGeo && typeof ctx.obs.minimapGeo === "object") ? ctx.obs.minimapGeo : null;
            const yvWA = mgYachtVetoSt ? (Number(mgYachtVetoSt.waterAhead) || 0) : 0;
            const yvWL = mgYachtVetoSt ? (Number(mgYachtVetoSt.waterLeft) || 0) : 0;
            const yvWR = mgYachtVetoSt ? (Number(mgYachtVetoSt.waterRight) || 0) : 0;
            const yvConf = mgYachtVetoSt ? (Number(mgYachtVetoSt.landConf) || 0) : 0;
            const yvSirenAll3 = Boolean(yvWA >= 0.85 && yvWL >= 0.85 && yvWR >= 0.85 && (Number(ctx.obs && ctx.obs.waterFrac) || 0) < 0.08);
            const r9StV = Array.isArray(ctx.obs && ctx.obs.corridorRoad9) && ctx.obs.corridorRoad9.length >= 9 ? ctx.obs.corridorRoad9 : null;
            let maxR9StV = 0.0;
            if (r9StV) { for (let si = 0; si < 9; si++) { const sv = Number(r9StV[si]) || 0; if (sv > maxR9StV) maxR9StV = sv; } }
            const swimReentryTireVeto = Boolean(
              (Number(globalThis.__SWIM_REENTRY_WINDOW_SEC__) || 0) > 0 &&
              (Number(globalThis.__SWIM_REENTRY_STREAK__) || 0) >= 1 &&
              Number(ctx.obs && ctx.obs.qteCls) !== 1 &&
              (Number(ctx.obs && ctx.obs.vehFrac) || 0) < 0.22 &&
              (!r9StV || maxR9StV < 0.15)
            );
            const marinaYachtFacingStealVeto = Boolean(
              !globalShadow &&
              !useAssumeAtDoor &&
              !explicitDoorPromptNow &&
              ctx.obs &&
              ctx.obs.s1 === "on_foot" && (
                postSwimInlandGuardVeto ||
                swimReentryTireVeto ||
                (yvConf >= 0.30 && !yvSirenAll3 && (yvWA >= 0.35 || (yvWA >= 0.20 && Math.max(yvWL, yvWR) >= 0.40)))
              )
            );
            const failedApproachBlacklistVeto = Boolean(
              !globalShadow &&
              !useAssumeAtDoor &&
              summary.targetApproach &&
              summary.targetApproach.ok !== true &&
              !summary.lastNearDoorReason && (
                (Number(globalThis.__LOCKPICK_FAIL_DOCK_COOLDOWN_SEC__) || 0) > 0 ||
                (Array.isArray(globalThis.__FSM_BLACKLISTED_CARS__) && globalThis.__FSM_BLACKLISTED_CARS__.some((b) => b && Number(b.ttlSec) > 0))
              )
            );
            if ((justDockedOnFoot || !confirmedInVehicleDuringSearch(ctx.obs, 0)) && ctx.obs.s1 !== "menu" && !emptyAirNoDoorOnLive && !marinaYachtFacingStealVeto && !failedApproachBlacklistVeto) {
              // v195 (E226 c09 & c13@3719 -> c14 `落網` BUSTED mid-steal/lockpick):
              // Before starting `steal_car` (`steal_hold_tri` / `qte_lockpick`) on foot, if 1★+ police pursuit / siren flash
              // is active, abort straight into `evade_police_sf` (`evade_police_sprint`) instead of standing still getting cuffed!
              const C_preKd = globalThis.__FSM_DRIVING_CORE__;
              if (
                !globalShadow &&
                ctx.obs &&
                ctx.obs.s1 === "on_foot" &&
                C_preKd &&
                typeof C_preKd.detectKnockdownStandUpOcr === "function" &&
                C_preKd.detectKnockdownStandUpOcr(ctx.obs)
              ) {
                combatVetoLeftSec = 8.0;
                causalVehicleLatched = false;
                clearDeadEngineAndEverMovedMissionGlobals();
                yield* runCombatEscapeSprint();
                break;
              }
              const S_preSteal = globalThis.__FSM_SURVIVAL_SF__;
              if (
                !globalShadow &&
                ctx.obs &&
                ctx.obs.s1 === "on_foot" &&
                S_preSteal &&
                typeof S_preSteal.isOnFootPoliceStealVetoNow === "function" &&
                S_preSteal.isOnFootPoliceStealVetoNow(ctx.obs, ctx)
              ) {
                causalVehicleLatched = false;
                clearDeadEngineAndEverMovedMissionGlobals();
                yield* safeCall(ctx, "evade_police_sf", Object.assign({ maxDurationSec: 16.0, causalVehicleLatch: false }, c.evadePolice || {}));
                if (_safeCallLastYielded) cycleYielded = true;
                summary.survivalRecoveries++;
                continue;
              }
              const vehicleConfirmed = Boolean(
                useAssumeAtDoor ||
                summary.lastCarSpotReason ||
                (summary.lastNearDoorReason && summary.lastNearDoorReason !== "approach_timer")
              );
              const doorPromptAwake =
                Number(ctx.obs && ctx.obs.qteCls) === 1 ||
                summary.lastNearDoorReason === "door_prompt" ||
                summary.lastCarSpotReason === "door_prompt";
              const stealCallCfg = Object.assign(
                vehicleConfirmed
                  ? { breakWindowOnlyOnRing: false, prioritizeTriangleLockpick: true, triNoRingAttempts: consecutiveTriNoRingFails, allowKeyCloneBreakFallback: !useAssumeAtDoor }
                  : { breakWindowOnlyOnRing: true, prioritizeTriangleLockpick: true, triNoRingAttempts: consecutiveTriNoRingFails, lockpickWaitSec: 1.8, emptyAirWaitSeatedSec: 1.0 },
                passToggleCfg,
                c.steal || {},
                {
                  skipWake: Boolean(o.skipWake || doorPromptAwake),
                  justDockedAtDoor: Boolean(justDockedOnFoot),
                }
              );
              const stealRes = yield* safeCall(ctx, "steal_car", stealCallCfg);
              if (_safeCallLastYielded) cycleYielded = true;
              summary.steal = stealRes;
              if (stealRes && stealRes.ok) {
                consecutiveTriNoRingFails = 0;
                consecutiveKeyCloneLiveRetries = 0;
              }
              else if (stealRes && stealRes.triRetryNeeded) consecutiveTriNoRingFails++;
              if (stealRes && stealRes.hotwired) summary.hotwireCount++;
              if (stealRes && (stealRes.inCombat || stealRes.knockdownDetected || stealRes.reason === "aborted_in_combat" || stealRes.reason === "aborted_knockdown_standup")) {
                consecutiveTriNoRingFails = 0;
                combatVetoLeftSec = 8.0;
                causalVehicleLatched = false;
                clearDeadEngineAndEverMovedMissionGlobals();
                yield* runCombatEscapeSprint();
                break;
              }
              if (stealRes && (stealRes.rcDroneVan || stealRes.reason === "aborted_rc_drone_van")) {
                consecutiveTriNoRingFails = 0;
                // v201 P2b (E236 c16/c17 TOPFUN RC Drone Van `支付入場費 -$250` blacklist): walk cleanly away!
                let rcWalk = 0;
                while (rcWalk < 3.5 && ctx.obs && ctx.obs.s1 !== "menu" && ctx.obs.s1 !== "map" && ctx.obs.s1 !== "in_water") {
                  cycleYielded = true;
                  yield { lx: 0.65, ly: rcWalk < 1.0 ? 0.55 : -1.0, rx: 0.38, ry: 0, r2: 0, l2: 0, buttons: rcWalk < 1.0 ? [] : ["cross"], stage: "on_foot", tag: "pos:rc_drone_van_walkaway" };
                  rcWalk += stepDt(ctx.obs);
                }
                continue;
              }
              if (stealRes && (stealRes.wantedOnFoot || stealRes.reason === "aborted_wanted_on_foot")) {
                consecutiveTriNoRingFails = 0;
                causalVehicleLatched = false;
                clearDeadEngineAndEverMovedMissionGlobals();
                yield* safeCall(ctx, "evade_police_sf", Object.assign({ maxDurationSec: 16.0, causalVehicleLatch: false }, c.evadePolice || {}));
                if (_safeCallLastYielded) cycleYielded = true;
                summary.survivalRecoveries++;
                continue;
              }
              if (stealRes && (stealRes.unsellableCommercialVetoed || stealRes.ownRedSuvVetoed)) {
                consecutiveTriNoRingFails = 0;
                // v144-pit170 (#1173 E170 c02 Iron Law #1/#2): Immediately reject box truck / forklift / Own Red SUV
                // and walk briskly away to hunt a real sedan (water-cliff guarded, K6-clean)!
                if (ctx.obs && ctx.obs.s1 === "in_vehicle") {
                  let vtTri = 0;
                  while (vtTri < 0.35 && ctx.obs && ctx.obs.s1 !== "menu" && ctx.obs.s1 !== "map") {
                    cycleYielded = true;
                    yield { lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0, buttons: ["triangle"], stage: "door_prompt_triangle", tag: "pos:own_car_or_nonsedan_bailout" };
                    vtTri += stepDt(ctx.obs);
                  }
                }
                let vtWalk = 0;
                let sawOnFootVtSec = 0;
                let vtInVehStreakSec = 0;
                let vtClearOfCarSec = 0;
                const vtSign = (summary.searchAttempts % 2 === 0) ? 1.0 : -1.0;
                const vtMaxWalkSec = stealRes.ownRedSuvVetoed ? 7.5 : 4.5;
                while (vtWalk < vtMaxWalkSec && ctx.obs && ctx.obs.s1 !== "menu" && ctx.obs.s1 !== "map" && ctx.obs.s1 !== "in_water") {
                  if (vtWalk >= 4.5 && (!stealRes.ownRedSuvVetoed || vtClearOfCarSec >= 0.8)) break;
                  if (ctx.obs.s1 === "in_vehicle") {
                    const C_vwk = globalThis.__FSM_DRIVING_CORE__;
                    const clsVwk = (C_vwk && typeof C_vwk.inspectEgoVehicleClass === "function") ? C_vwk.inspectEgoVehicleClass(ctx.obs) : null;
                    const evVwk = (ctx.obs.traffic && ctx.obs.traffic.egoVehicle) ? ctx.obs.traffic.egoVehicle : null;
                    const isRedVwk = Boolean(evVwk && (evVwk.egoOwnRedSuvRisk === true || (Number(evVwk.egoRedFrac) || 0) >= 0.12));
                    if (!isRedVwk && clsVwk && clsVwk.isConfirmedNonRedSedan && vtWalk >= 1.5 && sawOnFootVtSec >= 0.6 && ctx.obs.engineRunning === true) {
                      if ((vtInVehStreakSec + 1e-6) >= 0.35) break;
                    } else {
                      vtInVehStreakSec = 0;
                    }
                  } else {
                    vtInVehStreakSec = 0;
                  }
                  cycleYielded = true;
                  yield computeRoadGuidedWalkawayAction(ctx.obs, vtSign);
                  const vtdt = stepDt(ctx.obs);
                  vtWalk += vtdt;
                  onFootNoVehicleSec += vtdt;
                  const trVt = (ctx.obs && ctx.obs.traffic && typeof ctx.obs.traffic === "object") ? ctx.obs.traffic : null;
                  const stillCloseToCarVt = Boolean(trVt && trVt.egoCarVisible === true && (Number(trVt.egoCarCoverage) || 0) >= 0.30);
                  if (!stillCloseToCarVt) vtClearOfCarSec += vtdt;
                  else vtClearOfCarSec = 0;
                  if (ctx.obs && ctx.obs.s1 === "on_foot") sawOnFootVtSec += vtdt;
                  else if (ctx.obs && ctx.obs.s1 === "in_vehicle") vtInVehStreakSec += vtdt;
                }
                postWalkawayInVehCooldownSec = stealRes.ownRedSuvVetoed ? 8.0 : 4.5;
                lastCycleWasOnFoot = true;
                onFootInVehStreakSec = 0;
                markIntentionalExitOrDragout();
                clearDistantWaypointLock();
                causalVehicleLatched = false;
                clearDeadEngineAndEverMovedMissionGlobals();
                globalThis.__FSM_BEV_TARGET__ = null;
                globalThis.__POST_REJECT_WALK_CLEAR_SEC__ = stealRes.ownRedSuvVetoed ? 3.5 : 2.0;
                globalThis.__CONFIRMED_STOLEN_SEDAN_IN_SEAT__ = false;
                summary.lastCarSpotReason = null;
                summary.lastNearDoorReason = null;
                clearRecentRunningCarNoTri();
                armPost3f1bBarrier(3, 0.15);
                continue;
              }
              if ((stealRes && stealRes.ok) || ctx.obs.s1 === "menu") {
                stoleViaAlreadySeatedReentry = Boolean(stealRes && stealRes.alreadySeatedAtEntry === true);
                if (!stoleViaAlreadySeatedReentry) {
                  clearDeadEngineAndEverMovedMissionGlobals();
                  clearDistantWaypointLock();
                }
                lastCycleWasOnFoot = false;
                summary.stolen = true;
                stoleThisCycle = true;
                stoleAfterOnFootSec = onFootNoVehicleSec;
                stoleSawTallBoxy = Boolean(stealRes && stealRes.sawTallBoxyDuringBoard);
                const evStolenNow = (ctx.obs && ctx.obs.traffic && ctx.obs.traffic.egoVehicle) ? ctx.obs.traffic.egoVehicle : null;
                stoleSawRedHue = Boolean(
                  evStolenNow && (
                    evStolenNow.egoOwnRedSuvRisk === true ||
                    (Number(evStolenNow.egoRedFrac) || 0) >= 0.12
                  )
                );
                // v144-pit170b (#1176) + v160-pit187 (#1284 E187 c01->c04):
                // A fresh vehicle can NEVER inherit a previous car's Map-Card confirmation OR a stale pre-steal
                // on-foot `waypointFailCooldownSec` (which skipped Map-Card audit on freshly stolen `$2,530` red `悠遊 行者`!).
                if (stoleSawTallBoxy || stoleSawRedHue || stoleAfterOnFootSec >= 2.0) {
                  clearStolenSedanConfirmation(Boolean(stealRes && stealRes.alreadySeatedAtEntry === true));
                  waypointFailCooldownSec = 0;
                }
                consecutiveStealFails = 0;
          consecutiveKeyCloneLiveRetries = 0;
          skipApproachForKeyCloneRetry = false;
                consecutivePhantomStealAborts = 0;
                consecutiveTooFarAborts = 0;
                failedWalkawayCount = 0;
                trunkFlankAttempts = 0;
                suppressFlankingNext = false;
                onFootNoVehicleSec = 0;
                if (stealRes && stealRes.ok) {
                  causalVehicleLatched = true;
                  if (!globalShadow && ctx.obs && ctx.obs.s1 === "in_vehicle" && !isAlreadyInVehicle(ctx.obs)) {
                    // FSM v232x (#3171/#3172): `steal_car` returned `car_stolen` while top-down roof camera left
                    // `physSeatedInCar === false` (`isAlreadyInVehicle() === false`) -> immediately snap chase cam!
                    const postStealTd = yield* runTopDownSeatCamRelevelProbe();
                    if (postStealTd && postStealTd.yielded) cycleYielded = true;
                    if (postStealTd && postStealTd.seatedNow) {
                      consecutiveTopDownInVehProbes = 0;
                      consecutiveMissionIdleTicks = 0;
                    } else {
                      consecutiveTopDownInVehProbes++;
                      if (consecutiveTopDownInVehProbes >= 2) {
                        consecutiveTopDownInVehProbes = 0;
                        const postRec = yield* runIdleCameraProbeRecover();
                        if (postRec && postRec.yielded) cycleYielded = true;
                      }
                    }
                  }
                  globalThis.__FSM_RECENT_WATER_EXIT_REMAIN_SEC__ = 0;
                  globalThis.__POST_SWIM_INLAND_SPRINT_SEC__ = 0;
                  globalThis.__POST_SWIM_WATERFRONT_GUARD_SEC__ = 0;
                  globalThis.__POST_SWIM_INLAND_HOLD_TOTAL_SEC__ = 0;
                  globalThis.__POST_SWIM_CAM_TURN_LEFT_SEC__ = 0;
                  globalThis.__MARINA_PIER_STALL_SEC__ = 0;
                  globalThis.__MARINA_PIER_CAM_TURN_LEFT_SEC__ = 0;
                  globalThis.__MARINA_PIER_VAULT_LEFT_SEC__ = 0;
                  globalThis.__MARINA_PIER_DETOUR_LEFT_SEC__ = 0;
                  globalThis.__MARINA_PIER_RECENT_SEC__ = 0;
                  globalThis.__SAME_SPOT_STEAL_COOLDOWN_SEC__ = 0;
                  globalThis.__SWIM_REENTRY_STREAK__ = 0;
                  globalThis.__SWIM_REENTRY_WINDOW_SEC__ = 0;
                  globalThis.__SEAWALL_PARALLEL_SWEEPS__ = 0;
                }
                break;
              }
              if (stealRes && Number(stealRes.elapsed) > 0) {
                onFootNoVehicleSec += Number(stealRes.elapsed);
              } else {
                onFootNoVehicleSec += 2.0;
              }
              if (globalShadow || (stealRes && stealRes.bypassed)) {
                return {
                  ok: false,
                  stage: "steal_car",
                  reason: (stealRes && stealRes.reason) || "steal_failed",
                  summary: summary,
                };
              }
              // FSM v232z (P1 #3): If `steal_car` exited during a top-down wall-pin `s1="on_foot"` flip right after
              // seated (`E361 c02 i=1067->1073`), snap back into seated chase-cam driving before re-approaching!
              if (!globalShadow && isTopDownWallPinSeatedFlipCandidate(ctx.obs)) {
                const tdWpStlRes = yield* runTopDownWallPinOnFootProbe();
                if (tdWpStlRes && tdWpStlRes.yielded) cycleYielded = true;
                if (tdWpStlRes && tdWpStlRes.seatedNow) {
                  causalVehicleLatched = true;
                  lastCycleWasOnFoot = false;
                  summary.alreadyInVehicle = true;
                  break;
                }
              }
              // v187 (#1583 E217 c14 purple sports sedan rear trunk `撬開`/`關閉` cure!):
              // When steal_car aborts on a sellable sedan/SUV rear trunk (`trunkFlankCandidate: true`), do NOT
              // run a 5s walkaway away from the free car! Execute a crisp 1.2s side-door flank around the rear
              // fender (`pos:trunk_to_driver_door_flank`, K6-clean `on_foot`, water-shielded) to reach the driver door!
              if (stealRes && stealRes.cargoDoorVetoed && stealRes.trunkFlankCandidate && trunkFlankAttempts < 2 && ctx.obs && ctx.obs.s1 === "on_foot" && !globalShadow) {
                trunkFlankAttempts++;
                const tfSign = (trunkFlankAttempts % 2 === 1) ? -1.0 : 1.0;
                if (globalThis.__FSM_HFSM_STATE__ && globalThis.__FSM_HFSM_STATE__.code === "3f") {
                  const tfScan1b = { lx: 0, ly: -0.25, rx: Number((tfSign * 0.25).toFixed(3)), ry: 0, r2: 0, l2: 0, buttons: [], stage: "on_foot", tag: "pos:lock_acquire_target" };
                  if (globalThis.__FSM_HFSM__ && typeof globalThis.__FSM_HFSM__.stamp === "function") globalThis.__FSM_HFSM__.stamp(tfScan1b, "1b");
                  cycleYielded = true;
                  yield tfScan1b;
                  stepDt(ctx.obs);
                }
                let tfT = 0;
                while (tfT < 1.2 && ctx.obs && ctx.obs.s1 === "on_foot" && !isPoliceActiveForBailoutMission(ctx.obs, ctx)) {
                  // FSM v232n (#3073 E348 c02): If orbiting around the rear fender reveals a genuine side-door prompt
                  // (`qteCls === 1` without trunk pry OCR, or `勾門鎖`/`複製鑰匙`/`破窗`), stop orbiting early so we board immediately!
                  if (tfT >= 0.45) {
                    const tfOcrRaw = [ctx.obs.v3LiveOCRSample, ctx.obs.ocrText, ctx.obs.hudText]
                      .filter(Boolean).map((v) => Array.isArray(v) ? v.join(" ") : String(v)).join(" ");
                    const tfStillTrunk = Boolean(
                      tfOcrRaw.indexOf("撬開") >= 0 ||
                      tfOcrRaw.indexOf("打開") >= 0 ||
                      (tfOcrRaw.indexOf("關閉") >= 0 && tfOcrRaw.indexOf("關閉選單") < 0)
                    );
                    const tfDoorPromptNow = Boolean(
                      !tfStillTrunk && (
                        Number(ctx.obs.qteCls) === 1 ||
                        tfOcrRaw.indexOf("勾門鎖") >= 0 ||
                        tfOcrRaw.indexOf("複製鑰匙") >= 0 ||
                        tfOcrRaw.indexOf("复制钥匙") >= 0 ||
                        tfOcrRaw.indexOf("破窗") >= 0
                      )
                    );
                    if (tfDoorPromptNow) break;
                  }
                  cycleYielded = true;
                  const C_tf = globalThis.__FSM_DRIVING_CORE__;
                  const geoTf = (C_tf && typeof C_tf.readMinimapGeoShield === "function") ? C_tf.readMinimapGeoShield(ctx.obs) : null;
                  let tfLx = tfT < 0.5 ? Number((tfSign * 0.85).toFixed(3)) : Number((-tfSign * 0.35).toFixed(3));
                  let tfLy = tfT < 0.5 ? -0.35 : -0.80;
                  let tfRx = tfT < 0.5 ? Number((-tfSign * 0.30).toFixed(3)) : Number((-tfSign * 0.35).toFixed(3));
                  if (geoTf && (geoTf.cliffActive || geoTf.waterAhead >= 0.25)) {
                    tfLx = Number(geoTf.cliffLx.toFixed(3));
                    tfLy = Number(Math.max(0.0, geoTf.cliffLy).toFixed(3));
                    tfRx = Number(geoTf.cliffRx.toFixed(3));
                  }
                  const tfAct = { lx: tfLx, ly: tfLy, rx: tfRx, ry: 0, r2: 0, l2: 0, buttons: [], stage: "on_foot", tag: "pos:trunk_to_driver_door_flank" };
                  if (globalThis.__FSM_HFSM__ && typeof globalThis.__FSM_HFSM__.stamp === "function") {
                    globalThis.__FSM_HFSM__.stamp(tfAct, "2b");
                  }
                  yield tfAct;
                  const tfdt = stepDt(ctx.obs);
                  if (globalThis.__FSM_LOCK_SPATIAL__ && typeof globalThis.__FSM_LOCK_SPATIAL__.deadReckon === "function") {
                    globalThis.__FSM_LOCK_SPATIAL__.deadReckon(ctx.obs, tfLy, tfRx, tfdt, tfLx, false);
                  }
                  tfT += tfdt;
                  onFootNoVehicleSec += tfdt;
                }
                if (!continuous && attempt >= maxAttempts) {
                  return {
                    ok: false,
                    stage: "steal_car",
                    reason: stealRes.reason || "cargo_door_pry_veto",
                    summary: summary,
                  };
                }
                continue;
              }
              // FSM v231b (#2791 — Mandatory Atomic Failure Exit -> `1. 找車`, ZERO Lingering in `2. 貼近車門`!):
              // Helper to: (1) blacklist the failed car for 30s in `__FSM_BLACKLISTED_CARS__`,
              // (2) prune `__FSM_REMEMBERED_CARS__` within 5.0m, (3) clear `summary.lastNearDoorReason = ""`,
              // `summary.lastCarSpotReason = null`, `bevTarget = null`, and arm `__FSM_FORCE_ACQUIRE_SEARCH__ = true`!
              const blacklistFailedCarAndResetSearch = (obsBl, sResBl, ttlSec) => {
                const durSec = Number.isFinite(Number(ttlSec)) ? Math.max(30.0, Number(ttlSec)) : 30.0;
                const snapTgt = (sResBl && sResBl.failedCarTarget && typeof sResBl.failedCarTarget === "object")
                  ? sResBl.failedCarTarget
                  : ((globalThis.__FSM_BEV_TARGET__ && typeof globalThis.__FSM_BEV_TARGET__ === "object" && globalThis.__FSM_BEV_TARGET__.kind === "car")
                    ? globalThis.__FSM_BEV_TARGET__
                    : null);
                const blFwdF = (snapTgt && Number.isFinite(Number(snapTgt.fwdM))) ? Number(snapTgt.fwdM) : 2.0;
                const blLatF = (snapTgt && Number.isFinite(Number(snapTgt.latM))) ? Number(snapTgt.latM) : 0.0;
                if (!Array.isArray(globalThis.__FSM_BLACKLISTED_CARS__)) globalThis.__FSM_BLACKLISTED_CARS__ = [];
                const blListF = globalThis.__FSM_BLACKLISTED_CARS__;
                let mergedBlF = false;
                for (let bi = 0; bi < blListF.length; bi++) {
                  if (blListF[bi] && Math.hypot(blListF[bi].fwdM - blFwdF, blListF[bi].latM - blLatF) <= 3.5) {
                    blListF[bi].fwdM = blFwdF;
                    blListF[bi].latM = blLatF;
                    blListF[bi].ttlSec = Math.max(Number(blListF[bi].ttlSec) || 0, durSec);
                    mergedBlF = true;
                    break;
                  }
                }
                if (!mergedBlF) {
                  blListF.push({ fwdM: blFwdF, latM: blLatF, ttlSec: durSec });
                  if (blListF.length > 8) blListF.shift();
                }
                if (Array.isArray(globalThis.__FSM_REMEMBERED_CARS__)) {
                  const remListF = globalThis.__FSM_REMEMBERED_CARS__;
                  for (let ri = remListF.length - 1; ri >= 0; ri--) {
                    if (remListF[ri] && Math.hypot(remListF[ri].fwdM - blFwdF, remListF[ri].latM - blLatF) <= 5.0) {
                      remListF.splice(ri, 1);
                    }
                  }
                }
                const hasLiveCtxBl = Boolean(
                  o.useLockAndApproachSkill ||
                  hasOnFootCorridorObs(obsBl) ||
                  (obsBl && (obsBl.bev || obsBl.bev25cm || obsBl.traffic || obsBl.dynamicTruth))
                );
                if (hasLiveCtxBl) {
                  summary.lastNearDoorReason = "";
                  summary.lastCarSpotReason = null;
                }
                globalThis.__FSM_BEV_TARGET__ = null;
                globalThis.__FSM_CLEAR_CAR_TARGET_PENDING__ = true;
                globalThis.__FSM_FORCE_ACQUIRE_SEARCH__ = true;
                globalThis.__LOCKPICK_FAIL_DOCK_COOLDOWN_SEC__ = 3.5;
                trunkFlankAttempts = 0;
              };
              const deadReckonLockSpatial = (obsDr, lyDr, rxDr, dtDr, lxDr) => {
                const sp = globalThis.__FSM_LOCK_SPATIAL__;
                if (sp && typeof sp.deadReckon === "function") {
                  sp.deadReckon(obsDr, lyDr, rxDr, dtDr, lxDr);
                }
              };
              const runAtomicCancelQteIfOpen = function* () {
                // FSM v232 (#2827/#2830 E330 P0 #2): NEVER fire `3f` `pos:lockpick_fail_cancel_circle` when `steal_car`
                // aborted BEFORE pressing △ or opening a lockpick QTE (`triAttempted === false && lockpickAttempted === false`)!
                if (stealRes && stealRes.triAttempted === false && stealRes.lockpickAttempted === false) {
                  return;
                }
                const qteOpenNow = Number((ctx.obs && ctx.obs.qteCls) || 0);
                if (ctx.obs && ctx.obs.s1 === "on_foot" && (qteOpenNow === 1 || qteOpenNow === 2) && !globalShadow) {
                  let ccT = 0.0;
                  while (ccT < 0.15 && ctx.obs && ctx.obs.s1 === "on_foot" && !ctx.obs.isWanted && !(Number(ctx.obs.wantedLevel) > 0)) {
                    cycleYielded = true;
                    const ccAct = {
                      lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0,
                      buttons: ["circle"], stage: "dismiss_phone", tag: "pos:lockpick_fail_cancel_circle", bevTarget: null,
                    };
                    if (globalThis.__FSM_HFSM__) globalThis.__FSM_HFSM__.stamp(ccAct, "3f");
                    yield ccAct;
                    const ccdt = stepDt(ctx.obs);
                    ccT += ccdt;
                    onFootNoVehicleSec += ccdt;
                  }
                }
              };
              const runAtomicStepAwayResetToSearch = function* (resetSign) {
                let rstT = 0.0;
                const sgnR = resetSign >= 0 ? 1.0 : -1.0;
                const L0_rst = globalThis.__FSM_L0_PRIMITIVES__;
                while (rstT < 1.20 && ctx.obs && ctx.obs.s1 === "on_foot" && !ctx.obs.isWanted && !(Number(ctx.obs.wantedLevel) > 0)) {
                  cycleYielded = true;
                  const obsBeforeRst = ctx.obs;
                  const rstAct = (L0_rst && typeof L0_rst.primStepAwayReset === "function")
                    ? L0_rst.primStepAwayReset(obsBeforeRst, rstT, sgnR, "pos:lockpick_fail_reset_to_search")
                    : {
                        lx: rstT < 0.20 ? Number((0.75 * sgnR).toFixed(3)) : Number((0.60 * sgnR).toFixed(3)),
                        ly: rstT < 0.20 ? 0.65 : -0.98,
                        rx: Number((0.45 * sgnR).toFixed(3)),
                        ry: 0, r2: 0, l2: 0,
                        buttons: [], stage: "on_foot", tag: "pos:lockpick_fail_reset_to_search", bevTarget: null,
                      };
                  if (globalThis.__FSM_HFSM__) globalThis.__FSM_HFSM__.stamp(rstAct, "3f");
                  yield rstAct;
                  const rstdt = stepDt(ctx.obs);
                  deadReckonLockSpatial(ctx.obs || obsBeforeRst, rstAct.ly, rstAct.rx, rstdt, rstAct.lx);
                  rstT += rstdt;
                  onFootNoVehicleSec += rstdt;
                }
                // FSM v232b + FSM v232i (#2951 P1 #1B): Strictly guarantee `>= 3` ticks & `>= 0.15s` `1b` after `3f` (`0` `3f->2*`)!
                armPost3f1bBarrier(3, 0.15);
              };
              // FSM v230n (#2604 #2 + Red-Team #2613 P1 #2) + FSM v231b (#2791):
              // - In synthetic door-only tests (`useAssumeAtDoor === true`), preserve exact `[0, 1, 2, 0]` in-place retry.
              // - In real live search (`!useAssumeAtDoor`), `steal_car` ALREADY executed a full lockpick/retry cycle;
              //   atomically cancel open `qteCls===1`, blacklist car 30s (prune 5m), clear `lastNearDoorReason`, step away
              //   `1.2s` (`pos:lockpick_fail_reset_to_search`), and HARD TRANSITION back to `1. 找車`!
              if (stealRes && stealRes.triRetryNeeded && ctx.obs && ctx.obs.s1 === "on_foot" && !globalShadow) {
                if (!useAssumeAtDoor) {
                  yield* runAtomicCancelQteIfOpen();
                  blacklistFailedCarAndResetSearch(ctx.obs, stealRes, 30.0);
                  consecutiveTriNoRingFails = 0;
                  const triRstSign = ((summary.searchAttempts || 0) % 2 === 0) ? 1.0 : -1.0;
                  yield* runAtomicStepAwayResetToSearch(triRstSign);
                }
                if (!continuous && attempt >= maxAttempts) {
                  return {
                    ok: false,
                    stage: "steal_car",
                    reason: stealRes.reason || "triangle_lockpick_retry_needed",
                    summary: summary,
                  };
                }
                continue;
              }
              // FSM v232f (#2907 E335 P0 — Break `pos:lock_dock_at_door <-> steal_car(tooFarForSteal)` statue livelock!):
              // NEVER blindly `continue` on `tooFarForSteal === true`!
              // - 1st `tooFarForSteal`: arm >= 2.5s `qteCls=1` dock suppression (`__FSM_SUPPRESS_QTE1_DOCK_SEC__`) AND
              //   actively close distance forward (`0.60s` K6-clean `ly = -0.85`, water-cliff guarded) before re-entering approach!
              // - >= 2 consecutive `tooFarForSteal`: blacklist target 30s, arm 3.0s qte1 dock suppression, and run `3f` walkaway!
              if (stealRes && stealRes.tooFarForSteal === true && ctx.obs && ctx.obs.s1 === "on_foot" && !globalShadow) {
                consecutiveTooFarAborts++;
                summary.lastNearDoorReason = null;
                globalThis.__FSM_CONSEC_LOCK_DOCK_SEC__ = 0.0;
                if (consecutiveTooFarAborts >= 2) {
                  consecutiveTooFarAborts = 0;
                  blacklistFailedCarAndResetSearch(ctx.obs, stealRes, 30.0);
                  globalThis.__FSM_SUPPRESS_QTE1_DOCK_SEC__ = Math.max(Number(globalThis.__FSM_SUPPRESS_QTE1_DOCK_SEC__) || 0.0, 3.0);
                  const tfRstSign = ((summary.searchAttempts || 0) % 2 === 0) ? 1.0 : -1.0;
                  yield* runAtomicStepAwayResetToSearch(tfRstSign);
                  continue;
                }
                globalThis.__FSM_SUPPRESS_QTE1_DOCK_SEC__ = Math.max(Number(globalThis.__FSM_SUPPRESS_QTE1_DOCK_SEC__) || 0.0, 2.5);
                let tfWalk = 0.0;
                while (tfWalk < 0.60 && ctx.obs && ctx.obs.s1 === "on_foot") {
                  const C_tf = globalThis.__FSM_DRIVING_CORE__;
                  const geoTf = (C_tf && typeof C_tf.readMinimapGeoShield === "function") ? C_tf.readMinimapGeoShield(ctx.obs) : null;
                  if (geoTf && (geoTf.cliffActive || geoTf.waterAhead >= 0.25)) break;
                  const prevHfTf = globalThis.__FSM_HFSM_STATE__;
                  const tfStampCode = (prevHfTf && prevHfTf.code === "3f") ? "1b" : "2b";
                  const tfAct = {
                    lx: 0, ly: -0.85, rx: 0, ry: 0, r2: 0, l2: 0,
                    buttons: [], stage: "on_foot",
                    tag: tfStampCode === "1b" ? "pos:lock_acquire_target" : "pos:lock_approach_flank",
                  };
                  if (globalThis.__FSM_HFSM__ && typeof globalThis.__FSM_HFSM__.stamp === "function") {
                    globalThis.__FSM_HFSM__.stamp(tfAct, tfStampCode);
                  }
                  cycleYielded = true;
                  yield tfAct;
                  const tfDt = stepDt(ctx.obs);
                  deadReckonLockSpatial(ctx.obs, -0.85, 0, tfDt, 0);
                  tfWalk += tfDt;
                  onFootNoVehicleSec += tfDt;
                }
                continue;
              }
              consecutiveTooFarAborts = 0;
              // FSM v232r (E352 c01 Silver G-Wagon `△ 複製鑰匙 / □ 破窗` Live-Prompt In-Place Retry Guard):
              // If `steal_car` returned `ok: false` WITHOUT a hard veto while live `複製鑰匙`/`破窗` OCR is STILL
              // visibly on screen right beside the car (`vehFrac >= 0.16` or `parkedCarTarget.present`), do NOT run
              // `3f pos:lockpick_fail_reset_to_search` & walk away! Allow AT MOST ONE bounded in-place retry first!
              const C_kcRetry = globalThis.__FSM_DRIVING_CORE__;
              const liveKcOrBwNow = Boolean(
                ctx.obs &&
                ctx.obs.s1 === "on_foot" &&
                (
                  (C_kcRetry && typeof C_kcRetry.detectKeyClonePromptOcr === "function" && C_kcRetry.detectKeyClonePromptOcr(ctx.obs)) ||
                  (Array.isArray(ctx.obs.v3LiveOCRSample) && ctx.obs.v3LiveOCRSample.some((s) => String(s || "").indexOf("破窗") >= 0))
                )
              );
              const besideCarForKcRetry = Boolean(
                ctx.obs && (
                  (Number(ctx.obs.vehFrac) || 0) >= 0.16 ||
                  (ctx.obs.traffic && ctx.obs.traffic.parkedCarTarget && ctx.obs.traffic.parkedCarTarget.present === true)
                )
              );
              const hardVetoOnSteal = Boolean(
                stealRes && (
                  stealRes.ownRedSuvVetoed === true ||
                  stealRes.unsellableCommercialVetoed === true ||
                  stealRes.airStealVetoed === true ||
                  stealRes.deadStillNoInteraction === true ||
                  stealRes.inCombat === true ||
                  stealRes.knockdownDetected === true ||
                  stealRes.wantedOnFoot === true ||
                  stealRes.cargoPryVetoed === true ||
                  stealRes.reason === "empty_air_no_car_veto" ||
                  stealRes.reason === "phantom_wall_zero_veh_veto" ||
                  stealRes.reason === "post_bailout_reboard_lockout_veto"
                )
              );
              if (
                !globalShadow &&
                !useAssumeAtDoor &&
                !hardVetoOnSteal &&
                liveKcOrBwNow &&
                besideCarForKcRetry &&
                consecutiveKeyCloneLiveRetries < 1 &&
                ctx.obs &&
                !ctx.obs.isWanted &&
                !(Number(ctx.obs.wantedLevel) > 0)
              ) {
                consecutiveKeyCloneLiveRetries++;
                skipApproachForKeyCloneRetry = true;
                summary.lastNearDoorReason = "door_prompt";
                continue;
              }
              consecutiveKeyCloneLiveRetries = 0;
              skipApproachForKeyCloneRetry = false;
              // Pit Stop 7 (#457 Fix 1 + Fix 2) + Epoch 11 Mid-Run Hotfix #1 + FSM v231b (#2791):
              // Always cancel open `qteCls===1`, blacklist failed car 30s (prune 5.0m), clear `lastNearDoorReason = ""` & `bevTarget = null`!
              yield* runAtomicCancelQteIfOpen();
              blacklistFailedCarAndResetSearch(ctx.obs, stealRes, 30.0);
              consecutiveStealFails++;
              const isPhantomStealAbortNow = Boolean(
                stealRes && (
                  stealRes.airStealVetoed === true ||
                  stealRes.deadStillNoInteraction === true ||
                  stealRes.reason === "empty_air_no_car_veto" ||
                  stealRes.reason === "phantom_wall_zero_veh_veto"
                )
              );
              if (isPhantomStealAbortNow) {
                consecutivePhantomStealAborts++;
                // FSM v232e (#2894 E334 P0 #2 — Loading-Dock Alcove Blacklist & Forced `1d` Exit):
                // After >= 2 consecutive phantom steals, blacklist the 5.5m alcove zone for 45s, prune remembered
                // cars within 6.0m, and arm `1d` `pos:patio_enclosure_road_exit` so Jason escapes to the street!
                if (consecutivePhantomStealAborts >= 2) {
                  if (!Array.isArray(globalThis.__FSM_BLACKLISTED_CARS__)) globalThis.__FSM_BLACKLISTED_CARS__ = [];
                  globalThis.__FSM_BLACKLISTED_CARS__.push({ fwdM: 0.0, latM: 0.0, ttlSec: 45.0, radiusM: 5.5 });
                  if (Array.isArray(globalThis.__FSM_REMEMBERED_CARS__)) {
                    globalThis.__FSM_REMEMBERED_CARS__ = globalThis.__FSM_REMEMBERED_CARS__.filter(
                      (r) => r && Math.hypot(Number(r.fwdM) || 0, Number(r.latM) || 0) > 6.0
                    );
                  }
                  globalThis.__PATIO_ROAD_EXIT_LEFT_SEC__ = Math.max(Number(globalThis.__PATIO_ROAD_EXIT_LEFT_SEC__) || 0.0, 10.0);
                  globalThis.__SAME_SPOT_STEAL_COOLDOWN_SEC__ = Math.max(Number(globalThis.__SAME_SPOT_STEAL_COOLDOWN_SEC__) || 0.0, 8.0);
                }
              } else {
                consecutivePhantomStealAborts = 0;
              }
              const realWorldOnFoot = hasOnFootCorridorObs(ctx.obs) || (Number(o.scanSec) >= 1.5);
              if (realWorldOnFoot && ctx.obs.s1 === "on_foot" && !globalShadow) {
                // Pit Stop 34 (#603 Fix A) + FSM v230t (#2703) + FSM v232e (#2894 E334 P0 #1):
                // Skip upward `ry=-0.30` nudge whenever `cd4 < 0.40` (close wall/underpass/sky), `bev.pitchDeg >= -5.0°`,
                // or shared `3.0s` post-sky-down cooldown is active!
                let rl = 0;
                while (rl < 0.20 && ctx.obs.s1 === "on_foot") {
                  const oRl = ctx.obs || {};
                  const bRl = (oRl.bev && typeof oRl.bev === "object")
                    ? oRl.bev
                    : ((oRl.bev25cm && typeof oRl.bev25cm === "object") ? oRl.bev25cm : null);
                  const pRl = (bRl && bRl.pitchDeg !== undefined && bRl.pitchDeg !== null && Number.isFinite(Number(bRl.pitchDeg)))
                    ? Number(bRl.pitchDeg) : NaN;
                  const hCdRl = Boolean(Array.isArray(oRl.corridorDepth9) && oRl.corridorDepth9.length >= 9 && Number.isFinite(Number(oRl.corridorDepth9[4])));
                  if (
                    (Number(globalThis.__SKY_DOWN_NO_UP_COOLDOWN_SEC__) || 0.0) > 0.0 ||
                    (hCdRl && Number(oRl.corridorDepth9[4]) < 0.40) ||
                    (Number.isFinite(pRl) && pRl >= -5.0)
                  ) {
                    break;
                  }
                  cycleYielded = true;
                  yield { lx: 0, ly: 0, rx: 0, ry: -0.30, r2: 0, l2: 0, buttons: [], stage: "qte_lockpick", tag: "pos:lockpick_relevel_horizon" };
                  const rdt = stepDt(ctx.obs);
                  rl += rdt;
                  onFootNoVehicleSec += rdt;
                }
                const r9Jog1 = Array.isArray(ctx.obs && ctx.obs.corridorRoad9) && ctx.obs.corridorRoad9.length >= 9
                  ? ctx.obs.corridorRoad9 : null;
                const centerMaxRJog1 = r9Jog1
                  ? Math.max(Number(r9Jog1[3]) || 0, Number(r9Jog1[4]) || 0, Number(r9Jog1[5]) || 0)
                  : 1.0;
                if (consecutiveStealFails === 1 && !useAssumeAtDoor) {
                  // FSM v231b (#2791): Execute crisp 1.2s step-away reset (`pos:lockpick_fail_reset_to_search`) ->
                  // HARD TRANSITION back to `1. 找車` (`acquire_target` on a DIFFERENT car, ZERO lingering at door)!
                  const failRstSign = ((summary.searchAttempts || 0) % 2 === 0) ? 1.0 : -1.0;
                  yield* runAtomicStepAwayResetToSearch(failRstSign);
                } else if (consecutiveStealFails === 1 && relevelHorizonTotalSec < 4.0 && centerMaxRJog1 >= 0.15) {
                  let jog1 = 0;
                  while (jog1 < 1.0 && ctx.obs && ctx.obs.s1 === "on_foot") {
                    cycleYielded = true;
                    const C_j1 = globalThis.__FSM_DRIVING_CORE__;
                    const geoJ1 = (C_j1 && typeof C_j1.readMinimapGeoShield === "function") ? C_j1.readMinimapGeoShield(ctx.obs) : null;
                    let jog1Lx = 0, jog1Ly = -0.95, jog1Rx = 0;
                    if (geoJ1 && (geoJ1.cliffActive || geoJ1.waterAhead >= 0.20 || geoJ1.waterLeft >= 0.40 || geoJ1.waterRight >= 0.40)) {
                      jog1Lx = geoJ1.cliffLx;
                      jog1Ly = Math.max(0.0, geoJ1.cliffLy);
                      jog1Rx = geoJ1.cliffRx;
                      yield { lx: jog1Lx, ly: jog1Ly, rx: jog1Rx, ry: 0, r2: 0, l2: 0, buttons: [], stage: "on_foot", tag: "pos:relevel_horizon_jog" };
                    } else {
                      yield { lx: 0, ly: -0.95, rx: 0, ry: 0, r2: 0, l2: 0, buttons: [], stage: "on_foot", tag: "pos:relevel_horizon_jog" };
                    }
                    const j1dt = stepDt(ctx.obs);
                    deadReckonLockSpatial(ctx.obs, jog1Ly, jog1Rx, j1dt, jog1Lx);
                    jog1 += j1dt;
                    relevelHorizonTotalSec += j1dt;
                    onFootNoVehicleSec += j1dt;
                  }
                }
                const deadStillStealFail = Boolean(stealRes && stealRes.deadStillNoInteraction === true);
                const stage53EmptyAirAfterFail = Boolean(
                  deadStillStealFail ||
                  (stealRes && stealRes.airStealVetoed) || (
                    ctx.obs && ctx.obs.traffic && typeof ctx.obs.traffic === "object" &&
                    ctx.obs.s1 !== "in_vehicle" &&
                    ctx.obs.traffic.egoCarVisible !== true &&
                    (Number(ctx.obs.vehFrac) || 0) < 0.06 &&
                    !(ctx.obs.traffic.parkedCarTarget && ctx.obs.traffic.parkedCarTarget.present === true && (Number(ctx.obs.traffic.parkedCarTarget.area) || 0) >= 0.015)
                  )
                );
                const zeroVehTileAfterFail = Boolean(
                  stage53EmptyAirAfterFail || (
                    ctx.obs &&
                    hasExplicitVehicleObs(ctx.obs) &&
                    ctx.obs.roadFrac !== undefined &&
                    ctx.obs.roadFrac !== null &&
                    Number.isFinite(Number(ctx.obs.roadFrac)) &&
                    (Number(ctx.obs.vehFrac) || 0) < 0.03 &&
                    (Number(ctx.obs.roadFrac) || 0) < 0.05
                  )
                );
                if (consecutiveStealFails >= 2 || zeroVehTileAfterFail) {
                  consecutiveTriNoRingFails = 0;
                  suppressFlankingNext = true;
                  failedWalkawayCount++;
                  // v211 Fix 2D (#2027/#2028): Arm bounded same-spot steal cooldown so Jason walks away to a NEW car
                  // instead of re-docking on the exact same un-enterable tour bus / fence-blocked vehicle!
                  globalThis.__SAME_SPOT_STEAL_COOLDOWN_SEC__ = deadStillStealFail ? 6.0 : 5.0;
                  const walkSign = (consecutiveStealFails % 2 === 0) ? 1.0 : -1.0;
                  let bo = 0;
                  let palmBackoutZeroMmSec = 0.0;
                  let palmRescuedInBackout = false;
                  while (bo < 1.8 && ctx.obs.s1 === "on_foot") {
                    cycleYielded = true;
                    // Pit Stop 79 (#821 Epoch 79 c03 `wL=0.97` backward pier walk-off!):
                    // Near any waterfront (`landConf >= 0.30 && (wA>=0.30 || wL>=0.35 || wR>=0.35)`), NEVER walk blind
                    // backward (`ly=+1.0`) off the pier! Pivot & walk directly along `landBearing` onto dry inland road!
                    const C_bo = globalThis.__FSM_DRIVING_CORE__;
                    const geoBo = (C_bo && typeof C_bo.readMinimapGeoShield === "function") ? C_bo.readMinimapGeoShield(ctx.obs) : null;
                    const nearWaterfrontBo = Boolean(
                      geoBo && (geoBo.waterAhead >= 0.30 || geoBo.waterLeft >= 0.35 || geoBo.waterRight >= 0.35)
                    );
                    let boLx = 0.65 * walkSign, boLy = 1.0, boRx = 0.45;
                    if (nearWaterfrontBo) {
                      const inSign = geoBo.safeSign;
                      boLx = Number((0.85 * inSign).toFixed(2));
                      boLy = geoBo.waterAhead >= 0.32 ? 0.0 : -0.65;
                      boRx = Number((0.42 * inSign).toFixed(2));
                      yield { lx: boLx, ly: boLy, rx: boRx, ry: 0, r2: 0, l2: 0, buttons: [], stage: "on_foot", tag: "pos:steal_fail_inland_pivot" };
                    } else {
                      yield { lx: boLx, ly: boLy, rx: boRx, ry: 0, r2: 0, l2: 0, buttons: [], stage: "on_foot", tag: "pos:steal_fail_backout" };
                    }
                    const bodt = stepDt(ctx.obs);
                    deadReckonLockSpatial(ctx.obs, boLy, boRx, bodt, boLx);
                    bo += bodt;
                    // FSM v233g (E370 c06[1035..1119]): If freshly boarded & backing out yields near-zero `mm < 0.45`
                    // & `flow < 0.012` for >=1.20s with `!protagonistStandingVisible`, Jason is ALREADY seated behind palms!
                    if (
                      !nearWaterfrontBo &&
                      Number(globalThis.__FSM_RECENT_BOARDING_NO_EXIT_SEC__) > 0.0 &&
                      !(Number(globalThis.__FSM_PALM_SEATED_IGN_PROBES_USED__) >= 1) &&
                      !(Number(globalThis.__FSM_PALM_SEATED_IGN_COOLDOWN_SEC__) > 0.0) &&
                      ctx.obs &&
                      ctx.obs.protagonistStandingVisible !== true &&
                      !hasDoorExteriorPromptOcrMission(ctx.obs)
                    ) {
                      const hasMmBo = ctx.obs.minimapDiff !== undefined && ctx.obs.minimapDiff !== null && Number.isFinite(Number(ctx.obs.minimapDiff));
                      const hasFlBo = ctx.obs.flowMagMean !== undefined && ctx.obs.flowMagMean !== null && Number.isFinite(Number(ctx.obs.flowMagMean));
                      const dtBo = readDynTruthMission(ctx.obs);
                      if (hasMmBo && Number(ctx.obs.minimapDiff) < 0.45 && (!hasFlBo || Number(ctx.obs.flowMagMean) < 0.012) && (dtBo === null || Number(dtBo.physSpeedMps || 0) < 0.30)) {
                        palmBackoutZeroMmSec += bodt;
                        if ((palmBackoutZeroMmSec + 1e-6) >= 1.20) {
                          palmRescuedInBackout = yield* runPalmOccludedSeatedIgnitionProbeMission();
                          break;
                        }
                      } else {
                        palmBackoutZeroMmSec = 0.0;
                      }
                    }
                  }
                  if (palmRescuedInBackout) {
                    break;
                  }
                  const hoodW0 = Array.isArray(ctx.obs && ctx.obs.upperHoodLCR) && ctx.obs.upperHoodLCR.length >= 3
                    ? ctx.obs.upperHoodLCR
                    : [0.85, 0.85, 0.85];
                  const isPhantomWallOrCart =
                    stage53EmptyAirAfterFail || (
                      Number((ctx.obs && ctx.obs.qteCls) || 0) === 0 &&
                      (Number(hoodW0[1]) < 0.35 || (ctx.obs && ctx.obs.vehFrac !== undefined && Number(ctx.obs.vehFrac) < 0.08))
                    );
                  const escapeTag = isPhantomWallOrCart ? "pos:phantom_steal_road_escape" : "pos:steal_fail_walkaway";
                  if (isPhantomWallOrCart) {
                    summary.lastCarSpotReason = null;
                    summary.lastNearDoorReason = null;
                  }
                  // Pit Stop 40 (#640 Fix B — c02..c05 jammed plaza car loop) + v142-pit167 (#1152 E167 c06/c07 concrete loading-alley wall vault!):
                  // 1) Pulse `cross` (`0.18s` press / `0.18s` release) instead of 100% solid hold so GTA gets real sprint + button rising edges.
                  // 2) When facing a waist-high concrete wall (`uC < 0.42 && D[4] >= 0.45`) OR stalled (`flw < 0.018` / `mot < 1.5` >= 0.85s)
                  //    with sunlit road visible beyond (`maxR >= 0.25 || roadFrac >= 0.15`) and NOT near water, execute a crisp K6-clean
                  //    rising-edge `cross` vault (`pos:phantom_escape_vault_cross`, Iron Law #4: `cross` ONLY, NEVER `square`!) instead of
                  //    backing away (`ly = +0.55`) in circles for 46s! Tall 3m walls (`D[4] < 0.45`) still back out cleanly!
                  const escalatedWalkaway = failedWalkawayCount >= 2;
                  const walkawayDurSec = escalatedWalkaway ? 10.0 : 5.0;
                  let wa = 0;
                  let alleyVaultAttempts = 0;
                  let alleyVaultCooldownSec = 0;
                  let alleyLowFlowSec = 0;
                  let alleyVaultActive = false;
                  let alleyVaultClock = 0;
                  let alleyVaultLx = 0;
                  let alleyVaultRx = 0;
                  // v150-pit177 (#1209/#1210 E177 c01 dark reflective glass alcove dead-end 180° back-out pivot):
                  // Commit to ONE non-oscillating turn sign (`|rx| = 0.45` K6-clean) + backward exit (`ly = +0.95`)
                  // whenever `corridorRoad9` shows zero forward road (`maxR < 0.10`) until sunlit road (`maxR >= 0.35`) appears!
                  let alcoveZeroRoadSec = 0;
                  let alcovePivotActive = false;
                  let alcoveTurnSign = 0;
                  let waSkyFixSec = 0;
                  let waSkyFixActive = false;
                  let palmWaZeroMmSec = palmBackoutZeroMmSec;
                  let palmRescuedInWa = false;
                  while (wa < walkawayDurSec && ctx.obs.s1 === "on_foot") {
                    if (
                      Number(globalThis.__FSM_RECENT_BOARDING_NO_EXIT_SEC__) > 0.0 &&
                      !(Number(globalThis.__FSM_PALM_SEATED_IGN_PROBES_USED__) >= 1) &&
                      !(Number(globalThis.__FSM_PALM_SEATED_IGN_COOLDOWN_SEC__) > 0.0) &&
                      ctx.obs &&
                      ctx.obs.protagonistStandingVisible !== true &&
                      !hasDoorExteriorPromptOcrMission(ctx.obs) &&
                      !isSwimmingWithoutCar(ctx.obs, ctx)
                    ) {
                      const hasMmWaP = ctx.obs.minimapDiff !== undefined && ctx.obs.minimapDiff !== null && Number.isFinite(Number(ctx.obs.minimapDiff));
                      const hasFlWaP = ctx.obs.flowMagMean !== undefined && ctx.obs.flowMagMean !== null && Number.isFinite(Number(ctx.obs.flowMagMean));
                      const dtWaCheck = readDynTruthMission(ctx.obs);
                      const dtWaP0 = (ctx.obs && Number(ctx.obs.dt) > 0 && Number(ctx.obs.dt) < 0.5) ? Number(ctx.obs.dt) : (1 / 30);
                      if (hasMmWaP && Number(ctx.obs.minimapDiff) < 0.45 && (!hasFlWaP || Number(ctx.obs.flowMagMean) < 0.012) && (dtWaCheck === null || Number(dtWaCheck.physSpeedMps || 0) < 0.30)) {
                        palmWaZeroMmSec += dtWaP0;
                        if ((palmWaZeroMmSec + 1e-6) >= 1.20) {
                          palmRescuedInWa = yield* runPalmOccludedSeatedIgnitionProbeMission();
                          break;
                        }
                      } else {
                        palmWaZeroMmSec = 0.0;
                      }
                    }
                    // FSM v232c (#2864 E332 P0 #3): Pull sky-zenith camera (`physPitchDeg >= 10°` -> `< 5°` hysteresis) back to horizon!
                    const dtWaP = readDynTruthMission(ctx.obs);
                    const bWaP = (ctx.obs.bev && typeof ctx.obs.bev === "object") ? ctx.obs.bev : ((ctx.obs.bev25cm && typeof ctx.obs.bev25cm === "object") ? ctx.obs.bev25cm : null);
                    const pitchWa = (dtWaP && Number.isFinite(dtWaP.physPitchDeg))
                      ? dtWaP.physPitchDeg
                      : ((bWaP && Number.isFinite(Number(bWaP.pitchDeg))) ? Number(bWaP.pitchDeg) : NaN);
                    if (Number.isFinite(pitchWa) && pitchWa >= 10.0) waSkyFixActive = true;
                    else if (!Number.isFinite(pitchWa) || pitchWa < 5.0) waSkyFixActive = false;
                    if (waSkyFixActive && waSkyFixSec < 1.20) {
                      globalThis.__SKY_DOWN_NO_UP_COOLDOWN_SEC__ = Math.max(Number(globalThis.__SKY_DOWN_NO_UP_COOLDOWN_SEC__) || 0.0, 3.0);
                      const skyWaAct = { lx: 0, ly: 0, rx: 0, ry: 0.55, r2: 0, l2: 0, buttons: [], stage: "qte_lockpick", tag: "pos:relevel_sky_camera_down" };
                      if (globalThis.__FSM_HFSM__ && typeof globalThis.__FSM_HFSM__.stamp === "function") globalThis.__FSM_HFSM__.stamp(skyWaAct, "1b");
                      cycleYielded = true;
                      yield skyWaAct;
                      const wdtS = stepDt(ctx.obs);
                      wa += wdtS;
                      waSkyFixSec += wdtS;
                      onFootNoVehicleSec += wdtS;
                      continue;
                    }
                    cycleYielded = true;
                    const dtWaProbe = (ctx.obs && Number(ctx.obs.dt) > 0 && Number(ctx.obs.dt) < 0.5) ? Number(ctx.obs.dt) : (1 / 30);
                    if (alleyVaultCooldownSec > 0) {
                      alleyVaultCooldownSec = Math.max(0, alleyVaultCooldownSec - dtWaProbe);
                    }
                    // Pit Stop 21 + Pit Stop 30 (#585) + Pit Stop 40 (#640):
                    // 5.0s (or escalated 10.0s) K6-clean corridor sprint (`cross`) steering strictly toward maxRoadScore!
                    const d9w = Array.isArray(ctx.obs && ctx.obs.corridorDepth9) && ctx.obs.corridorDepth9.length >= 9
                      ? ctx.obs.corridorDepth9
                      : null;
                    const r9w = Array.isArray(ctx.obs && ctx.obs.corridorRoad9) && ctx.obs.corridorRoad9.length >= 9
                      ? ctx.obs.corridorRoad9
                      : null;
                    const hoodW = Array.isArray(ctx.obs && ctx.obs.upperHoodLCR) && ctx.obs.upperHoodLCR.length >= 3
                      ? ctx.obs.upperHoodLCR
                      : [0.85, 0.85, 0.85];
                    let sprintLx = 0.75 * walkSign;
                    let sprintRx = 0.45 * walkSign;
                    let sprintLy = escalatedWalkaway ? -1.0 : -0.95;
                    let maxR = 0;
                    let bestRoadBi = 4;
                    let bestRoadVal = -1;
                    if (d9w) {
                      let bestSc = -1;
                      let bestBi = 4;
                      for (let bi = 0; bi < 9; bi++) {
                        const dVal = Number(d9w[bi]) || 0;
                        const rVal = r9w ? (Number(r9w[bi]) || 0) : 0;
                        if (rVal > maxR) maxR = rVal;
                        if (rVal > bestRoadVal) { bestRoadVal = rVal; bestRoadBi = bi; }
                        // Pit Stop 25 + 30: Road-first escape (`3.0*R + 0.5*D` when `D >= 0.30`; strict road priority on phantom escape)
                        const sc = dVal >= 0.30
                          ? ((isPhantomWallOrCart ? 4.0 : 3.0) * rVal + 0.5 * dVal)
                          : (dVal * 0.25);
                        if (sc > bestSc) { bestSc = sc; bestBi = bi; }
                      }
                      sprintLx = Math.max(-0.85, Math.min(0.85, (bestBi - 4) * 0.22));
                      sprintRx = Math.max(-0.45, Math.min(0.45, sprintLx * 0.50));
                    }
                    // Stage-5.2 Minimap Water Cliff Shield (#762) + Pit Stop 123 (#989 v116-pit123) + v143-pit168 (#1157 nit):
                    // NEVER sprint (`cross`), vault, or run forward (`ly < 0`) off seawalls / post-swim balustrades!
                    const C_geoWa = globalThis.__FSM_DRIVING_CORE__;
                    const geoWa = (C_geoWa && typeof C_geoWa.readMinimapGeoShield === "function") ? C_geoWa.readMinimapGeoShield(ctx.obs) : null;
                    const centerRoadAvgWa = r9w ? (((Number(r9w[3]) || 0) + (Number(r9w[4]) || 0) + (Number(r9w[5]) || 0)) / 3.0) : 1.0;
                    const postSwimBalustradeWa = Boolean(
                      Number.isFinite(globalThis.__POST_SWIM_WATERFRONT_GUARD_SEC__) &&
                      globalThis.__POST_SWIM_WATERFRONT_GUARD_SEC__ > 0 &&
                      centerRoadAvgWa < 0.08
                    );
                    const nearWaterWa = Boolean(
                      (geoWa && (geoWa.cliffActive || geoWa.waterAhead >= 0.15 || (geoWa.waterLeft + geoWa.waterRight) >= 0.70)) ||
                      (Number(ctx.obs && ctx.obs.waterFrac) || 0) >= 0.15 ||
                      postSwimBalustradeWa
                    );
                    if (nearWaterWa) {
                      alleyVaultActive = false;
                      alleyLowFlowSec = 0;
                    }
                    const d4Wa = d9w ? (Number(d9w[4]) || 0) : 0;
                    const rfWa = Number(ctx.obs && ctx.obs.roadFrac) || 0;
                    // v150-pit177 (#1209/#1210 E177 c01): When live `corridorRoad9` is present, strictly require
                    // `maxR >= 0.25` (NEVER vault into floor-to-ceiling reflective glass where `corridorRoad9=[0]*9`
                    // simply because floor glare gave `roadFrac=0.15`!). Fallback to `rfWa >= 0.15` only when `r9w` absent!
                    const roadBeyondWa = r9w ? Boolean(maxR >= 0.25) : Boolean(rfWa >= 0.15);
                    const hasFlowWa = ctx.obs && ctx.obs.flowMagMean !== undefined && ctx.obs.flowMagMean !== null && Number.isFinite(Number(ctx.obs.flowMagMean));
                    const flowWa = hasFlowWa ? Number(ctx.obs.flowMagMean) : 99;
                    const motWa = Number(ctx.obs && (ctx.obs.motionEma !== undefined && ctx.obs.motionEma !== null ? ctx.obs.motionEma : ctx.obs.motion)) || 0;
                    const mzVaultChkWa = globalThis.__FSM_MOUSE_MAZE__;
                    const bevVaultSafeWa = !(mzVaultChkWa && typeof mzVaultChkWa.canSafelyVaultFence === "function") || mzVaultChkWa.canSafelyVaultFence(ctx.obs);
                    const waistHighWallAhead = Boolean(
                      !nearWaterWa &&
                      bevVaultSafeWa &&
                      isPhantomWallOrCart &&
                      d9w &&
                      Number(hoodW[1]) < 0.42 &&
                      d4Wa >= 0.45 &&
                      roadBeyondWa
                    );
                    if (!alleyVaultActive && !nearWaterWa && bevVaultSafeWa && isPhantomWallOrCart && alleyVaultAttempts < 2 && alleyVaultCooldownSec <= 0) {
                      const pushingWallSlow = Boolean(
                        d9w &&
                        sprintLy <= -0.5 &&
                        roadBeyondWa &&
                        d4Wa >= 0.35 &&
                        ((hasFlowWa && flowWa < 0.018) || (motWa < 1.5 && Number(hoodW[1]) < 0.58))
                      );
                      if (pushingWallSlow) {
                        alleyLowFlowSec += dtWaProbe;
                      } else {
                        alleyLowFlowSec = Math.max(0, alleyLowFlowSec - dtWaProbe * 1.5);
                      }
                      if (waistHighWallAhead || (alleyLowFlowSec + 1e-6) >= 0.85) {
                        alleyVaultActive = true;
                        alleyVaultClock = 0;
                        alleyVaultAttempts++;
                        alleyLowFlowSec = 0;
                        alleyVaultLx = bestRoadVal >= 0.25 ? Math.max(-0.30, Math.min(0.30, (bestRoadBi - 4) * 0.10)) : 0;
                        alleyVaultRx = Math.max(-0.20, Math.min(0.20, alleyVaultLx * 0.50));
                      }
                    }
                    if (alleyVaultActive && !nearWaterWa) {
                      // 0.00..0.12s release gap -> 0.12..0.38s crisp X (`cross`) vault -> 0.38..0.95s hop follow-through!
                      const vaultBtns = (alleyVaultClock >= 0.12 && alleyVaultClock < 0.38) ? ["cross"] : [];
                      yield {
                        lx: Number(alleyVaultLx.toFixed(3)),
                        ly: -0.95,
                        rx: Number(alleyVaultRx.toFixed(3)),
                        ry: 0,
                        r2: 0,
                        l2: 0,
                        buttons: vaultBtns,
                        stage: "on_foot",
                        tag: "pos:phantom_escape_vault_cross",
                      };
                      const vdtWa = stepDt(ctx.obs);
                      wa += vdtWa;
                      alleyVaultClock += vdtWa;
                      if (alleyVaultClock >= 0.95) {
                        alleyVaultActive = false;
                        alleyVaultCooldownSec = 1.4;
                      }
                      continue;
                    }
                    var waBtns = isPhantomWallOrCart
                      ? (((wa % 0.36) < 0.18) ? ["cross"] : [])
                      : ["cross"];
                    let waTagNow = escapeTag;
                    if (nearWaterWa) {
                      alcovePivotActive = false;
                      alcoveZeroRoadSec = 0;
                    } else if (d9w && r9w) {
                      if (maxR < 0.10) {
                        alcoveZeroRoadSec += dtWaProbe;
                        if (!alcovePivotActive && (isPhantomWallOrCart || (alcoveZeroRoadSec + 1e-6) >= 0.40)) {
                          alcovePivotActive = true;
                          if (alcoveTurnSign === 0) {
                            const hLAlc = Number(hoodW[0]) || 0;
                            const hRAlc = Number(hoodW[2]) || 0;
                            alcoveTurnSign = (hRAlc > hLAlc + 0.08) ? 1.0 : ((hLAlc > hRAlc + 0.08) ? -1.0 : walkSign);
                          }
                        }
                      } else if (maxR >= 0.35) {
                        alcovePivotActive = false;
                        alcoveZeroRoadSec = 0;
                      }
                    }
                    if (geoWa && (geoWa.cliffActive || (Math.max(geoWa.waterLeft, geoWa.waterRight) >= 0.70 && geoWa.waterAhead >= 0.15))) {
                      sprintLx = geoWa.cliffLx;
                      sprintRx = geoWa.cliffRx;
                      sprintLy = Math.max(0.0, geoWa.cliffLy);
                      waBtns = [];
                    } else if (geoWa && (geoWa.waterAhead >= 0.15 || (geoWa.waterLeft + geoWa.waterRight) >= 0.70)) {
                      sprintLx = geoWa.safeSign * 0.80;
                      sprintRx = geoWa.safeSign * 0.40;
                      sprintLy = geoWa.waterAhead >= 0.15 ? 0.0 : -0.35;
                      waBtns = [];
                    } else if (alcovePivotActive && !nearWaterWa) {
                      // v150-pit177 (#1209/#1210 E177 c01): Dead-end zero-road dark glass alcove -> commit to a
                      // single-direction K6-clean 180° back-out & pivot (`ly=+0.95`, `|rx|=0.45`, `buttons=[]`)
                      // until sunlit street (`maxR >= 0.35`) re-appears instead of sprinting into solid glass!
                      sprintLx = 0.85 * alcoveTurnSign;
                      sprintRx = 0.45 * alcoveTurnSign;
                      sprintLy = 0.95;
                      waBtns = [];
                      waTagNow = "pos:alcove_deadend_uturn_escape";
                    } else if (d9w && isPhantomWallOrCart && Number(hoodW[1]) < 0.32) {
                      // Tall 3m solid wall (`D[4] < 0.45`) OR already tried 2 vaults -> back out cleanly without holding `cross`!
                      const openDir = Number(hoodW[2]) >= Number(hoodW[0]) ? 1.0 : -1.0;
                      sprintLx = 0.85 * openDir;
                      sprintRx = 0.45 * openDir;
                      sprintLy = 0.55;
                      waBtns = [];
                    } else if (d9w && isPhantomWallOrCart && maxR < 0.10 && Math.abs(sprintLx) < 0.35) {
                      sprintRx = 0.45 * walkSign;
                    }
                    const waActOut = {
                      lx: Number(sprintLx.toFixed(3)),
                      ly: sprintLy,
                      rx: Number(sprintRx.toFixed(3)),
                      ry: 0,
                      r2: 0,
                      l2: 0,
                      buttons: waBtns,
                      stage: "on_foot",
                      tag: waTagNow,
                    };
                    if (
                      (waTagNow === "pos:phantom_steal_road_escape" || waTagNow === "pos:steal_fail_walkaway") &&
                      globalThis.__FSM_HFSM__ && typeof globalThis.__FSM_HFSM__.stamp === "function"
                    ) {
                      globalThis.__FSM_HFSM__.stamp(waActOut, "3f");
                    }
                    yield waActOut;
                    const wadt = stepDt(ctx.obs);
                    deadReckonLockSpatial(ctx.obs, sprintLy, sprintRx, wadt, sprintLx);
                    wa += wadt;
                    // Early exit once cleanly vaulted onto open sunlit road with a real car visible!
                    if (
                      alleyVaultAttempts >= 1 &&
                      wa >= 3.5 &&
                      rfWa >= 0.28 &&
                      maxR >= 0.60 &&
                      Number(hoodW[1]) >= 0.55 &&
                      (!hasFlowWa || flowWa >= 0.020) &&
                      (Number(ctx.obs && ctx.obs.vehFrac) || 0) >= 0.08
                    ) {
                      break;
                    }
                  }
                  if (palmRescuedInWa) {
                    break;
                  }
                  // Pit Stop 34 (#603 Fix A) + Pit Stop 123 (#989 v116-pit123) + v150-pit177: Guarded auto-horizon jog!
                  // FSM v232d + FSM v232i (#2951 P1 #1B): Guarantee `>= 3` ticks & `>= 0.15s` `1b` after `3f` (`0` `3f->2*`)!
                  armPost3f1bBarrier(3, 0.15);
                  // Skip forward jog (`ly = -0.95`) if `corridorRoad9` STILL shows zero forward road (`maxR < 0.12`)
                  // so we NEVER walk straight back into a dark glass doorway alcove (`E177 c01 f=3133..3170`)!
                  const r9PostJog = Array.isArray(ctx.obs && ctx.obs.corridorRoad9) && ctx.obs.corridorRoad9.length >= 9
                    ? ctx.obs.corridorRoad9 : null;
                  const centerMaxRPostJog = r9PostJog
                    ? Math.max(Number(r9PostJog[3]) || 0, Number(r9PostJog[4]) || 0, Number(r9PostJog[5]) || 0)
                    : 1.0;
                  if (relevelHorizonTotalSec < 4.0 && centerMaxRPostJog >= 0.15) {
                    let jogPost = 0;
                    while (jogPost < 1.0 && ctx.obs && ctx.obs.s1 === "on_foot") {
                      cycleYielded = true;
                      const C_jp = globalThis.__FSM_DRIVING_CORE__;
                      const geoJp = (C_jp && typeof C_jp.readMinimapGeoShield === "function") ? C_jp.readMinimapGeoShield(ctx.obs) : null;
                      if (geoJp && (geoJp.cliffActive || geoJp.waterAhead >= 0.20 || geoJp.waterLeft >= 0.40 || geoJp.waterRight >= 0.40)) {
                        yield { lx: geoJp.cliffLx, ly: Math.max(0.0, geoJp.cliffLy), rx: geoJp.cliffRx, ry: 0, r2: 0, l2: 0, buttons: [], stage: "on_foot", tag: "pos:relevel_horizon_jog" };
                      } else {
                        yield { lx: 0, ly: -0.95, rx: 0, ry: 0, r2: 0, l2: 0, buttons: [], stage: "on_foot", tag: "pos:relevel_horizon_jog" };
                      }
                      const jpdt = stepDt(ctx.obs);
                      jogPost += jpdt;
                      relevelHorizonTotalSec += jpdt;
                      onFootNoVehicleSec += jpdt;
                    }
                  }
                }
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
                cycleMissedSteal = true;
                break;
              }
            } else {
              // FSM v232x (#3171/#3172 E359 c02 f=1495->1496 exact path):
              // When search exits (`already_in_vehicle` or `emptyAirNoDoorOnLive` with `vf=0.069`) while raw `s1 === "in_vehicle"`
              // under top-down roof camera (`physSeatedInCar === false`), run the K6-clean chase-cam snap probe right here
              // before falling out of Stage 2 with `alreadyInVehicle === false`!
              if (
                !globalShadow &&
                ctx.obs &&
                ctx.obs.s1 === "in_vehicle" &&
                !isAlreadyInVehicle(ctx.obs) &&
                !isOnFootFalseInVehicleVetoMission(ctx.obs) &&
                !isSwimmingWithoutCar(ctx.obs, ctx) &&
                !isSunnyFalseSeatedOverrideActive(ctx.obs, 0)
              ) {
                const elseTdRes = yield* runTopDownSeatCamRelevelProbe();
                if (elseTdRes && elseTdRes.yielded) cycleYielded = true;
                if (elseTdRes && elseTdRes.seatedNow) {
                  causalVehicleLatched = true;
                  lastCycleWasOnFoot = false;
                  consecutiveTopDownInVehProbes = 0;
                  consecutiveMissionIdleTicks = 0;
                }
              }
              summary.alreadyInVehicle = isAlreadyInVehicle(ctx.obs) && (causalVehicleLatched || !isUncorroboratedIndoorInVehFlicker(ctx.obs));
              break;
            }
          }
          if (cycleMissedSteal) break;
        }

        // Stage 3a: post-steal / post-hotwire getaway & camera-swing bridge (ONLY after a fresh steal/hotwire):
        // Round 4 (#334): after qte_lockpick hotwires ignition, camera swings from top-down/front-hood to chase view (~2.0-2.5s)
        // during which S1 can briefly blip "on_foot". Hold getaway throttle through brief "on_foot" blips when hotwiredThisCycle
        // so Stage 3 (set_paynspray_waypoint + driving) NEVER gets skipped or re-calls steal_car(triangle)!
        const hotwiredThisCycle = Boolean(
          stoleThisCycle &&
          summary.steal &&
          (summary.steal.hotwired || summary.steal.seatedByDriveProbe || summary.hotwireCount > 0)
        );
        if (stoleThisCycle && summary.steal && summary.steal.seatedByDriveProbe === true) {
          globalThis.__FSM_VEHICLE_EVER_MOVED__ = true;
        }
        const liveOvGetaway = getLiveMissionParams();
        const effGetawayCfgSec = (liveOvGetaway && liveOvGetaway.postStealGetawaySec !== undefined && Number.isFinite(Number(liveOvGetaway.postStealGetawaySec)))
          ? Number(liveOvGetaway.postStealGetawaySec)
          : Number(o.postStealGetawaySec);
        if (!globalShadow && isSwimmingWithoutCar(ctx.obs, ctx)) {
          markIntentionalExitOrDragout();
          clearDistantWaypointLock();
          causalVehicleLatched = false;
          clearDeadEngineAndEverMovedMissionGlobals();
          stoleThisCycle = false;
          yield* safeCall(ctx, "swim_to_shore_sf", Object.assign({ maxDurationSec: 22.0 }, c.swim || {}));
          if (_safeCallLastYielded) cycleYielded = true;
          if (!continuous) {
            return { ok: false, stage: "swim_to_shore_sf", reason: "swimming_without_car", summary: summary };
          }
          if (!_safeCallLastYielded) {
            yield { lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0, buttons: [], stage: "on_foot", tag: "pos:fsm_zero_yield_guard" };
            cycleYielded = true;
          }
          continue;
        }
        let seatedGetawaySec = 0;
        if (
          stoleThisCycle &&
          !globalShadow &&
          ctx.obs.s1 !== "menu" &&
          (ctx.obs.s1 === "in_vehicle" || hotwiredThisCycle || effGetawayCfgSec > 0) &&
          (effGetawayCfgSec > 0 || (hotwiredThisCycle && c.postStealGetawaySec === undefined))
        ) {
          const baseGetaway = effGetawayCfgSec > 0 ? effGetawayCfgSec : 0;
          // FSM v225i (#2347 P0 #1 — E293 c05->c06 post-carjack Map pause letting angry owner yank Jason out!):
          // On live PS5 telemetry (`bev`/`egoSpeed`/`minimapDiff` present or `hotwiredThisCycle`, default prod config
          // `c.postStealGetawaySec === undefined`), drive away FIRST (`>= 4.0s` seated OR `>= 25m` displacement /
          // `>= 1.5s` sustained `egoSpeed >= 0.25` once `>= 2.0s` seated, capped at `6.5s` max) BEFORE opening Pause Map!
          const gInitObs = ctx.obs || {};
          const hasLiveTelemetryGetaway = Boolean(
            hotwiredThisCycle ||
            (gInitObs.bev && typeof gInitObs.bev === "object") ||
            (gInitObs.bev25cm && typeof gInitObs.bev25cm === "object") ||
            (gInitObs.egoSpeed !== undefined && gInitObs.egoSpeed !== null && Number.isFinite(Number(gInitObs.egoSpeed))) ||
            (gInitObs.minimapDiff !== undefined && gInitObs.minimapDiff !== null && Number.isFinite(Number(gInitObs.minimapDiff)) && Number(gInitObs.minimapDiff) > 0)
          );
          const isProdDefaultGetaway = Boolean(
            hasLiveTelemetryGetaway &&
            c.postStealGetawaySec === undefined
          );
          // FSM v235a Pillar 1 (Anti-Drag-Out Post-Steal Getaway Separation):
          // On live GPU `obs.dynamicTruth` production steals, accelerate decisively away (`>= 4.0-5.0s`
          // real forward motion / `>= 35-50m` separation, BEV-safe `r2` up to `0.78`, `0% r2+l2`) BEFORE
          // opening Pause Map so the carjacked NPC is left far behind — while keeping clean early breakaway
          // on dead engine (`1.20s`, Unit #695/Gate #99) or blocked wall (`>= 2` failed reverses)!
          const hasDynTruthGetaway = readDynTruthMission(gInitObs) !== null;
          const prodBoldGetaway = Boolean(isProdDefaultGetaway && hasDynTruthGetaway);
          const getawayCap = prodBoldGetaway
            ? Math.min(Math.max(baseGetaway, 5.0), 6.0)
            : (isProdDefaultGetaway
              ? Math.min(Math.max(baseGetaway, 4.0), 6.0)
              : (hotwiredThisCycle && c.postStealGetawaySec === undefined
                ? Math.min(Math.max(baseGetaway, 2.5), 4.0)
                : Math.min(Math.max(baseGetaway, 0), 4.0)));
          // v191 (E222 c06@4308..c07@4 premature Map open 0.08s after steal_getaway -> `無載具可出售` 11s waste):
          // Climbing into the stolen car consumes ~1.1s of `gt` while `s1 === "on_foot"`. Guarantee at least `1.5s`
          // (or `4.0s` / `4.5s` v235a default production anti-carjack escape unless separation achieved!)
          // of ACTUAL seated `s1 === "in_vehicle"` driving before opening Pause Map!
          const minSeatedGetawaySec = (c.postStealGetawaySec !== undefined && Number(c.postStealGetawaySec) < 1.5)
            ? Math.max(0, Number(c.postStealGetawaySec))
            : (prodBoldGetaway ? 4.5 : (isProdDefaultGetaway ? 4.0 : (getawayCap > 0 ? 1.5 : 0)));
          const maxGetawaySeatedCap = prodBoldGetaway
            ? 7.5
            : (isProdDefaultGetaway
              ? 6.5
              : Math.min(4.2, Math.max(getawayCap, minSeatedGetawaySec) + 1.5));
          const getawayR2 = Math.min(Math.max(Number(o.postStealGetawayR2) || 0.65, 0.2), 1.0);
          const getawayExplicitR2 = c.postStealGetawayR2 !== undefined && c.postStealGetawayR2 !== null && Number.isFinite(Number(c.postStealGetawayR2));
          let gt = 0;
          let getawayDispM = 0;
          let getawayRealMoveSec = 0;
          let getawayFastSec = 0;
          let getawayHighMmSec = 0;
          let getawayBusRollSec = 0;
          let getawayUnignitedPushSec = 0.0;
          let getawayNeedsUnignitedRingRetry = false;
          const getawayCbfState = { parallaxDwellSec: 0.0, emaParFrontMinM: 32.0, stallRevSec: 0.0 };
          const MPC_G = globalThis.__FSM_LATTICE_MPC__;
          const getawayMpcState = (MPC_G && typeof MPC_G.createMpcState === "function") ? MPC_G.createMpcState() : null;
          let getawayBrakePulseSec = 0;
          let getawayBrakeCooldownSec = 0;
          let getawayBoldRevLeftSec = 0;
          let getawayBoldRevDir = 1;
          let getawayBoldTurnoutLeftSec = 0;
          let getawayBoldRevSawMotion = false;
          let getawayFailedRevCount = 0;
          let getawayBlockedNoRearSec = 0.0;
          let getawayBlockedWallAbort = false;
          const isSeatedGetawayNow = () => {
            const dtChk = readDynTruthMission(ctx.obs);
            if (dtChk !== null) return dtChk.physSeatedInCar === true;
            return Boolean(ctx.obs && ctx.obs.s1 === "in_vehicle");
          };
          const hasClearedOwnerAway = () => {
            if (!isProdDefaultGetaway) return false;
            if (prodBoldGetaway) {
              return Boolean(
                seatedGetawaySec >= 4.0 &&
                (getawayDispM >= 50.0 || (getawayRealMoveSec >= 4.0 && getawayDispM >= 35.0))
              );
            }
            return Boolean(
              seatedGetawaySec >= 2.0 &&
              (getawayDispM >= 25.0 || getawayFastSec >= 1.5)
            );
          };
          while (
            !getawayBlockedWallAbort &&
            !hasClearedOwnerAway() &&
            (gt < getawayCap || (isSeatedGetawayNow() && seatedGetawaySec < minSeatedGetawaySec && gt < maxGetawaySeatedCap)) &&
            ctx.obs.s1 !== "menu" &&
            (isSeatedGetawayNow() || hotwiredThisCycle || gt < 1.8)
          ) {
            if (isSwimmingWithoutCar(ctx.obs, ctx)) {
              causalVehicleLatched = false;
              clearDeadEngineAndEverMovedMissionGlobals();
              break;
            }
            const dynTruthG = readDynTruthMission(ctx.obs);
            updatePostSwitchSeatAndHighEgoLatchMission(ctx.obs, 0);
            if (dynTruthG !== null && dynTruthG.physSeatedInCar === false && gt >= 0.15) {
              // FSM v232h (#2933 E337 P0 #1A — c08 t=6.31..6.59s post-switch_seat `bold_getaway_seat_wait` 0.28s abort cure!):
              // After `3b` `switch_seat` (or sustained high-`egoCov` seated engine-off), NEVER abort back to `1d`/`INT-4`
              // `mouse_maze` — immediately run `3d` (R) ignition (`>= 2.2s` hold) + `r2=0.55` crank probe!
              if (
                !globalShadow &&
                seatedEngineOffIgnAttempts < 2 &&
                ctx.obs &&
                ctx.obs.protagonistStandingVisible !== true &&
                !hasDoorExteriorPromptOcrMission(ctx.obs) && (
                  Number(globalThis.__FSM_POST_SWITCH_SEAT_IGNITION_SEC__) > 0.0 ||
                  Number(globalThis.__FSM_SEATED_HIGH_EGOCOV_SEC__) >= 1.5
                )
              ) {
                const rescuedGetaway = yield* runSeatedEngineOffIgnitionAndCrankMission();
                if (rescuedGetaway) {
                  seatedGetawaySec = Math.max(seatedGetawaySec, 0.5);
                  continue;
                }
              }
              break;
            }
            // FSM v230g (#2449 — E303 c03 t=16.12s on_foot `cov=0.12` false `pos:steal_getaway` r2=0.27 cure!):
            // Never press R2 in `steal_getaway` while clearly on foot with no seated chase-cam car!
            if (
              dynTruthG === null &&
              gt >= 0.15 &&
              ctx.obs.s1 === "on_foot" &&
              ctx.obs.traffic && typeof ctx.obs.traffic === "object" &&
              ctx.obs.traffic.egoCarVisible !== undefined &&
              !(ctx.obs.traffic.egoCarVisible === true && (Number(ctx.obs.traffic.egoCarCoverage) || 0) >= 0.35)
            ) {
              break;
            }
            const hood = Array.isArray(ctx.obs.upperHoodLCR) && ctx.obs.upperHoodLCR.length >= 3
              ? ctx.obs.upperHoodLCR
              : [0.85, 0.85, 0.85];
            const uL = Number(hood[0]);
            const uC = Number(hood[1]);
            const uR = Number(hood[2]);
            if (dynTruthG === null && uC < 0.25 && ctx.obs.s1 === "in_vehicle") break;
            let getawayLx = 0;
            let getawayOutR2 = uC < 0.25 ? 0 : getawayR2;
            let getawayOutL2 = 0;
            let getawayTag = "pos:steal_getaway";
            const gdtPre = (ctx.obs && ctx.obs.dt !== undefined && ctx.obs.dt !== null && Number.isFinite(Number(ctx.obs.dt)))
              ? Math.min(Math.max(Number(ctx.obs.dt), 0.005), 0.10)
              : 0.033;
            if (dynTruthG !== null) {
              // FSM v231 (#2780 P1 #1) + FSM v235a Pillar 1 (Extended Anti-Drag-Out Bold-Drive Getaway):
              // When GPU `obs.dynamicTruth` is present, accelerate decisively away (`r2` up to `0.78` on open
              // road, BEV-CBF safe & `0% r2+l2`) to build `>= 35-50m` / `>= 4.0-5.0s` separation BEFORE opening
              // Pause Map! Keep crisp reverse juke (`1.10s`, `l2=0.65`, `|lx|=0.80`) -> turnout (`1.20s`, `r2=0.62`)
              // on blocked wall/bumper while engine is active (never interfering with dead-engine `1.20s` breakaway!),
              // and break cleanly after `>= 2` failed reverse cycles on a dead-end wall so `5c` handles full unstuck!
              if (dynTruthG.physSeatedInCar === false) {
                getawayLx = 0.0;
                getawayOutR2 = 0.0;
                getawayOutL2 = 0.0;
                getawayTag = "pos:bold_getaway_seat_wait";
              } else {
                const bevGa = (ctx.obs && ctx.obs.bev && typeof ctx.obs.bev === "object")
                  ? ctx.obs.bev
                  : ((ctx.obs && ctx.obs.bev25cm && typeof ctx.obs.bev25cm === "object") ? ctx.obs.bev25cm : null);
                const fwdArcsGa = (bevGa && Array.isArray(bevGa.fwdArcClearM) && bevGa.fwdArcClearM.length >= 7) ? bevGa.fwdArcClearM : null;
                const revArcsGa = (bevGa && Array.isArray(bevGa.revArcClearM) && bevGa.revArcClearM.length >= 3) ? bevGa.revArcClearM : null;
                const l5Ga = Boolean(bevGa && bevGa.l5ContactLocked === true);
                const minTtcGa = (bevGa && Number.isFinite(Number(bevGa.minTtcSec)) && Number(bevGa.minTtcSec) > 0.05)
                  ? Number(bevGa.minTtcSec)
                  : 99.0;
                let maxFwdGa = Number.isFinite(Number(dynTruthG.physBestClearM)) ? Math.max(0.0, Number(dynTruthG.physBestClearM)) : 6.0;
                if (fwdArcsGa) {
                  let mxA = 0.0;
                  for (let fi = 0; fi < 7; fi++) {
                    const fv = Number.isFinite(Number(fwdArcsGa[fi])) ? Math.max(0.0, Number(fwdArcsGa[fi])) : 0.0;
                    if (fv > mxA) mxA = fv;
                  }
                  maxFwdGa = Math.max(maxFwdGa, mxA);
                }
                let bestRevGa = (bevGa && Number.isFinite(Number(bevGa.bestRevClearM))) ? Math.max(0.0, Number(bevGa.bestRevClearM)) : 4.0;
                if (revArcsGa) {
                  bestRevGa = Math.max(
                    Number.isFinite(Number(revArcsGa[0])) ? Math.max(0.0, Number(revArcsGa[0])) : 0.0,
                    Number.isFinite(Number(revArcsGa[1])) ? Math.max(0.0, Number(revArcsGa[1])) : 0.0,
                    Number.isFinite(Number(revArcsGa[2])) ? Math.max(0.0, Number(revArcsGa[2])) : 0.0
                  );
                }
                const targetSteerGa = Math.max(-1.0, Math.min(1.0, Number(dynTruthG.physBestOpenSteer) || 0.0));
                const chosenIdxGa = Math.max(0, Math.min(6, Math.round(((targetSteerGa + 1.0) * 0.5) * 6.0)));
                const chosenClrGa = fwdArcsGa
                  ? (Number.isFinite(Number(fwdArcsGa[chosenIdxGa])) ? Number(fwdArcsGa[chosenIdxGa]) : maxFwdGa)
                  : maxFwdGa;
                const wallBlockedGa = Boolean(
                  dynTruthG.physEngineActive === true && (
                    (dynTruthG.physStuckPushing === true && dynTruthG.physSpeedMps < 2.0) ||
                    (l5Ga && dynTruthG.physSpeedMps < 1.5) ||
                    (chosenClrGa < 2.2 && maxFwdGa < 2.5 && dynTruthG.physSpeedMps < 1.5)
                  )
                );
                if (
                  getawayBoldRevLeftSec <= 0 &&
                  getawayBoldTurnoutLeftSec <= 0 &&
                  wallBlockedGa
                ) {
                  if (bestRevGa >= 1.8) {
                    getawayBlockedNoRearSec = 0.0;
                    getawayBoldRevDir = dynTruthG.physBestRevDir !== 0
                      ? (dynTruthG.physBestRevDir >= 0 ? 1 : -1)
                      : (targetSteerGa >= 0 ? -1 : 1);
                    getawayBoldRevLeftSec = 1.10;
                    getawayBoldTurnoutLeftSec = 1.20;
                    getawayBoldRevSawMotion = false;
                  } else if (prodBoldGetaway) {
                    getawayBlockedNoRearSec += gdtPre;
                    if ((getawayBlockedNoRearSec + 1e-6) >= 1.20 && getawayDispM < 8.0) {
                      getawayBlockedWallAbort = true;
                      break;
                    }
                  }
                } else if (!wallBlockedGa) {
                  getawayBlockedNoRearSec = 0.0;
                }
                const openRoadMaxR2Ga = getawayExplicitR2 ? Math.max(0.42, Math.min(0.82, getawayR2)) : 0.78;
                let boldGetawayR2;
                const absStGa = Math.abs(targetSteerGa);
                if (!l5Ga && chosenClrGa >= 6.5 && minTtcGa > 2.2 && absStGa <= 0.28) {
                  boldGetawayR2 = openRoadMaxR2Ga;
                } else if (!l5Ga && chosenClrGa >= 4.5 && minTtcGa > 1.6) {
                  const turnTaperGa = Math.max(0.0, Math.min(1.0, absStGa / 0.85));
                  boldGetawayR2 = Math.min(openRoadMaxR2Ga, Number((0.72 - 0.16 * turnTaperGa).toFixed(4)));
                } else if (!l5Ga && chosenClrGa >= 2.2) {
                  const ttcTaperGa = minTtcGa <= 1.6 ? Math.max(0.55, Math.min(1.0, (minTtcGa - 0.6) / 1.0)) : 1.0;
                  boldGetawayR2 = Math.max(0.42, Math.min(openRoadMaxR2Ga, Number((0.54 * ttcTaperGa).toFixed(4))));
                } else if (minTtcGa <= 1.0 && chosenClrGa < 1.5 && dynTruthG.physEngineActive === true && !dynTruthG.physMoving) {
                  boldGetawayR2 = 0.0;
                } else {
                  // Keep >= 0.42 during moving side-scrape / unignited crank (preserves FSM v231 & Unit #695!)
                  boldGetawayR2 = Math.max(0.42, Math.min(0.52, getawayR2));
                }
                if (getawayBoldRevLeftSec > 0) {
                  if (revArcsGa && bestRevGa < 1.2) {
                    getawayBoldRevLeftSec = 0.0;
                  } else {
                    getawayBoldRevLeftSec = Math.max(0.0, getawayBoldRevLeftSec - gdtPre);
                    if (dynTruthG.physMoving && dynTruthG.physSpeedMps >= 1.2) {
                      getawayBoldRevSawMotion = true;
                    }
                    getawayLx = Math.max(-1.0, Math.min(1.0, 0.80 * getawayBoldRevDir));
                    getawayOutR2 = 0.0;
                    getawayOutL2 = 0.65;
                    getawayTag = "pos:bold_getaway_reverse";
                    if (getawayBoldRevLeftSec <= 0.0 && !getawayBoldRevSawMotion) {
                      getawayFailedRevCount++;
                      if (prodBoldGetaway && getawayFailedRevCount >= 2 && getawayDispM < 8.0) {
                        getawayBlockedWallAbort = true;
                      }
                    }
                  }
                }
                if (getawayBoldRevLeftSec <= 0 && getawayBoldTurnoutLeftSec > 0 && getawayTag !== "pos:bold_getaway_reverse") {
                  getawayBoldTurnoutLeftSec = Math.max(0.0, getawayBoldTurnoutLeftSec - gdtPre);
                  getawayLx = Math.max(-1.0, Math.min(1.0, -0.72 * getawayBoldRevDir));
                  getawayOutR2 = Math.max(0.42, Math.min(0.62, boldGetawayR2));
                  getawayOutL2 = 0.0;
                  getawayTag = "pos:bold_getaway_turnout";
                } else if (getawayTag !== "pos:bold_getaway_reverse") {
                  getawayLx = targetSteerGa;
                  getawayOutR2 = boldGetawayR2;
                  getawayOutL2 = 0.0;
                  getawayTag = "pos:bold_steal_getaway";
                }
                if (!Number.isFinite(getawayLx)) getawayLx = 0.0;
                if (getawayOutL2 > 0.05) getawayOutR2 = 0.0;
                else if (getawayOutR2 > 0.05) getawayOutL2 = 0.0;
              }
            } else {
            const C = globalThis.__FSM_DRIVING_CORE__;
            let egoGSpd = (ctx.obs.egoSpeed !== undefined && ctx.obs.egoSpeed !== null && Number.isFinite(Number(ctx.obs.egoSpeed)))
              ? Math.max(0.0, Number(ctx.obs.egoSpeed))
              : 0.0;
            let egoGHas = Boolean(ctx.obs.egoSpeed !== undefined && ctx.obs.egoSpeed !== null && Number.isFinite(Number(ctx.obs.egoSpeed)));
            if (C && C.hasActiveCorridorSensors(ctx.obs)) {
              const liveCfgG = C.readCorridorLiveConfig("opt_a_toggle_shield", {
                takeoverActConf: 1.01, takeoverOodConf: 1.01,
                wRoad: 0.40, wNav: 0.40, wCenter: 0.20,
                wRoadNoNav: 0.60, wCenterNoNav: 0.40,
                corridorCruiseR2: getawayR2, corridorSteerGain: 0.85,
                maxSteer: 0.85, minBinClearance: 0.35, hoodNearThresh: 0.56, egoHighSpeedThresh: 0.35,
              }, null, true);
              const egoG = C.detectV33EgoSpeed(ctx.obs, false);
              egoGSpd = egoG.egoSpeed;
              egoGHas = egoG.hasEgoField;
              const cActG = C.computeCorridorSteerAndThrottle(
                ctx.obs, uL, uC, uR, liveCfgG.corridorParams, egoG.egoSpeed, egoG.hasEgoField, null
              );
              getawayLx = Number(cActG.lx) || 0;
            } else if (Math.abs(uR - uL) >= 0.08) {
              getawayLx = Math.max(-0.50, Math.min(0.50, (uR - uL) * 1.2));
            }
            // FSM v222 (#2150/#2151 — Plug 97/110 E285 c07 pos:steal_getaway CBF leaks!):
            // Route pos:steal_getaway through the unified final-stage BEV CBF so getaway NEVER slams r2=0.65
            // into a <5.5m blocked arc when an open escape arc exists, with strict 0.0000% r2+l2 mutual exclusion!
            if (getawayBrakeCooldownSec > 0) {
              getawayBrakeCooldownSec = Math.max(0, getawayBrakeCooldownSec - gdtPre);
            }
            const optHelpersG = globalThis.__FSM_BEV_CBF__ || globalThis.__FSM_OPT_A_HELPERS__;
            const bevG = (ctx.obs && ctx.obs.bev && typeof ctx.obs.bev === "object")
              ? ctx.obs.bev
              : ((ctx.obs && ctx.obs.bev25cm && typeof ctx.obs.bev25cm === "object") ? ctx.obs.bev25cm : null);
            // FSM v225 (#2265): Wire Unified Lattice MPC into post-steal getaway whenever 112x64/96x64 BEV grid
            // OR indoor multi-story concrete garage is active, keeping BEV CBF as final un-bypassable safety backstop!
            let getawayMpcRevExempt = false;
            if (bevG && MPC_G && typeof MPC_G.planLatticeMPC === "function" && getawayMpcState) {
              const mpcGridG = typeof MPC_G.extractGrid === "function" ? MPC_G.extractGrid(bevG) : null;
              const indoorGarageG = Boolean(
                typeof MPC_G.detectIndoorGarageMode === "function" &&
                MPC_G.detectIndoorGarageMode(ctx.obs, bevG, mpcGridG, getawayMpcState, gdtPre)
              );
              const mpcSummaryFallbackG = Boolean(
                bevG.bev3dVoxelActive === true &&
                Array.isArray(bevG.fwdArcClearM) &&
                bevG.fwdArcClearM.length >= 7 && (
                  indoorGarageG ||
                  String(bevG.bevSubVersion || "").indexOf("3.7") === 0
                )
              );
              if (mpcGridG !== null || indoorGarageG || mpcSummaryFallbackG) {
                const cbfStateG = (optHelpersG && typeof optHelpersG.getSharedRevWindowState === "function")
                  ? optHelpersG.getSharedRevWindowState()
                  : null;
                const mpcActG = MPC_G.planLatticeMPC(
                  Object.assign({}, ctx.obs, {
                    dt: gdtPre,
                    egoSpeed: egoGHas ? egoGSpd : 0.0,
                    extRevBurstSec: cbfStateG ? (Number(cbfStateG.burstSec) || 0.0) : 0.0,
                    extRevCooldownSec: cbfStateG ? (Number(cbfStateG.burstCooldownSec) || 0.0) : 0.0,
                  }),
                  getawayMpcState,
                  { indoorGarage: indoorGarageG, maxCruiseStepLx: 0.14, enableRearPeek: false, enforceSharedRevBurstCap: true }
                );
                const mTagG = String(mpcActG && mpcActG.tag ? mpcActG.tag : "pos:mpc_steal_getaway");
                if (mTagG.indexOf("pos:mpc_reset:") !== 0) {
                  getawayLx = Number(mpcActG.lx) || 0;
                  getawayOutR2 = Math.min(Number(mpcActG.r2) || 0, indoorGarageG ? 0.28 : getawayR2);
                  getawayOutL2 = Number(mpcActG.l2) || 0;
                  getawayTag = mTagG;
                  getawayMpcRevExempt = Boolean(
                    mTagG.indexOf("mpc_gentle_reverse") >= 0 ||
                    mTagG.indexOf("mpc_garage_rev_escape") >= 0 ||
                    mTagG.indexOf("mpc_rev_stop") >= 0 ||
                    mTagG.indexOf("mpc_rev_brake") >= 0
                  );
                  // FSM v225i (#2347 P0 #1): During urgent post-steal getaway on an open street (`bfc >= 3.5m && cC > 2.25m`),
                  // never let stationary `mpc_traffic_yield`/`mpc_coast`/`mpc_clearance_hold` or low-speed `mpc_emergency_brake`
                  // freeze the car in place while the angry owner sprints to the door (CBF below still enforces hard safety!).
                  const gBfcOpen = Number.isFinite(Number(bevG.bestFwdClearM)) ? Number(bevG.bestFwdClearM) : 0.0;
                  const gCmdOpen = Number.isFinite(Number(bevG.cmdArcClearM)) ? Number(bevG.cmdArcClearM) : 0.0;
                  const gLead = (ctx.obs && ctx.obs.traffic && ctx.obs.traffic.leadCar && typeof ctx.obs.traffic.leadCar === "object") ? ctx.obs.traffic.leadCar : null;
                  const gCloseLead = Boolean(gLead && gLead.present === true && Math.abs(Number(gLead.cx) || 0) <= 0.45 && Number.isFinite(Number(gLead.dist)) && Number(gLead.dist) < 0.22);
                  const gFrozenMpcTag = Boolean(
                    mTagG.indexOf("mpc_traffic_yield") >= 0 ||
                    mTagG.indexOf("mpc_coast") >= 0 ||
                    mTagG.indexOf("mpc_clearance_hold") >= 0 ||
                    mTagG.indexOf("mpc_rear_peek") >= 0 ||
                    (mTagG.indexOf("mpc_emergency_brake") >= 0 && (!egoGHas || egoGSpd < 0.14))
                  );
                  if (!indoorGarageG && !gCloseLead && gFrozenMpcTag && gBfcOpen >= 3.5 && gCmdOpen > 2.25 && !(bevG.cmdArcBlocked === true && gCmdOpen <= 2.25)) {
                    if (((gCmdOpen <= 3.0 && gBfcOpen >= 4.0) || (gCmdOpen < 4.5 && gBfcOpen >= 5.5)) && Number.isFinite(Number(bevG.bestArcSteer))) {
                      getawayLx = Number(bevG.bestArcSteer) || getawayLx;
                    }
                    getawayOutR2 = Math.min(getawayR2, (gBfcOpen >= 5.5 && gCmdOpen >= 5.5) ? 0.42 : 0.32);
                    getawayOutL2 = 0.0;
                    getawayTag = "pos:steal_getaway";
                    getawayMpcRevExempt = false;
                  }
                }
              }
            }
            if (bevG && optHelpersG && typeof optHelpersG.computeFinalBevSafetyCBF === "function") {
              const gHasMmPre = ctx.obs.minimapDiff !== undefined && ctx.obs.minimapDiff !== null && Number.isFinite(Number(ctx.obs.minimapDiff));
              const gMmPre = gHasMmPre ? Number(ctx.obs.minimapDiff) : 99.0;
              const gHasFlPre = ctx.obs.flowMagMean !== undefined && ctx.obs.flowMagMean !== null && Number.isFinite(Number(ctx.obs.flowMagMean));
              const gFlPre = gHasFlPre ? Number(ctx.obs.flowMagMean) : 99.0;
              const gMotPre = Number(ctx.obs.motion) || 0;
              const canBrakeFwdG = Boolean(
                (!gHasMmPre || gMmPre >= 3.0) &&
                gMotPre >= 2.5 &&
                ((!gHasFlPre || gFlPre >= 0.012) || (gHasMmPre && gMmPre >= 5.0 && egoGSpd >= 0.14 && gFlPre >= 0.006))
              );
              const cbfG = optHelpersG.computeFinalBevSafetyCBF({
                bev: bevG,
                state: getawayCbfState,
                dt: gdtPre,
                hasEgoField: egoGHas,
                egoSpeed: egoGSpd,
                actLx: getawayLx,
                actR2: getawayOutR2,
                actL2: getawayOutL2,
                canBrakeFwd: canBrakeFwdG,
                fwdBrakeCooldownSec: getawayBrakeCooldownSec,
                isExempt: getawayMpcRevExempt,
              });
              if (cbfG.applied) {
                getawayLx = cbfG.lx;
                getawayOutR2 = cbfG.r2;
                getawayOutL2 = cbfG.l2;
                if (cbfG.tag && (cbfG.braked || cbfG.r2Cut || cbfG.steerOverridden)) {
                  getawayTag = "pos:" + cbfG.tag;
                }
              }
              if (!getawayMpcRevExempt && getawayOutL2 > 0.05) {
                if (getawayBrakeCooldownSec > 0) {
                  getawayOutL2 = 0.0;
                } else {
                  getawayBrakePulseSec += gdtPre;
                  if ((getawayBrakePulseSec + 1e-6) >= 0.65) {
                    getawayBrakePulseSec = 0;
                    getawayBrakeCooldownSec = 1.20;
                    getawayOutL2 = 0.0;
                  }
                }
              } else if (!getawayMpcRevExempt) {
                getawayBrakePulseSec = Math.max(0, getawayBrakePulseSec - gdtPre * 2.0);
              }
              if (!getawayMpcRevExempt && cbfG.r2Cap < 1.0 && getawayOutR2 > cbfG.r2Cap) {
                getawayOutR2 = cbfG.r2Cap;
              }
              // FSM v225i (#2353 Red-Team P1 cure): Mirror `opt_a_toggle_shield.js` unconditional corroborated-hazard
              // post-CBF clamp inside Stage 3a `steal_getaway` so `cC < 5.5m` (`cmdArcBlocked: false`) NEVER leaks `r2 > 0.35`
              // and `cC <= 2.25m` ALWAYS cuts `r2 = 0.0`!
              if (!getawayMpcRevExempt && bevG) {
                const stG = Number(bevG.staticCells) || 0;
                const dyG = Number(bevG.dynCells) || 0;
                const faG = Number(bevG.farCells) || 0;
                const fsG = Number(bevG.frontStaticMax) || 0;
                const cCG = Number.isFinite(Number(bevG.cmdArcClearM)) ? Number(bevG.cmdArcClearM) : 99.0;
                const bfcG = Number.isFinite(Number(bevG.bestFwdClearM)) ? Number(bevG.bestFwdClearM) : 99.0;
                const zeroGridG = Boolean(cCG <= 0.01 && bfcG <= 0.01 && stG < 4 && dyG < 2 && faG < 4 && fsG < 0.20 && bevG.l5ContactLocked !== true && bevG.wallPinZeroMotion !== true);
                const hasExplicitBlkG = bevG.cmdArcBlocked === true || bevG.cmdArcBlocked === false;
                const corrHazG = Boolean(
                  bevG.cmdArcBlocked === true ||
                  (hasExplicitBlkG && (stG >= 60 || dyG >= 40 || fsG >= 0.30 || bevG.l5ContactLocked === true || bevG.wallPinZeroMotion === true))
                );
                if (!zeroGridG && corrHazG) {
                  const hasFwd7G = Array.isArray(bevG.fwdArcClearM) && bevG.fwdArcClearM.length >= 7;
                  const lxIdxG = Math.max(0, Math.min(6, Math.round(((Number(getawayLx) || 0.0) + 1.0) * 3.0)));
                  const outArcG = hasFwd7G && Number.isFinite(Number(bevG.fwdArcClearM[lxIdxG])) ? Number(bevG.fwdArcClearM[lxIdxG]) : 99.0;
                  const ctrArcG = hasFwd7G && Number.isFinite(Number(bevG.fwdArcClearM[3])) ? Number(bevG.fwdArcClearM[3]) : 99.0;
                  const minClrG = Math.min(cCG, outArcG, Math.abs(Number(getawayLx) || 0.0) <= 0.22 ? ctrArcG : 99.0);
                  if (minClrG <= 2.25 || (bevG.cmdArcBlocked === true && cCG <= 2.40)) {
                    if (getawayOutR2 > 0.0) {
                      getawayOutR2 = 0.0;
                      getawayTag = "pos:bev_cbf_r2_cut";
                    }
                  } else if ((minClrG < 5.5 || (bevG.cmdArcBlocked === true && cCG < 5.5)) && getawayOutR2 > 0.35) {
                    getawayOutR2 = 0.35;
                  }
                }
              }
              if (optHelpersG && typeof optHelpersG.enforceSharedRevCap === "function") {
                const gRevCap = optHelpersG.enforceSharedRevCap(
                  gdtPre,
                  ctx.obs ? ctx.obs.tSec : undefined,
                  Boolean(getawayMpcRevExempt && getawayOutL2 > 0.05),
                  { hard15sCapSec: 3.90 }
                );
                if (gRevCap && gRevCap.cut) {
                  getawayOutL2 = 0.0;
                  getawayOutR2 = 0.0;
                  const gBfcCap = (bevG && Number.isFinite(Number(bevG.bestFwdClearM))) ? Number(bevG.bestFwdClearM) : 0.0;
                  getawayTag = gBfcCap >= 4.0 ? "pos:mpc_rev_stop" : "pos:mpc_clearance_hold";
                }
              }
              if (getawayOutL2 > 0.05) getawayOutR2 = 0.0;
              else if (getawayOutR2 > 0.05) getawayOutL2 = 0.0;
            }
            }
            cycleYielded = true;
            yield {
              lx: getawayLx,
              ly: 0,
              rx: 0,
              ry: 0,
              r2: getawayOutR2,
              l2: getawayOutL2,
              buttons: [],
              stage: "driving",
              tag: getawayTag,
            };
            const gdt = stepDt(ctx.obs);
            gt += gdt;
            const dynTruthPostG = readDynTruthMission(ctx.obs);
            if (dynTruthPostG !== null) {
              if (dynTruthPostG.physSeatedInCar === true) {
                seatedGetawaySec += gdt;
                const gEstMpsDt = dynTruthPostG.physMoving ? Math.min(25.0, dynTruthPostG.physSpeedMps) : 0.0;
                getawayDispM += gEstMpsDt * gdt;
                if (dynTruthPostG.physMoving && dynTruthPostG.physEngineActive && dynTruthPostG.physSpeedMps >= 2.5 && getawayTag !== "pos:bold_getaway_reverse") {
                  getawayRealMoveSec += gdt;
                }
                if (dynTruthPostG.physMoving && dynTruthPostG.physSpeedMps >= 8.0) {
                  getawayFastSec += gdt;
                } else {
                  getawayFastSec = Math.max(0, getawayFastSec - gdt * 0.5);
                }
                if (dynTruthPostG.physMoving && dynTruthPostG.physEngineActive && dynTruthPostG.physSpeedMps >= 1.5) {
                  getawayHighMmSec += gdt;
                  if ((getawayHighMmSec + 1e-6) >= 0.65) {
                    globalThis.__FSM_VEHICLE_EVER_MOVED__ = true;
                    globalThis.__FSM_MAP_CHECKED_UNMOVED_CAR__ = false;
                    globalThis.__V230_NEVER_MOVED_DEAD_SEC__ = 0.0;
                  }
                } else {
                  getawayHighMmSec = 0;
                }
                // FSM v232z (P0 #1 — E361 c06/c09/c10 Stage 3a unignited `(R)` engine failsafe):
                // If `bold_steal_getaway` pushes `r2 >= 0.35` for `>= 1.20s` while seated with dead engine
                // (`!physEngineActive && !physMoving && speed < 0.25 && flow < 0.012`), break getaway early and
                // run 1 bounded `(R)` `qte_lockpick` sweep BEFORE opening Pause Map!
                const hasFlowGa = Boolean(ctx.obs && ctx.obs.flowMagMean !== undefined && ctx.obs.flowMagMean !== null && Number.isFinite(Number(ctx.obs.flowMagMean)));
                const flowMagGa = hasFlowGa ? Number(ctx.obs.flowMagMean) : 0.0;
                if (
                  !dynTruthPostG.physEngineActive &&
                  !dynTruthPostG.physMoving &&
                  dynTruthPostG.physSpeedMps < 0.25 &&
                  getawayOutR2 >= 0.35 &&
                  (!hasFlowGa || flowMagGa < 0.012) &&
                  globalThis.__FSM_VEHICLE_EVER_MOVED__ !== true
                ) {
                  getawayUnignitedPushSec += gdt;
                  if ((getawayUnignitedPushSec + 1e-6) >= 1.20) {
                    getawayNeedsUnignitedRingRetry = true;
                    break;
                  }
                } else if (dynTruthPostG.physEngineActive || dynTruthPostG.physMoving) {
                  getawayUnignitedPushSec = 0.0;
                }
              } else {
                getawayHighMmSec = 0;
                getawayUnignitedPushSec = 0.0;
              }
            } else {
            if (ctx.obs && ctx.obs.s1 === "in_vehicle") {
              seatedGetawaySec += gdt;
              const gSpdStep = (ctx.obs.egoSpeed !== undefined && ctx.obs.egoSpeed !== null && Number.isFinite(Number(ctx.obs.egoSpeed)))
                ? Math.max(0.0, Number(ctx.obs.egoSpeed))
                : 0.0;
              const gMmStep = (ctx.obs.minimapDiff !== undefined && ctx.obs.minimapDiff !== null && Number.isFinite(Number(ctx.obs.minimapDiff)))
                ? Math.max(0.0, Number(ctx.obs.minimapDiff))
                : 0.0;
              const gEstMps = gSpdStep >= 0.05 ? Math.min(25.0, gSpdStep * 35.0) : (gMmStep >= 6.0 ? 4.5 : 0.0);
              getawayDispM += gEstMps * gdt;
              if (gSpdStep >= 0.25) {
                getawayFastSec += gdt;
              } else {
                getawayFastSec = Math.max(0, getawayFastSec - gdt * 0.5);
              }
            }
            // v170-pit198 (#1364 E198 c05 f=1679..1781 dark G-Wagon getaway `mm=10..20` with `s1=on_foot` flicker):
            // Latch `__FSM_VEHICLE_EVER_MOVED__ = true` once `steal_getaway` sustains `minimapDiff >= 8.0` for `>= 1.0s`
            // while seated (`s1 === "in_vehicle" || egoCarVisible || vehFrac >= 0.10`) so `opt_a` NEVER re-triggers hotwire!
            const gObs = ctx.obs || {};
            const gSeated = Boolean(
              gObs.s1 === "in_vehicle" ||
              (gObs.traffic && gObs.traffic.egoCarVisible === true) ||
              (Number(gObs.vehFrac) || 0) >= 0.10
            );
            const gHasMm = gObs.minimapDiff !== undefined && gObs.minimapDiff !== null && Number.isFinite(Number(gObs.minimapDiff));
            const gMm = gHasMm ? Number(gObs.minimapDiff) : 0;
            const gMot = Number(gObs.motion) || 0;
            const gRfd = (gObs.rawFrameDiff !== undefined && gObs.rawFrameDiff !== null && Number.isFinite(Number(gObs.rawFrameDiff)))
              ? Number(gObs.rawFrameDiff)
              : 0;
            if (gSeated && gHasMm && gMm >= 8.0 && (gMot >= 4.0 || gRfd >= 2.0)) {
              getawayHighMmSec += gdt;
              if ((getawayHighMmSec + 1e-6) >= 0.65) {
                globalThis.__FSM_VEHICLE_EVER_MOVED__ = true;
                globalThis.__FSM_MAP_CHECKED_UNMOVED_CAR__ = false;
                globalThis.__V230_NEVER_MOVED_DEAD_SEC__ = 0.0;
              }
            } else if (!gSeated || (gHasMm && gMm < 4.0)) {
              getawayHighMmSec = 0;
            }
            // v186 (#1575 E216 c12 Giant White Coach Bus) + FSM v224 (#2169 E286 c08):
            // Require visual vehicle proof (`s1 === "in_vehicle" || egoCarVisible || cov >= 0.20`) AND non-nadir pitch
            // so on-foot fistfight camera motion (`cov=0, egoVis=false, pitch=-44°`) NEVER latches `__FSM_VEHICLE_EVER_MOVED__`!
            const gBevRoll = (gObs.bev && typeof gObs.bev === "object")
              ? gObs.bev
              : ((gObs.bev25cm && typeof gObs.bev25cm === "object") ? gObs.bev25cm : null);
            const gCovRoll = (gObs.traffic && Number.isFinite(Number(gObs.traffic.egoCarCoverage)))
              ? Number(gObs.traffic.egoCarCoverage) : 0;
            const gNadirOnFootRoll = Boolean(
              gObs.s1 === "on_foot" &&
              gBevRoll && Number.isFinite(Number(gBevRoll.pitchDeg)) && Number(gBevRoll.pitchDeg) < -32.0 &&
              gCovRoll < 0.35
            );
            const gBusVisualProof = Boolean(
              !gNadirOnFootRoll && (
                gObs.s1 === "in_vehicle" ||
                (gObs.traffic && (gObs.traffic.egoCarVisible === true || gCovRoll >= 0.20))
              )
            );
            if (gBusVisualProof && gHasMm && gMm >= 4.0 && (gMot >= 3.0 || gRfd >= 1.5)) {
              getawayBusRollSec += gdt;
              if ((getawayBusRollSec + 1e-6) >= 0.65) {
                globalThis.__FSM_VEHICLE_EVER_MOVED__ = true;
                globalThis.__FSM_MAP_CHECKED_UNMOVED_CAR__ = false;
                globalThis.__V230_NEVER_MOVED_DEAD_SEC__ = 0.0;
              }
            } else if (!gBusVisualProof || (gHasMm && gMm < 2.0)) {
              getawayBusRollSec = 0;
            }
            }
          }
          if (
            getawayNeedsUnignitedRingRetry &&
            !globalShadow &&
            ctx.obs &&
            ctx.obs.s1 !== "menu" &&
            ctx.obs.s1 !== "map" &&
            ctx.obs.s1 !== "in_water" &&
            ctx.obs.s1 !== "in_combat"
          ) {
            const gaIgnRes = yield* safeCall(ctx, "qte_lockpick", Object.assign(
              {
                isIgnitionAttempt: true,
                exitOnInVehicle: false,
                allowBlindIgnitionSweep: true,
                falseRingMotionThresh: 20.0,
                falseRingAbortSec: 0.25,
                waitRingTimeoutSec: 0.50,
                timeoutSec: 12.0,
              },
              (c.steal && c.steal.lockpick) || {}
            ));
            if (_safeCallLastYielded) cycleYielded = true;
            if (gaIgnRes && gaIgnRes.ok) {
              summary.hotwireCount++;
              causalVehicleLatched = true;
            }
          }
          // FSM v235a Pillar 3 hook: Arm 12.0s post-steal hostile window so `v230_driving_supervisor`
          // fires fast Anti-Drag-Out Low-Speed Surge if the carjacked owner catches up at a bump/red light!
          if (isSeatedGetawayNow()) {
            globalThis.__FSM_POST_STEAL_HOSTILE_GUARD_SEC__ = 12.0;
          }
        }

        // Stage 3b: GPS check & Pay 'n' Spray waypoint (skips pause map if purple GPS route is ALREADY visible,
        // and NEVER opens Pause Map while actively wanted!)
        const liveOvPreDrive = getLiveMissionParams();
        const wantAutoMark = (liveOvPreDrive && liveOvPreDrive.autoMarkPayNSpray !== undefined)
          ? Boolean(liveOvPreDrive.autoMarkPayNSpray)
          : Boolean(o.autoMarkPayNSpray);
        const wantedBeforeMap = Boolean(
          globalThis.__FSM_SURVIVAL_SF__ &&
          (typeof globalThis.__FSM_SURVIVAL_SF__.isWantedForMapGuard === "function"
            ? globalThis.__FSM_SURVIVAL_SF__.isWantedForMapGuard(ctx.obs, ctx)
            : (typeof globalThis.__FSM_SURVIVAL_SF__.isWantedNow === "function" &&
               globalThis.__FSM_SURVIVAL_SF__.isWantedNow(ctx.obs, ctx)))
        );
        const effInVehNow = function () {
          if (!ctx.obs || (ctx.obs.s1 === "menu" && !isFalseMenuLiveDriveMission(ctx.obs))) return false;
          const dtEff = readDynTruthMission(ctx.obs);
          if (dtEff !== null) {
            if (dtEff.physSeatedInCar === true) causalVehicleLatched = true;
            return dtEff.physSeatedInCar === true;
          }
          const gpsNow = hasCredibleVehicleGps(ctx.obs);
          const egoVisNow = Boolean(
            ctx.obs.traffic && ctx.obs.traffic.egoCarVisible === true &&
            (Number(ctx.obs.traffic.egoCarCoverage) || 0) >= 0.22 &&
            ctx.obs.s1 !== "map" && ctx.obs.s1 !== "in_water"
          );
          if (gpsNow) causalVehicleLatched = true;
          return Boolean(causalVehicleLatched || ctx.obs.s1 === "in_vehicle" || gpsNow || egoVisNow);
        };
        let waypointAttemptsInVeh = 0;
        let atlasFailedInVeh = false;
        let layer2StepUpUsedThisCar = false;
        let layer2DistVerifiedThisCar = false;
        let layer2LastBranchNameThisCar = null;
        let layer2CanEarlySliceCheck = false;
        const inWaterBeforeMap = isInWaterForMapVeto(ctx.obs, ctx, { confirmedStolenSedan: Boolean(stoleThisCycle) });
        // Pit Stop 97 (#893) + v136-pit161 (#1122 E161 c02 dark-hatchback post-steal s1="on_foot" GPS lock!):
        // Require `s1 === "in_vehicle"` OR freshly stolen vehicle with strong egoCar coverage (`>= 0.35`, `vehFrac >= 0.08`)
        // so standing beside a box truck on foot (`stoleThisCycle === false`) NEVER opens Map, while a stolen dark
        // hatchback immediately locks Pay 'n' Spray GPS!
        const C_pm = globalThis.__FSM_DRIVING_CORE__;
        const doorPromptPreMap = Boolean(C_pm && typeof C_pm.isOnFootDoorPromptVisible === "function" && C_pm.isOnFootDoorPromptVisible(ctx.obs));
        // v168-pit196 (#1344 E196 c03 f=2588 & c05 f=852 on-foot Pause-Map -> `$ 無載具可出售` cure!):
        // 1) Raise `uncorroboratedInVehBlip` when `!engineRunning && !egoCarVisible && gps < 0.25` to `vf < 0.25 || cov < 0.15`
        //    (blocking 3-frame parked-car pass flickers like `c03 f=2588` `vf=0.141, cov=0` while preserving real seated cars!).
        // 2) Add post-`steal_getaway` seated check: if NPC sped off (`stoleThisCycle && !engineRunning && gps < 0.25 &&
        //    (vf < 0.12 || (!egoCarVisible && cov < 0.15))`), skip Map open and clear latches straight back to car search!
        const preMapTr = (ctx.obs && ctx.obs.traffic && typeof ctx.obs.traffic === "object") ? ctx.obs.traffic : null;
        const preMapEgoVis = Boolean(preMapTr && preMapTr.egoCarVisible === true);
        const hasPreMapCov = Boolean(preMapTr && preMapTr.egoCarCoverage !== undefined && preMapTr.egoCarCoverage !== null && Number.isFinite(Number(preMapTr.egoCarCoverage)));
        const preMapCov = hasPreMapCov ? Number(preMapTr.egoCarCoverage) : 1.0;
        const hasPreMapVf = Boolean(ctx.obs && ctx.obs.vehFrac !== undefined && ctx.obs.vehFrac !== null && Number.isFinite(Number(ctx.obs.vehFrac)));
        const preMapVf = hasPreMapVf ? Number(ctx.obs.vehFrac) : 1.0;
        const preMapMm = (ctx.obs && ctx.obs.minimapDiff !== undefined && ctx.obs.minimapDiff !== null && Number.isFinite(Number(ctx.obs.minimapDiff)))
          ? Number(ctx.obs.minimapDiff)
          : 0;
        const confirmedDrivingVehPreMap = Boolean(
          globalThis.__FSM_VEHICLE_EVER_MOVED__ === true
        );
        // v186 (#1575 E216 c12 Giant White Coach Tour Bus) + FSM v224 (#2169 E286 c08):
        // Allow `stolenCrossModalPreMap` ONLY with real visual vehicle proof (`cov >= 0.20` or `egoCarVisible`),
        // NEVER on raw `preMapMm >= 2.5` or floor-nadir `pitchDeg < -32°` while `s1 === "on_foot"`!
        const preMapBev = (ctx.obs && ctx.obs.bev && typeof ctx.obs.bev === "object")
          ? ctx.obs.bev
          : ((ctx.obs && ctx.obs.bev25cm && typeof ctx.obs.bev25cm === "object") ? ctx.obs.bev25cm : null);
        const preMapNadirOnFoot = Boolean(
          ctx.obs && ctx.obs.s1 === "on_foot" &&
          preMapBev && Number.isFinite(Number(preMapBev.pitchDeg)) && Number(preMapBev.pitchDeg) < -32.0 &&
          preMapCov < 0.35
        );
        const stolenCrossModalPreMap = Boolean(
          stoleThisCycle &&
          ctx.obs &&
          !doorPromptPreMap &&
          !preMapNadirOnFoot &&
          ctx.obs.s1 !== "menu" && ctx.obs.s1 !== "map" && ctx.obs.s1 !== "in_water" && ctx.obs.s1 !== "in_combat" && (
            (preMapEgoVis && preMapCov >= 0.35 && (!hasPreMapVf || preMapVf >= 0.08)) ||
            (confirmedDrivingVehPreMap && (hasPreMapCov ? preMapCov >= 0.20 : preMapEgoVis))
          )
        );
        const uncorroboratedInVehBlip = Boolean(
          isPostLoadingRespawnInVehFlicker(ctx.obs) || (
            !stoleThisCycle &&
            !causalVehicleLatched &&
            !confirmedDrivingVehPreMap &&
            ctx.obs &&
            ctx.obs.s1 === "in_vehicle" &&
            !preMapEgoVis &&
            (Number(ctx.obs.minimapGpsConf) || 0) < 0.25 &&
            (
              (hasPreMapVf && preMapVf < 0.12) ||
              (ctx.obs.engineRunning !== true && ((hasPreMapVf && preMapVf < 0.25) || (hasPreMapCov && preMapCov < 0.15)))
            )
          )
        );
        // v171 (#1389/#1392): NEVER abort a genuinely seated car (`s1 === "in_vehicle" && vf >= 0.12` or already moving/driven)
        // on `noSeatedCarAfterGetaway`! Only trigger when `s1 !== "in_vehicle" || vf < 0.12` AND not driving (`mm < 4.5`) so
        // open-top / low-coverage vehicles (`cov < 0.15`) NEVER skip `set_paynspray_waypoint` into a 5s cooldown loop!
        const dtPreMap = readDynTruthMission(ctx.obs);
        const noSeatedCarAfterGetaway = dtPreMap !== null
          ? Boolean(
              stoleThisCycle && (
                dtPreMap.physSeatedInCar === false ||
                (ctx.obs && ctx.obs.s1 === "on_foot" && dtPreMap.physEngineActive !== true && !preMapEgoVis && (!hasPreMapCov || preMapCov < 0.15) && (!hasPreMapVf || preMapVf < 0.12))
              )
            )
          : Boolean(
              stoleThisCycle &&
              ctx.obs &&
              (ctx.obs.s1 !== "in_vehicle" || (hasPreMapVf && preMapVf < 0.12)) &&
              !confirmedDrivingVehPreMap &&
              preMapMm < 4.5 &&
              ctx.obs.engineRunning !== true &&
              (Number(ctx.obs.minimapGpsConf) || 0) < 0.25 &&
              !preMapEgoVis &&
              hasPreMapCov &&
              preMapCov < 0.15
            );
        if (noSeatedCarAfterGetaway) {
          causalVehicleLatched = false;
          summary.stolen = false;
          summary.alreadyInVehicle = false;
          summary.payNSprayMarked = false;
          waypointFailCooldownSec = Math.max(waypointFailCooldownSec, 5.0);
          clearStolenSedanConfirmation();
          if (!continuous) {
            return { ok: false, stage: "steal_getaway", reason: "no_seated_car_after_getaway", summary: summary };
          }
          continue;
        }
        // FSM v232j (#2965 P1 #4): Hard-gate `4b` Atlas Map open on `physEngineActive || s1 === "in_vehicle"`!
        const seatedVisualPreMap = dtPreMap !== null
          ? Boolean(dtPreMap.physSeatedInCar === true && (dtPreMap.physEngineActive === true || (ctx.obs && ctx.obs.s1 === "in_vehicle")))
          : Boolean((ctx.obs && ctx.obs.s1 === "in_vehicle" && !uncorroboratedInVehBlip) || stolenCrossModalPreMap);
        const alreadyAtPayNSprayPreMap = Boolean(
          ctx.obs && ctx.obs.route && typeof ctx.obs.route === "object" &&
          ctx.obs.route.destInMinimap === true &&
          Number.isFinite(Number(ctx.obs.route.destDistNorm)) &&
          Number(ctx.obs.route.destDistNorm) <= 0.65
        );
        const suppressUnmovedPreMap = Boolean(
          !stoleThisCycle &&
          globalThis.__FSM_MAP_CHECKED_UNMOVED_CAR__ === true &&
          globalThis.__FSM_VEHICLE_EVER_MOVED__ !== true
        );
        // FSM v232c (#2864 E332 P0 #2 Defense-in-Depth):
        // If this EXACT seated car ALREADY passed Map verification (`__CONFIRMED_STOLEN_SEDAN_IN_SEAT__ && __FSM_VERIFIED_CAR_MAP_OK__`)
        // and we did NOT steal a brand-new car (`!stoleThisCycle`, preserving Iron Law #1 fresh-car audit 100%!),
        // NEVER re-open Pause/Map `2..5×` on a brief post-Map `eng=False` fade flicker!
        let mapVerifiedThisCar = Boolean(
          antiSelfEjectRecoveredThisCycle || (
            !stoleThisCycle &&
            globalThis.__CONFIRMED_STOLEN_SEDAN_IN_SEAT__ === true &&
            globalThis.__FSM_VERIFIED_CAR_MAP_OK__ === true
          )
        );
        let postMapCamProbeRanThisCar = Boolean(antiSelfEjectRecoveredThisCycle);
        if (mapVerifiedThisCar) {
          summary.payNSprayMarked = true;
          summary.stolenSedanConfirmed = true;
        }
        if (wantAutoMark && !globalShadow && !wantedBeforeMap && !inWaterBeforeMap && !alreadyAtPayNSprayPreMap && !summary.payNSprayMarked && !suppressUnmovedPreMap && waypointFailCooldownSec <= 0 && seatedVisualPreMap && effInVehNow()) {
          // FSM v230s (#2693 P0 #2b — E320 c03..c05 phantom `route.active=true, minimapGpsConf=0.20..0.25` cure!):
          // Require genuine `minimapGpsConf >= 0.35` (`o.gpsAlreadyActiveConf`) before treating a route as already active!
          const skipMapGpsConf = c.gpsAlreadyActiveConf !== undefined ? o.gpsAlreadyActiveConf : 0.35;
          // v174-e204-gwagon-bridge-cure (#1455 E204 c01 446ft Relay-Sell idle-cinematic minimap fade cure!):
          // After a Pit Stop pause, GTA VI hides the HUD minimap in idle cinematic camera (`gps=0.00, mm<1.5`).
          // On initial seated `in_vehicle` startup (`!stoleThisCycle && waypointAttemptsInVeh===0`) with live `minimapDiff < 1.5`,
          // give up to 1.2s of gentle wake throttle (`r2=0.25`, `stage:"driving"`, 0 K6 masks) breaking on the FIRST tick
          // that GTA restores the HUD minimap and detects an active Cyan GPS or Pay 'n' Spray destination!
          const hasPreMapMmField = Boolean(ctx.obs && ctx.obs.minimapDiff !== undefined && ctx.obs.minimapDiff !== null && Number.isFinite(Number(ctx.obs.minimapDiff)));
          const pCarSpoofPreMap = isPersonalCarSpoofingGpsMission(ctx.obs);
          const needRelayHudWake = Boolean(
            c.skipHudWake !== true &&
            !stoleThisCycle &&
            waypointAttemptsInVeh === 0 &&
            !summary.relayHudWakeTried &&
            ctx.obs && ctx.obs.s1 === "in_vehicle" &&
            hasPreMapMmField && preMapMm < 1.5 &&
            !hasActiveGpsRoute(ctx.obs, skipMapGpsConf) &&
            !(!pCarSpoofPreMap && ctx.obs.route && ctx.obs.route.destInMinimap === true)
          );
          if (needRelayHudWake) {
            summary.relayHudWakeTried = true;
            let wakeT = 0;
            while (wakeT < 1.2 && ctx.obs && ctx.obs.s1 === "in_vehicle") {
              const pCarSpoofWake = isPersonalCarSpoofingGpsMission(ctx.obs);
              if (
                hasActiveGpsRoute(ctx.obs, skipMapGpsConf) ||
                (!pCarSpoofWake && ctx.obs.route && ctx.obs.route.active === true && Number(ctx.obs.minimapGpsConf || 0) >= Math.max(0.35, skipMapGpsConf)) ||
                (!pCarSpoofWake && ctx.obs.route && ctx.obs.route.destInMinimap === true)
              ) {
                break;
              }
              cycleYielded = true;
              const dynTruthWake = readDynTruthMission(ctx.obs);
              if (dynTruthWake !== null && dynTruthWake.physSeatedInCar === false) break;
              const optHRelay = globalThis.__FSM_BEV_CBF__ || globalThis.__FSM_OPT_A_HELPERS__;
              const rawWakeAct = {
                lx: dynTruthWake !== null ? Math.max(-1.0, Math.min(1.0, dynTruthWake.physBestOpenSteer)) : 0,
                ly: 0,
                rx: 0,
                ry: 0,
                r2: dynTruthWake !== null ? 0.35 : 0.25,
                l2: 0,
                buttons: [],
                stage: "driving",
                tag: "pos:relay_hud_wake",
              };
              const safeWakeAct = (dynTruthWake === null && optHRelay && typeof optHRelay.clampRelayForwardActionByBev === "function")
                ? optHRelay.clampRelayForwardActionByBev(ctx.obs, rawWakeAct)
                : rawWakeAct;
              yield safeWakeAct;
              wakeT += stepDt(ctx.obs);
            }
          }
          // v191 (E222 c06@4308..c07@4): If `pos:steal_getaway` broke early (e.g. parked bumper `uC < 0.25`) with
          // `< 1.2s` actual seated `in_vehicle` time, hold a brief K6-clean seated settle before opening Pause Map
          // so GTA VI finishes latching the newly stolen car instead of printing `無載具可出售`!
          const pCarSpoofPostSteal = isPersonalCarSpoofingGpsMission(ctx.obs);
          const dtNeedSettle = readDynTruthMission(ctx.obs);
          const seatedForPostStealSettle = dtNeedSettle !== null
            ? (dtNeedSettle.physSeatedInCar === true)
            : Boolean(ctx.obs && ctx.obs.s1 === "in_vehicle");
          const needPostStealSeatSettle = Boolean(
            stoleThisCycle &&
            waypointAttemptsInVeh === 0 &&
            seatedGetawaySec < 1.2 &&
            c.skipHudWake !== true &&
            (c.postStealGetawaySec === undefined || Number(c.postStealGetawaySec) >= 1.2) &&
            seatedForPostStealSettle &&
            !hasActiveGpsRoute(ctx.obs, skipMapGpsConf) &&
            !(!pCarSpoofPostSteal && ctx.obs.route && ctx.obs.route.destInMinimap === true)
          );
          if (needPostStealSeatSettle) {
            const settleNeed = Math.max(0, 1.2 - seatedGetawaySec);
            let settleT = 0;
            while (settleT < settleNeed && ctx.obs) {
              const dynTruthSet = readDynTruthMission(ctx.obs);
              if (dynTruthSet !== null) {
                if (dynTruthSet.physSeatedInCar === false) break;
              } else if (ctx.obs.s1 !== "in_vehicle") {
                break;
              }
              const pCarSpoofSettle = isPersonalCarSpoofingGpsMission(ctx.obs);
              if (
                hasActiveGpsRoute(ctx.obs, skipMapGpsConf) ||
                (!pCarSpoofSettle && ctx.obs.route && ctx.obs.route.destInMinimap === true)
              ) {
                break;
              }
              const hSet = Array.isArray(ctx.obs.upperHoodLCR) && ctx.obs.upperHoodLCR.length >= 3
                ? ctx.obs.upperHoodLCR : [0.85, 0.85, 0.85];
              const uCSet = Number(hSet[1]);
              // FSM v225c (#2276 P1 — c02[2855] post_steal_seat_settle CBF bypass cure!):
              // Route `pos:post_steal_seat_settle` through `computeFinalBevSafetyCBF` so it NEVER pushes
              // `r2=0.22` into a `0.0m` blocked wall/vehicle right after boarding!
              // FSM v231 (#2780 P1 #1): When GPU `obs.dynamicTruth` is present, bypass timid CBF `r2=0` cuts
              // and drive boldly using `physBestOpenSteer` + `r2=clamp(getawayR2, 0.42, 0.65)` (only reversing
              // on `physStuckPushing && physEngineActive` with strict `r2+l2 == 0` mutex)!
              let settleLx = 0, settleR2 = uCSet < 0.25 ? 0 : 0.22, settleL2 = 0;
              let settleTag = "pos:post_steal_seat_settle";
              if (dynTruthSet !== null) {
                const boldSettleR2 = Math.max(0.42, Math.min(0.65, Number(o.postStealGetawayR2) || 0.45));
                if (dynTruthSet.physStuckPushing === true && dynTruthSet.physEngineActive === true) {
                  const setRevDir = dynTruthSet.physBestRevDir !== 0
                    ? dynTruthSet.physBestRevDir
                    : (dynTruthSet.physBestOpenSteer >= 0 ? -1 : 1);
                  settleLx = Math.max(-1.0, Math.min(1.0, 0.65 * setRevDir));
                  settleR2 = 0.0;
                  settleL2 = 0.50;
                  settleTag = "pos:bold_getaway_reverse";
                } else {
                  settleLx = Math.max(-1.0, Math.min(1.0, dynTruthSet.physBestOpenSteer));
                  settleR2 = boldSettleR2;
                  settleL2 = 0.0;
                  settleTag = "pos:bold_post_steal_seat_settle";
                }
                if (!Number.isFinite(settleLx)) settleLx = 0.0;
                if (settleL2 > 0.05) settleR2 = 0.0;
                else if (settleR2 > 0.05) settleL2 = 0.0;
              } else {
                const bevSet = (ctx.obs && ctx.obs.bev && typeof ctx.obs.bev === "object")
                  ? ctx.obs.bev
                  : ((ctx.obs && ctx.obs.bev25cm && typeof ctx.obs.bev25cm === "object") ? ctx.obs.bev25cm : null);
                const optHSet = globalThis.__FSM_BEV_CBF__ || globalThis.__FSM_OPT_A_HELPERS__;
                if (bevSet && optHSet && typeof optHSet.computeFinalBevSafetyCBF === "function") {
                  const cbfSet = optHSet.computeFinalBevSafetyCBF({
                    bev: bevSet,
                    state: { parallaxDwellSec: 0, emaParFrontMinM: 32, stallRevSec: 0 },
                    dt: 0.033,
                    hasEgoField: Number.isFinite(Number(ctx.obs.egoSpeed)),
                    egoSpeed: Number(ctx.obs.egoSpeed) || 0,
                    actLx: 0,
                    actR2: settleR2,
                    actL2: 0,
                    canBrakeFwd: false,
                    fwdBrakeCooldownSec: 0,
                    isExempt: false,
                  });
                  if (cbfSet.applied) {
                    settleLx = cbfSet.lx;
                    settleR2 = cbfSet.r2;
                    settleL2 = cbfSet.l2;
                    if (cbfSet.r2Cut || cbfSet.braked) settleTag = "pos:" + (cbfSet.tag || "bev_cbf_r2_cut");
                  }
                  if (bevSet.cmdArcBlocked === true && Number.isFinite(Number(bevSet.cmdArcClearM)) && Number(bevSet.cmdArcClearM) < 2.25) {
                    settleR2 = 0;
                  }
                  if (settleL2 > 0.05) settleR2 = 0;
                  else if (settleR2 > 0.05) settleL2 = 0;
                }
              }
              cycleYielded = true;
              yield {
                lx: settleLx,
                ly: 0,
                rx: 0,
                ry: 0,
                r2: settleR2,
                l2: settleL2,
                buttons: [],
                stage: "driving",
                tag: settleTag,
              };
              const sdt = stepDt(ctx.obs);
              settleT += sdt;
              seatedGetawaySec += sdt;
            }
          }
          const pCarSpoofAlready = isPersonalCarSpoofingGpsMission(ctx.obs);
          const alreadyHasRouteNow = Boolean(
            !pCarSpoofAlready && (
              hasActiveGpsRoute(ctx.obs, skipMapGpsConf) ||
              (ctx.obs.route && ctx.obs.route.active === true && Number(ctx.obs.minimapGpsConf || 0) >= Math.max(0.35, skipMapGpsConf)) ||
              (ctx.obs.route && ctx.obs.route.destInMinimap === true && Number(ctx.obs.route.destDistNorm || 1.0) <= 0.65)
            )
          );
          // v144-pit170 (#1173) + v160-pit187 (#1284) + FSM v230h.3 (#2503 P1 #3 — E308 c09..c10 Iron Law #1 fresh-car audit!):
          // Whenever a BRAND-NEW car was just stolen (`stoleThisCycle`) and has NOT yet passed Pay 'n' Spray Map-Card
          // confirmation (`!summary.stolenSedanConfirmed && !__CONFIRMED_STOLEN_SEDAN_IN_SEAT__`), NEVER let a stale
          // leftover GPS route from a previous abandoned car skip the Pay 'n' Spray sellability check!
          // FSM v232z (P0 #2 — E361 c10 Layer 2 Step-Up No 3rd Duplicate Map Reopen):
          // If this EXACT seated car re-entered via `alreadySeatedAtEntry` while our distant (`>= 950m`) Pay 'n' Spray
          // route is ALREADY locked and active on the minimap, preserve confirmation & skip duplicate 3rd Map open!
          // Brand-new car steals (`!stoleViaAlreadySeatedReentry`) ALWAYS enforce Iron Law #1 fresh-car Map audit!
          const distantWpLockObj = (globalThis.__FSM_DISTANT_WAYPOINT_LOCKED__ && typeof globalThis.__FSM_DISTANT_WAYPOINT_LOCKED__ === "object")
            ? globalThis.__FSM_DISTANT_WAYPOINT_LOCKED__
            : null;
          const liveDistForLockM = readLiveGpsDistMMission(ctx.obs);
          const preserveLockedDistantRouteOnReentry = Boolean(
            stoleViaAlreadySeatedReentry &&
            alreadyHasRouteNow &&
            distantWpLockObj &&
            distantWpLockObj.verifiedGeMin === true &&
            (liveDistForLockM === null || liveDistForLockM >= Math.min(950.0, Math.max(0.0, minSellShopDistM - 50.0)))
          );
          if (preserveLockedDistantRouteOnReentry) {
            summary.stolenSedanConfirmed = true;
            globalThis.__CONFIRMED_STOLEN_SEDAN_IN_SEAT__ = true;
            mapVerifiedThisCar = true;
            globalThis.__FSM_VERIFIED_CAR_MAP_OK__ = true;
          }
          const needFreshCarMapCardAudit = Boolean(
            stoleThisCycle &&
            !summary.stolenSedanConfirmed &&
            !globalThis.__CONFIRMED_STOLEN_SEDAN_IN_SEAT__ &&
            !preserveLockedDistantRouteOnReentry
          );
          if (alreadyHasRouteNow && !needFreshCarMapCardAudit) {
            summary.payNSprayMarked = true;
            summary.payNSpraySkippedAlreadyActive = true;
            causalVehicleLatched = true;
          } else {
            waypointAttemptsInVeh++;
            let wpRes = yield* safeCall(ctx, "set_paynspray_waypoint", Object.assign({}, passToggleCfg, {
              gpsAlreadyActiveConf: o.gpsAlreadyActiveConf,
              branchIndex: payNSprayBranchIndex,
              minSellShopDistM: minSellShopDistM,
              allowSeatedCrossModal: stolenCrossModalPreMap,
              stoleThisCycle: Boolean(stoleThisCycle),
              force: needFreshCarMapCardAudit,
            }));
            if (_safeCallLastYielded) cycleYielded = true;
        if (wpRes && wpRes.noVehicleOnFoot) {
          // Pit Stop 97 (#893) + v179 (#1506 E209 c16 f=3161..3218): Map card confirmed `$ 無載具可出售` (on foot!).
          // Drain any lingering top-level Pause Menu OCR (`VI | 地圖 | 遊戲 | 商店`) with `circle` before returning to car search!
          const isPauseNvf = (oChk) => Boolean(oChk && (oChk.s1 === "menu" || oChk.s1 === "map" || isTopLevelPauseBarOcr(oChk)));
          for (let nvClr = 0; nvClr < 6 && ctx.obs && isPauseNvf(ctx.obs); nvClr++) {
            let nct = 0;
            while (nct < 0.20 && ctx.obs && isPauseNvf(ctx.obs)) {
              cycleYielded = true;
              yield { lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0, buttons: ["circle"], stage: "map_waypoint", tag: "pos:mapcard_unsellable_or_own_car_abort" };
              nct += stepDt(ctx.obs);
            }
            let ncw = 0;
            while (ncw < 0.35 && ctx.obs && (ctx.obs.s1 === "loading" || isPauseNvf(ctx.obs))) {
              cycleYielded = true;
              yield { lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0, buttons: [], stage: "map_waypoint", tag: "pos:mapcard_unsellable_or_own_car_abort" };
              ncw += stepDt(ctx.obs);
            }
          }
          markIntentionalExitOrDragout();
          clearDistantWaypointLock();
          causalVehicleLatched = false;
          postWalkawayInVehCooldownSec = 4.5;
          globalThis.__CONFIRMED_STOLEN_SEDAN_IN_SEAT__ = false;
          globalThis.__PAYNSPRAY_REJECTED_BRANCHES__ = {};
          summary.payNSprayMarked = false;
          summary.alreadyInVehicle = false;
          summary.stolen = false;
          clearStolenSedanConfirmation();
          continue;
        }
        if (wpRes && wpRes.abortVehicle) {
          // Pit Stop 90 (#868) + Pit Stop 97 (#893) + Pit Stop 134 (#1021 v122-pit134 E134 c06 61s Pause Map loop!)
          // + v167-pit195 (#1338 E195 c07 f=1585..1650): Blurred Pause Menu (`VI | 地圖 | 遊戲 | ◎商店 | ③ 協助`)
          // can misread as `s1="on_foot"/"in_vehicle"` — ALWAYS check `C.detectPauseOrMapMenuOcr(ctx.obs)` in BOTH
          // `mcClr` `circle`-drain AND `mcTri`/`mcWalk` loops so `✕` NEVER re-opens `地圖`!
          const isPauseOcrMc = (oCheck) => {
            const C_pmc = globalThis.__FSM_DRIVING_CORE__;
            return Boolean(C_pmc && typeof C_pmc.detectPauseOrMapMenuOcr === "function" && C_pmc.detectPauseOrMapMenuOcr(oCheck));
          };
          const isMenuOrMapMc = (oCheck) => Boolean(oCheck && (oCheck.s1 === "menu" || oCheck.s1 === "map" || isPauseOcrMc(oCheck)));
          for (let mcClr = 0; mcClr < 8 && ctx.obs && (ctx.obs.s1 === "loading" || isMenuOrMapMc(ctx.obs)); mcClr++) {
            if (ctx.obs.s1 === "loading" && !isPauseOcrMc(ctx.obs)) {
              let lwt = 0;
              while (lwt < 0.35 && ctx.obs && ctx.obs.s1 === "loading" && !isPauseOcrMc(ctx.obs)) {
                cycleYielded = true;
                yield { lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0, buttons: [], stage: "map_waypoint", tag: "pos:mapcard_unsellable_or_own_car_abort" };
                lwt += stepDt(ctx.obs);
              }
              continue;
            }
            let cT = 0;
            while (cT < 0.20 && ctx.obs && isMenuOrMapMc(ctx.obs)) {
              cycleYielded = true;
              yield { lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0, buttons: ["circle"], stage: "map_waypoint", tag: "pos:mapcard_unsellable_or_own_car_abort" };
              cT += stepDt(ctx.obs);
            }
            let cW = 0;
            while (cW < 0.40 && ctx.obs && (ctx.obs.s1 === "loading" || isMenuOrMapMc(ctx.obs))) {
              cycleYielded = true;
              yield { lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0, buttons: [], stage: "map_waypoint", tag: "pos:mapcard_unsellable_or_own_car_abort" };
              cW += stepDt(ctx.obs);
            }
          }
          let mcTri = 0;
          let sawRedMcBailout = Boolean(
            ctx.obs && ctx.obs.traffic && ctx.obs.traffic.egoVehicle && (
              ctx.obs.traffic.egoVehicle.egoOwnRedSuvRisk === true ||
              (Number(ctx.obs.traffic.egoVehicle.egoRedFrac) || 0) >= 0.12
            )
          );
          while (mcTri < 0.35 && ctx.obs && !isMenuOrMapMc(ctx.obs)) {
            if (ctx.obs.traffic && ctx.obs.traffic.egoVehicle && (ctx.obs.traffic.egoVehicle.egoOwnRedSuvRisk === true || (Number(ctx.obs.traffic.egoVehicle.egoRedFrac) || 0) >= 0.12)) {
              sawRedMcBailout = true;
            }
            cycleYielded = true;
            yield { lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0, buttons: ["triangle"], stage: "door_prompt_triangle", tag: "pos:own_car_or_nonsedan_bailout" };
            mcTri += stepDt(ctx.obs);
          }
          // Wait briefly for door-exit animation (`s1 === "in_vehicle" && cov >= 0.35`) BEFORE counting walkaway time!
          let mcExitWait = 0;
          while (
            mcExitWait < 1.6 &&
            ctx.obs &&
            !isMenuOrMapMc(ctx.obs) &&
            ctx.obs.s1 === "in_vehicle" &&
            (!ctx.obs.traffic || ctx.obs.traffic.egoCarVisible !== false || (Number(ctx.obs.traffic.egoCarCoverage) || 0) >= 0.35)
          ) {
            cycleYielded = true;
            yield { lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0, buttons: [], stage: "on_foot", tag: "pos:own_car_or_nonsedan_walkaway" };
            mcExitWait += stepDt(ctx.obs);
          }
          let mcWalk = 0;
          let sawOnFootMcSec = 0;
          const isUnsellableMapReject = Boolean(wpRes && (wpRes.unsellableVehicle || wpRes.unsellableCommercial));
          const mcWalkSec = isUnsellableMapReject ? 9.5 : 7.5;
          while (mcWalk < mcWalkSec && ctx.obs && !isMenuOrMapMc(ctx.obs) && ctx.obs.s1 !== "in_water") {
            if (ctx.obs.traffic && ctx.obs.traffic.egoVehicle && (ctx.obs.traffic.egoVehicle.egoOwnRedSuvRisk === true || (Number(ctx.obs.traffic.egoVehicle.egoRedFrac) || 0) >= 0.12)) {
              sawRedMcBailout = true;
            }
            // FSM v230g (#2449 — E301 c04 `卡林奧蘭德` 3x re-board cure!):
            // NEVER early-break `mcWalk` on `isConfirmedNonRedSedan` when bailing from an unsellable sedan
            // (`卡林奧蘭德` IS a non-red sedan — early-breaking at 0.8s aborted walkaway right next to its door!).
            // For own Red SUV bailouts, require `sawOnFootMcSec >= 2.5 && mcWalk >= 3.5` before early-break!
            const allowMcEarlyBreak = isUnsellableMapReject ? false : (sawOnFootMcSec >= 2.5 && mcWalk >= 3.5);
            if (allowMcEarlyBreak && ctx.obs.s1 === "in_vehicle" && ctx.obs.engineRunning === true) {
              const C_mwk = globalThis.__FSM_DRIVING_CORE__;
              const clsMwk = (C_mwk && typeof C_mwk.inspectEgoVehicleClass === "function") ? C_mwk.inspectEgoVehicleClass(ctx.obs) : null;
              if (clsMwk && clsMwk.isConfirmedNonRedSedan) {
                globalThis.__PERSONAL_CAR_NEAR_TICKS__ = 0;
                break;
              }
            }
            cycleYielded = true;
            if (sawOnFootMcSec < 1.35) {
              // Decisive 150°-180° turn-away from rejected car before road-guided sprint!
              yield { lx: 0.65, ly: -0.85, rx: 0.42, ry: 0, r2: 0, l2: 0, buttons: [], stage: "on_foot", tag: "pos:own_car_or_nonsedan_walkaway" };
            } else {
              yield computeRoadGuidedWalkawayAction(ctx.obs, 1.0);
            }
            const mdt = stepDt(ctx.obs);
            mcWalk += mdt;
            if (ctx.obs && ctx.obs.s1 === "on_foot") sawOnFootMcSec += mdt;
          }
          markIntentionalExitOrDragout();
          clearDistantWaypointLock();
          causalVehicleLatched = false;
          postWalkawayInVehCooldownSec = 10.0;
          globalThis.__POST_REJECT_WALK_CLEAR_SEC__ = 3.0;
          globalThis.__CONFIRMED_STOLEN_SEDAN_IN_SEAT__ = false;
          globalThis.__PAYNSPRAY_REJECTED_BRANCHES__ = {};
          summary.payNSprayMarked = false;
          summary.alreadyInVehicle = false;
          summary.stolen = false;
          clearStolenSedanConfirmation();
          clearRecentRunningCarNoTri();
          globalThis.__POST_REJECT_WALK_CLEAR_SEC__ = 3.0;
          armPost3f1bBarrier(3, 0.15);
          continue;
        }
        if (wpRes && wpRes.stolenSedanConfirmed) {
          summary.stolenSedanConfirmed = true;
          globalThis.__CONFIRMED_STOLEN_SEDAN_IN_SEAT__ = true;
        }
        if (didMapActuallyCheckUnmovedCar(wpRes) && globalThis.__FSM_VEHICLE_EVER_MOVED__ !== true) {
          // FSM v230w (#2734 P0 #1b + Red-Team #2737 P1 #1b):
          // Only mark Map checked for this unmoved car when Pause/Map genuinely opened & ran!
          globalThis.__FSM_MAP_CHECKED_UNMOVED_CAR__ = true;
        }
        if (wpRes && wpRes.ok) {
          summary.payNSprayMarked = true;
          mapVerifiedThisCar = true;
          globalThis.__FSM_VERIFIED_CAR_MAP_OK__ = true;
          if (wpRes.branchIndex !== undefined && Number.isFinite(Number(wpRes.branchIndex))) {
            payNSprayBranchIndex = Math.max(0, Math.min(5, Math.floor(Number(wpRes.branchIndex))));
            summary.payNSprayBranchIndex = payNSprayBranchIndex;
          }
          causalVehicleLatched = true;
          waypointFailCooldownSec = 0;
          globalThis.__FSM_RECENT_SEATED_NO_EXIT_SEC__ = 0.0;
          intentionalExitOrDragoutSinceSeat = false;
          topDownOnFootProbeUsedThisPin = false;
          if (wpRes.skipped) {
            summary.payNSpraySkippedAlreadyActive = true;
          } else {
            globalThis.__FSM_SINCE_REAL_MAP_CLOSED_SEC__ = 0.0;
            globalThis.__FSM_POST_MAP_NO_EJECT_GRACE_SEC__ = 10.0;
            postMapAntiEjectProbesUsed = 0;
          }
          // FSM v232c + v232y + v232z (P0 #2): Shared post-map settle (`map`/`menu`/`cutscene`/unseated fade)
          // + K6-clean 2-phase chase-cam snap probe right after Map #1 AND after Layer 2 `wpStepUp`!
          const pmSnap1 = yield* runPostMapSettleAndSnap(wpRes, { afterStepUp: false });
          if (pmSnap1 && pmSnap1.yielded) cycleYielded = true;
          if (pmSnap1 && pmSnap1.ranSnap) postMapCamProbeRanThisCar = true;
          // FSM v232v (#3153 + R2 #3155 P1 #3 Layer 2 Post-Map Gameplay GPS Distance Verification):
          // When `minSellShopDistM >= 1000`, verify the live gameplay GPS HUD distance once back in the car.
          // (a) Live PS5 Vision OCR runs at ~1.6Hz after map close (`E357 f=926`: `ocr=['口AEE']` on tick 0!),
          //     so if Layer 1 did not already confirm `distM >= minSellShopDistM` and tick-0 HUD distance is null,
          //     run a tight bounded neutral settle poll (`<= 1.20s`, breaking on tick 1 as soon as distance OCR appears
          //     or immediately on wanted/water/combat/unseated!).
          // (b) If distance is `< 950 m` (`> 30 m`), execute AT MOST 1 bounded re-open pass with
          //     `minBranchIndex = branchIndex + 1` & skipping the nearby branch name.
          // (c) If still `null` past `1.20s`, arm `layer2CanEarlySliceCheck` for Stage 3's early driving slice!
          let initialGpsDistM = readLiveGpsDistMMission(ctx.obs);
          const isWantedForL2Now = () => Boolean(
            globalThis.__FSM_SURVIVAL_SF__ &&
            (typeof globalThis.__FSM_SURVIVAL_SF__.isWantedForMapGuard === "function"
              ? globalThis.__FSM_SURVIVAL_SF__.isWantedForMapGuard(ctx.obs, ctx)
              : (typeof globalThis.__FSM_SURVIVAL_SF__.isWantedNow === "function" &&
                 globalThis.__FSM_SURVIVAL_SF__.isWantedNow(ctx.obs, ctx)))
          );
          const cardDistAlreadyGeMin = Boolean(
            wpRes && wpRes.distM !== undefined && wpRes.distM !== null &&
            Number.isFinite(Number(wpRes.distM)) && Number(wpRes.distM) >= minSellShopDistM
          );
          // FSM v233b P0 #3b (#3209 E363 c09[584..585] 2-frame abort cure!):
          // Keep `pos:post_map_gps_dist_poll` alive when GPU `dynamicTruth.physSeatedInCar === true` even if VisionV31
          // briefly flickers `s1 === "on_foot"`, while still breaking immediately on `physSeatedInCar === false`,
          // wanted, water, combat, menu, or map!
          const isSeatedForL2Poll = (oPoll) => {
            if (!oPoll || oPoll.s1 === "menu" || oPoll.s1 === "map" || oPoll.s1 === "in_water" || oPoll.s1 === "in_combat") return false;
            const dtP = readDynTruthMission(oPoll);
            if (dtP !== null) return dtP.physSeatedInCar === true;
            return oPoll.s1 === "in_vehicle";
          };
          if (
            minSellShopDistM >= 1000.0 &&
            !wpRes.skipped &&
            !cardDistAlreadyGeMin &&
            initialGpsDistM === null &&
            !isWantedForL2Now() &&
            !isInWaterForMapVeto(ctx.obs, ctx) &&
            isSeatedForL2Poll(ctx.obs)
          ) {
            let pollGpsT = 0.0;
            const maxPollGpsSec = (c.postMapGpsPollSec !== undefined && Number.isFinite(Number(c.postMapGpsPollSec)))
              ? Math.max(0.0, Math.min(2.0, Number(c.postMapGpsPollSec)))
              : 1.20;
            while (
              pollGpsT < maxPollGpsSec &&
              initialGpsDistM === null &&
              isSeatedForL2Poll(ctx.obs) &&
              !isInWaterForMapVeto(ctx.obs, ctx) &&
              !isWantedForL2Now()
            ) {
              cycleYielded = true;
              const pollAct = { lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0, buttons: [], stage: "driving", tag: "pos:post_map_gps_dist_poll" };
              if (globalThis.__FSM_HFSM__ && typeof globalThis.__FSM_HFSM__.stamp === "function") globalThis.__FSM_HFSM__.stamp(pollAct, "4e");
              yield pollAct;
              pollGpsT += stepDt(ctx.obs);
              initialGpsDistM = readLiveGpsDistMMission(ctx.obs);
            }
          }
          let stepUpUsed = false;
          if (
            minSellShopDistM >= 1000.0 &&
            !wpRes.skipped &&
            !isWantedForL2Now() &&
            !isInWaterForMapVeto(ctx.obs, ctx) &&
            initialGpsDistM !== null &&
            initialGpsDistM > 30.0 &&
            initialGpsDistM < Math.min(950.0, minSellShopDistM - 50.0) &&
            ctx.obs &&
            ctx.obs.s1 !== "in_water" &&
            ctx.obs.s1 !== "in_combat"
          ) {
            const nextMinIdx2 = Math.min(5, (Number(wpRes.branchIndex) || 0) + 1);
            const skipNames2 = wpRes.branchName ? [wpRes.branchName] : [];
            postMapCamProbeRanThisCar = false;
            const wpStepUp = yield* safeCall(ctx, "set_paynspray_waypoint", Object.assign({}, passToggleCfg, {
              gpsAlreadyActiveConf: o.gpsAlreadyActiveConf,
              branchIndex: nextMinIdx2,
              minBranchIndex: nextMinIdx2,
              minSellShopDistM: minSellShopDistM,
              skipBranchNames: skipNames2,
              allowSeatedCrossModal: stolenCrossModalPreMap,
              stoleThisCycle: Boolean(stoleThisCycle),
              force: true,
            }));
            if (_safeCallLastYielded) cycleYielded = true;
            stepUpUsed = true;
            if (wpStepUp && wpStepUp.ok) {
              wpRes = wpStepUp;
              globalThis.__FSM_RECENT_SEATED_NO_EXIT_SEC__ = 0.0;
              intentionalExitOrDragoutSinceSeat = false;
              topDownOnFootProbeUsedThisPin = false;
              globalThis.__FSM_SINCE_REAL_MAP_CLOSED_SEC__ = 0.0;
              globalThis.__FSM_POST_MAP_NO_EJECT_GRACE_SEC__ = 10.0;
              postMapAntiEjectProbesUsed = 0;
              if (wpRes.branchIndex !== undefined && Number.isFinite(Number(wpRes.branchIndex))) {
                payNSprayBranchIndex = Math.max(0, Math.min(5, Math.floor(Number(wpRes.branchIndex))));
                summary.payNSprayBranchIndex = payNSprayBranchIndex;
              }
              const pmSnap2 = yield* runPostMapSettleAndSnap(wpStepUp, { afterStepUp: true });
              if (pmSnap2 && pmSnap2.yielded) cycleYielded = true;
              if (pmSnap2 && pmSnap2.ranSnap) postMapCamProbeRanThisCar = true;
              const refreshedDistM = readLiveGpsDistMMission(ctx.obs);
              if (refreshedDistM !== null) initialGpsDistM = refreshedDistM;
            }
          }
          layer2StepUpUsedThisCar = stepUpUsed;
          layer2LastBranchNameThisCar = wpRes.branchName || null;
          layer2DistVerifiedThisCar = Boolean(
            cardDistAlreadyGeMin ||
            stepUpUsed ||
            (initialGpsDistM !== null && initialGpsDistM >= Math.min(950.0, minSellShopDistM - 50.0))
          );
          if (minSellShopDistM >= 1000.0 && layer2DistVerifiedThisCar) {
            globalThis.__FSM_DISTANT_WAYPOINT_LOCKED__ = {
              verifiedGeMin: true,
              branchIndex: payNSprayBranchIndex,
              branchName: wpRes.branchName || null,
              distM: initialGpsDistM !== null ? Math.round(initialGpsDistM) : (wpRes.distM || null),
              stepUpUsed: Boolean(stepUpUsed),
            };
          }
          layer2CanEarlySliceCheck = Boolean(
            minSellShopDistM >= 1000.0 &&
            !wpRes.skipped &&
            !layer2StepUpUsedThisCar &&
            !layer2DistVerifiedThisCar &&
            initialGpsDistM === null
          );
          summary.selectedPayNSprayBranch = {
            index: payNSprayBranchIndex,
            name: wpRes.branchName || null,
            cardDistM: (wpRes.distM !== undefined && wpRes.distM !== null) ? wpRes.distM : null,
            initialGpsDistM: initialGpsDistM !== null ? Math.round(initialGpsDistM) : null,
            stepUpUsed: stepUpUsed,
            stepUpSource: stepUpUsed ? "post_map_settle" : null,
            minSellShopDistM: minSellShopDistM,
          };
          globalThis.__FSM_SELECTED_PAYNSPRAY_BRANCH__ = Object.assign({}, summary.selectedPayNSprayBranch);
        } else {
              // #435 Fix c + Pit Stop 20 (#537) + Pit Stop 81 (#827): 22s retry cooldown + deterministic rail fallback on next retry!
              atlasFailedInVeh = true;
              waypointFailCooldownSec = 22.0;
            }
          }
        }

        // Stage 3: drive_to_paynspray (clean 20s slices via opt_a_toggle_shield + K3 checks + GPS re-lock + stubborn-car abandon!)
        globalThis.__FSM_HIGH_CENTERED_STATE__ = { zeroFlowSec: 0, failedUnstucks: 0, moveResetSec: 0, evadeInterrupted: false };
        globalThis.__FSM_VEHICLE_EVER_MOVED__ = false;
        let carryNonVehicleSec = 0;
        let carryCleanDriveNoGpsSec = 0;
        let vehicleConfirmedDriven = false;
        let prevSliceHadStrongGps = Boolean(summary.payNSpraySkippedAlreadyActive);
        let sinceLastWaypointSec = 0;
        let postMapFalseOnFootRetryUsed = false;
        let failedIgnitionAttempts = 0;
        let postHotwireGraceSec = 0;
        let zeroFlowHotwireCycles = 0;
        let consecutiveFrozenSlices = 0;
        let consecutiveTrappedSlices = 0;
        let gpsLockedFailedRevTotal = 0;
        let gpsLockedZeroProgressSec = 0;
        let noGpsSlicesInVeh = 0;
        let noGpsReversesInVeh = 0;
        shopOverlayFromDrive = false;
        let recentPayNSprayArrivalSec = alreadyAtPayNSprayPreMap ? 0 : 999;
        let recentCloseBaySec = 999;
        let closeBayOffsetAttemptsCarry = 0;
        if (stoleThisCycle) {
          postStealWindowLeftSec = 35.0;
        }
        for (let slice = 1; slice <= o.maxDriveSlices && (effInVehNow() || tdWpCarryPedalSeated || (slice === 1 && mapVerifiedThisCar && ctx.obs && ctx.obs.s1 !== "menu" && ctx.obs.s1 !== "in_water" && ctx.obs.s1 !== "in_combat")); slice++) {
          if (tdWpCarryPedalSeated) tdWpCarryPedalSeated = false;
          if (!globalShadow && isSwimmingWithoutCar(ctx.obs, ctx)) {
            causalVehicleLatched = false;
            vehicleConfirmedDriven = false;
            clearDeadEngineAndEverMovedMissionGlobals();
            yield* safeCall(ctx, "swim_to_shore_sf", Object.assign({ maxDurationSec: 22.0 }, c.swim || {}));
            if (_safeCallLastYielded) cycleYielded = true;
            break;
          }
          if (ctx.flags && ctx.flags.k3NeedsHotwire) {
            const hwPre = yield* safeCall(ctx, "k3_hotwire", Object.assign({}, passToggleCfg, c.hotwire || {}));
            if (_safeCallLastYielded) cycleYielded = true;
            if (hwPre && hwPre.hotwired) summary.hotwireCount++;
          }

          const liveOvSlice = getLiveMissionParams();
          const liveDriveSliceSec = (liveOvSlice && liveOvSlice.driveSliceSec !== undefined && Number.isFinite(Number(liveOvSlice.driveSliceSec)))
            ? Math.min(Math.max(Number(liveOvSlice.driveSliceSec), 1.0), 25.0)
            : sliceSec;
          // Pit Stop 63 (#750 Epoch 63 c05 Sprunk box truck 35s gps=0 drive):
          // If pre-drive set_paynspray_waypoint was skipped due to a brief post-steal s1="on_foot" box-truck camera flicker
          // (or 1★ wanted), cap Slice #1 to 8.0s so we lock Pay 'n' Spray GPS 20s earlier once s1 settles to in_vehicle!
          const needFastGpsSlice = Boolean(
            slice === 1 &&
            wantAutoMark &&
            !globalShadow &&
            !summary.payNSprayMarked &&
            waypointFailCooldownSec <= 0 &&
            !hasActiveGpsRoute(ctx.obs, o.gpsAlreadyActiveConf) &&
            !(c.drive && c.drive.durationSec !== undefined)
          );
          const needEarlyDistSlice = Boolean(
            slice === 1 &&
            layer2CanEarlySliceCheck &&
            !layer2StepUpUsedThisCar &&
            !layer2DistVerifiedThisCar &&
            summary.payNSprayMarked &&
            !(c.drive && c.drive.durationSec !== undefined)
          );
          const effSliceDurationSec = needFastGpsSlice
            ? Math.min(liveDriveSliceSec, 8.0)
            : (needEarlyDistSlice ? Math.min(liveDriveSliceSec, 6.0) : liveDriveSliceSec);
          const liveExitOnFootSec = (liveOvSlice && liveOvSlice.driveExitOnFootSec !== undefined && Number.isFinite(Number(liveOvSlice.driveExitOnFootSec)))
            ? Math.max(0.2, Number(liveOvSlice.driveExitOnFootSec))
            : o.driveExitOnFootSec;

          let earlySliceFirstDistM = null;
          const driveRes = yield* safeCall(ctx, 
            "opt_a_toggle_shield",
            Object.assign({
              exitOnFootFrames: o.driveExitOnFootFrames,
              exitOnFootSec: causalVehicleLatched ? Math.max(liveExitOnFootSec, 3.5) : liveExitOnFootSec,
              causalVehicleLatch: causalVehicleLatched,
              vehicleConfirmedDriven: vehicleConfirmedDriven,
              preserveHighCenteredState: slice > 1,
              confirmedStolenSedan: Boolean(summary.stolenSedanConfirmed || globalThis.__CONFIRMED_STOLEN_SEDAN_IN_SEAT__),
              exitOnTrapped: true,
              failedIgnitionAttempts: failedIgnitionAttempts,
              recentHotwireGraceSec: postHotwireGraceSec,
              hadActiveGps: summary.payNSprayMarked,
              payNSprayMarked: Boolean(summary.payNSprayMarked),
              postStealWindowSec: postStealWindowLeftSec,
              postMapCloseDriveawaySec: (slice === 1 && waypointAttemptsInVeh > 0) ? 4.0 : 0.0,
              suppressEarlyCameraAlignSec: (slice === 1 || postStealWindowLeftSec > 0 || sinceLastWaypointSec <= 3.5) ? 3.5 : 0,
              initialNonVehicleSec: causalVehicleLatched ? carryNonVehicleSec : 0,
              enableRetryGpsLock: Boolean(
                wantAutoMark &&
                !globalShadow &&
                waypointAttemptsInVeh < 5 &&
                !(globalThis.__FSM_MAP_CHECKED_UNMOVED_CAR__ === true && !vehicleConfirmedDriven && globalThis.__FSM_VEHICLE_EVER_MOVED__ !== true)
              ),
              initialCleanDriveNoGpsSec: carryCleanDriveNoGpsSec,
              initialSinceCloseBaySec: recentCloseBaySec,
              initialCloseBayOffsetAttempts: closeBayOffsetAttemptsCarry,
            }, passToggleCfg, c.drive || {}, {
              durationSec: effSliceDurationSec,
              exitOnStateChange: true,
              exitOnK3: true,
            }),
            layer2CanEarlySliceCheck ? function (obsTick) {
              const seatedTickL2 = Boolean(
                obsTick && (
                  obsTick.s1 === "in_vehicle" ||
                  (obsTick.dynamicTruth && obsTick.dynamicTruth.physSeatedInCar === true && obsTick.s1 !== "menu" && obsTick.s1 !== "map")
                )
              );
              if (earlySliceFirstDistM === null && seatedTickL2) {
                const dTick = readLiveGpsDistMMission(obsTick);
                if (dTick !== null) earlySliceFirstDistM = dTick;
              }
            } : null
          );
          if (_safeCallLastYielded) cycleYielded = true;
          summary.driveSlices++;
          summary.lastDrive = driveRes;
          const sliceElapsedNow = (driveRes && Number(driveRes.elapsed)) ? Number(driveRes.elapsed) : 0;
          sinceLastWaypointSec += sliceElapsedNow;
          if (hasCredibleVehicleGps(ctx.obs) || (driveRes && Number(driveRes.sliceGpsSec) > 0) || summary.payNSprayMarked) {
            sinceLastGpsTopSec = 0.0;
          } else {
            sinceLastGpsTopSec = Math.min(999.0, sinceLastGpsTopSec + sliceElapsedNow);
          }
          if (driveRes && driveRes.reason === "stale_gps_standing_on_foot") {
            causalVehicleLatched = false;
            vehicleConfirmedDriven = false;
            clearRecentRunningCarNoTri();
            sinceLastGpsTopSec = 999.0;
            summary.payNSprayMarked = false;
            summary.payNSpraySkippedAlreadyActive = false;
            clearStolenSedanConfirmation();
            break;
          }
          if (postHotwireGraceSec > 0) {
            postHotwireGraceSec = Math.max(0, postHotwireGraceSec - sliceElapsedNow);
          }
          if (postStealWindowLeftSec > 0) {
            postStealWindowLeftSec = Math.max(0, postStealWindowLeftSec - sliceElapsedNow);
          }
          if (waypointFailCooldownSec > 0) {
            waypointFailCooldownSec = Math.max(0, waypointFailCooldownSec - sliceElapsedNow);
          }
          if (driveRes && Number(driveRes.survivalInterrupts) > 0) {
            summary.survivalRecoveries += Number(driveRes.survivalInterrupts);
          }

          if (driveRes && (driveRes.reason === "anti_theft_trap_escaped" || driveRes.antiTheftEscaped === true)) {
            // v132-pit157 (#1107 E156 c01 Anti-Theft Self-Driving EV Breakout):
            // Window already smashed via K6-clean □ (`pos:smash_locked_window_exit`); if still seated with active GPS,
            // tap △ once (`door_prompt_triangle`), then walk cleanly away 4.5s (`pos:anti_theft_ev_walkaway`, `stage: "on_foot"`)
            // and clear ALL vehicle latches so Jason never re-boards the abducted EV!
            if (ctx.obs && ctx.obs.s1 === "in_vehicle" && (Number(ctx.obs.minimapGpsConf) || 0) >= 0.45) {
              let evTri = 0;
              while (evTri < 0.35 && ctx.obs && ctx.obs.s1 === "in_vehicle") {
                cycleYielded = true;
                yield { lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0, buttons: ["triangle"], stage: "door_prompt_triangle", tag: "pos:anti_theft_ev_tri_exit" };
                evTri += stepDt(ctx.obs);
              }
            }
            let evWalk = 0;
            while (evWalk < 4.5 && ctx.obs && ctx.obs.s1 !== "menu" && ctx.obs.s1 !== "map" && ctx.obs.s1 !== "in_water") {
              cycleYielded = true;
              yield { lx: 0.40, ly: -1.0, rx: 0.22, ry: 0, r2: 0, l2: 0, buttons: ["cross"], stage: "on_foot", tag: "pos:anti_theft_ev_walkaway" };
              evWalk += stepDt(ctx.obs);
            }
            summary.antiTheftEscapes = (summary.antiTheftEscapes || 0) + 1;
            causalVehicleLatched = false;
            vehicleConfirmedDriven = false;
            clearRecentRunningCarNoTri();
            summary.payNSprayMarked = false;
            summary.payNSpraySkippedAlreadyActive = false;
            summary.alreadyInVehicle = false;
            summary.stolen = false;
            clearStolenSedanConfirmation();
            globalThis.__DEAD_STOPPED_LOCKPICK_STREAK__ = 0;
            globalThis.__V230_DEAD_ENGINE_IGN_ATTEMPTS__ = 0;
            globalThis.__V230_DEAD_ENGINE_TOTAL_SEC__ = 0.0;
            globalThis.__V230_ALL_AROUND_BOXED_SEC__ = 0.0;
            break;
          }

          if (driveRes && driveRes.exitGuardVetoed !== true && (driveRes.reason === "vehicle_wedged_abandoned" || driveRes.reason === "vehicle_flipped_abandoned" || driveRes.reason === "vehicle_flipped_bailout" || driveRes.reason === "stuck_5c_exhausted_bailout" || driveRes.stuckBailout === true || driveRes.abandonedFlippedCar === true || driveRes.reason === "overturned_car_escaped" || driveRes.overturnedEscaped === true || driveRes.reason === "dead_engine_bailout" || driveRes.deadEngineBailout === true)) {
            const isStillSeatedHealthyRunningAb = (oChk) => {
              const dtChk = (oChk && oChk.dynamicTruth && typeof oChk.dynamicTruth === "object") ? oChk.dynamicTruth : null;
              if (!dtChk) return false;
              const deadSecChk = Number.isFinite(Number(dtChk.physDeadEngineSec)) ? Number(dtChk.physDeadEngineSec) : 0.0;
              return Boolean(
                dtChk.physSeatedInCar === true &&
                dtChk.physEngineActive === true &&
                dtChk.physFlipped !== true &&
                deadSecChk < 1.0 &&
                oChk.s1 !== "in_water" &&
                oChk.vehicleFlipped !== true
              );
            };
            let abortedStillSeatedAb = false;
            const wantedAfterOv = isPoliceActiveForBailoutMission(ctx.obs, ctx);
            if (!wantedAfterOv) {
              // v170-pit198 (#1364 E198 c03 f=1142 & c04 f=172 wedged-car re-steal loop cure!):
              // Wait up to 1.5s for door-exit animation (`s1 === "in_vehicle"`) to finish BEFORE counting walkaway time,
              // then pivot cleanly away (`rx: 0.65` for `0.65s`) and sprint away (`buttons: ["cross"]`, `ly: -1.0`) for
              // `>= 4.5s` on foot so Jason leaves the wedged car far behind instead of immediately re-stealing it!
              // FSM v234b (#3312 E377 c03/c05 exit-guard desync cure): if Jason is STILL seated in an upright healthy
              // running car after the 1.5s door-exit settle (or at any point during walkaway), ABORT walkaway immediately,
              // preserve vehicle latches & Pay 'n' Spray GPS, and resume driving on tick+1!
              let fExit = 0;
              while (fExit < 1.5 && ctx.obs && (ctx.obs.s1 === "in_vehicle" || (ctx.obs.dynamicTruth && ctx.obs.dynamicTruth.physSeatedInCar === true)) && !isPoliceActiveForBailoutMission(ctx.obs, ctx)) {
                if (isStillSeatedHealthyRunningAb(ctx.obs)) {
                  const dtFex = ctx.obs.dynamicTruth;
                  const mmFex = Number(ctx.obs.minimapDiff);
                  if (Number(dtFex.physSpeedMps || 0) >= 1.5 || (Number.isFinite(mmFex) && mmFex >= 2.0)) {
                    abortedStillSeatedAb = true;
                    break;
                  }
                }
                cycleYielded = true;
                yield { lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0, buttons: [], stage: "on_foot", tag: "pos:abandon_stubborn_car_walk" };
                fExit += stepDt(ctx.obs);
              }
              if (abortedStillSeatedAb || isStillSeatedHealthyRunningAb(ctx.obs)) {
                abortedStillSeatedAb = true;
              } else {
                let fWalk = 0;
                while (fWalk < 4.5 && ctx.obs && ctx.obs.s1 !== "menu" && ctx.obs.s1 !== "map" && ctx.obs.s1 !== "in_water" && !isPoliceActiveForBailoutMission(ctx.obs, ctx)) {
                  if (isStillSeatedHealthyRunningAb(ctx.obs)) {
                    abortedStillSeatedAb = true;
                    break;
                  }
                  cycleYielded = true;
                  const rxPivotAb = fWalk < 0.85 ? 0.44 : 0.18;
                  yield { lx: 0.45, ly: -1.0, rx: rxPivotAb, ry: 0, r2: 0, l2: 0, buttons: ["cross"], stage: "on_foot", tag: "pos:abandon_stubborn_car_walk" };
                  const fwdt = stepDt(ctx.obs);
                  if (globalThis.__FSM_LOCK_SPATIAL__ && typeof globalThis.__FSM_LOCK_SPATIAL__.deadReckon === "function") {
                    globalThis.__FSM_LOCK_SPATIAL__.deadReckon(ctx.obs, -1.0, rxPivotAb, fwdt, 0.45, false);
                  }
                  fWalk += fwdt;
                }
              }
            }
            if (abortedStillSeatedAb) {
              continue;
            }
            blacklistBailedOutCarMission(20.0, 5.5);
            summary.abandonedStubbornCars = (summary.abandonedStubbornCars || 0) + 1;
            if (driveRes.reason === "overturned_car_escaped" || driveRes.overturnedEscaped === true) {
              summary.overturnedCarEscapes = (summary.overturnedCarEscapes || 0) + 1;
            }
            causalVehicleLatched = false;
            vehicleConfirmedDriven = false;
            clearRecentRunningCarNoTri();
            globalThis.__CONFIRMED_LOW_SEDAN_SLICE_SEC__ = 0;
            clearStolenSedanConfirmation();
            summary.payNSprayMarked = false;
            summary.payNSpraySkippedAlreadyActive = false;
            summary.alreadyInVehicle = false;
            summary.stolen = false;
            globalThis.__DEAD_STOPPED_LOCKPICK_STREAK__ = 0;
            globalThis.__V230_DEAD_ENGINE_IGN_ATTEMPTS__ = 0;
            globalThis.__V230_DEAD_ENGINE_TOTAL_SEC__ = 0.0;
            globalThis.__V230_ALL_AROUND_BOXED_SEC__ = 0.0;
            armPost3f1bBarrier(3, 0.15);
            break;
          }

          if (driveRes && driveRes.reason === "paynspray_branch_on_cooldown") {
            // v108-addendum (#945 + Stage-5.6.4b `obs.route.destOnCooldown`): Targeted Pay 'n' Spray branch has 🕒 cooldown badge!
            // Rotate immediately to the NEXT open branch `(payNSprayBranchIndex + 1) % 6` without abandoning the sedan!
            payNSprayBranchIndex = (payNSprayBranchIndex + 1) % 6;
            summary.payNSprayBranchIndex = payNSprayBranchIndex;
            summary.payNSprayMarked = false;
            summary.payNSpraySkippedAlreadyActive = false;
            continue;
          }

          if (driveRes && (driveRes.reason === "bicycle_dismount_bailout" || driveRes.unsellableBicycle === true)) {
            // v135-pit160 (#1119 E160 c06/c07 LOMBIKE bicycle already dismounted via △):
            // Settle 0.45s then walk cleanly away 4.5s (`pos:own_car_or_nonsedan_walkaway`) and clear ALL vehicle latches!
            let bkWait = 0;
            while (bkWait < 0.45 && ctx.obs && ctx.obs.s1 !== "menu" && ctx.obs.s1 !== "map") {
              cycleYielded = true;
              yield { lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0, buttons: [], stage: "on_foot", tag: "pos:own_car_or_nonsedan_walkaway" };
              bkWait += stepDt(ctx.obs);
            }
            let bkWalk = 0;
            while (bkWalk < 4.5 && ctx.obs && ctx.obs.s1 !== "menu" && ctx.obs.s1 !== "map" && ctx.obs.s1 !== "in_water") {
              cycleYielded = true;
              yield computeRoadGuidedWalkawayAction(ctx.obs, 1.0);
              bkWalk += stepDt(ctx.obs);
            }
            summary.bicycleBailouts = (summary.bicycleBailouts || 0) + 1;
            causalVehicleLatched = false;
            vehicleConfirmedDriven = false;
            clearRecentRunningCarNoTri();
            clearStolenSedanConfirmation();
            globalThis.__CONFIRMED_LOW_SEDAN_SLICE_SEC__ = 0;
            globalThis.__CONFIRMED_STOLEN_SEDAN_IN_SEAT__ = false;
            summary.payNSprayMarked = false;
            summary.payNSpraySkippedAlreadyActive = false;
            summary.alreadyInVehicle = false;
            summary.stolen = false;
            summary.stolenSedanConfirmed = false;
            armPost3f1bBarrier(3, 0.15);
            break;
          }

          if (driveRes && driveRes.reason === "own_car_or_nonsedan_bailout") {
            // Pit Stop 90 (#865/#867/#868): Instant 0.5s in-seat own-Red-SUV / non-sedan bailout -> △ exit + 7.5s walkaway!
            let sawRedOcBailout = Boolean(
              ctx.obs && ctx.obs.traffic && ctx.obs.traffic.egoVehicle && (
                ctx.obs.traffic.egoVehicle.egoOwnRedSuvRisk === true ||
                (Number(ctx.obs.traffic.egoVehicle.egoRedFrac) || 0) >= 0.12
              )
            );
            // FSM v230g (#2449 — ZERO double-triangle bailout!):
            // If `v230_driving_supervisor` already emitted 4 ticks of K6 `triangle` (`alreadyPressedBailoutTri === true`),
            // skip duplicate `ocTri` so we NEVER tap `triangle` twice and re-enter the car!
            if (driveRes.alreadyPressedBailoutTri !== true) {
              let ocTri = 0;
              while (ocTri < 0.35 && ctx.obs && ctx.obs.s1 !== "menu" && ctx.obs.s1 !== "map") {
                if (ctx.obs.traffic && ctx.obs.traffic.egoVehicle && (ctx.obs.traffic.egoVehicle.egoOwnRedSuvRisk === true || (Number(ctx.obs.traffic.egoVehicle.egoRedFrac) || 0) >= 0.12)) {
                  sawRedOcBailout = true;
                }
                cycleYielded = true;
                yield { lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0, buttons: ["triangle"], stage: "door_prompt_triangle", tag: "pos:own_car_or_nonsedan_bailout" };
                ocTri += stepDt(ctx.obs);
              }
            }
            let ocWait = 0;
            while (ocWait < 0.45 && ctx.obs && ctx.obs.s1 !== "menu" && ctx.obs.s1 !== "map") {
              if (ctx.obs.traffic && ctx.obs.traffic.egoVehicle && (ctx.obs.traffic.egoVehicle.egoOwnRedSuvRisk === true || (Number(ctx.obs.traffic.egoVehicle.egoRedFrac) || 0) >= 0.12)) {
                sawRedOcBailout = true;
              }
              cycleYielded = true;
              yield { lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0, buttons: [], stage: "on_foot", tag: "pos:own_car_or_nonsedan_walkaway" };
              ocWait += stepDt(ctx.obs);
            }
            let ocWalk = 0;
            let sawOnFootOcSec = 0;
            const isUnsellableCommOc = Boolean(driveRes && driveRes.unsellableCommercial === true);
            const ocWalkSec = isUnsellableCommOc ? 9.5 : 7.5;
            while (ocWalk < ocWalkSec && ctx.obs && ctx.obs.s1 !== "menu" && ctx.obs.s1 !== "map" && ctx.obs.s1 !== "in_water") {
              if (ctx.obs.traffic && ctx.obs.traffic.egoVehicle && (ctx.obs.traffic.egoVehicle.egoOwnRedSuvRisk === true || (Number(ctx.obs.traffic.egoVehicle.egoRedFrac) || 0) >= 0.12)) {
                sawRedOcBailout = true;
              }
              const allowOcEarlyBreak = isUnsellableCommOc
                ? false
                : (sawRedOcBailout ? (sawOnFootOcSec >= 2.5 && ocWalk >= 3.5) : (ocWalk >= 0.8));
              if (allowOcEarlyBreak && ctx.obs.s1 === "in_vehicle" && ctx.obs.engineRunning === true) {
                const C_wk = globalThis.__FSM_DRIVING_CORE__;
                const clsWk = (C_wk && typeof C_wk.inspectEgoVehicleClass === "function") ? C_wk.inspectEgoVehicleClass(ctx.obs) : null;
                if (clsWk && clsWk.isConfirmedNonRedSedan) {
                  globalThis.__PERSONAL_CAR_NEAR_TICKS__ = 0;
                  break;
                }
              }
              cycleYielded = true;
              yield computeRoadGuidedWalkawayAction(ctx.obs, 1.0);
              const odt = stepDt(ctx.obs);
              ocWalk += odt;
              if (ctx.obs && ctx.obs.s1 === "on_foot") sawOnFootOcSec += odt;
            }
            bailedOutOwnOrNonSedanThisDriveCycle = sawRedOcBailout || ctx.obs.s1 !== "in_vehicle";
            postWalkawayInVehCooldownSec = 10.0;
            causalVehicleLatched = false;
            vehicleConfirmedDriven = false;
            summary.payNSprayMarked = false;
            summary.alreadyInVehicle = false;
            summary.stolen = false;
            clearStolenSedanConfirmation();
            clearRecentRunningCarNoTri();
            blacklistBailedOutCarMission(20.0, 5.5);
            globalThis.__POST_REJECT_WALK_CLEAR_SEC__ = 3.0;
            armPost3f1bBarrier(3, 0.15);
            recentPayNSprayArrivalSec = 999;
            break;
          }

          if (driveRes && driveRes.reason === "paynspray_vehicle_rejected") {
            // Pit Stop 88 (#856) + Pit Stop 89 (#861 Stage-5.6 `「無法替此載具提供服務」` box truck / bulldozer bailout!):
            // Reverse 1.5s (`l2=0.72`) -> tap K6-clean `△` -> settle 0.5s -> walk 3.0s away onto street to grab a sedan/SUV!
            let rjRev = 0;
            while (rjRev < 1.5 && ctx.obs && ctx.obs.s1 !== "menu" && ctx.obs.s1 !== "map") {
              cycleYielded = true;
              yield { lx: 0.45, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0.72, buttons: [], stage: "driving", tag: "pos:paynspray_rejected_rev" };
              rjRev += stepDt(ctx.obs);
            }
            let rjTri = 0;
            while (rjTri < 0.35 && ctx.obs && ctx.obs.s1 !== "menu" && ctx.obs.s1 !== "map") {
              cycleYielded = true;
              yield { lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0, buttons: ["triangle"], stage: "door_prompt_triangle", tag: "pos:paynspray_rejected_exit" };
              rjTri += stepDt(ctx.obs);
            }
            let rjWait = 0;
            while (rjWait < 0.50 && ctx.obs && ctx.obs.s1 !== "menu" && ctx.obs.s1 !== "map") {
              cycleYielded = true;
              yield { lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0, buttons: [], stage: "on_foot", tag: "pos:paynspray_rejected_exit" };
              rjWait += stepDt(ctx.obs);
            }
            let rjWalk = 0;
            while (rjWalk < 3.0 && ctx.obs && ctx.obs.s1 !== "menu" && ctx.obs.s1 !== "map" && ctx.obs.s1 !== "in_water") {
              const r9Rj = Array.isArray(ctx.obs.corridorRoad9) && ctx.obs.corridorRoad9.length === 9 ? ctx.obs.corridorRoad9 : null;
              let walkLxRj = 0.45;
              if (r9Rj) {
                const lR = Math.max(Number(r9Rj[0]) || 0, Number(r9Rj[1]) || 0, Number(r9Rj[2]) || 0);
                const rR = Math.max(Number(r9Rj[6]) || 0, Number(r9Rj[7]) || 0, Number(r9Rj[8]) || 0);
                if (Math.abs(lR - rR) >= 0.15) walkLxRj = lR > rR ? -0.55 : 0.55;
              }
              cycleYielded = true;
              yield {
                lx: walkLxRj, ly: -1.0, rx: walkLxRj * 0.55, ry: 0, r2: 0, l2: 0,
                buttons: ["cross"], stage: "on_foot", tag: "pos:paynspray_rejected_walkaway",
              };
              rjWalk += stepDt(ctx.obs);
            }
            causalVehicleLatched = false;
            vehicleConfirmedDriven = false;
            summary.payNSprayMarked = false;
            summary.alreadyInVehicle = false;
            summary.stolen = false;
            clearStolenSedanConfirmation();
            clearRecentRunningCarNoTri();
            blacklistBailedOutCarMission(20.0, 5.5);
            recentPayNSprayArrivalSec = 999;
            break;
          }

          if ((driveRes && (driveRes.reason === "state_changed:menu" || driveRes.shopOverlayDetected === true)) || (ctx.obs.s1 === "menu" && !isFalseMenuLiveDriveMission(ctx.obs))) {
            // Pit Stop 88 (#856): Immediately break straight into Stage 4 `sell_car_menu` without running any GPS/K3/abandon logic!
            shopOverlayFromDrive = Boolean(driveRes && driveRes.shopOverlayDetected);
            break;
          }

          if (driveRes && driveRes.reason === "state_changed:map" || ctx.obs.s1 === "map") {
            // v107-sell-menu-calibrated (#936 Bug #2): If VisionV31 tagged the dark Pay 'n' Spray shop as `s1 === "map"`,
            // NEVER tap `circle` to exit the shop — break immediately straight into Stage 4 `sell_car_menu`!
            const C_mapShop = globalThis.__FSM_DRIVING_CORE__;
            const isShopOnMap = () => Boolean(
              C_mapShop && typeof C_mapShop.detectPayNSprayShopOcr === "function" && C_mapShop.detectPayNSprayShopOcr(ctx.obs).shopOpen
            );
            if (isShopOnMap()) {
              shopOverlayFromDrive = true;
              break;
            }
            // Pit Stop 25 (ep25 live_t6m30s.jpg): NEVER loop opt_a_toggle_shield while stuck on Map screen!
            // Tap K6-clean `circle` (`關閉選單 ○`) up to 4x until back in gameplay.
            for (let mc = 0; mc < 4 && (ctx.obs.s1 === "map" || ctx.obs.s1 === "menu") && !isShopOnMap(); mc++) {
              let mt = 0;
              while (mt < 0.20 && (ctx.obs.s1 === "map" || ctx.obs.s1 === "menu") && !isShopOnMap()) {
                cycleYielded = true;
                yield { buttons: ["circle"], stage: "map_waypoint", tag: "pos:exit_accidental_map_circle" };
                mt += stepDt(ctx.obs);
              }
              mt = 0;
              while (mt < 0.50 && (ctx.obs.s1 === "map" || ctx.obs.s1 === "menu") && !isShopOnMap()) {
                cycleYielded = true;
                yield { buttons: [], stage: "map_waypoint", tag: "pos:exit_accidental_map_settle" };
                mt += stepDt(ctx.obs);
              }
            }
            if (isShopOnMap()) {
              shopOverlayFromDrive = true;
              break;
            }
            if (ctx.obs.s1 === "map" || ctx.obs.s1 === "menu") break;
            continue;
          }

          if (
            driveRes &&
            (driveRes.reason === "state_changed:on_foot" ||
              driveRes.reason === "state_changed:in_combat" ||
              driveRes.reason === "survival_recovery:swim_to_shore" ||
              driveRes.reason === "false_in_vehicle_on_foot" ||
              driveRes.reason === "false_in_vehicle_on_foot_ambient_rpm" ||
              driveRes.reason === "on_foot_settle_timeout" ||
              driveRes.reason === "stale_gps_standing_on_foot")
          ) {
            // FSM v232y + FSM v233a P0 #1d (#3201 E362 c08 f=1684..1733 33s-late on-foot snap leak cure):
            // Gate `inPostMapCamGraceWindow` STRICTLY on monotonic `__FSM_SINCE_REAL_MAP_CLOSED_SEC__ <= 4.5`
            // (never reset by new `driveCycle`!) AND reject `onFootNpcVetoed` when no active GPS or egoCar exists,
            // so `pos:post_map_cam_snap_probe` NEVER leaks > 4.5s after Map close or while walking on foot (`gps=0`)
            // while preserving Gate #96 C2 immediate post-map high-angle `gps=1.0` exhaustion cleanly!
            const realSinceMapClosedSec = Number(globalThis.__FSM_SINCE_REAL_MAP_CLOSED_SEC__);
            const elapsedSinceMapClose = sinceLastWaypointSec + (Number(driveRes && driveRes.elapsed) || 0);
            const onFootNpcNoVehicleProof = Boolean(
              driveRes.onFootNpcVetoed === true &&
              Number(ctx.obs && ctx.obs.minimapGpsConf || 0) < 0.25 &&
              !(ctx.obs && ctx.obs.traffic && ctx.obs.traffic.egoCarVisible === true)
            );
            const inPostMapCamGraceWindow = Boolean(
              driveRes.reason === "false_in_vehicle_on_foot" &&
              !globalShadow &&
              slice === 1 &&
              (mapVerifiedThisCar || summary.stolenSedanConfirmed || globalThis.__CONFIRMED_STOLEN_SEDAN_IN_SEAT__ === true) &&
              Number.isFinite(realSinceMapClosedSec) &&
              realSinceMapClosedSec <= 4.5 &&
              elapsedSinceMapClose <= 3.5 &&
              !onFootNpcNoVehicleProof &&
              !driveRes.sunnyOnFootFalseSeatedVetoed &&
              !driveRes.npcDragoutDetected &&
              !driveRes.yankedIntoCombat &&
              ctx.obs &&
              ctx.obs.s1 !== "in_water" &&
              ctx.obs.s1 !== "in_combat" &&
              ctx.obs.s1 !== "menu" &&
              ctx.obs.s1 !== "map" &&
              ctx.obs.protagonistStandingVisible !== true &&
              !isOnFootFalseInVehicleVetoMission(ctx.obs) &&
              !isSwimmingWithoutCar(ctx.obs, ctx)
            );
            if (inPostMapCamGraceWindow && !postMapFalseOnFootRetryUsed && !postMapCamProbeRanThisCar) {
              postMapFalseOnFootRetryUsed = true;
              postMapCamProbeRanThisCar = true;
              const snapRes2 = yield* runPostMapCamSnapProbe(true);
              if (snapRes2 && snapRes2.yielded) cycleYielded = true;
              if (snapRes2 && snapRes2.seatedNow) {
                causalVehicleLatched = true;
                continue;
              }
            } else if (
              driveRes.reason === "false_in_vehicle_on_foot" &&
              !driveRes.sunnyOnFootFalseSeatedVetoed &&
              !driveRes.npcDragoutDetected &&
              !driveRes.yankedIntoCombat &&
              isTopDownWallPinSeatedFlipCandidate(ctx.obs)
            ) {
              const tdWpS3 = yield* runTopDownWallPinOnFootProbe();
              if (tdWpS3 && tdWpS3.yielded) cycleYielded = true;
              if (tdWpS3 && tdWpS3.seatedNow) {
                causalVehicleLatched = true;
                if (tdWpS3.pedalMotionProof) {
                  tdWpCarryPedalSeated = true;
                  armRecentRunningCarNoTri();
                }
                continue;
              }
            }
            // #435 Fix a + Pit Stop 120 (#978) + FSM v230i (Gate #52 E311 `v230_onfoot_settle_wait` 30s K5 deadlock cure):
            // ALWAYS clear vehicle latch & flags cleanly on exit to on_foot / in_combat!
            // On `on_foot_settle_timeout` / `stale_gps_standing_on_foot`, enforce 10s on-foot GPS re-entry cooldown!
            if (driveRes.reason === "on_foot_settle_timeout" || driveRes.reason === "stale_gps_standing_on_foot") {
              onFootSettleGpsCooldownSec = 10.0;
            }
            if (driveRes.sunnyOnFootFalseSeatedVetoed === true) {
              onFootSettleGpsCooldownSec = Math.max(onFootSettleGpsCooldownSec, 8.0);
            }
            const wasDrivenNoTriUnseat = Boolean(
              (vehicleConfirmedDriven || driveRes.vehicleConfirmedDriven === true || driveRes.sliceMovedPhysically === true) &&
              (driveRes.reason === "false_in_vehicle_on_foot" || driveRes.reason === "on_foot_settle_timeout" || driveRes.reason === "state_changed:on_foot") &&
              !driveRes.sunnyOnFootFalseSeatedVetoed &&
              !driveRes.npcDragoutDetected &&
              !driveRes.yankedIntoCombat &&
              ctx.obs && ctx.obs.s1 !== "in_combat" && ctx.obs.s1 !== "in_water" &&
              ctx.obs.protagonistStandingVisible !== true
            );
            if (wasDrivenNoTriUnseat) {
              armRecentRunningCarNoTri();
            } else if (
              driveRes.sunnyOnFootFalseSeatedVetoed ||
              driveRes.reason === "state_changed:in_combat" ||
              driveRes.reason === "survival_recovery:swim_to_shore" ||
              driveRes.reason === "stale_gps_standing_on_foot" ||
              driveRes.npcDragoutDetected ||
              driveRes.yankedIntoCombat
            ) {
              clearRecentRunningCarNoTri();
              markIntentionalExitOrDragout();
              clearDistantWaypointLock();
            }
            causalVehicleLatched = false;
            vehicleConfirmedDriven = false;
            lastCycleWasOnFoot = true;
            summary.alreadyInVehicle = false;
            summary.stolen = false;
            if (driveRes.reason === "false_in_vehicle_on_foot" || driveRes.reason === "false_in_vehicle_on_foot_ambient_rpm") {
              postWalkawayInVehCooldownSec = Math.max(postWalkawayInVehCooldownSec, 2.5);
            }
            const preserveDeadOnFoot = Boolean(
              driveRes.reason !== "state_changed:in_combat" &&
              driveRes.reason !== "survival_recovery:swim_to_shore" &&
              !driveRes.ownCarProtected &&
              !driveRes.onFootNpcVetoed &&
              (driveRes.preserveDeadEngineCounters === true || isTransientOverheadOrSeatedOnFootMission(ctx.obs))
            );
            preserveDeadEngineAcrossCycle = preserveDeadOnFoot;
            clearStolenSedanConfirmation(preserveDeadOnFoot);
            if (
              driveRes.reason === "state_changed:in_combat" ||
              driveRes.npcDragoutDetected ||
              driveRes.yankedIntoCombat ||
              (ctx.obs && ctx.obs.s1 === "in_combat")
            ) {
              // FSM v232q (#3097 E351 c07): Blacklist the pullout/combat zone (`25s, 10m`) so after sprinting away,
              // `lock_and_approach_target` NEVER locks back onto the SUV/truck sitting right beside the angry NPC!
              globalThis.__FSM_BEV_TARGET__ = null;
              if (!Array.isArray(globalThis.__FSM_BLACKLISTED_CARS__)) globalThis.__FSM_BLACKLISTED_CARS__ = [];
              const blCmb = globalThis.__FSM_BLACKLISTED_CARS__;
              let mergedCmb = false;
              for (let biC = 0; biC < blCmb.length; biC++) {
                if (blCmb[biC] && Math.hypot(Number(blCmb[biC].fwdM) || 0, Number(blCmb[biC].latM) || 0) <= 4.0) {
                  blCmb[biC].radiusM = Math.max(Number(blCmb[biC].radiusM) || 0, 10.0);
                  blCmb[biC].ttlSec = Math.max(Number(blCmb[biC].ttlSec) || 0, 25.0);
                  blCmb[biC].reason = "combat_pullout_zone";
                  mergedCmb = true;
                  break;
                }
              }
              if (!mergedCmb) {
                blCmb.push({ fwdM: 0.0, latM: 0.0, radiusM: 10.0, ttlSec: 25.0, reason: "combat_pullout_zone" });
              }
              combatVetoLeftSec = 8.0;
              yield* runCombatEscapeSprint();
            }
            summary.payNSprayMarked = false;
            summary.payNSpraySkippedAlreadyActive = false;
            carryNonVehicleSec = 0;
            carryCleanDriveNoGpsSec = 0;
            failedIgnitionAttempts = 0;
            postHotwireGraceSec = 0;
            zeroFlowHotwireCycles = 0;
            consecutiveFrozenSlices = 0;
            consecutiveTrappedSlices = 0;
            gpsLockedFailedRevTotal = 0;
            gpsLockedZeroProgressSec = 0;
            noGpsSlicesInVeh = 0;
            noGpsReversesInVeh = 0;
            waypointAttemptsInVeh = 0;
            atlasFailedInVeh = false;
            if (driveRes.sunnyOnFootFalseSeatedVetoed === true) {
              armPost3f1bBarrier(3, 0.15);
            } else if ((driveRes.reason === "false_in_vehicle_on_foot" || driveRes.reason === "false_in_vehicle_on_foot_ambient_rpm") && !globalShadow && !inPostMapCamGraceWindow) {
              // #435 Fix b: walk decisively off the shiny glass bridge / patio toward the street (K6-clean on_foot!)
              const hoodOff = Array.isArray(ctx.obs && ctx.obs.upperHoodLCR) && ctx.obs.upperHoodLCR.length >= 3
                ? ctx.obs.upperHoodLCR
                : [0.5, 0.5, 0.5];
              const walkSign = Number(hoodOff[0]) >= Number(hoodOff[2]) ? -1.0 : 1.0;
              let walkOffSec = 0;
              while (walkOffSec < 2.5 && ctx.obs.s1 !== "menu") {
                // FSM v231d (#2807/#2811 E329 c02): Abort `walk_off_false_vehicle` immediately on tick 1
                // whenever GPU `obs.dynamicTruth.physSeatedInCar === true` (NEVER coast 2.5s `r2=0` into a wall!)
                const dtWalkOff = readDynTruthMission(ctx.obs);
                if (dtWalkOff !== null && dtWalkOff.physSeatedInCar === true) {
                  causalVehicleLatched = true;
                  lastCycleWasOnFoot = false;
                  postWalkawayInVehCooldownSec = 0.0;
                  break;
                }
                cycleYielded = true;
                const walkOffAct = {
                  lx: 0.60 * walkSign,
                  ly: -1.0,
                  rx: 0.30 * walkSign,
                  ry: 0,
                  r2: 0,
                  l2: 0,
                  buttons: [],
                  stage: "on_foot",
                  tag: "pos:walk_off_false_vehicle",
                };
                if (globalThis.__FSM_HFSM__ && typeof globalThis.__FSM_HFSM__.stamp === "function") {
                  globalThis.__FSM_HFSM__.stamp(walkOffAct, "3f");
                }
                yield walkOffAct;
                walkOffSec += stepDt(ctx.obs);
              }
              armPost3f1bBarrier(3, 0.15);
            }
            break;
          }
          if (driveRes && driveRes.causalVehicleLatched) {
            causalVehicleLatched = true;
          }
          if (driveRes && (driveRes.vehicleConfirmedDriven || driveRes.sliceMovedPhysically)) {
            armRecentRunningCarNoTri();
          }
          if (driveRes && driveRes.vehicleConfirmedDriven) {
            vehicleConfirmedDriven = true;
            globalThis.__FSM_MAP_CHECKED_UNMOVED_CAR__ = false;
            globalThis.__V230_NEVER_MOVED_DEAD_SEC__ = 0.0;
          }
          carryNonVehicleSec = (driveRes && Number.isFinite(Number(driveRes.nonVehicleSec)))
            ? Math.max(0, Number(driveRes.nonVehicleSec))
            : 0;
          carryCleanDriveNoGpsSec = (driveRes && Number.isFinite(Number(driveRes.cleanDriveNoGpsSec)))
            ? Math.max(0, Number(driveRes.cleanDriveNoGpsSec))
            : 0;
          // Pit Stop 89 (#861 Fix 2): Track Pay 'n' Spray arrival (< 48ft / destDistNorm <= 0.65) and suppress
          // re-opening the Map for 18s right in front of the garage door!
          const sliceSinceDest = (driveRes && Number.isFinite(Number(driveRes.sinceDestInMinimapSec)))
            ? Number(driveRes.sinceDestInMinimapSec)
            : 999;
          const sliceLastDestDist = (driveRes && Number.isFinite(Number(driveRes.lastDestDistNorm)))
            ? Number(driveRes.lastDestDistNorm)
            : 1.0;
          const liveDestCloseNow = Boolean(
            !isPersonalCarSpoofingGpsMission(ctx.obs) &&
            ctx.obs && ctx.obs.route && ctx.obs.route.destInMinimap === true &&
            Number.isFinite(Number(ctx.obs.route.destDistNorm)) && Number(ctx.obs.route.destDistNorm) <= 0.65
          );
          if (liveDestCloseNow) {
            recentPayNSprayArrivalSec = 0;
          } else if (sliceSinceDest <= 18.0 && sliceLastDestDist <= 0.65) {
            recentPayNSprayArrivalSec = sliceSinceDest;
          } else {
            recentPayNSprayArrivalSec = Math.min(999, recentPayNSprayArrivalSec + sliceElapsedNow);
          }

          // Post-Ignition / Missing-GPS Pay 'n' Spray Re-Lock (Epoch 4 + Pit Stop 20 #537 + Pit Stop 81 #827):
          // Whenever clean driving (`egoCarVisible && minimapDiff >= 4.0`) runs >= 22s with `minimapGpsConf < 0.12`
          // (`reason === "retry_gps_lock"`), OR `minimapGpsConf < 0.35` persists across >= 2 slices, retry
          // `set_paynspray_waypoint` even when `s1` flickers `"on_foot"` while `egoCarVisible === true`!
          const curGpsRatio = (driveRes && Number.isFinite(Number(driveRes.sliceGpsRatio))) ? Number(driveRes.sliceGpsRatio) : 0;
          const isRetryGpsExit = Boolean(driveRes && driveRes.reason === "retry_gps_lock");
          const isSliceOrRetryGps = Boolean(driveRes && (driveRes.reason === "slice_complete" || isRetryGpsExit));
          const revCountSlicePre = (driveRes && Number(driveRes.stuckReversesInSlice)) ? Number(driveRes.stuckReversesInSlice) : 0;
          if (isSliceOrRetryGps && (Number(driveRes.elapsed) >= 5.0 || isRetryGpsExit)) {
            if (curGpsRatio < 0.25) {
              noGpsSlicesInVeh++;
              noGpsReversesInVeh += revCountSlicePre;
            } else if (curGpsRatio >= 0.35) {
              noGpsSlicesInVeh = 0;
              noGpsReversesInVeh = 0;
              carryCleanDriveNoGpsSec = 0;
            }
          }
          const wantedMidDrive = Boolean(
            globalThis.__FSM_SURVIVAL_SF__ &&
            (typeof globalThis.__FSM_SURVIVAL_SF__.isWantedForMapGuard === "function"
              ? globalThis.__FSM_SURVIVAL_SF__.isWantedForMapGuard(ctx.obs, ctx)
              : (typeof globalThis.__FSM_SURVIVAL_SF__.isWantedNow === "function" &&
                 globalThis.__FSM_SURVIVAL_SF__.isWantedNow(ctx.obs, ctx)))
          );
          // FSM v232v R2 (#3155 P1 #3b — Stage 3 Early-Slice Delayed-OCR Layer 2 Fallback):
          // If post-map `<= 1.20s` poll still had `initialGpsDistM === null` (live PS5 1.6Hz HUD fade-in latency),
          // inspect the first live HUD distance observed during Stage 3's early driving slice (`<= 20.0s`,
          // `!nearPayNSprayDestNow`, `!wantedMidDrive`, `!in_water`, `in_vehicle`) and allow AT MOST ONE bounded
          // Layer 2 step-up when `30m < d < 950m`!
          if (layer2CanEarlySliceCheck && !layer2StepUpUsedThisCar && !layer2DistVerifiedThisCar) {
            if (earlySliceFirstDistM === null) {
              const postSliceDistM = readLiveGpsDistMMission(ctx.obs);
              if (postSliceDistM !== null) earlySliceFirstDistM = postSliceDistM;
            }
            const nearPayNSprayDestNow = Boolean(
              liveDestCloseNow ||
              recentPayNSprayArrivalSec < 18.0 ||
              (!isPersonalCarSpoofingGpsMission(ctx.obs) && ctx.obs && ctx.obs.route && ctx.obs.route.destInMinimap === true)
            );
            if (earlySliceFirstDistM !== null) {
              if (earlySliceFirstDistM >= Math.min(950.0, minSellShopDistM - 50.0)) {
                layer2DistVerifiedThisCar = true;
                layer2CanEarlySliceCheck = false;
                if (summary.selectedPayNSprayBranch) {
                  summary.selectedPayNSprayBranch.initialGpsDistM = Math.round(earlySliceFirstDistM);
                  globalThis.__FSM_SELECTED_PAYNSPRAY_BRANCH__ = Object.assign({}, summary.selectedPayNSprayBranch);
                }
              } else if (
                earlySliceFirstDistM > 30.0 &&
                sinceLastWaypointSec <= 20.0 &&
                !nearPayNSprayDestNow &&
                !wantedMidDrive &&
                !isInWaterForMapVeto(ctx.obs, ctx) &&
                ctx.obs &&
                (ctx.obs.s1 === "in_vehicle" || (ctx.obs.dynamicTruth && ctx.obs.dynamicTruth.physSeatedInCar === true && ctx.obs.s1 !== "menu" && ctx.obs.s1 !== "map")) &&
                isSliceOrRetryGps
              ) {
                layer2StepUpUsedThisCar = true;
                layer2CanEarlySliceCheck = false;
                const nextMinIdxEarly = Math.min(5, payNSprayBranchIndex + 1);
                const skipNamesEarly = layer2LastBranchNameThisCar ? [layer2LastBranchNameThisCar] : [];
                postMapCamProbeRanThisCar = false;
                const wpEarlyStep = yield* safeCall(ctx, "set_paynspray_waypoint", Object.assign({}, passToggleCfg, {
                  gpsAlreadyActiveConf: o.gpsAlreadyActiveConf,
                  branchIndex: nextMinIdxEarly,
                  minBranchIndex: nextMinIdxEarly,
                  minSellShopDistM: minSellShopDistM,
                  skipBranchNames: skipNamesEarly,
                  allowSeatedCrossModal: true,
                  stoleThisCycle: Boolean(stoleThisCycle),
                  force: true,
                }));
                if (_safeCallLastYielded) cycleYielded = true;
                sinceLastWaypointSec = 0;
                if (wpEarlyStep && wpEarlyStep.ok) {
                  summary.payNSprayMarked = true;
                  globalThis.__FSM_RECENT_SEATED_NO_EXIT_SEC__ = 0.0;
                  intentionalExitOrDragoutSinceSeat = false;
                  topDownOnFootProbeUsedThisPin = false;
                  globalThis.__FSM_SINCE_REAL_MAP_CLOSED_SEC__ = 0.0;
                  globalThis.__FSM_POST_MAP_NO_EJECT_GRACE_SEC__ = 10.0;
                  postMapAntiEjectProbesUsed = 0;
                  if (wpEarlyStep.branchIndex !== undefined && Number.isFinite(Number(wpEarlyStep.branchIndex))) {
                    payNSprayBranchIndex = Math.max(0, Math.min(5, Math.floor(Number(wpEarlyStep.branchIndex))));
                    summary.payNSprayBranchIndex = payNSprayBranchIndex;
                  }
                  const pmSnapEarly = yield* runPostMapSettleAndSnap(wpEarlyStep, { afterStepUp: true });
                  if (pmSnapEarly && pmSnapEarly.yielded) cycleYielded = true;
                  if (pmSnapEarly && pmSnapEarly.ranSnap) postMapCamProbeRanThisCar = true;
                  const refreshedEarlyM = readLiveGpsDistMMission(ctx.obs);
                  summary.selectedPayNSprayBranch = {
                    index: payNSprayBranchIndex,
                    name: wpEarlyStep.branchName || layer2LastBranchNameThisCar,
                    cardDistM: (wpEarlyStep.distM !== undefined && wpEarlyStep.distM !== null) ? wpEarlyStep.distM : null,
                    initialGpsDistM: refreshedEarlyM !== null ? Math.round(refreshedEarlyM) : Math.round(earlySliceFirstDistM),
                    stepUpUsed: true,
                    stepUpSource: "stage3_early_slice",
                    minSellShopDistM: minSellShopDistM,
                  };
                  globalThis.__FSM_SELECTED_PAYNSPRAY_BRANCH__ = Object.assign({}, summary.selectedPayNSprayBranch);
                  layer2LastBranchNameThisCar = summary.selectedPayNSprayBranch.name;
                  layer2DistVerifiedThisCar = true;
                  globalThis.__FSM_DISTANT_WAYPOINT_LOCKED__ = {
                    verifiedGeMin: true,
                    branchIndex: payNSprayBranchIndex,
                    branchName: layer2LastBranchNameThisCar,
                    distM: summary.selectedPayNSprayBranch.initialGpsDistM,
                    stepUpUsed: true,
                  };
                  waypointFailCooldownSec = 0;
                  noGpsSlicesInVeh = 0;
                  prevSliceHadStrongGps = true;
                }
              } else if (sinceLastWaypointSec > 20.0 || nearPayNSprayDestNow) {
                layer2CanEarlySliceCheck = false;
              }
            } else if (sinceLastWaypointSec > 20.0) {
              layer2CanEarlySliceCheck = false;
            }
          }
          // Pit Stop 28 (#575): Once a police evasion finishes cleanly (!wantedMidDrive) with no Pay 'n' Spray GPS yet,
          // clear cooldown & lock Pay 'n' Spray immediately instead of waiting 45s!
          const justClearedWantedNoGps = Boolean(
            !wantedMidDrive &&
            !summary.payNSprayMarked &&
            driveRes &&
            Number(driveRes.survivalInterrupts) > 0 &&
            curGpsRatio < 0.25
          );
          if (justClearedWantedNoGps || isRetryGpsExit) {
            waypointFailCooldownSec = 0;
            if (isRetryGpsExit) prevSliceHadStrongGps = false;
          }
          const needNoGpsRelock = Boolean(
            isRetryGpsExit ||
            justClearedWantedNoGps ||
            (!summary.payNSprayMarked && waypointAttemptsInVeh === 0) ||
            noGpsSlicesInVeh >= 2 ||
            ((driveRes && (driveRes.sliceMovedPhysically || vehicleConfirmedDriven)) && sinceLastWaypointSec >= 35.0)
          );
          const seatedForGpsRelock = Boolean(
            ctx.obs && (
              ctx.obs.s1 === "in_vehicle" ||
              isRetryGpsExit ||
              (ctx.obs.traffic && ctx.obs.traffic.egoCarVisible === true && (Number(ctx.obs.traffic.egoCarCoverage) || 0) >= 0.22 && ctx.obs.s1 !== "menu" && ctx.obs.s1 !== "map" && ctx.obs.s1 !== "in_water")
            )
          );
          // FSM v230w (#2734 P0 #1b — E324 c03..c07 `5x` redundant Map re-open loop cure!):
          // Once Pause/Map has ALREADY been checked in an unmoved parked car (`!everMovedForMapRelock`),
          // NEVER re-open Pause/Map `2..5x` until the car actually ignites & moves!
          const everMovedForMapRelock = Boolean(
            vehicleConfirmedDriven ||
            globalThis.__FSM_VEHICLE_EVER_MOVED__ === true
          );
          const suppressUnmovedRepeatMap = Boolean(
            !everMovedForMapRelock &&
            (globalThis.__FSM_MAP_CHECKED_UNMOVED_CAR__ === true || waypointAttemptsInVeh >= 1)
          );
          if (
            wantAutoMark &&
            !globalShadow &&
            !wantedMidDrive &&
            !suppressUnmovedRepeatMap &&
            recentPayNSprayArrivalSec >= 18.0 &&
            isSliceOrRetryGps &&
            (Number(driveRes.elapsed) >= 7.5 || isRetryGpsExit) &&
            needNoGpsRelock &&
            curGpsRatio < 0.25 &&
            !prevSliceHadStrongGps &&
            waypointFailCooldownSec <= 0 &&
            waypointAttemptsInVeh < 5 &&
            seatedForGpsRelock &&
            !isInWaterForMapVeto(ctx.obs, ctx)
          ) {
            waypointAttemptsInVeh++;
            carryCleanDriveNoGpsSec = 0;
            const reWp = yield* safeCall(ctx, "set_paynspray_waypoint", Object.assign({}, passToggleCfg, {
              gpsAlreadyActiveConf: 0.40,
              branchIndex: payNSprayBranchIndex,
              minSellShopDistM: minSellShopDistM,
              useMenuVisualAtlas: !atlasFailedInVeh,
              allowSeatedCrossModal: true,
            }));
            if (_safeCallLastYielded) cycleYielded = true;
            sinceLastWaypointSec = 0;
            if (reWp && reWp.noVehicleOnFoot) {
              const isPauseRnv = (oChk) => Boolean(oChk && (oChk.s1 === "menu" || oChk.s1 === "map" || isTopLevelPauseBarOcr(oChk)));
              for (let rnvClr = 0; rnvClr < 6 && ctx.obs && isPauseRnv(ctx.obs); rnvClr++) {
                let rct = 0;
                while (rct < 0.20 && ctx.obs && isPauseRnv(ctx.obs)) {
                  cycleYielded = true;
                  yield { lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0, buttons: ["circle"], stage: "map_waypoint", tag: "pos:mapcard_unsellable_or_own_car_abort" };
                  rct += stepDt(ctx.obs);
                }
                let rcw = 0;
                while (rcw < 0.35 && ctx.obs && (ctx.obs.s1 === "loading" || isPauseRnv(ctx.obs))) {
                  cycleYielded = true;
                  yield { lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0, buttons: [], stage: "map_waypoint", tag: "pos:mapcard_unsellable_or_own_car_abort" };
                  rcw += stepDt(ctx.obs);
                }
              }
              markIntentionalExitOrDragout();
              clearDistantWaypointLock();
              causalVehicleLatched = false;
              vehicleConfirmedDriven = false;
              summary.payNSprayMarked = false;
              summary.alreadyInVehicle = false;
              summary.stolen = false;
              clearStolenSedanConfirmation();
              break;
            }
            if (reWp && reWp.abortVehicle) {
              const isPauseOcrRe = (oCheck) => {
                const C_pre = globalThis.__FSM_DRIVING_CORE__;
                return Boolean(C_pre && typeof C_pre.detectPauseOrMapMenuOcr === "function" && C_pre.detectPauseOrMapMenuOcr(oCheck));
              };
              const isMenuOrMapRe = (oCheck) => Boolean(oCheck && (oCheck.s1 === "menu" || oCheck.s1 === "map" || isPauseOcrRe(oCheck)));
              for (let rClr = 0; rClr < 8 && ctx.obs && (ctx.obs.s1 === "loading" || isMenuOrMapRe(ctx.obs)); rClr++) {
                if (ctx.obs.s1 === "loading" && !isPauseOcrRe(ctx.obs)) {
                  let rlw = 0;
                  while (rlw < 0.35 && ctx.obs && ctx.obs.s1 === "loading" && !isPauseOcrRe(ctx.obs)) {
                    cycleYielded = true;
                    yield { lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0, buttons: [], stage: "map_waypoint", tag: "pos:mapcard_unsellable_or_own_car_abort" };
                    rlw += stepDt(ctx.obs);
                  }
                  continue;
                }
                let rcT = 0;
                while (rcT < 0.20 && ctx.obs && isMenuOrMapRe(ctx.obs)) {
                  cycleYielded = true;
                  yield { lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0, buttons: ["circle"], stage: "map_waypoint", tag: "pos:mapcard_unsellable_or_own_car_abort" };
                  rcT += stepDt(ctx.obs);
                }
                let rcW = 0;
                while (rcW < 0.40 && ctx.obs && (ctx.obs.s1 === "loading" || isMenuOrMapRe(ctx.obs))) {
                  cycleYielded = true;
                  yield { lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0, buttons: [], stage: "map_waypoint", tag: "pos:mapcard_unsellable_or_own_car_abort" };
                  rcW += stepDt(ctx.obs);
                }
              }
              let rTri = 0;
              while (rTri < 0.35 && ctx.obs && !isMenuOrMapRe(ctx.obs)) {
                cycleYielded = true;
                yield { lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0, buttons: ["triangle"], stage: "door_prompt_triangle", tag: "pos:own_car_or_nonsedan_bailout" };
                rTri += stepDt(ctx.obs);
              }
              let rWalk = 0;
              const rWalkSec = (reWp && (reWp.unsellableVehicle || reWp.unsellableCommercial)) ? 9.5 : 7.5;
              while (rWalk < rWalkSec && ctx.obs && !isMenuOrMapRe(ctx.obs) && ctx.obs.s1 !== "in_water") {
                cycleYielded = true;
                yield computeRoadGuidedWalkawayAction(ctx.obs, 1.0);
                rWalk += stepDt(ctx.obs);
              }
              markIntentionalExitOrDragout();
              clearDistantWaypointLock();
              causalVehicleLatched = false;
              vehicleConfirmedDriven = false;
              summary.payNSprayMarked = false;
              summary.alreadyInVehicle = false;
              summary.stolen = false;
              clearStolenSedanConfirmation();
              clearRecentRunningCarNoTri();
              armPost3f1bBarrier(3, 0.15);
              break;
            }
            if (reWp && reWp.stolenSedanConfirmed) {
              summary.stolenSedanConfirmed = true;
              globalThis.__CONFIRMED_STOLEN_SEDAN_IN_SEAT__ = true;
            }
            if (didMapActuallyCheckUnmovedCar(reWp) && !everMovedForMapRelock && globalThis.__FSM_VEHICLE_EVER_MOVED__ !== true) {
              globalThis.__FSM_MAP_CHECKED_UNMOVED_CAR__ = true;
            }
            if (reWp && reWp.ok) {
              summary.payNSprayMarked = true;
              if (reWp.branchIndex !== undefined && Number.isFinite(Number(reWp.branchIndex))) {
                payNSprayBranchIndex = Math.max(0, Math.min(5, Math.floor(Number(reWp.branchIndex))));
                summary.payNSprayBranchIndex = payNSprayBranchIndex;
              }
              causalVehicleLatched = true;
              prevSliceHadStrongGps = true;
              waypointFailCooldownSec = 0;
              noGpsSlicesInVeh = 0;
              noGpsReversesInVeh = 0;
              atlasFailedInVeh = false;
            } else if (reWp && reWp.reason === "skipped_on_foot_not_in_vehicle") {
              // Transient s1="on_foot" skip without strong egoCar proof: do NOT poison atlasFailedInVeh or burn attempts!
              waypointAttemptsInVeh = Math.max(0, waypointAttemptsInVeh - 1);
              waypointFailCooldownSec = 4.0;
            } else {
              atlasFailedInVeh = true;
              waypointFailCooldownSec = 22.0;
            }
          } else if (driveRes && driveRes.reason === "slice_complete" && Number(driveRes.elapsed) >= 5.0) {
            prevSliceHadStrongGps = curGpsRatio >= 0.50;
          }

          const sliceLowRatio = (driveRes && Number(driveRes.elapsed) > 0)
            ? ((Number(driveRes.sliceLowMotionSec) || 0) / Number(driveRes.elapsed))
            : 0;
          const isGenuineFrozenSlice = Boolean(
            driveRes &&
            !driveRes.sliceMovedPhysically &&
            (driveRes.frozenSceneDeadEngine ||
              (driveRes.reason === "slice_complete" && Number(driveRes.elapsed) >= 5.0 && sliceLowRatio >= 0.45))
          );
          if (driveRes && (driveRes.sliceMovedPhysically || (driveRes.reason === "slice_complete" && sliceLowRatio < 0.20))) {
            failedIgnitionAttempts = 0;
            if (driveRes.sliceMovedPhysically) {
              zeroFlowHotwireCycles = 0;
              postHotwireGraceSec = 0;
            }
            consecutiveFrozenSlices = 0;
          } else if (isGenuineFrozenSlice) {
            consecutiveFrozenSlices++;
          }
          // Epoch 16 Mid-Run Hotfix #1 (live_t5m.jpg): High-Centered / Belly-Stranded Vehicle Auto-Abandon!
          // A shuttle bus high-centered on a timber guardrail rocks back-and-forth during ego_stuck_rev (briefly setting
          // sliceMovedPhysically=true!) while repeating >=2 stuck reverses per slice or >=55% low motion with <4.5s
          // sustained non-reverse driving. Abandon cleanly after 2 trapped slices (~40s) instead of looping 250s!
          const revCountSlice = (driveRes && Number(driveRes.stuckReversesInSlice)) ? Number(driveRes.stuckReversesInSlice) : 0;
          const sustainedDriveSlice = (driveRes && Number(driveRes.sliceSustainedDriveSec)) ? Number(driveRes.sliceSustainedDriveSec) : 0;
          const isTrappedHighCenteredSlice = Boolean(
            driveRes &&
            driveRes.reason === "slice_complete" &&
            Number(driveRes.elapsed) >= 8.0 &&
            sustainedDriveSlice < 4.5 &&
            (revCountSlice >= 2 || sliceLowRatio >= 0.55)
          );
          // Pit Stop 39 (#635 c07 0.39 mi white Escalade premature abandon):
          // Whenever we have a healthy GPS-locked vehicle (`hasRealGps || summary.payNSprayMarked || prevSliceHadStrongGps`,
          // not in water, ignition working), require `>= 5` consecutive failed reverses OR `>= 28s` zero-progress before
          // abandoning — never bail out of a GPS-locked SUV after a brief ~8.5s bumper rub against a box truck!
          const gpsLockedHealthyCar = Boolean(
            (hasRealGps(ctx.obs, 0.35) || summary.payNSprayMarked || prevSliceHadStrongGps) &&
            ctx.obs.s1 !== "in_water" &&
            failedIgnitionAttempts < 3
          );
          // FSM v230h (#2473 P0 #1b — E305 c02/c03 `0.16 mi` Blue `PMP 700` premature open-lot abandon cure!):
          // When a GPS-locked healthy sedan is actively maneuvering in a wide-open lot (`bevBfc >= 5.0 && bevRev >= 2.0`,
          // `sliceMovedPhysically === true`), require `>= 8` failed reverses or `>= 55s` zero-progress before ever
          // triggering `abandon_stubborn_car_tri` (truly wedged/boxed/dead-engine cars still bail cleanly)!
          const bevAbChk = (ctx.obs && (ctx.obs.bev || ctx.obs.bev25cm)) || null;
          const openLotManeuveringHealthy = Boolean(
            gpsLockedHealthyCar &&
            bevAbChk &&
            Number(bevAbChk.bestFwdClearM) >= 5.0 &&
            Number(bevAbChk.bestRevClearM) >= 2.0 &&
            driveRes &&
            driveRes.sliceMovedPhysically === true
          );
          const needGpsFailRevs = openLotManeuveringHealthy ? 8 : 5;
          const needGpsZeroProgSec = openLotManeuveringHealthy ? 55.0 : 28.0;
          if (driveRes && driveRes.reason === "vehicle_trapped_zero_motion") {
            consecutiveTrappedSlices = Math.max(consecutiveTrappedSlices, 2);
            gpsLockedZeroProgressSec += Math.max(sliceElapsedNow, 12.0);
          } else if (isTrappedHighCenteredSlice) {
            gpsLockedFailedRevTotal += revCountSlice;
            gpsLockedZeroProgressSec += sliceElapsedNow;
            if (!gpsLockedHealthyCar) {
              consecutiveTrappedSlices += (revCountSlice >= 3 && sustainedDriveSlice < 2.0 ? 2 : 1);
            } else if (gpsLockedFailedRevTotal >= needGpsFailRevs || gpsLockedZeroProgressSec >= needGpsZeroProgSec) {
              consecutiveTrappedSlices = 2;
            }
          } else if (driveRes && driveRes.reason === "slice_complete" && revCountSlice === 0 && (sliceLowRatio < 0.35 || sustainedDriveSlice >= 4.5)) {
            consecutiveTrappedSlices = 0;
            gpsLockedFailedRevTotal = 0;
            gpsLockedZeroProgressSec = 0;
          } else if (gpsLockedHealthyCar && revCountSlice > 0 && sustainedDriveSlice < 4.5) {
            gpsLockedFailedRevTotal += revCountSlice;
            gpsLockedZeroProgressSec += sliceElapsedNow;
            if (gpsLockedFailedRevTotal >= needGpsFailRevs || gpsLockedZeroProgressSec >= needGpsZeroProgSec) {
              consecutiveTrappedSlices = 2;
            }
          }
          if (driveRes && driveRes.hotwireRingFailed) {
            failedIgnitionAttempts++;
          }

          if (ctx.obs.s1 === "menu" && !isFalseMenuLiveDriveMission(ctx.obs)) break;

          const needsK3 = Boolean(
            (ctx.flags && ctx.flags.k3NeedsHotwire) ||
            (driveRes && (driveRes.needsHotwire || driveRes.reason === "engine_not_running_need_hotwire"))
          );
          if (needsK3 && (ctx.obs.s1 === "in_vehicle" || causalVehicleLatched)) {
            cycleYielded = true;
            // If triggered by open-hood dead engine or visible (R) hotwire ring, solve (R) ignition first, then k3_hotwire ○ fallback!
            let solvedByRing = false;
            let lpCamSpunRunningCar = false;
            const confirmedNeverMovedDead = Boolean(
              driveRes &&
              (driveRes.neverMovedTreeShimmerDeadEngine === true || driveRes.gpuDeadEngineTruth === true) &&
              globalThis.__FSM_VEHICLE_EVER_MOVED__ !== true
            );
            if ((!isMidDriveLockpickVetoedMission(ctx.obs, summary.payNSprayMarked) || confirmedNeverMovedDead) && ((driveRes && (driveRes.openHoodDeadEngine || driveRes.fastDeadEngineHotwire)) || isTopdownHotwireActive(ctx))) {
              // v181 + FSM v230v (#2725 P0 #2b — E323 c02 `$4,275 亞班尼 V-STR` missed white `(R)` ring cure!):
              // On confirmed dead-engine hotwire (`openHoodDeadEngine || fastDeadEngineHotwire`), allow `(R)` ignition
              // sweep (`allowBlindIgnitionSweep: true`) guarded by `falseRingMotionThresh: 20.0, falseRingAbortSec: 0.25`
              // so side-view white `(R)` rings ignite cleanly (and non-ring cars still abort in 0.25s to ○ hotwire!).
              const lpIgn = yield* safeCall(ctx, "qte_lockpick", Object.assign(
                {
                  isIgnitionAttempt: true,
                  exitOnInVehicle: false,
                  allowBlindIgnitionSweep: Boolean(driveRes && (driveRes.openHoodDeadEngine || driveRes.fastDeadEngineHotwire)),
                  falseRingMotionThresh: 20.0,
                  falseRingAbortSec: 0.25,
                  waitRingTimeoutSec: 0.6,
                  timeoutSec: 12.0,
                },
                (c.steal && c.steal.lockpick) || {}
              ));
              if (lpIgn && lpIgn.ok) {
                solvedByRing = true;
                summary.hotwireCount++;
                failedIgnitionAttempts = 0;
                consecutiveFrozenSlices = 0;
                consecutiveTrappedSlices = 0;
              } else if (
                lpIgn &&
                (lpIgn.reason === "false_ring_camera_spun" || lpIgn.reason === "timeout_no_ring") &&
                ctx.obs && (
                  (Number(ctx.obs.minimapDiff) || 0) >= 8.0 ||
                  ((Number(ctx.obs.motion) || 0) >= 15.0 && (vehicleConfirmedDriven || summary.payNSprayMarked || (Number(ctx.obs.minimapGpsConf) || 0) >= 0.35))
                )
              ) {
                lpCamSpunRunningCar = true;
                postHotwireGraceSec = 10.0;
                // FSM v233f (#3255 E369 c04 `$5,720 絕品 瑞巴拉 GTS` concrete-wall nose-pin cure):
                // `(R)` spun the 3D chase camera freely (proving NO `(R)` hotwire minigame is open -> car is
                // already running & nose-wedged against a low wall/wheel-stop!). Arm 1-shot open-rear reverse
                // probe in `v230_driving_supervisor.js` so we back straight off the wall instead of revving into
                // the wall again and bailing via `dead_engine_bailout_tri`!
                globalThis.__V233F_CAM_SPUN_REVERSE_PROBE__ = true;
              } else {
                failedIgnitionAttempts++;
              }
            }
            const isZeroFlowK3 = Boolean(driveRes && (driveRes.zeroFlowDeadEngine || driveRes.unignitedNeverMovedRevProof));
            if (!solvedByRing && !lpCamSpunRunningCar && (!ctx.obs.engineRunning || isZeroFlowK3)) {
              const hwPost = yield* safeCall(ctx, "k3_hotwire", Object.assign(
                { ignoreStaleEngineRunning: isZeroFlowK3 },
                passToggleCfg,
                c.hotwire || {}
              ));
              if (hwPost && hwPost.hotwired) {
                summary.hotwireCount++;
              } else {
                failedIgnitionAttempts++;
              }
            }
            if (isZeroFlowK3) {
              postHotwireGraceSec = 10.0;
              zeroFlowHotwireCycles++;
              if (zeroFlowHotwireCycles >= 3 && !vehicleConfirmedDriven) {
                failedIgnitionAttempts = Math.max(failedIgnitionAttempts, 3);
              }
            }
          }

          if (driveRes && Number.isFinite(Number(driveRes.sinceCloseBaySec))) {
            recentCloseBaySec = Number(driveRes.sinceCloseBaySec);
          } else {
            recentCloseBaySec = Math.min(999, recentCloseBaySec + sliceElapsedNow);
          }
          if (driveRes && Number.isFinite(Number(driveRes.closeBayOffsetAttempts))) {
            closeBayOffsetAttemptsCarry = Number(driveRes.closeBayOffsetAttempts);
          }
          // #427 Fix 3 + Pit Stop 106 (#923) + FSM v232u (#3134 E355 c06 0.5m near-sell double-sell cure):
          // NEVER abandon a sellable car outside Pay 'n' Spray (`recentCloseBaySec <= 25s`) until >= 4 offset
          // realignments fail — and extend to < 7 when engine is healthy & BEV proves open rear (`rev >= 2.5m`)!
          const obsAbPre = ctx.obs || {};
          const bevAbPre = (obsAbPre.bev && typeof obsAbPre.bev === "object")
            ? obsAbPre.bev
            : ((obsAbPre.bev25cm && typeof obsAbPre.bev25cm === "object") ? obsAbPre.bev25cm : null);
          const revAbPre = (bevAbPre && Array.isArray(bevAbPre.revArcClearM) && bevAbPre.revArcClearM.length >= 3) ? bevAbPre.revArcClearM : null;
          const openRearAbPre = Boolean(
            revAbPre &&
            Math.max(Number(revAbPre[0]) || 0, Number(revAbPre[1]) || 0, Number(revAbPre[2]) || 0) >= 2.5 &&
            (Number(revAbPre[1]) || 0) >= 2.0
          );
          const healthyEngAbPre = Boolean(
            obsAbPre.engineRunning === true ||
            (obsAbPre.dynamicTruth && obsAbPre.dynamicTruth.physEngineActive === true)
          );
          const nearBayOpenRearHealthyAb = Boolean(
            recentCloseBaySec <= 25.0 &&
            healthyEngAbPre &&
            openRearAbPre &&
            failedIgnitionAttempts < 3 &&
            closeBayOffsetAttemptsCarry < 7
          );
          const suppressAbandonNearOpenBay = Boolean(
            (recentCloseBaySec <= 25.0 && closeBayOffsetAttemptsCarry < 4) ||
            nearBayOpenRearHealthyAb
          );
          const boxedInFencedYard = noGpsSlicesInVeh >= 4 && noGpsReversesInVeh >= 3;
          // Pit Stop 144 (#1045 v125-pit144 E143 c04 dark night avenue false abandon cure):
          // On dark low-contrast night roads, optical-flow egoSpeed dips to 0.10..0.15 while the car is
          // genuinely rolling down an open avenue (`uC >= 0.55`, `mmDiff >= 1.5`, `flow >= 0.012`, healthy engine,
          // no crash/scrape). NEVER abandon a healthy rolling vehicle mid-avenue!
          const obsAb = ctx.obs || {};
          const hoodAb = Array.isArray(obsAb.upperHoodLCR) && obsAb.upperHoodLCR.length >= 3 ? obsAb.upperHoodLCR : [0.85, 0.85, 0.85];
          const hasMmAb = obsAb.minimapDiff !== undefined && obsAb.minimapDiff !== null && Number.isFinite(Number(obsAb.minimapDiff));
          const hasFlowAb = obsAb.flowMagMean !== undefined && obsAb.flowMagMean !== null && Number.isFinite(Number(obsAb.flowMagMean));
          const C_ab = globalThis.__FSM_DRIVING_CORE__;
          const audioAb = (C_ab && typeof C_ab.readAudioEvents === "function") ? C_ab.readAudioEvents(obsAb) : null;
          const damagedEngineAb = Boolean(C_ab && typeof C_ab.detectDamagedEngineOcr === "function" && C_ab.detectDamagedEngineOcr(obsAb));
          const rollingNightOpenRoadAb = Boolean(
            failedIgnitionAttempts < 3 &&
            !damagedEngineAb &&
            !(audioAb && (audioAb.crashImpact >= 0.50 || audioAb.scrape >= 0.40)) &&
            Number(hoodAb[1]) >= 0.55 && Math.min(Number(hoodAb[0]), Number(hoodAb[2])) >= 0.45 &&
            hasMmAb && Number(obsAb.minimapDiff) >= 1.5 &&
            (!hasFlowAb || Number(obsAb.flowMagMean) >= 0.012)
          );
          const currentlyRollingFreely = Boolean(
            (Number(obsAb.egoSpeed) >= 0.25 && Number(obsAb.motion) >= 2.0) ||
            rollingNightOpenRoadAb ||
            (openLotManeuveringHealthy && !damagedEngineAb && gpsLockedZeroProgressSec < 55.0 && consecutiveFrozenSlices < 3)
          );
          const policeActiveForAbandonVeto = isPoliceActiveForBailoutMission(ctx.obs, ctx);
          if (policeActiveForAbandonVeto && (consecutiveTrappedSlices >= 2 || consecutiveFrozenSlices >= 3 || boxedInFencedYard)) {
            // v194 (E225 c14 -> c15 `落網` BUSTED cure): NEVER step out of a vehicle via `abandon_stubborn_car_tri`
            // / `abandon_stubborn_car_walk` while `1★+` police wanted/siren is active — stay in car and drive/reverse away!
            consecutiveTrappedSlices = 0;
            consecutiveFrozenSlices = 0;
            gpsLockedFailedRevTotal = 0;
            gpsLockedZeroProgressSec = 0;
          }
          if (!globalShadow && !policeActiveForAbandonVeto && !currentlyRollingFreely && !suppressAbandonNearOpenBay && (failedIgnitionAttempts >= 3 || consecutiveFrozenSlices >= 3 || consecutiveTrappedSlices >= 2 || boxedInFencedYard)) {
            const stillSeatedInVeh = () =>
              ctx.obs.s1 === "in_vehicle" || Number(ctx.obs && ctx.obs.minimapGpsConf) >= 0.35;
            let abandonTriVetoedByGuard = false;
            for (let exitTry = 1; exitTry <= 3 && ctx.obs.s1 !== "menu"; exitTry++) {
              let abT = 0;
              let abTriSent = 0;
              while (abT < 0.30 && ctx.obs.s1 !== "menu") {
                cycleYielded = true;
                const abTriAct = { lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0, buttons: ["triangle"], stage: "door_prompt_triangle", tag: "pos:abandon_stubborn_car_tri" };
                yield abTriAct;
                abT += stepDt(ctx.obs);
                if (abTriAct.exitGuardVetoed === true) {
                  if (abTriSent === 0) {
                    abandonTriVetoedByGuard = true;
                    break;
                  }
                } else {
                  abTriSent++;
                }
              }
              if (abandonTriVetoedByGuard) break;
              abT = 0;
              while (abT < 2.50 && ctx.obs.s1 !== "menu") {
                cycleYielded = true;
                yield { lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0, buttons: [], stage: "on_foot", tag: "pos:abandon_stubborn_car_exit" };
                abT += stepDt(ctx.obs);
                if (abT >= 1.20 && !stillSeatedInVeh()) break;
              }
              if (!stillSeatedInVeh()) break;
              // Pit Stop 93 (#879 E93 c08 Anti-Theft Locked Door `□ 擊破窗戶` Escape!):
              // If still seated >= 2.0s after pressing △ (`「門窗已上鎖」`), smash window with crisp 0.35s K6-clean `□`
              // (`pos:smash_locked_window_exit`) + 0.40s settle before retrying △!
              let smT = 0;
              while (smT < 0.35 && ctx.obs.s1 !== "menu" && stillSeatedInVeh()) {
                cycleYielded = true;
                yield { lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0, buttons: ["square"], stage: "qte_mash_square", tag: "pos:smash_locked_window_exit" };
                smT += stepDt(ctx.obs);
              }
              smT = 0;
              while (smT < 0.40 && ctx.obs.s1 !== "menu" && stillSeatedInVeh()) {
                cycleYielded = true;
                yield { lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0, buttons: [], stage: "on_foot", tag: "pos:abandon_stubborn_car_exit" };
                smT += stepDt(ctx.obs);
              }
            }
            if (abandonTriVetoedByGuard) {
              consecutiveFrozenSlices = 0;
              consecutiveTrappedSlices = 0;
              gpsLockedFailedRevTotal = 0;
              gpsLockedZeroProgressSec = 0;
              failedIgnitionAttempts = 0;
              noGpsSlicesInVeh = 0;
              noGpsReversesInVeh = 0;
              continue;
            }
            clearRecentRunningCarNoTri();
            blacklistBailedOutCarMission(20.0, 5.5);
            summary.abandonedStubbornCars = (summary.abandonedStubbornCars || 0) + 1;
            const gpsSeatedNow = () => Number(ctx.obs && ctx.obs.minimapGpsConf) >= 0.35;
            if (!gpsSeatedNow() && ctx.obs.s1 !== "menu") {
              // Pit Stop 17 (#521): 180° K6-clean camera turn away (`rx=0.45` x 2.2s = 0 K6 masks in on_foot)
              // followed by 7.5s open-corridor sprint (`cross`) + auto-vault (`square` in qte_mash_square) over low guardrails!
              let turnT = 0;
              while (turnT < 2.20 && ctx.obs.s1 !== "menu" && !gpsSeatedNow()) {
                cycleYielded = true;
                yield {
                  lx: 0.30,
                  ly: -0.65,
                  rx: 0.45,
                  ry: 0,
                  r2: 0,
                  l2: 0,
                  buttons: [],
                  stage: "on_foot",
                  tag: "pos:abandon_stubborn_car_turn",
                };
                turnT += stepDt(ctx.obs);
              }
              let abT = 0;
              let railBlockedSec = 0;
              let vaultCooldownSec = 0;
              while (abT < 7.50 && ctx.obs.s1 !== "menu" && !gpsSeatedNow() && !isPoliceActiveForBailoutMission(ctx.obs, ctx)) {
                cycleYielded = true;
                const d9 = Array.isArray(ctx.obs && ctx.obs.corridorDepth9) && ctx.obs.corridorDepth9.length >= 9
                  ? ctx.obs.corridorDepth9
                  : null;
                const r9 = Array.isArray(ctx.obs && ctx.obs.corridorRoad9) && ctx.obs.corridorRoad9.length >= 9
                  ? ctx.obs.corridorRoad9
                  : null;
                const hood = Array.isArray(ctx.obs && ctx.obs.upperHoodLCR) && ctx.obs.upperHoodLCR.length >= 3
                  ? ctx.obs.upperHoodLCR
                  : [0.5, 0.5, 0.5];
                const curMotion = Number(ctx.obs && ctx.obs.motion);
                const hasLowMotion = Number.isFinite(curMotion) && curMotion < 0.75;
                if (hasLowMotion && vaultCooldownSec <= 0) {
                  railBlockedSec += 0.10;
                } else {
                  railBlockedSec = 0;
                }
                if (railBlockedSec >= 0.90) {
                  railBlockedSec = 0;
                  vaultCooldownSec = 2.0;
                  // Pit Stop 25 (#562 c04 waterfront railing): NEVER vault a railing when NO asphalt road lies ahead
                  // (`maxRoad9 < 0.12`) AND open sky/water horizon lies beyond (`maxHood >= 0.60` or `s1 === "in_water"`)!
                  let maxR9 = 0.0;
                  if (r9) {
                    for (let ri = 0; ri < 9; ri++) {
                      const rv = Number(r9[ri]) || 0;
                      if (rv > maxR9) maxR9 = rv;
                    }
                  }
                  const maxHood = Math.max(Number(hood[0]) || 0, Number(hood[1]) || 0, Number(hood[2]) || 0);
                  const waterfrontDropAhead = (ctx.obs && ctx.obs.s1 === "in_water") || (Boolean(r9) && maxR9 < 0.12 && maxHood >= 0.60);
                  if (waterfrontDropAhead) {
                    const utSign = Number(hood[2]) >= Number(hood[0]) ? 1.0 : -1.0;
                    let ut = 0;
                    while (ut < 1.80 && abT < 7.50 && ctx.obs.s1 !== "menu" && !gpsSeatedNow()) {
                      cycleYielded = true;
                      yield {
                        lx: Number((0.75 * utSign).toFixed(3)),
                        ly: 0.70,
                        rx: Number((0.45 * utSign).toFixed(3)),
                        ry: 0,
                        r2: 0,
                        l2: 0,
                        buttons: [],
                        stage: "on_foot",
                        tag: "pos:abandon_waterfront_uturn",
                      };
                      const udt = stepDt(ctx.obs);
                      ut += udt;
                      abT += udt;
                    }
                    continue;
                  }
                  let vt = 0;
                  while (vt < 0.22 && abT < 7.50 && ctx.obs.s1 !== "menu" && !gpsSeatedNow()) {
                    cycleYielded = true;
                    yield {
                      lx: 0,
                      ly: -0.95,
                      rx: 0,
                      ry: 0,
                      r2: 0,
                      l2: 0,
                      buttons: ["cross"],
                      stage: "on_foot",
                      tag: "pos:abandon_stubborn_car_vault",
                    };
                    const vdt = stepDt(ctx.obs);
                    vt += vdt;
                    abT += vdt;
                  }
                  continue;
                }
                if (ctx.obs && ctx.obs.s1 === "in_water") break;
                let awaySteer = Number(hood[2]) >= Number(hood[0]) ? 0.55 : -0.55;
                let walkLyAb = -1.0;
                let walkBtnsAb = ["cross"];
                if (d9) {
                  let bestScore = -1;
                  let bestIdx = 4;
                  let maxRWalk = 0;
                  for (let bi = 0; bi < 9; bi++) {
                    const dVal = Number(d9[bi]) || 0;
                    const rVal = r9 ? (Number(r9[bi]) || 0) : 0;
                    if (rVal > maxRWalk) maxRWalk = rVal;
                    // Pit Stop 25 (#562) + Pit Stop 39 (#635): Road-First Anti-Waterfront Walkaway (`3.0*R + 0.5*D` when `D >= 0.30`)!
                    const sc = dVal >= 0.30 ? (3.0 * rVal + 0.5 * dVal) : (dVal * 0.25);
                    if (sc > bestScore) { bestScore = sc; bestIdx = bi; }
                  }
                  awaySteer = Math.max(-0.85, Math.min(0.85, (bestIdx - 4) * 0.22));
                  // Waterfront embankment cliff guard: if zero road visible (`maxRWalk < 0.08`) & wide-open water ahead (`uC >= 0.72`),
                  // back-turn away from the river instead of sprinting straight off the embankment!
                  if (r9 && maxRWalk < 0.08 && Number(hood[1]) >= 0.72) {
                    const turnSignW = Number(hood[2]) >= Number(hood[0]) ? 1.0 : -1.0;
                    awaySteer = 0.75 * turnSignW;
                    walkLyAb = 0.65;
                    walkBtnsAb = [];
                  }
                }
                const camRx = walkLyAb > 0
                  ? (awaySteer >= 0 ? 0.45 : -0.45)
                  : Math.max(-0.45, Math.min(0.45, awaySteer * 0.50));
                yield {
                  lx: Number(awaySteer.toFixed(3)),
                  ly: walkLyAb,
                  rx: Number(camRx.toFixed(3)),
                  ry: 0,
                  r2: 0,
                  l2: 0,
                  buttons: walkBtnsAb,
                  stage: "on_foot",
                  tag: "pos:abandon_stubborn_car_walk",
                };
                const adt = stepDt(ctx.obs);
                if (globalThis.__FSM_LOCK_SPATIAL__ && typeof globalThis.__FSM_LOCK_SPATIAL__.deadReckon === "function") {
                  globalThis.__FSM_LOCK_SPATIAL__.deadReckon(ctx.obs, walkLyAb, Number(camRx.toFixed(3)), adt, Number(awaySteer.toFixed(3)), false);
                }
                abT += adt;
                if (vaultCooldownSec > 0) vaultCooldownSec = Math.max(0, vaultCooldownSec - adt);
              }
            }
            markIntentionalExitOrDragout();
            clearDistantWaypointLock();
            causalVehicleLatched = false;
            summary.payNSprayMarked = false;
            summary.payNSpraySkippedAlreadyActive = false;
            summary.alreadyInVehicle = false;
            summary.stolen = false;
            clearStolenSedanConfirmation();
            failedIgnitionAttempts = 0;
            postHotwireGraceSec = 0;
            zeroFlowHotwireCycles = 0;
            consecutiveFrozenSlices = 0;
            consecutiveTrappedSlices = 0;
            gpsLockedFailedRevTotal = 0;
            gpsLockedZeroProgressSec = 0;
            noGpsSlicesInVeh = 0;
            noGpsReversesInVeh = 0;
            waypointAttemptsInVeh = 0;
            atlasFailedInVeh = false;
            break;
          }
        }

        if (ctx.obs.s1 === "menu" || shopOverlayFromDrive || (ctx.obs.s1 === "in_vehicle" && !bailedOutOwnOrNonSedanThisDriveCycle)) {
          break;
        }
        if (globalShadow || driveCycle >= maxDriveRetries) {
          break;
        }
        summary.lastCarSpotReason = null;
        summary.lastNearDoorReason = null;
      }

      // Stage 4: sell_car_menu (Pay 'n' Spray menu bounded to 18s)
      // Guard: if s1 === "menu" appeared BEFORE any driving slice / vehicle theft (accidental Pause Menu on foot!),
      // press circle to exit back to gameplay instead of pressing dpad_down + cross in Pause Menu!
      // v107-sell-menu-calibrated (#936 Bugs #3 & #4):
      // 1) If `strongShopMenu` is visible, enter Stage 4 unconditionally (even on `s1 === "map"` or `driveSlices === 0` after live hot-load!).
      // 2) While pressing `circle` to dismiss an accidental Pause overlay, BREAK IMMEDIATELY if Pay 'n' Spray shop OCR appears underneath
      //    and hand off straight to `sell_car_menu` instead of closing the shop!
      const C_s4 = globalThis.__FSM_DRIVING_CORE__;
      const readShopS4 = (obs) => (C_s4 && typeof C_s4.detectPayNSprayShopOcr === "function")
        ? C_s4.detectPayNSprayShopOcr(obs)
        : { shopOpen: false, strongShopMenu: false };
      const shopOcrS4 = readShopS4(ctx.obs);
      const falseMenuS4 = isFalseMenuCamClipWithCtx(ctx, shopOcrS4);
      if ((!falseMenuS4 && ctx.obs.s1 === "menu") || (summary.lastDrive && summary.lastDrive.shopOverlayDetected === true) || shopOcrS4.strongShopMenu || shopOverlayFromDrive) {
        const togglesNow = getToggles(c);
        let allowOverlaySell = Boolean((summary.lastDrive && summary.lastDrive.shopOverlayDetected === true) || shopOcrS4.strongShopMenu || shopOverlayFromDrive);
        const accidentalPauseBeforeDrive =
          !globalShadow &&
          !shopOcrS4.strongShopMenu &&
          (
            isPauseOrMapUiVisible(ctx) ||
            (!allowOverlaySell &&
              togglesNow.sellCarMenu !== false &&
              summary.driveSlices === 0 &&
              !summary.alreadyInVehicle &&
              !summary.stolen)
          );
        const isStrongShopS4 = (obs) => {
          const r = readShopS4(obs);
          return Boolean(r && (r.strongShopMenu || r.sellConfirmModal));
        };
        let revealedShopUnderPause = false;
        if (accidentalPauseBeforeDrive) {
          // v190 (#1620/#1621 E221 c10@2866..3029): Dismiss Pause Menu (`攝影工坊 | ◎商店`) directly via K6-clean
          // `map_waypoint` (`pos:exit_accidental_pause_menu` / `pos:exit_accidental_pause_wait`) with crisp 0.35s
          // event-driven settle — NEVER emitting false `sell_menu_wait` or entering `sell_car_menu` on Pause Menu!
          // FSM v234c (#3325 E379 c06): Belt-and-suspenders — if false `s1="menu"` van-roof clip appears during
          // Pause dismissal (`isFalseMenuCamClipWithCtx`), NEVER loop `○`; unclip camera & break immediately!
          let escElapsed = 0;
          while (escElapsed < 6.0 && (ctx.obs.s1 === "menu" || isPauseOrMapUiVisible(ctx))) {
            if (isFalseMenuCamClipWithCtx(ctx, readShopS4(ctx.obs))) {
              const unclipPauseRes = yield* runFalseMenuCamUnclipProbe();
              if (unclipPauseRes && unclipPauseRes.yielded) cycleYielded = true;
              if (unclipPauseRes && unclipPauseRes.unclipped) {
                causalVehicleLatched = true;
                lastCycleWasOnFoot = false;
              }
              break;
            }
            // v175 (#1468 E205 c17 exact path): inside `accidentalPauseBeforeDrive` (driveSlices===0),
            // ONLY reveal shop on genuine `strongShopMenu || sellConfirmModal` (NEVER weak `shopOpen` toast!).
            if (isStrongShopS4(ctx.obs)) {
              revealedShopUnderPause = true;
              allowOverlaySell = true;
              break;
            }
            let t = 0;
            while (t < 0.18 && escElapsed < 6.0 && (ctx.obs.s1 === "menu" || isPauseOrMapUiVisible(ctx))) {
              if (isStrongShopS4(ctx.obs)) {
                revealedShopUnderPause = true;
                allowOverlaySell = true;
                break;
              }
              cycleYielded = true;
              yield { buttons: ["circle"], stage: "map_waypoint", tag: "pos:exit_accidental_pause_menu" };
              const dt = stepDt(ctx.obs);
              t += dt;
              escElapsed += dt;
            }
            if (revealedShopUnderPause) break;
            t = 0;
            while (t < 0.35 && escElapsed < 6.0 && (ctx.obs.s1 === "menu" || isPauseOrMapUiVisible(ctx))) {
              if (isStrongShopS4(ctx.obs)) {
                revealedShopUnderPause = true;
                allowOverlaySell = true;
                break;
              }
              cycleYielded = true;
              yield { buttons: [], stage: "map_waypoint", tag: "pos:exit_accidental_pause_wait" };
              const dt = stepDt(ctx.obs);
              t += dt;
              escElapsed += dt;
              if (t >= 0.16 && ctx.obs && ctx.obs.s1 !== "menu" && ctx.obs.s1 !== "loading" && !isPauseOrMapUiVisible(ctx)) {
                break;
              }
            }
            if (revealedShopUnderPause || isStrongShopS4(ctx.obs)) {
              revealedShopUnderPause = true;
              allowOverlaySell = true;
              break;
            }
          }
        }
        if (!accidentalPauseBeforeDrive || revealedShopUnderPause) {
          const sellRes = yield* safeCall(ctx, 
            "sell_car_menu",
            Object.assign({}, passToggleCfg, {
              sellMenuTimeoutSec: o.sellMenuTimeoutSec,
              sellMenuDownSteps: o.sellMenuDownSteps,
              allowShopOverlayInVehicle: allowOverlaySell,
              confirmedStolenSedan: Boolean(summary.stolenSedanConfirmed || globalThis.__CONFIRMED_STOLEN_SEDAN_IN_SEAT__),
            })
          );
          if (_safeCallLastYielded) cycleYielded = true;
          summary.sell = sellRes;
          const verifiedSaleRes = Boolean(
            sellRes &&
            sellRes.ok === true &&
            sellRes.sold === true &&
            sellRes.reason === "car_sold" &&
            (sellRes.payoutToast === true || Number(sellRes.confirms || 0) >= 1) &&
            !(Number(ctx.obs && ctx.obs.minimapGpsConf) >= 0.45)
          );
          summary.sold = verifiedSaleRes;
          if (summary.sold) {
            markIntentionalExitOrDragout();
            clearDistantWaypointLock();
            causalVehicleLatched = false;
            clearRecentRunningCarNoTri();
            globalThis.__CONFIRMED_LOW_SEDAN_SLICE_SEC__ = 0;
            globalThis.__FSM_BLACKLISTED_CARS__ = [];
            globalThis.__FSM_REMEMBERED_CARS__ = [];
            globalThis.__FSM_POST_BAILOUT_REBOARD_LOCKOUT__ = null;
            globalThis.__FSM_BEV_TARGET__ = null;
            summary.payNSprayMarked = false;
            summary.payNSpraySkippedAlreadyActive = false;
            summary.alreadyInVehicle = false;
            summary.stolen = false;
            clearStolenSedanConfirmation();
            payNSprayBranchIndex = (payNSprayBranchIndex + 1) % 6;
            summary.payNSprayBranchIndex = payNSprayBranchIndex;
            if (globalThis.__FSM_HFSM__) summary.hfsm = globalThis.__FSM_HFSM__.setState("6c");
          } else if (sellRes && (sellRes.ownCarProtected === true || sellRes.reason === "aborted_own_registered_vehicle_protected")) {
            // v212 Fix 4D (#2039 E270 c05 554s shop-menu infinite loop & K2 freeze cure!):
            // When `sell_car_menu` aborts to protect an own registered vehicle, ensure we hold `circle` (`離開 ◎`)
            // until fully exited outside Pay 'n' Spray, then bail out of the personal vehicle (`triangle` + walkaway)
            // instead of looping back into `sell_car_menu` forever!
            markIntentionalExitOrDragout();
            clearDistantWaypointLock();
            causalVehicleLatched = false;
            globalThis.__CONFIRMED_LOW_SEDAN_SLICE_SEC__ = 0;
            summary.payNSprayMarked = false;
            summary.payNSpraySkippedAlreadyActive = false;
            summary.alreadyInVehicle = false;
            summary.stolen = false;
            clearStolenSedanConfirmation();
            if (continuous) {
              let ownExitSec = 0;
              const stillInOwnShop = () => {
                const oOwn = ctx.obs || {};
                const rOwn = readShopS4(oOwn);
                return Boolean(
                  rOwn.strongShopMenu || rOwn.respraySubMenu ||
                  (oOwn.s1 === "menu" && !isFalseMenuLiveDriveMission(oOwn, rOwn))
                );
              };
              while (ownExitSec < 4.5 && stillInOwnShop()) {
                const holdDurE = readShopS4(ctx.obs).respraySubMenu ? 0.20 : 1.15;
                let ht = 0;
                while (ht < holdDurE && ownExitSec < 4.5 && stillInOwnShop()) {
                  cycleYielded = true;
                  yield { buttons: ["circle"], stage: "sell_car_menu", tag: "pos:sell_menu_protect_own_car" };
                  const hdt = stepDt(ctx.obs);
                  ht += hdt;
                  ownExitSec += hdt;
                }
                let st = 0;
                while (st < 0.65 && ownExitSec < 4.5 && stillInOwnShop()) {
                  cycleYielded = true;
                  yield { buttons: [], stage: "sell_car_menu", tag: "pos:sell_menu_wait" };
                  const sdt = stepDt(ctx.obs);
                  st += sdt;
                  ownExitSec += sdt;
                }
              }
              if (ctx.obs && !stillInOwnShop() && (ctx.obs.s1 === "in_vehicle" || (ctx.obs.traffic && ctx.obs.traffic.egoCarVisible === true))) {
                let btOwn = 0;
                while (btOwn < 0.35 && ctx.obs && ctx.obs.s1 !== "menu" && ctx.obs.s1 !== "map") {
                  cycleYielded = true;
                  yield { lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0, buttons: ["triangle"], stage: "door_prompt_triangle", tag: "pos:own_car_or_nonsedan_bailout" };
                  btOwn += stepDt(ctx.obs);
                }
                let bwOwn = 0;
                while (bwOwn < 1.0 && ctx.obs && ctx.obs.s1 !== "on_foot" && ctx.obs.s1 !== "menu" && ctx.obs.s1 !== "map") {
                  cycleYielded = true;
                  yield { lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0, buttons: [], stage: "on_foot", tag: "pos:own_car_or_nonsedan_wait" };
                  bwOwn += stepDt(ctx.obs);
                }
                let wkOwn = 0;
                const wkSign = (summary.cycles % 2 === 0) ? 1.0 : -1.0;
                while (wkOwn < 4.0 && ctx.obs && ctx.obs.s1 === "on_foot") {
                  cycleYielded = true;
                  yield computeRoadGuidedWalkawayAction(ctx.obs, wkSign);
                  wkOwn += stepDt(ctx.obs);
                }
                clearRecentRunningCarNoTri();
                armPost3f1bBarrier(3, 0.15);
              }
              continue;
            }
          }
          if (summary.sold || (sellRes && sellRes.bypassed) || !continuous) {
            const safeSellReason = summary.sold
              ? "car_sold"
              : ((sellRes && sellRes.reason && sellRes.reason !== "car_sold") ? sellRes.reason : "sell_menu_finished");
            return {
              ok: Boolean(summary.sold || (sellRes && sellRes.ok && sellRes.bypassed)),
              stage: "sell_car_menu",
              reason: safeSellReason,
              summary: summary,
            };
          }
        }
      }

      if (!continuous) {
        const stillInVehEnd = isAlreadyInVehicle(ctx.obs);
        return {
          ok: stillInVehEnd || summary.stolen,
          stage: "drive_to_paynspray",
          reason: stillInVehEnd ? "drive_slices_completed" : "exited_vehicle_before_menu",
          summary: summary,
        };
      }

      summary.lastCarSpotReason = null;
      summary.lastNearDoorReason = null;
      if (!isAlreadyInVehicle(ctx.obs) && !causalVehicleLatched) {
        summary.payNSprayMarked = false;
        globalThis.__CONFIRMED_LOW_SEDAN_SLICE_SEC__ = 0;
        if (!preserveDeadEngineAcrossCycle && !isTransientOverheadOrSeatedOnFootMission(ctx.obs)) {
          clearDeadEngineAndEverMovedMissionGlobals();
        }
      }
      if (cycleYielded) {
        consecutiveMissionIdleTicks = 0;
        staticCutsceneIdleSec = 0.0;
        cutsceneLeanNudgeCdSec = 0.0;
      } else {
        const s1Idle = String((ctx.obs && ctx.obs.s1) || "on_foot");
        const falseMenuIdleNow = Boolean(!globalShadow && s1Idle === "menu" && isFalseMenuCamClipWithCtx(ctx));
        const staticCutsceneIdleNow = Boolean(!globalShadow && s1Idle === "cutscene" && isStaticCutsceneLeanIdle(ctx));
        if (!staticCutsceneIdleNow) {
          staticCutsceneIdleSec = 0.0;
          cutsceneLeanNudgeCdSec = 0.0;
        }
        const isNeutralMenuOrLoadIdle = Boolean(
          globalShadow ||
          (s1Idle === "menu" && !falseMenuIdleNow) ||
          s1Idle === "map" ||
          s1Idle === "loading" ||
          s1Idle === "cutscene"
        );
        consecutiveMissionIdleTicks++;
        // FSM v234c (#3325 E379 c06 Van-Roof Camera-Clip False `s1="menu"` Cure):
        // Do NOT sit frozen in `mission_continuous_idle` or loop `○` when `s1="menu"` contradicts live
        // gameplay (`route.active`, live HUD/street, ZERO Pause/Map/Shop tokens, `viLogoSc < 0.45`)!
        if (falseMenuIdleNow && consecutiveMissionIdleTicks >= 2) {
          consecutiveMissionIdleTicks = 0;
          const unclipIdleRes = yield* runFalseMenuCamUnclipProbe();
          if (unclipIdleRes && unclipIdleRes.unclipped) {
            causalVehicleLatched = true;
            lastCycleWasOnFoot = false;
          }
        } else if (
          staticCutsceneIdleNow &&
          (staticCutsceneIdleSec + 1e-6) >= 8.0 &&
          cutsceneLeanNudgeCdSec <= 1e-6
        ) {
          // FSM v234d (#3343/#3345 E384 c07 Hospital-Respawn Wall-Lean `s1="cutscene"` `30s` K5 Cure):
          // Break static hospital wall-lean idle pose after `>= 8.0s` continuous stillness (repeated <= every `4.0s`)
          // with a brief K6-clean `0.35s` walk-step nudge (`stage="on_foot", ly=-0.60`, HFSM `"1b"`).
          consecutiveMissionIdleTicks = 0;
          causalVehicleLatched = false;
          const leanNudgeRes = yield* runStaticCutsceneLeanNudge();
          if (leanNudgeRes && leanNudgeRes.stillStaticCutscene) {
            cutsceneLeanNudgeCdSec = 4.0;
          } else {
            staticCutsceneIdleSec = 0.0;
            cutsceneLeanNudgeCdSec = 0.0;
          }
        } else if (!isNeutralMenuOrLoadIdle && consecutiveMissionIdleTicks > 4) {
          consecutiveMissionIdleTicks = 0;
          if (s1Idle === "in_vehicle" && !isOnFootFalseInVehicleVetoMission(ctx.obs) && !isSwimmingWithoutCar(ctx.obs, ctx)) {
            if (splitBrainInVehEscCount >= 2) {
              yield* runSplitBrainInVehEscalation();
            } else {
              const idleTdRes = yield* runTopDownSeatCamRelevelProbe();
              if (idleTdRes && idleTdRes.seatedNow) {
                splitBrainInVehEscCount = 0;
                splitBrainMapCheckTried = false;
                consecutiveTopDownInVehProbes = 0;
                causalVehicleLatched = true;
                lastCycleWasOnFoot = false;
              } else {
                splitBrainInVehEscCount++;
                yield* runIdleCameraProbeRecover();
              }
            }
          } else {
            yield* runIdleCameraProbeRecover();
          }
        } else {
          const idleStage = (s1Idle === "in_vehicle" || causalVehicleLatched || isFalseMenuLiveDriveMission(ctx.obs)) ? "driving" : (s1Idle === "menu" ? "sell_car_menu" : "on_foot");
          yield {
            lx: 0,
            ly: 0,
            rx: 0,
            ry: 0,
            r2: 0,
            l2: 0,
            buttons: [],
            stage: idleStage,
            tag: "mission_continuous_idle",
          };
          if (staticCutsceneIdleNow) {
            const dtCutIdle = stepDt(ctx.obs);
            staticCutsceneIdleSec += dtCutIdle;
            if (cutsceneLeanNudgeCdSec > 0.0) {
              cutsceneLeanNudgeCdSec = Math.max(0.0, cutsceneLeanNudgeCdSec - dtCutIdle);
            }
          }
        }
      }
    }
  }

  /**
   * Top-level continuous outer intent loop (`main_loop`).
   */
  function* main_loop(ctx, cfg) {
    const c = cfg && typeof cfg === "object" ? cfg : {};
    const maxRounds = (c.maxRounds !== undefined && c.maxRounds !== null && Number(c.maxRounds) > 0)
      ? Math.floor(Number(c.maxRounds))
      : Infinity;
    // FSM v232v (#3153 Option 1 Distant Pay 'n' Spray `1.0 - 2.0 km` Live Default):
    // Live PS5 entry (`main_loop`, `entryCfg: {}`) targets `>= 1000m` distant shops by default!
    const liveMinSellShopDistM = (c.minSellShopDistM !== undefined && Number.isFinite(Number(c.minSellShopDistM)))
      ? Math.max(0.0, Number(c.minSellShopDistM))
      : 1000.0;

    let rounds = 0;
    let salesCount = 0;
    let payNSprayBranchIndex = Math.max(0, Math.min(5, Math.floor(Number(c.payNSprayBranchIndex !== undefined ? c.payNSprayBranchIndex : c.branchIndex) || 0)));
    let lastResult = null;

    while (rounds < maxRounds) {
      rounds++;
      try {
        lastResult = yield* safeCall(ctx, "steal_and_sell_car", Object.assign({}, c, {
          payNSprayBranchIndex: payNSprayBranchIndex,
          minSellShopDistM: liveMinSellShopDistM,
        }));
      } catch (err) {
        rethrowIfFatalWatchdog(err);
        const msg = (err && err.message) ? String(err.message) : String(err || "main_loop_error");
        lastResult = { ok: false, reason: "main_loop_caught:" + msg.slice(0, 80), caughtException: true };
        const s1Err = String((ctx.obs && ctx.obs.s1) || "on_foot");
        const errStage = s1Err === "in_vehicle" ? "driving" : (s1Err === "menu" ? "sell_car_menu" : "on_foot");
        yield { lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0, buttons: [], stage: errStage, tag: "pos:main_loop_error_recover" };
      }
      if (lastResult && lastResult.summary && lastResult.summary.sold) {
        salesCount++;
        payNSprayBranchIndex = (lastResult.summary.payNSprayBranchIndex !== undefined && Number.isFinite(Number(lastResult.summary.payNSprayBranchIndex)))
          ? (Math.floor(Number(lastResult.summary.payNSprayBranchIndex)) % 6)
          : ((payNSprayBranchIndex + 1) % 6);
      }
      if (rounds >= maxRounds) {
        break;
      }
      const s1 = String((ctx.obs && ctx.obs.s1) || "on_foot");
      const nextStage = (s1 === "in_vehicle" || isFalseMenuLiveDriveMission(ctx.obs)) ? "driving" : (s1 === "menu" ? "sell_car_menu" : "on_foot");
      const soldThisRound = Boolean(lastResult && lastResult.summary && lastResult.summary.sold);
      const nextRoundAct = {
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
      if (globalThis.__FSM_HFSM__) {
        globalThis.__FSM_HFSM__.stamp(nextRoundAct, soldThisRound ? "6c" : (nextStage === "driving" ? "5a" : "1b"));
      }
      yield nextRoundAct;
    }

    return {
      ok: true,
      reason: "main_loop_completed",
      rounds: rounds,
      salesCount: salesCount,
      payNSprayBranchIndex: payNSprayBranchIndex,
      lastResult: lastResult,
    };
  }

  globalThis.PAUSE_MENU_MAP_ROW_SIG = PAUSE_MENU_MAP_ROW_SIG;
  globalThis.MAP_CAT5_VEHICLES_RAIL_SIG = MAP_CAT5_VEHICLES_RAIL_SIG;
  if (typeof registerSkill === "function") {
    registerSkill("sell_car_menu", sell_car_menu);
    registerSkill("set_paynspray_waypoint", set_paynspray_waypoint);
    registerSkill("steal_and_sell_car", steal_and_sell_car);
    registerSkill("main_loop", main_loop);
  }
  // FSM v235f: Pre-compile giant mission/waypoint/sell generators at load time (eliminates >150ms JSC cold-compile trips!)
  try { sell_car_menu({}, { __warmupOnly: true }).next(); } catch (_) {}
  try { set_paynspray_waypoint({}, { __warmupOnly: true }).next(); } catch (_) {}
  try { steal_and_sell_car({}, { __warmupOnly: true }).next(); } catch (_) {}
})();
