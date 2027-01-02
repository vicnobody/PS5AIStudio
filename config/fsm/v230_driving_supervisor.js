// v230_driving_supervisor.js — FSM v230 Clean Single-Core Live BEV V3.7/V3.8a Driving Supervisor
// Pure ES/JS (Apple JSC + Node V8 zero-dependency, ~680 lines replacing 11,203 lines of legacy overrides).
// Core Driving Pipeline (ZERO competing overrides — no corridor_sf_drive / cruise_floor / ego_stuck_rev x7 /
// guardrail_escape_detour / proactive_depth_avoid / camera_align_to_car_nose):
//   [1] Live BEV Grid Topological Path Planner (`bev_topo_planner.js`, <= 0.44ms P95 in JSC)
//   [2] Bicycle-Model Lattice MPC (`unified_lattice_mpc.js`)
//   [3] Single Un-Bypassable Final BEV Safety CBF (`bev_safety_cbf.js`)
//   [4] Unified Slew + 0.0000% r2+l2 Mutex + K6 `stage: "driving"` Lock
// Non-MPC Supervisor Duties (6 clean responsibilities):
//   (1) Modal/UI/Loading/Cutscene/Map-debounce/iFruit Smartphone dismiss
//   (2) Iron Law #1/#2/#3 Red SUV, Police/Commercial/Bicycle, & Wrecked-Car Bailouts
//   (3) 0.35s Seated Entry Debounce, Ambient-RPM On-Foot Exit & Seated Tree-Shade Occlusion Lock
//   (4) Survival Interrupts (`evade_police_sf`, `swim_to_shore_sf`) & K3 Hotwire / Passenger Seat Switch
//   (5) Verified Open-Bay Pay 'n' Spray Homing & Sell-Menu Handoff
//   (6) Post-Steal / Post-Map 4.0s Anti-Pullout Urgent Intent (passed natively into MPC!)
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

  function clamp(v, lo, hi) {
    const n = Number(v);
    if (!Number.isFinite(n)) return lo;
    return n < lo ? lo : (n > hi ? hi : n);
  }

  function readFinite(v, fb) {
    if (v === undefined || v === null) return fb;
    const n = Number(v);
    return Number.isFinite(n) ? n : fb;
  }

  function stepDt(obs) {
    if (obs && obs.dt !== undefined && obs.dt !== null && Number.isFinite(Number(obs.dt))) {
      return clamp(Number(obs.dt), 0.005, 0.25);
    }
    return 0.05;
  }

  function readObsBev(o) {
    if (!o || typeof o !== "object") return null;
    if (o.bev && typeof o.bev === "object") return o.bev;
    if (o.bev25cm && typeof o.bev25cm === "object") return o.bev25cm;
    return null;
  }

  // FSM v231 (#2771 — ML → GPU V3DynamicTruth → CPU Bold-Drive):
  // Canonical 14-field GPU-refined dynamic physical truth contract shared 1:1 with BEV V3.8k (`obs.dynamicTruth`).
  // Returns null when absent so all 67 legacy pre-V3.8k fixtures keep exact historical regression behavior!
  function readDynamicTruth(o) {
    const dt = (o && o.dynamicTruth && typeof o.dynamicTruth === "object") ? o.dynamicTruth : null;
    if (!dt) return null;
    if (typeof dt.physMoving !== "boolean" && typeof dt.physSeatedInCar !== "boolean") return null;
    const rawRevDir = Number(dt.physBestRevDir);
    return {
      physMoving: dt.physMoving === true,
      physSpeedMps: Number.isFinite(Number(dt.physSpeedMps)) ? Math.max(0.0, Number(dt.physSpeedMps)) : 0.0,
      physSignedSpeedMps: Number.isFinite(Number(dt.physSignedSpeedMps)) ? Number(dt.physSignedSpeedMps) : 0.0,
      physStuckPushing: dt.physStuckPushing === true,
      physStuckSec: Number.isFinite(Number(dt.physStuckSec)) ? Math.max(0.0, Number(dt.physStuckSec)) : 0.0,
      physEngineActive: dt.physEngineActive === true,
      physDeadEngineSec: Number.isFinite(Number(dt.physDeadEngineSec)) ? Math.max(0.0, Number(dt.physDeadEngineSec)) : 0.0,
      physSeatedInCar: dt.physSeatedInCar === true,
      physInWater: dt.physInWater === true,
      physCameraHorizonOk: dt.physCameraHorizonOk !== false,
      physPitchDeg: Number.isFinite(Number(dt.physPitchDeg)) ? Number(dt.physPitchDeg) : 0.0,
      physBestOpenSteer: Number.isFinite(Number(dt.physBestOpenSteer)) ? clamp(Number(dt.physBestOpenSteer), -1.0, 1.0) : 0.0,
      physBestClearM: Number.isFinite(Number(dt.physBestClearM)) ? Math.max(0.0, Number(dt.physBestClearM)) : 9.0,
      physBestRevDir: (Number.isFinite(rawRevDir) && rawRevDir < -0.25) ? -1 : ((Number.isFinite(rawRevDir) && rawRevDir > 0.25) ? 1 : 0),
    };
  }

  function core() {
    return globalThis.__FSM_DRIVING_CORE__ || null;
  }

  function cbfMod() {
    return globalThis.__FSM_BEV_CBF__ || null;
  }

  function mpcMod() {
    return globalThis.__FSM_LATTICE_MPC__ || null;
  }

  function survMod() {
    return globalThis.__FSM_SURVIVAL_SF__ || globalThis.__FSM_SURVIVAL__ || null;
  }

  function canEmitR3RearPeek(cfg) {
    if (cfg && cfg.enableRearLookR3Peek === false) return false;
    const ov = globalThis.__FSM_OVERRIDES__;
    const btns = ov && ov.stageMasks && ov.stageMasks.driving && ov.stageMasks.driving.allowButtons;
    return Array.isArray(btns) && btns.indexOf("r3") >= 0;
  }

  function isLegacyExplicitlyForced(cfg) {
    const c = cfg && typeof cfg === "object" ? cfg : {};
    if (c.forceLegacyOptA === true || c.allOff === true || c.dryRun === true || c.mode === "shadow" || c.mode === "off") {
      return true;
    }
    if (c.forceCorridorSF === true) return true;
    const t = c.toggles && typeof c.toggles === "object" ? c.toggles : null;
    if (t) {
      for (let i = 0; i < DRIVING_TOGGLE_KEYS.length; i++) {
        if (t[DRIVING_TOGGLE_KEYS[i]] === false) return true;
      }
    }
    return false;
  }

  /**
   * Strangler-Fig Routing Predicate:
   * Routes 100% of live BEV V3.6/V3.7/V3.8a driving (`bev3dVoxelActive === true` with V3.6+ subVersion,
   * live occupancy grid, or latched `__FSM_SEEN_LIVE_BEV_V230__`) cleanly into `v230_driving_supervisor.js`.
   * Pre-BEV (`bev === null`), legacy V3.5 summary-only tests, and individual legacy toggle-ablation tests
   * route cleanly to frozen `opt_a_legacy_fallback.js`.
   */
  function isLiveBevV230(obs, cfg) {
    const c = cfg && typeof cfg === "object" ? cfg : {};
    if (isLegacyExplicitlyForced(c)) return false;
    if (c.forceV230 === true || readDynamicTruth(obs) !== null) {
      globalThis.__FSM_SEEN_LIVE_BEV_V230__ = true;
      return true;
    }
    const bev = readObsBev(obs);
    if (!bev || bev.bev3dVoxelActive !== true) return false;
    const sub = String(bev.bevSubVersion || "");
    const hasGrid = Boolean(
      (ArrayBuffer.isView(bev.grid) && bev.gridH > 0 && bev.gridW > 0) ||
      (typeof bev.grid112x64Base64 === "string" && bev.grid112x64Base64.length >= 16) ||
      (typeof bev.gridBase64 === "string" && bev.gridBase64.length >= 16)
    );
    const matched = Boolean((/^(3\.[6-9]|[4-9]\.)/).test(sub) || hasGrid);
    if (matched) globalThis.__FSM_SEEN_LIVE_BEV_V230__ = true;
    return matched;
  }

  function isPersonalCarSpoofingDest(obs) {
    const rt = obs && obs.route && typeof obs.route === "object" ? obs.route : null;
    if (!rt || rt.destInMinimap !== true) return false;
    if (rt.personalCarVisible !== true) return false;
    const dDest = readFinite(rt.destDistNorm, 99);
    const dPc = readFinite(rt.personalCarDistNorm, 99);
    const bDest = readFinite(rt.destBearing, 0);
    const bPc = readFinite(rt.personalCarBearing, 99);
    if (Math.abs(dDest - dPc) <= 0.14 && Math.abs(bDest - bPc) <= 0.25) return true;
    return false;
  }

  function readOcrCombined(obs) {
    if (!obs || typeof obs !== "object") return "";
    const parts = [];
    if (Array.isArray(obs.v3LiveOCRSample)) parts.push(obs.v3LiveOCRSample.join(" "));
    else if (obs.v3LiveOCRSample) parts.push(String(obs.v3LiveOCRSample));
    if (obs.ocrText) parts.push(String(obs.ocrText));
    if (obs.hudText) parts.push(String(obs.hudText));
    return parts.join(" ");
  }

  // FSM v230p (#2648/#2649 — Vic's 23:40 E316 c08 screenshot cure):
  // GTA VI on-foot NPC interaction OCR (`平息 ✕ / 警告 □ / 遊客 L2`, incl. OCR-garbled `半总` paired w/ `警告`/`遊客`)
  // is physically IMPOSSIBLE while seated inside any vehicle (even while strafing on foot with `mm=6..8`)!
  function detectOnFootNpcInteractionOcr(obs) {
    if (!obs || typeof obs !== "object") return false;
    if (obs.s1 === "menu" || obs.s1 === "map") return false;
    const txt = readOcrCombined(obs);
    if (!txt) return false;
    const compact = txt.replace(/\s+/g, "");
    if (/儲存遊戲|載入遊戲|移除目的地|設定目的地/.test(compact)) return false;
    return (/平息|警告|遊客|問候|挑釁|威脅|對峙|搶劫/).test(compact);
  }

  // FSM v230p (#2648): Detect standing foreground protagonist (`人 96`, `conf>=0.50, h>=0.35, |cx-0.5|<=0.25, y2>=0.72`
  // or Swift `protagonistStandingVisible` / `gpuFeatures.protagonistStanding`)!
  function detectStandingProtagonistDet(obs) {
    if (!obs || typeof obs !== "object") return false;
    if (obs.protagonistStandingVisible === true) return true;
    const gf = (obs.gpuFeatures && typeof obs.gpuFeatures === "object") ? obs.gpuFeatures : null;
    if (gf && (readFinite(gf.protagonistStanding, 0.0) >= 0.5 || readFinite(gf.centerPersonFrac, 0.0) >= 0.22)) {
      return true;
    }
    const detLists = [obs.detections, obs.yoloDetections, obs.objects, obs.personBoxes];
    for (let li = 0; li < detLists.length; li++) {
      const arr = detLists[li];
      if (!Array.isArray(arr) || arr.length === 0) continue;
      for (let i = 0; i < arr.length; i++) {
        const d = arr[i];
        if (!d || typeof d !== "object") continue;
        const labelStr = String(d.label !== undefined ? d.label : (d.className !== undefined ? d.className : (d.name !== undefined ? d.name : ""))).toLowerCase();
        const clsIdx = d.classIndex !== undefined ? Number(d.classIndex) : (typeof d.cls === "number" ? d.cls : NaN);
        const clsStr = typeof d.cls === "string" ? d.cls.toLowerCase() : labelStr;
        // PS5AIStudio CenterNet schema (`WorldModelV3Pipeline.swift:482,7166`): `classIndex === 0` is CAR, `classIndex === 1` is PERSON!
        const isPerson = Boolean(
          clsStr === "person" || clsStr === "人" || clsStr === "pedestrian" ||
          (clsStr === "" && clsIdx === 1) ||
          li === 3
        );
        if (!isPerson) continue;
        const confVal = d.conf !== undefined ? Number(d.conf) : (d.score !== undefined ? Number(d.score) : (d.confidence !== undefined ? Number(d.confidence) : 1.0));
        if (Number.isFinite(confVal) && confVal < 0.50) continue;
        let cx = NaN, h = NaN, y2 = NaN;
        if (Array.isArray(d.box) && d.box.length >= 4) {
          cx = Number(d.box[0]);
          const cy = Number(d.box[1]);
          h = Number(d.box[3]);
          y2 = cy + h * 0.5;
        } else if (d.x1 !== undefined && d.y1 !== undefined && d.x2 !== undefined && d.y2 !== undefined) {
          cx = 0.5 * (Number(d.x1) + Number(d.x2));
          h = Number(d.y2) - Number(d.y1);
          y2 = Number(d.y2);
        } else if (d.cx !== undefined && d.cy !== undefined && d.h !== undefined) {
          cx = Number(d.cx);
          h = Number(d.h);
          y2 = Number(d.cy) + h * 0.5;
        } else if (d.x !== undefined && d.y !== undefined && d.h !== undefined) {
          const w = Number(d.w || 0);
          cx = Number(d.x) + w * 0.5;
          h = Number(d.h);
          y2 = Number(d.y) + h;
        }
        if (Number.isFinite(cx) && Number.isFinite(h) && Number.isFinite(y2)) {
          if (h >= 0.35 && Math.abs(cx - 0.5) <= 0.25 && y2 >= 0.72) return true;
        }
      }
    }
    return false;
  }

  function isOnFootFalseInVehicleVeto(obs) {
    if (!obs || typeof obs !== "object") return false;
    if (obs.s1 === "menu" || obs.s1 === "map") return false;
    const gpsConfV = readFinite(obs.minimapGpsConf, 0.0);
    const hasRealGpsV = Boolean(gpsConfV >= 0.35 || (obs.minimapGpsConf === undefined && obs.gpsDetected === true));
    if (hasRealGpsV) return false;
    // Unconditional on-foot NPC interaction OCR veto (catches real E316 c08 `mm=5.96..7.80` while L2-strafing!)
    if (detectOnFootNpcInteractionOcr(obs)) return true;
    const hasFlowV = obs.flowMagMean !== undefined && obs.flowMagMean !== null && Number.isFinite(Number(obs.flowMagMean));
    const flowV = hasFlowV ? Number(obs.flowMagMean) : 0.0;
    const hasMmV = obs.minimapDiff !== undefined && obs.minimapDiff !== null && Number.isFinite(Number(obs.minimapDiff));
    const mmV = hasMmV ? Number(obs.minimapDiff) : 0.0;
    if (detectStandingProtagonistDet(obs)) {
      if ((!hasFlowV || flowV < 0.015) && (!hasMmV || mmV < 1.0)) return true;
    }
    return false;
  }

  // FSM v230q (#2673 P0 #3 — E317 EV1 `投降` police gunpoint escape):
  // Detect `投降` gunpoint prompt while strictly excluding Pause/Map/Save/Shop menus.
  function detectSurrenderGunpointOcrV230(obs) {
    if (!obs || typeof obs !== "object") return false;
    const s1 = String(obs.s1 || obs.s1State || "");
    if (s1 === "menu" || s1 === "map") return false;
    const txt = readOcrCombined(obs);
    if (!txt) return false;
    const compact = txt.replace(/\s+/g, "");
    if (/儲存遊戲|載入遊戲|移除目的地|設定目的地|繼續遊戲|攝影工坊|離開遊戲|重新噴漆|出售價值/.test(compact)) {
      return false;
    }
    if (compact.indexOf("投降") >= 0) return true;
    return /\bsurrender\b/i.test(txt);
  }

  function hasOnFootPromptOcr(obs) {
    if (detectOnFootNpcInteractionOcr(obs)) return true;
    const txt = readOcrCombined(obs);
    if (!txt) return false;
    return (/勾門鎖|勾車鎖|偷竊載具|偷車|打破車窗|破窗|按住.*進入|長按.*偷|複製鑰匙/).test(txt);
  }

  function isRealWaterForDriving(obs, bev) {
    const dtW = readDynamicTruth(obs);
    if (dtW !== null) {
      if (!obs || obs.s1 === "menu" || obs.s1 === "map") return false;
      const S_dryDrv = globalThis.__FSM_SURVIVAL_SF__;
      const dryConcreteDrv = Boolean(S_dryDrv && typeof S_dryDrv.isStrictDryConcreteWaterVeto === "function" && S_dryDrv.isStrictDryConcreteWaterVeto(obs));
      return Boolean(dtW.physInWater === true && !dryConcreteDrv);
    }
    if (!obs || obs.s1 !== "in_water") return false;
    const hasWf = obs.waterFrac !== undefined && obs.waterFrac !== null && Number.isFinite(Number(obs.waterFrac));
    const wf = hasWf ? clamp(Number(obs.waterFrac), 0.0, 1.0) : 0.0;
    const pitchDeg = bev ? readFinite(bev.pitchDeg, 0.0) : 0.0;
    const mg = obs.minimapGeo && typeof obs.minimapGeo === "object" ? obs.minimapGeo : null;
    const wA = mg ? clamp(readFinite(mg.waterAhead, 0.0), 0.0, 1.0) : 0.0;
    const wL = mg ? clamp(readFinite(mg.waterLeft, 0.0), 0.0, 1.0) : 0.0;
    const wR = mg ? clamp(readFinite(mg.waterRight, 0.0), 0.0, 1.0) : 0.0;
    const lConf = mg ? clamp(readFinite(mg.landConf, 0.0), 0.0, 1.0) : 0.0;
    // Dry-land / sky-stare false `in_water` veto (E290 c01 & E296 c05)
    if (hasWf && wf < 0.02 && lConf >= 0.35 && wA < 0.08 && wL < 0.08 && wR < 0.08) return false;
    if (wf < 0.12 && wA < 0.35 && pitchDeg > 5.0) return false;
    return Boolean(wf >= 0.12 || wA >= 0.35 || (!hasWf && pitchDeg <= 5.0));
  }

  function readStepClock(ctx, obs) {
    if (obs && obs.tSec !== undefined && obs.tSec !== null && Number.isFinite(Number(obs.tSec))) {
      return { kind: "tSec", val: Number(obs.tSec) };
    }
    if (ctx && ctx.stepCount !== undefined && ctx.stepCount !== null && Number.isFinite(Number(ctx.stepCount))) {
      return { kind: "step", val: Number(ctx.stepCount) };
    }
    return null;
  }

  function syncPoliceFlashLatches(ctx, obs, dt, wantedNow) {
    const mg = obs && obs.minimapGeo && typeof obs.minimapGeo === "object" ? obs.minimapGeo : null;
    const solidBlue = Boolean(
      mg &&
      readFinite(mg.waterAhead, 0) >= 0.90 &&
      readFinite(mg.waterLeft, 0) >= 0.90 &&
      readFinite(mg.waterRight, 0) >= 0.90 &&
      readFinite(obs.waterFrac, 0) < 0.08
    );
    const clk = readStepClock(ctx, obs);
    const prevClk = globalThis.__INVEH_POLICE_FLASH_LAST_CLK__;
    let decayDt = dt;
    if (clk && prevClk && clk.kind === prevClk.kind && clk.val > prevClk.val) {
      const gap = clk.kind === "tSec" ? (clk.val - prevClk.val) : ((clk.val - prevClk.val) * 0.04);
      if (gap > dt && gap < 60.0) decayDt = gap;
    }
    if (clk) globalThis.__INVEH_POLICE_FLASH_LAST_CLK__ = clk;
    if (solidBlue) {
      globalThis.__INVEH_POLICE_BLUE_FLASH_SEC__ = 4.0;
      globalThis.__INVEH_POLICE_FLASH_VETO_SEC__ = 4.0;
    } else {
      globalThis.__INVEH_POLICE_BLUE_FLASH_SEC__ = Math.max(0.0, (Number(globalThis.__INVEH_POLICE_BLUE_FLASH_SEC__) || 0) - decayDt);
      if (!wantedNow) {
        globalThis.__INVEH_POLICE_FLASH_VETO_SEC__ = Math.max(0.0, (Number(globalThis.__INVEH_POLICE_FLASH_VETO_SEC__) || 0) - decayDt);
      }
    }
  }

  const BLIND_MATCHER_PROBE_V230_SIG = {
    id: "__blind_matcher_probe_v230_v1",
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

  function detectInCabHotwireRingDuringDrive(ctx, obs) {
    if (!ctx || !obs || obs.s1 === "menu" || obs.s1 === "map") return false;
    if (obs.s1 === "in_vehicle" && Number(obs.qteCls) === 2) return true;
    if (!ctx.cv || typeof ctx.cv.match !== "function") return false;
    const checks = [
      { sig: globalThis.HOTWIRE_TOPDOWN_R_RING_SIG, thresh: 0.64 },
      { sig: globalThis.HOTWIRE_FRONTHOOD_R_RING_SIG, thresh: 0.64 },
      { sig: globalThis.HOTWIRE_HIGHROOF_R_RING_SIG, thresh: 0.72 },
    ];
    let best = 0.0;
    let passed = false;
    for (let i = 0; i < checks.length; i++) {
      const item = checks[i];
      if (!item.sig) continue;
      try {
        const sc = Number(ctx.cv.match(item.sig.roi || item.sig.defaultRoi, item.sig));
        if (Number.isFinite(sc)) {
          if (sc > best) best = sc;
          if (sc >= item.thresh) passed = true;
        }
      } catch (err) {
        if (typeof globalThis.__FSM_IS_FATAL_WATCHDOG_ERROR__ === "function" ? globalThis.__FSM_IS_FATAL_WATCHDOG_ERROR__(err) : (err && /K7_NATIVE_MATCH_BUDGET_EXCEEDED|FSM_ZERO_YIELD_WATCHDOG/.test(String(err.message || err)))) throw err;
      }
    }
    if (!passed) return false;
    let probeSc = 0.0;
    try {
      const ps = Number(ctx.cv.match(BLIND_MATCHER_PROBE_V230_SIG.roi, BLIND_MATCHER_PROBE_V230_SIG));
      if (Number.isFinite(ps)) probeSc = ps;
    } catch (err) {
      if (typeof globalThis.__FSM_IS_FATAL_WATCHDOG_ERROR__ === "function" ? globalThis.__FSM_IS_FATAL_WATCHDOG_ERROR__(err) : (err && /K7_NATIVE_MATCH_BUDGET_EXCEEDED|FSM_ZERO_YIELD_WATCHDOG/.test(String(err.message || err)))) throw err;
    }
    if (Math.abs(best - probeSc) <= 0.15) return false;
    return true;
  }

  function clearDeadEngineGlobals() {
    globalThis.__V230_DEAD_ENGINE_IGN_ATTEMPTS__ = 0;
    globalThis.__V230_DEAD_ENGINE_TOTAL_SEC__ = 0.0;
    globalThis.__V230_FAST_DEAD_ENGINE_ATTEMPTS__ = 0;
    globalThis.__V230_NEVER_MOVED_DEAD_SEC__ = 0.0;
    globalThis.__FSM_MAP_CHECKED_UNMOVED_CAR__ = false;
    globalThis.__V230_ALL_AROUND_BOXED_SEC__ = 0.0;
    globalThis.__V230_HOLD_FREEZE_SEC__ = 0.0;
    globalThis.__V230_HOLD_REV_ATTEMPTS__ = 0;
    globalThis.__DEAD_STOPPED_LOCKPICK_STREAK__ = 0;
  }

  function* runV230DrivingSupervisor(ctx, cfg) {
    if (cfg && cfg.__warmupOnly === true) return { ok: true, warmup: true };
    const c = cfg && typeof cfg === "object" ? cfg : {};
    const C = core();
    const CBF = cbfMod();
    const MPC = mpcMod();
    const S = survMod();

    const durationSec = readFinite(c.durationSec, 12.0);
    const exitOnStateChange = c.exitOnStateChange !== false;
    const exitOnK3 = c.exitOnK3 !== false;
    const exitOnFootFrames = Math.max(5, Math.floor(readFinite(c.exitOnFootFrames, 150)));
    const enableSurvivalInterrupts = c.enableSurvivalInterrupts !== false;
    const enableRetryGpsLock = c.enableRetryGpsLock !== false;
    const retryGpsThresholdSec = Math.max(4.0, readFinite(c.retryGpsThresholdSec, 22.0));

    let elapsed = 0.0;
    let interventions = 0;
    let survivalInterrupts = 0;
    let sawK3 = false;

    let causalVehicleLatched = Boolean(c.causalVehicleLatch);
    let vehicleConfirmedDriven = Boolean(c.vehicleConfirmedDriven);
    let everInVehicle = Boolean(causalVehicleLatched || vehicleConfirmedDriven);
    let everSawGps = Boolean(c.payNSprayMarked);
    let everSawEgoCarVisible = false;
    let liveS1InVehStreakSec = 0.0;
    let everSawLiveS1InVeh = Boolean(c.vehicleConfirmedDriven);
    let everPositiveEgoSpeed = false;

    let nonVehicleFrames = 0;
    let nonVehicleSec = readFinite(c.initialNonVehicleSec, 0.0);
    let sustainedOnFootSec = 0.0;
    let onFootOwnRedSuvSec = 0.0;
    let onFootStationaryNoCarSec = 0.0;
    let onFootAmbientRpmStallSec = 0.0;
    let staleGpsOnFootSec = 0.0;
    let yankedInCombatSec = 0.0;
    let npcDragoutSec = 0.0;
    let npcGrappleDragoutSec = 0.0;
    let preGpsDragoutSec = 0.0;
    let destCooldownBadgeSec = 0.0;
    let mapStateSec = 0.0;
    let menuStateSec = 0.0;
    let prevWasMapOrMenu = false;

    let boardedNonRedVehicleSec = Number(globalThis.__BOARDED_NON_RED_CAR_SEC__) || 0.0;
    let continuousSeatedDriveSec = Number(globalThis.__FSM_CONTINUOUS_SEATED_DRIVE_SEC__) || 0.0;
    let confirmedStolenSedanInSeat = Boolean(c.confirmedStolenSedan || globalThis.__CONFIRMED_STOLEN_SEDAN_IN_SEAT__);
    let ownRedBailStreakSec = 0.0;
    let commercialBailStreakSec = 0.0;
    let bicycleBailStreakSec = 0.0;

    let phonePostMapCooldownSec = 0.0;
    let phoneDismissCooldownSec = 0.0;
    let phoneOverlaySec = 0.0;

    let wreckedFrozenSec = 0.0;
    let wreckedTriTried = false;
    let policeBoxedInSec = 0.0;
    let blueFlashBoxedSec = 0.0;
    let destHomingEvadeSuppressSec = 0.0;
    let postStealGuardLeftSec = Math.max(
      readFinite(c.postStealWindowSec, 0.0),
      readFinite(c.postStealWindowLeftSec, 0.0)
    );
    const initUrgentCfg = Math.max(
      readFinite(c.postMapCloseDriveawaySec, 0.0),
      postStealGuardLeftSec > 0 ? Math.min(4.5, postStealGuardLeftSec) : 0.0
    );
    let postMapUrgentSec = initUrgentCfg > 0 ? Math.min(4.5, initUrgentCfg) : 0.0;
    let postMapMenuOwnRedSettleSec = readFinite(c.postMapCloseDriveawaySec, 0.0) > 0 ? 2.0 : 0.0;
    let postRearPeekSettleSec = 0.0;
    let gpsUturnStreakSec = 0.0;

    // Telemetry/return summary counters (100% schema-compatible with steal_and_sell_car.js)
    let cleanDriveNoGpsSec = readFinite(c.initialCleanDriveNoGpsSec, 0.0);
    let sinceDestInMinimapSec = readFinite(c.initialSinceDestInMinimapSec, 999.0);
    let lastDestDistNorm = c.initialLastDestDistNorm !== undefined && c.initialLastDestDistNorm !== null ? Number(c.initialLastDestDistNorm) : 1.0;
    let sinceCloseBaySec = readFinite(c.initialSinceCloseBaySec, 999.0);
    let closeBayOffsetAttempts = Math.floor(readFinite(c.initialCloseBayOffsetAttempts, 0));
    let sliceMovedPhysically = false;
    let sliceMaxHoodDrift = 0.0;
    let sliceLowMotionSec = 0.0;
    let sliceSustainedDriveSec = 0.0;
    let stuckReversesInSlice = 0;
    let prevWasRevTick = false;
    let sliceGpsSec = 0.0;
    let prevHoodCenter = null;

    // FSM v230b + v230q: In-cab (R) hotwire visual probe + dead-engine stall detectors + final 2m garage roll-in commit!
    let hasMovedSinceEntry = Boolean(c.vehicleConfirmedDriven || globalThis.__FSM_VEHICLE_EVER_MOVED__ === true);
    let movedSinceEntrySec = 0.0;
    let qte2HoldSec = 0.0;
    let hotwireRingConfirmStreak = 0;
    let hotwireRingProbeCooldownSec = 0.0;
    let deadEngineStallSec = 0.0;
    let fastDeadEngineZeroFlowSec = 0.0;
    let bayHomingLockedSec = 0.0;
    let lastBayDestAgeSec = 999.0;
    let lastBayDestBearing = 0.0;
    let lastBayDestDistNorm = 99.0;
    let garageRollInCommitUsedSec = 0.0;

    // Single-core MPC + CBF state (ZERO competing legacy states!)
    const mpcState = MPC && typeof MPC.createMpcState === "function" ? MPC.createMpcState() : {};
    const cbfState = { parallaxDwellSec: 0.0, emaParFrontMinM: 32.0, stallRevSec: 0.0 };
    let fwdBrakePulseSec = 0.0;
    let fwdBrakeCooldownSec = 0.0;
    let prevOutLx = 0.0;
    let prevRevActive = false;
    let audioBurnoutSec = 0.0;
    let audioBurnoutRevLeftSec = 0.0;
    let wheelStopSnagSec = 0.0;
    let wheelStopRevLeftSec = 0.0;
    let wheelStopRevCooldownSec = 0.0;
    let wheelStopRevAttempts = 0;
    let fastWallPinSec = 0.0;
    let fastWallPinRevLeftSec = 0.0;
    let fastWallPinRevSteer = 0.0;
    let fastWallPinCooldownSec = 0.0;
    let gpsUturnPinSec = 0.0;

    // FSM v230i (#2531 E311 P0 + #2524 Flipped Car Exit + In-Vehicle Turn-Peek Camera Sweeps)
    let onFootSettleWaitSec = 0.0;
    let onFootSettleRelevelTried = false;
    let flippedOrStrandedCarSec = 0.0;
    let sawFwdCmdWhileZeroMotion = false;
    let sawRevCmdWhileZeroMotion = false;
    let revCmdWhileZeroMotionSec = 0.0;
    let turnPeekCooldownSec = 2.0;
    let turnPeekLeftSec = 0.0;
    let turnPeekRx = 0.0;
    let turnPeekAltSign = 1.0;
    let branchHoldPeekSec = 0.0;
    let holdFreezeRevLeftSec = 0.0;
    let holdFreezeRevSteer = 0.0;
    let holdFreezeRevRanSec = 0.0;
    let holdFreezeRevCounted = false;
    let holdFreezeFwdLeftSec = 0.0;
    let holdFreezeFwdSteer = 0.0;
    let closeRoofCreepLeftSec = 0.0;
    let closeRoofCreepCooldownSec = 0.0;
    let closeRoofCreepSteer = 0.0;
    let closeRoofCreepAttempts = 0;
    let onFootNpcVetoTicks = 0;
    let onFootNpcVetoSec = 0.0;
    let sunnyOnFootFalseSeatedSec = 0.0;
    let everSawGpuSeatedInSlice = Boolean(vehicleConfirmedDriven);
    let prevFwdR2 = 0.0;
    let prevRevL2 = 0.0;
    let boldOpenSteerEma = 0.0;
    let boldNavSteerEma = null;
    // FSM v231 (#2771) + v231b (#2794/#2796 E328 c03) + v231c (#2803/#2805 Vic "先去馬路上"):
    // GPU-authoritative Bold-Drive unstuck + `pos:bold_exit_to_road` ("先上馬路") state, persisted across
    // `steal_and_sell_car.js` `12s`/`20s` slices (`preserveHighCenteredState === true`) via `__V231_BOLD_EXIT_STATE__`!
    //   1) Escalates consecutive stuck reverses within 10s (`1.35s/0.65 -> 2.10s/0.85 -> 2.60s/0.85`) while
    //      LOCKING to ONE committed turn direction so fences never ping-pong `+0.65 <-> -0.65`!
    //   2) On `>= 2` consecutive fence/railing hits (outside `< 25m` Pay 'n' Spray bay homing), arms
    //      `boldExitToRoadSec = 6.5` (extensible up to 10s cap if still inside lot) to ZERO out through-fence
    //      `navSteer` pull and steer 100% toward the widest paved road/driveway exit until cleanly on the street!
    const savedBoldEx = (
      c &&
      c.preserveHighCenteredState === true &&
      globalThis.__V231_BOLD_EXIT_STATE__ &&
      typeof globalThis.__V231_BOLD_EXIT_STATE__ === "object"
    ) ? globalThis.__V231_BOLD_EXIT_STATE__ : null;
    if (!c || c.preserveHighCenteredState !== true) {
      globalThis.__V231_BOLD_EXIT_STATE__ = null;
    }
    let boldRevLeftSec = savedBoldEx ? Math.max(0.0, readFinite(savedBoldEx.boldRevLeftSec, 0.0)) : 0.0;
    let boldRevDir = (savedBoldEx && Number(savedBoldEx.boldRevDir) === -1) ? -1 : 1;
    let boldTurnoutLeftSec = savedBoldEx ? Math.max(0.0, readFinite(savedBoldEx.boldTurnoutLeftSec, 0.0)) : 0.0;
    let boldRevCooldownSec = savedBoldEx ? Math.max(0.0, readFinite(savedBoldEx.boldRevCooldownSec, 0.0)) : 0.0;
    let boldRevAltSign = (savedBoldEx && Number(savedBoldEx.boldRevAltSign) === -1) ? -1 : 1;
    let boldConsecStuckCount = savedBoldEx ? Math.max(0, Math.floor(readFinite(savedBoldEx.boldConsecStuckCount, 0))) : 0;
    let boldCommittedRevDir = savedBoldEx
      ? (Number(savedBoldEx.boldCommittedRevDir) === -1 ? -1 : (Number(savedBoldEx.boldCommittedRevDir) === 1 ? 1 : 0))
      : 0;
    let boldRevSteerMag = savedBoldEx ? clamp(readFinite(savedBoldEx.boldRevSteerMag, 0.65), 0.10, 1.0) : 0.65;
    let boldSinceLastUnstuckSec = savedBoldEx ? Math.max(0.0, readFinite(savedBoldEx.boldSinceLastUnstuckSec, 0.0)) : 0.0;
    let boldCleanMovingSec = savedBoldEx ? Math.max(0.0, readFinite(savedBoldEx.boldCleanMovingSec, 0.0)) : 0.0;
    let boldExitToRoadSec = savedBoldEx ? Math.max(0.0, readFinite(savedBoldEx.boldExitToRoadSec, 0.0)) : 0.0;
    let boldExitToRoadTotalSec = savedBoldEx ? Math.max(0.0, readFinite(savedBoldEx.boldExitToRoadTotalSec, 0.0)) : 0.0;
    let boldExitRoadCleanSec = savedBoldEx ? Math.max(0.0, readFinite(savedBoldEx.boldExitRoadCleanSec, 0.0)) : 0.0;
    let boldExitToRoadDir = (savedBoldEx && Number(savedBoldEx.boldExitToRoadDir) === -1) ? -1 : 1;
    let bayHomingBridgeSec = savedBoldEx ? Math.max(0.0, readFinite(savedBoldEx.bayHomingBridgeSec, 0.0)) : 0.0;
    let bayHomingLastNavSteer = savedBoldEx ? clamp(readFinite(savedBoldEx.bayHomingLastNavSteer, 0.0), -1.0, 1.0) : 0.0;

    // FSM v232b (#2846 — `5c-0` Diagnostic Router + `5c-1..5c-6` Escalating Playbooks, persisted cross-slice!):
    // Rolling 1.5s pre-stuck context + untried playbook escalation + displacement acceptance (`>= 1.5m & >= 3 m/s`)
    // + 3-round `5d` bailout! Reset cleanly on fresh car (`!preserveHighCenteredState`) or `resetMotionStates`.
    const savedStuckRouter = (
      c &&
      c.preserveHighCenteredState === true &&
      globalThis.__V232_STUCK_ROUTER__ &&
      typeof globalThis.__V232_STUCK_ROUTER__ === "object"
    ) ? globalThis.__V232_STUCK_ROUTER__ : null;
    if (!c || c.preserveHighCenteredState !== true) {
      globalThis.__V232_STUCK_ROUTER__ = null;
    }
    const stuckRouter = savedStuckRouter ? {
      activePlaybook: savedStuckRouter.activePlaybook || null,
      callerCode: savedStuckRouter.callerCode || "5a",
      playbookElapsedSec: Math.max(0.0, readFinite(savedStuckRouter.playbookElapsedSec, 0.0)),
      playbookDurSec: Math.max(0.0, readFinite(savedStuckRouter.playbookDurSec, 0.0)),
      playbookDir: Number(savedStuckRouter.playbookDir) < 0 ? -1 : 1,
      playbookDispM: Math.max(0.0, readFinite(savedStuckRouter.playbookDispM, 0.0)),
      triedPlaybooks: Array.isArray(savedStuckRouter.triedPlaybooks) ? savedStuckRouter.triedPlaybooks.slice() : [],
      failedRounds: Math.max(0, Math.floor(readFinite(savedStuckRouter.failedRounds, 0))),
      rollingSteerEma: clamp(readFinite(savedStuckRouter.rollingSteerEma, 0.0), -1.0, 1.0),
      rollingSpeedMps: Math.max(0.0, readFinite(savedStuckRouter.rollingSpeedMps, 0.0)),
      rollingLeftM: readFinite(savedStuckRouter.rollingLeftM, 6.0),
      rollingRightM: readFinite(savedStuckRouter.rollingRightM, 6.0),
      cleanCruiseSec: Math.max(0.0, readFinite(savedStuckRouter.cleanCruiseSec, 0.0)),
      cleanCruiseDispM: Math.max(0.0, readFinite(savedStuckRouter.cleanCruiseDispM, 0.0)),
      clockSec: Math.max(0.0, readFinite(savedStuckRouter.clockSec, 0.0)),
      recent5cTimes: Array.isArray(savedStuckRouter.recent5cTimes) ? savedStuckRouter.recent5cTimes.slice() : [],
      tiltedBeachedSec: Math.max(0.0, readFinite(savedStuckRouter.tiltedBeachedSec, 0.0)),
      barrier5bHandoffActive: Boolean(savedStuckRouter.barrier5bHandoffActive),
      since5c4EndSec: Math.max(0.0, readFinite(savedStuckRouter.since5c4EndSec, 99.0)),
      courtyard5c4Events: Array.isArray(savedStuckRouter.courtyard5c4Events) ? savedStuckRouter.courtyard5c4Events.slice() : [],
      courtyardSweepSign: Number(savedStuckRouter.courtyardSweepSign) < 0 ? -1 : 1,
      bayShutterHitCount: Math.max(0, Math.floor(readFinite(savedStuckRouter.bayShutterHitCount, 0))),
      bayShutterBlockSec: Math.max(0.0, readFinite(savedStuckRouter.bayShutterBlockSec, 0.0)),
      bayShutterBypassLeftSec: Math.max(0.0, readFinite(savedStuckRouter.bayShutterBypassLeftSec, 0.0)),
      bayShutterBypassDir: Number(savedStuckRouter.bayShutterBypassDir) < 0 ? -1 : (Number(savedStuckRouter.bayShutterBypassDir) > 0 ? 1 : 0),
      bayShutterLastHitClockSec: readFinite(savedStuckRouter.bayShutterLastHitClockSec, -99.0),
      bayOpenCavitySec: Math.max(0.0, readFinite(savedStuckRouter.bayOpenCavitySec, 0.0)),
      bayOpenCavitySteer: clamp(readFinite(savedStuckRouter.bayOpenCavitySteer, 0.0), -0.45, 0.45),
      bayJambCreepLeftSec: Math.max(0.0, readFinite(savedStuckRouter.bayJambCreepLeftSec, 0.0)),
      bayJambCreepSteer: clamp(readFinite(savedStuckRouter.bayJambCreepSteer, 0.0), -0.45, 0.45),
      bayJambZeroFwdSec: Math.max(0.0, readFinite(savedStuckRouter.bayJambZeroFwdSec, 0.0)),
      bayJambStraightRevActive: Boolean(savedStuckRouter.bayJambStraightRevActive === true),
      zeroFwdPin5abSec: Math.max(0.0, readFinite(savedStuckRouter.zeroFwdPin5abSec, 0.0)),
      polePinLowFlowSec: Math.max(0.0, readFinite(savedStuckRouter.polePinLowFlowSec, 0.0)),
      lowBarrierPinSec: Math.max(0.0, readFinite(savedStuckRouter.lowBarrierPinSec, 0.0)),
      lowBarrierRpmSec: Math.max(0.0, readFinite(savedStuckRouter.lowBarrierRpmSec, 0.0)),
      lowBarrierDeadVetoSec: Math.max(0.0, readFinite(savedStuckRouter.lowBarrierDeadVetoSec, 0.0)),
      lowBarrierConfirmedRunning: Boolean(savedStuckRouter.lowBarrierConfirmedRunning),
      lowBarrierUnconfirmedProbeActive: Boolean(savedStuckRouter.lowBarrierUnconfirmedProbeActive),
      lowBarrierProbeSawMotion: Boolean(savedStuckRouter.lowBarrierProbeSawMotion),
      lowBarrierProbeFlowSec: Math.max(0.0, readFinite(savedStuckRouter.lowBarrierProbeFlowSec, 0.0)),
      lowBarrierRevConfirmedDead: Boolean(savedStuckRouter.lowBarrierRevConfirmedDead),
      trafficTailgatePinSec: Math.max(0.0, readFinite(savedStuckRouter.trafficTailgatePinSec, 0.0)),
      pocketStraightRevActive: Boolean(savedStuckRouter.pocketStraightRevActive),
      pocketRevSawMotion: Boolean(savedStuckRouter.pocketRevSawMotion),
      pocketRevTotalSec: Math.max(0.0, readFinite(savedStuckRouter.pocketRevTotalSec, 0.0)),
      pocketTurnoutStallSec: 0.0,
      pocket5c3PushStallSec: 0.0,
      seeThroughFenceRevUsed: Boolean(savedStuckRouter.seeThroughFenceRevUsed),
      neverMovedZeroRevSec: Math.max(0.0, readFinite(savedStuckRouter.neverMovedZeroRevSec, 0.0)),
      lastHealthyMovingClockSec: readFinite(savedStuckRouter.lastHealthyMovingClockSec, -999.0),
      openIntersectionVetoCount: Math.max(0, Math.floor(readFinite(savedStuckRouter.openIntersectionVetoCount, 0))),
      realEscapeMoveSec: Math.max(0.0, readFinite(savedStuckRouter.realEscapeMoveSec, 0.0)),
      compoundRevEvents: Array.isArray(savedStuckRouter.compoundRevEvents) ? savedStuckRouter.compoundRevEvents.slice() : [],
      compoundCruiseCleanSec: Math.max(0.0, readFinite(savedStuckRouter.compoundCruiseCleanSec, 0.0)),
      compoundStoppedSec: Math.max(0.0, readFinite(savedStuckRouter.compoundStoppedSec, 0.0)),
      compoundFastAsphaltSec: Math.max(0.0, readFinite(savedStuckRouter.compoundFastAsphaltSec, 0.0)),
      lastKnownHudDistM: (savedStuckRouter.lastKnownHudDistM !== undefined && savedStuckRouter.lastKnownHudDistM !== null && Number.isFinite(Number(savedStuckRouter.lastKnownHudDistM)) && Number(savedStuckRouter.lastKnownHudDistM) > 0) ? Number(savedStuckRouter.lastKnownHudDistM) : null,
      lastMm4MoveClockSec: readFinite(savedStuckRouter.lastMm4MoveClockSec, -999.0),
      trafficSandwichVetoCount: Math.max(0, Math.floor(readFinite(savedStuckRouter.trafficSandwichVetoCount, 0))),
      trafficSandwichFirstVetoClockSec: readFinite(savedStuckRouter.trafficSandwichFirstVetoClockSec, -999.0),
      trafficSandwichSteerSign: readFinite(savedStuckRouter.trafficSandwichSteerSign, 1) >= 0 ? 1 : -1,
      trafficSandwichFullLockActive: Boolean(savedStuckRouter.trafficSandwichFullLockActive),
      guardrailDeepUturnSign: Number(savedStuckRouter.guardrailDeepUturnSign) < 0 ? -1 : (Number(savedStuckRouter.guardrailDeepUturnSign) > 0 ? 1 : 0),
      quietNosePinRevProbed: Boolean(savedStuckRouter.quietNosePinRevProbed),
      slice5aQuietDeadSec: Math.max(0.0, readFinite(savedStuckRouter.slice5aQuietDeadSec, 0.0)),
      recentTrafficBumpSec: Math.max(0.0, readFinite(savedStuckRouter.recentTrafficBumpSec, 0.0)),
      antiDragOutLowSpeedSec: Math.max(0.0, readFinite(savedStuckRouter.antiDragOutLowSpeedSec, 0.0)),
      antiDragOutRevLeftSec: Math.max(0.0, readFinite(savedStuckRouter.antiDragOutRevLeftSec, 0.0)),
      antiDragOutFwdLeftSec: Math.max(0.0, readFinite(savedStuckRouter.antiDragOutFwdLeftSec, 0.0)),
      antiDragOutDir: Number(savedStuckRouter.antiDragOutDir) < 0 ? -1 : 1,
      antiDragOutCooldownSec: Math.max(0.0, readFinite(savedStuckRouter.antiDragOutCooldownSec, 0.0)),
    } : {
      activePlaybook: null,
      callerCode: "5a",
      playbookElapsedSec: 0.0,
      playbookDurSec: 0.0,
      playbookDir: 1,
      playbookDispM: 0.0,
      triedPlaybooks: [],
      failedRounds: 0,
      rollingSteerEma: 0.0,
      rollingSpeedMps: 0.0,
      rollingLeftM: 6.0,
      rollingRightM: 6.0,
      cleanCruiseSec: 0.0,
      cleanCruiseDispM: 0.0,
      clockSec: 0.0,
      recent5cTimes: [],
      tiltedBeachedSec: 0.0,
      barrier5bHandoffActive: false,
      since5c4EndSec: 99.0,
      courtyard5c4Events: [],
      courtyardSweepSign: 1,
      bayShutterHitCount: 0,
      bayShutterBlockSec: 0.0,
      bayShutterBypassLeftSec: 0.0,
      bayShutterBypassDir: 0,
      bayShutterLastHitClockSec: -99.0,
      bayOpenCavitySec: 0.0,
      bayOpenCavitySteer: 0.0,
      bayJambCreepLeftSec: 0.0,
      bayJambCreepSteer: 0.0,
      bayJambZeroFwdSec: 0.0,
      bayJambStraightRevActive: false,
      zeroFwdPin5abSec: 0.0,
      polePinLowFlowSec: 0.0,
      lowBarrierPinSec: 0.0,
      lowBarrierRpmSec: 0.0,
      lowBarrierDeadVetoSec: 0.0,
      lowBarrierConfirmedRunning: false,
      lowBarrierUnconfirmedProbeActive: false,
      lowBarrierProbeSawMotion: false,
      lowBarrierProbeFlowSec: 0.0,
      lowBarrierRevConfirmedDead: false,
      trafficTailgatePinSec: 0.0,
      pocketStraightRevActive: false,
      pocketRevSawMotion: false,
      pocketRevTotalSec: 0.0,
      pocketTurnoutStallSec: 0.0,
      pocket5c3PushStallSec: 0.0,
      seeThroughFenceRevUsed: false,
      neverMovedZeroRevSec: 0.0,
      lastHealthyMovingClockSec: -999.0,
      openIntersectionVetoCount: 0,
      realEscapeMoveSec: 0.0,
      compoundRevEvents: [],
      compoundCruiseCleanSec: 0.0,
      compoundStoppedSec: 0.0,
      compoundFastAsphaltSec: 0.0,
      lastKnownHudDistM: null,
      lastMm4MoveClockSec: -999.0,
      trafficSandwichVetoCount: 0,
      trafficSandwichFirstVetoClockSec: -999.0,
      trafficSandwichSteerSign: 1,
      trafficSandwichFullLockActive: false,
      guardrailDeepUturnSign: 0,
      quietNosePinRevProbed: false,
      slice5aQuietDeadSec: 0.0,
      recentTrafficBumpSec: 0.0,
      antiDragOutLowSpeedSec: 0.0,
      antiDragOutRevLeftSec: 0.0,
      antiDragOutFwdLeftSec: 0.0,
      antiDragOutDir: 1,
      antiDragOutCooldownSec: 0.0,
    };
    if (globalThis.__FSM_HFSM__ && typeof globalThis.__FSM_HFSM__.setTriedPlaybooks === "function") {
      globalThis.__FSM_HFSM__.setTriedPlaybooks(stuckRouter.triedPlaybooks);
    }

    let sliceGpuDeadPushSec = 0.0;
    // FSM v230p (#2648 #2 + #2658 Red-Team P1 #2): Immediately clear any stale on-foot `"car"` beacon upon entering
    // driving AND remember `needEmitClearCarTarget` so tick 0 emits explicit `bevTarget: null` if `drvBeacon === null`!
    let needEmitClearCarTarget = Boolean(globalThis.__FSM_CLEAR_CAR_TARGET_PENDING__ === true);
    globalThis.__FSM_CLEAR_CAR_TARGET_PENDING__ = false;
    if (globalThis.__FSM_BEV_TARGET__ && globalThis.__FSM_BEV_TARGET__.kind === "car") {
      globalThis.__FSM_BEV_TARGET__ = null;
      needEmitClearCarTarget = true;
    }

    function getSummaryFenceDetourState() {
      let fd = globalThis.__FSM_FENCE_DETOUR_STATE__;
      if (!fd || typeof fd !== "object") {
        fd = {
          clockSec: 0.0, revBursts: [], detourLeftSec: 0.0, detourArmedClockSec: -99.0,
          detourSign: 1, lastDetourEndClockSec: -99.0, cleanStreetSec: 0.0, activeRevDurSec: 0.0, lastBurstClockSec: -99.0,
        };
        globalThis.__FSM_FENCE_DETOUR_STATE__ = fd;
      }
      if (!Array.isArray(fd.revBursts)) fd.revBursts = [];
      return fd;
    }

    function buildReturn(reason, extra) {
      if (reason === "slice_complete" || reason === "retry_gps_lock") {
        globalThis.__V231_BOLD_EXIT_STATE__ = {
          boldRevLeftSec: boldRevLeftSec,
          boldRevDir: boldRevDir,
          boldTurnoutLeftSec: boldTurnoutLeftSec,
          boldRevCooldownSec: boldRevCooldownSec,
          boldRevAltSign: boldRevAltSign,
          boldConsecStuckCount: boldConsecStuckCount,
          boldCommittedRevDir: boldCommittedRevDir,
          boldRevSteerMag: boldRevSteerMag,
          boldSinceLastUnstuckSec: boldSinceLastUnstuckSec,
          boldCleanMovingSec: boldCleanMovingSec,
          boldExitToRoadSec: boldExitToRoadSec,
          boldExitToRoadTotalSec: boldExitToRoadTotalSec,
          boldExitRoadCleanSec: boldExitRoadCleanSec,
          boldExitToRoadDir: boldExitToRoadDir,
          bayHomingBridgeSec: bayHomingBridgeSec,
          bayHomingLastNavSteer: bayHomingLastNavSteer,
        };
        globalThis.__V232_STUCK_ROUTER__ = Object.assign({}, stuckRouter, {
          triedPlaybooks: stuckRouter.triedPlaybooks.slice(),
          recent5cTimes: Array.isArray(stuckRouter.recent5cTimes) ? stuckRouter.recent5cTimes.slice() : [],
          courtyard5c4Events: Array.isArray(stuckRouter.courtyard5c4Events) ? stuckRouter.courtyard5c4Events.slice() : [],
          compoundRevEvents: Array.isArray(stuckRouter.compoundRevEvents) ? stuckRouter.compoundRevEvents.slice() : [],
        });
      } else {
        globalThis.__V231_BOLD_EXIT_STATE__ = null;
        globalThis.__V232_STUCK_ROUTER__ = null;
      }
      return Object.assign({
        ok: true,
        reason: reason,
        needsHotwire: sawK3 || Boolean(ctx.flags && ctx.flags.k3NeedsHotwire),
        causalVehicleLatched: causalVehicleLatched,
        vehicleConfirmedDriven: vehicleConfirmedDriven,
        nonVehicleSec: nonVehicleSec,
        cleanDriveNoGpsSec: cleanDriveNoGpsSec,
        sinceDestInMinimapSec: sinceDestInMinimapSec,
        lastDestDistNorm: lastDestDistNorm,
        sinceCloseBaySec: sinceCloseBaySec,
        closeBayOffsetAttempts: closeBayOffsetAttempts,
        sliceMovedPhysically: sliceMovedPhysically,
        sliceMaxHoodDrift: sliceMaxHoodDrift,
        sliceLowMotionSec: sliceLowMotionSec,
        sliceSustainedDriveSec: sliceSustainedDriveSec,
        stuckReversesInSlice: stuckReversesInSlice,
        sliceGpsSec: sliceGpsSec,
        sliceGpsRatio: elapsed > 0 ? (sliceGpsSec / elapsed) : 0,
        survivalInterrupts: survivalInterrupts,
        interventions: interventions,
        elapsed: elapsed,
        supervisor: "v230",
      }, extra || {});
    }

    function resetMotionStates() {
      if (MPC && typeof MPC.resetMpcState === "function") MPC.resetMpcState(mpcState);
      cbfState.parallaxDwellSec = 0.0;
      cbfState.emaParFrontMinM = 32.0;
      cbfState.stallRevSec = 0.0;
      fwdBrakePulseSec = 0.0;
      fwdBrakeCooldownSec = 0.0;
      audioBurnoutSec = 0.0;
      audioBurnoutRevLeftSec = 0.0;
      wheelStopSnagSec = 0.0;
      wheelStopRevLeftSec = 0.0;
      wheelStopRevCooldownSec = 0.0;
      fastWallPinSec = 0.0;
      fastWallPinRevLeftSec = 0.0;
      fastWallPinRevSteer = 0.0;
      fastWallPinCooldownSec = 0.0;
      holdFreezeRevLeftSec = 0.0;
      holdFreezeRevSteer = 0.0;
      holdFreezeFwdLeftSec = 0.0;
      holdFreezeFwdSteer = 0.0;
      closeRoofCreepLeftSec = 0.0;
      closeRoofCreepCooldownSec = 0.0;
      closeRoofCreepSteer = 0.0;
      closeRoofCreepAttempts = 0;
      fastDeadEngineZeroFlowSec = 0.0;
      bayHomingLockedSec = 0.0;
      lastBayDestAgeSec = 999.0;
      garageRollInCommitUsedSec = 0.0;
      gpsUturnPinSec = 0.0;
      postRearPeekSettleSec = 0.0;
      boldRevLeftSec = 0.0;
      boldTurnoutLeftSec = 0.0;
      boldRevCooldownSec = 0.0;
      boldConsecStuckCount = 0;
      boldCommittedRevDir = 0;
      boldRevSteerMag = 0.65;
      boldSinceLastUnstuckSec = 0.0;
      boldCleanMovingSec = 0.0;
      boldExitToRoadSec = 0.0;
      boldExitToRoadTotalSec = 0.0;
      boldExitRoadCleanSec = 0.0;
      boldExitToRoadDir = 1;
      bayHomingBridgeSec = 0.0;
      bayHomingLastNavSteer = 0.0;
      globalThis.__V231_BOLD_EXIT_STATE__ = null;
      stuckRouter.activePlaybook = null;
      stuckRouter.playbookElapsedSec = 0.0;
      stuckRouter.playbookDurSec = 0.0;
      stuckRouter.playbookDispM = 0.0;
      stuckRouter.triedPlaybooks = [];
      stuckRouter.failedRounds = 0;
      stuckRouter.cleanCruiseSec = 0.0;
      stuckRouter.cleanCruiseDispM = 0.0;
      stuckRouter.recent5cTimes = [];
      stuckRouter.tiltedBeachedSec = 0.0;
      stuckRouter.lowBarrierPinSec = 0.0;
      stuckRouter.lowBarrierRpmSec = 0.0;
      stuckRouter.lowBarrierDeadVetoSec = 0.0;
      stuckRouter.lowBarrierUnconfirmedProbeActive = false;
      stuckRouter.lowBarrierProbeSawMotion = false;
      stuckRouter.lowBarrierProbeFlowSec = 0.0;
      stuckRouter.lowBarrierRevConfirmedDead = false;
      stuckRouter.trafficTailgatePinSec = 0.0;
      stuckRouter.pocketStraightRevActive = false;
      stuckRouter.pocketRevSawMotion = false;
      stuckRouter.pocketRevTotalSec = 0.0;
      stuckRouter.pocketTurnoutStallSec = 0.0;
      stuckRouter.pocket5c3PushStallSec = 0.0;
      stuckRouter.seeThroughFenceRevUsed = false;
      stuckRouter.neverMovedZeroRevSec = 0.0;
      stuckRouter.bayJambZeroFwdSec = 0.0;
      stuckRouter.bayJambStraightRevActive = false;
      stuckRouter.zeroFwdPin5abSec = 0.0;
      stuckRouter.polePinLowFlowSec = 0.0;
      stuckRouter.openIntersectionVetoCount = 0;
      stuckRouter.realEscapeMoveSec = 0.0;
      stuckRouter.compoundRevEvents = [];
      stuckRouter.compoundCruiseCleanSec = 0.0;
      stuckRouter.compoundStoppedSec = 0.0;
      stuckRouter.compoundFastAsphaltSec = 0.0;
      stuckRouter.lastKnownHudDistM = null;
      stuckRouter.lastMm4MoveClockSec = -999.0;
      stuckRouter.trafficSandwichVetoCount = 0;
      stuckRouter.trafficSandwichFirstVetoClockSec = -999.0;
      stuckRouter.trafficSandwichSteerSign = 1;
      stuckRouter.trafficSandwichFullLockActive = false;
      stuckRouter.quietNosePinRevProbed = false;
      stuckRouter.slice5aQuietDeadSec = 0.0;
      stuckRouter.recentTrafficBumpSec = 0.0;
      stuckRouter.antiDragOutLowSpeedSec = 0.0;
      stuckRouter.antiDragOutRevLeftSec = 0.0;
      stuckRouter.antiDragOutFwdLeftSec = 0.0;
      stuckRouter.antiDragOutDir = 1;
      stuckRouter.antiDragOutCooldownSec = 0.0;
      globalThis.__V232_STUCK_ROUTER__ = null;
      if (globalThis.__FSM_HFSM__ && typeof globalThis.__FSM_HFSM__.setTriedPlaybooks === "function") {
        globalThis.__FSM_HFSM__.setTriedPlaybooks([]);
      }
      sliceGpuDeadPushSec = 0.0;
    }

    function blacklistBailedOutCarSpatial(ttlSec, radiusM) {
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

    function clearAllVehicleAndDeadEngineLatches(preserveDeadEngineCounters, preserveRecentRunningCarNoTri) {
      if (preserveRecentRunningCarNoTri !== true) {
        globalThis.__FSM_RECENT_RUNNING_CAR_NO_TRI_SEC__ = 0.0;
      }
      globalThis.__V231_BOLD_EXIT_STATE__ = null;
      globalThis.__V232_STUCK_ROUTER__ = null;
      stuckRouter.activePlaybook = null;
      stuckRouter.triedPlaybooks = [];
      stuckRouter.failedRounds = 0;
      stuckRouter.bayShutterHitCount = 0;
      stuckRouter.bayShutterBlockSec = 0.0;
      stuckRouter.bayShutterBypassLeftSec = 0.0;
      stuckRouter.bayShutterBypassDir = 0;
      stuckRouter.bayShutterLastHitClockSec = -99.0;
      stuckRouter.bayOpenCavitySec = 0.0;
      stuckRouter.bayOpenCavitySteer = 0.0;
      stuckRouter.bayJambCreepLeftSec = 0.0;
      stuckRouter.bayJambCreepSteer = 0.0;
      stuckRouter.bayJambZeroFwdSec = 0.0;
      stuckRouter.bayJambStraightRevActive = false;
      stuckRouter.zeroFwdPin5abSec = 0.0;
      stuckRouter.polePinLowFlowSec = 0.0;
      stuckRouter.lastHealthyMovingClockSec = -999.0;
      stuckRouter.openIntersectionVetoCount = 0;
      stuckRouter.realEscapeMoveSec = 0.0;
      stuckRouter.compoundRevEvents = [];
      stuckRouter.compoundCruiseCleanSec = 0.0;
      stuckRouter.compoundStoppedSec = 0.0;
      stuckRouter.compoundFastAsphaltSec = 0.0;
      stuckRouter.lastKnownHudDistM = null;
      stuckRouter.lastMm4MoveClockSec = -999.0;
      stuckRouter.trafficSandwichVetoCount = 0;
      stuckRouter.trafficSandwichFirstVetoClockSec = -999.0;
      stuckRouter.trafficSandwichSteerSign = 1;
      stuckRouter.trafficSandwichFullLockActive = false;
      stuckRouter.quietNosePinRevProbed = false;
      stuckRouter.slice5aQuietDeadSec = 0.0;
      stuckRouter.recentTrafficBumpSec = 0.0;
      stuckRouter.antiDragOutLowSpeedSec = 0.0;
      stuckRouter.antiDragOutRevLeftSec = 0.0;
      stuckRouter.antiDragOutFwdLeftSec = 0.0;
      stuckRouter.antiDragOutDir = 1;
      stuckRouter.antiDragOutCooldownSec = 0.0;
      globalThis.__FSM_POST_STEAL_HOSTILE_GUARD_SEC__ = 0.0;
      globalThis.__V233F_CAM_SPUN_REVERSE_PROBE__ = false;
      stuckRouter.lowBarrierPinSec = 0.0;
      stuckRouter.lowBarrierRpmSec = 0.0;
      stuckRouter.lowBarrierDeadVetoSec = 0.0;
      stuckRouter.lowBarrierConfirmedRunning = false;
      stuckRouter.lowBarrierUnconfirmedProbeActive = false;
      stuckRouter.lowBarrierProbeSawMotion = false;
      stuckRouter.lowBarrierProbeFlowSec = 0.0;
      stuckRouter.lowBarrierRevConfirmedDead = false;
      stuckRouter.trafficTailgatePinSec = 0.0;
      stuckRouter.pocketStraightRevActive = false;
      stuckRouter.pocketRevSawMotion = false;
      stuckRouter.pocketRevTotalSec = 0.0;
      stuckRouter.pocketTurnoutStallSec = 0.0;
      stuckRouter.pocket5c3PushStallSec = 0.0;
      stuckRouter.seeThroughFenceRevUsed = false;
      stuckRouter.neverMovedZeroRevSec = 0.0;
      if (globalThis.__FSM_HFSM__ && typeof globalThis.__FSM_HFSM__.setTriedPlaybooks === "function") {
        globalThis.__FSM_HFSM__.setTriedPlaybooks([]);
      }
      causalVehicleLatched = false;
      vehicleConfirmedDriven = false;
      if (globalThis.__FSM_BEV_TARGET__ && globalThis.__FSM_BEV_TARGET__.kind !== "car") {
        globalThis.__FSM_BEV_TARGET__ = null;
      }
      hasMovedSinceEntry = false;
      movedSinceEntrySec = 0.0;
      deadEngineStallSec = 0.0;
      fastDeadEngineZeroFlowSec = 0.0;
      sliceGpuDeadPushSec = 0.0;
      bayHomingLockedSec = 0.0;
      lastBayDestAgeSec = 999.0;
      garageRollInCommitUsedSec = 0.0;
      boardedNonRedVehicleSec = 0.0;
      continuousSeatedDriveSec = 0.0;
      confirmedStolenSedanInSeat = false;
      globalThis.__BOARDED_NON_RED_CAR_SEC__ = 0.0;
      globalThis.__FSM_CONTINUOUS_SEATED_DRIVE_SEC__ = 0.0;
      globalThis.__CONFIRMED_STOLEN_SEDAN_IN_SEAT__ = false;
      globalThis.__FSM_VERIFIED_CAR_MAP_OK__ = false;
      globalThis.__FSM_VEHICLE_EVER_MOVED__ = false;
      globalThis.__V230_HOLD_FREEZE_SEC__ = 0.0;
      globalThis.__V230_HOLD_REV_ATTEMPTS__ = 0;
      if (preserveDeadEngineCounters !== true) {
        clearDeadEngineGlobals();
      }
    }

    let lastSupLoopElapsed = -1.0;
    let supNoYieldLoops = 0;

    while (elapsed < durationSec) {
      const obs = (ctx && ctx.obs && typeof ctx.obs === "object") ? ctx.obs : {};
      const dt = stepDt(obs);
      if (elapsed === lastSupLoopElapsed) {
        supNoYieldLoops += 1;
        if (supNoYieldLoops >= 3) {
          supNoYieldLoops = 0;
          yield {
            lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0,
            buttons: [], stage: "driving", tag: "pos:fsm_zero_yield_guard",
          };
          elapsed += stepDt(ctx.obs);
          lastSupLoopElapsed = elapsed;
          continue;
        }
      } else {
        supNoYieldLoops = 0;
        lastSupLoopElapsed = elapsed;
      }
      const bev = readObsBev(obs);
      const dynTruth = readDynamicTruth(obs);
      const s1 = String(obs.s1 || obs.s1State || "in_vehicle");
      const motion = readFinite(obs.motion, readFinite(obs.motionEma, 0.0));
      const hasMm = obs.minimapDiff !== undefined && obs.minimapDiff !== null && Number.isFinite(Number(obs.minimapDiff));
      const mmDiff = hasMm ? Number(obs.minimapDiff) : 99.0;
      const hasFlow = obs.flowMagMean !== undefined && obs.flowMagMean !== null && Number.isFinite(Number(obs.flowMagMean));
      const flowMag = hasFlow ? Number(obs.flowMagMean) : 99.0;
      const egoInfo = (C && typeof C.detectV33EgoSpeed === "function")
        ? C.detectV33EgoSpeed(obs, everPositiveEgoSpeed)
        : { hasEgoField: Number.isFinite(Number(obs.egoSpeed)), egoSpeed: Math.max(0, readFinite(obs.egoSpeed, 0)) };
      if (egoInfo.hasEgoField && egoInfo.egoSpeed > 0.01) everPositiveEgoSpeed = true;
      // FSM v230o (#2625/#2626 E315 c07..c08 Phantom Parked egoSpeed Guard):
      // Reject phantom neural egoSpeed (0.17..0.27) when physically stationary (`flowMagMean < 0.006 && minimapDiff < 1.0`,
      // or during close-roof camera egoMask collapse with `flow < 0.006 && cmdArcBlocked && cmd <= 2.25m`).
      const egoCarCovEarly = (obs.traffic && Number.isFinite(Number(obs.traffic.egoCarCoverage))) ? Number(obs.traffic.egoCarCoverage) : 0.0;
      const egoMaskNowSup = (bev && bev.egoMaskActiveCells !== undefined && bev.egoMaskActiveCells !== null && Number.isFinite(Number(bev.egoMaskActiveCells)))
        ? Number(bev.egoMaskActiveCells)
        : 999;
      const closeRoofCamCollapseSup = Boolean(
        bev &&
        egoCarCovEarly >= 0.72 &&
        egoMaskNowSup <= 40 &&
        readFinite(bev.frontStaticMax, 0.0) < 0.25 &&
        bev.l5ContactLocked !== true
      );
      const phantomZeroSpeedSup = Boolean(
        hasFlow && flowMag < 0.006 && (
          (!hasMm || mmDiff < 1.0) ||
          (closeRoofCamCollapseSup && bev.cmdArcBlocked === true && readFinite(bev.cmdArcClearM, 99.0) <= 2.25)
        )
      );
      const effEgoSpeedSup = phantomZeroSpeedSup ? 0.0 : egoInfo.egoSpeed;

      // FSM v230s (#2693 P0 #2b — E320 c03..c05 4.5-min GPS-blind `sliceGpsRatio=0.425` cure!):
      // When live `minimapGpsConf` is present, strictly require `gpsConf >= 0.35` (NEVER trust low-conf `0.20..0.25`
      // `obs.gpsDetected === true` noise or personal-car GPS spoof, matching `L213` & `steal_and_sell_car.js:hasRealGps`!).
      const hasGpsConfField = obs.minimapGpsConf !== undefined && obs.minimapGpsConf !== null && Number.isFinite(Number(obs.minimapGpsConf));
      const gpsConf = hasGpsConfField ? Number(obs.minimapGpsConf) : 0.0;
      const gpsActiveNow = Boolean(!isPersonalCarSpoofingDest(obs) && (hasGpsConfField ? (gpsConf >= 0.35) : (obs.gpsDetected === true)));
      if (gpsActiveNow) {
        sliceGpsSec += dt;
        everSawGps = true;
      }
      const rt = obs.route && typeof obs.route === "object" ? obs.route : null;
      const pCarSpoof = isPersonalCarSpoofingDest(obs);
      const liveDestInMinimap = Boolean(!pCarSpoof && rt && rt.destInMinimap === true);
      const liveDestDistNorm = (liveDestInMinimap && Number.isFinite(Number(rt.destDistNorm))) ? Number(rt.destDistNorm) : 99.0;
      if (liveDestInMinimap) {
        sinceDestInMinimapSec = 0.0;
        lastDestDistNorm = liveDestDistNorm;
        if (liveDestDistNorm <= 0.45) sinceCloseBaySec = 0.0;
        else sinceCloseBaySec += dt;
      } else {
        sinceDestInMinimapSec += dt;
        sinceCloseBaySec += dt;
      }

      if (destHomingEvadeSuppressSec > 0) destHomingEvadeSuppressSec = Math.max(0.0, destHomingEvadeSuppressSec - dt);
      if (postStealGuardLeftSec > 0) postStealGuardLeftSec = Math.max(0.0, postStealGuardLeftSec - dt);
      if (postMapUrgentSec > 0) postMapUrgentSec = Math.max(0.0, postMapUrgentSec - dt);
      if (postRearPeekSettleSec > 0) postRearPeekSettleSec = Math.max(0.0, postRearPeekSettleSec - dt);
      if (fwdBrakeCooldownSec > 0) fwdBrakeCooldownSec = Math.max(0.0, fwdBrakeCooldownSec - dt);

      if (hotwireRingProbeCooldownSec > 0) hotwireRingProbeCooldownSec = Math.max(0.0, hotwireRingProbeCooldownSec - dt);

      // Hood drift / physical movement telemetry (optical-flow-noise immune when `hasMm` is present:
      // swaying palm leaves / passing traffic produce `egoSpeed=0.07..0.11` with `mmDiff=0.01..0.20` & `flowMag<0.008`!)
      if (Array.isArray(obs.upperHoodLCR) && obs.upperHoodLCR.length >= 2 && Number.isFinite(Number(obs.upperHoodLCR[1]))) {
        const hc = Number(obs.upperHoodLCR[1]);
        if (prevHoodCenter !== null) {
          const d = Math.abs(hc - prevHoodCenter);
          if (d > sliceMaxHoodDrift) sliceMaxHoodDrift = d;
        }
        prevHoodCenter = hc;
      }
      const genuinelyMovingNow = dynTruth !== null
        ? Boolean(dynTruth.physMoving && dynTruth.physSpeedMps >= 1.0)
        : Boolean(
            !phantomZeroSpeedSup && (
              hasMm
                ? (mmDiff >= 2.0 && ((!egoInfo.hasEgoField || effEgoSpeedSup >= 0.06) || (hasFlow && flowMag >= 0.008) || mmDiff >= 4.5))
                : ((egoInfo.hasEgoField && effEgoSpeedSup >= 0.07) || (hasFlow && flowMag >= 0.012))
            )
          );
      const postMapFadeNoiseMm = Boolean(postMapMenuOwnRedSettleSec > 0 && hasFlow && flowMag < 0.008);
      // FSM v230y (#2756 P0 #1a — E326 c02 R3 rear-peek + overhead-cam rotation `mm=5.0..10.7` false-movement guard!):
      // Suppress camera-flip/rotation minimap spikes when physically stationary (`flow < 0.006 && egoSpeed < 0.02`,
      // or during `1.8s` post-`R3` settle with `flow < 0.008` / 3-tick snap-back `flow < 0.016 && egoSpeed < 0.05`)
      // from falsely setting `sliceMovedPhysically`, `vehicleConfirmedDriven`, or `everMovedLatch`!
      const postRearPeekNoiseMm = Boolean(
        postRearPeekSettleSec > 0 && (
          (hasFlow && flowMag < 0.008) ||
          (hasFlow && flowMag < 0.016 && (!egoInfo.hasEgoField || effEgoSpeedSup < 0.05))
        )
      );
      const stationaryZeroFlowCamJitterMm = Boolean(
        hasFlow && flowMag < 0.006 && (!egoInfo.hasEgoField || effEgoSpeedSup < 0.02)
      );
      const suppressCamFlipMoveNow = Boolean(postMapFadeNoiseMm || postRearPeekNoiseMm || stationaryZeroFlowCamJitterMm);
      if (
        dynTruth !== null
          ? dynTruth.physMoving
          : ((!suppressCamFlipMoveNow && genuinelyMovingNow) || (!suppressCamFlipMoveNow && hasMm && mmDiff >= 2.2) || (!postRearPeekNoiseMm && hasFlow && flowMag >= 0.012))
      ) {
        sliceMovedPhysically = true;
        sliceSustainedDriveSec += dt;
      } else {
        sliceLowMotionSec += dt;
      }

      const egoCarVis = Boolean(obs.traffic && obs.traffic.egoCarVisible === true);
      if (egoCarVis) everSawEgoCarVisible = true;
      const egoCarCov = (obs.traffic && Number.isFinite(Number(obs.traffic.egoCarCoverage))) ? Number(obs.traffic.egoCarCoverage) : 0.0;
      // FSM v230h (#2473 P1 #3 — E305 c06[392..406]): Catch Pause Menu OCR (`地圖` + `遊戲`/`商店`/`攝影工坊`/`設定`)
      // in Duty 1 even when VisionV31 misclassifies Pause screen as `s1 === "on_foot"` -> 0 `r2 > 0.05` on Pause!
      const ocrDuty1Pre = readOcrCombined(obs);
      const pauseBarOcrDuty1 = Boolean(
        ocrDuty1Pre &&
        ocrDuty1Pre.indexOf("地圖") >= 0 &&
        (ocrDuty1Pre.indexOf("遊戲") >= 0 || ocrDuty1Pre.indexOf("商店") >= 0 || ocrDuty1Pre.indexOf("攝影工坊") >= 0 || ocrDuty1Pre.indexOf("設定") >= 0)
      );
      const shopOcrDuty1 = (C && typeof C.detectPayNSprayShopOcr === "function") ? C.detectPayNSprayShopOcr(obs) : null;
      // FSM v230h.2 (#2497 P0 #1 — E307 c05..c07 197s dark-night `s1="menu"` `menu_debounce_wait` freeze cure!):
      // Wire `C.isFalseMenuInLiveDriving(obs, shopOcrDuty1)` directly into v230 Duty 1 & Duty 3 so parked dark-night
      // cars with live GPS (`gpsConf>=0.25`, `0.17 英里`, `egoCarVisible`, `!destInMinimap`, ZERO Pause/Map/Shop OCR)
      // drive immediately instead of freezing in `pos:menu_debounce_wait` while keeping genuine Pause/Map/Sell menus 100% intact!
      const falseMenuLiveDriveNow = Boolean(
        C && typeof C.isFalseMenuInLiveDriving === "function" &&
        C.isFalseMenuInLiveDriving(obs, shopOcrDuty1)
      );
      const isRealMenuNow = Boolean(
        (s1 === "menu" && !falseMenuLiveDriveNow && !(egoCarVis && gpsConf >= 0.45 && egoInfo.egoSpeed >= 0.05)) ||
        (pauseBarOcrDuty1 && s1 !== "in_vehicle")
      );

      // =====================================================================
      // DUTY 1: Modal / UI / Loading / Cutscene / Map Debounce / iFruit Phone
      // =====================================================================
      if (s1 === "loading" || s1 === "cutscene") {
        vehicleConfirmedDriven = false;
        hasMovedSinceEntry = false;
        movedSinceEntrySec = 0.0;
        deadEngineStallSec = 0.0;
        postMapMenuOwnRedSettleSec = 2.0;
        ownRedBailStreakSec = 0.0;
        globalThis.__FSM_VEHICLE_EVER_MOVED__ = false;
        clearDeadEngineGlobals();
        resetMotionStates();
        yield { lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0, buttons: [], stage: "driving", tag: "pos:loading_transition_wait" };
        elapsed += dt;
        continue;
      }
      if (s1 === "map") {
        prevWasMapOrMenu = true;
        phonePostMapCooldownSec = 3.0;
        postMapMenuOwnRedSettleSec = 2.0;
        ownRedBailStreakSec = 0.0;
        mapStateSec += dt;
        resetMotionStates();
        if (exitOnStateChange && (mapStateSec + 1e-6) >= 1.0) {
          return buildReturn("state_changed:map", { s1: "map" });
        }
        yield { lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0, buttons: [], stage: "driving", tag: "pos:map_debounce_wait" };
        elapsed += dt;
        continue;
      } else {
        if (prevWasMapOrMenu) {
          // Post-map exit 4.0s anti-pullout getaway window (Gate 30 E293 c06!) + 2.0s red-fade own-car settle (v230g)
          postMapUrgentSec = Math.max(postMapUrgentSec, 4.0);
          postMapMenuOwnRedSettleSec = Math.max(postMapMenuOwnRedSettleSec, 2.0);
          ownRedBailStreakSec = 0.0;
          prevWasMapOrMenu = false;
        }
        mapStateSec = 0.0;
      }
      if (isRealMenuNow) {
        prevWasMapOrMenu = true;
        phonePostMapCooldownSec = 3.0;
        postMapMenuOwnRedSettleSec = 2.0;
        ownRedBailStreakSec = 0.0;
        menuStateSec += dt;
        resetMotionStates();
        if (exitOnStateChange && (menuStateSec + 1e-6) >= 0.20) {
          const nearGarage = sinceDestInMinimapSec <= 15.0 || sinceCloseBaySec <= 25.0;
          return buildReturn("state_changed:menu", { s1: "menu", nearPayNSprayDest: nearGarage });
        }
        yield { lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0, buttons: [], stage: "driving", tag: "pos:menu_debounce_wait" };
        elapsed += dt;
        continue;
      } else {
        menuStateSec = 0.0;
      }

      // Pay 'n' Spray Shop OCR overlay / vehicle rejection / branch cooldown badge handoffs (steal_and_sell_car.js contracts!)
      if (exitOnStateChange) {
        const shopOcrRaw = shopOcrDuty1;
        const nearPayNSprayOcr = sinceDestInMinimapSec <= 25.0;
        if (shopOcrRaw && (shopOcrRaw.explicitRejection || (nearPayNSprayOcr && shopOcrRaw.rejected))) {
          resetMotionStates();
          return buildReturn("paynspray_vehicle_rejected", {
            s1: s1,
            vehicleRejected: true,
            nearPayNSprayDest: true,
          });
        }
        if (shopOcrRaw && (shopOcrRaw.strongShopMenu || (nearPayNSprayOcr && shopOcrRaw.shopOpen))) {
          resetMotionStates();
          return buildReturn("state_changed:menu", {
            s1: "menu",
            shopOverlayDetected: true,
            nearPayNSprayDest: true,
          });
        }
        const wantedForCooldown = Boolean(
          obs.isWanted === true ||
          Number(obs.wantedLevel) > 0 ||
          (Array.isArray(obs.s1ActiveStates) && obs.s1ActiveStates.indexOf("is_wanted") >= 0) ||
          (S && typeof S.isWantedNow === "function" && S.isWantedNow(obs, ctx))
        );
        const destCooldownNow = Boolean(
          rt && rt.destInMinimap === true && !pCarSpoof &&
          rt.destOnCooldown === true &&
          s1 === "in_vehicle" &&
          !wantedForCooldown
        );
        if (destCooldownNow) {
          destCooldownBadgeSec += dt;
          if ((destCooldownBadgeSec + 1e-6) >= 1.2) {
            resetMotionStates();
            return buildReturn("paynspray_branch_on_cooldown", {
              branchOnCooldown: true,
              s1: s1,
            });
          }
        } else {
          destCooldownBadgeSec = 0.0;
        }
      }

      if (phonePostMapCooldownSec > 0) phonePostMapCooldownSec = Math.max(0.0, phonePostMapCooldownSec - dt);
      if (phoneDismissCooldownSec > 0) phoneDismissCooldownSec = Math.max(0.0, phoneDismissCooldownSec - dt);
      if (
        sinceDestInMinimapSec > 15.0 &&
        wreckedFrozenSec < 2.0 &&
        phonePostMapCooldownSec <= 0 &&
        phoneDismissCooldownSec <= 0 &&
        motion < 2.0 &&
        typeof globalThis.matchPhoneBackCircle === "function" &&
        globalThis.matchPhoneBackCircle(ctx, obs)
      ) {
        phoneOverlaySec += dt;
        if (phoneOverlaySec >= 0.35) {
          phoneOverlaySec = 0.0;
          phoneDismissCooldownSec = 2.5;
          for (let pTap = 0; pTap < 4 && elapsed < durationSec; pTap++) {
            yield { lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0, buttons: ["circle"], stage: "dismiss_phone", tag: "pos:dismiss_ifruit_phone" };
            elapsed += stepDt(ctx.obs);
          }
          continue;
        }
      } else {
        phoneOverlaySec = 0.0;
      }

      // =====================================================================
      // DUTY 3: Seated Entry Debounce (0.35s), Shade Lock & Ambient-RPM Exit
      // =====================================================================
      const ovCellsNow = bev ? readFinite(bev.overheadCells, 0) : 0;
      // FSM v230p (#2648 #1 — Vic's 23:40 E316 c08 screenshot cure: 24x false `on_foot -> 5. 開車赴噴漆店` L2 aim loops!)
      // + FSM v231d (#2807/#2811 E329 c02 23.7 m/s 14ms false unseat cure):
      // NEVER fire `pos:v230_onfoot_npc_veto` while GPU proves the car is moving (`physSpeedMps >= 3.0 || physMoving`),
      // and debounce stationary unseat by REAL elapsed time (`>= 0.25s` once confirmed seated/driven, NEVER 2 60Hz ticks
      // = 14ms reading 1 vision frame!), while keeping fast `>= 2 ticks && >= 0.08s` exit for unconfirmed stationary entry!
      // FSM v232p (#3090 E350 c06 `26s` Sunny Intersection False-Seated Escape):
      // If Tier-2 GPU `physSeatedInCar` gets falsely latched from a passing car while raw ML `s1 === "on_foot"`
      // persists continuously for `>= 2.50s` in crystal-clear unobstructed sunny vision (`sharpDepthV2ValidRatio >= 0.65`,
      // `vehFrac <= 0.03`, `!topDownActive`, `egoMaskActiveCells <= 0`, `!egoCarVisible`, no high engine RPM),
      // cleanly break out of driving back to on-foot car search! Strictly preserves `<1m` canopy (`validRatio < 0.25`),
      // seated engine-off / convertible cars (`vehFrac >= 0.08` or `egoCarCoverage >= 0.25`), top-down cams, and legacy fixtures!
      const rawValidRatioSunny = (bev && bev.sharpDepthV2ValidRatio !== undefined && bev.sharpDepthV2ValidRatio !== null)
        ? bev.sharpDepthV2ValidRatio
        : ((obs.sharpDepthV2ValidRatio !== undefined && obs.sharpDepthV2ValidRatio !== null)
          ? obs.sharpDepthV2ValidRatio
          : ((bev && bev.validRatio !== undefined && bev.validRatio !== null) ? bev.validRatio : obs.validRatio));
      const hasValidRatioSunny = rawValidRatioSunny !== undefined && rawValidRatioSunny !== null && Number.isFinite(Number(rawValidRatioSunny));
      const validRatioSunny = hasValidRatioSunny ? Number(rawValidRatioSunny) : -1.0;
      const hasVehFracSunny = obs.vehFrac !== undefined && obs.vehFrac !== null && Number.isFinite(Number(obs.vehFrac));
      const vehFracSunny = hasVehFracSunny ? Number(obs.vehFrac) : 1.0;
      const topDownSunny = Boolean(
        obs.topDownActive === true ||
        (bev && bev.topDownActive === true) ||
        (dynTruth !== null && dynTruth.physPitchDeg <= -25.0) ||
        (bev && Number.isFinite(Number(bev.pitchDeg)) && Number(bev.pitchDeg) <= -25.0)
      );
      const rawEgoMaskSunny = (bev && bev.egoMaskActiveCells !== undefined && bev.egoMaskActiveCells !== null)
        ? bev.egoMaskActiveCells
        : obs.egoMaskActiveCells;
      const hasEgoMaskSunny = rawEgoMaskSunny !== undefined && rawEgoMaskSunny !== null && Number.isFinite(Number(rawEgoMaskSunny));
      const egoMaskSunny = hasEgoMaskSunny ? Number(rawEgoMaskSunny) : 0;
      const audSunnyObj = (obs.audio && typeof obs.audio === "object") ? obs.audio : null;
      const audRpmSunny = (audSunnyObj && audSunnyObj.engineRpm !== undefined && audSunnyObj.engineRpm !== null && Number.isFinite(Number(audSunnyObj.engineRpm)))
        ? Number(audSunnyObj.engineRpm)
        : -1.0;
      const sunnyOnFootFalseSeatedTick = Boolean(
        s1 === "on_foot" &&
        hasValidRatioSunny && validRatioSunny >= 0.65 &&
        hasVehFracSunny && vehFracSunny <= 0.03 &&
        !topDownSunny &&
        (!egoCarVis || egoCarCov < 0.25) &&
        (!hasEgoMaskSunny || egoMaskSunny <= 0) &&
        !(audRpmSunny >= 0.45)
      );
      if (sunnyOnFootFalseSeatedTick) {
        sunnyOnFootFalseSeatedSec += dt;
        if ((sunnyOnFootFalseSeatedSec + 1e-6) >= 2.50) {
          globalThis.__FSM_SUNNY_FALSE_SEATED_OVERRIDE__ = { active: true, ttlSec: 8.0, lastStep: -1 };
          clearAllVehicleAndDeadEngineLatches(false, false);
          resetMotionStates();
          return buildReturn("false_in_vehicle_on_foot", {
            s1: "on_foot",
            sunnyOnFootFalseSeatedVetoed: true,
          });
        }
      } else {
        sunnyOnFootFalseSeatedSec = 0.0;
      }

      if (dynTruth !== null && dynTruth.physSeatedInCar === true) {
        everSawGpuSeatedInSlice = true;
        if (!sunnyOnFootFalseSeatedTick && (dynTruth.physEngineActive === true || dynTruth.physSpeedMps >= 1.5)) {
          globalThis.__FSM_RECENT_RUNNING_CAR_NO_TRI_SEC__ = 45.0;
        }
      } else if (s1 === "in_vehicle" && (obs.engineRunning === true || vehicleConfirmedDriven)) {
        globalThis.__FSM_RECENT_RUNNING_CAR_NO_TRI_SEC__ = 45.0;
      }
      const gpuMovingNow = Boolean(
        dynTruth !== null &&
        dynTruth.physMoving === true &&
        (dynTruth.physSpeedMps >= 3.0 || everSawGpuSeatedInSlice || vehicleConfirmedDriven)
      );
      const gpuNotSeatedVetoNow = Boolean(
        dynTruth !== null &&
        dynTruth.physSeatedInCar === false &&
        !gpuMovingNow &&
        s1 !== "menu" &&
        s1 !== "map" &&
        s1 !== "loading" &&
        s1 !== "cutscene"
      );
      const npcOnFootVetoNow = Boolean(!gpuMovingNow && isOnFootFalseInVehicleVeto(obs));
      if (gpuNotSeatedVetoNow || npcOnFootVetoNow) {
        onFootNpcVetoTicks++;
        onFootNpcVetoSec += dt;
        const confirmedSeatedInCarNow = Boolean(everSawGpuSeatedInSlice || vehicleConfirmedDriven);
        const vetoNeedSec = confirmedSeatedInCarNow ? 0.25 : 0.08;
        const vetoReadyNow = Boolean(
          (onFootNpcVetoSec + 1e-6) >= vetoNeedSec &&
          (confirmedSeatedInCarNow || onFootNpcVetoTicks >= 2)
        );
        globalThis.__FSM_BEV_TARGET__ = null;
        if (vetoReadyNow) {
          clearAllVehicleAndDeadEngineLatches(false, Boolean(obs && obs.protagonistStandingVisible !== true));
          resetMotionStates();
          return buildReturn("false_in_vehicle_on_foot", {
            s1: "on_foot",
            onFootNpcVetoed: true,
            gpuDynamicTruthVetoed: gpuNotSeatedVetoNow,
          });
        }
        yield {
          lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0, buttons: [],
          stage: "on_foot",
          tag: "pos:v230_onfoot_npc_veto",
          bevTarget: null,
        };
        elapsed += stepDt(ctx.obs);
        continue;
      } else {
        onFootNpcVetoTicks = 0;
        onFootNpcVetoSec = 0.0;
      }

      const egoClsPre = (C && typeof C.inspectEgoVehicleClass === "function") ? C.inspectEgoVehicleClass(obs) : null;
      const ownRedRiskPre = Boolean(
        (obs.egoVehicle && obs.egoVehicle.egoOwnRedSuvRisk === true) ||
        (obs.traffic && obs.traffic.egoOwnRedSuvRisk === true) ||
        (obs.traffic && obs.traffic.egoVehicle && obs.traffic.egoVehicle.egoOwnRedSuvRisk === true) ||
        obs.egoOwnRedSuvRisk === true ||
        (egoClsPre && egoClsPre.ownRedSuv)
      );
      const seatedMovingFlicker = Boolean(
        s1 === "on_foot" &&
        !ownRedRiskPre &&
        (vehicleConfirmedDriven || everSawLiveS1InVeh) &&
        egoCarVis &&
        egoCarCov >= 0.35 &&
        ((egoInfo.hasEgoField && egoInfo.egoSpeed >= 0.05) || (hasFlow && flowMag >= 0.005))
      );
      // FSM v230c (#2413 P0 #1 — E299 c02..c05 open-top `絕品 天啟` convertible seated lock!):
      // Once seated/driven (`vehicleConfirmedDriven || everSawLiveS1InVeh`), an open-top convertible whose
      // `traffic.egoCarVisible === true && egoCarCoverage >= 0.45` (without on-foot prompt or own-Red-SUV risk)
      // IS SEATED even when slowed/stopped (`egoSpeed < 0.05`) — keeps Gates 04/14/21/28 (`!everSawLiveS1InVeh`
      // or `egoCarCov < 0.35` or `ownRedRiskPre`) 100% intact while ending convertible paralysis & false walkaway!
      const seatedVisibleConvertibleLock = Boolean(
        s1 === "on_foot" &&
        (vehicleConfirmedDriven || everSawLiveS1InVeh) &&
        egoCarVis &&
        egoCarCov >= 0.45 &&
        !hasOnFootPromptOcr(obs) &&
        !ownRedRiskPre
      );
      const seatedShadeOcclusionLock = Boolean(
        s1 === "on_foot" &&
        (causalVehicleLatched || vehicleConfirmedDriven || everInVehicle) &&
        gpsConf >= 0.80 &&
        ovCellsNow >= 120 &&
        !hasOnFootPromptOcr(obs)
      );
      const gpuSeatedAuth = Boolean(
        dynTruth !== null &&
        dynTruth.physSeatedInCar === true &&
        s1 !== "menu" &&
        s1 !== "map" &&
        s1 !== "loading" &&
        s1 !== "cutscene"
      );
      const effectivelySeated = gpuSeatedAuth || Boolean(
        s1 === "in_vehicle" ||
        falseMenuLiveDriveNow ||
        seatedMovingFlicker ||
        seatedVisibleConvertibleLock ||
        seatedShadeOcclusionLock
      );

      let bevPitchOnFoot = dynTruth !== null
        ? dynTruth.physPitchDeg
        : ((bev && Number.isFinite(Number(bev.pitchDeg))) ? Number(bev.pitchDeg) : 0.0);
      let transientOverheadOrSeatedOnFoot = false;
      if (gpuSeatedAuth || s1 === "in_vehicle" || falseMenuLiveDriveNow) {
        onFootSettleWaitSec = 0.0;
        onFootSettleRelevelTried = false;
        liveS1InVehStreakSec += dt;
        if (liveS1InVehStreakSec >= 0.35 || gpuSeatedAuth) {
          everSawLiveS1InVeh = true;
          causalVehicleLatched = true;
          everInVehicle = true;
          onFootAmbientRpmStallSec = 0.0;
          if (
            dynTruth !== null
              ? (dynTruth.physMoving && dynTruth.physSpeedMps >= 1.5 && dynTruth.physEngineActive)
              : (genuinelyMovingNow && postMapMenuOwnRedSettleSec <= 0 && postRearPeekSettleSec <= 0 && (!hasFlow || flowMag >= 0.008))
          ) {
            vehicleConfirmedDriven = true;
          }
        }
        const confirmMoveTickNow = dynTruth !== null
          ? Boolean(dynTruth.physMoving && dynTruth.physSpeedMps >= 1.2 && dynTruth.physEngineActive)
          : Boolean(!suppressCamFlipMoveNow && hasMm && mmDiff >= 2.0 && (!hasFlow || flowMag >= 0.012 || (mmDiff >= 4.5 && flowMag >= 0.006)));
        if (confirmMoveTickNow) {
          movedSinceEntrySec += dt;
          if ((movedSinceEntrySec + 1e-6) >= 0.65) {
            hasMovedSinceEntry = true;
            vehicleConfirmedDriven = true;
            globalThis.__FSM_VEHICLE_EVER_MOVED__ = true;
            deadEngineStallSec = 0.0;
            fastDeadEngineZeroFlowSec = 0.0;
            clearDeadEngineGlobals();
          }
        } else if (dynTruth !== null ? !dynTruth.physMoving : (hasMm && mmDiff < 1.2)) {
          movedSinceEntrySec = 0.0;
        }
        sustainedOnFootSec = 0.0;
        nonVehicleFrames = 0;
        nonVehicleSec = 0.0;
        onFootOwnRedSuvSec = 0.0;
        onFootStationaryNoCarSec = 0.0;
        staleGpsOnFootSec = 0.0;
      } else {
        liveS1InVehStreakSec = 0.0;
        if (s1 === "on_foot") {
          const everMovedOnFoot = Boolean(hasMovedSinceEntry || vehicleConfirmedDriven || globalThis.__FSM_VEHICLE_EVER_MOVED__ === true);
          // FSM v230y (#2756 P0 #1b — E326 c02 overhead-cam `s1="on_foot"` dead-engine counter preservation!):
          // Preserve dead-engine attempt/timer counters across transient seated (`egoCarVis && cov >= 0.35`) OR
          // overhead-cam nadir (`pitchDeg <= -28° && mm < 1.0 && flow < 0.006`) unmoved `s1="on_foot"` exits without
          // exit `triangle` (while keeping Gate #65 Car #1 -> Car #2 fresh-car reset 100% intact!).
          transientOverheadOrSeatedOnFoot = Boolean(
            !everMovedOnFoot &&
            !ownRedRiskPre &&
            !hasOnFootPromptOcr(obs) &&
            (
              (egoCarVis && egoCarCov >= 0.35) ||
              (bevPitchOnFoot <= -28.0 && (!hasMm || mmDiff < 1.0) && (!hasFlow || flowMag < 0.006))
            )
          );
          sustainedOnFootSec += dt;
          if (!effectivelySeated) {
            nonVehicleFrames++;
            nonVehicleSec += dt;
          } else {
            nonVehicleFrames = 0;
            nonVehicleSec = 0.0;
          }
          if (sustainedOnFootSec >= 2.0 && !seatedMovingFlicker && !seatedVisibleConvertibleLock && !seatedShadeOcclusionLock) {
            boardedNonRedVehicleSec = 0.0;
            continuousSeatedDriveSec = 0.0;
            confirmedStolenSedanInSeat = false;
            hasMovedSinceEntry = false;
            movedSinceEntrySec = 0.0;
            deadEngineStallSec = 0.0;
            globalThis.__FSM_VEHICLE_EVER_MOVED__ = false;
            if (!transientOverheadOrSeatedOnFoot) {
              clearDeadEngineGlobals();
            }
            globalThis.__BOARDED_NON_RED_CAR_SEC__ = 0.0;
            globalThis.__FSM_CONTINUOUS_SEATED_DRIVE_SEC__ = 0.0;
            globalThis.__CONFIRMED_STOLEN_SEDAN_IN_SEAT__ = false;
          }
          // Standing on foot beside own Red SUV (Gate 04 + nested live Swift `obs.traffic.egoVehicle.egoOwnRedSuvRisk`)
          const ownRedOnFoot = ownRedRiskPre;
          if (ownRedOnFoot && !seatedMovingFlicker && (!egoInfo.hasEgoField || egoInfo.egoSpeed < 0.04)) {
            onFootOwnRedSuvSec += dt;
          } else {
            onFootOwnRedSuvSec = 0.0;
          }
          // Standing unconfirmed on foot with no car moving
          const deadStoppedOnFoot = Boolean(
            !seatedMovingFlicker &&
            !seatedShadeOcclusionLock &&
            (!egoInfo.hasEgoField || egoInfo.egoSpeed < 0.025) &&
            (!hasFlow || flowMag < 0.006) &&
            (!hasMm || mmDiff < 1.2)
          );
          if (deadStoppedOnFoot && !egoCarVis && !gpsActiveNow) {
            onFootStationaryNoCarSec += dt;
          } else {
            onFootStationaryNoCarSec = 0.0;
          }
          // Ambient idling-car RPM / 1-frame in_vehicle flicker on-foot stall (Gates 21 & 28):
          // If we NEVER confirmed >=0.35s continuous seated `in_vehicle` (and no strong >=0.65 GPS), exit <=3.0s!
          if (!effectivelySeated && gpsConf < 0.65 && (deadStoppedOnFoot || !everSawLiveS1InVeh)) {
            onFootAmbientRpmStallSec += dt;
          } else {
            onFootAmbientRpmStallSec = Math.max(0.0, onFootAmbientRpmStallSec - dt * 2.0);
          }
          if (!egoCarVis && gpsActiveNow && !seatedShadeOcclusionLock && (!egoInfo.hasEgoField || egoInfo.egoSpeed < 0.04)) {
            staleGpsOnFootSec += dt;
          } else {
            staleGpsOnFootSec = 0.0;
          }

          if ((onFootOwnRedSuvSec + 1e-6) >= 1.5 || (onFootStationaryNoCarSec + 1e-6) >= 2.0) {
            const isOwnRedExit = (onFootOwnRedSuvSec + 1e-6) >= 1.5;
            const preserveDeadOnFalseExit = Boolean(!isOwnRedExit && transientOverheadOrSeatedOnFoot);
            clearAllVehicleAndDeadEngineLatches(preserveDeadOnFalseExit, Boolean(!isOwnRedExit && obs && obs.protagonistStandingVisible !== true));
            resetMotionStates();
            return buildReturn("false_in_vehicle_on_foot", {
              s1: "on_foot",
              ownCarProtected: isOwnRedExit,
              preserveDeadEngineCounters: preserveDeadOnFalseExit,
            });
          }
          if ((onFootAmbientRpmStallSec + 1e-6) >= 2.95) {
            clearAllVehicleAndDeadEngineLatches(transientOverheadOrSeatedOnFoot, Boolean(obs && obs.protagonistStandingVisible !== true));
            resetMotionStates();
            return buildReturn("false_in_vehicle_on_foot_ambient_rpm", {
              s1: "on_foot",
              preserveDeadEngineCounters: transientOverheadOrSeatedOnFoot,
            });
          }
          const topdownCarCandidateWait = Boolean(
            gpsConf >= 0.85 &&
            readFinite(obs.vehFrac, 0.0) >= 0.18 &&
            !hasOnFootPromptOcr(obs)
          );
          if (!topdownCarCandidateWait && (staleGpsOnFootSec + 1e-6) >= (hasOnFootPromptOcr(obs) ? 0.50 : 2.0)) {
            clearAllVehicleAndDeadEngineLatches(transientOverheadOrSeatedOnFoot);
            resetMotionStates();
            return buildReturn("stale_gps_standing_on_foot", {
              s1: "on_foot",
              preserveDeadEngineCounters: transientOverheadOrSeatedOnFoot,
            });
          }
          if (exitOnStateChange && nonVehicleFrames >= exitOnFootFrames) {
            clearAllVehicleAndDeadEngineLatches(transientOverheadOrSeatedOnFoot, Boolean(obs && obs.protagonistStandingVisible !== true));
            resetMotionStates();
            return buildReturn("state_changed:on_foot", {
              s1: "on_foot",
              preserveDeadEngineCounters: transientOverheadOrSeatedOnFoot,
            });
          }
        }
      }

      // Combat / NPC drag-out exit (`steal_and_sell_car.js` `state_changed:in_combat` -> `runCombatEscapeSprint()`)
      if (exitOnStateChange) {
        const s1ActiveArrC = Array.isArray(obs.s1ActiveStates) ? obs.s1ActiveStates : [];
        const stillMarkedInVehC = s1ActiveArrC.indexOf("is_in_vehicle") >= 0;
        const hostileNpcOcrNow = Boolean(C && typeof C.detectHostileNpcCombatOcr === "function" && C.detectHostileNpcCombatOcr(obs));
        const inCombatOrHostileNow = Boolean(s1 === "in_combat" || (s1 === "on_foot" && hostileNpcOcrNow));
        if (inCombatOrHostileNow && !stillMarkedInVehC && !gpsActiveNow && !egoCarVis) {
          yankedInCombatSec += dt;
          if ((yankedInCombatSec + 1e-6) >= 0.45) {
            clearAllVehicleAndDeadEngineLatches();
            resetMotionStates();
            return buildReturn("state_changed:in_combat", {
              s1: "in_combat",
              yankedIntoCombat: true,
              npcDragoutDetected: true,
            });
          }
        } else {
          yankedInCombatSec = 0.0;
        }
        const uCDragNow = (Array.isArray(obs.upperHoodLCR) && obs.upperHoodLCR.length >= 2 && Number.isFinite(Number(obs.upperHoodLCR[1])))
          ? Number(obs.upperHoodLCR[1])
          : 0.85;
        const nearPayNSprayDragGuard = Boolean(
          (liveDestInMinimap && liveDestDistNorm <= 0.65) ||
          (sinceDestInMinimapSec <= 4.0 && uCDragNow < 0.45)
        );
        // FSM v235c (E415 c02 0.8s..2.4s (X) grapple pullout -> WASTED cure!):
        // When an angry owner rips open the door before Pause Map (`everSawGps === false`), `s1` flips to `"on_foot"`
        // and `qteCls === 1` (`(X)` grapple prompt) fires while stale GPU `physSeatedInCar` lags for 7s!
        // Exit immediately (`>= 0.45s`) into `state_changed:in_combat` (`runCombatEscapeSprint()`) instead of dying!
        const grappleDragoutNow = Boolean(
          s1 === "on_foot" &&
          !stillMarkedInVehC &&
          !gpsActiveNow &&
          !egoCarVis &&
          !nearPayNSprayDragGuard &&
          Number(obs.qteCls) === 1 &&
          (obs.qteProb === undefined || obs.qteProb === null || Number(obs.qteProb) >= 0.45)
        );
        if (grappleDragoutNow) {
          npcGrappleDragoutSec += dt;
          if ((npcGrappleDragoutSec + 1e-6) >= 0.45) {
            clearAllVehicleAndDeadEngineLatches();
            resetMotionStates();
            return buildReturn("state_changed:in_combat", {
              s1: "in_combat",
              yankedIntoCombat: true,
              npcDragoutDetected: true,
            });
          }
        } else {
          npcGrappleDragoutSec = 0.0;
        }
        const preGpsDragoutNow = Boolean(
          !everSawGps &&
          s1 === "on_foot" &&
          !stillMarkedInVehC &&
          !gpsActiveNow &&
          gpsConf < 0.15 &&
          !egoCarVis &&
          egoCarCov < 0.25 &&
          !nearPayNSprayDragGuard &&
          wreckedFrozenSec < 2.5 &&
          hasVehFracSunny && vehFracSunny <= 0.12 &&
          !topDownSunny &&
          !(audRpmSunny >= 0.45) &&
          (!hasValidRatioSunny || validRatioSunny >= 0.45) &&
          (dynTruth === null || dynTruth.physSpeedMps < 1.5)
        );
        if (preGpsDragoutNow) {
          preGpsDragoutSec += dt;
          if ((preGpsDragoutSec + 1e-6) >= 2.00) {
            clearAllVehicleAndDeadEngineLatches();
            resetMotionStates();
            return buildReturn("state_changed:in_combat", {
              s1: "in_combat",
              yankedIntoCombat: true,
              npcDragoutDetected: true,
            });
          }
        } else if (s1 === "in_vehicle" || gpsActiveNow || (egoCarVis && egoCarCov >= 0.35)) {
          preGpsDragoutSec = 0.0;
        } else if (preGpsDragoutSec > 0) {
          preGpsDragoutSec = Math.max(0.0, preGpsDragoutSec - dt * 0.5);
        }
        const abruptNpcDragoutNow = Boolean(
          everInVehicle &&
          everSawGps &&
          everSawEgoCarVisible &&
          obs.traffic && typeof obs.traffic === "object" &&
          s1 === "on_foot" &&
          !stillMarkedInVehC &&
          !gpsActiveNow &&
          gpsConf < 0.15 &&
          !egoCarVis &&
          egoCarCov < 0.25 &&
          !nearPayNSprayDragGuard &&
          wreckedFrozenSec < 2.5
        );
        if (abruptNpcDragoutNow) {
          npcDragoutSec += dt;
          if ((npcDragoutSec + 1e-6) >= 1.35) {
            clearAllVehicleAndDeadEngineLatches();
            resetMotionStates();
            return buildReturn("state_changed:in_combat", {
              s1: "in_combat",
              yankedIntoCombat: true,
              npcDragoutDetected: true,
            });
          }
        } else if (s1 === "in_vehicle" || gpsActiveNow || (egoCarVis && egoCarCov >= 0.35)) {
          npcDragoutSec = 0.0;
        } else if (npcDragoutSec > 0) {
          npcDragoutSec = Math.max(0.0, npcDragoutSec - dt * 0.5);
        }
      }

      // Clean GPS-less cruise retry (`retry_gps_lock` after >=22s clean moving drive with gpsConf<0.12 & !wanted)
      const recentDestArrivalSuppressMap = Boolean(sinceDestInMinimapSec <= 18.0 && lastDestDistNorm !== null && lastDestDistNorm <= 0.65);
      const wantedRetryNow = Boolean(
        obs.isWanted === true ||
        Number(obs.wantedLevel) > 0 ||
        (S && typeof S.isWantedNow === "function" && S.isWantedNow(obs, ctx)) ||
        (S && typeof S.isWantedForMapGuard === "function" && S.isWantedForMapGuard(obs, ctx))
      );
      if (gpsConf >= 0.25 || gpsActiveNow || recentDestArrivalSuppressMap) {
        cleanDriveNoGpsSec = 0.0;
      } else if (effectivelySeated && hasMm && mmDiff >= 4.0 && gpsConf < 0.12 && !wantedRetryNow) {
        cleanDriveNoGpsSec += dt;
        if (enableRetryGpsLock && (cleanDriveNoGpsSec + 1e-6) >= retryGpsThresholdSec) {
          resetMotionStates();
          return buildReturn("retry_gps_lock", { s1: s1 });
        }
      }

      // =====================================================================
      // DUTY 2: Iron Law #1/#2/#3 Red SUV / Commercial / Bike & Wrecked Bailouts
      // =====================================================================
      // FSM v230g (#2449 — E303 c04 t=31..33s & E301 c08 t=30..31s mid-menu-close false own_red_suv_bailout_tri cure!):
      // Never accumulate visual-only `ownRedBailStreakSec` while Pause/Map OCR (`地圖`/`遊戲`/`商店`/`攝影工坊`) is
      // still fading off screen OR within `2.0s` after exiting menu/map/loading OR when chase-cam egoCarVis is weak!
      // Also check live `globalThis.__CONFIRMED_STOLEN_SEDAN_IN_SEAT__ === true` so confirmed sellable cars NEVER bail!
      const ocrMenuOwnRed = readOcrCombined(obs);
      const pauseOrMapOcrStillVisible = Boolean(
        ocrMenuOwnRed && (
          (ocrMenuOwnRed.indexOf("地圖") >= 0 && (ocrMenuOwnRed.indexOf("遊戲") >= 0 || ocrMenuOwnRed.indexOf("商店") >= 0 || ocrMenuOwnRed.indexOf("攝影工坊") >= 0 || ocrMenuOwnRed.indexOf("設定") >= 0)) ||
          (ocrMenuOwnRed.indexOf("給點顏色噴漆店") >= 0 && (ocrMenuOwnRed.indexOf("能提供載具維修") >= 0 || ocrMenuOwnRed.indexOf("重新置") >= 0))
        )
      );
      if (isRealMenuNow || s1 === "map" || s1 === "loading" || pauseOrMapOcrStillVisible) {
        postMapMenuOwnRedSettleSec = 2.0;
        ownRedBailStreakSec = 0.0;
      } else if (postMapMenuOwnRedSettleSec > 0) {
        postMapMenuOwnRedSettleSec = Math.max(0.0, postMapMenuOwnRedSettleSec - dt);
      }
      const egoCls = (C && typeof C.inspectEgoVehicleClass === "function") ? C.inspectEgoVehicleClass(obs) : null;
      const evObj = (obs.traffic && obs.traffic.egoVehicle && typeof obs.traffic.egoVehicle === "object")
        ? obs.traffic.egoVehicle
        : (obs.egoVehicle && typeof obs.egoVehicle === "object" ? obs.egoVehicle : null);
      const hasCurRedFrac = Boolean(evObj && evObj.egoRedFrac !== undefined && evObj.egoRedFrac !== null && Number.isFinite(Number(evObj.egoRedFrac)));
      const curRedFrac = hasCurRedFrac ? Number(evObj.egoRedFrac) : 0.0;
      if (s1 === "in_vehicle" && !pauseOrMapOcrStillVisible && (dynTruth === null || dynTruth.physSeatedInCar === true)) {
        continuousSeatedDriveSec = Math.min(600.0, continuousSeatedDriveSec + dt);
        globalThis.__FSM_CONTINUOUS_SEATED_DRIVE_SEC__ = continuousSeatedDriveSec;
      }
      if (s1 === "in_vehicle" && !pauseOrMapOcrStillVisible && egoCarVis && egoCarCov >= 0.35 && hasCurRedFrac && curRedFrac < 0.06 && evObj.egoOwnRedSuvRisk !== true) {
        boardedNonRedVehicleSec = Math.min(60.0, boardedNonRedVehicleSec + dt);
        globalThis.__BOARDED_NON_RED_CAR_SEC__ = boardedNonRedVehicleSec;
      }
      // FSM v234f (#3358/#3359 E386 c06 212m 35km/h False `own_red_suv_bailout_tri` Cure):
      // Reversing past red neighboring cars spiked `egoRedFrac=0.571` after 155s driving a white-and-red van
      // across the city (`personalCarVisible=false, personalCarDistNorm=1.0, gps=1.0`).
      // Suppress pixel-only `visualOnlyOwnRed` when verified sellable, continuously driven >15s in-vehicle,
      // OR `personalCarVisible===false && personalCarDistNorm>=0.90` with active GPS / cruising car proof.
      // Preserve explicit `傑森的`/`已經登記`/`個人載具` OCR AND fresh-steal <15s Brickell personal-car bailout 100%!
      const ocrOwnRaw = readOcrCombined(obs);
      const explicitOwnCarOcrNow = Boolean(
        !pauseOrMapOcrStillVisible &&
        /傑森的|露西婭的|jason'?s|lucia'?s|已登記|已經登記|個人載具|你的載具|personal\s+vehicle/i.test(ocrOwnRaw)
      );
      const visualOnlyOwnRed = Boolean(egoCls && egoCls.ownRedSuv && !egoCls.heavyWorkPrompt && !egoCls.unsellableCommercial);
      const liveConfirmedSellableCar = Boolean(confirmedStolenSedanInSeat || globalThis.__CONFIRMED_STOLEN_SEDAN_IN_SEAT__ === true);
      const liveVerifiedSellableOwnRed = Boolean(liveConfirmedSellableCar || globalThis.__FSM_VERIFIED_CAR_MAP_OK__ === true);
      const hasEgoVisFieldRed = Boolean(obs.traffic && typeof obs.traffic === "object" && obs.traffic.egoCarVisible !== undefined);
      const credibleRedEgoVis = !hasEgoVisFieldRed || (egoCarVis && egoCarCov >= 0.35);
      const rtRed = (obs.route && typeof obs.route === "object") ? obs.route : null;
      const personalCarFarOrAbsentRed = Boolean(
        rtRed &&
        rtRed.personalCarVisible === false &&
        Number.isFinite(Number(rtRed.personalCarDistNorm)) &&
        Number(rtRed.personalCarDistNorm) >= 0.90
      );
      const activeGpsOrFastDriveRed = Boolean(
        gpsConf >= 0.45 ||
        (rtRed && rtRed.active === true && (vehicleConfirmedDriven || hasMovedSinceEntry || (dynTruth !== null && dynTruth.physSpeedMps >= 5.0) || (hasMm && mmDiff >= 5.0))) ||
        (dynTruth !== null && dynTruth.physEngineActive === true && dynTruth.physSpeedMps >= 5.0)
      );
      const nonRedBleedSuppressed = Boolean(
        visualOnlyOwnRed && !explicitOwnCarOcrNow && (
          liveVerifiedSellableOwnRed ||
          continuousSeatedDriveSec > 15.0 ||
          (personalCarFarOrAbsentRed && activeGpsOrFastDriveRed) ||
          postMapMenuOwnRedSettleSec > 0 ||
          pauseOrMapOcrStillVisible ||
          !credibleRedEgoVis ||
          (boardedNonRedVehicleSec >= 0.80 && curRedFrac < 0.38)
        )
      );
      if (s1 === "in_vehicle" && (explicitOwnCarOcrNow || (visualOnlyOwnRed && !nonRedBleedSuppressed))) {
        ownRedBailStreakSec += dt;
        const needOwnRedSec = explicitOwnCarOcrNow ? 0.35 : (boardedNonRedVehicleSec >= 0.80 ? 1.50 : 0.45);
        if ((ownRedBailStreakSec + 1e-6) >= needOwnRedSec) {
          const ownRedActBase = {
            lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0,
            buttons: ["triangle"], stage: "door_prompt_triangle", tag: "pos:own_red_suv_bailout_tri",
          };
          if (explicitOwnCarOcrNow) ownRedActBase.explicitOwnCarOcr = true;
          const ownRedTriRes = yield* yieldBailoutTriWithVetoCheck(ownRedActBase, "5d", globalThis.__FSM_HFSM__, true);
          if (ownRedTriRes && ownRedTriRes.vetoed) {
            ownRedBailStreakSec = 0.0;
          } else {
            const bailTriSent = (ownRedTriRes && ownRedTriRes.sentTri) || 0;
            clearAllVehicleAndDeadEngineLatches();
            blacklistBailedOutCarSpatial(20.0, 5.5);
            globalThis.__FSM_RECENT_IN_VEHICLE_SEC__ = 0.0;
            resetMotionStates();
            return buildReturn("own_car_or_nonsedan_bailout", { ownCarProtected: true, alreadyPressedBailoutTri: bailTriSent >= 4, s1: "on_foot" });
          }
        }
      } else {
        ownRedBailStreakSec = 0.0;
      }

      // FSM v230s (#2693 P0 #1) + FSM v234h (#3422/#3424 E402 c05 6.17m/s Fire-Truck Color-Bleed False
      // `pos:unsellable_commercial_bailout_tri` Cure):
      // Separate EXPLICIT OCR commercial/heavy/police prompts (`heavyWorkPrompt || trailerDetachPrompt || policeVehicle`)
      // from VISUAL-ONLY commercial/yellow classification (`egoYellowHeavy` / `egoYellowFrac >= 0.18` / `pureGeoBoxTruck`):
      //   - Explicit OCR prompts ALWAYS bail cleanly (Iron Law #1 zero regression on forklifts/bulldozers/police/box trucks!).
      //   - Visual-only commercial/yellow bailout is suppressed whenever the vehicle already passed Pay 'n' Spray
      //     verification (`liveVerifiedSellableOwnRed`), has been continuously driven `> 15.0s`, has active GPS /
      //     fast cruising proof (`activeGpsOrFastCommercial`), or is in post-Map settle / Pause OCR / occluded!
      //   - Route `pos:unsellable_commercial_bailout_tri` through `yieldBailoutTriWithVetoCheck(..., true)` so a Global
      //     Exit Guard veto NEVER wipes latches or runs `own_car_or_nonsedan_walkaway` while cruising!
      const explicitUnsellableOcrNow = Boolean(egoCls && (egoCls.heavyWorkPrompt || egoCls.trailerDetachPrompt || egoCls.policeVehicle));
      const visualOnlyCommercialNow = Boolean(egoCls && egoCls.unsellableCommercial && !explicitUnsellableOcrNow);
      const activeGpsOrFastCommercial = Boolean(
        gpsConf >= 0.45 ||
        (dynTruth !== null && dynTruth.physEngineActive === true && (
          dynTruth.physSpeedMps >= 5.0 ||
          (rtRed && rtRed.active === true && (vehicleConfirmedDriven || hasMovedSinceEntry || (hasMm && mmDiff >= 5.0)))
        ))
      );
      const visualCommercialSuppressed = Boolean(
        visualOnlyCommercialNow && (
          liveVerifiedSellableOwnRed ||
          continuousSeatedDriveSec > 15.0 ||
          activeGpsOrFastCommercial ||
          postMapMenuOwnRedSettleSec > 0 ||
          pauseOrMapOcrStillVisible ||
          !credibleRedEgoVis
        )
      );
      const unsellableCommercialNow = Boolean(
        explicitUnsellableOcrNow ||
        (visualOnlyCommercialNow && !visualCommercialSuppressed)
      );
      if (s1 === "in_vehicle" && !pauseOrMapOcrStillVisible && unsellableCommercialNow) {
        commercialBailStreakSec += dt;
        if ((commercialBailStreakSec + 1e-6) >= 0.45) {
          const commActBase = {
            lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0,
            buttons: ["triangle"], stage: "door_prompt_triangle", tag: "pos:unsellable_commercial_bailout_tri",
          };
          if (explicitUnsellableOcrNow) commActBase.explicitCommercialOcr = true;
          const commTriRes = yield* yieldBailoutTriWithVetoCheck(commActBase, "5d", globalThis.__FSM_HFSM__, true);
          if (commTriRes && commTriRes.vetoed) {
            commercialBailStreakSec = 0.0;
          } else {
            const bailTriSent = (commTriRes && commTriRes.sentTri) || 0;
            clearAllVehicleAndDeadEngineLatches();
            blacklistBailedOutCarSpatial(20.0, 5.5);
            globalThis.__FSM_RECENT_IN_VEHICLE_SEC__ = 0.0;
            resetMotionStates();
            return buildReturn("own_car_or_nonsedan_bailout", { unsellableCommercial: true, alreadyPressedBailoutTri: bailTriSent >= 4, s1: "on_foot" });
          }
        }
      } else {
        commercialBailStreakSec = 0.0;
      }

      // FSM v234e (#3351/#3352 E385 c04[1540..1545] 50km/h `'LDLOMBIKE'` Billboard False `bicycle_dismount_tri` Cure):
      // 1) Require strict word-boundary match (`\bLOMB[I1L\/]KE\b`, NEVER substring `'LDLOMBIKE'` or `'BIKES'`!) & `!pauseOrMapOcrStillVisible`.
      // 2) Suppress roadside bicycle/storefront OCR whenever the current vehicle already passed Pay 'n' Spray
      //    sell verification (`liveConfirmedSellableCar || __FSM_VERIFIED_CAR_MAP_OK__`), is a visible car body
      //    (`egoCarVis && egoCarCov >= 0.35`), is cruising at car speed with live engine (`physEngineActive && spd >= 5.0`),
      //    or has active GPS route inside a car (`gpsConf >= 0.45 && egoCarVis && egoCarCov >= 0.25`).
      // 3) Route `pos:bicycle_dismount_tri` through `yieldBailoutTriWithVetoCheck` so Global Exit Guard veto
      //    NEVER wipes latches or runs `own_car_or_nonsedan_walkaway` while seated!
      const ocrNow = readOcrCombined(obs);
      const bikeWordOcrNow = Boolean(
        !pauseOrMapOcrStillVisible && (
          /\b(?:lomb[i1l\/]ke|iombine)\b/i.test(ocrNow) ||
          /腳踏車|自行車/.test(ocrNow)
        )
      );
      const verifiedSellableForBike = Boolean(
        liveConfirmedSellableCar ||
        globalThis.__FSM_VERIFIED_CAR_MAP_OK__ === true
      );
      const insideRealCarOrFastForBike = Boolean(
        verifiedSellableForBike ||
        (egoCarVis && egoCarCov >= 0.35) ||
        (dynTruth !== null && dynTruth.physEngineActive === true && dynTruth.physSpeedMps >= 5.0) ||
        (gpsConf >= 0.45 && egoCarVis && egoCarCov >= 0.25)
      );
      if (s1 === "in_vehicle" && bikeWordOcrNow && !insideRealCarOrFastForBike) {
        bicycleBailStreakSec += dt;
        if ((bicycleBailStreakSec + 1e-6) >= 0.40) {
          const bikeTriRes = yield* yieldBailoutTriWithVetoCheck(
            { lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0, buttons: ["triangle"], stage: "door_prompt_triangle", tag: "pos:bicycle_dismount_tri" },
            "5d",
            globalThis.__FSM_HFSM__
          );
          if (bikeTriRes && bikeTriRes.vetoed) {
            bicycleBailStreakSec = 0.0;
          } else {
            clearAllVehicleAndDeadEngineLatches();
            resetMotionStates();
            return buildReturn("bicycle_dismount_bailout", { unsellableBicycle: true, s1: "on_foot" });
          }
        }
      } else {
        bicycleBailStreakSec = 0.0;
      }

      // Wrecked-car frozen camera exit (strictly blocked while visibly seated moving OR before 1st reverse!)
      const k3NeedsHotwireNow = Boolean(ctx.flags && ctx.flags.k3NeedsHotwire && !obs.engineRunning);
      const blockWreckTri = Boolean(
        (effectivelySeated && egoCarVis && egoCarCov >= 0.45 && !k3NeedsHotwireNow && ((egoInfo.hasEgoField && egoInfo.egoSpeed >= 0.05) || (hasFlow && flowMag >= 0.004))) ||
        (effectivelySeated && egoCarVis && !k3NeedsHotwireNow && stuckReversesInSlice === 0)
      );
      if (!blockWreckTri && hasMm && mmDiff < 0.35 && motion < 0.50) {
        wreckedFrozenSec += dt;
        if ((wreckedFrozenSec + 1e-6) >= 8.0 && !wreckedTriTried) {
          wreckedTriTried = true;
          let wt = 0.0;
          while (wt < 0.35 && elapsed < durationSec) {
            yield { lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0, buttons: ["triangle"], stage: "door_prompt_triangle", tag: "pos:wrecked_car_tri_exit" };
            const wdt = stepDt(ctx.obs);
            wt += wdt;
            elapsed += wdt;
          }
          continue;
        }
        if ((wreckedFrozenSec + 1e-6) >= 14.0) {
          let wt = 0.0;
          while (wt < 0.35 && elapsed < durationSec) {
            yield { lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0, buttons: ["touchpad"], stage: "map_waypoint", tag: "pos:wrecked_car_touchpad_reset" };
            const wdt = stepDt(ctx.obs);
            wt += wdt;
            elapsed += wdt;
          }
          clearAllVehicleAndDeadEngineLatches();
          resetMotionStates();
          return buildReturn("wrecked_car_touchpad_reset", { wreckedEscaped: true });
        }
      } else if ((hasMm && mmDiff >= 1.2) || motion >= 1.0) {
        wreckedFrozenSec = 0.0;
        wreckedTriTried = false;
      }

      // =====================================================================
      // DUTY 4: Survival Interrupts (`pos:flooded_car_bailout_tri`, `swim_to_shore_sf`, `evade_police_sf`), K3 & Seat Switch
      // =====================================================================
      if (s1 === "in_vehicle" && effectivelySeated) {
        globalThis.__FSM_RECENT_IN_VEHICLE_SEC__ = 18.0;
      }
      if (
        enableSurvivalInterrupts &&
        !(dynTruth !== null && dynTruth.physInWater === false && !(/潛水|已遭淹沒|溺水/).test(readOcrCombined(obs))) &&
        S && typeof S.detectFloodedSubmergedCarNow === "function"
      ) {
        const floodResSup = S.detectFloodedSubmergedCarNow(obs, ctx, dt);
        if (floodResSup && floodResSup.triggered) {
          survivalInterrupts++;
          for (let fb = 0; fb < 4 && elapsed < durationSec; fb++) {
            const fObs = ctx.obs || {};
            if (fObs.s1 === "menu" || fObs.s1 === "map") break;
            yield {
              lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0,
              buttons: ["triangle"],
              stage: "door_prompt_triangle",
              tag: "pos:flooded_car_bailout_tri",
            };
            elapsed += stepDt(ctx.obs);
          }
          if (typeof S.markFloodedCarBailoutDone === "function") S.markFloodedCarBailoutDone();
          clearAllVehicleAndDeadEngineLatches();
          blacklistBailedOutCarSpatial(20.0, 5.5);
          resetMotionStates();
          if (typeof S.isInWaterNow === "function" && S.isInWaterNow(ctx.obs, ctx)) {
            const swResFl = yield* ctx.call("swim_to_shore_sf", Object.assign({ maxDurationSec: 18.0 }, c.swimToShore || {}));
            elapsed += (swResFl && Number(swResFl.elapsed)) ? Number(swResFl.elapsed) : dt;
          }
          return buildReturn("survival_recovery:flooded_car_bailout", { floodedCarBailed: true, s1: (ctx.obs && ctx.obs.s1) || "on_foot" });
        }
      }
      if (enableSurvivalInterrupts && isRealWaterForDriving(obs, bev)) {
        survivalInterrupts++;
        resetMotionStates();
        const swRes = yield* ctx.call("swim_to_shore_sf", Object.assign({ maxDurationSec: 18.0 }, c.swimToShore || {}));
        elapsed += (swRes && Number(swRes.elapsed)) ? Number(swRes.elapsed) : dt;
        clearAllVehicleAndDeadEngineLatches();
        return buildReturn("survival_recovery:swim_to_shore", { s1: (ctx.obs && ctx.obs.s1) || "on_foot" });
      }

      const surrenderGunpointNow = Boolean(
        detectSurrenderGunpointOcrV230(obs) ||
        (S && typeof S.detectSurrenderGunpointOcr === "function" && S.detectSurrenderGunpointOcr(obs))
      );
      const wantedNow = Boolean(
        obs.isWanted === true ||
        Number(obs.wantedLevel) > 0 ||
        (Array.isArray(obs.s1ActiveStates) && obs.s1ActiveStates.indexOf("is_wanted") >= 0) ||
        surrenderGunpointNow ||
        (S && typeof S.isWantedNow === "function" && S.isWantedNow(obs, ctx))
      );
      const wantedLvl = Math.max(wantedNow ? 1 : 0, Math.floor(readFinite(obs.wantedLevel, 0)));
      syncPoliceFlashLatches(ctx, obs, dt, wantedNow);
      const blueFlashLatched = (Number(globalThis.__INVEH_POLICE_BLUE_FLASH_SEC__) || 0) > 0;
      const hasPayNSprayRoute = Boolean(gpsActiveNow || liveDestInMinimap);

      if (enableSurvivalInterrupts) {
        if (wantedNow && effectivelySeated && hasPayNSprayRoute && wantedLvl <= 2) {
          const boxedNow = egoInfo.hasEgoField
            ? (egoInfo.egoSpeed < 0.04 && (!hasMm || mmDiff < 1.2))
            : (hasMm && mmDiff < 0.50);
          if (boxedNow) policeBoxedInSec += dt;
          else if ((egoInfo.hasEgoField && egoInfo.egoSpeed >= 0.08) || (hasMm && mmDiff >= 1.8)) policeBoxedInSec = 0.0;
        } else {
          policeBoxedInSec = 0.0;
        }
        if (blueFlashLatched && effectivelySeated && hasFlow && flowMag < 0.014 && (!egoInfo.hasEgoField || egoInfo.egoSpeed < 0.12)) {
          blueFlashBoxedSec += dt;
        } else if (!blueFlashLatched || (hasFlow && flowMag >= 0.025)) {
          blueFlashBoxedSec = 0.0;
        }
        let openRoadWanted = false;
        if (bev) {
          if (readFinite(bev.bestFwdClearM, 0) >= 3.5) openRoadWanted = true;
          else if (Array.isArray(bev.fwdArcClearM)) {
            for (let wi = 0; wi < bev.fwdArcClearM.length; wi++) {
              if (readFinite(bev.fwdArcClearM[wi], 0) >= 3.5) { openRoadWanted = true; break; }
            }
          }
        }
        const shopEvPreDuty4 = (C && typeof C.detectPayNSprayShopOcr === "function") ? C.detectPayNSprayShopOcr(obs) : null;
        const shopOpenDuty4 = Boolean(
          shopEvPreDuty4 &&
          (shopEvPreDuty4.shopOpen === true || shopEvPreDuty4.strongShopMenu === true || shopEvPreDuty4.sellConfirmModal === true) &&
          shopEvPreDuty4.policeBlocked !== true &&
          shopEvPreDuty4.pauseOrSettingsUi !== true
        );
        if (shopOpenDuty4 && (wantedNow || blueFlashBoxedSec >= 2.0)) {
          resetMotionStates();
          return buildReturn("state_changed:menu", {
            s1: "menu",
            shopOverlayDetected: true,
            nearPayNSprayDest: true,
          });
        }
        const policeBlockedDuty4 = Boolean(shopEvPreDuty4 && shopEvPreDuty4.policeBlocked === true);
        if (s1 === "loading" || s1 === "menu") {
          globalThis.__FSM_POLICE_BLOCKED_SHOP_SEC__ = 0.0;
        }
        const ocrDistDuty4Raw = (C && typeof C.parsePayNSprayDistanceMiles === "function") ? C.parsePayNSprayDistanceMiles(obs) : null;
        const ocrDistDuty4M = (typeof ocrDistDuty4Raw === "number" && Number.isFinite(ocrDistDuty4Raw))
          ? (ocrDistDuty4Raw * 1609.344)
          : (ocrDistDuty4Raw && Number.isFinite(Number(ocrDistDuty4Raw.miles)) ? (Number(ocrDistDuty4Raw.miles) * 1609.344) : null);
        const directDistDuty4M = (() => {
          if (ocrDistDuty4M !== null && ocrDistDuty4M > 0) return ocrDistDuty4M;
          const hs4 = (globalThis.__FSM_HUD_DIST_STATE__ && typeof globalThis.__FSM_HUD_DIST_STATE__ === "object") ? globalThis.__FSM_HUD_DIST_STATE__ : null;
          if (hs4 && Number.isFinite(Number(hs4.miles)) && Number(hs4.staleSec) <= 35.0) return Number(hs4.miles) * 1609.344;
          const c4 = [obs.hudDistM, obs.hudDestDistM, obs.gpsDistM, obs.destDistM, rt && rt.distM, rt && rt.distanceM];
          for (let i4 = 0; i4 < c4.length; i4++) {
            if (c4[i4] !== undefined && c4[i4] !== null && Number.isFinite(Number(c4[i4])) && Number(c4[i4]) > 0) return Number(c4[i4]);
          }
          return null;
        })();
        // FSM v235a Pillar 2c (Wanted-Near-Shop Divert) + FSM v235b Fix #1 (#3472 E413 c05 `278m` 18s Timeout
        // + `stayStealthOnRoute` Throttle-Cut-to-0.34 Suicide Cure):
        // On live GPU `obs.dynamicTruth` in an upright running car, NEVER let legacy `stayStealthOnRoute` suppress
        // `evade_police_sf` while actively wanted (slashing throttle `0.86 -> 0.34` into GPS parking-lot turns and
        // letting slow `5c-4` rocking preempt full-lock anti-box-in reverse jukes!), and renew `evade_police_sf`
        // continuously while wanted (`continueWhileWantedOnDynTruth: true`) until `!isWanted` or open shop menu!
        // Legacy pre-`dynamicTruth` tests (`dynTruth === null`) stay 100% untouched.
        const uprightRunningWantedDynV230 = Boolean(
          dynTruth !== null &&
          dynTruth.physSeatedInCar === true &&
          dynTruth.physEngineActive === true &&
          dynTruth.physFlipped !== true &&
          !shopOpenDuty4 &&
          (wantedNow || blueFlashLatched || policeBlockedDuty4)
        );
        const wantedNearShopDivertV230 = Boolean(
          uprightRunningWantedDynV230 &&
          (liveDestInMinimap || policeBlockedDuty4 || (directDistDuty4M !== null && directDistDuty4M <= 220.0))
        );
        const boxInBreakSec = (wantedNow && openRoadWanted) ? 1.5 : 2.0;
        const stayStealthOnRoute = Boolean(
          !uprightRunningWantedDynV230 &&
          !wantedNearShopDivertV230 &&
          !surrenderGunpointNow &&
          blueFlashBoxedSec < 2.0 &&
          effectivelySeated &&
          hasPayNSprayRoute &&
          wantedLvl <= 2 &&
          (policeBoxedInSec + 1e-6) < boxInBreakSec
        );
        if ((uprightRunningWantedDynV230 || wantedNearShopDivertV230 || surrenderGunpointNow || destHomingEvadeSuppressSec <= 0) && (wantedNow || blueFlashBoxedSec >= 2.0 || uprightRunningWantedDynV230 || wantedNearShopDivertV230) && !stayStealthOnRoute) {
          // FSM v232i (#2951 P2 #1C — E338 c04 Pay 'n' Spray Menu Priority Over INT-2):
          // NEVER launch `evade_police_sf` over a live Pay 'n' Spray shop menu — hand off immediately to `6b` `sell_car_menu`!
          const shopEvPreV230 = (C && typeof C.detectPayNSprayShopOcr === "function") ? C.detectPayNSprayShopOcr(obs) : null;
          if (
            shopEvPreV230 &&
            (shopEvPreV230.shopOpen === true || shopEvPreV230.strongShopMenu === true || shopEvPreV230.sellConfirmModal === true) &&
            shopEvPreV230.policeBlocked !== true &&
            shopEvPreV230.pauseOrSettingsUi !== true
          ) {
            resetMotionStates();
            return buildReturn("state_changed:menu", {
              s1: "menu",
              shopOverlayDetected: true,
              nearPayNSprayDest: true,
            });
          }
          blueFlashBoxedSec = 0.0;
          policeBoxedInSec = 0.0;
          survivalInterrupts++;
          resetMotionStates();
          // FSM v232t (#3124 E354 c10 f=1968..2085): Do NOT pass `causalVehicleLatch: true` into `evade_police_sf`
          // when Jason is ALREADY on foot and proven unseated (`physSeatedInCar===false && physEngineActive===false`
          // or post-5d bailout lockout active)!
          const postBailLockEvCall = Boolean(
            globalThis.__FSM_POST_BAILOUT_REBOARD_LOCKOUT__ &&
            globalThis.__FSM_POST_BAILOUT_REBOARD_LOCKOUT__.active === true
          );
          const unseatedOnFootEvCall = Boolean(
            s1 === "on_foot" && (
              postBailLockEvCall ||
              (dynTruth && dynTruth.physSeatedInCar === false && dynTruth.physEngineActive === false && dynTruth.physSpeedMps < 5.0 && obs.engineRunning !== true)
            )
          );
          const evRes = yield* ctx.call("evade_police_sf", Object.assign({
            maxDurationSec: 18.0,
            continueWhileWantedOnDynTruth: true,
            causalVehicleLatch: !unseatedOnFootEvCall && (causalVehicleLatched || s1 === "in_vehicle" || gpsActiveNow),
            preserveHighCenteredState: true,
          }, c.evadePolice || {}));
          elapsed += (evRes && Number(evRes.elapsed)) ? Number(evRes.elapsed) : dt;
          if (evRes && (evRes.reason === "paynspray_shop_menu_opened" || evRes.shopOverlayDetected === true)) {
            resetMotionStates();
            return buildReturn("state_changed:menu", {
              s1: "menu",
              shopOverlayDetected: true,
              nearPayNSprayDest: true,
            });
          }
          if (evRes && (evRes.reason === "anti_theft_trap_escaped" || evRes.antiTheftEscaped === true || evRes.reason === "vehicle_wedged_abandoned" || evRes.abandonedWedgedCar === true || evRes.reason === "overturned_car_escaped")) {
            clearAllVehicleAndDeadEngineLatches();
            return buildReturn(evRes.reason || "vehicle_wedged_abandoned", {
              s1: (ctx.obs && ctx.obs.s1) || "on_foot",
              antiTheftEscaped: Boolean(evRes.antiTheftEscaped),
              abandonedWedgedCar: Boolean(evRes.abandonedWedgedCar),
              overturnedEscaped: Boolean(evRes.overturnedEscaped),
            });
          }
          if (evRes && evRes.reason === "paynspray_dest_homing_handoff") destHomingEvadeSuppressSec = 10.0;
          if (evRes && evRes.reason === "wanted_cleared") globalThis.__FSM_POLICE_BLOCKED_SHOP_SEC__ = 0.0;
          if (evRes && evRes.inVehicle) {
            causalVehicleLatched = true;
            nonVehicleFrames = 0;
            nonVehicleSec = 0.0;
          }
          continue;
        }
      }

      if (exitOnK3 && k3NeedsHotwireNow) {
        sawK3 = true;
        resetMotionStates();
        return buildReturn("needs_hotwire", { needsHotwire: true });
      }

      // =====================================================================
      // DUTY 4B (FSM v230b): Unignited In-Cab (R) Hotwire Probe +
      // Optical-Flow-Immune `deadEngineStallSec` Detector (`E298 c02..c09` cure!)
      // =====================================================================
      const inCloseBayNoLockpick = Boolean(
        sinceCloseBaySec <= 25.0 ||
        (liveDestInMinimap && liveDestDistNorm <= 0.65)
      );
      const movingInVehHw = Boolean(
        hasMm
          ? (mmDiff >= 2.0)
          : (egoInfo.hasEgoField && egoInfo.egoSpeed >= 0.10)
      );
      const everMovedLatch = Boolean(
        vehicleConfirmedDriven ||
        hasMovedSinceEntry ||
        globalThis.__FSM_VEHICLE_EVER_MOVED__ === true
      );

      // (1) Direct `qteCls === 2` in-cab ignition ring trigger (`>= 0.25s`)
      const isQte2DeadEngineNow = Boolean(
        s1 === "in_vehicle" &&
        Number(obs.qteCls) === 2 &&
        !movingInVehHw &&
        (!egoInfo.hasEgoField || egoInfo.egoSpeed < 0.08 || (hasMm && mmDiff < 0.25))
      );
      if (isQte2DeadEngineNow) {
        qte2HoldSec += dt;
        if ((qte2HoldSec + 1e-6) >= 0.25 && exitOnK3) {
          sawK3 = true;
          qte2HoldSec = 0.0;
          resetMotionStates();
          return buildReturn("k3_needs_hotwire", {
            needsHotwire: true,
            qte2DirectHotwire: true,
            openHoodDeadEngine: true,
            zeroFlowDeadEngine: true,
          });
        }
      } else {
        qte2HoldSec = 0.0;
      }

      // FSM v234b (#3312 E377 c03/c05 exit-guard desync cure):
      // Yield up to 4 ticks of bailout `triangle`; if the centralized Global Exit Guard vetoes
      // (`bAct.exitGuardVetoed === true`) on tick 0 (or zero genuine `triangle` ticks are sent),
      // abort IMMEDIATELY so callers NEVER wipe vehicle latches, NEVER return `s1: "on_foot"`,
      // and NEVER run 6.0s of `abandon_stubborn_car_walk` while still seated in a running car!
      function* yieldBailoutTriWithVetoCheck(baseAct, hfsmCode, hfsmObj, ignoreDurationCap) {
        let sentTri = 0;
        let vetoedAny = false;
        for (let bi = 0; bi < 4 && (ignoreDurationCap === true || elapsed < durationSec); bi++) {
          const bAct = Object.assign({}, baseAct, {
            buttons: Array.isArray(baseAct.buttons) ? baseAct.buttons.slice() : ["triangle"],
          });
          if (hfsmCode && hfsmObj) hfsmObj.stamp(bAct, hfsmCode);
          yield bAct;
          elapsed += stepDt(ctx.obs);
          if (bAct.exitGuardVetoed === true) {
            vetoedAny = true;
            if (sentTri === 0) break;
          } else {
            sentTri++;
          }
        }
        return { vetoed: Boolean(vetoedAny && sentTri === 0), sentTri: sentTri, vetoedAny: vetoedAny };
      }

      // Helper for K6-clean dead-engine bailout (after >=2 failed ignitions or >=18.0s total zero-displacement stall)
      function* runDeadEngineBailout() {
        // FSM v233c (#3221) + FSM v233g (#3268 E371 P0): Universal belt-and-suspenders anti-suicide guard —
        // NEVER press `△` on a running/moving car OR while minimap is actively translating (`mm >= 3.0`)!
        const oDeadChk = ctx.obs || obs;
        const dtDeadChk = (oDeadChk && oDeadChk.dynamicTruth && typeof oDeadChk.dynamicTruth === "object")
          ? oDeadChk.dynamicTruth
          : dynTruth;
        const hasMmDeadChk = Boolean(oDeadChk && oDeadChk.minimapDiff !== undefined && oDeadChk.minimapDiff !== null && Number.isFinite(Number(oDeadChk.minimapDiff)));
        if (
          dtDeadChk !== null &&
          dtDeadChk.physFlipped !== true && (
            dtDeadChk.physEngineActive === true ||
            dtDeadChk.physMoving === true ||
            Number(dtDeadChk.physSpeedMps || 0) >= 1.5 ||
            (hasMmDeadChk && Number(oDeadChk.minimapDiff) >= 3.0)
          )
        ) {
          return buildReturn("slice_complete", { deadEngineBailoutVetoedRunning: true });
        }
        const deadTriRes = yield* yieldBailoutTriWithVetoCheck(
          { lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0, buttons: ["triangle"], stage: "door_prompt_triangle", tag: "pos:dead_engine_bailout_tri" },
          null,
          null
        );
        if (deadTriRes && deadTriRes.vetoed) {
          return buildReturn("slice_complete", { deadEngineBailoutVetoedRunning: true, exitGuardVetoed: true });
        }
        clearAllVehicleAndDeadEngineLatches();
        blacklistBailedOutCarSpatial(20.0, 5.5);
        resetMotionStates();
        return buildReturn("dead_engine_bailout", { deadEngineBailout: true, s1: "on_foot" });
      }

      // (2) In-Cab (R) Hotwire Ring Visual Probe (only before vehicle has physically moved!)
      if (
        s1 === "in_vehicle" &&
        !everMovedLatch &&
        !wantedNow &&
        !blueFlashLatched &&
        !movingInVehHw &&
        !inCloseBayNoLockpick &&
        !(isQte2DeadEngineNow && exitOnK3) &&
        hotwireRingProbeCooldownSec <= 0 &&
        typeof globalThis.HOTWIRE_HIGHROOF_R_RING_SIG === "object"
      ) {
        if (detectInCabHotwireRingDuringDrive(ctx, obs)) {
          hotwireRingConfirmStreak++;
          if (hotwireRingConfirmStreak >= 2 || Number(obs.qteCls) === 2) {
            hotwireRingConfirmStreak = 0;
            const priorAttempts = Math.max(
              Number(globalThis.__V230_DEAD_ENGINE_IGN_ATTEMPTS__) || 0,
              Number(globalThis.__DEAD_STOPPED_LOCKPICK_STREAK__) || 0
            );
            const totalDeadSec = Number(globalThis.__V230_DEAD_ENGINE_TOTAL_SEC__) || 0.0;
            if ((priorAttempts >= 2 || totalDeadSec >= 18.0) && hasMm && mmDiff < 0.25) {
              return yield* runDeadEngineBailout();
            }
            globalThis.__V230_DEAD_ENGINE_IGN_ATTEMPTS__ = priorAttempts + 1;
            globalThis.__DEAD_STOPPED_LOCKPICK_STREAK__ = priorAttempts + 1;
            deadEngineStallSec = 0.0;
            resetMotionStates();
            const hwRes = yield* ctx.call("qte_lockpick", {
              isIgnitionAttempt: true,
              exitOnInVehicle: false,
              allowBlindIgnitionSweep: false,
              falseRingMotionThresh: 20.0,
              falseRingAbortSec: 0.25,
              waitRingTimeoutSec: 0.45,
              timeoutSec: 12.0,
            });
            causalVehicleLatched = true;
            hotwireRingProbeCooldownSec = (hwRes && hwRes.ok) ? 3.5 : 2.0;
            elapsed += (hwRes && Number(hwRes.elapsed)) ? Number(hwRes.elapsed) : dt;
            if (!(hwRes && hwRes.ok) && exitOnK3) {
              sawK3 = true;
              return buildReturn("k3_needs_hotwire", {
                needsHotwire: true,
                hotwireRingFailed: true,
                openHoodDeadEngine: false,
                zeroFlowDeadEngine: true,
              });
            }
            continue;
          }
        } else {
          hotwireRingConfirmStreak = 0;
          hotwireRingProbeCooldownSec = 0.60;
        }
      }

      // FSM v231 (#2771 + #2780 P1 #3 — Tier-2 GPU V3DynamicTruth Dead-Engine Authority, GPU > ML):
      // Trust `dynTruth.physEngineActive` & `dynTruth.physDeadEngineSec >= 4.5` even when raw ML `obs.engineRunning === true`!
      // Bounded <= 2 ignition attempts -> 3rd triggers 4x K6 triangle `dead_engine_bailout`.
      // Post-ignition rollout grace (#2780 P1 #3): once >= 1 ignition attempt has run in this car, ALWAYS press
      // forward `r2 >= 0.20` for >= 2.5s in the new slice (`sliceGpuDeadPushSec >= 2.5`) before re-triggering,
      // so a freshly started car has time to roll >= 0.35s and latch `physEngineActive = true` instead of
      // re-triggering on tick 0 while Swift's `physDeadEngineSec` decays slowly (`-0.5*dt`)!
      if (dynTruth !== null) {
        if (dynTruth.physMoving === true || dynTruth.physEngineActive === true) {
          sliceGpuDeadPushSec = 0.0;
        } else if (dynTruth.physSeatedInCar === true && prevFwdR2 >= 0.20) {
          sliceGpuDeadPushSec += dt;
        }
      }
      const gpuDeadAttPrior = Math.max(
        Number(globalThis.__V230_FAST_DEAD_ENGINE_ATTEMPTS__) || 0,
        Number(globalThis.__V230_DEAD_ENGINE_IGN_ATTEMPTS__) || 0
      );
      const gpuDeadSlicePushReady = Boolean(
        gpuDeadAttPrior === 0 || (sliceGpuDeadPushSec + 1e-6) >= 2.5
      );
      const gpuDeadCloseBayVeto = Boolean(
        inCloseBayNoLockpick && (everMovedLatch || (liveDestInMinimap && liveDestDistNorm <= 0.25))
      );
      // FSM v232m (#3065/#3066 E347 c03/c04 Low-Barrier Nose-Wedge Wall-Pin Recovery):
      // When a running SUV/sedan is nose-wedged against a low yellow Jersey barrier or bumper (`bestFwdClearM >= 2.5m`,
      // `l5ContactLocked=false`), `V3DynamicTruth` keeps `physEngineActive=false` & counts `physDeadEngineSec -> 4.5s`
      // even though `audio.engineRpm >= 0.38` is roaring under throttle (`r2 >= 0.25`) with an open rear (`bestRevClearM >= 1.2m`).
      // Hold off false `k3_needs_hotwire` (strictly bounded <= 2.0s veto + single 1.50s reverse probe) so `5c-4` can back
      // cleanly off the barrier; if reverse yields 0 motion, `lowBarrierRevConfirmedDead = true` hands straight back to `k3`!
      const audPinPre = (obs.audio && typeof obs.audio === "object") ? obs.audio : null;
      const hasAudRpmPre = Boolean(audPinPre && audPinPre.engineRpm !== undefined && audPinPre.engineRpm !== null && Number.isFinite(Number(audPinPre.engineRpm)));
      const audRpmPre = hasAudRpmPre ? Number(audPinPre.engineRpm) : 0.0;
      const bevRevClearPre = (bev && Number.isFinite(Number(bev.bestRevClearM))) ? Number(bev.bestRevClearM) : 4.0;
      if (
        dynTruth !== null &&
        dynTruth.physSeatedInCar === true &&
        dynTruth.physEngineActive === false &&
        !stuckRouter.lowBarrierRevConfirmedDead &&
        !stuckRouter.lowBarrierConfirmedRunning &&
        !stuckRouter.lowBarrierUnconfirmedProbeActive &&
        (dynTruth.physDeadEngineSec + 1e-6) >= 4.5 &&
        hasAudRpmPre &&
        audRpmPre >= 0.38 &&
        (bevRevClearPre >= 1.2 || dynTruth.physBestRevDir !== 0)
      ) {
        stuckRouter.lowBarrierDeadVetoSec += dt;
      } else if (dynTruth === null || dynTruth.physEngineActive === true || dynTruth.physMoving === true) {
        stuckRouter.lowBarrierDeadVetoSec = 0.0;
      }
      const lowBarrierRearOpenPre = Boolean(dynTruth !== null && (bevRevClearPre >= 1.2 || dynTruth.physBestRevDir !== 0));
      // FSM v233f (#3255 E369 c04 `$5,720 絕品 瑞巴拉 GTS` concrete-wall nose-pin & 5a dead-engine cure):
      // (1) If `qte_lockpick` just proved `(R)` spun the 3D camera (`__V233F_CAM_SPUN_REVERSE_PROBE__ === true`) OR
      //     BEV reports `wallPinZeroMotion === true` under forward throttle (`deadSec >= 3.0`) on a quiet luxury SUV
      //     with wide-open rear (`lowBarrierRearOpenPre`), launch MAX 1× bounded `5c-4` straight-back reverse probe
      //     (`lowBarrierUnconfirmedProbeActive = true`, `1.65s`, `|lx|<=0.15`, `l2=0.50`, `r2=0`) BEFORE bailing out!
      //     If reverse moves, car backs off the wall & drives away; if 0 motion, `lowBarrierRevConfirmedDead = true`
      //     hands straight back to `k3` / bailout (0 livelock!).
      const camSpunRevProbePre = Boolean(globalThis.__V233F_CAM_SPUN_REVERSE_PROBE__ === true);
      const wallPinZeroMotPre = Boolean(bev && bev.wallPinZeroMotion === true);
      if (
        dynTruth !== null &&
        dynTruth.physSeatedInCar === true &&
        dynTruth.physEngineActive === false &&
        dynTruth.physMoving !== true &&
        dynTruth.physSpeedMps < 0.5 &&
        !wantedNow &&
        !blueFlashLatched &&
        !gpuDeadCloseBayVeto &&
        !stuckRouter.quietNosePinRevProbed &&
        !stuckRouter.lowBarrierRevConfirmedDead &&
        !stuckRouter.lowBarrierUnconfirmedProbeActive &&
        stuckRouter.activePlaybook === null &&
        boldRevLeftSec <= 0 &&
        boldTurnoutLeftSec <= 0 &&
        lowBarrierRearOpenPre && (
          camSpunRevProbePre ||
          (wallPinZeroMotPre && prevFwdR2 >= 0.20 && (dynTruth.physDeadEngineSec + 1e-6) >= 3.0)
        )
      ) {
        globalThis.__V233F_CAM_SPUN_REVERSE_PROBE__ = false;
        stuckRouter.quietNosePinRevProbed = true;
        stuckRouter.lowBarrierUnconfirmedProbeActive = true;
        stuckRouter.lowBarrierProbeSawMotion = false;
        stuckRouter.lowBarrierProbeFlowSec = 0.0;
        stuckRouter.activePlaybook = "5c-4";
        stuckRouter.playbookElapsedSec = 0.0;
        stuckRouter.playbookDispM = 0.0;
        stuckRouter.playbookDir = dynTruth.physBestRevDir !== 0 ? dynTruth.physBestRevDir : 1;
        boldRevDir = stuckRouter.playbookDir;
        boldRevSteerMag = 0.15;
        boldRevLeftSec = 1.65;
        boldTurnoutLeftSec = 0.0;
        stuckRouter.playbookDurSec = 1.65;
        stuckRouter.slice5aQuietDeadSec = 0.0;
      } else if (
        camSpunRevProbePre && (
          dynTruth === null ||
          dynTruth.physEngineActive === true ||
          stuckRouter.quietNosePinRevProbed ||
          (elapsed >= 1.0 && dynTruth.physMoving === true && dynTruth.physSpeedMps >= 1.5) ||
          elapsed >= 3.0
        )
      ) {
        globalThis.__V233F_CAM_SPUN_REVERSE_PROBE__ = false;
      }
      // (2) Fast `5a` dead-engine `k3_needs_hotwire`: on a genuinely quiet unignited car (`gpuDeadAttPrior === 0`,
      //     `!l5`, `!wallPinZeroMotion`, `!hasAudRpm || rpm < 0.15`) applying steady forward throttle (`r2 >= 0.30`)
      //     for `>= 2.20s` with `dSeat && !dEng && !dMv && spd < 0.25 && mm < 0.5`, route to `k3_needs_hotwire`
      //     without waiting `4.5..15s` (preserving running traffic stops `dEng=true`, `l5=true` wall pins, & Gate #84!).
      const l5ContactPre = Boolean(bev && bev.l5ContactLocked === true);
      if (
        dynTruth !== null &&
        dynTruth.physSeatedInCar === true &&
        dynTruth.physEngineActive === false &&
        dynTruth.physMoving !== true &&
        dynTruth.physSpeedMps < 0.25 &&
        !wantedNow &&
        !blueFlashLatched &&
        !gpuDeadCloseBayVeto &&
        !l5ContactPre &&
        !wallPinZeroMotPre &&
        stuckRouter.activePlaybook === null &&
        boldRevLeftSec <= 0 &&
        boldTurnoutLeftSec <= 0 &&
        gpuDeadAttPrior === 0 &&
        prevFwdR2 >= 0.30 &&
        (!hasMm || mmDiff < 0.5) &&
        (!hasAudRpmPre || audRpmPre < 0.15)
      ) {
        stuckRouter.slice5aQuietDeadSec = (Number(stuckRouter.slice5aQuietDeadSec) || 0.0) + dt;
        if ((stuckRouter.slice5aQuietDeadSec + 1e-6) >= 2.20 && exitOnK3) {
          stuckRouter.slice5aQuietDeadSec = 0.0;
          globalThis.__V230_NEVER_MOVED_DEAD_SEC__ = 0.0;
          fastDeadEngineZeroFlowSec = 0.0;
          deadEngineStallSec = 0.0;
          sliceGpuDeadPushSec = 0.0;
          globalThis.__V230_FAST_DEAD_ENGINE_ATTEMPTS__ = gpuDeadAttPrior + 1;
          sawK3 = true;
          resetMotionStates();
          return buildReturn("k3_needs_hotwire", {
            needsHotwire: true,
            engineNotRunningNeedHotwire: true,
            fastDeadEngineHotwire: true,
            gpuDeadEngineTruth: true,
            openHoodDeadEngine: false,
            zeroFlowDeadEngine: true,
            fast5aDeadEngineK3: true,
          });
        }
      } else {
        stuckRouter.slice5aQuietDeadSec = 0.0;
      }
      // FSM v235o (E429 c04–c08 7.5-min unignited Escalade `(R)` ring on roof with false `physEngineActive=true` cure!):
      // When a car is genuinely unignited with `(R)` ring visible, Swift `physEngineActive` can falsely latch `true`
      // and leaf/minimap jitter can keep `mmDiff = 1.6..6.0`, blocking both `slice5aQuietDeadSec` and `5d` bailout
      // forever while `physSpeedMps=0` and `flowMagMean=0.001..0.004`! If seated, non-wanted, outside bay homing,
      // pushing `r2`/`l2 >= 0.25` with `physMoving !== true && physSpeedMps < 0.20 && hasFlow && flowMag < 0.007`
      // accumulates >= 18.0s (resilient to 1-frame noise spikes, cleared only by real driving `spd>=1.5 && flow>=0.012`),
      // trigger MAX 1× `k3_needs_hotwire` so `qte_lockpick` solves the `(R)` ignition ring and drives away!
      const revOpenV235o = Boolean(
        !bev ||
        !Array.isArray(bev.revArcClearM) ||
        bev.revArcClearM.length < 3 ||
        Math.max(Number(bev.revArcClearM[0]) || 0, Number(bev.revArcClearM[1]) || 0, Number(bev.revArcClearM[2]) || 0) >= 1.5
      );
      if (
        dynTruth !== null &&
        dynTruth.physSeatedInCar === true &&
        !wantedNow &&
        !blueFlashLatched &&
        !gpuDeadCloseBayVeto &&
        !l5ContactPre &&
        revOpenV235o &&
        (!hasAudRpmPre || audRpmPre < 0.25) &&
        s1 !== "menu" && s1 !== "map" && s1 !== "loading" && s1 !== "cutscene"
      ) {
        if (
          dynTruth.physMoving !== true &&
          dynTruth.physSpeedMps < 0.20 &&
          hasFlow && flowMag < 0.007 &&
          (prevFwdR2 >= 0.25 || prevRevL2 >= 0.25)
        ) {
          stuckRouter.falseEngActiveDeadSec = (Number(stuckRouter.falseEngActiveDeadSec) || 0.0) + dt;
          if (
            (stuckRouter.falseEngActiveDeadSec + 1e-6) >= 18.0 &&
            !(Number(stuckRouter.falseEngActiveK3Tried) >= 1) &&
            exitOnK3
          ) {
            stuckRouter.falseEngActiveK3Tried = 1;
            stuckRouter.falseEngActiveDeadSec = 0.0;
            sawK3 = true;
            resetMotionStates();
            return buildReturn("k3_needs_hotwire", {
              needsHotwire: true,
              engineNotRunningNeedHotwire: true,
              fastDeadEngineHotwire: true,
              falseEngActiveDeadFlowK3: true,
              openHoodDeadEngine: false,
              zeroFlowDeadEngine: true,
            });
          }
        } else if (dynTruth.physMoving === true && dynTruth.physSpeedMps >= 1.5 && (!hasFlow || flowMag >= 0.012)) {
          stuckRouter.falseEngActiveDeadSec = Math.max(0.0, (Number(stuckRouter.falseEngActiveDeadSec) || 0.0) - dt * 6.0);
        }
      } else {
        stuckRouter.falseEngActiveDeadSec = 0.0;
      }
      const gpuDeadLowBarrierVeto = Boolean(
        dynTruth !== null &&
        !stuckRouter.lowBarrierRevConfirmedDead && (
          (stuckRouter.lowBarrierConfirmedRunning === true && (lowBarrierRearOpenPre || (hasAudRpmPre && audRpmPre >= 0.38))) ||
          stuckRouter.lowBarrierUnconfirmedProbeActive === true ||
          stuckRouter.activePlaybook !== null ||
          boldRevLeftSec > 0 ||
          boldTurnoutLeftSec > 0 ||
          (
            hasAudRpmPre &&
            audRpmPre >= 0.38 &&
            lowBarrierRearOpenPre &&
            (stuckRouter.lowBarrierDeadVetoSec + 1e-6) <= 2.0
          )
        )
      );
      if (
        dynTruth !== null &&
        dynTruth.physSeatedInCar === true &&
        dynTruth.physEngineActive === false &&
        !wantedNow &&
        !blueFlashLatched &&
        !gpuDeadCloseBayVeto &&
        !gpuDeadLowBarrierVeto &&
        (dynTruth.physDeadEngineSec + 1e-6) >= 4.5 &&
        gpuDeadSlicePushReady &&
        exitOnK3
      ) {
        globalThis.__V230_NEVER_MOVED_DEAD_SEC__ = 0.0;
        fastDeadEngineZeroFlowSec = 0.0;
        deadEngineStallSec = 0.0;
        sliceGpuDeadPushSec = 0.0;
        if (gpuDeadAttPrior >= 2) {
          return yield* runDeadEngineBailout();
        }
        globalThis.__V230_FAST_DEAD_ENGINE_ATTEMPTS__ = gpuDeadAttPrior + 1;
        sawK3 = true;
        resetMotionStates();
        return buildReturn("k3_needs_hotwire", {
          needsHotwire: true,
          engineNotRunningNeedHotwire: true,
          fastDeadEngineHotwire: true,
          gpuDeadEngineTruth: true,
          openHoodDeadEngine: false,
          zeroFlowDeadEngine: true,
        });
      }

      // (3) Optical-Flow-Immune `deadEngineStallSec` Detector (`E298 c02..c09` + `FSM v230f` `E302 c03` `0.10 mi`
      // silent-RPM `audio.engineRpm <= 0.03` cure + `FSM v230h.4` `E310 c01` 48s immobile `r2=0.16..0.19` open-road sit cure!):
      // Strictly NEVER triggers on already-driven running-engine pole-pinned cars (`bfc < 5.0` / `fs >= 0.20`, Gates 20/25/34/38)
      // or open-rear wheel-stop snags (`bestRevClearM >= 2.0` before 2 wheel-stop reverses, Gate 44B!),
      // while catching BOTH dead-silent engines (`r2 >= 0.14`) AND open-road (`bfc >= 5.0, fs < 0.20`) completely
      // immobilized passenger-seat / own-SUV sits (`r2 >= 0.14`, `mmDiff < 0.30`, `flow < 0.006`, `rev < 2.0` or `>=2` rev tries) within `<= 7.0s`!
      const audDeadNow = obs.audio && typeof obs.audio === "object" ? obs.audio : null;
      const hasAudioRpmDead = Boolean(audDeadNow && audDeadNow.engineRpm !== undefined && audDeadNow.engineRpm !== null && Number.isFinite(Number(audDeadNow.engineRpm)));
      const audioEngineSilentOff = Boolean(hasAudioRpmDead && Number(audDeadNow.engineRpm) <= 0.06);
      const engineExplicitOff = Boolean(obs.engineRunning === false || obs.engineRunning === undefined || obs.engineRunning === null);
      const activePedalCmd = Boolean(prevFwdR2 >= 0.14 || prevRevL2 >= 0.20);
      const silentRpmDeadEngineNow = Boolean(audioEngineSilentOff && activePedalCmd && obs.engineRunning !== true);
      const ambientRpmUnmovedEligible = Boolean(
        obs.engineRunning === true &&
        !everMovedLatch &&
        (!hasFlow || flowMag < 0.008) &&
        activePedalCmd
      );
      const bevBfcDead = bev ? readFinite(bev.bestFwdClearM, 0.0) : 0.0;
      const bevFsDead = bev ? readFinite(bev.frontStaticMax, 1.0) : 1.0;
      const bevRevDead = bev ? readFinite(bev.bestRevClearM, 99.0) : 99.0;
      // FSM v230q (#2673 P0 #2) + FSM v230v (#2725 P0 #2 — E323 c02 `$4,275 亞班尼 V-STR` `mm=0.16..0.33` shimmer cure!):
      // Relax `mmDiff < 0.05` -> `< 0.50` when `flowMag < 0.0035 && motion < 0.50` (and `!hasAudioRpmDead || rpm < 0.08`,
      // strictly disjoint from `E302 c07` wheel-stop `rpm >= 0.093, flw=0.0066, mot=0.73`!) while keeping `silentRpmDeadEngineNow`
      // routing through `deadEngineEligible -> qte_lockpick(allowBlindIgnitionSweep:true)` (preserving Gate #44A `c03LockpickCalled`)!
      const fastDeadZeroOrShimmerNow = Boolean(
        (hasMm && mmDiff < 0.05 && hasFlow && flowMag < 0.004 && motion < 0.30) ||
        (hasMm && mmDiff < 0.50 && hasFlow && flowMag < 0.0035 && motion < 0.50 && (!hasAudioRpmDead || Number(audDeadNow.engineRpm) < 0.08))
      );
      const fastDeadEngineZeroFlowNow = Boolean(
        dynTruth === null &&
        s1 === "in_vehicle" &&
        !wantedNow &&
        !blueFlashLatched &&
        !inCloseBayNoLockpick &&
        !silentRpmDeadEngineNow &&
        prevFwdR2 >= 0.20 &&
        bev &&
        bevBfcDead >= 4.0 &&
        bevFsDead < 0.25 &&
        bev.cmdArcBlocked !== true &&
        fastDeadZeroOrShimmerNow &&
        (obs.engineRunning !== true || !everMovedLatch || (hasAudioRpmDead && Number(audDeadNow.engineRpm) < 0.45))
      );
      if ((hasMm && mmDiff >= 1.2) || (hasFlow && flowMag >= 0.012)) {
        fastDeadEngineZeroFlowSec = 0.0;
      } else if (fastDeadEngineZeroFlowNow) {
        fastDeadEngineZeroFlowSec += dt;
        if ((fastDeadEngineZeroFlowSec + 1e-6) >= 4.0 && exitOnK3) {
          const fastAttempts = Number(globalThis.__V230_FAST_DEAD_ENGINE_ATTEMPTS__) || 0;
          fastDeadEngineZeroFlowSec = 0.0;
          deadEngineStallSec = 0.0;
          if (fastAttempts >= 2) {
            return yield* runDeadEngineBailout();
          }
          globalThis.__V230_FAST_DEAD_ENGINE_ATTEMPTS__ = fastAttempts + 1;
          sawK3 = true;
          resetMotionStates();
          return buildReturn("k3_needs_hotwire", {
            needsHotwire: true,
            engineNotRunningNeedHotwire: true,
            fastDeadEngineHotwire: true,
            openHoodDeadEngine: false,
            zeroFlowDeadEngine: true,
          });
        }
      } else {
        fastDeadEngineZeroFlowSec = Math.max(0.0, fastDeadEngineZeroFlowSec - dt * 1.5);
      }

      // FSM v230w (#2734 P0 #1a) + FSM v230y (#2756 P0 #1a — E326 c02 zero-motion reverse starvation cure!):
      // When a newly boarded car has NEVER physically moved (`!everMovedLatch`), commanding forward throttle
      // (`prevFwdR2 >= 0.20` on open corridor) OR zero-motion reverse (`prevRevL2 >= 0.20 && mm < 0.35 && flow < 0.0072`)
      // accumulates in persistent `globalThis.__V230_NEVER_MOVED_DEAD_SEC__` (NEVER starved by `r2 <-> l2` reverse chops
      // or reset by Pause/Map opens or R3 rear-peek `mm` spikes!) and triggers `k3_needs_hotwire` (`fastDeadEngineHotwire: true`,
      // enabling `allowBlindIgnitionSweep: true`) at `>= 6.0s` — bounded `<= 2` attempts per unmoved car -> 3rd triggers
      // `4x K6 triangle` `pos:dead_engine_bailout_tri`! Strictly inactive once `everMovedLatch === true`!
      const neverMovedFwdZeroMotionNow = Boolean(
        prevFwdR2 >= 0.20 &&
        bev &&
        bevBfcDead >= 3.0 &&
        bevFsDead < 0.25 &&
        bev.cmdArcBlocked !== true &&
        hasMm && mmDiff < 1.2 &&
        hasFlow && flowMag < 0.0072
      );
      const neverMovedRevZeroMotionNow = Boolean(
        prevRevL2 >= 0.20 &&
        hasMm && mmDiff < 0.35 &&
        hasFlow && flowMag < 0.0072
      );
      const neverMovedTreeShimmerDeadNow = Boolean(
        dynTruth === null &&
        s1 === "in_vehicle" &&
        !everMovedLatch &&
        !wantedNow &&
        !blueFlashLatched &&
        !inCloseBayNoLockpick &&
        (neverMovedFwdZeroMotionNow || neverMovedRevZeroMotionNow)
      );
      if (everMovedLatch || (!suppressCamFlipMoveNow && hasMm && mmDiff >= 3.0 && (!hasFlow || flowMag >= 0.012))) {
        globalThis.__V230_NEVER_MOVED_DEAD_SEC__ = 0.0;
        if (everMovedLatch) globalThis.__FSM_MAP_CHECKED_UNMOVED_CAR__ = false;
      } else if (neverMovedTreeShimmerDeadNow) {
        const nextNeverMovedDeadSec = readFinite(globalThis.__V230_NEVER_MOVED_DEAD_SEC__, 0.0) + dt;
        globalThis.__V230_NEVER_MOVED_DEAD_SEC__ = nextNeverMovedDeadSec;
        if ((nextNeverMovedDeadSec + 1e-6) >= 6.0 && exitOnK3) {
          const fastAttemptsNm = Math.max(
            Number(globalThis.__V230_FAST_DEAD_ENGINE_ATTEMPTS__) || 0,
            Number(globalThis.__V230_DEAD_ENGINE_IGN_ATTEMPTS__) || 0
          );
          globalThis.__V230_NEVER_MOVED_DEAD_SEC__ = 0.0;
          fastDeadEngineZeroFlowSec = 0.0;
          deadEngineStallSec = 0.0;
          if (fastAttemptsNm >= 2) {
            return yield* runDeadEngineBailout();
          }
          globalThis.__V230_FAST_DEAD_ENGINE_ATTEMPTS__ = fastAttemptsNm + 1;
          sawK3 = true;
          resetMotionStates();
          return buildReturn("k3_needs_hotwire", {
            needsHotwire: true,
            engineNotRunningNeedHotwire: true,
            fastDeadEngineHotwire: true,
            neverMovedTreeShimmerDeadEngine: true,
            openHoodDeadEngine: false,
            zeroFlowDeadEngine: true,
          });
        }
      } else if (s1 === "in_vehicle" && !isRealMenuNow) {
        globalThis.__V230_NEVER_MOVED_DEAD_SEC__ = Math.max(0.0, readFinite(globalThis.__V230_NEVER_MOVED_DEAD_SEC__, 0.0) - dt * 0.5);
      }

      const openRoadImmobileSitEligible = Boolean(
        s1 === "in_vehicle" &&
        !wantedNow &&
        !blueFlashLatched &&
        !inCloseBayNoLockpick &&
        prevFwdR2 >= 0.14 &&
        bev &&
        bevBfcDead >= 5.0 &&
        bevFsDead < 0.20 &&
        hasMm && mmDiff < 0.55 &&
        (!hasFlow || flowMag < 0.006) &&
        (bevRevDead < 2.0 || wheelStopRevAttempts >= 2)
      );
      const deadEngineEligible = Boolean(
        dynTruth === null &&
        s1 === "in_vehicle" &&
        hasMm &&
        mmDiff < (openRoadImmobileSitEligible ? 0.55 : (silentRpmDeadEngineNow ? 0.50 : 0.25)) &&
        !wantedNow &&
        !blueFlashLatched && (
          (silentRpmDeadEngineNow && (mmDiff < 0.25 || !hasFlow || flowMag < 0.0045)) ||
          openRoadImmobileSitEligible || (
            !inCloseBayNoLockpick && (
              (engineExplicitOff && (activePedalCmd || !everMovedLatch) && (!everMovedLatch || obs.engineRunning === false)) ||
              ambientRpmUnmovedEligible
            )
          )
        )
      );
      if (hasMm && mmDiff >= 1.5) {
        deadEngineStallSec = 0.0;
      } else if (deadEngineEligible) {
        deadEngineStallSec += dt;
        const nextTotalDeadSec = (Number(globalThis.__V230_DEAD_ENGINE_TOTAL_SEC__) || 0.0) + dt;
        globalThis.__V230_DEAD_ENGINE_TOTAL_SEC__ = nextTotalDeadSec;
        const deadThreshSec = silentRpmDeadEngineNow
          ? 4.0
          : (engineExplicitOff ? 4.5 : (openRoadImmobileSitEligible ? 5.5 : 7.5));
        if ((deadEngineStallSec + 1e-6) >= deadThreshSec) {
          const attemptsNow = Math.max(
            Number(globalThis.__V230_DEAD_ENGINE_IGN_ATTEMPTS__) || 0,
            Number(globalThis.__DEAD_STOPPED_LOCKPICK_STREAK__) || 0
          );
          const directImmobileBailout = Boolean(
            openRoadImmobileSitEligible &&
            obs.engineRunning === true &&
            !audioEngineSilentOff &&
            Number(obs.qteCls) !== 2
          );
          if (directImmobileBailout || attemptsNow >= 2 || (nextTotalDeadSec + 1e-6) >= 18.0) {
            return yield* runDeadEngineBailout();
          }
          globalThis.__V230_DEAD_ENGINE_IGN_ATTEMPTS__ = attemptsNow + 1;
          globalThis.__DEAD_STOPPED_LOCKPICK_STREAK__ = attemptsNow + 1;
          deadEngineStallSec = 0.0;
          resetMotionStates();
          // FSM v230v (#2725 P0 #2b — E323 c02 `$4,275 亞班尼 V-STR` missed side-view white `(R)` ring cure!):
          // On a CONFIRMED dead engine (`4.0s+` zero displacement with pedal down & `rpm <= 0.06` / engine off), enable
          // `allowBlindIgnitionSweep: true` (guarded by `falseRingMotionThresh: 20.0, falseRingAbortSec: 0.25`!) so
          // a visible white `(R)` ring missed by VisionV31 sweeps cleanly to ignition instead of exiting in 0.41s!
          // Normal post-boarding in `steal_car.js` stays `allowBlindIgnitionSweep: false` (Gate #56 preserved 100%!).
          const hwDead = yield* ctx.call("qte_lockpick", {
            isIgnitionAttempt: true,
            exitOnInVehicle: false,
            allowBlindIgnitionSweep: true,
            falseRingMotionThresh: 20.0,
            falseRingAbortSec: 0.25,
            waitRingTimeoutSec: 0.45,
            timeoutSec: 12.0,
          });
          causalVehicleLatched = true;
          hotwireRingProbeCooldownSec = (hwDead && hwDead.ok) ? 3.5 : 2.0;
          elapsed += (hwDead && Number(hwDead.elapsed)) ? Number(hwDead.elapsed) : dt;
          if (!(hwDead && hwDead.ok) && exitOnK3) {
            sawK3 = true;
            return buildReturn("k3_needs_hotwire", {
              needsHotwire: true,
              hotwireRingFailed: true,
              openHoodDeadEngine: false,
              zeroFlowDeadEngine: true,
            });
          }
          continue;
        }
      } else {
        const deadDecayRate = (hasMm && mmDiff < 0.80 && (!hasFlow || flowMag < 0.006)) ? 0.35 : 1.5;
        deadEngineStallSec = Math.max(0.0, deadEngineStallSec - dt * deadDecayRate);
      }

      // =====================================================================
      // DUTY 4C (FSM v230i — Vic #2524 Flipped / Overturned Car Detection & Immediate Exit!)
      // Strictly `s1 === "in_vehicle" && !wanted && !inCloseBay`: when engine is still revving
      // (`rpm >= 0.10 || engineRunning === true`), throttle/reverse commands (`r2 >= 0.14 || l2 >= 0.14`)
      // produce ZERO displacement (`mmDiff < 0.20 && flow < 0.012`) for `>= 4.5s` AND EITHER:
      //   (a) roof-down inverted view (`roadFrac < 0.08 && vehFrac >= 0.25`), OR
      //   (b) BOTH forward & reverse commands failed (`sawFwd && sawRev && revSec >= 0.80`,
      //       excluding upright open-rear first wheel-stop & upright wall first reverse burst!),
      // IMMEDIATELY exit via 4 K6-clean `triangle` ticks (`pos:flipped_car_bailout_tri`) -> `vehicle_flipped_abandoned`!
      // =====================================================================
      const hasRoadFracFlip = obs.roadFrac !== undefined && obs.roadFrac !== null && Number.isFinite(Number(obs.roadFrac));
      const roadFracFlip = hasRoadFracFlip ? clamp(Number(obs.roadFrac), 0.0, 1.0) : 0.25;
      const engineRevvingFlip = Boolean(
        (hasAudioRpmDead && Number(audDeadNow.engineRpm) >= 0.10) ||
        obs.engineRunning === true
      );
      const flipCmdActive = Boolean(prevFwdR2 >= 0.14 || prevRevL2 >= 0.14);
      const flipZeroMotionNow = Boolean(
        s1 === "in_vehicle" &&
        !wantedNow &&
        !blueFlashLatched &&
        !inCloseBayNoLockpick &&
        engineRevvingFlip &&
        flipCmdActive &&
        hasMm && mmDiff < 0.20 &&
        (!hasFlow || flowMag < 0.012)
      );
      if (s1 !== "in_vehicle" || (hasMm && mmDiff >= 1.2) || (hasFlow && flowMag >= 0.020)) {
        flippedOrStrandedCarSec = 0.0;
        sawFwdCmdWhileZeroMotion = false;
        sawRevCmdWhileZeroMotion = false;
        revCmdWhileZeroMotionSec = 0.0;
      } else if (flipZeroMotionNow) {
        flippedOrStrandedCarSec += dt;
        if (prevFwdR2 >= 0.14) sawFwdCmdWhileZeroMotion = true;
        if (prevRevL2 >= 0.14) {
          sawRevCmdWhileZeroMotion = true;
          revCmdWhileZeroMotionSec += dt;
        }
        const roofDownViewNow = Boolean(
          hasRoadFracFlip &&
          roadFracFlip < 0.08 &&
          readFinite(obs.vehFrac, 0.0) >= 0.25
        );
        const flippedGeomOrTiltSignal = Boolean(
          roofDownViewNow ||
          (obs.traffic && obs.traffic.egoCarVisible === false && readFinite(obs.vehFrac, 0.0) >= 0.20) ||
          (bev && (
            (Number.isFinite(Number(bev.rollDeg)) && Math.abs(Number(bev.rollDeg)) >= 35.0) ||
            (Number.isFinite(Number(bev.pitchDeg)) && Number(bev.pitchDeg) <= -30.0)
          ))
        );
        const uprightWheelStopExempt = Boolean(
          bev && bevBfcDead >= 5.0 && bevRevDead >= 2.0 &&
          hasRoadFracFlip && roadFracFlip >= 0.20 &&
          wheelStopRevAttempts < 2
        );
        const uprightWallFirstRevExempt = Boolean(
          bev && bevBfcDead <= 2.25 &&
          revCmdWhileZeroMotionSec < 2.0 &&
          (!hasRoadFracFlip || roadFracFlip >= 0.12)
        );
        const bothDirsFailedFlipped = Boolean(
          flippedGeomOrTiltSignal &&
          sawFwdCmdWhileZeroMotion &&
          sawRevCmdWhileZeroMotion &&
          (revCmdWhileZeroMotionSec + 1e-6) >= 0.80 &&
          !uprightWheelStopExempt &&
          !uprightWallFirstRevExempt
        );
        if ((flippedOrStrandedCarSec + 1e-6) >= 4.5 && (roofDownViewNow || bothDirsFailedFlipped)) {
          for (let b = 0; b < 4 && elapsed < durationSec; b++) {
            yield { lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0, buttons: ["triangle"], stage: "door_prompt_triangle", tag: "pos:flipped_car_bailout_tri" };
            elapsed += stepDt(ctx.obs);
          }
          clearAllVehicleAndDeadEngineLatches();
          blacklistBailedOutCarSpatial(20.0, 5.5);
          resetMotionStates();
          globalThis.__FSM_BEV_TARGET__ = null;
          return buildReturn("vehicle_flipped_abandoned", {
            abandonedFlippedCar: true,
            overturnedEscaped: true,
            s1: "on_foot",
          });
        }
      } else {
        flippedOrStrandedCarSec = Math.max(0.0, flippedOrStrandedCarSec - dt * 1.2);
      }

      // Stationary unseated `on_foot` frame guard (Gates 14 & 28 + FSM v230i Gate #52 `E311` 30s K5 deadlock cure!):
      // NEVER emit forward gas or reverse brake on foot, AND NEVER deadlock 30s in `pos:v230_onfoot_settle_wait`:
      //   1) At `>= 2.0s` when GPS/route active (e.g. top-down sedan roof camera misread as `on_foot`): emit `0.60s`
      //      K6-clean camera horizon level-up (`stage: "qte_lockpick", ry: -0.75, r2=0, l2=0`) to restore chase cam!
      //   2) At `>= 5.0s` if STILL unseated `on_foot`: hard-return `on_foot_settle_timeout` cleanly!
      if (s1 === "on_foot" && !effectivelySeated) {
        // FSM v230q (#2673 P0 #3 — E317 EV1 `投降` police gunpoint on-foot arrest cure!):
        // NEVER freeze stationary in `pos:v230_onfoot_settle_wait` while `投降` gunpoint prompt is visible on foot!
        // Break immediately into K6-clean `on_foot` escape sprint along the clearest corridor!
        if (surrenderGunpointNow) {
          onFootSettleWaitSec = 0.0;
          let escLxS = 0.0;
          if (Array.isArray(obs.corridorDepth9) && obs.corridorDepth9.length >= 9) {
            let bestDS = -1.0;
            let bestIdxS = 4;
            for (let si = 0; si < 9; si++) {
              const dvS = readFinite(obs.corridorDepth9[si], 0.0);
              if (dvS > bestDS) { bestDS = dvS; bestIdxS = si; }
            }
            escLxS = clamp((bestIdxS - 4) * 0.22, -0.75, 0.75);
          } else if (bev && Number.isFinite(Number(bev.bestArcSteer))) {
            escLxS = clamp(Number(bev.bestArcSteer) * 0.75, -0.75, 0.75);
          }
          yield {
            lx: escLxS, ly: -1.0, rx: clamp(escLxS * 0.35, -0.35, 0.35), ry: 0,
            r2: 0, l2: 0, buttons: ["cross"], stage: "on_foot",
            tag: "pos:surrender_escape_sprint",
          };
          elapsed += dt;
          continue;
        }
        onFootSettleWaitSec += dt;
        const canRelevelTopdown = Boolean(
          !onFootSettleRelevelTried &&
          (onFootSettleWaitSec + 1e-6) >= 2.0 &&
          (gpsConf >= 0.65 || bevPitchOnFoot <= -28.0) &&
          !hasOnFootPromptOcr(obs) &&
          !ownRedRiskPre
        );
        if (canRelevelTopdown) {
          onFootSettleRelevelTried = true;
          staleGpsOnFootSec = 0.0;
          let rlT = 0.0;
          while (rlT < 0.60 && elapsed < durationSec) {
            const curRlObs = ctx.obs || obs;
            if (curRlObs.s1 === "in_vehicle" || curRlObs.s1 === "menu" || curRlObs.s1 === "map") break;
            yield { lx: 0, ly: 0, rx: 0, ry: -0.75, r2: 0, l2: 0, buttons: [], stage: "qte_lockpick", tag: "pos:v230_onfoot_relevel_cam" };
            const rldt = stepDt(ctx.obs);
            rlT += rldt;
            elapsed += rldt;
            onFootSettleWaitSec += rldt;
          }
          continue;
        }
        if ((onFootSettleWaitSec + 1e-6) >= 5.0) {
          clearAllVehicleAndDeadEngineLatches(transientOverheadOrSeatedOnFoot, Boolean(obs && obs.protagonistStandingVisible !== true));
          resetMotionStates();
          globalThis.__FSM_BEV_TARGET__ = null;
          return buildReturn("on_foot_settle_timeout", {
            s1: "on_foot",
            onFootSettleTimedOut: true,
            preserveDeadEngineCounters: transientOverheadOrSeatedOnFoot,
          });
        }
        yield { lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0, buttons: [], stage: "driving", tag: "pos:v230_onfoot_settle_wait" };
        elapsed += dt;
        continue;
      }
      onFootSettleWaitSec = 0.0;
      onFootSettleRelevelTried = false;

      // =====================================================================
      // DUTY 5: Verified Open-Bay Pay 'n' Spray Homing + FSM v230q Final 2m Roll-In Commitment
      // =====================================================================
      const hasRoadFrac = obs.roadFrac !== undefined && obs.roadFrac !== null && Number.isFinite(Number(obs.roadFrac));
      const roadFrac = hasRoadFrac ? clamp(Number(obs.roadFrac), 0.0, 1.0) : 0.25;
      const bevBfc = bev ? readFinite(bev.bestFwdClearM, 9.0) : 9.0;
      const bevCmdClr = bev ? readFinite(bev.cmdArcClearM, bevBfc) : bevBfc;
      const all7Walled = Boolean(
        bev && Array.isArray(bev.fwdArcClearM) && bev.fwdArcClearM.length >= 7 &&
        bev.fwdArcClearM.every((v) => Number.isFinite(Number(v)) && Number(v) <= 2.25)
      );
      const cd9Bay = Array.isArray(obs.corridorDepth9) && obs.corridorDepth9.length >= 9 ? obs.corridorDepth9 : null;
      const uh3Bay = Array.isArray(obs.upperHoodLCR) && obs.upperHoodLCR.length >= 3 ? obs.upperHoodLCR : null;
      const hasCd9Bay = Boolean(cd9Bay && Number.isFinite(Number(cd9Bay[4])));
      const hasUh3Bay = Boolean(uh3Bay && Number.isFinite(Number(uh3Bay[1])));
      const cd4Bay = hasCd9Bay ? Number(cd9Bay[4]) : 0.0;
      const cd35MaxBay = hasCd9Bay
        ? Math.max(readFinite(cd9Bay[3], 0.0), cd4Bay, readFinite(cd9Bay[5], 0.0))
        : 0.0;
      const uhMidBay = hasUh3Bay ? Number(uh3Bay[1]) : 0.0;
      const recentCrashOrScrapeBay = Boolean(
        obs.audio && typeof obs.audio === "object" && (
          readFinite(obs.audio.crashImpactPeak1s, 0.0) >= 0.45 ||
          readFinite(obs.audio.scrapePeak1s, 0.0) >= 0.45
        )
      );
      // STRICT solid-wall safety gate: NEVER commit forward roll-in if center depth is blocked (`cd4 < 0.45`,
      // far stricter than `< 0.30` solid wall floor!) or `uhMid < 0.45` or crash/scrape occurred!
      const bayCenterOpenDepthNow = Boolean(
        hasCd9Bay &&
        cd4Bay >= 0.45 &&
        cd35MaxBay >= 0.50 &&
        (!hasUh3Bay || uhMidBay >= 0.45) &&
        roadFrac >= 0.15 &&
        !recentCrashOrScrapeBay
      );
      const liveDestBearingBay = (liveDestInMinimap && rt && Number.isFinite(Number(rt.destBearing)))
        ? Number(rt.destBearing)
        : 0.0;
      const openBayHomingNow = Boolean(
        liveDestInMinimap &&
        liveDestDistNorm <= 0.45 &&
        wantedLvl < 2 &&
        !all7Walled &&
        bevBfc >= 2.0 &&
        (roadFrac >= 0.18 || liveDestDistNorm <= 0.22) &&
        !(bev && bev.cmdArcBlocked === true && bevCmdClr <= 2.25 && liveDestDistNorm > 0.25)
      );
      if (liveDestInMinimap && liveDestDistNorm <= 0.35) {
        lastBayDestAgeSec = 0.0;
        lastBayDestBearing = liveDestBearingBay;
        lastBayDestDistNorm = liveDestDistNorm;
      } else {
        lastBayDestAgeSec += dt;
      }
      if (sinceDestInMinimapSec > 4.0 || (liveDestInMinimap && liveDestDistNorm > 0.48) || wantedLvl >= 2) {
        bayHomingLockedSec = 0.0;
        garageRollInCommitUsedSec = 0.0;
      } else if (
        openBayHomingNow &&
        liveDestDistNorm <= 0.35 &&
        Math.abs(liveDestBearingBay) <= 0.45 &&
        (!hasCd9Bay || cd4Bay >= 0.45) &&
        (!hasUh3Bay || uhMidBay >= 0.45)
      ) {
        bayHomingLockedSec = Math.min(10.0, bayHomingLockedSec + dt);
      }
      // FSM v230q (#2673 P0 #1 — E318 c06..c07 `0.5m` nose-in Pay 'n' Spray near-sell cure!):
      // Once already verified inside `pos:final_garage_homing` (`bayHomingLockedSec >= 0.50s`) aligned with an
      // OPEN bay (`bayCenterOpenDepthNow`, NEVER overriding real solid center wall `cd4 < 0.30`!):
      //   (a) Stay committed through brief doorway-lintel/forklift BEV dips (`bfc < 2.0` / `all7Walled` / `cmdArcBlocked`)
      //       for up to `3.0s` of gentle steady roll-in (`r2 = 0.28`, ZERO `r3` rear peek, ZERO `mpc_clearance_hold` / yield!),
      //   (b) Bridge 1-frame `destInMinimap=false` flickers (`<= 0.65s`) ONLY while `bevBfc >= 2.5m` (preserving Gate #29 100%!).
      const garageRollInThresholdNow = Boolean(
        !openBayHomingNow &&
        (bayHomingLockedSec + 1e-6) >= 0.50 &&
        liveDestInMinimap &&
        liveDestDistNorm <= 0.32 &&
        Math.abs(liveDestBearingBay) <= 0.42 &&
        wantedLvl < 2 &&
        bayCenterOpenDepthNow &&
        (garageRollInCommitUsedSec + 1e-6) < 3.0
      );
      const garageRollInFlickerBridgeNow = Boolean(
        !openBayHomingNow &&
        !liveDestInMinimap &&
        (bayHomingLockedSec + 1e-6) >= 0.50 &&
        lastBayDestAgeSec <= 0.65 &&
        lastBayDestDistNorm <= 0.32 &&
        Math.abs(lastBayDestBearing) <= 0.42 &&
        bevBfc >= 2.5 &&
        wantedLvl < 2 &&
        bayCenterOpenDepthNow &&
        (garageRollInCommitUsedSec + 1e-6) < 3.0
      );
      const garageRollInCommitNow = Boolean(garageRollInThresholdNow || garageRollInFlickerBridgeNow);
      if (garageRollInCommitNow) {
        garageRollInCommitUsedSec += dt;
      } else if (openBayHomingNow && bevBfc >= 4.5 && liveDestInMinimap && liveDestDistNorm <= 0.35 && bayCenterOpenDepthNow) {
        // Recover roll-in budget cleanly when back on a wide-open aligned bay approach (`bfc >= 4.5m`)!
        garageRollInCommitUsedSec = Math.max(0.0, garageRollInCommitUsedSec - dt * 1.5);
      }

      // =====================================================================
      // DUTY 6: Single-Core Driving Loop (Topo -> Lattice MPC -> Single CBF -> Slew -> Mutex)
      // =====================================================================
      let act = { lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0, buttons: [], stage: "driving", tag: "pos:mpc_lattice_cruise" };
      let isMpcRevOrPeek = false;
      let isActualBayHoming = false;
      let navSteerForBeacon = readFinite(obs.minimapNavSteer, 0.0);

      if (dynTruth !== null) {
        // =====================================================================
        // FSM v231 (#2771 — ML → GPU V3DynamicTruth → CPU Bold-Drive Controller)
        // Vic's directive: 「可以擦撞，碰撞沒問題，但是不要卡住。」
        //   - ZERO timid `r2=0` holds (`mpc_clearance_hold`, `mpc_traffic_yield`, `mpc_coast`, `bev_cbf_r2_cut`)!
        //   - Decisive `v209b`-class forward throttle (`r2 = 0.55..0.68` straight, `0.36..0.52` cruise, `0.32..0.38` turn/lot/bay)!
        //   - Instant `1.35s` crisp reverse (`l2=0.50, r2=0`) -> `1.50s` turn-out (`r2=0.38`) ONLY on `dynTruth.physStuckPushing === true`!
        // =====================================================================
        if (boldRevLeftSec <= 0 && boldTurnoutLeftSec <= 0) {
          if (boldRevCooldownSec > 0) {
            boldRevCooldownSec = Math.max(0.0, boldRevCooldownSec - dt);
          }
          if (dynTruth.physMoving && dynTruth.physSpeedMps >= 1.5) {
            boldRevCooldownSec = 0.0;
          }
          if (boldConsecStuckCount > 0) {
            boldSinceLastUnstuckSec += dt;
            if (dynTruth.physMoving && !dynTruth.physStuckPushing) {
              boldCleanMovingSec += dt;
            } else {
              boldCleanMovingSec = 0.0;
            }
            if ((boldSinceLastUnstuckSec + 1e-6) >= 10.0 || (boldCleanMovingSec + 1e-6) >= 3.0) {
              boldConsecStuckCount = 0;
              boldCommittedRevDir = 0;
              boldRevSteerMag = 0.65;
              boldSinceLastUnstuckSec = 0.0;
              boldCleanMovingSec = 0.0;
            }
          }
        }
        // Resolve clean GPS target steer (or visual road-center steer when no GPS lock yet)
        let navSteerBold = 0.0;
        const hasNavBold = obs.minimapNavSteer !== undefined && obs.minimapNavSteer !== null && Number.isFinite(Number(obs.minimapNavSteer));
        const hasNearBold = obs.minimapNearSteer !== undefined && obs.minimapNearSteer !== null && Number.isFinite(Number(obs.minimapNearSteer));
        if (gpsConf >= 0.30 && (hasNavBold || hasNearBold)) {
          navSteerBold = clamp(hasNavBold ? Number(obs.minimapNavSteer) : Number(obs.minimapNearSteer), -1.0, 1.0);
        } else if (liveDestInMinimap && rt && Number.isFinite(Number(rt.destBearing))) {
          navSteerBold = clamp(Number(rt.destBearing), -1.0, 1.0);
        } else if (globalThis.__FSM_GPS_TURN_HUD__ && typeof globalThis.__FSM_GPS_TURN_HUD__.readGpsTurnHudHint === "function") {
          const hudHintB = globalThis.__FSM_GPS_TURN_HUD__.readGpsTurnHudHint(ctx, obs);
          if (hudHintB && hudHintB.active) navSteerBold = clamp(hudHintB.steer, -1.0, 1.0);
        }
        if (navSteerBold === 0.0 && !gpsActiveNow) {
          if (Array.isArray(obs.corridorRoad9) && obs.corridorRoad9.length === 9) {
            let wSumB = 0.0, xSumB = 0.0;
            for (let ri = 0; ri < 9; ri++) {
              const rvB = Math.max(0.0, readFinite(obs.corridorRoad9[ri], 0.0));
              if (rvB > 0.05) { wSumB += rvB; xSumB += rvB * ((ri - 4) / 4.0); }
            }
            if (wSumB >= 0.25) navSteerBold = clamp((xSumB / wSumB) * 1.15, -0.85, 0.85);
          } else if (obs.roadCenterX !== undefined && obs.roadCenterX !== null && Number.isFinite(Number(obs.roadCenterX))) {
            navSteerBold = clamp((Number(obs.roadCenterX) - 0.5) * 2.2, -0.85, 0.85);
          }
        }
        // Keep freeway overpass wrong-way U-turn damping at highway speeds (>= 10 m/s)
        const laneObjB = (obs.lane && typeof obs.lane === "object") ? obs.lane : null;
        const laneConfB = laneObjB
          ? ((laneObjB.laneConf !== undefined && laneObjB.laneConf !== null) ? readFinite(laneObjB.laneConf, 0.0) : readFinite(laneObjB.conf, 0.0))
          : 0.0;
        const freewayFastBold = Boolean(
          !liveDestInMinimap &&
          !wantedNow &&
          !surrenderGunpointNow &&
          laneConfB >= 0.60 &&
          dynTruth.physSpeedMps >= 10.0 &&
          dynTruth.physBestClearM >= 12.0 &&
          (obs.gpsUturnNeeded === true || Math.abs(navSteerBold) >= 0.90)
        );
        if (freewayFastBold) {
          const laneKeepB = (laneObjB && laneObjB.rightLaneX !== undefined && laneObjB.rightLaneX !== null && Number.isFinite(Number(laneObjB.rightLaneX)))
            ? clamp(Number(laneObjB.rightLaneX) * 0.18, -0.14, 0.14)
            : clamp(-readFinite(laneObjB && laneObjB.offset, 0.0) * 0.18, -0.14, 0.14);
          navSteerBold = clamp(laneKeepB + clamp(navSteerBold * 0.18, -0.18, 0.18), -0.26, 0.26);
        }
        navSteerForBeacon = navSteerBold;

        // Verified waterfront quay cliff guard (only real non-bay water drop-off triggers inland reverse!)
        const mgBold = (obs.minimapGeo && typeof obs.minimapGeo === "object") ? obs.minimapGeo : null;
        const verifiedQuayCliffBold = Boolean(
          !liveDestInMinimap &&
          mgBold &&
          readFinite(mgBold.landConf, 0.0) >= 0.75 &&
          readFinite(mgBold.waterAhead, 0.0) >= 0.65 &&
          readFinite(mgBold.roadAhead, 1.0) <= 0.12 &&
          readFinite(obs.waterFrac, 0.0) >= 0.08
        );
        // FSM v232b (#2846 E331 P0 #1 — `6a` Pay 'n' Spray Steer Sign-Flip + Bridge Hysteresis):
        // Keep a brief `0.45s` bridge if `destInMinimap` flickers `false` right at doorway turn-in (prevents `r2=0.63`
        // spike on `E331 c02` rows `106..108` & `148..157`), and trust `minimapNavSteer` down to `gpsConf >= 0.18`
        // near the garage pin (cyan polyline shortens to `conf=0.21..0.25` right at doorway while `nav=-1.00` is true!).
        const rawNavForBay6a = hasNavBold
          ? clamp(Number(obs.minimapNavSteer), -1.0, 1.0)
          : (hasNearBold ? clamp(Number(obs.minimapNearSteer), -1.0, 1.0) : 0.0);
        const bayNavAvailable6a = Boolean((hasNavBold || hasNearBold) && gpsConf >= 0.18);
        const bayNavStrong6a = Boolean(bayNavAvailable6a && Math.abs(rawNavForBay6a) >= 0.55);
        // FSM v235a Pillar 2c (Wanted-Near-Shop Divert in Duty 6):
        // When `isWanted` (or live blue police flash / police-blocked toast) within `<= 220m` of Pay 'n' Spray
        // or `destInMinimap` on live GPU `dynamicTruth`, suppress `final_garage_homing` / `6a` entry completely
        // and steer along the widest high-clearance boulevard arc until `!wanted`, then re-enter immediately!
        const shopOcrBold6a = (C && typeof C.detectPayNSprayShopOcr === "function") ? C.detectPayNSprayShopOcr(obs) : null;
        const policeBlockedBold6a = Boolean(shopOcrBold6a && shopOcrBold6a.policeBlocked === true);
        const ocrDistBold6aRaw = (C && typeof C.parsePayNSprayDistanceMiles === "function") ? C.parsePayNSprayDistanceMiles(obs) : null;
        const ocrDistBold6aM = (typeof ocrDistBold6aRaw === "number" && Number.isFinite(ocrDistBold6aRaw))
          ? (ocrDistBold6aRaw * 1609.344)
          : (ocrDistBold6aRaw && Number.isFinite(Number(ocrDistBold6aRaw.miles)) ? (Number(ocrDistBold6aRaw.miles) * 1609.344) : null);
        const liveHudDistBold6aM = (() => {
          if (ocrDistBold6aM !== null && ocrDistBold6aM > 0) return ocrDistBold6aM;
          const cB = [obs.hudDistM, obs.hudDestDistM, obs.gpsDistM, obs.destDistM, rt && rt.distM, rt && rt.distanceM];
          for (let iB = 0; iB < cB.length; iB++) {
            if (cB[iB] !== undefined && cB[iB] !== null && Number.isFinite(Number(cB[iB])) && Number(cB[iB]) > 0) return Number(cB[iB]);
          }
          return null;
        })();
        if (liveHudDistBold6aM !== null) {
          stuckRouter.lastFreshHudDist6aM = liveHudDistBold6aM;
          stuckRouter.lastFreshHudDist6aAgeSec = 0.0;
        } else if (Number.isFinite(Number(stuckRouter.lastFreshHudDist6aM))) {
          stuckRouter.lastFreshHudDist6aAgeSec = (Number(stuckRouter.lastFreshHudDist6aAgeSec) || 0.0) + dt;
        }
        const freshHudDistBold6aM = liveHudDistBold6aM !== null
          ? liveHudDistBold6aM
          : ((Number.isFinite(Number(stuckRouter.lastFreshHudDist6aM)) && (Number(stuckRouter.lastFreshHudDist6aAgeSec) || 0.0) <= 6.0)
            ? Number(stuckRouter.lastFreshHudDist6aM)
            : null);
        const hudDistBoldDirectM = freshHudDistBold6aM !== null
          ? freshHudDistBold6aM
          : ((stuckRouter.lastKnownHudDistM !== null && Number.isFinite(Number(stuckRouter.lastKnownHudDistM)) && Number(stuckRouter.lastKnownHudDistM) > 0)
            ? Number(stuckRouter.lastKnownHudDistM)
            : null);
        // FSM v235s (E435 c07 545-609m False Rim-Icon `final_garage_homing` Fence Crash Cure):
        // A true Pay 'n' Spray icon inside the minimap interior only appears within <=160m. Whenever fresh HUD OCR
        // proves we are still >=220m away (`545m`, `572m`, `609m`), suppress false `6a final_garage_homing` completely!
        const farFromPayNSprayHudVeto6a = Boolean(freshHudDistBold6aM !== null && freshHudDistBold6aM >= 220.0);
        const wantedNearShopDivertBold = Boolean(
          dynTruth.physSeatedInCar === true &&
          dynTruth.physEngineActive === true &&
          dynTruth.physFlipped !== true &&
          (wantedNow || blueFlashLatched || policeBlockedBold6a) &&
          (liveDestInMinimap || policeBlockedBold6a || (hudDistBoldDirectM !== null && hudDistBoldDirectM <= 220.0))
        );
        if (stuckRouter.falseBayHomingCooldownSec > 0.0) {
          stuckRouter.falseBayHomingCooldownSec = Math.max(0.0, stuckRouter.falseBayHomingCooldownSec - dt);
        }
        const rawBayHomingBold = Boolean(
          !wantedNearShopDivertBold &&
          !farFromPayNSprayHudVeto6a &&
          !(stuckRouter.falseBayHomingCooldownSec > 0.0) &&
          liveDestInMinimap &&
          liveDestDistNorm <= 0.45 &&
          wantedLvl < 2
        );
        if (wantedNearShopDivertBold || farFromPayNSprayHudVeto6a) {
          bayHomingBridgeSec = 0.0;
        } else if (rawBayHomingBold) {
          bayHomingBridgeSec = 0.45;
          if (bayNavAvailable6a && Math.abs(rawNavForBay6a) >= 0.20) {
            bayHomingLastNavSteer = rawNavForBay6a;
          } else if (Math.abs(liveDestBearingBay) >= 0.15) {
            bayHomingLastNavSteer = liveDestBearingBay;
          }
        } else if (bayHomingBridgeSec > 0.0) {
          bayHomingBridgeSec = Math.max(0.0, bayHomingBridgeSec - dt);
        }
        let inFinalBayHomingBold = Boolean(
          !wantedNearShopDivertBold && (
            rawBayHomingBold ||
            (bayHomingBridgeSec > 0.0 && wantedLvl < 2)
          )
        );
        if (inFinalBayHomingBold) {
          stuckRouter.bayHomingElapsedSec = (Number(stuckRouter.bayHomingElapsedSec) || 0.0) + dt;
          stuckRouter.bayHomingOffSec = 0.0;
          // FSM v235j (E421 c05–c06 150s Food Store `destInMinimap=true` false-bay wall-ramming cure!):
          // If `6a` stays active for >=22.0s AND suffers >=4 stuck-reverse hits without entering a garage or
          // opening a shop menu (e.g. convenience store icon next to Slot 2), suppress false `6a` homing for
          // 25s and trigger `5b bold_exit_to_road` (5.0s) so the car exits onto the street instead of looping!
          if (
            (stuckRouter.bayHomingElapsedSec + 1e-6) >= 22.0 &&
            (Number(stuckRouter.bayHomingRevCount) || 0) >= 4
          ) {
            stuckRouter.falseBayHomingCooldownSec = 25.0;
            stuckRouter.bayHomingElapsedSec = 0.0;
            stuckRouter.bayHomingRevCount = 0;
            stuckRouter.bayShutterBypassLeftSec = 0.0;
            stuckRouter.bayJambCreepLeftSec = 0.0;
            stuckRouter.bayOpenCavitySec = 0.0;
            bayHomingBridgeSec = 0.0;
            inFinalBayHomingBold = false;
            boldExitToRoadSec = Math.max(boldExitToRoadSec, 5.0);
          }
        } else {
          stuckRouter.bayHomingOffSec = (Number(stuckRouter.bayHomingOffSec) || 0.0) + dt;
          if (stuckRouter.bayHomingOffSec >= 3.0) {
            stuckRouter.bayHomingElapsedSec = 0.0;
            stuckRouter.bayHomingRevCount = 0;
          }
        }
        if (inFinalBayHomingBold) {
          stuckRouter.antiDragOutRevLeftSec = 0.0;
          stuckRouter.antiDragOutFwdLeftSec = 0.0;
          stuckRouter.antiDragOutLowSpeedSec = 0.0;
        }
        if (inFinalBayHomingBold && boldExitToRoadSec > 0) {
          boldExitToRoadSec = 0.0;
          boldExitToRoadTotalSec = 0.0;
          boldExitRoadCleanSec = 0.0;
        }
        if (!inFinalBayHomingBold) {
          stuckRouter.bayShutterBlockSec = 0.0;
          stuckRouter.bayJambZeroFwdSec = 0.0;
          if (stuckRouter.bayShutterBypassLeftSec > 0.0) {
            stuckRouter.bayShutterBypassLeftSec = Math.max(0.0, stuckRouter.bayShutterBypassLeftSec - dt);
          }
          if (stuckRouter.bayJambCreepLeftSec > 0.0) {
            stuckRouter.bayJambCreepLeftSec = Math.max(0.0, stuckRouter.bayJambCreepLeftSec - dt);
          }
          if (stuckRouter.bayOpenCavitySec > 0.0) {
            stuckRouter.bayOpenCavitySec = Math.max(0.0, stuckRouter.bayOpenCavitySec - dt);
          }
        }

        // =====================================================================
        // FSM v232b (#2846 — `5c-0` 脫困診斷中樞 + `5c-1..5c-6` Escalating Playbooks)
        // Uses L0 atomic primitives (`globalThis.__FSM_L0_PRIMITIVES__`), tracks 1.5s rolling
        // pre-stuck context, verifies displacement acceptance (`>= 1.5m & >= 3 m/s`), pops back
        // to `5c-0` on no-progress to escalate to next untried playbook, and bails via `5d` after 3 failed rounds!
        // =====================================================================
        const L0 = globalThis.__FSM_L0_PRIMITIVES__ || null;
        const H_5c = globalThis.__FSM_HFSM__ || null;
        const bev5c = (obs.bev && typeof obs.bev === "object")
          ? obs.bev
          : ((obs.bev25cm && typeof obs.bev25cm === "object") ? obs.bev25cm : null);
        const tr5c = (obs.traffic && typeof obs.traffic === "object") ? obs.traffic : null;
        const leftM5c = (bev5c && Number.isFinite(Number(bev5c.leftClearM))) ? Number(bev5c.leftClearM) : null;
        const rightM5c = (bev5c && Number.isFinite(Number(bev5c.rightClearM))) ? Number(bev5c.rightClearM) : null;
        const dynCells5c = (bev5c && Number.isFinite(Number(bev5c.dynCells))) ? Number(bev5c.dynCells) : 0;
        const fsMax5c = (bev5c && Number.isFinite(Number(bev5c.frontStaticMax))) ? Number(bev5c.frontStaticMax) : 0.0;
        const l5Locked5c = Boolean(bev5c && bev5c.l5ContactLocked === true);
        const rollDeg5c = Number.isFinite(Number(obs.rollDeg)) ? Math.abs(Number(obs.rollDeg))
          : (bev5c && Number.isFinite(Number(bev5c.rollDeg)) ? Math.abs(Number(bev5c.rollDeg)) : 0.0);
        const flipped5cNow = Boolean(
          obs.vehicleFlipped === true ||
          (obs.dynamicTruth && obs.dynamicTruth.physFlipped === true) ||
          rollDeg5c >= 70.0 ||
          obs.stuckArchetype === "flipped"
        );
        // FSM v232t (#3124 E354 c10 f=1450..1520 Open-Road `5c-2` False-Fire Cure):
        // Passing/roadside traffic (`dynCells >= 40`) on a wide-open multi-lane street (`max(arcs[2..4]) >= 4.5m`,
        // `physBestClearM >= 5.0m`, NO close centered lead car) MUST NEVER trigger `trafficBox5cNow` / `5c-2`
        // (strictly preserving Gate #88 stopped-truck bumper-push where `arcs[2..4] <= 1.5m` & `frontNearestDist < 0.30`)!
        const fwdArcs5cPre = (bev5c && Array.isArray(bev5c.fwdArcClearM) && bev5c.fwdArcClearM.length >= 7) ? bev5c.fwdArcClearM : null;
        const centerInnerMax5cPre = fwdArcs5cPre
          ? Math.max(readFinite(fwdArcs5cPre[2], 0.0), readFinite(fwdArcs5cPre[3], 0.0), readFinite(fwdArcs5cPre[4], 0.0))
          : readFinite(dynTruth.physBestClearM, 0.0);
        const frontDist5cPre = (tr5c && Number.isFinite(Number(tr5c.frontNearestDist)) && Number(tr5c.frontNearestDist) > 0.001)
          ? Number(tr5c.frontNearestDist)
          : 99.0;
        const centeredCloseLeadCar5c = Boolean(
          tr5c && tr5c.leadCar && tr5c.leadCar.present === true &&
          Math.abs(readFinite(tr5c.leadCar.cx, 1.0)) <= 0.35 &&
          readFinite(tr5c.leadCar.dist, 1.0) <= 0.35
        );
        const openRoadCenterAhead5c = Boolean(
          obs.stuckArchetype !== "traffic" &&
          dynTruth.physBestClearM >= 5.0 &&
          centerInnerMax5cPre >= 4.5 &&
          frontDist5cPre >= 0.30 &&
          !centeredCloseLeadCar5c
        );
        const trafficBox5cNow = Boolean(
          obs.stuckArchetype === "traffic" ||
          (!openRoadCenterAhead5c && (
            dynCells5c >= 40 ||
            (tr5c && Array.isArray(tr5c.cars) && tr5c.cars.length >= 2 && frontDist5cPre < 0.35)
          ))
        );
        const highCenter5cNow = Boolean(
          obs.highCentered === true ||
          obs.stuckArchetype === "chassis" ||
          (
            !l5Locked5c &&
            dynTruth.physBestClearM >= 5.5 &&
            leftM5c !== null && leftM5c >= 3.0 &&
            rightM5c !== null && rightM5c >= 3.0 &&
            fsMax5c < 0.35 &&
            readFinite(obs.roadFrac, 0.50) < 0.25
          )
        );
        const insideCorner5cNow = Boolean(
          obs.stuckArchetype === "inside_corner" ||
          (
            Math.abs(stuckRouter.rollingSteerEma) >= 0.30 &&
            leftM5c !== null && rightM5c !== null &&
            ((stuckRouter.rollingSteerEma < 0 && leftM5c < 2.2 && rightM5c >= leftM5c + 0.8) ||
             (stuckRouter.rollingSteerEma > 0 && rightM5c < 2.2 && leftM5c >= rightM5c + 0.8))
          )
        );
        const sideScrape5cNow = Boolean(
          obs.stuckArchetype === "side_scrape" ||
          (
            dynTruth.physBestClearM >= 3.2 &&
            !l5Locked5c &&
            leftM5c !== null && rightM5c !== null &&
            Math.min(leftM5c, rightM5c) < 1.8 &&
            Math.abs(rightM5c - leftM5c) >= 1.2
          )
        );

        // Update 1.5s rolling pre-stuck telemetry during normal non-stuck driving
        stuckRouter.clockSec += dt;
        const bevPitchAbs5c = Math.abs(readFinite(bev5c && bev5c.pitchDeg, readFinite(dynTruth.physPitchDeg, 0.0)));
        // FSM v233b P0 #1 + FSM v233c (#3221 E364 c02/c04/c06/c07 79 km/h Moving/Running Anti-Suicide Cure):
        // (1) Record `lastHealthyMovingClockSec` on ANY real upright running mobility (`physMoving`, `spd >= 1.5 m/s`,
        //     or `mm >= 2.2` — strictly false on all immobile/boxed/beached gates where `mv=false, spd=0, mm<=0.5`!).
        // (2) Accumulate `realEscapeMoveSec` EVEN during `bold_stuck_turnout` / `bold_exit_to_road` / curb `l5`
        //     flickers whenever the car genuinely accelerates with real minimap translation (`spd >= 2.5 && mm >= 4.0`):
        //     at `>= 0.60s`, immediately clear stale `failedRounds`/`triedPlaybooks`/`barrier5bHandoffActive` so
        //     escaping a parking lot NEVER triggers a delayed suicide jump at 79 km/h!
        const uprightRunningMob5c = Boolean(
          dynTruth.physSeatedInCar === true &&
          dynTruth.physEngineActive === true &&
          !flipped5cNow &&
          bevPitchAbs5c < 15.0 &&
          rollDeg5c < 25.0
        );
        const fastMovingNow5d = Boolean(
          uprightRunningMob5c && (
            dynTruth.physSpeedMps >= 3.0 ||
            (hasMm && mmDiff >= 5.0)
          )
        );
        const activelyMovingNow5d = Boolean(
          uprightRunningMob5c && (
            dynTruth.physMoving === true ||
            dynTruth.physSpeedMps >= 1.5 ||
            (hasMm && mmDiff >= 4.0)
          )
        );
        // Only refresh `lastHealthyMovingClockSec` on real driving speed (`>= 2.5 m/s` or `mm >= 3.5`), and only
        // reset `openIntersectionVetoCount = 0` on brisk escape speed (`>= 3.5 m/s` & `mm >= 4.0`) so slow `1.6 m/s`
        // enclosed-courtyard rocking can NEVER refresh the anti-livelock budget!
        if (
          uprightRunningMob5c && (
            dynTruth.physSpeedMps >= 2.5 ||
            (hasMm && mmDiff >= 3.5)
          )
        ) {
          stuckRouter.lastHealthyMovingClockSec = stuckRouter.clockSec;
        }
        if (uprightRunningMob5c && hasMm && mmDiff >= 4.0) {
          stuckRouter.lastMm4MoveClockSec = stuckRouter.clockSec;
        }
        if (
          uprightRunningMob5c &&
          dynTruth.physSpeedMps >= 3.5 &&
          (!hasMm || mmDiff >= 4.0)
        ) {
          stuckRouter.openIntersectionVetoCount = 0;
        }
        const realEscapeFwdClear5c = Boolean(
          dynTruth.physBestClearM >= 3.5 &&
          (!fwdArcs5cPre || centerInnerMax5cPre >= 3.0)
        );
        const realEscapeDriveTick5c = Boolean(
          uprightRunningMob5c &&
          !dynTruth.physStuckPushing &&
          boldRevLeftSec <= 0 &&
          realEscapeFwdClear5c &&
          hasMm && mmDiff >= 5.0 &&
          dynTruth.physSpeedMps >= 3.0 &&
          (!l5Locked5c || mmDiff >= 10.0)
        );
        if (realEscapeDriveTick5c) {
          stuckRouter.realEscapeMoveSec = (Number(stuckRouter.realEscapeMoveSec) || 0.0) + dt;
          if (
            (stuckRouter.realEscapeMoveSec + 1e-6) >= 0.60 &&
            (stuckRouter.failedRounds > 0 || stuckRouter.triedPlaybooks.length > 0 || stuckRouter.barrier5bHandoffActive || boldConsecStuckCount > 0)
          ) {
            stuckRouter.failedRounds = 0;
            stuckRouter.triedPlaybooks = [];
            stuckRouter.recent5cTimes = [];
            stuckRouter.barrier5bHandoffActive = false;
            boldConsecStuckCount = 0;
            stuckRouter.openIntersectionVetoCount = 0;
            stuckRouter.trafficSandwichVetoCount = 0;
            stuckRouter.trafficSandwichFirstVetoClockSec = -999.0;
            if (H_5c && typeof H_5c.setTriedPlaybooks === "function") H_5c.setTriedPlaybooks([]);
          }
        } else if (!activelyMovingNow5d) {
          stuckRouter.realEscapeMoveSec = 0.0;
        }
        const inActivePlaybook5c = Boolean(stuckRouter.activePlaybook !== null || boldRevLeftSec > 0 || boldTurnoutLeftSec > 0);
        if (!inActivePlaybook5c) {
          stuckRouter.since5c4EndSec = Math.min(99.0, stuckRouter.since5c4EndSec + dt);
          const alphaRoll = clamp(dt / 0.75, 0.04, 0.35);
          stuckRouter.rollingSteerEma = stuckRouter.rollingSteerEma * (1.0 - alphaRoll) + prevOutLx * alphaRoll;
          stuckRouter.rollingSpeedMps = stuckRouter.rollingSpeedMps * (1.0 - alphaRoll) + dynTruth.physSpeedMps * alphaRoll;
          if (leftM5c !== null) stuckRouter.rollingLeftM = leftM5c;
          if (rightM5c !== null) stuckRouter.rollingRightM = rightM5c;
          // FSM v232j (#2965 P0 #1) + v232q (#3097 E351 c07 — NEVER wipe `triedPlaybooks` on wheelspin while nose-buried
          // `< 2.5m` behind a stopped truck!): Require genuine open-forward sustained `5a` cruise (`physBestClearM >= 2.5`
          // and center BEV arcs `[2..4] >= 2.0m`, `>= 1.5s` @ `>= 3.0 m/s` or `>= 4.5m` net cruise) before clearing!
          const fwdArcsCruise5c = (bev5c && Array.isArray(bev5c.fwdArcClearM) && bev5c.fwdArcClearM.length >= 7) ? bev5c.fwdArcClearM : null;
          const centerInnerMax5c = fwdArcsCruise5c
            ? Math.max(readFinite(fwdArcsCruise5c[2], 0.0), readFinite(fwdArcsCruise5c[3], 0.0), readFinite(fwdArcsCruise5c[4], 0.0))
            : 9.0;
          const clearEnoughCleanCruise = Boolean(dynTruth.physBestClearM >= 2.5 && (!fwdArcsCruise5c || centerInnerMax5c >= 2.0));
          if (dynTruth.physMoving && dynTruth.physSpeedMps >= 3.0 && !dynTruth.physStuckPushing && !l5Locked5c && clearEnoughCleanCruise) {
            stuckRouter.cleanCruiseSec += dt;
            stuckRouter.cleanCruiseDispM += Math.min(dynTruth.physSpeedMps, 12.0) * dt;
            // FSM v232v (#3128 cleanup): Clear any stale post-bailout reboard lockout on confirmed sustained seated cruise!
            if (
              s1 === "in_vehicle" &&
              dynTruth.physSeatedInCar === true &&
              dynTruth.physEngineActive === true &&
              stuckRouter.cleanCruiseSec >= 1.5 &&
              globalThis.__FSM_POST_BAILOUT_REBOARD_LOCKOUT__
            ) {
              globalThis.__FSM_POST_BAILOUT_REBOARD_LOCKOUT__ = null;
            }
            if (
              (stuckRouter.cleanCruiseSec >= 1.5 || stuckRouter.cleanCruiseDispM >= 4.5) &&
              (stuckRouter.triedPlaybooks.length > 0 || stuckRouter.failedRounds > 0 || stuckRouter.recent5cTimes.length > 0 || stuckRouter.barrier5bHandoffActive || stuckRouter.seeThroughFenceRevUsed)
            ) {
              stuckRouter.triedPlaybooks = [];
              stuckRouter.failedRounds = 0;
              stuckRouter.recent5cTimes = [];
              stuckRouter.barrier5bHandoffActive = false;
              stuckRouter.seeThroughFenceRevUsed = false;
              stuckRouter.neverMovedZeroRevSec = 0.0;
              stuckRouter.trafficSandwichVetoCount = 0;
              stuckRouter.trafficSandwichFirstVetoClockSec = -999.0;
              if (H_5c && typeof H_5c.setTriedPlaybooks === "function") H_5c.setTriedPlaybooks([]);
            }
            // FSM v232k (#2990 E341 P1 #4): ONLY reset `courtyard5c4Events` on genuine open-street `5a` cruise
            // (`boldExitToRoadSec <= 0 && roadFrac >= 0.38 && cleanCruiseSec >= 3.0`) so short `17..22 m/s` sprints
            // across a 10m fenced courtyard in `5b` NEVER wipe the 30s courtyard ping-pong counter!
            if (
              boldExitToRoadSec <= 0 &&
              readFinite(obs.roadFrac, 0.0) >= 0.38 &&
              stuckRouter.cleanCruiseSec >= 3.0 &&
              stuckRouter.courtyard5c4Events.length > 0
            ) {
              stuckRouter.courtyard5c4Events = [];
            }
          } else {
            stuckRouter.cleanCruiseSec = 0.0;
            stuckRouter.cleanCruiseDispM = 0.0;
          }
          // FSM v233e (#3243 E367 c06) + FSM v233g (#3268 E371 P0):
          // Accumulate continuous clean `5a` open-road cruise (`>= 4.0s`) OR brisk city-avenue asphalt travel
          // (`spd >= 6.0 && roadFrac >= 0.22 && !l5Locked5c` for `>= 2.0s`, e.g. E371 c05 `西北第十四大街`), while
          // off-asphalt dirt construction compounds (`E367 c06`, `roadFrac=0.00..0.19`, `maxFastAsph=0.16s`) NEVER wipe!
          if (
            boldExitToRoadSec <= 0 &&
            !l5Locked5c &&
            !dynTruth.physStuckPushing &&
            dynTruth.physSeatedInCar === true &&
            dynTruth.physEngineActive === true &&
            dynTruth.physMoving === true &&
            dynTruth.physSpeedMps >= 2.5 &&
            dynTruth.physBestClearM >= 3.5 &&
            (!hasRoadFrac || roadFrac >= 0.28)
          ) {
            stuckRouter.compoundCruiseCleanSec = (Number(stuckRouter.compoundCruiseCleanSec) || 0.0) + dt;
            if (stuckRouter.compoundCruiseCleanSec >= 4.0 && Array.isArray(stuckRouter.compoundRevEvents) && stuckRouter.compoundRevEvents.length > 0) {
              stuckRouter.compoundRevEvents = [];
            }
          } else if (boldExitToRoadSec > 0 || l5Locked5c || dynTruth.physStuckPushing || dynTruth.physSpeedMps < 1.5 || (hasRoadFrac && roadFrac < 0.22)) {
            stuckRouter.compoundCruiseCleanSec = 0.0;
          }
          if (
            boldRevLeftSec <= 0 &&
            !dynTruth.physStuckPushing &&
            dynTruth.physSeatedInCar === true &&
            dynTruth.physEngineActive === true &&
            dynTruth.physMoving === true &&
            dynTruth.physSpeedMps >= 6.0 &&
            (!hasRoadFrac || roadFrac >= 0.22)
          ) {
            stuckRouter.compoundFastAsphaltSec = (Number(stuckRouter.compoundFastAsphaltSec) || 0.0) + dt;
            if (stuckRouter.compoundFastAsphaltSec >= 2.0 && Array.isArray(stuckRouter.compoundRevEvents) && stuckRouter.compoundRevEvents.length > 0) {
              stuckRouter.compoundRevEvents = [];
            }
          } else if (dynTruth.physSpeedMps < 2.0 || (hasRoadFrac && roadFrac < 0.20)) {
            stuckRouter.compoundFastAsphaltSec = 0.0;
          }
          // FSM v232q (#3097 E351 c07 Stopped-Truck Bumper Push -> Fast `<= 3.0s` `5c-2` Traffic Lane-Cut):
          // Pushing forward (`prevFwdR2 >= 0.25`) stalled (`!physMoving || physSpeedMps < 0.35`) behind a stopped
          // vehicle (`center < 2.2m` or close lead car) with an open adjacent lane / dynamic vehicle presence triggers
          // `5c-2` reverse + lane-cut at `>= 2.80s` (preserving brief `<= 2.5s` red-light / launch pauses)!
          const frontDistTailgate = (tr5c && Number.isFinite(Number(tr5c.frontNearestDist)) && Number(tr5c.frontNearestDist) > 0.001)
            ? Number(tr5c.frontNearestDist)
            : 99.0;
          const maxOuterLane5c = fwdArcsCruise5c
            ? Math.max(
                readFinite(fwdArcsCruise5c[0], 0.0), readFinite(fwdArcsCruise5c[1], 0.0),
                readFinite(fwdArcsCruise5c[5], 0.0), readFinite(fwdArcsCruise5c[6], 0.0)
              )
            : 0.0;
          const centerBlockedTailgate = Boolean(
            dynTruth.physBestClearM < 2.2 ||
            (fwdArcsCruise5c && centerInnerMax5c < 2.0) ||
            frontDistTailgate < 0.28
          );
          const trafficTailgateEvidence = Boolean(
            trafficBox5cNow ||
            dynCells5c >= 20 ||
            frontDistTailgate < 0.35 ||
            (fwdArcsCruise5c && centerInnerMax5c < 2.0 && maxOuterLane5c >= 3.0)
          );
          const trafficTailgateTick = Boolean(
            !inFinalBayHomingBold &&
            dynTruth.physSeatedInCar === true &&
            dynTruth.physEngineActive === true &&
            (!dynTruth.physMoving || dynTruth.physSpeedMps < 0.35) &&
            prevFwdR2 >= 0.25 &&
            prevRevL2 < 0.10 &&
            centerBlockedTailgate &&
            trafficTailgateEvidence
          );
          if (trafficTailgateTick) {
            stuckRouter.trafficTailgatePinSec += dt;
          } else if (dynTruth.physMoving && dynTruth.physSpeedMps >= 1.5 && clearEnoughCleanCruise) {
            stuckRouter.trafficTailgatePinSec = 0.0;
          } else {
            stuckRouter.trafficTailgatePinSec = Math.max(0.0, stuckRouter.trafficTailgatePinSec - dt * 1.5);
          }
          // FSM v232j (#2965 P0 #2 — High-Centered / Tilted Barrier Beaching Detector):
          // Track `>= 2.0s` zero-speed tilted/blocked beaching so `5c-5` rocking -> `5c-6`/`5d` bailout triggers even if `physStuckPushing` lags!
          const tiltedOrBlockedZeroSpd = Boolean(
            dynTruth.physSeatedInCar === true &&
            dynTruth.physEngineActive === true &&
            !dynTruth.physMoving &&
            dynTruth.physSpeedMps < 0.3 &&
            (l5Locked5c || bevPitchAbs5c >= 15.0 || rollDeg5c >= 18.0 || dynTruth.physBestClearM < 1.2)
          );
          if (tiltedOrBlockedZeroSpd) {
            stuckRouter.tiltedBeachedSec += dt;
          } else if (dynTruth.physMoving && dynTruth.physSpeedMps >= 1.5) {
            stuckRouter.tiltedBeachedSec = 0.0;
          }
          // FSM v232m (#3065/#3066 E347 c03/c04 Low-Barrier / Bumper Nose-Wedge Detector):
          // Catch low yellow Jersey barriers (`fwd=2.5..7.5m`, `l5=false`, `physStuckPushing=false`) where throttle
          // (`prevFwdR2 >= 0.25`) produces zero displacement (`!physMoving`, `mm < 0.45`, `flow < 0.0075`) with
          // corroborated running engine (`physEngineActive`, `everMovedLatch`, `lowBarrierConfirmedRunning`, or
          // sustained `audio.engineRpm >= 0.38` for `>= 0.65s`). Dispatches crisp `5c-4` reverse within `<= 2.5s`!
          if (dynTruth.physEngineActive === true || everMovedLatch === true) {
            stuckRouter.lowBarrierConfirmedRunning = true;
            stuckRouter.lowBarrierRevConfirmedDead = false;
          }
          const lowBarrierZeroMotionTick = Boolean(
            !trafficTailgateTick &&
            dynTruth.physSeatedInCar === true &&
            !dynTruth.physMoving &&
            dynTruth.physSpeedMps < 0.3 &&
            prevFwdR2 >= 0.25 &&
            prevRevL2 < 0.10 &&
            (!hasMm || mmDiff < 0.45) &&
            (!hasFlow || flowMag < 0.0075)
          );
          if (lowBarrierZeroMotionTick && hasAudRpmPre && audRpmPre >= 0.38) {
            stuckRouter.lowBarrierRpmSec += dt;
          } else if (dynTruth.physMoving && dynTruth.physSpeedMps >= 1.5) {
            stuckRouter.lowBarrierRpmSec = 0.0;
          } else {
            stuckRouter.lowBarrierRpmSec = Math.max(0.0, stuckRouter.lowBarrierRpmSec - dt * 1.5);
          }
          if (lowBarrierZeroMotionTick) {
            stuckRouter.lowBarrierPinSec += dt;
          } else if (dynTruth.physMoving && dynTruth.physSpeedMps >= 1.5) {
            stuckRouter.lowBarrierPinSec = 0.0;
            stuckRouter.lowBarrierDeadVetoSec = 0.0;
            stuckRouter.lowBarrierRevConfirmedDead = false;
          } else {
            stuckRouter.lowBarrierPinSec = Math.max(0.0, stuckRouter.lowBarrierPinSec - dt * 1.5);
          }
        }
        const tiltedBeached5cNow = Boolean((stuckRouter.tiltedBeachedSec + 1e-6) >= 2.0 && (bevPitchAbs5c >= 15.0 || rollDeg5c >= 18.0));
        const bevRevClear5c = (bev5c && Number.isFinite(Number(bev5c.bestRevClearM))) ? Number(bev5c.bestRevClearM) : 4.0;
        const lowBarrierZeroMotionNow = Boolean(
          !(stuckRouter.trafficTailgatePinSec > 0.0) &&
          dynTruth.physSeatedInCar === true &&
          !dynTruth.physMoving &&
          dynTruth.physSpeedMps < 0.3 &&
          prevFwdR2 >= 0.25 &&
          prevRevL2 < 0.10 &&
          (!hasMm || mmDiff < 0.45) &&
          (!hasFlow || flowMag < 0.0075)
        );
        const lowBarrierRunningProofNow = Boolean(
          !stuckRouter.lowBarrierRevConfirmedDead && (
            dynTruth.physEngineActive === true ||
            everMovedLatch === true ||
            stuckRouter.lowBarrierConfirmedRunning === true ||
            (hasAudRpmPre && audRpmPre >= 0.38 && (stuckRouter.lowBarrierRpmSec + 1e-6) >= 0.65)
          )
        );
        const effLowBarrierPinSec = Math.max(
          stuckRouter.lowBarrierPinSec,
          (!dynTruth.physEngineActive && lowBarrierZeroMotionNow) ? dynTruth.physDeadEngineSec : 0.0
        );
        const tiltedOrRolled5cNow = Boolean(bevPitchAbs5c >= 15.0 || rollDeg5c >= 18.0);
        const lowBarrierRearOpen5c = Boolean(bevRevClear5c >= 1.2 || dynTruth.physBestRevDir !== 0);
        const trafficTailgatePin5cNow = Boolean(
          !inFinalBayHomingBold &&
          dynTruth.physSeatedInCar === true &&
          dynTruth.physEngineActive === true &&
          (stuckRouter.trafficTailgatePinSec + 1e-6) >= 2.80
        );
        const lowBarrierPin5cNow = Boolean(
          !stuckRouter.lowBarrierRevConfirmedDead &&
          !tiltedOrRolled5cNow &&
          lowBarrierRunningProofNow &&
          (effLowBarrierPinSec + 1e-6) >= 1.60 &&
          (lowBarrierRearOpen5c || (stuckRouter.lowBarrierConfirmedRunning === true && hasAudRpmPre && audRpmPre >= 0.38))
        );

        // FSM v232k (#2990 E341 P1 #4 — Enclosed Courtyard `5c-4 <-> 5b` 12x Ping-Pong Breaker):
        // Track rolling 30s `5c-4` cycles + HUD distance drop (`< 25m`): at `>= 4` cycles, sweep `5b` wide (`+90°/-90°`
        // toward widest open BEV gap `bestOpenBearing`); at `>= 6` cycles without escaping, bail cleanly via `5d`!
        const readHudDestDistM5c = (obsD) => {
          if (!obsD || typeof obsD !== "object") return null;
          const directD = [obsD.hudDistM, obsD.hudDestDistM, obsD.gpsDistM, obsD.destDistM, obsD.minimapDestDistM];
          for (let di = 0; di < directD.length; di++) {
            if (directD[di] !== undefined && directD[di] !== null && Number.isFinite(Number(directD[di])) && Number(directD[di]) > 0) {
              return Number(directD[di]);
            }
          }
          const rtD = (obsD.route && typeof obsD.route === "object") ? obsD.route : null;
          if (rtD) {
            const rtFields = [rtD.distM, rtD.distanceM, rtD.hudDistM];
            for (let rfi = 0; rfi < rtFields.length; rfi++) {
              if (rtFields[rfi] !== undefined && rtFields[rfi] !== null && Number.isFinite(Number(rtFields[rfi])) && Number(rtFields[rfi]) > 0) {
                return Number(rtFields[rfi]);
              }
            }
          }
          const ocrD = readOcrCombined(obsD);
          if (ocrD) {
            const mM = ocrD.match(/(\d+(?:\.\d+)?)\s*(?:公尺|米|m\b)/i);
            if (mM) {
              const vM = Number(mM[1]);
              if (Number.isFinite(vM) && vM > 0 && vM <= 20000) return vM;
            }
            const mMi = ocrD.match(/(\d+(?:\.\d+)?)\s*(?:英里|mi\b)/i);
            if (mMi) {
              const vMi = Number(mMi[1]);
              if (Number.isFinite(vMi) && vMi > 0 && vMi <= 20) return vMi * 1609.34;
            }
            const mKm = ocrD.match(/(\d+(?:\.\d+)?)\s*(?:公里|km\b)/i);
            if (mKm) {
              const vKm = Number(mKm[1]);
              if (Number.isFinite(vKm) && vKm > 0 && vKm <= 25) return vKm * 1000.0;
            }
          }
          return null;
        };
        const recordCourtyard5c4Cycle = (obsC) => {
          const curDistC = readHudDestDistM5c(obsC);
          const keptC = [];
          const prevEvs = Array.isArray(stuckRouter.courtyard5c4Events) ? stuckRouter.courtyard5c4Events : [];
          for (let ci = 0; ci < prevEvs.length; ci++) {
            const evC = prevEvs[ci];
            if (evC && (stuckRouter.clockSec - evC.t) <= 30.0) {
              keptC.push(evC);
            }
          }
          keptC.push({ t: stuckRouter.clockSec, distM: curDistC });
          let oldestDistC = null;
          for (let ci = 0; ci < keptC.length; ci++) {
            if (keptC[ci].distM !== null && Number.isFinite(keptC[ci].distM)) {
              oldestDistC = keptC[ci].distM;
              break;
            }
          }
          if (oldestDistC !== null && curDistC !== null && (oldestDistC - curDistC) >= 25.0) {
            stuckRouter.courtyard5c4Events = [{ t: stuckRouter.clockSec, distM: curDistC }];
            return { count: 1, distDropM: oldestDistC - curDistC };
          }
          stuckRouter.courtyard5c4Events = keptC;
          if (keptC.length >= 4) {
            stuckRouter.courtyardSweepSign = -stuckRouter.courtyardSweepSign;
          }
          return {
            count: keptC.length,
            distDropM: (oldestDistC !== null && curDistC !== null) ? (oldestDistC - curDistC) : 0.0,
          };
        };
        // FSM v233e (#3243 E367 c06 Enclosed-Compound Bounce Anti-Livelock):
        // Track distinct non-bay `5c-4` reverse episodes over a rolling 90s window (deduped >= 1.5s apart).
        // NEVER wiped by `realEscapeMoveSec` or `runningDrivableAntiSuicide5d`; ONLY reset by `>= 4.0s` continuous
        // clean `5a` cruise OR `>= 40m` net live GPS distance reduction!
        const recordCompoundRevEvent = (obsCp) => {
          const curDistCp = readHudDestDistM5c(obsCp);
          const prevCp = Array.isArray(stuckRouter.compoundRevEvents) ? stuckRouter.compoundRevEvents : [];
          // FSM v233g (#3268 E371 c03/c05/c09): Normal city traffic/intersection reverse maneuvers on open
          // city asphalt (`roadFrac >= 0.25` with open forward/rear street clearance) MUST NOT accumulate
          // enclosed-compound bounce strikes!
          const openCityAsphaltManeuverCp = Boolean(
            hasRoadFrac &&
            roadFrac >= 0.25 &&
            openRear6aNow &&
            (dynTruth.physBestClearM >= 3.0 || (bayArcs6a.hasArcs && bayArcs6a.maxAnyM >= 4.5))
          );
          if (openCityAsphaltManeuverCp) {
            const spanSkip = prevCp.length >= 2 ? (stuckRouter.clockSec - readFinite(prevCp[0].t, stuckRouter.clockSec)) : 0.0;
            return { count: prevCp.length, spanSec: spanSkip, distDropM: 0.0 };
          }
          const keptCp = [];
          for (let ci = 0; ci < prevCp.length; ci++) {
            const evCp = prevCp[ci];
            if (evCp && (stuckRouter.clockSec - evCp.t) <= 90.0) {
              keptCp.push(evCp);
            }
          }
          const lastT = keptCp.length > 0 ? readFinite(keptCp[keptCp.length - 1].t, -999.0) : -999.0;
          if ((stuckRouter.clockSec - lastT) >= 1.5) {
            keptCp.push({ t: stuckRouter.clockSec, distM: curDistCp });
          }
          let oldestDistCp = null;
          for (let ci = 0; ci < keptCp.length; ci++) {
            if (keptCp[ci].distM !== null && Number.isFinite(Number(keptCp[ci].distM))) {
              oldestDistCp = Number(keptCp[ci].distM);
              break;
            }
          }
          if (oldestDistCp !== null && curDistCp !== null && (oldestDistCp - curDistCp) >= 40.0) {
            stuckRouter.compoundRevEvents = [{ t: stuckRouter.clockSec, distM: curDistCp }];
            return { count: 1, spanSec: 0.0, distDropM: oldestDistCp - curDistCp };
          }
          stuckRouter.compoundRevEvents = keptCp;
          const spanCp = keptCp.length >= 2 ? (stuckRouter.clockSec - readFinite(keptCp[0].t, stuckRouter.clockSec)) : 0.0;
          return {
            count: keptCp.length,
            spanSec: spanCp,
            distDropM: (oldestDistCp !== null && curDistCp !== null) ? (oldestDistCp - curDistCp) : 0.0,
          };
        };

        // Helper: select best UNTRIED `5c-1..5c-6` playbook from diagnostic signals & escalation order
        const selectPlaybook5c0 = () => {
          const tried = stuckRouter.triedPlaybooks;
          const notTried = (code) => tried.indexOf(code) < 0;
          if (flipped5cNow && notTried("5c-6")) return "5c-6";
          if (lowBarrierPin5cNow && !tiltedBeached5cNow) {
            if (lowBarrierRearOpen5c && notTried("5c-4")) return "5c-4";
            if (!lowBarrierRearOpen5c && notTried("5c-5")) return "5c-5";
          }
          if ((highCenter5cNow || tiltedBeached5cNow) && notTried("5c-5")) return "5c-5";
          if ((trafficBox5cNow || trafficTailgatePin5cNow) && !allFwdBoxedOpenRear5c && notTried("5c-2")) return "5c-2";
          if (insideCorner5cNow && notTried("5c-3")) return "5c-3";
          if (sideScrape5cNow && notTried("5c-1")) return "5c-1";
          if (notTried("5c-4") && !(lowBarrierPin5cNow && !lowBarrierRearOpen5c)) return "5c-4";
          const escalationOrder = ["5c-5", "5c-3", "5c-2", "5c-1", "5c-6"];
          for (let ei = 0; ei < escalationOrder.length; ei++) {
            if (escalationOrder[ei] === "5c-2" && openRoadCenterAhead5c) continue;
            if (notTried(escalationOrder[ei])) return escalationOrder[ei];
          }
          return null;
        };

        // FSM v232o (#3083 E349 c02 `0.3m` Open-Bay Door-Jamb Creep vs Closed `PURE LUBE` Shutter):
        // Inspect `bev.fwdArcClearM[1..5]`: an open Pay 'n' Spray garage bay shows a deep `>= 5.0m` cavity
        // (`6..15.5m` rays), whereas a genuine closed adjacent shutter (`PURE LUBE`) is a solid wall (`< 2.8m`).
        // NEVER fire `pos:bay_shutter_perimeter_bypass` on Hit #1 OR when an open bay cavity exists (`max >= 5.0m`,
        // live or within `1.50s` rolling memory bridging L5 bumper-contact `[0..0]` dropouts!). Instead back out
        // gently `~1.20s` and creep smoothly (`pos:open_bay_jamb_creep`, `r2=0.20..0.24`, `|lx|<=0.45`) straight
        // along the deepest open forward ray (`bestFwdArcIdx`) directly into the open Pay 'n' Spray bay!
        const readBayCenterArcs6a = (bevObj) => {
          const arcs = (bevObj && Array.isArray(bevObj.fwdArcClearM) && bevObj.fwdArcClearM.length >= 7)
            ? bevObj.fwdArcClearM
            : null;
          if (!arcs) {
            return {
              hasArcs: false, maxCenterM: 0.0, maxCenterInnerM: 0.0, maxAnyM: 0.0,
              leftWingM: 0.0, rightWingM: 0.0, widerWingDir: 0, bestIdx: 3, bestSteer: 0.0,
            };
          }
          let maxAnyM = 0.0;
          for (let ai = 0; ai < 7; ai++) {
            const vAll = Math.max(0.0, readFinite(arcs[ai], 0.0));
            if (vAll > maxAnyM) maxAnyM = vAll;
          }
          const leftWingM = Math.max(Math.max(0.0, readFinite(arcs[1], 0.0)), Math.max(0.0, readFinite(arcs[2], 0.0)));
          const rightWingM = Math.max(Math.max(0.0, readFinite(arcs[4], 0.0)), Math.max(0.0, readFinite(arcs[5], 0.0)));
          const widerWingDir = (Math.max(leftWingM, rightWingM) >= 5.0 && Math.abs(rightWingM - leftWingM) >= 2.0)
            ? (rightWingM > leftWingM ? 1 : -1)
            : 0;
          let maxM = -1.0;
          let maxInnerM = 0.0;
          let bestIdx = 3;
          for (let ai = 1; ai <= 5; ai++) {
            const v = Math.max(0.0, readFinite(arcs[ai], 0.0));
            if (ai >= 2 && ai <= 4 && v > maxInnerM) maxInnerM = v;
            if (v > maxM + 1e-6 || (Math.abs(v - maxM) <= 1e-6 && Math.abs(ai - 3) < Math.abs(bestIdx - 3))) {
              maxM = v;
              bestIdx = ai;
            }
          }
          const clampedMax = Math.max(0.0, maxM);
          const thresh = clampedMax >= 5.0 ? Math.max(5.0, clampedMax - 1.5) : Math.max(0.5, clampedMax - 0.8);
          let wSum = 0.0;
          let iSum = 0.0;
          for (let ai = 1; ai <= 5; ai++) {
            const v = Math.max(0.0, readFinite(arcs[ai], 0.0));
            if (v >= thresh) {
              wSum += v;
              iSum += v * ai;
            }
          }
          const centroidIdx = wSum > 0.0 ? (iSum / wSum) : bestIdx;
          const bestSteer = clamp((centroidIdx - 3.0) * 0.22, -0.45, 0.45);
          return {
            hasArcs: true,
            maxCenterM: clampedMax,
            maxCenterInnerM: maxInnerM,
            maxAnyM,
            leftWingM,
            rightWingM,
            widerWingDir,
            bestIdx,
            bestSteer,
          };
        };
        const bayArcs6a = readBayCenterArcs6a(bev5c);
        const revArcs6aPre = (bev5c && Array.isArray(bev5c.revArcClearM) && bev5c.revArcClearM.length >= 3) ? bev5c.revArcClearM : null;
        const maxRev6aPre = revArcs6aPre
          ? Math.max(readFinite(revArcs6aPre[0], 0.0), readFinite(revArcs6aPre[1], 0.0), readFinite(revArcs6aPre[2], 0.0))
          : 0.0;
        const centerRev6aPre = revArcs6aPre ? readFinite(revArcs6aPre[1], 0.0) : 0.0;
        const openRear6aNow = Boolean(revArcs6aPre && maxRev6aPre >= 2.5 && centerRev6aPre >= 2.0);
        // FSM v233e (#3243 E367 c06 Enclosed-Compound Bounce Anti-Livelock):
        // Break 360° fenced construction-compound bounce livelocks (>= 8 `5c-4` reverse episodes over >= 35.0s with
        // ZERO >= 4.0s continuous clean `5a` cruise and ZERO >= 40m net GPS progress), ONLY once stopped/creeping
        // (`physSpeedMps < 2.0 && (!physMoving || physSpeedMps < 1.0)`) and NEVER in bay homing or on fast roads!
        if (inActivePlaybook5c) {
          stuckRouter.compoundCruiseCleanSec = 0.0;
        }
        const compEvsNow = Array.isArray(stuckRouter.compoundRevEvents) ? stuckRouter.compoundRevEvents : [];
        let compOldestDistM = null;
        for (let cei = 0; cei < compEvsNow.length; cei++) {
          if (compEvsNow[cei] && compEvsNow[cei].distM !== null && Number.isFinite(Number(compEvsNow[cei].distM))) {
            compOldestDistM = Number(compEvsNow[cei].distM);
            break;
          }
        }
        const compCurDistM = readHudDestDistM5c(obs);
        const compGpsProgressed40m = Boolean(
          compOldestDistM !== null && compCurDistM !== null && (compOldestDistM - compCurDistM) >= 40.0
        );
        if (compGpsProgressed40m && stuckRouter.compoundRevEvents.length > 0) {
          stuckRouter.compoundRevEvents = [];
        }
        const compSpanNow = (stuckRouter.compoundRevEvents && stuckRouter.compoundRevEvents.length >= 2)
          ? (stuckRouter.clockSec - readFinite(stuckRouter.compoundRevEvents[0].t, stuckRouter.clockSec))
          : 0.0;
        // FSM v233g (#3268 E371 c03/c05/c09 P0 — 1-Frame `spd=0` Dropout Anti-Suicide Cure):
        // Track continuous sustained zero-motion (`physSpeedMps < 1.0 && !physMoving && (!hasMm || mmDiff < 1.5)`).
        // `compoundBounceLivelockNow` MUST NEVER fire on `mm >= 1.5` (e.g. E371 c03 mm=18.4, c05 mm=32.45, c09 mm=4.26),
        // MUST NEVER bypass `fastMovingNow5d`, and MUST require BOTH `compoundStoppedSec >= 1.20` AND
        // `physStuckSec >= 2.0` (when `obs.dynamicTruth.physStuckSec` is explicitly provided)!
        if (dynTruth.physSpeedMps < 1.0 && !dynTruth.physMoving && (!hasMm || mmDiff < 1.5)) {
          stuckRouter.compoundStoppedSec = (Number(stuckRouter.compoundStoppedSec) || 0.0) + dt;
        } else {
          stuckRouter.compoundStoppedSec = 0.0;
        }
        const hasExplicitPhysStuck5c = Boolean(
          obs.dynamicTruth && typeof obs.dynamicTruth === "object" &&
          obs.dynamicTruth.physStuckSec !== undefined && obs.dynamicTruth.physStuckSec !== null &&
          Number.isFinite(Number(obs.dynamicTruth.physStuckSec))
        );
        const compoundPhysStuckOk = !hasExplicitPhysStuck5c || dynTruth.physStuckSec >= 2.0;
        const isCompoundBounceStoppedReady = Boolean(
          !inFinalBayHomingBold &&
          !compGpsProgressed40m &&
          !fastMovingNow5d &&
          dynTruth.physSpeedMps < 1.0 &&
          !dynTruth.physMoving &&
          (!hasMm || mmDiff < 1.5) &&
          stuckRouter.compoundStoppedSec >= 1.20 &&
          compoundPhysStuckOk
        );
        const compoundBounceLivelockNow = Boolean(
          isCompoundBounceStoppedReady &&
          stuckRouter.compoundRevEvents &&
          stuckRouter.compoundRevEvents.length >= 8 &&
          compSpanNow >= 35.0
        );
        // FSM v233c (#3221 E364 c02/c04/c06/c07): Shared universal anti-suicide 5d bailout predicate used at ALL 4
        // non-bay `5d` bailout sites (`3-round`, `5b-barrier`, `courtyard-6` x2) — NEVER requires `roadFrac >= 0.25`!
        // Unconditionally vetoes brisk translation (`fastMovingNow5d`: `>= 3.0 m/s` or `mm >= 5.0`), while strictly
        // bounding ALL slow/paused vetoes to `openIntersectionVetoCount < 2` (ZERO enclosed-courtyard livelock!).
        const openFwdClear5d = Boolean(
          bayArcs6a.hasArcs
            ? (bayArcs6a.maxAnyM >= 3.5 && centerInnerMax5cPre >= 3.0)
            : (dynTruth.physBestClearM >= 3.5)
        );
        const recentRealMotion5d = Boolean(
          (stuckRouter.clockSec - readFinite(stuckRouter.lastHealthyMovingClockSec, -999.0)) <= 18.0
        );
        const hudDist6aNow = readHudDestDistM5c(obs);
        if (hudDist6aNow !== null && Number.isFinite(hudDist6aNow) && hudDist6aNow > 0) {
          stuckRouter.lastKnownHudDistM = hudDist6aNow;
        }
        const effHudDist5d = (hudDist6aNow !== null && Number.isFinite(hudDist6aNow) && hudDist6aNow > 0)
          ? hudDist6aNow
          : ((stuckRouter.lastKnownHudDistM !== null && Number.isFinite(Number(stuckRouter.lastKnownHudDistM)) && Number(stuckRouter.lastKnownHudDistM) > 0) ? Number(stuckRouter.lastKnownHudDistM) : null);
        // FSM v233i (#3288 E374 c06 `151m` Red-Light Traffic-Sandwich & Final-`350m` Home-Stretch Anti-Suicide Cure):
        // NEVER bail out (`dead_engine_bailout_tri`) of a healthy upright running car (`physEngineActive && physDeadEngineSec<=0.05 && !flipped`)
        // with open rear (`rev >= 2.5m`) on a paved avenue during:
        //   (a) final `<= 350m` Pay 'n' Spray home stretch (bounded <=4 vetoes / <=45s anti-livelock!), OR
        //   (b) short open-avenue traffic sandwich (`roadFrac >= 0.35`, dynamic traffic present, moved `mm >= 4.0` within last `12s`,
        //       bounded <=3 vetoes / <=25s anti-livelock!).
        // Escalates immediately into alternating FULL-LOCK `|lx|=1.0` reverse-swing + opposite turnout (`0% r2+l2`)!
        const hasLiveGpsRoute5d = Boolean(
          liveDestInMinimap ||
          Number(obs.minimapGpsConf || 0) >= 0.45 ||
          (obs.route && obs.route.active === true)
        );
        const healthyOpenRearStreet5d = Boolean(
          !compoundBounceLivelockNow &&
          !inFinalBayHomingBold &&
          uprightRunningMob5c &&
          dynTruth.physDeadEngineSec <= 0.05 &&
          openRear6aNow &&
          (!hasRoadFrac || roadFrac >= 0.28)
        );
        const tsElapsedSinceFirstVeto = (
          stuckRouter.trafficSandwichVetoCount > 0 &&
          Number.isFinite(Number(stuckRouter.trafficSandwichFirstVetoClockSec)) &&
          Number(stuckRouter.trafficSandwichFirstVetoClockSec) >= 0
        ) ? (stuckRouter.clockSec - Number(stuckRouter.trafficSandwichFirstVetoClockSec)) : 0.0;
        const final350mHomeStretchVeto5d = Boolean(
          healthyOpenRearStreet5d &&
          hasLiveGpsRoute5d &&
          effHudDist5d !== null &&
          effHudDist5d <= 350.0 &&
          (stuckRouter.trafficSandwichVetoCount || 0) < 4 &&
          tsElapsedSinceFirstVeto <= 45.0
        );
        const recentMm4Traffic5d = Boolean(
          (stuckRouter.clockSec - readFinite(stuckRouter.lastMm4MoveClockSec, -999.0)) <= 12.0
        );
        const dynTrafficPresent5d = Boolean(
          trafficBox5cNow ||
          dynCells5c >= 40 ||
          (bev5c && Number(bev5c.trackCount) >= 1)
        );
        const trafficSandwichVeto5d = Boolean(
          healthyOpenRearStreet5d &&
          hasRoadFrac && roadFrac >= 0.35 &&
          recentMm4Traffic5d &&
          dynTrafficPresent5d &&
          (stuckRouter.trafficSandwichVetoCount || 0) < 3 &&
          tsElapsedSinceFirstVeto <= 25.0
        );
        const trafficOrHomeStretchVeto5d = Boolean(final350mHomeStretchVeto5d || trafficSandwichVeto5d);
        const recordAntiSuicideVeto5d = () => {
          if (trafficOrHomeStretchVeto5d) {
            if ((stuckRouter.trafficSandwichVetoCount || 0) === 0) {
              stuckRouter.trafficSandwichFirstVetoClockSec = stuckRouter.clockSec;
            }
            stuckRouter.trafficSandwichVetoCount = (stuckRouter.trafficSandwichVetoCount || 0) + 1;
            stuckRouter.trafficSandwichSteerSign = -(stuckRouter.trafficSandwichSteerSign || 1);
          } else {
            stuckRouter.openIntersectionVetoCount = (stuckRouter.openIntersectionVetoCount || 0) + 1;
          }
        };
        const runningDrivableAntiSuicide5d = Boolean(
          !compoundBounceLivelockNow &&
          !inFinalBayHomingBold &&
          uprightRunningMob5c && (
            fastMovingNow5d ||
            trafficOrHomeStretchVeto5d || (
              (stuckRouter.openIntersectionVetoCount || 0) < 2 && (
                (activelyMovingNow5d && openFwdClear5d) ||
                (openFwdClear5d && openRear6aNow && (recentRealMotion5d || (hasMm && mmDiff >= 1.5)))
              )
            )
          )
        );
        // FSM v232v (#3153 E356 c02): When ALL 7 forward arcs are blocked (`<= 1.50m`) with wide-open rear
        // (`rev >= 2.5m`), there is no adjacent open lane for `5c-2` — route straight to `5c-4` straight-back!
        const allFwdBoxedOpenRear5c = Boolean(
          !inFinalBayHomingBold &&
          bayArcs6a.hasArcs &&
          bayArcs6a.maxAnyM <= 1.50 &&
          openRear6aNow
        );
        const nearBay30m6aNow = Boolean(
          (inFinalBayHomingBold && (hudDist6aNow === null || hudDist6aNow <= 30.0)) ||
          (hudDist6aNow !== null && hudDist6aNow <= 30.0 && (liveDestInMinimap || stuckRouter.bayJambCreepLeftSec > 0.0 || stuckRouter.bayShutterBypassLeftSec > 0.0))
        );
        const healthyOpenRearBay6a = Boolean(
          inFinalBayHomingBold &&
          (hudDist6aNow === null || hudDist6aNow <= 25.0) &&
          dynTruth.physEngineActive === true &&
          openRear6aNow
        );
        const bayShutterHitCap6a = healthyOpenRearBay6a ? 7 : 4;
        const openBayCavity6aNow = Boolean(nearBay30m6aNow && bayArcs6a.hasArcs && bayArcs6a.maxCenterM >= 5.0);
        if (openBayCavity6aNow) {
          const weakOppositeFlicker6a = Boolean(
            stuckRouter.bayOpenCavitySec > 0.0 &&
            bayArcs6a.maxCenterM < 7.0 &&
            (bayArcs6a.bestSteer * stuckRouter.bayOpenCavitySteer) < -0.02
          );
          stuckRouter.bayOpenCavitySteer = weakOppositeFlicker6a
            ? clamp(0.65 * stuckRouter.bayOpenCavitySteer + 0.35 * bayArcs6a.bestSteer, -0.45, 0.45)
            : bayArcs6a.bestSteer;
          // FSM v232u (#3134 E355 c06): Hold open-bay memory 3.50s so a 0.55s jamb pin + 2.0s straight-ish
          // back-out always remembers the open red doorway direction (still wiped 3x fast by solidWallWipeNow)!
          stuckRouter.bayOpenCavitySec = 3.50;
        } else if (nearBay30m6aNow && stuckRouter.bayOpenCavitySec > 0.0) {
          const solidWallWipeNow = Boolean(
            !inActivePlaybook5c &&
            bayArcs6a.hasArcs &&
            bayArcs6a.maxAnyM > 0.55 &&
            bayArcs6a.maxCenterM < 2.8
          );
          stuckRouter.bayOpenCavitySec = Math.max(
            0.0,
            stuckRouter.bayOpenCavitySec - (solidWallWipeNow ? (dt * 3.0) : dt)
          );
        }
        const armBay6aHitRecovery = (bayNavVal, forceStraightJambBackout) => {
          // FSM v232p (#3090 E350 c03) + FSM v232u (#3134 E355 c06 0.5m near-sell double-sell cure):
          // (1) Prefer decisively wider open BEV wing (`>= 5.0m` & `>= 2.0m` margin) over saturated `nav=±1.0`.
          // (2) On a `6a` nose-buried jamb pin (`maxAnyM <= 0.60m`) with wide-open rear (`rev >= 2.5m`), run a
          //     clean straight-ish `2.00s` back-out (`|lx| <= 0.22, l2 = 0.60, r2 = 0`) + re-aim into the open bay
          //     instead of weak `1.20s`/`l2=0.50` micro-reverse -> perimeter yeet!
          const baySideDir = bayArcs6a.widerWingDir !== 0 ? bayArcs6a.widerWingDir : (bayNavVal >= 0 ? 1 : -1);
          const openCavityActive = Boolean(openBayCavity6aNow || stuckRouter.bayOpenCavitySec > 0.0);
          const jambPinOpenRearNow = Boolean(
            forceStraightJambBackout === true ||
            (bayArcs6a.hasArcs && bayArcs6a.maxAnyM <= 0.60 && openRear6aNow)
          );
          const allowPerimeterBypass = Boolean(
            stuckRouter.bayShutterHitCount >= 2 &&
            !openCavityActive &&
            !(jambPinOpenRearNow && stuckRouter.bayShutterHitCount >= 4)
          );
          if (allowPerimeterBypass) {
            stuckRouter.bayJambStraightRevActive = false;
            stuckRouter.bayShutterBypassDir = baySideDir;
            stuckRouter.bayShutterBypassLeftSec = 3.5;
            stuckRouter.bayJambCreepLeftSec = 0.0;
            boldRevDir = -baySideDir;
            boldCommittedRevDir = boldRevDir;
            boldRevSteerMag = 0.85;
            boldRevLeftSec = stuckRouter.bayShutterHitCount >= 3 ? 2.10 : 1.65;
            boldTurnoutLeftSec = 0.0;
            boldRevCooldownSec = 0.60;
          } else {
            stuckRouter.bayShutterBypassLeftSec = 0.0;
            stuckRouter.bayJambCreepLeftSec = 3.50;
            const cavitySnap = openCavityActive
              ? clamp(stuckRouter.bayOpenCavitySteer, -0.45, 0.45)
              : clamp((bayArcs6a.widerWingDir !== 0 ? (bayArcs6a.widerWingDir * 0.35) : (bayNavVal * 0.35)), -0.45, 0.45);
            stuckRouter.bayJambCreepSteer = cavitySnap;
            boldRevDir = Math.abs(cavitySnap) >= 0.08 ? -(cavitySnap >= 0 ? 1 : -1) : -baySideDir;
            boldCommittedRevDir = boldRevDir;
            if (jambPinOpenRearNow) {
              stuckRouter.bayJambStraightRevActive = true;
              boldRevSteerMag = Math.abs(cavitySnap) >= 0.08 ? 0.20 : 0.15;
              boldRevLeftSec = 2.00;
            } else {
              stuckRouter.bayJambStraightRevActive = false;
              boldRevSteerMag = Math.abs(cavitySnap) >= 0.08 ? 0.40 : 0.35;
              boldRevLeftSec = 1.20;
            }
            boldTurnoutLeftSec = 0.0;
            boldRevCooldownSec = 0.60;
          }
          return allowPerimeterBypass;
        };

        // Live Loop-Breaker in Driving (`5a`/`5b`): break any active driving loop alert via `5b` or `5c-0`!
        const liveDrvLoop = (H_5c && typeof H_5c.getLoopAlert === "function") ? H_5c.getLoopAlert() : null;
        if (liveDrvLoop && liveDrvLoop.active && !inActivePlaybook5c && !inFinalBayHomingBold && boldExitToRoadSec <= 0) {
          boldExitToRoadDir = -boldRevDir;
          boldExitToRoadSec = 5.0;
          boldExitToRoadTotalSec = 0.0;
          boldExitRoadCleanSec = 0.0;
          if (typeof H_5c.clearLoopAlert === "function") H_5c.clearLoopAlert();
        }

        // FSM v232t (#3124 E354 c10 f=1453..1456): Suppress transient `physStuckPushing` speed-dropout glitches
        // on a wide-open moving road when BEV optical-flow (`egoSpeed >= 2.5 m/s`), minimap translation
        // (`mmDiff >= 2.5`), and zero front static (`frontStaticMax <= 0.15`) all corroborate active open-road cruise!
        const bevEgoSpd5c = (bev5c && Number.isFinite(Number(bev5c.egoSpeed)))
          ? Number(bev5c.egoSpeed)
          : ((bev5c && Number.isFinite(Number(bev5c.egoSpeedMps))) ? Number(bev5c.egoSpeedMps) : 0.0);
        const falseOpenRoadCruiseStuck5c = Boolean(
          openRoadCenterAhead5c &&
          !obs.stuckArchetype &&
          !flipped5cNow &&
          !highCenter5cNow &&
          !sideScrape5cNow &&
          fsMax5c <= 0.15 &&
          bevEgoSpd5c >= 2.5 &&
          hasMm && mmDiff >= 2.5
        );

        // FSM v232v (#3153 E356 c06 f=2759..3086 `6.8s` wheelspin fence pin cure!):
        // Generalize `v232u`'s `0.55s` zero-fwd-arc pin detector (`max(fwd) <= 0.60m && rev >= 2.5m`) cleanly
        // into `5a`/`5b` so wheelspin against chain-link fences/curbs (`l5=false, stk=false, spd=2..5 m/s`)
        // triggers `5c-4` straight-back extraction in `0.55s` instead of wasting `6.8s`!
        const zeroFwdPin5abTick = Boolean(
          !inActivePlaybook5c &&
          !inFinalBayHomingBold &&
          dynTruth.physSeatedInCar === true &&
          dynTruth.physEngineActive === true &&
          prevFwdR2 >= 0.25 &&
          prevRevL2 < 0.10 &&
          bayArcs6a.hasArcs &&
          bayArcs6a.maxAnyM <= 0.35 &&
          openRear6aNow &&
          (!hasFlow || flowMag < 0.015) &&
          (!hasMm || mmDiff < 6.0) &&
          dynTruth.physSpeedMps < 5.5
        );
        if (zeroFwdPin5abTick) {
          stuckRouter.zeroFwdPin5abSec = (Number(stuckRouter.zeroFwdPin5abSec) || 0.0) + dt;
        } else if (!bayArcs6a.hasArcs || bayArcs6a.maxAnyM >= 1.5) {
          stuckRouter.zeroFwdPin5abSec = 0.0;
        }
        const zeroFwdPin5abNow = Boolean(
          zeroFwdPin5abTick &&
          (stuckRouter.zeroFwdPin5abSec + 1e-6) >= 0.55
        );

        // FSM v234g (#3407/#3409 E399 c06..c07 `95.4s` Utility-Pole Pin Phantom `physMoving=3.5m/s` Cure):
        // Thin utility poles can miss L5 lock while wheelspin/tree-leaf shimmer straddles `physMoving=true`
        // (`physSpeedMps=3.5 m/s`), resetting `physStuckSec=0` every 0.5s for 95s while `flowMagMean < 0.0095`!
        // Accumulate a secondary low-flow/low-motion pin timer while pushing forward (`r2>=0.35, l2<0.05`,
        // `!inFinalBayHomingBold`, `physEngineActive===true`), triggering `5c-4` (`bold_stuck_reverse`) at
        // `>= 3.5s` when corroborated by `flashOccPoleCells>=25 || max(poleProx9)>=0.45` (or `>= 4.8s` generally),
        // resetting ONLY on genuine translation (`flowMagMean>=0.012 || (mm>=6.5 && mot>=7.0) || (spd>=8 && mm>=6.5)`)!
        const rawMotEma5a = (obs.motionEma !== undefined && obs.motionEma !== null) ? Number(obs.motionEma) : NaN;
        const rawMot5a = (obs.motion !== undefined && obs.motion !== null) ? Number(obs.motion) : NaN;
        const motPolePin5a = Number.isFinite(rawMotEma5a)
          ? (Number.isFinite(rawMot5a) ? Math.max(rawMotEma5a, rawMot5a) : rawMotEma5a)
          : (Number.isFinite(rawMot5a) ? rawMot5a : 0.0);
        const hasRawDiff5a = obs.rawFrameDiff !== undefined && obs.rawFrameDiff !== null && Number.isFinite(Number(obs.rawFrameDiff));
        const rawDiff5a = hasRawDiff5a ? Number(obs.rawFrameDiff) : 0.0;
        const poleCells5a = (bev5c && Number.isFinite(Number(bev5c.flashOccPoleCells)))
          ? Number(bev5c.flashOccPoleCells)
          : (Number.isFinite(Number(obs.flashOccPoleCells)) ? Number(obs.flashOccPoleCells) : 0);
        const poleProxArr5a = Array.isArray(obs.poleProx9)
          ? obs.poleProx9
          : ((bev5c && Array.isArray(bev5c.poleProx9)) ? bev5c.poleProx9 : null);
        let maxPoleProx5a = 0.0;
        if (poleProxArr5a) {
          for (let pi5 = 0; pi5 < poleProxArr5a.length; pi5++) {
            const pv5 = Number(poleProxArr5a[pi5]);
            if (Number.isFinite(pv5) && pv5 > maxPoleProx5a) maxPoleProx5a = pv5;
          }
        }
        const poleCorrob5a = Boolean(poleCells5a >= 25 || maxPoleProx5a >= 0.45);
        const realTranslationPolePin5a = Boolean(
          (hasFlow && flowMag >= 0.012) ||
          (hasMm && mmDiff >= 6.5 && motPolePin5a >= 7.0)
        );
        const pushingFwdPolePin5a = Boolean(
          !inActivePlaybook5c &&
          !inFinalBayHomingBold &&
          dynTruth.physSeatedInCar === true &&
          dynTruth.physEngineActive === true &&
          prevFwdR2 >= 0.35 &&
          prevRevL2 < 0.05
        );
        if (
          realTranslationPolePin5a ||
          inFinalBayHomingBold ||
          inActivePlaybook5c ||
          dynTruth.physSeatedInCar !== true ||
          dynTruth.physEngineActive !== true
        ) {
          stuckRouter.polePinLowFlowSec = 0.0;
        } else if (
          pushingFwdPolePin5a &&
          hasFlow &&
          flowMag < 0.0095 &&
          hasMm &&
          mmDiff < 5.5 &&
          motPolePin5a < 6.0 &&
          (!hasRawDiff5a || rawDiff5a < 2.5 || poleCorrob5a)
        ) {
          stuckRouter.polePinLowFlowSec = (Number(stuckRouter.polePinLowFlowSec) || 0.0) + dt;
        } else if (pushingFwdPolePin5a && poleCorrob5a && hasFlow && flowMag < 0.0095) {
          // Passing-traffic 1-frame mm/mot shimmer while optical flow stays <0.0095 and pole stays ahead: hold timer!
        } else {
          stuckRouter.polePinLowFlowSec = Math.max(0.0, (Number(stuckRouter.polePinLowFlowSec) || 0.0) - dt * 0.5);
        }
        const polePinThresh5a = poleCorrob5a ? 3.5 : 4.8;
        const polePinLowFlow5aNow = Boolean(
          pushingFwdPolePin5a &&
          hasFlow &&
          flowMag < 0.0095 &&
          (stuckRouter.polePinLowFlowSec + 1e-6) >= polePinThresh5a
        );
        // FSM v235i (E420 c07 292m Palm-Tree Canopy Pin Spoofed-Speed Cure!):
        // When an SUV clips a palm tree/bush, fronds fill the camera (`sharpDepthV2ValidRatio < 0.22`, vs `0.75`
        // on open road) and spoof `physSpeedMps=13..26 m/s` + `mm=13..30` while real optical flow stays `< 0.0085`
        // and `egoSpeed < 0.28` for 10s until a pedestrian rips open the door! Trigger `5c-4` (`bold_stuck_reverse`)
        // at `>= 2.2s` so we back cleanly off the curb onto the street and finish the final 292m to Pay 'n' Spray!
        const hasEgoSpFoliage = obs.egoSpeed !== undefined && obs.egoSpeed !== null && Number.isFinite(Number(obs.egoSpeed));
        const egoSpFoliage = hasEgoSpFoliage ? Number(obs.egoSpeed) : 0.0;
        if (
          inFinalBayHomingBold ||
          inActivePlaybook5c ||
          dynTruth.physSeatedInCar !== true ||
          dynTruth.physEngineActive !== true ||
          (hasValidRatioSunny && validRatioSunny >= 0.35) ||
          (hasFlow && flowMag >= 0.012)
        ) {
          stuckRouter.foliageCanopyPinSec = 0.0;
        } else if (
          pushingFwdPolePin5a &&
          hasValidRatioSunny &&
          validRatioSunny < 0.22 &&
          hasFlow &&
          flowMag < 0.0085 &&
          (!hasEgoSpFoliage || egoSpFoliage < 0.28)
        ) {
          stuckRouter.foliageCanopyPinSec = (Number(stuckRouter.foliageCanopyPinSec) || 0.0) + dt;
        } else {
          stuckRouter.foliageCanopyPinSec = Math.max(0.0, (Number(stuckRouter.foliageCanopyPinSec) || 0.0) - dt * 0.5);
        }
        const foliageCanopyPin5aNow = Boolean(
          pushingFwdPolePin5a &&
          hasValidRatioSunny &&
          validRatioSunny < 0.22 &&
          hasFlow &&
          flowMag < 0.0085 &&
          (stuckRouter.foliageCanopyPinSec + 1e-6) >= 2.2
        );

        // FSM v235a Pillar 3 (Anti-Drag-Out Low-Speed Surge Near Pedestrians / Post-Collision):
        // Track traffic bumps (`rawFrameDiff >= 25`, `crashImpact >= 0.10`, `crashImpactPeak1s >= 0.12`,
        // low-speed `dynCells >= 100 && minTtc <= 1.2`, or explicit `trafficBump`) and nearby pedestrians /
        // hostiles (`people > 0`, `pedCount > 0`, `combatFlash`, `in_combat`, `npcYell >= 0.18`, hostile OCR,
        // or recent post-steal carjack window). When seated in a running car at low speed (`spd < 1.5 m/s`)
        // for `>= 1.00s` under drag-out risk (outside `6a` bay homing, active `5c`, dead engine, or menus),
        // immediately reverse/steer out onto the widest open arc (`0% r2+l2`) instead of sitting 3-5s!
        const postStealGuardPrev = Math.max(0.0, Number(globalThis.__FSM_POST_STEAL_HOSTILE_GUARD_SEC__) || 0.0);
        if (postStealGuardPrev > 0.0) {
          globalThis.__FSM_POST_STEAL_HOSTILE_GUARD_SEC__ = (dynTruth.physMoving && dynTruth.physSpeedMps >= 10.0)
            ? Math.max(0.0, postStealGuardPrev - dt * 4.0)
            : Math.max(0.0, postStealGuardPrev - dt);
        }
        if (stuckRouter.recentTrafficBumpSec > 0.0) {
          stuckRouter.recentTrafficBumpSec = Math.max(0.0, stuckRouter.recentTrafficBumpSec - dt);
        }
        if (stuckRouter.antiDragOutCooldownSec > 0.0 && stuckRouter.antiDragOutRevLeftSec <= 0.0 && stuckRouter.antiDragOutFwdLeftSec <= 0.0) {
          stuckRouter.antiDragOutCooldownSec = Math.max(0.0, stuckRouter.antiDragOutCooldownSec - dt);
        }
        const rawDiffAd = (obs.rawFrameDiff !== undefined && obs.rawFrameDiff !== null && Number.isFinite(Number(obs.rawFrameDiff)))
          ? Number(obs.rawFrameDiff)
          : 0.0;
        const audAd = (obs.audio && typeof obs.audio === "object") ? obs.audio : null;
        const crashImpAd = audAd ? Math.max(readFinite(audAd.crashImpact, 0.0), readFinite(audAd.crashImpactPeak1s, 0.0)) : 0.0;
        const npcYellAd = audAd ? readFinite(audAd.npcYell, 0.0) : 0.0;
        const minTtcAd = (bev5c && Number.isFinite(Number(bev5c.minTtcSec)) && Number(bev5c.minTtcSec) > 0.05)
          ? Number(bev5c.minTtcSec)
          : 99.0;
        const trafficBumpNowAd = Boolean(
          s1 !== "menu" && s1 !== "map" && s1 !== "cutscene" && s1 !== "loading" && (
            obs.trafficBump === true ||
            rawDiffAd >= 25.0 ||
            crashImpAd >= 0.10 ||
            (dynCells5c >= 100 && minTtcAd <= 1.2 && dynTruth.physSpeedMps < 2.0)
          )
        );
        if (trafficBumpNowAd) {
          stuckRouter.recentTrafficBumpSec = 4.0;
        }
        const hostileOcrAd = Boolean(C && typeof C.detectHostileNpcCombatOcr === "function" && C.detectHostileNpcCombatOcr(obs));
        const pedsOrHostilesNearbyAd = Boolean(
          (Number(obs.people) || 0) > 0 ||
          (Number(obs.pedCount) || 0) > 0 ||
          (tr5c && ((Number(tr5c.pedCount) || 0) > 0 || (Array.isArray(tr5c.peds) && tr5c.peds.length > 0))) ||
          obs.combatFlash === true ||
          s1 === "in_combat" ||
          hostileOcrAd ||
          npcYellAd >= 0.18 ||
          (Number(globalThis.__FSM_POST_STEAL_HOSTILE_GUARD_SEC__) || 0.0) > 0.0
        );
        const dragOutRiskNowAd = Boolean(stuckRouter.recentTrafficBumpSec > 0.0 || pedsOrHostilesNearbyAd);
        const shopOpenAd = Boolean(
          shopOcrBold6a &&
          (shopOcrBold6a.shopOpen === true || shopOcrBold6a.strongShopMenu === true || shopOcrBold6a.sellConfirmModal === true) &&
          shopOcrBold6a.policeBlocked !== true &&
          shopOcrBold6a.pauseOrSettingsUi !== true
        );
        const antiDragOutUnsafeAbort = Boolean(
          dynTruth.physSeatedInCar !== true ||
          dynTruth.physEngineActive !== true ||
          flipped5cNow ||
          inFinalBayHomingBold ||
          shopOpenAd ||
          s1 === "menu" || s1 === "map" || s1 === "cutscene" || s1 === "loading" || s1 === "in_water"
        );
        if (antiDragOutUnsafeAbort) {
          stuckRouter.antiDragOutRevLeftSec = 0.0;
          stuckRouter.antiDragOutFwdLeftSec = 0.0;
          stuckRouter.antiDragOutLowSpeedSec = 0.0;
        }
        const antiDragOutEligibleNow = Boolean(
          !antiDragOutUnsafeAbort &&
          !inActivePlaybook5c &&
          stuckRouter.antiDragOutRevLeftSec <= 0.0 &&
          stuckRouter.antiDragOutFwdLeftSec <= 0.0 &&
          dragOutRiskNowAd
        );
        if (antiDragOutEligibleNow && dynTruth.physSpeedMps < 1.5) {
          stuckRouter.antiDragOutLowSpeedSec = (Number(stuckRouter.antiDragOutLowSpeedSec) || 0.0) + dt;
        } else if (!antiDragOutEligibleNow || dynTruth.physSpeedMps >= 3.0) {
          stuckRouter.antiDragOutLowSpeedSec = 0.0;
        } else {
          stuckRouter.antiDragOutLowSpeedSec = Math.max(0.0, (Number(stuckRouter.antiDragOutLowSpeedSec) || 0.0) - dt * 1.5);
        }

        // Dispatch `5c-0` Diagnostic Router when GPU proves `physStuckPushing` (or traffic tailgate / low-barrier pin / 5a-5b zero-fwd pin / pole low-flow pin / rollover / tilted beaching)
        const triggerStuckRouter = Boolean(
          !inActivePlaybook5c &&
          boldRevCooldownSec <= 0 && (
            (dynTruth.physStuckPushing === true && dynTruth.physEngineActive === true && !falseOpenRoadCruiseStuck5c) ||
            zeroFwdPin5abNow ||
            polePinLowFlow5aNow ||
            foliageCanopyPin5aNow ||
            trafficTailgatePin5cNow ||
            lowBarrierPin5cNow ||
            tiltedBeached5cNow ||
            flipped5cNow
          )
        );
        if (triggerStuckRouter) {
          const caller5c = inFinalBayHomingBold ? "6a" : (boldExitToRoadSec > 0 ? "5b" : "5a");
          if (caller5c === "6a") {
            stuckRouter.bayHomingRevCount = (Number(stuckRouter.bayHomingRevCount) || 0) + 1;
          }
          stuckRouter.callerCode = caller5c;
          stuckRouter.cleanCruiseSec = 0.0;
          stuckRouter.cleanCruiseDispM = 0.0;
          stuckRouter.tiltedBeachedSec = 0.0;
          stuckRouter.lowBarrierPinSec = 0.0;
          stuckRouter.lowBarrierRpmSec = 0.0;
          stuckRouter.lowBarrierDeadVetoSec = 0.0;
          stuckRouter.trafficTailgatePinSec = 0.0;
          stuckRouter.zeroFwdPin5abSec = 0.0;
          stuckRouter.polePinLowFlowSec = 0.0;
          const barrierBlocked5bInTrigger = Boolean(caller5c === "5b" && (l5Locked5c || dynTruth.physBestClearM < 1.2));
          if (barrierBlocked5bInTrigger) {
            stuckRouter.barrier5bHandoffActive = true;
          }
          const hudDist6aTrig = caller5c === "6a" ? readHudDestDistM5c(obs) : null;
          const bayNav6aTrig = (hasNavBold || hasNearBold) ? rawNavForBay6a : bayHomingLastNavSteer;
          const shutterBlocked6aInTrigger = Boolean(
            caller5c === "6a" &&
            (hudDist6aTrig === null || hudDist6aTrig <= 30.0) &&
            (l5Locked5c || dynTruth.physBestClearM < 1.2) &&
            Math.abs(bayNav6aTrig) >= 0.85
          );
          if (shutterBlocked6aInTrigger) {
            if ((stuckRouter.clockSec - stuckRouter.bayShutterLastHitClockSec) > 14.0) {
              stuckRouter.bayShutterHitCount = 0;
            }
            stuckRouter.bayShutterHitCount = (stuckRouter.bayShutterHitCount || 0) + 1;
            stuckRouter.bayShutterLastHitClockSec = stuckRouter.clockSec;
          }
          // FSM v232j (#2965 P0 #1): Track rolling `12.0s` stuck triggers without sustained `5a` escape.
          // If `5c` re-triggers `>= 2×` within `12s`, immediately lock out `"5c-2"` so `5c-0` escalates to `5c-4` deep reverse!
          const kept5cTimes = [];
          for (let ti = 0; ti < stuckRouter.recent5cTimes.length; ti++) {
            if ((stuckRouter.clockSec - stuckRouter.recent5cTimes[ti]) <= 12.0) {
              kept5cTimes.push(stuckRouter.recent5cTimes[ti]);
            }
          }
          kept5cTimes.push(stuckRouter.clockSec);
          stuckRouter.recent5cTimes = kept5cTimes;
          if (stuckRouter.recent5cTimes.length >= 2 && stuckRouter.triedPlaybooks.indexOf("5c-2") < 0) {
            stuckRouter.triedPlaybooks.push("5c-2");
            if (H_5c && typeof H_5c.setTriedPlaybooks === "function") {
              H_5c.setTriedPlaybooks(stuckRouter.triedPlaybooks);
            }
          }
          // Record edge `caller -> 5c-0` into HFSM history, callStack & hotspots with 0 wasted neutral tick!
          if (H_5c && typeof H_5c.setState === "function") {
            H_5c.setState("5c-0", "pos:stuck_diag_router", ctx && ctx.stepCount);
          }

          // After >= 3 failed rounds (OR both `5c-4` + `5c-5` exhausted after `5b` barrier handoff!) outside bay homing,
          // OR >= 4 consecutive closed-shutter hits in `6a` (Red-Team R2 #3021 P1 #1) -> escalate cleanly to `5d` bailout!
          const barrier5bBothExhausted = Boolean(
            (stuckRouter.callerCode === "5b" || stuckRouter.barrier5bHandoffActive) &&
            stuckRouter.triedPlaybooks.indexOf("5c-4") >= 0 &&
            stuckRouter.triedPlaybooks.indexOf("5c-5") >= 0
          );
          const bayShutterExhaustedTrig = Boolean(inFinalBayHomingBold && stuckRouter.bayShutterHitCount >= bayShutterHitCap6a);
          // FSM v232z (#3192 P0 #1 — E361 c07 Pre-Bailout Unignited `(R)` Failsafe):
          // Before bailing out via `stuck_5c_exhausted_bailout` (`abandon_stubborn_car_walk`) on a freshly stolen car
          // that has NEVER moved (`!everMovedLatch`), has ZERO bumper contact (`!l5Locked5c`), wide-open rear, and
          // dead optical flow (`< 0.010`), ALWAYS try `(R)` ignition (`k3_needs_hotwire`) ONCE before abandoning!
          const preBailoutUnignitedK3Check = Boolean(
            !bayShutterExhaustedTrig &&
            !inFinalBayHomingBold &&
            (stuckRouter.failedRounds >= 3 || barrier5bBothExhausted) &&
            !everMovedLatch &&
            dynTruth.physSeatedInCar === true &&
            !wantedNow &&
            !blueFlashLatched &&
            !gpuDeadCloseBayVeto &&
            exitOnK3 &&
            gpuDeadAttPrior === 0 &&
            !l5Locked5c &&
            openRear6aNow &&
            (!hasFlow || flowMag < 0.010)
          );
          if (preBailoutUnignitedK3Check) {
            globalThis.__V230_FAST_DEAD_ENGINE_ATTEMPTS__ = gpuDeadAttPrior + 1;
            stuckRouter.neverMovedZeroRevSec = 0.0;
            sawK3 = true;
            resetMotionStates();
            return buildReturn("k3_needs_hotwire", {
              needsHotwire: true,
              engineNotRunningNeedHotwire: true,
              fastDeadEngineHotwire: true,
              gpuDeadEngineTruth: true,
              openHoodDeadEngine: false,
              zeroFlowDeadEngine: true,
              unignitedPreBailoutCheck: true,
            });
          }
          // FSM v233c (#3221 E364 c02/c04/c06/c07): Apply universal `runningDrivableAntiSuicide5d` veto (works in
          // BOTH parking lots `roadFrac=0.13..0.22` AND open boulevards/intersections, and ALWAYS vetoes moving cars!)
          const openIntersectionRunningVeto5d = Boolean(!bayShutterExhaustedTrig && runningDrivableAntiSuicide5d);
          let forceTrafficFullLockEscape5d = false;
          let forceGuardrailDeepUturn5d = false;
          if (openIntersectionRunningVeto5d && (stuckRouter.failedRounds >= 3 || barrier5bBothExhausted)) {
            if (trafficOrHomeStretchVeto5d) {
              forceTrafficFullLockEscape5d = true;
            } else {
              // FSM v235x (E447 c07–c09 3-Min Waist-High Guardrail `lx=+0.65` Repeat-Ram Cure):
              // When `openIntersectionRunningVeto5d` vetoes >=3 failed stuck rounds (e.g. grass lot behind a waist-high
              // metal guardrail where BEV sees over the rail `fwd=7.5m, l5=false, roadFrac=0.20..0.28`), NEVER just
              // reset `boldConsecStuckCount=0` and repeat the same 1.6s `lx=+0.65` wiggle 20×! Alternate full-lock
              // steering sign and execute a deep 2.80s reverse + 2.20s opposite turnout to swing 180° toward the exit!
              forceGuardrailDeepUturn5d = true;
              stuckRouter.guardrailDeepUturnSign = (Number(stuckRouter.guardrailDeepUturnSign) || 1) >= 0 ? -1 : 1;
            }
            recordAntiSuicideVeto5d();
            stuckRouter.failedRounds = 0;
            stuckRouter.triedPlaybooks = [];
            stuckRouter.barrier5bHandoffActive = false;
            boldExitToRoadSec = forceGuardrailDeepUturn5d ? 8.0 : 0.0;
            boldExitToRoadTotalSec = 0.0;
            boldExitRoadCleanSec = 0.0;
            boldConsecStuckCount = 0;
            if (H_5c && typeof H_5c.setTriedPlaybooks === "function") {
              H_5c.setTriedPlaybooks([]);
            }
          }
          if (bayShutterExhaustedTrig || compoundBounceLivelockNow || (!openIntersectionRunningVeto5d && (stuckRouter.failedRounds >= 3 || barrier5bBothExhausted) && !inFinalBayHomingBold)) {
            boldExitToRoadSec = 0.0;
            boldExitToRoadTotalSec = 0.0;
            boldExitRoadCleanSec = 0.0;
            stuckRouter.barrier5bHandoffActive = false;
            stuckRouter.bayShutterBypassLeftSec = 0.0;
            stuckRouter.bayJambCreepLeftSec = 0.0;
            stuckRouter.bayOpenCavitySec = 0.0;
            if (H_5c && typeof H_5c.setState === "function") {
              H_5c.setState("5d", bayShutterExhaustedTrig ? "6a_shutter_exhausted_bailout" : (compoundBounceLivelockNow ? "compound_bounce_livelock_bailout" : (barrier5bBothExhausted ? "5b_barrier_exhausted_bailout" : "stuck_3_rounds_failed_bailout")), ctx && ctx.stepCount);
            }
            const zeroMotGlobal5 = Number(globalThis.__FSM_EXIT_GUARD_ZERO_MOTION_SEC__) || 0.0;
            const trulyImmovable3Rounds5 = Boolean(
              (stuckRouter.failedRounds >= 3 || barrier5bBothExhausted) &&
              zeroMotGlobal5 >= 6.0 &&
              dynTruth.physMoving !== true &&
              dynTruth.physSpeedMps < 0.05 &&
              (!hasMm || mmDiff < 0.25)
            );
            const allowExhaustedExit5 = Boolean(
              (!hasMm || mmDiff < 2.0) && (
                bayShutterExhaustedTrig ||
                compoundBounceLivelockNow ||
                trulyImmovable3Rounds5 ||
                (stuckRouter.trafficSandwichVetoCount || 0) >= 4 ||
                ((stuckRouter.openIntersectionVetoCount || 0) >= 2 && dynTruth.physSpeedMps < 2.0)
              )
            );
            const bAct5Base = { lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0, buttons: ["triangle"], stage: "door_prompt_triangle", tag: "pos:dead_engine_bailout_tri" };
            if (bayShutterExhaustedTrig && (!hasMm || mmDiff < 2.0)) bAct5Base.exitGuardAllowBayShutter = true;
            if (allowExhaustedExit5) bAct5Base.exitGuardAllowExhausted = true;
            const b5Res = yield* yieldBailoutTriWithVetoCheck(bAct5Base, "5d", H_5c);
            if (b5Res && b5Res.vetoed) {
              stuckRouter.failedRounds = 0;
              stuckRouter.triedPlaybooks = [];
              stuckRouter.barrier5bHandoffActive = false;
              if (bayShutterExhaustedTrig) stuckRouter.bayShutterHitCount = 0;
              if (compoundBounceLivelockNow) {
                stuckRouter.compoundRevEvents = [];
                stuckRouter.compoundStoppedSec = 0.0;
              }
              if (H_5c && typeof H_5c.setTriedPlaybooks === "function") H_5c.setTriedPlaybooks([]);
              continue;
            }
            clearAllVehicleAndDeadEngineLatches();
            blacklistBailedOutCarSpatial(20.0, 5.5);
            resetMotionStates();
            return buildReturn("stuck_5c_exhausted_bailout", Object.assign({ stuckBailout: true, s1: "on_foot" }, bayShutterExhaustedTrig ? { bayShutterBailout: true } : {}, compoundBounceLivelockNow ? { compoundBounceBailout: true } : {}));
          }

          const picked5c = (shutterBlocked6aInTrigger || forceTrafficFullLockEscape5d || forceGuardrailDeepUturn5d || polePinLowFlow5aNow || foliageCanopyPin5aNow) ? "5c-4" : (selectPlaybook5c0() || "5c-4");
          stuckRouter.activePlaybook = picked5c;
          stuckRouter.playbookElapsedSec = 0.0;
          stuckRouter.playbookDispM = 0.0;
          if (!inFinalBayHomingBold && !shutterBlocked6aInTrigger && picked5c !== "5c-4") {
            recordCompoundRevEvent(obs);
          }

          if (picked5c === "5c-4" && shutterBlocked6aInTrigger) {
            armBay6aHitRecovery(bayNav6aTrig);
            stuckRouter.playbookDir = boldRevDir;
            stuckRouter.playbookDurSec = boldRevLeftSec;
            stuckReversesInSlice++;
          } else if (picked5c === "5c-4" && forceTrafficFullLockEscape5d) {
            // FSM v233i (#3288 E374 c06 `151m` Red-Light Traffic-Sandwich Full-Lock Escape):
            // Back out cleanly at full steering lock (`|lx|=1.0, l2=0.65, r2=0.0`, `1.80s`) then swing around
            // the stopped traffic SUV at opposite full lock (`|lx|=1.0, r2=0.42, l2=0.0`, `1.60s`), `0% r2+l2`!
            boldRevDir = stuckRouter.trafficSandwichSteerSign >= 0 ? 1 : -1;
            boldCommittedRevDir = boldRevDir;
            boldRevSteerMag = 1.0;
            boldRevLeftSec = 1.80;
            boldTurnoutLeftSec = 1.60;
            stuckRouter.trafficSandwichFullLockActive = true;
            stuckRouter.playbookDir = boldRevDir;
            stuckRouter.playbookDurSec = boldRevLeftSec + boldTurnoutLeftSec;
            stuckRouter.since5c4EndSec = 0.0;
            stuckReversesInSlice++;
          } else if (picked5c === "5c-4" && forceGuardrailDeepUturn5d) {
            // FSM v235x (E447 c07–c09 Waist-High Guardrail Deep Alternating 180° Reverse + Turnout, 0% r2+l2!):
            // Back deep into the open lot (`2.80s` at `|lx|=0.95, l2=0.65, r2=0.0`), then swing 180° in the opposite
            // full-lock direction (`2.20s` at `r2=0.42, l2=0.0`) with alternating steer sign on each cycle!
            boldRevDir = (Number(stuckRouter.guardrailDeepUturnSign) || -1) >= 0 ? 1 : -1;
            boldCommittedRevDir = boldRevDir;
            boldRevSteerMag = 0.95;
            boldRevLeftSec = 2.80;
            boldTurnoutLeftSec = 2.20;
            stuckRouter.trafficSandwichFullLockActive = true;
            stuckRouter.playbookDir = boldRevDir;
            stuckRouter.playbookDurSec = boldRevLeftSec + boldTurnoutLeftSec;
            stuckRouter.since5c4EndSec = 0.0;
            stuckReversesInSlice++;
          } else if (picked5c === "5c-4") {
            const cyTrig4 = recordCourtyard5c4Cycle(obs);
            const cpTrig4 = recordCompoundRevEvent(obs);
            const compTrig4Bail = Boolean(isCompoundBounceStoppedReady && cpTrig4.count >= 8 && cpTrig4.spanSec >= 35.0);
            if ((cyTrig4.count >= 6 || compTrig4Bail) && !inFinalBayHomingBold) {
              if (runningDrivableAntiSuicide5d && !compTrig4Bail) {
                recordAntiSuicideVeto5d();
                stuckRouter.courtyard5c4Events = [];
                stuckRouter.failedRounds = 0;
                stuckRouter.triedPlaybooks = [];
                stuckRouter.barrier5bHandoffActive = false;
                boldConsecStuckCount = Math.max(boldConsecStuckCount, 3);
                if (H_5c && typeof H_5c.setTriedPlaybooks === "function") H_5c.setTriedPlaybooks([]);
              } else {
                boldExitToRoadSec = 0.0;
                boldExitToRoadTotalSec = 0.0;
                boldExitRoadCleanSec = 0.0;
                stuckRouter.barrier5bHandoffActive = false;
                stuckRouter.courtyard5c4Events = [];
                stuckRouter.activePlaybook = null;
                if (H_5c && typeof H_5c.setState === "function") {
                  H_5c.setState("5d", compTrig4Bail ? "compound_bounce_livelock_bailout" : "courtyard_6_cycles_bailout", ctx && ctx.stepCount);
                }
                const allowExhaustedCy = Boolean(
                  (!hasMm || mmDiff < 2.0) && (
                    compTrig4Bail ||
                    ((stuckRouter.openIntersectionVetoCount || 0) >= 2 && dynTruth.physSpeedMps < 2.0) ||
                    (stuckRouter.trafficSandwichVetoCount || 0) >= 4
                  )
                );
                const bActCyBase = { lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0, buttons: ["triangle"], stage: "door_prompt_triangle", tag: "pos:dead_engine_bailout_tri" };
                if (allowExhaustedCy) bActCyBase.exitGuardAllowExhausted = true;
                const bCyRes = yield* yieldBailoutTriWithVetoCheck(bActCyBase, "5d", H_5c);
                if (bCyRes && bCyRes.vetoed) {
                  stuckRouter.courtyard5c4Events = [];
                  stuckRouter.failedRounds = 0;
                  stuckRouter.triedPlaybooks = [];
                  stuckRouter.barrier5bHandoffActive = false;
                  if (compTrig4Bail) {
                    stuckRouter.compoundRevEvents = [];
                    stuckRouter.compoundStoppedSec = 0.0;
                  }
                  if (H_5c && typeof H_5c.setTriedPlaybooks === "function") H_5c.setTriedPlaybooks([]);
                  continue;
                }
                clearAllVehicleAndDeadEngineLatches();
                blacklistBailedOutCarSpatial(20.0, 5.5);
                resetMotionStates();
                return buildReturn("stuck_5c_exhausted_bailout", Object.assign({ stuckBailout: true, courtyardBailout: true, s1: "on_foot" }, compTrig4Bail ? { compoundBounceBailout: true } : {}));
              }
            }
            stuckRouter.since5c4EndSec = 0.0;
            // Canonical `5c-4 三點調頭` (preserves 100% of Gates #68, #69, #70!)
            boldConsecStuckCount++;
            boldSinceLastUnstuckSec = 0.0;
            boldCleanMovingSec = 0.0;
            if (
              boldConsecStuckCount >= 2 &&
              boldCommittedRevDir !== 0 &&
              (dynTruth.physBestRevDir === 0 || dynTruth.physBestRevDir === boldCommittedRevDir)
            ) {
              boldRevDir = boldCommittedRevDir;
            } else {
              if (dynTruth.physBestRevDir !== 0) {
                boldRevDir = dynTruth.physBestRevDir;
              } else if (Math.abs(dynTruth.physBestOpenSteer) >= 0.15) {
                boldRevDir = dynTruth.physBestOpenSteer >= 0 ? -1 : 1;
              } else {
                boldRevDir = boldRevAltSign;
                boldRevAltSign = -boldRevAltSign;
              }
              boldCommittedRevDir = boldRevDir;
            }
            const isUnconfirmedLowBarrierProbe = Boolean(
              lowBarrierPin5cNow &&
              !dynTruth.physEngineActive &&
              !everMovedLatch &&
              !stuckRouter.lowBarrierConfirmedRunning
            );
            // FSM v232s (#3112 E353 c06 / E351 c02 Recurring `102m` Underpass Pillar + Tree/Fence Pocket Cure):
            // When nose is completely wedged in a narrow 1-car slot (`l5ContactLocked && max(fwdArcClearM) <= 0.80m`)
            // while rear is wide open (`revArcClearM[1] >= 2.5m && max(revArcClearM) >= 3.0m`), extract STRAIGHT BACK
            // (`|lx| <= 0.12, l2 = 0.65`, `2.60s` + dynamic extension up to `3.40s` if actively moving backward!) so
            // front fenders pull cleanly out past the concrete pillar & fence instead of clipping sideways at `|lx|=0.65..0.95`!
            const fwdArcs5cPocket = (bev5c && Array.isArray(bev5c.fwdArcClearM) && bev5c.fwdArcClearM.length >= 7) ? bev5c.fwdArcClearM : null;
            const revArcs5cPocket = (bev5c && Array.isArray(bev5c.revArcClearM) && bev5c.revArcClearM.length >= 3) ? bev5c.revArcClearM : null;
            let maxFwd5cPocket = 99.0;
            if (fwdArcs5cPocket) {
              maxFwd5cPocket = 0.0;
              for (let fiP = 0; fiP < 7; fiP++) {
                const fvP = readFinite(fwdArcs5cPocket[fiP], 0.0);
                if (fvP > maxFwd5cPocket) maxFwd5cPocket = fvP;
              }
            }
            const revCenter5cPocket = revArcs5cPocket ? readFinite(revArcs5cPocket[1], 0.0) : 0.0;
            const maxRev5cPocket = revArcs5cPocket
              ? Math.max(readFinite(revArcs5cPocket[0], 0.0), revCenter5cPocket, readFinite(revArcs5cPocket[2], 0.0))
              : 0.0;
            // FSM v232s (#3112 E353 c06 pillar pocket) + FSM v232v (#3153 E356 c02 Brickell lot boxed-in oscillation):
            // Extract STRAIGHT BACK (`|lx| <= 0.12, l2 = 0.65`, extending until `max(fwd) >= 2.5m`) whenever nose is
            // trapped (`l5 && maxFwd <= 0.80m`, OR tight lot/fence box-in `maxFwd <= 1.50m` with `revCenter >= 2.5m`
            // & `maxRev >= 3.0m`, even when `l5 = false`!) so cars pull back cleanly into the open rear aisle!
            const nosePocketOpenRearNow = Boolean(
              fwdArcs5cPocket &&
              revArcs5cPocket &&
              revCenter5cPocket >= 2.5 &&
              maxRev5cPocket >= 3.0 &&
              !inFinalBayHomingBold &&
              !isUnconfirmedLowBarrierProbe &&
              !tiltedBeached5cNow && (
                (l5Locked5c && maxFwd5cPocket <= 0.80 && !barrierBlocked5bInTrigger) ||
                (maxFwd5cPocket <= 1.50 && (zeroFwdPin5abNow || caller5c === "5b" || (!l5Locked5c && !barrierBlocked5bInTrigger)))
              )
            );
            // FSM v232y (#3184 P1 #3 — E360 c09 1.37km See-Through Slatted Metal Fence Wedge Cure):
            // When SharpDepth V2 sees straight through thin fence slats (`maxFwd >= 2.5m`) while `l5ContactLocked === true`,
            // rear is wide open (`revCenter >= 2.5m && maxRev >= 3.0m`), optical flow proves physical stall
            // (`hasFlow && flowMag < 0.012`), and this is a repeated stuck (`boldConsecStuckCount >= 2 || failedRounds >= 1`),
            // escalate to deep straight-back extraction (`|lx|<=0.12, l2=0.65, r2=0`, `1.50s` straight + `0.70s` smooth curve
            // + wide `0.68` turn-out) instead of oscillating `lx=±0.85` 5x! Strictly preserves Gates #69 & #70 (non-l5 fences).
            const seeThroughFenceWedgeNow = Boolean(
              l5Locked5c &&
              fwdArcs5cPocket &&
              maxFwd5cPocket >= 2.5 &&
              revArcs5cPocket &&
              revCenter5cPocket >= 2.5 &&
              maxRev5cPocket >= 3.0 &&
              hasFlow &&
              flowMag < 0.012 &&
              (boldConsecStuckCount >= 2 || stuckRouter.failedRounds >= 1) &&
              !inFinalBayHomingBold &&
              !isUnconfirmedLowBarrierProbe &&
              !tiltedBeached5cNow
            );
            stuckRouter.pocketStraightRevActive = false;
            stuckRouter.pocketRevSawMotion = false;
            stuckRouter.pocketRevTotalSec = 0.0;
            stuckRouter.pocketTurnoutStallSec = 0.0;
            if (isUnconfirmedLowBarrierProbe) {
              // 1-shot reverse verification probe for unconfirmed-engine low-barrier wall-pin:
              // back 1.50s (`l2=0.50, r2=0, lx=±0.80`); if it moves -> confirm running + arm 1.50s turn-out!
              // If 0 reverse motion -> mark `lowBarrierRevConfirmedDead=true` & hand straight back to `k3`!
              stuckRouter.lowBarrierUnconfirmedProbeActive = true;
              stuckRouter.lowBarrierProbeSawMotion = false;
              stuckRouter.lowBarrierProbeFlowSec = 0.0;
              boldRevLeftSec = 1.50;
              boldRevSteerMag = 0.80;
              boldTurnoutLeftSec = 0.0;
            } else if (nosePocketOpenRearNow || seeThroughFenceWedgeNow) {
              stuckRouter.pocketStraightRevActive = true;
              if (seeThroughFenceWedgeNow) {
                stuckRouter.seeThroughFenceRevUsed = true;
              }
              if (Math.abs(navSteerBold) >= 0.12) {
                boldRevDir = navSteerBold < 0 ? 1 : -1; // So `-boldRevDir` turns WITH GPS into the open underpass lane!
                boldCommittedRevDir = boldRevDir;
              }
              boldRevLeftSec = seeThroughFenceWedgeNow ? 2.20 : 2.60;
              boldRevSteerMag = 0.12;
              boldTurnoutLeftSec = 1.60;
            } else if (barrierBlocked5bInTrigger || lowBarrierPin5cNow) {
              boldRevLeftSec = boldConsecStuckCount >= 3 ? 2.60 : (boldConsecStuckCount === 2 ? 2.10 : 1.65);
              boldRevSteerMag = 0.85;
              boldTurnoutLeftSec = boldConsecStuckCount >= 3 ? 2.00 : (boldConsecStuckCount === 2 ? 1.80 : 1.50);
            } else if (boldConsecStuckCount >= 3 && !inFinalBayHomingBold && !l5Locked5c && !barrierBlocked5bInTrigger && !lowBarrierPin5cNow && revCenter5cPocket >= 2.5 && maxFwd5cPocket >= 3.0) {
              // FSM v235x (E447 c07–c09 Waist-High Guardrail Repeat-Ram Cure):
              // BEV sees >=3.0m open ahead over a waist-high rail (`l5=false`) and >=2.5m open behind, yet 2 prior
              // reverses in `boldCommittedRevDir` failed. Immediately alternate full-lock reverse sign & swing 180°!
              const prevGuardrailSign = Number(stuckRouter.guardrailDeepUturnSign) || (boldCommittedRevDir || boldRevDir || 1);
              stuckRouter.guardrailDeepUturnSign = prevGuardrailSign >= 0 ? -1 : 1;
              boldRevDir = stuckRouter.guardrailDeepUturnSign;
              boldCommittedRevDir = boldRevDir;
              boldRevSteerMag = 0.95;
              boldRevLeftSec = 2.80;
              boldTurnoutLeftSec = 2.20;
              stuckRouter.trafficSandwichFullLockActive = true;
            } else if (boldConsecStuckCount === 1) {
              boldRevLeftSec = 1.35;
              boldRevSteerMag = 0.65;
              boldTurnoutLeftSec = 1.50;
            } else if (boldConsecStuckCount === 2) {
              boldRevLeftSec = 2.10;
              boldRevSteerMag = 0.85;
              boldTurnoutLeftSec = 1.80;
            } else {
              boldRevLeftSec = 2.60;
              boldRevSteerMag = 0.85;
              boldTurnoutLeftSec = 2.00;
            }
            stuckRouter.playbookDir = boldRevDir;
            stuckRouter.playbookDurSec = boldRevLeftSec + boldTurnoutLeftSec;
            if (boldConsecStuckCount >= 2 && !inFinalBayHomingBold && !barrierBlocked5bInTrigger) {
              boldExitToRoadDir = -boldRevDir;
              boldExitRoadCleanSec = 0.0;
              if (boldExitToRoadSec <= 0) {
                boldExitToRoadSec = 6.5;
                boldExitToRoadTotalSec = 0.0;
              } else {
                const remainExitCap = Math.max(0.0, 10.0 - boldExitToRoadTotalSec);
                boldExitToRoadSec = Math.min(remainExitCap, Math.max(boldExitToRoadSec, 5.0));
              }
            }
            boldRevCooldownSec = 1.20;
            stuckReversesInSlice++;
          } else if (picked5c === "5c-1") {
            // `5c-1 擦牆滑離`: peel smoothly AWAY from tighter side wall (`1.20s`)
            stuckRouter.playbookDir = (rightM5c !== null && leftM5c !== null) ? (rightM5c >= leftM5c ? 1 : -1) : (dynTruth.physBestOpenSteer >= 0 ? 1 : -1);
            stuckRouter.playbookDurSec = 1.20;
            boldRevCooldownSec = 0.60;
          } else if (picked5c === "5c-2") {
            // `5c-2 車陣切道` (FSM v232q #3097 E351 c07): Full `1.35s` reverse clear off rear bumper + `1.35s` committed
            // cut into the wider open adjacent BEV lane (`2.70s` total; avoids 0.35s micro-reverse re-ramming truck!)
            let dir5c2 = 0;
            if (bayArcs6a.hasArcs) {
              const leftLane5c2 = Math.max(bayArcs6a.leftWingM, readFinite(bev5c && bev5c.fwdArcClearM && bev5c.fwdArcClearM[0], 0.0));
              const rightLane5c2 = Math.max(bayArcs6a.rightWingM, readFinite(bev5c && bev5c.fwdArcClearM && bev5c.fwdArcClearM[6], 0.0));
              if (Math.abs(rightLane5c2 - leftLane5c2) >= 1.2) {
                const openLaneSign = rightLane5c2 > leftLane5c2 ? 1 : -1;
                dir5c2 = -openLaneSign; // Reverse away so forward cut (`-playbookDir`) steers straight into open lane!
              }
            }
            if (dir5c2 === 0) {
              dir5c2 = dynTruth.physBestRevDir !== 0 ? dynTruth.physBestRevDir : (dynTruth.physBestOpenSteer >= 0 ? -1 : 1);
            }
            stuckRouter.playbookDir = dir5c2;
            stuckRouter.playbookDurSec = 2.70;
            boldRevCooldownSec = 0.80;
            stuckReversesInSlice++;
          } else if (picked5c === "5c-3") {
            // `5c-3 內角脫鉤`: `1.20s` SAME-SIDE reverse to unhook inner quarter + `0.90s` straight push past corner (`2.10s`)
            const insideDir3 = Math.abs(stuckRouter.rollingSteerEma) >= 0.15
              ? (stuckRouter.rollingSteerEma < 0 ? -1 : 1)
              : ((leftM5c !== null && rightM5c !== null && leftM5c < rightM5c) ? -1 : 1);
            stuckRouter.playbookDir = insideDir3;
            stuckRouter.playbookDurSec = 2.10;
            boldRevCooldownSec = 0.80;
            stuckReversesInSlice++;
          } else if (picked5c === "5c-5") {
            // `5c-5 卡底盤猛搖`: `2.00s` alternating full-lock rev/fwd chassis rock (`0% r2+l2`!)
            stuckRouter.playbookDir = boldRevAltSign;
            boldRevAltSign = -boldRevAltSign;
            stuckRouter.playbookDurSec = 2.00;
            boldRevCooldownSec = 0.80;
            stuckReversesInSlice++;
          } else if (picked5c === "5c-6") {
            // `5c-6 翻車翻正/棄車`: `2.00s` steering roll-rock -> K6 `triangle` bailout if still inverted!
            stuckRouter.playbookDir = 1;
            stuckRouter.playbookDurSec = 2.00;
            boldRevCooldownSec = 0.50;
          }
        }

        // Helper: finish active `5c-k` playbook with Displacement Acceptance (`>= 1.5m & >= 3 m/s` vs Pop -> `5c-0`)
        // Note: `5c-4` (`三點調頭`) has its own 3-stage lot-fence escalation (`1.35s/0.65 -> 2.10s/0.85 -> 2.60s/0.85` +
        // `5b` `bold_exit_to_road`, preserving Gates #69/#70); ONLY retire `5c-4` into `triedPlaybooks` on confirmed
        // solid contact pin (`l5Locked5c`) or after all 3 escalating fence cycles (`boldConsecStuckCount >= 3`)!
        const finalizePlaybook5c = (codeDone, forceSucceeded) => {
          const accepted = Boolean(
            forceSucceeded ||
            (stuckRouter.playbookDispM >= 1.5 && dynTruth.physSpeedMps >= 3.0) ||
            (stuckRouter.playbookDispM >= 2.2)
          );
          if (codeDone === "5c-4") {
            stuckRouter.since5c4EndSec = 0.0;
            stuckRouter.pocketStraightRevActive = false;
            stuckRouter.pocketRevSawMotion = false;
            stuckRouter.pocketRevTotalSec = 0.0;
            stuckRouter.pocketTurnoutStallSec = 0.0;
            stuckRouter.trafficSandwichFullLockActive = false;
          }
          if (codeDone === "5c-3") {
            stuckRouter.pocket5c3PushStallSec = 0.0;
          }
          stuckRouter.activePlaybook = null;
          stuckRouter.playbookElapsedSec = 0.0;
          stuckRouter.playbookDurSec = 0.0;
          // FSM v232j (#2965 P0 #1 — NEVER wipe `triedPlaybooks` / `failedRounds` on a single-frame speed spike!):
          // Wait for genuine sustained post-exit `5a` cruise (`>= 1.5s` @ `>= 3.0 m/s` or `>= 4.5m` net cruise)
          // before resetting `triedPlaybooks` & `failedRounds`; record `codeDone` as tried so `5c-2` runs at most 1x per cluster!
          const allowSeeThroughFenceRetry5c4 = Boolean(
            codeDone === "5c-4" &&
            !stuckRouter.seeThroughFenceRevUsed &&
            l5Locked5c &&
            openRear6aNow &&
            bayArcs6a.hasArcs &&
            bayArcs6a.maxAnyM >= 2.5 &&
            hasFlow &&
            flowMag < 0.012 &&
            !stuckRouter.barrier5bHandoffActive &&
            !inFinalBayHomingBold
          );
          if (accepted) {
            if (codeDone && codeDone !== "5c-4" && stuckRouter.triedPlaybooks.indexOf(codeDone) < 0) {
              stuckRouter.triedPlaybooks.push(codeDone);
              if (H_5c && typeof H_5c.setTriedPlaybooks === "function") {
                H_5c.setTriedPlaybooks(stuckRouter.triedPlaybooks);
              }
            }
            // Pop cleanly back to caller (`5a` / `6a`) on next tick!
          } else if (allowSeeThroughFenceRetry5c4 || (codeDone === "5c-4" && !l5Locked5c && !stuckRouter.barrier5bHandoffActive && boldConsecStuckCount < 3)) {
            // Let `5c-4` complete its 3-stage lot-fence escalation (`1.35s -> 2.10s -> 2.60s` + `5b`)
            // OR 1 deep straight-back extraction on a see-through slatted fence (`E360 c09`) before retiring!
          } else {
            if (codeDone && stuckRouter.triedPlaybooks.indexOf(codeDone) < 0) {
              stuckRouter.triedPlaybooks.push(codeDone);
            }
            stuckRouter.failedRounds++;
            boldRevCooldownSec = Math.min(boldRevCooldownSec, 0.15);
            if (H_5c && typeof H_5c.setTriedPlaybooks === "function") {
              H_5c.setTriedPlaybooks(stuckRouter.triedPlaybooks);
            }
            // Pop back to `5c-0` so next stuck tick immediately escalates to next untried playbook!
            if (H_5c && typeof H_5c.setState === "function") {
              H_5c.setState("5c-0", "playbook_no_progress_" + codeDone, ctx && ctx.stepCount);
            }
          }
        };

        if (verifiedQuayCliffBold) {
          // Swing rear toward the dry side (`waterRight >= waterLeft` -> dry on LEFT -> reverse `lx = -0.65`)
          const dryRearDir = (readFinite(mgBold.waterRight, 0.0) >= readFinite(mgBold.waterLeft, 0.0)) ? -1 : 1;
          const qAct = L0 ? L0.primReverseClear(dryRearDir, 0.65, 0.50, "pos:bold_quay_cliff_rev") : null;
          act.lx = qAct ? qAct.lx : clamp(0.65 * dryRearDir, -1.0, 1.0);
          act.r2 = 0.0;
          act.l2 = qAct ? qAct.l2 : 0.50;
          act.buttons = [];
          act.tag = "pos:bold_quay_cliff_rev";
          if (H_5c) H_5c.stamp(act, "5c-4");
          isMpcRevOrPeek = true;
        } else if (stuckRouter.activePlaybook === "5c-6") {
          // `5c-6 翻車翻正/棄車`: roll-rock for 2.0s; if righted -> pop back to `5a`, else 4x K6 `triangle` bailout -> `5d`!
          stuckRouter.playbookElapsedSec += dt;
          if (!flipped5cNow && stuckRouter.playbookElapsedSec >= 0.45) {
            finalizePlaybook5c("5c-6", true);
            act.lx = 0.0;
            act.r2 = 0.36;
            act.l2 = 0.0;
            act.buttons = [];
            act.tag = "pos:bold_drive_cruise";
            if (H_5c) H_5c.stamp(act, stuckRouter.callerCode || "5a");
          } else if (stuckRouter.playbookElapsedSec >= stuckRouter.playbookDurSec) {
            for (let fb = 0; fb < 4 && elapsed < durationSec; fb++) {
              const fbAct = L0 ? L0.primRollFlipRecover(stuckRouter.playbookElapsedSec, true)
                : { lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0, buttons: ["triangle"], stage: "door_prompt_triangle", tag: "pos:stuck_5c6_flip_bailout" };
              if (H_5c) H_5c.stamp(fbAct, fb < 2 ? "5c-6" : "5d");
              yield fbAct;
              elapsed += stepDt(ctx.obs);
            }
            clearAllVehicleAndDeadEngineLatches();
            blacklistBailedOutCarSpatial(20.0, 5.5);
            resetMotionStates();
            return buildReturn("vehicle_flipped_bailout", { vehicleFlipped: true, stuckBailout: true, s1: "on_foot" });
          } else {
            const rAct = L0 ? L0.primRollFlipRecover(stuckRouter.playbookElapsedSec, false)
              : { lx: -1.0, r2: 0.36, l2: 0.0, buttons: [], tag: "pos:stuck_5c6_flip_recover" };
            act.lx = rAct.lx;
            act.r2 = rAct.r2;
            act.l2 = rAct.l2;
            act.buttons = [];
            act.tag = rAct.tag;
            if (H_5c) H_5c.stamp(act, "5c-6");
            isMpcRevOrPeek = act.l2 > 0;
          }
        } else if (stuckRouter.activePlaybook === "5c-5") {
          // `5c-5 卡底盤猛搖`: alternating full-lock rev/fwd chassis rock (`0% r2+l2`)
          stuckRouter.playbookElapsedSec += dt;
          if (dynTruth.physMoving) stuckRouter.playbookDispM += dynTruth.physSpeedMps * dt;
          const phaseIdx5 = Math.floor(stuckRouter.playbookElapsedSec / 0.45);
          const rockAct = L0 ? L0.primRockChassis(phaseIdx5, stuckRouter.playbookDir, "pos:stuck_5c5_chassis_rock") : null;
          act.lx = rockAct ? rockAct.lx : (phaseIdx5 % 2 === 0 ? 0.95 : -0.95) * stuckRouter.playbookDir;
          act.r2 = rockAct ? rockAct.r2 : (phaseIdx5 % 2 === 0 ? 0.0 : 0.56);
          act.l2 = rockAct ? rockAct.l2 : (phaseIdx5 % 2 === 0 ? 0.58 : 0.0);
          act.buttons = [];
          act.tag = "pos:stuck_5c5_chassis_rock";
          if (H_5c) H_5c.stamp(act, "5c-5");
          isMpcRevOrPeek = act.l2 > 0;
          if ((activelyMovingNow5d && openFwdClear5d && dynTruth.physSpeedMps >= 3.0) || (stuckRouter.playbookDispM >= 1.5 && dynTruth.physSpeedMps >= 3.0) || stuckRouter.playbookElapsedSec >= stuckRouter.playbookDurSec) {
            finalizePlaybook5c("5c-5", Boolean(activelyMovingNow5d && openFwdClear5d && dynTruth.physSpeedMps >= 3.0));
          }
        } else if (stuckRouter.activePlaybook === "5c-3") {
          // `5c-3 內角脫鉤`: 1.20s SAME-SIDE reverse + 0.90s straight push past clipped corner
          // FSM v232s: If nose-pocketed (`l5 && max(fwdArcs) <= 0.80m`) with open rear (`revCenter >= 2.5m`),
          // keep reverse steer gentle (`|lx| <= 0.22, l2 = 0.65`) so front fenders do not clip sideways,
          // and abort futile forward push early (`>= 0.45s` stalled at `<= 0.80m`)!
          stuckRouter.playbookElapsedSec += dt;
          if (dynTruth.physMoving) stuckRouter.playbookDispM += dynTruth.physSpeedMps * dt;
          const fwdArcs3Now = (bev5c && Array.isArray(bev5c.fwdArcClearM) && bev5c.fwdArcClearM.length >= 7) ? bev5c.fwdArcClearM : null;
          const revArcs3Now = (bev5c && Array.isArray(bev5c.revArcClearM) && bev5c.revArcClearM.length >= 3) ? bev5c.revArcClearM : null;
          let maxFwd3Now = 99.0;
          if (fwdArcs3Now) {
            maxFwd3Now = 0.0;
            for (let f3 = 0; f3 < 7; f3++) {
              const v3 = readFinite(fwdArcs3Now[f3], 0.0);
              if (v3 > maxFwd3Now) maxFwd3Now = v3;
            }
          }
          const revCenter3Now = revArcs3Now ? readFinite(revArcs3Now[1], 0.0) : 0.0;
          const pocketSafe5c3Now = Boolean(l5Locked5c && fwdArcs3Now && maxFwd3Now <= 0.80 && revArcs3Now && revCenter3Now >= 2.5);
          if (stuckRouter.playbookElapsedSec < 1.20) {
            const steerMag3 = pocketSafe5c3Now ? 0.22 : 0.85;
            const l2Mag3 = pocketSafe5c3Now ? 0.65 : 0.50;
            const p3r = L0 ? L0.primReverseClear(stuckRouter.playbookDir, steerMag3, l2Mag3, "pos:stuck_5c3_corner_unhook_rev") : null;
            act.lx = p3r ? p3r.lx : clamp(steerMag3 * stuckRouter.playbookDir, -1.0, 1.0);
            act.r2 = 0.0;
            act.l2 = p3r ? p3r.l2 : l2Mag3;
            act.buttons = [];
            act.tag = "pos:stuck_5c3_corner_unhook_rev";
            isMpcRevOrPeek = true;
            stuckRouter.pocket5c3PushStallSec = 0.0;
          } else {
            const p3f = L0 ? L0.primStraightPushPastCorner(0.0, 0.42, "pos:stuck_5c3_corner_push") : null;
            act.lx = p3f ? p3f.lx : 0.0;
            act.r2 = p3f ? p3f.r2 : 0.42;
            act.l2 = 0.0;
            act.buttons = [];
            act.tag = "pos:stuck_5c3_corner_push";
            if (l5Locked5c && fwdArcs3Now && maxFwd3Now <= 0.80 && dynTruth.physSpeedMps < 0.35) {
              stuckRouter.pocket5c3PushStallSec += dt;
            } else {
              stuckRouter.pocket5c3PushStallSec = 0.0;
            }
          }
          if (H_5c) H_5c.stamp(act, "5c-3");
          const abortFutile5c3Push = Boolean(stuckRouter.playbookElapsedSec >= 1.20 && (stuckRouter.pocket5c3PushStallSec + 1e-6) >= 0.45);
          if (abortFutile5c3Push || (stuckRouter.playbookElapsedSec >= 1.35 && stuckRouter.playbookDispM >= 1.5 && dynTruth.physSpeedMps >= 3.0) || stuckRouter.playbookElapsedSec >= stuckRouter.playbookDurSec) {
            finalizePlaybook5c("5c-3", false);
          }
        } else if (stuckRouter.activePlaybook === "5c-2") {
          // `5c-2 車陣切道` (FSM v232q #3097 E351 c07): `1.35s` reverse clear + `1.35s` committed cut into open lane!
          // Only integrate FORWARD cut displacement (`>= 1.35s` & `physBestClearM >= 2.0`), capped at `<= 6.0 m/s`,
          // and require `>= 0.85s` forward cut (`>= 2.20s`) + open clearance (`>= 3.5m`) before early exit!
          stuckRouter.playbookElapsedSec += dt;
          if (stuckRouter.playbookElapsedSec >= 1.35 && dynTruth.physMoving && !dynTruth.physStuckPushing && !l5Locked5c && dynTruth.physBestClearM >= 2.0) {
            stuckRouter.playbookDispM += Math.min(dynTruth.physSpeedMps, 6.0) * dt;
          }
          if (stuckRouter.playbookElapsedSec < 1.35) {
            const p2r = L0 ? L0.primReverseClear(stuckRouter.playbookDir, 0.72, 0.50, "pos:stuck_5c2_traffic_cut") : null;
            act.lx = p2r ? p2r.lx : clamp(0.72 * stuckRouter.playbookDir, -1.0, 1.0);
            act.r2 = 0.0;
            act.l2 = p2r ? p2r.l2 : 0.50;
            act.buttons = [];
            act.tag = "pos:stuck_5c2_traffic_cut";
            isMpcRevOrPeek = true;
          } else {
            const p2f = L0 ? L0.primCutSteerArc(-stuckRouter.playbookDir, 0.80, 0.42, "pos:stuck_5c2_traffic_cut") : null;
            act.lx = p2f ? p2f.lx : clamp(-0.80 * stuckRouter.playbookDir, -1.0, 1.0);
            act.r2 = p2f ? p2f.r2 : 0.42;
            act.l2 = 0.0;
            act.buttons = [];
            act.tag = "pos:stuck_5c2_traffic_cut";
          }
          if (H_5c) H_5c.stamp(act, "5c-2");
          if ((stuckRouter.playbookElapsedSec >= 2.20 && stuckRouter.playbookDispM >= 2.0 && dynTruth.physSpeedMps >= 3.0 && dynTruth.physBestClearM >= 3.5) || stuckRouter.playbookElapsedSec >= stuckRouter.playbookDurSec) {
            finalizePlaybook5c("5c-2", false);
          }
        } else if (stuckRouter.activePlaybook === "5c-1") {
          // `5c-1 擦牆滑離`: 1.20s smooth peel away from side wall
          stuckRouter.playbookElapsedSec += dt;
          if (dynTruth.physMoving) stuckRouter.playbookDispM += dynTruth.physSpeedMps * dt;
          const p1f = L0 ? L0.primCutSteerArc(stuckRouter.playbookDir, 0.72, 0.38, "pos:stuck_5c1_wall_peel") : null;
          act.lx = p1f ? p1f.lx : clamp(0.72 * stuckRouter.playbookDir, -1.0, 1.0);
          act.r2 = p1f ? p1f.r2 : 0.38;
          act.l2 = 0.0;
          act.buttons = [];
          act.tag = "pos:stuck_5c1_wall_peel";
          if (H_5c) H_5c.stamp(act, "5c-1");
          if ((stuckRouter.playbookElapsedSec >= 0.60 && stuckRouter.playbookDispM >= 1.5 && dynTruth.physSpeedMps >= 3.0) || stuckRouter.playbookElapsedSec >= stuckRouter.playbookDurSec) {
            finalizePlaybook5c("5c-1", false);
          }
        } else if (boldRevLeftSec > 0) {
          boldRevLeftSec = Math.max(0.0, boldRevLeftSec - dt);
          stuckRouter.playbookElapsedSec += dt;
          const slattedFenceWheelspin4 = Boolean(l5Locked5c && hasFlow && flowMag < 0.012 && (!hasMm || mmDiff < 3.0));
          if (dynTruth.physMoving && !slattedFenceWheelspin4) stuckRouter.playbookDispM += dynTruth.physSpeedMps * dt;
          // FSM v232z (#3192 P0 #1 — E361 c07 Unignited Zero-Motion Reverse Proof):
          // On a car that has NEVER moved (`!everMovedLatch`), with ZERO bumper contact (`!l5Locked5c`) and wide-open
          // rear (`openRear6aNow`), if reversing (`l2 >= 0.45`) produces `0.00 m/s` & `< 0.010` flow for `>= 1.20s`
          // even while ambient traffic RPM falsely flipped `physEngineActive = true`, hand straight to `k3_needs_hotwire`
          // `(R)` ignition recovery instead of revving dead for 20s and bailing! (Skips `lowBarrierUnconfirmedProbeActive`,
          // preserving Gate #84's 1.50s probe window 100%!)
          if (
            !everMovedLatch &&
            dynTruth.physSeatedInCar === true &&
            !wantedNow &&
            !blueFlashLatched &&
            !gpuDeadCloseBayVeto &&
            exitOnK3 &&
            !stuckRouter.lowBarrierUnconfirmedProbeActive &&
            !l5Locked5c &&
            openRear6aNow &&
            gpuDeadAttPrior < 2 &&
            dynTruth.physMoving !== true &&
            dynTruth.physSpeedMps < 0.25 &&
            (!hasFlow || flowMag < 0.010)
          ) {
            stuckRouter.neverMovedZeroRevSec = (Number(stuckRouter.neverMovedZeroRevSec) || 0.0) + dt;
            if ((stuckRouter.neverMovedZeroRevSec + 1e-6) >= 1.20) {
              globalThis.__V230_FAST_DEAD_ENGINE_ATTEMPTS__ = gpuDeadAttPrior + 1;
              stuckRouter.neverMovedZeroRevSec = 0.0;
              sawK3 = true;
              resetMotionStates();
              return buildReturn("k3_needs_hotwire", {
                needsHotwire: true,
                engineNotRunningNeedHotwire: true,
                fastDeadEngineHotwire: true,
                gpuDeadEngineTruth: true,
                openHoodDeadEngine: false,
                zeroFlowDeadEngine: true,
                unignitedNeverMovedRevProof: true,
              });
            }
          } else if (everMovedLatch || dynTruth.physMoving === true || dynTruth.physSpeedMps >= 0.4 || (hasFlow && flowMag >= 0.012)) {
            stuckRouter.neverMovedZeroRevSec = 0.0;
          }
          let effRevMag4 = boldRevSteerMag;
          let effRevL24 = 0.50;
          if (stuckRouter.trafficSandwichFullLockActive === true) {
            effRevMag4 = 1.0;
            effRevL24 = 0.65;
            const revArcsTs4 = (bev5c && Array.isArray(bev5c.revArcClearM) && bev5c.revArcClearM.length >= 3) ? bev5c.revArcClearM : null;
            if (revArcsTs4 && Math.max(readFinite(revArcsTs4[0], 0.0), readFinite(revArcsTs4[1], 0.0), readFinite(revArcsTs4[2], 0.0)) < 1.2) {
              boldRevLeftSec = 0.0;
              effRevL24 = 0.0;
            }
          }
          if (stuckRouter.bayJambStraightRevActive === true) {
            // FSM v232u (#3134 E355 c06): Straight-ish `2.00s` jamb back-out (`|lx|<=0.22, l2=0.60, r2=0`),
            // halting immediately if rear clearance closes `< 1.2m`!
            effRevMag4 = Math.min(effRevMag4, 0.22);
            effRevL24 = 0.60;
            const revArcsJ4 = (bev5c && Array.isArray(bev5c.revArcClearM) && bev5c.revArcClearM.length >= 3) ? bev5c.revArcClearM : null;
            if (revArcsJ4 && Math.max(readFinite(revArcsJ4[0], 0.0), readFinite(revArcsJ4[1], 0.0), readFinite(revArcsJ4[2], 0.0)) < 1.2) {
              boldRevLeftSec = 0.0;
            }
          }
          if (stuckRouter.pocketStraightRevActive === true) {
            // FSM v232s (#3112 E353 c06 102m pillar/fence pocket): Straight-back deep extraction (`|lx|<=0.12, l2=0.65`)
            // while nose is still in the narrow slot (`maxFwd < 2.8m || t < 1.50s`), curving smoothly (`0.52`) only
            // once the front clears `>= 2.8m`, dynamically extending up to `3.40s` if moving backward while still tight,
            // and halting immediately if rear clearance drops `< 1.2m`!
            stuckRouter.pocketRevTotalSec += dt;
            if (dynTruth.physMoving || dynTruth.physSpeedMps >= 0.6) {
              stuckRouter.pocketRevSawMotion = true;
            }
            const fwdArcsP4 = (bev5c && Array.isArray(bev5c.fwdArcClearM) && bev5c.fwdArcClearM.length >= 7) ? bev5c.fwdArcClearM : null;
            const revArcsP4 = (bev5c && Array.isArray(bev5c.revArcClearM) && bev5c.revArcClearM.length >= 3) ? bev5c.revArcClearM : null;
            let maxFwdP4 = 0.0;
            if (fwdArcsP4) {
              for (let fi4 = 0; fi4 < 7; fi4++) {
                const v4 = readFinite(fwdArcsP4[fi4], 0.0);
                if (v4 > maxFwdP4) maxFwdP4 = v4;
              }
            }
            const bestRevP4 = revArcsP4
              ? Math.max(readFinite(revArcsP4[0], 0.0), readFinite(revArcsP4[1], 0.0), readFinite(revArcsP4[2], 0.0))
              : readFinite(bev5c && bev5c.bestRevClearM, 4.0);
            if (revArcsP4 && bestRevP4 < 1.2) {
              boldRevLeftSec = 0.0;
              effRevL24 = 0.0;
            } else {
              const frontClearedPocket = Boolean(fwdArcsP4 && maxFwdP4 >= 2.8 && stuckRouter.pocketRevTotalSec >= 1.50);
              effRevMag4 = frontClearedPocket ? 0.52 : 0.12;
              effRevL24 = frontClearedPocket ? 0.55 : 0.65;
              if (
                boldRevLeftSec <= 0.10 &&
                fwdArcsP4 &&
                maxFwdP4 < 2.5 &&
                stuckRouter.pocketRevSawMotion === true &&
                bestRevP4 >= 2.5 &&
                stuckRouter.pocketRevTotalSec < 3.40
              ) {
                const extAdd = Math.min(0.60, 3.40 - stuckRouter.pocketRevTotalSec);
                boldRevLeftSec += extAdd;
                stuckRouter.playbookDurSec += extAdd;
              }
            }
          }
          if (stuckRouter.lowBarrierUnconfirmedProbeActive === true) {
            if (hasFlow && flowMag >= 0.012) {
              stuckRouter.lowBarrierProbeFlowSec += dt;
            } else {
              stuckRouter.lowBarrierProbeFlowSec = 0.0;
            }
            const probeRevMovedNow = Boolean(
              dynTruth.physMoving === true ||
              (hasMm && mmDiff >= 1.0) ||
              (hasFlow && flowMag >= 0.012 && (stuckRouter.lowBarrierProbeFlowSec + 1e-6) >= 0.25)
            );
            if (probeRevMovedNow) {
              stuckRouter.lowBarrierProbeSawMotion = true;
              stuckRouter.lowBarrierConfirmedRunning = true;
              stuckRouter.lowBarrierRevConfirmedDead = false;
              if (boldTurnoutLeftSec <= 0.0) {
                boldTurnoutLeftSec = 1.50;
                stuckRouter.playbookDurSec = stuckRouter.playbookElapsedSec + boldRevLeftSec + boldTurnoutLeftSec;
              }
            }
          }
          if (effRevL24 <= 0.01) {
            act.lx = 0.0;
            act.r2 = 0.0;
            act.l2 = 0.0;
            act.buttons = [];
            act.tag = "pos:bold_stuck_reverse";
          } else {
            const p4r = L0 ? L0.primReverseClear(boldRevDir, effRevMag4, effRevL24, "pos:bold_stuck_reverse") : null;
            act.lx = p4r ? p4r.lx : clamp(effRevMag4 * boldRevDir, -1.0, 1.0);
            act.r2 = 0.0;
            act.l2 = p4r ? p4r.l2 : effRevL24;
            act.buttons = [];
            act.tag = "pos:bold_stuck_reverse";
          }
          if (H_5c) H_5c.stamp(act, "5c-4");
          isMpcRevOrPeek = true;
          if (boldRevLeftSec <= 0.0 && stuckRouter.lowBarrierUnconfirmedProbeActive === true) {
            stuckRouter.lowBarrierUnconfirmedProbeActive = false;
            stuckRouter.lowBarrierProbeFlowSec = 0.0;
            if (!stuckRouter.lowBarrierProbeSawMotion) {
              // Proven 0 reverse motion on unconfirmed-engine car -> dead engine! Hand straight back to `k3`!
              stuckRouter.lowBarrierRevConfirmedDead = true;
              boldTurnoutLeftSec = 0.0;
              boldConsecStuckCount = Math.max(0, boldConsecStuckCount - 1);
              stuckRouter.activePlaybook = null;
              stuckRouter.playbookElapsedSec = 0.0;
              stuckRouter.playbookDurSec = 0.0;
            }
          }
          if (boldRevLeftSec <= 0.0 && boldTurnoutLeftSec <= 0.0 && stuckRouter.activePlaybook === "5c-4") {
            stuckRouter.bayJambStraightRevActive = false;
            finalizePlaybook5c(
              "5c-4",
              (stuckRouter.bayShutterBypassLeftSec > 0.0 || stuckRouter.bayJambCreepLeftSec > 0.0) && stuckRouter.bayShutterHitCount <= 2
            );
          }
        } else if (boldTurnoutLeftSec > 0) {
          boldTurnoutLeftSec = Math.max(0.0, boldTurnoutLeftSec - dt);
          stuckRouter.playbookElapsedSec += dt;
          const slattedFenceWheelspinTo4 = Boolean(l5Locked5c && hasFlow && flowMag < 0.012 && (!hasMm || mmDiff < 3.0));
          if (dynTruth.physMoving && !slattedFenceWheelspinTo4) stuckRouter.playbookDispM += dynTruth.physSpeedMps * dt;
          let earlyCleanExit4 = false;
          if (boldTurnoutLeftSec <= 0.60 && dynTruth.physMoving && !slattedFenceWheelspinTo4 && dynTruth.physSpeedMps >= 4.0 && dynTruth.physBestClearM >= 6.0) {
            boldTurnoutLeftSec = 0.0;
            earlyCleanExit4 = true;
          }
          let turnoutDir4 = -boldRevDir;
          let turnoutMag4 = boldRevSteerMag;
          let turnoutR24 = 0.38;
          if (stuckRouter.trafficSandwichFullLockActive === true) {
            turnoutMag4 = 1.0;
            turnoutR24 = 0.42;
          }
          if (stuckRouter.pocketStraightRevActive === true) {
            turnoutMag4 = 0.68;
            const fwdArcsTo4 = (bev5c && Array.isArray(bev5c.fwdArcClearM) && bev5c.fwdArcClearM.length >= 7) ? bev5c.fwdArcClearM : null;
            if (fwdArcsTo4) {
              const maxLTo = Math.max(readFinite(fwdArcsTo4[0], 0.0), readFinite(fwdArcsTo4[1], 0.0), readFinite(fwdArcsTo4[2], 0.0));
              const maxRTo = Math.max(readFinite(fwdArcsTo4[4], 0.0), readFinite(fwdArcsTo4[5], 0.0), readFinite(fwdArcsTo4[6], 0.0));
              const maxAllTo = Math.max(maxLTo, readFinite(fwdArcsTo4[3], 0.0), maxRTo);
              if (Math.abs(maxRTo - maxLTo) >= 2.0 && Math.max(maxLTo, maxRTo) >= 2.2) {
                turnoutDir4 = maxRTo > maxLTo ? 1 : -1;
              }
              if (maxAllTo <= 0.80 && l5Locked5c && dynTruth.physSpeedMps < 0.35) {
                stuckRouter.pocketTurnoutStallSec += dt;
                if ((stuckRouter.pocketTurnoutStallSec + 1e-6) >= 0.50) {
                  boldTurnoutLeftSec = 0.0;
                }
              } else {
                stuckRouter.pocketTurnoutStallSec = 0.0;
              }
            }
          }
          const p4f = L0 ? L0.primCutSteerArc(turnoutDir4, turnoutMag4, turnoutR24, "pos:bold_stuck_turnout") : null;
          act.lx = p4f ? p4f.lx : clamp(turnoutMag4 * turnoutDir4, -1.0, 1.0);
          act.r2 = p4f ? p4f.r2 : turnoutR24;
          act.l2 = 0.0;
          act.buttons = [];
          act.tag = "pos:bold_stuck_turnout";
          if (H_5c) H_5c.stamp(act, "5c-4");
          if (boldTurnoutLeftSec <= 0.0 && stuckRouter.activePlaybook === "5c-4") {
            finalizePlaybook5c("5c-4", earlyCleanExit4);
          }
        } else if (inFinalBayHomingBold) {
          // FSM v232b (#2846 E331 P0 #1 — Pay 'n' Spray `6a` Steer Sign-Lock + Speed Taper)
          // + FSM v232l (#3014 E342 c05/c06 P1 #3 — Closed Adjacent Shutter `PURE LUBE` Perimeter Bypass):
          // If blocked (`l5ContactLocked || physBestClearM < 1.2`) within `<= 30m` of Pay 'n' Spray while
          // `|navSteer| >= 0.85` points sideways through an adjacent closed wall/shutter (`PURE LUBE`), NEVER
          // keep nosing straight back into the shutter — immediately emit `0` forward `r2`, back out via `5c-4`
          // angled away from the shutter (`boldRevDir = -sign(navSteer)` so nose swings toward the open bay),
          // and swing wide around in `navSteer`'s direction (`pos:bay_shutter_perimeter_bypass`) to line up cleanly!
          isActualBayHoming = true;
          const hudDist6a = readHudDestDistM5c(obs);
          const nearBay30m6a = Boolean(hudDist6a === null || hudDist6a <= 30.0);
          const bayNav6a = (hasNavBold || hasNearBold) ? rawNavForBay6a : bayHomingLastNavSteer;
          if ((stuckRouter.clockSec - stuckRouter.bayShutterLastHitClockSec) > 14.0) {
            stuckRouter.bayShutterHitCount = 0;
          }
          const stalledAtShutter6a = Boolean(
            !dynTruth.physMoving ||
            dynTruth.physSpeedMps < 1.0 ||
            dynTruth.physStuckPushing === true
          );
          const rawShutterHit6a = Boolean(
            nearBay30m6a &&
            stalledAtShutter6a &&
            (l5Locked5c || dynTruth.physBestClearM < 1.2) &&
            Math.abs(bayNav6a) >= 0.85
          );
          if (rawShutterHit6a) {
            stuckRouter.bayShutterBlockSec = (Number(stuckRouter.bayShutterBlockSec) || 0.0) + dt;
          } else {
            stuckRouter.bayShutterBlockSec = 0.0;
          }
          // FSM v232u (#3134 E355 c06 `0.5m` near-sell double-sell cure): Catch `6a` jamb pins (`max(fwd) <= 0.60m`
          // with wide-open rear `rev >= 2.5m`) in `0.55s` even when front-wheel spin reports `physSpeedMps = 3.5 m/s`!
          const noseBuriedOpenRear6a = Boolean(
            nearBay30m6a &&
            bayArcs6a.hasArcs &&
            bayArcs6a.maxAnyM <= 0.60 &&
            openRear6aNow &&
            dynTruth.physEngineActive === true &&
            (!hasFlow || flowMag < 0.015 || dynTruth.physSpeedMps < 5.0)
          );
          if (noseBuriedOpenRear6a) {
            stuckRouter.bayJambZeroFwdSec = (Number(stuckRouter.bayJambZeroFwdSec) || 0.0) + dt;
          } else if (!bayArcs6a.hasArcs || bayArcs6a.maxAnyM >= 1.5) {
            stuckRouter.bayJambZeroFwdSec = 0.0;
          }
          const jambPin6aNow = Boolean(
            noseBuriedOpenRear6a &&
            (stuckRouter.bayJambZeroFwdSec + 1e-6) >= 0.55
          );
          const shutterBlocked6aNow = Boolean(
            (rawShutterHit6a && (dynTruth.physStuckPushing === true || (stuckRouter.bayShutterBlockSec + 1e-6) >= 0.15)) ||
            jambPin6aNow
          );
          if (shutterBlocked6aNow) {
            stuckRouter.bayShutterBlockSec = 0.0;
            stuckRouter.bayJambZeroFwdSec = 0.0;
            stuckRouter.bayShutterHitCount = (stuckRouter.bayShutterHitCount || 0) + 1;
            stuckRouter.bayShutterLastHitClockSec = stuckRouter.clockSec;
            // FSM v232l R2 (#3021 P1 #1) + FSM v232u (#3134 E355 c06): Keep strict Hit #4 bailout on closed-shutter /
            // boxed-in cars (`Gate #83 C1/C2/C3` & `Gate #86`), while raising cap to Hit #7 when inside `6a` (`<=25m`)
            // with healthy engine & explicit open rear (`rev >= 2.5m`) so we NEVER bail out 3m from an open bay!
            if (stuckRouter.bayShutterHitCount >= bayShutterHitCap6a) {
              boldExitToRoadSec = 0.0;
              boldExitToRoadTotalSec = 0.0;
              boldExitRoadCleanSec = 0.0;
              stuckRouter.barrier5bHandoffActive = false;
              stuckRouter.bayShutterBypassLeftSec = 0.0;
              stuckRouter.bayJambCreepLeftSec = 0.0;
              stuckRouter.bayOpenCavitySec = 0.0;
              stuckRouter.bayJambStraightRevActive = false;
              if (H_5c && typeof H_5c.setState === "function") {
                H_5c.setState("5d", "6a_shutter_exhausted_bailout", ctx && ctx.stepCount);
              }
              const bShRes = yield* yieldBailoutTriWithVetoCheck(
                { lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0, buttons: ["triangle"], stage: "door_prompt_triangle", tag: "pos:dead_engine_bailout_tri", exitGuardAllowExhausted: Boolean(!hasMm || mmDiff < 2.0), exitGuardAllowBayShutter: Boolean(!hasMm || mmDiff < 2.0) },
                "5d",
                H_5c
              );
              if (bShRes && bShRes.vetoed) {
                stuckRouter.bayShutterHitCount = 0;
                stuckRouter.failedRounds = 0;
                stuckRouter.triedPlaybooks = [];
                continue;
              }
              clearAllVehicleAndDeadEngineLatches();
              blacklistBailedOutCarSpatial(20.0, 5.5);
              resetMotionStates();
              return buildReturn("stuck_5c_exhausted_bailout", { stuckBailout: true, bayShutterBailout: true, s1: "on_foot" });
            }
            const armedBypass6a = armBay6aHitRecovery(bayNav6a, jambPin6aNow);
            stuckRouter.callerCode = "6a";
            stuckRouter.cleanCruiseSec = 0.0;
            stuckRouter.cleanCruiseDispM = 0.0;
            if (H_5c && typeof H_5c.setState === "function") {
              H_5c.setState("5c-0", armedBypass6a ? "6a_closed_shutter_bypass" : "6a_open_bay_jamb_realign", ctx && ctx.stepCount);
            }
            stuckRouter.activePlaybook = "5c-4";
            stuckRouter.playbookElapsedSec = 0.0;
            stuckRouter.playbookDurSec = boldRevLeftSec;
            stuckRouter.playbookDir = boldRevDir;
            stuckRouter.playbookDispM = 0.0;
            const trigL26a = stuckRouter.bayJambStraightRevActive ? 0.60 : 0.50;
            const p4Sh = L0 ? L0.primReverseClear(boldRevDir, boldRevSteerMag, trigL26a, "pos:bold_stuck_reverse") : null;
            act.lx = p4Sh ? p4Sh.lx : clamp(boldRevSteerMag * boldRevDir, -1.0, 1.0);
            act.r2 = 0.0;
            act.l2 = p4Sh ? p4Sh.l2 : trigL26a;
            act.buttons = [];
            act.tag = "pos:bold_stuck_reverse";
            if (H_5c) H_5c.stamp(act, "5c-4");
            stuckReversesInSlice++;
            isMpcRevOrPeek = true;
          } else if (stuckRouter.bayShutterBypassLeftSec > 0.0) {
            stuckRouter.bayShutterBypassLeftSec = Math.max(0.0, stuckRouter.bayShutterBypassLeftSec - dt);
            const openBayAligned6a = Boolean(
              !l5Locked5c &&
              dynTruth.physBestClearM >= 5.0 &&
              Math.abs(bayNav6a) < 0.45 &&
              Math.abs(liveDestBearingBay) < 0.35
            );
            const openBayCavityAhead6a = Boolean(
              bayArcs6a.hasArcs &&
              !stalledAtShutter6a && (
                bayArcs6a.maxCenterInnerM >= 5.0 ||
                (bayArcs6a.maxCenterM >= 7.0 && Math.abs(bayArcs6a.rightWingM - bayArcs6a.leftWingM) >= 2.5)
              )
            );
            if (openBayAligned6a) {
              stuckRouter.bayShutterBypassLeftSec = 0.0;
              act.lx = Number(clamp(liveDestBearingBay * 1.15, -0.70, 0.70).toFixed(4));
              act.r2 = liveDestDistNorm <= 0.20 ? 0.34 : 0.38;
              act.l2 = 0.0;
              act.buttons = [];
              act.tag = "pos:final_garage_homing";
              if (H_5c) H_5c.stamp(act, "6a");
            } else if (openBayCavityAhead6a) {
              // FSM v232o + v232p (#3083 E349 c02 + #3090 E350 c03): Wide-open Pay 'n' Spray bay cavity
              // (`[2..4] >= 5.0m` OR dominant side-bay wing `[1]/[5] >= 7.0m` with `>= 2.5m` margin) —
              // immediately cancel perimeter bypass even if minimapNavSteer stays saturated at ±1.0, and creep straight in!
              stuckRouter.bayShutterBypassLeftSec = 0.0;
              stuckRouter.bayJambCreepLeftSec = 2.50;
              const entryLx6a = clamp(bayArcs6a.bestSteer, -0.45, 0.45);
              stuckRouter.bayJambCreepSteer = entryLx6a;
              const spdEntry6a = dynTruth.physSpeedMps;
              act.lx = Number(entryLx6a.toFixed(4));
              act.r2 = spdEntry6a >= 8.0 ? 0.20 : (spdEntry6a < 1.5 ? 0.24 : 0.22);
              act.l2 = 0.0;
              act.buttons = [];
              act.tag = "pos:open_bay_jamb_creep";
              if (H_5c) H_5c.stamp(act, "6a");
            } else {
              // FSM v232p (#3090 E350 c03): If BEV proves one flank wing is decisively more open (`>= 5.0m` & `>= 2.0m`
              // margin over opposite wing), steer bypass toward the wider open BEV side instead of stale `nav=-1.0`!
              if (bayArcs6a.widerWingDir !== 0) {
                stuckRouter.bayShutterBypassDir = bayArcs6a.widerWingDir;
              }
              const bDir6a = stuckRouter.bayShutterBypassDir !== 0
                ? stuckRouter.bayShutterBypassDir
                : (bayNav6a >= 0 ? 1 : -1);
              const openSt6a = clamp(readFinite(dynTruth.physBestOpenSteer, 0.0), -1.0, 1.0);
              let bypassLx6a = bDir6a * 0.78;
              if (openSt6a * bDir6a > 0.10) {
                bypassLx6a = clamp(0.55 * (bDir6a * 0.78) + 0.45 * openSt6a, -0.85, 0.85);
              } else if (dynTruth.physBestClearM < 3.5 && Math.abs(openSt6a) >= 0.25) {
                bypassLx6a = clamp(openSt6a * 0.85, -0.85, 0.85);
              }
              act.lx = Number(clamp(bypassLx6a, -0.85, 0.85).toFixed(4));
              act.r2 = 0.36;
              act.l2 = 0.0;
              act.buttons = [];
              act.tag = "pos:bay_shutter_perimeter_bypass";
              if (H_5c) H_5c.stamp(act, "6a");
            }
          } else if (stuckRouter.bayJambCreepLeftSec > 0.0) {
            // FSM v232o + v232p (#3083 E349 c02 + #3090 E350 c03): Post-jamb-graze gentle creep (`r2=0.20..0.24`,
            // `|lx|<=0.45`) steered smoothly along the deepest open forward ray (`fwdArcClearM[1..5]`) directly into the open bay!
            stuckRouter.bayJambCreepLeftSec = Math.max(0.0, stuckRouter.bayJambCreepLeftSec - dt);
            let creepLx6a;
            if (bayArcs6a.hasArcs && bayArcs6a.maxCenterM >= 5.0) {
              creepLx6a = clamp(openBayCavity6aNow ? stuckRouter.bayOpenCavitySteer : bayArcs6a.bestSteer, -0.45, 0.45);
              stuckRouter.bayJambCreepSteer = creepLx6a;
            } else if (stuckRouter.bayOpenCavitySec > 0.0) {
              creepLx6a = Math.abs(stuckRouter.bayOpenCavitySteer) >= 0.08
                ? clamp(stuckRouter.bayOpenCavitySteer, -0.45, 0.45)
                : clamp(stuckRouter.bayOpenCavitySteer + clamp(bayNav6a, -1.0, 1.0) * 0.12, -0.45, 0.45);
            } else if (bayArcs6a.hasArcs && bayArcs6a.maxCenterM >= 2.0) {
              creepLx6a = clamp(bayArcs6a.bestSteer, -0.45, 0.45);
            } else {
              creepLx6a = clamp(
                Math.abs(stuckRouter.bayJambCreepSteer) > 0.01
                  ? stuckRouter.bayJambCreepSteer
                  : (bayNav6a * 0.35),
                -0.45,
                0.45
              );
            }
            const spdCreep6a = dynTruth.physSpeedMps;
            act.lx = Number(clamp(creepLx6a, -0.45, 0.45).toFixed(4));
            act.r2 = spdCreep6a >= 8.0 ? 0.20 : (spdCreep6a < 1.5 ? 0.24 : 0.22);
            act.l2 = 0.0;
            act.buttons = [];
            act.tag = "pos:open_bay_jamb_creep";
            if (H_5c) H_5c.stamp(act, "6a");
          } else {
            let homingLx6a = rawBayHomingBold
              ? clamp(liveDestBearingBay * 1.15, -0.70, 0.70)
              : clamp((bayNavAvailable6a ? rawNavForBay6a : bayHomingLastNavSteer) * 0.85, -0.70, 0.70);
            if (bayNavStrong6a) {
              if (!rawBayHomingBold || (homingLx6a * rawNavForBay6a < -0.10)) {
                homingLx6a = clamp(rawNavForBay6a * 0.85, -0.70, 0.70);
              }
            }
            act.lx = Number(homingLx6a.toFixed(4));
            const spd6a = dynTruth.physSpeedMps;
            if (spd6a >= 15.0) {
              act.r2 = 0.22;
            } else if (spd6a > 11.0) {
              act.r2 = 0.28;
            } else {
              act.r2 = liveDestDistNorm <= 0.20 ? 0.34 : 0.38;
            }
            act.l2 = 0.0;
            act.buttons = [];
            act.tag = "pos:final_garage_homing";
            if (H_5c) H_5c.stamp(act, "6a");
          }
        } else if (
          !inFinalBayHomingBold && (
            stuckRouter.antiDragOutRevLeftSec > 0.0 ||
            stuckRouter.antiDragOutFwdLeftSec > 0.0 ||
            (antiDragOutEligibleNow && stuckRouter.antiDragOutCooldownSec <= 0.0 && (stuckRouter.antiDragOutLowSpeedSec + 1e-6) >= 1.00)
          )
        ) {
          // FSM v235a Pillar 3 (Anti-Drag-Out Low-Speed Surge Execution, `0% r2+l2`):
          // Find widest open forward arc `[0..6]` & open rear clearance to immediately peel out!
          let bestFwdAdM = dynTruth.physBestClearM;
          let bestFwdAdSteer = clamp(readFinite(dynTruth.physBestOpenSteer, 0.0), -0.90, 0.90);
          if (fwdArcs5cPre) {
            let maxAd = -1.0;
            let bestAdIdx = 3;
            for (let ai = 0; ai < 7; ai++) {
              const av = readFinite(fwdArcs5cPre[ai], 0.0);
              if (av > maxAd + 1e-6 || (Math.abs(av - maxAd) <= 1e-6 && Math.abs(ai - 3) < Math.abs(bestAdIdx - 3))) {
                maxAd = av;
                bestAdIdx = ai;
              }
            }
            bestFwdAdM = Math.max(0.0, maxAd);
            bestFwdAdSteer = clamp((bestAdIdx - 3) * 0.34, -0.90, 0.90);
          }
          const bestRevAdM = revArcs6aPre ? maxRev6aPre : bevRevClear5c;
          if (stuckRouter.antiDragOutRevLeftSec <= 0.0 && stuckRouter.antiDragOutFwdLeftSec <= 0.0) {
            stuckRouter.antiDragOutLowSpeedSec = 0.0;
            stuckRouter.antiDragOutCooldownSec = 2.50;
            stuckRouter.antiDragOutRevExtended = false;
            if (!l5Locked5c && bestFwdAdM >= 5.0) {
              stuckRouter.antiDragOutFwdLeftSec = 1.10;
              stuckRouter.antiDragOutDir = bestFwdAdSteer >= 0 ? 1 : -1;
            } else if (bestRevAdM >= 2.0) {
              stuckRouter.antiDragOutDir = dynTruth.physBestRevDir !== 0
                ? (dynTruth.physBestRevDir >= 0 ? 1 : -1)
                : (bestFwdAdSteer >= 0 ? -1 : 1);
              stuckRouter.antiDragOutRevLeftSec = 0.95;
              stuckRouter.antiDragOutFwdLeftSec = 1.05;
            } else {
              stuckRouter.antiDragOutFwdLeftSec = 1.00;
              stuckRouter.antiDragOutDir = bestFwdAdSteer >= 0 ? 1 : -1;
            }
          }
          if (stuckRouter.antiDragOutRevLeftSec > 0.0 && revArcs6aPre && maxRev6aPre < 1.2) {
            stuckRouter.antiDragOutRevLeftSec = 0.0;
          }
          // FSM v235c (E414 c05 scaffolding wall re-ram cure!) + FSM v235p (E431 c06 404m NPC dragout surge cure!):
          // If forward path is STILL hard-pinned into a wall (`bestFwdAdM < 1.0m`) AND the car is actually stalled/pinned
          // (`l5Locked5c || physSpeedMps < 1.5`), NEVER slam `r2=0.58` straight back into the concrete wall — extend reverse
          // once (`0.85s`) if rear is open, else drop out to `5c` unstuck! When already surging away (`spd >= 1.5 && !l5Locked5c`),
          // ignore transient 1-frame pedestrian/curb BEV blips so we NEVER abort `anti_dragout_surge_fwd` in front of an angry NPC!
          if (
            stuckRouter.antiDragOutRevLeftSec <= 0.0 &&
            stuckRouter.antiDragOutFwdLeftSec > 0.0 &&
            bestFwdAdM < 1.0 &&
            (l5Locked5c || dynTruth.physSpeedMps < 1.5)
          ) {
            if (bestRevAdM >= 2.0 && !stuckRouter.antiDragOutRevExtended) {
              stuckRouter.antiDragOutRevExtended = true;
              stuckRouter.antiDragOutRevLeftSec = 0.85;
            } else {
              stuckRouter.antiDragOutFwdLeftSec = 0.0;
            }
          }
          if (stuckRouter.antiDragOutRevLeftSec > 0.0) {
            stuckRouter.antiDragOutRevLeftSec = Math.max(0.0, stuckRouter.antiDragOutRevLeftSec - dt);
            act.lx = Number(clamp(stuckRouter.antiDragOutDir * 0.85, -1.0, 1.0).toFixed(4));
            act.r2 = 0.0;
            act.l2 = 0.68;
            act.buttons = [];
            act.tag = "pos:anti_dragout_rev";
            if (H_5c) H_5c.stamp(act, "5c-4");
            isMpcRevOrPeek = true;
          } else if (stuckRouter.antiDragOutFwdLeftSec > 0.0) {
            stuckRouter.antiDragOutFwdLeftSec = Math.max(0.0, stuckRouter.antiDragOutFwdLeftSec - dt);
            if (stuckRouter.antiDragOutFwdLeftSec < 0.50 && dynTruth.physSpeedMps >= 8.5 && bestFwdAdM >= 6.0 && !l5Locked5c) {
              stuckRouter.antiDragOutFwdLeftSec = 0.0;
            }
            const surgeLxAd = (bestFwdAdM >= 4.0)
              ? bestFwdAdSteer
              : clamp(-stuckRouter.antiDragOutDir * 0.78, -0.90, 0.90);
            act.lx = Number(clamp(surgeLxAd, -0.90, 0.90).toFixed(4));
            act.r2 = (!l5Locked5c && bestFwdAdM >= 4.5) ? 0.72 : 0.58;
            act.l2 = 0.0;
            act.buttons = [];
            act.tag = "pos:anti_dragout_surge_fwd";
            if (H_5c) H_5c.stamp(act, "5a");
          }
        } else if (boldExitToRoadSec > 0) {
          // FSM v231c (#2803 — `pos:bold_exit_to_road` "先上馬路"):
          // Temporarily ZERO out through-fence `navSteer` pull (`0.0 * navSteer`) and steer 100% toward the
          // widest open paved road/driveway (`corridorRoad9` weighted by `corridorDepth9` & `bev.fwdArcClearM` +
          // GPU `physBestOpenSteer`, biased along committed parallel-exit direction `boldExitToRoadDir`)!
          const r9Ex = (Array.isArray(obs.corridorRoad9) && obs.corridorRoad9.length === 9) ? obs.corridorRoad9 : null;
          const d9Ex = (Array.isArray(obs.corridorDepth9) && obs.corridorDepth9.length === 9) ? obs.corridorDepth9 : null;
          const bevEx = (obs.bev && typeof obs.bev === "object")
            ? obs.bev
            : ((obs.bev25cm && typeof obs.bev25cm === "object") ? obs.bev25cm : null);
          const fwd7Ex = (bevEx && Array.isArray(bevEx.fwdArcClearM) && bevEx.fwdArcClearM.length >= 7) ? bevEx.fwdArcClearM : null;
          let roadWSumEx = 0.0;
          let roadXSumEx = 0.0;
          if (r9Ex) {
            for (let ri = 0; ri < 9; ri++) {
              const rValEx = Math.max(0.0, readFinite(r9Ex[ri], 0.0));
              if (rValEx <= 0.05) continue;
              const xNormEx = (ri - 4) / 4.0;
              const dValEx = d9Ex ? clamp(readFinite(d9Ex[ri], 0.7), 0.15, 1.0) : 0.75;
              const arcIdxEx = clamp(Math.round((ri / 8.0) * 6.0), 0, 6);
              const arcWEx = fwd7Ex ? clamp(readFinite(fwd7Ex[arcIdxEx], 8.0) / 12.0, 0.25, 1.50) : 1.0;
              const sameSideBonus = (xNormEx * boldExitToRoadDir > 0.05) ? 1.25 : 1.0;
              const wEx = rValEx * dValEx * arcWEx * sameSideBonus;
              roadWSumEx += wEx;
              roadXSumEx += wEx * xNormEx;
            }
          }
          const openSteerEx = clamp(readFinite(dynTruth.physBestOpenSteer, 0.0), -1.0, 1.0);
          let targetLxExit;
          if (roadWSumEx >= 0.12) {
            const roadSteerEx = clamp((roadXSumEx / roadWSumEx) * 1.15, -0.85, 0.85);
            targetLxExit = clamp(0.65 * roadSteerEx + 0.25 * openSteerEx + 0.10 * (0.45 * boldExitToRoadDir), -0.85, 0.85);
          } else if (Math.abs(openSteerEx) >= 0.45) {
            targetLxExit = clamp(0.65 * openSteerEx + 0.35 * (0.45 * boldExitToRoadDir), -0.85, 0.85);
          } else {
            targetLxExit = clamp(0.55 * (0.50 * boldExitToRoadDir) + 0.45 * openSteerEx, -0.80, 0.80);
            if (Math.abs(targetLxExit) < 0.22) {
              targetLxExit = 0.35 * boldExitToRoadDir;
            }
          }
          // FSM v232k (#2990 E341 P1 #4 — Courtyard `>= 4` Cycle Wide `+90°/-90°` Open-Gate Sweep):
          // When `>= 4` `5c-4` cycles occurred within 30s with `< 25m` HUD dist drop, stop repeating the same
          // straight courtyard heading and sweep wide (`±0.85`) toward the widest open BEV gap (`bestOpenBearing`)!
          const courtyardCount5b = Array.isArray(stuckRouter.courtyard5c4Events)
            ? stuckRouter.courtyard5c4Events.filter((ev) => ev && (stuckRouter.clockSec - ev.t) <= 30.0).length
            : 0;
          if (courtyardCount5b >= 4) {
            const bevOpenBear5b = (bevEx && Number.isFinite(Number(bevEx.bestOpenBearing)))
              ? clamp(Number(bevEx.bestOpenBearing), -1.0, 1.0)
              : openSteerEx;
            let sweepSign5b = stuckRouter.courtyardSweepSign >= 0 ? 1 : -1;
            if (courtyardCount5b === 4 && Math.abs(bevOpenBear5b) >= 0.25) {
              sweepSign5b = bevOpenBear5b >= 0 ? 1 : -1;
              // FSM v232k R2 (#2997 Red-Team P1 #3): Sync `courtyardSweepSign` on Cycle 4 override so
              // Cycle 5 flips cleanly to the opposite `-sweepSign5b` instead of repeating the same side!
              stuckRouter.courtyardSweepSign = sweepSign5b;
            } else if (Math.abs(bevOpenBear5b) >= 0.45 && (bevOpenBear5b * sweepSign5b > 0)) {
              sweepSign5b = bevOpenBear5b >= 0 ? 1 : -1;
            }
            targetLxExit = clamp(sweepSign5b * 0.85, -0.85, 0.85);
          }
          const maxExitStep = 5.5 * clamp(dt, 0.005, 0.050);
          const candidateLxExit = clamp(prevOutLx + clamp(targetLxExit - prevOutLx, -maxExitStep, maxExitStep), -1.0, 1.0);
          // FSM v232j (#2965 P0 #2 — E339 c08 Jersey Barrier High-Center Guard in `5b` `pos:bold_exit_to_road`):
          // NEVER drive forward into a direction whose BEV clearance is blocked (`physBestClearM < 1.2m` OR chosen
          // steer-side arc clearance `< 1.0m` OR `l5ContactLocked`) just because `corridorRoad9` sees street pixels
          // *across* a concrete Jersey barrier! Hand off immediately to `5c-0 -> 5c-4` (or `5c-5` if `5c-4` tried/tilted)!
          const chosenArcIdx5b = clamp(Math.round(((candidateLxExit + 1.0) * 0.5) * 6.0), 0, 6);
          const chosenSideClearM5b = fwd7Ex
            ? readFinite(fwd7Ex[chosenArcIdx5b], null)
            : (candidateLxExit > 0.20 ? rightM5c : (candidateLxExit < -0.20 ? leftM5c : null));
          const curbL5WhileFastOpen5b = Boolean(
            l5Locked5c &&
            activelyMovingNow5d &&
            openFwdClear5d &&
            (chosenSideClearM5b === null || chosenSideClearM5b >= 2.0)
          );
          const barrierBlocked5bNow = Boolean(
            (l5Locked5c && !curbL5WhileFastOpen5b) ||
            dynTruth.physBestClearM < 1.2 ||
            (chosenSideClearM5b !== null && chosenSideClearM5b < 1.0)
          );
          if (barrierBlocked5bNow) {
            stuckRouter.callerCode = "5b";
            stuckRouter.cleanCruiseSec = 0.0;
            stuckRouter.cleanCruiseDispM = 0.0;
            stuckRouter.barrier5bHandoffActive = true;
            // FSM v232j R2 (#2971) + FSM v233c (#3221 E364 c02/c04/c06/c07):
            // NEVER fire `5b_barrier_exhausted_bailout` on a moving or upright drivable running car!
            const openIntersectionRunningVeto5b = Boolean(runningDrivableAntiSuicide5d);
            const exhausted5bBarrier = Boolean(
              compoundBounceLivelockNow || (
                !openIntersectionRunningVeto5b && (
                  (stuckRouter.triedPlaybooks.indexOf("5c-4") >= 0 && stuckRouter.triedPlaybooks.indexOf("5c-5") >= 0) ||
                  stuckRouter.failedRounds >= 3
                )
              )
            );
            if (openIntersectionRunningVeto5b && ((stuckRouter.triedPlaybooks.indexOf("5c-4") >= 0 && stuckRouter.triedPlaybooks.indexOf("5c-5") >= 0) || stuckRouter.failedRounds >= 3)) {
              recordAntiSuicideVeto5d();
              stuckRouter.failedRounds = 0;
              stuckRouter.triedPlaybooks = [];
              stuckRouter.barrier5bHandoffActive = false;
              boldExitToRoadSec = 0.0;
              boldExitToRoadTotalSec = 0.0;
              boldExitRoadCleanSec = 0.0;
              if (H_5c && typeof H_5c.setTriedPlaybooks === "function") H_5c.setTriedPlaybooks([]);
            }
            if (exhausted5bBarrier) {
              boldExitToRoadSec = 0.0;
              boldExitToRoadTotalSec = 0.0;
              boldExitRoadCleanSec = 0.0;
              stuckRouter.barrier5bHandoffActive = false;
              if (H_5c && typeof H_5c.setState === "function") {
                H_5c.setState("5d", compoundBounceLivelockNow ? "compound_bounce_livelock_bailout" : "5b_barrier_exhausted_bailout", ctx && ctx.stepCount);
              }
              const zeroMotGlobal5b = Number(globalThis.__FSM_EXIT_GUARD_ZERO_MOTION_SEC__) || 0.0;
              const trulyImmovable5b = Boolean(
                zeroMotGlobal5b >= 6.0 &&
                dynTruth.physMoving !== true &&
                dynTruth.physSpeedMps < 0.05 &&
                (!hasMm || mmDiff < 0.25)
              );
              const allowExhausted5b = Boolean(
                (!hasMm || mmDiff < 2.0) && (
                  compoundBounceLivelockNow ||
                  trulyImmovable5b ||
                  ((stuckRouter.openIntersectionVetoCount || 0) >= 2 && dynTruth.physSpeedMps < 2.0)
                )
              );
              const bAct5bBase = { lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0, buttons: ["triangle"], stage: "door_prompt_triangle", tag: "pos:dead_engine_bailout_tri" };
              if (allowExhausted5b) bAct5bBase.exitGuardAllowExhausted = true;
              const b5bRes = yield* yieldBailoutTriWithVetoCheck(bAct5bBase, "5d", H_5c);
              if (b5bRes && b5bRes.vetoed) {
                stuckRouter.failedRounds = 0;
                stuckRouter.triedPlaybooks = [];
                stuckRouter.barrier5bHandoffActive = false;
                if (compoundBounceLivelockNow) {
                  stuckRouter.compoundRevEvents = [];
                  stuckRouter.compoundStoppedSec = 0.0;
                }
                if (H_5c && typeof H_5c.setTriedPlaybooks === "function") H_5c.setTriedPlaybooks([]);
                continue;
              }
              clearAllVehicleAndDeadEngineLatches();
              blacklistBailedOutCarSpatial(20.0, 5.5);
              resetMotionStates();
              return buildReturn("stuck_5c_exhausted_bailout", Object.assign({ stuckBailout: true, s1: "on_foot" }, compoundBounceLivelockNow ? { compoundBounceBailout: true } : {}));
            }
            if (H_5c && typeof H_5c.setState === "function") {
              H_5c.setState("5c-0", "5b_barrier_blocked_handoff", ctx && ctx.stepCount);
            }
            const useRock5c5 = Boolean(
              (tiltedBeached5cNow && stuckRouter.triedPlaybooks.indexOf("5c-5") < 0) ||
              (stuckRouter.triedPlaybooks.indexOf("5c-4") >= 0 && stuckRouter.triedPlaybooks.indexOf("5c-5") < 0)
            );
            const awayBarrierDir = dynTruth.physBestRevDir !== 0
              ? dynTruth.physBestRevDir
              : (candidateLxExit >= 0 ? -1 : 1);
            if (useRock5c5) {
              // Decrement `5b` timer toward expiry while preserving a `0.5s` handoff window so immediate post-`5c-5`
              // exhaustion enters `exhausted5bBarrier` -> `5d` bailout cleanly even if `physStuckPushing === false`!
              boldExitToRoadSec = Math.max(0.5, Math.min(boldExitToRoadSec, 1.5));
              boldExitToRoadTotalSec = Math.min(10.0, boldExitToRoadTotalSec + 2.0);
              stuckRouter.activePlaybook = "5c-5";
              stuckRouter.playbookElapsedSec = 0.0;
              stuckRouter.playbookDurSec = 2.00;
              stuckRouter.playbookDir = awayBarrierDir;
              stuckRouter.playbookDispM = 0.0;
              const r5b = L0 ? L0.primRockChassis(0, awayBarrierDir, "pos:stuck_5c5_chassis_rock") : null;
              act.lx = r5b ? r5b.lx : clamp(0.95 * awayBarrierDir, -1.0, 1.0);
              act.r2 = 0.0;
              act.l2 = r5b ? r5b.l2 : 0.58;
              act.buttons = [];
              act.tag = "pos:stuck_5c5_chassis_rock";
              if (H_5c) H_5c.stamp(act, "5c-5");
            } else {
              const cyBar4 = recordCourtyard5c4Cycle(obs);
              const cpBar4 = recordCompoundRevEvent(obs);
              const compBar4Bail = Boolean(isCompoundBounceStoppedReady && cpBar4.count >= 8 && cpBar4.spanSec >= 35.0);
              if ((cyBar4.count >= 6 || compBar4Bail) && !inFinalBayHomingBold) {
                if (runningDrivableAntiSuicide5d && !compBar4Bail) {
                  recordAntiSuicideVeto5d();
                  stuckRouter.courtyard5c4Events = [];
                  stuckRouter.failedRounds = 0;
                  stuckRouter.triedPlaybooks = [];
                  stuckRouter.barrier5bHandoffActive = false;
                  if (H_5c && typeof H_5c.setTriedPlaybooks === "function") H_5c.setTriedPlaybooks([]);
                } else {
                  boldExitToRoadSec = 0.0;
                  boldExitToRoadTotalSec = 0.0;
                  boldExitRoadCleanSec = 0.0;
                  stuckRouter.barrier5bHandoffActive = false;
                  stuckRouter.courtyard5c4Events = [];
                  if (H_5c && typeof H_5c.setState === "function") {
                    H_5c.setState("5d", compBar4Bail ? "compound_bounce_livelock_bailout" : "courtyard_6_cycles_bailout", ctx && ctx.stepCount);
                  }
                  const allowExhaustedCy2 = Boolean(
                    (!hasMm || mmDiff < 2.0) && (
                      compBar4Bail ||
                      ((stuckRouter.openIntersectionVetoCount || 0) >= 2 && dynTruth.physSpeedMps < 2.0) ||
                      (stuckRouter.trafficSandwichVetoCount || 0) >= 4
                    )
                  );
                  const bActCy2Base = { lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0, buttons: ["triangle"], stage: "door_prompt_triangle", tag: "pos:dead_engine_bailout_tri" };
                  if (allowExhaustedCy2) bActCy2Base.exitGuardAllowExhausted = true;
                  const bCy2Res = yield* yieldBailoutTriWithVetoCheck(bActCy2Base, "5d", H_5c);
                  if (bCy2Res && bCy2Res.vetoed) {
                    stuckRouter.courtyard5c4Events = [];
                    stuckRouter.failedRounds = 0;
                    stuckRouter.triedPlaybooks = [];
                    stuckRouter.barrier5bHandoffActive = false;
                    if (compBar4Bail) {
                      stuckRouter.compoundRevEvents = [];
                      stuckRouter.compoundStoppedSec = 0.0;
                    }
                    if (H_5c && typeof H_5c.setTriedPlaybooks === "function") H_5c.setTriedPlaybooks([]);
                    continue;
                  }
                  clearAllVehicleAndDeadEngineLatches();
                  blacklistBailedOutCarSpatial(20.0, 5.5);
                  resetMotionStates();
                  return buildReturn("stuck_5c_exhausted_bailout", Object.assign({ stuckBailout: true, courtyardBailout: true, s1: "on_foot" }, compBar4Bail ? { compoundBounceBailout: true } : {}));
                }
              }
              stuckRouter.since5c4EndSec = 0.0;
              boldExitToRoadSec = Math.max(0.5, boldExitToRoadSec - 1.5);
              boldExitToRoadTotalSec = Math.min(10.0, boldExitToRoadTotalSec + 1.5);
              boldConsecStuckCount++;
              boldRevDir = awayBarrierDir;
              boldCommittedRevDir = awayBarrierDir;
              // FSM v232v (#3153 E356 c02 Brickell lot boxed-in `5b` oscillation cure):
              // When boxed in front (`max(fwd) <= 1.50m`) with wide-open rear aisle (`rev[1] >= 2.5m && max(rev) >= 3.0m`),
              // extract STRAIGHT BACK (`|lx| <= 0.12, l2 = 0.65`, extending up to `3.4s` until `max(fwd) >= 2.5m`) instead
              // of short full-lock `lx = ±0.85` re-ramming the same parked row!
              let maxFwd5bBox = 99.0;
              if (fwd7Ex) {
                maxFwd5bBox = 0.0;
                for (let f5i = 0; f5i < 7; f5i++) {
                  const fv5 = readFinite(fwd7Ex[f5i], 0.0);
                  if (fv5 > maxFwd5bBox) maxFwd5bBox = fv5;
                }
              }
              const rev7Ex5b = (bevEx && Array.isArray(bevEx.revArcClearM) && bevEx.revArcClearM.length >= 3) ? bevEx.revArcClearM : null;
              const revCen5b = rev7Ex5b ? readFinite(rev7Ex5b[1], 0.0) : 0.0;
              const maxRev5b = rev7Ex5b
                ? Math.max(readFinite(rev7Ex5b[0], 0.0), revCen5b, readFinite(rev7Ex5b[2], 0.0))
                : 0.0;
              const lotBoxedStraight5b = Boolean(fwd7Ex && maxFwd5bBox <= 1.50 && rev7Ex5b && revCen5b >= 2.5 && maxRev5b >= 3.0 && !tiltedBeached5cNow);
              const seeThroughFence5b = Boolean(
                l5Locked5c &&
                fwd7Ex &&
                maxFwd5bBox >= 2.5 &&
                rev7Ex5b &&
                revCen5b >= 2.5 &&
                maxRev5b >= 3.0 &&
                hasFlow &&
                flowMag < 0.012 &&
                (boldConsecStuckCount >= 2 || stuckRouter.failedRounds >= 1) &&
                !tiltedBeached5cNow
              );
              const useStraightRev5b = Boolean(lotBoxedStraight5b || seeThroughFence5b);
              stuckRouter.pocketStraightRevActive = useStraightRev5b;
              if (seeThroughFence5b) {
                stuckRouter.seeThroughFenceRevUsed = true;
              }
              stuckRouter.pocketRevSawMotion = false;
              stuckRouter.pocketRevTotalSec = 0.0;
              stuckRouter.pocketTurnoutStallSec = 0.0;
              boldRevSteerMag = useStraightRev5b ? 0.12 : 0.85;
              boldRevLeftSec = seeThroughFence5b ? 2.20 : (lotBoxedStraight5b ? 2.40 : 1.65);
              boldTurnoutLeftSec = useStraightRev5b ? 1.60 : 1.50;
              boldRevCooldownSec = 1.00;
              stuckRouter.activePlaybook = "5c-4";
              stuckRouter.playbookElapsedSec = 0.0;
              stuckRouter.playbookDurSec = boldRevLeftSec + boldTurnoutLeftSec;
              stuckRouter.playbookDir = boldRevDir;
              stuckRouter.playbookDispM = 0.0;
              const initL25b = useStraightRev5b ? 0.65 : 0.50;
              const r4b = L0 ? L0.primReverseClear(boldRevDir, boldRevSteerMag, initL25b, "pos:bold_stuck_reverse") : null;
              act.lx = r4b ? r4b.lx : clamp(boldRevSteerMag * boldRevDir, -1.0, 1.0);
              act.r2 = 0.0;
              act.l2 = r4b ? r4b.l2 : initL25b;
              act.buttons = [];
              act.tag = "pos:bold_stuck_reverse";
              if (H_5c) H_5c.stamp(act, "5c-4");
            }
            stuckReversesInSlice++;
            isMpcRevOrPeek = true;
          } else {
            act.lx = candidateLxExit;
            const clrExit = dynTruth.physBestClearM;
            // FSM v232k (#2990 E341 P1 #4 — Tight-Courtyard `5b` Speed Cap `r2 <= 0.36`):
            // Cap `5b` throttle at `0.36` whenever `physBestClearM < 10.0` OR `< 4.0s` since exiting `5c-4`
            // so the car never blasts `17..22 m/s` straight across a narrow 10m courtyard into the opposite wall!
            const tightCourtyard5b = Boolean(clrExit < 10.0 || stuckRouter.since5c4EndSec < 4.0 || courtyardCount5b >= 4);
            act.r2 = tightCourtyard5b
              ? 0.36
              : Number(clamp(0.36 + Math.min(0.10, Math.max(0.0, clrExit - 3.0) * 0.015), 0.36, 0.46).toFixed(4));
            act.l2 = 0.0;
            act.buttons = [];
            act.tag = "pos:bold_exit_to_road";
            if (globalThis.__FSM_HFSM__) globalThis.__FSM_HFSM__.stamp(act, "5b");
            navSteerForBeacon = act.lx;

            boldExitToRoadSec = Math.max(0.0, boldExitToRoadSec - dt);
            boldExitToRoadTotalSec += dt;
            const rfExit = readFinite(obs.roadFrac, 0.0);
            // FSM v235m (E424 c04 60s + E426 c03 105s asphalt parking-lot premature `5b` exit cure):
            // Wide asphalt parking lots report `roadFrac >= 0.38 && physBestClearM >= 6.0`, causing `5b` to exit
            // after 1.5s while STILL parallel to the perimeter wall (`gpsConf >= 0.45 && |navSteerBold| >= 0.85`),
            // immediately letting `5a` yank `lx = ±1.0` straight back into the same wall! Do NOT count `onOpenStreetNow`
            // while GPS is still pulling >=0.85 sideways through a perimeter wall — keep cruising down the open aisle
            // until the driveway exit aligns (`|navSteerBold| < 0.85`) or the 10s cap expires!
            const wallParallelNavPin5b = Boolean(gpsConf >= 0.45 && Math.abs(navSteerBold) >= 0.85);
            const onOpenStreetNow = Boolean(
              !wallParallelNavPin5b &&
              rfExit >= 0.38 &&
              dynTruth.physBestClearM >= 6.0 &&
              dynTruth.physMoving === true &&
              dynTruth.physSpeedMps >= 4.0
            );
            if (onOpenStreetNow) {
              boldExitRoadCleanSec += dt;
            } else {
              boldExitRoadCleanSec = 0.0;
            }
            if ((boldExitRoadCleanSec + 1e-6) >= 1.50 || (boldExitToRoadTotalSec + 1e-6) >= 10.0) {
              boldExitToRoadSec = 0.0;
              boldExitToRoadTotalSec = 0.0;
              boldExitRoadCleanSec = 0.0;
            } else if (boldExitToRoadSec <= 0.10 && boldExitToRoadTotalSec < 9.9 && rfExit < 0.25) {
              boldExitToRoadSec = Math.min(3.5, Math.max(0.0, 10.0 - boldExitToRoadTotalSec));
            }
          }
        } else {
          // FSM v232 (#2824 — Stage `5a 馬路巡航（連續控制）`):
          // Continuous smooth throttle control law across `r2 ∈ [0.34, 0.68]` responding smoothly to
          // `physBestClearM`, `|lx|`, and close front-vehicle proximity — gently easing throttle while
          // steering around a close lead car, NEVER hard-switching to `r2 = 0` or timid brakes!
          const sharpGpsTurnBold = Boolean(
            (gpsActiveNow || liveDestInMinimap) &&
            !freewayFastBold &&
            (obs.gpsUturnNeeded === true || Math.abs(navSteerBold) >= 0.55)
          );
          // Inspect close lead vehicle proximity continuously (meters) via YOLO `traffic.frontNearestDist`
          // (keeping Tier-2 GPU `physBestClearM` authoritative over raw noisy side-scrape `bev.cmdArcClearM`!)
          const trBold = (obs.traffic && typeof obs.traffic === "object") ? obs.traffic : null;
          let frontCarClearM = 99.0;
          if (trBold && trBold.frontNearestDist !== undefined && trBold.frontNearestDist !== null && Number.isFinite(Number(trBold.frontNearestDist))) {
            const rawFd = Number(trBold.frontNearestDist);
            if (rawFd > 0.001) frontCarClearM = rawFd <= 1.5 ? (rawFd * 24.0) : rawFd;
          }
          const effLeadClearM = frontCarClearM;
          const closingBold = clamp(readFinite(obs.closingRateC, 0.0), 0.0, 1.0);
          const closeLeadBias = effLeadClearM < 10.0 ? clamp((10.0 - effLeadClearM) / 7.5, 0.0, 1.0) : 0.0;

          // FSM v236a + v236d (Vic Smooth Driving Overhaul — Anti-Weave Steering + Real Pre-Collision & Pre-Corner Braking):
          // 1) Low-pass filter BOTH quantized 7-arc BEV `physBestOpenSteer` (`tau=0.28s`) AND noisy `navSteerBold`
          //    (`tau=0.14s` at `>= 8 m/s`) during cruise; snap immediately ONLY on genuine imminent collision
          //    avoidance (`minTtc <= 2.2s`, `clear <= 4.8m`, `lead <= 6.5m`) or low speed (`< 7.5 m/s`), NEVER on
          //    high-speed `|navSteer| >= 0.55` spikes (`E452 c08 f=563` `nav -0.12->+0.84` @ 12.3m/s wall slam)!
          const rawOpenSteer5a = clamp(readFinite(dynTruth.physBestOpenSteer, 0.0), -1.0, 1.0);
          const minTtc5aEarly = (bev && Number.isFinite(Number(bev.minTtcSec)) && Number(bev.minTtcSec) > 0.05)
            ? Number(bev.minTtcSec)
            : 99.0;
          const emergencyOpenSnap5a = Boolean(
            (sharpGpsTurnBold && dynTruth.physSpeedMps < 8.0) ||
            minTtc5aEarly <= 2.20 ||
            dynTruth.physBestClearM <= 4.8 ||
            effLeadClearM <= 6.5 ||
            dynTruth.physSpeedMps < 5.0
          );
          if (emergencyOpenSnap5a) {
            boldOpenSteerEma = rawOpenSteer5a;
          } else {
            const openAlpha5a = clamp(dt / 0.28, 0.05, 0.35);
            boldOpenSteerEma = boldOpenSteerEma + (rawOpenSteer5a - boldOpenSteerEma) * openAlpha5a;
          }
          const smoothOpenSteer5a = boldOpenSteerEma;
          if (boldNavSteerEma === null || dynTruth.physSpeedMps < 8.0 || minTtc5aEarly <= 2.20 || dynTruth.physBestClearM <= 4.8) {
            boldNavSteerEma = navSteerBold;
          } else {
            const navAlpha5a = clamp(dt / 0.14, 0.12, 0.50);
            boldNavSteerEma = boldNavSteerEma + (navSteerBold - boldNavSteerEma) * navAlpha5a;
          }
          const smoothNavSteer5a = boldNavSteerEma;

          let targetLxBold;
          if (wantedNearShopDivertBold) {
            // FSM v235a Pillar 2c (Wanted-Near-Shop Divert in `5a`): Zero GPS/dest pull toward locked
            // Pay 'n' Spray and steer along the widest high-clearance boulevard arc until wanted clears!
            const fwdArcsDiv = (bev && Array.isArray(bev.fwdArcClearM) && bev.fwdArcClearM.length >= 7) ? bev.fwdArcClearM : null;
            const r9Div = (Array.isArray(obs.corridorRoad9) && obs.corridorRoad9.length === 9) ? obs.corridorRoad9 : null;
            if (fwdArcsDiv) {
              let bestDivIdx = 3;
              let bestDivSc = -1.0;
              for (let di = 0; di < 7; di++) {
                const dv = clamp(readFinite(fwdArcsDiv[di], 0.0), 0.0, 15.0);
                const rValDiv = r9Div ? clamp(readFinite(r9Div[Math.round((di / 6.0) * 8.0)], 0.5), 0.0, 1.0) : 0.5;
                const scDiv = dv * (0.65 + 0.70 * rValDiv) * (1.0 - 0.08 * Math.abs(di - 3) / 3.0);
                if (scDiv > bestDivSc + 1e-6 || (Math.abs(scDiv - bestDivSc) <= 1e-6 && Math.abs(di - 3) < Math.abs(bestDivIdx - 3))) {
                  bestDivSc = scDiv;
                  bestDivIdx = di;
                }
              }
              targetLxBold = clamp((bestDivIdx - 3) * 0.34, -0.92, 0.92);
            } else {
              targetLxBold = clamp(smoothOpenSteer5a, -0.92, 0.92);
            }
          } else if (sharpGpsTurnBold) {
            targetLxBold = clamp(0.75 * smoothNavSteer5a + 0.25 * smoothOpenSteer5a, -1.0, 1.0);
          } else if (gpsActiveNow || liveDestInMinimap) {
            const wOpenBold = 0.34 + 0.22 * closeLeadBias;
            targetLxBold = clamp((1.0 - wOpenBold) * smoothNavSteer5a + wOpenBold * smoothOpenSteer5a, -1.0, 1.0);
          } else {
            targetLxBold = clamp(0.45 * smoothNavSteer5a + 0.55 * smoothOpenSteer5a, -1.0, 1.0);
          }
          // FSM v232v (#3153 E356 c06 f=2729..2759 Premature `nav=-1.0` Fence-Cut Guard):
          // On a 2-lane road ahead of an intersection, when `|navSteer| >= 0.85` demands a hard turn into a
          // blocked flank (`targetFlank < 2.5m`) while the straight road ahead is wide open (`max(arcs[2..4]) >= 6.0m`),
          // hold the road lane (`|lx| <= 0.30`) until the actual cross-street opens instead of cutting through a fence!
          const fwdArcs5a = (bev && Array.isArray(bev.fwdArcClearM) && bev.fwdArcClearM.length >= 7) ? bev.fwdArcClearM : null;
          if (!wantedNearShopDivertBold && fwdArcs5a && (gpsActiveNow || liveDestInMinimap) && !inFinalBayHomingBold && Math.abs(navSteerBold) >= 0.85) {
            const turnSign5a = navSteerBold > 0 ? 1.0 : -1.0;
            const targetFlankClear5a = turnSign5a < 0
              ? Math.max(readFinite(fwdArcs5a[0], 0.0), readFinite(fwdArcs5a[1], 0.0))
              : Math.max(readFinite(fwdArcs5a[5], 0.0), readFinite(fwdArcs5a[6], 0.0));
            const straightCenterClear5a = Math.max(
              readFinite(fwdArcs5a[2], 0.0),
              readFinite(fwdArcs5a[3], 0.0),
              readFinite(fwdArcs5a[4], 0.0)
            );
            if (targetFlankClear5a < 2.5 && straightCenterClear5a >= 6.0) {
              const openLaneSteer5a = clamp(readFinite(dynTruth.physBestOpenSteer, 0.0), -0.30, 0.30);
              targetLxBold = clamp(0.60 * openLaneSteer5a + 0.40 * (turnSign5a * 0.25), -0.30, 0.30);
            }
          }
          // FSM v232s (#3112 E353 c06 `t=40.8..41.5s` Asymmetric Underpass Pillar/Curb Avoidance & High-Speed Ease):
          // At `>= 10 m/s`, when one side is wide open (`>= 8.0m`, `margin >= 4.0m`) while the opposite side closes
          // tight (`<= 5.0m`, e.g. right-side highway underpass pillar + chain-link fence!) and GPS agrees or is nearly
          // straight, boost steering decisively away from the closing pillar and smoothly ease high-speed understeer
          // throttle while strictly preserving the `r2 ∈ [0.34, 0.68]` Stage `5a` contract!
          let center5aClr = 99.0;
          let pillarAvoidActive5a = false;
          if (fwdArcs5a && dynTruth.physSpeedMps >= 10.0) {
            const lWing5a = Math.max(readFinite(fwdArcs5a[1], 0.0), readFinite(fwdArcs5a[2], 0.0));
            const rWing5a = Math.max(readFinite(fwdArcs5a[4], 0.0), readFinite(fwdArcs5a[5], 0.0));
            const lTight5a = Math.min(readFinite(fwdArcs5a[1], 99.0), readFinite(fwdArcs5a[2], 99.0));
            const rTight5a = Math.min(readFinite(fwdArcs5a[4], 99.0), readFinite(fwdArcs5a[5], 99.0));
            center5aClr = readFinite(fwdArcs5a[3], 99.0);
            const leftOpenPillar = Boolean(lWing5a >= 8.0 && rTight5a <= 5.0 && (lWing5a - rWing5a) >= 4.0);
            const rightOpenPillar = Boolean(rWing5a >= 8.0 && lTight5a <= 5.0 && (rWing5a - lWing5a) >= 4.0);
            if (leftOpenPillar || rightOpenPillar) {
              const pillarAvoidSign = leftOpenPillar ? -1.0 : 1.0;
              const tightSideM = leftOpenPillar ? rTight5a : lTight5a;
              if (navSteerBold * pillarAvoidSign >= -0.15) {
                const pillarUrgency = clamp((5.5 - Math.min(center5aClr, tightSideM)) / 3.5, 0.0, 1.0);
                const avoidMag = clamp(Math.max(Math.abs(navSteerBold), 0.42 + 0.43 * pillarUrgency), 0.0, 0.88);
                if (targetLxBold * pillarAvoidSign < avoidMag) {
                  targetLxBold = pillarAvoidSign * avoidMag;
                  pillarAvoidActive5a = true;
                }
              }
            }
          }
          // FSM v234a Structural Fix #2 (#3293 E375 c04 `772m` Overpass Oncoming-Van Collision Avoidance):
          // Read BEV dynamic-vehicle `minTtcSec` & `tracks` AND chosen forward arc clearance inside Stage `5a`!
          // When a closing dynamic vehicle (`minTtcSec <= 2.60s`) obstructs our planned arc (`chosenArc <= 4.5m`)
          // while an adjacent forward lane `[1..5]` is decisively clearer (`>= chosenArc + 2.0m && >= 5.0m`), steer
          // decisively into the open lane and smoothly feather throttle (`ttcFactor` / `chosenArcFactor`) while
          // preserving the Stage `5a` `r2 ∈ [0.34, 0.68]` contract & leaving clear open roads 100% unchanged!
          const minTtc5a = minTtc5aEarly;
          const ttcThreat5a = Boolean(!inFinalBayHomingBold && minTtc5a <= 2.60);
          let chosenArcClr5a = 99.0;
          let ttcSwerveActive5a = false;
          if (fwdArcs5a) {
            center5aClr = readFinite(fwdArcs5a[3], 99.0);
            const chosenIdxPre5a = clamp(Math.round(((targetLxBold + 1.0) * 0.5) * 6.0), 0, 6);
            chosenArcClr5a = readFinite(fwdArcs5a[chosenIdxPre5a], 99.0);
            if (ttcThreat5a && chosenArcClr5a <= 4.5) {
              let bestSafeIdx5a = -1;
              let bestSafeClr5a = chosenArcClr5a;
              for (let ai = 1; ai <= 5; ai++) {
                const av = readFinite(fwdArcs5a[ai], 0.0);
                if (av > bestSafeClr5a + 1e-6 || (Math.abs(av - bestSafeClr5a) <= 1e-6 && Math.abs(ai - 3) < Math.abs(bestSafeIdx5a - 3))) {
                  bestSafeClr5a = av;
                  bestSafeIdx5a = ai;
                }
              }
              if (bestSafeIdx5a >= 0 && bestSafeClr5a >= 5.0 && (bestSafeClr5a - chosenArcClr5a) >= 2.0) {
                const avoidSteer5a = clamp((bestSafeIdx5a - 3) * 0.34, -0.88, 0.88);
                const wAvoid5a = (minTtc5a <= 2.0 || chosenArcClr5a <= 3.5) ? 0.78 : 0.52;
                targetLxBold = clamp((1.0 - wAvoid5a) * targetLxBold + wAvoid5a * avoidSteer5a, -0.92, 0.92);
                ttcSwerveActive5a = true;
              }
            }
          }
          // Straight-boulevard micro-jitter deadband (stops tiny ±0.03 weave on open straightaways!)
          if (!ttcThreat5a && !pillarAvoidActive5a && Math.abs(navSteerBold) < 0.06 && dynTruth.physBestClearM >= 8.0 && Math.abs(targetLxBold) < 0.05) {
            targetLxBold = 0.0;
          }
          // Speed-scaled steering slew limiter: crisp `4.8/s` for low speed / emergency swerve,
          // smoothly damped `2.6 -> 1.75 /s` at cruising speeds (`6..16+ m/s`, NEVER bypassed by high-speed
          // `sharpGpsTurnBold` spikes!) to eliminate `E452 c08 f=563` violent fishtail/curb-slams!
          const fastSlewNeed5a = Boolean(
            pillarAvoidActive5a ||
            ttcSwerveActive5a ||
            chosenArcClr5a <= 4.0 ||
            (sharpGpsTurnBold && dynTruth.physSpeedMps < 8.0) ||
            wantedNearShopDivertBold ||
            dynTruth.physSpeedMps < 6.0
          );
          const cruiseSlewRate5a = clamp(2.60 - ((dynTruth.physSpeedMps - 6.0) / 10.0) * 0.85, 1.75, 2.60);
          const boldSlewRate5a = fastSlewNeed5a ? 4.80 : cruiseSlewRate5a;
          const maxBoldStep = boldSlewRate5a * clamp(dt, 0.005, 0.050);
          act.lx = clamp(prevOutLx + clamp(targetLxBold - prevOutLx, -maxBoldStep, maxBoldStep), -1.0, 1.0);
          const offStreetLotBold = Boolean(
            mgBold &&
            readFinite(mgBold.landConf, 0.0) >= 0.30 &&
            readFinite(mgBold.roadAhead, 1.0) < 0.35
          );
          const clrBold = (fwdArcs5a && center5aClr < 8.5 && dynTruth.physSpeedMps >= 14.0)
            ? Math.min(dynTruth.physBestClearM, center5aClr)
            : dynTruth.physBestClearM;
          const absLxBold = Math.abs(act.lx);
          const clearNorm = clamp((clrBold - 2.0) / 10.0, 0.0, 1.0);
          const turnFactor = clamp(1.0 - Math.pow(absLxBold / 0.85, 1.35) * 0.72, 0.22, 1.0);
          const highSpdTurnFactor = (fwdArcs5a && dynTruth.physSpeedMps >= 16.0 && absLxBold >= 0.45 && center5aClr < 9.0)
            ? clamp(1.0 - ((dynTruth.physSpeedMps - 14.0) / 14.0) * 0.65, 0.25, 1.0)
            : 1.0;
          let leadFactor = 1.0;
          if (effLeadClearM < 10.0) {
            leadFactor = clamp((effLeadClearM - 2.5) / 7.5, 0.25, 1.0);
          }
          if (closingBold > 0.06) {
            leadFactor = Math.min(leadFactor, clamp(1.0 - (closingBold - 0.06) * 2.0, 0.25, 1.0));
          }
          if (ttcThreat5a) {
            const ttcFactor5a = clamp((minTtc5a - 0.80) / 1.80, 0.0, 1.0);
            leadFactor = Math.min(leadFactor, ttcFactor5a);
          }
          let postArcClr5a = 99.0;
          let maxFwdCenter5a = 99.0;
          let maxFwdAll5a = 99.0;
          if (fwdArcs5a) {
            const postIdx5a = clamp(Math.round(((act.lx + 1.0) * 0.5) * 6.0), 0, 6);
            postArcClr5a = readFinite(fwdArcs5a[postIdx5a], 99.0);
            maxFwdCenter5a = Math.max(
              readFinite(fwdArcs5a[2], 0.0),
              readFinite(fwdArcs5a[3], 0.0),
              readFinite(fwdArcs5a[4], 0.0)
            );
            maxFwdAll5a = 0.0;
            for (let fiAll = 0; fiAll < 7; fiAll++) {
              const avAll = readFinite(fwdArcs5a[fiAll], 0.0);
              if (avAll > maxFwdAll5a) maxFwdAll5a = avAll;
            }
            if (postArcClr5a < 7.0 && (ttcThreat5a || (dynTruth.physSpeedMps >= 10.0 && postArcClr5a <= 4.5))) {
              const arcFactor5a = clamp((postArcClr5a - 2.0) / 5.0, 0.0, 1.0);
              leadFactor = Math.min(leadFactor, arcFactor5a);
            }
          }
          // FSM v236a + v236b Real Pre-Collision & Pre-Corner Braking (`0.0000% r2+l2`, forward-moving ONLY `spd >= 6.5 m/s`!):
          // Speed-scaled stopping-distance braking (`3.0..7.2m` as speed rises `7..20 m/s`), earlier `TTC <= 1.35s`
          // braking, AND simultaneous steer-to-clearest-arc while braking so we decelerate BEFORE impact instead of slamming!
          const stopDistBrake5a = clamp(3.0 + 0.32 * Math.max(0.0, dynTruth.physSpeedMps - 7.0), 3.0, 7.2);
          const imminentArcCrash5a = Boolean(
            fwdArcs5a &&
            !inFinalBayHomingBold &&
            dynTruth.physSpeedMps >= 7.0 &&
            postArcClr5a <= 3.0
          );
          const criticalTtcCrash5a = Boolean(
            fwdArcs5a &&
            !inFinalBayHomingBold &&
            dynTruth.physSpeedMps >= 7.5 &&
            minTtc5a <= 1.35 &&
            (postArcClr5a <= 9.5 || center5aClr <= 9.5)
          );
          const fullFrontBlockedCrash5a = Boolean(
            fwdArcs5a &&
            !inFinalBayHomingBold &&
            dynTruth.physSpeedMps >= 8.0 &&
            maxFwdCenter5a <= stopDistBrake5a &&
            maxFwdAll5a <= (stopDistBrake5a + 1.2)
          );
          const preCollisionBrake5a = Boolean(
            (imminentArcCrash5a || criticalTtcCrash5a || fullFrontBlockedCrash5a) &&
            (!wantedNow || postArcClr5a <= 2.5)
          );
          const sharpCornerAhead5a = Boolean(
            Math.abs(navSteerBold) >= 0.65 ||
            obs.gpsUturnNeeded === true ||
            (readFinite(obs.minimapTurnAhead, 0.0) >= 0.72 && Math.abs(readFinite(obs.minimapFarSteer, 0.0)) >= 0.58)
          );
          const highSpeedCornerBrake5a = Boolean(
            fwdArcs5a &&
            !inFinalBayHomingBold &&
            !freewayFastBold &&
            !wantedNow &&
            fwdBrakeCooldownSec <= 0.0 &&
            dynTruth.physSpeedMps >= 10.5 &&
            sharpCornerAhead5a &&
            absLxBold >= 0.35 &&
            postArcClr5a < 15.0
          );
          if (preCollisionBrake5a) {
            // Progressive firm service brake while preserving smooth/pillar/TTC steering (strictly `r2 = 0`, `0% r2+l2`!)
            const closenessBoost = postArcClr5a <= 1.5 ? 0.24 : (minTtc5a <= 1.15 ? 0.16 : 0.0);
            const brakeL2 = clamp(0.36 + 0.036 * Math.max(0.0, dynTruth.physSpeedMps - 6.5) + closenessBoost, 0.36, 0.82);
            act.r2 = 0.0;
            act.l2 = Number(brakeL2.toFixed(4));
            act.buttons = [];
            act.tag = "pos:bold_pre_collision_brake";
            if (globalThis.__FSM_HFSM__) globalThis.__FSM_HFSM__.stamp(act, "5a");
          } else if (highSpeedCornerBrake5a) {
            // Smooth high-speed corner trail-braking before apex (`r2 = 0`, `l2 ∈ [0.28, 0.55]`, `0% r2+l2`!)
            const cornerBrakeL2 = clamp(0.28 + 0.032 * Math.max(0.0, dynTruth.physSpeedMps - 10.5), 0.28, 0.55);
            act.r2 = 0.0;
            act.l2 = Number(cornerBrakeL2.toFixed(4));
            act.buttons = [];
            act.tag = "pos:bold_corner_trail_brake";
            if (globalThis.__FSM_HFSM__) globalThis.__FSM_HFSM__.stamp(act, "5a");
          } else {
            const lotFactor = offStreetLotBold ? 0.25 : 1.0;
            let r2Continuous = 0.34 + 0.34 * (clearNorm * turnFactor * highSpdTurnFactor * leadFactor * lotFactor);
            if ((wantedNow || blueFlashLatched || surrenderGunpointNow) && clrBold >= 6.0 && absLxBold < 0.25 && !offStreetLotBold && leadFactor >= 0.80) {
              r2Continuous = Math.max(r2Continuous, 0.62);
            }
            act.r2 = Number(clamp(r2Continuous, 0.34, 0.68).toFixed(4));
            act.l2 = 0.0;
            act.buttons = [];
            act.tag = absLxBold >= 0.35 ? "pos:bold_drive_turn" : "pos:bold_drive_cruise";
            if (globalThis.__FSM_HFSM__) globalThis.__FSM_HFSM__.stamp(act, "5a");
          }
        }
        prevRevActive = isMpcRevOrPeek;
        prevWasRevTick = isMpcRevOrPeek;
        interventions++;
      } else if (openBayHomingNow || garageRollInCommitNow) {
        isActualBayHoming = true;
        const activeBayBearing = liveDestInMinimap ? liveDestBearingBay : lastBayDestBearing;
        const destSteer = garageRollInCommitNow
          ? clamp(activeBayBearing * 1.15, -0.55, 0.55)
          : clamp(activeBayBearing * 1.15, -0.75, 0.75);
        act.lx = destSteer;
        act.r2 = garageRollInCommitNow
          ? (garageRollInFlickerBridgeNow ? 0.26 : 0.28)
          : (liveDestDistNorm <= 0.18 ? 0.25 : 0.30);
        act.l2 = 0.0;
        act.buttons = [];
        act.tag = "pos:final_garage_homing";
        interventions++;
      } else if (MPC && typeof MPC.planLatticeMPC === "function") {
        // Resolve clean GPS target steer (or visual road-center steer when no GPS lock yet!)
        let navSteer = 0.0;
        const hasNav = obs.minimapNavSteer !== undefined && obs.minimapNavSteer !== null && Number.isFinite(Number(obs.minimapNavSteer));
        const hasNear = obs.minimapNearSteer !== undefined && obs.minimapNearSteer !== null && Number.isFinite(Number(obs.minimapNearSteer));
        if (gpsConf >= 0.30 && (hasNav || hasNear)) {
          navSteer = clamp(hasNav ? Number(obs.minimapNavSteer) : Number(obs.minimapNearSteer), -1.0, 1.0);
        } else if (liveDestInMinimap && rt && Number.isFinite(Number(rt.destBearing))) {
          navSteer = clamp(Number(rt.destBearing), -1.0, 1.0);
        } else if (globalThis.__FSM_GPS_TURN_HUD__ && typeof globalThis.__FSM_GPS_TURN_HUD__.readGpsTurnHudHint === "function") {
          const hudHint = globalThis.__FSM_GPS_TURN_HUD__.readGpsTurnHudHint(ctx, obs);
          if (hudHint && hudHint.active) navSteer = clamp(hudHint.steer, -1.0, 1.0);
        }
        if (navSteer === 0.0 && !gpsActiveNow) {
          if (Array.isArray(obs.corridorRoad9) && obs.corridorRoad9.length === 9) {
            let wSum = 0.0, xSum = 0.0;
            for (let ri = 0; ri < 9; ri++) {
              const rv = Math.max(0.0, readFinite(obs.corridorRoad9[ri], 0.0));
              if (rv > 0.05) {
                wSum += rv;
                xSum += rv * ((ri - 4) / 4.0);
              }
            }
            if (wSum >= 0.25) navSteer = clamp((xSum / wSum) * 1.15, -0.85, 0.85);
          } else if (obs.roadCenterX !== undefined && obs.roadCenterX !== null && Number.isFinite(Number(obs.roadCenterX))) {
            navSteer = clamp((Number(obs.roadCenterX) - 0.5) * 2.2, -0.85, 0.85);
          }
        }

        // FSM v230q (#2673 P1 #4 + #2676 Red-Team P1 #1 — E317 c07 Elevated Freeway Overpass Anti-Wrong-Way U-Turn Damping):
        // Reads LIVE Swift `V3LaneSnapshot` keys (`lane.laneConf`, `lane.rightLaneX` [+ = right], `bev.egoSpeed`/`egoSpeedMps`)
        // with fallback to legacy `lane.conf`/`lane.offset`/`obs.speedMps`.
        const laneObjSup = (obs.lane && typeof obs.lane === "object") ? obs.lane : null;
        const laneConfSup = laneObjSup
          ? ((laneObjSup.laneConf !== undefined && laneObjSup.laneConf !== null) ? readFinite(laneObjSup.laneConf, 0.0) : readFinite(laneObjSup.conf, 0.0))
          : 0.0;
        const centerArcClrSup = (bev && Array.isArray(bev.fwdArcClearM) && bev.fwdArcClearM.length >= 4)
          ? readFinite(bev.fwdArcClearM[3], 0.0)
          : 0.0;
        const bevSpdFwSup = bev ? readFinite(bev.egoSpeed, readFinite(bev.egoSpeedMps, 0.0)) : 0.0;
        const freewayFastSup = Boolean(
          (!phantomZeroSpeedSup && bevSpdFwSup >= 10.0) ||
          (egoInfo.hasEgoField && effEgoSpeedSup >= 0.22) ||
          (obs.speedMps !== undefined && obs.speedMps !== null && Number.isFinite(Number(obs.speedMps)) && Number(obs.speedMps) >= 10.0)
        );
        const freewayOverpassUturnDampSup = Boolean(
          !liveDestInMinimap &&
          !wantedNow &&
          !surrenderGunpointNow &&
          !(bev && bev.cmdArcBlocked === true) &&
          centerArcClrSup >= 12.0 &&
          laneConfSup >= 0.60 &&
          freewayFastSup &&
          (obs.gpsUturnNeeded === true || Math.abs(navSteer) >= 0.90)
        );

        // GPS U-turn sustain tracker (Gate 34B & FSM v225k: runs cleanly inside MPC with r2 <= 0.34 & 0 blk55!)
        if (!freewayOverpassUturnDampSup && obs.gpsUturnNeeded === true && gpsConf >= 0.45) {
          gpsUturnStreakSec += dt;
        } else {
          gpsUturnStreakSec = 0.0;
        }
        const gpsUturnWantedNow = Boolean(!freewayOverpassUturnDampSup && obs.gpsUturnNeeded === true && gpsConf >= 0.45);
        const gpsUturnActive = Boolean(gpsUturnWantedNow && (gpsUturnStreakSec + 1e-6) >= 2.0);
        if (freewayOverpassUturnDampSup) {
          const laneKeepSup = (laneObjSup && laneObjSup.rightLaneX !== undefined && laneObjSup.rightLaneX !== null && Number.isFinite(Number(laneObjSup.rightLaneX)))
            ? clamp(Number(laneObjSup.rightLaneX) * 0.18, -0.14, 0.14)
            : clamp(-readFinite(laneObjSup && laneObjSup.offset, 0.0) * 0.18, -0.14, 0.14);
          navSteer = clamp(laneKeepSup + clamp(navSteer * 0.18, -0.18, 0.18), -0.26, 0.26);
        } else if (gpsUturnActive) {
          navSteer = navSteer >= 0 ? 1.0 : -1.0;
        }
        navSteerForBeacon = navSteer;

        // Sync shared 15.0s reverse budget across all driving/survival skills (wall-clock `obs.tSec` synced!)
        const sharedRev = CBF && typeof CBF.pruneSharedRevWindow === "function"
          ? CBF.pruneSharedRevWindow(dt, obs.tSec)
          : { cumSec: 0.0 };
        const revSoftLimit = (CBF && Number.isFinite(Number(CBF.SHARED_REV_15S_LIMIT_SEC)))
          ? Number(CBF.SHARED_REV_15S_LIMIT_SEC)
          : 3.80;
        const revHardCap = (CBF && Number.isFinite(Number(CBF.SHARED_REV_15S_HARD_CAP_SEC)))
          ? Number(CBF.SHARED_REV_15S_HARD_CAP_SEC)
          : 3.90;

        // Fence-parallel detour breakout for summary-only frames (Gates 25 & 33) AND live 2D `grid112`
        // when provably off-street inside an enclosed parking/hotel lot (`minimapGeo.landConf >= 0.30 &&
        // minimapGeo.roadAhead < 0.35`, E312 c03..c07 4.5-min wrought-iron hotel fence cure — Gate #53!).
        // Zero impact on Suite A/B (`mgNow === null`) or open boulevards (`roadAhead >= 0.45`, Gate #33)!
        const gridNow = typeof MPC.extractGrid === "function" ? MPC.extractGrid(bev) : null;
        const fdSt = getSummaryFenceDetourState();
        fdSt.clockSec = readFinite(fdSt.clockSec, 0.0) + dt;
        fdSt.revBursts = fdSt.revBursts.filter((ev) => (fdSt.clockSec - readFinite(ev && ev.t, -999)) <= 18.0);
        const mgNow = obs.minimapGeo && typeof obs.minimapGeo === "object" ? obs.minimapGeo : null;
        const offStreetLotNow = Boolean(
          mgNow &&
          readFinite(mgNow.landConf, 0) >= 0.30 &&
          readFinite(mgNow.roadAhead, 1.0) < 0.35
        );
        const fenceDetourEligible = Boolean(!gridNow || offStreetLotNow);
        const openStreetClear = Boolean(
          (mgNow && readFinite(mgNow.roadAhead, 0) >= 0.45 && roadFrac >= 0.20 && bevBfc >= 5.5 && bevCmdClr >= 4.5 && egoInfo.egoSpeed >= 0.10) ||
          (!offStreetLotNow && bev && bev.cmdArcBlocked !== true && bevBfc >= 5.5 && bevCmdClr >= 5.5 && roadFrac >= 0.22 && egoInfo.egoSpeed >= 0.12)
        );
        if (openStreetClear) {
          fdSt.cleanStreetSec = readFinite(fdSt.cleanStreetSec, 0.0) + dt;
          const breakNeed = (mgNow && readFinite(mgNow.roadAhead, 0) >= 0.45) ? 0.60 : 1.15;
          if (fdSt.cleanStreetSec >= breakNeed) {
            fdSt.detourLeftSec = 0.0;
            fdSt.revBursts = [];
          }
        } else {
          fdSt.cleanStreetSec = Math.max(0.0, readFinite(fdSt.cleanStreetSec, 0.0) - dt * 0.5);
        }
        if (readFinite(fdSt.detourLeftSec, 0.0) > 0) {
          fdSt.detourLeftSec = Math.max(0.0, readFinite(fdSt.detourLeftSec, 0.0) - dt);
        }
        if (fenceDetourEligible && !openStreetClear && readFinite(fdSt.detourLeftSec, 0.0) <= 0 && fdSt.revBursts.length >= 2) {
          const lM = bev ? readFinite(bev.leftClearM, 0) : 0;
          const rM = bev ? readFinite(bev.rightClearM, 0) : 0;
          if (Math.max(lM, rM) >= 4.5 || bevBfc >= 5.5) {
            if (gridNow && offStreetLotNow) {
              // In an enclosed lot with live 112x64 grid, steer toward the clearly wider open flank or opposite the blocked fence GPS pull!
              if (Math.abs(rM - lM) >= 0.75) fdSt.detourSign = rM > lM ? 1 : -1;
              else if (Math.abs(navSteer) >= 0.25) fdSt.detourSign = navSteer < 0 ? 1 : -1;
              else fdSt.detourSign = rM >= lM ? 1 : -1;
              fdSt.detourLeftSec = 6.5;
            } else {
              fdSt.detourSign = rM > lM ? 1 : -1;
              fdSt.detourLeftSec = 5.5;
            }
            fdSt.detourArmedClockSec = fdSt.clockSec;
          }
        }
        const summaryFenceDetourActive = Boolean(fenceDetourEligible && readFinite(fdSt.detourLeftSec, 0.0) > 0 && !openStreetClear);

        const obsForMpc = Object.assign({}, obs, {
          dt: dt,
          s1: effectivelySeated ? "in_vehicle" : s1,
          targetSteer: summaryFenceDetourActive ? (Number(fdSt.detourSign || 1) * (gridNow ? 0.65 : 0.85)) : navSteer,
          egoSpeed: egoInfo.hasEgoField ? egoInfo.egoSpeed : readFinite(obs.egoSpeed, 0.0),
          extRevWinSec: readFinite(sharedRev.cumSec, 0.0),
          extRevBurstSec: readFinite(sharedRev.burstSec, 0.0),
          extRevCooldownSec: readFinite(sharedRev.burstCooldownSec, 0.0),
        });
        const audPre = obs.audio && typeof obs.audio === "object" ? obs.audio : null;
        const npcYellUrgent = Boolean(
          audPre &&
          readFinite(audPre.npcYell, 0.0) >= 0.45 &&
          (!egoInfo.hasEgoField || egoInfo.egoSpeed < 0.25)
        );
        const postStealUrgent = Boolean(
          postStealGuardLeftSec > 0 &&
          (!egoInfo.hasEgoField || egoInfo.egoSpeed < 0.14)
        );
        const suppressNearBayPeek = Boolean(
          (liveDestInMinimap && liveDestDistNorm <= 0.35) ||
          (sinceCloseBaySec <= 3.0 && lastDestDistNorm !== null && lastDestDistNorm <= 0.35) ||
          (bayHomingLockedSec >= 0.50 && lastBayDestAgeSec <= 3.0)
        );
        const mpcRes = MPC.planLatticeMPC(obsForMpc, mpcState, {
          vCruiseMps: 20.0,
          fenceDetourActive: summaryFenceDetourActive,
          fenceDetourSign: summaryFenceDetourActive ? Number(fdSt.detourSign || 1) : 0,
          wantedActive: Boolean(wantedNow || blueFlashLatched || surrenderGunpointNow),
          surrenderEscape: surrenderGunpointNow,
          urgentGetaway: Boolean(postMapUrgentSec > 0 || npcYellUrgent || postStealUrgent || surrenderGunpointNow),
          maxCruiseStepLx: 0.14,
          maxRevL2: 0.42,
          enableRearPeek: canEmitR3RearPeek(c) && !suppressNearBayPeek && !surrenderGunpointNow,
        });

        const mpcTag = String(mpcRes && mpcRes.tag ? mpcRes.tag : "pos:mpc_lattice_cruise");
        act.lx = clamp(readFinite(mpcRes && mpcRes.lx, 0.0), -1.0, 1.0);
        act.r2 = clamp(readFinite(mpcRes && mpcRes.r2, 0.0), 0.0, 1.0);
        act.l2 = clamp(readFinite(mpcRes && mpcRes.l2, 0.0), 0.0, 1.0);
        act.buttons = Array.isArray(mpcRes && mpcRes.buttons) ? mpcRes.buttons.slice() : [];
        act.tag = mpcTag;
        if (Array.isArray(mpcRes && mpcRes.bevPath) && mpcRes.bevPath.length >= 2) {
          act.bevPath = mpcRes.bevPath;
        }

        // Never emit `mpc_emergency_brake` (`l2>0`) on an unseated `s1==="on_foot"` frame (Gate 14!),
        // while preserving genuine seated open-top convertible braking (`pos:seated_flicker_brake`, keeping `act.l2`!)
        // when `effectivelySeated === true` (`E299 c05` cure + Gate 14 `onFootMpcBrakeTicks === 0`)!
        if (s1 === "on_foot" && act.tag === "pos:mpc_emergency_brake") {
          if (!effectivelySeated) {
            act.l2 = 0.0;
            act.r2 = 0.0;
            act.tag = "pos:v230_onfoot_brake_veto";
          } else {
            act.tag = "pos:seated_flicker_brake";
          }
        }

        // Invisible-curb / fender-snag audio-burnout watchdog (`audio.engineRpm >= 0.65` + tireScreech/crashImpact
        // while pressing gas with zero motion >= 0.45s): brief controlled reverse (`<= 1.2s`, shared 15s rev cap!)
        const aud = obs.audio && typeof obs.audio === "object" ? obs.audio : null;
        const audPinNow = Boolean(
          aud &&
          prevFwdR2 >= 0.18 &&
          readFinite(aud.engineRpm, 0) >= 0.65 &&
          (readFinite(aud.tireScreech, 0) >= 0.35 || readFinite(aud.crashImpact, 0) >= 0.50 || readFinite(aud.crashImpactPeak1s, 0) >= 0.50) &&
          (!egoInfo.hasEgoField || egoInfo.egoSpeed < 0.03) &&
          (!hasFlow || flowMag < 0.006) &&
          (!hasMm || mmDiff < 0.45)
        );
        if (audPinNow) {
          audioBurnoutSec += dt;
          if ((audioBurnoutSec + 1e-6) >= 0.45 && audioBurnoutRevLeftSec <= 0 && readFinite(sharedRev.cumSec, 0.0) < revSoftLimit) {
            audioBurnoutRevLeftSec = 1.2;
            audioBurnoutSec = 0.0;
          }
        } else {
          audioBurnoutSec = Math.max(0.0, audioBurnoutSec - dt * 2.0);
        }
        if (audioBurnoutRevLeftSec > 0) {
          audioBurnoutRevLeftSec = Math.max(0.0, audioBurnoutRevLeftSec - dt);
          const revClrAud = bev ? readFinite(bev.bestRevClearM, 4.0) : 4.0;
          if (revClrAud >= 2.0 && readFinite(sharedRev.cumSec, 0.0) < revSoftLimit) {
            act.lx = (bev && readFinite(bev.rightClearM, 0) >= readFinite(bev.leftClearM, 0)) ? -0.65 : 0.65;
            act.r2 = 0.0;
            act.l2 = 0.36;
            act.buttons = [];
            act.tag = "pos:ego_stuck_rev";
          } else {
            audioBurnoutRevLeftSec = 0.0;
          }
        }

        // FSM v230f (#2441 Fix 2 — E302 c06/c07 invisible 15cm concrete wheel-stop snag cure!):
        // When engine IS revving (`rpm >= 0.12` or driven `engineRunning === true`) and forward pedal (`r2 >= 0.22`)
        // produces zero displacement (`mmDiff < 0.25 && flow < 0.012`) for >= 3.0s while forward & rear are open
        // (`bfc >= 5.0m && bestRevClearM >= 2.0m`), execute ONE clean 1.8s `pos:mpc_gentle_reverse` (`l2=0.34`,
        // strictly governed by the shared `3.90s/15s` hard cap & `6.0s` cooldown) to back cleanly off the wheel-stop!
        if (wheelStopRevCooldownSec > 0 && wheelStopRevLeftSec <= 0) {
          wheelStopRevCooldownSec = Math.max(0.0, wheelStopRevCooldownSec - dt);
        }
        const engineRevvingForWheelStop = Boolean(
          (hasAudioRpmDead && Number(audDeadNow.engineRpm) >= 0.12) ||
          (obs.engineRunning === true && everMovedLatch)
        );
        const wheelStopSnagNow = Boolean(
          effectivelySeated &&
          engineRevvingForWheelStop &&
          !fastDeadEngineZeroFlowNow &&
          !wantedNow &&
          !blueFlashLatched &&
          !inCloseBayNoLockpick &&
          audioBurnoutRevLeftSec <= 0 &&
          wheelStopRevLeftSec <= 0 &&
          prevFwdR2 >= 0.14 &&
          bev &&
          bevBfc >= 5.0 &&
          readFinite(bev.bestRevClearM, 0.0) >= 2.0 &&
          hasMm && mmDiff < 0.25 &&
          (!hasFlow || flowMag < 0.012) &&
          (!egoInfo.hasEgoField || egoInfo.egoSpeed < 0.12 || (hasFlow && flowMag < 0.006))
        );
        if ((hasMm && mmDiff >= 1.2) || (hasFlow && flowMag >= 0.020)) {
          wheelStopSnagSec = 0.0;
          if (hasMm && mmDiff >= 1.5) wheelStopRevAttempts = 0;
        } else if (wheelStopSnagNow) {
          wheelStopSnagSec += dt;
          if ((wheelStopSnagSec + 1e-6) >= 3.0 && wheelStopRevCooldownSec <= 0 && readFinite(sharedRev.cumSec, 0.0) < revSoftLimit) {
            wheelStopRevLeftSec = 1.80;
            wheelStopSnagSec = 0.0;
            wheelStopRevCooldownSec = 6.0;
            wheelStopRevAttempts++;
          }
        } else {
          wheelStopSnagSec = Math.max(0.0, wheelStopSnagSec - dt * 1.5);
        }
        if (wheelStopRevLeftSec > 0) {
          wheelStopRevLeftSec = Math.max(0.0, wheelStopRevLeftSec - dt);
          const revClrWs = bev ? readFinite(bev.bestRevClearM, 0.0) : 0.0;
          if (revClrWs >= 2.0 && readFinite(sharedRev.cumSec, 0.0) < revSoftLimit && readFinite(sharedRev.burstCooldownSec, 0.0) <= 1e-6) {
            act.lx = (bev && readFinite(bev.rightClearM, 0) >= readFinite(bev.leftClearM, 0)) ? -0.55 : 0.55;
            act.r2 = 0.0;
            act.l2 = 0.34;
            act.buttons = [];
            act.tag = "pos:mpc_gentle_reverse";
          } else {
            wheelStopRevLeftSec = 0.0;
          }
        }

        // FSM v230o (#2631 — 22:52 live Fast Wall-Pin Throttle Cut + Reverse against Segmentation-blind barriers):
        // Do NOT let minimap icon jitter (`mm=1.5..5.0` while `flowMagMean < 0.0055 && |flowDiv| < 0.006`) mask a
        // real wall-pin! Whenever pushing forward (`prevFwdR2 >= 0.22`) while stalled (`(flow < 0.0055 && |flowDiv| < 0.006)
        // || (mm < 0.55 && flow < 0.012)`) for `>= 0.90s` with engine running, IMMEDIATELY cut `r2 = 0` and reverse!
        if (fastWallPinCooldownSec > 0) {
          fastWallPinCooldownSec = Math.max(0.0, fastWallPinCooldownSec - dt);
        }
        const hasFlowDivPin = obs.flowDiv !== undefined && obs.flowDiv !== null && Number.isFinite(Number(obs.flowDiv));
        const flowDivAbsPin = hasFlowDivPin ? Math.abs(Number(obs.flowDiv)) : 0.0;
        const engineRunningForPin = Boolean(
          (hasAudioRpmDead && Number(audDeadNow.engineRpm) >= 0.08) ||
          obs.engineRunning === true ||
          everMovedLatch
        );
        const stalledAgainstBarrierPin = Boolean(
          hasFlow && flowMag < 0.0055 && (!hasFlowDivPin || flowDivAbsPin < 0.006) && (
            (hasMm && mmDiff >= 0.55) ||
            (bev && (bev.cmdArcBlocked === true || bevBfc < 5.0))
          )
        );
        const hasL5ContactSup = Boolean(
          bev && (bev.l5ContactLocked === true || readFinite(bev.l5ContactCells, 0) >= 12)
        );
        // FSM v230v (#2725 P0 #1 — E323 c04..c05 `53s` guardrail/palm pin under `gps_uturn_turn` + `l5ContactLocked`):
        // Whenever engine IS running (`engineRunningForPin`) and forward throttle (`prevFwdR2 >= 0.20`) stalls
        // (`flow < 0.006 && mm < 1.0`) for `>= 2.0s` while `gpsUturnActive || hasL5ContactSup`, break immediately into
        // a clean `1.8s` `pos:mpc_gentle_reverse` (`l2=0.30, r2=0`) instead of pushing into the low guardrail for 53s!
        const gpsUturnOrL5PinNow = Boolean(
          effectivelySeated &&
          engineRunningForPin &&
          obs.engineRunning !== false &&
          !fastDeadEngineZeroFlowNow &&
          !(neverMovedTreeShimmerDeadNow && !gpsUturnWantedNow) &&
          !silentRpmDeadEngineNow &&
          !(hasMm && mmDiff < 0.05 && motion < 0.30) &&
          (!hasAudioRpmDead || Number(audDeadNow.engineRpm) >= 0.12) &&
          !wantedNow &&
          !blueFlashLatched &&
          !inCloseBayNoLockpick &&
          !isActualBayHoming &&
          audioBurnoutRevLeftSec <= 0 &&
          wheelStopRevLeftSec <= 0 &&
          fastWallPinRevLeftSec <= 0 &&
          holdFreezeFwdLeftSec <= 0 &&
          closeRoofCreepLeftSec <= 0 &&
          prevFwdR2 >= 0.20 &&
          hasFlow && flowMag < 0.006 &&
          (!hasMm || mmDiff < 1.0) &&
          (gpsUturnActive || hasL5ContactSup)
        );
        if ((hasMm && mmDiff >= 1.5) || (hasFlow && flowMag >= 0.014)) {
          gpsUturnPinSec = 0.0;
        } else if (gpsUturnOrL5PinNow) {
          gpsUturnPinSec += dt;
          if ((gpsUturnPinSec + 1e-6) >= 2.00 && fastWallPinCooldownSec <= 0) {
            const revClrU = bev ? readFinite(bev.bestRevClearM, 0.0) : 0.0;
            if (revClrU >= 2.0 && readFinite(sharedRev.cumSec, 0.0) < revSoftLimit && readFinite(sharedRev.burstCooldownSec, 0.0) <= 1e-6) {
              gpsUturnPinSec = 0.0;
              gpsUturnStreakSec = 0.0;
              fastWallPinSec = 0.0;
              fastWallPinCooldownSec = 6.0;
              wheelStopSnagSec = 0.0;
              wheelStopRevCooldownSec = Math.max(wheelStopRevCooldownSec, 6.0);
              fastWallPinRevSteer = (bev && readFinite(bev.rightClearM, 0) >= readFinite(bev.leftClearM, 0)) ? -0.55 : 0.55;
              fastWallPinRevLeftSec = Math.max(0.0, 1.80 - dt);
              act.lx = fastWallPinRevSteer;
              act.r2 = 0.0;
              act.l2 = 0.30;
              act.buttons = [];
              act.tag = "pos:mpc_gentle_reverse";
            }
          }
        } else {
          gpsUturnPinSec = Math.max(0.0, gpsUturnPinSec - dt * 1.5);
        }

        const fastWallPinNow = Boolean(
          effectivelySeated &&
          engineRunningForPin &&
          !neverMovedTreeShimmerDeadNow &&
          !wantedNow &&
          !blueFlashLatched &&
          !inCloseBayNoLockpick &&
          !isActualBayHoming &&
          audioBurnoutRevLeftSec <= 0 &&
          wheelStopRevLeftSec <= 0 &&
          fastWallPinRevLeftSec <= 0 &&
          holdFreezeFwdLeftSec <= 0 &&
          closeRoofCreepLeftSec <= 0 &&
          prevFwdR2 >= 0.22 &&
          stalledAgainstBarrierPin
        );
        if (fastWallPinRevLeftSec > 0) {
          fastWallPinRevLeftSec = Math.max(0.0, fastWallPinRevLeftSec - dt);
          const revClrPin2 = bev ? readFinite(bev.bestRevClearM, 4.0) : 4.0;
          if (revClrPin2 >= 1.8 && readFinite(sharedRev.cumSec, 0.0) < revSoftLimit && readFinite(sharedRev.burstCooldownSec, 0.0) <= 1e-6) {
            act.lx = fastWallPinRevSteer;
            act.r2 = 0.0;
            act.l2 = 0.30;
            act.buttons = [];
            act.tag = "pos:mpc_gentle_reverse";
          } else {
            fastWallPinRevLeftSec = 0.0;
          }
        } else if ((hasMm && mmDiff >= 1.2 && (!hasFlow || flowMag >= 0.008)) || (hasFlow && flowMag >= 0.014)) {
          fastWallPinSec = 0.0;
        } else if (fastWallPinNow) {
          fastWallPinSec += dt;
          if ((fastWallPinSec + 1e-6) >= 1.05 && fastWallPinCooldownSec <= 0) {
            fastWallPinSec = 0.0;
            fastWallPinCooldownSec = 6.0;
            wheelStopSnagSec = 0.0;
            wheelStopRevCooldownSec = Math.max(wheelStopRevCooldownSec, 6.0);
            const revClrPin = bev ? readFinite(bev.bestRevClearM, 4.0) : 4.0;
            if (revClrPin >= 1.8 && readFinite(sharedRev.cumSec, 0.0) < revSoftLimit && readFinite(sharedRev.burstCooldownSec, 0.0) <= 1e-6) {
              fastWallPinRevSteer = (bev && readFinite(bev.rightClearM, 0) >= readFinite(bev.leftClearM, 0)) ? -0.55 : 0.55;
              fastWallPinRevLeftSec = Math.max(0.0, 1.65 - dt);
              act.lx = fastWallPinRevSteer;
              act.r2 = 0.0;
              act.l2 = 0.30;
              act.buttons = [];
              act.tag = "pos:mpc_gentle_reverse";
            } else if (bev && (bev.cmdArcBlocked === true || bevBfc < 5.0)) {
              act.r2 = 0.0;
              act.l2 = 0.0;
              act.buttons = [];
              act.tag = "pos:mpc_clearance_hold";
            }
          }
        } else {
          fastWallPinSec = Math.max(0.0, fastWallPinSec - dt * 2.0);
        }

        // FSM v230h.1 (#2484 P0 #3) + FSM v230h.3 (#2503 P0 #1 — E308 c07 `fs=0.957` dead-zone & c10 tight-alley hold cure!):
        // Eliminate the dead-zone between `fs < 0.50` (MPC forward crawl) and `bfc <= 1.75m` (open-rear reverse)!
        // Whenever dead-stopped in `pos:mpc_clearance_hold` (`>= 2.20s`, `!hasDynThreatHold`, `flow < 0.009`, `mmd < 0.85`
        // or stationary `flow < 0.0075 && egoSpeed < 0.05`):
        //   (a) If `!cmdArcBlocked && cmd >= 5.5m && bfc >= 5.5m` (even when pickup bed/cab causes `fs >= 0.50`!):
        //       crawl gently forward (`r2=0.22`, `pos:mpc_open_arc_escape`, steered to clearest open arc >= 5.5m;
        //       STILL strictly governed by un-bypassable `bev_safety_cbf.js` below!).
        //   (b) Otherwise if `bestRevClearM >= 2.0m` (regardless of `bfc` being 0.5m, 1.5m, 2.0m, or 3.5m!):
        //       execute `1.60s` `argmax(bev.revArcClearM)` `pos:mpc_gentle_reverse` (`l2=0.28`, respecting shared
        //       `2.25s` burst / `0.75s` cooldown / `3.90s/15s` cap!).
        const revClrHoldNow = bev ? readFinite(bev.bestRevClearM, 0.0) : 0.0;
        const hasGridCountsHold = Boolean(bev && (bev.staticCells !== undefined || bev.dynCells !== undefined));
        const notZeroGridHold = !hasGridCountsHold || readFinite(bev.staticCells, 0) >= 8 || readFinite(bev.dynCells, 0) >= 2;
        const hasDynThreatHold = Boolean(
          (mpcRes && mpcRes.debug && mpcRes.debug.hitDyn === true) ||
          (bev && Number.isFinite(Number(bev.minTtcSec)) && Number(bev.minTtcSec) > 0 && Number(bev.minTtcSec) < 2.5 && readFinite(bev.dynCells, 0) >= 12)
        );
        if (closeRoofCreepCooldownSec > 0) {
          closeRoofCreepCooldownSec = Math.max(0.0, closeRoofCreepCooldownSec - dt);
        }
        const deadStoppedHoldMotion = Boolean(
          (!hasFlow || flowMag < 0.009) && (
            !hasMm ||
            mmDiff < 0.85 ||
            (hasFlow && flowMag < 0.008 && (!egoInfo.hasEgoField || effEgoSpeedSup < 0.05))
          )
        );
        const openFwdHoldClearNow = Boolean(
          bev &&
          !hasDynThreatHold &&
          bev.cmdArcBlocked !== true &&
          bevCmdClr >= 5.5 &&
          bevBfc >= 5.5
        );
        // FSM v230o (#2625/#2626 — E315 c07..c08 Close-Roof Camera `mpc_clearance_hold` Escape):
        // When GTA VI pushes the chase cam forward over our roof (`egoCarCoverage >= 0.65 && egoMask <= 40`,
        // or `egoCarCoverage >= 0.75` if mask omitted), BEV collapses `fwdArcClearM = [0..0]` even though
        // `l5ContactLocked === false`, `frontStaticMax < 0.25`, and live camera depth straight ahead is wide open
        // (`corridorDepth9[4] >= 0.72 && upperHoodLCR[1] >= 0.72`). After `>= 2.8s` dead-still in `mpc_clearance_hold`,
        // emit gentle cautious forward creep (`r2=0.26, l2=0`, `~1.5s`) to pull the chase cam off the roof!
        const cd9Hold = Array.isArray(obs.corridorDepth9) && obs.corridorDepth9.length >= 9 ? obs.corridorDepth9 : null;
        const uh3Hold = Array.isArray(obs.upperHoodLCR) && obs.upperHoodLCR.length >= 3 ? obs.upperHoodLCR : null;
        const cd4Hold = cd9Hold && Number.isFinite(Number(cd9Hold[4])) ? Number(cd9Hold[4]) : 0.0;
        const uhLeftHold = uh3Hold && Number.isFinite(Number(uh3Hold[0])) ? Number(uh3Hold[0]) : 0.5;
        const uhMidHold = uh3Hold && Number.isFinite(Number(uh3Hold[1])) ? Number(uh3Hold[1]) : 0.0;
        const uhRightHold = uh3Hold && Number.isFinite(Number(uh3Hold[2])) ? Number(uh3Hold[2]) : 0.5;
        const leadHold = (obs.traffic && obs.traffic.leadCar && typeof obs.traffic.leadCar === "object") ? obs.traffic.leadCar : null;
        const closeCenterLeadHold = Boolean(
          leadHold && leadHold.present === true &&
          Math.abs(readFinite(leadHold.cx, 9.0)) <= 0.38 &&
          readFinite(leadHold.dist, 1.0) <= 0.45
        );
        const closeParWallHold = Boolean(
          bev && readFinite(bev.parallaxCells, 0) >= 6 &&
          bev.parallaxFrontMinM !== undefined && bev.parallaxFrontMinM !== null &&
          Number.isFinite(Number(bev.parallaxFrontMinM)) &&
          Number(bev.parallaxFrontMinM) > 0.10 && Number(bev.parallaxFrontMinM) < 4.0
        );
        const recentCrashOrScrapeHold = Boolean(
          obs.audio && typeof obs.audio === "object" && (
            readFinite(obs.audio.crashImpactPeak1s, 0.0) >= 0.45 ||
            readFinite(obs.audio.scrapePeak1s, 0.0) >= 0.45
          )
        );
        const hasEgoMaskFieldHold = Boolean(bev && bev.egoMaskActiveCells !== undefined && bev.egoMaskActiveCells !== null && Number.isFinite(Number(bev.egoMaskActiveCells)));
        const hasCloseRoofSignatureHold = hasEgoMaskFieldHold
          ? Boolean(egoCarCov >= 0.65 && egoMaskNowSup <= 40)
          : Boolean(egoCarCov >= 0.75);
        const hasSideVanDynChokeHold = Boolean(
          bev &&
          bevBfc <= 2.25 &&
          bevCmdClr <= 2.25 &&
          readFinite(bev.dynCells, 0) >= 80 &&
          readFinite(bev.staticCells, 0) < 80
        );
        const closeRoofEvidenceNow = Boolean(
          bev &&
          !hasDynThreatHold &&
          bev.l5ContactLocked !== true &&
          readFinite(bev.frontStaticMax, 0.0) < 0.25 &&
          bevBfc <= 2.25 &&
          bevCmdClr <= 2.25 &&
          !closeParWallHold &&
          !closeCenterLeadHold &&
          !recentCrashOrScrapeHold && (
            (hasCloseRoofSignatureHold && cd4Hold >= 0.72 && uhMidHold >= 0.72) ||
            (hasSideVanDynChokeHold && cd4Hold >= 0.60 && uhMidHold >= 0.60)
          )
        );
        const closeRoofHoldStillNow = Boolean(
          hasFlow && flowMag < 0.006 && (
            (!hasMm || mmDiff < 0.80) ||
            (closeRoofEvidenceNow && (!hasMm || mmDiff < 6.0))
          )
        );
        const stuckHoldDeadZoneNow = Boolean(
          effectivelySeated &&
          !wantedNow &&
          !blueFlashLatched &&
          !inCloseBayNoLockpick &&
          !hasDynThreatHold &&
          audioBurnoutRevLeftSec <= 0 &&
          wheelStopRevLeftSec <= 0 &&
          fastWallPinRevLeftSec <= 0 &&
          (act.tag === "pos:mpc_clearance_hold" || act.tag === "pos:mpc_rear_peek") &&
          act.r2 <= 0.01 &&
          act.l2 <= 0.01 &&
          bev &&
          notZeroGridHold &&
          (deadStoppedHoldMotion || closeRoofHoldStillNow)
        );
        const holdPhysicallyMovedNow = Boolean(
          (hasMm && mmDiff >= 2.5 && (!hasFlow || flowMag >= 0.008)) ||
          (hasFlow && flowMag >= 0.014) ||
          (act.tag !== "pos:mpc_clearance_hold" && act.r2 > 0.15)
        );
        if (holdPhysicallyMovedNow) {
          globalThis.__V230_HOLD_FREEZE_SEC__ = 0.0;
          globalThis.__V230_HOLD_REV_ATTEMPTS__ = 0;
          holdFreezeRevLeftSec = 0.0;
          holdFreezeRevRanSec = 0.0;
          holdFreezeRevCounted = false;
          holdFreezeFwdLeftSec = 0.0;
          closeRoofCreepLeftSec = 0.0;
          closeRoofCreepAttempts = 0;
        } else if (closeRoofCreepLeftSec > 0) {
          closeRoofCreepLeftSec = Math.max(0.0, closeRoofCreepLeftSec - dt);
          if (closeRoofEvidenceNow && !wantedNow && !blueFlashLatched) {
            act.lx = closeRoofCreepSteer;
            act.r2 = 0.28;
            act.l2 = 0.0;
            act.buttons = [];
            act.tag = "pos:close_roof_fwd_creep";
          } else {
            closeRoofCreepLeftSec = 0.0;
          }
        } else if (holdFreezeFwdLeftSec > 0) {
          holdFreezeFwdLeftSec = Math.max(0.0, holdFreezeFwdLeftSec - dt);
          if (openFwdHoldClearNow) {
            act.lx = holdFreezeFwdSteer;
            act.r2 = 0.22;
            act.l2 = 0.0;
            act.buttons = [];
            act.tag = "pos:mpc_open_arc_escape";
          } else {
            holdFreezeFwdLeftSec = 0.0;
          }
        } else if (holdFreezeRevLeftSec > 0) {
          holdFreezeRevLeftSec = Math.max(0.0, holdFreezeRevLeftSec - dt);
          if (revClrHoldNow >= 1.8 && readFinite(sharedRev.cumSec, 0.0) < revSoftLimit && readFinite(sharedRev.burstCooldownSec, 0.0) <= 1e-6) {
            act.lx = holdFreezeRevSteer;
            act.r2 = 0.0;
            act.l2 = (bev && (bev.l5ContactLocked === true || bev.cmdArcBlocked === true || bevBfc < 1.5)) ? 0.30 : 0.28;
            act.buttons = [];
            act.tag = "pos:mpc_gentle_reverse";
            holdFreezeRevRanSec += dt;
            if (!holdFreezeRevCounted && holdFreezeRevRanSec >= 0.50) {
              holdFreezeRevCounted = true;
              globalThis.__V230_HOLD_REV_ATTEMPTS__ = (Number(globalThis.__V230_HOLD_REV_ATTEMPTS__) || 0) + 1;
            }
          } else {
            holdFreezeRevLeftSec = 0.0;
          }
        } else if (stuckHoldDeadZoneNow) {
          const nextHoldFreezeSec = (Number(globalThis.__V230_HOLD_FREEZE_SEC__) || 0.0) + dt;
          globalThis.__V230_HOLD_FREEZE_SEC__ = nextHoldFreezeSec;
          const holdAttNow = Number(globalThis.__V230_HOLD_REV_ATTEMPTS__) || 0;
          const canCloseRoofCreepNow = Boolean(
            closeRoofEvidenceNow &&
            closeRoofHoldStillNow &&
            closeRoofCreepCooldownSec <= 0 &&
            closeRoofCreepAttempts < 2
          );
          const fastObstacleHoldTriggerNow = Boolean(
            bev &&
            !isActualBayHoming &&
            revClrHoldNow >= 2.0 &&
            (bev.l5ContactLocked === true || bev.cmdArcBlocked === true || bevBfc < 1.5)
          );
          const holdRevNeedSec = fastObstacleHoldTriggerNow ? 2.00 : 2.20;
          // FSM v230u (#2716 P0 #1 — E322 c06 `11.5s` l5ContactLocked/cmdArcBlocked hedge freeze cure!):
          // Preserve Gate #48 (`bevBfc <= 2.50` -> cap at 2 attempts so `holdRevExhaustedBox` bails cleanly!),
          // while preventing permanent deadlock when `bevBfc > 2.50` (`l5ContactLocked || cmdArcBlocked`, up to 5 attempts!)
          // and never counting `< 0.50s` cap-cut micro-chops as exhausted attempts!
          const maxHoldRevAtt = (fastObstacleHoldTriggerNow && bevBfc > 2.50) ? 5 : 2;
          if ((nextHoldFreezeSec + 1e-6) >= 2.20 && openFwdHoldClearNow) {
            const arcSteer7H = [-1.0, -0.6667, -0.3333, 0.0, 0.3333, 0.6667, 1.0];
            let bestFwdSteerH = Number.isFinite(Number(bev.bestArcSteer)) ? clamp(Number(bev.bestArcSteer), -1.0, 1.0) : 0.0;
            if (Array.isArray(bev.fwdArcClearM) && bev.fwdArcClearM.length >= 7) {
              let bestScoreH = -1e9;
              for (let fhi = 0; fhi < 7; fhi++) {
                const fClrH = Number(bev.fwdArcClearM[fhi]);
                if (Number.isFinite(fClrH) && fClrH >= 5.5) {
                  const scH = fClrH - 0.65 * Math.abs(arcSteer7H[fhi] - navSteer);
                  if (scH > bestScoreH) {
                    bestScoreH = scH;
                    bestFwdSteerH = arcSteer7H[fhi];
                  }
                }
              }
            }
            holdFreezeFwdSteer = bestFwdSteerH;
            holdFreezeFwdLeftSec = Math.max(0.0, 1.40 - dt);
            globalThis.__V230_HOLD_FREEZE_SEC__ = 0.0;
            act.lx = holdFreezeFwdSteer;
            act.r2 = 0.22;
            act.l2 = 0.0;
            act.buttons = [];
            act.tag = "pos:mpc_open_arc_escape";
          } else if ((nextHoldFreezeSec + 1e-6) >= 1.00 && canCloseRoofCreepNow) {
            const hoodBiasH = uhRightHold - uhLeftHold;
            closeRoofCreepSteer = Math.abs(hoodBiasH) >= 0.20
              ? clamp(hoodBiasH * 0.65, -0.45, 0.45)
              : clamp(navSteer * 0.35, -0.35, 0.35);
            closeRoofCreepLeftSec = Math.max(0.0, 1.50 - dt);
            closeRoofCreepCooldownSec = 4.5;
            closeRoofCreepAttempts++;
            globalThis.__V230_HOLD_FREEZE_SEC__ = 0.0;
            act.lx = closeRoofCreepSteer;
            act.r2 = 0.28;
            act.l2 = 0.0;
            act.buttons = [];
            act.tag = "pos:close_roof_fwd_creep";
          } else if (!canCloseRoofCreepNow && !isActualBayHoming && (nextHoldFreezeSec + 1e-6) >= holdRevNeedSec && holdAttNow < maxHoldRevAtt && revClrHoldNow >= 1.8 && readFinite(sharedRev.cumSec, 0.0) < revSoftLimit && readFinite(sharedRev.burstCooldownSec, 0.0) <= 1e-6) {
            let bestRevIdxH = 1;
            let bestRevValH = -1.0;
            let revAllTiedH = false;
            if (Array.isArray(bev.revArcClearM) && bev.revArcClearM.length >= 3) {
              const r0H = Number(bev.revArcClearM[0]);
              const r2H = Number(bev.revArcClearM[2]);
              revAllTiedH = Number.isFinite(r0H) && Number.isFinite(r2H) && Math.abs(r0H - r2H) < 0.25;
              for (let rhi = 0; rhi < 3; rhi++) {
                const rvH = Number(bev.revArcClearM[rhi]);
                if (Number.isFinite(rvH) && rvH > bestRevValH + 0.05) {
                  bestRevValH = rvH;
                  bestRevIdxH = rhi;
                }
              }
            }
            if (fastObstacleHoldTriggerNow && revAllTiedH && bev.cmdArcBlocked === true && bev.cmdArcIdx !== undefined && bev.cmdArcIdx !== null && Number.isFinite(Number(bev.cmdArcIdx))) {
              const blkIdxH = Math.round(Number(bev.cmdArcIdx));
              holdFreezeRevSteer = blkIdxH <= 2 ? -0.55 : (blkIdxH >= 4 ? 0.55 : (readFinite(bev.rightClearM, 0) >= readFinite(bev.leftClearM, 0) ? -0.50 : 0.50));
            } else {
              holdFreezeRevSteer = bestRevIdxH === 0 ? -0.45 : (bestRevIdxH === 2 ? 0.45 : 0.0);
            }
            const revDurH = fastObstacleHoldTriggerNow ? 1.80 : 1.60;
            holdFreezeRevLeftSec = Math.max(0.0, revDurH - dt);
            holdFreezeRevRanSec = dt;
            holdFreezeRevCounted = false;
            if (holdFreezeRevRanSec >= 0.50) {
              holdFreezeRevCounted = true;
              globalThis.__V230_HOLD_REV_ATTEMPTS__ = holdAttNow + 1;
            }
            globalThis.__V230_HOLD_FREEZE_SEC__ = 0.0;
            act.lx = holdFreezeRevSteer;
            act.r2 = 0.0;
            act.l2 = fastObstacleHoldTriggerNow ? 0.30 : 0.28;
            act.buttons = [];
            act.tag = "pos:mpc_gentle_reverse";
          }
        } else {
          globalThis.__V230_HOLD_FREEZE_SEC__ = Math.max(0.0, (Number(globalThis.__V230_HOLD_FREEZE_SEC__) || 0.0) - dt * 1.5);
        }

        isMpcRevOrPeek = Boolean(
          act.tag === "pos:ego_stuck_rev" ||
          act.tag === "pos:mpc_gentle_reverse" ||
          mpcTag === "pos:mpc_rear_peek" ||
          mpcTag === "pos:mpc_gentle_reverse" ||
          mpcTag === "pos:mpc_garage_rev_escape" ||
          mpcTag === "pos:mpc_rev_stop" ||
          mpcTag === "pos:mpc_rev_brake"
        );
        // FSM v230v (#2725 P0 #1 — E323 c04..c05 `53s` guardrail pin cure):
        // NEVER let post-MPC `gpsUturnActive` throttle floor overwrite `l5ContactLocked` (`l5ContactCells >= 12`)
        // or `pos:mpc_clearance_hold`! Preserves open-street Gate #34 / Gate #59 U-turns 100%!
        if (
          gpsUturnActive &&
          !isMpcRevOrPeek &&
          !hasL5ContactSup &&
          act.tag !== "pos:mpc_clearance_hold" &&
          bevBfc >= 5.5 &&
          bevCmdClr >= 5.5 &&
          !(bev && bev.cmdArcBlocked === true)
        ) {
          act.l2 = 0.0;
          act.r2 = Math.min(0.34, Math.max(act.r2, 0.28));
          act.tag = "pos:gps_uturn_turn";
        } else if (
          gpsUturnActive &&
          !isMpcRevOrPeek &&
          !hasL5ContactSup &&
          act.tag !== "pos:mpc_clearance_hold" &&
          act.l2 <= 0.05
        ) {
          act.r2 = Math.min(act.r2, 0.34);
          if (act.r2 > 0.01) act.tag = "pos:gps_uturn_turn";
        }
        let isRevActNow = Boolean(isMpcRevOrPeek && act.l2 > 0.05);
        // FSM v230h.1 (#2484 P0 #1 — E306 c03 5.63s/6.96s chained reverse cure!):
        // ONE shared wall-clock burst cap (`<= 2.25s` -> mandatory `>= 0.75s` non-reverse cooldown) +
        // ONE shared `<= 3.90s / 15.0s` hard budget across ALL driving & survival callers (zero `mpc_garage_rev_escape` loophole!).
        if (CBF && typeof CBF.enforceSharedRevCap === "function") {
          const revGate = CBF.enforceSharedRevCap(dt, obs.tSec, isRevActNow, { hard15sCapSec: revHardCap, skipPrune: true });
          if (isRevActNow && !revGate.allowed) {
            act.l2 = 0.0;
            act.r2 = 0.0;
            act.buttons = [];
            act.tag = (bev && bevBfc >= 4.0) ? "pos:mpc_rev_stop" : "pos:mpc_clearance_hold";
            wheelStopRevLeftSec = 0.0;
            audioBurnoutRevLeftSec = 0.0;
            holdFreezeRevLeftSec = 0.0;
            isMpcRevOrPeek = false;
            isRevActNow = false;
          }
        } else {
          const revStepDtEst = Math.max(dt, readFinite(sharedRev.lastStepDt, dt));
          if (isRevActNow && (readFinite(sharedRev.cumSec, 0.0) + revStepDtEst) > (revHardCap + 1e-6)) {
            act.l2 = 0.0;
            act.r2 = 0.0;
            act.buttons = [];
            act.tag = "pos:mpc_clearance_hold";
            isMpcRevOrPeek = false;
            isRevActNow = false;
          }
          if (isRevActNow && CBF && typeof CBF.recordSharedRevTick === "function") CBF.recordSharedRevTick(dt);
        }
        if (isRevActNow) {
          if (!prevWasRevTick) stuckReversesInSlice++;
          if (fenceDetourEligible && !prevRevActive && !openStreetClear && (fdSt.clockSec - readFinite(fdSt.lastBurstClockSec, -99)) >= 1.0) {
            fdSt.revBursts.push({ t: fdSt.clockSec });
            fdSt.lastBurstClockSec = fdSt.clockSec;
          }
        }
        prevRevActive = isRevActNow;
        prevWasRevTick = isRevActNow;
        interventions++;
      }

      // =====================================================================
      // SINGLE UN-BYPASSABLE FINAL BEV SAFETY CBF (`bev_safety_cbf.js`)
      // =====================================================================
      const isCloseRoofCreepNow = Boolean(
        act.tag === "pos:close_roof_fwd_creep" &&
        bev &&
        bev.l5ContactLocked !== true &&
        readFinite(bev.frontStaticMax, 0.0) < 0.25 &&
        act.r2 > 0.01 && act.r2 <= 0.30 && act.l2 <= 0.01
      );
      let cbfHardR2Cap = 1.0;
      if (!dynTruth && CBF && typeof CBF.computeFinalBevSafetyCBF === "function" && bev) {
        const canBrakeFwdCbf = Boolean(
          !phantomZeroSpeedSup &&
          (!hasMm || mmDiff >= 3.0) &&
          motion >= 2.5 &&
          ((!hasFlow || flowMag >= 0.012) || (hasMm && mmDiff >= 5.0 && effEgoSpeedSup >= 0.14 && flowMag >= 0.006))
        );
        const cbfOut = CBF.computeFinalBevSafetyCBF({
          bev: bev,
          state: cbfState,
          dt: dt,
          hasEgoField: egoInfo.hasEgoField,
          egoSpeed: effEgoSpeedSup,
          actLx: act.lx,
          actR2: act.r2,
          actL2: act.l2,
          canBrakeFwd: canBrakeFwdCbf,
          fwdBrakeCooldownSec: fwdBrakeCooldownSec,
          isExempt: Boolean(isActualBayHoming || isCloseRoofCreepNow || (isMpcRevOrPeek && act.r2 <= 0.05)),
          allowForwardExempt: Boolean(isActualBayHoming || isCloseRoofCreepNow),
          hardResetState: isActualBayHoming,
        });
        cbfHardR2Cap = cbfOut.r2Cap;
        if (cbfOut.applied) {
          if (cbfOut.steerOverridden) {
            const maxCbfStep = 7.5 * clamp(dt, 0.005, 0.050);
            act.lx = clamp(prevOutLx + clamp(cbfOut.lx - prevOutLx, -maxCbfStep, maxCbfStep), -1.0, 1.0);
          }
          act.r2 = cbfOut.r2;
          act.l2 = cbfOut.l2;
          if (cbfOut.tag && (cbfOut.braked || cbfOut.r2Cut || cbfOut.steerOverridden)) {
            act.tag = "pos:" + cbfOut.tag;
          }
        }
      }

      // Forward brake pulse limiter (`<= 0.65s` hold / `1.20s` cooldown) — NEVER bypasses `cbfHardR2Cap`!
      if (!isMpcRevOrPeek && act.l2 > 0.05) {
        if (fwdBrakeCooldownSec > 0) {
          act.l2 = 0.0;
        } else {
          fwdBrakePulseSec += dt;
          if ((fwdBrakePulseSec + 1e-6) >= 0.65) {
            fwdBrakePulseSec = 0.0;
            fwdBrakeCooldownSec = 1.20;
            act.l2 = 0.0;
          }
        }
      } else if (!isMpcRevOrPeek) {
        fwdBrakePulseSec = Math.max(0.0, fwdBrakePulseSec - dt * 2.0);
      }
      if (!isActualBayHoming && !isCloseRoofCreepNow && cbfHardR2Cap < 1.0 && act.r2 > cbfHardR2Cap) {
        act.r2 = cbfHardR2Cap;
      }

      // Strict K6 `driving` stage lock + 0.0000% r2+l2 mutual exclusion + 0 NaN
      act.stage = "driving";
      act.ly = 0.0;
      act.rx = 0.0;
      act.ry = 0.0;
      if (act.buttons.length > 0 && !(act.buttons.length === 1 && act.buttons[0] === "r3" && canEmitR3RearPeek(c))) {
        act.buttons = [];
      }
      if (CBF && typeof CBF.enforceDriveMutex === "function") {
        CBF.enforceDriveMutex(act);
      } else {
        if (act.l2 > 0.05) act.r2 = 0.0;
        else if (act.r2 > 0.05) act.l2 = 0.0;
      }

      // FSM v230d (#2426 Fix 2A — E300 c04 35s picket-fence/berm 360°-boxed `mpc_clearance_hold` fast bailout!):
      // When ALL forward arcs (`bfc <= 1.25m`) AND ALL rear arcs (`bestRevClearM < 1.25m`) are simultaneously blocked
      // with MPC emitting `pos:mpc_clearance_hold` (`r2=0, l2=0`) and zero physical motion (`flow < 0.006 && mm < 0.85`)
      // outside wanted chases & Pay 'n' Spray close-bay for >= 6.5s, bail cleanly via K6 `triangle` (`vehicle_wedged_abandoned`)
      // instead of burning 35s waiting for 3x12s slice timeouts!
      const revClrBoxNow = bev ? readFinite(bev.bestRevClearM, 99.0) : 99.0;
      const hasGridCountsBox = Boolean(bev && (bev.staticCells !== undefined || bev.dynCells !== undefined));
      const notZeroGridBox = !hasGridCountsBox || readFinite(bev.staticCells, 0) >= 8 || readFinite(bev.dynCells, 0) >= 2;
      const holdRevExhaustedBox = Boolean((Number(globalThis.__V230_HOLD_REV_ATTEMPTS__) || 0) >= 2 && (Number(globalThis.__V230_HOLD_FREEZE_SEC__) || 0.0) >= 3.5);
      const allAroundBoxedHoldNow = Boolean(
        effectivelySeated &&
        !wantedNow &&
        !blueFlashLatched &&
        !inCloseBayNoLockpick &&
        act.tag === "pos:mpc_clearance_hold" &&
        act.r2 <= 0.01 &&
        act.l2 <= 0.01 &&
        bev &&
        notZeroGridBox &&
        bevBfc <= (holdRevExhaustedBox ? 2.50 : 1.75) &&
        (revClrBoxNow < 1.25 || holdRevExhaustedBox) &&
        (!hasFlow || flowMag < 0.009) &&
        (!hasMm || mmDiff < 0.85)
      );
      if ((hasMm && mmDiff >= 1.8) || (hasFlow && flowMag >= 0.014) || bevBfc >= 2.5 || (revClrBoxNow >= 2.0 && !holdRevExhaustedBox)) {
        globalThis.__V230_ALL_AROUND_BOXED_SEC__ = 0.0;
      } else if (allAroundBoxedHoldNow) {
        const nextBoxedSec = (Number(globalThis.__V230_ALL_AROUND_BOXED_SEC__) || 0.0) + dt;
        globalThis.__V230_ALL_AROUND_BOXED_SEC__ = nextBoxedSec;
        if ((nextBoxedSec + 1e-6) >= (holdRevExhaustedBox ? 3.5 : 6.5)) {
          const wBoxRes = yield* yieldBailoutTriWithVetoCheck(
            { lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0, buttons: ["triangle"], stage: "door_prompt_triangle", tag: "pos:wedged_car_bailout_tri" },
            null,
            null
          );
          if (wBoxRes && wBoxRes.vetoed) {
            globalThis.__V230_ALL_AROUND_BOXED_SEC__ = 0.0;
            continue;
          }
          clearAllVehicleAndDeadEngineLatches();
          blacklistBailedOutCarSpatial(20.0, 5.5);
          globalThis.__FSM_RECENT_IN_VEHICLE_SEC__ = 0.0;
          resetMotionStates();
          return buildReturn("vehicle_wedged_abandoned", { abandonedWedgedCar: true, s1: "on_foot" });
        }
      } else {
        globalThis.__V230_ALL_AROUND_BOXED_SEC__ = Math.max(0.0, (Number(globalThis.__V230_ALL_AROUND_BOXED_SEC__) || 0.0) - dt * 1.5);
      }

      prevOutLx = act.lx;
      prevFwdR2 = act.r2;
      prevRevL2 = isMpcRevOrPeek ? act.l2 : 0.0;
      if (act.tag === "pos:mpc_rear_peek" || (Array.isArray(act.buttons) && act.buttons.indexOf("r3") >= 0)) {
        postRearPeekSettleSec = 1.8;
      }

      // FSM v230i (#2521 + #2524) + FSM v230l (#2580) + FSM v230p (#2648 #2):
      // 1) Publish active Pay 'n' Spray / road-horizon `bevTarget` beacon & compact `bevPath` curve for 3D BEV,
      //    and ALWAYS clear any stale on-foot `"car"` beacon so cockpit NEVER shows `Target Car` while driving!
      const pubDrv = globalThis.__FSM_BEV_TARGET_PUB__ || globalThis.__FSM_BEV_TOPO__;
      const drvBeacon = (pubDrv && typeof pubDrv.estimatePayNSprayTargetBeacon === "function")
        ? pubDrv.estimatePayNSprayTargetBeacon(obs, navSteerForBeacon, null)
        : null;
      if (drvBeacon) {
        act.bevTarget = drvBeacon;
        needEmitClearCarTarget = false;
      } else if (needEmitClearCarTarget || (globalThis.__FSM_BEV_TARGET__ && globalThis.__FSM_BEV_TARGET__.kind === "car")) {
        globalThis.__FSM_BEV_TARGET__ = null;
        act.bevTarget = null;
        needEmitClearCarTarget = false;
      }
      if (pubDrv && typeof pubDrv.sampleBicycleArcPath === "function") {
        const mpcWasRev = Boolean(act.bevPath && act.bevPath.length >= 2 && Number(act.bevPath[act.bevPath.length - 1][0]) < -0.1);
        const needResamplePath = Boolean(
          !Array.isArray(act.bevPath) ||
          act.bevPath.length < 2 ||
          (isMpcRevOrPeek && !mpcWasRev) ||
          (!isMpcRevOrPeek && mpcWasRev) ||
          act.tag === "pos:bev_cbf_steer_avoid" ||
          act.tag === "pos:bev_cbf_em_brake" ||
          act.tag === "pos:bev_cbf_r2_cut" ||
          isActualBayHoming
        );
        let finalPath = act.bevPath;
        if (needResamplePath) {
          const pathKappa = clamp(act.lx, -1.0, 1.0) * 0.28;
          if (isMpcRevOrPeek) {
            finalPath = pubDrv.sampleBicycleArcPath(pathKappa, true, clamp(Math.min(revClrBoxNow, 10.0), 2.0, 10.0), 8);
          } else {
            const targetDistCap = (drvBeacon && drvBeacon.kind === "paynspray")
              ? clamp(Math.hypot(Number(drvBeacon.fwdM) || 0, Number(drvBeacon.latM) || 0), 2.5, 24.0)
              : 24.0;
            const fwdCap = (act.tag === "pos:bev_cbf_em_brake" || act.tag === "pos:bev_cbf_r2_cut")
              ? clamp(Math.max(2.0, Math.min(bevCmdClr, bevBfc)), 2.0, 6.0)
              : clamp(Math.min(bevBfc, targetDistCap), 2.5, 24.0);
            finalPath = pubDrv.sampleBicycleArcPath(pathKappa, false, fwdCap, 10);
          }
        } else if (!isMpcRevOrPeek && drvBeacon && drvBeacon.kind === "paynspray") {
          const tDistP = Math.hypot(Number(drvBeacon.fwdM) || 0, Number(drvBeacon.latM) || 0);
          if (Number.isFinite(tDistP) && tDistP >= 2.5 && tDistP < 23.5) {
            const trimmed = [];
            for (let pi = 0; pi < finalPath.length; pi++) {
              const pt = finalPath[pi];
              if (pi < 2 || Math.hypot(Number(pt[0]) || 0, Number(pt[1]) || 0) <= tDistP + 0.75) {
                trimmed.push(pt);
              }
            }
            if (trimmed.length >= 2) finalPath = trimmed;
          }
        }
        const pubPath = typeof pubDrv.publishBevPath === "function" ? pubDrv.publishBevPath(finalPath) : finalPath;
        if (pubPath) act.bevPath = pubPath;
      }

      // 2) FSM v230n (#2604 #1 — Vic: "上車不用刻意狂轉，現在已經可以拔掉這個"):
      //    Disable deliberate chase-cam turn-peek sweeps by default (`enableTurnPeekCam: false`) so the camera
      //    stays cleanly behind the car without inducing `P-38°` sideways camera drift after boarding!
      if (turnPeekCooldownSec > 0 && turnPeekLeftSec <= 0) {
        turnPeekCooldownSec = Math.max(0.0, turnPeekCooldownSec - dt);
      }
      const allowTurnPeekCam = Boolean(c.enableTurnPeekCam === true);
      const isEmergencyOrHazardTag = Boolean(
        act.tag === "pos:mpc_emergency_brake" ||
        act.tag === "pos:bev_cbf_r2_cut" ||
        act.tag === "pos:bev_cbf_em_brake" ||
        act.tag === "pos:bev_cbf_steer_avoid" ||
        isMpcRevOrPeek ||
        isActualBayHoming
      );
      if (act.tag === "pos:mpc_clearance_hold") {
        branchHoldPeekSec += dt;
      } else {
        branchHoldPeekSec = 0.0;
      }
      const slowEnoughForPeek = egoInfo.hasEgoField
        ? (egoInfo.egoSpeed < 0.18)
        : (!hasFlow || flowMag < 0.022);
      const sharpTurnPeekTrigger = Boolean(
        allowTurnPeekCam &&
        Math.abs(navSteerForBeacon) >= 0.40 &&
        act.r2 > 0.05 &&
        act.l2 <= 0.01 &&
        bevBfc >= 3.5 &&
        wheelStopSnagSec < 0.5 &&
        deadEngineStallSec < 0.5 &&
        (!egoInfo.hasEgoField || egoInfo.egoSpeed >= 0.04) &&
        slowEnoughForPeek
      );
      const branchHoldPeekTrigger = Boolean(
        allowTurnPeekCam &&
        act.tag === "pos:mpc_clearance_hold" &&
        (ovCellsNow >= 40 || bevBfc < 5.5) &&
        branchHoldPeekSec >= 0.60 &&
        branchHoldPeekSec <= 1.35 &&
        slowEnoughForPeek
      );
      if (
        turnPeekLeftSec <= 0 &&
        turnPeekCooldownSec <= 0 &&
        effectivelySeated &&
        s1 === "in_vehicle" &&
        !wantedNow &&
        !blueFlashLatched &&
        !isEmergencyOrHazardTag &&
        bev && bev.bev3dVoxelActive === true &&
        (sharpTurnPeekTrigger || branchHoldPeekTrigger)
      ) {
        turnPeekRx = sharpTurnPeekTrigger
          ? (navSteerForBeacon >= 0 ? 0.48 : -0.48)
          : (turnPeekAltSign * 0.48);
        if (!sharpTurnPeekTrigger) turnPeekAltSign = -turnPeekAltSign;
        turnPeekLeftSec = 0.24;
        turnPeekCooldownSec = 4.5;
      }
      if (turnPeekLeftSec > 0) {
        if (isEmergencyOrHazardTag || wantedNow || blueFlashLatched || !slowEnoughForPeek) {
          turnPeekLeftSec = 0.0;
        } else {
          turnPeekLeftSec = Math.max(0.0, turnPeekLeftSec - dt);
          prevOutLx = 0.0;
          prevFwdR2 = 0.0;
          prevRevL2 = 0.0;
          const peekAct = {
            lx: 0.0,
            ly: 0.0,
            rx: turnPeekRx,
            ry: 0.0,
            r2: 0.0,
            l2: 0.0,
            buttons: [],
            stage: "qte_lockpick",
            tag: "pos:v230_turn_peek_cam",
          };
          if (drvBeacon) peekAct.bevTarget = drvBeacon;
          if (act.bevPath) peekAct.bevPath = act.bevPath;
          yield peekAct;
          elapsed += dt;
          continue;
        }
      }

      yield act;
      elapsed += dt;
    }

    return buildReturn("slice_complete");
  }

  globalThis.__FSM_V230_DRIVING_SUPERVISOR__ = {
    isLegacyExplicitlyForced: isLegacyExplicitlyForced,
    isLiveBevV230: isLiveBevV230,
    readDynamicTruth: readDynamicTruth,
    runV230DrivingSupervisor: runV230DrivingSupervisor,
    detectOnFootNpcInteractionOcr: detectOnFootNpcInteractionOcr,
    detectStandingProtagonistDet: detectStandingProtagonistDet,
    detectSurrenderGunpointOcrV230: detectSurrenderGunpointOcrV230,
    isOnFootFalseInVehicleVeto: isOnFootFalseInVehicleVeto,
  };
  // FSM v235f: Pre-compile 7k-line driving supervisor generator bytecode at load time!
  try { runV230DrivingSupervisor({}, { __warmupOnly: true }).next(); } catch (_) {}
})();
