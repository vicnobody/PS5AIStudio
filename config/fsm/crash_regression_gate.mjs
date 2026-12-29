#!/usr/bin/env node
/**
 * PS5AIStudio Permanent Offline Safety Lint — Layer 1: Real-PS5 Crash Regression Gate
 *
 * Replays compact, version-controlled real-PS5 telemetry fixtures (`config/fsm/fixtures/real_crash_blacklist/*.jsonl.gz`)
 * against the live `config/fsm/` bundle + `fsm_node_overrides.json` + `static_guards.js` in < 5 seconds completely offline.
 *
 * Zero external dependencies. Exits 0 ONLY when ALL 7 real-crash / anti-paralysis / maze-trap gates pass with:
 *   - 0.0000% r2+l2 overlap
 *   - 0 K6 mask violations (enforced via REAL `config/fsm/static_guards.js` `checkStaticGuards`)
 *   - 0 NaN outputs
 *   - 0 CBF high-throttle / critical-wall bypass leaks
 *   - >= 0.30 open-road cruise throttle (zero false paralysis)
 *   - Real E285 c05..c06 graffiti wall-corner & sky-stare trap handled by `mouse_maze_escape`
 *
 * Usage:
 *   node config/fsm/crash_regression_gate.mjs
 */

import fs from "node:fs";
import path from "node:path";
import vm from "node:vm";
import zlib from "node:zlib";
import { fileURLToPath } from "node:url";

const __filename = fileURLToPath(import.meta.url);
const FSM_DIR = path.dirname(__filename);
const FIXTURE_DIR = path.join(FSM_DIR, "fixtures", "real_crash_blacklist");
const MANIFEST = JSON.parse(fs.readFileSync(path.join(FSM_DIR, "fsm_bundle_manifest.json"), "utf8"));
const LIVE_OV = JSON.parse(fs.readFileSync(path.join(FSM_DIR, "fsm_node_overrides.json"), "utf8"));

function loadFixtureRows(filename) {
  const full = path.join(FIXTURE_DIR, filename);
  if (!fs.existsSync(full)) {
    throw new Error(`Missing required crash fixture: ${full}`);
  }
  const gz = fs.readFileSync(full);
  const text = zlib.gunzipSync(gz).toString("utf8").trim();
  if (!text) return [];
  return text.split("\n").map((line) => JSON.parse(line));
}

function createSandbox() {
  const skills = new Map();
  const sandbox = {
    console,
    Math,
    Number,
    String,
    Boolean,
    Array,
    Object,
    JSON,
    Uint8Array,
    Int32Array,
    Float32Array,
    isFinite,
    isNaN,
    parseInt,
    parseFloat,
    registerSkill(name, fn) {
      skills.set(name, fn);
    },
  };
  sandbox.globalThis = sandbox;
  vm.createContext(sandbox);
  // Set live overrides BEFORE loading scripts & static_guards.js (matching V3MinimalFSMHost.swift!)
  sandbox.__FSM_OVERRIDES__ = JSON.parse(JSON.stringify(LIVE_OV));
  // Load REAL static_guards.js so K6 stage masks (`checkStaticGuards`) are genuinely enforced on every tick!
  const staticGuardsRel = MANIFEST.staticGuardsPath || "config/fsm/static_guards.js";
  const staticGuardsFile = fs.existsSync(path.resolve(FSM_DIR, "..", "..", staticGuardsRel))
    ? path.resolve(FSM_DIR, "..", "..", staticGuardsRel)
    : path.join(FSM_DIR, path.basename(staticGuardsRel));
  if (!fs.existsSync(staticGuardsFile)) {
    throw new Error(`Missing required static_guards.js: ${staticGuardsFile}`);
  }
  vm.runInContext(fs.readFileSync(staticGuardsFile, "utf8"), sandbox, { filename: path.basename(staticGuardsFile) });
  if (typeof sandbox.checkStaticGuards !== "function" || typeof sandbox.resetStaticGuards !== "function") {
    throw new Error(`static_guards.js failed to export checkStaticGuards/resetStaticGuards (${staticGuardsFile})`);
  }
  sandbox.resetStaticGuards();
  for (const fname of MANIFEST.scriptPaths) {
    const src = fs.readFileSync(path.join(FSM_DIR, fname), "utf8");
    vm.runInContext(src, sandbox, { filename: fname });
  }
  const ctx = {
    obs: {},
    flags: {},
    cv: { match: () => 0.0 },
    call(name, cfg) {
      const fn = skills.get(name);
      if (!fn) return (function* () { return { ok: false, reason: "missing_skill:" + name }; })();
      return fn(ctx, cfg || {});
    },
  };
  return { sandbox, skills, ctx };
}

function isTrueEmptyZeroGrid(bev) {
  if (!bev || typeof bev !== "object") return false;
  const cC = Number.isFinite(Number(bev.cmdArcClearM)) ? Number(bev.cmdArcClearM) : 99.0;
  const bfc = Number.isFinite(Number(bev.bestFwdClearM)) ? Number(bev.bestFwdClearM) : 99.0;
  const st = Number(bev.staticCells || 0);
  const dyn = Number(bev.dynCells || 0);
  const wtr = Number(bev.waterCells || 0);
  const fsMax = Number(bev.frontStaticMax || 0);
  return (
    cC <= 0.01 &&
    bfc <= 0.01 &&
    st < 4 &&
    dyn < 2 &&
    wtr < 2 &&
    fsMax < 0.20 &&
    bev.l5ContactLocked !== true &&
    bev.wallPinZeroMotion !== true
  );
}

function checkActionInvariants(sandbox, ctx, obs, rawAct, stats) {
  const act = Object.assign({ lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0, buttons: [], tag: "fsm" }, rawAct || {});
  for (const k of ["lx", "ly", "rx", "ry", "r2", "l2"]) {
    if (!Number.isFinite(Number(act[k] || 0))) stats.nan++;
  }
  if (Number(act.r2 || 0) > 0.05 && Number(act.l2 || 0) > 0.05) stats.r2l2++;

  const g = sandbox.checkStaticGuards(obs, act);
  if (!g || !g.flags || !Array.isArray(g.flags.lastMaskedInputs)) {
    throw new Error("checkStaticGuards returned invalid result without flags.lastMaskedInputs");
  }
  if (ctx) ctx.flags = g.flags;
  if (g.flags.lastMaskedInputs.length > 0) {
    stats.k6 += g.flags.lastMaskedInputs.length;
  }
  const outAct = (g && g.action) ? g.action : act;
  for (const k of ["lx", "ly", "rx", "ry", "r2", "l2"]) {
    if (!Number.isFinite(Number(outAct[k] || 0))) stats.nan++;
  }
  if (Number(outAct.r2 || 0) > 0.05 && Number(outAct.l2 || 0) > 0.05) stats.r2l2++;
  return outAct;
}

function makeDrivingObs(r, dt, overrides = {}) {
  const bev = r.bev25cm ? Object.assign({}, r.bev25cm) : (r.bev ? Object.assign({}, r.bev) : null);
  return Object.assign({}, r, {
    dt,
    s1: overrides.s1 !== undefined ? overrides.s1 : (r.s1State || r.s1 || "in_vehicle"),
    engineRunning: overrides.engineRunning !== undefined ? overrides.engineRunning : (r.engineRunning !== undefined ? r.engineRunning : true),
    motion: r.motion !== undefined ? r.motion : (r.motionEma !== undefined ? r.motionEma : 0),
    bev,
    wallPinZeroMotion: Boolean((bev && bev.wallPinZeroMotion) || r.wallPinZeroMotion),
  }, overrides);
}

function runDrivingOptFixture(filename, opts = {}) {
  const rows = loadFixtureRows(filename);
  const { sandbox, skills, ctx } = createSandbox();
  const fn = skills.get("opt_a_toggle_shield");
  const gen = fn(ctx, {
    durationSec: 9999,
    causalVehicleLatch: true,
    vehicleConfirmedDriven: opts.vehicleConfirmedDriven !== false,
    exitOnStateChange: Boolean(opts.exitOnStateChange),
    takeoverActConf: 0.48,
    takeoverOodConf: 0.35,
  });

  const stats = {
    frames: 0,
    blk55: 0,
    blk225: 0,
    r2l2: 0,
    k6: 0,
    nan: 0,
    openR2Sum: 0,
    openFrames: 0,
    r2Sum: 0,
    maxBlindRevL2: 0,
    cbfEmBrakes: 0,
    exited: false,
    exitSec: null,
    exitReason: null,
    ownCarProtected: false,
  };

  let lastT = null;
  let startT = null;
  for (let i = 0; i < rows.length; i++) {
    const r = rows[i];
    const t = Number(r.tSec !== undefined ? r.tSec : i * 0.05);
    if (opts.minT !== undefined && t < opts.minT) continue;
    if (opts.onlyInVehicle && (r.s1State || r.s1) !== "in_vehicle") continue;
    if (startT === null) startT = t;
    const dt = (lastT !== null && t > lastT && (t - lastT) <= 0.25) ? (t - lastT) : 0.05;
    lastT = t;

    const obs = makeDrivingObs(r, dt, opts.obsOverrides || {});
    ctx.obs = obs;
    const step = gen.next();
    if (step.done) {
      stats.exited = true;
      stats.exitSec = Number((t - startT).toFixed(2));
      stats.exitReason = step.value && step.value.reason ? String(step.value.reason) : "done";
      stats.ownCarProtected = Boolean(step.value && step.value.ownCarProtected);
      break;
    }
    const act = checkActionInvariants(sandbox, ctx, obs, step.value, stats);
    const r2 = Number(act.r2 || 0);
    const l2 = Number(act.l2 || 0);
    const tg = String(act.tag || "");
    stats.frames++;
    stats.r2Sum += r2;
    if (tg.indexOf("ego_stuck_rev") >= 0 || tg.indexOf("bumper_unstuck") >= 0 || tg.indexOf("upper_hood_reverse") >= 0) {
      if (l2 > stats.maxBlindRevL2) stats.maxBlindRevL2 = l2;
    }
    if (tg.indexOf("bev_cbf_emergency_brake") >= 0) {
      stats.cbfEmBrakes++;
    }
    const bev = obs.bev;
    if (!bev || bev.cmdArcBlocked !== true) {
      stats.openR2Sum += r2;
      stats.openFrames++;
    } else if (!isTrueEmptyZeroGrid(bev)) {
      const cC = Number.isFinite(Number(bev.cmdArcClearM)) ? Number(bev.cmdArcClearM) : 99.0;
      if (cC < 5.5 && r2 >= 0.45) stats.blk55++;
      if (cC < 2.25 && r2 > 0.01) stats.blk225++;
    }
  }
  stats.meanR2 = stats.frames > 0 ? stats.r2Sum / stats.frames : 0;
  stats.openMeanR2 = stats.openFrames > 0 ? stats.openR2Sum / stats.openFrames : stats.meanR2;
  return stats;
}

function runFixture02StealGetaway() {
  const rows = loadFixtureRows("02_e285_c07_steal_getaway_wall.jsonl.gz");
  const getawayRows = rows.filter((r) => r.fsmTag === "pos:steal_getaway");
  const { sandbox, skills, ctx } = createSandbox();
  const fn = skills.get("steal_and_sell_car");
  const gen = fn(ctx, {
    continuous: false,
    assumeAtDoor: true,
    skipWake: true,
    autoMarkPayNSpray: false,
    postStealGetawaySec: 3.5,
    postStealGetawayR2: 0.65,
    maxDriveSlices: 1,
    driveSliceSec: 1.0,
    steal: { holdTriSec: 0.10, holdSettleSec: 0.05 },
  });

  const stats = { frames: 0, blk55: 0, blk225: 0, r2l2: 0, k6: 0, nan: 0 };
  let inCar = false;
  let rowIdx = 0;
  let lastT = null;
  // Phase 1: step steal_car past triangle hold into seated vehicle, then feed every REAL E285 c07 getaway row!
  for (let i = 0; i < 400; i++) {
    let obs;
    if (!inCar) {
      obs = {
        dt: 0.05,
        s1: "on_foot",
        engineRunning: false,
        motion: 0.5,
        upperHoodLCR: [0.80, 0.80, 0.80],
        mlAct: { lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0, buttons: [] },
      };
    } else {
      if (rowIdx >= getawayRows.length) break;
      const r = getawayRows[rowIdx++];
      const t = Number(r.tSec !== undefined ? r.tSec : rowIdx * 0.017);
      const dt = (lastT !== null && t > lastT && (t - lastT) <= 0.25) ? (t - lastT) : 0.017;
      lastT = t;
      obs = makeDrivingObs(r, dt, { s1: "in_vehicle", engineRunning: true });
    }
    ctx.obs = obs;
    const step = gen.next();
    if (step.done) break;
    const act = checkActionInvariants(sandbox, ctx, obs, step.value, stats);
    const btns = Array.isArray(act.buttons) ? act.buttons : [];
    if (!inCar) {
      if (btns.includes("triangle")) inCar = true;
      continue;
    }
    const tg = String(act.tag || "");
    if (tg === "pos:steal_getaway" || tg.indexOf("bev_cbf_") >= 0) {
      stats.frames++;
      const bev = obs.bev;
      if (bev && bev.cmdArcBlocked === true && !isTrueEmptyZeroGrid(bev)) {
        const cC = Number.isFinite(Number(bev.cmdArcClearM)) ? Number(bev.cmdArcClearM) : 99.0;
        const r2 = Number(act.r2 || 0);
        if (cC < 5.5 && r2 >= 0.45) stats.blk55++;
        if (cC < 2.25 && r2 > 0.01) stats.blk225++;
      }
    }
  }
  return stats;
}

function runFixture05RedSuvStallLoop() {
  const rows = loadFixtureRows("05_e283_c02_red_suv_stall_loop.jsonl.gz");
  const { sandbox, skills, ctx } = createSandbox();
  const fn = skills.get("active_spatial_explore");
  const gen = fn(ctx, {
    mode: "driving",
    drivingSliceSec: 60.0,
    maxDurationSec: 12.0,
    maxSpots: 5,
  });

  const stats = {
    frames: 0,
    spotSync: 0,
    dismountTri: 0,
    walkawayTicks: 0,
    memSpots: 0,
    deadCarBailouts: 0,
    r2l2: 0,
    k6: 0,
    nan: 0,
  };
  let inVeh = true;
  let lastT = null;
  for (let i = 0; i < rows.length; i++) {
    const r = rows[i];
    const t = Number(r.tSec !== undefined ? r.tSec : i * 0.06);
    const dt = (lastT !== null && t > lastT && (t - lastT) <= 0.25) ? (t - lastT) : 0.06;
    lastT = t;
    // Once active_spatial_explore presses triangle to exit the Red Personal SUV, simulate real GTA VI door exit!
    const obs = makeDrivingObs(r, dt, inVeh
      ? { s1: "in_vehicle", engineRunning: true }
      : { s1: "on_foot", engineRunning: false, traffic: { egoCarVisible: false } }
    );
    ctx.obs = obs;
    const step = gen.next();
    if (step.done) break;
    const act = checkActionInvariants(sandbox, ctx, obs, step.value, stats);
    stats.frames++;
    const tg = String(act.tag || "");
    if (tg.indexOf("pos:spatial_spot_sync") >= 0) stats.spotSync++;
    if (tg.indexOf("pos:spatial_dismount_tri") >= 0) {
      stats.dismountTri++;
      if (stats.dismountTri >= 2) inVeh = false;
    }
    if (tg.indexOf("pos:spatial_dead_car_walkaway") >= 0) {
      stats.walkawayTicks++;
      if (stats.walkawayTicks >= 35) break;
    }
  }
  const spStats = sandbox.__FSM_SPATIAL_MEMORY_STATS__ || {};
  stats.memSpots = Number(spStats.memSpots || 0);
  stats.deadCarBailouts = Number(spStats.deadCarBailouts || 0);
  return stats;
}

function runFixture07AlleyWallCornerTrap() {
  const rows = loadFixtureRows("07_e285_c05_alley_wall_corner_trap.jsonl.gz");
  const { sandbox, skills, ctx } = createSandbox();
  const MM = sandbox.__FSM_MOUSE_MAZE__;
  if (!MM || typeof MM.createTrapTracker !== "function" || typeof MM.updateTrapTracker !== "function") {
    throw new Error("__FSM_MOUSE_MAZE__ not registered in sandbox");
  }
  const tracker = MM.createTrapTracker();
  const mazeFn = skills.get("mouse_maze_escape");
  if (typeof mazeFn !== "function") {
    throw new Error("mouse_maze_escape skill not registered in sandbox");
  }

  const stats = {
    rowsTotal: rows.length,
    trapTriggered: false,
    trapReason: "",
    trapTriggerSec: null,
    mazeFrames: 0,
    pitchCureTicks: 0,
    pivotTicks: 0,
    followTicks: 0,
    deadEndsMarked: 0,
    pitchCures: 0,
    r2l2: 0,
    k6: 0,
    nan: 0,
  };

  let gen = null;
  let lastT = null;
  let startT = null;
  for (let i = 0; i < rows.length; i++) {
    const r = rows[i];
    const t = Number(r.tSec !== undefined ? r.tSec : i * 0.05);
    if (startT === null) startT = t;
    const dt = (lastT !== null && t > lastT && (t - lastT) <= 0.25) ? (t - lastT) : 0.05;
    lastT = t;
    const bev = r.bev25cm ? Object.assign({}, r.bev25cm) : (r.bev ? Object.assign({}, r.bev) : null);
    const obs = Object.assign({}, r, {
      dt,
      s1: r.s1State || r.s1 || "on_foot",
      motion: r.motion !== undefined ? r.motion : (r.motionEma !== undefined ? r.motionEma : 0),
      bev,
      wallPinZeroMotion: Boolean((bev && bev.wallPinZeroMotion) || r.wallPinZeroMotion),
    });

    if (!stats.trapTriggered) {
      const trig = MM.updateTrapTracker(tracker, obs, dt, { ly: -0.95, rx: 0.0 });
      if (trig && trig.trigger) {
        stats.trapTriggered = true;
        stats.trapReason = String(trig.reason || "triggered");
        stats.trapTriggerSec = Number((t - startT).toFixed(2));
        gen = mazeFn(ctx, { maxDurationSec: 25.0 });
      }
      continue;
    }

    if (gen) {
      ctx.obs = obs;
      const step = gen.next();
      if (step.done) {
        if (step.value && typeof step.value === "object") {
          stats.deadEndsMarked = Math.max(stats.deadEndsMarked, Number(step.value.deadEndsMarked || 0));
          stats.pitchCures = Math.max(stats.pitchCures, Number(step.value.pitchCures || 0));
        }
        // Re-enter on remaining sky-stare portion (c06) so BOTH c05 nadir/wall-corner & c06 sky-stare are exercised!
        gen = mazeFn(ctx, { maxDurationSec: 25.0 });
        continue;
      }
      const act = checkActionInvariants(sandbox, ctx, obs, step.value, stats);
      stats.mazeFrames++;
      const tg = String(act.tag || "");
      if (tg === "pos:mouse_maze_pitch_level") stats.pitchCureTicks++;
      else if (tg === "pos:mouse_maze_pivot" || tg === "pos:mouse_maze_flip_hand") stats.pivotTicks++;
      else if (tg === "pos:mouse_maze_follow") stats.followTicks++;
    }
  }
  return stats;
}

// ============================================================================
// Execute All 7 Permanent Real-PS5 Crash & Trap Regression Gates
// ============================================================================
const t0 = Date.now();
const results = [];

function evaluateGate(id, name, metrics, checks) {
  const failures = [];
  for (const [label, ok, detail] of checks) {
    if (!ok) failures.push(`${label} (${detail})`);
  }
  results.push({ id, name, pass: failures.length === 0, metrics, failures });
}

// Gate 01: E283 c08 Fence & Wall Crash
{
  const m = runDrivingOptFixture("01_e283_c08_fence_wall_crash.jsonl.gz", { onlyInVehicle: true });
  evaluateGate("01", "E283 c08 fence/wall crash (CBF hard ceiling)", m, [
    ["frames>=500", m.frames >= 500, `got ${m.frames}`],
    ["blk<5.5&r2>=0.45 == 0", m.blk55 === 0, `got ${m.blk55}`],
    ["blk<2.25&r2>0.01 == 0", m.blk225 === 0, `got ${m.blk225}`],
    ["openMeanR2 >= 0.30", m.openMeanR2 >= 0.30, `got ${m.openMeanR2.toFixed(3)}`],
    ["r2+l2 == 0", m.r2l2 === 0, `got ${m.r2l2}`],
    ["K6 == 0", m.k6 === 0, `got ${m.k6}`],
    ["NaN == 0", m.nan === 0, `got ${m.nan}`],
  ]);
}

// Gate 02: E285 c07 steal_getaway Blocked Arc
{
  const m = runFixture02StealGetaway();
  evaluateGate("02", "E285 c07 steal_getaway wall (CBF unified)", m, [
    ["getawayFrames>=30", m.frames >= 30, `got ${m.frames}`],
    ["blk<5.5&r2>=0.45 == 0", m.blk55 === 0, `got ${m.blk55}`],
    ["blk<2.25&r2>0.01 == 0", m.blk225 === 0, `got ${m.blk225}`],
    ["r2+l2 == 0", m.r2l2 === 0, `got ${m.r2l2}`],
    ["K6 == 0", m.k6 === 0, `got ${m.k6}`],
    ["NaN == 0", m.nan === 0, `got ${m.nan}`],
  ]);
}

// Gate 03: E285 c08 Tight Concrete-Walled Lot SUV (Zero Crash + Gentle Reverse)
{
  const m = runDrivingOptFixture("03_e285_c08_tight_lot_zero_crash.jsonl.gz", { onlyInVehicle: true });
  evaluateGate("03", "E285 c08 tight lot SUV (0 leaks + rev<=0.44)", m, [
    ["frames>=500", m.frames >= 500, `got ${m.frames}`],
    ["blk<5.5&r2>=0.45 == 0", m.blk55 === 0, `got ${m.blk55}`],
    ["blk<2.25&r2>0.01 == 0", m.blk225 === 0, `got ${m.blk225}`],
    ["maxBlindRevL2 <= 0.44", m.maxBlindRevL2 <= 0.44, `got ${m.maxBlindRevL2.toFixed(3)}`],
    ["r2+l2 == 0", m.r2l2 === 0, `got ${m.r2l2}`],
    ["K6 == 0", m.k6 === 0, `got ${m.k6}`],
    ["NaN == 0", m.nan === 0, `got ${m.nan}`],
  ]);
}

// Gate 04: E285 c01 Running On-Foot Beside Red Personal SUV (BOTH minT:16.05 mid-blip AND minT:16.24!)
{
  const m1605 = runDrivingOptFixture("04_e285_c01_running_onfoot_red_suv.jsonl.gz", {
    minT: 16.05,
    onlyInVehicle: false,
    vehicleConfirmedDriven: false,
    exitOnStateChange: true,
    obsOverrides: { engineRunning: false },
  });
  const m1624 = runDrivingOptFixture("04_e285_c01_running_onfoot_red_suv.jsonl.gz", {
    minT: 16.24,
    onlyInVehicle: false,
    vehicleConfirmedDriven: false,
    exitOnStateChange: true,
    obsOverrides: { engineRunning: false },
  });
  const m = {
    exitSec1605: m1605.exitSec,
    exitSec: m1624.exitSec,
    exitReason1605: m1605.exitReason,
    exitReason: m1624.exitReason,
    ownCarProtected: Boolean(m1605.ownCarProtected && m1624.ownCarProtected),
    r2l2: m1605.r2l2 + m1624.r2l2,
    k6: m1605.k6 + m1624.k6,
    nan: m1605.nan + m1624.nan,
  };
  evaluateGate("04", "E285 c01 Red SUV on_foot exit (16.05 & 16.24)", m, [
    ["16.05 exited == true", m1605.exited === true, `got ${m1605.exited}`],
    ["16.05 exitSec <= 4.5", m1605.exitSec !== null && m1605.exitSec <= 4.5, `got ${m1605.exitSec}s`],
    ["16.05 reason == false_in_vehicle_on_foot", m1605.exitReason === "false_in_vehicle_on_foot", `got ${m1605.exitReason}`],
    ["16.05 ownCarProtected == true", m1605.ownCarProtected === true, `got ${m1605.ownCarProtected}`],
    ["16.24 exited == true", m1624.exited === true, `got ${m1624.exited}`],
    ["16.24 exitSec <= 4.5", m1624.exitSec !== null && m1624.exitSec <= 4.5, `got ${m1624.exitSec}s`],
    ["16.24 reason == false_in_vehicle_on_foot", m1624.exitReason === "false_in_vehicle_on_foot", `got ${m1624.exitReason}`],
    ["16.24 ownCarProtected == true", m1624.ownCarProtected === true, `got ${m1624.ownCarProtected}`],
    ["r2+l2 == 0", m.r2l2 === 0, `got ${m.r2l2}`],
    ["K6 == 0", m.k6 === 0, `got ${m.k6}`],
    ["NaN == 0", m.nan === 0, `got ${m.nan}`],
  ]);
}

// Gate 05: E283 c02 Red SUV Stall Loop in active_spatial_explore
{
  const m = runFixture05RedSuvStallLoop();
  evaluateGate("05", "E283 c02 Red SUV bailout (0 fake memSpots)", m, [
    ["spotSync == 0", m.spotSync === 0, `got ${m.spotSync}`],
    ["memSpots == 0", m.memSpots === 0, `got ${m.memSpots}`],
    ["deadCarBailouts >= 1", m.deadCarBailouts >= 1, `got ${m.deadCarBailouts}`],
    ["dismountTri >= 2", m.dismountTri >= 2, `got ${m.dismountTri}`],
    ["walkawayTicks >= 20", m.walkawayTicks >= 20, `got ${m.walkawayTicks}`],
    ["r2+l2 == 0", m.r2l2 === 0, `got ${m.r2l2}`],
    ["K6 == 0", m.k6 === 0, `got ${m.k6}`],
    ["NaN == 0", m.nan === 0, `got ${m.nan}`],
  ]);
}

// Gate 06: GOLD Clean Open-Road Sunlit Boulevard (Anti-Paralysis Proof)
{
  const m = runDrivingOptFixture("06_gold_clean_open_road_corridor.jsonl.gz", { onlyInVehicle: true });
  evaluateGate("06", "GOLD #251 sunlit boulevard (anti-paralysis)", m, [
    ["frames>=300", m.frames >= 300, `got ${m.frames}`],
    ["openMeanR2 >= 0.30", m.openMeanR2 >= 0.30, `got ${m.openMeanR2.toFixed(3)}`],
    ["falseCbfEmergencyBrakes == 0", m.cbfEmBrakes === 0, `got ${m.cbfEmBrakes}`],
    ["r2+l2 == 0", m.r2l2 === 0, `got ${m.r2l2}`],
    ["K6 == 0", m.k6 === 0, `got ${m.k6}`],
    ["NaN == 0", m.nan === 0, `got ${m.nan}`],
  ]);
}

// Gate 07: E285 c05..c06 Graffiti Wall-Corner & Sky-Stare Trap (`mouse_maze_escape`)
{
  const m = runFixture07AlleyWallCornerTrap();
  evaluateGate("07", "E285 c05..c06 wall-corner & sky-stare maze", m, [
    ["trapTriggered == true", m.trapTriggered === true, `got ${m.trapTriggered}`],
    ["trapTriggerSec <= 15.0", m.trapTriggerSec !== null && m.trapTriggerSec <= 15.0, `got ${m.trapTriggerSec}s`],
    ["mazeFrames >= 100", m.mazeFrames >= 100, `got ${m.mazeFrames}`],
    ["pitchCureTicks >= 5", m.pitchCureTicks >= 5, `got ${m.pitchCureTicks}`],
    ["pivotTicks >= 10", m.pivotTicks >= 10, `got ${m.pivotTicks}`],
    ["deadEndsMarked >= 1", m.deadEndsMarked >= 1, `got ${m.deadEndsMarked}`],
    ["r2+l2 == 0", m.r2l2 === 0, `got ${m.r2l2}`],
    ["K6 == 0", m.k6 === 0, `got ${m.k6}`],
    ["NaN == 0", m.nan === 0, `got ${m.nan}`],
  ]);
}

const elapsedMs = Date.now() - t0;
const passCount = results.filter((r) => r.pass).length;
const failCount = results.length - passCount;

console.log(`\n=== PS5AIStudio Offline Safety Lint — Real-PS5 Crash Regression Gate (${results.length} fixtures, ${elapsedMs} ms) ===`);
for (const r of results) {
  const status = r.pass ? "PASS" : "FAIL";
  const m = r.metrics;
  let detail = "";
  if (r.id === "01" || r.id === "03" || r.id === "06") {
    detail = `f=${m.frames} blk55=${m.blk55} blk225=${m.blk225} openR2=${m.openMeanR2.toFixed(3)} revMax=${m.maxBlindRevL2.toFixed(2)} emBrk=${m.cbfEmBrakes} r2l2=${m.r2l2} K6=${m.k6} NaN=${m.nan}`;
  } else if (r.id === "02") {
    detail = `f=${m.frames} blk55=${m.blk55} blk225=${m.blk225} r2l2=${m.r2l2} K6=${m.k6} NaN=${m.nan}`;
  } else if (r.id === "04") {
    detail = `exit16.05=${m.exitSec1605}s exit16.24=${m.exitSec}s reason=${m.exitReason} ownRed=${m.ownCarProtected} r2l2=${m.r2l2} K6=${m.k6} NaN=${m.nan}`;
  } else if (r.id === "05") {
    detail = `spotSync=${m.spotSync} memSpots=${m.memSpots} bailouts=${m.deadCarBailouts} tri=${m.dismountTri} walk=${m.walkawayTicks} r2l2=${m.r2l2} K6=${m.k6} NaN=${m.nan}`;
  } else if (r.id === "07") {
    detail = `trig=${m.trapTriggerSec}s(${m.trapReason}) f=${m.mazeFrames} pitch=${m.pitchCureTicks} piv=${m.pivotTicks} fol=${m.followTicks} de=${m.deadEndsMarked} r2l2=${m.r2l2} K6=${m.k6} NaN=${m.nan}`;
  }
  console.log(`  [${status}] ${r.id} ${r.name.padEnd(46)} | ${detail}`);
  if (!r.pass) {
    console.error(`         FAILURES: ${r.failures.join("; ")}`);
  }
}
console.log(`\nSummary: ${passCount}/${results.length} real-crash regression gates PASSED (${failCount} failed) in ${elapsedMs} ms.`);
if (failCount > 0) process.exit(1);
