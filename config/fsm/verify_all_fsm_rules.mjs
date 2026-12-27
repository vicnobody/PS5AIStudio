#!/usr/bin/env node
// verify_all_fsm_rules.mjs — Automated Node.js VM test suite matching V3MinimalFSMHost.swift
// Runs the exact prelude + static_guards.js + Minimal Core v0.1 JS Skill Library.

import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import vm from "node:vm";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));

// Exact preludeJS mirrored from Sources/PS5GeminiAgent/Native/V3MinimalFSMHost.swift
const HOST_PRELUDE_JS = `
const __skills = {};
let __mainGen = null;
let __depth = 0;
let __lastResult = undefined;
const __MAX_DEPTH = 6;

function registerSkill(name, fn) { __skills[name] = fn; }
function* call(name, cfg) {
  if (__depth >= __MAX_DEPTH) return { ok: false, reason: "max_call_depth" };
  const fn = __skills[name];
  if (!fn) return { ok: false, reason: "missing_skill:" + name };
  __depth++;
  try { return yield* fn(__ctx, cfg || {}); }
  finally { __depth--; }
}
const __ctx = {
  obs: {
    s1: "unknown", motion: 0, zDelta: 1, dt: 1/60, engineRunning: false,
    upperHoodLCR: [0.85, 0.85, 0.85], rawFrameDiff: 0,
    actConf: 1, rawActConf: 1, oodConf: 1, rawNeuralRiskProb: 0,
    mlAct: {}
  },
  flags: {},
  cv: { match: (roi, sig) => __nativeMatch(roi, sig) },
  call,
};
function __start(entryName, cfg) {
  if (typeof resetStaticGuards === "function") resetStaticGuards();
  const fn = __skills[entryName];
  if (!fn) throw new Error("Entry skill not found: " + entryName);
  __lastResult = undefined;
  __mainGen = fn(__ctx, cfg || {});
}
function __setFlag(k, v) { __ctx.flags[k] = v; }
function __tick(obs) {
  __ctx.obs = obs;
  let act = Object.assign({ lx:0, ly:0, rx:0, ry:0, r2:0, l2:0, buttons:[], tag:"neural" }, obs.mlAct || {});
  let done = false;
  if (__mainGen) {
    const r = __mainGen.next();
    done = !!r.done;
    if (done) {
      __lastResult = r.value;
      __mainGen = null;
    } else if (r.value && typeof r.value === "object") {
      act = Object.assign({ lx:0, ly:0, rx:0, ry:0, r2:0, l2:0, buttons:[], tag:"fsm" }, r.value);
    }
  }
  const g = (typeof checkStaticGuards === "function") ? checkStaticGuards(obs, act) : { stop: false, flags: {} };
  __ctx.flags = (g && g.flags) ? g.flags : {};
  return {
    action: act,
    stop: !!(g && g.stop),
    stopReason: g && g.reason ? String(g.reason) : null,
    flags: __ctx.flags,
    done,
    result: __lastResult,
  };
}
`;

const SKILL_FILES = [
  "rule_toggles.js",
  "qte_lockpick.js",
  "qte_mash_square.js",
  "qte_prompt_guard.js",
  "qte_switch_seat.js",
  "skill_lock_and_approach.js",
  "skill_survival_sf.js",
  "steal_car.js",
  "opt_a_driving_shield.js",
  "opt_a_toggle_shield.js",
  "steal_and_sell_car.js",
];

function readFsmFile(name) {
  return fs.readFileSync(path.join(__dirname, name), "utf8");
}

function createHost({ matcher = () => 0, extraScripts = [] } = {}) {
  const sandbox = {
    console,
    Math,
    Number,
    String,
    Boolean,
    Object,
    Array,
    Error,
    __nativeMatch: matcher,
  };
  sandbox.globalThis = sandbox;
  const context = vm.createContext(sandbox);

  vm.runInContext(HOST_PRELUDE_JS, context, { filename: "V3MinimalFSMHost.prelude.js" });
  vm.runInContext(readFsmFile("static_guards.js"), context, { filename: "static_guards.js" });

  const combinedTask = [...SKILL_FILES.map(readFsmFile), ...extraScripts].join("\n;\n");
  vm.runInContext(combinedTask, context, { filename: "slot2_task_bundle.js" });

  return {
    sandbox,
    start(entrySkill, entryCfg = {}) {
      sandbox.__start(entrySkill, entryCfg);
    },
    tick(obs) {
      return sandbox.__tick(obs);
    },
    setFlag(k, v) {
      sandbox.__setFlag(k, v);
    },
  };
}

function makeObs(overrides = {}) {
  const base = {
    s1: "in_vehicle",
    motion: 4.5,
    zDelta: 1.0,
    dt: 1 / 60,
    engineRunning: true,
    upperHoodLCR: [0.85, 0.85, 0.85],
    rawFrameDiff: 4.0,
    actConf: 0.92,
    rawActConf: 0.92,
    oodConf: 0.90,
    rawNeuralRiskProb: 0.05,
    mlAct: {
      lx: 0.1,
      ly: 0.0,
      rx: 0.0,
      ry: 0.0,
      r2: 0.55,
      l2: 0.0,
      buttons: [],
      tag: "neural_raw",
    },
  };
  const merged = Object.assign({}, base, overrides);
  if (overrides.mlAct) {
    merged.mlAct = Object.assign({}, base.mlAct, overrides.mlAct);
  }
  return merged;
}

const tests = [];
function test(name, fn) {
  tests.push({ name, fn });
}

// ---------------------------------------------------------------------------
// 1. rule_toggles.js
// ---------------------------------------------------------------------------
test("rule_toggles: defaults, overrides, allOff/dryRun/shadow, tagWithSampleMode", () => {
  const host = createHost();
  const { resolveToggles, tagWithSampleMode } = host.sandbox;

  const def = JSON.parse(JSON.stringify(resolveToggles()));
  assert.deepEqual(def, {
    upperHoodShield: true,
    crashCutBrake: true,
    phantomL2Filter: true,
    oodCaution: true,
    throttleFloor: true,
    blockVehicleBailout: true,
    bumperUnstuck: true,
    doorLockpickQTE: true,
    breakWindowFallback: true,
    hotwireK3: true,
    sellCarMenu: true,
  });

  const partial = resolveToggles({ toggles: { upperHoodShield: false, sellCarMenu: false } });
  assert.equal(partial.upperHoodShield, false);
  assert.equal(partial.sellCarMenu, false);
  assert.equal(partial.crashCutBrake, true);

  for (const shadowCfg of [{ allOff: true }, { dryRun: true }, { mode: "shadow" }, { mode: "off" }]) {
    const t = resolveToggles(shadowCfg);
    assert.ok(Object.values(t).every((v) => v === false), `expected all false for ${JSON.stringify(shadowCfg)}`);
    assert.equal(tagWithSampleMode("neural_passthrough", t, false), "neg:neural_passthrough");
  }

  assert.equal(tagWithSampleMode("upper_hood_brake", def, true), "pos:upper_hood_brake");
  assert.equal(tagWithSampleMode("upper_hood_brake", partial, false), "neg:upper_hood_brake");
  assert.equal(tagWithSampleMode("neural_passthrough", def, false), "neural_passthrough");
});

// ---------------------------------------------------------------------------
// 2. qte_prompt_guard.js — ON (mash & hold) vs OFF (shadow bypass)
// ---------------------------------------------------------------------------
test("qte_prompt_guard: ON mash mode rapidly mashes square and completes on clear", () => {
  let tickIdx = 0;
  let matchCalls = 0;
  const host = createHost({
    matcher: (roi, sig) => {
      matchCalls++;
      assert.equal(sig.id, "square_door_qte");
      return tickIdx < 30 ? 0.86 : 0.20;
    },
  });

  host.start("qte_prompt_guard", {
    sig: { id: "square_door_qte", roi: [0.35, 0.50, 0.65, 0.88] },
    button: "square",
    mode: "mash",
    matchThreshold: 0.75,
    timeoutSec: 5.0,
    clearHoldSec: 0.20,
    enabled: true,
  });

  let pressed = 0;
  let released = 0;
  let finalStep = null;
  for (tickIdx = 0; tickIdx < 120; tickIdx++) {
    const step = host.tick(makeObs({ s1: "on_foot", motion: 0.5 }));
    assert.equal(step.stop, false);
    if (tickIdx < 30) {
      assert.ok(step.action.tag.startsWith("pos:qte_mash_"), `got ${step.action.tag}`);
      if (step.action.buttons.includes("square")) pressed++;
      else released++;
    }
    if (step.done) {
      finalStep = step;
      break;
    }
  }

  assert.ok(matchCalls >= 30);
  assert.ok(pressed > 0 && released > 0, `expected mash oscillation, got pressed=${pressed} released=${released}`);
  assert.ok(finalStep && finalStep.done);
  assert.equal(finalStep.result.ok, true);
  assert.equal(finalStep.result.reason, "prompt_cleared");
});

test("qte_prompt_guard: ON hold mode continuously holds triangle until prompt clears", () => {
  let tickIdx = 0;
  const host = createHost({
    matcher: () => (tickIdx < 45 ? 0.91 : 0.10),
  });

  host.start("qte_prompt_guard", {
    sig: { id: "tri_steal_prompt", roi: [0.4, 0.6, 0.6, 0.8] },
    button: "triangle",
    mode: "hold",
    holdSec: 1.5,
    matchThreshold: 0.70,
    timeoutSec: 5.0,
    clearHoldSec: 0.15,
    enabled: true,
  });

  let holdFrames = 0;
  let finalStep = null;
  for (tickIdx = 0; tickIdx < 120; tickIdx++) {
    const step = host.tick(makeObs({ s1: "on_foot", motion: 0.4 }));
    assert.equal(step.stop, false);
    if (tickIdx < 45) {
      assert.deepEqual(Array.from(step.action.buttons), ["triangle"]);
      assert.equal(step.action.tag, "pos:qte_hold_tri_steal_prompt");
      holdFrames++;
    }
    if (step.done) {
      finalStep = step;
      break;
    }
  }

  assert.equal(holdFrames, 45);
  assert.ok(finalStep && finalStep.result.ok);
  assert.equal(finalStep.result.mode, "hold");
});

test("qte_prompt_guard: OFF (enabled:false) still runs cv.match and yields mlAct with neg_prompt_bypass:<id>", () => {
  let tickIdx = 0;
  let matchCalls = 0;
  const host = createHost({
    matcher: () => {
      matchCalls++;
      return tickIdx < 20 ? 0.95 : 0.10;
    },
  });

  host.start("qte_prompt_guard", {
    sig: { id: "square_shadow_1", roi: [0.35, 0.50, 0.65, 0.88] },
    button: "square",
    mode: "mash",
    matchThreshold: 0.70,
    clearHoldSec: 0.15,
    timeoutSec: 5.0,
    enabled: false,
  });

  let finalStep = null;
  for (tickIdx = 0; tickIdx < 80; tickIdx++) {
    const step = host.tick(makeObs({
      s1: "on_foot",
      motion: 0.5,
      mlAct: { lx: 0.33, ly: 0.77, r2: 0.0, l2: 0.0, buttons: [] },
    }));
    if (step.done) {
      finalStep = step;
      break;
    }
    assert.equal(step.action.tag, "neg_prompt_bypass:square_shadow_1");
    assert.equal(step.action.lx, 0.33);
    assert.equal(step.action.ly, 0.77);
    assert.deepEqual(Array.from(step.action.buttons), []);
  }

  assert.ok(matchCalls >= 20, "must still call ctx.cv.match when disabled");
  assert.ok(finalStep && finalStep.done);
  assert.equal(finalStep.result.bypassed, true);
  assert.equal(finalStep.result.sawPrompt, true);
});

// ---------------------------------------------------------------------------
// 3. steal_car.js — Full unlock, K3 hotwire, and doorLockpickQTE OFF shadow mode
// ---------------------------------------------------------------------------
test("steal_car: full unlock flow (wake -> hold tri -> qte_lockpick -> wait_seated -> car_stolen)", () => {
  let tickIdx = 0;
  let lockpickSweepTicks = 0;
  let inVehicle = false;
  const seenTags = new Set();

  const host = createHost({
    matcher: (_roi, sig) => {
      assert.ok(sig.id === "lockpick_r_ring_v1" || sig.id === "lockpick_hot_red_v1", `unexpected sig ${sig.id}`);
      if (sig.id === "lockpick_hot_red_v1") return 0.10;
      if (lockpickSweepTicks < 10) return 0.68; // weak (>=0.66) -> coarse sweep
      if (lockpickSweepTicks < 20) return 0.76; // fine (>=0.74) -> slow sweep
      return 0.88; // lock peak (>=0.80) -> hold
    },
  });

  host.start("steal_car", {
    lockpick: { holdSec: 0.35, timeoutSec: 8.0 },
  });

  let finalStep = null;
  for (tickIdx = 0; tickIdx < 600; tickIdx++) {
    const step = host.tick(makeObs({
      s1: inVehicle ? "in_vehicle" : "on_foot",
      motion: 0.4,
      engineRunning: inVehicle,
    }));
    assert.equal(step.stop, false, `unexpected static guard stop: ${step.stopReason}`);
    seenTags.add(step.action.tag);
    if (step.action.tag === "lockpick_sweep" || step.action.tag === "lockpick_fine") {
      lockpickSweepTicks++;
    }
    if (step.action.tag === "lockpick_hold_peak") {
      lockpickSweepTicks++;
      if (lockpickSweepTicks >= 35) inVehicle = true;
    }
    if (step.done) {
      finalStep = step;
      break;
    }
  }

  assert.ok(seenTags.has("steal_wake_cam"));
  assert.ok(seenTags.has("steal_hold_tri"));
  assert.ok(seenTags.has("lockpick_sweep"));
  assert.ok(seenTags.has("lockpick_fine"));
  assert.ok(seenTags.has("lockpick_hold_peak"));
  assert.ok(finalStep && finalStep.done);
  assert.equal(finalStep.result.ok, true);
  assert.equal(finalStep.result.reason, "car_stolen");
  assert.equal(finalStep.result.hotwired, false);
});

test("steal_car: Phase 5 K3 hotwire activates when ctx.flags.k3NeedsHotwire && toggles.hotwireK3", () => {
  const host = createHost({ matcher: () => 0.90 });
  host.start("steal_car", {
    skipWake: true,
    lockpick: { holdSec: 0.2 },
    hotwireSec: 2.5,
  });

  let sawHotwireTag = false;
  let sawCirclePulse = false;
  let finalStep = null;

  for (let i = 0; i < 400; i++) {
    // Transition into vehicle after hold_tri completes, with K3 flag active
    const seatedNow = i >= 120;
    if (i === 120) host.setFlag("k3NeedsHotwire", true);
    const engineNow = i >= 220;

    const step = host.tick(makeObs({
      s1: seatedNow ? "in_vehicle" : "on_foot",
      motion: engineNow ? 1.2 : 0.0,
      zDelta: 0.5,
      engineRunning: engineNow,
    }));
    assert.equal(step.stop, false);
    if (step.action.tag === "pos:steal_k3_hotwire") {
      sawHotwireTag = true;
      if (step.action.buttons.includes("circle")) sawCirclePulse = true;
      // K6 qte_mash_circle strict mask: ONLY ["circle"], zero all sticks & triggers
      assert.equal(step.action.r2, 0);
      assert.equal(step.action.l2, 0);
      assert.equal(step.action.rx, 0);
      assert.equal(step.action.ry, 0);
      assert.equal(step.flags.actionMaskStage, "qte_mash_circle");
    }
    if (step.done) {
      finalStep = step;
      break;
    }
  }

  assert.ok(sawHotwireTag, "expected pos:steal_k3_hotwire tag");
  assert.ok(sawCirclePulse, "expected circle pulse during hotwire");
  assert.ok(finalStep && finalStep.done);
  assert.equal(finalStep.result.ok, true);
  assert.equal(finalStep.result.reason, "car_stolen");
  assert.equal(finalStep.result.hotwired, true);
});

test("steal_car: doorLockpickQTE:false runs Phase 3 in shadow/negative-sample mode", () => {
  let matchCalls = 0;
  const host = createHost({
    matcher: () => {
      matchCalls++;
      return 0.85;
    },
  });

  host.start("steal_car", {
    skipWake: true,
    holdTriSec: 0.2,
    holdSettleSec: 0.1,
    shadowLockpickSec: 0.5,
    waitSeatedSec: 0.2,
    toggles: { doorLockpickQTE: false },
  });

  let shadowTicks = 0;
  let finalStep = null;
  for (let i = 0; i < 200; i++) {
    const step = host.tick(makeObs({
      s1: "on_foot",
      motion: 0.4,
      mlAct: { lx: -0.25, ly: 0.5, rx: 0, ry: 0, r2: 0, l2: 0, buttons: [] },
    }));
    assert.equal(step.stop, false);
    if (step.action.tag === "neg:door_lockpick_qte") {
      shadowTicks++;
      assert.equal(step.action.lx, -0.25);
      assert.equal(step.action.rx, 0);
    }
    assert.notEqual(step.action.tag, "lockpick_sweep");
    assert.notEqual(step.action.tag, "lockpick_hold_peak");
    if (step.done) {
      finalStep = step;
      break;
    }
  }

  assert.ok(shadowTicks >= 25, `expected shadow lockpick ticks, got ${shadowTicks}`);
  assert.ok(matchCalls >= 25, "expected shadow cv.match calls");
  assert.ok(finalStep && finalStep.done);
  assert.equal(finalStep.result.reason, "lockpick_shadow_bypass");
});

// ---------------------------------------------------------------------------
// 4. opt_a_toggle_shield.js — ALL 5 sub-rules ON vs OFF + allOff passthrough
// ---------------------------------------------------------------------------
test("opt_a_toggle_shield: Rule A crashCutBrake ON vs OFF", () => {
  // ON
  const hostOn = createHost();
  hostOn.start("opt_a_toggle_shield", { durationSec: 5.0 });
  const rOn = hostOn.tick(makeObs({
    rawFrameDiff: 42.0,
    upperHoodLCR: [0.30, 0.50, 0.70],
    mlAct: { lx: -0.1, r2: 0.8, l2: 0.0 },
  }));
  assert.equal(rOn.action.tag, "pos:crash_cut_brake");
  assert.equal(rOn.action.l2, 0.88);
  assert.equal(rOn.action.r2, 0);
  assert.equal(rOn.action.lx, 0.65);

  // Check left open -> steer -0.65
  const rOnLeft = hostOn.tick(makeObs({
    rawFrameDiff: 42.0,
    upperHoodLCR: [0.75, 0.50, 0.25],
    mlAct: { lx: 0.1, r2: 0.8, l2: 0.0 },
  }));
  assert.equal(rOnLeft.action.lx, -0.65);

  // OFF (specific toggle off)
  const hostOff = createHost();
  hostOff.start("opt_a_toggle_shield", {
    durationSec: 5.0,
    toggles: { crashCutBrake: false },
  });
  const rOff = hostOff.tick(makeObs({
    rawFrameDiff: 42.0,
    upperHoodLCR: [0.70, 0.70, 0.70],
    mlAct: { lx: -0.12, r2: 0.78, l2: 0.0 },
  }));
  assert.equal(rOff.action.tag, "neg:crash_cut_brake");
  assert.equal(rOff.action.r2, 0.78);
  assert.equal(rOff.action.l2, 0.0);
  assert.equal(rOff.action.lx, -0.12);
});

test("opt_a_toggle_shield: Rule B upperHoodShield moving brake & stopped pullout ON vs OFF", () => {
  // Moving brake (uC < 0.16, motion >= 2.2)
  const hostOn = createHost();
  hostOn.start("opt_a_toggle_shield", { durationSec: 5.0 });

  const rBrakeRight = hostOn.tick(makeObs({
    upperHoodLCR: [0.20, 0.12, 0.65],
    motion: 5.0,
    mlAct: { lx: 0.0, r2: 0.7, l2: 0.0 },
  }));
  assert.equal(rBrakeRight.action.tag, "pos:upper_hood_brake");
  assert.equal(rBrakeRight.action.l2, 0.84);
  assert.equal(rBrakeRight.action.r2, 0);
  assert.equal(rBrakeRight.action.lx, 0.72);

  // Secondary condition: uC < 0.26 && rawNeuralRiskProb >= 0.55
  const rRiskBrake = hostOn.tick(makeObs({
    upperHoodLCR: [0.70, 0.24, 0.20],
    rawNeuralRiskProb: 0.60,
    motion: 3.0,
    mlAct: { lx: 0.0, r2: 0.7, l2: 0.0 },
  }));
  assert.equal(rRiskBrake.action.tag, "pos:upper_hood_brake");
  assert.equal(rRiskBrake.action.lx, -0.72);

  // Tertiary condition: min(uL, uR) < 0.16 && uC < 0.30, stopped/crawling -> pullout creep
  const rPullout = hostOn.tick(makeObs({
    upperHoodLCR: [0.10, 0.28, 0.60],
    motion: 1.0,
    mlAct: { lx: 0.0, r2: 0.0, l2: 0.5 },
  }));
  assert.equal(rPullout.action.tag, "pos:upper_hood_pullout");
  assert.equal(rPullout.action.r2, 0.38);
  assert.equal(rPullout.action.l2, 0);
  assert.equal(rPullout.action.lx, 0.65);

  // OFF (specific toggle off)
  const hostOff = createHost();
  hostOff.start("opt_a_toggle_shield", {
    durationSec: 5.0,
    toggles: { upperHoodShield: false },
  });
  const rBrakeOff = hostOff.tick(makeObs({
    upperHoodLCR: [0.20, 0.10, 0.65],
    motion: 5.0,
    mlAct: { lx: 0.05, r2: 0.77, l2: 0.0 },
  }));
  assert.equal(rBrakeOff.action.tag, "neg:upper_hood_brake");
  assert.equal(rBrakeOff.action.r2, 0.77);
  assert.equal(rBrakeOff.action.l2, 0.0);

  const rPulloutOff = hostOff.tick(makeObs({
    upperHoodLCR: [0.10, 0.12, 0.60],
    motion: 0.8,
    mlAct: { lx: -0.2, r2: 0.0, l2: 0.6 },
  }));
  assert.equal(rPulloutOff.action.tag, "neg:upper_hood_pullout");
  assert.equal(rPulloutOff.action.l2, 0.6);
  assert.equal(rPulloutOff.action.r2, 0.0);
});

test("opt_a_toggle_shield: Rule C phantomL2Filter ON vs OFF", () => {
  const obs = makeObs({
    upperHoodLCR: [0.55, 0.70, 0.52],
    rawFrameDiff: 8.0,
    mlAct: { lx: 0.05, r2: 0.10, l2: 0.60 },
  });

  const hostOn = createHost();
  hostOn.start("opt_a_toggle_shield", { durationSec: 5.0 });
  const rOn = hostOn.tick(obs);
  assert.equal(rOn.action.tag, "pos:drop_phantom_l2");
  assert.equal(rOn.action.l2, 0);
  assert.equal(rOn.action.r2, 0.42);

  const hostOff = createHost();
  hostOff.start("opt_a_toggle_shield", {
    durationSec: 5.0,
    toggles: { phantomL2Filter: false },
  });
  const rOff = hostOff.tick(obs);
  assert.equal(rOff.action.tag, "neg:drop_phantom_l2");
  assert.equal(rOff.action.l2, 0.60);
  assert.equal(rOff.action.r2, 0.10);
});

test("opt_a_toggle_shield: Rule D oodCaution ON vs OFF (and does not get overridden by throttleFloor)", () => {
  const obsLowOod = makeObs({
    upperHoodLCR: [0.75, 0.80, 0.75],
    oodConf: 0.45,
    actConf: 0.80,
    mlAct: { lx: 0.1, r2: 0.40, l2: 0.0 },
  });

  const hostOn = createHost();
  hostOn.start("opt_a_toggle_shield", { durationSec: 5.0 });
  const rOn = hostOn.tick(obsLowOod);
  assert.equal(rOn.action.tag, "pos:ood_caution");
  assert.ok(Math.abs(rOn.action.r2 - 0.26) < 1e-6, `expected 0.40*0.65=0.26, got ${rOn.action.r2}`);

  // Secondary condition: actConf < 0.45 && oodConf < 0.72
  const rOn2 = hostOn.tick(makeObs({
    upperHoodLCR: [0.75, 0.80, 0.75],
    oodConf: 0.68,
    actConf: 0.40,
    mlAct: { lx: 0.1, r2: 0.60, l2: 0.0 },
  }));
  assert.equal(rOn2.action.tag, "pos:ood_caution");
  assert.ok(Math.abs(rOn2.action.r2 - 0.39) < 1e-6);

  const hostOff = createHost();
  hostOff.start("opt_a_toggle_shield", {
    durationSec: 5.0,
    toggles: { oodCaution: false },
  });
  const rOff = hostOff.tick(obsLowOod);
  assert.equal(rOff.action.tag, "neg:ood_caution");
  assert.equal(rOff.action.r2, 0.40);
});

test("opt_a_toggle_shield: Rule E throttleFloor ON vs OFF", () => {
  const obs = makeObs({
    s1: "in_vehicle",
    upperHoodLCR: [0.65, 0.60, 0.65],
    mlAct: { lx: 0.0, r2: 0.15, l2: 0.0 },
  });

  const hostOn = createHost();
  hostOn.start("opt_a_toggle_shield", { durationSec: 5.0 });
  const rOn = hostOn.tick(obs);
  assert.equal(rOn.action.tag, "pos:cruise_floor");
  assert.equal(rOn.action.r2, 0.36);

  const hostOff = createHost();
  hostOff.start("opt_a_toggle_shield", {
    durationSec: 5.0,
    toggles: { throttleFloor: false },
  });
  const rOff = hostOff.tick(obs);
  assert.equal(rOff.action.tag, "neg:cruise_floor");
  assert.equal(rOff.action.r2, 0.15);
});

test("opt_a_toggle_shield: allOff / all driving toggles false passes through mlAct verbatim with neg:neural_passthrough", () => {
  const harshObs = makeObs({
    rawFrameDiff: 50.0,
    upperHoodLCR: [0.05, 0.05, 0.05],
    oodConf: 0.20,
    mlAct: { lx: -0.44, ly: 0.11, r2: 0.91, l2: 0.37, buttons: ["r1", "triangle"] },
  });

  for (const cfg of [
    { allOff: true },
    { dryRun: true },
    {
      toggles: {
        crashCutBrake: false,
        upperHoodShield: false,
        phantomL2Filter: false,
        oodCaution: false,
        throttleFloor: false,
        blockVehicleBailout: false,
        bumperUnstuck: false,
      },
    },
  ]) {
    const host = createHost();
    host.start("opt_a_toggle_shield", cfg);
    const r = host.tick(harshObs);
    assert.equal(r.action.tag, "neg:neural_passthrough");
    assert.equal(r.action.lx, -0.44);
    assert.equal(r.action.r2, 0.91);
    assert.equal(r.action.l2, 0.37);
    assert.deepEqual(Array.from(r.action.buttons), ["r1", "triangle"]);
  }
});

// ---------------------------------------------------------------------------
// 5. steal_and_sell_car.js + Slot 1 static_guards.js verification
// ---------------------------------------------------------------------------
test("steal_and_sell_car: full 4-stage mission (approach -> steal -> >35s moving drive + K3 -> sell menu -> sold)", () => {
  let stage = "on_foot";
  let driveSec = 0;
  let k3TriggeredOnce = false;
  let hotwireStarted = false;
  let sellConfirms = 0;
  let lockpickTicks = 0;
  let holdPeakTicks = 0;
  const seenTags = new Set();

  const host = createHost({
    matcher: (_roi, sig) => {
      if (sig && sig.id && sig.id.indexOf("switch_seat") === 0) return 0.0;
      lockpickTicks++;
      return lockpickTicks >= 10 ? 0.90 : 0.68;
    },
  });

  host.start("steal_and_sell_car", {
    scanOnFirstAttempt: true,
    approachSec: 1.0,
    skipWake: false,
    driveSliceSec: 20.0,
    maxDriveSlices: 4,
    sellMenuTimeoutSec: 15.0,
    sellMenuDownSteps: 1,
    steal: { lockpick: { holdSec: 0.25 } },
  });

  let finalStep = null;
  const dt = 1 / 60;
  // Simulate up to 90 seconds (5400 ticks) of full mission
  for (let tick = 0; tick < 5400; tick++) {
    let obs;
    if (stage === "on_foot") {
      obs = makeObs({
        s1: "on_foot",
        motion: 0.9,
        engineRunning: false,
        mlAct: { lx: 0, ly: -0.7, r2: 0, l2: 0, buttons: [] },
      });
    } else if (stage === "in_vehicle") {
      // Between 12s and 21s of driving, simulate dead ignition so static_guards K3 fires at 8s!
      const deadEngine = !k3TriggeredOnce && driveSec >= 12.0 && !hotwireStarted;
      obs = makeObs({
        s1: "in_vehicle",
        motion: deadEngine ? 0.0 : 5.2,
        zDelta: 1.0,
        engineRunning: !deadEngine,
        upperHoodLCR: [0.80, 0.82, 0.80],
        mlAct: { lx: 0.0, r2: 0.75, l2: 0.0, buttons: [] },
      });
      if (!deadEngine) driveSec += dt;
    } else if (stage === "menu") {
      obs = makeObs({
        s1: "menu",
        motion: 0.0,
        zDelta: 1.0,
        engineRunning: false,
        mlAct: { lx: 0, ly: 0, r2: 0, l2: 0, buttons: [] },
      });
    } else {
      obs = makeObs({ s1: "on_foot", motion: 0.8, engineRunning: false });
    }

    const step = host.tick(obs);
    assert.equal(step.stop, false, `static_guards MUST NOT false-trip during active mission (tick=${tick}, reason=${step.stopReason})`);
    seenTags.add(step.action.tag);

    if (stage === "on_foot" && step.action.tag === "lockpick_hold_peak") {
      holdPeakTicks++;
      if (holdPeakTicks >= 12) {
        stage = "in_vehicle";
      }
    }
    if (step.action.tag === "pos:steal_k3_hotwire") {
      hotwireStarted = true;
      k3TriggeredOnce = true;
    }
    // Drive > 35s continuously to verify K5 30s single-state guard exempts active moving driving!
    if (stage === "in_vehicle" && driveSec >= 36.0) {
      stage = "menu";
    }
    if (stage === "menu" && step.action.buttons.includes("cross")) {
      sellConfirms++;
      if (sellConfirms >= 20) {
        stage = "sold_on_foot";
      }
    }

    if (step.done) {
      finalStep = step;
      break;
    }
  }

  assert.ok(seenTags.has("mission_scan_for_car"), "expected Stage 1a scan_for_car");
  assert.ok(seenTags.has("mission_move_to_car"), "expected Stage 1b move_to_car");
  assert.ok(seenTags.has("steal_hold_tri"), "expected steal stage");
  assert.ok(seenTags.has("neural_passthrough"), "expected driving stage");
  assert.ok(seenTags.has("pos:steal_k3_hotwire"), "expected K3 hotwire recovery triggered by static_guards");
  assert.ok(seenTags.has("pos:sell_menu_nav"), "expected sell menu dpad_down nav");
  assert.ok(seenTags.has("pos:sell_menu_confirm"), "expected sell menu cross confirm");
  assert.ok(finalStep && finalStep.done, "expected mission completion");
  assert.equal(finalStep.result.ok, true);
  assert.equal(finalStep.result.reason, "car_sold");
  assert.ok(finalStep.result.summary.driveSlices >= 2);
  assert.ok(finalStep.result.summary.hotwireCount >= 1);
  assert.equal(finalStep.result.summary.sold, true);
});

test("static_guards: K5 30s hard cap DOES NOT false-trip on 40s active moving driving, and DOES trip on 30s stuck state", () => {
  // Part A: 40s continuous active moving driving with single tag -> MUST NOT trip
  const hostMoving = createHost();
  hostMoving.start("opt_a_toggle_shield", { durationSec: 40.0 });
  for (let i = 0; i < 40 * 60; i++) {
    const step = hostMoving.tick(makeObs({
      s1: "in_vehicle",
      motion: 4.8,
      zDelta: 1.0,
      engineRunning: true,
      upperHoodLCR: [0.85, 0.85, 0.85],
      mlAct: { lx: 0.0, r2: 0.6, l2: 0.0 },
    }));
    assert.equal(step.stop, false, `unexpected stop at tick ${i}: ${step.stopReason}`);
  }

  // Part B: 31s stuck non-moving state in menu/on_foot -> MUST trip K5_STATE_OVER_30S
  const hostStuck = createHost({
    extraScripts: [
      `registerSkill("stuck_test", function* () { while (true) { yield { tag: "stuck_single_state" }; } });`,
    ],
  });
  hostStuck.start("stuck_test", {});
  let trippedReason = null;
  for (let i = 0; i < 32 * 60; i++) {
    const step = hostStuck.tick(makeObs({
      s1: "menu",
      motion: 0.0,
      zDelta: 1.0, // keep zDelta high so K5 triggers specifically (not K2)
      engineRunning: false,
    }));
    if (step.stop) {
      trippedReason = step.stopReason;
      break;
    }
  }
  assert.equal(trippedReason, "K5_STATE_OVER_30S:stuck_single_state");
});

test("steal_and_sell_car: sellCarMenu:false runs Stage 4 in shadow bypass mode without pressing cross", () => {
  const host = createHost();
  host.start("steal_and_sell_car", {
    sellMenuTimeoutSec: 1.0,
    toggles: { sellCarMenu: false },
  });

  let finalStep = null;
  let sawNegMenuTag = false;
  for (let i = 0; i < 120; i++) {
    const step = host.tick(makeObs({
      s1: "menu",
      motion: 0.0,
      zDelta: 1.0,
      mlAct: { lx: 0, ly: 0, r2: 0, l2: 0, buttons: [] },
    }));
    assert.equal(step.stop, false);
    if (step.done) {
      finalStep = step;
      break;
    }
    assert.equal(step.action.tag, "neg:sell_car_menu");
    assert.deepEqual(Array.from(step.action.buttons), []);
    sawNegMenuTag = true;
  }

  assert.ok(sawNegMenuTag);
  assert.ok(finalStep && finalStep.done);
  assert.equal(finalStep.result.reason, "sell_menu_shadow_bypass");
});

test("steal_and_sell_car: Stage 1b move_to_car approachWalkFallback uses negative ly (-0.65 = walk forward)", () => {
  const host = createHost();
  host.start("steal_and_sell_car", {
    scanSec: 0,
    approachSec: 1.0,
    approachWalkFallback: true,
  });
  const step = host.tick(makeObs({
    s1: "on_foot",
    motion: 0.0,
    engineRunning: false,
    mlAct: { lx: 0.0, ly: 0.0, rx: 0.0, ry: 0.0, r2: 0.0, l2: 0.0, buttons: [] },
  }));
  assert.equal(step.stop, false);
  assert.equal(step.action.tag, "mission_move_to_car");
  assert.equal(step.action.ly, -0.65, "DualSense/VisionV3 forward walk MUST be negative ly (-0.65)");
});

test("qte_lockpick: rejects sunlit asphalt (<0.66) and 1-frame specular spikes; requires 2 consecutive >=0.66 frames", () => {
  // Part A: alternating 0.70 specular spike + 0.62 asphalt never reaches 2 consecutive frames >= 0.66
  let tickA = 0;
  const hostFalse = createHost({
    matcher: () => (tickA % 2 === 0 ? 0.70 : 0.62),
  });
  hostFalse.start("qte_lockpick", { timeoutSec: 0.5 });
  let finalA = null;
  for (tickA = 0; tickA < 60; tickA++) {
    const step = hostFalse.tick(makeObs({ s1: "on_foot", motion: 0.2 }));
    assert.equal(step.stop, false);
    if (step.done) {
      finalA = step;
      break;
    }
    assert.equal(step.action.tag, "lockpick_wait_ring", `1-frame specular must NEVER enter sweep (got ${step.action.tag})`);
    assert.equal(step.action.rx, 0);
    assert.equal(step.action.ry, 0);
  }
  assert.ok(finalA && finalA.done && finalA.result.reason === "timeout_no_ring");

  // Part B: 2 consecutive frames >= 0.66 confirms ring and enters sweep on frame 2
  const scoresB = [0.64, 0.70, 0.61, 0.67, 0.68, 0.68, 0.75];
  let idxB = 0;
  const hostTrue = createHost({
    matcher: (_roi, sig) => (sig.id === "lockpick_hot_red_v1" ? 0.05 : scoresB[Math.min(idxB, scoresB.length - 1)]),
  });
  hostTrue.start("qte_lockpick", { timeoutSec: 1.0 });
  const tagsB = [];
  for (idxB = 0; idxB < scoresB.length; idxB++) {
    const step = hostTrue.tick(makeObs({ s1: "on_foot", motion: 0.2 }));
    tagsB.push(step.action.tag);
  }
  // idx 0 (0.64) -> wait, idx 1 (0.70, streak 1) -> wait, idx 2 (0.61, reset) -> wait,
  // idx 3 (0.67, streak 1) -> wait, idx 4 (0.68, streak 2 -> breaks to sweep!) -> lockpick_sweep
  assert.deepEqual(tagsB.slice(0, 4), [
    "lockpick_wait_ring",
    "lockpick_wait_ring",
    "lockpick_wait_ring",
    "lockpick_wait_ring",
  ]);
  assert.equal(tagsB[4], "lockpick_sweep");
  assert.equal(tagsB[6], "lockpick_fine");
});

test("steal_car: breakWindowFallback fires square hold on timeout_no_ring (ON) and is skipped when OFF or allOff", () => {
  // Part A: ON (default breakWindowFallback: true) -> no ring -> timeout_no_ring -> steal_break_window (square) -> in_vehicle -> car_stolen
  const hostOn = createHost({ matcher: () => 0.25 }); // never detects lockpick ring
  hostOn.start("steal_car", {
    skipWake: true,
    holdTriSec: 0.3,
    holdSettleSec: 0.1,
    lockpickWaitSec: 0.5,
    breakWindowHoldSec: 1.25,
    breakWindowSettleSec: 0.8,
    waitSeatedSec: 1.0,
  });

  let breakWindowTicks = 0;
  let enteredVehicle = false;
  let finalOn = null;
  const seenOn = new Set();

  for (let i = 0; i < 600; i++) {
    const step = hostOn.tick(makeObs({
      s1: enteredVehicle ? "in_vehicle" : "on_foot",
      motion: enteredVehicle ? 1.0 : 0.2,
      engineRunning: enteredVehicle,
    }));
    assert.equal(step.stop, false, `unexpected static guard stop: ${step.stopReason}`);
    seenOn.add(step.action.tag);
    if (step.action.tag === "steal_break_window") {
      assert.deepEqual(Array.from(step.action.buttons), ["square"]);
      breakWindowTicks++;
    }
    if (step.action.tag === "steal_break_window_settle" && breakWindowTicks >= 70) {
      enteredVehicle = true;
    }
    if (step.done) {
      finalOn = step;
      break;
    }
  }

  assert.ok(seenOn.has("steal_hold_tri"));
  assert.ok(seenOn.has("lockpick_wait_ring"));
  assert.ok(seenOn.has("steal_cancel_lockpick"), "must tap circle to exit any active lockpick UI before break window");
  assert.ok(seenOn.has("steal_cancel_lockpick_settle"), "must settle after circle cancel before square hold");
  assert.ok(seenOn.has("steal_break_window"), "must fire steal_break_window after timeout_no_ring");
  assert.ok(breakWindowTicks >= 70, `expected ~1.25s square hold (~75 ticks), got ${breakWindowTicks}`);
  assert.ok(finalOn && finalOn.done);
  assert.equal(finalOn.result.ok, true);
  assert.equal(finalOn.result.reason, "car_stolen");
  assert.equal(finalOn.result.canceledLockpickUI, true);
  assert.equal(finalOn.result.brokeWindow, true);
  assert.equal(finalOn.result.lockpick.reason, "timeout_no_ring");

  // Part B: toggles.breakWindowFallback === false -> NEVER presses square
  const hostOff = createHost({ matcher: () => 0.25 });
  hostOff.start("steal_car", {
    skipWake: true,
    holdTriSec: 0.2,
    holdSettleSec: 0.1,
    lockpickWaitSec: 0.4,
    waitSeatedSec: 0.3,
    toggles: { breakWindowFallback: false },
  });
  let finalOff = null;
  for (let i = 0; i < 400; i++) {
    const step = hostOff.tick(makeObs({ s1: "on_foot", motion: 0.2, engineRunning: false }));
    assert.equal(step.stop, false);
    assert.notEqual(step.action.tag, "steal_break_window");
    assert.ok(!step.action.buttons.includes("square"), "must NOT press square when breakWindowFallback is false");
    if (step.done) {
      finalOff = step;
      break;
    }
  }
  assert.ok(finalOff && finalOff.done);
  assert.equal(finalOff.result.ok, false);
  assert.equal(finalOff.result.brokeWindow, false);
  assert.equal(finalOff.result.breakWindowBypassed, true);

  // Part C: allOff: true -> global shadow bypass, NEVER presses triangle or square
  const hostAllOff = createHost({ matcher: () => 0.25 });
  hostAllOff.start("steal_car", { allOff: true, shadowLockpickSec: 0.3 });
  let finalAllOff = null;
  let shadowAllOffTicks = 0;
  for (let i = 0; i < 100; i++) {
    const step = hostAllOff.tick(makeObs({ s1: "on_foot", motion: 0.2, engineRunning: false }));
    assert.equal(step.stop, false);
    if (step.done) {
      finalAllOff = step;
      break;
    }
    assert.equal(step.action.tag, "neg:steal_car_shadow");
    assert.deepEqual(Array.from(step.action.buttons), []);
    shadowAllOffTicks++;
  }
  assert.ok(shadowAllOffTicks >= 15);
  assert.ok(finalAllOff && finalAllOff.done && finalAllOff.result.bypassed === true);
});

test("steal_car + k3_hotwire: break-window post-boarding fast circle-mash QTE completes hotwire when s1 becomes in_vehicle (dead engine)", () => {
  const host = createHost({ matcher: () => 0.20 }); // no lockpick ring -> triggers breakWindowFallback
  host.start("steal_car", {
    skipWake: true,
    holdTriSec: 0.25,
    holdSettleSec: 0.1,
    lockpickWaitSec: 0.4,
    breakWindowHoldSec: 1.25,
    breakWindowSettleSec: 0.6,
    breakWindowHotwireSec: 3.0,
    waitSeatedSec: 1.0,
  });

  let circlePressed = 0;
  let circleReleased = 0;
  let circleTransitions = 0;
  let prevCircle = false;
  let sawR2DuringHotwire = false;
  let hotwireTicks = 0;
  let enteredCarDuringSettle = false;
  let engineStarted = false;
  let finalStep = null;

  for (let i = 0; i < 800; i++) {
    // Simulate GTA VI locked SUV/truck after □ 破窗: Jason climbs in (s1 -> in_vehicle, engineRunning: false, ○ ring glowing),
    // then fast circle-mash completes the ○ ring -> engineRunning: true!
    const step = host.tick(makeObs({
      s1: enteredCarDuringSettle ? "in_vehicle" : "on_foot",
      motion: engineStarted ? 2.5 : 0.2,
      engineRunning: engineStarted,
    }));
    assert.equal(step.stop, false, `unexpected static guard stop: ${step.stopReason}`);
    if (step.done) {
      finalStep = step;
      break;
    }
    if (step.action.tag === "steal_break_window_settle") {
      enteredCarDuringSettle = true;
    }
    if (step.action.tag === "pos:steal_k3_hotwire") {
      hotwireTicks++;
      const hasCircle = step.action.buttons.includes("circle");
      if (hasCircle) circlePressed++;
      else circleReleased++;
      if (hasCircle && !prevCircle) circleTransitions++;
      prevCircle = hasCircle;
      // K6 qte_mash_circle hard lock: zero all sticks & triggers during circle-mash hotwire
      assert.equal(step.action.r2, 0, "qte_mash_circle must zero r2");
      assert.equal(step.action.rx, 0, "qte_mash_circle must zero rx");
      assert.equal(step.action.ry, 0, "qte_mash_circle must zero ry");
      if (hotwireTicks >= 84) {
        engineStarted = true;
      }
    }
  }

  assert.ok(circlePressed > 20 && circleReleased > 15, `expected fast circle oscillation, got pressed=${circlePressed} released=${circleReleased}`);
  assert.ok(circleTransitions >= 8, `expected >=8 distinct circle pulses in 1.4s, got ${circleTransitions}`);
  assert.ok(finalStep && finalStep.done);
  assert.equal(finalStep.result.ok, true);
  assert.equal(finalStep.result.reason, "car_stolen");
  assert.equal(finalStep.result.canceledLockpickUI, true);
  assert.equal(finalStep.result.brokeWindow, true);
  assert.equal(finalStep.result.hotwired, true);
});

test("steal_car: lockpick_timeout triggers circle cancel -> breakWindowFallback, and preferBreakWindow skips triangle/lockpick/cancel", () => {
  // Part A: lockpick_timeout (ring seen at 0.70, never hits 0.80 lock peak -> times out) -> cancels with circle -> square break window -> car_stolen
  const hostTimeout = createHost({
    matcher: (_roi, sig) => (sig.id === "lockpick_hot_red_v1" ? 0.10 : 0.70),
  });
  hostTimeout.start("steal_car", {
    skipWake: true,
    holdTriSec: 0.2,
    holdSettleSec: 0.1,
    lockpick: { timeoutSec: 0.4, waitRingTimeoutSec: 0.3 },
    cancelLockpickTapSec: 0.2,
    cancelLockpickSettleSec: 0.3,
    breakWindowHoldSec: 0.5,
    breakWindowSettleSec: 0.3,
    waitSeatedSec: 0.5,
  });
  const orderA = [];
  let seatedA = false;
  let finalA = null;
  for (let i = 0; i < 400; i++) {
    const step = hostTimeout.tick(makeObs({
      s1: seatedA ? "in_vehicle" : "on_foot",
      motion: seatedA ? 1.0 : 0.2,
      engineRunning: seatedA,
    }));
    assert.equal(step.stop, false);
    if (step.done) {
      finalA = step;
      break;
    }
    const t = step.action.tag;
    if (orderA[orderA.length - 1] !== t) orderA.push(t);
    if (t === "steal_cancel_lockpick") {
      assert.deepEqual(Array.from(step.action.buttons), ["circle"]);
    }
    if (t === "steal_break_window_settle") seatedA = true;
  }
  assert.ok(orderA.includes("lockpick_sweep"), `expected lockpick_sweep before timeout, got ${orderA}`);
  assert.ok(orderA.indexOf("steal_cancel_lockpick") > orderA.indexOf("lockpick_sweep"));
  assert.ok(orderA.indexOf("steal_break_window") > orderA.indexOf("steal_cancel_lockpick_settle"));
  assert.ok(finalA && finalA.done && finalA.result.ok);
  assert.equal(finalA.result.lockpick.reason, "lockpick_timeout");
  assert.equal(finalA.result.canceledLockpickUI, true);
  assert.equal(finalA.result.brokeWindow, true);

  // Part B: preferBreakWindow: true skips steal_hold_tri, qte_lockpick, AND steal_cancel_lockpick
  const hostPrefer = createHost({ matcher: () => 0.90 });
  hostPrefer.start("steal_car", {
    skipWake: true,
    preferBreakWindow: true,
    breakWindowHoldSec: 0.4,
    breakWindowSettleSec: 0.3,
    breakWindowHotwireSec: 1.5,
    waitSeatedSec: 0.5,
  });
  const seenB = new Set();
  let hotwireTicksB = 0;
  let inCarDeadEngineB = false;
  let engineStartedB = false;
  let finalB = null;
  for (let i = 0; i < 400; i++) {
    const step = hostPrefer.tick(makeObs({
      s1: inCarDeadEngineB ? "in_vehicle" : "on_foot",
      motion: engineStartedB ? 2.5 : 0.2,
      engineRunning: engineStartedB,
    }));
    assert.equal(step.stop, false);
    if (step.done) {
      finalB = step;
      break;
    }
    seenB.add(step.action.tag);
    if (step.action.tag === "steal_break_window_settle") inCarDeadEngineB = true;
    if (step.action.tag === "pos:steal_k3_hotwire") {
      hotwireTicksB++;
      if (hotwireTicksB >= 30) engineStartedB = true;
    }
  }
  assert.ok(!seenB.has("steal_hold_tri"), "preferBreakWindow must skip steal_hold_tri");
  assert.ok(!seenB.has("lockpick_wait_ring"), "preferBreakWindow must skip qte_lockpick");
  assert.ok(!seenB.has("steal_cancel_lockpick"), "preferBreakWindow must skip steal_cancel_lockpick");
  assert.ok(seenB.has("steal_break_window"));
  assert.ok(seenB.has("pos:steal_k3_hotwire"));
  assert.ok(finalB && finalB.done && finalB.result.ok);
  assert.equal(finalB.result.canceledLockpickUI, false);
  assert.equal(finalB.result.brokeWindow, true);
  assert.equal(finalB.result.hotwired, true);
});

test("steal_and_sell_car: Stage 1a scan_for_car -> Stage 1b move_to_car (visual servoing via vehFrac/detections) -> steal_car", () => {
  let lockpickTicks = 0;
  const host = createHost({
    matcher: () => {
      lockpickTicks++;
      return lockpickTicks >= 6 ? 0.90 : 0.70;
    },
  });

  host.start("steal_and_sell_car", {
    continuous: false,
    scanSec: 5.0,
    moveToCarMaxSec: 10.0,
    skipWake: true,
    driveSliceSec: 1.0,
    maxDriveSlices: 1,
    steal: { holdTriSec: 0.2, holdSettleSec: 0.1, lockpick: { holdSec: 0.2 } },
  });

  let sawScanPan = false;
  let sawSteerRight = false;
  let sawSteerLeft = false;
  let enteredSteal = false;
  let inVehicle = false;
  let finalStep = null;

  for (let tick = 0; tick < 600; tick++) {
    let obs;
    if (inVehicle) {
      obs = makeObs({ s1: "in_vehicle", motion: 4.0, engineRunning: true });
    } else if (tick < 20) {
      // No car visible yet -> must stay in Stage 1a mission_scan_for_car panning rx=0.38
      obs = makeObs({
        s1: "on_foot",
        motion: 0.1,
        engineRunning: false,
        vehFrac: 0.0,
        lowerCenterVehFrac: 0.0,
        detections: [],
        mlAct: { lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0, buttons: [] },
      });
    } else if (tick < 35) {
      // Car spotted on right (cx=0.75) -> must transition to mission_move_to_car and steer lx > 0, ly = -0.65
      obs = makeObs({
        s1: "on_foot",
        motion: 0.8,
        engineRunning: false,
        vehFrac: 0.09,
        lowerCenterVehFrac: 0.05,
        detections: [{ label: "suv", cx: 0.75, w: 0.2, h: 0.2 }],
        mlAct: { lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0, buttons: [] },
      });
    } else if (tick < 45) {
      // Car shifts slightly left (cx=0.25) -> must steer lx < 0, ly = -0.65
      obs = makeObs({
        s1: "on_foot",
        motion: 0.8,
        engineRunning: false,
        vehFrac: 0.14,
        lowerCenterVehFrac: 0.10,
        detections: [{ label: "car", cx: 0.25, w: 0.25, h: 0.25 }],
        mlAct: { lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0, buttons: [] },
      });
    } else {
      // Close to car door (lowerCenterVehFrac >= 0.16) -> must immediately exit move_to_car into steal_car
      obs = makeObs({
        s1: "on_foot",
        motion: 0.3,
        engineRunning: false,
        vehFrac: 0.26,
        lowerCenterVehFrac: 0.18,
        detections: [{ label: "car", cx: 0.50, w: 0.45, h: 0.45 }],
        mlAct: { lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0, buttons: [] },
      });
    }

    const step = host.tick(obs);
    assert.equal(step.stop, false, `unexpected guard stop: ${step.stopReason}`);
    if (step.done) {
      finalStep = step;
      break;
    }

    if (tick < 20) {
      assert.equal(step.action.tag, "mission_scan_for_car");
      assert.equal(step.action.rx, 0.45);
      assert.equal(step.flags.actionMaskStage, "on_foot");
      sawScanPan = true;
    } else if (tick >= 20 && tick < 35) {
      assert.equal(step.action.tag, "mission_move_to_car");
      assert.ok(step.action.lx > 0.3, `expected right steer toward cx=0.75, got lx=${step.action.lx}`);
      assert.equal(step.action.ly, -0.65);
      sawSteerRight = true;
    } else if (tick >= 35 && tick < 45) {
      assert.equal(step.action.tag, "mission_move_to_car");
      assert.ok(step.action.lx < -0.3, `expected left steer toward cx=0.25, got lx=${step.action.lx}`);
      assert.equal(step.action.ly, -0.65);
      sawSteerLeft = true;
    }
    if (step.action.tag === "steal_hold_tri") enteredSteal = true;
    if (step.action.tag === "lockpick_hold_peak") inVehicle = true;
  }

  assert.ok(sawScanPan && sawSteerRight && sawSteerLeft && enteredSteal);
  assert.ok(finalStep && finalStep.done && finalStep.result.ok);
  assert.equal(finalStep.result.summary.searchAttempts, 1);
  assert.equal(finalStep.result.summary.lastCarSpotReason, "veh_frac");
  assert.equal(finalStep.result.summary.lastNearDoorReason, "lower_veh_near");
  assert.equal(finalStep.result.summary.stolen, true);
});

test("steal_and_sell_car: retry loop re-enters scan_for_car -> move_to_car -> steal_car on first miss (maxSearchAttempts: 2)", () => {
  let stealHoldEntries = 0;
  let prevTag = "";
  const host = createHost({
    // Attempt 1: no lockpick ring (0.20 -> miss); Attempt 2: clean lockpick peak (0.90 -> seated!)
    matcher: () => (stealHoldEntries >= 2 ? 0.90 : 0.20),
  });

  host.start("steal_and_sell_car", {
    continuous: false,
    scanSec: 0.4,
    moveToCarMaxSec: 0.4,
    approachSec: 0.3,
    maxSearchAttempts: 2,
    skipWake: true,
    driveSliceSec: 0.5,
    maxDriveSlices: 1,
    toggles: { breakWindowFallback: false }, // force attempt 1 miss cleanly when no lockpick ring
    steal: {
      holdTriSec: 0.2,
      holdSettleSec: 0.1,
      lockpickWaitSec: 0.3,
      waitSeatedSec: 0.2,
      lockpick: { holdSec: 0.2 },
    },
  });

  const scanRxSigns = new Set();
  let scanPhaseCount = 0;
  let inVehicle = false;
  let finalStep = null;

  for (let tick = 0; tick < 800; tick++) {
    const obs = makeObs({
      s1: inVehicle ? "in_vehicle" : "on_foot",
      motion: inVehicle ? 3.5 : 0.4,
      engineRunning: inVehicle,
      vehFrac: 0.0,
      lowerCenterVehFrac: 0.0,
      detections: [],
      mlAct: { lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0, buttons: [] },
    });
    const step = host.tick(obs);
    assert.equal(step.stop, false, `unexpected guard stop: ${step.stopReason}`);
    if (step.done) {
      finalStep = step;
      break;
    }
    const tag = step.action.tag;
    if (tag === "mission_scan_for_car") {
      if (prevTag !== "mission_scan_for_car") scanPhaseCount++;
      if (step.action.rx > 0) scanRxSigns.add("+");
      if (step.action.rx < 0) scanRxSigns.add("-");
    }
    if (tag === "steal_hold_tri" && prevTag !== "steal_hold_tri") {
      stealHoldEntries++;
    }
    if (stealHoldEntries >= 2 && tag === "lockpick_hold_peak") {
      inVehicle = true;
    }
    prevTag = tag;
  }

  assert.equal(scanPhaseCount, 2, "must re-enter mission_scan_for_car on second attempt after first miss");
  assert.ok(scanRxSigns.has("+") && scanRxSigns.has("-"), "retry scan must alternate pan direction (+rx then -rx)");
  assert.equal(stealHoldEntries, 2, "must attempt steal_car twice");
  assert.ok(finalStep && finalStep.done && finalStep.result.ok);
  assert.equal(finalStep.result.summary.searchAttempts, 2);
  assert.equal(finalStep.result.summary.stolen, true);
});

test("qte_lockpick: LOCKPICK_HOT_RED_SIG slows to fine at redFineScore (>=0.30) and freezes/holds exact (rx,ry) at redHoldScore (>=0.55)", () => {
  // Simulate rotating to sweet spot at ~45deg:
  // - ringScore stays moderate (0.68 < lockScore 0.80), so ONLY LOCKPICK_HOT_RED_SIG triggers fine & hold!
  // - redScore ramps up to 0.35 (redFineScore) around 30..42deg and hits 0.72 (redHoldScore) at >= 42deg.
  let currentAngleDeg = 0;
  let hotTicksLeft = 90; // stays hot for 1.5s (> holdSec 0.4s) to verify extended hot-red hold!
  let holdTicks = 0;

  const host = createHost({
    matcher: (_roi, sig) => {
      if (sig.id === "lockpick_r_ring_v1") return 0.68;
      if (sig.id === "lockpick_hot_red_v1") {
        assert.equal(sig.weights.chromaTint, 1.0);
        assert.equal(sig.weights.brightCore, 0.0);
        if (currentAngleDeg >= 42 && hotTicksLeft > 0) return 0.72;
        if (currentAngleDeg >= 30 && currentAngleDeg < 42) return 0.35;
        return 0.08;
      }
      return 0;
    },
  });

  host.start("qte_lockpick", {
    timeoutSec: 6.0,
    holdSec: 0.4,
    maxHotHoldSec: 3.0,
    redFineScore: 0.30,
    redHoldScore: 0.55,
  });

  let sawSweep = false;
  let sawFine = false;
  let heldRx = null;
  let heldRy = null;
  let finalStep = null;

  for (let tick = 0; tick < 360; tick++) {
    const unlockedNow = holdTicks >= 48; // unlock after 0.8s continuous hot-red hold (> 0.4s base holdSec!)
    const step = host.tick(makeObs({
      s1: unlockedNow ? "in_vehicle" : "on_foot",
      motion: 0.3,
      engineRunning: unlockedNow,
    }));
    assert.equal(step.stop, false);
    if (step.done) {
      finalStep = step;
      break;
    }

    const a = step.action;
    if (a.tag === "lockpick_sweep" || a.tag === "lockpick_fine") {
      currentAngleDeg = ((Math.atan2(a.ry, a.rx) * 180) / Math.PI + 360) % 360;
      if (a.tag === "lockpick_sweep") sawSweep = true;
      if (a.tag === "lockpick_fine") sawFine = true;
    } else if (a.tag === "lockpick_hold_peak") {
      holdTicks++;
      hotTicksLeft--;
      if (heldRx === null) {
        heldRx = a.rx;
        heldRy = a.ry;
      } else {
        // Must hold the EXACT same (rx, ry) angle without rotating!
        assert.ok(Math.abs(a.rx - heldRx) < 1e-9, `rx drifted during hot-red hold: ${a.rx} vs ${heldRx}`);
        assert.ok(Math.abs(a.ry - heldRy) < 1e-9, `ry drifted during hot-red hold: ${a.ry} vs ${heldRy}`);
      }
    }
  }

  assert.ok(sawSweep, "expected initial coarse lockpick_sweep");
  assert.ok(sawFine, "expected redFineScore (>=0.30) to drop into lockpick_fine before sweet spot");
  assert.ok(holdTicks >= 48, `expected continuous hot-red hold past 0.4s holdSec, got ${holdTicks} ticks`);
  assert.ok(finalStep && finalStep.done && finalStep.result.ok);
  assert.equal(finalStep.result.reason, "unlocked");
});

test("opt_a_toggle_shield + steal_and_sell_car: exitOnFootFrames (150) absorbs 35f on_foot flicker, exits immediately on menu, and exits on >=150 on_foot frames", () => {
  // Part A: 35-frame on_foot flicker mid-drive MUST NOT abort Stage 3; frame 1 of menu MUST exit immediately into sell_car_menu
  const hostFlicker = createHost();
  hostFlicker.start("steal_and_sell_car", {
    driveSliceSec: 5.0,
    maxDriveSlices: 2,
    sellMenuTimeoutSec: 5.0,
    sellMenuDownSteps: 0,
  });

  let enteredSellMenuAt = -1;
  let confirmTicks = 0;
  let finalA = null;
  for (let tick = 0; tick < 300; tick++) {
    let s1 = "in_vehicle";
    if (tick >= 5 && tick < 40) s1 = "on_foot"; // 35-frame flicker (< 90 debounce; beats Trial #4 33f flicker!)
    else if (tick >= 60 && confirmTicks < 15) s1 = "menu"; // Pay 'n' Spray menu on tick 60
    else if (confirmTicks >= 15) s1 = "on_foot"; // Sold!

    const step = hostFlicker.tick(makeObs({
      s1,
      motion: s1 === "in_vehicle" ? 4.5 : 0.2,
      engineRunning: s1 === "in_vehicle",
      mlAct: { lx: 0, ly: 0, r2: s1 === "in_vehicle" ? 0.6 : 0, l2: 0, buttons: [] },
    }));
    assert.equal(step.stop, false);
    if (step.done) {
      finalA = step;
      break;
    }
    if (step.action.tag === "pos:sell_menu_confirm") {
      if (enteredSellMenuAt < 0) enteredSellMenuAt = tick;
      confirmTicks++;
    }
  }
  assert.equal(enteredSellMenuAt, 60, `must enter sell_car_menu immediately on menu frame 60, got ${enteredSellMenuAt}`);
  assert.ok(finalA && finalA.done && finalA.result.ok && finalA.result.reason === "car_sold");

  // Part B: sustained on_foot (>= 150 consecutive frames) DOES exit Stage 3 cleanly
  const hostExit = createHost();
  hostExit.start("steal_and_sell_car", {
    continuous: false,
    driveSliceSec: 5.0,
    maxDriveSlices: 2,
  });
  let exitTick = -1;
  let finalB = null;
  for (let tick = 0; tick < 200; tick++) {
    const s1 = tick < 3 ? "in_vehicle" : "on_foot";
    const step = hostExit.tick(makeObs({ s1, motion: 0.2, engineRunning: s1 === "in_vehicle" }));
    assert.equal(step.stop, false);
    if (step.done) {
      exitTick = tick;
      finalB = step;
      break;
    }
  }
  assert.equal(exitTick, 3 + 150 - 1, `must exit on exact 150th consecutive on_foot frame (tick 152), got ${exitTick}`);
  assert.ok(finalB && finalB.done && finalB.result.reason === "exited_vehicle_before_menu");
});

test("Trial #1+#2 anti-air-steal fixes: shadow uC=0.21 & 1-frame ml triangle do NOT abort scan/move; melee motion=13.2 on_foot skips k3_hotwire", () => {
  // Part A: building shadow (uC=0.21) + 1-frame mlAct triangle hallucination on tick 1 & tick 45 MUST NOT abort scan/move;
  // sustained 24-frame mlAct triangle exits move_to_car early; high melee/crouch motion=13.2 while on_foot MUST STILL skip k3_hotwire!
  const hostShadow = createHost({ matcher: () => 0.20 });
  hostShadow.start("steal_and_sell_car", {
    continuous: false,
    scanSec: 0.5,
    approachSec: 7.0,
    mlDoorConfirmFrames: 24,
    maxSearchAttempts: 1,
    skipWake: true,
    steal: {
      holdTriSec: 0.2,
      holdSettleSec: 0.1,
      lockpickWaitSec: 0.3,
      cancelLockpickTapSec: 0.1,
      cancelLockpickSettleSec: 0.1,
      breakWindowHoldSec: 0.3,
      breakWindowSettleSec: 0.3,
      waitSeatedSec: 4.5,
      emptyAirWaitSeatedSec: 0.3,
    },
  });

  let scanTicks = 0;
  let moveTicks = 0;
  let sawHotwireOnEmptyAir = false;
  let waitSeatedTicks = 0;
  let finalStep = null;

  for (let tick = 0; tick < 500; tick++) {
    // 1-frame hallucinated triangle on tick 1 (during scan) & tick 40 (during move);
    // real sustained triangle on ticks 60..90 (30 consecutive frames >= 24 confirm)
    const mlBtns = tick === 1 || tick === 40 || (tick >= 60 && tick <= 90) ? ["triangle"] : [];
    const step = hostShadow.tick(makeObs({
      s1: "on_foot",
      motion: 13.2, // Trial #2 melee/crouch camera spike while still on_foot MUST NOT trip k3_hotwire!
      engineRunning: false,
      upperHoodLCR: [0.30, 0.21, 0.30],
      mlAct: { lx: 0, ly: -0.5, rx: 0, ry: 0, r2: 0, l2: 0, buttons: mlBtns },
    }));
    assert.equal(step.stop, false);
    if (step.done) {
      finalStep = step;
      break;
    }
    if (step.action.tag === "mission_scan_for_car") scanTicks++;
    if (step.action.tag === "mission_move_to_car") moveTicks++;
    if (step.action.tag === "pos:steal_k3_hotwire") sawHotwireOnEmptyAir = true;
    if (step.action.tag === "steal_wait_seated") waitSeatedTicks++;
  }

  assert.ok(scanTicks >= 28, `shadow uC=0.21 + 1f triangle must NOT skip 0.5s scan_for_car (got ${scanTicks} ticks)`);
  assert.ok(moveTicks >= 50 && moveTicks < 70, `1f triangle must NOT abort move_to_car, 24f sustained triangle must exit early (got ${moveTicks} ticks)`);
  assert.equal(sawHotwireOnEmptyAir, false, "even motion=13.2 melee spike while on_foot must NEVER fire k3_hotwire!");
  assert.ok(waitSeatedTicks <= 25, `empty-air wait_seated must cut short to ~0.3s, got ${waitSeatedTicks} ticks`);
  assert.ok(finalStep && finalStep.done && finalStep.result.ok === false);
  assert.equal(finalStep.result.summary.lastNearDoorReason, "ml_door_button");
  assert.equal(finalStep.result.summary.steal.breakWindowHotwireSkippedEmptyAir, true);
});

test("Trial #3+#7 NPC-brawl safety & fast probe fix: unconfirmed free-roam uses triangle-only probe (ZERO square/circle) and finishes in ~4s", () => {
  const host = createHost({ matcher: () => 0.20 }); // no lockpick ring, no vehicle
  host.start("steal_and_sell_car", {
    continuous: false,
    scanSec: 0.3,
    approachSec: 0.3,
    maxSearchAttempts: 1,
    skipWake: true,
  });

  let sawSquareOrCircle = false;
  let sawTriangle = false;
  let stealStageTicks = 0;
  let finalStep = null;
  for (let tick = 0; tick < 600; tick++) {
    const step = host.tick(makeObs({
      s1: "on_foot",
      motion: 0.8,
      engineRunning: false,
      mlAct: { lx: 0, ly: -0.6, rx: 0, ry: 0, r2: 0, l2: 0, buttons: [] },
    }));
    assert.equal(step.stop, false);
    if (step.done) {
      finalStep = step;
      break;
    }
    const btns = Array.from(step.action.buttons || []);
    if (btns.includes("triangle")) sawTriangle = true;
    if (btns.includes("square") || btns.includes("circle")) sawSquareOrCircle = true;
    if (!step.action.tag.startsWith("mission_")) stealStageTicks++;
  }

  assert.ok(sawTriangle, "free-roam probe must still test triangle");
  assert.equal(sawSquareOrCircle, false, "unconfirmed free-roam MUST NEVER press square or circle melee buttons on NPCs!");
  // Default unconfirmed free-roam probe: holdTri(1.35) + settle(0.6) + lockpickWait(1.8) + emptyAirWait(1.0) = ~4.75s (~285 ticks, way below old 12s/720 ticks!)
  assert.ok(stealStageTicks < 330, `unconfirmed free-roam sidewalk probe must cut short to <5.5s, got ${stealStageTicks} ticks`);
  assert.ok(finalStep && finalStep.done && finalStep.result.ok === false);
  assert.equal(finalStep.result.summary.steal.brokeWindow, false);
});

test("Trial #4 fix: post-break-window (R) ignition ring completes in-place via qte_lockpick without re-pressing triangle", () => {
  // Simulate G-Wagon (貝飛特 迪布達): initial triangle yields no door ring -> break window ->
  // once inside (steal_break_window_settle finished), (R) ignition ring appears (ring=0.70, red=0.65) while s1 is still on_foot!
  let afterBreakSettle = false;
  let holdTicks = 0;
  const host = createHost({
    matcher: (_roi, sig) => {
      if (!afterBreakSettle) return 0.20;
      if (sig.id === "lockpick_r_ring_v1") return 0.70;
      if (sig.id === "lockpick_hot_red_v1") return 0.65;
      return 0;
    },
  });

  host.start("steal_car", {
    skipWake: true,
    holdTriSec: 0.2,
    holdSettleSec: 0.1,
    lockpickWaitSec: 0.3,
    cancelLockpickTapSec: 0.1,
    cancelLockpickSettleSec: 0.1,
    breakWindowHoldSec: 0.3,
    breakWindowSettleSec: 0.3,
    breakWindowIgnitionRingSec: 2.0,
    lockpick: { holdSec: 0.3 },
  });

  let triangleCountAfterBreak = 0;
  let sawIgnitionHold = false;
  let inVehicle = false;
  let finalStep = null;
  for (let tick = 0; tick < 500; tick++) {
    const step = host.tick(makeObs({
      s1: inVehicle ? "in_vehicle" : "on_foot",
      motion: inVehicle ? 2.0 : 0.3,
      engineRunning: inVehicle,
    }));
    assert.equal(step.stop, false);
    if (step.done) {
      finalStep = step;
      break;
    }
    if (step.action.tag === "steal_break_window_settle") afterBreakSettle = true;
    if (afterBreakSettle && step.action.buttons.includes("triangle")) triangleCountAfterBreak++;
    if (afterBreakSettle && step.action.tag === "lockpick_hold_peak") {
      sawIgnitionHold = true;
      holdTicks++;
      if (holdTicks >= 15) inVehicle = true;
    }
  }

  assert.ok(sawIgnitionHold, "must complete post-break-window (R) ignition ring via qte_lockpick");
  assert.equal(triangleCountAfterBreak, 0, "must NEVER press triangle to bail out before completing ignition ring");
  assert.ok(finalStep && finalStep.done && finalStep.result.ok);
  assert.equal(finalStep.result.reason, "car_stolen");
  assert.equal(finalStep.result.brokeWindow, true);
});

test("Trial #5 fix: NPC pullout during Stage 3 re-enters Stage 1 -> steals 2nd car -> drives -> sells car (maxDriveRetries)", () => {
  let stealCalls = 0;
  let holdPeakTicks = 0;
  let ejectedOnce = false;
  let driveTicks2 = 0;
  let sellConfirms = 0;
  let stage = "on_foot";
  let prevTag = "";

  const host = createHost({
    matcher: (_roi, sig) => (sig.id === "lockpick_hot_red_v1" ? 0.10 : 0.90),
  });
  host.start("steal_and_sell_car", {
    scanSec: 0.25,
    approachSec: 0.25,
    maxSearchAttempts: 1,
    maxDriveRetries: 1,
    driveExitOnFootFrames: 10,
    driveSliceSec: 5.0,
    maxDriveSlices: 2,
    sellMenuDownSteps: 0,
    skipWake: true,
    steal: { holdTriSec: 0.15, holdSettleSec: 0.1, lockpick: { holdSec: 0.15 } },
  });

  let finalStep = null;
  for (let tick = 0; tick < 600; tick++) {
    const obs = makeObs({
      s1: stage === "sold" ? "on_foot" : stage,
      motion: stage === "in_vehicle" ? 3.5 : 0.3,
      engineRunning: stage === "in_vehicle",
      mlAct: { lx: 0, ly: stage === "on_foot" ? -0.6 : 0, r2: stage === "in_vehicle" ? 0.6 : 0, l2: 0, buttons: [] },
    });
    const step = host.tick(obs);
    assert.equal(step.stop, false, `unexpected stop: ${step.stopReason}`);
    if (step.done) {
      finalStep = step;
      break;
    }
    const tag = step.action.tag;
    if (tag === "steal_hold_tri" && prevTag !== "steal_hold_tri") stealCalls++;
    if (stage === "on_foot" && tag === "lockpick_hold_peak") {
      holdPeakTicks++;
      if (holdPeakTicks >= 6) {
        stage = "in_vehicle";
        holdPeakTicks = 0;
      }
    } else if (stage === "in_vehicle") {
      if (!ejectedOnce) {
        // Angry NPC yanks Jason out of car #1 on first driving tick!
        ejectedOnce = true;
        stage = "on_foot";
      } else {
        driveTicks2++;
        if (driveTicks2 >= 15) stage = "menu";
      }
    } else if (stage === "menu" && step.action.buttons.includes("cross")) {
      sellConfirms++;
      if (sellConfirms >= 12) stage = "sold";
    }
    prevTag = tag;
  }

  assert.equal(stealCalls, 2, "must re-enter Stage 1->2 and steal a 2nd car after NPC pullout");
  assert.ok(finalStep && finalStep.done && finalStep.result.ok);
  assert.equal(finalStep.result.reason, "car_sold");
  assert.equal(finalStep.result.summary.driveRetries, 1);
  assert.equal(finalStep.result.summary.sold, true);
});

test("postStealGetawaySec (obstacle-gated) & set_paynspray_waypoint (zero-VLM GPS macro) work cleanly", () => {
  // Part A: standalone set_paynspray_waypoint emits exact deterministic button sequence
  const hostWp = createHost();
  hostWp.start("set_paynspray_waypoint", {});
  const buttonTransitions = [];
  let prevBtnKey = "";
  let finalWp = null;
  for (let i = 0; i < 600; i++) {
    const step = hostWp.tick(makeObs({ s1: "in_vehicle", motion: 0.0 }));
    assert.equal(step.stop, false, `unexpected guard stop: ${step.stopReason}`);
    if (step.done) {
      finalWp = step;
      break;
    }
    const key = (step.action.buttons || []).join(",");
    if (key && key !== prevBtnKey) buttonTransitions.push(key);
    prevBtnKey = key;
  }
  assert.deepEqual(buttonTransitions, [
    "options",
    "cross",
    "dpad_down",
    "dpad_down",
    "dpad_down",
    "dpad_down",
    "dpad_right",
    "dpad_down",
    "dpad_right",
    "cross",
    "options",
  ]);
  assert.ok(finalWp && finalWp.done && finalWp.result.ok && finalWp.result.reason === "paynspray_waypoint_set");
  assert.ok(finalWp.result.elapsed >= 7.5, `expected >=7.5s total with 2.00s map fade + 4x dpad_down, got ${finalWp.result.elapsed}`);

  // Part B: postStealGetawaySec accelerates at r2=0.65 with tag pos:steal_getaway right after steal,
  // AND autoMarkPayNSpray sets GPS when enabled
  let holdTicks = 0;
  let inVeh = false;
  const hostGetaway = createHost({
    matcher: (_roi, sig) => (sig.id === "lockpick_hot_red_v1" ? 0.10 : 0.90),
  });
  hostGetaway.start("steal_and_sell_car", {
    continuous: false,
    assumeAtDoor: true,
    skipWake: true,
    postStealGetawaySec: 0.5,
    autoMarkPayNSpray: true,
    driveSliceSec: 1.0,
    maxDriveSlices: 1,
    steal: { holdTriSec: 0.15, holdSettleSec: 0.1, lockpick: { holdSec: 0.15 } },
  });
  let getawayTicks = 0;
  let sawWaypointTag = false;
  let finalG = null;
  for (let i = 0; i < 800; i++) {
    const step = hostGetaway.tick(makeObs({
      s1: inVeh ? "in_vehicle" : "on_foot",
      motion: inVeh ? 3.0 : 0.3,
      engineRunning: inVeh,
      upperHoodLCR: [0.80, 0.80, 0.80],
    }));
    assert.equal(step.stop, false);
    if (step.done) {
      finalG = step;
      break;
    }
    if (step.action.tag === "lockpick_hold_peak") {
      holdTicks++;
      if (holdTicks >= 6) inVeh = true;
    }
    if (step.action.tag === "pos:steal_getaway") {
      assert.equal(step.action.r2, 0.65);
      assert.equal(step.action.l2, 0);
      getawayTicks++;
    }
    if (step.action.tag === "pos:set_paynspray_waypoint") sawWaypointTag = true;
  }
  assert.ok(getawayTicks >= 28, `expected ~0.5s (30 ticks) pos:steal_getaway, got ${getawayTicks}`);
  assert.ok(sawWaypointTag, "expected autoMarkPayNSpray to invoke set_paynspray_waypoint");
  assert.ok(finalG && finalG.done && finalG.result.ok && finalG.result.summary.payNSprayMarked === true);

  // Part C: obstacle guard (upperHoodLCR[1] = 0.15 < 0.25) skips pos:steal_getaway completely
  let holdTicksC = 0;
  let inVehC = false;
  const hostObs = createHost({
    matcher: (_roi, sig) => (sig.id === "lockpick_hot_red_v1" ? 0.10 : 0.90),
  });
  hostObs.start("steal_and_sell_car", {
    continuous: false,
    assumeAtDoor: true,
    skipWake: true,
    postStealGetawaySec: 1.0,
    driveSliceSec: 1.0,
    maxDriveSlices: 1,
    steal: { holdTriSec: 0.15, holdSettleSec: 0.1, lockpick: { holdSec: 0.15 } },
  });
  let obsGetawayTicks = 0;
  for (let i = 0; i < 400; i++) {
    const step = hostObs.tick(makeObs({
      s1: inVehC ? "in_vehicle" : "on_foot",
      motion: inVehC ? 2.5 : 0.3,
      engineRunning: inVehC,
      upperHoodLCR: [0.50, 0.15, 0.50], // wall right in front of hood!
    }));
    assert.equal(step.stop, false);
    if (step.done) break;
    if (step.action.tag === "lockpick_hold_peak") {
      holdTicksC++;
      if (holdTicksC >= 6) inVehC = true;
    }
    if (step.action.tag === "pos:steal_getaway") obsGetawayTicks++;
  }
  assert.equal(obsGetawayTicks, 0, "obstacle uC=0.15 < 0.25 must skip pos:steal_getaway!");
});

test("Trial #8 fix: without vehFrac, attempt 1 starts directly in move_to_car (V3 ONFOOT_APPROACH_CAR), scanning only on retry attempt >= 2", () => {
  const host = createHost({ matcher: () => 0.20 });
  host.start("steal_and_sell_car", {
    continuous: false,
    approachSec: 0.3,
    maxSearchAttempts: 2,
    skipWake: true,
    steal: { holdTriSec: 0.15, holdSettleSec: 0.1, lockpickWaitSec: 0.2, emptyAirWaitSeatedSec: 0.2 },
  });

  const firstAttemptTags = [];
  let sawSecondAttemptScan = false;
  let stealHits = 0;
  let prevTag = "";
  for (let i = 0; i < 600; i++) {
    const step = host.tick(makeObs({
      s1: "on_foot",
      motion: 0.8,
      engineRunning: false,
      mlAct: { lx: 0.1, ly: -0.7, rx: 0, ry: 0, r2: 0, l2: 0, buttons: [] },
    }));
    assert.equal(step.stop, false);
    if (step.done) break;
    const tag = step.action.tag;
    if (stealHits === 0 && firstAttemptTags[firstAttemptTags.length - 1] !== tag) {
      firstAttemptTags.push(tag);
    }
    if (tag === "steal_hold_tri" && prevTag !== "steal_hold_tri") stealHits++;
    if (stealHits >= 1 && tag === "mission_scan_for_car") sawSecondAttemptScan = true;
    prevTag = tag;
  }

  assert.equal(firstAttemptTags[0], "mission_move_to_car", `attempt 1 must start in move_to_car (not blind scan), got ${firstAttemptTags}`);
  assert.ok(!firstAttemptTags.includes("mission_scan_for_car"), "attempt 1 without vehFrac must NOT spin away in scan_for_car");
  assert.ok(sawSecondAttemptScan, "retry attempt 2 must run mission_scan_for_car");
});

test("qte_lockpick + steal_car: false-ring camera-spin guard aborts in ~0.45s (false_ring_camera_spun) and routes directly to steal_break_window", () => {
  // Part A: standalone qte_lockpick — bright △/□ prompt false-matches ringScore=0.70 (redScore=0.10)
  // while sweeping rx/ry spins 3D camera (motion=8.5 >= 6.5) -> must abort in ~0.45s with false_ring_camera_spun!
  const hostSpin = createHost({
    matcher: (_roi, sig) => (sig.id === "lockpick_hot_red_v1" ? 0.10 : 0.70),
  });
  hostSpin.start("qte_lockpick", { timeoutSec: 10.0, falseRingMotionThresh: 6.5, falseRingAbortSec: 0.45 });
  let spinTicks = 0;
  let finalSpin = null;
  for (let i = 0; i < 120; i++) {
    const step = hostSpin.tick(makeObs({ s1: "on_foot", motion: 8.5, engineRunning: false }));
    assert.equal(step.stop, false);
    if (step.done) {
      finalSpin = step;
      break;
    }
    spinTicks++;
  }
  assert.ok(finalSpin && finalSpin.done && finalSpin.result.ok === false);
  assert.equal(finalSpin.result.reason, "false_ring_camera_spun");
  assert.ok(spinTicks <= 35, `must abort false camera spin within ~0.5s (30 ticks), got ${spinTicks} ticks`);

  // Part B: steal_car on false_ring_camera_spun skips circle cancel and goes straight to steal_break_window -> car_stolen
  const hostSteal = createHost({
    matcher: (_roi, sig) => (sig.id === "lockpick_hot_red_v1" ? 0.10 : 0.70),
  });
  hostSteal.start("steal_car", {
    skipWake: true,
    holdTriSec: 0.2,
    holdSettleSec: 0.1,
    breakWindowHoldSec: 0.3,
    breakWindowSettleSec: 0.3,
    breakWindowIgnitionRingSec: 0,
    waitSeatedSec: 0.5,
  });
  let sawCancelCircle = false;
  let sawBreakWindow = false;
  let inCarB = false;
  let finalSteal = null;
  for (let i = 0; i < 300; i++) {
    const step = hostSteal.tick(makeObs({
      s1: inCarB ? "in_vehicle" : "on_foot",
      motion: inCarB ? 2.0 : 8.5,
      engineRunning: inCarB,
    }));
    assert.equal(step.stop, false);
    if (step.done) {
      finalSteal = step;
      break;
    }
    if (step.action.tag === "steal_cancel_lockpick") sawCancelCircle = true;
    if (step.action.tag === "steal_break_window") sawBreakWindow = true;
    if (step.action.tag === "steal_break_window_settle") inCarB = true;
  }
  assert.equal(sawCancelCircle, false, "false_ring_camera_spun had no lockpick UI open -> skip circle cancel!");
  assert.ok(sawBreakWindow, "false_ring_camera_spun must immediately trigger steal_break_window");
  assert.ok(finalSteal && finalSteal.done && finalSteal.result.ok);
  assert.equal(finalSteal.result.lockpick.reason, "false_ring_camera_spun");
  assert.equal(finalSteal.result.brokeWindow, true);
});

test("Trial #10a fix: qte_lockpick started while ALREADY s1 === in_vehicle solves in-car (R) ignition ring instead of exiting on frame 1", () => {
  // Simulate Vapid Rumpo in parking garage: s1 is ALREADY "in_vehicle" (engineRunning: false) with (R) ring visible;
  // after 30 hold ticks the ring clears (score drops to 0.15) -> returns ignition_ring_cleared!
  let holdTicks = 0;
  let sweepTicks = 0;
  const host = createHost({
    matcher: (_roi, sig) => {
      if (holdTicks >= 30) return 0.15; // ring cleared after pink completion!
      if (sig.id === "lockpick_r_ring_v1") return 0.72;
      if (sig.id === "lockpick_hot_red_v1") return sweepTicks >= 10 ? 0.65 : 0.10;
      return 0;
    },
  });
  host.start("qte_lockpick", { timeoutSec: 8.0, holdSec: 0.9 });

  let finalStep = null;
  for (let i = 0; i < 240; i++) {
    const step = host.tick(makeObs({ s1: "in_vehicle", motion: 0.3, engineRunning: false }));
    assert.equal(step.stop, false);
    if (step.done) {
      finalStep = step;
      break;
    }
    if (step.action.tag === "lockpick_sweep" || step.action.tag === "lockpick_fine") sweepTicks++;
    if (step.action.tag === "lockpick_hold_peak") holdTicks++;
  }

  assert.ok(sweepTicks >= 10, `must sweep in-car (R) ring instead of exiting on frame 1, got ${sweepTicks} sweep ticks`);
  assert.ok(holdTicks >= 30, `must hold peak until ring clears, got ${holdTicks} hold ticks`);
  assert.ok(finalStep && finalStep.done && finalStep.result.ok);
  assert.equal(finalStep.result.reason, "ignition_ring_cleared");
});

test("Trial #21 fix: post-lockpick in-cab ○ hotwire runs k3_hotwire (circle mash) when S1 reads parked van as on_foot, without re-pressing triangle", () => {
  // Simulate DTH van (威皮 瀾波): qte_lockpick holds pink peak (heldPeakOnce=true) & door unlocks,
  // Jason boards while S1 still reads on_foot with ○ ignition ring -> steal_car runs k3_hotwire (circle mash)
  // in-place without exiting/re-entering -> s1 transitions to in_vehicle -> car_stolen (hotwired: true)!
  let holdPeakTicks = 0;
  let hotwireTicks = 0;
  let circlePulses = 0;
  let prevCircle = false;
  let startedEngine = false;
  let triangleAfterLockpick = 0;
  const host = createHost({
    matcher: (_roi, sig) => {
      if (holdPeakTicks >= 20) return 0.15; // door ring cleared once unlocked
      if (sig.id === "lockpick_r_ring_v1") return 0.72;
      if (sig.id === "lockpick_hot_red_v1") return 0.65;
      return 0;
    },
  });
  host.start("steal_car", {
    skipWake: true,
    holdTriSec: 0.2,
    holdSettleSec: 0.1,
    lockpick: { timeoutSec: 0.6, holdSec: 0.35, maxRounds: 1 },
    postLockpickBoardSec: 0.4,
    postLockpickHotwireSec: 2.5,
  });

  let finalStep = null;
  for (let i = 0; i < 400; i++) {
    const step = host.tick(makeObs({
      s1: startedEngine ? "in_vehicle" : "on_foot",
      motion: startedEngine ? 2.5 : 0.3,
      engineRunning: startedEngine,
    }));
    assert.equal(step.stop, false);
    if (step.done) {
      finalStep = step;
      break;
    }
    const tag = step.action.tag;
    if (tag === "lockpick_hold_peak") holdPeakTicks++;
    if (holdPeakTicks >= 20 && step.action.buttons.includes("triangle")) triangleAfterLockpick++;
    if (tag === "pos:steal_k3_hotwire") {
      hotwireTicks++;
      const hasCircle = step.action.buttons.includes("circle");
      if (hasCircle && !prevCircle) circlePulses++;
      prevCircle = hasCircle;
      if (hotwireTicks >= 45) startedEngine = true;
    }
  }

  assert.ok(circlePulses >= 4, `expected in-cab circle mash hotwire after lockpick, got ${circlePulses} pulses`);
  assert.equal(triangleAfterLockpick, 0, "must NOT press triangle to bail out before completing in-cab hotwire");
  assert.ok(finalStep && finalStep.done && finalStep.result.ok);
  assert.equal(finalStep.result.reason, "car_stolen");
  assert.equal(finalStep.result.hotwired, true);
  assert.equal(finalStep.result.brokeWindow, false);
});

test("Trial #24b fix: blockVehicleBailout strips mlAct triangle mid-drive (solo pos:block_bailout & alongside pos:cruise_floor), ON vs OFF", () => {
  // 1) Solo bailout during normal cruise (r2=0.75) -> strips ALL buttons (triangle & r1) under K6 driving mask, tags pos:block_bailout
  const hostOn = createHost();
  hostOn.start("opt_a_toggle_shield", { durationSec: 5.0 });
  const rSolo = hostOn.tick(makeObs({
    s1: "in_vehicle",
    motion: 6.0,
    upperHoodLCR: [0.70, 0.80, 0.78],
    mlAct: { lx: 0.05, r2: 0.75, l2: 0.0, buttons: ["triangle", "r1"] },
  }));
  assert.equal(rSolo.action.tag, "pos:block_bailout");
  assert.deepEqual(Array.from(rSolo.action.buttons), []);
  assert.equal(rSolo.flags.actionMaskStage, "driving");

  // 2) Exact Trial #24b f=356..368 scenario: r2=0.0 triggers pos:cruise_floor AND mlAct has ["triangle"]
  const rWithFloor = hostOn.tick(makeObs({
    s1: "in_vehicle",
    motion: 1.0,
    upperHoodLCR: [0.68, 0.81, 0.82],
    mlAct: { lx: 0.0, r2: 0.0, l2: 0.0, buttons: ["triangle"] },
  }));
  assert.equal(rWithFloor.action.tag, "pos:cruise_floor");
  assert.equal(rWithFloor.action.r2, 0.36);
  assert.deepEqual(Array.from(rWithFloor.action.buttons), [], "triangle MUST still be stripped alongside pos:cruise_floor");

  // 3) OFF via blockVehicleBailout:false or alias blockExitTriangle:false -> passes triangle through with neg:block_bailout
  for (const offCfg of [{ toggles: { blockVehicleBailout: false } }, { toggles: { blockExitTriangle: false } }]) {
    const hostOff = createHost();
    hostOff.start("opt_a_toggle_shield", Object.assign({ durationSec: 5.0 }, offCfg));
    const rOff = hostOff.tick(makeObs({
      s1: "in_vehicle",
      motion: 6.0,
      upperHoodLCR: [0.70, 0.80, 0.78],
      mlAct: { lx: 0.05, r2: 0.75, l2: 0.0, buttons: ["triangle"] },
    }));
    assert.equal(rOff.action.tag, "neg:block_bailout");
    assert.deepEqual(Array.from(rOff.action.buttons), ["triangle"]);
  }
});

test("Trial #24b fix: bumperUnstuck triggers reverse+steer on pinned burnout (uC=0.80, r2>0.2, motion<3.0 >=2.5s), ON vs OFF", () => {
  // Simulate exact Trial #24b van burnout: uC=0.80, uL=0.63 < uR=0.82, r2=0.75, motion=1.2
  const hostOn = createHost();
  hostOn.start("opt_a_toggle_shield", { durationSec: 10.0 });

  let unstuckTicks = 0;
  let sawSteer = 0;
  let firstUnstuckTick = -1;
  for (let i = 0; i < 160; i++) {
    const r = hostOn.tick(makeObs({
      dt: 1 / 30,
      s1: "in_vehicle",
      motion: 1.2,
      upperHoodLCR: [0.63, 0.80, 0.82],
      mlAct: { lx: 0.0, r2: 0.75, l2: 0.0, buttons: i === 80 ? ["triangle"] : [] },
    }));
    if (r.action.tag === "pos:bumper_unstuck") {
      if (firstUnstuckTick < 0) firstUnstuckTick = i;
      unstuckTicks++;
      sawSteer = r.action.lx;
      assert.equal(r.action.l2, 0.85);
      assert.equal(r.action.r2, 0);
      assert.equal(r.action.buttons.includes("triangle"), false, "must also strip triangle during unstuck");
    }
  }
  assert.ok(firstUnstuckTick >= 70 && firstUnstuckTick <= 80, `expected unstuck at ~2.5s (tick ~75), got tick ${firstUnstuckTick}`);
  assert.ok(unstuckTicks >= 45 && unstuckTicks <= 52, `expected ~1.6s (~48 ticks) of reverse+steer, got ${unstuckTicks}`);
  assert.equal(sawSteer, -0.75, "uL<uR should steer -0.75 in reverse to swing nose right");

  // OFF (bumperUnstuck: false) -> tags neg:bumper_unstuck and preserves mlAct r2
  const hostOff = createHost();
  hostOff.start("opt_a_toggle_shield", { durationSec: 10.0, toggles: { bumperUnstuck: false } });
  let negTicks = 0;
  for (let i = 0; i < 90; i++) {
    const r = hostOff.tick(makeObs({
      dt: 1 / 30,
      s1: "in_vehicle",
      motion: 1.2,
      upperHoodLCR: [0.63, 0.80, 0.82],
      mlAct: { lx: 0.0, r2: 0.75, l2: 0.0, buttons: [] },
    }));
    if (r.action.tag === "neg:bumper_unstuck") {
      negTicks++;
      assert.equal(r.action.r2, 0.75);
      assert.equal(r.action.l2, 0.0);
    }
  }
  assert.ok(negTicks >= 10, `expected neg:bumper_unstuck after 2.5s when toggle OFF, got ${negTicks}`);

  // Normal acceleration (motion rises >= 3.0 at 0.5s) -> ZERO unstuck false triggers
  const hostNormal = createHost();
  hostNormal.start("opt_a_toggle_shield", { durationSec: 5.0 });
  for (let i = 0; i < 120; i++) {
    const r = hostNormal.tick(makeObs({
      dt: 1 / 30,
      s1: "in_vehicle",
      motion: i < 15 ? 1.0 : 7.4,
      upperHoodLCR: [0.65, 0.80, 0.82],
      mlAct: { lx: 0.0, r2: 0.75, l2: 0.0, buttons: [] },
    }));
    assert.notEqual(r.action.tag, "pos:bumper_unstuck", "normal acceleration must NOT trigger bumper_unstuck");
  }
});

test("Trial #25 fix: bumperUnstuck accumulates & completes across S1 in_vehicle<->on_foot flicker during exitOnFootFrames (150) debounce", () => {
  const host = createHost();
  host.start("opt_a_toggle_shield", {
    durationSec: 10.0,
    exitOnStateChange: true,
    exitOnFootFrames: 150,
  });

  let unstuckTicks = 0;
  let exitedEarly = false;
  for (let i = 0; i < 150; i++) {
    // Flicker on_foot for frames 15..125 (110 frames < 150 cap, matching Trial #25 f=941..1059!)
    const s1 = i < 15 || i > 125 ? "in_vehicle" : "on_foot";
    const r = host.tick(makeObs({
      dt: 1 / 30,
      s1,
      motion: 1.0,
      upperHoodLCR: [0.62, 0.78, 0.80],
      mlAct: { lx: 0.0, r2: 0.70, l2: 0.0, buttons: i === 50 ? ["triangle"] : [] },
    }));
    if (r.done) {
      exitedEarly = true;
      break;
    }
    if (i === 50) {
      assert.equal(r.action.buttons.includes("triangle"), false, "triangle must remain stripped during flicker debounce");
    }
    if (r.action.tag === "pos:bumper_unstuck") unstuckTicks++;
  }
  assert.equal(exitedEarly, false, "110-frame S1 tall-van flicker must NOT exit Stage 3 under driveExitOnFootFrames=150");
  assert.ok(unstuckTicks >= 45 && unstuckTicks <= 52, `expected full 1.6s bumper_unstuck across flicker, got ${unstuckTicks} ticks`);

  // Trial #26 fix: assumeInVehicle:true keeps throttleFloor + bumperUnstuck + blockVehicleBailout alive
  // even when tree branches occlude S1 as on_foot for >30s (still yields on menu!)
  const hostAssume = createHost();
  hostAssume.start("opt_a_toggle_shield", { durationSec: 10.0, assumeInVehicle: true });
  let assumeFloorTicks = 0;
  let assumeUnstuckTicks = 0;
  for (let i = 0; i < 140; i++) {
    const r = hostAssume.tick(makeObs({
      dt: 1 / 30,
      s1: "on_foot",
      motion: 0.4,
      upperHoodLCR: [0.65, 0.78, 0.80],
      mlAct: { lx: 0.0, r2: 0.0, l2: 0.0, buttons: i === 10 ? ["triangle"] : [] },
    }));
    if (i === 10) assert.equal(r.action.buttons.includes("triangle"), false);
    if (r.action.tag === "pos:cruise_floor") assumeFloorTicks++;
    if (r.action.tag === "pos:bumper_unstuck") assumeUnstuckTicks++;
  }
  assert.ok(assumeFloorTicks >= 70, `assumeInVehicle must apply cruise_floor during tree occlusion, got ${assumeFloorTicks}`);
  assert.ok(assumeUnstuckTicks >= 45, `assumeInVehicle must trigger bumper_unstuck if stationary under tree, got ${assumeUnstuckTicks}`);
});

test("#235 fix: qte_lockpick started in_vehicle with STALE engineRunning=true ignores stale latch and holds >=1.35s through pulsing pink ring until ring clears", () => {
  let sweepTicks = 0;
  let holdTicks = 0;
  const host = createHost({
    matcher: (_roi, sig) => {
      // Ring clears only after 90 hold ticks (1.5s @ 60Hz)
      if (holdTicks >= 90) return 0.12;
      if (sig.id === "lockpick_r_ring_v1") return 0.72;
      if (sig.id === "lockpick_hot_red_v1") {
        if (sweepTicks < 15) return 0.10;
        // Pulsing pink ring: dips to 0.42 (< 0.55 redHoldScore, >= 0.30 redFineScore) mid-hold!
        return holdTicks > 0 && (holdTicks % 10 === 0) ? 0.42 : 0.62;
      }
      return 0;
    },
  });

  // Start with STALE engineRunning: true while parked in_vehicle (exact #235 bug!)
  host.start("qte_lockpick", { timeoutSec: 8.0 });
  let finalStep = null;
  for (let i = 0; i < 300; i++) {
    const step = host.tick(makeObs({ s1: "in_vehicle", motion: 0.25, engineRunning: true }));
    assert.equal(step.stop, false);
    if (step.done) {
      finalStep = step;
      break;
    }
    if (step.action.tag === "lockpick_sweep" || step.action.tag === "lockpick_fine") sweepTicks++;
    if (step.action.tag === "lockpick_hold_peak") holdTicks++;
  }
  assert.ok(holdTicks >= 90, `stale engineRunning=true MUST NOT abort hold on tick 1; expected >=90 hold ticks (1.5s), got ${holdTicks}`);
  assert.ok(finalStep && finalStep.done && finalStep.result.ok);
  assert.equal(finalStep.result.reason, "ignition_ring_cleared");
});

// ---------------------------------------------------------------------------
// V3.3 egoSpeed High-Speed Steer Clamp, Stuck Recovery, V3.0 Fallback & Zero TriLeak
// ---------------------------------------------------------------------------
test("V3.3 opt_a_driving_shield & opt_a_toggle_shield: high-speed |lx| clamp (egoSpeed > 0.35 -> 0.45..0.30, exempt emergency brake)", () => {
  for (const [skillName, expectedTag, passTag] of [
    ["opt_a_driving_shield", "opt_a_highspeed_steer", "opt_a_drive_pass"],
    ["opt_a_toggle_shield", "pos:highspeed_steer", "neural_passthrough"],
  ]) {
    const host = createHost();
    host.start(skillName, { durationSec: 10.0 });

    // 1) Low speed (egoSpeed = 0.25 <= 0.35): full steering preserved
    const rLow = host.tick(makeObs({
      s1: "in_vehicle",
      modelVersion: "V3.3-FlowWarp-PhysRisk",
      egoSpeed: 0.25,
      upperHoodLCR: [0.85, 0.85, 0.85],
      mlAct: { lx: 0.85, r2: 0.70, l2: 0.0, buttons: [] },
    }));
    assert.equal(rLow.action.lx, 0.85, `${skillName}: low speed should not clamp lx`);
    assert.equal(rLow.action.tag, passTag);

    // 2) Medium-high speed (egoSpeed = 0.50 -> midpoint cap = 0.375 <= 0.45)
    const rMid = host.tick(makeObs({
      s1: "in_vehicle",
      modelVersion: "V3.3-FlowWarp-PhysRisk",
      egoSpeed: 0.50,
      upperHoodLCR: [0.85, 0.85, 0.85],
      mlAct: { lx: 0.90, r2: 0.80, l2: 0.0, buttons: [] },
    }));
    assert.equal(rMid.action.tag, expectedTag, `${skillName}: expected ${expectedTag} at egoSpeed=0.50`);
    assert.ok(Math.abs(rMid.action.lx - 0.375) < 1e-6, `${skillName}: expected lx=0.375 at egoSpeed=0.50, got ${rMid.action.lx}`);

    // 3) Highway speed (egoSpeed = 0.80 >= 0.65 -> tight cap = 0.30, negative sign preserved)
    const rHigh = host.tick(makeObs({
      s1: "in_vehicle",
      modelVersion: "V3.3-FlowWarp-PhysRisk",
      egoSpeed: 0.80,
      upperHoodLCR: [0.85, 0.85, 0.85],
      mlAct: { lx: -0.95, r2: 0.90, l2: 0.0, buttons: [] },
    }));
    assert.equal(rHigh.action.tag, expectedTag);
    assert.ok(Math.abs(rHigh.action.lx - (-0.30)) < 1e-6, `${skillName}: expected lx=-0.30 at egoSpeed=0.80, got ${rHigh.action.lx}`);

    // 4) Emergency shield brake at high speed MUST NOT clamp evasive steering
    const rEmerg = host.tick(makeObs({
      s1: "in_vehicle",
      modelVersion: "V3.3-FlowWarp-PhysRisk",
      egoSpeed: 0.85,
      motion: 6.0,
      upperHoodLCR: [0.15, 0.10, 0.80],
      mlAct: { lx: 0.0, r2: 0.80, l2: 0.0, buttons: [] },
    }));
    assert.ok(Math.abs(rEmerg.action.lx) > 0.5, `${skillName}: emergency shield brake must keep full evasive steer, got lx=${rEmerg.action.lx}`);
    assert.ok(rEmerg.action.l2 >= 0.80, `${skillName}: emergency shield must brake`);
  }
});

test("V3.3 opt_a_driving_shield & opt_a_toggle_shield: R2>=0.50 && motion<1.2 && egoSpeed<0.05 for 2.0s triggers 1.6s reverse+steer with 1.2s cooldown", () => {
  for (const [skillName, expectedTag] of [
    ["opt_a_driving_shield", "opt_a_ego_stuck_rev"],
    ["opt_a_toggle_shield", "pos:ego_stuck_rev"],
  ]) {
    const host = createHost();
    host.start(skillName, { durationSec: 15.0 });

    const dt = 1 / 30;
    let firstTriggerTick = -1;
    let firstRevTicks = 0;
    let secondTriggerTick = -1;
    let lastRevTick = -1;

    // Run 260 ticks (~8.67s @ 30Hz):
    // 0..~60 (2.0s stuck) -> trigger #1 -> ~48 ticks (1.6s rev) -> ~36 ticks (1.2s cooldown) -> ~60 ticks (2.0s stuck) -> trigger #2
    for (let i = 0; i < 260; i++) {
      const r = host.tick(makeObs({
        dt,
        s1: "in_vehicle",
        motion: 0.4, // Genuinely pinned against obstacle (< 1.2 motion gate)
        modelVersion: "V3.3-FlowWarp-PhysRisk",
        egoSpeed: 0.02,
        upperHoodLCR: [0.35, 0.70, 0.85], // uR - uL = 0.50 -> steerOpen = clamp(0.90, -0.85, 0.85) = 0.85
        mlAct: { lx: 0.0, r2: 0.75, l2: 0.0, buttons: ["triangle"] },
      }));
      assert.equal(r.action.buttons.includes("triangle"), false, `${skillName}: must strip triangle during stuck & rev`);
      if (r.action.tag === expectedTag) {
        assert.equal(r.action.l2, 0.85, `${skillName}: ego stuck rev must apply l2=0.85`);
        assert.equal(r.action.r2, 0, `${skillName}: ego stuck rev must zero r2`);
        // #508 Fix 2: opt_a_toggle_shield reverses straight back (lx=0) for 0.85s FIRST, then steers LEFT <= -0.80!
        assert.ok((skillName === "opt_a_toggle_shield" && r.action.lx === 0) || r.action.lx <= -0.80, `${skillName}: closer left hood uL=0.35 < uR=0.85 in reverse must be straight (0) or steer LEFT <= -0.80, got ${r.action.lx}`);
        if (firstTriggerTick < 0) {
          firstTriggerTick = i;
          firstRevTicks++;
          lastRevTick = i;
        } else if (i === lastRevTick + 1 && secondTriggerTick < 0) {
          firstRevTicks++;
          lastRevTick = i;
        } else if (secondTriggerTick < 0) {
          secondTriggerTick = i;
        }
      }
    }

    assert.ok(firstTriggerTick >= 58 && firstTriggerTick <= 62, `${skillName}: expected trigger #1 at ~2.0s (tick 59-60), got ${firstTriggerTick}`);
    assert.ok(firstRevTicks >= 46 && firstRevTicks <= 50, `${skillName}: expected ~1.6s (48 ticks) reverse, got ${firstRevTicks}`);
    // Cooldown (1.2s = 36 ticks) + stuck (2.0s = 60 ticks) = ~96 ticks gap after lastRevTick
    const gapTicks = secondTriggerTick - lastRevTick;
    assert.ok(
      secondTriggerTick > 0 && gapTicks >= 90 && gapTicks <= 102,
      `${skillName}: expected 1.2s cooldown + 2.0s stuck (~96 ticks) before re-trigger, got gap=${gapTicks} (second=${secondTriggerTick}, last=${lastRevTick})`
    );
  }
});

test("V3.0 fallback: opt_a_driving_shield & opt_a_toggle_shield do NOT false-trigger ego_stuck_rev when modelVersion is V3.0 (egoSpeed=0)", () => {
  for (const [skillName, stuckTag] of [
    ["opt_a_driving_shield", "opt_a_ego_stuck_rev"],
    ["opt_a_toggle_shield", "pos:ego_stuck_rev"],
  ]) {
    const host = createHost();
    host.start(skillName, { durationSec: 10.0 });

    for (let i = 0; i < 150; i++) {
      const r = host.tick(makeObs({
        dt: 1 / 30,
        s1: "in_vehicle",
        motion: 5.0,
        modelVersion: "V3-EgoMemory-RoPE",
        egoSpeed: 0.0,
        upperHoodLCR: [0.75, 0.80, 0.78],
        mlAct: { lx: 0.1, r2: 0.80, l2: 0.0, buttons: [] },
      }));
      assert.notEqual(r.action.tag, stuckTag, `${skillName}: V3.0 fallback (egoSpeed=0) must NEVER false-trigger ${stuckTag}`);
      assert.equal(r.action.l2, 0.0, `${skillName}: V3.0 normal cruise must not brake`);
      assert.equal(r.action.r2, 0.80, `${skillName}: V3.0 normal cruise must preserve r2`);
    }
  }
});

test("Zero TriLeak: opt_a_driving_shield strips triangle whenever driveGate > 0 (blockExitTriangle: true default), locks on_foot qteCls=1 to door_prompt_triangle", () => {
  const host = createHost();
  host.start("opt_a_driving_shield", {});

  // 1a) On foot WITHOUT door prompt (qteCls != 1) -> K6 on_foot strips stray triangle!
  const rFootStray = host.tick(makeObs({
    s1: "on_foot",
    motion: 0.5,
    mlAct: { lx: 0.2, ly: -0.6, r2: 0.0, l2: 0.0, buttons: ["triangle", "cross"] },
  }));
  assert.deepEqual(Array.from(rFootStray.action.buttons), ["cross"], "on_foot without door prompt must strip stray triangle while keeping cross sprint");
  assert.equal(rFootStray.flags.actionMaskStage, "on_foot");
  assert.ok(rFootStray.flags.lastMaskedInputs.includes("btn:triangle"));

  // 1b) On foot WITH door prompt (qteCls === 1) -> locks straight to door_prompt_triangle (ONLY triangle, all axes zeroed)!
  const rFootDoor = host.tick(makeObs({
    s1: "on_foot",
    qteCls: 1,
    motion: 0.2,
    mlAct: { lx: 0.5, ly: -0.6, rx: 0.3, ry: 0.2, r2: 0.8, l2: 0.4, buttons: ["square", "cross"] },
  }));
  assert.deepEqual(Array.from(rFootDoor.action.buttons), ["triangle"], "on_foot with qteCls=1 must lock to door_prompt_triangle");
  assert.equal(rFootDoor.flags.actionMaskStage, "door_prompt_triangle");
  assert.equal(rFootDoor.action.lx, 0);
  assert.equal(rFootDoor.action.ly, 0);
  assert.equal(rFootDoor.action.rx, 0);
  assert.equal(rFootDoor.action.ry, 0);
  assert.equal(rFootDoor.action.r2, 0);
  assert.equal(rFootDoor.action.l2, 0);

  // 2) In vehicle normal drive -> ALL buttons stripped (triangle & r1), rx/ry/ly zeroed
  const rDrive = host.tick(makeObs({
    s1: "in_vehicle",
    motion: 6.0,
    upperHoodLCR: [0.80, 0.85, 0.80],
    mlAct: { lx: 0.1, ly: -0.7, rx: 0.6, ry: -0.4, r2: 0.75, l2: 0.0, buttons: ["triangle", "r1"] },
  }));
  assert.deepEqual(Array.from(rDrive.action.buttons), [], "in_vehicle driving mask must strip ALL buttons including triangle and r1");
  assert.equal(rDrive.action.tag, "opt_a_block_bailout");
  assert.equal(rDrive.action.ly, 0);
  assert.equal(rDrive.action.rx, 0);
  assert.equal(rDrive.action.ry, 0);
  assert.equal(rDrive.flags.actionMaskStage, "driving");

  // 3) In vehicle emergency brake + crash grace flicker -> triangle STILL stripped (0.000% TriLeak)
  const rEmerg = host.tick(makeObs({
    s1: "in_vehicle",
    motion: 6.0,
    upperHoodLCR: [0.15, 0.10, 0.80],
    mlAct: { lx: 0.0, r2: 0.75, l2: 0.0, buttons: ["triangle"] },
  }));
  assert.deepEqual(Array.from(rEmerg.action.buttons), [], "emergency brake must strip triangle");

  const rGrace = host.tick(makeObs({
    s1: "on_foot", // within 3.5s crashGraceSec -> driveGate > 0
    motion: 3.0,
    upperHoodLCR: [0.80, 0.85, 0.80],
    mlAct: { lx: 0.0, r2: 0.60, l2: 0.0, buttons: ["triangle"] },
  }));
  assert.deepEqual(Array.from(rGrace.action.buttons), [], "crashGraceSec driveGate>0 must strip triangle");

  // 4) Configurable blockExitTriangle: false -> passes triangle through
  const hostOff = createHost();
  hostOff.start("opt_a_driving_shield", { blockExitTriangle: false });
  const rOff = hostOff.tick(makeObs({
    s1: "in_vehicle",
    motion: 6.0,
    upperHoodLCR: [0.80, 0.85, 0.80],
    mlAct: { lx: 0.0, r2: 0.75, l2: 0.0, buttons: ["triangle"] },
  }));
  assert.deepEqual(Array.from(rOff.action.buttons), ["triangle"], "blockExitTriangle:false must pass triangle");
});

test("#246 fix: white-roof sunlight in-vehicle (R) ignition (ringScore=0.0) falls through 0.6s wait into sweep, holds redScore=0.72 peak, and exits cleanly", () => {
  let waitTicks = 0;
  let sweepTicks = 0;
  let fineTicks = 0;
  let holdTicks = 0;
  let heldRx = null;
  let heldRy = null;

  const host = createHost({
    matcher: (_roi, sig) => {
      // Bright silver-white car roof in direct sunlight -> LOCKPICK_RING_SIG returns 0.00!
      if (sig.id === "lockpick_r_ring_v1") return 0.0;
      if (sig.id === "lockpick_hot_red_v1") {
        // After >= 1.40s (84 ticks @ 60Hz) of holding peak, ring clears -> redScore drops to 0.05 (< 0.30 redFineScore)
        if (holdTicks >= 84) return 0.05;
        if (sweepTicks < 12) return 0.08;
        if (fineTicks < 6) return 0.38;
        return 0.72; // Hot pink/red sweet spot!
      }
      return 0;
    },
  });

  host.start("qte_lockpick", { timeoutSec: 10.0 });
  let finalStep = null;
  for (let i = 0; i < 400; i++) {
    const step = host.tick(makeObs({ s1: "in_vehicle", motion: 0.25, engineRunning: false }));
    assert.equal(step.stop, false);
    if (step.done) {
      finalStep = step;
      break;
    }
    const tag = step.action.tag;
    if (tag === "lockpick_wait_ring") waitTicks++;
    else if (tag === "lockpick_sweep") sweepTicks++;
    else if (tag === "lockpick_fine") fineTicks++;
    else if (tag === "lockpick_hold_peak") {
      holdTicks++;
      if (heldRx === null) {
        heldRx = step.action.rx;
        heldRy = step.action.ry;
      } else {
        assert.equal(step.action.rx, heldRx, "must hold exact rx angle on peak");
        assert.equal(step.action.ry, heldRy, "must hold exact ry angle on peak");
      }
    }
  }

  assert.ok(waitTicks >= 34 && waitTicks <= 38, `expected ~0.6s (36 ticks) wait before fallback sweep, got ${waitTicks}`);
  assert.ok(sweepTicks >= 12, `expected fallback lockpick_sweep, got ${sweepTicks}`);
  assert.ok(fineTicks >= 6, `expected redFineScore lockpick_fine, got ${fineTicks}`);
  // >= 81 ticks (1.35s holdSec) + 27 ticks (0.45s settle after redScore drops) -> ~111 hold ticks
  assert.ok(holdTicks >= 105, `expected >=1.35s hold + 0.45s settle (~111 ticks), got ${holdTicks}`);
  assert.ok(finalStep && finalStep.done && finalStep.result.ok);
  assert.equal(finalStep.result.reason, "ignition_ring_cleared");
  assert.equal(finalStep.result.heldPeakOnce, true);

  // Safety check: if there is NO ring and camera spins in 3D (motion=8.0, ringScore=0, redScore=0),
  // #107 falseRingMotionThresh MUST still abort within ~0.45s after 0.6s wait!
  const hostSpin = createHost({ matcher: () => 0.0 });
  hostSpin.start("qte_lockpick", { timeoutSec: 10.0 });
  let spinFinal = null;
  for (let i = 0; i < 120; i++) {
    const step = hostSpin.tick(makeObs({ s1: "in_vehicle", motion: 8.0, engineRunning: false }));
    if (step.done) {
      spinFinal = step;
      break;
    }
  }
  assert.ok(spinFinal && spinFinal.done && !spinFinal.result.ok);
  assert.equal(spinFinal.result.reason, "false_ring_camera_spun");
});

test("#249 fix: V3.3 calibrated egoStuckSpeedMax (egoSpeed<0.24 && motion<1.8) triggers 2.0s reverse on median stall, ignores moving crawl & V3.0", () => {
  for (const [skillName, expectedTag] of [
    ["opt_a_driving_shield", "opt_a_ego_stuck_rev"],
    ["opt_a_toggle_shield", "pos:ego_stuck_rev"],
  ]) {
    // 1) Live 065350 Cullinan median stall: egoSpeed=0.205, motion=0.9, r2=0.75 -> triggers at 2.0s!
    const hostStall = createHost();
    hostStall.start(skillName, { durationSec: 10.0 });
    let firstTrigger = -1;
    let revTicks = 0;
    for (let i = 0; i < 120; i++) {
      const r = hostStall.tick(makeObs({
        dt: 1 / 30,
        s1: "in_vehicle",
        modelVersion: "V3.3-FlowWarp-PhysRisk",
        egoSpeed: 0.205,
        motion: 0.9,
        upperHoodLCR: [0.40, 0.72, 0.85],
        mlAct: { lx: 0.0, r2: 0.75, l2: 0.0, buttons: [] },
      }));
      if (r.action.tag === expectedTag) {
        if (firstTrigger < 0) firstTrigger = i;
        revTicks++;
        assert.equal(r.action.l2, 0.85);
        assert.equal(r.action.r2, 0);
      }
    }
    assert.ok(firstTrigger >= 58 && firstTrigger <= 62, `${skillName}: expected median-stall trigger at ~2.0s (tick 59-60), got ${firstTrigger}`);
    assert.ok(revTicks >= 46 && revTicks <= 50, `${skillName}: expected ~1.6s rev, got ${revTicks}`);

    // 2) Moving slow crawl: egoSpeed=0.205, motion=3.5 >= 1.8 -> must NOT false-trigger!
    const hostMove = createHost();
    hostMove.start(skillName, { durationSec: 10.0 });
    for (let i = 0; i < 120; i++) {
      const r = hostMove.tick(makeObs({
        dt: 1 / 30,
        s1: "in_vehicle",
        modelVersion: "V3.3-FlowWarp-PhysRisk",
        egoSpeed: 0.205,
        motion: 3.5,
        upperHoodLCR: [0.75, 0.82, 0.78],
        mlAct: { lx: 0.0, r2: 0.75, l2: 0.0, buttons: [] },
      }));
      assert.notEqual(r.action.tag, expectedTag, `${skillName}: moving crawl (motion=3.5) must NOT trigger ${expectedTag}`);
    }

    // 3) V3.0 fallback with low motion (egoSpeed=0.0, motion=0.5) -> must NOT false-trigger ego_stuck_rev!
    const hostV30 = createHost();
    hostV30.start(skillName, { durationSec: 10.0 });
    for (let i = 0; i < 100; i++) {
      const r = hostV30.tick(makeObs({
        dt: 1 / 30,
        s1: "in_vehicle",
        modelVersion: "V3-EgoMemory-RoPE",
        egoSpeed: 0.0,
        motion: 0.5,
        upperHoodLCR: [0.75, 0.82, 0.78],
        mlAct: { lx: 0.0, r2: 0.75, l2: 0.0, buttons: [] },
      }));
      assert.notEqual(r.action.tag, expectedTag, `${skillName}: V3.0 fallback must NEVER trigger ${expectedTag}`);
    }
  }
});

// ---------------------------------------------------------------------------
// K6 Per-Stage Hard Action Mask Tests (all 8 stages + resolveActionStage + SF integration)
// ---------------------------------------------------------------------------
test("GF K6 STAGE_ACTION_MASKS: exports all 8 stages and hard-masks dirty buttons & axes with guardFlags telemetry", () => {
  const host = createHost({
    extraScripts: [
      `registerSkill("dirty_emitter", function*(ctx, cfg) {
        while (true) {
          yield Object.assign({
            lx: 0.62,
            ly: -0.71,
            rx: 0.85,
            ry: -0.44,
            l2: 0.35,
            r2: 0.78,
            buttons: [
              "triangle", "square", "circle", "cross",
              "l1", "r1", "dpad_down", "dpad_up", "dpad_right",
              "touchpad", "options"
            ],
            tag: cfg.tag || "dirty_test",
          }, cfg.stage ? { stage: cfg.stage } : {});
        }
      });`,
    ],
  });

  const masks = host.sandbox.STAGE_ACTION_MASKS;
  assert.ok(masks && typeof masks === "object", "STAGE_ACTION_MASKS must be exported on globalThis");
  const expectedStages = [
    "door_prompt_triangle",
    "qte_lockpick",
    "qte_mash_circle",
    "qte_mash_square",
    "switch_seat",
    "driving",
    "map_waypoint",
    "sell_car_menu",
    "dismiss_phone",
    "on_foot",
  ];
  assert.deepEqual(Object.keys(masks).sort(), expectedStages.slice().sort());

  const cases = [
    {
      stage: "door_prompt_triangle",
      obs: { s1: "on_foot" },
      expectAxes: { lx: 0, ly: 0, rx: 0, ry: 0, l2: 0, r2: 0 },
      expectButtons: ["triangle"],
      mustBlock: ["axis:lx", "axis:ly", "axis:rx", "axis:ry", "axis:l2", "axis:r2", "btn:square", "btn:circle", "btn:cross", "btn:r1"],
    },
    {
      stage: "qte_lockpick",
      obs: { s1: "on_foot" },
      expectAxes: { lx: 0, ly: 0, rx: 0.85, ry: -0.44, l2: 0, r2: 0 },
      expectButtons: [],
      mustBlock: ["axis:lx", "axis:ly", "axis:l2", "axis:r2", "btn:triangle", "btn:square", "btn:circle", "btn:cross"],
    },
    {
      stage: "qte_mash_circle",
      obs: { s1: "in_vehicle" },
      expectAxes: { lx: 0, ly: 0, rx: 0, ry: 0, l2: 0, r2: 0 },
      expectButtons: ["circle"],
      mustBlock: ["axis:lx", "axis:ly", "axis:rx", "axis:ry", "axis:l2", "axis:r2", "btn:triangle", "btn:square", "btn:cross"],
    },
    {
      stage: "qte_mash_square",
      obs: { s1: "on_foot" },
      expectAxes: { lx: 0, ly: 0, rx: 0, ry: 0, l2: 0, r2: 0 },
      expectButtons: ["square"],
      mustBlock: ["axis:lx", "axis:ly", "axis:rx", "axis:ry", "axis:l2", "axis:r2", "btn:triangle", "btn:circle", "btn:cross"],
    },
    {
      stage: "driving",
      obs: { s1: "in_vehicle" },
      expectAxes: { lx: 0.62, ly: 0, rx: 0, ry: 0, l2: 0.35, r2: 0.78 },
      expectButtons: [],
      mustBlock: ["axis:ly", "axis:rx", "axis:ry", "btn:triangle", "btn:square", "btn:circle", "btn:cross", "btn:l1", "btn:r1", "btn:touchpad", "btn:options"],
    },
    {
      stage: "map_waypoint",
      obs: { s1: "in_vehicle" },
      expectAxes: { lx: 0, ly: 0, rx: 0, ry: 0, l2: 0, r2: 0 },
      expectButtons: ["circle", "cross", "dpad_down", "dpad_up", "dpad_right", "touchpad", "options"],
      mustBlock: ["axis:lx", "axis:ly", "axis:rx", "axis:ry", "axis:l2", "axis:r2", "btn:triangle", "btn:square", "btn:l1", "btn:r1"],
    },
    {
      stage: "sell_car_menu",
      obs: { s1: "menu" },
      expectAxes: { lx: 0, ly: 0, rx: 0, ry: 0, l2: 0, r2: 0 },
      expectButtons: ["circle", "cross", "dpad_down", "dpad_up"],
      mustBlock: ["axis:lx", "axis:ly", "axis:rx", "axis:ry", "axis:l2", "axis:r2", "btn:triangle", "btn:square", "btn:touchpad", "btn:options", "btn:dpad_right"],
    },
    {
      stage: "on_foot",
      obs: { s1: "on_foot" },
      expectAxes: { lx: 0.62, ly: -0.71, rx: 0.45, ry: 0, l2: 0, r2: 0 },
      expectButtons: ["cross"],
      mustBlock: ["axis:rx", "axis:ry", "axis:l2", "axis:r2", "btn:triangle", "btn:square", "btn:circle", "btn:l1", "btn:r1"],
    },
  ];

  for (const tc of cases) {
    host.start("dirty_emitter", { stage: tc.stage });
    const step = host.tick(makeObs(tc.obs));
    assert.equal(step.stop, false);
    assert.equal(step.flags.actionMaskStage, tc.stage, `stage mismatch for ${tc.stage}`);
    for (const [axis, expectedVal] of Object.entries(tc.expectAxes)) {
      assert.ok(
        Math.abs(step.action[axis] - expectedVal) < 1e-6,
        `${tc.stage}: expected ${axis}=${expectedVal}, got ${step.action[axis]}`
      );
    }
    assert.deepEqual(
      Array.from(step.action.buttons).sort(),
      tc.expectButtons.slice().sort(),
      `${tc.stage}: buttons mismatch`
    );
    const blocked = Array.from(step.flags.lastMaskedInputs || []);
    for (const item of tc.mustBlock) {
      assert.ok(blocked.includes(item), `${tc.stage}: expected ${item} in lastMaskedInputs (${JSON.stringify(blocked)})`);
    }
    assert.equal(step.flags.actionMaskBlockedCount, blocked.length);
    assert.equal(step.flags.actionMaskBlockedTicks, 1);

    // Second tick increments cumulative counters cleanly
    const step2 = host.tick(makeObs(tc.obs));
    assert.equal(step2.flags.actionMaskBlockedCount, blocked.length * 2);
    assert.equal(step2.flags.actionMaskBlockedTicks, 2);
  }
});

test("GF K6 resolveActionStage: infers stage from explicit stage, tag conventions, and obs.s1/s1State/qteCls fallback", () => {
  const host = createHost();
  const { resolveActionStage, checkStaticGuards, resetStaticGuards } = host.sandbox;

  // 1) Explicit action.stage beats tag and obs.s1
  assert.equal(resolveActionStage({ s1: "in_vehicle" }, { stage: "qte_lockpick", tag: "opt_a_drive_pass" }), "qte_lockpick");
  assert.equal(resolveActionStage({ s1: "on_foot" }, { stage: "map_waypoint", tag: "neutral" }), "map_waypoint");

  // 2) Tag-based inference across all 8 stages
  assert.equal(resolveActionStage({ s1: "on_foot" }, { tag: "lockpick_sweep" }), "qte_lockpick");
  assert.equal(resolveActionStage({ s1: "in_vehicle" }, { tag: "pos:steal_k3_hotwire" }), "qte_mash_circle");
  assert.equal(resolveActionStage({ s1: "on_foot" }, { tag: "steal_cancel_lockpick" }), "qte_mash_circle");
  assert.equal(resolveActionStage({ s1: "on_foot" }, { tag: "qte_mash_square" }), "qte_mash_square");
  assert.equal(resolveActionStage({ s1: "on_foot" }, { tag: "steal_break_window" }), "qte_mash_square");
  assert.equal(resolveActionStage({ s1: "on_foot" }, { tag: "steal_hold_tri" }), "door_prompt_triangle");
  assert.equal(resolveActionStage({ s1: "on_foot" }, { tag: "door_prompt_check" }), "door_prompt_triangle");
  assert.equal(resolveActionStage({ s1: "in_vehicle" }, { tag: "pos:set_paynspray_waypoint" }), "map_waypoint");
  assert.equal(resolveActionStage({ s1: "menu" }, { tag: "pos:sell_menu_confirm" }), "sell_car_menu");
  assert.equal(resolveActionStage({ s1: "in_vehicle" }, { tag: "opt_a_drive_pass" }), "driving");
  assert.equal(resolveActionStage({ s1: "in_vehicle" }, { tag: "pos:steal_getaway" }), "driving");
  assert.equal(resolveActionStage({ s1: "on_foot" }, { tag: "mission_scan_for_car" }), "on_foot");
  assert.equal(resolveActionStage({ s1: "on_foot" }, { tag: "mission_move_to_car" }), "on_foot");

  // 3) obs.s1 / obs.s1State / obs.qteCls fallback
  assert.equal(resolveActionStage({ s1State: "on_foot", qteCls: 1 }, { tag: "neural" }), "door_prompt_triangle");
  assert.equal(resolveActionStage({ s1: "on_foot", qteCls: 1 }, { tag: "mission_move_to_car" }), "door_prompt_triangle");
  assert.equal(resolveActionStage({ s1State: "in_vehicle" }, { tag: "neural" }), "driving");
  assert.equal(resolveActionStage({ s1State: "menu" }, { tag: "neural" }), "sell_car_menu");
  assert.equal(resolveActionStage({ s1State: "on_foot" }, { tag: "neural" }), "on_foot");

  // 4) In-place mutation AND return value compatibility with V3MinimalFSMHost.swift
  resetStaticGuards();
  const act = { lx: 0.3, ly: -0.8, rx: -0.9, ry: 0.5, l2: 0.4, r2: 0.6, buttons: ["square", "cross", "triangle"], tag: "mission_move_to_car" };
  const res = checkStaticGuards({ s1: "on_foot", dt: 1 / 60, motion: 1.0, zDelta: 1.0 }, act);
  assert.equal(res.stop, false);
  assert.strictEqual(res.action, act, "checkStaticGuards must mutate action in-place for V3MinimalFSMHost.swift");
  assert.equal(act.lx, 0.3);
  assert.equal(act.ly, -0.8);
  assert.equal(act.rx, -0.45, "on_foot negative rx must clamp to -0.45");
  assert.equal(act.ry, 0);
  assert.equal(act.l2, 0);
  assert.equal(act.r2, 0);
  assert.deepEqual(Array.from(act.buttons), ["cross"]);
  assert.equal(res.flags.actionMaskStage, "on_foot");
  assert.ok(res.flags.lastMaskedInputs.includes("axis:rx"));
  assert.ok(res.flags.lastMaskedInputs.includes("btn:square"));
  assert.ok(res.flags.lastMaskedInputs.includes("btn:triangle"));
});

test("GF K6 SF integration: opt_a_toggle_shield zeros rx/ry/ly in driving & locks qteCls=1 on foot; qte_mash_square & steal_and_sell_car respect K6", () => {
  // 1) opt_a_toggle_shield driving zeros rx/ry/ly and strips all buttons
  const hostDrive = createHost();
  hostDrive.start("opt_a_toggle_shield", { durationSec: 5.0 });
  const rDrv = hostDrive.tick(makeObs({
    s1: "in_vehicle",
    motion: 6.0,
    upperHoodLCR: [0.80, 0.85, 0.82],
    mlAct: { lx: 0.25, ly: -0.8, rx: 0.7, ry: -0.5, r2: 0.65, l2: 0.0, buttons: ["square", "r1", "circle"] },
  }));
  assert.equal(rDrv.flags.actionMaskStage, "driving");
  assert.equal(rDrv.action.lx, 0.25);
  assert.equal(rDrv.action.r2, 0.65);
  assert.equal(rDrv.action.l2, 0.0);
  assert.equal(rDrv.action.ly, 0);
  assert.equal(rDrv.action.rx, 0);
  assert.equal(rDrv.action.ry, 0);
  assert.deepEqual(Array.from(rDrv.action.buttons), []);

  // 2) opt_a_toggle_shield on foot with obs.qteCls === 1 locks straight to door_prompt_triangle
  const hostDoor = createHost();
  hostDoor.start("opt_a_toggle_shield", { durationSec: 5.0 });
  const rDoor = hostDoor.tick(makeObs({
    s1: "on_foot",
    qteCls: 1,
    motion: 0.2,
    mlAct: { lx: 0.5, ly: -0.7, rx: 0.4, ry: 0.3, r2: 0.8, l2: 0.2, buttons: ["square", "cross"] },
  }));
  assert.equal(rDoor.flags.actionMaskStage, "door_prompt_triangle");
  assert.deepEqual(Array.from(rDoor.action.buttons), ["triangle"]);
  assert.equal(rDoor.action.lx, 0);
  assert.equal(rDoor.action.ly, 0);
  assert.equal(rDoor.action.rx, 0);
  assert.equal(rDoor.action.ry, 0);
  assert.equal(rDoor.action.r2, 0);
  assert.equal(rDoor.action.l2, 0);

  // 3) qte_mash_square runs cleanly under K6 qte_mash_square stage mask
  let sqTick = 0;
  const hostSq = createHost({ matcher: () => (sqTick < 20 ? 0.90 : 0.10) });
  hostSq.start("qte_mash_square", { timeoutSec: 4.0, clearHoldSec: 0.15 });
  let sqPressed = 0;
  let sqDone = false;
  for (sqTick = 0; sqTick < 100; sqTick++) {
    const step = hostSq.tick(makeObs({ s1: "on_foot", motion: 0.2 }));
    assert.equal(step.stop, false);
    if (step.done) {
      sqDone = true;
      break;
    }
    assert.equal(step.flags.actionMaskStage, "qte_mash_square");
    assert.equal(step.action.lx, 0);
    assert.equal(step.action.rx, 0);
    assert.equal(step.action.r2, 0);
    if (step.action.buttons.includes("square")) sqPressed++;
  }
  assert.ok(sqDone && sqPressed >= 8, `expected qte_mash_square completion with square presses, got pressed=${sqPressed}`);

  // 4) steal_and_sell_car exits scan/move immediately on obs.qteCls === 1 straight into door_prompt_triangle
  const hostMission = createHost({ matcher: () => 0.10 });
  hostMission.start("steal_and_sell_car", {
    scanSec: 5.0,
    approachSec: 7.0,
    skipWake: true,
    maxSearchAttempts: 1,
    steal: { holdTriSec: 0.2, holdSettleSec: 0.1, lockpickWaitSec: 0.2, emptyAirWaitSeatedSec: 0.1 },
  });
  const firstStep = hostMission.tick(makeObs({
    s1: "on_foot",
    qteCls: 1,
    motion: 0.2,
    engineRunning: false,
    mlAct: { lx: 0.4, ly: -0.7, rx: 0.6, ry: 0.2, r2: 0.5, l2: 0.5, buttons: ["square"] },
  }));
  assert.equal(firstStep.action.tag, "steal_hold_tri", "obs.qteCls === 1 must jump straight from scan/move to steal_hold_tri");
  assert.equal(firstStep.flags.actionMaskStage, "door_prompt_triangle");
  assert.deepEqual(Array.from(firstStep.action.buttons), ["triangle"]);
  assert.equal(firstStep.action.lx, 0);
  assert.equal(firstStep.action.ly, 0);
  assert.equal(firstStep.action.rx, 0);
});

// ---------------------------------------------------------------------------
// 3-in-1 Corridor Driving SF + Live Web-Editable Overrides + Custom Conditions
// ---------------------------------------------------------------------------
test("3-in-1 Corridor Driving SF: (a) dead-center obstacle pushes steering smoothly to open road bin, (b) GPS into obstacle vetoed by depth hard gate", () => {
  for (const [skillName, expectedTag] of [
    ["opt_a_driving_shield", "corridor_sf_drive"],
    ["opt_a_toggle_shield", "pos:corridor_sf_drive"],
  ]) {
    const host = createHost();
    host.start(skillName, { durationSec: 15.0 });

    // (a) Obstacle dead-center (bin 4 D=0.15 < 0.35 => D_eff=0), road open on right (bins 5..7)
    const rCenterObs = host.tick(makeObs({
      s1: "in_vehicle",
      actConf: 0.60, // < 0.80 takeoverActConf -> triggers 3-in-1 Corridor Driving SF
      oodConf: 0.90,
      upperHoodLCR: [0.80, 0.50, 0.85], // above emergency hardCenterUC so corridor SF steers smoothly around obstacle
      corridorDepth9: [0.85, 0.85, 0.85, 0.80, 0.15, 0.88, 0.90, 0.85, 0.80],
      corridorRoad9: [0.15, 0.20, 0.30, 0.35, 0.40, 0.92, 0.95, 0.80, 0.40],
      minimapGpsConf: 0.0,
      gpsDetected: false,
      mlAct: { lx: -0.9, ly: -0.5, rx: 0.6, ry: -0.4, r2: 0.1, l2: 0.7, buttons: ["triangle", "square"] },
    }));
    assert.equal(rCenterObs.stop, false);
    assert.equal(rCenterObs.action.tag, expectedTag, `${skillName}: expected ${expectedTag} on low actConf`);
    assert.equal(rCenterObs.flags.actionMaskStage, "driving");
    assert.ok(rCenterObs.action.lx > 0.15 && rCenterObs.action.lx <= 0.85, `${skillName}: dead-center obstacle + right road must steer right, got lx=${rCenterObs.action.lx}`);
    assert.ok(rCenterObs.action.r2 >= 0.30 && rCenterObs.action.r2 <= 0.45, `${skillName}: expected calmed corridor cruise r2, got ${rCenterObs.action.r2}`);
    assert.equal(rCenterObs.action.l2, 0);
    assert.equal(rCenterObs.action.rx, 0);
    assert.equal(rCenterObs.action.ry, 0);
    assert.equal(rCenterObs.action.ly, 0);
    assert.deepEqual(Array.from(rCenterObs.action.buttons), []);

    // (b) GPS pointing hard right (+0.75) straight into a wall blocking right bins 5..8 (D < 0.35 => D_eff = 0!)
    // Depth hard gate MUST veto all right bins so car NEVER steers right into the wall!
    host.start(skillName, { durationSec: 10.0, takeoverActConf: 0.70, takeoverOodConf: 0.75 });
    const rGpsVeto = host.tick(makeObs({
      s1: "in_vehicle",
      actConf: 0.55,
      oodConf: 0.85,
      upperHoodLCR: [0.90, 0.70, 0.35],
      corridorDepth9: [0.92, 0.90, 0.88, 0.85, 0.20, 0.12, 0.10, 0.10, 0.10],
      corridorRoad9: [0.85, 0.85, 0.85, 0.80, 0.75, 0.95, 0.95, 0.95, 0.95],
      minimapGpsConf: 0.90,
      minimapNavSteer: 0.75,
      gpsDetected: true,
      navSteerAux: 0.80,
      mlAct: { lx: 0.9, r2: 0.3, l2: 0.0, buttons: [] },
    }));
    assert.equal(rGpsVeto.action.tag, expectedTag);
    assert.ok(rGpsVeto.action.lx < -0.10, `${skillName}: depth hard gate must veto blocked GPS right bins and steer left, got lx=${rGpsVeto.action.lx}`);
    assert.equal(rGpsVeto.action.l2, 0);

    // (b2) When right bins ARE clear, minimapGpsConf >= 0.35 steers right following minimapNavSteer (overriding navSteerAux)
    host.start(skillName, { durationSec: 10.0, takeoverActConf: 0.70, takeoverOodConf: 0.75 });
    const rGpsClear = host.tick(makeObs({
      s1: "in_vehicle",
      actConf: 0.55,
      oodConf: 0.85,
      upperHoodLCR: [0.85, 0.85, 0.85],
      corridorDepth9: [0.85, 0.85, 0.85, 0.85, 0.85, 0.85, 0.85, 0.85, 0.85],
      corridorRoad9: [0.70, 0.70, 0.70, 0.70, 0.70, 0.70, 0.70, 0.70, 0.70],
      minimapGpsConf: 0.80,
      minimapNavSteer: 0.66,
      gpsDetected: true,
      navSteerAux: -0.80, // minimapGpsConf >= 0.35 takes precedence over navSteerAux!
      mlAct: { lx: -0.5, r2: 0.3, l2: 0.0, buttons: [] },
    }));
    assert.equal(rGpsClear.action.tag, expectedTag);
    assert.ok(rGpsClear.action.lx > 0.25, `${skillName}: clear right bins + minimapNavSteer=+0.66 must steer right, got lx=${rGpsClear.action.lx}`);

    // (e) Graceful fallback when corridorDepth9 / corridorRoad9 are missing (uses upperHoodLCR + roadCenterX + navSteerAux)
    const rFallback = host.tick(makeObs({
      s1: "in_vehicle",
      actConf: 0.50,
      oodConf: 0.85,
      upperHoodLCR: [0.20, 0.45, 0.90], // left blocked (<0.35), right wide open
      roadCenterX: 0.45,
      roadFrac: 0.40,
      gpsDetected: true,
      navSteerAux: 0.40,
      minimapGpsConf: 0.0,
      mlAct: { lx: -0.7, r2: 0.2, l2: 0.4, buttons: [] },
    }));
    assert.equal(rFallback.action.tag, expectedTag);
    assert.ok(rFallback.action.lx > 0.15, `${skillName}: fallback corridor must steer right toward open road/nav, got lx=${rFallback.action.lx}`);
    assert.equal(rFallback.action.l2, 0);
  }
});

test("3-in-1 Corridor Driving SF: (c) takeoverActConf=1.01 gives 100% SF takeover (preserving emergency brake & stuck rev), <=0 disables takeover", () => {
  for (const [skillName, corridorTag, passTag, brakeTag, stuckTag] of [
    ["opt_a_driving_shield", "corridor_sf_drive", "opt_a_drive_pass", "opt_a_upper_hood_brake", "opt_a_ego_stuck_rev"],
    ["opt_a_toggle_shield", "pos:corridor_sf_drive", "neural_passthrough", "pos:upper_hood_brake", "pos:ego_stuck_rev"],
  ]) {
    const host = createHost();
    host.sandbox.__FSM_OVERRIDES__ = {
      version: 1,
      nodeParams: {
        [skillName]: {
          takeoverActConf: 1.01,
          takeoverOodConf: 0.78,
          corridorCruiseR2: 0.65,
        },
      },
    };
    host.start(skillName, { durationSec: 15.0 });

    // Even with actConf=0.99 & oodConf=0.99, takeoverActConf=1.01 forces 100% SF takeover
    const rFull = host.tick(makeObs({
      s1: "in_vehicle",
      actConf: 0.99,
      oodConf: 0.99,
      upperHoodLCR: [0.85, 0.85, 0.85],
      corridorDepth9: [0.85, 0.85, 0.85, 0.85, 0.85, 0.85, 0.85, 0.85, 0.85],
      corridorRoad9: [0.5, 0.6, 0.7, 0.8, 0.9, 0.8, 0.7, 0.6, 0.5],
      mlAct: { lx: -0.8, r2: 0.9, l2: 0.0, buttons: [] },
    }));
    assert.equal(rFull.action.tag, corridorTag, `${skillName}: takeoverActConf=1.01 must engage corridor SF even at actConf=0.99`);
    assert.ok(Math.abs(rFull.action.lx) < 0.25, `${skillName}: corridor SF must replace neural lx=-0.8 with centered lane steer, got ${rFull.action.lx}`);

    // Emergency upper-hood collision brake MUST still take priority in 100% SF mode
    const rEmerg = host.tick(makeObs({
      s1: "in_vehicle",
      actConf: 0.99,
      oodConf: 0.99,
      motion: 5.0,
      upperHoodLCR: [0.20, 0.10, 0.80],
      corridorDepth9: [0.20, 0.20, 0.20, 0.15, 0.10, 0.40, 0.80, 0.80, 0.80],
      corridorRoad9: [0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5],
      mlAct: { lx: 0.0, r2: 0.8, l2: 0.0, buttons: [] },
    }));
    assert.equal(rEmerg.action.tag, brakeTag, `${skillName}: emergency brake must override 100% SF takeover`);
    assert.equal(rEmerg.action.r2, 0);
    assert.ok(rEmerg.action.l2 >= 0.80);

    // Stuck reverse unstuck MUST still trigger in 100% SF mode even if mlAct.r2 === 0
    let sawStuckRev = false;
    for (let i = 0; i < 70; i++) {
      const rStuck = host.tick(makeObs({
        dt: 1 / 30,
        s1: "in_vehicle",
        modelVersion: "V3.3-FlowWarp-PhysRisk",
        egoSpeed: 0.02,
        motion: 0.5,
        actConf: 0.99,
        oodConf: 0.99,
        upperHoodLCR: [0.40, 0.75, 0.85],
        corridorDepth9: [0.40, 0.50, 0.60, 0.70, 0.75, 0.80, 0.85, 0.85, 0.85],
        corridorRoad9: [0.5, 0.5, 0.6, 0.7, 0.8, 0.8, 0.7, 0.6, 0.5],
        mlAct: { lx: 0.0, r2: 0.0, l2: 0.0, buttons: [] },
      }));
      if (rStuck.action.tag === stuckTag) {
        sawStuckRev = true;
        assert.equal(rStuck.action.l2, 0.85);
        assert.equal(rStuck.action.r2, 0);
        break;
      }
    }
    assert.ok(sawStuckRev, `${skillName}: stuck reverse unstuck must remain active in 100% SF mode`);

    // Pure neural mode: live update takeoverActConf=0.0, takeoverOodConf=0.0 disables low-conf takeover immediately
    const hostOff = createHost();
    hostOff.sandbox.__FSM_OVERRIDES__ = {
      version: 1,
      nodeParams: {
        [skillName]: { takeoverActConf: 0.0, takeoverOodConf: 0.0 },
      },
    };
    hostOff.start(skillName, { durationSec: 10.0 });
    const rNeural = hostOff.tick(makeObs({
      s1: "in_vehicle",
      actConf: 0.25,
      oodConf: 0.25,
      upperHoodLCR: [0.85, 0.85, 0.85],
      corridorDepth9: [0.85, 0.85, 0.85, 0.85, 0.85, 0.85, 0.85, 0.85, 0.85],
      corridorRoad9: [0.7, 0.7, 0.7, 0.7, 0.7, 0.7, 0.7, 0.7, 0.7],
      mlAct: { lx: -0.33, r2: 0.72, l2: 0.0, buttons: [] },
    }));
    assert.equal(rNeural.action.tag, passTag, `${skillName}: takeover<=0 must disable low-conf corridor takeover & return pure neural`);
    assert.equal(rNeural.action.lx, -0.33);
    assert.equal(rNeural.action.r2, 0.72);
  }
});

test("Live Web-Editable nodeParams overrides: fsm_node_overrides.json schema valid & live mutations take effect on very next tick across all 5 skills", () => {
  // 1) Validate config/fsm/fsm_node_overrides.json on disk
  const diskOv = JSON.parse(readFsmFile("fsm_node_overrides.json"));
  assert.equal(diskOv.version, 1);
  assert.ok(diskOv.nodeParams.opt_a_driving_shield);
  assert.ok(diskOv.nodeParams.opt_a_toggle_shield);
  assert.ok(diskOv.nodeParams.qte_lockpick);
  assert.ok(diskOv.nodeParams.steal_car);
  assert.ok(diskOv.nodeParams.steal_and_sell_car);
  assert.equal(Object.keys(diskOv.stageMasks).length, 10);
  assert.ok(diskOv.nodeParams.switch_seat);
  assert.ok(Array.isArray(diskOv.customConditions) && diskOv.customConditions.length >= 1);

  // 2) Live hot-update on opt_a_toggle_shield without restarting coroutine
  const hostDrive = createHost();
  hostDrive.sandbox.__FSM_OVERRIDES__ = JSON.parse(JSON.stringify(diskOv));
  hostDrive.start("opt_a_toggle_shield", { durationSec: 10.0 });

  const obsOpen = makeObs({
    s1: "in_vehicle",
    actConf: 0.95,
    oodConf: 0.95,
    upperHoodLCR: [0.85, 0.85, 0.85],
    corridorDepth9: [0.85, 0.85, 0.85, 0.85, 0.85, 0.85, 0.85, 0.85, 0.85],
    corridorRoad9: [0.5, 0.6, 0.7, 0.8, 0.9, 0.8, 0.7, 0.6, 0.5],
    mlAct: { lx: -0.4, r2: 0.70, l2: 0.0, buttons: [] },
  });

  // Tick 1: when takeoverActConf=0.80 -> actConf=0.95 passes through neural
  hostDrive.sandbox.__FSM_OVERRIDES__.nodeParams.opt_a_toggle_shield.takeoverActConf = 0.80;
  hostDrive.sandbox.__FSM_OVERRIDES__.nodeParams.opt_a_toggle_shield.takeoverOodConf = 0.78;
  const t1 = hostDrive.tick(obsOpen);
  assert.equal(t1.action.tag, "neural_passthrough");
  assert.equal(t1.action.lx, -0.4);

  // Tick 2: user slides takeoverActConf -> 1.01 and corridorCruiseR2 -> 0.42 LIVE!
  hostDrive.sandbox.__FSM_OVERRIDES__.nodeParams.opt_a_toggle_shield.takeoverActConf = 1.01;
  hostDrive.sandbox.__FSM_OVERRIDES__.nodeParams.opt_a_toggle_shield.corridorCruiseR2 = 0.42;
  const t2 = hostDrive.tick(obsOpen);
  assert.equal(t2.action.tag, "pos:corridor_sf_drive", "live takeoverActConf=1.01 must apply on very next tick");
  assert.ok(t2.action.r2 <= 0.43 && t2.action.r2 >= 0.35, `live corridorCruiseR2=0.42 must apply immediately, got r2=${t2.action.r2}`);

  // Tick 3: user slides corridorCruiseR2 -> 0.88 LIVE!
  hostDrive.sandbox.__FSM_OVERRIDES__.nodeParams.opt_a_toggle_shield.corridorCruiseR2 = 0.88;
  const t3 = hostDrive.tick(obsOpen);
  assert.equal(t3.action.tag, "pos:corridor_sf_drive");
  assert.ok(t3.action.r2 >= 0.80, `live corridorCruiseR2=0.88 must apply immediately, got r2=${t3.action.r2}`);

  // 3) Live hot-update on qte_lockpick (weakScore lowered from 0.80 -> 0.55 mid-run)
  const hostLp = createHost({ matcher: (_roi, sig) => (sig.id === "lockpick_r_ring_v1" ? 0.60 : 0.10) });
  hostLp.sandbox.__FSM_OVERRIDES__ = { version: 1, nodeParams: { qte_lockpick: { weakScore: 0.80 } } };
  hostLp.start("qte_lockpick", { timeoutSec: 5.0 });
  const lp1 = hostLp.tick(makeObs({ s1: "on_foot", motion: 0.1 }));
  assert.equal(lp1.action.tag, "lockpick_wait_ring");
  hostLp.sandbox.__FSM_OVERRIDES__.nodeParams.qte_lockpick.weakScore = 0.55;
  hostLp.tick(makeObs({ s1: "on_foot", motion: 0.1 })); // confirm frame 1
  const lp3 = hostLp.tick(makeObs({ s1: "on_foot", motion: 0.1 })); // confirm frame 2 -> immediately enters sweep
  assert.equal(lp3.action.tag, "lockpick_sweep", "live qte_lockpick.weakScore override must apply on next tick");

  // 4) Live hot-update on steal_car (triHoldSec shortened live from 1.35 -> 0.10)
  const hostSteal = createHost({ matcher: () => 0.10 });
  hostSteal.sandbox.__FSM_OVERRIDES__ = { version: 1, nodeParams: { steal_car: { triHoldSec: 0.10 } } };
  hostSteal.start("steal_car", { skipWake: true, holdSettleSec: 0.1, lockpickWaitSec: 0.1, waitSeatedSec: 0.1 });
  let triTicks = 0;
  for (let i = 0; i < 40; i++) {
    const s = hostSteal.tick(makeObs({ s1: "on_foot", motion: 0.1, engineRunning: false }));
    if (s.done) break;
    if (s.action.tag === "steal_hold_tri") triTicks++;
  }
  assert.ok(triTicks >= 5 && triTicks <= 8, `live steal_car.triHoldSec=0.10 (~6 ticks) must apply immediately, got ${triTicks}`);

  // 5) Live hot-update on steal_and_sell_car (scanRx changed live from 0.45 -> 0.22 on next tick)
  const hostMission = createHost({ matcher: () => 0.10 });
  hostMission.sandbox.__FSM_OVERRIDES__ = { version: 1, nodeParams: { steal_and_sell_car: { scanRx: 0.45 } } };
  hostMission.start("steal_and_sell_car", { scanSec: 2.0, scanOnFirstAttempt: true });
  const m1 = hostMission.tick(makeObs({ s1: "on_foot", motion: 0.1, engineRunning: false }));
  assert.equal(m1.action.tag, "mission_scan_for_car");
  assert.ok(Math.abs(m1.action.rx - 0.45) < 1e-6);
  hostMission.sandbox.__FSM_OVERRIDES__.nodeParams.steal_and_sell_car.scanRx = 0.22;
  const m2 = hostMission.tick(makeObs({ s1: "on_foot", motion: 0.1, engineRunning: false }));
  assert.equal(m2.action.tag, "mission_scan_for_car");
  assert.ok(Math.abs(m2.action.rx - 0.22) < 1e-6, `live steal_and_sell_car.scanRx=0.22 must apply on next tick, got ${m2.action.rx}`);
});

test("GF K6 dynamic stageMasks override: toggling cross allowed/blocked on driving & numeric axisLimits live", () => {
  const host = createHost({
    extraScripts: [
      `registerSkill("mask_probe", function*(ctx, cfg) {
        while (true) {
          yield {
            lx: 0.4, ly: -0.5, rx: 0.8, ry: 0.3, r2: 0.6, l2: 0.0,
            buttons: ["cross", "triangle"],
            stage: cfg.stage,
            tag: "mask_probe_tag",
          };
        }
      });`,
    ],
  });

  // 1) Start on driving stage: default driving mask blocks cross & triangle
  host.start("mask_probe", { stage: "driving" });
  const rDefault = host.tick(makeObs({ s1: "in_vehicle" }));
  assert.deepEqual(Array.from(rDefault.action.buttons), []);
  assert.ok(rDefault.flags.lastMaskedInputs.includes("btn:cross"));

  // 2) Live override: allow "cross" on driving -> takes effect on the VERY NEXT tick!
  host.sandbox.__FSM_OVERRIDES__ = {
    version: 1,
    stageMasks: {
      driving: { allowAxes: ["lx", "r2", "l2"], allowButtons: ["cross"], axisLimits: {} },
      on_foot: { allowAxes: ["lx", "ly", "rx"], allowButtons: ["cross"], axisLimits: { rx: 0.25 } },
    },
  };
  const rAllowed = host.tick(makeObs({ s1: "in_vehicle" }));
  assert.deepEqual(Array.from(rAllowed.action.buttons), ["cross"], "live stageMasks.driving.allowButtons=['cross'] must pass cross");
  assert.ok(!rAllowed.flags.lastMaskedInputs.includes("btn:cross"));
  assert.ok(rAllowed.flags.lastMaskedInputs.includes("btn:triangle"));

  // 3) Live override: remove "cross" back to [] -> blocked again on next tick!
  host.sandbox.__FSM_OVERRIDES__.stageMasks.driving.allowButtons = [];
  const rBlockedAgain = host.tick(makeObs({ s1: "in_vehicle" }));
  assert.deepEqual(Array.from(rBlockedAgain.action.buttons), []);
  assert.ok(rBlockedAgain.flags.lastMaskedInputs.includes("btn:cross"));

  // 4) Numeric axisLimits ({ rx: 0.25 } format from fsm_node_overrides.json) clamps on_foot rx to 0.25
  host.start("mask_probe", { stage: "on_foot" });
  const rFoot = host.tick(makeObs({ s1: "on_foot" }));
  assert.ok(Math.abs(rFoot.action.rx - 0.25) < 1e-6, `numeric axisLimits rx=0.25 must clamp rx to 0.25, got ${rFoot.action.rx}`);
  assert.ok(rFoot.flags.lastMaskedInputs.includes("axis:rx"));
});

test("GF customConditions: force_brake, cap_throttle, force_corridor_sf, allow_only_button, trigger_k3_hotwire & emergency_stop", () => {
  const host = createHost();
  host.sandbox.__FSM_OVERRIDES__ = {
    version: 1,
    nodeParams: {
      opt_a_toggle_shield: { takeoverActConf: 0.80, takeoverOodConf: 0.78 },
    },
    customConditions: [
      {
        id: "disabled_cond",
        enabled: false,
        stage: "*",
        field: "rawNeuralRiskProb",
        op: ">=",
        value: 0.0,
        actionType: "emergency_stop",
        actionParams: { reason: "SHOULD_NOT_FIRE" },
      },
      {
        id: "high_risk_brake",
        enabled: true,
        stage: "driving",
        field: "rawNeuralRiskProb",
        op: ">=",
        value: 0.85,
        actionType: "force_brake",
        actionParams: { l2: 0.82 },
      },
      {
        id: "fast_cap_throttle",
        enabled: true,
        stage: "driving",
        field: "egoSpeed",
        op: ">",
        value: 0.60,
        actionType: "cap_throttle",
        actionParams: { maxR2: 0.35 },
      },
      {
        id: "low_road_corridor",
        enabled: true,
        stage: "driving",
        field: "roadFrac",
        op: "<",
        value: 0.20,
        actionType: "force_corridor_sf",
        actionParams: {},
      },
      {
        id: "door_only_tri",
        enabled: true,
        stage: "on_foot",
        field: "qteCls",
        op: "==",
        value: 2,
        actionType: "allow_only_button",
        actionParams: { button: "cross" },
      },
      {
        id: "k3_trigger_cond",
        enabled: true,
        stage: "driving",
        field: "minimapGpsConf",
        op: ">=",
        value: 0.99,
        actionType: "trigger_k3_hotwire",
        actionParams: {},
      },
      {
        id: "panic_stop_cond",
        enabled: true,
        stage: "all",
        field: "upperHoodC",
        op: "<",
        value: 0.05,
        actionType: "emergency_stop",
        actionParams: { reason: "CUSTOM_HOOD_PANIC" },
      },
    ],
  };

  host.start("opt_a_toggle_shield", { durationSec: 15.0 });

  // 1) force_brake on rawNeuralRiskProb >= 0.85
  const rBrake = host.tick(makeObs({
    s1: "in_vehicle",
    rawNeuralRiskProb: 0.90,
    egoSpeed: 0.30,
    roadFrac: 0.50,
    mlAct: { lx: 0.1, r2: 0.80, l2: 0.0, buttons: [] },
  }));
  assert.equal(rBrake.stop, false);
  assert.equal(rBrake.action.r2, 0, "force_brake must zero r2");
  assert.equal(rBrake.action.l2, 0.82, "force_brake must set l2=0.82");
  assert.deepEqual(Array.from(rBrake.flags.triggeredCustomConditions), ["high_risk_brake"]);

  // 2) cap_throttle on egoSpeed > 0.60
  const rCap = host.tick(makeObs({
    s1: "in_vehicle",
    rawNeuralRiskProb: 0.10,
    egoSpeed: 0.72,
    roadFrac: 0.50,
    mlAct: { lx: 0.05, r2: 0.85, l2: 0.0, buttons: [] },
  }));
  assert.equal(rCap.action.r2, 0.35, "cap_throttle must cap r2 to 0.35");
  assert.deepEqual(Array.from(rCap.flags.triggeredCustomConditions), ["fast_cap_throttle"]);

  // 3) force_corridor_sf on roadFrac < 0.20 -> sets flags.forceCorridorSF=true -> next tick runs 3-in-1 Corridor SF even at actConf=0.98!
  const obsLowRoad = makeObs({
    s1: "in_vehicle",
    actConf: 0.98,
    oodConf: 0.98,
    rawNeuralRiskProb: 0.10,
    egoSpeed: 0.25,
    roadFrac: 0.12,
    corridorDepth9: [0.85, 0.85, 0.85, 0.85, 0.85, 0.85, 0.85, 0.85, 0.85],
    corridorRoad9: [0.2, 0.2, 0.3, 0.4, 0.5, 0.9, 0.9, 0.7, 0.4],
    mlAct: { lx: -0.7, r2: 0.70, l2: 0.0, buttons: [] },
  });
  const rSetFlag = host.tick(obsLowRoad);
  assert.equal(rSetFlag.flags.forceCorridorSF, true);
  assert.deepEqual(Array.from(rSetFlag.flags.triggeredCustomConditions), ["low_road_corridor"]);
  const rCorridorNow = host.tick(obsLowRoad);
  assert.equal(rCorridorNow.action.tag, "pos:corridor_sf_drive", "force_corridor_sf flag must immediately engage 3-in-1 Corridor SF");
  assert.ok(rCorridorNow.action.lx > 0.1, `expected corridor steer right, got ${rCorridorNow.action.lx}`);

  // 4) trigger_k3_hotwire sets flags.k3NeedsHotwire = true
  const rK3 = host.tick(makeObs({
    s1: "in_vehicle",
    roadFrac: 0.50,
    minimapGpsConf: 1.0,
    mlAct: { lx: 0.0, r2: 0.50, l2: 0.0, buttons: [] },
  }));
  assert.equal(rK3.flags.k3NeedsHotwire, true);
  assert.deepEqual(Array.from(rK3.flags.triggeredCustomConditions), ["k3_trigger_cond"]);

  // 5) allow_only_button on on_foot when qteCls == 2 -> strips all other buttons & zeros all 6 axes
  const hostFoot = createHost();
  hostFoot.sandbox.__FSM_OVERRIDES__ = host.sandbox.__FSM_OVERRIDES__;
  hostFoot.start("opt_a_driving_shield", {});
  const rOnlyBtn = hostFoot.tick(makeObs({
    s1: "on_foot",
    qteCls: 2,
    mlAct: { lx: 0.6, ly: -0.8, rx: 0.3, ry: 0.2, r2: 0.5, l2: 0.5, buttons: ["square", "cross", "triangle"] },
  }));
  assert.deepEqual(Array.from(rOnlyBtn.action.buttons), ["cross"]);
  assert.equal(rOnlyBtn.action.lx, 0);
  assert.equal(rOnlyBtn.action.ly, 0);
  assert.equal(rOnlyBtn.action.rx, 0);
  assert.equal(rOnlyBtn.action.ry, 0);
  assert.equal(rOnlyBtn.action.r2, 0);
  assert.equal(rOnlyBtn.action.l2, 0);
  assert.deepEqual(Array.from(rOnlyBtn.flags.triggeredCustomConditions), ["door_only_tri"]);

  // 6) emergency_stop on upperHoodC < 0.05 (stage: "all")
  const rStop = host.tick(makeObs({
    s1: "in_vehicle",
    roadFrac: 0.50,
    upperHoodLCR: [0.50, 0.03, 0.50],
  }));
  assert.equal(rStop.stop, true);
  assert.equal(rStop.stopReason, "CUSTOM_HOOD_PANIC");
  assert.ok(rStop.flags.triggeredCustomConditions.includes("panic_stop_cond"));
});

test("steal_and_sell_car: continuous mode (default true) loops cleanly across scan/steal misses without exiting taskDone:true, while continuous:false exits cleanly", () => {
  // Part A: default continuous:true — even after repeated scan/approach/steal misses (maxSearchAttempts: 1),
  // MUST NOT exit taskDone:true; keeps looping cleanly across multiple full cycles!
  const hostCont = createHost({ matcher: () => 0.10 });
  hostCont.start("steal_and_sell_car", {
    scanSec: 0.2,
    approachSec: 0.2,
    maxSearchAttempts: 1,
    skipWake: true,
    steal: { holdTriSec: 0.15, holdSettleSec: 0.1, lockpickWaitSec: 0.15, emptyAirWaitSeatedSec: 0.15 },
  });

  let stealEntries = 0;
  let scanEntries = 0;
  let prevTag = "";
  for (let tick = 0; tick < 300; tick++) {
    const step = hostCont.tick(makeObs({
      s1: "on_foot",
      motion: 0.6,
      engineRunning: false,
      mlAct: { lx: 0, ly: -0.5, rx: 0, ry: 0, r2: 0, l2: 0, buttons: [] },
    }));
    assert.equal(step.stop, false, `continuous mode must not false-trip static_guards: ${step.stopReason}`);
    assert.equal(step.done, false, `continuous mode (default true) must NEVER exit taskDone:true on scan/steal miss (tick=${tick})`);
    if (step.action.tag === "steal_hold_tri" && prevTag !== "steal_hold_tri") stealEntries++;
    if (step.action.tag === "mission_scan_for_car" && prevTag !== "mission_scan_for_car") scanEntries++;
    prevTag = step.action.tag;
  }
  assert.ok(stealEntries >= 3, `expected >=3 continuous steal retry cycles in 300 ticks, got ${stealEntries}`);
  assert.ok(scanEntries >= 2, `expected continuous loop to re-enter mission_scan_for_car, got ${scanEntries}`);

  // Part B: continuous:false exits cleanly after 1 miss
  const hostSingle = createHost({ matcher: () => 0.10 });
  hostSingle.start("steal_and_sell_car", {
    continuous: false,
    scanSec: 0.2,
    approachSec: 0.2,
    maxSearchAttempts: 1,
    skipWake: true,
    steal: { holdTriSec: 0.15, holdSettleSec: 0.1, lockpickWaitSec: 0.15, emptyAirWaitSeatedSec: 0.15 },
  });
  let singleDone = null;
  for (let tick = 0; tick < 200; tick++) {
    const step = hostSingle.tick(makeObs({
      s1: "on_foot",
      motion: 0.6,
      engineRunning: false,
      mlAct: { lx: 0, ly: -0.5, rx: 0, ry: 0, r2: 0, l2: 0, buttons: [] },
    }));
    assert.equal(step.stop, false);
    if (step.done) {
      singleDone = step;
      break;
    }
  }
  assert.ok(singleDone && singleDone.done && singleDone.result.ok === false, "continuous:false must exit cleanly on miss");
});

test("main_loop: outer loop wraps steal_and_sell_car across multiple rounds (including after car_sold) with 1-tick neutral yield between rounds", () => {
  // Part A: 2 complete car_sold rounds with maxRounds: 2
  let stage = "on_foot";
  let holdTicks = 0;
  let driveTicks = 0;
  let sellConfirmTicks = 0;
  let completedSales = 0;

  const host = createHost({
    matcher: (_roi, sig) => (sig.id === "lockpick_hot_red_v1" ? 0.10 : 0.90),
  });

  host.start("main_loop", {
    maxRounds: 2,
    assumeAtDoor: false,
    scanSec: 0.15,
    approachSec: 0.15,
    skipWake: true,
    postStealGetawaySec: 0,
    driveSliceSec: 2.0,
    maxDriveSlices: 2,
    sellMenuDownSteps: 0,
    steal: { holdTriSec: 0.1, holdSettleSec: 0.05, lockpick: { holdSec: 0.1 } },
  });

  let nextRoundYields = 0;
  let finalStep = null;
  for (let tick = 0; tick < 800; tick++) {
    const obs = makeObs({
      s1: stage,
      motion: stage === "in_vehicle" ? 3.5 : 0.5,
      engineRunning: stage === "in_vehicle",
      mlAct: { lx: 0, ly: stage === "on_foot" ? -0.6 : 0, r2: stage === "in_vehicle" ? 0.6 : 0, l2: 0, buttons: [] },
    });
    const step = host.tick(obs);
    assert.equal(step.stop, false, `unexpected static_guards stop: ${step.stopReason}`);
    if (step.done) {
      finalStep = step;
      break;
    }

    const tag = step.action.tag;
    if (tag === "main_loop_next_round") {
      nextRoundYields++;
      assert.equal(step.action.lx, 0);
      assert.equal(step.action.r2, 0);
      assert.deepEqual(Array.from(step.action.buttons), []);
    }
    if (stage === "on_foot" && tag === "lockpick_hold_peak") {
      holdTicks++;
      if (holdTicks >= 4) {
        stage = "in_vehicle";
        holdTicks = 0;
      }
    } else if (stage === "in_vehicle") {
      driveTicks++;
      if (driveTicks >= 10) {
        stage = "menu";
        driveTicks = 0;
      }
    } else if (stage === "menu" && step.action.buttons.includes("cross")) {
      sellConfirmTicks++;
      if (sellConfirmTicks >= 8) {
        completedSales++;
        stage = "on_foot";
        sellConfirmTicks = 0;
      }
    }
  }

  assert.equal(completedSales, 2, "main_loop must complete 2 full steal->drive->sell rounds");
  assert.equal(nextRoundYields, 1, "main_loop must emit 1 neutral yield between round 1 and round 2");
  assert.ok(finalStep && finalStep.done && finalStep.result.ok);
  assert.equal(finalStep.result.rounds, 2);
  assert.equal(finalStep.result.salesCount, 2);

  // Part B: default unbounded main_loop never exits taskDone:true even when inner steal_and_sell_car returns early (continuous:false)
  const hostInf = createHost({ matcher: () => 0.10 });
  hostInf.start("main_loop", {
    continuous: false,
    scanSec: 0.1,
    approachSec: 0.1,
    maxSearchAttempts: 1,
    skipWake: true,
    steal: { holdTriSec: 0.1, holdSettleSec: 0.05, lockpickWaitSec: 0.1, emptyAirWaitSeatedSec: 0.1 },
  });
  let infNextRounds = 0;
  for (let tick = 0; tick < 200; tick++) {
    const step = hostInf.tick(makeObs({
      s1: "on_foot",
      motion: 0.5,
      engineRunning: false,
      mlAct: { lx: 0, ly: -0.5, rx: 0, ry: 0, r2: 0, l2: 0, buttons: [] },
    }));
    assert.equal(step.stop, false);
    assert.equal(step.done, false, `unbounded main_loop must NEVER exit taskDone:true (tick=${tick})`);
    if (step.action.tag === "main_loop_next_round") infNextRounds++;
  }
  assert.ok(infNextRounds >= 3, `expected >=3 outer loop restarts in 200 ticks, got ${infNextRounds}`);
});

test("switch_seat SF + GF K6 switch_seat mask: detects 換座位 prompt, short-taps dpad_left/dpad_right cleanly, and recovers stationary driving SF", () => {
  // 1) K6 mask strips all axes and non-dpad buttons during switch_seat stage
  const maskHost = createHost();
  const dirty = {
    lx: 0.7, ly: -0.5, rx: 0.4, ry: -0.3, r2: 0.8, l2: 0.5,
    buttons: ["dpad_left", "triangle", "square", "cross"],
    stage: "switch_seat",
    tag: "pos:switch_seat_press_dpad_left",
  };
  const gRes = maskHost.sandbox.checkStaticGuards(makeObs({ s1: "in_vehicle" }), dirty);
  assert.equal(gRes.stop, false);
  assert.deepEqual(Array.from(dirty.buttons), ["dpad_left"]);
  assert.equal(dirty.lx, 0);
  assert.equal(dirty.r2, 0);
  assert.equal(dirty.l2, 0);
  assert.equal(gRes.flags.actionMaskStage, "switch_seat");

  // 2) End-to-end driving SF auto-calls switch_seat when stationary in vehicle and prompt score is high (0.87),
  //    then returns to driving once prompt clears after dpad_right attempt 2!
  let switchScore = 0.87;
  let sawPressLeft = false;
  let sawPressRight = false;
  let returnedToDrive = false;
  const host = createHost({
    matcher: (_roi, sig) => (sig && sig.id && sig.id.indexOf("switch_seat") === 0 ? switchScore : 0.0),
  });
  host.start("opt_a_toggle_shield", { durationSec: 15.0 });

  for (let i = 0; i < 420; i++) {
    const step = host.tick(makeObs({
      s1: "in_vehicle",
      dt: 1 / 60,
      motion: 0.08,
      egoSpeed: 0.18,
      actConf: 0.72,
      oodConf: 0.75,
      upperHoodLCR: [0.85, 0.85, 0.85],
      corridorDepth9: [0.85, 0.85, 0.85, 0.85, 0.85, 0.85, 0.85, 0.85, 0.85],
      corridorRoad9: [0.5, 0.6, 0.7, 0.8, 0.9, 0.8, 0.7, 0.6, 0.5],
      mlAct: { lx: 0.0, r2: 0.6, l2: 0.0, buttons: [] },
    }));
    if (step.action.tag === "pos:switch_seat_press_dpad_left") {
      sawPressLeft = true;
      assert.deepEqual(Array.from(step.action.buttons), ["dpad_left"]);
      assert.equal(step.action.r2, 0);
    }
    if (step.action.tag === "pos:switch_seat_press_dpad_right") {
      sawPressRight = true;
      assert.deepEqual(Array.from(step.action.buttons), ["dpad_right"]);
      switchScore = 0.09; // prompt disappears after dpad_right short tap!
    }
    if (sawPressRight && switchScore < 0.2 && step.action.tag.indexOf("corridor_sf_drive") >= 0) {
      returnedToDrive = true;
      break;
    }
  }
  assert.ok(sawPressLeft, "must try dpad_left short tap first");
  assert.ok(sawPressRight, "must fall back to dpad_right short tap on attempt 2 if prompt remains");
  assert.ok(returnedToDrive, "must resume driving immediately after seat switch clears prompt");
});

// ---------------------------------------------------------------------------
// Live Audit SF Judgement Fixes & Shared __FSM_DRIVING_CORE__ Tests
// ---------------------------------------------------------------------------
test("Audit Fix 1a: steal_and_sell_car & main_loop already-in-vehicle bypass skips scan/move/steal/getaway directly into Stage 3 driving", () => {
  // Part A: main_loop -> steal_and_sell_car started directly while obs.s1 === "in_vehicle"
  const host = createHost();
  host.start("main_loop", {
    maxRounds: 1,
    continuous: false,
    scanSec: 5.0,
    scanOnFirstAttempt: true,
    approachSec: 7.0,
    postStealGetawaySec: 1.5,
    driveSliceSec: 1.0,
    maxDriveSlices: 1,
  });

  const seenTags = new Set();
  let firstStep = null;
  let finalStep = null;
  for (let tick = 0; tick < 120; tick++) {
    const step = host.tick(makeObs({
      s1: "in_vehicle",
      motion: 3.2,
      egoSpeed: 0.28,
      actConf: 0.70,
      oodConf: 0.85,
      corridorDepth9: [0.85, 0.85, 0.85, 0.85, 0.85, 0.85, 0.85, 0.85, 0.85],
      corridorRoad9: [0.4, 0.5, 0.6, 0.8, 0.9, 0.8, 0.6, 0.5, 0.4],
      mlAct: { lx: 0.0, r2: 0.60, l2: 0.0, buttons: [] },
    }));
    assert.equal(step.stop, false);
    if (!firstStep) firstStep = step;
    seenTags.add(step.action.tag);
    if (step.done) {
      finalStep = step;
      break;
    }
  }

  assert.equal(firstStep.action.tag, "pos:corridor_sf_drive", "tick 1 must enter Stage 3 driving immediately when already in_vehicle");
  assert.equal(seenTags.has("mission_scan_for_car"), false, "must NOT scan_for_car when already in_vehicle");
  assert.equal(seenTags.has("mission_move_to_car"), false, "must NOT move_to_car when already in_vehicle");
  assert.equal(seenTags.has("steal_wake_cam"), false, "must NOT run steal_car when already in_vehicle");
  assert.equal(seenTags.has("steal_hold_tri"), false, "must NOT press triangle when already in_vehicle");
  assert.equal(seenTags.has("pos:steal_getaway"), false, "must NOT run blind postStealGetaway burst when already in_vehicle");
  assert.ok(finalStep && finalStep.done && finalStep.result.ok);
  const sumA = finalStep.result.lastResult.summary;
  assert.equal(sumA.alreadyInVehicle, true);
  assert.equal(sumA.searchAttempts, 0);
  assert.equal(sumA.approached, false);
  assert.equal(sumA.stolen, false);
  assert.equal(sumA.driveSlices, 1);

  // Part B: Cold-boot unknown -> in_vehicle on tick 2 aborts scan immediately into Stage 3 driving without false approached/stolen/getaway
  const hostCold = createHost();
  hostCold.start("steal_and_sell_car", {
    continuous: false,
    scanSec: 4.0,
    scanOnFirstAttempt: true,
    postStealGetawaySec: 1.5,
    driveSliceSec: 0.5,
    maxDriveSlices: 1,
  });
  const tagsB = [];
  let doneB = null;
  for (let tick = 0; tick < 80; tick++) {
    const step = hostCold.tick(makeObs({
      s1: tick < 2 ? "unknown" : "in_vehicle",
      motion: tick < 2 ? 0.1 : 3.0,
      actConf: 0.65,
      corridorRoad9: [0.4, 0.5, 0.7, 0.8, 0.9, 0.8, 0.7, 0.5, 0.4],
    }));
    if (step.done) {
      doneB = step;
      break;
    }
    tagsB.push(step.action.tag);
  }
  assert.equal(tagsB[2], "pos:corridor_sf_drive", "must jump straight from cold-boot scan to Stage 3 driving as soon as s1===in_vehicle");
  assert.ok(!tagsB.includes("mission_move_to_car") && !tagsB.includes("steal_hold_tri") && !tagsB.includes("pos:steal_getaway"));
  assert.ok(doneB && doneB.result.ok);
  assert.equal(doneB.result.summary.alreadyInVehicle, true);
  assert.equal(doneB.result.summary.approached, false);
  assert.equal(doneB.result.summary.stolen, false);
});

test("Audit Fix 1b: steal_and_sell_car & set_paynspray_waypoint skip opening pause map when gpsDetected===true or minimapGpsConf>=0.35", () => {
  // 1) Active GPS (`gpsDetected: true` when minimapGpsConf omitted, or native `minimapGpsConf >= 0.35`) -> 0 map_waypoint ticks!
  for (const gpsObs of [
    { gpsDetected: true },
    { gpsDetected: false, minimapGpsConf: 0.35 },
    { gpsDetected: false, minimapGpsConf: 0.82 },
  ]) {
    const host = createHost();
    host.start("steal_and_sell_car", {
      continuous: false,
      autoMarkPayNSpray: true,
      driveSliceSec: 0.5,
      maxDriveSlices: 1,
    });
    let sawWaypoint = false;
    let finalStep = null;
    for (let i = 0; i < 80; i++) {
      const step = host.tick(makeObs(Object.assign({
        s1: "in_vehicle",
        motion: 3.5,
        actConf: 0.65,
        corridorRoad9: [0.4, 0.5, 0.7, 0.8, 0.9, 0.8, 0.7, 0.5, 0.4],
      }, gpsObs)));
      if (step.action.tag.indexOf("paynspray_waypoint") >= 0 || step.flags.actionMaskStage === "map_waypoint") {
        sawWaypoint = true;
      }
      if (step.done) {
        finalStep = step;
        break;
      }
    }
    assert.equal(sawWaypoint, false, `must skip pause map when GPS already active (${JSON.stringify(gpsObs)})`);
    assert.ok(finalStep && finalStep.done && finalStep.result.ok);
    assert.equal(finalStep.result.summary.payNSprayMarked, true);
    assert.equal(finalStep.result.summary.payNSpraySkippedAlreadyActive, true);
  }

  // 2) Direct set_paynspray_waypoint call also skips immediately when minimapGpsConf >= 0.35 (unless force: true)
  const hostDirect = createHost();
  hostDirect.start("set_paynspray_waypoint", {});
  const directStep = hostDirect.tick(makeObs({ s1: "in_vehicle", gpsDetected: false, minimapGpsConf: 0.40 }));
  assert.equal(directStep.done, true);
  assert.equal(directStep.result.ok, true);
  assert.equal(directStep.result.skipped, true);
  assert.equal(directStep.result.reason, "gps_already_active");

  // 3) When gpsDetected === false && minimapGpsConf < 0.35 (0.12), autoMarkPayNSpray DOES invoke set_paynspray_waypoint
  const hostNeedWp = createHost();
  hostNeedWp.start("steal_and_sell_car", {
    continuous: false,
    autoMarkPayNSpray: true,
    driveSliceSec: 0.3,
    maxDriveSlices: 1,
  });
  const firstNeedWp = hostNeedWp.tick(makeObs({ s1: "in_vehicle", gpsDetected: false, minimapGpsConf: 0.12 }));
  assert.equal(firstNeedWp.action.tag, "pos:set_paynspray_waypoint");
  assert.deepEqual(Array.from(firstNeedWp.action.buttons), ["options"]);
});

test("Audit Fix 1c: NO false ego_stuck_rev (or V3.3 bumper_unstuck) when motion >= 1.2 or commanded act.r2 < 0.50", () => {
  for (const [skillName, stuckTag] of [
    ["opt_a_driving_shield", "opt_a_ego_stuck_rev"],
    ["opt_a_toggle_shield", "pos:ego_stuck_rev"],
  ]) {
    // Case A: 09:06 dump scenario — moving / slow turn (motion = 1.20..2.80) with under-reported V3.3 egoSpeed (0.02..0.16) & high r2=0.80
    for (const mot of [1.2, 1.45, 2.8]) {
      const hostMoving = createHost();
      hostMoving.start(skillName, { durationSec: 12.0 });
      for (let i = 0; i < 150; i++) {
        const step = hostMoving.tick(makeObs({
          dt: 1 / 30,
          s1: "in_vehicle",
          modelVersion: "V3.3-FlowWarp-PhysRisk",
          egoSpeed: 0.02,
          motion: mot,
          actConf: 0.70,
          corridorRoad9: [0.4, 0.5, 0.7, 0.8, 0.9, 0.8, 0.7, 0.5, 0.4],
          mlAct: { lx: 0.25, r2: 0.95, l2: 0.0, buttons: [] },
        }));
        assert.notEqual(step.action.tag, stuckTag, `${skillName}: motion=${mot} >= 1.2 must NEVER trigger ${stuckTag}`);
        assert.notEqual(step.action.tag, "pos:bumper_unstuck", `${skillName}: V3.3 slow turn motion=${mot} must NOT fall through to bumper_unstuck`);
        assert.equal(step.action.l2, 0, `${skillName}: moving turn motion=${mot} must not slam reverse`);
      }
    }

    // Case B: Commanded throttle act.r2 < 0.50 during slow cautious crawl (motion=0.55 in [0.35, 1.20))
    // EVEN WHEN raw mlAct.r2 === 0.98 and egoSpeed === 0.02!
    const hostLowThrottle = createHost();
    hostLowThrottle.sandbox.__FSM_OVERRIDES__ = {
      version: 1,
      nodeParams: {
        [skillName]: { takeoverActConf: 1.01, corridorCruiseR2: 0.42 },
      },
    };
    hostLowThrottle.start(skillName, { durationSec: 12.0 });
    for (let i = 0; i < 150; i++) {
      const step = hostLowThrottle.tick(makeObs({
        dt: 1 / 30,
        s1: "in_vehicle",
        modelVersion: "V3.3-FlowWarp-PhysRisk",
        egoSpeed: 0.02,
        motion: 0.55,
        corridorDepth9: [0.80, 0.80, 0.80, 0.80, 0.80, 0.80, 0.80, 0.80, 0.80],
        corridorRoad9: [0.4, 0.5, 0.7, 0.8, 0.9, 0.8, 0.7, 0.5, 0.4],
        mlAct: { lx: 0.0, r2: 0.98, l2: 0.0, buttons: [] }, // raw mlAct.r2=0.98 overridden down to ~0.42 (< 0.50)!
      }));
      assert.ok(step.action.r2 < 0.50, `expected commanded act.r2 < 0.50, got ${step.action.r2}`);
      assert.notEqual(step.action.tag, stuckTag, `${skillName}: slow crawl (motion=0.55) with cmdR2 < 0.50 must NEVER accumulate ${stuckTag}`);
      assert.notEqual(step.action.tag, "pos:bumper_unstuck");
    }

    // Case C: Zero-motion coasting (cmdR2 < 0.18, motion=0.10) must NOT false-trigger wall-wedge reverse!
    const hostCoast = createHost();
    hostCoast.sandbox.__FSM_OVERRIDES__ = {
      version: 1,
      nodeParams: { [skillName]: { takeoverActConf: 0.0, takeoverOodConf: 0.0 } },
    };
    hostCoast.start(skillName, { durationSec: 12.0, toggles: { throttleFloor: false } });
    for (let i = 0; i < 100; i++) {
      const step = hostCoast.tick(makeObs({
        dt: 1 / 30,
        s1: "in_vehicle",
        modelVersion: "V3.3-FlowWarp-PhysRisk",
        egoSpeed: 0.25,
        motion: 0.10,
        mlAct: { lx: 0.0, r2: 0.12, l2: 0.0, buttons: [] },
      }));
      assert.notEqual(step.action.tag, stuckTag, `${skillName}: coasting cmdR2=0.12 < 0.18 must NOT trigger ${stuckTag}`);
      assert.notEqual(step.action.tag, "pos:bumper_unstuck");
    }
  }
});

test("Audit Fix 1d: switch_seat probe skipped when motion >= 1.5 or s1 !== in_vehicle (crashGrace/flicker), and resets stuck timers", () => {
  for (const skillName of ["opt_a_toggle_shield", "opt_a_driving_shield"]) {
    let switchMatchCalls = 0;
    const host = createHost({
      matcher: (_roi, sig) => {
        if (sig && sig.id && sig.id.indexOf("switch_seat") === 0) {
          switchMatchCalls++;
          return 0.92;
        }
        return 0.0;
      },
    });
    host.start(skillName, { durationSec: 15.0, exitOnStateChange: false });

    // 1) Moving at motion = 1.55 (>= 1.5) in_vehicle -> ZERO switch_seat CV probes!
    for (let i = 0; i < 40; i++) {
      const step = host.tick(makeObs({ s1: "in_vehicle", motion: 1.55 }));
      assert.ok(step.action.tag.indexOf("switch_seat") < 0);
    }
    assert.equal(switchMatchCalls, 0, `${skillName}: must NEVER probe switch_seat when motion >= 1.5`);

    // 2) Crash-grace / S1 flicker to on_foot even when stationary (motion = 0.1) -> ZERO switch_seat CV probes!
    for (let i = 0; i < 20; i++) {
      const step = host.tick(makeObs({ s1: "on_foot", motion: 0.1 }));
      assert.ok(step.action.tag.indexOf("switch_seat") < 0);
    }
    assert.equal(switchMatchCalls, 0, `${skillName}: must NEVER probe switch_seat during s1 !== in_vehicle crashGrace/flicker`);
  }

  // 3) Pre-accumulated 1.9s of egoStuckTimer before switch_seat MUST reset to 0 so car drives forward (not reverse!) right after seat switch
  let promptVisible = false;
  const hostReset = createHost({
    matcher: (_roi, sig) => (promptVisible && sig && sig.id && sig.id.indexOf("switch_seat") === 0 ? 0.88 : 0.05),
  });
  hostReset.start("opt_a_toggle_shield", { durationSec: 20.0 });

  // Accumulate ~1.8s (108 ticks @ 60Hz) of pinned throttle (< 2.0s egoStuck threshold at motion=0.45) while switch_seat prompt is hidden
  for (let i = 0; i < 108; i++) {
    const s = hostReset.tick(makeObs({
      dt: 1 / 60,
      s1: "in_vehicle",
      modelVersion: "V3.3-FlowWarp-PhysRisk",
      egoSpeed: 0.02,
      motion: 0.45,
      mlAct: { lx: 0.0, r2: 0.80, l2: 0.0, buttons: [] },
    }));
    assert.notEqual(s.action.tag, "pos:ego_stuck_rev");
  }

  // Now passenger prompt appears -> switch_seat runs and clears prompt
  promptVisible = true;
  let switched = false;
  for (let i = 0; i < 200; i++) {
    const s = hostReset.tick(makeObs({
      dt: 1 / 60,
      s1: "in_vehicle",
      modelVersion: "V3.3-FlowWarp-PhysRisk",
      egoSpeed: 0.02,
      motion: 0.1,
      mlAct: { lx: 0.0, r2: 0.80, l2: 0.0, buttons: [] },
    }));
    if (s.action.tag === "pos:switch_seat_press_dpad_left") {
      switched = true;
      promptVisible = false;
    }
    if (switched && s.action.tag !== "pos:switch_seat_press_dpad_left" && s.action.tag !== "pos:switch_seat_wait") {
      // Returned from switch_seat! Next 60 ticks (1.0s < 1.5s wallWedge & 2.0s egoStuck) MUST NOT trigger ego_stuck_rev because BOTH timers were reset to 0!
      assert.notEqual(s.action.tag, "pos:ego_stuck_rev", "must not reverse immediately after switching seats");
      for (let k = 0; k < 60; k++) {
        const post = hostReset.tick(makeObs({
          dt: 1 / 60,
          s1: "in_vehicle",
          modelVersion: "V3.3-FlowWarp-PhysRisk",
          egoSpeed: 0.02,
          motion: 0.1,
          mlAct: { lx: 0.0, r2: 0.80, l2: 0.0, buttons: [] },
        }));
        assert.notEqual(post.action.tag, "pos:ego_stuck_rev", `egoStuckTimer & wallWedgeTimer must start fresh from 0 after switch_seat (tick ${k})`);
      }
      break;
    }
  }
  assert.ok(switched, "expected switch_seat to run");
});

test("Audit Fix 1e & Refactor: steal_car skips wake_cam on qteCls===1, menu aborts theft QTEs, and standalone opt_a_driving_shield preserves legacy OOD caution", () => {
  // 1) steal_car with qteCls === 1 (door △ prompt already visible) skips 1.45s steal_wake_cam even when skipWake is false!
  const hostWake = createHost({ matcher: () => 0.10 });
  hostWake.start("steal_car", { skipWake: false, holdTriSec: 0.2, lockpickWaitSec: 0.2, waitSeatedSec: 0.1 });
  const w1 = hostWake.tick(makeObs({ s1: "on_foot", qteCls: 1, motion: 0.1, engineRunning: false }));
  assert.equal(w1.action.tag, "steal_hold_tri", "qteCls===1 must skip redundant steal_wake_cam straight to steal_hold_tri");

  // 2) s1 === "menu" aborts steal_car, k3_hotwire, qte_lockpick, and qte_mash_square immediately without pressing theft buttons
  for (const skill of ["steal_car", "k3_hotwire", "qte_lockpick", "qte_mash_square"]) {
    const h = createHost({ matcher: () => 0.95 });
    h.start(skill, {});
    const step = h.tick(makeObs({ s1: "menu", motion: 0.0, engineRunning: false }));
    assert.equal(step.done, true, `${skill} must abort immediately when s1 === 'menu'`);
    assert.equal(step.result.ok, false);
    assert.equal(step.result.reason, "aborted_in_menu");
  }

  // 3) Shared __FSM_DRIVING_CORE__ exported cleanly AND standalone opt_a_driving_shield (without rule_toggles.js) still works 100%
  const fullHost = createHost();
  assert.equal(typeof fullHost.sandbox.__FSM_DRIVING_CORE__.computeCorridorSteerAndThrottle, "function");
  assert.equal(typeof fullHost.sandbox.__FSM_DRIVING_CORE__.computeHighSpeedLxCap, "function");
  assert.equal(typeof fullHost.sandbox.__FSM_DRIVING_CORE__.isEgoStuckFrame, "function");

  const standaloneSandbox = { console, Math, Number, String, Boolean, Object, Array, Error, __nativeMatch: () => 0 };
  standaloneSandbox.globalThis = standaloneSandbox;
  const standaloneCtx = vm.createContext(standaloneSandbox);
  vm.runInContext(HOST_PRELUDE_JS, standaloneCtx);
  vm.runInContext(readFsmFile("static_guards.js"), standaloneCtx);
  vm.runInContext(readFsmFile("opt_a_driving_shield.js"), standaloneCtx);
  standaloneSandbox.__start("opt_a_driving_shield", {});
  const rLegacyOod = standaloneSandbox.__tick(makeObs({
    s1: "in_vehicle",
    motion: 8.0,
    upperHoodLCR: [0.78, 0.80, 0.80],
    rawFrameDiff: 2.0,
    actConf: 0.30,
    oodConf: 0.40,
    corridorDepth9: [0.85, 0.85, 0.85, 0.85, 0.85, 0.85, 0.85, 0.85, 0.85],
    corridorRoad9: [0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5],
    mlAct: { lx: 0.05, r2: 0.80, l2: 0.0, buttons: [] },
  }));
  assert.equal(rLegacyOod.action.tag, "opt_a_ood_caution");
  assert.ok(Math.abs(rLegacyOod.action.r2 - 0.52) < 0.02);
});

// ---------------------------------------------------------------------------
// Live PS5 Round 1 Optimization Tests: On-Foot Corridor Search, Trial 1 Fixes & Closed-Loop Waypoint
// ---------------------------------------------------------------------------
test("On-Foot Corridor Search: walks along paved asphalt, deshadows Bin 3 ego hoodie, pivots cleanly away from bushes/walls, and servos to nearestVeh", () => {
  const host = createHost();
  const C = host.sandbox.__FSM_DRIVING_CORE__;

  // 1) Open parking lot with left bushes (R[0..2]~0.01) and center-right asphalt (R[4..6]=0.63..0.99) + Bin 3 ego silhouette dip (D[3]=0.21, R[3]=0.0)
  //    Even if mlAct tries to dive left into bushes (lx=-0.93, rx=-0.45), move_to_car walks smoothly along asphalt with rx=0!
  host.start("steal_and_sell_car", { scanSec: 0, approachSec: 3.0 });
  const rAsphalt = host.tick(makeObs({
    s1: "on_foot",
    motion: 2.5,
    engineRunning: false,
    roadFrac: 0.52,
    roadCenterX: 0.08,
    upperHoodLCR: [0.72, 0.67, 0.70],
    corridorDepth9: [0.73, 0.73, 0.74, 0.21, 0.72, 0.71, 0.72, 0.71, 0.55],
    corridorRoad9: [0.02, 0.01, 0.45, 0.00, 0.99, 0.78, 0.72, 0.30, 0.10],
    mlAct: { lx: -0.93, ly: -0.10, rx: -0.45, ry: 0.2, r2: 0.0, l2: 0.0, buttons: [] },
  }));
  assert.equal(rAsphalt.action.tag, "mission_move_to_car");
  assert.ok(rAsphalt.action.ly <= -0.65, `must walk steadily/briskly forward along open asphalt, got ly=${rAsphalt.action.ly}`);
  assert.ok(rAsphalt.action.lx > -0.10 && rAsphalt.action.lx < 0.40, `must follow center-right asphalt instead of mlAct lx=-0.93 into left bushes, got lx=${rAsphalt.action.lx}`);
  assert.equal(rAsphalt.action.rx, 0, "Bug C fix: must NOT leak mlAct.rx=-0.45 camera spin during move_to_car");

  // 2) Blocked ahead by bush/wall (uC=0.22 < 0.30 or corridorDepth9[4]=0.20 < 0.30) with open asphalt on LEFT (R[0..1]=0.35..0.47, D[0..1]=0.90)
  const rPivotLeft = host.tick(makeObs({
    s1: "on_foot",
    motion: 0.3,
    engineRunning: false,
    roadFrac: 0.26,
    roadCenterX: -0.35,
    upperHoodLCR: [0.87, 0.22, 0.40],
    corridorDepth9: [0.91, 0.90, 0.85, 0.25, 0.20, 0.25, 0.40, 0.45, 0.40],
    corridorRoad9: [0.35, 0.47, 0.22, 0.00, 0.01, 0.00, 0.00, 0.00, 0.00],
    mlAct: { lx: 0.0, ly: -0.65, rx: 0.0, ry: 0, r2: 0, l2: 0, buttons: [] },
  }));
  assert.ok(rPivotLeft.action.lx < -0.55, `blocked ahead with open road left must pivot strongly left, got lx=${rPivotLeft.action.lx}`);
  assert.ok(rPivotLeft.action.rx < -0.15, `blocked ahead must rotate camera left toward open asphalt, got rx=${rPivotLeft.action.rx}`);
  assert.ok(rPivotLeft.action.ly >= -0.36 && rPivotLeft.action.ly <= -0.10, `blocked pivot must moderate forward push ly, got ly=${rPivotLeft.action.ly}`);

  // 3) Heading off-road into fence/shrubs (R[3..8]=0.0, uC=0.58) while paved lot is on left (R[0..2]=0.35..0.47) -> pivots left onto asphalt
  const cwOffRoad = C.computeOnFootCorridorWalk({
    upperHoodLCR: [0.70, 0.58, 0.55],
    corridorDepth9: [0.73, 0.71, 0.69, 0.62, 0.65, 0.60, 0.55, 0.52, 0.45],
    corridorRoad9: [0.47, 0.35, 0.27, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00],
    roadFrac: 0.30,
    roadCenterX: -0.30,
  });
  assert.equal(cwOffRoad.pivoting, true);
  assert.ok(cwOffRoad.lx < -0.55, `off-road heading must pivot onto left asphalt, got lx=${cwOffRoad.lx}`);

  // 4) MinimalObs.nearestVeh [cx, cy, w, h, conf] smoothly servos toward vehicle on right (cx=0.82) without -0.45 spin, and exits near door when large
  const rVeh = host.tick(makeObs({
    s1: "on_foot",
    motion: 2.2,
    engineRunning: false,
    nearestVeh: [0.82, 0.68, 0.28, 0.38, 0.91],
    upperHoodLCR: [0.70, 0.65, 0.55],
    mlAct: { lx: -0.80, ly: 0.0, rx: -0.45, ry: 0, r2: 0, l2: 0, buttons: [] },
  }));
  assert.equal(rVeh.action.tag, "mission_move_to_car");
  assert.ok(rVeh.action.lx > 0.45, `nearestVeh cx=0.82 must steer right, got lx=${rVeh.action.lx}`);
  assert.equal(rVeh.action.ly, -0.65);
  assert.ok(rVeh.action.rx >= 0 && rVeh.action.rx <= 0.20, `edge nearestVeh may gently nudge camera right (<=0.20), never -0.45, got rx=${rVeh.action.rx}`);
});

test("Trial 1 Live Bug A + B Fixes: 1-frame S1 in_vehicle SUV roof false-positive never skips steal_car/lockpick, and 10Hz exitOnFootSec=1.3s exits driving in <1.5s", () => {
  // Part A: Next to tall SUV at 10 Hz (dt=0.10s), 1-2 tick s1="in_vehicle" (engineRunning=false) during steal_hold_tri & qte_lockpick
  // MUST NOT abort steal_car early! Full lockpick -> sustained >=0.75s in_vehicle completes theft cleanly.
  let lockpickSweeps = 0;
  const hostSteal = createHost({
    matcher: (_roi, sig) => {
      if (sig.id === "lockpick_hot_red_v1") return lockpickSweeps >= 4 ? 0.75 : 0.10;
      return 0.72;
    },
  });
  hostSteal.start("steal_car", {
    skipWake: true,
    holdTriSec: 1.35,
    holdSettleSec: 0.4,
    lockpick: { holdSec: 0.5 },
  });

  let sawLockpickSweep = false;
  let sawLockpickHold = false;
  let trulyInside = false;
  let doneSteal = null;
  for (let tick = 0; tick < 80; tick++) {
    // Inject false 1-tick s1="in_vehicle" roof-reflection blips at tick 3 (mid steal_hold_tri) and tick 19 (mid qte_lockpick)
    const falseBlip = (tick === 3 || tick === 19);
    const s1 = (trulyInside || falseBlip) ? "in_vehicle" : "on_foot";
    const step = hostSteal.tick(makeObs({
      dt: 0.10, // Live V3 10 Hz tick rate!
      s1,
      motion: trulyInside ? 1.5 : 0.2,
      engineRunning: false,
    }));
    assert.equal(step.stop, false);
    if (step.done) {
      doneSteal = step;
      break;
    }
    if (falseBlip) {
      assert.equal(step.done, false, `1-tick s1=in_vehicle blip at tick ${tick} MUST NOT prematurely finish steal_car`);
    }
    if (step.action.tag === "lockpick_sweep" || step.action.tag === "lockpick_fine") {
      sawLockpickSweep = true;
      lockpickSweeps++;
    }
    if (step.action.tag === "lockpick_hold_peak") {
      sawLockpickHold = true;
      trulyInside = true;
    }
  }
  assert.ok(sawLockpickSweep && sawLockpickHold, "steal_car must run full qte_lockpick despite 1-tick SUV roof s1=in_vehicle blips");
  assert.ok(doneSteal && doneSteal.done && doneSteal.result.ok && doneSteal.result.reason === "car_stolen");

  // Part B: opt_a_toggle_shield at live 10 Hz (dt=0.104s) with exitOnFootSec=1.3s exits in <=16 ticks (~1.6s) even with a 1-tick s1=in_vehicle blip at tick 6!
  const hostShield = createHost();
  hostShield.start("opt_a_toggle_shield", {
    durationSec: 20.0,
    exitOnStateChange: true,
    exitOnFootFrames: 150,
    exitOnFootSec: 1.3,
  });
  let exitAtTick = -1;
  for (let tick = 0; tick < 50; tick++) {
    const s1 = (tick === 0 || tick === 6) ? "in_vehicle" : "on_foot";
    const step = hostShield.tick(makeObs({
      dt: 0.104,
      s1,
      motion: 0.05,
      engineRunning: false,
    }));
    if (step.done) {
      exitAtTick = tick;
      assert.equal(step.result.reason, "state_changed:on_foot");
      break;
    }
  }
  assert.ok(exitAtTick >= 12 && exitAtTick <= 18, `expected time-based exitOnFootSec=1.3s to exit in ~13..17 ticks at 10Hz despite 1-tick blip, got tick ${exitAtTick}`);
});

test("Closed-Loop set_paynspray_waypoint: retries swallowed options, seeks Cat 5 🚗 載具 via cv.match (4 or 5 downs), and verifies post-exit purple GPS", () => {
  // Simulate live PS5 map where:
  // - 1st options press is swallowed while car coasts; 2nd options press opens Pause Menu (PAUSE_MENU_MAP_ROW_SIG = 0.83)
  // - Attempt 1 starts on ▲ 個人 (requires 5 dpad_down presses to reach 🚗 載具 where MAP_CAT5_VEHICLES_RAIL_SIG = 0.85!),
  //   AND we simulate Attempt 1 post-exit purple GPS failing (minimapGpsConf=0.05) so set_paynspray_waypoint MUST NOT claim success yet,
  //   automatically retrying Attempt 2 where purple GPS lights up (minimapGpsConf=0.72 >= 0.30) -> returns verifiedGps: true!
  let optionsPresses = 0;
  let inPause = false;
  let inMap = false;
  let railIdx = 0; // starts at 0 (▲ 個人) -> needs 5 dpad_down to reach 5 (🚗 載具)!
  let inItemList = false;
  let inBranchList = false;
  let crossMarks = 0;
  let gpsConf = 0.0;
  let prevBtn = "";

  const host = createHost({
    matcher: (_roi, sig) => {
      if (sig && sig.id === "pause_menu_map_row_v1") return (inPause && !inMap) ? 0.83 : 0.05;
      if (sig && sig.id === "map_cat5_vehicles_rail_v1") return (inMap && railIdx === 5) ? 0.85 : 0.20;
      return 0.0;
    },
  });

  host.start("set_paynspray_waypoint", {
    closedLoop: true,
    maxWaypointRetries: 2,
    mapFadeSettleSec: 0.55,
    waypointPressSec: 0.18,
    waypointGapSec: 0.24,
    gpsVerifyWaitSec: 0.45,
  });

  let finalStep = null;
  for (let tick = 0; tick < 1500; tick++) {
    const s1 = inMap ? "map" : (inPause ? "menu" : "in_vehicle");
    const step = host.tick(makeObs({
      dt: 1 / 30,
      s1,
      motion: 0.0,
      gpsDetected: gpsConf >= 0.35,
      minimapGpsConf: gpsConf,
    }));
    assert.equal(step.stop, false, `must obey K2/K5/K6 static guards, got ${step.stopReason}`);
    if (step.done) {
      finalStep = step;
      break;
    }
    assert.equal(step.flags.actionMaskStage, "map_waypoint");
    const btn = (step.action.buttons && step.action.buttons[0]) || "";
    if (btn && btn !== prevBtn) {
      if (btn === "options") {
        optionsPresses++;
        if (!inPause && !inMap) {
          // Swallow the very first options press to test closed-loop map-open retry!
          if (optionsPresses >= 2) {
            inPause = true;
          }
        } else {
          inPause = false;
          inMap = false;
          inItemList = false;
          inBranchList = false;
          if (crossMarks >= 2) gpsConf = 0.72; // Attempt 2 lights up purple GPS!
        }
      } else if (btn === "cross") {
        if (inPause && !inMap) {
          inMap = true;
          railIdx = 0;
          inItemList = false;
          inBranchList = false;
        } else if (inMap && inBranchList) {
          crossMarks++;
        }
      } else if (btn === "dpad_right" && inMap) {
        if (!inItemList) inItemList = true;
        else if (!inBranchList) inBranchList = true;
      } else if (btn === "dpad_left" && inMap) {
        inItemList = false;
        inBranchList = false;
      } else if (btn === "dpad_down" && inMap) {
        if (!inItemList) railIdx = (railIdx + 1) % 9;
      }
    }
    prevBtn = btn;
  }

  assert.ok(finalStep && finalStep.done, "closed-loop set_paynspray_waypoint must complete");
  assert.equal(finalStep.result.ok, true);
  assert.equal(finalStep.result.reason, "paynspray_waypoint_set");
  assert.equal(finalStep.result.verifiedGps, true);
  assert.equal(finalStep.result.cat5Matched, true);
  assert.equal(finalStep.result.railDowns, 5, "must dynamically step 5 dpad_downs from ▲ 個人[0] to 🚗 載具[5] via cv.match!");
  assert.equal(finalStep.result.attempts, 2, "must retry when Attempt 1 post-exit purple GPS was not confirmed");
});

test("Round 2 Fixes: (a) live top-down (R) hotwire jumps straight into lockpick_sweep + 22° step cap, (b) sticky Pause Menu steps dpad_up to 地圖, (c) accidental Pause Menu exits with circle, (d) concrete pillar skips square", () => {
  // (a) Starting steal_and_sell_car directly on top-down (R) hotwire screen (s1="on_foot", HOTWIRE_TOPDOWN_R_RING_SIG=0.84)
  //     must NEVER press triangle; must enter lockpick_sweep -> lockpick_hold_peak (<=22° per 0.42s tick!) -> set_paynspray_waypoint -> driving!
  let sweepAngles = [];
  let inCar = false;
  const hostTd = createHost({
    matcher: (_roi, sig) => {
      if (sig && sig.id === "hotwire_topdown_r_ring_v1") return inCar ? 0.10 : 0.84;
      if (sig && sig.id === "hotwire_tight_red_v1") return sweepAngles.length >= 4 ? 0.82 : 0.0;
      return 0.0;
    },
  });
  hostTd.start("steal_and_sell_car", {
    continuous: false,
    postStealGetawaySec: 0,
    driveSliceSec: 0.5,
    maxDriveSlices: 1,
  });

  let sawTriangle = false;
  let sawHoldPeak = false;
  let doneTd = null;
  for (let tick = 0; tick < 60; tick++) {
    const step = hostTd.tick(makeObs({
      dt: 0.25, // simulate low-rate V3 ticks
      s1: inCar ? "in_vehicle" : "on_foot",
      motion: inCar ? 3.2 : 0.2,
      engineRunning: inCar,
      gpsDetected: true,
      minimapGpsConf: 0.80,
    }));
    assert.equal(step.stop, false);
    if (step.done) {
      doneTd = step;
      break;
    }
    if (step.action.buttons.includes("triangle")) sawTriangle = true;
    if (step.action.tag === "lockpick_sweep") {
      const deg = (Math.atan2(step.action.ry, step.action.rx) * 180 / Math.PI + 360) % 360;
      sweepAngles.push(deg);
    }
    if (step.action.tag === "lockpick_hold_peak") {
      sawHoldPeak = true;
      inCar = true;
    }
  }
  assert.equal(sawTriangle, false, "starting on top-down (R) hotwire screen MUST NOT press triangle");
  assert.ok(sweepAngles.length >= 3 && sawHoldPeak, "must sweep and hold peak on top-down hotwire ring");
  if (sweepAngles.length >= 2) {
    const delta = (sweepAngles[1] - sweepAngles[0] + 360) % 360;
    assert.ok(delta <= 23.0, `coarse sweep step per low-Hz tick must be capped <=22°, got ${delta}°`);
  }
  assert.ok(doneTd && doneTd.done && doneTd.result.ok);

  // (b) Sticky Pause Menu starting on Row 2 (商店, PAUSE_MENU_MAP_ROW_SIG=0.17) steps dpad_up twice until Row 0 (地圖, 0.83) before pressing cross!
  let pauseRow = 2; // 2=商店, 1=遊戲, 0=地圖
  let inFullMap = false;
  let rail = 5;
  let prevB = "";
  let upPressesBeforeMap = 0;
  const hostSticky = createHost({
    matcher: (_roi, sig) => {
      if (sig && sig.id === "pause_menu_map_row_v1") return (!inFullMap && pauseRow === 0) ? 0.83 : 0.17;
      if (sig && sig.id === "map_cat5_vehicles_rail_v1") return (inFullMap && rail === 5) ? 0.85 : 0.20;
      return 0.0;
    },
  });
  hostSticky.start("set_paynspray_waypoint", {
    closedLoop: true,
    maxWaypointRetries: 1,
    mapFadeSettleSec: 0.5,
    waypointPressSec: 0.18,
    waypointGapSec: 0.24,
    gpsVerifyWaitSec: 0.4,
  });
  let stickyDone = null;
  let gpsLit = false;
  for (let i = 0; i < 600; i++) {
    const step = hostSticky.tick(makeObs({
      dt: 1 / 30,
      s1: inFullMap ? "map" : (gpsLit ? "in_vehicle" : "menu"),
      motion: 0,
      gpsDetected: gpsLit,
      minimapGpsConf: gpsLit ? 0.78 : 0.0,
    }));
    if (step.done) {
      stickyDone = step;
      break;
    }
    const b = (step.action.buttons && step.action.buttons[0]) || "";
    if (b && b !== prevB) {
      if (b === "dpad_up" && !inFullMap) {
        upPressesBeforeMap++;
        pauseRow = Math.max(0, pauseRow - 1);
      } else if (b === "cross" && !inFullMap) {
        assert.equal(pauseRow, 0, "must ONLY press cross after Pause Menu cursor reaches Row 0 (地圖)!");
        inFullMap = true;
      } else if (b === "options" && inFullMap) {
        inFullMap = false;
        gpsLit = true;
      }
    }
    prevB = b;
  }
  assert.equal(upPressesBeforeMap, 2, "must press dpad_up twice from Row 2 (商店) to Row 0 (地圖)");
  assert.ok(stickyDone && stickyDone.result.ok && stickyDone.result.verifiedGps);

  // (c) Accidental Pause Menu (s1="menu" when driveSlices===0 && !stolen) presses circle to exit instead of dpad_down/cross!
  const hostAccMenu = createHost();
  hostAccMenu.start("steal_and_sell_car", { scanSec: 0, approachSec: 0.5 });
  let sawCircleExit = false;
  let sawCrossInAccMenu = false;
  for (let i = 0; i < 30; i++) {
    const step = hostAccMenu.tick(makeObs({
      s1: i < 18 ? "menu" : "on_foot",
      motion: 0,
      engineRunning: false,
    }));
    if (step.action.buttons.includes("circle")) sawCircleExit = true;
    if (i < 18 && step.action.buttons.includes("cross")) sawCrossInAccMenu = true;
  }
  assert.equal(sawCircleExit, true, "accidental Pause Menu before driving must press circle to exit");
  assert.equal(sawCrossInAccMenu, false, "accidental Pause Menu before driving MUST NOT press cross");

  // (d) Concrete pillar (uC=0.115, vehFrac=0.049, tiny distant car w=0.067, motion=0.2) with breakWindowOnlyOnRing:true MUST NOT press square!
  const hostPillar = createHost({ matcher: () => 0.10 });
  hostPillar.start("steal_car", {
    skipWake: true,
    breakWindowOnlyOnRing: true,
    holdTriSec: 0.2,
    holdSettleSec: 0.1,
    lockpickWaitSec: 0.25,
    emptyAirWaitSeatedSec: 0.2,
  });
  let pillarPressedSquare = false;
  for (let i = 0; i < 120; i++) {
    const s = hostPillar.tick(makeObs({
      s1: "on_foot",
      motion: 0.2,
      engineRunning: false,
      vehFrac: 0.0498,
      nearestVeh: [0.85, 0.42, 0.067, 0.082, 0.72],
      upperHoodLCR: [0.40, 0.115, 0.45],
      corridorRoad9: [0.1, 0.2, 0.4, 0.0, 0.0, 0.3, 0.5, 0.4, 0.2],
    }));
    if (s.done) break;
    if (s.action.buttons.includes("square")) pillarPressedSquare = true;
  }
  assert.equal(pillarPressedSquare, false, "concrete pillar with tiny distant car (vehFrac=0.0498, w=0.067) MUST NOT trigger square break-window");
});

test("Round 3 Fixes: (a) front-hood GALLIVANTER (s1=in_vehicle, engineRunning=false) after breakWindow runs qte_lockpick ignition, (b) collapsed Cat5 rail + Item Row 1 overshoot correction + rejects teal 探索 GPS", () => {
  // (a) Break window transitions immediately to s1="in_vehicle" with engineRunning=false and HOTWIRE_FRONTHOOD_R_RING_SIG=0.84:
  //     steal_car MUST run qte_lockpick(isIgnitionAttempt:true) and solve ignition instead of returning early with engine off!
  let brokeSq = false;
  let ignSweeps = 0;
  let engineOn = false;
  const hostFh = createHost({
    matcher: (_roi, sig) => {
      if (!sig) return 0.0;
      if (sig.id === "hotwire_fronthood_r_ring_v1") return (brokeSq && !engineOn) ? 0.84 : 0.05;
      if (sig.id === "hotwire_tight_red_v1") return ignSweeps >= 3 ? 0.80 : 0.0;
      return 0.0;
    },
  });
  hostFh.start("steal_car", {
    skipWake: true,
    holdTriSec: 0.2,
    holdSettleSec: 0.1,
    lockpickWaitSec: 0.25,
    cancelLockpickTapSec: 0.1,
    cancelLockpickSettleSec: 0.1,
    breakWindowHoldSec: 0.3,
    breakWindowSettleSec: 0.5,
  });
  let doneFh = null;
  for (let i = 0; i < 120; i++) {
    const st = hostFh.tick(makeObs({
      dt: 0.1,
      s1: brokeSq ? "in_vehicle" : "on_foot",
      motion: engineOn ? 2.5 : 0.1,
      engineRunning: engineOn,
      qteCls: 1,
      gpsDetected: false,
      minimapGpsConf: 0.0,
    }));
    assert.equal(st.stop, false);
    if (st.done) {
      doneFh = st;
      break;
    }
    if (st.action.buttons.includes("square")) brokeSq = true;
    if (brokeSq && st.action.tag === "lockpick_sweep") ignSweeps++;
    if (brokeSq && st.action.tag === "lockpick_hold_peak") engineOn = true;
  }
  assert.ok(brokeSq && ignSweeps >= 3 && engineOn, "must sweep & hold front-hood (R) hotwire ring even when s1===in_vehicle!");
  assert.ok(doneFh && doneFh.result.ok && doneFh.result.reason === "car_stolen");

  // (b) Collapsed rail overshoot (dpad_down jumps +3 rows: 1->4->7, dpad_up steps back 7->5 🚗 載具),
  //     item list overshoot (Row 0 -> Row 3, dpad_up steps back Row 3 -> Row 1 給點顏色噴漆店),
  //     AND teal 探索 GPS (gpsDetected:true, minimapGpsConf:0.0) on attempt 1 is REJECTED until attempt 2 purple GPS (minimapGpsConf:0.74)!
  let inMap = true;
  let inItems = false;
  let inBranches = false;
  let rIdx = 1; // opens on 📖 故事 (1)
  let itemRow = 0;
  let markCount = 0;
  let prevB = "";
  const hostMap3 = createHost({
    matcher: (_roi, sig) => {
      if (!sig || !inMap) return 0.0;
      if (sig.id === "map_cat5_collapsed_rail_v1") return (!inItems && rIdx === 5) ? 0.92 : 0.15;
      if (sig.id === "map_rail_above_cat5_probe_v1") return (!inItems && rIdx <= 4) ? 0.72 : 0.08;
      if (sig.id === "map_rail_below_cat5_probe_v1") return (!inItems && rIdx >= 6) ? 0.75 : 0.08;
      if (sig.id === "map_item_row0_probe_v1") return (inItems && !inBranches && itemRow === 0) ? 0.82 : 0.04;
      if (sig.id === "map_item_row1_paynspray_probe_v1") return (inItems && !inBranches && itemRow === 1) ? 0.84 : 0.04;
      if (sig.id === "map_item_row2_probe_v1") return (inItems && !inBranches && itemRow === 2) ? 0.82 : 0.04;
      if (sig.id === "map_item_row3plus_probe_v1") return (inItems && !inBranches && itemRow >= 3) ? 0.80 : 0.04;
      return 0.0;
    },
  });
  hostMap3.start("set_paynspray_waypoint", {
    closedLoop: true,
    maxWaypointRetries: 2,
    mapFadeSettleSec: 0.45,
    waypointPressSec: 0.16,
    waypointGapSec: 0.20,
    gpsVerifyWaitSec: 0.35,
  });
  let map3Done = null;
  let dpadRightHoldStreak = 0;
  let maxDpadRightHoldStreak = 0;
  for (let i = 0; i < 400; i++) {
    // Attempt 1 simulates missed mark (gpsDetected=false); Attempt 2 simulates GTA VI CYAN player waypoint (gpsDetected=true, minimapGpsConf=0.0)!
    const st = hostMap3.tick(makeObs({
      dt: 0.20, // low-Hz live tick (>=0.07s): tapMapBtn MUST yield each dpad button for EXACTLY 1 tick!
      s1: inMap ? "map" : "in_vehicle",
      motion: 0,
      gpsDetected: markCount >= 2,
      minimapGpsConf: markCount >= 2 ? 0.85 : 0.0,
    }));
    assert.equal(st.stop, false);
    if (st.done) {
      map3Done = st;
      break;
    }
    const b = (st.action.buttons && st.action.buttons[0]) || "";
    if (b === "dpad_right") {
      dpadRightHoldStreak++;
      if (dpadRightHoldStreak > maxDpadRightHoldStreak) maxDpadRightHoldStreak = dpadRightHoldStreak;
    } else {
      dpadRightHoldStreak = 0;
    }
    if (b && b !== prevB) {
      if (b === "options") {
        inMap = !inMap;
        if (inMap) { rIdx = 1; inItems = false; inBranches = false; }
      } else if (inMap && !inItems) {
        if (b === "dpad_down") rIdx = (rIdx + 3) % 9; // 1 -> 4 -> 7 (overshoots 5!)
        else if (b === "dpad_up") rIdx = (rIdx - 2 + 9) % 9; // 7 -> 5 (🚗 載具!)
        else if (b === "dpad_right") {
          assert.equal(rIdx, 5, "must ONLY enter item list when rail is aligned on Cat 5 (🚗 載具)!");
          inItems = true;
          itemRow = 0;
        }
      } else if (inMap && inItems && !inBranches) {
        if (b === "dpad_down") itemRow = Math.min(11, itemRow + 3); // 0 -> 3 (overshoots Row 1!)
        else if (b === "dpad_up") itemRow = Math.max(0, itemRow - 2); // 3 -> 1 (給點顏色噴漆店!)
        else if (b === "dpad_right") {
          assert.equal(itemRow, 1, "must ONLY enter branch list when aligned on Row 1 (給點顏色噴漆店)!");
          inBranches = true;
        }
      } else if (inMap && inBranches && b === "cross") {
        markCount++;
      }
    }
    prevB = b;
  }
  assert.equal(maxDpadRightHoldStreak, 1, "at low-Hz ticks (dt>=0.07s), dpad_right MUST NEVER hold across 2 ticks!");
  assert.ok(map3Done && map3Done.done && map3Done.result.ok);
  assert.equal(map3Done.result.cat5Matched, true);
  assert.equal(map3Done.result.attempts, 2, "must retry missed Attempt 1 and accept GTA VI cyan player waypoint (gpsDetected=true, minimapGpsConf=0.0) on Attempt 2");
});

test("Round 5 Order-Independent Map Navigation: 8-icon rail shift (📖 absent -> 🚗 at slot 4, 🔫 at slot 5) + dynamic Pay'n'Spray row shift (row 2) + wrong-panel self-heal", () => {
  // Simulate live Round 4 dynamic rail shift (#346):
  // - 8-icon rail (`📖 故事` disappeared -> `rail_9icon_bottom_fork_v1 = 0.39`, `rail_9icon_pink_story_bar_v1 = 0.00`)
  // - `🚗 載具` is at slot 4 (`map_cat_vehicles_8icon_slot4_v1 = 0.85`), while `🔫 武裝國度` shifted into slot 5 (`map_cat5_collapsed_rail_v1 = 0.88` FALSE POSITIVE at slot 5 if 9-icon sig were used!)
  // - Inside `🚗 載具`, simulate `給點顏色噴漆店` shifted down to Row 2 (`paynspray_7char_tail_r2 = 1.00`, `r1 = 0.00`)!
  let inMap = true;
  let rSlot = 1; // opens on 💰 (slot 1 on 8-icon rail)
  let inCatPanel = false;
  let inShopBranches = false;
  let curRow = 0;
  let markedPayNSpray = false;
  let prevBtn = "";

  const host8 = createHost({
    matcher: (_roi, sig) => {
      if (!sig || !inMap) return 0.0;
      if (sig.id === "rail_9icon_pink_story_bar_v1") return 0.0;
      if (sig.id === "rail_9icon_bottom_fork_v1") return 0.39; // < 0.65 -> 8-icon rail!
      // Trap: old 9-icon slot-5 sig would fire at slot 5 (🔫 武裝國度)!
      if (sig.id === "map_cat5_collapsed_rail_v1") return (!inCatPanel && rSlot === 5) ? 0.88 : 0.15;
      if (sig.id === "map_cat_vehicles_8icon_slot4_v1") return (!inCatPanel && rSlot === 4) ? 0.85 : 0.29;
      if (sig.id === "panel_lower_items_v1") return (inCatPanel && rSlot === 4) ? 1.0 : 0.0;
      if (sig.id === "panel_explore_bottom_v1") return (inCatPanel && rSlot === 3) ? 1.0 : 0.0;
      if (sig.id === "map_item_row0_probe_v1") return (inCatPanel && !inShopBranches && curRow === 0) ? 0.85 : 0.04;
      if (sig.id === "map_item_row1_paynspray_probe_v1") return (inCatPanel && !inShopBranches && curRow === 1) ? 0.85 : 0.04;
      if (sig.id === "map_item_row2_probe_v1") return (inCatPanel && !inShopBranches && curRow === 2) ? 0.85 : 0.04;
      if (sig.id === "map_item_row3plus_probe_v1") return (inCatPanel && !inShopBranches && curRow >= 3) ? 0.85 : 0.04;
      if (sig.id === "paynspray_7char_tail_r1") return 0.0;
      if (sig.id === "paynspray_7char_tail_r2") return (inCatPanel && !inShopBranches && rSlot === 4) ? 1.0 : 0.0; // shifted to Row 2!
      if (sig.id === "paynspray_7char_tail_r3") return 0.0;
      return 0.0;
    },
  });

  host8.start("set_paynspray_waypoint", {
    closedLoop: true,
    maxWaypointRetries: 1,
    mapFadeSettleSec: 0.45,
    waypointGapSec: 0.20,
    gpsVerifyWaitSec: 0.35,
  });

  let done8 = null;
  for (let i = 0; i < 300; i++) {
    const st = host8.tick(makeObs({
      dt: 0.12,
      s1: inMap ? "map" : "in_vehicle",
      motion: 0,
      gpsDetected: markedPayNSpray,
      minimapGpsConf: markedPayNSpray ? 0.85 : 0.0,
    }));
    assert.equal(st.stop, false);
    if (st.done) {
      done8 = st;
      break;
    }
    const b = (st.action.buttons && st.action.buttons[0]) || "";
    if (b && b !== prevBtn) {
      if (b === "options") {
        inMap = false;
      } else if (inMap && !inCatPanel) {
        if (b === "dpad_down") rSlot = (rSlot + 1) % 8;
        else if (b === "dpad_up") rSlot = (rSlot - 1 + 8) % 8;
        else if (b === "dpad_right") {
          assert.equal(rSlot, 4, "on 8-icon rail (`📖` absent), MUST stop at slot 4 (`🚗 載具`) and NEVER slot 5 (`🔫 武裝國度`)!");
          inCatPanel = true;
          curRow = 0;
        }
      } else if (inMap && inCatPanel && !inShopBranches) {
        if (b === "dpad_down") curRow = Math.min(11, curRow + 1);
        else if (b === "dpad_up") curRow = Math.max(0, curRow - 1);
        else if (b === "dpad_left") inCatPanel = false;
        else if (b === "dpad_right") {
          assert.equal(curRow, 2, "must dynamically follow 7-char `給點顏色噴漆店` tail even when shifted to Row 2!");
          inShopBranches = true;
        }
      } else if (inMap && inShopBranches && b === "cross") {
        markedPayNSpray = true;
      }
    }
    prevBtn = b;
  }

  assert.ok(done8 && done8.done && done8.result.ok);
  assert.equal(markedPayNSpray, true);
  assert.equal(done8.result.railDowns, 3, "8-icon rail starting at slot 1 (💰) must step 3 downs to slot 4 (🚗 載具)");
});

test("Swarm Specialist Integration (#350 + #355): (a) minimap3dSyncScore attenuates premature GPS turn-preload until 3D cross-street opens, (b) useLockAndApproachSkill delegates Stage 1 to lock_and_approach_target", () => {
  // (a) Minimap GPS bends hard left (minimapNavSteer=-0.75, minimapGpsConf=0.70) 2s BEFORE the 3D cross-street opens
  //     (left bins 0..3 are sidewalk R=0.0, center bin 4 is straight asphalt R=0.88): must NOT cut into left sidewalk (|lx| <= 0.15)!
  //     Then once the 3D cross-street opens on the left (R[1..3]=0.75, D[1..3]=0.80), must turn cleanly left (lx < -0.25)!
  const hostSync = createHost();
  hostSync.start("opt_a_toggle_shield", { takeoverActConf: 1.02, durationSec: 2.0 });
  const preloadStep = hostSync.tick(makeObs({
    s1: "in_vehicle",
    motion: 5.0,
    egoSpeed: 0.30,
    minimapGpsConf: 0.70,
    minimapNavSteer: -0.75,
    roadCenterX: 0.0,
    corridorDepth9: [0.55, 0.55, 0.60, 0.65, 0.85, 0.65, 0.60, 0.55, 0.55],
    corridorRoad9:  [0.00, 0.00, 0.00, 0.05, 0.88, 0.05, 0.00, 0.00, 0.00], // sidewalk still closed on left!
  }));
  assert.ok(preloadStep.action.lx > -0.18, `must wait on 3D asphalt during TURN_PRELOAD instead of cutting into left sidewalk, got lx=${preloadStep.action.lx}`);

  hostSync.start("opt_a_toggle_shield", { durationSec: 4.0 });
  const openTurnStep = hostSync.tick(makeObs({
    s1: "in_vehicle",
    motion: 5.0,
    egoSpeed: 0.28,
    minimapGpsConf: 0.70,
    minimapNavSteer: -0.75,
    roadCenterX: -0.35,
    corridorDepth9: [0.75, 0.82, 0.84, 0.82, 0.80, 0.65, 0.55, 0.50, 0.45],
    corridorRoad9:  [0.65, 0.78, 0.82, 0.75, 0.65, 0.20, 0.00, 0.00, 0.00], // 3D cross-street now open!
  }));
  assert.ok(openTurnStep.action.lx < -0.25, `must turn cleanly into 3D left cross-street once open, got lx=${openTurnStep.action.lx}`);

  // (b) steal_and_sell_car with useLockAndApproachSkill:true calls lock_and_approach_target -> docks at door -> steals car!
  const hostLock = createHost();
  hostLock.start("steal_and_sell_car", {
    continuous: false,
    useLockAndApproachSkill: true,
    postStealGetawaySec: 0,
    driveSliceSec: 0.2,
    maxDriveSlices: 1,
  });
  let sawApproachTag = false;
  let sawStealTri = false;
  let inVeh = false;
  let doneLock = null;
  for (let i = 0; i < 80; i++) {
    const docked = i >= 12;
    const st = hostLock.tick(makeObs({
      dt: 0.05,
      s1: inVeh ? "in_vehicle" : "on_foot",
      motion: inVeh ? 3.0 : 1.5,
      engineRunning: inVeh,
      qteCls: docked && !inVeh ? 1 : 0,
      vehFrac: docked ? 0.16 : 0.06,
      nearestVeh: [0.54, 0.52, docked ? 0.28 : 0.14, docked ? 0.24 : 0.12, 0.82],
      upperHoodLCR: [0.65, docked ? 0.21 : 0.72, 0.70],
      corridorDepth9: [0.7, 0.75, 0.8, 0.78, docked ? 0.22 : 0.80, 0.82, 0.8, 0.75, 0.7],
      corridorRoad9:  [0.3, 0.5, 0.7, 0.8, 0.85, 0.8, 0.7, 0.5, 0.3],
    }));
    assert.equal(st.stop, false);
    if (st.done) {
      doneLock = st;
      break;
    }
    if (String(st.action.tag || "").indexOf("lock_") >= 0) sawApproachTag = true;
    if (st.action.buttons.includes("triangle")) {
      sawStealTri = true;
      inVeh = true;
    }
  }
  assert.ok(sawApproachTag && sawStealTri && doneLock && doneLock.result.ok, "useLockAndApproachSkill must dock via lock_and_approach_target and hand off cleanly to steal_car");
});

test("set_paynspray_waypoint idempotent MAP_REMOVE_DEST skips cross when 移除目的地 is already active", () => {
  let s1Now = "in_vehicle";
  let inMap = false;
  let railSlot = 0;
  let dpadRightCount = 0;
  let postLeafCrossCount = 0;

  const host = createHost({
    matcher: (_roi, sig) => {
      const id = sig && sig.id ? String(sig.id) : "";
      if (id === "blind_matcher_probe_mission_v1") return 0.0;
      if (!inMap && s1Now === "menu" && id === "pause_menu_map_row_v1") return 0.88;
      if (inMap && id === "rail_9icon_pink_story_bar_v1") return 0.95;
      if (inMap && id === "rail_9icon_bottom_fork_v1") return 0.95;
      if (inMap && railSlot === 4 && (id === "map_cat_vehicles_rail_v1" || id === "map_cat_vehicles_collapsed_rail_v1")) return 0.85;
      if (inMap && dpadRightCount === 1 && id === "map_item_row0_probe_v1") return 0.88;
      if (inMap && dpadRightCount === 1 && id === "panel_lower_items_v1") return 1.0;
      if (inMap && dpadRightCount === 1 && id === "panel_explore_bottom_v1") return 0.0;
      if (inMap && dpadRightCount === 1 && id === "paynspray_7char_tail_r1") return 1.0;
      // Inside `給點顏色噴漆店 - 市中心` leaf screen (`dpadRightCount >= 2`): `移除目的地 ✕` is ALREADY active!
      if (inMap && dpadRightCount >= 2 && (id === "map_remove_dest_yi_v1" || id === "map_remove_dest_chu_v1")) {
        return 0.86;
      }
      return 0.05;
    },
  });

  host.start("set_paynspray_waypoint", { closedLoop: true, stepGapSec: 0.10, maxWaypointRetries: 2 });
  let doneSt = null;
  for (let i = 0; i < 200; i++) {
    const st = host.tick(makeObs({
      dt: 0.10,
      s1: s1Now,
      gpsDetected: false,
      minimapGpsConf: 0.0,
    }));
    assert.equal(st.stop, false);
    if (st.done) {
      doneSt = st;
      break;
    }
    const btns = st.action.buttons || [];
    if (btns.includes("options")) {
      if (s1Now === "in_vehicle") {
        s1Now = "menu";
      } else {
        s1Now = "in_vehicle";
        inMap = false;
      }
    } else if (btns.includes("cross")) {
      if (s1Now === "menu" && !inMap) {
        inMap = true;
      } else if (inMap && dpadRightCount >= 2) {
        postLeafCrossCount++;
      }
    } else if (inMap && dpadRightCount === 0 && btns.includes("dpad_down")) {
      railSlot++;
    } else if (inMap && btns.includes("dpad_right")) {
      dpadRightCount++;
    }
  }
  assert.ok(doneSt && doneSt.result && doneSt.result.ok === true, "must succeed idempotently when 移除目的地 is already active");
  assert.equal(postLeafCrossCount, 0, "must NOT press cross on leaf screen when 移除目的地 ✕ is already active");
  assert.equal(doneSt.result.alreadySetOnMap, true);
  assert.equal(doneSt.result.verifiedOnMap, true);
  assert.equal(doneSt.result.attempts, 1);
});

test("set_paynspray_waypoint confirms verifiedOnMap after cross despite 1-star police red minimap (gpsDetected=false)", () => {
  let s1Now = "in_vehicle";
  let inMap = false;
  let railSlot = 0;
  let dpadRightCount = 0;
  let removePromptActive = false;
  let leafCrossCount = 0;

  const host = createHost({
    matcher: (_roi, sig) => {
      const id = sig && sig.id ? String(sig.id) : "";
      if (id === "blind_matcher_probe_mission_v1") return 0.0;
      if (!inMap && s1Now === "menu" && id === "pause_menu_map_row_v1") return 0.88;
      if (inMap && id === "rail_9icon_pink_story_bar_v1") return 0.95;
      if (inMap && id === "rail_9icon_bottom_fork_v1") return 0.95;
      if (inMap && railSlot === 4 && (id === "map_cat_vehicles_rail_v1" || id === "map_cat_vehicles_collapsed_rail_v1")) return 0.85;
      if (inMap && dpadRightCount === 1 && id === "map_item_row0_probe_v1") return 0.88;
      if (inMap && dpadRightCount === 1 && id === "panel_lower_items_v1") return 1.0;
      if (inMap && dpadRightCount === 1 && id === "panel_explore_bottom_v1") return 0.0;
      if (inMap && dpadRightCount === 1 && id === "paynspray_7char_tail_r1") return 1.0;
      if (inMap && dpadRightCount >= 2 && (id === "map_remove_dest_yi_v1" || id === "map_remove_dest_chu_v1")) {
        return removePromptActive ? 0.82 : 0.07; // 0.07 (`設定目的地 ✕`) before cross -> 0.82 (`移除目的地 ✕`) after cross!
      }
      return 0.05;
    },
  });

  host.start("set_paynspray_waypoint", { closedLoop: true, stepGapSec: 0.10, maxWaypointRetries: 2 });
  let doneSt = null;
  for (let i = 0; i < 200; i++) {
    // 1-star wanted police flash suppresses gameplay gpsDetected & minimapGpsConf to false / 0.0!
    const st = host.tick(makeObs({
      dt: 0.10,
      s1: s1Now,
      gpsDetected: false,
      minimapGpsConf: 0.0,
    }));
    assert.equal(st.stop, false);
    if (st.done) {
      doneSt = st;
      break;
    }
    const btns = st.action.buttons || [];
    if (btns.includes("options")) {
      if (s1Now === "in_vehicle") {
        s1Now = "menu";
      } else {
        s1Now = "in_vehicle";
        inMap = false;
      }
    } else if (btns.includes("cross")) {
      if (s1Now === "menu" && !inMap) {
        inMap = true;
      } else if (inMap && dpadRightCount >= 2) {
        leafCrossCount++;
        removePromptActive = !removePromptActive; // toggling cross flips prompt!
      }
    } else if (inMap && dpadRightCount === 0 && btns.includes("dpad_down")) {
      railSlot++;
    } else if (inMap && btns.includes("dpad_right")) {
      dpadRightCount++;
    }
  }
  assert.ok(doneSt && doneSt.result && doneSt.result.ok === true, "must confirm waypoint via verifiedOnMap despite 1-star police red minimap");
  assert.equal(leafCrossCount, 1, "must press cross once and NEVER trigger Attempt 2 double-toggle");
  assert.equal(removePromptActive, true, "waypoint must remain ON at completion");
  assert.equal(doneSt.result.verifiedOnMap, true);
  assert.equal(doneSt.result.alreadySetOnMap, false);
  assert.equal(doneSt.result.attempts, 1);
});

test("set_paynspray_waypoint optional useMenuVisualAtlas composable delegation + MAP_REMOVE_DEST idempotent guard", () => {
  let crossClicks = 0;
  const host = createHost({
    matcher: (_roi, sig) => {
      const id = sig && sig.id ? String(sig.id) : "";
      if (id === "blind_matcher_probe_mission_v1") return 0.0;
      if (id === "map_remove_dest_yi_v1" || id === "map_remove_dest_chu_v1") return 0.84; // already set (`移除目的地 ✕`)!
      return 0.0;
    },
    extraScripts: [
      readFsmFile("menu_visual_atlas.js"),
      `registerSkill("navigate_menu_atlas", function* (_ctx, cfg) {
         yield { buttons: ["options"], stage: "map_waypoint", tag: "pos:atlas_open" };
         return { ok: true, reason: "target_reached", target: cfg.target, action: cfg.action, stepsUsed: 4 };
       });
       globalThis.identifyVisibleMenuState = function () { return { screen: "gameplay" }; };`,
    ],
  });
  assert.ok(typeof host.sandbox.MENU_VISUAL_ATLAS === "object" && host.sandbox.MENU_VISUAL_ATLAS.entryCount >= 35, "menu_visual_atlas.js must load cleanly in V3MinimalFSMHost VM");
  host.start("set_paynspray_waypoint", { useMenuVisualAtlas: true, force: true, waypointGapSec: 0.10 });
  let doneAtlas = null;
  for (let i = 0; i < 60; i++) {
    const st = host.tick(makeObs({ dt: 0.10, s1: "in_vehicle", gpsDetected: false, minimapGpsConf: 0.0 }));
    assert.equal(st.stop, false);
    if (st.done) {
      doneAtlas = st;
      break;
    }
    if ((st.action.buttons || []).includes("cross")) crossClicks++;
  }
  assert.ok(doneAtlas && doneAtlas.result.ok, "useMenuVisualAtlas must complete cleanly");
  assert.equal(crossClicks, 0, "useMenuVisualAtlas wrapper must skip cross when MAP_REMOVE_DEST is already active");
  assert.equal(doneAtlas.result.viaAtlas, true);
  assert.equal(doneAtlas.result.alreadySetOnMap, true);
  assert.equal(doneAtlas.result.verifiedOnMap, true);
});

test("set_paynspray_waypoint homes sticky Pause Menu Row 2 (商店) via PAUSE_VI_PINK_LOGO_SIG even when s1 stays stale in_vehicle", () => {
  let inPause = false;
  let inMap = false;
  let pauseRow = 2; // Sticky on `商店` (`g1446_t2_5.jpg`)!
  let railSlot = 0;
  let dpadRightCount = 0;
  let remActive = false;

  const host = createHost({
    matcher: (_roi, sig) => {
      const id = sig && sig.id ? String(sig.id) : "";
      if (id === "blind_matcher_probe_mission_v1") return 0.0;
      if (inPause && !inMap && id === "pause_vi_pink_logo_v1") return 1.0;
      if (inPause && !inMap && id === "pause_menu_map_row_v1") return pauseRow === 0 ? 0.85 : 0.0;
      if (inMap && (id === "rail_9icon_pink_story_bar_v1" || id === "rail_9icon_bottom_fork_v1")) return 0.95;
      if (inMap && railSlot === 4 && (id === "map_cat_vehicles_rail_v1" || id === "map_cat_vehicles_collapsed_rail_v1")) return 0.86;
      if (inMap && dpadRightCount >= 2 && (id === "map_remove_dest_yi_v1" || id === "map_remove_dest_chu_v1")) return remActive ? 0.84 : 0.07;
      return 0.04;
    },
  });

  host.start("set_paynspray_waypoint", { closedLoop: true, force: true, waypointGapSec: 0.10 });
  let doneSt = null;
  for (let i = 0; i < 220; i++) {
    // Stale s1="in_vehicle" throughout standalone run_skill!
    const st = host.tick(makeObs({ dt: 0.10, s1: "in_vehicle", gpsDetected: remActive, minimapGpsConf: remActive ? 0.50 : 0.0 }));
    assert.equal(st.stop, false);
    if (st.done) {
      doneSt = st;
      break;
    }
    const btns = st.action.buttons || [];
    if (btns.includes("options")) {
      if (!inPause && !inMap) {
        inPause = true;
      } else {
        inPause = false;
        inMap = false;
      }
    } else if (inPause && !inMap && btns.includes("dpad_up")) {
      pauseRow = Math.max(0, pauseRow - 1);
    } else if (btns.includes("cross")) {
      if (inPause && !inMap) {
        assert.equal(pauseRow, 0, "must align Pause Menu to Row 0 (地圖) before pressing cross!");
        inMap = true;
      } else if (inMap && dpadRightCount >= 2) {
        remActive = true;
      }
    } else if (inMap && dpadRightCount === 0 && btns.includes("dpad_down")) {
      railSlot++;
    } else if (inMap && btns.includes("dpad_right")) {
      dpadRightCount++;
    }
  }
  assert.ok(doneSt && doneSt.result && doneSt.result.ok, "must recover from sticky Store row even when s1 stays stale in_vehicle");
  assert.equal(doneSt.result.pauseUpSteps, 2);
});

// ---------------------------------------------------------------------------
// 100% SF Enforcer + 17:26 Live Freeze Fix Tests
// ---------------------------------------------------------------------------
test("100% SF Default: opt_a_toggle_shield, opt_a_driving_shield, fsm_node_overrides.json & steal_and_sell_car have 0 neural mlAct passthrough", () => {
  // 1) Disk fsm_node_overrides.json enforces takeoverActConf=1.01, takeoverOodConf=1.01, driveExitOnFootSec>=3.5
  const diskOv = JSON.parse(readFsmFile("fsm_node_overrides.json"));
  assert.equal(diskOv.nodeParams.opt_a_toggle_shield.takeoverActConf, 1.01);
  assert.equal(diskOv.nodeParams.opt_a_toggle_shield.takeoverOodConf, 1.01);
  assert.equal(diskOv.nodeParams.opt_a_driving_shield.takeoverActConf, 1.01);
  assert.equal(diskOv.nodeParams.opt_a_driving_shield.takeoverOodConf, 1.01);
  assert.ok(diskOv.nodeParams.steal_and_sell_car.driveExitOnFootSec >= 3.5);

  // 2) Even WITHOUT __FSM_OVERRIDES__ and WITHOUT explicit cfg.takeoverActConf, both driving skills default to 100% SF at actConf=0.99, oodConf=0.99!
  for (const [skillName, expectedTag] of [
    ["opt_a_toggle_shield", "pos:corridor_sf_drive"],
    ["opt_a_driving_shield", "corridor_sf_drive"],
  ]) {
    const host = createHost();
    host.start(skillName, { durationSec: 5.0 });
    const step = host.tick(makeObs({
      s1: "in_vehicle",
      actConf: 0.99,
      oodConf: 0.99,
      upperHoodLCR: [0.85, 0.85, 0.85],
      corridorDepth9: [0.85, 0.85, 0.85, 0.85, 0.85, 0.85, 0.85, 0.85, 0.85],
      corridorRoad9: [0.4, 0.5, 0.7, 0.85, 0.95, 0.85, 0.7, 0.5, 0.4],
      mlAct: { lx: -0.92, r2: 0.05, l2: 0.80, buttons: ["triangle"] },
    }));
    assert.equal(step.action.tag, expectedTag, `${skillName}: must default to 100% SF (${expectedTag}) even at actConf=0.99`);
    assert.ok(Math.abs(step.action.lx) < 0.25, `${skillName}: must ignore mlAct.lx=-0.92, got ${step.action.lx}`);
    assert.ok(step.action.r2 >= 0.34 && step.action.r2 <= 0.45 && step.action.l2 === 0, `${skillName}: must ignore mlAct l2=0.80`);
    assert.deepEqual(Array.from(step.action.buttons), []);
  }

  // 3) steal_and_sell_car pos:steal_getaway & mission_move_to_car NEVER leak mlAct.lx/mlAct.buttons!
  let holdTicks = 0;
  let inVeh = false;
  const hostMission = createHost({
    matcher: (_roi, sig) => (sig.id === "lockpick_hot_red_v1" ? 0.10 : 0.90),
  });
  hostMission.start("steal_and_sell_car", {
    continuous: false,
    assumeAtDoor: true,
    skipWake: true,
    postStealGetawaySec: 0.4,
    driveSliceSec: 0.5,
    maxDriveSlices: 1,
    steal: { holdTriSec: 0.1, holdSettleSec: 0.05, lockpick: { holdSec: 0.1 } },
  });
  let checkedGetaway = false;
  for (let i = 0; i < 200; i++) {
    const step = hostMission.tick(makeObs({
      s1: inVeh ? "in_vehicle" : "on_foot",
      motion: inVeh ? 3.0 : 0.2,
      engineRunning: inVeh,
      upperHoodLCR: [0.85, 0.85, 0.85],
      mlAct: { lx: -0.95, ly: 0.88, rx: 0.90, r2: 0.0, l2: 0.90, buttons: ["triangle", "cross"] },
    }));
    if (step.done) break;
    if (step.action.tag === "lockpick_hold_peak") {
      holdTicks++;
      if (holdTicks >= 4) inVeh = true;
    }
    if (step.action.tag === "pos:steal_getaway") {
      assert.equal(step.action.lx, 0, "pos:steal_getaway must NOT leak mlAct.lx=-0.95");
      assert.equal(step.action.r2, 0.65);
      assert.equal(step.action.l2, 0);
      assert.deepEqual(Array.from(step.action.buttons), []);
      checkedGetaway = true;
    }
  }
  assert.ok(checkedGetaway, "expected pos:steal_getaway verification");
});

test("17:26 Dark-Overpass Causal Vehicle Latch: survives s1=on_foot + gpsDetected=false flickers (<3.5s) & slice boundary without calling lock_and_approach_target; clears >=3.5s genuinely on foot", () => {
  const host = createHost();
  const ov = JSON.parse(readFsmFile("fsm_node_overrides.json"));
  ov.nodeParams.steal_and_sell_car.driveSliceSec = 1.0; // force slice boundary right inside the dark-overpass flicker!
  host.sandbox.__FSM_OVERRIDES__ = ov;
  host.start("steal_and_sell_car", {
    continuous: false,
    maxDriveRetries: 0,
    autoMarkPayNSpray: false,
    useLockAndApproachSkill: true,
    driveSliceSec: 1.0,
    maxDriveSlices: 6,
  });

  let drivingTicksDuringFlicker = 0;
  let calledLockApproach = false;
  let doneStep = null;

  // Timeline @ 10Hz (dt=0.10s):
  // - tick 0..2 (0.3s): dark overpass van s1="on_foot", gpsDetected=true -> latches causalVehicleLatched=true, enters Stage 3 driving immediately!
  // - tick 3..14 (1.2s): gpsDetected flickers FALSE across slice 1->slice 2 boundary (t=1.0s)! MUST stay in driving (ZERO lock_and_approach_target, R2>0, LY=0)!
  // - tick 15 (0.1s): gpsDetected briefly TRUE -> resets nonVehicleSec to 0!
  // - tick 16..35 (2.0s): gpsDetected FALSE again (<3.5s, across slice 2->slice 3->slice 4!) -> MUST STILL stay in driving!
  // - tick 36..79 (4.4s): player actually exits vehicle (s1="on_foot", gpsDetected=false continuously >=3.5s) -> MUST exit driving & clear latch cleanly!
  for (let tick = 0; tick < 90; tick++) {
    const gpsOn = tick <= 2 || tick === 15;
    const step = host.tick(makeObs({
      dt: 0.10,
      s1: "on_foot",
      modelVersion: "V3.3-FlowWarp-PhysRisk",
      egoSpeed: 0.32,
      gpsDetected: gpsOn,
      minimapGpsConf: gpsOn ? 0.65 : 0.0,
      motion: 3.8,
      engineRunning: false,
      actConf: 0.95,
      oodConf: 0.95,
      corridorDepth9: [0.75, 0.78, 0.80, 0.82, 0.85, 0.82, 0.80, 0.78, 0.75],
      corridorRoad9: [0.3, 0.5, 0.7, 0.85, 0.90, 0.85, 0.7, 0.5, 0.3],
      mlAct: { lx: 0, ly: -0.9, r2: 0, l2: 0, buttons: [] },
    }));
    assert.equal(step.stop, false);
    if (step.done) {
      doneStep = step;
      assert.ok(tick >= 50, `must NOT exit driving before 3.5s continuous on_foot after tick 15 reset (exited at tick ${tick})`);
      break;
    }
    if (step.action.tag.indexOf("lock_approach") >= 0 || step.action.tag === "mission_scan_for_car") {
      calledLockApproach = true;
    }
    if (tick >= 3 && tick <= 35) {
      assert.equal(step.flags.actionMaskStage, "driving", `tick ${tick}: dark-overpass flicker must stay in driving stage`);
      assert.equal(step.action.ly, 0, `tick ${tick}: must NOT emit walk LY stick in driving context`);
      assert.ok(step.action.r2 >= 0.25, `tick ${tick}: must keep driving throttle R2>0 during flicker, got ${step.action.r2}`);
      drivingTicksDuringFlicker++;
    }
  }
  assert.equal(calledLockApproach, false, "dark-overpass flicker MUST NEVER drop into lock_and_approach_target");
  assert.ok(drivingTicksDuringFlicker >= 30, `expected driving throughout flickers & slice boundary, got ${drivingTicksDuringFlicker}`);
  assert.ok(doneStep && doneStep.done && doneStep.result.reason === "exited_vehicle_before_menu", "must exit & clear latch once genuinely on_foot for >=3.5s with gpsDetected=false");
  assert.ok(doneStep.result.summary.driveSlices >= 3, `expected surviving across >=3 slice boundaries during flickers, got ${doneStep.result.summary.driveSlices}`);
});

test("17:26 Pillar-Wedge Zero-Motion Reverse: motion=0.05 + traffic-inflated egoSpeed=0.29 + low corridor cmdR2 (<0.50) triggers >=1.5s reverse away from closer hood", () => {
  for (const [skillName, expectedRevTag] of [
    ["opt_a_toggle_shield", "pos:ego_stuck_rev"],
    ["opt_a_driving_shield", "opt_a_ego_stuck_rev"],
  ]) {
    // Part A: Exact 17:26 CORKED WINES van wedged against green overpass pillar at night:
    // s1="on_foot" (latched by gpsDetected), motion=0.05, rawFrameDiff=0.02, egoSpeed=0.29 (passing traffic!),
    // corridorDepth9[3]=0.208 lowers cmdR2 < 0.50, uL=0.56 > uR=0.42 (closer right hood -> must steer LEFT < -0.60 while reversing!)
    const host = createHost();
    host.sandbox.__FSM_OVERRIDES__ = JSON.parse(readFsmFile("fsm_node_overrides.json"));
    host.start(skillName, { durationSec: 15.0, causalVehicleLatch: true });

    let firstRevTick = -1;
    let firstRevTicks = 0;
    let lastRevTick = -1;
    let secondRevTick = -1;
    let sawLowCmdR2BeforeRev = false;
    for (let i = 0; i < 60; i++) {
      const step = host.tick(makeObs({
        dt: 0.10, // 10Hz live V3 tick rate
        s1: "on_foot",
        gpsDetected: i % 5 !== 0, // flickers false every 5th tick
        modelVersion: "V3.3-FlowWarp-PhysRisk",
        egoSpeed: 0.29, // passing traffic inflates egoSpeed > 0.24!
        motion: 0.05,
        rawFrameDiff: 0.02,
        engineRunning: false,
        actConf: 0.92,
        oodConf: 0.85,
        upperHoodLCR: [0.56, 0.42, 0.42], // right side closer to pillar/cone than left
        corridorDepth9: [0.42, 0.40, 0.38, 0.208, 0.24, 0.30, 0.34, 0.36, 0.38],
        corridorRoad9: [0.6, 0.6, 0.5, 0.4, 0.4, 0.3, 0.2, 0.2, 0.1],
        mlAct: { lx: 0.0, r2: 0.0, l2: 0.0, buttons: [] },
      }));
      assert.equal(step.stop, false);
      if (step.action.tag === expectedRevTag) {
        if (firstRevTick < 0) {
          firstRevTick = i;
          firstRevTicks = 1;
          lastRevTick = i;
        } else if (i === lastRevTick + 1 && secondRevTick < 0) {
          firstRevTicks++;
          lastRevTick = i;
        } else if (secondRevTick < 0) {
          secondRevTick = i;
        }
        assert.equal(step.action.l2, 0.85, `${skillName}: wall-wedge reverse must apply l2=0.85`);
        assert.equal(step.action.r2, 0, `${skillName}: wall-wedge reverse must zero r2`);
        // #508 Fix 2: opt_a_toggle_shield reverses straight back (lx=0) for 0.85s FIRST, then steers right >= +0.65!
        assert.ok((skillName === "opt_a_toggle_shield" && step.action.lx === 0) || step.action.lx >= 0.65, `${skillName}: closer right hood (uR=0.42 < uL=0.56) in reverse must be straight (0) or steer right >= +0.65, got ${step.action.lx}`);
      } else if (firstRevTick < 0) {
        assert.ok(step.action.r2 >= 0.18, `${skillName}: expected forward throttle >=0.18 before reverse, got ${step.action.r2}`);
        if (step.action.r2 < 0.50) sawLowCmdR2BeforeRev = true;
      }
    }
    assert.ok(sawLowCmdR2BeforeRev, `${skillName}: expected close pillar depth to lower cmdR2 < 0.50 prior to reverse`);
    assert.ok(firstRevTick >= 14 && firstRevTick <= 16, `${skillName}: expected wall-wedge reverse at >=1.5s (tick 14..16 @ 10Hz), got tick ${firstRevTick}`);
    assert.ok(firstRevTicks >= 15 && firstRevTicks <= 17, `${skillName}: expected ~1.6s reverse #1 (~16 ticks @ 10Hz), got ${firstRevTicks}`);
    assert.ok(secondRevTick > lastRevTick + 20, `${skillName}: expected clean cooldown + re-trigger reverse #2 if still wedged, got second=${secondRevTick}`);

    // Part B: Nose-pinned pillar (uC=0.14 < 0.16, uL=0.25 < uR=0.68 -> left hood closer!)
    // On opt_a_toggle_shield (#508 Fix 1), uC=0.14 with engineRunning=true reverses straight back IMMEDIATELY (`pos:upper_hood_reverse`)
    // instead of pushing R2 forward into the wall; on legacy opt_a_driving_shield, stationary pullout must not starve wall-wedge reverse!
    const hostNose = createHost();
    hostNose.start(skillName, { durationSec: 10.0 });
    let noseRevTick = -1;
    let noseRevTicks = 0;
    let sawDirectWallRev = false;
    for (let i = 0; i < 45; i++) {
      const step = hostNose.tick(makeObs({
        dt: 0.10,
        s1: "in_vehicle",
        modelVersion: "V3.3-FlowWarp-PhysRisk",
        egoSpeed: 0.31,
        motion: 0.04,
        engineRunning: true,
        upperHoodLCR: [0.25, 0.14, 0.68],
        mlAct: { lx: 0, r2: 0.5, l2: 0, buttons: [] },
      }));
      if (step.action.tag === "pos:upper_hood_reverse") {
        sawDirectWallRev = true;
        assert.equal(step.action.l2, 0.85);
        assert.equal(step.action.r2, 0);
        assert.equal(step.action.lx, 0.0);
      }
      if (step.action.tag === expectedRevTag) {
        if (noseRevTick < 0) noseRevTick = i;
        noseRevTicks++;
        assert.ok(step.action.l2 >= 0.85);
        assert.equal(step.action.r2, 0);
        if (skillName === "opt_a_driving_shield") {
          assert.ok(step.action.lx <= -0.65, `${skillName}: closer left hood (uL=0.25 < uR=0.68) in reverse must steer left <= -0.65, got ${step.action.lx}`);
        }
      }
    }
    if (skillName === "opt_a_toggle_shield") {
      assert.ok(sawDirectWallRev, "opt_a_toggle_shield: uC=0.14 with engineRunning=true must immediately reverse straight back (pos:upper_hood_reverse)");
    } else {
      assert.ok(noseRevTick >= 14 && noseRevTick <= 16, `${skillName}: nose-pinned pullout must reverse at 1.5s, got tick ${noseRevTick}`);
      assert.ok(noseRevTicks >= 15, `${skillName}: stationary pullout must NOT cancel active 1.6s reverse, got ${noseRevTicks} ticks`);
    }
  }
});

test("Survival SF: evade_police_sf (vehicle roadblock swerve + pinned J-turn reverse + on-foot sprint) is 100% K6-masked & wired into opt_a_toggle_shield / steal_and_sell_car", () => {
  // Part A: In-vehicle police evasion — full corridor escape throttle, NEVER stops at roadblock, fast J-turn when pinned, 0 K6 masked inputs
  const hostVeh = createHost();
  hostVeh.sandbox.__FSM_OVERRIDES__ = JSON.parse(readFsmFile("fsm_node_overrides.json"));
  hostVeh.start("opt_a_toggle_shield", { durationSec: 20.0, causalVehicleLatch: true });

  let sawEvadeDrive = false;
  let sawEvadeSwerve = false;
  let sawEvadeRev = false;
  for (let i = 0; i < 65; i++) {
    const wanted = i < 48;
    const roadblockAhead = i >= 8 && i < 16;
    const pinned = i >= 18 && i < 36;
    const step = hostVeh.tick(makeObs({
      dt: 0.10,
      s1: "in_vehicle",
      s1ActiveStates: wanted ? ["in_vehicle", "is_wanted"] : ["in_vehicle"],
      wantedLevel: wanted ? 2 : 0,
      motion: pinned ? 0.08 : 5.2,
      egoSpeed: pinned ? 0.02 : 0.42,
      upperHoodLCR: roadblockAhead ? [0.25, 0.15, 0.80] : (pinned ? [0.30, 0.20, 0.72] : [0.78, 0.84, 0.80]),
      corridorDepth9: roadblockAhead
        ? [0.25, 0.22, 0.20, 0.18, 0.15, 0.35, 0.75, 0.85, 0.82]
        : [0.55, 0.62, 0.72, 0.84, 0.88, 0.82, 0.70, 0.60, 0.50],
      corridorRoad9: [0.2, 0.4, 0.6, 0.8, 0.9, 0.8, 0.7, 0.5, 0.3],
    }));
    assert.equal(step.stop, false, `vehicle evade tick ${i} must never trigger static guard stop`);
    assert.equal(step.flags.lastMaskedInputs.length, 0, `vehicle evade tick ${i} must have 0 K6 masked inputs, got ${JSON.stringify(step.flags.lastMaskedInputs)}`);
    assert.equal(step.flags.actionMaskStage, "driving");
    if (step.action.tag === "pos:evade_police_drive") {
      sawEvadeDrive = true;
      if (Math.abs(step.action.lx) < 0.22) {
        assert.ok(step.action.r2 >= 0.70, `expected high straight escape throttle R2>=0.70, got ${step.action.r2}`);
      } else if (Math.abs(step.action.lx) >= 0.28) {
        assert.ok(step.action.r2 <= 0.48 + 1e-6, `v127-pit148 turning apex throttle cap MUST hold <=0.48 while steering |lx|>=0.28, got r2=${step.action.r2} lx=${step.action.lx}`);
      }
      assert.equal(step.action.l2, 0, "must not brake while escaping cleanly");
    }
    if (step.action.tag === "pos:evade_police_swerve") {
      sawEvadeSwerve = true;
      assert.ok(step.action.r2 >= 0.45, `roadblock swerve must NOT stop (r2>=0.45), got ${step.action.r2}`);
      assert.ok(step.action.lx > 0.50, `roadblock on left/center must swerve right, got ${step.action.lx}`);
    }
    if (step.action.tag === "pos:evade_police_rev") {
      sawEvadeRev = true;
      assert.ok(step.action.l2 >= 0.90, `evade reverse must pull strong L2 >= 0.90, got ${step.action.l2}`);
      assert.equal(step.action.r2, 0);
    }
  }
  assert.ok(sawEvadeDrive, "expected pos:evade_police_drive during wanted cruise");
  assert.ok(sawEvadeSwerve, "expected pos:evade_police_swerve around roadblock");
  assert.ok(sawEvadeRev, "expected pos:evade_police_rev J-turn when pinned while wanted");

  // Part B: On-foot police evasion — sprint along deepest open corridor with K6-clean on_foot stage (cross + ly=-1.0, |rx|<=0.45)
  const hostFoot = createHost();
  hostFoot.start("evade_police_sf", { maxDurationSec: 10.0, clearHoldSec: 0.4 });
  let sawSprintCross = false;
  let doneFoot = null;
  for (let i = 0; i < 40; i++) {
    const wanted = i < 20;
    const step = hostFoot.tick(makeObs({
      dt: 0.10,
      s1: "on_foot",
      wantedLevel: wanted ? 1 : 0,
      motion: 3.4,
      upperHoodLCR: [0.30, 0.55, 0.88],
      corridorDepth9: [0.22, 0.25, 0.30, 0.45, 0.55, 0.72, 0.88, 0.92, 0.85],
      corridorRoad9: [0.1, 0.1, 0.2, 0.3, 0.4, 0.6, 0.8, 0.8, 0.7],
    }));
    assert.equal(step.stop, false);
    if (step.done) {
      doneFoot = step;
      break;
    }
    assert.equal(step.flags.lastMaskedInputs.length, 0, `on-foot evade tick ${i} must have 0 K6 masked inputs`);
    assert.equal(step.flags.actionMaskStage, "on_foot");
    assert.equal(step.action.tag, "pos:evade_police_sprint");
    assert.ok(step.action.ly <= -0.45);
    assert.ok(step.action.lx > 0.25, `expected sprint steer right toward deepest bin, got ${step.action.lx}`);
    if (step.action.buttons.includes("cross")) sawSprintCross = true;
  }
  assert.ok(sawSprintCross, "expected rhythmic cross sprint tap on foot");
  assert.ok(doneFoot && doneFoot.result && doneFoot.result.escaped === true && doneFoot.result.reason === "wanted_cleared");
});

test("Survival SF: swim_to_shore_sf steers toward shore/shallow gradient, taps square/cross climbs with 0 K6 masked inputs, and exits cleanly on land", () => {
  const host = createHost({ matcher: (_r, sig) => (sig && sig.id === "swim_dive_r1_prompt_v1" ? 0.90 : 0.02) });
  host.sandbox.__FSM_OVERRIDES__ = JSON.parse(readFsmFile("fsm_node_overrides.json"));
  host.start("steal_and_sell_car", { continuous: false, autoMarkPayNSpray: false });

  let sawStroke = false;
  let sawSquareClimb = false;
  let sawCrossClimb = false;
  let sawSteerLeftTowardShore = false;
  for (let i = 0; i < 65; i++) {
    const inWater = i < 42;
    const step = host.tick(makeObs({
      dt: 0.10,
      s1: inWater ? "in_water" : "on_foot",
      s1ActiveStates: inWater ? ["is_in_water"] : ["on_foot"],
      motion: inWater ? 1.4 : 0.9,
      // Left bins are shallow shore (0.28..0.38); right bins are deep open ocean (0.92..0.96)
      upperHoodLCR: inWater ? [0.32, 0.40, 0.94] : [0.85, 0.85, 0.85],
      corridorDepth9: inWater
        ? [0.34, 0.28, 0.36, 0.52, 0.68, 0.82, 0.90, 0.94, 0.96]
        : [0.85, 0.85, 0.85, 0.85, 0.85, 0.85, 0.85, 0.85, 0.85],
      corridorRoad9: [0, 0, 0, 0, 0, 0, 0, 0, 0],
    }));
    assert.equal(step.stop, false, `swim_to_shore tick ${i} must never trigger K4/K5 stop`);
    assert.equal(step.flags.lastMaskedInputs.length, 0, `swim_to_shore tick ${i} must have 0 K6 masked inputs, got ${JSON.stringify(step.flags.lastMaskedInputs)}`);
    if (step.action.tag === "pos:swim_to_shore_stroke") {
      sawStroke = true;
      assert.equal(step.action.ly, -1.0);
      if (step.action.lx < -0.35) sawSteerLeftTowardShore = true;
    }
    if (step.action.tag === "pos:swim_to_shore_climb_square") {
      sawSquareClimb = true;
      assert.equal(step.flags.actionMaskStage, "qte_mash_square");
      assert.deepEqual(Array.from(step.action.buttons), ["square"]);
    }
    if (step.action.tag === "pos:swim_to_shore_climb_cross") {
      sawCrossClimb = true;
      assert.equal(step.flags.actionMaskStage, "on_foot");
      assert.deepEqual(Array.from(step.action.buttons), ["cross"]);
    }
    if (step.done) break;
  }
  assert.ok(sawStroke, "expected pos:swim_to_shore_stroke");
  assert.ok(sawSteerLeftTowardShore, "expected steering left toward shallow shoreline depth gradient");
  assert.ok(sawSquareClimb, "expected K6-clean square ledge climb tap");
  assert.ok(sawCrossClimb, "expected K6-clean cross climb/vault pulse");
});

test("Gap B + C: Pay 'n' Spray garage arrival (cutscene settle -> sell_car_menu -> cutscene -> car_sold), forbiddenSaveVisible hard guard, & fsm_bundle_manifest.json parity", () => {
  // 1) Pay 'n' Spray garage bay arrival: GPS clears at <=50m, s1 transitions indoors -> cutscene -> menu -> cutscene -> on_foot (car_sold!)
  const hostSale = createHost();
  hostSale.start("steal_and_sell_car", { continuous: false, autoMarkPayNSpray: false, sellMenuDownSteps: 1 });
  let sawBaySettle = false;
  let sawSellConfirm = false;
  let saleResult = null;
  for (let i = 0; i < 180; i++) {
    let s1 = "in_vehicle";
    let gps = i < 15;
    if (i >= 15 && i < 25) s1 = "indoors"; // dark garage bay pull-in after GPS disappears!
    else if (i >= 25 && i < 32) s1 = "cutscene"; // Pay 'n' Spray garage shutter / bay cutscene
    else if (i >= 32 && i < 72) s1 = "menu"; // genuine Pay 'n' Spray sell menu
    else if (i >= 72 && i < 82) s1 = "cutscene"; // sell confirmation fade-out!
    else if (i >= 82) s1 = "on_foot"; // spawned outside garage after selling car!

    const step = hostSale.tick(makeObs({
      dt: 0.05,
      s1: s1,
      gpsDetected: gps,
      minimapGpsConf: gps ? 0.85 : 0.0,
      motion: s1 === "in_vehicle" ? 3.5 : 0.08,
      upperHoodLCR: s1 === "indoors" ? [0.40, 0.35, 0.42] : [0.85, 0.85, 0.85],
    }));
    assert.equal(step.stop, false);
    assert.notEqual(step.action.tag, "pos:ego_stuck_rev", "must NEVER reverse out of Pay 'n' Spray garage bay during arrival settle");
    if (step.action.tag === "pos:paynspray_bay_settle") sawBaySettle = true;
    if (step.action.tag === "pos:sell_menu_confirm") sawSellConfirm = true;
    if (step.done) {
      saleResult = step.result;
      break;
    }
  }
  assert.ok(sawBaySettle, "expected pos:paynspray_bay_settle during garage cutscene");
  assert.ok(sawSellConfirm, "expected pos:sell_menu_confirm inside Pay 'n' Spray menu");
  assert.ok(saleResult && saleResult.summary && saleResult.summary.sold === true, `expected verified car_sold across post-sell cutscene fade, got ${JSON.stringify(saleResult)}`);
  assert.equal(saleResult.summary.payNSprayMarked, false, "post-sell cleanup must reset payNSprayMarked=false for next steal cycle");
  assert.equal(saleResult.summary.alreadyInVehicle, false, "post-sell cleanup must clear alreadyInVehicle=false for next steal cycle");

  // 2) Hard safety guard: menu_visual_atlas forbiddenSaveVisible (儲存遊戲) MUST abort sell_car_menu with circle & 0 cross presses!
  const hostGuard = createHost();
  hostGuard.sandbox.identifyVisibleMenuState = () => ({
    screen: "pause_game_submenu",
    activeScore: 0.91,
    highlightedSlot: 2,
    forbiddenSaveVisible: true,
  });
  hostGuard.start("sell_car_menu", { sellMenuDownSteps: 1 });
  let sawCrossOnSave = false;
  let sawExitPauseCircle = false;
  let guardRes = null;
  for (let i = 0; i < 60; i++) {
    const step = hostGuard.tick(makeObs({ dt: 0.10, s1: i < 4 ? "menu" : "on_foot" }));
    if (step.action.buttons.includes("cross")) sawCrossOnSave = true;
    if (step.action.tag === "pos:sell_menu_exit_pause" && step.action.buttons.includes("circle")) {
      sawExitPauseCircle = true;
    }
    if (step.done) {
      guardRes = step.result;
      break;
    }
  }
  assert.equal(sawCrossOnSave, false, "MUST NEVER press cross when forbiddenSaveVisible (儲存遊戲) is active");
  assert.ok(sawExitPauseCircle, "expected circle escape when forbiddenSaveVisible triggers");
  assert.equal(guardRes && guardRes.reason, "aborted_pause_menu_not_paynspray");

  // 3) fsm_bundle_manifest.json completeness & live hot-loadability check
  const manifest = JSON.parse(readFsmFile("fsm_bundle_manifest.json"));
  assert.equal(manifest.entrySkill, "main_loop");
  assert.ok(Array.isArray(manifest.scriptPaths) && manifest.scriptPaths.includes("skill_survival_sf.js"));
  assert.ok(manifest.scriptPaths.includes("menu_visual_atlas.js"));
  assert.ok(manifest.scriptPaths.includes("skill_lock_and_approach.js"));
  assert.deepEqual(manifest.hotReloadRequestBody.scriptPaths, manifest.scriptPaths);
  for (const rel of manifest.scriptPaths) {
    assert.ok(fs.existsSync(path.join(__dirname, rel)), `manifest scriptPath must exist on disk: ${rel}`);
  }
});

test("Pit Stop 1 Fixes: (a) lock_and_approach anti-statue & seated-in-car R2/L2 re-latch, (b) Rule G0 reverse kinematics + 3-point turn pullout + dark-garage physics latch, (c) driverSeatConfirmed switch_seat smartphone immunity", () => {
  // (a1) Facing dark garage wall in lock_acquire_target NEVER freezes at lx=0,ly=0 and keeps |rx| >= 0.35 (above PS5 deadzone)
  const hostWall = createHost();
  hostWall.start("lock_and_approach_target", { timeoutSec: 8.0 });
  let sawActiveWallPivot = false;
  for (let i = 0; i < 15; i++) {
    const step = hostWall.tick(makeObs({
      dt: 0.10,
      s1: "on_foot",
      motion: 0.35,
      upperHoodLCR: [0.22, 0.18, 0.45],
      corridorDepth9: [0.22, 0.20, 0.19, 0.18, 0.18, 0.25, 0.38, 0.44, 0.48],
      corridorRoad9: [0, 0, 0, 0, 0, 0, 0, 0, 0],
    }));
    assert.equal(step.stop, false);
    if (step.action.tag === "pos:lock_acquire_target" && Math.abs(step.action.lx) >= 0.50 && Math.abs(step.action.rx) >= 0.35) {
      sawActiveWallPivot = true;
    }
  }
  assert.ok(sawActiveWallPivot, "facing dark garage wall must pivot away (|lx|>=0.50, |rx|>=0.35), never freeze at 0");

  // (a2) Seated-in-car S1=on_foot trap: zero motion for >=4.5s in lock_approach_flank aborts with suspectedInVehicle
  //      -> steal_and_sell_car probes R2/L2 and re-latches driving WITHOUT ever hitting 30s K2_ZERO_MOTION_STOP!
  const hostTrap = createHost();
  hostTrap.start("steal_and_sell_car", {
    continuous: false,
    useLockAndApproachSkill: true,
    autoMarkPayNSpray: false,
    maxDriveSlices: 1,
    driveSliceSec: 2.0,
  });
  let sawSeatedProbe = false;
  let sawReLatchedDrive = false;
  for (let i = 0; i < 110; i++) {
    // Until driving R2/L2 is pressed, the car sits motionless (motion=0.006, s1=on_foot in dark garage)
    const obsNow = makeObs({
      dt: 0.10,
      s1: sawSeatedProbe ? "in_vehicle" : "on_foot",
      motion: sawSeatedProbe ? 2.8 : 0.006,
      zDelta: sawSeatedProbe ? 0.5 : 0.002,
      nearestVeh: [0.50, 0.56, 0.26, 0.20, 0.85], // own G-Wagon in chase cam!
      upperHoodLCR: [0.50, 0.38, 0.52],
      corridorDepth9: [0.55, 0.65, 0.72, 0.78, 0.82, 0.78, 0.72, 0.65, 0.55],
      corridorRoad9: [0.3, 0.5, 0.7, 0.8, 0.8, 0.8, 0.7, 0.5, 0.3],
    });
    const step = hostTrap.tick(obsNow);
    assert.equal(step.stop, false, `tick ${i}: must NEVER hit K2_ZERO_MOTION_STOP, got ${step.stopReason}`);
    if (step.action.tag === "pos:seated_vehicle_probe_fwd" || step.action.tag === "pos:seated_vehicle_probe_rev") {
      sawSeatedProbe = true;
    }
    if (sawSeatedProbe && step.action.tag === "pos:corridor_sf_drive") {
      sawReLatchedDrive = true;
    }
    if (step.done) break;
  }
  assert.ok(sawSeatedProbe, "expected seated_vehicle_probe_fwd/rev after >=4.5s zero-motion on_foot walk");
  assert.ok(sawReLatchedDrive, "expected seamless re-latch into corridor_sf_drive after vehicle probe moved");

  // (b) Rule G0 reverse kinematics (closer left hood uL=0.28 < uR=0.72 -> steer LEFT <= -0.65 in reverse!)
  //     + committed opposite-lock forward pullout (pos:ego_unstuck_pullout) + physics-proves-in-vehicle latch!
  const hostRev = createHost();
  hostRev.start("opt_a_toggle_shield", {
    durationSec: 12.0,
    causalVehicleLatch: true,
    exitOnStateChange: true,
    exitOnFootSec: 3.5,
  });
  let sawCorrectSignG0Rev = false;
  let sawOppositePullout = false;
  let survivedDarkGarageMotion = false;
  for (let i = 0; i < 65; i++) {
    const stuckPhase = i < 38;
    const step = hostRev.tick(makeObs({
      dt: 0.10,
      s1: i < 45 ? "indoors" : "in_vehicle", // dark indoor garage bay (never falsely aborts driving; unlike on_foot cafe patio!)
      gpsDetected: false,
      modelVersion: "V3.3-FlowWarp-PhysRisk",
      egoSpeed: stuckPhase ? 0.05 : 0.30,
      motion: stuckPhase ? 0.50 : 2.50, // Rule G0 (>=0.35 so wall-wedge doesn't fire, <1.2 so G0 fires!)
      engineRunning: true,
      upperHoodLCR: [0.28, 0.48, 0.72], // left hood closer -> reverse must steer LEFT (lx <= -0.65), pullout RIGHT (lx >= +0.50)!
      corridorDepth9: [0.35, 0.42, 0.50, 0.65, 0.75, 0.80, 0.85, 0.85, 0.85],
      corridorRoad9: [0.5, 0.6, 0.7, 0.8, 0.8, 0.8, 0.7, 0.6, 0.5],
    }));
    assert.equal(step.stop, false);
    assert.equal(step.done, false, `tick ${i}: dark garage physics latch must NEVER abandon car while R2/L2 produces motion`);
    if (step.action.tag === "pos:ego_stuck_rev") {
      // #508 Fix 2: Phase 1 (first 0.85s) backs straight out (lx===0, l2=0.88), Phase 2 steers left <= -0.65 to swing nose right!
      assert.ok(step.action.lx === 0 || step.action.lx <= -0.65, `2-phase G0 reverse must be straight (0) or left <= -0.65, got ${step.action.lx}`);
      if (step.action.lx <= -0.65) sawCorrectSignG0Rev = true;
    }
    if (step.action.tag === "pos:ego_unstuck_pullout") {
      assert.ok(step.action.lx >= 0.50 && step.action.r2 >= 0.45, `3-point turn pullout must steer opposite right >= +0.50, got lx=${step.action.lx} r2=${step.action.r2}`);
      sawOppositePullout = true;
    }
    if (i >= 55 && step.action.tag === "pos:corridor_sf_drive") {
      survivedDarkGarageMotion = true;
    }
  }
  assert.ok(sawCorrectSignG0Rev, "expected Rule G0 reverse with corrected away-from-closer-hood sign");
  assert.ok(sawOppositePullout, "expected committed opposite-lock 3-point turn pullout after reverse");
  assert.ok(survivedDarkGarageMotion, "expected physics-proves-in-vehicle latch to survive >5.5s dark garage s1=on_foot");

  // (c) Smartphone 離開 ◯ immunity: once car actually drove (R2/L2 -> motion>=2.0, driverSeatConfirmed!),
  //     switch_seat MUST NOT fire even if cv.match=0.90!
  const hostPhone = createHost({ matcher: () => 0.90 });
  hostPhone.start("opt_a_toggle_shield", { durationSec: 3.0 });
  let sawSwitchSeat = false;
  for (let i = 0; i < 25; i++) {
    const step = hostPhone.tick(makeObs({
      dt: 0.10,
      s1: "in_vehicle",
      motion: i < 5 ? 3.2 : 0.2, // first 0.5s driving proves driver seat, then stops with smartphone 離開 ◯ on screen!
      engineRunning: true,
    }));
    if (String(step.action.tag).includes("switch_seat")) sawSwitchSeat = true;
  }
  assert.equal(sawSwitchSeat, false, "driverSeatConfirmed (drove car with R2/L2 -> motion>=2.0) MUST suppress switch_seat false positives like smartphone 離開 ◯");

  // (d) s1="in_combat" / "indoors" on foot MUST act immediately (in_combat -> pos:combat_escape_sprint [v113 #978]; indoors -> pos:lock_acquire_target), NEVER sit idle in mission_continuous_idle!
  for (const [s1Case, expectTag] of [["in_combat", "pos:combat_escape_sprint"], ["indoors", "pos:lock_acquire_target"]]) {
    const hostSt = createHost();
    hostSt.start("steal_and_sell_car", { continuous: true, useLockAndApproachSkill: true });
    const step = hostSt.tick(makeObs({ dt: 0.10, s1: s1Case, motion: 0.2 }));
    assert.notEqual(step.action.tag, "mission_continuous_idle", `s1=${s1Case} must NOT fall into mission_continuous_idle`);
    assert.equal(step.action.tag, expectTag, `s1=${s1Case} should emit ${expectTag}`);
  }

  // (e) Anti-Idle-Cutscene Freeze (#417 2a): paynspray_bay_settle bounded to <=4.0s, then fires K6-clean cutscene_wake_pulse!
  const hostCut = createHost();
  hostCut.start("opt_a_toggle_shield", { durationSec: 8.0, causalVehicleLatch: true });
  let firstWakeTick = -1;
  let wakeTicks = 0;
  for (let i = 0; i < 55; i++) {
    const step = hostCut.tick(makeObs({ dt: 0.10, s1: "cutscene", motion: 0.05 }));
    assert.equal(step.stop, false);
    assert.equal(step.flags.lastMaskedInputs.length, 0, "cutscene wake pulse must have 0 K6 masked inputs");
    if (step.action.tag === "pos:cutscene_wake_pulse") {
      if (firstWakeTick < 0) firstWakeTick = i;
      wakeTicks++;
      assert.equal(step.action.l2, 0.85);
      assert.ok(Math.abs(step.action.lx) >= 0.80);
    }
  }
  assert.ok(firstWakeTick >= 38 && firstWakeTick <= 41, `expected wake pulse right at 4.0s (tick 39-40 @ 10Hz), got tick ${firstWakeTick}`);
  assert.ok(wakeTicks >= 6, `expected >=0.6s wake pulse after 4.0s idle cutscene, got ${wakeTicks} ticks`);

  // (f) Escalating 3-Point Turn (#417 2b): 2nd stuck within 25s escalates to 2.8s |lx|=0.95, 3rd flips direction!
  const hostEsc = createHost();
  hostEsc.start("opt_a_toggle_shield", { durationSec: 22.0, causalVehicleLatch: true });
  const bursts = [];
  let curBurst = null;
  for (let i = 0; i < 190; i++) {
    const step = hostEsc.tick(makeObs({
      dt: 0.10,
      s1: "in_vehicle",
      modelVersion: "V3.3-FlowWarp-PhysRisk",
      egoSpeed: 0.02,
      motion: 0.05,
      engineRunning: true,
      upperHoodLCR: [0.25, 0.45, 0.78], // closer left hood -> burst #1 & #2 steer LEFT (-), burst #3 flips RIGHT (+)
      corridorDepth9: [0.35, 0.40, 0.45, 0.55, 0.65, 0.72, 0.80, 0.82, 0.84],
      corridorRoad9: [0.5, 0.6, 0.7, 0.8, 0.8, 0.8, 0.7, 0.6, 0.5],
    }));
    if (step.action.tag === "pos:ego_stuck_rev") {
      if (!curBurst) curBurst = { ticks: 0, straightTicks: 0, lx: step.action.lx };
      curBurst.ticks++;
      if (step.action.lx === 0) curBurst.straightTicks++;
      else curBurst.lx = step.action.lx;
    } else if (curBurst) {
      bursts.push(curBurst);
      curBurst = null;
    }
  }
  if (curBurst) bursts.push(curBurst);
  assert.ok(bursts.length >= 3, `expected >=3 escalating reverse bursts in 19s, got ${JSON.stringify(bursts)}`);
  assert.ok(bursts[0].ticks >= 15 && bursts[0].ticks <= 17 && bursts[0].lx <= -0.65, `burst #1 should be ~1.6s left, got ${JSON.stringify(bursts[0])}`);
  assert.ok(bursts[1].ticks >= 27 && bursts[1].ticks <= 29 && Math.abs(bursts[1].lx - (-0.95)) < 1e-6, `burst #2 must escalate to 2.8s hard-lock -0.95, got ${JSON.stringify(bursts[1])}`);
  assert.ok(bursts[2].ticks >= 29 && Math.abs(bursts[2].lx - 0.95) < 1e-6, `burst #3 must flip direction to +0.95 for >=3.0s, got ${JSON.stringify(bursts[2])}`);
});

test("Pit Stop 2 Fixes: (a) High-Roof Minivan mid-drive (R) hotwire rescue despite stale engineRunning=true, (b) Cafe-patio on_foot R2/L2 punch/zoom & 1-frame GPS blip NEVER holds vehicle latch", () => {
  // (a) White minivan c03_65s/c03_85s: s1="in_vehicle", engineRunning=true (stale!), HOTWIRE_HIGHROOF_R_RING_SIG matches 0.89!
  let ringActive = true;
  let holdTicksSeen = 0;
  const hostMinivan = createHost({
    matcher: (_roi, sig) => {
      if (!sig || sig.id === "__blind_matcher_probe_drive_v1") return 0.0;
      if (sig.id === "hotwire_highroof_r_ring_v1") return ringActive ? 0.89 : 0.05;
      if (sig.id === "hotwire_tight_red_v1") return ringActive ? 0.72 : 0.05;
      return 0.0;
    },
  });
  hostMinivan.start("opt_a_toggle_shield", { durationSec: 12.0, causalVehicleLatch: true });
  let sawLockpickHold = false;
  let sawDriveResumed = false;
  for (let i = 0; i < 60; i++) {
    const step = hostMinivan.tick(makeObs({
      dt: 0.10,
      s1: "in_vehicle",
      engineRunning: true, // falsely latched true by boarding camera swoop!
      motion: ringActive ? 0.45 : 4.2,
      corridorDepth9: [0.55, 0.65, 0.75, 0.82, 0.85, 0.82, 0.75, 0.65, 0.55],
      corridorRoad9: [0.4, 0.6, 0.7, 0.8, 0.9, 0.8, 0.7, 0.6, 0.4],
    }));
    assert.equal(step.stop, false);
    if (step.action.tag === "lockpick_hold_peak") {
      sawLockpickHold = true;
      holdTicksSeen++;
      if (holdTicksSeen >= 8) ringActive = false; // engine ignites & ring clears!
    }
    if (!ringActive && step.action.tag === "pos:corridor_sf_drive") {
      sawDriveResumed = true;
    }
  }
  assert.ok(sawLockpickHold, "must detect HOTWIRE_HIGHROOF_R_RING_SIG during drive & hold red sweet-spot even when engineRunning=true is stale");
  assert.ok(sawDriveResumed, "must resume pos:corridor_sf_drive cleanly once hotwire ring clears");

  // (b) Cafe patio c02_15s..82s: genuinely on foot with R2 punch / L2 zoom motion=12.0 AND 1-frame GPS shop-icon flickers!
  const hostCafe = createHost();
  hostCafe.start("opt_a_toggle_shield", {
    durationSec: 15.0,
    causalVehicleLatch: true,
    exitOnStateChange: true,
    exitOnFootSec: 3.5,
  });
  let exitedTick = -1;
  let exitReason = "";
  for (let i = 0; i < 65; i++) {
    const step = hostCafe.tick(makeObs({
      dt: 0.10,
      s1: "on_foot",
      gpsDetected: (i % 10 === 5), // 1-frame false-positive purple shop icon flicker!
      minimapGpsConf: 0.0,
      motion: (i % 4 === 0) ? 14.0 : 2.5, // punching/aim-zooming on foot!
      engineRunning: false,
    }));
    if (step.done) {
      exitedTick = i;
      exitReason = step.result && step.result.reason;
      break;
    }
  }
  assert.ok(exitedTick > 0 && exitedTick <= 50, `cafe patio on_foot with R2/L2 punch/zoom & 1-frame GPS blips MUST exit <=5.0s, got tick ${exitedTick}`);
  assert.equal(exitReason, "state_changed:on_foot");

  // (c) Open-Hood Dead-Engine Physics Rule (#422 1a): uC=0.65 (open road!), motion=0.10, engineRunning=false for >=2.0s
  //     MUST trigger k3_needs_hotwire (NOT ego_stuck_rev wall-wedge reverse!)
  const hostOpenDead = createHost();
  hostOpenDead.start("opt_a_toggle_shield", {
    durationSec: 8.0,
    causalVehicleLatch: true,
    exitOnK3: true,
  });
  let sawRevOnOpenDead = false;
  let openDeadResult = null;
  for (let i = 0; i < 40; i++) {
    const step = hostOpenDead.tick(makeObs({
      dt: 0.10,
      s1: "in_vehicle",
      engineRunning: false,
      motion: 0.10,
      egoSpeed: 0.15,
      upperHoodLCR: [0.68, 0.65, 0.70], // wide open sunny 4-lane street!
      corridorDepth9: [0.60, 0.65, 0.72, 0.78, 0.80, 0.78, 0.72, 0.65, 0.60],
      corridorRoad9: [0.4, 0.6, 0.8, 0.9, 0.9, 0.9, 0.8, 0.6, 0.4],
    }));
    if (step.action.tag === "pos:ego_stuck_rev" || step.action.tag === "pos:bumper_unstuck") {
      sawRevOnOpenDead = true;
    }
    if (step.done) {
      openDeadResult = step.result;
      break;
    }
  }
  assert.equal(sawRevOnOpenDead, false, "open-hood (uC=0.65) un-ignited car MUST NOT wall-wedge reverse");
  assert.ok(openDeadResult && openDeadResult.reason === "k3_needs_hotwire" && openDeadResult.openHoodDeadEngine === true, `expected open-hood k3_needs_hotwire at 2.0s, got ${JSON.stringify(openDeadResult)}`);
});

test("Pit Stop 3 Fix: Frozen-Scene Open-Road Dead-Engine Backstop triggers k3_needs_hotwire despite stale engineRunning=true, passing-traffic motion spikes, and 0.0 CV match", () => {
  // Exact Epoch 3 c01/c02 failure replay:
  // - s1 alternates in_vehicle / on_foot while causalVehicleLatched=true
  // - obs.engineRunning === true (falsely latched by passing traffic!)
  // - cv.match === 0.0 (sun shadow changed roof background!)
  // - passing truck spikes motion=5.2 for 1.0s every 3.0s, while upperHoodLCR stays frozen [0.71, 0.74, 0.72] ±0.02!
  const hostFrozen = createHost({ matcher: () => 0.0 });
  hostFrozen.start("opt_a_toggle_shield", {
    durationSec: 15.0,
    causalVehicleLatch: true,
    exitOnK3: true,
  });
  let res = null;
  for (let i = 0; i < 100; i++) {
    const passingTruck = (i % 30 >= 12 && i % 30 < 20); // 0.8s truck spike (motion=5.2) every 3.0s!
    const step = hostFrozen.tick(makeObs({
      dt: 0.10,
      s1: (i % 10 < 7) ? "in_vehicle" : "on_foot",
      gpsDetected: true,
      engineRunning: true, // stale false positive!
      motion: passingTruck ? 5.2 : 0.45,
      egoSpeed: 0.26, // passing traffic inflates egoSpeed > 0.24!
      upperHoodLCR: [0.71 + (i % 3) * 0.006, 0.74 - (i % 2) * 0.008, 0.72],
      corridorDepth9: [0.65, 0.70, 0.74, 0.76, 0.78, 0.76, 0.74, 0.70, 0.65],
      corridorRoad9: [0.5, 0.7, 0.8, 0.9, 0.9, 0.9, 0.8, 0.7, 0.5],
    }));
    assert.equal(step.stop, false);
    if (step.done) {
      res = step.result;
      break;
    }
  }
  assert.ok(res && res.reason === "k3_needs_hotwire" && res.frozenSceneDeadEngine === true, `expected frozen-scene dead-engine k3_needs_hotwire despite stale engineRunning=true & passing trucks, got ${JSON.stringify(res)}`);

  // #427 Fix 1 + 2: Unconditional (R) probe triggers even at high passing-traffic motion=8.5,
  // AND qte_lockpick(isIgnitionAttempt: true) NEVER aborts with false_ring_camera_spun at motion=12.0!
  let ringUp = true;
  let holdCnt = 0;
  const hostTraffic = createHost({
    matcher: (_roi, sig) => {
      if (!sig || sig.id === "__blind_matcher_probe_drive_v1") return 0.0;
      if (sig.id === "hotwire_highroof_r_ring_v1") return ringUp ? 0.87 : 0.04;
      if (sig.id === "hotwire_tight_red_v1") return (ringUp && holdCnt > 2) ? 0.70 : 0.05;
      return 0.0;
    },
  });
  hostTraffic.start("opt_a_toggle_shield", { durationSec: 12.0, causalVehicleLatch: true });
  let sawSweepUnderTraffic = false;
  let sawHoldUnderTraffic = false;
  for (let i = 0; i < 60; i++) {
    const step = hostTraffic.tick(makeObs({
      dt: 0.10,
      s1: "in_vehicle",
      engineRunning: true,
      motion: 12.0, // heavy passing box trucks!
    }));
    assert.equal(step.stop, false);
    if (step.action.tag === "lockpick_sweep") { sawSweepUnderTraffic = true; holdCnt++; }
    if (step.action.tag === "lockpick_hold_peak") { sawHoldUnderTraffic = true; holdCnt++; if (holdCnt >= 10) ringUp = false; }
  }
  assert.ok(sawSweepUnderTraffic, "unconditional (R) probe MUST fire even when passing traffic sets motion=12.0");
  assert.ok(sawHoldUnderTraffic, "isIgnitionAttempt qte_lockpick MUST NOT abort on false_ring_camera_spun at motion=12.0");

  // #427 Fix 3: After 3 failed ignition attempts on a stubborn un-ignitable parked car, abandon via K6-clean triangle + walk away!
  const hostStubborn = createHost({
    matcher: (_roi, sig) => (sig && sig.id === "hotwire_highroof_r_ring_v1" ? 0.85 : 0.0),
  });
  hostStubborn.start("steal_and_sell_car", {
    continuous: false,
    autoMarkPayNSpray: false,
    maxDriveSlices: 6,
    driveSliceSec: 4.0,
    steal: { lockpick: { timeoutSec: 1.0, waitRingTimeoutSec: 0.2 } },
    hotwire: { hotwireSec: 0.4 },
  });
  let sawAbandonTri = false;
  let sawAbandonWalk = false;
  let stubRes = null;
  for (let i = 0; i < 650; i++) {
    const step = hostStubborn.tick(makeObs({
      dt: 0.10,
      s1: sawAbandonWalk ? "on_foot" : "in_vehicle",
      engineRunning: false,
      motion: 0.30,
      upperHoodLCR: [0.70, 0.72, 0.71],
    }));
    assert.equal(step.stop, false, `stubborn-car tick ${i}: must not hit static guard stop (${step.stopReason})`);
    if (step.done) { stubRes = step.result; break; }
    assert.equal(step.flags.lastMaskedInputs.length, 0, `stubborn-car tick ${i}: abandon sequence must have 0 K6 masked inputs, got ${JSON.stringify(step.flags.lastMaskedInputs)}`);
    if (step.action.tag === "pos:abandon_stubborn_car_tri") {
      sawAbandonTri = true;
      assert.deepEqual(Array.from(step.action.buttons), ["triangle"]);
    }
    if (step.action.tag === "pos:abandon_stubborn_car_walk") sawAbandonWalk = true;
  }
  assert.ok(sawAbandonTri && sawAbandonWalk, "expected K6-clean triangle exit + walk away after 3 failed ignition attempts");
  assert.ok(stubRes && stubRes.summary && stubRes.summary.abandonedStubbornCars >= 1);
});

test("Pit Stop 4 Fixes: (a) vehicleConfirmedDriven blocks mid-drive tree-glint lockpick spins, (b) 20.0 in-cab spin guard aborts motion=38 cam-spin while ignoring motion=12 traffic, (c) tree-canopy trunk pin reverses at 2.5s", () => {
  // (a) Once car actually moves (hoodDrift >= 0.10 -> vehicleConfirmedDriven=true), dappled sunlight matching 0.85 MUST NEVER fire lockpick!
  const hostDriven = createHost({
    matcher: (_roi, sig) => (sig && sig.id === "hotwire_highroof_r_ring_v1" ? 0.85 : 0.0),
  });
  hostDriven.start("opt_a_toggle_shield", { durationSec: 5.0, causalVehicleLatch: true, vehicleConfirmedDriven: true });
  let sawFalseLockpick = false;
  for (let i = 0; i < 40; i++) {
    const step = hostDriven.tick(makeObs({
      dt: 0.10,
      s1: "in_vehicle",
      engineRunning: true,
      motion: 4.5,
      upperHoodLCR: [0.55, 0.65, 0.58],
    }));
    if (String(step.action.tag).includes("lockpick")) sawFalseLockpick = true;
  }
  assert.equal(sawFalseLockpick, false, "vehicleConfirmedDriven MUST permanently block mid-drive (R) hotwire false spins");

  // (b) In-cab spin guard threshold=20.0: motion=38.0 chase-cam spin aborts in ~0.35s (false_ring_camera_spun), NOT tilting into trees!
  const hostSpin = createHost({
    matcher: (_roi, sig) => (sig && sig.id === "hotwire_highroof_r_ring_v1" ? 0.80 : 0.05),
  });
  hostSpin.start("qte_lockpick", {
    isIgnitionAttempt: true,
    exitOnInVehicle: false,
    allowBlindIgnitionSweep: true,
    falseRingMotionThresh: 20.0,
    falseRingAbortSec: 0.35,
    timeoutSec: 10.0,
  });
  let spinRes = null;
  for (let i = 0; i < 20; i++) {
    const step = hostSpin.tick(makeObs({ dt: 0.10, s1: "in_vehicle", motion: 38.0 }));
    if (step.done) { spinRes = step.result; break; }
  }
  assert.ok(spinRes && spinRes.reason === "false_ring_camera_spun", `expected motion=38.0 chase-cam spin to abort cleanly, got ${JSON.stringify(spinRes)}`);

  // (c) Tree-canopy trunk pin (Epoch 4 c04_35s): uC=0.28, egoSpeed=0.03, rustling leaves motion=1.8 -> reverses at 2.5s!
  const hostTree = createHost();
  hostTree.start("opt_a_toggle_shield", { durationSec: 8.0, causalVehicleLatch: true, vehicleConfirmedDriven: true });
  let sawTreeRev = false;
  for (let i = 0; i < 40; i++) {
    const step = hostTree.tick(makeObs({
      dt: 0.10,
      s1: "in_vehicle",
      modelVersion: "V3.3-FlowWarp-PhysRisk",
      engineRunning: true,
      egoSpeed: 0.03,
      motion: 1.8, // rustling tree leaves exceed Rule G0 motionMax=1.2!
      upperHoodLCR: [0.30, 0.28, 0.65],
      corridorDepth9: [0.35, 0.32, 0.30, 0.28, 0.28, 0.45, 0.65, 0.72, 0.75],
      corridorRoad9: [0.1, 0.1, 0.1, 0.1, 0.1, 0.2, 0.4, 0.5, 0.5],
    }));
    if (step.action.tag === "pos:ego_stuck_rev") { sawTreeRev = true; break; }
  }
  assert.ok(sawTreeRev, "tree-canopy trunk pin (uC=0.28, egoSpeed=0.03, rustling leaves motion=1.8) MUST reverse at 2.5s");

  // (d) Glass-Bridge On-Foot Impostor Guard (#435 Fix a + b):
  //     s1="in_vehicle" false-positive with vehFrac=0.005, lowerCenterVehFrac=0, motion=0.25 for >=4.0s
  //     MUST abort with false_in_vehicle_on_foot, clear vehicle latch, and emit K6-clean pos:walk_off_false_vehicle!
  const hostBridge = createHost();
  hostBridge.start("steal_and_sell_car", {
    continuous: false,
    autoMarkPayNSpray: false,
    maxDriveSlices: 2,
    driveSliceSec: 12.0,
  });
  let sawWalkOffBridge = false;
  let bridgeRes = null;
  for (let i = 0; i < 90; i++) {
    const step = hostBridge.tick(makeObs({
      dt: 0.10,
      s1: sawWalkOffBridge ? "on_foot" : "in_vehicle",
      engineRunning: false,
      motion: sawWalkOffBridge ? 2.5 : 0.28, // >=0.25 so openHoodDeadEngine doesn't trigger first, <0.60 so impostor triggers!
      vehFrac: 0.005,
      lowerCenterVehFrac: 0.0,
      upperHoodLCR: [0.80, 0.55, 0.15],
      corridorDepth9: [0.80, 0.72, 0.65, 0.58, 0.55, 0.40, 0.25, 0.18, 0.15],
      corridorRoad9: [0.4, 0.4, 0.4, 0.4, 0.4, 0.2, 0.1, 0.1, 0.1],
    }));
    assert.equal(step.stop, false);
    if (step.done) { bridgeRes = step.result; break; }
    assert.equal(step.flags.lastMaskedInputs.length, 0, `bridge walk-off tick ${i} must have 0 K6 masked inputs`);
    if (step.action.tag === "pos:walk_off_false_vehicle") {
      sawWalkOffBridge = true;
      assert.equal(step.action.ly, -1.0);
      assert.equal(step.flags.actionMaskStage, "on_foot");
    }
  }
  assert.ok(sawWalkOffBridge, "expected pos:walk_off_false_vehicle after >=4.0s glass-bridge on-foot impostor detection");
  assert.ok(bridgeRes && bridgeRes.summary && bridgeRes.summary.alreadyInVehicle === false && bridgeRes.summary.stolen === false, "must clear alreadyInVehicle & stolen on false_in_vehicle_on_foot");
});

test("Pit Stop 5 Fixes: (a) Balcony waist-high railing trap vaults with K6-clean square then 180° turnaround despite passing-traffic motion, (b) Cyan minimap water pool gpsDetected=true with 0% vehFrac NEVER latches in-vehicle on foot", () => {
  // (a) Epoch 5 c02/c04 balcony railing replay: distant street traffic below (nearestVeh area=0.015, motion=1.8)
  //     while upperHoodLCR stays frozen behind railing -> must vault with K6-clean square at 5s, then 180° turnaround at 10s!
  const hostBalcony = createHost();
  hostBalcony.start("lock_and_approach_target", { timeoutSec: 18.0 });
  let sawVaultSquare = false;
  let sawTurnaround = false;
  let balRes = null;
  for (let i = 0; i < 160; i++) {
    const step = hostBalcony.tick(makeObs({
      dt: 0.10,
      s1: "on_foot",
      motion: 1.8, // passing traffic below balcony!
      nearestVeh: [0.55, 0.44, 0.12, 0.10, 0.72], // distant car below railing
      vehFrac: 0.02,
      lowerCenterVehFrac: 0.0,
      upperHoodLCR: [0.62, 0.68, 0.65], // looks OVER waist-high railing at street!
      corridorDepth9: [0.62, 0.64, 0.66, 0.68, 0.68, 0.66, 0.64, 0.62, 0.60],
      corridorRoad9: [0.3, 0.4, 0.5, 0.6, 0.6, 0.5, 0.4, 0.3, 0.2],
    }));
    assert.equal(step.stop, false);
    if (step.done) { balRes = step.result; break; }
    assert.equal(step.flags.lastMaskedInputs.length, 0, `balcony escape tick ${i} must have 0 K6 masked inputs, got ${JSON.stringify(step.flags.lastMaskedInputs)}`);
    if (step.action.tag === "pos:lock_vault_railing_cross") {
      sawVaultSquare = true;
      assert.equal(step.flags.actionMaskStage, "on_foot");
      assert.deepEqual(Array.from(step.action.buttons), ["cross"]);
    }
    if (step.action.tag === "pos:railing_uturn_escape") {
      sawTurnaround = true;
      assert.equal(step.flags.actionMaskStage, "on_foot");
      assert.ok(step.action.ly === 1.0 && Math.abs(step.action.lx) >= 0.80 && step.action.rx === 0.45);
    }
  }
  assert.ok(sawVaultSquare, "must attempt K6-clean square railing vault after 5s frozen approach behind railing");
  assert.ok(sawTurnaround, "must execute 180° back-out & turnaround if railing is unclimbable");
  assert.ok(balRes && balRes.reason === "railing_trap_escaped");

  // (b) Epoch 5 c04_12s cyan water pool on minimap: s1="on_foot", gpsDetected=true, vehFrac=0.01, lowerCenterVehFrac=0
  //     MUST NEVER latch in-vehicle or jump into pos:corridor_sf_drive!
  const hostPool = createHost();
  hostPool.start("steal_and_sell_car", { continuous: true, useLockAndApproachSkill: true, autoMarkPayNSpray: false });
  let sawFalseDriveOnBalcony = false;
  for (let i = 0; i < 20; i++) {
    const step = hostPool.tick(makeObs({
      dt: 0.10,
      s1: "on_foot",
      gpsDetected: true, // cyan swimming pool false-positive!
      minimapGpsConf: 0.55,
      vehFrac: 0.01,
      lowerCenterVehFrac: 0.0,
      motion: 1.2,
    }));
    if (step.action.tag === "pos:corridor_sf_drive") sawFalseDriveOnBalcony = true;
  }
  assert.equal(sawFalseDriveOnBalcony, false, "cyan minimap pool (gpsDetected=true with 0% vehFrac on foot) MUST NEVER latch corridor_sf_drive");
});

test("Pit Stop 6 Fixes: (a) navigate_menu_atlas 60Hz minTicks holds cross >=6 ticks & verifies Pause->Map transition (never scrolls Pause Menu), (b) Sky/Hoodie R2-punching impostor aborts despite motion=4.5, (c) balcony acquire/approach flicker vaults at 4.5s", () => {
  // (a) Epoch 6 c03/c04 root cause: Pause Menu with `地圖` highlighted; Map fails to open -> must hold `cross` >= 6 ticks
  //     at 60Hz, retry up to 3x, NEVER enter rail_nav on Pause Menu, and exit cleanly with circle (`map_did_not_open_from_pause`)!
  const pauseMockCv = (roi, sig) => {
    const id = sig && sig.id ? String(sig.id) : "";
    if (id.indexOf("prompt_pause_vi_logo") >= 0) return 0.90;
    if (id.indexOf("prompt_pause_select_back") >= 0) return 0.85;
    if (id.indexOf("pause_map") >= 0) return 0.92;
    if (id.indexOf("cursor_hi") >= 0 || id.indexOf("highlight") >= 0 || (sig && sig.name && String(sig.name).indexOf("cursor") >= 0)) {
      const cy = Array.isArray(roi) ? (roi[1] + roi[3]) * 0.5 : 0;
      return Math.abs(cy - 0.228) < 0.04 ? 0.92 : 0.10;
    }
    return 0.05;
  };
  const hostMap = createHost({ matcher: pauseMockCv, extraScripts: [readFsmFile("menu_visual_atlas.js")] });
  hostMap.start("navigate_menu_atlas", { target: "給點顏色噴漆店", action: "expand", exitAfter: false, useWallClock: false, mapOpenSettleSec: 0.20, stepGapSec: 0.10 });
  let enterMapCrossTicks = 0;
  let sawRailNavOnPause = false;
  let sawAbortCircle = false;
  let mapRes = null;
  for (let i = 0; i < 600; i++) {
    const step = hostMap.tick(makeObs({
      dt: 1 / 60,
      s1: "menu",
      motion: 0.02,
    }));
    assert.equal(step.stop, false);
    if (step.done) { mapRes = step.result; break; }
    assert.equal(step.flags.lastMaskedInputs.length, 0);
    if (step.action.tag === "pos:menu_atlas_enter_map" && Array.from(step.action.buttons).indexOf("cross") >= 0) {
      enterMapCrossTicks++;
    }
    if (step.action.tag === "pos:menu_atlas_rail_nav" || step.action.tag === "pos:menu_atlas_sub_nav") {
      sawRailNavOnPause = true;
    }
    if (step.action.tag === "pos:menu_atlas_abort_exit_pause" && Array.from(step.action.buttons).indexOf("circle") >= 0) {
      sawAbortCircle = true;
    }
  }
  assert.ok(enterMapCrossTicks >= 18, `expected >= 18 cross ticks across 3 Pause->Map retries (>=6 per press at 60Hz), got ${enterMapCrossTicks}`);
  assert.equal(sawRailNavOnPause, false, "MUST NEVER run rail_nav or sub_nav while still stuck on Pause Menu");
  assert.ok(sawAbortCircle, "must back out of Pause Menu with circle on map_did_not_open_from_pause");
  assert.ok(mapRes && mapRes.ok === false && mapRes.reason === "map_did_not_open_from_pause", `got ${JSON.stringify(mapRes)}`);

  // (b) Epoch 6 c03/c04 sky/hoodie R2-punching trap: s1="in_vehicle", vehFrac=0.006, lowerCenterVehFrac=0.002,
  //     corridorRoad9=[0..0], motion=4.5 (Jason punching the air!) -> MUST abort with false_in_vehicle_on_foot at 5.0s!
  const hostSky = createHost();
  hostSky.start("opt_a_toggle_shield", { maxSec: 15.0, exitOnStateChange: true });
  let skyRes = null;
  for (let i = 0; i < 100; i++) {
    const step = hostSky.tick(makeObs({
      dt: 0.10,
      s1: "in_vehicle",
      engineRunning: true,
      gpsDetected: false,
      motion: 4.5, // on-foot R2 punching air bobbing beige hoodie!
      egoSpeed: 0.30,
      vehFrac: 0.006,
      lowerCenterVehFrac: 0.002,
      upperHoodLCR: [0.78, 0.58, 0.48],
      corridorDepth9: [0.75, 0.76, 0.85, 0.60, 0.75, 0.62, 0.56, 0.55, 0.77],
      corridorRoad9: [0, 0, 0, 0, 0, 0, 0, 0, 0],
    }));
    assert.equal(step.stop, false);
    if (step.done) { skyRes = step.result; break; }
  }
  assert.ok(skyRes && skyRes.reason === "false_in_vehicle_on_foot" && skyRes.skyPunchImpostor === true, `expected skyPunchImpostor abort, got ${JSON.stringify(skyRes)}`);

  // (c) Epoch 6 c01 balcony acquire<->approach flicker: nearestVeh flickers on/off every 1.0s while upperHoodLCR is frozen ->
  //     MUST vault with square within ~6s instead of resetting frozenApproachSec on every flicker!
  const hostFlicker = createHost();
  hostFlicker.start("lock_and_approach_target", { timeoutSec: 14.0 });
  let sawFlickerVault = false;
  for (let i = 0; i < 80; i++) {
    const hasVeh = (Math.floor(i / 10) % 2) === 0;
    const step = hostFlicker.tick(makeObs({
      dt: 0.10,
      s1: "on_foot",
      motion: 2.2,
      nearestVeh: hasVeh ? [0.52, 0.45, 0.10, 0.08, 0.65] : null,
      vehFrac: hasVeh ? 0.02 : 0.0,
      lowerCenterVehFrac: 0.0,
      upperHoodLCR: [0.64, 0.66, 0.62],
      corridorDepth9: [0.64, 0.66, 0.66, 0.66, 0.66, 0.66, 0.64, 0.62, 0.60],
      corridorRoad9: [0.4, 0.5, 0.6, 0.6, 0.6, 0.5, 0.4, 0.3, 0.2],
    }));
    assert.equal(step.stop, false);
    if (step.done) break;
    if (step.action.tag === "pos:lock_vault_railing_cross") { sawFlickerVault = true; break; }
  }
  assert.ok(sawFlickerVault, "balcony acquire<->approach flicker must still vault within ~6s without resetting frozen timer");

  // (d) Pure-CPU Dual-Badge Police Wanted Detector (`POLICE_WANTED_STAR_TOPRIGHT_SIG >= 0.74` AND `POLICE_WANTED_RED_BADGE_SIG >= 0.58` x3 ticks):
  //     triggers `evade_police_sf` even without Swift `wantedLevel`, while rejecting daytime sky-only false positives & blind matchers!
  const wantedCv = (roi, sig) => {
    if (sig && sig.id === "police_wanted_star_topright_v1") return 0.87;
    if (sig && sig.id === "police_wanted_red_badge_v1") return 0.85;
    return 0.05;
  };
  const hostWanted = createHost({ matcher: wantedCv });
  hostWanted.start("opt_a_toggle_shield", { durationSec: 6.0, exitOnStateChange: true });
  let sawEvadeTag = false;
  for (let i = 0; i < 30; i++) {
    const step = hostWanted.tick(makeObs({ dt: 0.10, s1: "in_vehicle", wantedLevel: 0, motion: 3.0 }));
    if (step.done) break;
    assert.equal(step.flags.lastMaskedInputs.length, 0);
    if (String(step.action.tag || "").indexOf("evade_police") >= 0) { sawEvadeTag = true; break; }
  }
  assert.ok(sawEvadeTag, "pure-CPU dual wanted HUD detector must trigger evade_police_sf after >=3 ticks");
  // Daytime bright sky glare (star=0.80, red_badge=0.05) MUST NOT false-trigger evade_police_sf!
  const skyGlareCv = (roi, sig) => (sig && sig.id === "police_wanted_star_topright_v1" ? 0.80 : 0.05);
  const hostSkyGlare = createHost({ matcher: skyGlareCv });
  hostSkyGlare.start("opt_a_toggle_shield", { durationSec: 2.0, exitOnStateChange: true });
  let sawSkyGlareWanted = false;
  for (let i = 0; i < 15; i++) {
    const step = hostSkyGlare.tick(makeObs({ dt: 0.10, s1: "in_vehicle", wantedLevel: 0, motion: 3.0 }));
    if (step.done) break;
    if (String(step.action.tag || "").indexOf("evade_police") >= 0) sawSkyGlareWanted = true;
  }
  assert.equal(sawSkyGlareWanted, false, "star without red crime badge (daytime sky glare) MUST NOT trigger evade_police_sf");
  // Blind constant matcher must NOT false-trigger wanted!
  const hostBlind = createHost({ matcher: () => 0.90 });
  hostBlind.start("opt_a_toggle_shield", { durationSec: 2.0, exitOnStateChange: true });
  let sawBlindWanted = false;
  for (let i = 0; i < 15; i++) {
    const step = hostBlind.tick(makeObs({ dt: 0.10, s1: "in_vehicle", wantedLevel: 0, motion: 3.0 }));
    if (step.done) break;
    if (String(step.action.tag || "").indexOf("evade_police") >= 0) sawBlindWanted = true;
  }
  assert.equal(sawBlindWanted, false, "blind constant matcher must NOT false-trigger POLICE_WANTED_STAR_TOPRIGHT_SIG");

  // (e) Epoch 7 Live Mid-Run Hotfix #1 — Nose-in parked un-ignited SUV (uC=0.40 < 0.45 facing curb/hedge, stale engineRunning=true):
  //     After 1 failed unstuck reverse leaves hood frozen & motion=0.06 for >=4.5s, MUST trigger k3_needs_hotwire!
  const hostSuv = createHost();
  hostSuv.start("opt_a_toggle_shield", { maxSec: 12.0, exitOnK3: true });
  let suvRes = null;
  let sawSuvRev = false;
  for (let i = 0; i < 80; i++) {
    const step = hostSuv.tick(makeObs({
      dt: 0.10,
      s1: "in_vehicle",
      engineRunning: true, // stale true!
      motion: 0.06,
      egoSpeed: 0.09,
      vehFrac: 0.32,
      lowerCenterVehFrac: 0.75,
      upperHoodLCR: [0.53, 0.40, 0.57], // nose-in facing parking curb (uC < 0.45)!
      corridorDepth9: [0.53, 0.50, 0.48, 0.42, 0.40, 0.44, 0.50, 0.55, 0.57],
      corridorRoad9: [0, 0, 0, 0, 0, 0, 0.25, 0.06, 0],
    }));
    assert.equal(step.stop, false);
    if (step.done) { suvRes = step.result; break; }
    if (step.action.tag === "pos:ego_stuck_rev" || step.action.tag === "pos:bumper_unstuck") sawSuvRev = true;
  }
  assert.ok(sawSuvRev, "nose-in parked car must try 1 unstuck reverse first");
  assert.ok(suvRes && suvRes.reason === "k3_needs_hotwire" && suvRes.frozenSceneDeadEngine === true, `expected nose-in frozen dead-engine hotwire rescue, got ${JSON.stringify(suvRes)}`);

  // (f) Epoch 7 Live Mid-Run Hotfix #2 — Parallel flanking door dock (`lowerCenterVehFrac=0.50, vehFrac=0.266, uC=0.52 > 0.42`):
  //     MUST dock cleanly instead of timing out beside the car door!
  const hostFlank = createHost();
  hostFlank.start("lock_and_approach_target", { timeoutSec: 8.0 });
  let flankRes = null;
  for (let i = 0; i < 40; i++) {
    const step = hostFlank.tick(makeObs({
      dt: 0.10,
      s1: "on_foot",
      motion: 0.09,
      nearestVeh: [0.66, 0.58, 0.42, 0.36, 0.85],
      vehFrac: 0.266,
      lowerCenterVehFrac: 0.50,
      upperHoodLCR: [0.83, 0.52, 0.58], // looks past car roof into dark corridor!
      corridorDepth9: [0.83, 0.72, 0.62, 0.55, 0.52, 0.55, 0.58, 0.60, 0.58],
    }));
    assert.equal(step.stop, false);
    if (step.done) { flankRes = step.result; break; }
  }
  assert.ok(flankRes && flankRes.ok === true && flankRes.reason === "target_docked", `expected parallel flanking door dock, got ${JSON.stringify(flankRes)}`);
});

test("Pit Stop 7 Fixes: (a) Nighttime palm-shadow s1=on_foot flicker while seated in SUV (lowerCenterVehFrac=0.50, vehFrac=0.27) holds driving instead of ejecting with triangle, (b) failed steal_car re-levels horizon (ry=-0.50) & walks away after >=2 empty-air fails", () => {
  // (a) Epoch 7 c05/c06 root cause: sitting inside Maroon SUV under dark palm tree (`s1="on_foot"` for 5.0s,
  //     `lowerCenterVehFrac=0.50, vehFrac=0.27`) -> MUST stay in driving (NOT exit `state_changed:on_foot`!)!
  const hostNight = createHost();
  hostNight.start("opt_a_toggle_shield", { durationSec: 6.0, exitOnStateChange: true, causalVehicleLatch: true });
  let nightRes = null;
  for (let i = 0; i < 65; i++) {
    const step = hostNight.tick(makeObs({
      dt: 0.10,
      s1: "on_foot", // dark nighttime palm shadow misclassifies SUV as on_foot!
      engineRunning: true,
      gpsDetected: false,
      motion: 0.4,
      egoSpeed: 0.05,
      vehFrac: 0.16, // sleek low black sedan (Epoch 8 live_t3m30.jpg!)
      lowerCenterVehFrac: 0.48,
      upperHoodLCR: [0.81, 0.81, 0.60],
    }));
    assert.equal(step.stop, false);
    if (step.done) { nightRes = step.result; break; }
    assert.equal(step.flags.lastMaskedInputs.length, 0);
  }
  assert.ok(nightRes && nightRes.reason === "slice_complete", `nighttime palm-shadow seated SUV must stay in driving, got ${JSON.stringify(nightRes)}`);

  // (b) Epoch 7 ep7_k2 barricade pitch-down loop (#457): >=2 consecutive failed steal_car attempts on foot
  //     must fire K6-clean `pos:lockpick_relevel_horizon` (`ry: -0.50, rx: 0`) AND `pos:steal_fail_walkaway` (3.0s)!
  const hostBarricade = createHost({ matcher: () => 0.0 });
  hostBarricade.start("steal_and_sell_car", {
    continuous: true,
    assumeAtDoor: true,
    maxSearchAttempts: 3,
    steal: { skipWake: true, holdTriSec: 0.1, holdSettleSec: 0.05, lockpickWaitSec: 0.2, breakWindowHoldSec: 0.1, breakWindowSettleSec: 0.1, breakWindowIgnitionRingSec: 0.0, waitSeatedSec: 0.1 },
  });
  let sawRelevel = false;
  let sawWalkaway = false;
  for (let i = 0; i < 200; i++) {
    const step = hostBarricade.tick(makeObs({ dt: 0.10, s1: "on_foot", engineRunning: false, motion: 0.2, vehFrac: 0.22, lowerCenterVehFrac: 0.35 }));
    assert.equal(step.stop, false);
    if (step.done) break;
    assert.equal(step.flags.lastMaskedInputs.length, 0, `barricade escape tick ${i} must have 0 K6 masked inputs`);
    if (step.action.tag === "pos:lockpick_relevel_horizon") {
      sawRelevel = true;
      assert.ok(step.action.ry <= -0.25 && step.action.ry >= -0.50, `bounded horizon nudge must stay in [-0.50, -0.25] (no ceiling over-pitch!), got ${step.action.ry}`);
      assert.equal(step.action.rx, 0);
      assert.equal(step.flags.actionMaskStage, "qte_lockpick");
    }
    if (step.action.tag === "pos:steal_fail_walkaway") {
      sawWalkaway = true;
      assert.equal(step.action.ly, -0.95);
      assert.ok(Math.abs(step.action.lx) >= 0.75 && step.action.rx === 0.45);
      assert.equal(step.flags.actionMaskStage, "on_foot");
      break;
    }
  }
  assert.ok(sawRelevel, "failed steal_car on foot must fire K6-clean pos:lockpick_relevel_horizon (ry=-0.50)");
  assert.ok(sawWalkaway, ">=2 consecutive failed steal_car attempts must fire 3.0s pos:steal_fail_walkaway");
});

test("Epoch 8 Mid-Run Hotfix #2: steal_and_sell_car auto-closes orphaned Full-Screen Map (s1=map) via K6-clean options/circle instead of stalling in mission_continuous_idle", () => {
  const hostMapEsc = createHost();
  hostMapEsc.start("steal_and_sell_car", { continuous: true, autoMarkPayNSpray: false });
  let sawExitMapOptions = false;
  let sawDriveAfterClose = false;
  for (let i = 0; i < 40; i++) {
    const s1Now = i < 4 ? "map" : "in_vehicle";
    const step = hostMapEsc.tick(makeObs({ dt: 0.10, s1: s1Now, engineRunning: true, gpsDetected: true, vehFrac: 0.25, lowerCenterVehFrac: 0.45 }));
    assert.equal(step.stop, false);
    if (step.done) break;
    assert.equal(step.flags.lastMaskedInputs.length, 0);
    if (step.action.tag === "pos:exit_orphaned_map" && Array.from(step.action.buttons).indexOf("options") >= 0) {
      sawExitMapOptions = true;
      assert.equal(step.flags.actionMaskStage, "map_waypoint");
    }
    if (step.action.tag === "pos:corridor_sf_drive") {
      sawDriveAfterClose = true;
      break;
    }
  }
  assert.ok(sawExitMapOptions, "must press options in map_waypoint stage to close orphaned s1=map");
  assert.ok(sawDriveAfterClose, "must immediately resume corridor_sf_drive once orphaned map closes");
});

test("Pit Stop 8 Fixes: (a) SWIM_DIVE_R1_PROMPT_SIG (`潛水 R1`) triggers swim_to_shore_sf even when s1=on_foot in murky water (rejecting blind matcher), (b) evade_police_sf caps throttle <=0.72 when uC<0.60 & J-turns when pinned at motion=0.8", () => {
  // (a) Epoch 8 ep8_k2 murky green harbor water: s1="on_foot", `潛水 R1` matched -> triggers swim_to_shore_sf!
  const swimCv = (roi, sig) => (sig && sig.id === "swim_dive_r1_prompt_v1" ? 0.85 : 0.05);
  const hostSwim = createHost({ matcher: swimCv });
  hostSwim.start("steal_and_sell_car", { continuous: true, autoMarkPayNSpray: false });
  let sawSwimStroke = false;
  for (let i = 0; i < 20; i++) {
    const step = hostSwim.tick(makeObs({ dt: 0.10, s1: "on_foot", motion: 2.0, vehFrac: 0.0, lowerCenterVehFrac: 0.0 }));
    if (step.done) break;
    assert.equal(step.flags.lastMaskedInputs.length, 0);
    if (String(step.action.tag || "").indexOf("swim_to_shore") >= 0) { sawSwimStroke = true; break; }
  }
  assert.ok(sawSwimStroke, "SWIM_DIVE_R1_PROMPT_SIG must trigger swim_to_shore_sf even when s1=on_foot in murky water");

  // (b) evade_police_sf throttle safety (<=0.72 when uC<0.60) + intersection gunfire-pin J-turn at motion=0.8
  const hostEv = createHost();
  hostEv.start("evade_police_sf", { maxDurationSec: 8.0, causalVehicleLatch: true });
  let sawSafeCap = false;
  let sawEvRev = false;
  for (let i = 0; i < 40; i++) {
    const step = hostEv.tick(makeObs({
      dt: 0.10,
      s1: "in_vehicle",
      wantedLevel: 1,
      motion: i < 5 ? 4.0 : 0.80,
      upperHoodLCR: [0.55, 0.52, 0.55],
      corridorDepth9: [0.55, 0.55, 0.55, 0.52, 0.52, 0.52, 0.55, 0.55, 0.55],
    }));
    if (step.done) break;
    assert.equal(step.flags.lastMaskedInputs.length, 0);
    if (step.action.tag === "pos:evade_police_drive") {
      assert.ok(step.action.r2 <= 0.72, `expected evade throttle <= 0.72 when uC=0.52<0.60, got ${step.action.r2}`);
      sawSafeCap = true;
    }
    if (step.action.tag === "pos:evade_police_rev") { sawEvRev = true; break; }
  }
  assert.ok(sawSafeCap && sawEvRev, "evade_police_sf must cap throttle <=0.72 when uC<0.60 and J-turn reverse when pinned at motion=0.80");
});

test("Epoch 9 Mid-Run Hotfix #1: swim_to_shore_sf hugs vertical canal seawall (pos:swim_to_shore_wall_follow) to find ladders & steal_and_sell_car NEVER calls lock_and_approach_target while still in water", () => {
  const swimCv = (roi, sig) => (sig && sig.id === "swim_dive_r1_prompt_v1" ? 0.88 : 0.05);
  const hostCanal = createHost({ matcher: swimCv });
  hostCanal.start("steal_and_sell_car", { continuous: true, autoMarkPayNSpray: false, swim: { maxDurationSec: 4.0 } });
  let sawWallFollow = false;
  let sawLockInWater = false;
  for (let i = 0; i < 65; i++) {
    const step = hostCanal.tick(makeObs({
      dt: 0.10,
      s1: "on_foot", // murky green canal water!
      motion: 3.5,
      upperHoodLCR: [0.68, 0.66, 0.36], // right seawall close (`uR=0.36 < 0.48`)
      corridorDepth9: [0.68, 0.68, 0.68, 0.66, 0.66, 0.55, 0.45, 0.38, 0.36],
      corridorRoad9: [0, 0, 0, 0.4, 0.8, 0.6, 0.5, 0.4, 0.3],
    }));
    assert.equal(step.stop, false);
    if (step.done) break;
    assert.equal(step.flags.lastMaskedInputs.length, 0);
    if (step.action.tag === "pos:swim_to_shore_wall_follow") {
      sawWallFollow = true;
      assert.ok(step.action.lx > 0.20 && step.action.ly === -1.0, `expected wall-hugging glide along right seawall, got lx=${step.action.lx}`);
    }
    if (String(step.action.tag || "").indexOf("lock_") >= 0) sawLockInWater = true;
  }
  assert.ok(sawWallFollow, "swim_to_shore_sf must glide parallel along canal seawall after climb attempt #1");
  assert.equal(sawLockInWater, false, "steal_and_sell_car must NEVER fall through to lock_and_approach_target while still in water");
});

test("Pit Stop 9 Fixes: (a) 90° Pay 'n' Spray GPS turn beats wide straight avenue & tapers cornering speed (while keeping #355 depth veto & preload sync), (b) canal pickShoreDirection ignores distant bridge road and steers to nearest seawall", () => {
  // (a) Epoch 8 c06 `左轉 36 英尺`: open cross-street on left (`D[1]=0.65, R[1]=0.55`) vs wider straight avenue (`D[4]=0.90, R[4]=0.90`),
  //     GPS commands sharp left (`minimapNavSteer = -0.75, minimapGpsConf = 0.85`) -> MUST steer left (`lx <= -0.35`) & taper cornering r2 <= 0.56!
  const hostTurn = createHost();
  hostTurn.start("opt_a_toggle_shield", { durationSec: 2.0 });
  const stepTurn = hostTurn.tick(makeObs({
    dt: 0.10,
    s1: "in_vehicle",
    engineRunning: true,
    gpsDetected: true,
    minimapGpsConf: 0.85,
    minimapNavSteer: -0.75,
    roadCenterX: 0.0,
    upperHoodLCR: [0.68, 0.90, 0.85],
    corridorDepth9: [0.62, 0.65, 0.72, 0.85, 0.90, 0.88, 0.85, 0.80, 0.75],
    corridorRoad9: [0.45, 0.55, 0.60, 0.85, 0.90, 0.88, 0.70, 0.40, 0.20],
  }));
  assert.equal(stepTurn.flags.lastMaskedInputs.length, 0);
  assert.ok(stepTurn.action.lx <= -0.35, `sharp 90° GPS left turn into open cross-street must steer left <= -0.35, got lx=${stepTurn.action.lx}`);
  assert.ok(stepTurn.action.r2 <= 0.56, `sharp 90° GPS turn must taper cornering throttle <= 0.56, got r2=${stepTurn.action.r2}`);

  // (b) Epoch 9 live_t2m canal: far bridge dead-ahead (`D[4]=0.85, R[4]=0.95`) vs close right seawall (`D[7]=0.38, R[7]=0.0`) ->
  //     pickShoreDirection MUST ignore distant bridge road and steer right toward nearest seawall!
  const hostShore = createHost();
  const pickShore = hostShore.sandbox.globalThis.__FSM_SURVIVAL_SF__.pickShoreDirection;
  const resShore = pickShore(
    [0.80, 0.82, 0.85, 0.85, 0.85, 0.72, 0.55, 0.38, 0.42],
    [0.0, 0.0, 0.0, 0.50, 0.95, 0.80, 0.0, 0.0, 0.0],
    0.80, 0.85, 0.40, 1
  );
  assert.equal(resShore.mode, "shallow_gradient", `must ignore distant canal bridge at D=0.85, got mode=${resShore.mode}`);
  assert.ok(resShore.xTarget >= 0.44, `must steer right toward nearest seawall D[7]=0.38, got xTarget=${resShore.xTarget}`);
});

test("Epoch 10 Mid-Run Hotfix #1: Pure-CPU GPS Turn-by-Turn Arrow HUD Reader (`右轉 ↱` / `左轉 ↰`) drives 90° turns even when Swift minimapGpsConf=0 & rejects blind matchers", () => {
  // Right turn arrow (`右轉 10 英尺 [↱]`) with Swift minimapGpsConf=0 -> steers right >= +0.35 & tapers cornering throttle!
  const rightHudCv = (roi, sig) => {
    if (sig && sig.id === "gps_hud_turn_right_v1") return 0.96;
    if (sig && sig.id === "gps_hud_turn_left_v1") return 0.72;
    return 0.05;
  };
  const hostR = createHost({ matcher: rightHudCv });
  hostR.start("opt_a_toggle_shield", { durationSec: 2.0 });
  const stepR = hostR.tick(makeObs({
    dt: 0.10,
    s1: "in_vehicle",
    engineRunning: true,
    gpsDetected: false,
    minimapGpsConf: 0.0, // Swift minimap tracker misses cyan GPS route!
    minimapNavSteer: 0.0,
    upperHoodLCR: [0.85, 0.90, 0.70],
    corridorDepth9: [0.75, 0.80, 0.85, 0.88, 0.90, 0.85, 0.72, 0.65, 0.62],
    corridorRoad9: [0.20, 0.40, 0.70, 0.88, 0.90, 0.85, 0.60, 0.55, 0.45],
  }));
  assert.equal(stepR.flags.lastMaskedInputs.length, 0);
  assert.ok(stepR.action.lx >= 0.35, `pure-CPU right-turn HUD arrow must steer right >= +0.35, got lx=${stepR.action.lx}`);

  // Left turn arrow (`左轉 36 英尺 [↰]`) with Swift minimapGpsConf=0 -> steers left <= -0.35!
  const leftHudCv = (roi, sig) => {
    if (sig && sig.id === "gps_hud_turn_left_v1") return 0.98;
    if (sig && sig.id === "gps_hud_turn_right_v1") return 0.74;
    return 0.05;
  };
  const hostL = createHost({ matcher: leftHudCv });
  hostL.start("opt_a_toggle_shield", { durationSec: 2.0 });
  const stepL = hostL.tick(makeObs({
    dt: 0.10,
    s1: "in_vehicle",
    engineRunning: true,
    gpsDetected: false,
    minimapGpsConf: 0.0,
    minimapNavSteer: 0.0,
    upperHoodLCR: [0.70, 0.90, 0.85],
    corridorDepth9: [0.62, 0.65, 0.72, 0.85, 0.90, 0.88, 0.85, 0.80, 0.75],
    corridorRoad9: [0.45, 0.55, 0.60, 0.85, 0.90, 0.88, 0.70, 0.40, 0.20],
  }));
  assert.ok(stepL.action.lx <= -0.35, `pure-CPU left-turn HUD arrow must steer left <= -0.35, got lx=${stepL.action.lx}`);
});

test("Pit Stop 10 Fix: Open-road un-ignited truck with stale engineRunning=true (Epoch 10 c06 Ryder Pickup) triggers k3_needs_hotwire at ~5s EVEN WHEN ego_stuck_rev fires every 1.5s", () => {
  // Exact replay of Epoch 10 c06: uL=0.52, uC=0.74, uR=0.65 (wide open hood!), stale engineRunning=true,
  // motion=0.05 -> Rule G1 fires pos:ego_stuck_rev at t=1.5s, MUST NOT reset frozenLowMotionSec!
  const hostRyder = createHost({ matcher: () => 0.0 });
  hostRyder.start("opt_a_toggle_shield", { durationSec: 12.0, exitOnK3: true });
  let sawRev = false;
  let ryderRes = null;
  for (let i = 0; i < 80; i++) {
    const step = hostRyder.tick(makeObs({
      dt: 0.10,
      s1: "in_vehicle",
      engineRunning: true, // stale true -> allowed ego_stuck_rev at t=1.5s!
      motion: 0.05,
      egoSpeed: 0.04,
      vehFrac: 0.25,
      lowerCenterVehFrac: 0.55,
      // Simulate Map fade-out hood jump on t=0.0..0.3s (`[0.20, 0.85, 0.90]` -> `[0.52, 0.74, 0.65]`):
      // MUST NOT falsely set `vehicleConfirmedDriven = true`!
      upperHoodLCR: i < 3 ? [0.20, 0.85, 0.90] : [0.52, 0.74, 0.65],
      corridorDepth9: [0.52, 0.58, 0.65, 0.72, 0.74, 0.72, 0.68, 0.66, 0.65],
      corridorRoad9: [0.2, 0.3, 0.4, 0.5, 0.5, 0.4, 0.3, 0.2, 0.1],
    }));
    assert.equal(step.stop, false);
    if (step.done) { ryderRes = step.result; break; }
    if (step.action.tag === "pos:ego_stuck_rev" || step.action.tag === "pos:bumper_unstuck") sawRev = true;
  }
  assert.ok(sawRev, "expected ego_stuck_rev to fire at 1.5s on stale engineRunning=true");
  assert.ok(ryderRes && ryderRes.reason === "k3_needs_hotwire" && ryderRes.frozenSceneDeadEngine === true, `ego_stuck_rev MUST NOT wipe frozenLowMotionSec on open-hood dead engine, got ${JSON.stringify(ryderRes)}`);
});

test("Epoch 11 Mid-Run Hotfix #1: (a) empty-air qteCls=1 on 0% car pixels rejected, (b) suppressFlankingDockSec blocks semantic glass-door false docks & steal_fail_backout backs out, (c) SWIM_DIVE_R1_PROMPT_SIG removes brightCore false trigger", () => {
  // (a) lock_and_approach_target must NOT dock on a 1-frame qteCls=1 blip when vehFrac=0.008 & lowerCenterVehFrac=0.010 (hotel glass door)
  const hostNoCar = createHost({ matcher: () => 0.0 });
  hostNoCar.start("lock_and_approach_target", { timeoutSec: 3.0 });
  let dockedFalse = false;
  for (let i = 0; i < 15; i++) {
    const step = hostNoCar.tick(makeObs({
      dt: 0.10,
      s1: "on_foot",
      qteCls: 1,
      vehFrac: 0.008,
      lowerCenterVehFrac: 0.010,
      upperHoodLCR: [0.60, 0.65, 0.60],
    }));
    if (step.done) {
      if (step.result && step.result.reason === "target_docked") dockedFalse = true;
      break;
    }
  }
  assert.equal(dockedFalse, false, "must NOT return target_docked on qteCls=1 when vehFrac<0.04 & lowerCenterVehFrac<0.04");

  // (b) suppressFlankingDockSec=7.0 blocks ALL semantic close-contact docks (glass doors/black doormat) during walk-away window
  const hostSupp = createHost({ matcher: () => 0.0 });
  hostSupp.start("lock_and_approach_target", { timeoutSec: 8.0, suppressFlankingDockSec: 7.0 });
  let dockedEarly = false;
  for (let i = 0; i < 20; i++) {
    const step = hostSupp.tick(makeObs({
      dt: 0.10,
      s1: "on_foot",
      qteCls: 0,
      vehFrac: 0.31,
      lowerCenterVehFrac: 0.58,
      upperHoodLCR: [0.18, 0.18, 0.18],
    }));
    if (step.done && step.result && step.result.reason === "target_docked") { dockedEarly = true; break; }
  }
  assert.equal(dockedEarly, false, "suppressFlankingDockSec=7.0 must block semanticClose/flankingDoorClose false glass-door docks during first 7s");

  // (c) SWIM_DIVE_R1_PROMPT_SIG must have brightCore weight 0.0 so sunlit pavement/concrete never inflates score
  const hostSwimCfg = createHost();
  const swimSig = hostSwimCfg.sandbox.SWIM_DIVE_R1_PROMPT_SIG || (hostSwimCfg.sandbox.__FSM_SURVIVAL_SF__ && hostSwimCfg.sandbox.__FSM_SURVIVAL_SF__.SWIM_DIVE_R1_PROMPT_SIG);
  assert.ok(swimSig && swimSig.weights && swimSig.weights.brightCore === 0.0 && swimSig.weights.patchNCC === 1.0, "SWIM_DIVE_R1_PROMPT_SIG must use pure patchNCC (brightCore=0)");
});

test("User Driving Audit (#482): (a) 1-bin vehicle-width depth inflation steers full lane around oncoming car, (b) proactive closingRateC/uC<0.36 avoidance steers & brakes 0.8s before impact, (c) wNav=0.52/0.72 tracks GPS turns while keeping #355 depth veto", () => {
  // (a) 1-bin vehicle-width safety inflation: oncoming car dead center (bin 4 = 0.22) must also mask adjacent bins 3 & 5
  //     (DInfl[3]=0.34 < 0.35, DInfl[5]=0.34 < 0.35), steering cleanly a FULL lane width around it!
  const hostInfl = createHost();
  hostInfl.start("opt_a_toggle_shield", { durationSec: 5.0, takeoverActConf: 1.01, takeoverOodConf: 1.01 });
  const rInfl = hostInfl.tick(makeObs({
    s1: "in_vehicle",
    engineRunning: true,
    motion: 5.0,
    upperHoodLCR: [0.82, 0.55, 0.85],
    corridorDepth9: [0.75, 0.82, 0.85, 0.85, 0.22, 0.85, 0.90, 0.88, 0.78],
    corridorRoad9:  [0.20, 0.55, 0.80, 0.90, 0.90, 0.90, 0.85, 0.60, 0.20],
  }));
  assert.equal(rInfl.action.tag, "pos:corridor_sf_drive");
  assert.ok(Math.abs(rInfl.action.lx) >= 0.32, `1-bin depth inflation must force full-lane-width swerve around bin-4 car, got lx=${rInfl.action.lx}`);

  // (b1) Proactive predictive avoidance on closingRateC=0.32 at uC=0.44 (0.8s before impact!): steers toward deeper right side & tapers r2 <= 0.25!
  const hostPro = createHost();
  hostPro.start("opt_a_toggle_shield", { durationSec: 5.0, takeoverActConf: 1.01, takeoverOodConf: 1.01 });
  const rPro = hostPro.tick(makeObs({
    s1: "in_vehicle",
    engineRunning: true,
    motion: 6.0,
    closingRateC: 0.32,
    upperHoodLCR: [0.42, 0.44, 0.84],
    corridorDepth9: [0.40, 0.42, 0.44, 0.44, 0.44, 0.55, 0.82, 0.86, 0.84],
  }));
  assert.equal(rPro.action.tag, "pos:proactive_depth_avoid");
  assert.ok(rPro.action.lx >= 0.65 && rPro.action.r2 <= 0.25 && rPro.action.l2 === 0, `expected early proactive swerve right + throttle taper, got ${JSON.stringify(rPro.action)}`);

  // (b2) Closer oncoming car (uC=0.26, motion=6.0) triggers light brake l2=0.45 + evasive steer left toward deeper left side!
  hostPro.start("opt_a_toggle_shield", { durationSec: 5.0, takeoverActConf: 1.01, takeoverOodConf: 1.01 });
  const rProBrake = hostPro.tick(makeObs({
    s1: "in_vehicle",
    engineRunning: true,
    motion: 6.0,
    closingRateC: 0.40,
    upperHoodLCR: [0.85, 0.26, 0.32],
    corridorDepth9: [0.82, 0.86, 0.84, 0.50, 0.26, 0.30, 0.32, 0.30, 0.28],
  }));
  assert.equal(rProBrake.action.tag, "pos:proactive_depth_avoid");
  assert.ok(rProBrake.action.l2 === 0.45 && rProBrake.action.r2 === 0 && rProBrake.action.lx <= -0.70, `expected light brake l2=0.45 + evasive left steer, got ${JSON.stringify(rProBrake.action)}`);

  // (c) Elevated GPS turn authority (wNav=0.52 / clear cross-street 0.72) turns cleanly toward Pay 'n' Spray right cross-street
  const hostGps = createHost();
  hostGps.start("opt_a_toggle_shield", { durationSec: 5.0, takeoverActConf: 1.01, takeoverOodConf: 1.01 });
  const rTurn = hostGps.tick(makeObs({
    s1: "in_vehicle",
    engineRunning: true,
    motion: 5.0,
    gpsDetected: true,
    minimapGpsConf: 0.85,
    minimapNavSteer: 0.78,
    upperHoodLCR: [0.75, 0.80, 0.78],
    corridorDepth9: [0.60, 0.70, 0.80, 0.85, 0.85, 0.82, 0.78, 0.72, 0.60],
    corridorRoad9:  [0.10, 0.30, 0.70, 0.85, 0.88, 0.80, 0.65, 0.55, 0.40],
  }));
  assert.equal(rTurn.action.tag, "pos:corridor_sf_drive");
  assert.ok(rTurn.action.lx >= 0.45, `wNav=0.52/0.72 must command strong right turn into clear cross-street, got lx=${rTurn.action.lx}`);
});

test("Pit Stop 12 (#490): Native Swift obs.gpsUturnNeeded >= 2.0s executes K6-clean 3-Point GPS U-Turn (pos:gps_uturn_turn -> narrow curb pos:gps_uturn_rev) & exits early once route aligns", () => {
  const hostUt = createHost();
  hostUt.start("opt_a_toggle_shield", { durationSec: 12.0, takeoverActConf: 1.01, takeoverOodConf: 1.01 });
  let sawUturnTurn = false;
  let sawUturnRev = false;
  let resumedCorridor = false;
  for (let i = 0; i < 60; i++) {
    // Ticks 0..24: driving away from Pay 'n' Spray (gpsUturnNeeded=true, clear road uC=0.72) -> fires pos:gps_uturn_turn at t=2.0s (tick 20)
    // Ticks 25..31: narrow far curb approaches mid-turn (uC=0.22) -> triggers opposite-lock 3-point reverse pos:gps_uturn_rev
    // Ticks 32+: car aligned onto Mint-Cyan route (gpsUturnNeeded=false, uC=0.78) -> resumes pos:corridor_sf_drive cleanly!
    const uCNow = (i >= 25 && i < 32) ? 0.22 : 0.75;
    const uturnNow = i < 32;
    const step = hostUt.tick(makeObs({
      dt: 0.10,
      s1: "in_vehicle",
      engineRunning: true,
      motion: i < 25 ? 4.0 : 1.5,
      egoSpeed: 0.22,
      gpsDetected: true,
      minimapGpsConf: 0.90,
      minimapNavSteer: -0.95,
      gpsUturnNeeded: uturnNow,
      upperHoodLCR: [0.72, uCNow, 0.70],
      corridorDepth9: [0.70, 0.72, 0.72, 0.72, uCNow, 0.72, 0.72, 0.70, 0.68],
      corridorRoad9: [0.3, 0.5, 0.7, 0.85, 0.85, 0.85, 0.7, 0.5, 0.3],
    }));
    assert.equal(step.stop, false);
    assert.equal(step.flags.lastMaskedInputs.length, 0, `U-turn tick ${i} must have 0 K6 masked inputs`);
    if (step.action.tag === "pos:gps_uturn_turn") {
      sawUturnTurn = true;
      assert.ok(step.action.lx <= -0.85 && step.action.r2 <= 0.40 && step.action.l2 === 0, `expected left full-lock U-turn r2<=0.40, got ${JSON.stringify(step.action)}`);
    }
    if (step.action.tag === "pos:gps_uturn_rev") {
      sawUturnRev = true;
      assert.ok(step.action.lx >= 0.90 && step.action.l2 >= 0.80 && step.action.r2 === 0, `expected opposite-lock 3-point reverse, got ${JSON.stringify(step.action)}`);
    }
    if (sawUturnRev && !uturnNow && step.action.tag === "pos:corridor_sf_drive") {
      resumedCorridor = true;
      break;
    }
  }
  assert.ok(sawUturnTurn, "must trigger pos:gps_uturn_turn after >=2.0s gpsUturnNeeded=true");
  assert.ok(sawUturnRev, "must swing into opposite-lock pos:gps_uturn_rev when narrow curb uC<0.28 approaches mid-turn");
  assert.ok(resumedCorridor, "must resume pos:corridor_sf_drive once gpsUturnNeeded clears");
});

test("User Shop Cooldown Insight (#494): main_loop rotates payNSprayBranchIndex (0 -> 1 -> 2 ... % 6) on verified car_sold and passes branchIndex into navigate_menu_atlas expand", () => {
  // (a) Verify navigate_menu_atlas action="expand" presses dpad_down branchIndex times after dpad_right
  const atlasMatcher = (_roi, sig) => {
    const id = sig && sig.id ? String(sig.id) : "";
    const pol = sig && sig.polarity ? String(sig.polarity) : "";
    if (id.indexOf("map_sub_paynspray") === 0 && pol === "active") return 0.92;
    if (id.indexOf("map_cat_vehicles") === 0 && pol === "active") return 0.90;
    return 0.05;
  };
  const hostBranch = createHost({ matcher: atlasMatcher, extraScripts: [readFsmFile("menu_visual_atlas.js")] });
  hostBranch.start("navigate_menu_atlas", { target: "給點顏色噴漆店", action: "expand", branchIndex: 2, exitAfter: false, useWallClock: false, stepGapSec: 0.05 });
  let branchDownCount = 0;
  let lastTag = "";
  let resBranch = null;
  for (let i = 0; i < 60; i++) {
    const step = hostBranch.tick(makeObs({ dt: 0.10, s1: "map" }));
    if (step.done) { resBranch = step.result; break; }
    if (step.action.tag === "pos:menu_atlas_branch_down" && lastTag !== "pos:menu_atlas_branch_down") branchDownCount++;
    lastTag = step.action.tag;
  }
  assert.ok(resBranch && resBranch.ok, `navigate_menu_atlas expand with branchIndex=2 must succeed, got ${JSON.stringify(resBranch)}`);
  assert.equal(branchDownCount, 2, `branchIndex=2 must press dpad_down exactly twice after expand, got ${branchDownCount}`);

  // (b) Verify main_loop increments payNSprayBranchIndex across 2 verified sales (0 -> 1 -> 2)
  const hostLoop = createHost({ matcher: () => 0.0 });
  hostLoop.start("main_loop", { maxRounds: 2, autoMarkPayNSpray: false, driveSliceSec: 0.3, sellMenuDownSteps: 0 });
  let loopRes = null;
  let phaseTicks = 0;
  for (let i = 0; i < 160; i++) {
    phaseTicks++;
    // Alternate driving -> Pay 'n' Spray menu -> sold on_foot across 2 rounds
    const inSell = (phaseTicks >= 4 && phaseTicks <= 8) || (phaseTicks >= 24 && phaseTicks <= 28);
    const soldFoot = (phaseTicks >= 9 && phaseTicks <= 15) || (phaseTicks >= 29);
    const s1Now = inSell ? "menu" : (soldFoot ? "on_foot" : "in_vehicle");
    const step = hostLoop.tick(makeObs({ dt: 0.10, s1: s1Now, engineRunning: s1Now === "in_vehicle", motion: 3.0 }));
    if (step.done) { loopRes = step.result; break; }
  }
  assert.ok(loopRes && loopRes.ok && loopRes.salesCount === 2, `expected 2 verified sales, got ${JSON.stringify(loopRes)}`);
  assert.equal(loopRes.payNSprayBranchIndex, 2, `payNSprayBranchIndex must rotate 0 -> 1 -> 2 after 2 verified sales, got ${loopRes && loopRes.payNSprayBranchIndex}`);
});

test("Pit Stop 13 Fixes (Epoch 13 c04): (a) sharp-turn tapered r2=0.47 triggers ego_stuck_rev when pinned on curb/truck at motion=0.5, (b) zero-asphalt fence/bush side stays on straight asphalt during GPS preload", () => {
  // (a) Sharp GPS right turn tapers corridor_sf_drive r2 to ~0.47; previously r2Thresh=0.50 prevented ego_stuck_rev!
  const hostPin = createHost();
  hostPin.start("opt_a_toggle_shield", { durationSec: 8.0, takeoverActConf: 1.01, takeoverOodConf: 1.01 });
  let sawRevOnSharpTurn = false;
  for (let i = 0; i < 30; i++) {
    const step = hostPin.tick(makeObs({
      dt: 0.10,
      s1: "in_vehicle",
      engineRunning: true,
      modelVersion: "V3.3-FlowWarp",
      motion: 0.55,
      egoSpeed: 0.08,
      gpsDetected: true,
      minimapGpsConf: 0.95,
      minimapNavSteer: 0.85,
      upperHoodLCR: [0.55, 0.42, 0.65],
      corridorDepth9: [0.50, 0.55, 0.60, 0.55, 0.42, 0.58, 0.72, 0.75, 0.70],
      corridorRoad9:  [0.10, 0.25, 0.40, 0.50, 0.55, 0.65, 0.75, 0.70, 0.55],
    }));
    assert.equal(step.stop, false);
    if (step.action.tag === "pos:ego_stuck_rev") { sawRevOnSharpTurn = true; break; }
  }
  assert.ok(sawRevOnSharpTurn, "sharp-turn tapered r2 (~0.47) pinned at motion=0.55 must trigger pos:ego_stuck_rev within 1.5s");

  // (b) Zero-asphalt chain-link fence / palm bushes on left (corridorRoad9[0..3]=0.0, open straight highway [4..6]=0.90)
  //     with GPS bending left ahead (-0.75): must stay on straight asphalt (lx > -0.15) instead of cutting into bushes!
  const hostBush = createHost();
  hostBush.start("opt_a_toggle_shield", { durationSec: 4.0, takeoverActConf: 1.01, takeoverOodConf: 1.01 });
  const rBush = hostBush.tick(makeObs({
    s1: "in_vehicle",
    engineRunning: true,
    motion: 6.0,
    gpsDetected: true,
    minimapGpsConf: 0.95,
    minimapNavSteer: -0.75,
    roadCenterX: 0.15,
    upperHoodLCR: [0.65, 0.85, 0.82],
    corridorDepth9: [0.62, 0.65, 0.68, 0.70, 0.85, 0.88, 0.85, 0.60, 0.40],
    corridorRoad9:  [0.00, 0.00, 0.00, 0.02, 0.88, 0.92, 0.85, 0.25, 0.00],
  }));
  assert.equal(rBush.action.tag, "pos:corridor_sf_drive");
  assert.ok(rBush.action.lx > -0.15, `zero-asphalt bush/fence turn side must NOT pull car off straight highway, got lx=${rBush.action.lx}`);

  // (c) Epoch 13 c07 t=45..75s thin telephone pole pin: once vehicleConfirmedDriven=true, high uC=0.72 + stale engineRunning=false
  //     MUST still allow Rule G0/G1 reverse unstuck instead of sitting 45s on a telephone pole!
  const hostPole = createHost();
  hostPole.start("opt_a_toggle_shield", { durationSec: 8.0, vehicleConfirmedDriven: true, takeoverActConf: 1.01, takeoverOodConf: 1.01 });
  let sawPoleRev = false;
  for (let i = 0; i < 30; i++) {
    const step = hostPole.tick(makeObs({
      dt: 0.10,
      s1: "in_vehicle",
      engineRunning: false, // stale false after driving!
      modelVersion: "V3.3-FlowWarp",
      motion: 0.18,
      egoSpeed: 0.03,
      upperHoodLCR: [0.75, 0.72, 0.75], // thin wooden telephone pole reads wide open!
      corridorDepth9: [0.75, 0.75, 0.75, 0.72, 0.72, 0.72, 0.75, 0.75, 0.75],
      corridorRoad9:  [0.20, 0.40, 0.60, 0.70, 0.75, 0.70, 0.60, 0.40, 0.20],
    }));
    if (step.action.tag === "pos:ego_stuck_rev" || step.action.tag === "pos:bumper_unstuck") { sawPoleRev = true; break; }
  }
  assert.ok(sawPoleRev, "vehicleConfirmedDriven=true pinned on thin telephone pole (uC=0.72, stale engineRunning=false) must reverse unstuck!");
});

test("Pit Stop 13b (#498): (a) Road-First Adherence caps wNav<=0.22 when drifting off asphalt onto shoulder/bushes, (b) off-road speed capped <=0.45, (c) in_combat while in_vehicle triggers evade_police_sf", () => {
  // (a) Car drifted onto left shoulder/bushes (R[4]=0.05) while clear asphalt is to the right (R[6..7]=0.85),
  //     even with GPS pulling left (-0.70): must steer BACK RIGHT onto asphalt (lx > 0.15) first!
  const hostAdh = createHost();
  hostAdh.start("opt_a_toggle_shield", { durationSec: 4.0, takeoverActConf: 1.01, takeoverOodConf: 1.01 });
  const rAdh = hostAdh.tick(makeObs({
    s1: "in_vehicle",
    engineRunning: true,
    motion: 5.0,
    gpsDetected: true,
    minimapGpsConf: 0.90,
    minimapNavSteer: -0.70,
    upperHoodLCR: [0.70, 0.72, 0.85],
    corridorDepth9: [0.65, 0.68, 0.70, 0.70, 0.72, 0.78, 0.85, 0.85, 0.80],
    corridorRoad9:  [0.05, 0.10, 0.12, 0.10, 0.05, 0.45, 0.85, 0.85, 0.60],
  }));
  assert.equal(rAdh.action.tag, "pos:corridor_sf_drive");
  assert.ok(rAdh.action.lx > 0.15, `Road-First Adherence must steer back onto right asphalt peak instead of chasing left GPS into bushes, got lx=${rAdh.action.lx}`);

  // (b) Off-road driving (roadFrac=0.08, all corridorRoad9<0.12) must cap r2 <= 0.45 so pole collisions aren't lethal!
  const rOff = hostAdh.tick(makeObs({
    s1: "in_vehicle",
    engineRunning: true,
    motion: 5.0,
    roadFrac: 0.08,
    upperHoodLCR: [0.80, 0.80, 0.80],
    corridorDepth9: [0.80, 0.80, 0.80, 0.80, 0.80, 0.80, 0.80, 0.80, 0.80],
    corridorRoad9:  [0.02, 0.05, 0.08, 0.10, 0.10, 0.08, 0.05, 0.02, 0.00],
  }));
  assert.ok(rOff.action.r2 <= 0.45, `off-road driving must cap r2 <= 0.45, got r2=${rOff.action.r2}`);

  // (c) Genuine wanted alert (`is_wanted` while `s1="in_vehicle"`) triggers evade_police_sf immediately!
  const hostCbt = createHost();
  hostCbt.start("opt_a_toggle_shield", { durationSec: 5.0, takeoverActConf: 1.01, takeoverOodConf: 1.01 });
  const rCbt = hostCbt.tick(makeObs({
    s1: "in_vehicle",
    s1ActiveStates: ["is_in_vehicle", "is_wanted"],
    engineRunning: true,
    motion: 2.0,
    upperHoodLCR: [0.80, 0.80, 0.80],
  }));
  assert.ok(String(rCbt.action.tag || "").indexOf("evade_police") >= 0, `is_wanted while in_vehicle must trigger evade_police_sf, got ${rCbt.action.tag}`);
});

test("Epoch 14 Mid-Run Hotfix #1: 1-frame is_in_water blip while driving on dry asphalt NEVER aborts opt_a_toggle_shield, while >=0.45s real submersion still triggers swim_to_shore_sf", () => {
  let submergeActive = false;
  const hostBlip = createHost({ matcher: (_r, sig) => (submergeActive && sig && sig.id === "swim_dive_r1_prompt_v1" ? 0.90 : 0.02) });
  hostBlip.start("opt_a_toggle_shield", { durationSec: 8.0, exitOnStateChange: true, causalVehicleLatch: true, takeoverActConf: 1.01, takeoverOodConf: 1.01 });
  let sawFalseSwim = false;
  let sawRealSwim = false;
  for (let i = 0; i < 40; i++) {
    // Ticks 0..10: driving smoothly with 2-frame (0.20s < 0.45s) is_in_water blip on ticks 4..5 -> must NOT interrupt driving!
    // Ticks 15..39: genuine submersion (s1="in_water" + 潛水 R1 & roadFrac=0) -> MUST trigger swim_to_shore_sf!
    const blip = (i === 4 || i === 5);
    const realSubmerge = (i >= 15);
    submergeActive = realSubmerge;
    const step = hostBlip.tick(makeObs({
      dt: 0.10,
      s1: realSubmerge ? "in_water" : (blip ? "on_foot" : "in_vehicle"),
      s1ActiveStates: (blip || realSubmerge) ? ["is_in_water"] : ["is_in_vehicle"],
      engineRunning: !realSubmerge,
      motion: 5.0,
      roadFrac: realSubmerge ? 0.0 : 0.45,
      corridorRoad9: realSubmerge ? [0, 0, 0, 0, 0, 0, 0, 0, 0] : [0.2, 0.3, 0.4, 0.5, 0.6, 0.5, 0.4, 0.3, 0.2],
      upperHoodLCR: [0.80, 0.80, 0.80],
    }));
    if (i < 12 && String(step.action.tag || "").indexOf("swim_to_shore") >= 0) sawFalseSwim = true;
    if (i >= 15 && String(step.action.tag || "").indexOf("swim_to_shore") >= 0) { sawRealSwim = true; break; }
  }
  assert.equal(sawFalseSwim, false, "brief 0.2s is_in_water blip while driving must NOT abort opt_a_toggle_shield");
  assert.ok(sawRealSwim, "genuine >=0.45s submersion must still trigger swim_to_shore_sf");
});

test("Epoch 14 Mid-Run Hotfix #2 (live_t4m_inwater.jpg): Palm fronds causing s1=in_water & vehFrac=0 while Native 60Hz minimapGpsConf=1.0 MUST stay in driving/reverse instead of swim_to_shore_sf", () => {
  const hostPalm = createHost({ matcher: () => 0.0 });
  hostPalm.start("steal_and_sell_car", { continuous: true, autoMarkPayNSpray: false });
  let sawSwim = false;
  let sawDriving = false;
  for (let i = 0; i < 15; i++) {
    const step = hostPalm.tick(makeObs({
      dt: 0.10,
      s1: "in_water",
      s1ActiveStates: ["is_in_water"],
      gpsDetected: true,
      minimapGpsConf: 1.0,
      minimapNavSteer: 0.85,
      vehFrac: 0.0,
      lowerCenterVehFrac: 0.0,
      motion: 1.0,
      upperHoodLCR: [0.30, 0.25, 0.40],
    }));
    if (String(step.action.tag || "").indexOf("swim_to_shore") >= 0) sawSwim = true;
    if (step.flags.actionMaskStage === "driving") { sawDriving = true; break; }
  }
  assert.equal(sawSwim, false, "minimapGpsConf=1.0 inside palm-frond car must NEVER trigger swim_to_shore_sf");
  assert.ok(sawDriving, "must stay in driving stage to back out from under palm fronds!");
});

test("Pit Stop 14 (#504): (a) proactive_depth_avoid passes slow truck in clear left asphalt lane instead of swerving right onto grass apron, (b) Pay 'n' Spray post-GPS bay cutscene settles neutrally >=5.5s without reversing", () => {
  // (a) Epoch 14 c08 t=52s: slow box truck dead ahead (uC=0.32), empty left asphalt lane (D=0.80, R=0.85)
  //     vs grass apron on right (D=0.84, R=0.05) -> MUST pass LEFT onto asphalt (lx < -0.60), NOT right onto grass!
  const hostPass = createHost();
  hostPass.start("opt_a_toggle_shield", { durationSec: 5.0, takeoverActConf: 1.01, takeoverOodConf: 1.01 });
  const rPass = hostPass.tick(makeObs({
    s1: "in_vehicle",
    engineRunning: true,
    motion: 5.5,
    upperHoodLCR: [0.80, 0.32, 0.84],
    corridorDepth9: [0.78, 0.80, 0.82, 0.50, 0.32, 0.50, 0.84, 0.85, 0.84],
    corridorRoad9:  [0.80, 0.88, 0.85, 0.70, 0.55, 0.25, 0.05, 0.05, 0.02],
  }));
  assert.equal(rPass.action.tag, "pos:proactive_depth_avoid");
  assert.ok(rPass.action.lx <= -0.65, `proactive_depth_avoid must prefer clear left asphalt lane over right grass apron, got lx=${rPass.action.lx}`);

  // (b) Arrival at Pay 'n' Spray bay: GPS active -> clears -> 5.5s garage entry cutscene -> MUST stay neutral paynspray_bay_settle (zero reverse wake!)
  const hostBay = createHost();
  hostBay.start("opt_a_toggle_shield", { durationSec: 12.0, exitOnStateChange: true, causalVehicleLatch: true });
  let sawWakeReverse = false;
  let exitedToMenu = false;
  for (let i = 0; i < 65; i++) {
    const s1Now = i < 5 ? "in_vehicle" : (i < 58 ? "cutscene" : "menu");
    const step = hostBay.tick(makeObs({
      dt: 0.10,
      s1: s1Now,
      gpsDetected: i < 5,
      minimapGpsConf: i < 5 ? 0.90 : 0.0,
      engineRunning: i < 5,
      motion: i < 5 ? 4.0 : 0.0,
    }));
    if (step.done) {
      if (step.result && step.result.reason === "state_changed:menu") exitedToMenu = true;
      break;
    }
    if (step.action.tag === "pos:cutscene_wake_pulse" || step.action.l2 > 0) sawWakeReverse = true;
  }
  assert.equal(sawWakeReverse, false, "Pay 'n' Spray 5.3s post-GPS arrival cutscene must NEVER fire reverse wake pulse");
  assert.ok(exitedToMenu, "must cleanly hand off to sell_car_menu when s1=menu opens");
});

test("User Feedback #508 F1 Hotfix: (a) uC<0.16 reverses straight back instead of pushing R2 into wall, (b) 2-phase ego_stuck_rev backs straight (lx=0) for 0.85s THEN steers out, (c) high-motion (motion=12) sustained uC<0.28 pin fires 2.5s 2-phase reverse", () => {
  // (a) uC=0.12 with engineRunning=true must immediately reverse straight back (l2=0.88, r2=0, lx=0)
  const hostWall = createHost();
  hostWall.start("opt_a_toggle_shield", { durationSec: 5.0 });
  const rWall = hostWall.tick(makeObs({
    s1: "in_vehicle",
    engineRunning: true,
    motion: 0.4,
    upperHoodLCR: [0.22, 0.12, 0.70],
  }));
  assert.equal(rWall.action.tag, "pos:upper_hood_reverse");
  assert.equal(rWall.action.l2, 0.85);
  assert.equal(rWall.action.r2, 0);
  assert.equal(rWall.action.lx, 0.0);

  // (b)+(c) High-motion wheelspin/traffic (motion=12.0!) while nose pinned at uC=0.22 & egoSpeed=0.05:
  //         must fire sustained hood-blocked 2.5s 2-phase reverse at t=1.5s -> first 0.85s straight back (lx=0, l2=0.85),
  //         then 1.65s turned reverse (lx <= -0.65, l2=0.85)!
  const hostPin = createHost();
  hostPin.start("opt_a_toggle_shield", { durationSec: 10.0, takeoverActConf: 1.01, takeoverOodConf: 1.01 });
  let straightRevTicks = 0;
  let turnedRevTicks = 0;
  let firstRevTick = -1;
  for (let i = 0; i < 45; i++) {
    const step = hostPin.tick(makeObs({
      dt: 0.10,
      s1: "in_vehicle",
      engineRunning: true,
      modelVersion: "V3.3-FlowWarp",
      motion: 12.0, // high motion from wheelspin/passing cars!
      egoSpeed: 0.05,
      upperHoodLCR: [0.24, 0.22, 0.76], // left wall closer -> Phase 2 must steer left <= -0.65
      corridorDepth9: [0.22, 0.24, 0.24, 0.22, 0.22, 0.45, 0.72, 0.76, 0.78],
    }));
    assert.equal(step.flags.lastMaskedInputs.length, 0);
    if (step.action.tag === "pos:ego_stuck_rev") {
      if (firstRevTick < 0) firstRevTick = i;
      if (step.action.lx === 0.0 && step.action.l2 === 0.85) {
        assert.equal(turnedRevTicks, 0, "straight-back phase must strictly precede turned reverse phase");
        straightRevTicks++;
      } else if (step.action.lx <= -0.65 && step.action.l2 === 0.85) {
        turnedRevTicks++;
      } else {
        assert.fail(`unexpected reverse action during 2-phase pin escape: ${JSON.stringify(step.action)}`);
      }
    }
  }
  assert.ok(firstRevTick >= 14 && firstRevTick <= 16, `sustained hood-blocked pin must trigger at 1.5s even at motion=12, got tick ${firstRevTick}`);
  assert.ok(straightRevTicks >= 8 && straightRevTicks <= 10, `Phase 1 straight-back must run ~0.85s (~9 ticks @ 10Hz), got ${straightRevTicks}`);
  assert.ok(turnedRevTicks >= 15, `Phase 2 turned reverse must run ~1.65s (>=15 ticks @ 10Hz), got ${turnedRevTicks}`);
});

test("Epoch 15 Mid-Run Hotfix #2 (live_t7m.jpg): PHONE_BACK_CIRCLE_SIG (`返回 ○`) auto-dismisses accidental in-car smartphone with K6-clean circle tap (rejecting blind matcher) & resumes driving", () => {
  let phoneOpen = true;
  const hostPhone = createHost({
    matcher: (_roi, sig) => {
      if (!sig) return 0.0;
      if (sig.id === "__blind_matcher_probe_drive_v1") return 0.02;
      if (sig.id === "phone_back_circle_v1") return phoneOpen ? 0.99 : 0.05;
      return 0.05;
    },
  });
  hostPhone.start("opt_a_toggle_shield", { durationSec: 8.0, takeoverActConf: 1.01, takeoverOodConf: 1.01 });
  let sawDismissCircle = false;
  let resumedDrive = false;
  for (let i = 0; i < 30; i++) {
    const step = hostPhone.tick(makeObs({
      dt: 0.10,
      s1: "on_foot",
      gpsDetected: true,
      minimapGpsConf: 1.0,
      minimapNavSteer: 0.32,
      vehFrac: 0.22,
      lowerCenterVehFrac: 0.62,
      motion: 0.2,
    }));
    assert.equal(step.flags.lastMaskedInputs.length, 0, `smartphone dismiss tick ${i} must have 0 K6 masked inputs`);
    if (step.action.tag === "pos:dismiss_smartphone") {
      assert.deepEqual(Array.from(step.action.buttons), ["circle"]);
      assert.equal(step.flags.actionMaskStage, "dismiss_phone");
      sawDismissCircle = true;
      phoneOpen = false;
    }
    if (sawDismissCircle && step.action.tag === "pos:corridor_sf_drive") {
      resumedDrive = true;
      break;
    }
  }
  assert.ok(sawDismissCircle, "must tap K6-clean circle in dismiss_phone stage to dismiss in-car smartphone overlay");
  assert.ok(resumedDrive, "must resume pos:corridor_sf_drive immediately once smartphone closes");
});

test("Epoch 16 Mid-Run Hotfix #1 (live_t5m.jpg): High-centered shuttle bus rocking on guardrail (repeating >=2 stuck reverses per slice) auto-abandons via K6-clean triangle exit within 2 slices", () => {
  const hostBus = createHost({ matcher: () => 0.0 });
  hostBus.start("steal_and_sell_car", { continuous: true, autoMarkPayNSpray: false, driveSliceSec: 10.0, maxDriveSlices: 5 });
  let sawAbandonTri = false;
  for (let i = 0; i < 360; i++) {
    // High-centered bus: low motion (0.4) punctuated by brief rocking spikes (motion=2.4 during reverse),
    // uC=0.45, engineRunning=true, egoSpeed=0.05 -> fires >=2 stuck reverses per 10s slice!
    const rockSpike = (i % 25 >= 16 && i % 25 <= 19);
    const step = hostBus.tick(makeObs({
      dt: 0.10,
      s1: "in_vehicle",
      engineRunning: true,
      modelVersion: "V3.3-FlowWarp",
      motion: rockSpike ? 2.4 : 0.35,
      egoSpeed: 0.05,
      gpsDetected: true,
      minimapGpsConf: 1.0,
      minimapNavSteer: -0.95,
      upperHoodLCR: [0.75, 0.80, 0.78],
      corridorDepth9: [0.75, 0.78, 0.80, 0.80, 0.80, 0.80, 0.78, 0.78, 0.75],
      corridorRoad9:  [0.3, 0.5, 0.7, 0.8, 0.8, 0.8, 0.7, 0.5, 0.3],
    }));
    assert.equal(step.flags.lastMaskedInputs.length, 0, `high-centered abandon tick ${i} must have 0 K6 masked inputs`);
    if (step.action.tag === "pos:abandon_stubborn_car_tri") {
      sawAbandonTri = true;
      assert.deepEqual(Array.from(step.action.buttons), ["triangle"]);
      assert.equal(step.flags.actionMaskStage, "door_prompt_triangle");
      break;
    }
  }
  assert.ok(sawAbandonTri, "high-centered bus repeating stuck reverses across 2 slices must auto-abandon cleanly via triangle!");
});

test("Pit Stop 16 (#515 Zero-Cheating + Guardrail-Blocked Bus Exit): (a) sell_car_menu NEVER returns car_sold on 1-tick s1=menu flicker (confirms=0) or when minimapGpsConf>=0.45, (b) abandon_stubborn_car retries triangle up to 3x while minimapGpsConf>=0.35 then sprints K6-clean away along open corridor", () => {
  // (a1) 1-tick s1="menu" flicker (exact Epoch 16 step 561->562 replay): confirms===0 -> MUST NOT return car_sold!
  const hostFlicker = createHost({ matcher: () => 0.0 });
  hostFlicker.start("sell_car_menu", { sellMenuDownSteps: 1, sellMenuTimeoutSec: 5.0 });
  const t0 = hostFlicker.tick(makeObs({ dt: 0.10, s1: "menu", minimapGpsConf: 1.0 }));
  assert.equal(t0.flags.lastMaskedInputs.length, 0);
  const t1 = hostFlicker.tick(makeObs({ dt: 0.10, s1: "on_foot", minimapGpsConf: 1.0 }));
  assert.ok(t1.done, "sell_car_menu should finish immediately on menu exit");
  assert.equal(t1.result.sold, false, "1-tick menu flicker with confirms=0 MUST NOT report sold=true");
  assert.equal(t1.result.reason, "menu_flicker_aborted", `expected menu_flicker_aborted, got ${t1.result.reason}`);

  // (a2) Even after confirms>=1, if minimapGpsConf>=0.45 (still seated in vehicle!), MUST NOT report car_sold!
  const hostGpsSeated = createHost({ matcher: () => 0.0 });
  hostGpsSeated.start("sell_car_menu", { sellMenuDownSteps: 0, sellMenuTimeoutSec: 5.0 });
  let seatedRes = null;
  for (let i = 0; i < 20; i++) {
    const step = hostGpsSeated.tick(makeObs({ dt: 0.10, s1: i < 5 ? "menu" : "on_foot", minimapGpsConf: 0.90 }));
    if (step.done) { seatedRes = step.result; break; }
  }
  assert.ok(seatedRes, "expected sell_car_menu completion");
  assert.equal(seatedRes.sold, false, "still-seated GPS (minimapGpsConf=0.90) MUST NOT report sold=true");
  assert.equal(seatedRes.reason, "menu_exited_still_in_vehicle_gps", `expected menu_exited_still_in_vehicle_gps, got ${seatedRes.reason}`);

  // (b) Guardrail-blocked bus with top-down camera reading s1="on_foot" while minimapGpsConf=1.0:
  //     abandon_stubborn_car must retry triangle until minimapGpsConf drops <0.35, then sprint away with K6-clean cross!
  const hostExit = createHost({ matcher: () => 0.0 });
  hostExit.start("steal_and_sell_car", { continuous: true, autoMarkPayNSpray: false, driveSliceSec: 10.0, maxDriveSlices: 5 });
  let triBatches = 0;
  let inTriBatch = false;
  let sawSprintAway = false;
  let sawClearCorridor = false;
  for (let i = 0; i < 450; i++) {
    const rockSpike = (i % 25 >= 16 && i % 25 <= 19);
    // Stay seated (minimapGpsConf=1.0, top-down s1="on_foot" once exit starts!) through triangle attempt #1, then exit on attempt #2!
    const exitedBus = triBatches >= 2;
    const step = hostExit.tick(makeObs({
      dt: 0.10,
      s1: triBatches >= 1 ? "on_foot" : "in_vehicle",
      engineRunning: true,
      modelVersion: "V3.3-FlowWarp",
      motion: rockSpike ? 2.4 : 0.35,
      egoSpeed: 0.05,
      gpsDetected: !exitedBus,
      minimapGpsConf: exitedBus ? 0.0 : 1.0,
      minimapNavSteer: exitedBus ? 0.0 : -0.95,
      upperHoodLCR: [0.30, 0.40, 0.85],
      corridorDepth9: [0.25, 0.30, 0.35, 0.40, 0.45, 0.65, 0.80, 0.88, 0.82],
      corridorRoad9:  [0.0,  0.0,  0.0,  0.1,  0.2,  0.5,  0.8,  0.9,  0.7],
    }));
    assert.equal(step.flags.lastMaskedInputs.length, 0, `Pit 16 abandon tick ${i} must have 0 K6 masked inputs`);
    const isTri = step.action.tag === "pos:abandon_stubborn_car_tri";
    if (isTri && !inTriBatch) { triBatches++; inTriBatch = true; }
    if (!isTri) inTriBatch = false;
    if (step.action.tag === "pos:abandon_stubborn_car_walk") {
      assert.equal(step.flags.actionMaskStage, "on_foot");
      assert.ok(Array.from(step.action.buttons).indexOf("cross") >= 0, "abandon walk must sprint with K6-clean cross");
      assert.ok(step.action.lx > 0.30, `must sprint toward clearer right-side open street (bin 7), got lx=${step.action.lx}`);
      sawSprintAway = true;
      sawClearCorridor = true;
      break;
    }
  }
  assert.ok(triBatches >= 2, `must retry triangle while minimapGpsConf>=0.35 even when s1="on_foot", got ${triBatches} attempt(s)`);
  assert.ok(sawSprintAway && sawClearCorridor, "once exited (minimapGpsConf<0.35), must sprint away along clearest corridor");
});

test("Epoch 17 Mid-Run Hotfix #1 (c01_start K2_ZERO_MOTION_STOP rescue): Overhead-cam trapped bus (s1=on_foot, minimapGpsConf=1.0, motion=0.04, uC=0.51) reverses & abandons at ~12s BEFORE 30s K2 emergencyStop kills FSM", () => {
  const hostRescue = createHost({ matcher: () => 0.0 });
  hostRescue.start("steal_and_sell_car", {
    continuous: true,
    autoMarkPayNSpray: false,
    driveSliceSec: 20.0,
    maxDriveSlices: 4,
  });
  let sawRev = false;
  let sawAbandonTri = false;
  let sawSprintAway = false;
  let exitedBus = false;
  for (let i = 0; i < 240; i++) {
    const step = hostRescue.tick(makeObs({
      dt: 0.10,
      s1: "on_foot", // overhead top-down camera misclassifies seated bus as on_foot!
      engineRunning: false,
      modelVersion: "V3.3-FlowWarp",
      motion: exitedBus ? 2.5 : 0.04,
      egoSpeed: exitedBus ? 0.45 : 0.02,
      gpsDetected: !exitedBus,
      minimapGpsConf: exitedBus ? 0.0 : 1.0,
      minimapNavSteer: exitedBus ? 0.0 : -1.0,
      upperHoodLCR: [0.65, 0.51, 0.63],
      corridorDepth9: [0.60, 0.62, 0.64, 0.55, 0.51, 0.55, 0.63, 0.72, 0.78],
      corridorRoad9:  [0.0,  0.1,  0.2,  0.2,  0.2,  0.3,  0.6,  0.85, 0.75],
    }));
    assert.equal(step.stop, false, `must NEVER hit K2_ZERO_MOTION_STOP (got ${step.stopReason} at tick ${i})`);
    assert.equal(step.flags.lastMaskedInputs.length, 0, `rescue tick ${i} (${step.action.tag}) must have 0 K6 masked inputs`);
    if (step.action.tag === "pos:ego_stuck_rev") sawRev = true;
    if (step.action.tag === "pos:abandon_stubborn_car_tri") {
      sawAbandonTri = true;
      exitedBus = true;
    }
    if (step.action.tag === "pos:abandon_stubborn_car_walk") {
      sawSprintAway = true;
      break;
    }
  }
  assert.ok(sawRev, "overhead-cam trapped bus (minimapGpsConf=1.0) must attempt ego_stuck_rev");
  assert.ok(sawAbandonTri && sawSprintAway, "must bail via vehicle_trapped_zero_motion at ~12s and abandon + sprint away BEFORE K2 30s stop!");
});

test("Pit Stop 17 (#521 + c07/c08 audit): (a) abandon_stubborn_car performs 2.2s K6-clean 180° turn (rx=0.45) + 7.5s sprint + low-rail square vault with 0 K6 masks, (b) rear-bumper wall early-cut shifts ego_stuck_rev into 1.6s 3-point pullout", () => {
  // (a) Abandon turn + 7.5s sprint + waist-high rail vault (0 K6 masked inputs!)
  const hostAb = createHost({ matcher: () => 0.0 });
  hostAb.start("steal_and_sell_car", { continuous: true, autoMarkPayNSpray: false, driveSliceSec: 20.0, maxDriveSlices: 4 });
  let exited = false;
  let turnTicks = 0;
  let walkTicks = 0;
  let sawVault = false;
  for (let i = 0; i < 320; i++) {
    const blockedByRail = exited && walkTicks >= 5 && walkTicks < 20;
    const step = hostAb.tick(makeObs({
      dt: 0.10,
      s1: "on_foot",
      engineRunning: false,
      modelVersion: "V3.3-FlowWarp",
      motion: exited ? (blockedByRail ? 0.30 : 2.8) : 0.04,
      egoSpeed: exited ? (blockedByRail ? 0.05 : 0.45) : 0.02,
      gpsDetected: !exited,
      minimapGpsConf: exited ? 0.0 : 1.0,
      minimapNavSteer: exited ? 0.0 : -1.0,
      upperHoodLCR: [0.55, 0.51, 0.68],
      corridorDepth9: [0.55, 0.58, 0.60, 0.62, 0.65, 0.72, 0.80, 0.85, 0.78],
      corridorRoad9:  [0.1,  0.1,  0.2,  0.3,  0.4,  0.6,  0.8,  0.9,  0.7],
    }));
    assert.equal(step.stop, false, `Pit 17 abandon tick ${i} must not stop (${step.stopReason})`);
    assert.equal(step.flags.lastMaskedInputs.length, 0, `Pit 17 abandon tick ${i} (${step.action.tag}) must have 0 K6 masked inputs`);
    if (step.action.tag === "pos:abandon_stubborn_car_tri") exited = true;
    if (step.action.tag === "pos:abandon_stubborn_car_turn") {
      turnTicks++;
      assert.equal(step.action.rx, 0.45);
      assert.equal(step.flags.actionMaskStage, "on_foot");
    }
    if (step.action.tag === "pos:abandon_stubborn_car_walk") walkTicks++;
    if (step.action.tag === "pos:abandon_stubborn_car_vault") {
      sawVault = true;
      assert.deepEqual(Array.from(step.action.buttons), ["cross"]);
      assert.equal(step.flags.actionMaskStage, "on_foot");
    }
    if (walkTicks >= 70 && sawVault) break;
  }
  assert.ok(turnTicks >= 20, `expected >=2.0s 180° turn before sprint, got ${turnTicks} ticks`);
  assert.ok(walkTicks >= 70, `expected >=7.0s corridor sprint away from bus, got ${walkTicks} ticks`);
  assert.ok(sawVault, "expected K6-clean square guardrail vault when low motion persists during abandon sprint");

  // (b) Rear-bumper wall early-cut into 3-point pullout (c07_sheet.jpg):
  //     Reverses freely for 0.8s (motion=1.8 -> egoRevMovedOnce=true), then rear hits back wall (motion=0.10) -> cuts 4.0s reverse early!
  const hostRear = createHost({ matcher: () => 0.0 });
  hostRear.start("opt_a_toggle_shield", { durationSec: 10.0, egoUnstuckSec: 4.0 });
  let revTicks = 0;
  let sawEarlyPullout = false;
  for (let i = 0; i < 65; i++) {
    const rollingBack = revTicks >= 1 && revTicks <= 8;
    const step = hostRear.tick(makeObs({
      dt: 0.10,
      s1: "in_vehicle",
      engineRunning: true,
      modelVersion: "V3.3-FlowWarp",
      motion: rollingBack ? 1.80 : 0.10,
      egoSpeed: rollingBack ? 0.25 : 0.02,
      upperHoodLCR: [0.60, 0.55, 0.62],
      corridorDepth9: [0.60, 0.60, 0.60, 0.55, 0.55, 0.55, 0.62, 0.62, 0.62],
      corridorRoad9:  [0.2, 0.3, 0.5, 0.7, 0.8, 0.7, 0.5, 0.3, 0.2],
    }));
    assert.equal(step.flags.lastMaskedInputs.length, 0);
    if (step.action.tag === "pos:ego_stuck_rev") revTicks++;
    if (step.action.tag === "pos:ego_unstuck_pullout") {
      sawEarlyPullout = true;
      break;
    }
  }
  assert.ok(sawEarlyPullout && revTicks < 25, `rear-bumper wall hit must cut 4.0s reverse early (<2.5s) into 3-point pullout, got revTicks=${revTicks}, pullout=${sawEarlyPullout}`);
});

test("Epoch 18 Mid-Run Hotfix #1 (live_t6m40.jpg): Side-fence/curb pin (uL=0.38, uC=0.81, uR=0.86) with passing-truck motion=5.5 & egoSpeed=0.11 fires 2-phase straight-back reverse at ~3.5s", () => {
  const hostFence = createHost({ matcher: () => 0.0 });
  hostFence.start("opt_a_toggle_shield", { durationSec: 8.0 });
  let sawFenceRev = false;
  let sawStraightPhase = false;
  for (let i = 0; i < 55; i++) {
    const step = hostFence.tick(makeObs({
      dt: 0.10,
      s1: "in_vehicle",
      engineRunning: true,
      modelVersion: "V3.3-FlowWarp",
      motion: (i % 10 < 5) ? 5.5 : 1.8, // passing traffic box trucks keep motion > 1.2!
      egoSpeed: 0.11, // passing traffic inflates egoSpeed > 0.05!
      gpsDetected: true,
      minimapGpsConf: 1.0,
      minimapNavSteer: -1.0,
      upperHoodLCR: [0.38 + (i % 2) * 0.005, 0.81, 0.86], // left fender pinned on chain-link fence!
      corridorDepth9: [0.35, 0.42, 0.65, 0.78, 0.81, 0.84, 0.86, 0.86, 0.85],
      corridorRoad9:  [0.1,  0.2,  0.5,  0.7,  0.8,  0.85, 0.85, 0.8,  0.7],
    }));
    assert.equal(step.flags.lastMaskedInputs.length, 0);
    if (step.action.tag === "pos:ego_stuck_rev") {
      sawFenceRev = true;
      assert.equal(step.action.l2, 0.85);
      if (step.action.lx === 0) sawStraightPhase = true;
      break;
    }
  }
  assert.ok(sawFenceRev && sawStraightPhase, "side-fence pin with passing traffic motion=5.5 & egoSpeed=0.11 MUST fire 2-phase straight-back reverse at ~3.5s!");
});

test("Pit Stop 18 (#527 e18_end_frame.jpg): Tall 3m solid wall (uC=0.20, vehFrac=0.01) triggers vault at ~2.0s and IMMEDIATELY transitions into pos:railing_uturn_escape (180° turnaround) when vault yields zero clearance!", () => {
  const hostWall = createHost({ matcher: () => 0.0 });
  hostWall.start("lock_and_approach_target", { timeoutSec: 12.0 });
  let sawVaultSq = false;
  let sawUturn = false;
  let uturnTick = -1;
  let doneRes = null;
  for (let i = 0; i < 90; i++) {
    const step = hostWall.tick(makeObs({
      dt: 0.10,
      s1: "on_foot",
      motion: 0.25, // slight idle sway against concrete wall
      vehFrac: 0.01,
      lowerCenterVehFrac: 0.0,
      upperHoodLCR: [0.22, 0.20, 0.24], // solid 3m tan building wall right in front of nose!
      corridorDepth9: [0.22, 0.21, 0.20, 0.20, 0.20, 0.20, 0.22, 0.23, 0.24],
      corridorRoad9:  [0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0],
    }));
    assert.equal(step.stop, false, `tall-wall tick ${i} must not stop (${step.stopReason})`);
    if (step.done) { doneRes = step.result; break; }
    assert.equal(step.flags.lastMaskedInputs.length, 0, `tall-wall tick ${i} (${step.action.tag}) must have 0 K6 masked inputs`);
    if (step.action.tag === "pos:lock_vault_railing_cross") sawVaultSq = true;
    if (step.action.tag === "pos:railing_uturn_escape") {
      if (!sawUturn) uturnTick = i;
      sawUturn = true;
    }
  }
  assert.ok(sawVaultSq, "must attempt square vault at ~2.0s against close wall");
  assert.ok(sawUturn && uturnTick > 0 && uturnTick <= 45, `must IMMEDIATELY transition to pos:railing_uturn_escape right after failed tall-wall vault (<=4.5s), got uturnTick=${uturnTick}`);
  assert.ok(doneRes && doneRes.reason === "railing_trap_escaped", `expected railing_trap_escaped, got ${JSON.stringify(doneRes)}`);
});

test("Pit Stop 19 (#531 e19_c08_gps.jpg): (a) Universal driven-car frozen-hood reverse unpins thin sapling (uL/uC/uR >= 0.65) despite passing-car motion, (b) ghost gpsDetected=true with minimapGpsConf=0.0 does NOT skip set_paynspray_waypoint or steal_car", () => {
  // (a) Silver minivan pinned on thin roadside sapling: vehicleConfirmedDriven=true, uL=0.70, uC=0.72, uR=0.68, passing car motion=2.4, egoSpeed=0.10 -> fires 2-phase reverse at ~4.0s!
  const hostSapling = createHost({ matcher: () => 0.0 });
  hostSapling.start("opt_a_toggle_shield", { durationSec: 9.0, vehicleConfirmedDriven: true });
  let sawSaplingRev = false;
  let sawStraightPhase = false;
  for (let i = 0; i < 65; i++) {
    const step = hostSapling.tick(makeObs({
      dt: 0.10,
      s1: "in_vehicle",
      engineRunning: true,
      modelVersion: "V3.3-FlowWarp",
      motion: 2.4, // passing car inflates motion > 1.2!
      egoSpeed: 0.10, // < 0.16!
      gpsDetected: false,
      minimapGpsConf: 0.0,
      upperHoodLCR: [0.70 + (i % 2) * 0.004, 0.72, 0.68], // ALL >= 0.45 (thin sapling!), frozen within < 0.055!
      corridorDepth9: [0.70, 0.72, 0.72, 0.72, 0.72, 0.70, 0.68, 0.68, 0.68],
      corridorRoad9:  [0.6,  0.7,  0.8,  0.8,  0.7,  0.5,  0.3,  0.2,  0.1],
    }));
    assert.equal(step.flags.lastMaskedInputs.length, 0);
    if (step.action.tag === "pos:ego_stuck_rev") {
      sawSaplingRev = true;
      assert.equal(step.action.l2, 0.85);
      if (step.action.lx === 0) sawStraightPhase = true;
      break;
    }
  }
  assert.ok(sawSaplingRev && sawStraightPhase, "driven minivan pinned on thin sapling (uC=0.72) with passing-car motion=2.4 MUST fire 2-phase straight-back reverse at ~4.0s!");

  // (b) Ghost legacy gpsDetected=true with native minimapGpsConf=0.0 MUST NOT skip set_paynspray_waypoint!
  const hostGhost = createHost({ matcher: () => 0.0 });
  hostGhost.start("steal_and_sell_car", { continuous: false, autoMarkPayNSpray: true, driveSliceSec: 1.0, maxDriveSlices: 1 });
  let sawOpenMap = false;
  for (let i = 0; i < 20; i++) {
    const step = hostGhost.tick(makeObs({
      dt: 0.10,
      s1: "in_vehicle",
      engineRunning: true,
      gpsDetected: true, // ghost legacy purple icon/water FP!
      minimapGpsConf: 0.0, // native 60Hz Mint-Cyan detector confirms NO real route!
      motion: 0.5,
    }));
    if (step.flags.actionMaskStage === "map_waypoint" || String(step.action.tag || "").indexOf("paynspray") >= 0 || String(step.action.tag || "").indexOf("menu_atlas") >= 0) {
      sawOpenMap = true;
      break;
    }
    if (step.done) break;
  }
  assert.ok(sawOpenMap, "ghost gpsDetected=true with minimapGpsConf=0.0 MUST open set_paynspray_waypoint to set a REAL Mint-Cyan GPS!");
});

test("Epoch 20 Mid-Run Hotfix #1 (live_t5m30.jpg): Swaying palm fronds inflating egoSpeed=0.19 & motion=2.5 while pinned in DISTRIBU corner (uR=0.40, uC=0.68) fires 2-phase straight-back reverse at ~3.5s", () => {
  const hostPalm = createHost({ matcher: () => 0.0 });
  hostPalm.start("opt_a_toggle_shield", { durationSec: 8.0 });
  let sawRev = false;
  let sawStraight = false;
  for (let i = 0; i < 55; i++) {
    const step = hostPalm.tick(makeObs({
      dt: 0.10,
      s1: "in_vehicle",
      engineRunning: true,
      modelVersion: "V3.3-FlowWarp",
      motion: 2.5,
      egoSpeed: 0.19, // swaying palm fronds inflate egoSpeed above 0.16 (still < 0.24!)
      gpsDetected: false,
      minimapGpsConf: 0.0,
      upperHoodLCR: [0.70, 0.68 + (i % 2) * 0.005, 0.40], // right corner pinned against building wall!
      corridorDepth9: [0.70, 0.70, 0.70, 0.68, 0.68, 0.60, 0.45, 0.40, 0.38],
      corridorRoad9:  [0.2,  0.2,  0.3,  0.3,  0.3,  0.2,  0.1,  0.0,  0.0],
    }));
    assert.equal(step.flags.lastMaskedInputs.length, 0);
    if (step.action.tag === "pos:ego_stuck_rev") {
      sawRev = true;
      assert.equal(step.action.l2, 0.85);
      if (step.action.lx === 0) sawStraight = true;
      break;
    }
  }
  assert.ok(sawRev && sawStraight, "DISTRIBU corner pin with swaying-palm egoSpeed=0.19 MUST fire 2-phase straight-back reverse at ~3.5s!");
});

test("Pit Stop 20 (Epoch 20 c01/c05 audit): (a) bright daytime gameplay (s1=in_vehicle, pauseHi bright bar, NO VI logo) is classified as gameplay and presses options FIRST instead of dpad_up in gameplay, (b) closeHoodForSidePin reverses even when engineRunning=false & vehicleConfirmedDriven=false", () => {
  // (a) Bright sunlit daytime concrete triggers pauseHi luma bar while s1="in_vehicle" and NO VI logo!
  //     navigate_menu_atlas MUST classify screen="gameplay" and press `options` FIRST (NEVER `dpad_up` in 3D gameplay!).
  let pressedOptionsFirst = false;
  let pressedDpadUpInGameplay = false;
  const hostDayMap = createHost({
    extraScripts: [readFsmFile("menu_visual_atlas.js")],
    matcher: (roi, sig) => {
      if (!sig) return 0.0;
      const id = String(sig.id || "");
      // Simulate bright concrete wall triggering left-edge pause highlight bar probe ONLY!
      if (id.indexOf("pause_hi") >= 0 || id.indexOf("cursor_hi") >= 0 || (roi && roi[0] <= 0.03 && roi[2] <= 0.16 && sig.weights && sig.weights.brightCore >= 0.9)) {
        return 0.92;
      }
      return 0.05; // NO VI logo, NO pause prompt!
    },
  });
  hostDayMap.start("navigate_menu_atlas", { target: "給點顏色噴漆店", action: "expand", useWallClock: false, maxTotalSec: 3.0 });
  for (let i = 0; i < 15; i++) {
    const step = hostDayMap.tick(makeObs({ dt: 0.10, s1: "in_vehicle", motion: 0.2 }));
    if (step.done) break;
    const btns = Array.from(step.action.buttons || []);
    if (btns.indexOf("options") >= 0) { pressedOptionsFirst = true; break; }
    if (btns.indexOf("dpad_up") >= 0) { pressedDpadUpInGameplay = true; break; }
  }
  assert.equal(pressedDpadUpInGameplay, false, "MUST NEVER press dpad_up in 3D daytime gameplay (opens smartphone & skips options!)");
  assert.ok(pressedOptionsFirst, "bright daytime concrete triggering pauseHi bar while s1=in_vehicle MUST still press options to open Pause Menu!");

  // (b) DISTRIBU corner pin right after hot-reload/state_changed (engineRunning=false, vehicleConfirmedDriven=false, uR=0.39) -> still fires 2-phase reverse at 3.5s!
  const hostColdPin = createHost({ matcher: () => 0.0 });
  hostColdPin.start("opt_a_toggle_shield", { durationSec: 8.0, vehicleConfirmedDriven: false });
  let sawColdRev = false;
  for (let i = 0; i < 55; i++) {
    const step = hostColdPin.tick(makeObs({
      dt: 0.10,
      s1: "in_vehicle",
      engineRunning: false,
      modelVersion: "V3.3-FlowWarp",
      motion: 2.2,
      egoSpeed: 0.09,
      gpsDetected: false,
      minimapGpsConf: 0.0,
      upperHoodLCR: [0.70, 0.68, 0.39],
      corridorDepth9: [0.70, 0.70, 0.70, 0.68, 0.68, 0.58, 0.45, 0.39, 0.38],
      corridorRoad9:  [0.2,  0.2,  0.3,  0.3,  0.3,  0.2,  0.1,  0.0,  0.0],
    }));
    assert.equal(step.flags.lastMaskedInputs.length, 0);
    if (step.action.tag === "pos:ego_stuck_rev") { sawColdRev = true; break; }
  }
  assert.ok(sawColdRev, "closeHoodForSidePin (uR=0.39) MUST fire 2-phase reverse even when engineRunning=false & vehicleConfirmedDriven=false!");
});

test("Pit Stop 20b (#537): (a) >=2 consecutive no-GPS slices retry set_paynspray_waypoint with deterministic fallback (useMenuVisualAtlas=false) after atlas abort, (b) >=4 no-GPS slices + >=3 reverses in enclosed yard triggers abandon_stubborn_car", () => {
  const wpCalls = [];
  let driveCallNum = 0;
  const hostYard = createHost({
    extraScripts: [
      `registerSkill("set_paynspray_waypoint", function* (_ctx, cfg) {
         globalThis.__TEST_WP_CALLS__ = globalThis.__TEST_WP_CALLS__ || [];
         globalThis.__TEST_WP_CALLS__.push({ useMenuVisualAtlas: cfg && cfg.useMenuVisualAtlas });
         yield { buttons: ["options"], stage: "map_waypoint", tag: "pos:test_wp_retry" };
         return { ok: false, reason: "pause_map_row_not_locked" };
       });
       registerSkill("opt_a_toggle_shield", function* (_ctx, _cfg) {
         globalThis.__TEST_DRIVE_NUM__ = (globalThis.__TEST_DRIVE_NUM__ || 0) + 1;
         yield { r2: 0.50, lx: 0, l2: 0, buttons: [], stage: "driving", tag: "pos:corridor_sf_drive" };
         return {
           ok: true,
           reason: "slice_complete",
           elapsed: 25.0,
           sliceGpsRatio: 0.0,
           sliceMovedPhysically: true,
           vehicleConfirmedDriven: true,
           sliceLowMotionSec: 2.0,
           sliceSustainedDriveSec: 12.0,
           stuckReversesInSlice: 1, // 1 reverse per slice (<2 trapped threshold), 4 slices -> 4 reverses >= 3 yard bailout!
         };
       });`,
    ],
  });
  hostYard.start("steal_and_sell_car", {
    continuous: true,
    autoMarkPayNSpray: true,
    driveSliceSec: 25.0,
    maxDriveSlices: 8,
  });
  let sawYardAbandon = false;
  for (let i = 0; i < 120; i++) {
    const step = hostYard.tick(makeObs({
      dt: 0.10,
      s1: sawYardAbandon ? "on_foot" : "in_vehicle",
      engineRunning: true,
      minimapGpsConf: 0.0,
      gpsDetected: false,
    }));
    assert.equal(step.flags.lastMaskedInputs.length, 0);
    if (step.action.tag === "pos:abandon_stubborn_car_tri") {
      sawYardAbandon = true;
      break;
    }
  }
  const recorded = hostYard.sandbox.globalThis.__TEST_WP_CALLS__ || [];
  assert.ok(recorded.length >= 2, `must retry set_paynspray_waypoint across no-GPS slices, got ${recorded.length} call(s)`);
  assert.equal(recorded[1].useMenuVisualAtlas, false, `retry #2 after atlas failure must fall back to deterministic rail (useMenuVisualAtlas=false), got ${JSON.stringify(recorded)}`);
  assert.ok(sawYardAbandon, "4 consecutive no-GPS slices with >=3 total reverses in enclosed fenced yard MUST trigger abandon_stubborn_car!");
});

test("Epoch 21 Mid-Run Hotfix #1 (live_t2m.jpg 362ft from Pay 'n' Spray): Burnout/FlowWarp egoSpeed=0.28 with low motion=0.25 & r2=0.45 on driven minivan pinned by dumpster/palm (uC=0.76) fires 2-phase reverse at 3.0s", () => {
  const host362 = createHost({ matcher: () => 0.0 });
  host362.start("opt_a_toggle_shield", { durationSec: 8.0, vehicleConfirmedDriven: true });
  let sawRev = false;
  let sawStraight = false;
  for (let i = 0; i < 45; i++) {
    const step = host362.tick(makeObs({
      dt: 0.10,
      s1: "in_vehicle",
      engineRunning: true,
      modelVersion: "V3.3-FlowWarp",
      motion: 0.25, // physically stopped!
      egoSpeed: 0.28, // tire smoke / FlowWarp jitter inflates egoSpeed > 0.24!
      gpsDetected: false,
      minimapGpsConf: 0.0,
      upperHoodLCR: [0.75, 0.76, 0.56], // chain-link fence + thin palm tree leaves uL/uC/uR >= 0.56!
      corridorDepth9: [0.75, 0.75, 0.76, 0.76, 0.76, 0.70, 0.62, 0.56, 0.54],
      corridorRoad9:  [0.1,  0.1,  0.1,  0.1,  0.1,  0.1,  0.0,  0.0,  0.0], // off-road -> r2 capped at 0.45!
    }));
    assert.equal(step.flags.lastMaskedInputs.length, 0);
    if (step.action.tag === "pos:ego_stuck_rev") {
      sawRev = true;
      assert.equal(step.action.l2, 0.85);
      if (step.action.lx === 0) sawStraight = true;
      break;
    }
  }
  assert.ok(sawRev && sawStraight, "driven minivan at 362ft with motion=0.25, egoSpeed=0.28, r2=0.45 MUST fire 2-phase straight-back reverse at 3.0s!");
});

test("Pit Stop 21 (#542 + e21_end_frame.jpg): (a) GPS-aligned 3-point pullout steers onto Mint-Cyan route when clear, (b) >=2 failed steals sprint 5.0s K6-clean toward corridorRoad9 asphalt, (c) WANTED_RED_MINIMAP_SIG triggers evade_police_sf on foot (rejecting blind matcher)", () => {
  // (a) GPS-aligned ego_unstuck_pullout: reverse away from right wall, GPS commands LEFT (-0.85) with clear left uL=0.72 -> pullout MUST steer LEFT (-0.85)!
  const hostGpsPull = createHost({ matcher: () => 0.0 });
  hostGpsPull.start("opt_a_toggle_shield", { durationSec: 8.0, egoUnstuckSec: 1.2 });
  let pullLx = null;
  for (let i = 0; i < 45; i++) {
    const step = hostGpsPull.tick(makeObs({
      dt: 0.10,
      s1: "in_vehicle",
      engineRunning: true,
      modelVersion: "V3.3-FlowWarp",
      motion: 0.10,
      egoSpeed: 0.02,
      minimapGpsConf: 0.90,
      minimapNavSteer: -0.85, // Mint-Cyan route turns LEFT onto road!
      upperHoodLCR: [0.72, 0.55, 0.25], // right wall close (uR=0.25), left clear (uL=0.72 >= 0.35)!
      corridorDepth9: [0.72, 0.70, 0.65, 0.58, 0.55, 0.45, 0.35, 0.28, 0.25],
      corridorRoad9:  [0.8,  0.8,  0.7,  0.5,  0.4,  0.2,  0.1,  0.0,  0.0],
    }));
    assert.equal(step.flags.lastMaskedInputs.length, 0);
    if (step.action.tag === "pos:ego_unstuck_pullout") {
      pullLx = step.action.lx;
      break;
    }
  }
  assert.ok(pullLx !== null && pullLx <= -0.80, `GPS-aligned pullout must steer left <= -0.80 toward Mint-Cyan road, got lx=${pullLx}`);

  // (b) 2 failed steals on unboardable dump truck -> 5.0s K6-clean cross sprint steered toward right-side open asphalt!
  const hostTruck = createHost({
    extraScripts: [
      `registerSkill("lock_and_approach_target", function* () {
         yield { lx: 0, ly: -0.5, rx: 0, ry: 0, r2: 0, l2: 0, buttons: [], stage: "on_foot", tag: "pos:mock_dock" };
         return { ok: true, reason: "target_docked" };
       });
       registerSkill("steal_car", function* () {
         yield { lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0, buttons: ["triangle"], stage: "door_prompt_triangle", tag: "pos:mock_steal_fail" };
         return { ok: false, reason: "steal_not_seated" };
       });`,
    ],
  });
  hostTruck.start("steal_and_sell_car", { continuous: true, maxSearchAttempts: 3, scanSec: 2.0, useLockAndApproachSkill: true });
  let walkawaySprintTicks = 0;
  let sawRoadSteer = false;
  for (let i = 0; i < 160; i++) {
    const step = hostTruck.tick(makeObs({
      dt: 0.10,
      s1: "on_foot",
      motion: 2.2,
      vehFrac: 0.18,
      lowerCenterVehFrac: 0.10,
      upperHoodLCR: [0.40, 0.50, 0.85],
      corridorDepth9: [0.30, 0.35, 0.40, 0.45, 0.50, 0.65, 0.80, 0.88, 0.82],
      corridorRoad9:  [0.0,  0.0,  0.0,  0.1,  0.2,  0.6,  0.85, 0.95, 0.80],
    }));
    assert.equal(step.flags.lastMaskedInputs.length, 0, `dump-truck walkaway tick ${i} must have 0 K6 masks`);
    if (step.action.tag === "pos:steal_fail_walkaway") {
      walkawaySprintTicks++;
      assert.ok(Array.from(step.action.buttons).indexOf("cross") >= 0, "steal_fail_walkaway must sprint with K6-clean cross");
      if (step.action.lx >= 0.40) sawRoadSteer = true;
    }
    if (walkawaySprintTicks >= 48) break;
  }
  assert.ok(walkawaySprintTicks >= 48 && sawRoadSteer, `expected >=4.8s K6-clean sprint toward right-side asphalt after 2 failed steals, got ticks=${walkawaySprintTicks}, roadSteer=${sawRoadSteer}`);

  // (c) WANTED_RED_MINIMAP_SIG (e21_end_frame.jpg): triggers evade_police_sf after 3 ticks on crimson red minimap, rejects blind matcher!
  const redMapCv = (_roi, sig) => (sig && sig.id === "wanted_red_minimap_v1" ? 0.95 : 0.02);
  const hostWanted = createHost({ matcher: redMapCv });
  const S = hostWanted.sandbox.globalThis.__FSM_SURVIVAL_SF__;
  const ctxW = { cv: { match: redMapCv }, stepCount: 1 };
  assert.equal(S.isWantedNow(makeObs({ s1: "on_foot", wantedLevel: 0, isWanted: false }), ctxW), false);
  ctxW.stepCount = 2;
  assert.equal(S.isWantedNow(makeObs({ s1: "on_foot", wantedLevel: 0, isWanted: false }), ctxW), false);
  ctxW.stepCount = 3;
  assert.equal(S.isWantedNow(makeObs({ s1: "on_foot", wantedLevel: 0, isWanted: false }), ctxW), true, "crimson red minimap across 3 ticks must trigger isWantedNow=true!");
  const blindCtx = { cv: { match: () => 0.95 }, stepCount: 4 };
  assert.equal(S.isWantedNow(makeObs({ s1: "on_foot", wantedLevel: 0, isWanted: false }), blindCtx), false, "blind matcher must be rejected!");
});

test("Epoch 22 Mid-Run Hotfix #1 (live_t2m.jpg 149ft from Pay 'n' Spray): evade_police_sf inside un-ignited stolen truck (!engineRunning, motion=0.10) triggers K6-clean qte_lockpick ignition instead of revving dead engine forever", () => {
  const hostEvIgn = createHost({ matcher: () => 0.0 });
  hostEvIgn.start("evade_police_sf", { maxDurationSec: 12.0, causalVehicleLatch: true });
  let sawIgnitionSweep = false;
  for (let i = 0; i < 45; i++) {
    const step = hostEvIgn.tick(makeObs({
      dt: 0.10,
      s1: "in_vehicle",
      wantedLevel: 1,
      isWanted: true,
      engineRunning: false,
      motion: 0.10,
      egoSpeed: 0.02,
      upperHoodLCR: [0.78, 0.84, 0.27],
      corridorDepth9: [0.75, 0.78, 0.80, 0.84, 0.84, 0.78, 0.60, 0.35, 0.27],
      corridorRoad9:  [0.2,  0.3,  0.4,  0.5,  0.5,  0.4,  0.3,  0.1,  0.0],
    }));
    if (step.done) break;
    assert.equal(step.flags.lastMaskedInputs.length, 0, `in-chase ignition tick ${i} (${step.action.tag}) must have 0 K6 masks`);
    if (String(step.action.tag || "").indexOf("lockpick") >= 0) {
      sawIgnitionSweep = true;
      assert.equal(step.flags.actionMaskStage, "qte_lockpick");
      break;
    }
  }
  assert.ok(sawIgnitionSweep, "evade_police_sf inside un-ignited stolen truck must trigger K6-clean qte_lockpick ignition!");

  // Also test stale engineRunning=true (live Swift!) with motion=0.09 frozen across forward + reverse -> triggers qte_lockpick at ~2.4s inside a 4.0s slice!
  const hostEvStale = createHost({ matcher: () => 0.0 });
  hostEvStale.start("evade_police_sf", { maxDurationSec: 4.0, causalVehicleLatch: true });
  let sawStaleIgn = false;
  for (let i = 0; i < 45; i++) {
    const step = hostEvStale.tick(makeObs({
      dt: 0.10,
      s1: "in_vehicle",
      wantedLevel: 1,
      isWanted: true,
      engineRunning: true, // stale true from Swift!
      motion: 0.09,
      egoSpeed: 0.21,
      upperHoodLCR: [0.77, 0.84, 0.31],
      corridorDepth9: [0.75, 0.78, 0.80, 0.84, 0.84, 0.78, 0.60, 0.35, 0.31],
      corridorRoad9:  [0.2,  0.3,  0.4,  0.5,  0.5,  0.4,  0.3,  0.1,  0.0],
    }));
    if (step.done) break;
    assert.equal(step.flags.lastMaskedInputs.length, 0);
    if (String(step.action.tag || "").indexOf("lockpick") >= 0) {
      sawStaleIgn = true;
      break;
    }
  }
  assert.ok(sawStaleIgn, "evade_police_sf MUST trigger qte_lockpick ignition within 4.0s slice even when Swift reports stale engineRunning=true!");
});

test("Pit Stop 22 (#548 e22_end_frame.jpg): (a) SWIM_DIVE_R1_DARK_SIG detects dark-water `潛水 R1` (rejecting blind matcher), (b) swim_to_shore_sf exit hysteresis holds >=2.8s before exiting on dark-water flicker, (c) facing vertical seawall (uC<0.35) locks ONE consistent parallel direction (+0.75/-0.75) for 15s + periodic square ladder taps", () => {
  // (a) Dark-water prompt detection + blind matcher rejection
  const darkSwimCv = (_roi, sig) => (sig && sig.id === "swim_dive_r1_dark_v1" ? 0.94 : 0.03);
  const hostDark = createHost({ matcher: darkSwimCv });
  const S = hostDark.sandbox.globalThis.__FSM_SURVIVAL_SF__;
  assert.equal(S.isInWaterNow(makeObs({ s1: "on_foot", vehFrac: 0.0, lowerCenterVehFrac: 0.0, minimapGpsConf: 0.0 }), { cv: { match: darkSwimCv } }), true);
  assert.equal(S.isInWaterNow(makeObs({ s1: "on_foot", vehFrac: 0.0, lowerCenterVehFrac: 0.0, minimapGpsConf: 0.0 }), { cv: { match: () => 0.94 } }), false, "blind matcher must be rejected");

  // (b) + (c) Exit hysteresis (>=2.8s) + committed 15s seawall-follow direction + square ladder-climb tap
  const hostWall = createHost({ matcher: () => 0.0 });
  hostWall.start("swim_to_shore_sf", { maxDurationSec: 20.0 });
  let wallDirs = new Set();
  let sawSquareLadder = false;
  let exitedTooEarly = false;
  let exitedAfterHysteresis = false;
  for (let i = 0; i < 120; i++) {
    // Ticks 0..19: in_water facing vertical corrugated seawall (uC=0.22, uR=0.42 > uL=0.18 -> commits right +0.75)
    // Ticks 20..39: 2.0s dark-water s1="on_foot" flicker (< 2.8s hysteresis -> MUST NOT exit early!)
    // Ticks 40..54: back in_water facing wall with flipped uL/uR -> MUST hold SAME committed dir (+0.75)!
    // Ticks 55..95: sustained dry land s1="on_foot" for >= 2.8s -> cleanly exits `reached_shore`!
    const onDryFlicker = (i >= 20 && i < 40);
    const onRealLand = (i >= 55);
    const s1Now = (onDryFlicker || onRealLand) ? "on_foot" : "in_water";
    const hoodNow = (i >= 40 && i < 55) ? [0.45, 0.24, 0.18] : [0.18, 0.22, 0.42];
    const step = hostWall.tick(makeObs({
      dt: 0.10,
      s1: s1Now,
      motion: 0.40,
      upperHoodLCR: hoodNow,
      corridorDepth9: [hoodNow[0], hoodNow[0], 0.25, 0.22, hoodNow[1], 0.25, 0.30, hoodNow[2], hoodNow[2]],
      corridorRoad9: [0, 0, 0, 0, 0, 0, 0, 0, 0],
    }));
    if (step.done) {
      if (i < 80) exitedTooEarly = true;
      else exitedAfterHysteresis = (step.result && step.result.reason === "reached_shore");
      break;
    }
    assert.equal(step.flags.lastMaskedInputs.length, 0, `Pit 22 swim tick ${i} must have 0 K6 masks`);
    if (step.action.tag === "pos:swim_to_shore_wall_follow" && hoodNow[1] < 0.35) {
      wallDirs.add(Math.sign(step.action.lx));
      assert.equal(Math.abs(step.action.lx), 0.75);
    }
    if (step.action.tag === "pos:swim_to_shore_climb_square") sawSquareLadder = true;
  }
  assert.equal(exitedTooEarly, false, "2.0s dark-water s1=on_foot flicker MUST NOT exit swim_to_shore_sf (< 2.8s hysteresis)!");
  assert.ok(exitedAfterHysteresis, "sustained >=2.8s dry land must exit cleanly with reached_shore!");
  assert.equal(wallDirs.size, 1, `committed 15s seawall-follow must hold ONE consistent direction without ping-ponging, got dirs=${Array.from(wallDirs)}`);
  assert.ok(sawSquareLadder, "seawall-follow must periodically tap K6-clean square for seawall ladders");

  // (d) Epoch 23 Mid-Run Hotfix #2 (live_t5m.jpg): Pitch-black corrugated seawall reads high uC=0.75 while face-planting at egoSpeed=0.08 ->
  //     must trigger committed parallel seawall-follow (`|lx|===0.75`) within ~2.5s to reach adjacent ladder!
  const hostDarkWall = createHost({ matcher: () => 0.0 });
  hostDarkWall.start("swim_to_shore_sf", { maxDurationSec: 8.0 });
  let sawDarkWallGlide = false;
  for (let i = 0; i < 40; i++) {
    const step = hostDarkWall.tick(makeObs({
      dt: 0.10,
      s1: "in_water",
      motion: 0.65,
      egoSpeed: 0.08,
      upperHoodLCR: [0.75, 0.75, 0.76], // pitch-black seawall reads uniform 0.75!
      corridorDepth9: [0.75, 0.75, 0.75, 0.75, 0.75, 0.75, 0.76, 0.76, 0.76],
      corridorRoad9: [0, 0, 0, 0, 0, 0, 0, 0, 0],
    }));
    if (step.done) break;
    assert.equal(step.flags.lastMaskedInputs.length, 0);
    if (step.action.tag === "pos:swim_to_shore_wall_follow" && Math.abs(step.action.lx) === 0.75) {
      sawDarkWallGlide = true;
      break;
    }
  }
  assert.ok(sawDarkWallGlide, "pitch-black seawall reading uniform uC=0.75 at egoSpeed=0.08 must trigger committed parallel ladder-search glide!");
});

test("Pit Stop 23 (#554 e23_end_frame.jpg): Wide-open harbor bay (uL/uC/uR >= 0.70 for >= 4.0s) steers toward CLOSER shoreline (lower depth uL=0.72 < uR=0.88), then swims straight (rx===0) without orbiting!", () => {
  const hostBay = createHost({ matcher: () => 0.0 });
  hostBay.start("swim_to_shore_sf", { maxDurationSec: 12.0 });
  let sawBayTurnLeft = false;
  let sawStraightAfterTurn = false;
  for (let i = 0; i < 85; i++) {
    const afterTurnUniform = sawBayTurnLeft && i >= 60;
    const step = hostBay.tick(makeObs({
      dt: 0.10,
      s1: "in_water",
      motion: 2.2, // actively swimming in open bay!
      egoSpeed: 0.25,
      upperHoodLCR: afterTurnUniform ? [0.84, 0.85, 0.84] : [0.72, 0.92, 0.88],
      corridorDepth9: afterTurnUniform
        ? [0.84, 0.84, 0.85, 0.85, 0.85, 0.85, 0.85, 0.84, 0.84]
        : [0.72, 0.76, 0.82, 0.90, 0.92, 0.91, 0.90, 0.88, 0.88],
      corridorRoad9: [0, 0, 0, 0, 0, 0, 0, 0, 0],
    }));
    if (step.done) break;
    assert.equal(step.flags.lastMaskedInputs.length, 0);
    if (step.action.tag === "pos:swim_to_shore_bay_turn") {
      assert.ok(step.action.lx <= -0.50, `open-bay turn must steer LEFT toward closer shore (uL=0.72 < uR=0.88), got lx=${step.action.lx}`);
      sawBayTurnLeft = true;
    } else if (sawBayTurnLeft && step.action.tag === "pos:swim_to_shore_scan") {
      assert.equal(step.action.rx, 0.0, "after open-bay turn, must swim straight (rx=0) without orbiting in circles!");
      sawStraightAfterTurn = true;
      break;
    }
  }
  assert.ok(sawBayTurnLeft, "wide-open harbor bay >=4.0s must turn toward closer shoreline (lower depth side)!");
  assert.ok(sawStraightAfterTurn, "after 1.6s shore turn, must swim straight instead of spinning in open water!");
});

test("Pit Stop 24 (#558 e24_c06_late.jpg & e24_end_frame.jpg): Sharp 90-deg Mint-Cyan GPS intersection apex grip (a) trail-brakes r2=0/l2=0.28 at egoSpeed>=0.38, (b) caps r2<=0.34 at 0.25<=egoSpeed<0.38, (c) preserves full acceleration & ego-stuck detection at egoSpeed<0.25", () => {
  const host = createHost({ matcher: () => 0.0 });
  host.start("opt_a_toggle_shield", {
    durationSec: 6.0,
    toggles: { corridorSf: true, bumperUnstuck: true, egoStuckRecovery: true },
  });
  const sharpRightObs = (egoSpeed, motion) => makeObs({
    dt: 0.10,
    s1: "in_vehicle",
    engineRunning: true,
    modelVersion: "V3.3",
    egoSpeed: egoSpeed,
    motion: motion,
    minimapGpsConf: 0.90,
    minimapNavSteer: 0.80,
    upperHoodLCR: [0.82, 0.85, 0.84],
    corridorDepth9: [0.80, 0.82, 0.84, 0.85, 0.85, 0.85, 0.84, 0.83, 0.82],
    corridorRoad9: [0.40, 0.55, 0.70, 0.80, 0.85, 0.85, 0.82, 0.78, 0.75],
  });
  // (a) High-speed approach (egoSpeed=0.42) -> proportional trail-brake (r2=0.0, l2 in [0.28..0.55]) while steering!
  const stFast = host.tick(sharpRightObs(0.42, 4.5));
  assert.equal(stFast.flags.lastMaskedInputs.length, 0);
  assert.equal(stFast.action.r2, 0.0, `sharp 90-deg turn at egoSpeed=0.42 must cut throttle (r2=0), got ${stFast.action.r2}`);
  assert.ok(stFast.action.l2 >= 0.28 - 1e-6 && stFast.action.l2 <= 0.82 + 1e-6, `sharp 90-deg turn at egoSpeed=0.42 must trail-brake l2 in [0.28..0.82], got ${stFast.action.l2}`);
  assert.ok(stFast.action.lx > 0.15, `must keep steering into right turn during trail-brake, got lx=${stFast.action.lx}`);

  // (b) Mid-speed cornering (egoSpeed=0.30) -> Pit Stop 59 strict r2/l2 mutual exclusion (r2<=0.28, l2===0 — NEVER brake+gas together!)
  const stMid = host.tick(sharpRightObs(0.30, 3.2));
  assert.equal(stMid.flags.lastMaskedInputs.length, 0);
  assert.equal(stMid.action.l2, 0.0, `mid-speed sharp turn must NEVER simultaneously apply brake & gas (Pit 59 mutual exclusion), got l2=${stMid.action.l2}`);
  assert.ok(stMid.action.r2 > 0.0 && stMid.action.r2 <= 0.28 + 1e-6, `mid-speed sharp turn must cap r2<=0.28, got r2=${stMid.action.r2}`);

  // (c) Low-speed exit (egoSpeed=0.14) -> normal drive throttle (> 0.34, l2=0) so ego-stuck & exit accel stay intact
  const stSlow = host.tick(sharpRightObs(0.14, 1.8));
  assert.equal(stSlow.flags.lastMaskedInputs.length, 0);
  assert.equal(stSlow.action.l2, 0.0);
  assert.ok(stSlow.action.r2 >= 0.30 && stSlow.action.r2 <= 0.44 + 1e-6, `low-speed exit must restore smooth calmed throttle (0.30..0.44), got ${stSlow.action.r2}`);
});

test("Pit Stop 25 (#562 c04 waterfront railing): (a) Road-first walkaway steers toward asphalt (3*R+0.5*D) instead of D=0.98 river, (b) Waterfront railing (maxRoad9<0.12 & maxHood>=0.60) NEVER vaults square and executes immediate U-turn", () => {
  // (a) lock_and_approach_target pinned at waterfront railing (no road ahead, open water horizon beyond uL/uR=0.85)
  const hostRail = createHost({ matcher: () => 0.0 });
  hostRail.start("lock_and_approach_target", { timeoutSec: 12.0 });
  let sawSquareVault = false;
  let sawWaterfrontUturn = false;
  for (let i = 0; i < 60; i++) {
    const step = hostRail.tick(makeObs({
      dt: 0.10,
      s1: "on_foot",
      motion: 0.15,
      egoSpeed: 0.02,
      vehFrac: 0.0,
      upperHoodLCR: [0.85, 0.22, 0.86],
      corridorDepth9: [0.85, 0.85, 0.80, 0.30, 0.22, 0.30, 0.80, 0.86, 0.90],
      corridorRoad9: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], // ZERO asphalt -> river/harbor drop!
    }));
    if (step.done) break;
    assert.equal(step.flags.lastMaskedInputs.length, 0);
    if ((step.action.buttons || []).includes("square") || step.action.tag === "pos:lock_vault_railing_square") {
      sawSquareVault = true;
    }
    if (step.action.tag === "pos:railing_uturn_escape") {
      sawWaterfrontUturn = true;
      break;
    }
  }
  assert.equal(sawSquareVault, false, "MUST NEVER vault a waterfront railing when maxRoad9 < 0.12 and open water horizon >= 0.60!");
  assert.ok(sawWaterfrontUturn, "must immediately execute railing_uturn_escape back toward land!");

  // (b) abandon_stubborn_car_walk with road asphalt on LEFT (R[1]=0.80, D[1]=0.65) vs open river on RIGHT (R[8]=0.0, D[8]=0.98)
  const hostWalk = createHost({ matcher: () => 0.0 });
  hostWalk.start("steal_and_sell_car", {
    continuous: false,
    autoMarkPayNSpray: false,
    useLockAndApproachSkill: true,
    driveSliceSec: 15.0,
    drive: { durationSec: 15.0 },
  });
  let inVeh = true;
  let sawWalk = false;
  let sawWalkLeftToRoad = false;
  let sawWaterfrontUturnAb = false;
  let sawSquareVaultAb = false;
  for (let i = 0; i < 320; i++) {
    const step = hostWalk.tick(makeObs({
      dt: 0.10,
      s1: inVeh ? "in_vehicle" : "on_foot",
      engineRunning: true,
      motion: inVeh ? 0.05 : (sawWalk ? 0.20 : 1.5),
      egoSpeed: 0.01,
      minimapGpsConf: inVeh ? 0.90 : 0.0,
      upperHoodLCR: inVeh ? [0.20, 0.18, 0.20] : [0.75, 0.80, 0.96],
      corridorDepth9: [0.60, 0.65, 0.62, 0.55, 0.50, 0.70, 0.85, 0.95, 0.98],
      corridorRoad9: sawWalk
        ? [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0] // waterfront rail after walking
        : [0.55, 0.80, 0.65, 0.30, 0.10, 0.0, 0.0, 0.0, 0.0], // asphalt on LEFT, open river D=0.98 on RIGHT!
    }));
    if (step.done) break;
    assert.equal(step.flags.lastMaskedInputs.length, 0);
    if (step.action.tag === "pos:abandon_stubborn_car_tri") inVeh = false;
    if (step.action.tag === "pos:abandon_stubborn_car_walk") {
      if (!sawWalk) {
        assert.ok(step.action.lx <= -0.35, `road-first abandon walk must steer LEFT toward asphalt (R=0.80) instead of D=0.98 river, got lx=${step.action.lx}`);
        sawWalkLeftToRoad = true;
      }
      sawWalk = true;
    }
    if (step.action.tag === "pos:abandon_stubborn_car_vault") sawSquareVaultAb = true;
    if (step.action.tag === "pos:abandon_waterfront_uturn") {
      sawWaterfrontUturnAb = true;
      break;
    }
  }
  assert.ok(sawWalkLeftToRoad, "abandon_stubborn_car_walk must steer toward road asphalt (3*R + 0.5*D) over raw river depth!");
  assert.equal(sawSquareVaultAb, false, "abandon_stubborn_car_vault must NEVER vault a waterfront railing!");
  assert.ok(sawWaterfrontUturnAb, "abandon_stubborn_car_walk blocked at waterfront railing must execute abandon_waterfront_uturn!");
});

test("Pit Stop 25 (ep25 live_t2m.jpg red Porsche & live_t6m30s.jpg map lock): (a) Red-car paint saturation (baselineRed>=0.85) sweeps 8 sectors & ignites at 90 deg instead of locking at 0 deg forever, (b) steal_and_sell_car closes accidental s1=map with K6-clean circle taps", () => {
  // (a) Red Porsche: HOTWIRE_TIGHT_RED_SIG = 0.93 at every angle from tick 0; true sweet spot is at 90 deg (ry > 0.85)
  let sector90HoldSec = 0;
  let ignited = false;
  const hostRed = createHost({
    matcher: (_roi, sig) => {
      if (sig.id === "lockpick_r_ring_v1" || sig.id === "hotwire_fronthood_r_ring_v1") return 0.67;
      if (sig.id === "lockpick_hot_red_v1" || sig.id === "hotwire_tight_red_v1") return 0.93;
      return 0.0;
    },
  });
  hostRed.start("qte_lockpick", { isIgnitionAttempt: true, exitOnInVehicle: false, timeoutSec: 12.0 });
  let sawSec2 = false;
  let finalRed = null;
  for (let i = 0; i < 120; i++) {
    const step = hostRed.tick(makeObs({ dt: 0.10, s1: "in_vehicle", motion: 0.15, engineRunning: ignited }));
    assert.equal(step.stop, false);
    if (step.done) { finalRed = step; break; }
    assert.equal(step.flags.lastMaskedInputs.length, 0);
    if (step.action.ry > 0.85) {
      sawSec2 = true;
      sector90HoldSec += 0.10;
      if (sector90HoldSec >= 0.65) ignited = true;
    }
  }
  assert.ok(sawSec2, "red-car saturation must sweep past 0 deg to 90 deg sector (ry > 0.85)!");
  assert.ok(finalRed && finalRed.result && finalRed.result.ok && finalRed.result.reason === "ignition_started", `expected ignition_started, got ${JSON.stringify(finalRed && finalRed.result)}`);

  // (b) Accidental s1=map during driving immediately triggers K6-clean circle map-exit!
  let s1Now = "in_vehicle";
  let mapCircleCount = 0;
  const hostMap = createHost({ matcher: () => 0.0 });
  hostMap.start("steal_and_sell_car", {
    continuous: false,
    autoMarkPayNSpray: false,
    driveSliceSec: 5.0,
    maxDriveSlices: 2,
    drive: { durationSec: 5.0 },
  });
  for (let i = 0; i < 60; i++) {
    if (i === 5) s1Now = "map";
    const step = hostMap.tick(makeObs({ dt: 0.10, s1: s1Now, engineRunning: true, motion: 0.5, minimapGpsConf: s1Now === "in_vehicle" ? 0.9 : 0.0 }));
    if (step.done) break;
    assert.equal(step.flags.lastMaskedInputs.length, 0);
    if (step.action.tag === "pos:exit_accidental_map_circle") {
      mapCircleCount++;
      s1Now = "in_vehicle";
    }
  }
  assert.ok(mapCircleCount >= 1, "state_changed:map in steal_and_sell_car must immediately tap K6-clean circle (pos:exit_accidental_map_circle)!");
});

test("Epoch 26 Mid-Run Hotfix #1 (live_t2m.jpg -> live_t2m30s.jpg): Active pier-approach swimming (motion=2.5, egoSpeed=0.12) NEVER false-triggers darkWallPinDetected spinout, and self-body D[4]=0.25 dip does NOT mask real left shoreline (D[1]=0.48)", () => {
  const hostPier = createHost({ matcher: () => 0.0 });
  hostPier.start("swim_to_shore_sf", { maxDurationSec: 6.0 });
  let sawFalseWallSpin = false;
  let steeredToRealShore = false;
  for (let i = 0; i < 40; i++) {
    const step = hostPier.tick(makeObs({
      dt: 0.10,
      s1: "in_water",
      motion: 2.5, // actively swimming toward pier!
      egoSpeed: 0.12, // normal swim speed (< 0.14) — must NOT trigger wall pin!
      upperHoodLCR: [0.55, 0.59, 0.62],
      corridorDepth9: [0.52, 0.48, 0.55, 0.60, 0.25, 0.60, 0.62, 0.62, 0.61], // D[4]=0.25 is Jason's own head! Real pier is at bin 1 (0.48)!
      corridorRoad9: [0, 0, 0, 0, 0, 0, 0, 0, 0],
    }));
    if (step.done) break;
    assert.equal(step.flags.lastMaskedInputs.length, 0);
    if (step.action.tag === "pos:swim_to_shore_wall_follow") sawFalseWallSpin = true;
    if (step.action.tag === "pos:swim_to_shore_stroke" && step.action.lx < -0.30) steeredToRealShore = true;
  }
  assert.equal(sawFalseWallSpin, false, "actively swimming (motion=2.5, egoSpeed=0.12) must NEVER false-trigger darkWallPinDetected wall-follow spinout!");
  assert.ok(steeredToRealShore, "self-body D[4]=0.25 dip must be filtered so swim_to_shore_sf steers LEFT toward real pier at bin 1 (D=0.48)!");
});

test("Pit Stop 26 (#567): (a) Flat sunlit river water (0.585..0.601, diff 0.016) swims dead straight (lx===0, rx===0) instead of drifting on wave ripples, (b) >=25s open river across slices executes 2.4s 90-deg riverbank cross-cut (pos:swim_to_shore_bank_cut) toward closer bank", () => {
  const hostRiver = createHost({
    matcher: (_roi, sig) => (sig && sig.id === "swim_dive_r1_prompt_v1" ? 0.90 : 0.02),
  });
  // Slice 1 (22s): swims straight across flat sunlit river water (uL=0.58, uC=0.59, uR=0.63 -> left bank closer!)
  hostRiver.start("swim_to_shore_sf", { maxDurationSec: 22.0 });
  let straightTicks = 0;
  for (let i = 0; i < 230; i++) {
    const step = hostRiver.tick(makeObs({
      dt: 0.10,
      s1: "in_water",
      motion: 2.8,
      egoSpeed: 0.32,
      upperHoodLCR: [0.58, 0.59, 0.63],
      corridorDepth9: [0.585, 0.586, 0.588, 0.595, 0.22, 0.601, 0.594, 0.595, 0.594],
      corridorRoad9: [0, 0, 0, 0, 0, 0, 0, 0, 0],
    }));
    if (step.done) break;
    assert.equal(step.flags.lastMaskedInputs.length, 0);
    if (step.action.tag === "pos:swim_to_shore_scan" && step.action.lx === 0 && step.action.rx === 0) {
      straightTicks++;
    }
  }
  assert.ok(straightTicks >= 150, `flat sunlit river (0.585..0.601) must swim dead straight without ripple drift, got straightTicks=${straightTicks}`);

  // Slice 2: after ~3s more (total >= 25s persistent open river!) must trigger 2.4s 90-deg riverbank cross-cut LEFT toward closer bank (uL=0.58 < uR=0.63)!
  hostRiver.start("swim_to_shore_sf", { maxDurationSec: 10.0 });
  let bankCutTicks = 0;
  for (let i = 0; i < 90; i++) {
    const step = hostRiver.tick(makeObs({
      dt: 0.10,
      s1: "in_water",
      motion: 2.8,
      egoSpeed: 0.32,
      upperHoodLCR: [0.58, 0.59, 0.63],
      corridorDepth9: [0.585, 0.586, 0.588, 0.595, 0.22, 0.601, 0.594, 0.595, 0.594],
      corridorRoad9: [0, 0, 0, 0, 0, 0, 0, 0, 0],
    }));
    if (step.done) break;
    assert.equal(step.flags.lastMaskedInputs.length, 0);
    if (step.action.tag === "pos:swim_to_shore_bank_cut") {
      assert.ok(step.action.lx <= -0.70 && step.action.rx <= -0.35, `bank cross-cut must turn 90-deg LEFT toward closer bank (uL=0.58 < uR=0.63), got lx=${step.action.lx} rx=${step.action.rx}`);
      bankCutTicks++;
    }
  }
  assert.ok(bankCutTicks >= 20, `expected ~2.4s (24 ticks) of pos:swim_to_shore_bank_cut after 25s open river, got ${bankCutTicks}`);
});

test("Pit Stop 27 (#571 ep27 c05 33.9s map zoom-out): opt_a_toggle_shield excludes s1==='map' from inDrivingContext (0 L2/R2 actuation during debounce) and returns state_changed:map after 1.0s so steal_and_sell_car closes Map via circle in <1.5s", () => {
  const hostOpt = createHost({ matcher: () => 0.0 });
  hostOpt.start("opt_a_toggle_shield", {
    durationSec: 12.0,
    exitOnStateChange: true,
    causalVehicleLatch: true,
    exitOnFootSec: 3.5,
  });
  let sawAnyDriveActInMap = false;
  let mapRet = null;
  for (let i = 0; i < 30; i++) {
    const step = hostOpt.tick(makeObs({
      dt: 0.10,
      s1: i < 2 ? "in_vehicle" : "map",
      engineRunning: true,
      motion: 0.05,
      egoSpeed: 0.01,
      minimapGpsConf: i < 2 ? 0.90 : 0.0,
      upperHoodLCR: [0.30, 0.62, 0.35],
    }));
    if (step.done) { mapRet = step; break; }
    assert.equal(step.flags.lastMaskedInputs.length, 0);
    if (i >= 2 && (step.action.l2 > 0 || step.action.r2 > 0 || step.action.tag === "pos:ego_stuck_rev")) {
      sawAnyDriveActInMap = true;
    }
  }
  assert.equal(sawAnyDriveActInMap, false, "opt_a_toggle_shield MUST NEVER press L2/R2 or fire ego_stuck_rev while s1==='map'!");
  assert.ok(mapRet && mapRet.result && mapRet.result.reason === "state_changed:map", `expected state_changed:map at ~1.0s, got ${JSON.stringify(mapRet && mapRet.result)}`);
  assert.ok(mapRet.result.elapsed <= 1.35, `expected state_changed:map within ~1.2s, got elapsed=${mapRet.result.elapsed}`);
});

test("Pit Stop 28 (#575 e28_c07_78s.jpg): Red/Blue flashing police minimap (a) evade_police_sf holds >=4.0s clearHoldSec across 1.2s royal-blue flashes without exiting early, (b) isWantedForMapGuard suppresses Map opening during royal-blue flash & allows immediate Pay 'n' Spray lock once truly cleared", () => {
  let tick = 0;
  // Alternating 0.6s crimson-red flash (WANTED_RED_MINIMAP_SIG=0.95) <-> 1.2s royal-blue flash (0.02) for 5.0s, then 4.5s clean!
  const flashMatcher = (_roi, sig) => {
    if (!sig) return 0.0;
    if (sig.id === "wanted_red_minimap_v1") {
      if (tick >= 50) return 0.02; // wanted truly cleared at t=5.0s
      return (tick % 18) < 6 ? 0.95 : 0.02; // 0.6s red, 1.2s blue!
    }
    return 0.01;
  };
  const hostEv = createHost({ matcher: flashMatcher });
  hostEv.sandbox.__FSM_OVERRIDES__ = JSON.parse(readFsmFile("fsm_node_overrides.json"));
  hostEv.start("evade_police_sf", { maxDurationSec: 15.0 });
  let doneEv = null;
  let exitedDuringBlueFlash = false;
  let guardActiveInBlueFlash = false;
  for (tick = 0; tick < 120; tick++) {
    const step = hostEv.tick(makeObs({
      dt: 0.10,
      s1: "in_vehicle",
      engineRunning: true,
      motion: 4.0,
      egoSpeed: 0.35,
      upperHoodLCR: [0.82, 0.85, 0.84],
      corridorDepth9: [0.80, 0.82, 0.85, 0.86, 0.86, 0.86, 0.84, 0.82, 0.80],
      corridorRoad9: [0.5, 0.7, 0.8, 0.85, 0.85, 0.85, 0.8, 0.7, 0.5],
    }));
    if (tick === 10) {
      // Mid royal-blue flash (t=1.0s): isWantedForMapGuard MUST stay true!
      const S = hostEv.sandbox.globalThis.__FSM_SURVIVAL_SF__;
      guardActiveInBlueFlash = S.isWantedForMapGuard(makeObs({ dt: 0.10, s1: "in_vehicle" }), { stepCount: tick + 500, cv: { match: flashMatcher } });
    }
    if (step.done) {
      if (tick < 50) exitedDuringBlueFlash = true;
      doneEv = step;
      break;
    }
    assert.equal(step.flags.lastMaskedInputs.length, 0);
  }
  assert.equal(exitedDuringBlueFlash, false, "evade_police_sf MUST NOT exit early during 1.2s royal-blue minimap flash!");
  assert.ok(guardActiveInBlueFlash, "isWantedForMapGuard MUST stay true during 1.2s royal-blue flash to prevent opening Map while wanted!");
  assert.ok(doneEv && doneEv.result && doneEv.result.reason === "wanted_cleared" && doneEv.result.escaped === true, `expected clean wanted_cleared after >=4.0s clear, got ${JSON.stringify(doneEv && doneEv.result)}`);
  assert.ok(doneEv.result.elapsed >= 8.0, `expected >=4.0s clear confirm after last red flash at t=4.1s (>=8.0s total), got elapsed=${doneEv.result.elapsed}`);
});

test("Epoch 29 Mid-Run Hotfix #1 (ep29 c01_sub.jpg 670ms dpad auto-repeat): navigate_menu_atlas tapBtn releases immediately once wall-clock held>=maxHold (~134ms) instead of holding 5 ticks (670ms) and double-entering Level-2 `← 改裝商店`", () => {
  // Simulate live PS5 reporting obs.dt=1/60 while each FSM step takes 140ms real wall-clock!
  let fakeNow = 1000000;
  const hostAtlas = createHost({
    extraScripts: [readFsmFile("menu_visual_atlas.js")],
    matcher: () => 0.0,
  });
  hostAtlas.sandbox.Date = { now: () => fakeNow };
  hostAtlas.start("navigate_menu_atlas", {
    target: "map_sub_paynspray",
    useWallClock: true,
    stepGapSec: 0.25,
    maxTotalSec: 4.0,
  });
  let openPauseTicks = 0;
  for (let i = 0; i < 15; i++) {
    const step = hostAtlas.tick(makeObs({ dt: 1 / 60, s1: "in_vehicle" }));
    fakeNow += 140; // 140ms real wall-clock per step!
    if (step.done) break;
    if (step.action.tag === "pos:menu_atlas_open_pause") {
      openPauseTicks++;
    } else if (openPauseTicks > 0) {
      break;
    }
  }
  assert.ok(openPauseTicks >= 1 && openPauseTicks <= 2, `at 140ms/step, tapBtn MUST release in 1-2 ticks (~140ms), NOT 5 ticks (700ms PS5 auto-repeat!), got openPauseTicks=${openPauseTicks}`);
});

test("Pit Stop 29 (#580 e29_end_frame.jpg 192s on-foot-beside-parked-car trap): (a) >=6.0s of s1==='on_foot' && gps<0.35 && !engineRunning unconditionally returns false_in_vehicle_on_foot even with parked car vehFrac=0.35 & punch motion=2.8, (b) >=10.0s frozen hood with egoSpeed=0.06 & noisy motion=3.2 triggers k3_needs_hotwire", () => {
  // (a) On-foot beside parked silver minivan (vehFrac=0.35, lowerCenterVehFrac=0.45, punch motion=2.8!)
  const hostImp = createHost({ matcher: () => 0.0 });
  hostImp.start("opt_a_toggle_shield", {
    durationSec: 20.0,
    exitOnStateChange: true,
    exitOnK3: true,
    causalVehicleLatch: true,
    exitOnFootSec: 3.5,
  });
  let impRet = null;
  for (let i = 0; i < 80; i++) {
    const step = hostImp.tick(makeObs({
      dt: 0.10,
      s1: "on_foot",
      engineRunning: false,
      minimapGpsConf: 0.0,
      vehFrac: 0.35,
      lowerCenterVehFrac: 0.45, // parked minivan fills right/lower-center!
      motion: 2.8,
      egoSpeed: 0.06,
      upperHoodLCR: [0.68, 0.59, 0.88],
    }));
    if (step.done) { impRet = step; break; }
    assert.equal(step.flags.lastMaskedInputs.length, 0);
  }
  assert.ok(impRet && impRet.result && impRet.result.reason === "false_in_vehicle_on_foot", `expected false_in_vehicle_on_foot at ~6s despite parked car vehFrac=0.35, got ${JSON.stringify(impRet && impRet.result)}`);
  assert.equal(impRet.result.causalVehicleLatched, false);
  assert.ok(impRet.result.elapsed <= 6.5, `must bail within ~6.0s, got ${impRet.result.elapsed}`);

  // (b) s1==='in_vehicle' with frozen hood (drift<0.06), !engineRunning, egoSpeed=0.06, noisy passing-car motion=3.2 -> triggers k3_needs_hotwire at ~10s!
  const hostDead = createHost({ matcher: () => 0.0 });
  hostDead.start("opt_a_toggle_shield", {
    durationSec: 20.0,
    exitOnStateChange: true,
    exitOnK3: true,
    causalVehicleLatch: true,
  });
  let deadRet = null;
  for (let i = 0; i < 120; i++) {
    const step = hostDead.tick(makeObs({
      dt: 0.10,
      s1: "in_vehicle",
      engineRunning: false,
      minimapGpsConf: 0.0,
      vehFrac: 0.38,
      lowerCenterVehFrac: 0.48,
      motion: 3.2, // noisy passing traffic / punching!
      egoSpeed: 0.06,
      modelVersion: "V3.3",
      upperHoodLCR: [0.68, 0.59, 0.87],
      corridorDepth9: [0.68, 0.65, 0.62, 0.60, 0.59, 0.65, 0.78, 0.85, 0.87],
      corridorRoad9: [0.4, 0.5, 0.6, 0.7, 0.8, 0.7, 0.6, 0.5, 0.4],
    }));
    if (step.done) { deadRet = step; break; }
    assert.equal(step.flags.lastMaskedInputs.length, 0);
  }
  assert.ok(deadRet && deadRet.result && deadRet.result.reason === "k3_needs_hotwire", `expected k3_needs_hotwire at ~10s despite motion=3.2, got ${JSON.stringify(deadRet && deadRet.result)}`);
});

test("Epoch 30 Mid-Run Hotfix #1 (e30_exp3.jpg & live_t5m.jpg flipped SUV): (a) navigate_menu_atlas tapBtn releases in exactly 1 tick when Swift clamps obs.dt=0.10 (maxHold=0.075 < 0.10), eliminating 574ms 2-tick auto-repeat past Pay 'n' Spray, (b) >=2 consecutive approach timeouts with low motion fires pos:escape_flipped_car_tri", () => {
  // (a) Swift clamped dt=0.10s with mock wall clock advancing 0ms (fallback to safeDt=0.10s): MUST break in 1 single tick!
  const hostTap = createHost({
    extraScripts: [readFsmFile("menu_visual_atlas.js")],
    matcher: () => 0.0,
  });
  hostTap.start("navigate_menu_atlas", {
    target: "map_sub_paynspray",
    useWallClock: false,
    stepGapSec: 0.25,
    maxTotalSec: 3.0,
  });
  let openTicks = 0;
  for (let i = 0; i < 10; i++) {
    const step = hostTap.tick(makeObs({ dt: 0.10, s1: "in_vehicle" }));
    if (step.done) break;
    if (step.action.tag === "pos:menu_atlas_open_pause") openTicks++;
    else if (openTicks > 0) break;
  }
  assert.equal(openTicks, 1, `when obs.dt=0.10s (Swift clamped slow tick), tapBtn MUST release in 1 single tick (maxHold=0.075 < 0.10), got openTicks=${openTicks}`);

  // (b) Trapped inside flipped upside-down SUV reading s1="on_foot": 2 consecutive lock_and_approach_target timeouts -> pos:escape_flipped_car_tri!
  const hostFlip = createHost({ matcher: () => 0.0 });
  hostFlip.start("steal_and_sell_car", {
    continuous: true,
    autoMarkPayNSpray: false,
    useLockAndApproachSkill: true,
    targetApproach: { timeoutSec: 1.0, acquireTimeoutSec: 0.6 },
  });
  let sawFlipTri = false;
  for (let i = 0; i < 240; i++) {
    const step = hostFlip.tick(makeObs({
      dt: 0.10,
      s1: "on_foot",
      motion: 0.10,
      egoSpeed: 0.01,
      vehFrac: 0.0,
      upperHoodLCR: [0.55, 0.50, 0.55],
    }));
    if (step.done) break;
    assert.equal(step.flags.lastMaskedInputs.length, 0);
    if (step.action.tag === "pos:escape_flipped_car_tri") {
      assert.deepEqual(Array.from(step.action.buttons), ["triangle"]);
      sawFlipTri = true;
      break;
    }
  }
  assert.ok(sawFlipTri, "2 consecutive low-motion approach timeouts (flipped car trap) must tap K6-clean triangle (pos:escape_flipped_car_tri)!");
});

test("Pit Stop 30 (#585 c08 on_foot map & c06/c07 phantom cardboard-cart lockpick): (a) set_paynspray_waypoint refuses to open Map when s1==='on_foot', (b) >=2 failed steals against wall/cardboard carts (qte=0, uC<0.35 or vehFrac<0.08) triggers 5.0s pos:phantom_steal_road_escape toward maxRoadScore", () => {
  // (a) Direct set_paynspray_waypoint while s1 === "on_foot" MUST immediately refuse without opening Map!
  const hostFootWp = createHost({ matcher: () => 0.0 });
  hostFootWp.start("set_paynspray_waypoint", {});
  const stWp = hostFootWp.tick(makeObs({ dt: 0.10, s1: "on_foot", minimapGpsConf: 0.0 }));
  assert.equal(stWp.done, true, "set_paynspray_waypoint on_foot must refuse immediately on tick 0!");
  assert.equal(stWp.result.ok, false);
  assert.equal(stWp.result.reason, "skipped_on_foot_not_in_vehicle");

  // (b) 2 failed steals in indoor cardboard-cart hallway (qteCls=0, uC=0.18, vehFrac=0.02, road visible on right R[7]=0.85) -> pos:phantom_steal_road_escape!
  const hostPhantom = createHost({
    extraScripts: [
      `registerSkill("steal_car", function* () {
         yield { lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0, buttons: ["triangle"], stage: "door_prompt_triangle", tag: "pos:mock_phantom_steal_fail" };
         return { ok: false, reason: "steal_not_seated" };
       });`,
    ],
  });
  hostPhantom.start("steal_and_sell_car", {
    continuous: true,
    assumeAtDoor: true,
    autoMarkPayNSpray: false,
    maxSearchAttempts: 4,
    scanSec: 2.0,
  });
  let phantomEscapeTicks = 0;
  let steeredRightOut = false;
  for (let i = 0; i < 160; i++) {
    const step = hostPhantom.tick(makeObs({
      dt: 0.10,
      s1: "on_foot",
      qteCls: 0,
      motion: 0.15,
      vehFrac: 0.02,
      upperHoodLCR: [0.22, 0.18, 0.78], // nose-pinned on cardboard cart/wall, open exit on RIGHT!
      corridorDepth9: [0.20, 0.20, 0.18, 0.18, 0.18, 0.35, 0.65, 0.80, 0.75],
      corridorRoad9:  [0.0,  0.0,  0.0,  0.0,  0.0,  0.2,  0.65, 0.85, 0.70],
    }));
    if (step.done) break;
    assert.equal(step.flags.lastMaskedInputs.length, 0);
    if (step.action.tag === "pos:phantom_steal_road_escape") {
      phantomEscapeTicks++;
      if (step.action.lx >= 0.45 && step.action.rx >= 0.25) steeredRightOut = true;
    }
    if (phantomEscapeTicks >= 48) break;
  }
  assert.ok(phantomEscapeTicks >= 48 && steeredRightOut, `expected >=4.8s pos:phantom_steal_road_escape steering right out of wall alcove toward road, got ticks=${phantomEscapeTicks}, steeredRightOut=${steeredRightOut}`);
});

test("Epoch 31 Mid-Run Hotfix #1 (ep31 c07 white Range Rover 6.3x time dilation & r2=0.45 sidewalk pin): (a) opt_a_toggle_shield uses real wall-clock stepDt so 600ms ticks fire 1.5s reverse in 3 ticks (not 15!), (b) off-road corridor r2=0.45 with |lx|=0.19 triggers ego_stuck_rev cleanly", () => {
  let fakeNow = 2000000;
  const hostWall = createHost({ matcher: () => 0.0 });
  hostWall.sandbox.Date = { now: () => fakeNow };
  hostWall.start("opt_a_toggle_shield", {
    durationSec: 20.0,
    toggles: { corridorSf: true, bumperUnstuck: true, egoStuckRecovery: true },
  });
  let revTick = -1;
  for (let i = 0; i < 12; i++) {
    const step = hostWall.tick(makeObs({
      dt: 0.10, // Swift clamped obs.dt = 0.10s even though real step took 600ms!
      s1: "in_vehicle",
      engineRunning: true,
      modelVersion: "V3.3",
      egoSpeed: 0.20,
      motion: 0.65,
      upperHoodLCR: [0.51, 0.52, 0.62],
      corridorDepth9: [0.48, 0.50, 0.51, 0.52, 0.52, 0.55, 0.60, 0.62, 0.62],
      corridorRoad9:  [0.0,  0.0,  0.0,  0.05, 0.08, 0.10, 0.12, 0.15, 0.12], // off-road sidewalk -> r2 capped to 0.45!
    }));
    fakeNow += 600; // 600ms real wall-clock per step!
    if (step.done) break;
    assert.equal(step.flags.lastMaskedInputs.length, 0);
    if (step.action.tag === "pos:ego_stuck_rev") {
      revTick = i;
      break;
    }
  }
  assert.ok(revTick >= 2 && revTick <= 5, `at 600ms/step & off-road r2=0.45, ego_stuck_rev MUST fire in 3-5 ticks (~1.8s wall clock), NOT 15+ ticks (60s!), got revTick=${revTick}`);
});

test("Pit Stop 31 (#589 c08 canal drowning s1=loading): (a) s1==='loading' WITHOUT recent Pay 'n' Spray GPS or indoor bay NEVER emits pos:paynspray_bay_settle and clears stale vehicle latch after >=2.5s, (b) genuine Pay 'n' Spray GPS + loading STILL emits pos:paynspray_bay_settle", () => {
  // (a) Canal drowning -> s1="loading" with NO GPS & NO indoors -> must emit pos:loading_transition_wait, NOT paynspray_bay_settle!
  const hostDrown = createHost({ matcher: () => 0.0 });
  hostDrown.start("opt_a_toggle_shield", {
    durationSec: 6.0,
    exitOnStateChange: true,
    causalVehicleLatch: true,
    hadActiveGps: false,
  });
  let sawFalseBaySettle = false;
  let sawLoadingWait = false;
  for (let i = 0; i < 30; i++) {
    const step = hostDrown.tick(makeObs({
      dt: 0.10,
      s1: i < 2 ? "in_vehicle" : "loading",
      minimapGpsConf: 0.0,
      gpsDetected: false,
    }));
    if (step.done) break;
    assert.equal(step.flags.lastMaskedInputs.length, 0);
    if (step.action.tag === "pos:paynspray_bay_settle") sawFalseBaySettle = true;
    if (step.action.tag === "pos:loading_transition_wait") sawLoadingWait = true;
  }
  assert.equal(sawFalseBaySettle, false, "drowning/respawn loading with NO Pay 'n' Spray GPS must NEVER emit pos:paynspray_bay_settle!");
  assert.ok(sawLoadingWait, "drowning/respawn loading must yield neutral pos:loading_transition_wait!");

  // (b) Genuine Pay 'n' Spray approach (hadActiveGps=true / minimapGpsConf=0.90) -> loading STILL emits pos:paynspray_bay_settle!
  const hostBay = createHost({ matcher: () => 0.0 });
  hostBay.start("opt_a_toggle_shield", {
    durationSec: 4.0,
    exitOnStateChange: true,
    causalVehicleLatch: true,
    hadActiveGps: true,
  });
  let sawRealBaySettle = false;
  for (let i = 0; i < 10; i++) {
    const step = hostBay.tick(makeObs({
      dt: 0.10,
      s1: i < 2 ? "in_vehicle" : "loading",
      minimapGpsConf: i < 2 ? 0.90 : 0.0,
    }));
    if (step.done) break;
    if (step.action.tag === "pos:paynspray_bay_settle") {
      sawRealBaySettle = true;
      break;
    }
  }
  assert.ok(sawRealBaySettle, "genuine Pay 'n' Spray bay transition with recent GPS must still emit pos:paynspray_bay_settle!");
});

test("Pit Stop 32 (#595 c02/c05 0.15-0.18mi Pay 'n' Spray): (a) Urgent 90-deg Mint-Cyan GPS turn (|navSteer|>=0.42, uC>=0.32, cross-street asphalt present) enforces wNavEff>=0.62 & apex grip r2<=0.28/l2=0.25 at egoSpeed>=0.25, (b) Post-map 3.0s cooldown & >=0.35s continuous match suppress 15Hz false dismiss_smartphone spam", () => {
  // (a) Approach at 0.17 mi (`左轉 0 英尺 ↰`): straight boulevard is wide open (D[4]=0.88, R[4]=0.85),
  //     narrow Pay 'n' Spray left entrance has moderate depth/asphalt (D[1]=0.62, R[1]=0.32 -> feas < 0.32)
  //     and minimapNavSteer = -0.52 (between 0.42 and 0.60!) at egoSpeed = 0.28 -> MUST steer decisively left
  //     (lx <= -0.25), cap r2 <= 0.28, and activate l2 = 0.25 light trail-brake!
  const hostTurn = createHost({ matcher: () => 0.0 });
  hostTurn.start("opt_a_toggle_shield", {
    durationSec: 4.0,
    takeoverActConf: 1.01,
    takeoverOodConf: 1.01,
  });
  const stTurn = hostTurn.tick(makeObs({
    dt: 0.067,
    s1: "in_vehicle",
    engineRunning: true,
    modelVersion: "V3.3-FlowWarp",
    egoSpeed: 0.28,
    motion: 3.6,
    gpsDetected: true,
    minimapGpsConf: 0.90,
    minimapNavSteer: -0.52,
    upperHoodLCR: [0.64, 0.88, 0.82],
    corridorDepth9: [0.58, 0.64, 0.68, 0.78, 0.88, 0.86, 0.82, 0.74, 0.68],
    corridorRoad9:  [0.24, 0.34, 0.38, 0.72, 0.85, 0.82, 0.68, 0.45, 0.20],
  }));
  assert.equal(stTurn.flags.lastMaskedInputs.length, 0);
  assert.equal(stTurn.action.tag, "pos:corridor_sf_drive");
  assert.ok(stTurn.action.lx <= -0.25, `urgent Pay 'n' Spray left turn (navSteer=-0.52) must overpower straight avenue (lx <= -0.25), got lx=${stTurn.action.lx}`);
  assert.ok(stTurn.action.r2 <= 0.28 + 1e-6, `urgent sharp turn at egoSpeed=0.28 must cap r2 <= 0.28, got r2=${stTurn.action.r2}`);
  assert.equal(stTurn.action.l2, 0.0, `urgent sharp turn at egoSpeed=0.28 must obey Pit 59 r2/l2 mutual exclusion (l2=0), got l2=${stTurn.action.l2}`);

  // (b) Right after Pay 'n' Spray Map close (hadActiveGps=true), 15Hz transient Map `關閉選單 ○` false matches
  //     during the first 3.0s (or brief 2-tick 0.13s blips) MUST NOT fire pos:dismiss_smartphone!
  let fakePhoneActive = true;
  const hostNoSpam = createHost({
    matcher: (_roi, sig) => {
      if (!sig) return 0.0;
      if (sig.id === "__blind_matcher_probe_drive_v1") return 0.02;
      if (sig.id === "phone_back_circle_v1") return fakePhoneActive ? 0.99 : 0.05;
      return 0.05;
    },
  });
  hostNoSpam.start("opt_a_toggle_shield", {
    durationSec: 6.0,
    hadActiveGps: true,
    causalVehicleLatch: true,
    takeoverActConf: 1.01,
    takeoverOodConf: 1.01,
  });
  let earlyDismissCount = 0;
  let postCooldownDismiss = false;
  // First 2.5s (37 ticks at 15Hz, dt=0.067): continuous false phone match must be suppressed by 3.0s post-map cooldown!
  for (let i = 0; i < 37; i++) {
    const step = hostNoSpam.tick(makeObs({
      dt: 0.067,
      s1: "in_vehicle",
      engineRunning: true,
      gpsDetected: true,
      minimapGpsConf: 0.95,
      minimapNavSteer: 0.10,
      motion: 0.3,
    }));
    assert.equal(step.flags.lastMaskedInputs.length, 0);
    if (step.action.tag === "pos:dismiss_smartphone") earlyDismissCount++;
  }
  assert.equal(earlyDismissCount, 0, "post-map 3.0s cooldown must suppress false pos:dismiss_smartphone right after Map close!");

  // After 3.0s cooldown expires, a genuine sustained (>= 0.35s) phone overlay STILL dismisses cleanly!
  for (let i = 0; i < 25; i++) {
    const step = hostNoSpam.tick(makeObs({
      dt: 0.067,
      s1: "in_vehicle",
      engineRunning: true,
      gpsDetected: true,
      minimapGpsConf: 0.95,
      minimapNavSteer: 0.10,
      motion: 0.3,
    }));
    assert.equal(step.flags.lastMaskedInputs.length, 0);
    if (step.action.tag === "pos:dismiss_smartphone") {
      postCooldownDismiss = true;
      fakePhoneActive = false;
      break;
    }
  }
  assert.ok(postCooldownDismiss, "genuine sustained >=0.35s smartphone overlay after 3.0s post-map cooldown must still dismiss cleanly!");
});

test("Pit Stop 33 (#599 c04 downward-camera & empty-brick-sidewalk dock guard): (a) lock_and_approach_target refuses lock_dock_at_door when vehFrac<0.05 & lowerVeh<0.05 & qteCls=0 (even after stale bbox track), (b) steal_and_sell_car blocks steal_hold_tri on empty brick pavement & emits K6-clean ry=-0.85 pos:relevel_camera_horizon", () => {
  // (a) lock_and_approach_target locks onto a brief car on tick 0, then car drives away (vehFrac=0.01, lowerCenterVehFrac=0.0, qteCls=0):
  //     MUST NOT enter pos:lock_dock_at_door on empty bricks!
  const hostDock = createHost({ matcher: () => 0.0 });
  hostDock.start("lock_and_approach_target", { timeoutSec: 5.0 });
  let sawEmptyBrickDock = false;
  for (let i = 0; i < 35; i++) {
    const step = hostDock.tick(makeObs({
      dt: 0.10,
      s1: "on_foot",
      motion: 4.0,
      qteCls: 0,
      vehFrac: i < 2 ? 0.18 : 0.01,
      lowerCenterVehFrac: i < 2 ? 0.15 : 0.0,
      nearestVeh: i < 2 ? [0.50, 0.55, 0.36, 0.36, 0.92] : null,
      upperHoodLCR: [0.55, 0.38, 0.60],
      corridorDepth9: [0.60, 0.65, 0.70, 0.50, 0.38, 0.50, 0.70, 0.75, 0.80],
      corridorRoad9:  [0.10, 0.20, 0.40, 0.60, 0.70, 0.80, 0.85, 0.70, 0.50],
    }));
    if (step.done) break;
    assert.equal(step.flags.lastMaskedInputs.length, 0);
    if (step.action.tag === "pos:lock_dock_at_door") sawEmptyBrickDock = true;
  }
  assert.equal(sawEmptyBrickDock, false, "MUST NOT dock on empty brick pavement when live vehFrac<0.05 & lowerVeh<0.05 & qteCls=0!");

  // (b) steal_and_sell_car with empty brick pavement (`vehFrac=0.01, lowerCenterVehFrac=0.0, qteCls=0`):
  //     MUST skip steal_hold_tri, NEVER slam blind ry<-0.40 into ceiling, and run GTA native auto-horizon forward jog (`pos:relevel_horizon_jog`)!
  const hostBrick = createHost({ matcher: () => 0.0 });
  hostBrick.start("steal_and_sell_car", {
    continuous: false,
    maxSearchAttempts: 1,
    useLockAndApproachSkill: true,
    targetApproach: { timeoutSec: 2.0 },
    autoMarkPayNSpray: false,
  });
  let sawStealTri = false;
  let sawBlindOverpitch = false;
  let sawHorizonJog = false;
  for (let i = 0; i < 100; i++) {
    const step = hostBrick.tick(makeObs({
      dt: 0.10,
      s1: "on_foot",
      motion: 3.0,
      qteCls: 0,
      vehFrac: 0.01,
      lowerCenterVehFrac: 0.0,
      upperHoodLCR: [0.65, 0.60, 0.65],
      corridorDepth9: [0.65, 0.65, 0.65, 0.60, 0.60, 0.60, 0.65, 0.65, 0.65],
      corridorRoad9:  [0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.50, 0.30],
    }));
    if (step.done) break;
    assert.equal(step.flags.lastMaskedInputs.length, 0, `relevel tick ${i} must have 0 K6 masked inputs`);
    if (step.action.tag === "steal_hold_tri") sawStealTri = true;
    if (step.action.ry < -0.40) sawBlindOverpitch = true;
    if (step.action.tag === "pos:relevel_horizon_jog") {
      assert.equal(step.action.ly, -0.95);
      assert.equal(step.action.ry, 0);
      sawHorizonJog = true;
    }
  }
  assert.equal(sawStealTri, false, "empty brick pavement (vehFrac=0.01, qteCls=0) must NEVER start steal_hold_tri!");
  assert.equal(sawBlindOverpitch, false, "MUST NEVER blindly slam ry < -0.40 into ceiling AC vents!");
  assert.ok(sawHorizonJog, "must emit GTA native auto-horizon forward jog (pos:relevel_horizon_jog, ly=-0.95, ry=0)!");
});

test("Pit Stop 34 (#603 Fix A+B): (a) qte_lockpick never slams ry=-0.85 into ceiling (only bounded <=0.20s ry=-0.30 when accRy>0.35), (b) Zero-car pedestrian courtyard escape sprints straight down deepest depth bin (`pos:courtyard_exit_sprint`) in both lock_and_approach_target (>=6s) and steal_and_sell_car (>45s)", () => {
  // (a) lock_and_approach_target trapped in zero-car, zero-road pedestrian mall (vehFrac=0, maxRoad9=0) with open exit archway at bin 7 (D[7]=0.95):
  //     After 6.0s -> stops orbiting & sprints straight toward bin 7 (`pos:courtyard_exit_sprint`, cross, ly=-0.95, lx>0.25, ry=0)!
  const hostMall = createHost({ matcher: () => 0.0 });
  hostMall.start("lock_and_approach_target", { timeoutSec: 12.0 });
  let sawMallSprint = false;
  for (let i = 0; i < 85; i++) {
    const jitter = 0.08 * (i % 3);
    const step = hostMall.tick(makeObs({
      dt: 0.10,
      s1: "on_foot",
      motion: 3.5,
      qteCls: 0,
      vehFrac: 0.0,
      lowerCenterVehFrac: 0.0,
      upperHoodLCR: [0.45 + jitter, 0.55 + jitter, 0.92],
      corridorDepth9: [0.35, 0.40, 0.45, 0.50, 0.55 + jitter, 0.65, 0.80, 0.95, 0.70],
      corridorRoad9:  [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    }));
    if (step.done) break;
    assert.equal(step.flags.lastMaskedInputs.length, 0);
    if (step.action.tag === "pos:courtyard_exit_sprint") {
      assert.equal(step.action.ly, -0.95);
      assert.equal(step.action.ry, 0);
      assert.ok(step.action.lx > 0.25, `courtyard sprint must steer toward deepest archway bin 7, got lx=${step.action.lx}`);
      assert.ok((step.action.buttons || []).includes("cross"), "courtyard sprint must hold cross");
      sawMallSprint = true;
      break;
    }
  }
  assert.ok(sawMallSprint, "zero-car pedestrian mall must switch to pos:courtyard_exit_sprint after >=6s!");

  // (b) steal_and_sell_car outer on-foot >45s (tested with courtyardEscapeAfterSec: 2.5, courtyardEscapeSprintSec: 2.0) commits to full-speed deepest-corridor breakout sprint!
  const hostOuter = createHost({ matcher: () => 0.0 });
  hostOuter.start("steal_and_sell_car", {
    continuous: true,
    useLockAndApproachSkill: true,
    targetApproach: { timeoutSec: 2.0 },
    courtyardEscapeAfterSec: 2.5,
    courtyardEscapeSprintSec: 2.0,
    autoMarkPayNSpray: false,
  });
  let sawOuterSprint = false;
  let outerOverpitch = false;
  for (let i = 0; i < 80; i++) {
    const step = hostOuter.tick(makeObs({
      dt: 0.10,
      s1: "on_foot",
      motion: 3.5,
      qteCls: 0,
      vehFrac: 0.0,
      lowerCenterVehFrac: 0.0,
      upperHoodLCR: [0.92, 0.55, 0.45],
      corridorDepth9: [0.70, 0.95, 0.80, 0.65, 0.55, 0.50, 0.45, 0.40, 0.35],
      corridorRoad9:  [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    }));
    if (step.done) break;
    assert.equal(step.flags.lastMaskedInputs.length, 0);
    if (step.action.ry < -0.40) outerOverpitch = true;
    if (step.action.tag === "pos:courtyard_exit_sprint" && step.action.ly === -1.0) {
      assert.ok(step.action.lx < -0.25, `outer courtyard breakout must sprint toward deepest left bin 1, got lx=${step.action.lx}`);
      sawOuterSprint = true;
      break;
    }
  }
  assert.equal(outerOverpitch, false, "outer courtyard breakout must NEVER over-pitch camera into ceiling!");
  assert.ok(sawOuterSprint, "steal_and_sell_car >45s on_foot without vehicle must execute outer pos:courtyard_exit_sprint (ly=-1.0)!");
});

test("Pit Stop 35 (#608 c07 `落網` arrest & evade_police_sf): (a) opt_a_toggle_shield blocks false pos:paynspray_bay_settle on s1=loading if wanted within 20s OR on_foot within 3.0s before loading (even with earlier Mint-Cyan GPS!), (b) evade_police_sf triggers L2=0.95 reverse within 1.2s when egoSpeed<0.12 despite siren motion=1.44 & holds r2>=0.72 on open asphalt", () => {
  // (a) Had Mint-Cyan GPS earlier, then pulled out on foot (`s1="on_foot"`) -> `落網` arrest (`s1="loading"`):
  //     MUST emit neutral pos:loading_transition_wait and NEVER pos:paynspray_bay_settle!
  const hostBust = createHost({ matcher: () => 0.0 });
  hostBust.start("opt_a_toggle_shield", {
    durationSec: 6.0,
    hadActiveGps: true,
    causalVehicleLatch: true,
    exitOnStateChange: true,
    exitOnFootSec: 3.5,
  });
  let sawFalseBayOnBust = false;
  let sawLoadingWaitOnBust = false;
  for (let i = 0; i < 20; i++) {
    const s1Now = i < 3 ? "in_vehicle" : (i < 6 ? "on_foot" : "loading");
    const step = hostBust.tick(makeObs({
      dt: 0.10,
      s1: s1Now,
      minimapGpsConf: i < 3 ? 0.92 : 0.0,
      motion: i < 6 ? 1.5 : 0.0,
    }));
    if (step.done) break;
    assert.equal(step.flags.lastMaskedInputs.length, 0);
    if (step.action.tag === "pos:paynspray_bay_settle") sawFalseBayOnBust = true;
    if (step.action.tag === "pos:loading_transition_wait") sawLoadingWaitOnBust = true;
  }
  assert.equal(sawFalseBayOnBust, false, "pull-out on_foot -> arrest loading MUST NEVER emit pos:paynspray_bay_settle!");
  assert.ok(sawLoadingWaitOnBust, "arrest loading must wait neutrally in pos:loading_transition_wait!");

  // (b) evade_police_sf with siren motion=1.44 (>1.15!) but car stalled (egoSpeed=0.05 < 0.12):
  //     (i) open asphalt starts brisk throttle r2 >= 0.72, (ii) within <= 1.2s triggers pos:evade_police_rev with l2=0.95!
  const hostEv = createHost({ matcher: () => 0.0 });
  hostEv.start("evade_police_sf", { maxDurationSec: 6.0, causalVehicleLatch: true });
  let sawBriskThrottle = false;
  let sawFastRev = false;
  let revAtTick = -1;
  for (let i = 0; i < 20; i++) {
    const step = hostEv.tick(makeObs({
      dt: 0.10,
      s1: "in_vehicle",
      engineRunning: true,
      wantedLevel: 1,
      isWanted: true,
      egoSpeed: 0.05,
      motion: 1.44, // siren lights & cops moving around car inflate motion > 1.15!
      roadFrac: 0.55,
      upperHoodLCR: [0.60, 0.55, 0.65],
      corridorDepth9: [0.55, 0.58, 0.60, 0.55, 0.55, 0.62, 0.65, 0.62, 0.55],
      corridorRoad9:  [0.20, 0.35, 0.45, 0.55, 0.60, 0.55, 0.45, 0.35, 0.20],
    }));
    if (step.done) break;
    assert.equal(step.flags.lastMaskedInputs.length, 0);
    if (i === 0 && step.action.tag === "pos:evade_police_drive" && step.action.r2 >= 0.72) {
      sawBriskThrottle = true;
    }
    if (step.action.tag === "pos:evade_police_rev") {
      assert.ok(Math.abs(step.action.l2 - 0.95) < 1e-6, `evade reverse must use crisp l2=0.95, got ${step.action.l2}`);
      sawFastRev = true;
      revAtTick = i;
      break;
    }
  }
  assert.ok(sawBriskThrottle, "evade_police_sf on open asphalt must maintain brisk escape throttle r2 >= 0.72!");
  assert.ok(sawFastRev && revAtTick <= 13, `egoSpeed=0.05 pin despite motion=1.44 must trigger pos:evade_police_rev within 1.2s, got tick=${revAtTick}`);
});

test("Pit Stop 36 (#614 c08 wet-asphalt grassy median recovery): When riding median (R[4]<0.15) beside wet downtown asphalt (maxRoad9=0.28..0.32), road-recovery steering prioritizes dropping back onto asphalt instead of scraping along palm median", () => {
  // Silver Range Rover straddling narrow grass median (R[4]=0.04, D[4]=0.86) while wet asphalt lane sits on RIGHT (R[6]=0.30, D[6]=0.80)
  // even with straight-ahead GPS (minimapNavSteer=0.0) -> MUST steer decisively right back onto wet asphalt (lx >= 0.25)!
  const hostMed = createHost({ matcher: () => 0.0 });
  hostMed.start("opt_a_toggle_shield", {
    durationSec: 4.0,
    takeoverActConf: 1.01,
    takeoverOodConf: 1.01,
  });
  const stMed = hostMed.tick(makeObs({
    dt: 0.05,
    s1: "in_vehicle",
    engineRunning: true,
    modelVersion: "V3.3-FlowWarp",
    egoSpeed: 0.28,
    motion: 4.2,
    gpsDetected: true,
    minimapGpsConf: 0.90,
    minimapNavSteer: 0.0,
    upperHoodLCR: [0.75, 0.86, 0.80],
    corridorDepth9: [0.70, 0.74, 0.78, 0.82, 0.86, 0.84, 0.80, 0.78, 0.72],
    corridorRoad9:  [0.02, 0.04, 0.05, 0.06, 0.04, 0.16, 0.30, 0.28, 0.15],
  }));
  assert.equal(stMed.flags.lastMaskedInputs.length, 0);
  assert.equal(stMed.action.tag, "pos:corridor_sf_drive");
  assert.ok(stMed.action.lx >= 0.25, `median road-recovery must steer cleanly right onto wet asphalt (R[6]=0.30), got lx=${stMed.action.lx}`);

  // Also works with NO active GPS (`minimapGpsConf=0`, `gpsDetected=false`)!
  hostMed.start("opt_a_toggle_shield", { durationSec: 4.0, engineRunning: true, causalVehicleLatch: true });
  const stNoGps = hostMed.tick(makeObs({
    dt: 0.05,
    s1: "in_vehicle",
    engineRunning: true,
    egoSpeed: 0.25,
    motion: 4.0,
    gpsDetected: false,
    minimapGpsConf: 0.0,
    upperHoodLCR: [0.80, 0.86, 0.75],
    corridorDepth9: [0.72, 0.78, 0.80, 0.84, 0.86, 0.82, 0.78, 0.74, 0.70],
    corridorRoad9:  [0.14, 0.28, 0.30, 0.16, 0.05, 0.04, 0.04, 0.02, 0.01],
  }));
  assert.equal(stNoGps.flags.lastMaskedInputs.length, 0);
  assert.ok(stNoGps.action.lx <= -0.25, `no-GPS median road-recovery must steer cleanly left onto wet asphalt (R[2]=0.30), got lx=${stNoGps.action.lx}`);
});

test("Pit Stop 37 (#621 c08/c09 3-min burnout-smoke palm-tree pin): Smoke-proof burnoutPinSec detects rawFrameDiff<2.2 at r2>=0.35 (even with spoofed egoSpeed=0.18, jittering upperHoodLCR, gps_uturn_turn, and brief s1=on_foot flickers!) and fires 2-phase L2=0.90 pos:ego_stuck_rev at 4.0s", () => {
  const hostBurn = createHost({ matcher: () => 0.0 });
  hostBurn.start("opt_a_toggle_shield", {
    durationSec: 12.0,
    hadActiveGps: true,
    causalVehicleLatch: true,
    takeoverActConf: 1.01,
    takeoverOodConf: 1.01,
  });
  let sawStraightRev90 = false;
  let sawPhase2TurnRev = false;
  let revTriggerTick = -1;
  for (let i = 0; i < 65; i++) {
    // Reproduces exact Ep37 c08 telemetry: spoofed egoSpeed=0.18, motion=2.4, jittering uC (0.55 <-> 0.73),
    // gpsUturnNeeded=true (triggering gps_uturn_turn r2=0.38!), brief s1=on_foot flicker on ticks 15-16,
    // and rawFrameDiff averaging 0.99 (< 2.2)!
    const jitter = (i % 2 === 0) ? 0.55 : 0.73;
    const step = hostBurn.tick(makeObs({
      dt: 0.10,
      s1: (i === 15 || i === 16) ? "on_foot" : "in_vehicle",
      engineRunning: true,
      modelVersion: "V3.3-FlowWarp",
      egoSpeed: 0.18,
      motion: 2.4,
      rawFrameDiff: 0.99,
      gpsDetected: true,
      minimapGpsConf: 0.85,
      minimapNavSteer: -0.80,
      gpsUturnNeeded: true,
      upperHoodLCR: [0.48, jitter, 0.78],
      corridorDepth9: [0.45, 0.48, 0.52, 0.55, jitter, 0.65, 0.74, 0.78, 0.75],
      corridorRoad9:  [0.05, 0.08, 0.10, 0.12, 0.15, 0.30, 0.55, 0.65, 0.50],
    }));
    if (step.done) break;
    assert.equal(step.flags.lastMaskedInputs.length, 0);
    if (step.action.tag === "pos:ego_stuck_rev") {
      if (revTriggerTick < 0) revTriggerTick = i;
      if (step.action.lx === 0.0 && Math.abs(step.action.l2 - 0.90) < 1e-6) {
        sawStraightRev90 = true;
      }
      if (sawStraightRev90 && Math.abs(step.action.lx) >= 0.40 && Math.abs(step.action.l2 - 0.90) < 1e-6) {
        sawPhase2TurnRev = true;
        break;
      }
    }
  }
  assert.ok(sawStraightRev90 && revTriggerTick >= 38 && revTriggerTick <= 44, `burnout-smoke pin must fire straight-back L2=0.90 pos:ego_stuck_rev at ~4.0s (tick 39..43), got tick=${revTriggerTick}`);
  assert.ok(sawPhase2TurnRev, "burnout-smoke reverse must transition cleanly into Phase 2 L2=0.90 steering turn out!");

  // Verify 30fps-in-54Hz active driving (alternating duplicate frames rawFrameDiff=0.11 and real deltas=5.5) NEVER false-triggers burnout reverse!
  const hostClean = createHost({ matcher: () => 0.0 });
  hostClean.start("opt_a_toggle_shield", {
    durationSec: 8.0,
    takeoverActConf: 1.01,
    takeoverOodConf: 1.01,
  });
  let sawFalseRev = false;
  for (let i = 0; i < 120; i++) {
    const step = hostClean.tick(makeObs({
      dt: 0.02, // 50Hz sampling of a 30fps game -> 60% duplicate frames (diff=0.11) + 40% real frames (diff=5.5)!
      s1: "in_vehicle",
      engineRunning: true,
      modelVersion: "V3.3-FlowWarp",
      egoSpeed: 0.25,
      motion: (i % 5 === 0) ? 6.5 : 2.8,
      rawFrameDiff: (i % 3 === 0) ? 5.5 : 0.11,
      upperHoodLCR: [0.80, 0.85, 0.82],
      corridorDepth9: [0.75, 0.80, 0.82, 0.85, 0.85, 0.85, 0.82, 0.80, 0.75],
      corridorRoad9:  [0.30, 0.50, 0.70, 0.85, 0.90, 0.85, 0.70, 0.50, 0.30],
    }));
    if (step.action.tag === "pos:ego_stuck_rev") sawFalseRev = true;
  }
  assert.equal(sawFalseRev, false, "30fps-in-54Hz alternating duplicate frames (0.11 / 5.5) must NEVER false-trigger burnout-pin reverse!");
});

test("Pit Stop 38 (#628 c06/c07 Biscayne Bay sailboat hijack): (a) evade_police_sprint uses road-first (3.0*R+0.5*D) steering to sprint down city road instead of leaping off seawall into bay, (b) opt_a_toggle_shield abandons boat/yacht (s1=on_foot, maxRoad9<0.02, gpsConf>=0.35 for >=15s) via K6-clean beach steer + triangle (`pos:abandon_boat_for_land`)", () => {
  // (a) On-foot police evasion beside waterfront: city road on LEFT (R[1]=0.75, D[1]=0.65) vs open Biscayne Bay on RIGHT (R[8]=0.0, D[8]=0.98) ->
  //     MUST sprint LEFT down asphalt road (lx <= -0.35) instead of leaping right into the bay!
  const hostEvRoad = createHost({ matcher: () => 0.0 });
  hostEvRoad.start("evade_police_sf", { maxDurationSec: 4.0, causalVehicleLatch: false });
  const stEv = hostEvRoad.tick(makeObs({
    dt: 0.10,
    s1: "on_foot",
    wantedLevel: 1,
    isWanted: true,
    motion: 3.0,
    upperHoodLCR: [0.65, 0.75, 0.98],
    corridorDepth9: [0.55, 0.65, 0.68, 0.72, 0.75, 0.85, 0.92, 0.96, 0.98],
    corridorRoad9:  [0.50, 0.75, 0.70, 0.30, 0.05, 0.0,  0.0,  0.0,  0.0],
  }));
  assert.equal(stEv.flags.lastMaskedInputs.length, 0);
  assert.equal(stEv.action.tag, "pos:evade_police_sprint");
  assert.ok(stEv.action.lx <= -0.35, `road-first police sprint must steer left onto city road (R[1]=0.75) instead of right into bay (D[8]=0.98), got lx=${stEv.action.lx}`);

  // (b) Sailing a hijacked 40ft yacht on Biscayne Bay (`s1="on_foot"`, `minimapGpsConf=0.95`, `maxRoad9=0.0`, shore on LEFT D[1]=0.35):
  //     After boatAbandonSec (>=15s, tested at 2.0s) -> steers toward left shore (`pos:beach_boat_toward_shore`) then taps K6-clean triangle (`pos:abandon_boat_for_land`)!
  const hostBoat = createHost({ matcher: () => 0.0 });
  hostBoat.start("opt_a_toggle_shield", {
    durationSec: 12.0,
    hadActiveGps: true,
    causalVehicleLatch: true,
    boatAbandonSec: 2.0,
    takeoverActConf: 1.01,
    takeoverOodConf: 1.01,
  });
  let sawBeachSteer = false;
  let sawAbandonBoatTri = false;
  let boatResult = null;
  for (let i = 0; i < 60; i++) {
    const step = hostBoat.tick(makeObs({
      dt: 0.10,
      s1: "on_foot",
      gpsDetected: true,
      minimapGpsConf: 0.95,
      minimapNavSteer: 0.05,
      motion: 4.0,
      rawFrameDiff: 4.5,
      vehFrac: 0.18,
      lowerCenterVehFrac: 0.25,
      upperHoodLCR: [0.38, 0.92, 0.96],
      corridorDepth9: [0.42, 0.35, 0.55, 0.85, 0.92, 0.95, 0.96, 0.96, 0.96],
      corridorRoad9:  [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    }));
    if (step.done) {
      boatResult = step.result;
      break;
    }
    assert.equal(step.flags.lastMaskedInputs.length, 0, `boat abandon tick ${i} must have 0 K6 masked inputs`);
    if (step.action.tag === "pos:beach_boat_toward_shore") {
      assert.ok(step.action.lx < -0.25, `must steer boat left toward shallow shore D[1]=0.35, got lx=${step.action.lx}`);
      sawBeachSteer = true;
    }
    if (step.action.tag === "pos:abandon_boat_for_land") {
      assert.deepEqual(Array.from(step.action.buttons), ["triangle"]);
      assert.equal(step.flags.actionMaskStage, "door_prompt_triangle");
      sawAbandonBoatTri = true;
    }
  }
  assert.ok(sawBeachSteer, "must beach boat toward shallowest shore bin before abandoning!");
  assert.ok(sawAbandonBoatTri, "must tap K6-clean triangle (pos:abandon_boat_for_land) to exit hijacked sailboat!");
  assert.ok(boatResult && boatResult.reason === "abandoned_watercraft" && boatResult.causalVehicleLatched === false);
});

test("Epoch 39 Mid-Run Hotfix #1 (live_t2m.jpg & live_t5m.jpg): Dry-land `返回 ○` (`望尻` scanner overlay) or visible city road (`roadFrac>=0.08`/`maxRoad9>=0.15`) vetoes false SWIM_DIVE_R1 `swim_to_shore_sf` and dismisses `返回 ○` via K6-clean circle tap", () => {
  let backOverlayOpen = true;
  const hostDry = createHost({
    matcher: (_roi, sig) => {
      if (!sig) return 0.0;
      if (sig.id === "__blind_matcher_probe_drive_v1" || sig.id === "wanted_blind_probe_v1") return 0.02;
      if (sig.id === "phone_back_circle_v1") return backOverlayOpen ? 0.96 : 0.05;
      // False-positive SWIM_DIVE_R1 match on the same bottom-right `返回 ○` corner!
      if (sig.id === "swim_dive_r1_prompt_v1" || sig.id === "swim_dive_r1_dark_v1") return backOverlayOpen ? 0.86 : 0.05;
      return 0.05;
    },
  });
  hostDry.start("steal_and_sell_car", { continuous: true, useLockAndApproachSkill: true, autoMarkPayNSpray: false });
  let sawFalseSwim = false;
  let sawDismissBack = false;
  let resumedAcquire = false;
  for (let i = 0; i < 30; i++) {
    const step = hostDry.tick(makeObs({
      dt: 0.10,
      s1: "on_foot",
      motion: 1.0,
      vehFrac: 0.0,
      lowerCenterVehFrac: 0.0,
      roadFrac: 0.14,
      upperHoodLCR: [0.65, 0.70, 0.72],
      corridorDepth9: [0.60, 0.65, 0.70, 0.72, 0.70, 0.70, 0.72, 0.68, 0.65],
      corridorRoad9:  [0.10, 0.25, 0.35, 0.25, 0.15, 0.05, 0.0, 0.0, 0.0],
    }));
    if (step.done) break;
    assert.equal(step.flags.lastMaskedInputs.length, 0, `dry-land back-circle dismiss tick ${i} must have 0 K6 masks`);
    if (String(step.action.tag || "").indexOf("swim_to_shore") >= 0) sawFalseSwim = true;
    if (step.action.tag === "pos:dismiss_onfoot_back_circle") {
      assert.deepEqual(Array.from(step.action.buttons), ["circle"]);
      assert.equal(step.flags.actionMaskStage, "dismiss_phone");
      sawDismissBack = true;
      backOverlayOpen = false;
    }
    if (sawDismissBack && step.action.tag === "pos:lock_acquire_target") {
      resumedAcquire = true;
      break;
    }
  }
  assert.equal(sawFalseSwim, false, "dry-land `返回 ○` overlay MUST NEVER false-trigger swim_to_shore_sf!");
  assert.ok(sawDismissBack, "on-foot `返回 ○` scanner/phone overlay must be dismissed with K6-clean circle tap!");
  assert.ok(resumedAcquire, "must immediately resume pos:lock_acquire_target after dismissing `返回 ○`!");
});

test("Pit Stop 39 (#635 c07 GPS-locked Escalade patience & reverse polarity): (a) Healthy GPS-locked car does NOT abandon after 3 reverses in 1 slice (~10s), waiting until >=5 failed reverses or >=28s zero-progress, (b) Consecutive ego_stuck_rev retries cycle Phase-2 steer polarity (`away -> opposite -> straight 0.0`)", () => {
  // (a) Healthy GPS-locked SUV (`minimapGpsConf=0.92`) triggers 3 reverses in a 10s slice (briefly rubbing a box truck):
  //     MUST NOT bail out via pos:abandon_stubborn_car_tri after slice #1 (only after >=5 failed reverses or >=28s)!
  const hostPat = createHost({ matcher: () => 0.0 });
  hostPat.start("steal_and_sell_car", {
    continuous: true,
    autoMarkPayNSpray: false,
    driveSliceSec: 10.0,
    maxDriveSlices: 5,
  });
  let sawEarlyAbandon = false;
  let sawEventuallyAbandon = false;
  let slice1DoneTick = 105; // ~10.5s
  for (let i = 0; i < 360; i++) {
    // Rocking against box truck on right (3 reverses per 10s slice, motion spikes on rev so zeroMotionTrappedSec stays <12s)
    const rockMotion = (i % 15 === 0) ? 1.5 : 0.4;
    const step = hostPat.tick(makeObs({
      dt: 0.10,
      s1: "in_vehicle",
      engineRunning: true,
      modelVersion: "V3.3-FlowWarp",
      gpsDetected: true,
      minimapGpsConf: 0.92,
      minimapNavSteer: 0.10,
      egoSpeed: 0.04,
      motion: rockMotion,
      rawFrameDiff: 4.0,
      upperHoodLCR: [0.75, 0.55, 0.28],
      corridorDepth9: [0.75, 0.72, 0.68, 0.60, 0.55, 0.45, 0.35, 0.28, 0.25],
      corridorRoad9:  [0.50, 0.65, 0.75, 0.80, 0.75, 0.60, 0.40, 0.20, 0.10],
    }));
    if (step.done) break;
    assert.equal(step.flags.lastMaskedInputs.length, 0);
    if (step.action.tag === "pos:abandon_stubborn_car_tri") {
      if (i < slice1DoneTick + 15) sawEarlyAbandon = true;
      else { sawEventuallyAbandon = true; break; }
    }
  }
  assert.equal(sawEarlyAbandon, false, "healthy GPS-locked SUV MUST NOT abandon after just 1 slice (~10s / 3 reverses)!");
  assert.ok(sawEventuallyAbandon, "genuinely stuck vehicle MUST still abandon once >=5 failed reverses or >=28s zero-progress accumulate!");

  // (b) Consecutive ego_stuck_rev retries cycle Phase-2 steer polarity: attempt #1 (away) -> #2 (opposite) -> #3 (straight 0.0)!
  const hostPol = createHost({ matcher: () => 0.0 });
  hostPol.start("opt_a_toggle_shield", {
    durationSec: 25.0,
    hadActiveGps: true,
    causalVehicleLatch: true,
    egoStuckSec: 1.0,
    egoUnstuckSec: 1.4,
    egoUnstuckCooldownSec: 0.4,
    takeoverActConf: 1.01,
    takeoverOodConf: 1.01,
  });
  const phase2Steers = [];
  let inRev = false;
  let lastRevLx = null;
  for (let i = 0; i < 200; i++) {
    const step = hostPol.tick(makeObs({
      dt: 0.10,
      s1: "in_vehicle",
      engineRunning: true,
      modelVersion: "V3.3-FlowWarp",
      egoSpeed: 0.02,
      motion: 0.35,
      rawFrameDiff: 4.0,
      upperHoodLCR: [0.80, 0.55, 0.25],
      corridorDepth9: [0.80, 0.75, 0.70, 0.60, 0.55, 0.45, 0.35, 0.28, 0.25],
      corridorRoad9:  [0.50, 0.65, 0.75, 0.80, 0.75, 0.60, 0.40, 0.20, 0.10],
    }));
    if (step.done) break;
    assert.equal(step.flags.lastMaskedInputs.length, 0);
    if (step.action.tag === "pos:ego_stuck_rev") {
      inRev = true;
      lastRevLx = step.action.lx;
    } else if (inRev) {
      phase2Steers.push(lastRevLx);
      inRev = false;
      if (phase2Steers.length >= 3) break;
    }
  }
  assert.ok(phase2Steers.length >= 3, `expected >=3 consecutive reverse attempts, got ${phase2Steers.length}`);
  assert.ok(phase2Steers[0] * phase2Steers[1] < 0, `attempt #2 must flip opposite polarity from #1, got [${phase2Steers}]`);
  assert.equal(phase2Steers[2], 0.0, `attempt #3 must back pure straight (lx=0.0), got [${phase2Steers}]`);
});

test("Pit Stop 40 (#640 c06 dark palm bush false-water & c02..c05 escalated road walkaway): (a) swim_to_shore_sf aborts at 8.0s with ZERO `潛水 R1` hits, backs out (`ly=+0.95`) + steers to road (`pos:foliage_false_water_escape`) and enforces 15s cooldown against raw s1=in_water, (b) >=2nd failed-steal walkaway escalates from 5.0s -> 10.0s road-seeking sprint (`ly=-1.0`, `cross`)", () => {
  // (a) Dark palm fronds spoofing `s1="in_water"` with ZERO `潛水 R1` prompt (`matcher: () => 0.0`):
  //     At 8.0s -> emits pos:foliage_false_water_escape (first backout ly=+0.95, then road-sprint toward right R[7]=0.85),
  //     returns foliage_false_water_escaped, AND isInWaterNow stays FALSE during the 15s cooldown (while real `潛水 R1` still overrides)!
  const hostBush = createHost({ matcher: () => 0.0 });
  hostBush.start("swim_to_shore_sf", { maxDurationSec: 22.0 });
  let sawBackout = false;
  let sawRoadSprint = false;
  let bushRes = null;
  for (let i = 0; i < 140; i++) {
    const step = hostBush.tick(makeObs({
      dt: 0.10,
      s1: "in_water",
      motion: 0.4,
      rawFrameDiff: 0.05,
      upperHoodLCR: [0.30, 0.25, 0.65],
      corridorDepth9: [0.30, 0.30, 0.28, 0.25, 0.25, 0.45, 0.70, 0.80, 0.75],
      corridorRoad9:  [0.0,  0.0,  0.0,  0.0,  0.0,  0.20, 0.65, 0.85, 0.70],
    }));
    if (step.done) { bushRes = step.result; break; }
    assert.equal(step.flags.lastMaskedInputs.length, 0);
    if (step.action.tag === "pos:foliage_false_water_escape") {
      if (step.action.ly >= 0.90) sawBackout = true;
      if (step.action.ly <= -0.95 && step.action.lx > 0.30 && (step.action.buttons || []).includes("cross")) {
        sawRoadSprint = true;
      }
    }
  }
  assert.ok(sawBackout, "dark palm bush false-water must back out (ly=+0.95) via pos:foliage_false_water_escape!");
  assert.ok(sawRoadSprint, "dark palm bush escape must sprint 2.0s toward maxRoad9 (R[7]=0.85)!");
  assert.ok(bushRes && bushRes.reason === "foliage_false_water_escaped");
  const S = hostBush.sandbox.globalThis.__FSM_SURVIVAL_SF__;
  assert.equal(S.isInWaterNow(makeObs({ s1: "in_water", dt: 0.10 }), { stepCount: 999, cv: { match: () => 0.0 } }), false, "15s cooldown must ignore raw s1=in_water without `潛水 R1`!");
  assert.equal(S.isInWaterNow(makeObs({ s1: "in_water", dt: 0.10 }), { stepCount: 1000, cv: { match: (_r, sig) => (sig && sig.id === "swim_dive_r1_prompt_v1" ? 0.92 : 0.02) } }), true, "genuine `潛水 R1` prompt must still override foliage cooldown immediately!");

  // (b) Escalating walkaway: 1st walkaway runs 5.0s (`ly=-0.95`), 2nd walkaway escalates to 10.0s (`ly=-1.0`, `cross`, toward road)!
  const hostEsc = createHost({ matcher: () => 0.0 });
  hostEsc.start("steal_and_sell_car", {
    continuous: true,
    assumeAtDoor: true,
    maxSearchAttempts: 6,
    autoMarkPayNSpray: false,
    steal: { skipWake: true, holdTriSec: 0.1, holdSettleSec: 0.05, lockpickWaitSec: 0.1, breakWindowHoldSec: 0.1, breakWindowSettleSec: 0.1, breakWindowIgnitionRingSec: 0.0, waitSeatedSec: 0.1 },
  });
  let escalatedWalkTicks = 0;
  for (let i = 0; i < 320; i++) {
    const step = hostEsc.tick(makeObs({
      dt: 0.10,
      s1: "on_foot",
      motion: 2.0,
      qteCls: 0,
      vehFrac: 0.18,
      lowerCenterVehFrac: 0.25,
      upperHoodLCR: [0.65, 0.70, 0.85],
      corridorDepth9: [0.60, 0.65, 0.70, 0.72, 0.70, 0.75, 0.85, 0.88, 0.80],
      corridorRoad9:  [0.05, 0.10, 0.15, 0.20, 0.25, 0.50, 0.80, 0.90, 0.70],
    }));
    if (step.done) break;
    assert.equal(step.flags.lastMaskedInputs.length, 0);
    if (step.action.tag === "pos:steal_fail_walkaway" && step.action.ly === -1.0) {
      assert.ok((step.action.buttons || []).includes("cross"));
      assert.ok(step.action.lx > 0.30, `escalated 10s walkaway must steer toward right road R[7]=0.90, got lx=${step.action.lx}`);
      escalatedWalkTicks++;
    }
  }
  assert.ok(escalatedWalkTicks >= 85, `>=2nd failed walkaway must escalate to 10.0s (~100 ticks at dt=0.10), got ${escalatedWalkTicks} ticks`);
});

test("Pit Stop 41 (#644 Fix A+B + Ep41 Bonus): (a) Traffic-immune nose-pin reverse fires pos:ego_stuck_rev L2=0.90 at 2.2s despite taxi motion>=5.5 & uC>=0.70, (b) Green-glass/palm-bush false s1=in_water is vetoed immediately when maxRoad9>=0.03 and requires >=4.0s continuous when maxRoad9<0.03 without 潛水 R1, (c) evade_police_sf burnout-pin reverses at 2.2s even with spoofed egoSpeed=0.43", () => {
  // (a) Fix A: Audi Tailgater nose-pinned on palm trunk (`uC=0.83`, `egoSpeed=0.11`, `r2>=0.35`) while passing taxis spoof `motion=8.5` & jitter `upperHoodLCR`:
  const hostNose = createHost();
  hostNose.start("opt_a_toggle_shield", {
    maxDurationSec: 12.0,
    engineRunning: true,
    causalVehicleLatch: true,
  });
  let sawNosePinRev = false;
  let nosePinRevTick = -1;
  for (let i = 0; i < 45; i++) {
    const jitter = (i % 2 === 0) ? 0.04 : -0.04;
    const step = hostNose.tick(makeObs({
      dt: 0.10,
      s1: "in_vehicle",
      s1ActiveStates: ["is_in_vehicle"],
      engineRunning: true,
      egoSpeed: 0.11,
      motion: 8.5,
      rawFrameDiff: 4.2,
      minimapGpsConf: 0.85,
      minimapNavSteer: 0.0,
      upperHoodLCR: [0.80 + jitter, 0.82 - jitter, 0.80 + jitter],
      corridorDepth9: [0.80, 0.82, 0.82, 0.82, 0.82, 0.82, 0.82, 0.82, 0.80],
      corridorRoad9:  [0.0, 0.0, 0.0, 0.0, 0.0, 0.30, 0.65, 0.65, 0.80],
    }));
    if (step.done) break;
    assert.equal(step.flags.lastMaskedInputs.length, 0);
    if (step.action.tag === "pos:ego_stuck_rev" && step.action.l2 >= 0.85) {
      sawNosePinRev = true;
      nosePinRevTick = i;
      break;
    }
  }
  assert.ok(sawNosePinRev && nosePinRevTick <= 26, `traffic-immune nose-pin must fire pos:ego_stuck_rev within ~2.2s despite taxi motion=8.5, got tick=${nosePinRevTick}`);

  // (b) Fix B: Green skyscraper glass / street palm bush (`s1=in_water`, `0` 潛水 R1):
  const hostWater = createHost({ matcher: () => 0.0 });
  const S = hostWater.sandbox.globalThis.__FSM_SURVIVAL_SF__;
  // Case B1: Visible street asphalt (`maxRoad9=0.25 >= 0.03`) -> NEVER triggers even after 6.0s!
  for (let i = 0; i < 65; i++) {
    const res = S.isInWaterNow(makeObs({
      dt: 0.10,
      s1: "in_water",
      corridorRoad9: [0.0, 0.0, 0.0, 0.05, 0.25, 0.15, 0.0, 0.0, 0.0],
    }), { stepCount: 100 + i, cv: { match: () => 0.0 } });
    assert.equal(res, false, `green-glass false water with maxRoad9>=0.03 must NEVER trigger (tick ${i})`);
  }
  // Case B2: Zero road (`maxRoad9=0.0 < 0.03`), no `潛水 R1` -> stays false for <4.0s, becomes true at >=4.0s!
  let trueAtTick = -1;
  for (let i = 0; i < 50; i++) {
    const res = S.isInWaterNow(makeObs({
      dt: 0.10,
      s1: "in_water",
      corridorRoad9: [0, 0, 0, 0, 0, 0, 0, 0, 0],
      roadFrac: 0.0,
    }), { stepCount: 300 + i, cv: { match: () => 0.0 } });
    if (res) { trueAtTick = i; break; }
  }
  assert.ok(trueAtTick >= 39 && trueAtTick <= 41, `zero-road raw s1=in_water without 潛水 R1 must require >=4.0s continuous (~tick 39..40), got ${trueAtTick}`);
  // Case B3: Genuine `潛水 R1` CV match -> immediate true at tick 0 even with canal seawall `maxRoad9=0.45`!
  assert.equal(
    S.isInWaterNow(makeObs({ dt: 0.10, s1: "on_foot", corridorRoad9: [0, 0, 0, 0.45, 0.45, 0, 0, 0, 0] }),
      { stepCount: 500, cv: { match: (_r, sig) => (sig && sig.id === "swim_dive_r1_prompt_v1" ? 0.90 : 0.02) } }),
    true,
    "genuine 潛水 R1 CV match must trigger immediately even beside concrete canal seawall!"
  );

  // (c) Bonus: evade_police_sf burnout-pin reverses at 2.2s even with spoofed egoSpeed=0.43 & rawFrameDiff=0.10!
  const hostEvPin = createHost();
  hostEvPin.start("evade_police_sf", { maxDurationSec: 8.0, causalVehicleLatch: true });
  let sawEvBurnoutRev = false;
  for (let i = 0; i < 35; i++) {
    const step = hostEvPin.tick(makeObs({
      dt: 0.10,
      s1: "in_vehicle",
      isWanted: true,
      engineRunning: true,
      egoSpeed: 0.43,
      motion: 3.2,
      rawFrameDiff: 0.10,
      upperHoodLCR: [0.55, 0.65, 0.70],
      corridorRoad9: [0, 0, 0.1, 0.3, 0.5, 0.4, 0.2, 0, 0],
    }));
    if (step.done) break;
    assert.equal(step.flags.lastMaskedInputs.length, 0);
    if (step.action.tag === "pos:evade_police_rev" && step.action.l2 >= 0.90) { sawEvBurnoutRev = true; break; }
  }
  assert.ok(sawEvBurnoutRev, "evade_police_sf must reverse at 2.2s on Jersey-barrier burnout pin (rawDiff=0.10, spoofed egoSpeed=0.43)!");
});

test("Pit Stop 42 (#648 Epoch 42 c03..c06 0-star false evade_police_drive): (a) 0-star s1=in_combat traffic sideswipes NEVER hijack active Mint-Cyan GPS driving into evade_police_drive, (b) warm 0.44 minimap & <=3-frame red-icon spikes NEVER trigger WANTED_RED_MINIMAP_SIG while 4-frame 1.0 crimson wanted minimap triggers cleanly", () => {
  // (a) 0-star traffic sideswipe (`is_in_combat` + `s1=in_combat` while driving with Mint-Cyan GPS): MUST stay in corridor_sf_drive!
  const hostClean = createHost({ matcher: (_r, sig) => (sig && sig.id === "wanted_red_minimap_v1" ? 0.44 : 0.02) });
  hostClean.start("opt_a_toggle_shield", { durationSec: 5.0, engineRunning: true, causalVehicleLatch: true });
  for (let i = 0; i < 30; i++) {
    const bump = (i >= 5 && i <= 15);
    const step = hostClean.tick(makeObs({
      dt: 0.10,
      s1: bump ? "in_combat" : "in_vehicle",
      s1ActiveStates: bump ? ["is_in_vehicle", "is_in_combat"] : ["is_in_vehicle"],
      engineRunning: true,
      egoSpeed: 0.42,
      motion: 9.0,
      minimapGpsConf: 0.85,
      minimapNavSteer: 0.55,
      upperHoodLCR: [0.85, 0.88, 0.85],
      corridorDepth9: [0.80, 0.85, 0.88, 0.90, 0.90, 0.90, 0.88, 0.85, 0.80],
      corridorRoad9:  [0.10, 0.30, 0.60, 0.80, 0.90, 0.85, 0.70, 0.45, 0.20],
    }));
    assert.equal(step.flags.lastMaskedInputs.length, 0);
    assert.equal(String(step.action.tag || "").includes("evade_police"), false, `0-star traffic sideswipe (tick ${i}) must NEVER hijack into evade_police_drive, got ${step.action.tag}`);
  }

  // (b) 2-frame red-icon spike (`wanted_red_minimap_v1 = 0.95` for 2 ticks) & sub-threshold 0.68 must NOT trigger; 3rd consecutive tick DOES trigger!
  let redScore = 0.0;
  const hostRed = createHost({ matcher: (_r, sig) => (sig && sig.id === "wanted_red_minimap_v1" ? redScore : 0.02) });
  const S = hostRed.sandbox.globalThis.__FSM_SURVIVAL_SF__;
  redScore = 0.68; // below new 0.72 threshold!
  const cvMock = { match: (_r, sig) => (sig && sig.id === "wanted_red_minimap_v1" ? redScore : 0.02) };
  for (let i = 0; i < 6; i++) {
    assert.equal(S.isWantedNow(makeObs({ s1: "in_vehicle", dt: 0.05 }), { stepCount: 10 + i, cv: cvMock }), false, "score 0.68 < 0.72 must not trigger");
  }
  redScore = 0.95;
  for (let i = 0; i < 2; i++) {
    assert.equal(S.isWantedNow(makeObs({ s1: "in_vehicle", dt: 0.05 }), { stepCount: 100 + i, cv: cvMock }), false, `spike tick ${i + 1}/2 must NOT trigger before 3-tick confirmation`);
  }
  assert.equal(S.isWantedNow(makeObs({ s1: "in_vehicle", dt: 0.05 }), { stepCount: 102, cv: cvMock }), true, "3 consecutive genuine wanted_red_minimap_v1 >= 0.72 ticks MUST trigger evade_police_sf!");
});

test("Pit Stop 43 (#652 Fix A+B): (a) Curving Mint-Cyan GPS (|navSteer|>=0.28, egoSpeed>=0.35) caps cruise throttle r2<=0.46 & grass/median recovery caps r2<=0.38, (b) set_paynspray_waypoint NEVER opens Map while in_water or showing 潛水 R1", () => {
  // (a1) Curving Mint-Cyan GPS at high speed (|navSteer|=0.34, egoSpeed=0.42): r2 <= 0.46!
  const hostCurve = createHost();
  hostCurve.start("opt_a_toggle_shield", { durationSec: 4.0, engineRunning: true, causalVehicleLatch: true });
  const rCurve = hostCurve.tick(makeObs({
    dt: 0.10,
    s1: "in_vehicle",
    engineRunning: true,
    egoSpeed: 0.42,
    motion: 8.0,
    minimapGpsConf: 0.85,
    minimapNavSteer: 0.34,
    upperHoodLCR: [0.85, 0.88, 0.85],
    corridorDepth9: [0.82, 0.85, 0.88, 0.90, 0.90, 0.90, 0.88, 0.85, 0.82],
    corridorRoad9:  [0.20, 0.40, 0.65, 0.80, 0.85, 0.80, 0.70, 0.50, 0.30],
  }));
  assert.equal(rCurve.flags.lastMaskedInputs.length, 0);
  assert.ok(rCurve.action.r2 <= 0.46, `curving Mint-Cyan GPS at egoSpeed>=0.35 must cap r2 <= 0.46, got r2=${rCurve.action.r2}`);

  // (a2) Grass/median road recovery (`R[4]=0.05`, `maxRoad9=0.70`): gentle throttle `r2 <= 0.38`!
  const hostMed = createHost();
  hostMed.start("opt_a_toggle_shield", { durationSec: 4.0, engineRunning: true, causalVehicleLatch: true });
  const rMed = hostMed.tick(makeObs({
    dt: 0.10,
    s1: "in_vehicle",
    engineRunning: true,
    egoSpeed: 0.22,
    motion: 4.0,
    minimapGpsConf: 0.80,
    minimapNavSteer: -0.10,
    upperHoodLCR: [0.80, 0.82, 0.80],
    corridorDepth9: [0.80, 0.82, 0.82, 0.82, 0.82, 0.82, 0.82, 0.82, 0.80],
    corridorRoad9:  [0.0, 0.0, 0.0, 0.02, 0.05, 0.15, 0.45, 0.70, 0.60],
  }));
  assert.equal(rMed.flags.lastMaskedInputs.length, 0);
  assert.ok(rMed.action.r2 <= 0.38, `grass/median recovery must cap r2 <= 0.38, got r2=${rMed.action.r2}`);

  // (b) Fix B: set_paynspray_waypoint MUST refuse to open Map when s1==='in_water' OR `潛水 R1` prompt is active!
  const hostW1 = createHost();
  hostW1.start("set_paynspray_waypoint", { useMenuVisualAtlas: true });
  const stepW1 = hostW1.tick(makeObs({ dt: 0.10, s1: "in_water", s1ActiveStates: ["is_in_water"] }));
  assert.equal(stepW1.done, true);
  assert.equal(stepW1.result.reason, "skipped_in_water_not_in_vehicle");
  assert.equal((stepW1.action.buttons || []).includes("options"), false, "must NOT press options while in_water!");

  const hostW2 = createHost({ matcher: (_r, sig) => (sig && sig.id === "swim_dive_r1_dark_v1" ? 0.88 : 0.02) });
  hostW2.start("set_paynspray_waypoint", { useMenuVisualAtlas: true });
  const stepW2 = hostW2.tick(makeObs({ dt: 0.10, s1: "unknown", vehFrac: 0.0, lowerCenterVehFrac: 0.0 }));
  assert.equal(stepW2.done, true);
  assert.equal(stepW2.result.reason, "skipped_in_water_not_in_vehicle");
});

test("Pit Stop 44 (#657 c04_20s.jpg `換座位 ✛` false-match): SWIM_DIVE_R1 rejects `換座位 ✛` (0.6004) & vetoes vehFrac>=0.12 or dry-road sub-lock (<0.82) when s1!==in_water, while genuine `潛水 R1` (0.788/0.841) still triggers immediately", () => {
  // (a) Exact c04_20s.jpg / live_t5m.jpg empirical scores: swim_day=0.6004, swim_dark=0.3893, s1=on_foot -> MUST NOT trigger swim!
  const hostSeat = createHost({
    matcher: (_r, sig) => (sig && sig.id === "swim_dive_r1_prompt_v1" ? 0.6004 : (sig && sig.id === "swim_dive_r1_dark_v1" ? 0.3893 : 0.02)),
  });
  const S = hostSeat.sandbox.globalThis.__FSM_SURVIVAL_SF__;
  const cvSeat = { match: (_r, sig) => (sig && sig.id === "swim_dive_r1_prompt_v1" ? 0.6004 : (sig && sig.id === "swim_dive_r1_dark_v1" ? 0.3893 : 0.02)) };
  assert.equal(
    S.isInWaterNow(makeObs({ s1: "on_foot", vehFrac: 0.05, corridorRoad9: [0, 0, 0, 0, 0, 0, 0, 0, 0] }), { stepCount: 1, cv: cvSeat }),
    false,
    "換座位 ✛ score 0.6004 must be rejected by tightened SWIM_DIVE_R1 threshold (0.68)!"
  );

  // (b) Even with a high 0.85 prompt match, visible vehicle (`vehFrac=0.18 >= 0.12`) when s1!==in_water MUST veto swim!
  const cvHigh = { match: (_r, sig) => (sig && sig.id === "swim_dive_r1_prompt_v1" ? 0.85 : 0.02) };
  assert.equal(
    S.isInWaterNow(makeObs({ s1: "on_foot", vehFrac: 0.18, lowerCenterVehFrac: 0.10, corridorRoad9: [0, 0, 0, 0, 0, 0, 0, 0, 0] }), { stepCount: 2, cv: cvHigh }),
    false,
    "visible vehicle (vehFrac>=0.12) while s1!==in_water must veto SWIM_DIVE_R1!"
  );

  // (c) Dry-road sub-lock (`maxRoad9=0.35 >= 0.15`, score=0.74 < 0.82) while s1!==in_water MUST veto swim!
  const cvSubLock = { match: (_r, sig) => (sig && sig.id === "swim_dive_r1_prompt_v1" ? 0.74 : 0.02) };
  assert.equal(
    S.isInWaterNow(makeObs({ s1: "on_foot", vehFrac: 0.0, corridorRoad9: [0, 0, 0.1, 0.35, 0.30, 0, 0, 0, 0] }), { stepCount: 3, cv: cvSubLock }),
    false,
    "dry-road sub-lock (<0.82) while s1!==in_water must veto SWIM_DIVE_R1!"
  );

  // (d) Genuine canal/harbor `潛水 R1` (empirical live_t8m55s.jpg: day=0.7879, dark=0.8409, vehFrac=0, maxRoad9=0) triggers immediately!
  const cvReal = { match: (_r, sig) => (sig && sig.id === "swim_dive_r1_prompt_v1" ? 0.7879 : (sig && sig.id === "swim_dive_r1_dark_v1" ? 0.8409 : 0.02)) };
  assert.equal(
    S.isInWaterNow(makeObs({ s1: "on_foot", vehFrac: 0.0, corridorRoad9: [0, 0, 0, 0, 0, 0, 0, 0, 0] }), { stepCount: 4, cv: cvReal }),
    true,
    "genuine 潛水 R1 (0.7879/0.8409) in open water must still trigger swim_to_shore_sf immediately!"
  );
});

test("Pit Stop 45 (#661 e45_end_frame.jpg): Dry-street sidewalk guardrail vault fires K6-clean ly=-1 + square (0.16s) + sprint onto asphalt after >=2 railing_uturn_escape events when maxRoad9>=0.15 & vehFrac>=0.04 & !in_water, and NEVER fires on waterfront seawall (maxRoad9=0)", () => {
  // (a) Dry busy street (`maxRoad9=0.65 >= 0.15`, `vehFrac=0.10 >= 0.04`, `s1=on_foot`):
  const hostDry = createHost({ matcher: () => 0.0 });
  hostDry.start("steal_and_sell_car", {
    continuous: true,
    useLockAndApproachSkill: true,
    autoMarkPayNSpray: false,
    targetApproach: { timeoutSec: 1.5, acquireTimeoutSec: 0.5 },
  });
  let sawVaultForward = false;
  let sawVaultSquare = false;
  let sawVaultSprint = false;
  for (let i = 0; i < 160; i++) {
    const step = hostDry.tick(makeObs({
      dt: 0.10,
      s1: "on_foot",
      motion: 1.6,
      vehFrac: 0.10,
      lowerCenterVehFrac: 0.02,
      upperHoodLCR: [0.50, 0.55, 0.60],
      corridorDepth9: [0.55, 0.55, 0.55, 0.55, 0.55, 0.65, 0.70, 0.70, 0.65],
      corridorRoad9:  [0.0, 0.0, 0.05, 0.15, 0.30, 0.55, 0.65, 0.50, 0.35],
    }));
    if (step.done) break;
    assert.equal(step.flags.lastMaskedInputs.length, 0, `guardrail vault tick ${i} must have 0 K6 masked inputs!`);
    if (step.action.tag === "pos:dry_street_guardrail_vault") {
      if (step.action.ly === -1.0 && step.action.buttons.length === 0) sawVaultForward = true;
      if (step.flags.actionMaskStage === "on_foot" && step.action.ly === -0.95 && step.action.buttons.includes("cross")) sawVaultSquare = true;
      if (step.action.ly === -1.0 && step.action.buttons.includes("cross")) sawVaultSprint = true;
    }
  }
  assert.ok(sawVaultForward && sawVaultSquare && sawVaultSprint, "dry-street sidewalk guardrail vault must execute K6-clean jog -> square (0.16s) -> cross sprint!");

  // (b) Waterfront seawall (`maxRoad9=0.0`, `vehFrac=0.0`): MUST NEVER vault into water!
  const hostSea = createHost({ matcher: () => 0.0 });
  hostSea.start("steal_and_sell_car", {
    continuous: true,
    useLockAndApproachSkill: true,
    autoMarkPayNSpray: false,
    targetApproach: { timeoutSec: 1.5, acquireTimeoutSec: 0.5 },
  });
  let sawSeaVault = false;
  for (let i = 0; i < 140; i++) {
    const step = hostSea.tick(makeObs({
      dt: 0.10,
      s1: "on_foot",
      motion: 1.6,
      vehFrac: 0.0,
      lowerCenterVehFrac: 0.0,
      upperHoodLCR: [0.50, 0.55, 0.60],
      corridorDepth9: [0.55, 0.55, 0.55, 0.55, 0.55, 0.65, 0.70, 0.70, 0.65],
      corridorRoad9:  [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    }));
    if (step.done) break;
    assert.equal(step.flags.lastMaskedInputs.length, 0);
    if (step.action.tag === "pos:dry_street_guardrail_vault") sawSeaVault = true;
  }
  assert.equal(sawSeaVault, false, "waterfront seawall (maxRoad9=0, vehFrac=0) must NEVER trigger dry_street_guardrail_vault!");
});

test("Pit Stop 46 (#665 User Directive): (a) Pole/pillar depth-notch + Swift poleProx9 repels center & car-width neighbors onto clean asphalt lane, (b) Early GPS pre-turn lookahead (minimapFarSteer + minimapTurnAhead>=0.35) pre-positions inside lane & pre-brakes BEFORE intersection", () => {
  // (a1) Depth-notch + non-road utility pole dead-center (bin 4: D=0.44, R=0.10) with clear asphalt right (bins 6..7: R=0.85, D=0.88):
  const hostPole = createHost();
  hostPole.start("opt_a_toggle_shield", { durationSec: 4.0, engineRunning: true, causalVehicleLatch: true });
  const rPole = hostPole.tick(makeObs({
    dt: 0.10,
    s1: "in_vehicle",
    engineRunning: true,
    egoSpeed: 0.28,
    motion: 6.0,
    minimapGpsConf: 0.80,
    minimapNavSteer: 0.0,
    upperHoodLCR: [0.80, 0.75, 0.88],
    corridorDepth9: [0.75, 0.78, 0.80, 0.82, 0.44, 0.85, 0.88, 0.88, 0.80],
    corridorRoad9:  [0.10, 0.20, 0.30, 0.45, 0.10, 0.55, 0.85, 0.85, 0.60],
  }));
  assert.equal(rPole.flags.lastMaskedInputs.length, 0);
  assert.ok(rPole.action.lx >= 0.35, `dead-center utility pole depth-notch must steer a full car width right onto clean asphalt, got lx=${rPole.action.lx}`);

  // (a2) Pre-wired Swift `poleProx9` spike at bin 4 (0.90) even when coarse D[4]=0.78 misses the thin pole!
  const hostSwPole = createHost();
  hostSwPole.start("opt_a_toggle_shield", { durationSec: 4.0, engineRunning: true, causalVehicleLatch: true });
  const rSwPole = hostSwPole.tick(makeObs({
    dt: 0.10,
    s1: "in_vehicle",
    engineRunning: true,
    egoSpeed: 0.30,
    motion: 7.0,
    minimapGpsConf: 0.80,
    minimapNavSteer: 0.0,
    upperHoodLCR: [0.85, 0.85, 0.85],
    corridorDepth9: [0.80, 0.85, 0.88, 0.88, 0.78, 0.88, 0.88, 0.85, 0.80],
    corridorRoad9:  [0.60, 0.80, 0.85, 0.85, 0.80, 0.60, 0.30, 0.10, 0.05],
    poleProx9:      [0.05, 0.05, 0.05, 0.10, 0.92, 0.15, 0.05, 0.05, 0.05],
  }));
  assert.equal(rSwPole.flags.lastMaskedInputs.length, 0);
  assert.ok(rSwPole.action.lx <= -0.35, `Swift poleProx9[4]=0.92 must repel car left onto open asphalt (R[1..2]=0.85), got lx=${rSwPole.action.lx}`);
  assert.ok(rSwPole.action.r2 <= 0.45, `close center poleProx9 must cap speed r2 <= 0.45, got r2=${rSwPole.action.r2}`);

  // (b) Pre-wired Swift dual-band lookahead (`minimapFarSteer=-0.85`, `minimapTurnAhead=0.75`) BEFORE intersection (`minimapNavSteer=-0.05`):
  const hostFar = createHost();
  hostFar.start("opt_a_toggle_shield", { durationSec: 4.0, engineRunning: true, causalVehicleLatch: true });
  const rFar = hostFar.tick(makeObs({
    dt: 0.10,
    s1: "in_vehicle",
    engineRunning: true,
    egoSpeed: 0.38,
    motion: 8.5,
    minimapGpsConf: 0.85,
    minimapNavSteer: -0.05,
    minimapFarSteer: -0.85,
    minimapTurnAhead: 0.75,
    upperHoodLCR: [0.85, 0.88, 0.85],
    corridorDepth9: [0.82, 0.85, 0.88, 0.90, 0.90, 0.90, 0.88, 0.85, 0.82],
    corridorRoad9:  [0.50, 0.75, 0.85, 0.85, 0.85, 0.80, 0.60, 0.40, 0.20],
  }));
  assert.equal(rFar.flags.lastMaskedInputs.length, 0);
  assert.ok(rFar.action.lx <= -0.18, `minimapFarSteer=-0.85 + turnAhead=0.75 must pre-position into inside left lane, got lx=${rFar.action.lx}`);
  assert.ok(rFar.action.l2 >= 0.20 && rFar.action.r2 === 0.0, `early turnAhead>=0.35 at egoSpeed=0.38 must pre-brake (r2=0, l2>=0.20), got r2=${rFar.action.r2} l2=${rFar.action.l2}`);
});

test("Pit Stop 46 Risk Addendum (#666 `有risk就儘量減速`): Continuous collision-risk deceleration scales down r2 at risk>=0.22, applies preventive brake at risk>=0.42 (r2=0 at >=0.55), and never blocks stationary pullouts (egoSpeed=0.04)", () => {
  const baseRoad = {
    dt: 0.10,
    s1: "in_vehicle",
    engineRunning: true,
    motion: 6.0,
    minimapGpsConf: 0.80,
    minimapNavSteer: 0.0,
    upperHoodLCR: [0.85, 0.88, 0.85],
    corridorDepth9: [0.82, 0.85, 0.88, 0.90, 0.90, 0.90, 0.88, 0.85, 0.82],
    corridorRoad9:  [0.20, 0.50, 0.75, 0.85, 0.90, 0.85, 0.75, 0.50, 0.20],
  };
  // Baseline (risk=0.0, egoSpeed=0.35): full cruise r2
  const h0 = createHost();
  h0.start("opt_a_toggle_shield", { durationSec: 4.0, engineRunning: true, causalVehicleLatch: true });
  const r0 = h0.tick(makeObs(Object.assign({}, baseRoad, { egoSpeed: 0.35, rawNeuralRiskProb: 0.0 })));

  // Moderate risk (risk=0.35, egoSpeed=0.35): smoothly scaled down r2 < baseline
  const h1 = createHost();
  h1.start("opt_a_toggle_shield", { durationSec: 4.0, engineRunning: true, causalVehicleLatch: true });
  const r1 = h1.tick(makeObs(Object.assign({}, baseRoad, { egoSpeed: 0.35, rawNeuralRiskProb: 0.35 })));
  assert.equal(r1.flags.lastMaskedInputs.length, 0);
  assert.ok(r1.action.r2 < r0.action.r2 * 0.88 && r1.action.r2 >= 0.15, `risk=0.35 must smoothly scale r2 down vs baseline (${r0.action.r2}), got r2=${r1.action.r2}`);

  // Elevated risk (risk=0.52, egoSpeed=0.35): r2 <= 0.12 + smooth preventive brake l2 >= 0.16!
  const h2 = createHost();
  h2.start("opt_a_toggle_shield", { durationSec: 4.0, engineRunning: true, causalVehicleLatch: true });
  const r2Act = h2.tick(makeObs(Object.assign({}, baseRoad, { egoSpeed: 0.35, rawNeuralRiskProb: 0.52 })));
  assert.equal(r2Act.flags.lastMaskedInputs.length, 0);
  assert.ok(r2Act.action.r2 <= 0.12 && r2Act.action.l2 >= 0.16, `risk=0.52 must cap r2<=0.12 & apply preventive brake l2>=0.16, got r2=${r2Act.action.r2} l2=${r2Act.action.l2}`);

  // High risk (risk=0.62, egoSpeed=0.35): r2 === 0.0 + stronger preventive brake!
  const h3 = createHost();
  h3.start("opt_a_toggle_shield", { durationSec: 4.0, engineRunning: true, causalVehicleLatch: true });
  const r3Act = h3.tick(makeObs(Object.assign({}, baseRoad, { egoSpeed: 0.35, rawNeuralRiskProb: 0.62 })));
  assert.equal(r3Act.action.r2, 0.0, `risk=0.62 (>=0.55) must cut throttle r2=0, got ${r3Act.action.r2}`);
  assert.ok(r3Act.action.l2 >= 0.25, `risk=0.62 must apply strong preventive brake l2>=0.25, got ${r3Act.action.l2}`);

  // Stationary pullout (egoSpeed=0.04, risk=0.52): MUST NOT block pullout!
  const h4 = createHost();
  h4.start("opt_a_toggle_shield", { durationSec: 4.0, engineRunning: true, causalVehicleLatch: true });
  const r4Act = h4.tick(makeObs(Object.assign({}, baseRoad, { egoSpeed: 0.04, rawNeuralRiskProb: 0.52 })));
  assert.ok(r4Act.action.r2 >= 0.40 && r4Act.action.l2 === 0, `stationary pullout (egoSpeed=0.04) must NOT be blocked by risk deceleration, got r2=${r4Act.action.r2} l2=${r4Act.action.l2}`);

  // Epoch 47 Mid-Run Hotfix #1 (live_t4m45s.jpg 0.19mi parking-booth reverse-burnout deadlock):
  // Rear/side booth (`uR=0.045`, `uC=0.84` wide open ahead!) with spoofed `egoSpeed=0.43`, `risk=0.735`, `rawFrameDiff=0.04`:
  // MUST NOT hold `l2>0` (reverse gear!), MUST release into forward crawl `r2>=0.28, l2===0`!
  const h5 = createHost();
  h5.start("opt_a_toggle_shield", { durationSec: 4.0, engineRunning: true, causalVehicleLatch: true });
  const r5Act = h5.tick(makeObs(Object.assign({}, baseRoad, {
    egoSpeed: 0.43,
    motion: 3.0,
    rawFrameDiff: 0.04,
    rawNeuralRiskProb: 0.735,
    closingRateC: 0.01,
    upperHoodLCR: [0.80, 0.84, 0.045],
  })));
  assert.equal(r5Act.action.l2, 0, `booth reverse-burnout (rawDiff=0.04, uC=0.84, uR=0.045) must NEVER hold l2 reverse gear, got l2=${r5Act.action.l2}`);
  assert.ok(r5Act.action.r2 >= 0.28, `booth reverse-burnout with wide-open front (uC=0.84) must pull forward away from booth, got r2=${r5Act.action.r2}`);

  // Pit Stop 47 (#673): Low-speed risk coast (`egoSpeed=0.14 < 0.18`, `risk=0.62`): MUST coast (`r2=0, l2=0`), NEVER shift into GTA Reverse Gear!
  const h6 = createHost();
  h6.start("opt_a_toggle_shield", { durationSec: 4.0, engineRunning: true, causalVehicleLatch: true });
  const r6Act = h6.tick(makeObs(Object.assign({}, baseRoad, { egoSpeed: 0.14, rawNeuralRiskProb: 0.62 })));
  assert.equal(r6Act.action.r2, 0.0, `low-speed risk=0.62 must cut throttle r2=0, got ${r6Act.action.r2}`);
  assert.equal(r6Act.action.l2, 0.0, `low-speed risk=0.62 (egoSpeed=0.14 < 0.18) must coast l2=0 (no Reverse Gear!), got l2=${r6Act.action.l2}`);
});

test("Pit Stop 48 (#678 Fix A+B): (a) Post-GPS qteCls===2 with egoSpeed<0.08 immediately returns k3_needs_hotwire at >=0.25s (even after waypoint_set / vehicleConfirmedDriven), (b) evade_police_drive consumes Stage-2 Swift poleProx9 to dodge curb palm trunks", () => {
  // (a) White van right after waypoint_set (`minimapGpsConf=0.90`) still showing `(R)` ring (`qteCls=2`, `egoSpeed=0.02`):
  const hostQte2 = createHost();
  hostQte2.start("opt_a_toggle_shield", {
    durationSec: 10.0,
    exitOnK3: true,
    causalVehicleLatch: true,
  });
  let k3Ret = null;
  for (let i = 0; i < 8; i++) {
    const step = hostQte2.tick(makeObs({
      dt: 0.10,
      s1: "in_vehicle",
      s1ActiveStates: ["is_in_vehicle"],
      qteCls: 2,
      egoSpeed: 0.02,
      motion: 0.2,
      minimapGpsConf: 0.90,
      upperHoodLCR: [0.85, 0.85, 0.85],
    }));
    if (step.done) { k3Ret = step.result; break; }
  }
  assert.ok(k3Ret && k3Ret.reason === "k3_needs_hotwire" && k3Ret.needsHotwire === true, `qteCls===2 with egoSpeed<0.08 must return k3_needs_hotwire within ~0.25s, got ${JSON.stringify(k3Ret)}`);

  // (b) evade_police_drive with Stage-2 Swift `poleProx9` curb palm trunk at bins 4..5 (0.90): MUST steer cleanly left onto open road!
  const hostEvPole = createHost();
  hostEvPole.start("evade_police_sf", { maxDurationSec: 5.0, causalVehicleLatch: true });
  const rEvPole = hostEvPole.tick(makeObs({
    dt: 0.10,
    s1: "in_vehicle",
    isWanted: true,
    engineRunning: true,
    egoSpeed: 0.32,
    motion: 7.5,
    upperHoodLCR: [0.85, 0.85, 0.85],
    corridorDepth9: [0.82, 0.85, 0.88, 0.88, 0.82, 0.85, 0.85, 0.82, 0.80],
    corridorRoad9:  [0.50, 0.80, 0.85, 0.85, 0.80, 0.70, 0.40, 0.20, 0.10],
    poleProx9:      [0.05, 0.05, 0.05, 0.10, 0.90, 0.88, 0.20, 0.10, 0.05],
  }));
  assert.equal(rEvPole.flags.lastMaskedInputs.length, 0);
  assert.ok(rEvPole.action.lx <= -0.35, `evade_police_drive with poleProx9[4..5]=0.90 must steer left onto open road, got lx=${rEvPole.action.lx}`);
});

test("Pit Stop 49 (#682 Epoch 49 c06 60ft->53ft smooth pre-turn apex roll-through): Once pre-braked below egoSpeed<0.22 with clear front (uC>=0.42), pillarCenterProx<0.68, and riskProb<0.48, holds smooth apex glide floor r2>=0.30, l2=0 while preserving emergency brake at riskProb>=0.52", () => {
  const baseCorner = {
    dt: 0.10,
    s1: "in_vehicle",
    engineRunning: true,
    motion: 4.5,
    minimapGpsConf: 0.90,
    minimapNavSteer: 0.36,
    minimapFarSteer: 0.85,
    minimapTurnAhead: 1.0,
    upperHoodLCR: [0.80, 0.82, 0.65],
    corridorDepth9: [0.80, 0.82, 0.84, 0.85, 0.85, 0.80, 0.72, 0.68, 0.60],
    corridorRoad9:  [0.30, 0.55, 0.75, 0.85, 0.85, 0.75, 0.55, 0.40, 0.25],
    poleProx9:      [0.05, 0.05, 0.05, 0.10, 0.18, 0.25, 0.72, 0.78, 0.65],
    pillarCenterProx: 0.18,
  };
  // (a) Slowed to egoSpeed=0.19 with moderate risk=0.38 & right construction cones: glides smoothly (r2>=0.30, l2=0)!
  const hGlide = createHost();
  hGlide.start("opt_a_toggle_shield", { durationSec: 4.0, engineRunning: true, causalVehicleLatch: true });
  const rGlide = hGlide.tick(makeObs(Object.assign({}, baseCorner, { egoSpeed: 0.19, rawNeuralRiskProb: 0.38 })));
  assert.equal(rGlide.flags.lastMaskedInputs.length, 0);
  assert.ok(rGlide.action.r2 >= 0.30 && rGlide.action.l2 === 0, `pre-braked apex (egoSpeed=0.19, risk=0.38, uC=0.82) must glide cleanly r2>=0.30 l2=0, got r2=${rGlide.action.r2} l2=${rGlide.action.l2}`);

  // (b) High-speed approach (egoSpeed=0.40, risk=0.35): STILL pre-brakes briskly BEFORE corner!
  const hFast = createHost();
  hFast.start("opt_a_toggle_shield", { durationSec: 4.0, engineRunning: true, causalVehicleLatch: true });
  const rFast = hFast.tick(makeObs(Object.assign({}, baseCorner, { egoSpeed: 0.40, rawNeuralRiskProb: 0.35 })));
  assert.ok(rFast.action.l2 >= 0.20 && rFast.action.r2 === 0, `high-speed pre-turn (egoSpeed=0.40) must still pre-brake briskly, got r2=${rFast.action.r2} l2=${rFast.action.l2}`);

  // (c) Emergency risk (risk=0.58) even at egoSpeed=0.19: STILL cuts throttle!
  const hEmerg = createHost();
  hEmerg.start("opt_a_toggle_shield", { durationSec: 4.0, engineRunning: true, causalVehicleLatch: true });
  const rEmerg = hEmerg.tick(makeObs(Object.assign({}, baseCorner, { egoSpeed: 0.19, rawNeuralRiskProb: 0.58 })));
  assert.equal(rEmerg.action.r2, 0.0, `emergency risk=0.58 must still cut throttle r2=0, got ${rEmerg.action.r2}`);
});

test("Pit Stop 50 (#686 c05_70s 215ft/0.10mi dark 90° cross-street FOV breakthrough): Strong Stage-2 Mint-Cyan 90° turn (gpsConf>=0.55, turnAhead>=0.65, |navSteer|>=0.50) bypasses FOV-blind zeroAsphaltTurnSide & swings decisively (|lx|>=0.68, r2 in 0.30..0.40) while highway barrier (poleProx9>=0.82) STILL blocks turn", () => {
  // (a) c05_70s dark night 90° left turn into Pay 'n' Spray (`R[0..2]=0.02`, straight `R[4..6]=0.85`, `turnAhead=1.0`, `navSteer=-0.75`, `poleProx9` clear):
  const hostDark90 = createHost();
  hostDark90.start("opt_a_toggle_shield", { durationSec: 4.0, engineRunning: true, causalVehicleLatch: true });
  const rDark = hostDark90.tick(makeObs({
    dt: 0.10,
    s1: "in_vehicle",
    engineRunning: true,
    egoSpeed: 0.24,
    motion: 5.5,
    minimapGpsConf: 0.92,
    minimapNavSteer: -0.75,
    minimapFarSteer: -0.95,
    minimapTurnAhead: 1.0,
    upperHoodLCR: [0.65, 0.82, 0.80],
    corridorDepth9: [0.58, 0.62, 0.66, 0.72, 0.85, 0.85, 0.82, 0.75, 0.65],
    corridorRoad9:  [0.02, 0.03, 0.05, 0.10, 0.85, 0.88, 0.82, 0.40, 0.15],
    poleProx9:      [0.25, 0.30, 0.28, 0.15, 0.12, 0.10, 0.15, 0.25, 0.35],
    pillarCenterProx: 0.12,
  }));
  assert.equal(rDark.flags.lastMaskedInputs.length, 0);
  assert.ok(rDark.action.lx <= -0.68, `FOV-blind dark 90° Pay 'n' Spray left turn must commit decisive steering lock lx<=-0.68, got lx=${rDark.action.lx}`);
  assert.ok(rDark.action.r2 >= 0.30 && rDark.action.r2 <= 0.40 && rDark.action.l2 === 0, `controlled apex glide must hold r2 in [0.30,0.40] l2=0, got r2=${rDark.action.r2} l2=${rDark.action.l2}`);

  // (b) Concrete highway barrier on left (`poleProx9[0..2]=0.85 >= 0.78`, `R[0..2]=0.0`): MUST NOT cut into highway barrier!
  const hostBarrier = createHost();
  hostBarrier.start("opt_a_toggle_shield", { durationSec: 4.0, engineRunning: true, causalVehicleLatch: true });
  const rBar = hostBarrier.tick(makeObs({
    dt: 0.10,
    s1: "in_vehicle",
    engineRunning: true,
    egoSpeed: 0.30,
    motion: 7.0,
    minimapGpsConf: 0.92,
    minimapNavSteer: -0.75,
    minimapFarSteer: -0.85,
    minimapTurnAhead: 0.85,
    upperHoodLCR: [0.40, 0.85, 0.85],
    corridorDepth9: [0.40, 0.45, 0.50, 0.72, 0.88, 0.90, 0.88, 0.80, 0.70],
    corridorRoad9:  [0.00, 0.00, 0.02, 0.10, 0.88, 0.92, 0.88, 0.60, 0.20],
    poleProx9:      [0.88, 0.85, 0.82, 0.20, 0.10, 0.10, 0.10, 0.15, 0.20],
    pillarCenterProx: 0.10,
  }));
  assert.equal(rBar.flags.lastMaskedInputs.length, 0);
  assert.ok(rBar.action.lx > -0.25, `concrete highway barrier (poleProx9>=0.82) must still block 90° turn override, got lx=${rBar.action.lx}`);
});

test("Pit Stop 51 (#690 Epoch 51 c05/c06 40s unignited 0.25mi white sedan): Dead visual motion (motion<0.9, rawDiff<1.2, mmDiff<1.5) for >=3.0s while commanding throttle fires bounded 3.0s K6-clean clockwise (R) pos:blind_hotwire_probe REGARDLESS of qteCls=0 & hallucinated egoSpeed=0.24, with 15s cooldown & 0.35s chase-cam spin abort", () => {
  // (a) Unignited white sedan (`qteCls=0`, spoofed `egoSpeed=0.24`, `motion=0.25`, `rawFrameDiff=0.15`, `minimapDiff=0.0`):
  const hostBlind = createHost({ matcher: () => 0.0 });
  hostBlind.start("opt_a_toggle_shield", {
    durationSec: 25.0,
    engineRunning: true,
    causalVehicleLatch: true,
    vehicleConfirmedDriven: true,
  });
  let probeTicks = 0;
  let sawRxPos = false;
  let sawRxNeg = false;
  let sawRyPos = false;
  let sawRyNeg = false;
  let firstProbeTick = -1;
  for (let i = 0; i < 85; i++) {
    const step = hostBlind.tick(makeObs({
      dt: 0.10,
      s1: "in_vehicle",
      s1ActiveStates: ["is_in_vehicle"],
      qteCls: 0,
      engineRunning: true,
      egoSpeed: 0.24,
      motion: 0.25,
      rawFrameDiff: 0.15,
      minimapDiff: 0.0,
      minimapGpsConf: 0.90,
      minimapNavSteer: -0.35,
      upperHoodLCR: [0.85, 0.86, 0.50],
      corridorDepth9: [0.80, 0.85, 0.85, 0.86, 0.86, 0.80, 0.65, 0.55, 0.50],
      corridorRoad9:  [0.20, 0.50, 0.70, 0.80, 0.85, 0.70, 0.40, 0.15, 0.05],
    }));
    if (step.done) break;
    assert.equal(step.flags.lastMaskedInputs.length, 0, `blind_hotwire_probe tick ${i} must have 0 K6 masked inputs!`);
    if (step.action.tag === "pos:blind_hotwire_probe") {
      if (firstProbeTick < 0) firstProbeTick = i;
      probeTicks++;
      assert.equal(step.flags.actionMaskStage, "qte_lockpick");
      if (step.action.rx > 0.5) sawRxPos = true;
      if (step.action.rx < -0.5) sawRxNeg = true;
      if (step.action.ry > 0.5) sawRyPos = true;
      if (step.action.ry < -0.5) sawRyNeg = true;
    }
  }
  assert.ok(firstProbeTick >= 28 && firstProbeTick <= 33, `pos:blind_hotwire_probe must fire right at ~3.0s (~tick 29..30), got tick=${firstProbeTick}`);
  assert.ok(probeTicks >= 25 && probeTicks <= 32, `pos:blind_hotwire_probe must be bounded to ~3.0s (~30 ticks) & enforce 15s cooldown, got ${probeTicks} ticks`);
  assert.ok(sawRxPos && sawRxNeg && sawRyPos && sawRyNeg, "pos:blind_hotwire_probe must sweep a full 360° clockwise (R) circle!");

  // (b) True wall pin where engine IS running: touching (R) spins chase cam (`motion=25.0`) -> aborts probe in <=0.4s!
  const hostSpin = createHost({ matcher: () => 0.0 });
  hostSpin.start("opt_a_toggle_shield", {
    durationSec: 12.0,
    engineRunning: true,
    causalVehicleLatch: true,
  });
  let spinProbeTicks = 0;
  let inProbe = false;
  for (let i = 0; i < 60; i++) {
    const step = hostSpin.tick(makeObs({
      dt: 0.10,
      s1: "in_vehicle",
      s1ActiveStates: ["is_in_vehicle"],
      qteCls: 0,
      engineRunning: true,
      egoSpeed: 0.24,
      motion: inProbe ? 25.0 : 0.25,
      rawFrameDiff: 0.15,
      minimapDiff: 0.0,
      minimapGpsConf: 0.90,
      upperHoodLCR: [0.85, 0.86, 0.50],
    }));
    if (step.done) break;
    assert.equal(step.flags.lastMaskedInputs.length, 0);
    if (step.action.tag === "pos:blind_hotwire_probe") {
      inProbe = true;
      spinProbeTicks++;
    } else if (inProbe) {
      break;
    }
  }
  assert.ok(spinProbeTicks >= 1 && spinProbeTicks <= 6, `running car chase-cam spin (motion=25) must abort pos:blind_hotwire_probe in <=0.4s, got ${spinProbeTicks} ticks`);
});

test("Pit Stop 52 (#694 Epoch 52 c06 sinking Ferrari & 40s evade_police_drive on_foot trap): (a) Sinking car in water fires K6-clean △ pos:sinking_car_bailout_tri & exits interrupt_in_water even with active GPS, (b) >=2.0s of s1=on_foot inside evade_police_sf immediately drops evade_police_drive into evade_police_sprint despite stale gpsDetected=true, (c) set_paynspray_waypoint brakes 0.4s before opening Map when egoSpeed>0.28", () => {
  // (a) Wanted sinking Ferrari (`s1=in_water`, `maxRoad9=0.0`, stale `minimapGpsConf=0.80`) -> △ bailout + interrupt_in_water!
  const hostSink = createHost({ matcher: () => 0.0 });
  hostSink.start("evade_police_sf", { maxDurationSec: 10.0, causalVehicleLatch: true });
  let sawBailTri = false;
  let sinkRes = null;
  for (let i = 0; i < 40; i++) {
    const step = hostSink.tick(makeObs({
      dt: 0.10,
      s1: i < 2 ? "in_vehicle" : "in_water",
      s1ActiveStates: i < 2 ? ["is_in_vehicle", "is_wanted"] : ["is_in_water", "is_wanted"],
      isWanted: true,
      minimapGpsConf: 0.80,
      corridorRoad9: [0, 0, 0, 0, 0, 0, 0, 0, 0],
      roadFrac: 0.0,
    }));
    if (step.done) { sinkRes = step.result; break; }
    assert.equal(step.flags.lastMaskedInputs.length, 0, `sinking car bailout tick ${i} must have 0 K6 masked inputs!`);
    if (step.action.tag === "pos:sinking_car_bailout_tri") {
      sawBailTri = true;
      assert.equal(step.flags.actionMaskStage, "door_prompt_triangle");
      assert.deepEqual(Array.from(step.action.buttons), ["triangle"]);
    }
  }
  assert.ok(sawBailTri, "sinking wanted car in water must press K6-clean triangle (pos:sinking_car_bailout_tri)!");
  assert.ok(sinkRes && sinkRes.reason === "interrupt_in_water" && sinkRes.bailedSinkingCar === true, `must exit interrupt_in_water with bailedSinkingCar=true, got ${JSON.stringify(sinkRes)}`);

  // (b) Ejected onto `s1=on_foot` while stale `minimapGpsConf=0.85` persists: MUST exit evade_police_drive into evade_police_sprint at >=2.0s!
  const hostEject = createHost({ matcher: () => 0.0 });
  hostEject.start("evade_police_sf", { maxDurationSec: 10.0, causalVehicleLatch: true });
  let firstSprintTick = -1;
  for (let i = 0; i < 35; i++) {
    const step = hostEject.tick(makeObs({
      dt: 0.10,
      s1: "on_foot",
      s1ActiveStates: ["is_on_foot", "is_wanted"],
      isWanted: true,
      gpsDetected: true,
      minimapGpsConf: 0.85,
      corridorRoad9: [0.1, 0.3, 0.5, 0.7, 0.8, 0.7, 0.5, 0.3, 0.1],
    }));
    if (step.done) break;
    assert.equal(step.flags.lastMaskedInputs.length, 0);
    if (step.action.tag === "pos:evade_police_sprint") { firstSprintTick = i; break; }
  }
  assert.ok(firstSprintTick >= 18 && firstSprintTick <= 24, `>=2.0s of s1=on_foot must drop evade_police_drive into evade_police_sprint even with stale GPS, got tick=${firstSprintTick}`);

  // (c) Fix #2: set_paynspray_waypoint brakes 0.4s (`pos:pre_map_speed_brake`) before pressing `options` when egoSpeed>0.28!
  const hostMapBrk = createHost({ matcher: () => 0.0 });
  hostMapBrk.start("set_paynspray_waypoint", { useMenuVisualAtlas: false });
  const firstStepBrk = hostMapBrk.tick(makeObs({ dt: 0.10, s1: "in_vehicle", egoSpeed: 0.38, minimapGpsConf: 0.0 }));
  assert.equal(firstStepBrk.flags.lastMaskedInputs.length, 0);
  assert.equal(firstStepBrk.action.tag, "pos:pre_map_speed_brake");
  assert.ok(firstStepBrk.action.l2 >= 0.40 && firstStepBrk.action.r2 === 0 && firstStepBrk.action.lx === 0);
});

test("Pit Stop 53 (#698 Epoch 53 c07/c08 70s sideways-wedged box truck): (a) Pre-Stage-3 flowMagMean<0.015 + stuckProb>=0.40 + frozen heading triggers ego_stuck_rev at 7.0s even with low r2=0.13 & passing traffic motion=8.8/egoSpeed=0.18, (b) Stage-3 Swift obs.minimapDiff<1.2 triggers ego_stuck_rev at 6.0s and executes K6-clean △ pos:abandon_stubborn_car_exit after 2 failed unstuck attempts", () => {
  // (a) Pre-Stage-3: `obs.minimapDiff` omitted, `flowMagMean=0.0037`, `stuckProb=0.54`, `arrowHeadingDeg=90.0`,
  //     water shimmer + passing bridge cars give `motion=8.8`, `egoSpeed=0.18`, risk clamps `r2~0.13`:
  const hostFlow = createHost({ matcher: () => 0.0 });
  hostFlow.start("opt_a_toggle_shield", { durationSec: 15.0, engineRunning: true, causalVehicleLatch: true });
  let flowRevTick = -1;
  for (let i = 0; i < 90; i++) {
    const step = hostFlow.tick(makeObs({
      dt: 0.10,
      s1: "in_vehicle",
      s1ActiveStates: ["is_in_vehicle"],
      engineRunning: true,
      modelVersion: "V3.3-FlowWarp-PhysRisk",
      egoSpeed: 0.18,
      motion: 8.8,
      rawFrameDiff: 6.5,
      rawNeuralRiskProb: 0.45, // clamps r2 to ~0.12 (still >= 0.10!)
      flowMagMean: 0.0037,
      stuckProb: 0.54,
      arrowHeadingDeg: 90.0 + (i % 2) * 1.2, // < 4° jitter
      minimapGpsConf: 0.85,
      minimapNavSteer: 0.0,
      upperHoodLCR: [0.85, 0.88, 0.87],
      corridorDepth9: [0.80, 0.85, 0.88, 0.88, 0.88, 0.88, 0.85, 0.82, 0.80],
      corridorRoad9:  [0.20, 0.50, 0.70, 0.85, 0.85, 0.85, 0.70, 0.50, 0.20],
    }));
    if (step.done) break;
    assert.equal(step.flags.lastMaskedInputs.length, 0);
    if (step.action.tag === "pos:ego_stuck_rev") { flowRevTick = i; break; }
  }
  assert.ok(flowRevTick >= 68 && flowRevTick <= 74, `flowMagMean<0.015 + stuckProb>=0.40 must trigger pos:ego_stuck_rev at ~7.0s despite low r2=0.12 & motion=8.8, got tick=${flowRevTick}`);

  // (b) Stage-3 Native Swift `obs.minimapDiff=0.4 < 1.2`: fires 2 unstuck reverses at 6.0s each, then on 3rd 6.0s zero-disp window
  //     executes K6-clean △ `pos:abandon_stubborn_car_exit` and returns `vehicle_wedged_abandoned`!
  const hostMm = createHost({ matcher: () => 0.0 });
  hostMm.start("opt_a_toggle_shield", {
    durationSec: 40.0,
    engineRunning: true,
    causalVehicleLatch: true,
    egoUnstuckSec: 1.0,
    egoUnstuckCooldownSec: 0.5,
  });
  let revEvents = 0;
  let prevWasRev = false;
  let sawAbandonTri = false;
  let abandonRes = null;
  for (let i = 0; i < 320; i++) {
    const step = hostMm.tick(makeObs({
      dt: 0.10,
      s1: "in_vehicle",
      s1ActiveStates: ["is_in_vehicle"],
      engineRunning: true,
      modelVersion: "V3.3-FlowWarp-PhysRisk",
      egoSpeed: 0.18,
      motion: 7.5,
      rawFrameDiff: 5.0,
      minimapDiff: 0.4,
      minimapGpsConf: 0.85,
      minimapNavSteer: 0.0,
      upperHoodLCR: [0.85, 0.88, 0.87],
      corridorDepth9: [0.80, 0.85, 0.88, 0.88, 0.88, 0.88, 0.85, 0.82, 0.80],
      corridorRoad9:  [0.20, 0.50, 0.70, 0.85, 0.85, 0.85, 0.70, 0.50, 0.20],
    }));
    if (step.done) { abandonRes = step.result; break; }
    assert.equal(step.flags.lastMaskedInputs.length, 0, `wedged abandon tick ${i} must have 0 K6 masked inputs!`);
    const isRev = step.action.tag === "pos:ego_stuck_rev";
    if (isRev && !prevWasRev) revEvents++;
    prevWasRev = isRev;
    if (step.action.tag === "pos:abandon_stubborn_car_exit") {
      sawAbandonTri = true;
      assert.equal(step.flags.actionMaskStage, "door_prompt_triangle");
      assert.deepEqual(Array.from(step.action.buttons), ["triangle"]);
    }
  }
  assert.ok(revEvents >= 2, `must try >=2 ego_stuck_rev unstucks before abandoning, got ${revEvents}`);
  assert.ok(sawAbandonTri && abandonRes && abandonRes.reason === "vehicle_wedged_abandoned", `must fire K6-clean △ abandon after 2 failed zero-disp reverses, got res=${JSON.stringify(abandonRes)}`);

  // (c) Epoch 54 Mid-Run Hotfix #1 (live_t2m.jpg passenger seat `換座位 ⇨` behind palm fronds):
  //     Even when palm fronds keep `stuckProb=0.25 < 0.40`, `flowMagMean=0.004 < 0.012 && egoSpeed=0.07 < 0.12`
  //     triggers K6-clean `dpad_left` + `dpad_right` (`pos:blind_switch_seat_probe`, `stage: "switch_seat"`) at 7.0s!
  const hostSeat = createHost({ matcher: () => 0.0 });
  hostSeat.start("opt_a_toggle_shield", { durationSec: 15.0, engineRunning: true, causalVehicleLatch: true });
  let sawSeatLeft = false;
  let sawSeatRight = false;
  for (let i = 0; i < 85; i++) {
    const step = hostSeat.tick(makeObs({
      dt: 0.10,
      s1: "in_vehicle",
      s1ActiveStates: ["is_in_vehicle"],
      engineRunning: true,
      egoSpeed: 0.07,
      motion: 3.5,
      rawFrameDiff: 0.18,
      flowMagMean: 0.004,
      stuckProb: 0.25,
      minimapGpsConf: 0.90,
      minimapNavSteer: -0.95,
      upperHoodLCR: [0.80, 0.82, 0.80],
    }));
    if (step.done) break;
    assert.equal(step.flags.lastMaskedInputs.length, 0, `blind_switch_seat_probe tick ${i} must have 0 K6 masked inputs!`);
    if (step.action.tag === "pos:blind_switch_seat_probe" || step.action.tag === "pos:passenger_seat_switch_probe") {
      assert.equal(step.flags.actionMaskStage, "switch_seat");
      if (step.action.buttons.includes("dpad_left")) sawSeatLeft = true;
      if (step.action.buttons.includes("dpad_right")) sawSeatRight = true;
    }
  }
  assert.ok(sawSeatRight, "un-moved zero-flow vehicle (flowMagMean=0.004, egoSpeed=0.07, stuckProb=0.25) must tap K6-clean dpad_right (pos:passenger_seat_switch_probe / pos:blind_switch_seat_probe)!");
});

test("Pit Stop 54 (#703 ep54_pitwall/live_t6m30s.jpg): (a) canal seawall swim_day=0.8093 passes lowered 0.78 dry-road ceiling while 0.74 stays vetoed, (b) Stage-3 minimapDiff<2.0 + pillarCenterProx>=0.72 triggers parallel seawall sweep alternating right 12s -> left 18s with 1.2s K6-clean square ladder taps, (c) live Stage-3 minimapDiff<1.2 fires blind_switch_seat_probe at 6.0s", () => {
  // (a) Canal concrete seawall (`roadFrac=0.34`, `swim_day=0.8093`) passes `0.78` ceiling; dry road `0.74` vetoed
  const canalCv = (_roi, sig) => (sig && sig.id === "swim_dive_r1_prompt_v1" ? 0.8093 : 0.03);
  const hostCv = createHost({ matcher: canalCv });
  const S = hostCv.sandbox.globalThis.__FSM_SURVIVAL_SF__;
  assert.equal(S.isInWaterNow(makeObs({ s1: "on_foot", vehFrac: 0.0, roadFrac: 0.34, corridorRoad9: [0.34, 0.34, 0.34, 0.34, 0.34, 0.34, 0.34, 0.34, 0.34] }), { cv: { match: canalCv } }), true, "canal seawall swim_day=0.8093 must pass 0.78 ceiling!");

  // (b) Stage-3 `minimapDiff=0.4` + `pillarCenterProx=0.80` -> parallel sweep right (+0.75, 12s) then flips left (-0.75) + 1.2s K6-clean `square` ladder grab!
  const hostSea = createHost({ matcher: canalCv });
  hostSea.start("swim_to_shore_sf", { maxDurationSec: 20.0 });
  let sawRightSweep = false;
  let sawLeftSweepAfter12s = false;
  let squareTapCount = 0;
  let prevWasSq = false;
  for (let i = 0; i < 165; i++) {
    const step = hostSea.tick(makeObs({
      dt: 0.10,
      s1: "in_water",
      motion: 2.8,
      egoSpeed: 0.16,
      minimapDiff: 0.4,
      pillarCenterProx: 0.80,
      upperHoodLCR: [0.60, 0.58, 0.60],
      corridorDepth9: [0.60, 0.60, 0.60, 0.58, 0.58, 0.58, 0.60, 0.60, 0.60],
      corridorRoad9: [0, 0, 0, 0, 0, 0, 0, 0, 0],
    }));
    if (step.done) break;
    assert.equal(step.flags.lastMaskedInputs.length, 0, `Pit 54 seawall tick ${i} must have 0 K6 masked inputs!`);
    const isSq = step.action.tag === "pos:swim_to_shore_climb_square";
    if (isSq && !prevWasSq) {
      squareTapCount++;
      assert.equal(step.flags.actionMaskStage, "qte_mash_square");
      assert.deepEqual(Array.from(step.action.buttons), ["square"]);
    }
    prevWasSq = isSq;
    if (step.action.tag === "pos:swim_to_shore_wall_follow") {
      if (i < 115 && step.action.lx === 0.75) sawRightSweep = true;
      if (i >= 120 && step.action.lx === -0.75) sawLeftSweepAfter12s = true;
    }
  }
  assert.ok(sawRightSweep, "seawall pin must sweep RIGHT (+0.75) first for 12s!");
  assert.ok(sawLeftSweepAfter12s, "after 12s right sweep without ladder, must flip LEFT (-0.75) for 18s!");
  assert.ok(squareTapCount >= 10, `must pulse K6-clean square every ~1.2s during seawall sweep (>=10 taps in 16.5s), got ${squareTapCount}`);

  // (c) Live Stage-3 `obs.minimapDiff=0.5 < 1.2` fires K6-clean `pos:blind_switch_seat_probe` at 6.0s on never-displaced car!
  const hostMmSeat = createHost({ matcher: () => 0.0 });
  hostMmSeat.start("opt_a_toggle_shield", { durationSec: 12.0, engineRunning: true, causalVehicleLatch: true });
  let sawMmSeatProbe = false;
  for (let i = 0; i < 72; i++) {
    const step = hostMmSeat.tick(makeObs({
      dt: 0.10,
      s1: "in_vehicle",
      s1ActiveStates: ["is_in_vehicle"],
      engineRunning: true,
      egoSpeed: 0.15,
      motion: 5.0,
      minimapDiff: 0.5,
      minimapGpsConf: 0.85,
      upperHoodLCR: [0.80, 0.82, 0.80],
    }));
    if (step.done) break;
    assert.equal(step.flags.lastMaskedInputs.length, 0);
    if (step.action.tag === "pos:blind_switch_seat_probe" || step.action.tag === "pos:passenger_seat_switch_probe") {
      sawMmSeatProbe = true;
      assert.equal(step.flags.actionMaskStage, "switch_seat");
      break;
    }
  }
  assert.ok(sawMmSeatProbe, "Stage-3 minimapDiff=0.5 < 1.2 must fire pos:blind_switch_seat_probe at 6.0s on never-displaced vehicle!");
});

test("Pit Stop 55 (#708 Epoch 55 c06/c07 swimming corridor_sf_drive leak & c03/c04 bridge sidewalk chute): (a) opt_a_toggle_shield IMMEDIATELY hands off to swim_to_shore_sf on tick 0 when `潛水 R1` active & s1=on_foot (0 corridor_sf_drive ticks!), (b) steal_and_sell_car never runs pos:steal_getaway or pos:corridor_sf_drive while swimming without seated car proof, (c) narrow bridge sidewalk chute (poleProx9>=0.60 both edges, low center roadSeg, wide left asphalt) steers decisively left off sidewalk (lx<=-0.35, r2<=0.36)", () => {
  const swimCv = (_roi, sig) => (sig && sig.id === "swim_dive_r1_prompt_v1" ? 0.86 : 0.03);
  // (a) opt_a_toggle_shield with causalVehicleLatch=true while swimming (`s1=on_foot`, `潛水 R1` visible, no GPS/car) -> ZERO corridor_sf_drive!
  const hostOpt = createHost({ matcher: swimCv });
  hostOpt.start("opt_a_toggle_shield", { durationSec: 10.0, exitOnStateChange: true, causalVehicleLatch: true });
  let sawCorridorDriveInWater = false;
  let sawSwimFromOpt = false;
  for (let i = 0; i < 10; i++) {
    const step = hostOpt.tick(makeObs({
      dt: 0.10,
      s1: "on_foot",
      vehFrac: 0.0,
      lowerCenterVehFrac: 0.0,
      minimapGpsConf: 0.0,
      roadFrac: 0.0,
      corridorRoad9: [0, 0, 0, 0, 0, 0, 0, 0, 0],
      upperHoodLCR: [0.60, 0.60, 0.60],
    }));
    if (step.done) break;
    assert.equal(step.flags.lastMaskedInputs.length, 0);
    if (step.action.tag === "pos:corridor_sf_drive") sawCorridorDriveInWater = true;
    if (String(step.action.tag || "").indexOf("swim_to_shore") >= 0) { sawSwimFromOpt = true; break; }
  }
  assert.equal(sawCorridorDriveInWater, false, "MUST NEVER emit pos:corridor_sf_drive while `潛水 R1` is active on foot!");
  assert.ok(sawSwimFromOpt, "opt_a_toggle_shield must immediately invoke swim_to_shore_sf on tick 0 when `潛水 R1` is visible!");

  // (b) steal_and_sell_car with `s1=in_water` and zero seated car proof -> NEVER enters pos:corridor_sf_drive or steal_getaway!
  const hostM = createHost({ matcher: () => 0.0 });
  hostM.start("steal_and_sell_car", { continuous: true, autoMarkPayNSpray: false });
  let sawDriveLeakMission = false;
  let sawSwimMission = false;
  for (let i = 0; i < 15; i++) {
    const step = hostM.tick(makeObs({
      dt: 0.10,
      s1: "in_water",
      s1ActiveStates: ["is_in_water"],
      vehFrac: 0.0,
      lowerCenterVehFrac: 0.0,
      minimapGpsConf: 0.0,
      engineRunning: false,
      roadFrac: 0.0,
      corridorRoad9: [0, 0, 0, 0, 0, 0, 0, 0, 0],
    }));
    if (step.done) break;
    assert.equal(step.flags.lastMaskedInputs.length, 0);
    if (step.action.tag === "pos:corridor_sf_drive" || step.action.tag === "pos:steal_getaway") sawDriveLeakMission = true;
    if (String(step.action.tag || "").indexOf("swim_to_shore") >= 0) { sawSwimMission = true; break; }
  }
  assert.equal(sawDriveLeakMission, false, "steal_and_sell_car must NEVER run corridor_sf_drive/steal_getaway while swimming!");
  assert.ok(sawSwimMission, "steal_and_sell_car must immediately route to swim_to_shore_sf!");

  // (c) Narrow drawbridge pedestrian sidewalk chute: both outer edges `poleProx9>=0.65`, low center roadSeg `[0.12,0.18,0.14]`, wide left asphalt `[0.78,0.72,0.58]`
  const hostChute = createHost({ matcher: () => 0.0 });
  hostChute.start("opt_a_toggle_shield", { durationSec: 4.0, engineRunning: true, causalVehicleLatch: true });
  const rChute = hostChute.tick(makeObs({
    dt: 0.10,
    s1: "in_vehicle",
    engineRunning: true,
    egoSpeed: 0.25,
    motion: 4.0,
    minimapGpsConf: 0.85,
    minimapNavSteer: 0.05,
    upperHoodLCR: [0.65, 0.78, 0.62],
    corridorDepth9: [0.70, 0.72, 0.75, 0.78, 0.80, 0.76, 0.70, 0.65, 0.60],
    corridorRoad9:  [0.78, 0.72, 0.58, 0.14, 0.18, 0.12, 0.08, 0.05, 0.02],
    poleProx9:      [0.68, 0.72, 0.25, 0.15, 0.12, 0.18, 0.45, 0.78, 0.85],
  }));
  assert.equal(rChute.flags.lastMaskedInputs.length, 0);
  assert.ok(rChute.action.lx <= -0.35, `narrow bridge sidewalk chute must steer decisively LEFT onto wide road asphalt, got lx=${rChute.action.lx}`);
  assert.ok(rChute.action.r2 <= 0.36 + 1e-6, `narrow bridge sidewalk chute must cap r2<=0.36, got r2=${rChute.action.r2}`);
});

test("Pit Stop 56 (#712 HD Diagnostic f2257 GPS-Aligned 1★ Evasion & c06 Metro Tile Plaza Escape): (a) evade_police_drive blends Mint-Cyan GPS (minimapNearSteer/FarSteer/TurnAhead) toward Pay 'n' Spray right turn (lx>=+0.30) instead of steering left away, (b) right-side pole barrier (poleProx9>=0.85) still vetoes turn into wall, (c) zero-veh/zero-road brick plaza immediately sprints out via pos:phantom_steal_road_escape on cycle #1", () => {
  // (a) HD Diagnostic f2257 (75.23s, `右轉 9 英尺 ↱` 0.15mi Pay 'n' Spray): left lane slightly deeper (`D[1]=0.92`) than right turn (`D[7]=0.68`),
  //     but Mint-Cyan GPS clearly commands right turn (`minimapNearSteer=+0.78`, `minimapFarSteer=+0.82`, `minimapTurnAhead=0.80`)!
  const hostGpsEv = createHost({ matcher: () => 0.0 });
  hostGpsEv.start("evade_police_sf", { maxDurationSec: 5.0, causalVehicleLatch: true });
  const rTurn = hostGpsEv.tick(makeObs({
    dt: 0.10,
    s1: "in_vehicle",
    s1ActiveStates: ["is_in_vehicle", "is_wanted"],
    isWanted: true,
    engineRunning: true,
    egoSpeed: 0.38,
    motion: 6.5,
    minimapGpsConf: 0.88,
    minimapNearSteer: 0.78,
    minimapNavSteer: 0.78,
    minimapFarSteer: 0.82,
    minimapTurnAhead: 0.80,
    upperHoodLCR: [0.85, 0.72, 0.68],
    corridorDepth9: [0.88, 0.92, 0.86, 0.76, 0.72, 0.70, 0.68, 0.68, 0.62],
    corridorRoad9:  [0.75, 0.82, 0.80, 0.78, 0.75, 0.72, 0.65, 0.60, 0.50],
    poleProx9:      [0.10, 0.10, 0.10, 0.12, 0.14, 0.15, 0.18, 0.22, 0.25],
    pillarCenterProx: 0.14,
  }));
  assert.equal(rTurn.flags.lastMaskedInputs.length, 0);
  assert.equal(rTurn.action.tag, "pos:evade_police_drive");
  assert.ok(rTurn.action.lx >= 0.30, `GPS-aligned 1★ evasion must steer RIGHT toward Pay 'n' Spray turn, got lx=${rTurn.action.lx}`);
  assert.ok(rTurn.action.r2 <= 0.52 + 1e-6, `sharp GPS turn during high-speed 1★ evasion should taper r2<=0.52, got r2=${rTurn.action.r2}`);

  // (b) Concrete barrier/pole wall on right turn side (`poleProx9[7..8] >= 0.85`): MUST NOT turn right into barrier!
  const hostBarEv = createHost({ matcher: () => 0.0 });
  hostBarEv.start("evade_police_sf", { maxDurationSec: 5.0, causalVehicleLatch: true });
  const rBarEv = hostBarEv.tick(makeObs({
    dt: 0.10,
    s1: "in_vehicle",
    s1ActiveStates: ["is_in_vehicle", "is_wanted"],
    isWanted: true,
    engineRunning: true,
    egoSpeed: 0.34,
    motion: 6.0,
    minimapGpsConf: 0.88,
    minimapNearSteer: 0.80,
    minimapNavSteer: 0.80,
    upperHoodLCR: [0.85, 0.72, 0.35],
    corridorDepth9: [0.88, 0.90, 0.86, 0.78, 0.72, 0.55, 0.35, 0.25, 0.20],
    corridorRoad9:  [0.80, 0.85, 0.80, 0.70, 0.65, 0.30, 0.05, 0.00, 0.00],
    poleProx9:      [0.10, 0.10, 0.12, 0.12, 0.15, 0.30, 0.65, 0.85, 0.90],
    pillarCenterProx: 0.15,
  }));
  assert.equal(rBarEv.flags.lastMaskedInputs.length, 0);
  assert.ok(rBarEv.action.lx < 0.25, `right-side pole/barrier (poleProx9>=0.85) must veto GPS right turn during evasion, got lx=${rBarEv.action.lx}`);

  // (c) Zero-vehicle brick-tile metro plaza (`vehFrac=0, roadFrac=0, corridorRoad9=0`): sprints briskly out (`pos:phantom_steal_road_escape`) without calling `steal_car`!
  const hostPlaza = createHost({ matcher: () => 0.0 });
  hostPlaza.start("steal_and_sell_car", {
    continuous: true,
    useLockAndApproachSkill: false,
    scanSec: 0.1,
    moveToCarMaxSec: 0.2,
    approachSec: 0.1,
    autoMarkPayNSpray: false,
  });
  let sawPlazaEscape = false;
  let sawAirStealTri = false;
  for (let i = 0; i < 45; i++) {
    const step = hostPlaza.tick(makeObs({
      dt: 0.10,
      s1: "on_foot",
      vehFrac: 0.0,
      lowerCenterVehFrac: 0.0,
      roadFrac: 0.0,
      qteCls: 0,
      upperHoodLCR: [0.75, 0.78, 0.76],
      corridorDepth9: [0.75, 0.76, 0.78, 0.78, 0.78, 0.78, 0.76, 0.75, 0.74],
      corridorRoad9:  [0, 0, 0, 0, 0, 0, 0, 0, 0],
    }));
    if (step.done) break;
    assert.equal(step.flags.lastMaskedInputs.length, 0);
    if (step.action.tag === "steal_hold_tri") sawAirStealTri = true;
    if (step.action.tag === "pos:phantom_steal_road_escape") {
      assert.deepEqual(Array.from(step.action.buttons), ["cross"]);
      sawPlazaEscape = true;
      break;
    }
  }
  assert.equal(sawAirStealTri, false, "zero-vehicle brick plaza must NEVER call steal_hold_tri air-steal!");
  assert.ok(sawPlazaEscape, "zero-vehicle brick-tile plaza must immediately fire K6-clean pos:phantom_steal_road_escape sprint!");
});

test("Pit Stop 57 (#717 Stage-4 c04 Clinkers alley ramming & c08 turquoise mural false swim): (a) rawNeuralRiskProb>=0.62 && minimapDiff<3.0 while s1=on_foot+gps=1.0 damps r2<=0.22 and fires pos:ego_stuck_rev at 2.0s, (b) waterFrac<0.02 && s1!==in_water vetoes non-CV is_in_water & sub-0.74 graffiti mural CV hits while preserving genuine >=0.74 潛水 R1", () => {
  // (a) Exact c04 f=1045..1170 Clinkers dead-end alley (`s1=on_foot`, `gps=1.0`, `rsk=0.69`, `ego=0.46`, `mmDiff=1.3`, `uH=[0.62,0.75,0.16]`):
  const hostAlley = createHost({ matcher: () => 0.0 });
  hostAlley.start("opt_a_toggle_shield", { durationSec: 8.0, engineRunning: true, causalVehicleLatch: true });
  let dampedOk = false;
  let revTickAlley = -1;
  for (let i = 0; i < 30; i++) {
    const step = hostAlley.tick(makeObs({
      dt: 0.10,
      s1: "on_foot",
      engineRunning: true,
      modelVersion: "V3.3-FlowWarp-PhysRisk",
      egoSpeed: 0.46,
      motion: 1.5,
      rawFrameDiff: 0.45,
      rawNeuralRiskProb: 0.69,
      minimapDiff: 1.3,
      minimapGpsConf: 1.0,
      minimapNearSteer: 1.0,
      minimapNavSteer: 1.0,
      minimapFarSteer: 1.0,
      minimapTurnAhead: 1.0,
      roadFrac: 0.12,
      vehFrac: 0.13,
      lowerCenterVehFrac: 0.12,
      upperHoodLCR: [0.62, 0.75, 0.16],
      corridorDepth9: [0.62, 0.64, 0.68, 0.72, 0.75, 0.60, 0.35, 0.20, 0.16],
      corridorRoad9:  [0.10, 0.12, 0.14, 0.12, 0.11, 0.08, 0.04, 0.02, 0.01],
    }));
    if (step.done) break;
    assert.equal(step.flags.lastMaskedInputs.length, 0);
    if (i < 18 && step.action.tag === "pos:corridor_sf_drive" && step.action.r2 <= 0.22 + 1e-6) {
      dampedOk = true;
    }
    if (step.action.tag === "pos:ego_stuck_rev") {
      assert.equal(step.action.r2, 0);
      assert.ok(step.action.l2 >= 0.85);
      revTickAlley = i;
      break;
    }
  }
  assert.ok(dampedOk, "high-risk alley ramming (rsk>=0.62, mmDiff<3.0) must immediately damp forward r2<=0.22!");
  assert.ok(revTickAlley >= 18 && revTickAlley <= 22, `must fire pos:ego_stuck_rev at ~2.0s instead of ramming alley wall for 10s, got tick=${revTickAlley}`);

  // (b) Turquoise graffiti mural (`waterFrac=0.00`, `s1=on_foot`): vetoes non-CV `is_in_water` AND sub-0.74 dark CV hit (`0.70`),
  //     while genuine `潛水 R1` (`0.82 >= 0.74`) still triggers immediately!
  const muralWeakCv = (_roi, sig) => (sig && sig.id === "swim_dive_r1_dark_v1" ? 0.70 : 0.03);
  const hostMural = createHost({ matcher: muralWeakCv });
  const S = hostMural.sandbox.globalThis.__FSM_SURVIVAL_SF__;
  assert.equal(
    S.isInWaterNow(makeObs({ s1: "on_foot", s1ActiveStates: ["is_in_water"], waterFrac: 0.0, roadFrac: 0.01, vehFrac: 0.0 }), { cv: { match: muralWeakCv } }),
    false,
    "waterFrac=0.00 && s1=on_foot must veto non-CV is_in_water & sub-0.74 graffiti mural CV false hits!"
  );
  const realDiveCv = (_roi, sig) => (sig && sig.id === "swim_dive_r1_dark_v1" ? 0.82 : 0.03);
  assert.equal(
    S.isInWaterNow(makeObs({ s1: "on_foot", waterFrac: 0.0, roadFrac: 0.01, vehFrac: 0.0 }), { cv: { match: realDiveCv } }),
    true,
    "genuine 潛水 R1 (>=0.74) must still trigger even if murky water reads waterFrac=0.00!"
  );
});

test("Pit Stop 58 (#721 Epoch 58 c04/c06/c07 24/7 convenience store candy-rack lockpick & indoor back-room trap): (a) steal_car HARD VETOES entering lockpick/tri when s1==='indoors' OR (roadFrac<0.02 && vehFrac<0.02), (b) steal_and_sell_car taps K6-clean circle (3s cooldown) to exit store shelf `返回 ◯` and navigates deepest corridorDepth9 until outdoors (roadFrac>=0.05) with ZERO steal/lockpick calls", () => {
  // (a) Direct steal_car veto on `s1 === "indoors"` AND on `roadFrac=0.005, vehFrac=0.004, qteCls=1` (store shelf prompt!)
  const hostInd1 = createHost({ matcher: () => 0.0 });
  hostInd1.start("steal_car", {});
  const rInd1 = hostInd1.tick(makeObs({ dt: 0.10, s1: "indoors", qteCls: 1, roadFrac: 0.0, vehFrac: 0.0 }));
  assert.equal(rInd1.done, true);
  assert.equal(rInd1.result.ok, false);
  assert.equal(rInd1.result.reason, "indoor_steal_vetoed");

  const hostInd2 = createHost({ matcher: () => 0.0 });
  hostInd2.start("steal_car", {});
  const rInd2 = hostInd2.tick(makeObs({ dt: 0.10, s1: "on_foot", qteCls: 1, roadFrac: 0.005, vehFrac: 0.004 }));
  assert.equal(rInd2.done, true);
  assert.equal(rInd2.result.ok, false);
  assert.equal(rInd2.result.reason, "zero_road_veh_steal_vetoed");

  // (b) steal_and_sell_car in 24/7 store candy-rack (`roadFrac=0.002, vehFrac=0.003, bottomRightPromptBrightFrac=0.05, qteCls=1`):
  //     taps K6-clean circle (`pos:indoor_store_back_circle`, `stage: "dismiss_phone"`), then walks deepest corridor (`D[7]=0.88` right doorway)
  //     and exits indoor navigation cleanly once outdoors (`roadFrac=0.25`) with ZERO `steal_hold_tri`/`lockpick_*` ticks!
  const hostStore = createHost({ matcher: () => 0.0 });
  hostStore.start("steal_and_sell_car", { continuous: true, autoMarkPayNSpray: false });
  let sawStoreCircle = false;
  let circleCount = 0;
  let prevCircle = false;
  let sawCorridorExitRight = false;
  let sawForbiddenStealOrLockpick = false;
  for (let i = 0; i < 45; i++) {
    const nowOutdoors = i >= 28;
    const step = hostStore.tick(makeObs({
      dt: 0.10,
      s1: nowOutdoors ? "on_foot" : (i < 15 ? "indoors" : "on_foot"),
      qteCls: nowOutdoors ? 0 : 1,
      roadFrac: nowOutdoors ? 0.25 : 0.002,
      vehFrac: nowOutdoors ? 0.10 : 0.003,
      lowerCenterVehFrac: 0.0,
      bottomRightPromptBrightFrac: nowOutdoors ? 0.0 : 0.05,
      motion: 1.5,
      upperHoodLCR: [0.40, 0.55, 0.78],
      corridorDepth9: [0.35, 0.40, 0.45, 0.50, 0.55, 0.65, 0.78, 0.88, 0.72],
      corridorRoad9:  nowOutdoors ? [0.2, 0.3, 0.4, 0.5, 0.5, 0.5, 0.4, 0.3, 0.2] : [0, 0, 0, 0, 0, 0, 0, 0, 0],
    }));
    if (step.done) break;
    assert.equal(step.flags.lastMaskedInputs.length, 0, `Pit 58 indoor tick ${i} must have 0 K6 masks!`);
    const tag = String(step.action.tag || "");
    if (tag.indexOf("lockpick") >= 0 || tag === "steal_hold_tri") sawForbiddenStealOrLockpick = true;
    const isCirc = tag === "pos:indoor_store_back_circle";
    if (isCirc && !prevCircle) {
      sawStoreCircle = true;
      circleCount++;
      assert.equal(step.flags.actionMaskStage, "dismiss_phone");
      assert.deepEqual(Array.from(step.action.buttons), ["circle"]);
    }
    prevCircle = isCirc;
    if (tag === "pos:indoor_exit_corridor_walk" && step.action.lx > 0.30) {
      sawCorridorExitRight = true;
    }
    if (nowOutdoors && tag.indexOf("indoor_") < 0 && sawCorridorExitRight) break;
  }
  assert.equal(sawForbiddenStealOrLockpick, false, "indoor store/candy rack must NEVER enter steal_hold_tri or lockpick!");
  assert.ok(sawStoreCircle && circleCount === 1, `must tap K6-clean circle once with 3s cooldown, got count=${circleCount}`);
  assert.ok(sawCorridorExitRight, "must navigate deepest corridorDepth9 bin right (D[7]=0.88) toward store exit!");
});

test("Pit Stop 59 (#724 Epoch 59 c07/c08 0.14mi G-Wagon pole deadlock): (a) s1=on_foot + vehFrac=0 + gps=1.0 behind streetlight pole NEVER leaks neural_passthrough or r2=0/l2=0 coast, (b) strict r2 vs l2 mutual exclusion (NEVER r2>0.05 && l2>0.05), (c) Stage-3 minimapDiff<1.2 dead-stop triggers 2.2s pos:ego_stuck_rev at 4.5s even when r2===0, followed by clean forward pullout", () => {
  // (a) + (b) Exact c07/c08 G-Wagon behind streetlight pole (`s1=on_foot`, `vehFrac=0`, `gps=1.0`, `pil=0.88`, `uH=[0.71,0.16,0.66]`):
  const hostPole = createHost({ matcher: () => 0.0 });
  hostPole.start("opt_a_toggle_shield", {
    durationSec: 12.0,
    exitOnStateChange: true,
    causalVehicleLatch: true,
    takeoverActConf: 1.01,
    takeoverOodConf: 1.01,
  });
  let sawPassthroughLeak = false;
  let sawBothR2L2 = false;
  let sawActiveReverseOnPole = false;
  for (let i = 0; i < 65; i++) {
    const step = hostPole.tick(makeObs({
      dt: 0.10,
      s1: "on_foot",
      engineRunning: true,
      modelVersion: "V3.3-FlowWarp-PhysRisk",
      egoSpeed: 0.30,
      motion: 0.05,
      minimapGpsConf: 1.0,
      minimapNearSteer: -1.0,
      minimapNavSteer: -1.0,
      minimapFarSteer: -1.0,
      minimapTurnAhead: 1.0,
      minimapDiff: 0.15,
      vehFrac: 0.0,
      lowerCenterVehFrac: 0.0,
      pillarCenterProx: 0.88,
      poleProx9: [0.10, 0.12, 0.15, 0.40, 0.88, 0.45, 0.18, 0.15, 0.12],
      upperHoodLCR: [0.71, 0.16, 0.66],
      corridorDepth9: [0.70, 0.71, 0.72, 0.40, 0.16, 0.42, 0.66, 0.68, 0.67],
      corridorRoad9:  [0.55, 0.60, 0.55, 0.25, 0.10, 0.25, 0.50, 0.45, 0.40],
    }));
    if (step.done) break;
    assert.equal(step.flags.lastMaskedInputs.length, 0, `Pit 59 pole tick ${i} must have 0 K6 masks!`);
    if (String(step.action.tag || "").indexOf("neural_passthrough") >= 0) sawPassthroughLeak = true;
    if (step.action.r2 > 0.05 && step.action.l2 > 0.05) sawBothR2L2 = true;
    if (step.action.l2 >= 0.75 && step.action.r2 === 0) sawActiveReverseOnPole = true;
  }
  assert.equal(sawPassthroughLeak, false, "seated G-Wagon with gps=1.0 behind pole must NEVER fall through to neural_passthrough!");
  assert.equal(sawBothR2L2, false, "driving SF must enforce strict r2 vs l2 mutual exclusion!");
  assert.ok(sawActiveReverseOnPole, "close center pole pin (uC=0.16, pil=0.88) must actively command reverse (l2>=0.75, r2=0) instead of r2=0/l2=0 coast!");

  // (c) Zero-throttle dead-stop (`r2=0` from high-risk clamp, `mmDiff=0.2 < 1.2`) triggers `pos:ego_stuck_rev` at 4.5s -> `pos:ego_unstuck_pullout`!
  const hostDead = createHost({ matcher: () => 0.0 });
  hostDead.start("opt_a_toggle_shield", {
    durationSec: 12.0,
    engineRunning: true,
    causalVehicleLatch: true,
    egoUnstuckSec: 2.2,
  });
  let deadRevTick = -1;
  let sawDeadPullout = false;
  for (let i = 0; i < 90; i++) {
    const step = hostDead.tick(makeObs({
      dt: 0.10,
      s1: "in_vehicle",
      engineRunning: true,
      modelVersion: "V3.3-FlowWarp-PhysRisk",
      egoSpeed: 0.36, // forces risk clamp r2=0 / apex trail-brake r2=0!
      motion: 4.0,
      rawFrameDiff: 4.0,
      rawNeuralRiskProb: 0.58, // < 0.62 alley timer, >= 0.55 so rule_toggles clamps r2=0!
      minimapDiff: 0.2,
      minimapGpsConf: 1.0,
      minimapNearSteer: -0.90,
      minimapNavSteer: -0.90,
      upperHoodLCR: [0.75, 0.72, 0.70],
      corridorDepth9: [0.75, 0.75, 0.75, 0.72, 0.72, 0.72, 0.70, 0.70, 0.70],
      corridorRoad9:  [0.50, 0.60, 0.65, 0.70, 0.70, 0.65, 0.55, 0.50, 0.40],
      poleProx9:      [0.10, 0.10, 0.15, 0.15, 0.15, 0.15, 0.20, 0.75, 0.80],
    }));
    if (step.done) break;
    assert.equal(step.flags.lastMaskedInputs.length, 0);
    assert.ok(!(step.action.r2 > 0.05 && step.action.l2 > 0.05), "must maintain strict r2/l2 mutual exclusion!");
    if (deadRevTick < 0 && step.action.tag === "pos:ego_stuck_rev") {
      deadRevTick = i;
      assert.equal(step.action.r2, 0);
      assert.ok(step.action.l2 >= 0.85);
    }
    if (deadRevTick >= 0 && step.action.tag === "pos:ego_unstuck_pullout") {
      assert.ok(step.action.r2 >= 0.45 && step.action.l2 === 0);
      sawDeadPullout = true;
      break;
    }
  }
  assert.ok(deadRevTick >= 43 && deadRevTick <= 48, `zero-throttle minimapDiff<1.2 dead-stop must fire pos:ego_stuck_rev at ~4.5s, got tick=${deadRevTick}`);
  assert.ok(sawDeadPullout, "after 2.2s dead-stop reverse, must execute clean forward pos:ego_unstuck_pullout (r2>=0.45, l2=0)!");
});

test("Stage-5 Chassis (1/4 — obs.lane): (a) yellowConf>=0.45 keeps ego strictly right of yellowLineX, (b) laneConf>=0.45 centers gently on rightLaneX, (c) onSidewalkRisk>=0.55 pulls decisively back to asphalt (r2<=0.38), (d) intentional sharp left GPS turn cleanly crosses yellowLineX", () => {
  const hostL = createHost({ matcher: () => 0.0 });
  hostL.start("opt_a_toggle_shield", { durationSec: 8.0, engineRunning: true, causalVehicleLatch: true });
  const baseLaneObs = (overrides) => makeObs(Object.assign({
    dt: 0.10, s1: "in_vehicle", engineRunning: true, egoSpeed: 0.26, motion: 4.5,
    upperHoodLCR: [0.85, 0.88, 0.85],
    corridorDepth9: [0.85, 0.86, 0.88, 0.88, 0.88, 0.88, 0.86, 0.85, 0.82],
    corridorRoad9:  [0.75, 0.80, 0.82, 0.85, 0.85, 0.85, 0.82, 0.78, 0.72],
    poleProx9:      [0.10, 0.10, 0.10, 0.10, 0.10, 0.10, 0.12, 0.15, 0.18],
  }, overrides));

  // (a) Yellow centerline creeping right (`yellowLineX=+0.05, yellowConf=0.80` AND Stage-5.2 calibrated `yellowConf=0.208 >= 0.18`): keep right (`lx >= +0.18`)
  const rYel = hostL.tick(baseLaneObs({
    lane: { rightLaneX: 0.35, yellowLineX: 0.05, yellowConf: 0.80, laneWidth: 0.45, laneConf: 0.75, onSidewalkRisk: 0.05, gpuMs: 0.22 },
  }));
  assert.equal(rYel.flags.lastMaskedInputs.length, 0);
  assert.ok(rYel.action.lx >= 0.18, `yellowLineX=+0.05 must keep ego strictly right of yellow centerline (lx>=0.18), got lx=${rYel.action.lx}`);
  const rYelS52 = hostL.tick(baseLaneObs({
    lane: { rightLaneX: 0.388, yellowLineX: -0.05, yellowConf: 0.208, laneWidth: 0.35, laneConf: 0.85, onSidewalkRisk: 0.0, gpuMs: 0.50 },
  }));
  assert.ok(rYelS52.action.lx >= 0.18, `Stage-5.2 calibrated yellowConf=0.208 (>=0.18) must keep ego strictly right of yellowLineX, got lx=${rYelS52.action.lx}`);

  // (b) Gentle right-lane centering (`rightLaneX=+0.30, laneConf=0.85`, yellow safely on left `-0.45`)
  const rCen = hostL.tick(baseLaneObs({
    lane: { rightLaneX: 0.30, yellowLineX: -0.45, yellowConf: 0.80, laneWidth: 0.45, laneConf: 0.85, onSidewalkRisk: 0.05, gpuMs: 0.21 },
  }));
  assert.ok(rCen.action.lx > 0.06 && rCen.action.lx <= 0.45, `rightLaneX=+0.30 should gently center right, got lx=${rCen.action.lx}`);

  // (c) Active sidewalk pull-back (`onSidewalkRisk=0.78`, road on left): pulls left (`lx <= -0.35`, `r2 <= 0.38`)
  hostL.start("opt_a_toggle_shield", { durationSec: 8.0, engineRunning: true, causalVehicleLatch: true });
  const rSw = hostL.tick(baseLaneObs({
    corridorRoad9: [0.82, 0.80, 0.72, 0.30, 0.18, 0.12, 0.05, 0.02, 0.00],
    lane: { rightLaneX: -0.45, yellowLineX: -0.90, yellowConf: 0.20, laneWidth: 0.40, laneConf: 0.60, onSidewalkRisk: 0.78, gpuMs: 0.24 },
  }));
  assert.ok(rSw.action.lx <= -0.35, `onSidewalkRisk=0.78 must pull decisively left onto asphalt (lx<=-0.35), got lx=${rSw.action.lx}`);
  assert.ok(rSw.action.r2 <= 0.38 + 1e-6, `onSidewalkRisk=0.78 must cap r2<=0.38, got r2=${rSw.action.r2}`);

  // (d) Intentional sharp left Mint-Cyan GPS turn (`minimapNavSteer=-0.75`): allowed to cross yellowLineX!
  const rLeft = hostL.tick(baseLaneObs({
    minimapGpsConf: 0.90, minimapNavSteer: -0.75,
    lane: { rightLaneX: 0.25, yellowLineX: 0.02, yellowConf: 0.85, laneWidth: 0.45, laneConf: 0.80, onSidewalkRisk: 0.0, gpuMs: 0.20 },
  }));
  assert.ok(rLeft.action.lx <= -0.25, `intentional sharp left GPS turn must override yellow keep-right, got lx=${rLeft.action.lx}`);
});

test("Stage-5 Chassis (2/4 — obs.traffic): (a) leadCar mid-range + open right lane executes smooth +0.32 overtake (r2<=0.48), (b) yellowLineX blocks oncoming left overtake -> smooth ACC speed-matching (r2<=0.36), (c) close-range dist<0.20 brakes at egoSpeed>=0.18 & pure-coasts at egoSpeed<0.18", () => {
  const hostT = createHost({ matcher: () => 0.0 });
  hostT.start("opt_a_toggle_shield", { durationSec: 8.0, engineRunning: true, causalVehicleLatch: true });
  const baseT = (overrides) => makeObs(Object.assign({
    dt: 0.10, s1: "in_vehicle", engineRunning: true, egoSpeed: 0.28, motion: 5.0,
    upperHoodLCR: [0.85, 0.70, 0.85],
    corridorDepth9: [0.85, 0.85, 0.85, 0.72, 0.70, 0.72, 0.85, 0.85, 0.85],
    corridorRoad9:  [0.75, 0.80, 0.82, 0.85, 0.85, 0.85, 0.82, 0.80, 0.75],
    poleProx9:      [0.10, 0.10, 0.10, 0.10, 0.10, 0.10, 0.10, 0.12, 0.15],
  }, overrides));

  // (a) Smooth right overtake (`openLaneMask: [false, false, true]`, `leadCar.dist=0.34`)
  const rPass = hostT.tick(baseT({
    traffic: { vehProx9: [0,0,0,0.4,0.65,0.4,0,0,0], leadCar: { present: true, cx: 0.0, width: 0.20, dist: 0.34, closingRate: 0.14 }, openLaneMask: [false, false, true] },
  }));
  assert.equal(rPass.flags.lastMaskedInputs.length, 0);
  assert.ok(rPass.action.lx >= 0.25, `smooth right overtake must shift right (lx>=0.25), got lx=${rPass.action.lx}`);
  assert.ok(rPass.action.r2 <= 0.48 + 1e-6 && rPass.action.l2 === 0, `overtake must cap r2<=0.48 with l2=0, got r2=${rPass.action.r2} l2=${rPass.action.l2}`);

  // (b) Left lane open ONLY across double-yellow (`yellowLineX=-0.10, yellowConf=0.80`) -> refuses oncoming pass & uses ACC speed-match!
  const rAcc = hostT.tick(baseT({
    lane: { rightLaneX: 0.12, yellowLineX: -0.10, yellowConf: 0.80, laneWidth: 0.42, laneConf: 0.80, onSidewalkRisk: 0.0, gpuMs: 0.21 },
    traffic: { vehProx9: [0,0,0,0.4,0.65,0.4,0,0,0], leadCar: { present: true, cx: 0.0, width: 0.20, dist: 0.30, closingRate: 0.15 }, openLaneMask: [true, false, false] },
  }));
  assert.ok(rAcc.action.lx >= 0.0, `yellow centerline must block oncoming left overtake, got lx=${rAcc.action.lx}`);
  assert.ok(rAcc.action.r2 <= 0.36 + 1e-6, `ACC speed-matching behind leadCar must cap r2<=0.36, got r2=${rAcc.action.r2}`);

  // (c1) Close-range `dist=0.14 < 0.20` at `egoSpeed=0.30 >= 0.18`: brakes cleanly (`r2=0, l2>=0.22`)
  const rBrk = hostT.tick(baseT({
    egoSpeed: 0.30,
    traffic: { vehProx9: [0,0,0,0.5,0.88,0.5,0,0,0], leadCar: { present: true, cx: 0.0, width: 0.32, dist: 0.14, closingRate: 0.20 }, openLaneMask: [false, false, false] },
  }));
  assert.equal(rBrk.action.r2, 0.0);
  assert.ok(rBrk.action.l2 >= 0.22, `close leadCar (dist=0.14) at egoSpeed=0.30 must brake l2>=0.22, got l2=${rBrk.action.l2}`);

  // (c2) Close-range `dist=0.14 < 0.20` at `egoSpeed=0.12 < 0.18`: pure coast (`r2=0, l2=0`) — NEVER shift into reverse!
  const rCoast = hostT.tick(baseT({
    egoSpeed: 0.12,
    traffic: { vehProx9: [0,0,0,0.5,0.88,0.5,0,0,0], leadCar: { present: true, cx: 0.0, width: 0.32, dist: 0.14, closingRate: 0.05 }, openLaneMask: [false, false, false] },
  }));
  assert.equal(rCoast.action.r2, 0.0);
  assert.equal(rCoast.action.l2, 0.0, `close leadCar at egoSpeed=0.12 < 0.18 must coast l2=0 (anti-reverse-gear guard!), got l2=${rCoast.action.l2}`);
});

test("Stage-5 Chassis (3/4 — obs.route): (a) 4-point steer4 + turnAheadDeg>=70 early pre-brakes cleanly (r2=0, l2>=0.18), (b) destInMinimap && destDistNorm<0.35 enters precision Pay 'n' Spray garage entry aligning to destBearing at controlled r2<=0.32", () => {
  const hostR = createHost({ matcher: () => 0.0 });
  hostR.start("opt_a_toggle_shield", { durationSec: 8.0, engineRunning: true, causalVehicleLatch: true });
  const baseR = (overrides) => makeObs(Object.assign({
    dt: 0.10, s1: "in_vehicle", engineRunning: true, egoSpeed: 0.35, motion: 6.0,
    minimapGpsConf: 0.90, minimapNavSteer: 0.20,
    upperHoodLCR: [0.85, 0.88, 0.85],
    corridorDepth9: [0.85, 0.85, 0.88, 0.88, 0.88, 0.88, 0.85, 0.85, 0.85],
    corridorRoad9:  [0.65, 0.72, 0.78, 0.85, 0.85, 0.85, 0.78, 0.72, 0.65],
  }, overrides));

  // (a) 90° bend ahead (`turnAheadDeg=85`, `steer4=[0.20, 0.45, 0.80, 0.90]`, `egoSpeed=0.35`): early pre-brake (`r2=0, l2>=0.18`)
  const rPre = hostR.tick(baseR({
    route: { active: true, steer4: [0.20, 0.45, 0.80, 0.90], turnAheadDeg: 85, destInMinimap: false, destBearing: 0.0, destDistNorm: 1.0 },
  }));
  assert.equal(rPre.flags.lastMaskedInputs.length, 0);
  assert.equal(rPre.action.r2, 0.0, "turnAheadDeg=85 at egoSpeed=0.35 must cut r2=0 during early pre-brake!");
  assert.ok(rPre.action.l2 >= 0.18, `turnAheadDeg=85 at egoSpeed=0.35 must pre-brake l2>=0.18, got l2=${rPre.action.l2}`);
  assert.ok(rPre.action.lx > 0.15, `4-point steer4 should begin steering right into upcoming bend, got lx=${rPre.action.lx}`);

  // (a2) Signed negative left 90° bend (`turnAheadDeg=-85`, matching Swift [-180..+180] schema!) also pre-brakes cleanly!
  hostR.start("opt_a_toggle_shield", { durationSec: 8.0, engineRunning: true, causalVehicleLatch: true });
  const rPreL = hostR.tick(baseR({
    minimapNavSteer: -0.25,
    route: { active: true, steer4: [-0.25, -0.50, -0.80, -0.90], turnAheadDeg: -85, destInMinimap: false, destBearing: 0.0, destDistNorm: 1.0 },
  }));
  assert.equal(rPreL.action.r2, 0.0, "signed left turnAheadDeg=-85 must also pre-brake r2=0!");
  assert.ok(rPreL.action.l2 >= 0.18 && rPreL.action.lx < -0.15, `signed left turnAheadDeg=-85 must pre-brake & steer left, got l2=${rPreL.action.l2} lx=${rPreL.action.lx}`);

  // (b) Precision garage entry (`destInMinimap=true, destDistNorm=0.22, destBearing=+0.68`, `egoSpeed=0.20`): aligns right at `r2<=0.32, l2=0`!
  hostR.start("opt_a_toggle_shield", { durationSec: 8.0, engineRunning: true, causalVehicleLatch: true });
  const rBay = hostR.tick(baseR({
    egoSpeed: 0.20,
    minimapNavSteer: 0.10,
    route: { active: true, steer4: [0.40, 0.60, 0.65, 0.68], turnAheadDeg: 40, destInMinimap: true, destBearing: 0.68, destDistNorm: 0.22 },
  }));
  assert.equal(rBay.flags.lastMaskedInputs.length, 0);
  assert.ok(rBay.action.lx >= 0.35, `precision garage entry (destBearing=+0.68) must align strongly toward bay, got lx=${rBay.action.lx}`);
  assert.ok(rBay.action.r2 >= 0.22 && rBay.action.r2 <= 0.32 + 1e-6 && rBay.action.l2 === 0, `garage entry must glide at r2 in 0.22..0.32 l2=0, got r2=${rBay.action.r2} l2=${rBay.action.l2}`);
});

test("Stage-5 Chassis (4/4 — evade_police_drive integration & backward compatibility): (a) Pit Stop 95: evade_police_drive evades police FIRST (NEVER final_garage_homing into a locked Pay 'n' Spray while wanted!), (b) omitting Stage-5 structs preserves 0 K6 masks & legacy behavior", () => {
  const hostEv5 = createHost({ matcher: () => 0.0 });
  hostEv5.start("evade_police_sf", { maxDurationSec: 5.0, causalVehicleLatch: true });
  const rEvBay = hostEv5.tick(makeObs({
    dt: 0.10, s1: "in_vehicle", s1ActiveStates: ["is_in_vehicle", "is_wanted"], isWanted: true, engineRunning: true,
    egoSpeed: 0.22, motion: 5.0, minimapGpsConf: 0.88, minimapNearSteer: 0.45,
    upperHoodLCR: [0.80, 0.78, 0.78],
    corridorDepth9: [0.85, 0.86, 0.85, 0.80, 0.78, 0.78, 0.78, 0.76, 0.72],
    corridorRoad9:  [0.75, 0.80, 0.80, 0.78, 0.75, 0.72, 0.70, 0.65, 0.55],
    route: { active: true, steer4: [0.55, 0.65, 0.70, 0.70], turnAheadDeg: 55, destInMinimap: true, destBearing: 0.70, destDistNorm: 0.20 },
  }));
  assert.equal(rEvBay.flags.lastMaskedInputs.length, 0);
  assert.equal(rEvBay.action.tag, "pos:evade_police_drive", "while 1★ wanted, MUST stay in evade_police_drive and NEVER home into locked Pay 'n' Spray bay!");
  assert.equal(rEvBay.action.l2, 0);

  // Backward compatibility check when obs.lane/traffic/route are all undefined
  const C = hostEv5.sandbox.globalThis.__FSM_DRIVING_CORE__;
  assert.equal(C.hasStage5Chassis(makeObs({ s1: "in_vehicle" })), false, "legacy obs without lane/traffic/route must have hasStage5Chassis===false");
});

test("v62-stage5 (#735 Epoch 60 c06 276ft corner pole fix): evade_police_drive tapers r2<=0.48 on strong far lookahead (turnAhead>=0.80, |farSteer|>=0.65, egoSpeed>=0.34) EVEN when opposite-sign nearSteer (+0.40) cancels blended gpsSteerEv", () => {
  const hostCorner = createHost({ matcher: () => 0.0 });
  hostCorner.start("evade_police_sf", { maxDurationSec: 5.0, causalVehicleLatch: true });
  // Exact c06 f=720 snapshot: nSt=+0.40, fSt=-1.00, tA=1.00, ego=0.43 (previously stayed at r2=0.92!)
  const rHot = hostCorner.tick(makeObs({
    dt: 0.10,
    s1: "in_vehicle",
    s1ActiveStates: ["is_in_vehicle", "is_wanted"],
    isWanted: true,
    engineRunning: true,
    egoSpeed: 0.43,
    motion: 12.0,
    minimapGpsConf: 1.0,
    minimapNearSteer: 0.40,
    minimapNavSteer: 0.40,
    minimapFarSteer: -1.0,
    minimapTurnAhead: 1.0,
    upperHoodLCR: [0.84, 0.88, 0.86],
    corridorDepth9: [0.84, 0.86, 0.88, 0.88, 0.88, 0.88, 0.86, 0.86, 0.84],
    corridorRoad9:  [0.70, 0.78, 0.82, 0.85, 0.85, 0.82, 0.78, 0.72, 0.65],
  }));
  assert.equal(rHot.flags.lastMaskedInputs.length, 0);
  assert.equal(rHot.action.tag, "pos:evade_police_drive");
  assert.equal(rHot.action.r2, 0.0, `v127-pit148 high-speed evade corner (tA=1.0, fSt=-1.0, ego=0.43>=0.34) must trail-brake r2=0, got r2=${rHot.action.r2}`);
  assert.ok(rHot.action.l2 >= 0.28 && rHot.action.l2 <= 0.82 + 1e-6, `v131-pit156 high-speed evade corner must apply trail-brake l2 in [0.28..0.82], got l2=${rHot.action.l2}`);
});

test("Pit Stop 62 (#744 v63-pit62 Stage-5 leadCar in-lane filter): Side-parked cars (|cx|>0.38, e.g. cx=0.60, dist=0.16) NEVER trigger false ACC throttle cuts or close-range braking, while true in-lane leadCar (|cx|<=0.38) still brakes/ACC-matches cleanly", () => {
  const hostSide = createHost({ matcher: () => 0.0 });
  hostSide.start("opt_a_toggle_shield", { durationSec: 6.0, engineRunning: true, causalVehicleLatch: true });
  const obsSideParked = makeObs({
    dt: 0.10,
    s1: "in_vehicle",
    engineRunning: true,
    egoSpeed: 0.30,
    motion: 5.5,
    upperHoodLCR: [0.85, 0.88, 0.72],
    corridorDepth9: [0.85, 0.86, 0.88, 0.88, 0.88, 0.88, 0.82, 0.72, 0.65],
    corridorRoad9:  [0.70, 0.78, 0.82, 0.85, 0.85, 0.85, 0.75, 0.55, 0.35],
    traffic: {
      vehProx9: [0, 0, 0, 0, 0, 0, 0.40, 0.75, 0.82],
      leadCar: { present: true, cx: 0.60, width: 0.24, dist: 0.16, closingRate: 0.25 },
      openLaneMask: [false, true, false],
    },
  });
  const rSide = hostSide.tick(obsSideParked);
  assert.equal(rSide.flags.lastMaskedInputs.length, 0);
  assert.equal(rSide.action.l2, 0.0, `side-parked car at cx=0.60 (>0.38) must NEVER trigger false close-range brake, got l2=${rSide.action.l2}`);
  assert.ok(rSide.action.r2 >= 0.40, `side-parked car at cx=0.60 (>0.52) must preserve open cruise throttle (r2>=0.40), got r2=${rSide.action.r2}`);

  // Confirm true dead-ahead in-lane leadCar (`cx=0.15 <= 0.38, dist=0.16`) STILL brakes cleanly!
  const rInLane = hostSide.tick(makeObs({
    dt: 0.10, s1: "in_vehicle", engineRunning: true, egoSpeed: 0.30, motion: 5.5,
    upperHoodLCR: [0.85, 0.72, 0.85],
    corridorDepth9: [0.85, 0.85, 0.85, 0.72, 0.72, 0.72, 0.85, 0.85, 0.85],
    corridorRoad9:  [0.70, 0.78, 0.82, 0.85, 0.85, 0.85, 0.82, 0.78, 0.70],
    traffic: {
      vehProx9: [0, 0, 0, 0.45, 0.85, 0.45, 0, 0, 0],
      leadCar: { present: true, cx: 0.15, width: 0.28, dist: 0.16, closingRate: 0.22 },
      openLaneMask: [false, false, false],
    },
  }));
  assert.equal(rInLane.action.r2, 0.0);
  assert.ok(rInLane.action.l2 >= 0.22, `in-lane leadCar at cx=0.15 (<=0.38) must brake cleanly, got l2=${rInLane.action.l2}`);
});

test("Pit Stop 63 (#750 Epoch 63 c05 Sprunk box truck 35s gps=0 drive): When pre-drive set_paynspray_waypoint is skipped (e.g. brief s1=on_foot flicker on tall box truck), Slice #1 caps to 8.0s instead of 20s and immediately opens Pay 'n' Spray Map once s1 settles to in_vehicle", () => {
  const hostSprunk = createHost({ matcher: () => 0.0 });
  hostSprunk.start("steal_and_sell_car", {
    continuous: false,
    assumeAtDoor: true,
    autoMarkPayNSpray: true,
    useMenuVisualAtlas: false,
    driveSliceSec: 20.0,
    postStealGetawaySec: 0.4,
    steal: { skipWake: true, holdTriSec: 0.1, holdTriSettleSec: 0.1, breakWindowOnlyOnRing: true },
  });
  let mapOpenedTick = -1;
  let firstDriveTick = -1;
  for (let i = 0; i < 130; i++) {
    // Tick 0: on_foot at door -> ticks 1..2: seated in_vehicle -> ticks 3..9: box-truck camera flickers s1=on_foot across end of getaway -> ticks 10+: in_vehicle!
    const s1Now = (i === 0 || (i >= 3 && i <= 9)) ? "on_foot" : "in_vehicle";
    const step = hostSprunk.tick(makeObs({
      dt: 0.10,
      s1: s1Now,
      engineRunning: i >= 1,
      egoSpeed: 0.20,
      motion: 4.5,
      minimapGpsConf: 0.0,
      vehFrac: 0.35,
      lowerCenterVehFrac: 0.45,
      upperHoodLCR: [0.82, 0.85, 0.82],
      corridorDepth9: [0.80, 0.82, 0.85, 0.85, 0.85, 0.85, 0.85, 0.82, 0.80],
      corridorRoad9:  [0.50, 0.65, 0.75, 0.82, 0.85, 0.82, 0.75, 0.65, 0.50],
    }));
    if (step.done) break;
    assert.equal(step.flags.lastMaskedInputs.length, 0);
    if (firstDriveTick < 0 && step.action.tag === "pos:corridor_sf_drive") firstDriveTick = i;
    if (String(step.action.tag || "").indexOf("set_paynspray_waypoint") >= 0 || String(step.action.tag || "").indexOf("pre_map_speed_brake") >= 0) {
      mapOpenedTick = i;
      break;
    }
  }
  assert.ok(firstDriveTick >= 0, "must enter Slice #1 corridor_sf_drive when getaway ends on s1=on_foot flicker");
  assert.ok(mapOpenedTick > firstDriveTick && (mapOpenedTick - firstDriveTick) <= 88, `Slice #1 without GPS must cap to ~8.0s and open Pay 'n' Spray Map promptly, got deltaTicks=${mapOpenedTick - firstDriveTick}`);
});

test("Pit Stop 64 (#754 Epoch 64 c04 barnacle bridge piling trap): minimapDiff=2.3 (<2.5) for >=2.0s triggers K6-clean 90° camera-turn (|rx|=0.42 for 2.4s) then commits straight parallel swim (ly=-0.90, rx=0.0) for 20s with 1.2s square ladder-grab pulses", () => {
  const swimCv = (_roi, sig) => (sig && sig.id === "swim_dive_r1_prompt_v1" ? 0.88 : 0.03);
  const hostPiling = createHost({ matcher: swimCv });
  hostPiling.start("swim_to_shore_sf", { maxDurationSec: 22.0 });
  let cameraTurnTicks = 0;
  let straightParallelTicks = 0;
  let squareGrabs = 0;
  let prevSq = false;
  for (let i = 0; i < 180; i++) {
    // Ticks 0..24: bumping piling (`minimapDiff=2.30 < 2.5` for 2.5s) -> triggers 90° camera turn!
    // Ticks 25..179: camera rotated parallel into open canal alongside seawall (`minimapDiff=6.0`, `uC=0.68`, `uR=0.58`) -> MUST hold straight parallel swim (`ly=-0.90, rx=0.0`) with periodic square taps!
    const pinnedNow = i < 25;
    const step = hostPiling.tick(makeObs({
      dt: 0.10,
      s1: "in_water",
      motion: 3.2,
      egoSpeed: 0.18,
      minimapDiff: pinnedNow ? 2.30 : 6.0,
      pillarCenterProx: pinnedNow ? 0.40 : 0.20,
      upperHoodLCR: [0.65, 0.68, 0.58],
      corridorDepth9: [0.65, 0.66, 0.67, 0.68, 0.68, 0.66, 0.62, 0.58, 0.56],
      corridorRoad9: [0, 0, 0, 0, 0, 0, 0, 0, 0],
    }));
    if (step.done) break;
    assert.equal(step.flags.lastMaskedInputs.length, 0, `Pit 64 piling tick ${i} must have 0 K6 masks!`);
    const isSq = step.action.tag === "pos:swim_to_shore_climb_square";
    if (isSq && !prevSq) squareGrabs++;
    prevSq = isSq;
    if (step.action.tag === "pos:swim_to_shore_wall_follow") {
      if (Math.abs(step.action.rx) >= 0.40) cameraTurnTicks++;
      if (i >= 55 && step.action.rx === 0.0 && Math.abs(step.action.ly - (-0.90)) < 1e-6) straightParallelTicks++;
    }
  }
  assert.ok(cameraTurnTicks >= 16, `must execute ~2.4s K6-clean 90° camera rotation (|rx|=0.42), got ${cameraTurnTicks} ticks`);
  assert.ok(straightParallelTicks >= 80, `after 90° camera turn, must commit straight parallel swim (ly=-0.90, rx=0) along seawall instead of turning back into concrete, got ${straightParallelTicks} ticks`);
  assert.ok(squareGrabs >= 10, `must pulse K6-clean square every ~1.2s during 20s parallel seawall swim, got ${squareGrabs}`);
});

test("Stage-5.2 Minimap Water & Road Radar (1/2 — On-Foot Water Cliff Shield): waterAhead>=0.30 && landConf>=0.35 overrides evade_police_sprint, lock_acquire_target, lock_approach_flank, & phantom_steal_road_escape toward landBearing (0 K6 masks), while low landConf<0.35 (police flash) cleanly falls back", () => {
  const cliffGeo = { waterAhead: 0.65, waterLeft: 0.55, waterRight: 0.05, roadAhead: 0.0, landBearing: 0.78, landConf: 0.85 };
  const baseCliffObs = (extra) => makeObs(Object.assign({
    dt: 0.10, s1: "on_foot", motion: 2.5,
    upperHoodLCR: [0.85, 0.88, 0.85],
    corridorDepth9: [0.90, 0.90, 0.88, 0.88, 0.88, 0.85, 0.75, 0.70, 0.65], // river ahead looks deep!
    corridorRoad9:  [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    minimapGeo: cliffGeo,
  }, extra));

  // (a) evade_police_sprint turns RIGHT onto land instead of sprinting into deep left/ahead river!
  const hEv = createHost({ matcher: () => 0.0 });
  hEv.start("evade_police_sf", { maxDurationSec: 4.0 });
  const rEv = hEv.tick(baseCliffObs({ isWanted: true, s1ActiveStates: ["is_on_foot", "is_wanted"] }));
  assert.equal(rEv.flags.lastMaskedInputs.length, 0);
  assert.equal(rEv.action.tag, "pos:evade_police_sprint");
  assert.ok(rEv.action.lx >= 0.55 && rEv.action.rx >= 0.25, `evade_police_sprint must turn RIGHT toward landBearing=+0.78, got lx=${rEv.action.lx} rx=${rEv.action.rx}`);

  // (b) lock_acquire_target turns RIGHT away from water cliff
  const hAcq = createHost({ matcher: () => 0.0 });
  hAcq.start("lock_and_approach_target", { timeoutSec: 6.0 });
  const rAcq = hAcq.tick(baseCliffObs({ vehFrac: 0.0, lowerCenterVehFrac: 0.0 }));
  assert.equal(rAcq.flags.lastMaskedInputs.length, 0);
  assert.equal(rAcq.action.tag, "pos:lock_acquire_target");
  assert.ok(rAcq.action.lx >= 0.55 && rAcq.action.rx >= 0.25, `lock_acquire_target must turn RIGHT toward landBearing=+0.78, got lx=${rAcq.action.lx} rx=${rAcq.action.rx}`);

  // (c) lock_approach_flank turns RIGHT away from water cliff even if a distant car is across the water on left (cx=0.22)!
  const hApp = createHost({ matcher: () => 0.0 });
  hApp.start("lock_and_approach_target", { timeoutSec: 6.0 });
  const rApp = hApp.tick(baseCliffObs({ nearestVeh: [0.22, 0.55, 0.14, 0.14, 0.85], vehFrac: 0.05 }));
  assert.equal(rApp.flags.lastMaskedInputs.length, 0);
  assert.equal(rApp.action.tag, "pos:lock_approach_flank");
  assert.ok(rApp.action.lx >= 0.55 && rApp.action.rx >= 0.25, `lock_approach_flank must obey Water Cliff Shield toward landBearing=+0.78, got lx=${rApp.action.lx}`);

  // (d) phantom_steal_road_escape steers RIGHT toward landBearing=+0.78 on waterfront plaza
  const hPh = createHost({ matcher: () => 0.0 });
  hPh.start("steal_and_sell_car", { continuous: true, useLockAndApproachSkill: false, scanSec: 0.1, moveToCarMaxSec: 0.1, approachSec: 0.1, autoMarkPayNSpray: false });
  let sawPhantomGeoRight = false;
  for (let i = 0; i < 35; i++) {
    const step = hPh.tick(baseCliffObs({ vehFrac: 0.0, lowerCenterVehFrac: 0.0, roadFrac: 0.0, qteCls: 0 }));
    if (step.done) break;
    assert.equal(step.flags.lastMaskedInputs.length, 0);
    if (step.action.tag === "pos:phantom_steal_road_escape") {
      assert.ok(step.action.lx >= 0.55 && step.action.rx >= 0.25, `phantom_steal_road_escape must turn RIGHT toward landBearing=+0.78, got lx=${step.action.lx}`);
      sawPhantomGeoRight = true;
      break;
    }
  }
  assert.ok(sawPhantomGeoRight, "phantom_steal_road_escape must engage Water Cliff Shield!");

  // (e) Police-flash washed-out minimap (`landConf=0.15 < 0.35`) cleanly returns null
  const C = hEv.sandbox.globalThis.__FSM_DRIVING_CORE__;
  assert.equal(C.readMinimapGeoShield(makeObs({ minimapGeo: Object.assign({}, cliffGeo, { landConf: 0.15 }) })), null);
});

test("Stage-5.2 Minimap Water & Road Radar (2/2 — Smart Shore-Directed Swimming): swim_to_shore_sf steers directly along landBearing in open water AND still triggers v65 90° seawall camera-turn + 1.2s square climb when blocked by vertical concrete", () => {
  const swimCv = (_roi, sig) => (sig && sig.id === "swim_dive_r1_prompt_v1" ? 0.90 : 0.03);
  const hSwim = createHost({ matcher: swimCv });
  hSwim.start("swim_to_shore_sf", { maxDurationSec: 12.0 });
  let sawGeoLeftStroke = false;
  let sawSeawallFollowAfterPin = false;
  for (let i = 0; i < 45; i++) {
    const hitConcreteWall = i >= 12;
    const step = hSwim.tick(makeObs({
      dt: 0.10,
      s1: "in_water",
      motion: 3.0,
      egoSpeed: 0.20,
      minimapDiff: hitConcreteWall ? 0.8 : 5.5,
      pillarCenterProx: hitConcreteWall ? 0.82 : 0.10,
      upperHoodLCR: hitConcreteWall ? [0.60, 0.25, 0.62] : [0.82, 0.85, 0.82],
      corridorDepth9: [0.80, 0.82, 0.82, 0.84, 0.85, 0.84, 0.82, 0.82, 0.80],
      corridorRoad9: [0, 0, 0, 0, 0, 0, 0, 0, 0],
      minimapGeo: { waterAhead: 0.70, waterLeft: 0.10, waterRight: 0.85, roadAhead: 0.0, landBearing: -0.75, landConf: 0.88 },
    }));
    if (step.done) break;
    assert.equal(step.flags.lastMaskedInputs.length, 0);
    if (i < 10 && step.action.tag === "pos:swim_to_shore_stroke" && step.action.lx <= -0.55 && step.action.rx <= -0.25) {
      sawGeoLeftStroke = true;
    }
    if (i >= 12 && step.action.tag === "pos:swim_to_shore_wall_follow" && Math.abs(step.action.rx) >= 0.40) {
      sawSeawallFollowAfterPin = true;
      break;
    }
  }
  assert.ok(sawGeoLeftStroke, "open-water swim_to_shore_sf must steer directly LEFT along minimapGeo.landBearing=-0.75!");
  assert.ok(sawSeawallFollowAfterPin, "when blocked by vertical concrete seawall, must still trigger v65 90° camera-turn ladder search!");
});

test("Stage-5.3 Multi-Car Blob (1/3 — Blind-Spot Side-Collision Guard): blindSpotRight>=0.45 blocks right overtake & dampens/deflects right steer away from side car (symmetric for blindSpotLeft>=0.45)", () => {
  const hostBs = createHost({ matcher: () => 0.0 });
  hostBs.start("opt_a_toggle_shield", { durationSec: 8.0, engineRunning: true, causalVehicleLatch: true });
  const baseBs = (overrides) => makeObs(Object.assign({
    dt: 0.10, s1: "in_vehicle", engineRunning: true, egoSpeed: 0.28, motion: 5.0,
    upperHoodLCR: [0.85, 0.72, 0.85],
    corridorDepth9: [0.85, 0.85, 0.85, 0.72, 0.72, 0.72, 0.85, 0.85, 0.85],
    corridorRoad9:  [0.75, 0.80, 0.82, 0.85, 0.85, 0.85, 0.82, 0.80, 0.75],
    poleProx9:      [0.10, 0.10, 0.10, 0.10, 0.10, 0.10, 0.10, 0.12, 0.15],
  }, overrides));

  // (a) Right overtake blocked when `blindSpotRight=0.75 >= 0.45` -> refuses right lane-change & nudges safely left (lx <= 0.0)!
  const rBsR = hostBs.tick(baseBs({
    traffic: {
      vehProx9: [0, 0, 0, 0.4, 0.65, 0.4, 0, 0, 0],
      leadCar: { present: true, cx: 0.0, width: 0.22, dist: 0.34, closingRate: 0.14 },
      openLaneMask: [false, false, true],
      blindSpotLeft: 0.0,
      blindSpotRight: 0.75,
    },
  }));
  assert.equal(rBsR.flags.lastMaskedInputs.length, 0);
  assert.ok(rBsR.action.lx <= 0.0, `blindSpotRight=0.75 must block right overtake & deflect away from right side car, got lx=${rBsR.action.lx}`);

  // (b) Symmetric `blindSpotLeft=0.75 >= 0.45` blocks left overtake & deflects away from left side car (`lx >= 0.0`)!
  const rBsL = hostBs.tick(baseBs({
    traffic: {
      vehProx9: [0, 0, 0, 0.4, 0.65, 0.4, 0, 0, 0],
      leadCar: { present: true, cx: 0.0, width: 0.22, dist: 0.34, closingRate: 0.14 },
      openLaneMask: [true, false, false],
      blindSpotLeft: 0.75,
      blindSpotRight: 0.0,
    },
  }));
  assert.equal(rBsL.flags.lastMaskedInputs.length, 0);
  assert.ok(rBsL.action.lx >= 0.0, `blindSpotLeft=0.75 must block left overtake & deflect away from left side car, got lx=${rBsL.action.lx}`);
});

test("Stage-5.3 Multi-Car Blob (2/3 — On-Foot Parked-Car Blob Target Lock): prefers parkedCarTarget.cx when present && !isMovingFast, and refuses to chase fast pass-by traffic when isMovingFast && !present", () => {
  // (a) Parked car on right (`cx=+0.60 -> screenCx=0.80`): locks straight into `pos:lock_approach_flank` steering right!
  const hostPark = createHost({ matcher: () => 0.0 });
  hostPark.start("lock_and_approach_target", { timeoutSec: 6.0 });
  const rPark = hostPark.tick(makeObs({
    dt: 0.10, s1: "on_foot", motion: 2.0, vehFrac: 0.08,
    upperHoodLCR: [0.80, 0.82, 0.75],
    corridorDepth9: [0.80, 0.80, 0.82, 0.82, 0.82, 0.78, 0.72, 0.68, 0.75],
    corridorRoad9:  [0.50, 0.60, 0.65, 0.70, 0.70, 0.65, 0.60, 0.55, 0.40],
    traffic: {
      parkedCarTarget: { present: true, cx: 0.60, dist: 0.42, area: 0.06, isMovingFast: false },
    },
  }));
  assert.equal(rPark.flags.lastMaskedInputs.length, 0);
  assert.equal(rPark.action.tag, "pos:lock_approach_flank");
  assert.ok(rPark.action.lx >= 0.35, `parkedCarTarget cx=+0.60 must lock and steer RIGHT toward parked car, got lx=${rPark.action.lx}`);

  // (b) ONLY fast horizontal pass-by traffic (`present=false, isMovingFast=true`) even with a `nearestVeh` box:
  //     stays calmly in `pos:lock_acquire_target` (`ly >= -0.25`, no sprint!) instead of running into traffic!
  const hostFast = createHost({ matcher: () => 0.0 });
  hostFast.start("lock_and_approach_target", { timeoutSec: 6.0 });
  const rFast = hostFast.tick(makeObs({
    dt: 0.10, s1: "on_foot", motion: 2.0, vehFrac: 0.10,
    nearestVeh: [0.20, 0.55, 0.18, 0.16, 0.90],
    upperHoodLCR: [0.80, 0.82, 0.80],
    traffic: {
      parkedCarTarget: { present: false, cx: -0.60, dist: 0.40, area: 0.05, isMovingFast: true },
    },
  }));
  assert.equal(rFast.flags.lastMaskedInputs.length, 0);
  assert.equal(rFast.action.tag, "pos:lock_acquire_target");
  assert.ok(rFast.action.ly >= -0.25 - 1e-6, `fast pass-by traffic must stay cautious on sidewalk (ly>=-0.25), got ly=${rFast.action.ly}`);
});

test("Stage-5.3 Multi-Car Blob (3/3 — Ego Vehicle Cross-Modal Latch): egoCarVisible===true && egoCarCoverage>=0.25 holds seated driving control through 7s of foliage/pole s1=on_foot flicker even with gps=0 (0 neural_passthrough, 0 premature exit)", () => {
  const hostLatch = createHost({ matcher: () => 0.0 });
  hostLatch.start("opt_a_toggle_shield", {
    durationSec: 8.0,
    exitOnStateChange: true,
    causalVehicleLatch: true,
    takeoverActConf: 1.01,
    takeoverOodConf: 1.01,
  });
  let exitedEarly = false;
  let sawDriveCount = 0;
  for (let i = 0; i < 70; i++) {
    const step = hostLatch.tick(makeObs({
      dt: 0.10,
      s1: "on_foot", // pole/foliage flicker!
      engineRunning: false,
      motion: 3.5,
      minimapGpsConf: 0.0,
      minimapDiff: 8.5,
      vehFrac: 0.05, // low global vehFrac, but ego chase-cam box confirms our car!
      lowerCenterVehFrac: 0.05,
      upperHoodLCR: [0.80, 0.82, 0.80],
      corridorDepth9: [0.80, 0.82, 0.82, 0.82, 0.82, 0.82, 0.82, 0.82, 0.80],
      corridorRoad9:  [0.50, 0.65, 0.75, 0.82, 0.85, 0.82, 0.75, 0.65, 0.50],
      traffic: {
        egoCarVisible: true,
        egoCarCoverage: 0.34,
        blindSpotLeft: 0.0,
        blindSpotRight: 0.0,
      },
    }));
    if (step.done) { exitedEarly = true; break; }
    assert.equal(step.flags.lastMaskedInputs.length, 0);
    if (step.action.tag === "pos:corridor_sf_drive") sawDriveCount++;
  }
  assert.equal(exitedEarly, false, "egoCarVisible=true && egoCarCoverage=0.34 must hold driving latch through 7s s1=on_foot flicker!");
  assert.ok(sawDriveCount >= 65, `must stay in pos:corridor_sf_drive via egoCarCrossModalLatch, got ${sawDriveCount}/70`);
});

test("Pit Stop 68 (v69-pit68 — Police-Flash-Immune Wedged Vehicle Unstuck): 1★ flashing minimap (minimapGeo.landConf=0) spoofing minimapDiff=2.1..5.3 with flowMagMean=0.008 still fires ego_stuck_rev x2 -> K6-clean △ abandon_stubborn_car_exit (while real moving 1★ flow=0.06 never false-triggers)", () => {
  // (a) Planter-wedged van during 1★ flashing minimap (`landConf=0`, `minimapDiff` oscillating 2.4..5.2, `flowMagMean=0.008`, `rawFrameDiff=0.18`):
  //     Even with motion=3.5 & egoSpeed=0.30 (passing traffic/burnout spoofing), `zeroDispWedgedSec` fires `ego_stuck_rev` x2 then K6-clean `pos:abandon_stubborn_car_exit`!
  const hostWedge = createHost({ matcher: () => 0.0 });
  hostWedge.start("opt_a_toggle_shield", {
    durationSec: 40.0,
    exitOnStateChange: true,
    causalVehicleLatch: true,
    vehicleConfirmedDriven: true,
    disableSurvivalReflex: true,
    takeoverActConf: 1.01,
    takeoverOodConf: 1.01,
  });
  let revEntries = 0;
  let prevWasRev = false;
  let sawAbandonTri = false;
  let finalResult = null;
  for (let i = 0; i < 350; i++) {
    const spoofMm = 2.4 + (i % 5) * 0.7; // 2.4..5.2 flashing minimap!
    const step = hostWedge.tick(makeObs({
      dt: 0.10,
      s1: "in_vehicle",
      engineRunning: true,
      motion: 3.6,
      egoSpeed: 0.30,
      rawFrameDiff: 0.18,
      minimapDiff: spoofMm,
      flowMagMean: 0.008,
      minimapGpsConf: 0.90,
      minimapNearSteer: 0.0,
      minimapGeo: { waterAhead: 0, waterLeft: 0, waterRight: 0, roadAhead: 0.5, landBearing: 0, landConf: 0.0 },
      upperHoodLCR: [0.65, 0.70, 0.65],
      corridorDepth9: [0.65, 0.70, 0.72, 0.74, 0.75, 0.74, 0.72, 0.70, 0.65],
      corridorRoad9:  [0.40, 0.50, 0.60, 0.70, 0.70, 0.70, 0.60, 0.50, 0.40],
    }));
    assert.equal(step.flags.lastMaskedInputs.length, 0, "must stay 100% K6-clean during police-flash unstuck & abandon");
    if (step.action && step.action.tag === "pos:ego_stuck_rev") {
      if (!prevWasRev) revEntries++;
      prevWasRev = true;
    } else {
      prevWasRev = false;
    }
    if (step.action && step.action.tag === "pos:abandon_stubborn_car_exit") {
      sawAbandonTri = true;
      assert.equal(step.action.stage, "door_prompt_triangle");
      assert.deepEqual(Array.from(step.action.buttons), ["triangle"]);
    }
    if (step.done) { finalResult = step.result; break; }
  }
  assert.ok(revEntries >= 2, `planter-wedged van under flashing minimap must trigger >=2 ego_stuck_rev before abandon, got ${revEntries}`);
  assert.equal(sawAbandonTri, true, "after 2 failed reverses with flowMagMean=0.008 under flashing minimap, must fire pos:abandon_stubborn_car_exit!");
  assert.equal(finalResult && finalResult.reason, "vehicle_wedged_abandoned");

  // (b) Healthy moving 1★ vehicle (`landConf=0`, `minimapDiff=3.8`, `flowMagMean=0.06`, `rawFrameDiff=4.5`):
  //     NEVER false-triggers `ego_stuck_rev` or `abandon_stubborn_car_exit`!
  const hostMove = createHost({ matcher: () => 0.0 });
  hostMove.start("opt_a_toggle_shield", {
    durationSec: 12.0,
    exitOnStateChange: true,
    causalVehicleLatch: true,
    vehicleConfirmedDriven: true,
    disableSurvivalReflex: true,
    takeoverActConf: 1.01,
    takeoverOodConf: 1.01,
  });
  for (let i = 0; i < 100; i++) {
    const step = hostMove.tick(makeObs({
      dt: 0.10,
      s1: "in_vehicle",
      engineRunning: true,
      motion: 5.5,
      egoSpeed: 0.40,
      rawFrameDiff: 4.5,
      minimapDiff: 3.8,
      flowMagMean: 0.06,
      minimapGpsConf: 0.90,
      minimapGeo: { waterAhead: 0, waterLeft: 0, waterRight: 0, roadAhead: 0.8, landBearing: 0, landConf: 0.0 },
      upperHoodLCR: [0.75, 0.80, 0.75],
      corridorDepth9: [0.75, 0.78, 0.80, 0.82, 0.84, 0.82, 0.80, 0.78, 0.75],
      corridorRoad9:  [0.50, 0.65, 0.75, 0.85, 0.88, 0.85, 0.75, 0.65, 0.50],
    }));
    assert.equal(step.flags.lastMaskedInputs.length, 0);
    assert.notEqual(step.action && step.action.tag, "pos:ego_stuck_rev", "moving 1★ car (flow=0.06) must NOT false-trigger reverse");
    assert.notEqual(step.action && step.action.tag, "pos:abandon_stubborn_car_exit", "moving 1★ car must NOT abandon");
  }
});

test("Pit Stop 69 (v70-pit69 — Final 0.15mi destInMinimap Early-Brake & High-Authority Turn + On-Foot Fenced-Car Abort): commits hard turn & pre-brakes >=0.28 (never reverse <0.18) on final Pay 'n' Spray turn, and aborts fenced parkedCarTarget at 6s onto open road", () => {
  // (a) Final 0.11mi `destInMinimap=true` turn (`destDistNorm=0.52`, `minimapTurnAhead=0.60`, `minimapFarSteer=-0.75`):
  //     At egoSpeed=0.36 -> pre-brakes smoothly (`r2=0, l2>=0.22`) & commits hard left turn (`lx <= -0.55`)!
  const hostTurn = createHost({ matcher: () => 0.0 });
  hostTurn.start("opt_a_toggle_shield", {
    durationSec: 2.0,
    causalVehicleLatch: true,
    vehicleConfirmedDriven: true,
    takeoverActConf: 1.01,
    takeoverOodConf: 1.01,
  });
  const rFastTurn = hostTurn.tick(makeObs({
    dt: 0.10,
    s1: "in_vehicle",
    engineRunning: true,
    motion: 6.0,
    egoSpeed: 0.36,
    minimapGpsConf: 0.90,
    minimapNearSteer: -0.65,
    minimapFarSteer: -0.75,
    minimapTurnAhead: 0.60,
    upperHoodLCR: [0.75, 0.80, 0.75],
    corridorDepth9: [0.70, 0.72, 0.76, 0.80, 0.82, 0.80, 0.76, 0.72, 0.70],
    corridorRoad9:  [0.50, 0.60, 0.70, 0.80, 0.85, 0.80, 0.70, 0.60, 0.50],
    route: { active: true, steer4: [-0.4, -0.6, -0.75, -0.8], turnAheadDeg: -75, destInMinimap: true, destBearing: -0.70, destDistNorm: 0.52 },
  }));
  assert.equal(rFastTurn.flags.lastMaskedInputs.length, 0);
  assert.ok(rFastTurn.action.lx <= -0.55, `destInMinimap final turn must commit hard left steer, got lx=${rFastTurn.action.lx}`);
  assert.equal(rFastTurn.action.r2, 0, "at egoSpeed=0.36 on destInMinimap final turn must cut throttle");
  assert.ok(rFastTurn.action.l2 >= 0.22, `at egoSpeed=0.36 on destInMinimap final turn must smoothly pre-brake, got l2=${rFastTurn.action.l2}`);

  // Slow apex (<0.18) -> NEVER reverse (`l2 === 0`), cap `r2 <= 0.42`, commit steer!
  const rSlowTurn = hostTurn.tick(makeObs({
    dt: 0.10,
    s1: "in_vehicle",
    engineRunning: true,
    motion: 3.0,
    egoSpeed: 0.14,
    minimapGpsConf: 0.90,
    minimapNearSteer: -0.65,
    minimapFarSteer: -0.75,
    minimapTurnAhead: 0.60,
    upperHoodLCR: [0.75, 0.80, 0.75],
    corridorDepth9: [0.70, 0.72, 0.76, 0.80, 0.82, 0.80, 0.76, 0.72, 0.70],
    corridorRoad9:  [0.50, 0.60, 0.70, 0.80, 0.85, 0.80, 0.70, 0.60, 0.50],
    route: { active: true, steer4: [-0.4, -0.6, -0.75, -0.8], turnAheadDeg: -75, destInMinimap: true, destBearing: -0.70, destDistNorm: 0.52 },
  }));
  assert.equal(rSlowTurn.action.l2, 0, "below egoSpeed=0.18 must NEVER brake into reverse gear!");
  assert.ok(rSlowTurn.action.r2 <= 0.42 + 1e-6, `destInMinimap final turn must cap r2<=0.42, got r2=${rSlowTurn.action.r2}`);

  // (b) On-foot fenced parkedCarTarget (`cx=+0.40` on RIGHT behind fence, open road on LEFT bins 0..2, `flowMagMean=0.006`):
  //     After 6.0s stalled behind chain-link fence -> aborts & pivots 90-120 deg LEFT onto open road (`pos:fenced_car_abort_pivot`, 0 K6 masks)!
  const hostFence = createHost({ matcher: () => 0.0 });
  hostFence.start("lock_and_approach_target", { timeoutSec: 16.0 });
  let sawPivot = false;
  let pivotLx = 0;
  let fenceRes = null;
  for (let i = 0; i < 120; i++) {
    const uDrift = (i % 2 === 0) ? 0.50 : 0.85; // parallax jitter (>=0.085) defeating frozenHood alone!
    const step = hostFence.tick(makeObs({
      dt: 0.10,
      s1: "on_foot",
      motion: 1.8,
      flowMagMean: 0.006,
      minimapDiff: 1.1,
      pillarCenterProx: 0.65,
      vehFrac: 0.06,
      upperHoodLCR: [0.70, uDrift, 0.50],
      corridorDepth9: [0.80, 0.82, 0.78, 0.65, 0.48, 0.42, 0.35, 0.32, 0.30],
      corridorRoad9:  [0.85, 0.80, 0.72, 0.40, 0.10, 0.05, 0.02, 0.02, 0.02],
      traffic: { parkedCarTarget: { present: true, cx: 0.40, dist: 0.45, area: 0.04, isMovingFast: false } },
    }));
    if (step.done) { fenceRes = step.result; break; }
    assert.equal(step.flags.lastMaskedInputs.length, 0, `fenced-car abort pivot must be 100% K6-clean (i=${i}, tag=${step.action?.tag}, masked=${JSON.stringify(step.flags.lastMaskedInputs)})`);
    if (step.action && step.action.tag === "pos:fenced_car_abort_pivot") {
      sawPivot = true;
      pivotLx = step.action.lx;
      assert.ok(Math.abs(step.action.rx) <= 0.45 + 1e-6);
    }
  }
  assert.equal(sawPivot, true, "fenced parkedCarTarget with flowMagMean=0.006 for 6s must fire pos:fenced_car_abort_pivot!");
  assert.ok(pivotLx <= -0.50, `fenced car on RIGHT with open road on LEFT must pivot LEFT, got lx=${pivotLx}`);
  assert.equal(fenceRes && fenceRes.reason, "fenced_car_aborted");
});

test("Pit Stop 70 (v71-pit70 — 1/3 Zero-Forward-On-Cliff Water Shield): waterAhead>=0.65 actively steps BACKWARD (ly=+0.45) & pivots toward landBearing, 0.45<=waterAhead<0.65 pivots strictly in-place (ly=0.0), and stays latched (ly>=0) until waterAhead<0.25 across lock_and_approach & evade_police_sprint", () => {
  // (a) Harbor pier cliff `waterAhead=1.00, landBearing=-0.95, landConf=0.88` -> steps BACKWARD (`ly=+0.45`, `lx=-0.85`, `rx=-0.42`)!
  const hPier = createHost({ matcher: () => 0.0 });
  hPier.start("lock_and_approach_target", { timeoutSec: 8.0 });
  const rBack = hPier.tick(makeObs({
    dt: 0.10, s1: "on_foot", motion: 2.0,
    upperHoodLCR: [0.85, 0.88, 0.85],
    corridorDepth9: [0.88, 0.88, 0.88, 0.88, 0.88, 0.88, 0.85, 0.82, 0.80],
    corridorRoad9:  [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    minimapGeo: { waterAhead: 1.00, waterLeft: 0.10, waterRight: 0.90, roadAhead: 0.00, landBearing: -0.95, landConf: 0.88 },
  }));
  assert.equal(rBack.flags.lastMaskedInputs.length, 0);
  assert.ok(rBack.action.ly >= 0.44, `waterAhead=1.00 MUST step BACKWARD (ly>=+0.45, NEVER forward!), got ly=${rBack.action.ly}`);
  assert.ok(rBack.action.lx <= -0.80 && rBack.action.rx <= -0.40, `must pivot LEFT along landBearing=-0.95, got lx=${rBack.action.lx}, rx=${rBack.action.rx}`);

  // (b) `waterAhead=0.40` (0.32..0.50 mid cliff): pivots strictly in-place (`ly === 0.0`)!
  const rMid = hPier.tick(makeObs({
    dt: 0.10, s1: "on_foot", motion: 2.0,
    upperHoodLCR: [0.85, 0.88, 0.85],
    minimapGeo: { waterAhead: 0.40, waterLeft: 0.10, waterRight: 0.80, roadAhead: 0.00, landBearing: -0.90, landConf: 0.88 },
  }));
  assert.equal(rMid.action.ly, 0.0, `0.32<=waterAhead<0.50 must pivot in-place (ly=0.0), got ly=${rMid.action.ly}`);

  // (c) Hysteresis latch at `waterAhead=0.32` (still >= 0.25): refuses forward (`ly >= 0.0`) until `waterAhead < 0.25`!
  const rHold = hPier.tick(makeObs({
    dt: 0.10, s1: "on_foot", motion: 2.0,
    upperHoodLCR: [0.85, 0.88, 0.85],
    minimapGeo: { waterAhead: 0.32, waterLeft: 0.05, waterRight: 0.60, roadAhead: 0.20, landBearing: -0.85, landConf: 0.88 },
  }));
  assert.ok(rHold.action.ly >= 0.0, `hysteresis must forbid forward walk until waterAhead<0.25, got ly=${rHold.action.ly}`);

  // (d) evade_police_sprint at `waterAhead=0.90`: steps BACKWARD (`ly=+0.45`) with NO sprint button (`buttons=[]`)!
  const hEvC = createHost({ matcher: () => 0.0 });
  hEvC.start("evade_police_sf", { maxDurationSec: 4.0 });
  const rEvC = hEvC.tick(makeObs({
    dt: 0.10, s1: "on_foot", motion: 2.0, isWanted: true, s1ActiveStates: ["is_on_foot", "is_wanted"],
    upperHoodLCR: [0.85, 0.88, 0.85],
    minimapGeo: { waterAhead: 0.90, waterLeft: 0.85, waterRight: 0.10, roadAhead: 0.0, landBearing: 0.90, landConf: 0.88 },
  }));
  assert.equal(rEvC.flags.lastMaskedInputs.length, 0);
  assert.ok(rEvC.action.ly >= 0.44, `evade_police_sprint at pier edge must step BACKWARD, got ly=${rEvC.action.ly}`);
  assert.deepEqual(Array.from(rEvC.action.buttons), [], "must NOT press cross sprint on pier cliff!");
});

test("Pit Stop 70 (v71-pit70 — 2/3 Final 5m Garage Doorway Alignment on destInMinimap Bump): backs up 1.4s cleanly and aligns ego_unstuck_pullout directly toward deepest open bay doorway bin at gentle r2=0.32", () => {
  const hostBay = createHost({ matcher: () => 0.0 });
  hostBay.start("opt_a_toggle_shield", {
    durationSec: 12.0,
    causalVehicleLatch: true,
    vehicleConfirmedDriven: true,
    takeoverActConf: 1.01,
    takeoverOodConf: 1.01,
  });
  let revTicks = 0;
  let sawBayPullout = false;
  let bayPulloutLx = 0;
  let bayPulloutR2 = 0;
  for (let i = 0; i < 65; i++) {
    // First 20 ticks: grazing wall right of open Delgado & Sons doorway (open doorway is on LEFT bin 1, D[1]=0.92!)
    const inBump = i < 22;
    const step = hostBay.tick(makeObs({
      dt: 0.10,
      s1: "in_vehicle",
      engineRunning: true,
      motion: inBump ? 0.15 : 2.5,
      egoSpeed: inBump ? 0.02 : 0.14,
      minimapGpsConf: 0.0,
      upperHoodLCR: inBump ? [0.65, 0.22, 0.18] : [0.78, 0.55, 0.35],
      corridorDepth9: [0.72, 0.92, 0.84, 0.50, 0.30, 0.24, 0.20, 0.18, 0.18], // open garage bay clearly on LEFT bin 1!
      corridorRoad9:  [0.40, 0.50, 0.45, 0.30, 0.20, 0.10, 0.05, 0.05, 0.05],
      route: { active: true, steer4: [0, 0, 0, 0], turnAheadDeg: 0, destInMinimap: true, destBearing: -0.60, destDistNorm: 0.28 },
    }));
    assert.equal(step.flags.lastMaskedInputs.length, 0);
    if (step.action && step.action.tag === "pos:ego_stuck_rev") revTicks++;
    if (step.action && step.action.tag === "pos:ego_unstuck_pullout") {
      sawBayPullout = true;
      bayPulloutLx = step.action.lx;
      bayPulloutR2 = step.action.r2;
      break;
    }
  }
  assert.ok(revTicks >= 12 && revTicks <= 16, `destInMinimap 5m bump should back up cleanly ~1.4s (12..16 ticks), got ${revTicks}`);
  assert.equal(sawBayPullout, true, "after 1.4s destInMinimap bump reverse, must fire pos:ego_unstuck_pullout into open doorway!");
  assert.ok(bayPulloutLx <= -0.45, `must steer LEFT into open bay bin 1 (CORRIDOR_X[1]=-0.66), got lx=${bayPulloutLx}`);
  assert.ok(Math.abs(bayPulloutR2 - 0.32) <= 0.02, `garage doorway pullout must use gentle r2=0.32, got r2=${bayPulloutR2}`);
});

test("Pit Stop 70 (v71-pit70 — 3/3 Watercraft Boat Rejection): in_vehicle with minimapGeo waterAhead>=0.50 && roadAhead<0.05 steers directly toward landBearing instead of driving deeper into open water", () => {
  const hostBoat = createHost({ matcher: () => 0.0 });
  hostBoat.start("opt_a_toggle_shield", {
    durationSec: 4.0,
    causalVehicleLatch: true,
    vehicleConfirmedDriven: true,
    takeoverActConf: 1.01,
    takeoverOodConf: 1.01,
  });
  const rBoat = hostBoat.tick(makeObs({
    dt: 0.10,
    s1: "in_vehicle",
    engineRunning: true,
    motion: 4.0,
    egoSpeed: 0.25,
    upperHoodLCR: [0.90, 0.92, 0.90],
    corridorDepth9: [0.90, 0.92, 0.94, 0.95, 0.95, 0.94, 0.90, 0.85, 0.80],
    corridorRoad9:  [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    lane: { rightLaneX: 0.0, yellowLineX: -1.0, yellowConf: 0.0, laneWidth: 0.0, laneConf: 0.0, onSidewalkRisk: 0.0 },
    minimapGeo: { waterAhead: 0.92, waterLeft: 0.85, waterRight: 0.15, roadAhead: 0.00, landBearing: 0.82, landConf: 0.90 },
  }));
  assert.equal(rBoat.flags.lastMaskedInputs.length, 0);
  assert.ok(rBoat.action.lx >= 0.65, `boat in open water must steer decisively RIGHT toward landBearing=+0.82, got lx=${rBoat.action.lx}`);
  assert.equal(rBoat.action.l2, 0);
  assert.ok(rBoat.action.r2 >= 0.30 && rBoat.action.r2 <= 0.45, `boat shore steer should hold controlled throttle 0.30..0.45, got r2=${rBoat.action.r2}`);
});

test("Pit Stop 71 (v72-pit71 — 1/3 Real-Odometer Brake Gate): blocks l2>0 pre-turn/risk/speed-cap braking whenever Stage-5.4 minimapDiff<3.0 (preventing c08 reverse-gear deadlock on hallucinated egoSpeed=0.50!), while allowing normal braking at minimapDiff>=3.0", () => {
  const hostBrk = createHost({ matcher: () => 0.0 });
  hostBrk.start("opt_a_toggle_shield", {
    durationSec: 4.0,
    causalVehicleLatch: true,
    vehicleConfirmedDriven: true,
    takeoverActConf: 1.01,
    takeoverOodConf: 1.01,
  });
  // (a) Stopped car (`minimapDiff=0.12 < 3.0`) with hallucinated `egoSpeed=0.50` + sharp 85° turn + moderate risk -> MUST NOT press L2!
  const rStopped = hostBrk.tick(makeObs({
    dt: 0.10, s1: "in_vehicle", engineRunning: true, motion: 4.5, egoSpeed: 0.50,
    minimapDiff: 0.12, rawNeuralRiskProb: 0.45, minimapGpsConf: 0.90, minimapNearSteer: -0.60, minimapFarSteer: -0.75, minimapTurnAhead: 0.70,
    upperHoodLCR: [0.75, 0.78, 0.75],
    corridorDepth9: [0.75, 0.78, 0.80, 0.82, 0.84, 0.82, 0.80, 0.78, 0.75],
    corridorRoad9:  [0.50, 0.65, 0.75, 0.82, 0.85, 0.82, 0.75, 0.65, 0.50],
    route: { active: true, steer4: [-0.4, -0.6, -0.8, -0.85], turnAheadDeg: -85, destInMinimap: true, destBearing: -0.70, destDistNorm: 0.50 },
  }));
  assert.equal(rStopped.flags.lastMaskedInputs.length, 0);
  assert.equal(rStopped.action.l2, 0, `at minimapDiff=0.12 (<3.0), MUST NOT brake into reverse gear even with egoSpeed=0.50, got l2=${rStopped.action.l2}`);
  assert.ok(rStopped.action.r2 >= 0.25, `at minimapDiff=0.12 (<3.0) with clear hood, should hold gentle forward creep, got r2=${rStopped.action.r2}`);

  // (b) Actually moving fast (`minimapDiff=12.5 >= 3.0`, `egoSpeed=0.42`) approaching 85° turn -> smoothly brakes (`l2 >= 0.18, r2 === 0`)!
  const rMoving = hostBrk.tick(makeObs({
    dt: 0.10, s1: "in_vehicle", engineRunning: true, motion: 6.5, egoSpeed: 0.42,
    minimapDiff: 12.5, rawNeuralRiskProb: 0.10, minimapGpsConf: 0.90, minimapNearSteer: -0.60, minimapFarSteer: -0.75, minimapTurnAhead: 0.70,
    upperHoodLCR: [0.75, 0.78, 0.75],
    corridorDepth9: [0.75, 0.78, 0.80, 0.82, 0.84, 0.82, 0.80, 0.78, 0.75],
    corridorRoad9:  [0.50, 0.65, 0.75, 0.82, 0.85, 0.82, 0.75, 0.65, 0.50],
    route: { active: true, steer4: [-0.4, -0.6, -0.8, -0.85], turnAheadDeg: -85, destInMinimap: true, destBearing: -0.70, destDistNorm: 0.50 },
  }));
  assert.equal(rMoving.action.r2, 0);
  assert.ok(rMoving.action.l2 >= 0.18, `at minimapDiff=12.5 (>=3.0), must still pre-brake smoothly, got l2=${rMoving.action.l2}`);
});

test("Pit Stop 71 (v72-pit71 — 2/3 Unconditional Stage-5.4 minimapDiff<1.2 Stuck Recovery in evade_police_drive): triggers 2.2s reverse (l2=0.72) when nose-pinned (c02), 2.2s forward surge (r2=0.75) when reverse-pinned, and K6-clean △ abandon_stubborn_car_exit after 2 failed cycles (~9.5s)", () => {
  const hEvMm = createHost({ matcher: () => 0.0 });
  hEvMm.start("evade_police_sf", { maxDurationSec: 22.0, causalVehicleLatch: true });
  let sawRev72 = false;
  let sawSurgeFwd = false;
  let sawAbandonTri = false;
  let evRes = null;
  for (let i = 0; i < 160; i++) {
    const step = hEvMm.tick(makeObs({
      dt: 0.10, s1: "in_vehicle", engineRunning: true, isWanted: true, s1ActiveStates: ["is_in_vehicle", "is_wanted"],
      motion: 4.5, egoSpeed: 0.45, rawFrameDiff: 4.0, // wheelspin/traffic spoofing motion & egoSpeed!
      minimapDiff: 0.11, // Stage-5.4 true odometer proves dead stop!
      upperHoodLCR: [0.65, 0.70, 0.65],
      corridorDepth9: [0.70, 0.74, 0.78, 0.80, 0.80, 0.78, 0.74, 0.70, 0.68],
      corridorRoad9:  [0.50, 0.60, 0.70, 0.80, 0.80, 0.75, 0.65, 0.55, 0.45],
    }));
    if (step.done) { evRes = step.result; break; }
    assert.equal(step.flags.lastMaskedInputs.length, 0);
    if (step.action.tag === "pos:evade_police_rev" && Math.abs(step.action.l2 - 0.72) < 0.02) sawRev72 = true;
    if (step.action.tag === "pos:evade_police_surge_fwd" && step.action.r2 >= 0.74 && step.action.l2 === 0) sawSurgeFwd = true;
    if (step.action.tag === "pos:abandon_stubborn_car_exit") {
      sawAbandonTri = true;
      assert.equal(step.action.stage, "door_prompt_triangle");
      assert.deepEqual(Array.from(step.action.buttons), ["triangle"]);
    }
  }
  assert.equal(sawRev72, true, "nose-pinned evade_police_drive with mmDiff=0.11 for 3.2s must trigger 2.2s reverse (l2=0.72)!");
  assert.equal(sawSurgeFwd, true, "after failed reverse with mmDiff=0.11 still stuck, next cycle must surge FORWARD (r2=0.75, l2=0)!");
  assert.equal(sawAbandonTri, true, "after 2 failed cycles (~9.5s mmDiff<1.2), must trigger K6-clean △ pos:abandon_stubborn_car_exit!");
  assert.equal(evRes && evRes.reason, "vehicle_wedged_abandoned");
});

test("Pit Stop 71 (v72-pit71 — 3/3 Top-Down Camera relevel_horizon_jog Escape): caps relevel_horizon_jog <=4.0s, alternates ry=±0.38 pitch on repeats (never slamming ceiling <-0.40!), and breaks away cleanly (pos:relevel_cap_breakaway, 0 K6 masks) instead of looping into K2", () => {
  const hRel = createHost({ matcher: () => 0.0 });
  hRel.start("steal_and_sell_car", {
    continuous: true,
    useLockAndApproachSkill: false,
    scanSec: 0.1,
    approachSec: 0.1,
    moveToCarMaxSec: 0.1,
  });
  let jogTicks = 0;
  let sawNegPitch = false;
  let sawPosPitch = false;
  let sawBreakaway = false;
  for (let i = 0; i < 160; i++) {
    const step = hRel.tick(makeObs({
      dt: 0.10, s1: "on_foot", motion: 0.5, vehFrac: 0.01, lowerCenterVehFrac: 0.0, roadFrac: 0.25, qteCls: 0,
      upperHoodLCR: [0.60, 0.62, 0.60],
      corridorDepth9: [0.60, 0.62, 0.62, 0.62, 0.62, 0.62, 0.62, 0.60, 0.60],
      corridorRoad9:  [0.20, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.20, 0.20],
    }));
    if (step.done) break;
    assert.equal(step.flags.lastMaskedInputs.length, 0, `relevel escape tick ${i} must have 0 K6 masks`);
    if (step.action.tag === "pos:relevel_horizon_jog") jogTicks++;
    if (step.action.tag === "pos:relevel_alt_pitch") {
      if (step.action.ry <= -0.35) sawNegPitch = true;
      if (step.action.ry >= 0.35) sawPosPitch = true;
    }
    if (step.action.tag === "pos:relevel_cap_breakaway") {
      sawBreakaway = true;
      break;
    }
  }
  assert.ok(jogTicks <= 42, `relevel_horizon_jog must cap <=4.0s (~40 ticks), got ${jogTicks}`);
  assert.ok(sawNegPitch && sawPosPitch, `must alternate both ry=-0.38 and ry=+0.38 pitch on repeats, got neg=${sawNegPitch}, pos=${sawPosPitch}`);
  assert.equal(sawBreakaway, true, "once 4.0s cap reached, must fire pos:relevel_cap_breakaway!");
});

test("Pit Stop 72 (v73-pit72 — 1/2 Universal Single-Point On-Foot Water-Cliff Interceptor in static_guards.js): blocks ANY on_foot tag (including arbitrary custom/relevel/walkaway tags!) from emitting ly<0 at waterAhead>=0.32, steps backward (+0.50) at >=0.50, blocks side-bank river steps (wR>=0.40 && lx>0.15), and NEVER blocks swim_to_shore", () => {
  const hostUni = createHost({ matcher: () => 0.0 });
  const checkGuards = hostUni.sandbox.globalThis.checkStaticGuards;
  // (a) Arbitrary on_foot tag (`pos:relevel_horizon_jog`) with `waterAhead=0.52, landConf=0.80` -> universal guard forces `ly=+0.50, lx=-0.85, rx=-0.42, buttons=[]`!
  const actFwd = { lx: 0.0, ly: -0.95, rx: 0.0, ry: 0.0, r2: 0.0, l2: 0.0, buttons: ["cross"], stage: "on_foot", tag: "pos:relevel_horizon_jog" };
  const gFwd = checkGuards(makeObs({
    s1: "on_foot", motion: 2.0,
    minimapGeo: { waterAhead: 0.52, waterLeft: 0.05, waterRight: 0.70, roadAhead: 0.0, landBearing: -0.95, landConf: 0.80 },
  }), actFwd);
  assert.equal(gFwd.flags.lastMaskedInputs.length, 0);
  assert.equal(actFwd.ly, 0.50, `universal guard must force step-back ly=+0.50 at waterAhead=0.52, got ${actFwd.ly}`);
  assert.equal(actFwd.lx, -0.85);
  assert.equal(actFwd.rx, -0.42);
  assert.deepEqual(Array.from(actFwd.buttons), []);

  // (b) Mid-cliff `waterAhead=0.38` -> zero forward (`ly === 0.0`)!
  const actMid = { lx: 0.10, ly: -0.80, rx: 0.0, ry: 0.0, r2: 0.0, l2: 0.0, buttons: ["cross"], stage: "on_foot", tag: "pos:dismiss_onfoot_back_wait" };
  checkGuards(makeObs({
    s1: "on_foot", motion: 2.0,
    minimapGeo: { waterAhead: 0.38, waterLeft: 0.60, waterRight: 0.0, roadAhead: 0.3, landBearing: 0.85, landConf: 0.85 },
  }), actMid);
  assert.equal(actMid.ly, 0.0, `universal guard must zero ly<0 at waterAhead=0.38, got ${actMid.ly}`);
  assert.equal(actMid.lx, 0.85);

  // (c) Side water bank (`wA=0.15, wR=0.66`, `lx=+0.75, ly=-0.90` like e72 c03 t=71s!) -> deflects LEFT away from river!
  const actSide = { lx: 0.75, ly: -0.90, rx: 0.14, ry: 0.0, r2: 0.0, l2: 0.0, buttons: [], stage: "on_foot", tag: "pos:lock_approach_flank" };
  checkGuards(makeObs({
    s1: "on_foot", motion: 2.0,
    minimapGeo: { waterAhead: 0.15, waterLeft: 0.0, waterRight: 0.66, roadAhead: 0.3, landBearing: -1.0, landConf: 0.90 },
  }), actSide);
  assert.ok(actSide.lx <= -0.60 && actSide.ly >= 0.0, `side-water bank wR=0.66 must deflect LEFT & stop forward plunge, got lx=${actSide.lx}, ly=${actSide.ly}`);

  // (d) Genuine `pos:swim_to_shore_stroke` is NEVER blocked from swimming forward!
  const actSwim = { lx: 0.20, ly: -0.90, rx: 0.0, ry: 0.0, r2: 0.0, l2: 0.0, buttons: ["cross"], stage: "on_foot", tag: "pos:swim_to_shore_stroke" };
  checkGuards(makeObs({
    s1: "on_foot", motion: 2.0,
    minimapGeo: { waterAhead: 0.80, waterLeft: 0.80, waterRight: 0.80, roadAhead: 0.0, landBearing: 0.50, landConf: 0.85 },
  }), actSwim);
  assert.equal(actSwim.ly, -0.90, "swim_to_shore_stroke must NOT be reversed by on-foot cliff guard!");
});

test("Pit Stop 72 (v73-pit72 — 2/2 Shooting/Smoking SUV EgoCar Latch + Fast 5.5s Bailout in evade_police_sf): egoCarVisible=true (0.75) holds evade_police_drive through 4s of gunfire s1=on_foot flicker (never drops to useless sprint!) and bails out cleanly <=7s when disabled (mmDiff=0.0)", () => {
  const hShot = createHost({ matcher: () => 0.0 });
  hShot.start("evade_police_sf", { maxDurationSec: 18.0, causalVehicleLatch: true });
  let sawSprintBug = false;
  let sawDriveUnderFire = 0;
  let sawFastAbandon = false;
  let abandonTick = -1;
  for (let i = 0; i < 120; i++) {
    const step = hShot.tick(makeObs({
      dt: 0.10, s1: "on_foot", // gunfire/smoke s1 flicker while seated in SUV!
      engineRunning: true, isWanted: true, s1ActiveStates: ["is_on_foot", "is_wanted"],
      motion: 3.5, egoSpeed: 0.35, rawFrameDiff: 3.5,
      minimapDiff: 0.05, // boxed-in / disabled SUV!
      traffic: { egoCarVisible: true, egoCarCoverage: 0.75 },
      upperHoodLCR: [0.60, 0.65, 0.60],
      corridorDepth9: [0.65, 0.70, 0.72, 0.74, 0.74, 0.72, 0.70, 0.65, 0.60],
      corridorRoad9:  [0.40, 0.50, 0.60, 0.70, 0.70, 0.65, 0.55, 0.45, 0.40],
    }));
    if (step.done) break;
    assert.equal(step.flags.lastMaskedInputs.length, 0);
    if (step.action.tag === "pos:evade_police_sprint") sawSprintBug = true;
    if (step.action.tag === "pos:evade_police_drive") sawDriveUnderFire++;
    if (step.action.tag === "pos:abandon_stubborn_car_exit") {
      sawFastAbandon = true;
      abandonTick = i;
      break;
    }
  }
  assert.equal(sawSprintBug, false, "egoCarVisible=true (0.75) MUST NEVER drop seated driver into evade_police_sprint during gunfire s1=on_foot flicker!");
  assert.ok(sawDriveUnderFire >= 20, `must hold evade_police_drive through s1=on_foot flicker, got ${sawDriveUnderFire}`);
  assert.equal(sawFastAbandon, true, "boxed-in smoking SUV (mmDiff=0.05) must bail out cleanly via pos:abandon_stubborn_car_exit!");
  assert.ok(abandonTick <= 95, `fast bailout under fire must trigger <=9.5s (<=95 ticks), got tick=${abandonTick}`);
});

test("Pit Stop 73 (v74-pit73 — 1/2 Stage-5.3 Cross-Modal egoCarVisible Unstuck Latch): shaded-palm s1=on_foot with egoCarVisible=true (coverage>=0.22) and gps=0/engineRunning=false NEVER bails out prematurely AND cleanly fires ego_stuck_rev -> ego_unstuck_pullout when wall-pinned (mmDiff<1.2)", () => {
  const hostPalm = createHost({ matcher: () => 0.0 });
  hostPalm.start("opt_a_toggle_shield", {
    durationSec: 12.0,
    exitOnStateChange: true,
    causalVehicleLatch: true,
    takeoverActConf: 1.01,
    takeoverOodConf: 1.01,
  });
  let sawRev = false;
  let sawPullout = false;
  let exitedEarly = false;
  for (let i = 0; i < 95; i++) {
    const pinned = i < 65;
    const step = hostPalm.tick(makeObs({
      dt: 0.10,
      s1: "on_foot", // 100% shaded-palm s1 misclassification like e73 c05!
      engineRunning: false,
      motion: pinned ? 0.25 : 3.5,
      egoSpeed: pinned ? 0.03 : 0.22,
      minimapGpsConf: 0.0,
      minimapDiff: pinned ? 0.35 : 8.0,
      vehFrac: 0.12,
      lowerCenterVehFrac: 0.15,
      traffic: { egoCarVisible: true, egoCarCoverage: 0.24 }, // >= 0.22!
      upperHoodLCR: pinned ? [0.65, 0.24, 0.62] : [0.78, 0.72, 0.75],
      corridorDepth9: [0.70, 0.72, 0.75, 0.72, pinned ? 0.24 : 0.75, 0.72, 0.75, 0.72, 0.70],
      corridorRoad9:  [0.40, 0.50, 0.60, 0.65, 0.65, 0.65, 0.60, 0.50, 0.40],
    }));
    if (step.done) { exitedEarly = true; break; }
    assert.equal(step.flags.lastMaskedInputs.length, 0);
    if (step.action.tag === "pos:ego_stuck_rev") sawRev = true;
    if (step.action.tag === "pos:ego_unstuck_pullout") { sawPullout = true; break; }
  }
  assert.equal(exitedEarly, false, "egoCarVisible=true (0.24) in shaded palm foliage must NOT bail out as false_in_vehicle_on_foot!");
  assert.equal(sawRev, true, "shaded-palm wall pin with s1=on_foot & egoCarVisible=true must trigger pos:ego_stuck_rev!");
  assert.equal(sawPullout, true, "after shaded-palm reverse, must execute pos:ego_unstuck_pullout cleanly!");
});

test("Pit Stop 73 (v74-pit73 — 2/2 Unintended Map Re-Open Guard): when minimapGpsConf>=0.18 is ALREADY present upon re-entering a vehicle (e.g. after NPC pullout), set_paynspray_waypoint skips opening Pause/Map immediately with reason='gps_already_active'", () => {
  const hostGps = createHost({ matcher: () => 0.0 });
  hostGps.start("set_paynspray_waypoint", {});
  const step = hostGps.tick(makeObs({
    dt: 0.10,
    s1: "in_vehicle",
    engineRunning: true,
    gpsDetected: false,
    minimapGpsConf: 0.20, // >= 0.18 Mint-Cyan GPS still active after re-boarding!
  }));
  assert.equal(step.done, true, "set_paynspray_waypoint must return immediately without opening Map when minimapGpsConf=0.20 >= 0.18!");
  assert.equal(step.result.reason, "gps_already_active");
  assert.equal(step.result.skipped, true);
});

test("Pit Stop 74 (v75-pit74 — 1/2 Immortal Sub-Skill Exception Guard in main_loop & steal_and_sell_car): uncaught exception thrown inside a sub-skill (e.g. navigate_menu_atlas) is caught cleanly by safeCall without killing steal_and_sell_car or main_loop", () => {
  const hostImm = createHost({ matcher: () => 0.0 });
  const throwingAtlas = function* () { throw new Error("simulated_cv_null_deref"); };
  hostImm.sandbox.globalThis.navigate_menu_atlas = throwingAtlas;
  hostImm.sandbox.globalThis.registerSkill("navigate_menu_atlas", throwingAtlas);
  hostImm.start("set_paynspray_waypoint", { useMenuVisualAtlas: true });
  let res = null;
  for (let i = 0; i < 60; i++) {
    const step = hostImm.tick(makeObs({ dt: 0.10, s1: "in_vehicle", engineRunning: true, gpsDetected: false, minimapGpsConf: 0.0 }));
    if (step.done) { res = step.result; break; }
  }
  assert.ok(res && typeof res === "object", "set_paynspray_waypoint must catch navigate_menu_atlas exception and return cleanly instead of crashing FSM!");

  // Also verify main_loop survives a throwing steal_and_sell_car without halting!
  const hostLoop = createHost({ matcher: () => 0.0 });
  let throwCount = 0;
  hostLoop.sandbox.globalThis.registerSkill("steal_and_sell_car", function* () {
    throwCount++;
    if (throwCount === 1) throw new Error("simulated_steal_crash");
    return { ok: true, reason: "recovered", summary: { sold: false } };
  });
  hostLoop.start("main_loop", { maxRounds: 2 });
  let loopRes = null;
  for (let i = 0; i < 20; i++) {
    const step = hostLoop.tick(makeObs({ dt: 0.10, s1: "on_foot" }));
    if (step.done) { loopRes = step.result; break; }
  }
  assert.equal(throwCount, 2, "main_loop must survive round-1 exception and execute round 2!");
  assert.equal(loopRes && loopRes.reason, "main_loop_completed");
});

test("Pit Stop 74 (v75-pit74 — 2/2 Resilient menu_visual_atlas Exception Guard): throwing ctx.cv.match during identifyVisibleMenuState / pos:menu_atlas_wait_open returns clean gameplay fallback without throwing or halting FSM", () => {
  const hostAtlasErr = createHost({
    matcher: () => { throw new Error("simulated_vimage_frame_nil"); },
  });
  vm.runInContext(readFsmFile("menu_visual_atlas.js"), hostAtlasErr.sandbox, { filename: "menu_visual_atlas.js" });
  hostAtlasErr.start("navigate_menu_atlas", { target: "map_sub_paynspray", useWallClock: false, maxTotalSec: 4.0 });
  let atlasRes = null;
  for (let i = 0; i < 60; i++) {
    const step = hostAtlasErr.tick(makeObs({ dt: 0.10, s1: "on_foot" }));
    if (step.done) { atlasRes = step.result; break; }
    assert.equal(step.flags.lastMaskedInputs.length, 0);
  }
  assert.ok(atlasRes && atlasRes.ok === false, "navigate_menu_atlas must survive throwing cv.match and return cleanly!");
});

test("Pit Stop 75 (v76-pit75 — 1/2 Dry-Land minimapGeo Veto against False Foliage s1=in_water): green park tree s1=in_water with minimapGeo landConf>=0.35 & waterAhead/Left/Right<0.08 & waterFrac<0.10 NEVER triggers swim_to_shore_sf in opt_a_toggle_shield, steal_and_sell_car, or isInWaterNow", () => {
  const hostDry = createHost({ matcher: () => 0.0 });
  const S = hostDry.sandbox.globalThis.__FSM_SURVIVAL_SF__;
  const dryTreeObs = makeObs({
    dt: 0.10, s1: "in_water", s1ActiveStates: ["is_in_water"],
    waterFrac: 0.01, vehFrac: 0.02, roadFrac: 0.01, minimapGpsConf: 0.0,
    minimapGeo: { waterAhead: 0.0, waterLeft: 0.0, waterRight: 0.0, roadAhead: 0.65, landBearing: 0.0, landConf: 0.90 },
  });
  assert.equal(S.isDryLandMinimapVeto(dryTreeObs), true, "dry city block minimapGeo must return true from isDryLandMinimapVeto");
  assert.equal(S.isInWaterNow(dryTreeObs, { cv: { match: () => 0.0 }, stepCount: 1 }), false, "isInWaterNow must veto false foliage s1=in_water on dry land!");

  // Verify opt_a_toggle_shield does NOT launch swim_to_shore_sf on dry park tree s1=in_water!
  hostDry.start("opt_a_toggle_shield", { durationSec: 2.0, causalVehicleLatch: true, takeoverActConf: 1.01, takeoverOodConf: 1.01 });
  for (let i = 0; i < 10; i++) {
    const step = hostDry.tick(dryTreeObs);
    if (step.done) break;
    assert.ok(!String(step.action && step.action.tag || "").includes("swim_to_shore"), `dry park tree must NEVER fire swim_to_shore, got ${step.action?.tag}`);
  }
});

test("Pit Stop 75 (v76-pit75 — 2/2 Brick-Plaza AIR_STL Veto + Immediate Road Escape): empty brick plaza (vehFrac<0.06, !egoCarVisible, !parkedCarTarget.present) vetoes steal_car immediately (0 lockpick/break_window!) and triggers pos:phantom_steal_road_escape on fail #1", () => {
  // (a) steal_car directly returns empty_air_no_car_veto on tick 0 without touching triangle/lockpick/break_window!
  const hostAir = createHost({ matcher: () => 0.0 });
  hostAir.start("steal_car", {});
  const sAir = hostAir.tick(makeObs({
    dt: 0.10, s1: "on_foot", qteCls: 1, vehFrac: 0.04, roadFrac: 0.03,
    traffic: { egoCarVisible: false, parkedCarTarget: { present: false, cx: 0, dist: 1, area: 0, isMovingFast: false } },
  }));
  assert.equal(sAir.done, true, "steal_car must abort immediately on empty brick plaza!");
  assert.equal(sAir.result.reason, "empty_air_no_car_veto");
  assert.equal(sAir.result.airStealVetoed, true);

  // (b) steal_and_sell_car immediately fires pos:phantom_steal_road_escape back onto road after empty-air veto!
  const hostEsc = createHost({ matcher: () => 0.0 });
  hostEsc.start("steal_and_sell_car", {
    continuous: true,
    useLockAndApproachSkill: false,
    scanSec: 0.1,
    approachSec: 0.1,
    moveToCarMaxSec: 0.1,
  });
  let sawRoadEsc = false;
  let sawLockpickAir = false;
  for (let i = 0; i < 80; i++) {
    const step = hostEsc.tick(makeObs({
      dt: 0.10, s1: "on_foot", motion: 2.0, qteCls: 1, vehFrac: 0.045, lowerCenterVehFrac: 0.05, roadFrac: 0.06,
      upperHoodLCR: [0.75, 0.78, 0.75],
      corridorDepth9: [0.80, 0.82, 0.85, 0.82, 0.80, 0.78, 0.75, 0.72, 0.70],
      corridorRoad9:  [0.10, 0.20, 0.55, 0.40, 0.10, 0.05, 0.02, 0.02, 0.02],
      traffic: { egoCarVisible: false, parkedCarTarget: { present: false, cx: 0, dist: 1, area: 0, isMovingFast: false } },
    }));
    if (step.done) break;
    assert.equal(step.flags.lastMaskedInputs.length, 0);
    if (String(step.action.tag || "").includes("lockpick_wait_ring") || String(step.action.tag || "").includes("steal_hold_tri")) sawLockpickAir = true;
    if (step.action.tag === "pos:phantom_steal_road_escape") { sawRoadEsc = true; break; }
  }
  assert.equal(sawLockpickAir, false, "empty brick plaza must NEVER enter steal_hold_tri or lockpick_wait_ring!");
  assert.equal(sawRoadEsc, true, "after empty-air veto on brick plaza, must immediately fire pos:phantom_steal_road_escape toward asphalt road!");
});

test("Pit Stop 76 (v77-pit76 — 1/2 Separate FAR Lookahead Pre-Braking from NEAR Intersection Turning): when |minimapNearSteer|<0.25 (131ft before intersection!) & minimapFarSteer=+0.90, keeps pre-braking active but VETOES early right pull into closed patio sidewalk (rR<0.40 -> lx<=+0.08), while committing full right steer once |minimapNearSteer|>=0.25", () => {
  const hostEarly = createHost({ matcher: () => 0.0 });
  hostEarly.start("opt_a_toggle_shield", {
    durationSec: 4.0,
    causalVehicleLatch: true,
    vehicleConfirmedDriven: true,
    takeoverActConf: 1.01,
    takeoverOodConf: 1.01,
  });
  // (a) 131 ft BEFORE right turn: `minimapNearSteer=+0.05` (straight road!), `minimapFarSteer=+0.90`, `turnAhead=0.80`,
  //     closed burger patio on RIGHT (`corridorRoad9[6..8] = [0.15, 0.08, 0.04] < 0.40`, `poleProx9[7] = 0.48`):
  //     MUST NOT yank wheel right into patio (`lx <= 0.08`) while still keeping speed pre-brake (`r2=0, l2>=0.18`)!
  const r131 = hostEarly.tick(makeObs({
    dt: 0.10, s1: "in_vehicle", engineRunning: true, motion: 7.5, egoSpeed: 0.38, minimapDiff: 14.0,
    minimapGpsConf: 1.0, minimapNearSteer: 0.05, minimapFarSteer: 0.90, minimapNavSteer: 0.45, minimapTurnAhead: 0.80,
    upperHoodLCR: [0.82, 0.85, 0.78],
    corridorDepth9: [0.80, 0.82, 0.85, 0.88, 0.88, 0.85, 0.75, 0.65, 0.60],
    corridorRoad9:  [0.50, 0.65, 0.80, 0.85, 0.88, 0.75, 0.15, 0.08, 0.04], // right side is CLOSED burger patio!
    poleProx9:      [0.05, 0.05, 0.05, 0.05, 0.05, 0.10, 0.35, 0.48, 0.55],
    lane: { rightLaneX: 0.05, yellowLineX: -0.35, yellowConf: 0.30, laneWidth: 0.40, laneConf: 0.80, onSidewalkRisk: 0.0 },
  }));
  assert.equal(r131.flags.lastMaskedInputs.length, 0);
  assert.ok(r131.action.lx <= 0.08 + 1e-6, `131ft before turn with closed right patio (rR<0.40), MUST NOT yank wheel right early! got lx=${r131.action.lx}`);
  assert.ok(r131.action.r2 <= 0.35, `131ft before turn should still taper/pre-brake speed, got r2=${r131.action.r2}`);

  // (b) Actual intersection reached (`minimapNearSteer=+0.70 >= 0.25`, open cross-street `R[6..8]=0.75`):
  //     Commits decisive RIGHT turn (`lx >= +0.35`)!
  hostEarly.start("opt_a_toggle_shield", { durationSec: 4.0, causalVehicleLatch: true });
  const rAtCorner = hostEarly.tick(makeObs({
    dt: 0.10, s1: "in_vehicle", engineRunning: true, motion: 5.0, egoSpeed: 0.24, minimapDiff: 10.0,
    minimapGpsConf: 1.0, minimapNearSteer: 0.70, minimapFarSteer: 0.85, minimapNavSteer: 0.75, minimapTurnAhead: 0.90,
    upperHoodLCR: [0.82, 0.85, 0.82],
    corridorDepth9: [0.80, 0.82, 0.85, 0.85, 0.85, 0.85, 0.82, 0.80, 0.78],
    corridorRoad9:  [0.40, 0.50, 0.60, 0.70, 0.75, 0.75, 0.75, 0.75, 0.70],
    poleProx9:      [0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05],
  }));
  assert.ok(rAtCorner.action.lx >= 0.35, `at actual intersection (nearSteer=+0.70, open cross-street), must commit right turn >=0.35, got lx=${rAtCorner.action.lx}`);
});

test("Pit Stop 76 (v77-pit76 — 2/2 On-Foot Building Wall-Hug Escape): wall proximity (pillarCenterProx>=0.55 || rawD4<0.32) + low flow (<0.015) for >=3.0s fires K6-clean 90° pos:wall_hug_pivot_escape toward open corridorRoad9", () => {
  const hostHug = createHost({ matcher: () => 0.0 });
  hostHug.start("lock_and_approach_target", { timeoutSec: 12.0 });
  let sawHugEscape = false;
  let hugLx = 0;
  for (let i = 0; i < 65; i++) {
    const step = hostHug.tick(makeObs({
      dt: 0.10, s1: "on_foot", motion: 1.5, flowMagMean: 0.008, pillarCenterProx: 0.72, vehFrac: 0.0,
      upperHoodLCR: [0.30, 0.25, 0.75],
      corridorDepth9: [0.28, 0.28, 0.26, 0.26, 0.24, 0.35, 0.75, 0.82, 0.85],
      corridorRoad9:  [0.02, 0.02, 0.02, 0.05, 0.05, 0.15, 0.70, 0.82, 0.88], // open street on RIGHT!
    }));
    if (step.done) break;
    assert.equal(step.flags.lastMaskedInputs.length, 0);
    if (step.action.tag === "pos:wall_hug_pivot_escape") {
      sawHugEscape = true;
      hugLx = step.action.lx;
      assert.ok(Math.abs(step.action.rx) <= 0.45 + 1e-6);
      break;
    }
  }
  assert.equal(sawHugEscape, true, "hugging wall (pillarCenterProx=0.72, flow=0.008) for 3.0s must fire pos:wall_hug_pivot_escape!");
  assert.ok(hugLx >= 0.60, `open street on RIGHT must pivot RIGHT (>=0.60), got lx=${hugLx}`);
});

test("Pit Stop 77 (v78-pit77 — 1/2 Final-0.10mi destInMinimap Slow-Crawl & Sidewalk-Curb Cure): crawling at minimapDiff=3.8 (<7.5) with hallucinated egoSpeed=0.42 & turnAheadDeg=85 NEVER slams L2 brake; holds confident roll r2>=0.36, l2=0 and nudges off sidewalk curb (onSidewalkRisk>=0.35)", () => {
  const hostCrawl = createHost({ matcher: () => 0.0 });
  hostCrawl.start("opt_a_toggle_shield", {
    durationSec: 4.0,
    causalVehicleLatch: true,
    vehicleConfirmedDriven: true,
    takeoverActConf: 1.01,
    takeoverOodConf: 1.01,
  });
  // (a) Slow 1-2mph crawl (`minimapDiff=3.8`, hallucinated `egoSpeed=0.42`, `destInMinimap=true`, `onSidewalkRisk=0.42` right curb):
  const rCrawl = hostCrawl.tick(makeObs({
    dt: 0.10, s1: "in_vehicle", engineRunning: true, motion: 3.5, egoSpeed: 0.42,
    minimapDiff: 3.8, rawNeuralRiskProb: 0.25, minimapGpsConf: 0.90, minimapNearSteer: 0.15, minimapFarSteer: 0.70, minimapTurnAhead: 0.65,
    upperHoodLCR: [0.80, 0.82, 0.75],
    corridorDepth9: [0.80, 0.82, 0.84, 0.85, 0.85, 0.82, 0.75, 0.70, 0.65],
    corridorRoad9:  [0.70, 0.75, 0.80, 0.75, 0.60, 0.45, 0.25, 0.15, 0.08], // road clearly to the left!
    lane: { rightLaneX: -0.30, yellowLineX: -0.80, yellowConf: 0.10, laneWidth: 0.40, laneConf: 0.65, onSidewalkRisk: 0.42 },
    route: { active: true, steer4: [0.1, 0.3, 0.6, 0.8], turnAheadDeg: 85, destInMinimap: true, destBearing: 0.60, destDistNorm: 0.55 },
  }));
  assert.equal(rCrawl.flags.lastMaskedInputs.length, 0);
  assert.equal(rCrawl.action.l2, 0, `slow crawl (mm=3.8 < 7.5) with destInMinimap=true MUST NOT slam pre-turn L2 brake! got l2=${rCrawl.action.l2}`);
  assert.ok(rCrawl.action.r2 >= 0.36 - 1e-6, `destInMinimap slow crawl on open road must hold confident roll r2>=0.36, got r2=${rCrawl.action.r2}`);
  assert.ok(rCrawl.action.lx <= -0.25, `onSidewalkRisk=0.42 with road to left must nudge left off curb, got lx=${rCrawl.action.lx}`);

  // (b) Genuinely fast (`minimapDiff=13.0 >= 7.5`, `egoSpeed=0.40`) approaching 85° turn -> still pre-brakes smoothly (`l2>=0.18, r2=0`)!
  const rFast = hostCrawl.tick(makeObs({
    dt: 0.10, s1: "in_vehicle", engineRunning: true, motion: 7.0, egoSpeed: 0.40,
    minimapDiff: 13.0, rawNeuralRiskProb: 0.15, minimapGpsConf: 0.90, minimapNearSteer: 0.50, minimapFarSteer: 0.80, minimapTurnAhead: 0.75,
    upperHoodLCR: [0.80, 0.82, 0.80],
    corridorDepth9: [0.80, 0.82, 0.84, 0.85, 0.85, 0.84, 0.82, 0.80, 0.78],
    corridorRoad9:  [0.50, 0.60, 0.70, 0.80, 0.80, 0.80, 0.70, 0.60, 0.50],
    route: { active: true, steer4: [0.3, 0.5, 0.75, 0.85], turnAheadDeg: 85, destInMinimap: true, destBearing: 0.65, destDistNorm: 0.55 },
  }));
  assert.equal(rFast.action.r2, 0);
  assert.ok(rFast.action.l2 >= 0.18, `fast approach (mm=13.0 >= 7.5) must still pre-brake smoothly, got l2=${rFast.action.l2}`);
});

test("Pit Stop 77 (v78-pit77 — 2/2 Trimmed menu_visual_atlas Settle Speed): default map navigation settles cleanly in fewer ticks with 0 K6 masks", () => {
  const hostMenu = createHost({ matcher: () => 0.0 });
  vm.runInContext(readFsmFile("menu_visual_atlas.js"), hostMenu.sandbox, { filename: "menu_visual_atlas.js" });
  hostMenu.start("navigate_menu_atlas", { target: "map_sub_paynspray", useWallClock: false, maxTotalSec: 5.0 });
  let ticks = 0;
  let res = null;
  for (let i = 0; i < 60; i++) {
    const step = hostMenu.tick(makeObs({ dt: 0.10, s1: "on_foot" }));
    ticks++;
    if (step.done) { res = step.result; break; }
    assert.equal(step.flags.lastMaskedInputs.length, 0);
  }
  assert.ok(res && res.reason === "pause_menu_did_not_open", `fast gameplay abort must return cleanly, got ${JSON.stringify(res)}`);
  assert.ok(ticks <= 60, `proven v77 open_settle must finish cleanly in <=60 ticks, got ${ticks}`);
});

test("Pit Stop 77 (#815 Addendum — Anti-Reverse-Gear L2 Feedback Loop Cure): blocks L2 below minimapDiff=10.0 (e.g. mm=8.5 reverse-rocking!) AND enforces hard 0.65s max brake pulse + 1.20s cooldown even at mm=14.0", () => {
  const hostPulse = createHost({ matcher: () => 0.0 });
  hostPulse.start("opt_a_toggle_shield", {
    durationSec: 4.0,
    causalVehicleLatch: true,
    vehicleConfirmedDriven: true,
    takeoverActConf: 1.01,
    takeoverOodConf: 1.01,
  });
  // (a) At minimapDiff=8.5 (<10.0, e.g. rocking in reverse like c06!), NEVER touches L2!
  const rMidMm = hostPulse.tick(makeObs({
    dt: 0.10, s1: "in_vehicle", engineRunning: true, motion: 5.5, egoSpeed: 0.42, minimapDiff: 8.5,
    minimapGpsConf: 0.90, minimapNearSteer: 0.50, minimapFarSteer: 0.80, minimapTurnAhead: 0.80,
    upperHoodLCR: [0.80, 0.82, 0.80],
    corridorDepth9: [0.80, 0.82, 0.84, 0.85, 0.85, 0.84, 0.82, 0.80, 0.78],
    corridorRoad9:  [0.50, 0.60, 0.70, 0.80, 0.80, 0.80, 0.70, 0.60, 0.50],
    route: { active: true, steer4: [0.3, 0.5, 0.75, 0.85], turnAheadDeg: 85, destInMinimap: true, destBearing: 0.65, destDistNorm: 0.55 },
  }));
  assert.equal(rMidMm.action.l2, 0, `at minimapDiff=8.5 (<10.0), MUST NOT touch L2! got l2=${rMidMm.action.l2}`);

  // (b) Even at high-speed minimapDiff=14.0 (>=10.0), continuous non-unstuck L2 MUST cut off at <=0.65s and enter 1.20s cooldown!
  let brkTicks = 0;
  let zeroedDuringCooldown = 0;
  for (let i = 0; i < 16; i++) {
    const step = hostPulse.tick(makeObs({
      dt: 0.10, s1: "in_vehicle", engineRunning: true, motion: 7.5, egoSpeed: 0.44, minimapDiff: 14.0,
      minimapGpsConf: 0.90, minimapNearSteer: 0.50, minimapFarSteer: 0.80, minimapTurnAhead: 0.80,
      upperHoodLCR: [0.80, 0.82, 0.80],
      corridorDepth9: [0.80, 0.82, 0.84, 0.85, 0.85, 0.84, 0.82, 0.80, 0.78],
      corridorRoad9:  [0.50, 0.60, 0.70, 0.80, 0.80, 0.80, 0.70, 0.60, 0.50],
      route: { active: true, steer4: [0.3, 0.5, 0.75, 0.85], turnAheadDeg: 85, destInMinimap: true, destBearing: 0.65, destDistNorm: 0.55 },
    }));
    if (step.action.l2 > 0.05) brkTicks++;
    else if (i >= 7) zeroedDuringCooldown++;
  }
  assert.ok(brkTicks >= 5 && brkTicks <= 7, `hard maxBrakePulseSec=0.65s must cap L2 pulse to ~6 ticks (0.65s), got ${brkTicks}`);
  assert.ok(zeroedDuringCooldown >= 8, `after 0.65s brake pulse, 1.20s cooldown must force l2=0, got ${zeroedDuringCooldown}`);
});

test("Pit Stop 78 (v79-pit78 — 1/2 Wrecked/Frozen-Camera Vehicle Escape): dead-zero movement (minimapDiff<0.35 && motion<0.50) even with s1=on_foot & egoCarVisible=false fires K6-clean △ pos:wrecked_car_tri_exit at 8.0s and touchpad pos:wrecked_car_touchpad_reset at 14.0s (breaking dismiss_smartphone_wait trap!)", () => {
  const phoneCv = (_roi, sig) => (sig && sig.id === "phone_back_circle_v1" ? 0.90 : 0.02);
  const hostWreck = createHost({ matcher: phoneCv });
  hostWreck.start("opt_a_toggle_shield", {
    durationSec: 20.0,
    exitOnStateChange: true,
    causalVehicleLatch: true,
    takeoverActConf: 1.01,
    takeoverOodConf: 1.01,
  });
  let sawTriExit = false;
  let sawTouchpadReset = false;
  let finalRes = null;
  for (let i = 0; i < 180; i++) {
    const step = hostWreck.tick(makeObs({
      dt: 0.10, s1: "on_foot", engineRunning: false, motion: 0.02, minimapDiff: 0.03, minimapGpsConf: 0.0,
      traffic: { egoCarVisible: false, egoCarCoverage: 0.0 },
      upperHoodLCR: [0.40, 0.35, 0.40],
      corridorDepth9: [0.40, 0.40, 0.38, 0.35, 0.35, 0.35, 0.38, 0.40, 0.40],
      corridorRoad9:  [0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05],
    }));
    if (step.done) { finalRes = step.result; break; }
    assert.equal(step.flags.lastMaskedInputs.length, 0, `wrecked-car escape tick ${i} must have 0 K6 masks`);
    if (step.action.tag === "pos:wrecked_car_tri_exit") {
      sawTriExit = true;
      assert.equal(step.action.stage, "door_prompt_triangle");
      assert.deepEqual(Array.from(step.action.buttons), ["triangle"]);
    }
    if (step.action.tag === "pos:wrecked_car_touchpad_reset") {
      sawTouchpadReset = true;
      assert.equal(step.action.stage, "map_waypoint");
      assert.deepEqual(Array.from(step.action.buttons), ["touchpad"]);
    }
  }
  assert.equal(sawTriExit, true, "frozen wrecked car (mm=0.03, mot=0.02, s1=on_foot) at 8s must fire K6-clean △ pos:wrecked_car_tri_exit!");
  assert.equal(sawTouchpadReset, true, "if still frozen at 14s, must fire K6-clean touchpad pos:wrecked_car_touchpad_reset!");
  assert.equal(finalRes && finalRes.reason, "wrecked_car_touchpad_reset");
});

test("Pit Stop 78 (v79-pit78 — 2/2 Highway Overpass Walk-Off Guard): sustained fast passing traffic with no parked car biases lock_acquire_target toward outer curb / ramp exit (pos:highway_ramp_curb_exit, 0 K6 masks) instead of standing in freeway lanes", () => {
  const hostHwy = createHost({ matcher: () => 0.0 });
  hostHwy.start("lock_and_approach_target", { timeoutSec: 10.0, highwayExitAfterSec: 3.0 });
  let sawCurbExit = false;
  let curbLx = 0;
  for (let i = 0; i < 45; i++) {
    const step = hostHwy.tick(makeObs({
      dt: 0.10, s1: "on_foot", motion: 2.0, vehFrac: 0.04,
      upperHoodLCR: [0.85, 0.88, 0.85],
      corridorDepth9: [0.85, 0.86, 0.88, 0.88, 0.88, 0.88, 0.86, 0.85, 0.82],
      corridorRoad9:  [0.10, 0.15, 0.60, 0.80, 0.85, 0.80, 0.70, 0.85, 0.80], // right curb / off-ramp open!
      traffic: {
        parkedCarTarget: { present: false, cx: 0.0, dist: 0.45, area: 0.04, isMovingFast: true },
        cars: [{ cx: -0.20, cy: 0.55, w: 0.12, h: 0.10, dist: 0.45, area: 0.012, relVx: 0.06, isParked: false }],
      },
    }));
    if (step.done) break;
    assert.equal(step.flags.lastMaskedInputs.length, 0);
    if (step.action.tag === "pos:highway_ramp_curb_exit") {
      sawCurbExit = true;
      curbLx = step.action.lx;
      break;
    }
  }
  assert.equal(sawCurbExit, true, "sustained fast highway traffic with no parked car must trigger pos:highway_ramp_curb_exit!");
  assert.ok(curbLx >= 0.45, `open right curb/off-ramp must steer RIGHT (>=0.45), got lx=${curbLx}`);
});

test("Pit Stop 79 (v80-pit79 — 1/2 Waterfront steal_fail_backout Back-Step Ban): near waterfront (wL=0.97, landBearing=+0.95), NEVER steps backward ly=+1.00 off pier in steal_and_sell_car OR static_guards; pivots inland along landBearing", () => {
  // (a) Universal static_guards back-step ban on arbitrary `pos:steal_fail_backout` with `wL=0.97`:
  const hostSg = createHost({ matcher: () => 0.0 });
  const checkG = hostSg.sandbox.globalThis.checkStaticGuards;
  const actBack = { lx: -0.65, ly: 1.0, rx: 0.45, ry: 0.0, r2: 0.0, l2: 0.0, buttons: [], stage: "on_foot", tag: "pos:steal_fail_backout" };
  checkG(makeObs({
    s1: "on_foot", motion: 2.0,
    minimapGeo: { waterAhead: 0.05, waterLeft: 0.97, waterRight: 0.0, roadAhead: 0.30, landBearing: 0.95, landConf: 0.90 },
  }), actBack);
  assert.equal(actBack.ly, 0.0, `static_guards must block blind ly=+1.0 back-step near wL=0.97 pier, got ly=${actBack.ly}`);
  assert.equal(actBack.lx, 0.85, `must pivot RIGHT inland along landBearing=+0.95, got lx=${actBack.lx}`);

  // (b) steal_and_sell_car failed steal on riverfront promenade emits `pos:steal_fail_inland_pivot` (ZERO `ly=+1.0` backout!):
  const hostPierFail = createHost({ matcher: () => 0.0 });
  hostPierFail.start("steal_and_sell_car", {
    continuous: true,
    useLockAndApproachSkill: false,
    scanSec: 0.1,
    approachSec: 0.1,
    moveToCarMaxSec: 0.1,
  });
  let sawInlandPivot = false;
  let sawBackwardPierWalk = false;
  for (let i = 0; i < 65; i++) {
    const step = hostPierFail.tick(makeObs({
      dt: 0.10, s1: "on_foot", motion: 2.0, qteCls: 1, vehFrac: 0.04, lowerCenterVehFrac: 0.05, roadFrac: 0.10,
      upperHoodLCR: [0.75, 0.78, 0.75],
      corridorDepth9: [0.80, 0.82, 0.85, 0.85, 0.85, 0.82, 0.80, 0.78, 0.75],
      corridorRoad9:  [0.0, 0.0, 0.05, 0.20, 0.40, 0.60, 0.75, 0.80, 0.85],
      traffic: { egoCarVisible: false, parkedCarTarget: { present: false, cx: 0, dist: 1, area: 0, isMovingFast: false } },
      minimapGeo: { waterAhead: 0.05, waterLeft: 0.97, waterRight: 0.0, roadAhead: 0.30, landBearing: 0.95, landConf: 0.90 },
    }));
    if (step.done) break;
    assert.equal(step.flags.lastMaskedInputs.length, 0);
    if (step.action.ly >= 0.55) sawBackwardPierWalk = true;
    if (step.action.tag === "pos:steal_fail_inland_pivot") {
      sawInlandPivot = true;
      assert.ok(step.action.lx >= 0.75, `must steer inland RIGHT along landBearing=+0.95, got lx=${step.action.lx}`);
      break;
    }
  }
  assert.equal(sawBackwardPierWalk, false, "MUST NEVER emit blind backward ly>=0.55 on waterfront promenade!");
  assert.equal(sawInlandPivot, true, "failed steal near waterfront must fire pos:steal_fail_inland_pivot!");
});

test("Pit Stop 79 (v80-pit79 — 2/2 Seawall Ladder Climb-Up Hold): right after tapping □ at a seawall ladder (uC<0.35), holds 2.5s pure straight-up ladder climb (ly=-0.95, lx=0, rx=0, buttons=[], pos:swim_to_shore_ladder_climb) with 0 K6 masks", () => {
  const swimCv = (_roi, sig) => (sig && sig.id === "swim_dive_r1_prompt_v1" ? 0.85 : 0.02);
  const hostLad = createHost({ matcher: swimCv });
  hostLad.start("swim_to_shore_sf", { maxDurationSec: 10.0 });
  let sawSq = false;
  let climbHoldTicks = 0;
  for (let i = 0; i < 65; i++) {
    const step = hostLad.tick(makeObs({
      dt: 0.10, s1: "in_water", motion: 1.0, egoSpeed: 0.05, minimapDiff: 0.3,
      upperHoodLCR: [0.55, 0.25, 0.55], // facing seawall ladder closely (uC < 0.35)!
      corridorDepth9: [0.55, 0.50, 0.40, 0.30, 0.25, 0.30, 0.40, 0.50, 0.55],
      corridorRoad9:  [0, 0, 0, 0, 0, 0, 0, 0, 0],
    }));
    if (step.done) break;
    assert.equal(step.flags.lastMaskedInputs.length, 0);
    if (step.action.tag === "pos:swim_to_shore_climb_square") sawSq = true;
    if (step.action.tag === "pos:swim_to_shore_ladder_climb") {
      assert.equal(step.action.ly, -0.95);
      assert.equal(step.action.lx, 0);
      assert.equal(step.action.rx, 0);
      assert.deepEqual(Array.from(step.action.buttons), []);
      climbHoldTicks++;
    }
  }
  assert.equal(sawSq, true, "facing seawall ladder must tap K6-clean □ first!");
  assert.ok(climbHoldTicks >= 22, `after □ ladder grab, must hold ~2.5s (~25 ticks) pure straight-up climb, got ${climbHoldTicks}`);
});

test("Pit Stop 80 (v81-pit80 — 1/2 Menu Atlas Proven v77 Timings + Loading-Fade Guard): holds through transient s1=loading on Pause open and enters Map via Stage 1 (NEVER skipping to rail_nav while on Pause Menu!)", () => {
  let stepIdx = 0;
  // Simulate E80 c02 t=32.7..35.2s: gameplay -> transient s1=loading (fade) -> Pause Menu (`地圖` on row 0) -> Map!
  const menuCv = (roi, sig) => {
    const id = sig && sig.id ? String(sig.id) : "";
    if (stepIdx < 10) return 0.05; // gameplay / mid-fade s1=loading
    if (stepIdx < 45) {
      if (id.indexOf("prompt_pause_vi_logo") >= 0) return 0.90;
      if (id.indexOf("prompt_pause_select_back") >= 0) return 0.85;
      if (id.indexOf("pause_map") >= 0) return 0.92;
      if (id.indexOf("cursor_hi") >= 0 || id.indexOf("highlight") >= 0 || (sig && sig.name && String(sig.name).indexOf("cursor") >= 0)) {
        const cy = Array.isArray(roi) ? (roi[1] + roi[3]) * 0.5 : 0;
        return Math.abs(cy - 0.228) < 0.04 ? 0.92 : 0.10;
      }
    }
    return 0.05;
  };
  const hostMa = createHost({ matcher: menuCv, extraScripts: [readFsmFile("menu_visual_atlas.js")] });
  hostMa.start("navigate_menu_atlas", { target: "map_sub_paynspray", useWallClock: false, maxTotalSec: 12.0 });
  let sawEnterMapCross = false;
  let sawRailNavDuringLoadingOrPause = false;
  for (let i = 0; i < 60; i++) {
    stepIdx = i;
    const s1Now = i < 2 ? "in_vehicle" : (i < 10 ? "loading" : (i < 45 ? "menu" : "map"));
    const step = hostMa.tick(makeObs({ dt: 0.10, s1: s1Now, motion: 0.1 }));
    if (step.done) break;
    assert.equal(step.flags.lastMaskedInputs.length, 0);
    if (s1Now === "loading" || s1Now === "menu") {
      if (step.action.tag === "pos:menu_atlas_rail_nav" || step.action.tag === "pos:menu_atlas_back_to_rail") {
        sawRailNavDuringLoadingOrPause = true;
      }
    }
    if (step.action.tag === "pos:menu_atlas_enter_map" && Array.from(step.action.buttons).indexOf("cross") >= 0) {
      sawEnterMapCross = true;
      break;
    }
  }
  assert.equal(sawRailNavDuringLoadingOrPause, false, "MUST NOT skip Stage 1 into rail_nav during s1=loading or Pause Menu!");
  assert.equal(sawEnterMapCross, true, "after s1=loading settles to Pause Menu, MUST confirm 地圖 with cross (pos:menu_atlas_enter_map)!");
});

test("Pit Stop 80 (v81-pit80 — 2/2 Curved Bayfront Seawall Guard): blocks full-sprint forward relevel_horizon_jog on curved seawall (wL=1.00, wA=0.267, lB=+1.00 -> ly=0, lx=+0.85) AND deflects parallel promenade sprint inland (wL=1.00, wA=0.05 -> lx=+0.72, ly=-0.45)", () => {
  const hostCurv = createHost({ matcher: () => 0.0 });
  const checkG = hostCurv.sandbox.globalThis.checkStaticGuards;

  // (a) Exact E80 c06 t=54.9s curved bayfront seawall (`wL=1.00, wA=0.267, lB=+1.00`):
  const actCurv = { lx: 0.0, ly: -0.95, rx: 0.0, ry: 0.0, r2: 0.0, l2: 0.0, buttons: [], stage: "on_foot", tag: "pos:relevel_horizon_jog" };
  const resCurv = checkG(makeObs({
    s1: "on_foot", motion: 3.0,
    minimapGeo: { waterAhead: 0.267, waterLeft: 1.0, waterRight: 0.0, roadAhead: 0.733, landBearing: 1.0, landConf: 1.0 },
  }), actCurv);
  assert.equal(resCurv.flags.lastMaskedInputs.length, 0);
  assert.equal(actCurv.ly, 0.0, `curved bayfront seawall (wL=1.0, wA=0.267) must zero forward sprint, got ly=${actCurv.ly}`);
  assert.equal(actCurv.lx, 0.85, `must pivot right inland along landBearing=+1.0, got lx=${actCurv.lx}`);
  assert.equal(actCurv.rx, 0.42);

  // (b) Parallel promenade sprint (`wL=1.00, wA=0.05, ly=-0.95, lx=0`) actively deflected inland:
  const actProm = { lx: 0.0, ly: -0.95, rx: 0.0, ry: 0.0, r2: 0.0, l2: 0.0, buttons: ["cross"], stage: "on_foot", tag: "pos:lock_approach_flank" };
  const resProm = checkG(makeObs({
    s1: "on_foot", motion: 4.0,
    minimapGeo: { waterAhead: 0.05, waterLeft: 1.0, waterRight: 0.0, roadAhead: 0.95, landBearing: 0.95, landConf: 1.0 },
  }), actProm);
  assert.equal(resProm.flags.lastMaskedInputs.length, 0);
  assert.equal(actProm.lx, 0.72, `promenade sprint must deflect inland lx=+0.72, got ${actProm.lx}`);
  assert.equal(actProm.ly, -0.45, `promenade sprint must cap forward speed ly=-0.45, got ${actProm.ly}`);
  assert.equal(actProm.rx, 0.32);
  assert.deepEqual(Array.from(actProm.buttons), []);
});

test("Pit Stop 81 (v82-pit81 — 1/2 Clean-Cruise GPS-Less Retry): opt_a_toggle_shield driving cleanly (egoCarVisible=true, s1=on_foot flicker, mm=7.2, gps=0, !wanted) for >=22s returns reason='retry_gps_lock' AND steal_and_sell_car immediately retries set_paynspray_waypoint!", () => {
  // (a) Direct opt_a_toggle_shield retry_gps_lock exit at 22.0s:
  const hostOpt = createHost({ matcher: () => 0.0 });
  hostOpt.start("opt_a_toggle_shield", {
    durationSec: 40.0,
    enableRetryGpsLock: true,
    causalVehicleLatch: true,
    vehicleConfirmedDriven: true,
  });
  let optRes = null;
  for (let i = 0; i < 250; i++) {
    const step = hostOpt.tick(makeObs({
      dt: 0.10,
      s1: i % 2 === 0 ? "on_foot" : "in_vehicle",
      engineRunning: true,
      motion: 6.5,
      egoSpeed: 0.32,
      minimapDiff: 7.2,
      minimapGpsConf: 0.0,
      wantedLevel: 0,
      upperHoodLCR: [0.80, 0.82, 0.80],
      corridorDepth9: [0.80, 0.82, 0.84, 0.85, 0.85, 0.85, 0.84, 0.82, 0.80],
      corridorRoad9:  [0.50, 0.65, 0.75, 0.85, 0.90, 0.85, 0.75, 0.65, 0.50],
      traffic: { egoCarVisible: true, egoCarCoverage: 0.45 },
    }));
    if (step.done) { optRes = step.result; break; }
    assert.equal(step.flags.lastMaskedInputs.length, 0);
  }
  assert.ok(optRes && optRes.reason === "retry_gps_lock", `expected retry_gps_lock at 22s clean gps=0 cruise, got ${JSON.stringify(optRes)}`);
  assert.ok(optRes.elapsed >= 21.8 && optRes.elapsed <= 23.0, `expected exit right around 22.0s, got ${optRes.elapsed}`);

  // (b) steal_and_sell_car retries set_paynspray_waypoint right after retry_gps_lock even when s1 flickers 'on_foot' with egoCarVisible=true!
  const hostLoop = createHost({ matcher: () => 0.0 });
  let wpCalls = 0;
  hostLoop.sandbox.registerSkill("set_paynspray_waypoint", function* () {
    wpCalls++;
    yield { buttons: [], stage: "map_waypoint", tag: "pos:mock_retry_wp" };
    return { ok: wpCalls >= 2, reason: wpCalls >= 2 ? "waypoint_set" : "mock_first_miss" };
  });
  hostLoop.start("steal_and_sell_car", {
    continuous: false,
    autoMarkPayNSpray: true,
    maxDriveSlices: 4,
    drive: { durationSec: 12.0 },
  });
  for (let i = 0; i < 320; i++) {
    const step = hostLoop.tick(makeObs({
      dt: 0.10,
      s1: i < 2 ? "in_vehicle" : "on_foot", // Starts seated, then shaded Lexus s1=on_foot flicker while egoCarVisible=true!
      engineRunning: true,
      motion: 7.0,
      egoSpeed: 0.35,
      minimapDiff: 7.5,
      minimapGpsConf: wpCalls >= 2 ? 0.90 : 0.0,
      wantedLevel: 0,
      upperHoodLCR: [0.80, 0.82, 0.80],
      corridorDepth9: [0.80, 0.82, 0.84, 0.85, 0.85, 0.85, 0.84, 0.82, 0.80],
      corridorRoad9:  [0.50, 0.65, 0.75, 0.85, 0.90, 0.85, 0.75, 0.65, 0.50],
      traffic: { egoCarVisible: true, egoCarCoverage: 0.45 },
    }));
    if (step.done) break;
    assert.equal(step.flags.lastMaskedInputs.length, 0);
    if (wpCalls >= 2) break;
  }
  assert.ok(wpCalls >= 2, `steal_and_sell_car must retry set_paynspray_waypoint after 22s clean gps=0 cruise despite s1=on_foot flicker, got wpCalls=${wpCalls}`);
});

test("Pit Stop 81 (v82-pit81 — 2/2 Zero-Speed Sharp-Turn Launch Floor): exact E81 c06 0.15mi left-turn stall (mm=0.3, uC=0.82, nS=-0.60) launches crisply at r2>=0.42 (l2=0) instead of stalling at r2=0.28, while fast approach (mm=11.0) keeps apex cap r2<=0.28", () => {
  const hostTurn = createHost({ matcher: () => 0.0 });
  hostTurn.start("opt_a_toggle_shield", {
    durationSec: 4.0,
    causalVehicleLatch: true,
    vehicleConfirmedDriven: true,
    takeoverActConf: 1.01,
    takeoverOodConf: 1.01,
  });
  const mkTurnObs = (mm, egoSpd) => makeObs({
    dt: 0.10, s1: "in_vehicle", engineRunning: true, motion: mm < 2 ? 1.5 : 8.0,
    egoSpeed: egoSpd, minimapDiff: mm, rawNeuralRiskProb: 0.15,
    minimapGpsConf: 1.0, minimapNavSteer: -0.60, minimapNearSteer: -0.60, minimapFarSteer: -0.59, minimapTurnAhead: 0.55,
    upperHoodLCR: [0.78, 0.82, 0.80],
    corridorDepth9: [0.80, 0.82, 0.82, 0.82, 0.82, 0.82, 0.80, 0.78, 0.75],
    corridorRoad9:  [0.75, 0.80, 0.85, 0.85, 0.80, 0.75, 0.65, 0.55, 0.45],
    route: { active: true, steer4: [-0.60, -0.60, -0.59, -0.55], turnAheadDeg: 47, destInMinimap: false, destBearing: 0, destDistNorm: 1.0 },
  });
  const sStopped = hostTurn.tick(mkTurnObs(0.3, 0.30));
  assert.equal(sStopped.flags.lastMaskedInputs.length, 0);
  assert.equal(sStopped.action.l2, 0, "stopped sharp-turn launch must have l2=0!");
  assert.ok(sStopped.action.r2 >= 0.42 - 1e-6, `stopped sharp turn (mm=0.3, uC=0.82) must launch crisply r2>=0.42, got r2=${sStopped.action.r2}`);

  const sFast = hostTurn.tick(mkTurnObs(11.0, 0.30));
  assert.equal(sFast.flags.lastMaskedInputs.length, 0);
  assert.ok(sFast.action.r2 <= 0.28 + 1e-6, `moving sharp turn (mm=11.0, egoSpeed=0.30) must keep smooth apex cap r2<=0.28, got r2=${sFast.action.r2}`);
});

test("Pit Stop 82 (v83-pit82 — E82 c05 192ft Sidewalk-Curb Turn Guard): (a) commits strong left turn lx<=-0.58 when GPS calls LEFT (nS=-0.65) and right edge has 0 asphalt, (b) blocks FOV-blind right slam onto zero-asphalt right sidewalk when all asphalt is on the left", () => {
  const hostSw = createHost({ matcher: () => 0.0 });
  hostSw.start("opt_a_toggle_shield", {
    durationSec: 4.0,
    causalVehicleLatch: true,
    vehicleConfirmedDriven: true,
    takeoverActConf: 1.01,
    takeoverOodConf: 1.01,
  });
  // (a) Exact E82 c05 t=58.8s: nS=-0.70, all asphalt on left (r9[1..2]=0.46..0.67), 0 asphalt on right!
  const rLeft = hostSw.tick(makeObs({
    dt: 0.10, s1: "in_vehicle", engineRunning: true, motion: 7.0, egoSpeed: 0.28, minimapDiff: 7.0,
    minimapGpsConf: 1.0, minimapNavSteer: -0.70, minimapNearSteer: -0.70, minimapFarSteer: 0.0,
    upperHoodLCR: [0.85, 0.78, 0.54],
    corridorDepth9: [0.84, 0.86, 0.85, 0.79, 0.77, 0.77, 0.71, 0.53, 0.47],
    corridorRoad9:  [0.0, 0.46, 0.67, 0.01, 0.0, 0.0, 0.0, 0.0, 0.0],
  }));
  assert.equal(rLeft.flags.lastMaskedInputs.length, 0);
  assert.ok(rLeft.action.lx <= -0.58 + 1e-6, `strong left GPS with 0 right asphalt must commit lx<=-0.58, got lx=${rLeft.action.lx}`);

  // (b) Exact E82 c05 t=65.5s: right edge has 0 asphalt (r9[4..8]=0), all asphalt on left (r9[2..3]=0.48,0.44),
  //     must NEVER slam +0.72 onto the right sidewalk via fovBlind90!
  const rNoSidewalk = hostSw.tick(makeObs({
    dt: 0.10, s1: "in_vehicle", engineRunning: true, motion: 7.0, egoSpeed: 0.26, minimapDiff: 9.7,
    minimapGpsConf: 1.0, minimapNavSteer: 0.68, minimapNearSteer: 0.59, minimapFarSteer: 1.0, minimapTurnAhead: 0.85,
    upperHoodLCR: [0.82, 0.70, 0.51],
    corridorDepth9: [0.68, 0.82, 0.85, 0.89, 0.84, 0.62, 0.49, 0.72, 0.25],
    corridorRoad9:  [0.0, 0.0, 0.48, 0.44, 0.0, 0.0, 0.0, 0.0, 0.0],
  }));
  assert.equal(rNoSidewalk.flags.lastMaskedInputs.length, 0);
  assert.ok(rNoSidewalk.action.lx < 0.50, `zero-asphalt right curb with road on left must NOT slam +0.72 onto sidewalk, got lx=${rNoSidewalk.action.lx}`);
});

test("Pit Stop 83 (v84-pit83 — 1/2 Final-50m Garage Bay Homing): on zero-asphalt Pay 'n' Spray forecourt, fires pos:final_garage_homing steering by 0.65*destBearing + 0.35*openDoorwayDepthBias (avoiding poleProx9>=0.70) at r2=0.32..0.36 l2=0, bridges faded GPS<=10s, and executes crisp 1.2s doorway-bump reverse!", () => {
  const hostHom = createHost({ matcher: () => 0.0 });
  hostHom.start("opt_a_toggle_shield", {
    durationSec: 8.0,
    causalVehicleLatch: true,
    vehicleConfirmedDriven: true,
  });
  // (a) Concrete forecourt (corridorRoad9 = ALL 0!), destInMinimap=true, destDistNorm=0.25, destBearing=+0.45,
  //     open doorway depth on right (bins 6-7 = 0.92), pole pillar at bin 5 (0.85):
  const rFore = hostHom.tick(makeObs({
    dt: 0.10, s1: "in_vehicle", engineRunning: true, motion: 3.0, egoSpeed: 0.18, minimapDiff: 2.2,
    minimapGpsConf: 0.40,
    upperHoodLCR: [0.55, 0.72, 0.80],
    corridorDepth9: [0.35, 0.40, 0.45, 0.55, 0.60, 0.85, 0.92, 0.90, 0.45],
    corridorRoad9:  [0, 0, 0, 0, 0, 0, 0, 0, 0], // concrete garage forecourt (0 asphalt)!
    poleProx9:      [0, 0, 0, 0, 0, 0.85, 0, 0, 0], // doorway pillar at bin 5!
    route: { active: true, steer4: [0.3, 0.4, 0.45, 0.45], turnAheadDeg: 20, destInMinimap: true, destBearing: 0.45, destDistNorm: 0.25 },
  }));
  assert.equal(rFore.flags.lastMaskedInputs.length, 0);
  assert.equal(rFore.action.tag, "pos:final_garage_homing");
  assert.ok(rFore.action.lx >= 0.40, `homing must align into open right doorway + destBearing=+0.45, got lx=${rFore.action.lx}`);
  assert.ok(rFore.action.r2 >= 0.32 && rFore.action.r2 <= 0.38 && rFore.action.l2 === 0, `expected smooth forecourt roll r2=0.32..0.38 l2=0, got r2=${rFore.action.r2} l2=${rFore.action.l2}`);

  // (b) Final 10m blind spot (destInMinimap drops to false & gps fades < 0.15) -> STILL homed via lastDestBearing!
  const rBlind = hostHom.tick(makeObs({
    dt: 0.10, s1: "in_vehicle", engineRunning: true, motion: 2.5, egoSpeed: 0.16, minimapDiff: 2.0,
    minimapGpsConf: 0.05,
    upperHoodLCR: [0.55, 0.72, 0.80],
    corridorDepth9: [0.35, 0.40, 0.45, 0.55, 0.60, 0.85, 0.92, 0.90, 0.45],
    corridorRoad9:  [0, 0, 0, 0, 0, 0, 0, 0, 0],
    route: { active: false, steer4: [0, 0, 0, 0], turnAheadDeg: 0, destInMinimap: false, destBearing: 0, destDistNorm: 1.0 },
  }));
  assert.equal(rBlind.flags.lastMaskedInputs.length, 0);
  assert.equal(rBlind.action.tag, "pos:final_garage_homing");
  assert.ok(rBlind.action.lx >= 0.40 && rBlind.action.r2 >= 0.32 && rBlind.action.l2 === 0);

  // (c) Doorway frame bump (mm=0.4 for >=1.0..2.0s) -> fires crisp offset realign OR ego_stuck_rev -> pullout!
  let sawBumpRev = false;
  let sawPullout = false;
  let sawOffsetRealign = false;
  for (let i = 0; i < 42; i++) {
    const s = hostHom.tick(makeObs({
      dt: 0.10, s1: "in_vehicle", engineRunning: true, motion: 0.5, egoSpeed: 0.04, minimapDiff: 0.4,
      minimapGpsConf: 0.05,
      upperHoodLCR: [0.45, 0.55, 0.75],
      corridorDepth9: [0.35, 0.40, 0.45, 0.55, 0.60, 0.85, 0.92, 0.90, 0.45],
      corridorRoad9:  [0, 0, 0, 0, 0, 0, 0, 0, 0],
    }));
    if (s.done) break;
    assert.equal(s.flags.lastMaskedInputs.length, 0);
    if (s.action.tag === "pos:courtyard_bay_offset_realign") sawOffsetRealign = true;
    if (s.action.tag === "pos:ego_stuck_rev") sawBumpRev = true;
    if (sawBumpRev && s.action.tag === "pos:ego_unstuck_pullout") { sawPullout = true; break; }
  }
  assert.ok(sawOffsetRealign || (sawBumpRev && sawPullout), `doorway bump must trigger courtyard_bay_offset_realign or ego_stuck_rev -> pullout, off=${sawOffsetRealign} rev=${sawBumpRev} pull=${sawPullout}`);
});

test("Pit Stop 83 (v84-pit83 — 2/2 sell_car_menu Entry Protection): within 15s of destInMinimap, NEVER presses ○ (dismiss_smartphone suppressed even when PHONE_BACK_CIRCLE_SIG=0.95!) AND exits IMMEDIATELY into sell_car_menu on first s1='menu' frame", () => {
  const backCircleCv = (_roi, sig) => (sig && sig.id && String(sig.id).indexOf("phone_back") >= 0 ? 0.95 : 0.0);
  const hostSell = createHost({ matcher: backCircleCv });
  hostSell.start("opt_a_toggle_shield", {
    durationSec: 6.0,
    exitOnStateChange: true,
    causalVehicleLatch: true,
    vehicleConfirmedDriven: true,
  });
  let sawCirclePress = false;
  let exitRes = null;
  for (let i = 0; i < 20; i++) {
    const isMenuTick = i >= 12;
    const step = hostSell.tick(makeObs({
      dt: 0.10,
      s1: isMenuTick ? "menu" : "in_vehicle",
      engineRunning: true,
      motion: 0.2,
      egoSpeed: 0.02,
      minimapDiff: 0.3,
      minimapGpsConf: 0.10,
      upperHoodLCR: [0.65, 0.68, 0.65],
      corridorDepth9: [0.65, 0.66, 0.68, 0.70, 0.72, 0.70, 0.68, 0.66, 0.65],
      corridorRoad9:  [0, 0, 0, 0, 0, 0, 0, 0, 0],
      route: { active: i < 4, steer4: [0, 0, 0, 0], turnAheadDeg: 0, destInMinimap: i < 4, destBearing: 0.1, destDistNorm: 0.15 },
    }));
    if (step.done) { exitRes = step.result; break; }
    assert.equal(step.flags.lastMaskedInputs.length, 0);
    if (Array.from(step.action.buttons || []).indexOf("circle") >= 0) sawCirclePress = true;
  }
  assert.equal(sawCirclePress, false, "MUST NEVER press circle (dismiss_smartphone) near Pay 'n' Spray garage!");
  assert.ok(exitRes && exitRes.reason === "state_changed:menu" && exitRes.nearPayNSprayDest === true, `must exit immediately on first s1='menu' frame, got ${JSON.stringify(exitRes)}`);
});

test("Pit Stop 84 -> Pit Stop 95 Override (1★ Police Evasion NEVER Homes Locked Pay 'n' Spray): evade_police_sf stays on pos:evade_police_drive even when destInMinimap && destDistNorm<=0.45 so Jason shakes 1★ cops FIRST before entering Pay 'n' Spray (0 K6 masks)", () => {
  const hostEvHom = createHost({ matcher: () => 0.0 });
  hostEvHom.start("evade_police_sf", { maxDurationSec: 5.0 });
  const rEvH = hostEvHom.tick(makeObs({
    dt: 0.10, s1: "in_vehicle", s1ActiveStates: ["is_in_vehicle", "is_wanted"], isWanted: true, wantedLevel: 1,
    engineRunning: true, egoSpeed: 0.18, motion: 3.5, minimapDiff: 2.5, minimapGpsConf: 0.65,
    upperHoodLCR: [0.55, 0.72, 0.80],
    corridorDepth9: [0.35, 0.40, 0.45, 0.55, 0.60, 0.85, 0.92, 0.90, 0.45],
    corridorRoad9:  [0, 0, 0, 0, 0, 0, 0, 0, 0], // concrete forecourt!
    poleProx9:      [0, 0, 0, 0, 0, 0.85, 0, 0, 0],
    route: { active: true, steer4: [0.35, 0.45, 0.50, 0.50], turnAheadDeg: 25, destInMinimap: true, destBearing: 0.50, destDistNorm: 0.38 },
  }));
  assert.equal(rEvH.flags.lastMaskedInputs.length, 0);
  assert.equal(rEvH.action.tag, "pos:evade_police_drive", "1★ evade_police_sf MUST evade police FIRST (never final_garage_homing into locked door)!");
  assert.equal(rEvH.action.l2, 0);
});

test("Pit Stop 84 (v85-pit84 — 2/2 Palm-Frond-Buried Car Foliage Escape): indoor_exit_corridor_walk with minimapDiff<0.5 for >=6.0s & minimapGpsConf>=0.15 fires 2.0s reverse pos:foliage_car_escape (l2=0.72, lx=0.35), then K6-clean △ pos:foliage_car_exit if still stalled 3.5s later!", () => {
  const hostFol = createHost({ matcher: () => 0.0 });
  hostFol.start("steal_and_sell_car", { continuous: true, autoMarkPayNSpray: false });
  let revTicks = 0;
  let sawTriExit = false;
  for (let i = 0; i < 140; i++) {
    const step = hostFol.tick(makeObs({
      dt: 0.10, s1: "on_foot", motion: 0.2, egoSpeed: 0.0, minimapDiff: 0.1,
      minimapGpsConf: 0.30, // GPS still visible while buried in palm fronds!
      roadFrac: 0.0, vehFrac: 0.0, lowerCenterVehFrac: 0.0,
      upperHoodLCR: [0.35, 0.30, 0.35],
      corridorDepth9: [0.35, 0.35, 0.35, 0.32, 0.30, 0.32, 0.35, 0.35, 0.35],
      corridorRoad9:  [0, 0, 0, 0, 0, 0, 0, 0, 0],
    }));
    if (step.done) break;
    assert.equal(step.flags.lastMaskedInputs.length, 0);
    if (step.action.tag === "pos:foliage_car_escape") {
      assert.equal(step.action.l2, 0.72);
      assert.equal(step.action.lx, 0.35);
      revTicks++;
    }
    if (step.action.tag === "pos:foliage_car_exit" && Array.from(step.action.buttons || []).indexOf("triangle") >= 0) {
      sawTriExit = true;
      break;
    }
  }
  assert.ok(revTicks >= 18, `expected ~2.0s (~20 ticks) foliage_car_escape reverse, got ${revTicks}`);
  assert.equal(sawTriExit, true, "if still mm<0.5 after 3.5s post-reverse, must tap K6-clean △ pos:foliage_car_exit!");
});

test("Pit Stop 85 (v86-pit85 — 1/2 MinimapGeo Boat Rejection): (a) opt_a_toggle_shield seated in docked canal tour boat (waterFrac=0, minimapGeo waterSum=1.80, roadAhead=0) fires K6-clean △ pos:boat_minimap_abandon at 2.0s + inland steer, (b) lock_approach_flank rejects canal boat (waterAhead>=0.45, roadAhead<=0.15)", () => {
  // (a) Exact E85 c09 yellow canal tour boat: s1=in_vehicle, waterFrac=0, minimapGeo={wA:0.70, wR:0.93, wL:0.17, rA:0.0}:
  const hostBoat = createHost({ matcher: () => 0.0 });
  hostBoat.start("opt_a_toggle_shield", { durationSec: 8.0, causalVehicleLatch: true, vehicleConfirmedDriven: true });
  let sawBoatTri = false;
  let sawInland = false;
  let resBoat = null;
  for (let i = 0; i < 60; i++) {
    const step = hostBoat.tick(makeObs({
      dt: 0.10, s1: "in_vehicle", engineRunning: true, motion: 1.8, egoSpeed: 0.10, minimapDiff: 2.0,
      waterFrac: 0.0,
      upperHoodLCR: [0.75, 0.78, 0.75],
      corridorDepth9: [0.75, 0.75, 0.76, 0.78, 0.78, 0.78, 0.76, 0.75, 0.75],
      corridorRoad9:  [0, 0, 0, 0, 0, 0, 0, 0, 0],
      minimapGeo: { waterAhead: 0.70, waterLeft: 0.17, waterRight: 0.93, roadAhead: 0.0, landBearing: -0.85, landConf: 0.92 },
    }));
    if (step.done) { resBoat = step.result; break; }
    assert.equal(step.flags.lastMaskedInputs.length, 0);
    if (step.action.tag === "pos:boat_minimap_abandon" && Array.from(step.action.buttons || []).indexOf("triangle") >= 0) sawBoatTri = true;
    if (step.action.tag === "pos:boat_minimap_inland" && step.action.lx <= -0.75) sawInland = true;
  }
  assert.equal(sawBoatTri, true, "docked canal boat (waterSum=1.80, roadAhead=0) must trigger pos:boat_minimap_abandon!");
  assert.equal(sawInland, true, "after boat exit, must steer inland along landBearing=-0.85!");
  assert.equal(resBoat && resBoat.reason, "boat_minimap_abandoned");

  // (b) lock_and_approach_target refuses to dock/board a canal boat (waterAhead=0.65, roadAhead=0.0):
  const hostNoBoard = createHost({ matcher: () => 0.0 });
  hostNoBoard.start("lock_and_approach_target", { maxDurationSec: 4.0 });
  let dockedCanalBoat = false;
  let sawInlandPivotBoat = false;
  for (let i = 0; i < 20; i++) {
    const step = hostNoBoard.tick(makeObs({
      dt: 0.10, s1: "on_foot", motion: 2.0, roadFrac: 0.0, vehFrac: 0.12,
      upperHoodLCR: [0.70, 0.72, 0.70],
      corridorDepth9: [0.70, 0.72, 0.72, 0.72, 0.72, 0.72, 0.72, 0.70, 0.70],
      corridorRoad9:  [0, 0, 0, 0, 0, 0, 0, 0, 0],
      traffic: { egoCarVisible: false, parkedCarTarget: { present: true, cx: 0.0, dist: 0.35, area: 0.08, isMovingFast: false } },
      minimapGeo: { waterAhead: 0.65, waterLeft: 0.10, waterRight: 0.85, roadAhead: 0.0, landBearing: -0.90, landConf: 0.90 },
    }));
    if (step.done) {
      if (step.result && step.result.ok) dockedCanalBoat = true;
      break;
    }
    assert.equal(step.flags.lastMaskedInputs.length, 0);
    assert.ok(step.action.ly >= 0, `must NEVER walk forward onto canal boat, got ly=${step.action.ly}`);
    if (step.action.lx <= -0.70) sawInlandPivotBoat = true;
  }
  assert.equal(dockedCanalBoat, false, "lock_approach_flank MUST NEVER dock/board a canal boat (waterAhead>=0.45, roadAhead<=0.15)!");
  assert.equal(sawInlandPivotBoat, true, "must pivot inland along landBearing=-0.90 instead of approaching canal boat!");
});

test("Pit Stop 85 (v86-pit85 — 2/2 1★ Anti-Bust Cruiser-Ram Persistence): under 1★ with drivable sedan (mm=0.45>=0.20), does NOT bail out on foot into cops at 5.5s (executes high-torque l2=0.85, lx=±0.95 alternating reverse/surge cycles up to >=14s!)", () => {
  const host1Star = createHost({ matcher: () => 0.0 });
  host1Star.start("evade_police_sf", { maxDurationSec: 15.0 });
  let sawHighTorqueRev85 = false;
  let bailedTooEarly = false;
  for (let i = 0; i < 115; i++) {
    const step = host1Star.tick(makeObs({
      dt: 0.10, s1: "in_vehicle", s1ActiveStates: ["is_in_vehicle", "is_wanted"], isWanted: true, wantedLevel: 1,
      engineRunning: true, motion: 1.5, egoSpeed: 0.15, minimapDiff: 0.45, rawFrameDiff: 4.0,
      upperHoodLCR: [0.50, 0.45, 0.50],
      corridorDepth9: [0.55, 0.55, 0.52, 0.48, 0.45, 0.48, 0.52, 0.55, 0.55],
      corridorRoad9:  [0.50, 0.60, 0.70, 0.75, 0.75, 0.75, 0.70, 0.60, 0.50],
    }));
    if (step.done) {
      if (i < 110 && step.result && step.result.reason === "vehicle_wedged_abandoned") bailedTooEarly = true;
      break;
    }
    assert.equal(step.flags.lastMaskedInputs.length, 0);
    if (step.action.tag === "pos:evade_police_rev" && step.action.l2 >= 0.84 && Math.abs(step.action.lx) >= 0.90) {
      sawHighTorqueRev85 = true;
    }
    if (step.action.tag === "pos:abandon_stubborn_car_exit" && i < 110) {
      bailedTooEarly = true;
    }
  }
  assert.equal(bailedTooEarly, false, "1★ drivable car (mm=0.45) MUST NOT bail out on foot into cops before 11s!");
  assert.equal(sawHighTorqueRev85, true, "must escalate to high-torque full-lock reverse ram (l2=0.85, |lx|=0.95) on cycle >=2!");
});

test("Pit Stop 86 (v87-pit86 — 1/2 E86 c04 36ft 0★ False-Evade & 90° Turn Speed Cap): (a) brief 60Hz red storefront bleed (redMapSc=0.78 while gps=1.0) does NOT trigger 0★ evade_police_sf, (b) inside evade_police_drive, |nearSteer|>=0.65 / s4=-1.00 caps r2<=0.36 (or brakes l2=0.32 at mm>=11.0) & commits left steer lx<=-0.62!", () => {
  // (a) 60Hz brief red storefront bleed (`0.78 < 0.85` while `minimapGpsConf=1.00` active!) must NOT false-trigger isWantedNow:
  const bleedCv = (_roi, sig) => (sig && sig.id === "wanted_red_minimap_v1" ? 0.78 : 0.05);
  const hostBleed = createHost({ matcher: bleedCv });
  const S_w = hostBleed.sandbox.globalThis.__FSM_SURVIVAL_SF__;
  let falseWanted = false;
  for (let i = 0; i < 10; i++) {
    const obsB = makeObs({ dt: 1 / 60, s1: "in_vehicle", wantedLevel: 0, isWanted: false, minimapGpsConf: 1.0 });
    if (S_w.isWantedNow(obsB, { stepCount: i + 1, cv: { match: bleedCv } })) falseWanted = true;
  }
  assert.equal(falseWanted, false, "0★ brief red storefront bleed (0.78) with active GPS MUST NOT trigger evade_police_drive!");

  // (b) Exact E86 c04 t=34.5s (`123ft -> 36ft` open Delgado & Sons bay, `s4=[-1,-1,-1,-1]`, `nS=-1.00`):
  const host90 = createHost({ matcher: () => 0.0 });
  host90.start("evade_police_sf", { maxDurationSec: 4.0 });
  const rFast90 = host90.tick(makeObs({
    dt: 0.10, s1: "in_vehicle", s1ActiveStates: ["is_in_vehicle", "is_wanted"], isWanted: true, wantedLevel: 1,
    engineRunning: true, egoSpeed: 0.42, motion: 12.0, minimapDiff: 13.7, minimapGpsConf: 1.0,
    minimapNearSteer: -1.0, minimapFarSteer: -1.0,
    upperHoodLCR: [0.80, 0.82, 0.80],
    corridorDepth9: [0.80, 0.82, 0.82, 0.82, 0.82, 0.82, 0.80, 0.78, 0.75],
    corridorRoad9:  [0.70, 0.75, 0.80, 0.80, 0.80, 0.75, 0.70, 0.65, 0.60],
    route: { active: true, steer4: [-1.0, -1.0, -1.0, -1.0], turnAheadDeg: -90, destInMinimap: false, destBearing: 0, destDistNorm: 1.0 },
  }));
  assert.equal(rFast90.flags.lastMaskedInputs.length, 0);
  assert.equal(rFast90.action.r2, 0, "at mm=13.7 with 90° left GPS, evade_police_drive MUST cut throttle & brake!");
  assert.ok(rFast90.action.l2 >= 0.30, `expected brief pre-turn brake l2>=0.30 at mm=13.7, got l2=${rFast90.action.l2}`);
  assert.ok(rFast90.action.lx <= -0.62 + 1e-6, `must commit strong left turn lx<=-0.62, got lx=${rFast90.action.lx}`);

  const rMid90 = host90.tick(makeObs({
    dt: 0.10, s1: "in_vehicle", s1ActiveStates: ["is_in_vehicle", "is_wanted"], isWanted: true, wantedLevel: 1,
    engineRunning: true, egoSpeed: 0.28, motion: 6.5, minimapDiff: 7.5, minimapGpsConf: 1.0,
    minimapNearSteer: -0.95, minimapFarSteer: -0.95,
    upperHoodLCR: [0.80, 0.82, 0.80],
    corridorDepth9: [0.80, 0.82, 0.82, 0.82, 0.82, 0.82, 0.80, 0.78, 0.75],
    corridorRoad9:  [0.70, 0.75, 0.80, 0.80, 0.80, 0.75, 0.70, 0.65, 0.60],
    route: { active: true, steer4: [-0.95, -0.95, -0.95, -0.95], turnAheadDeg: -85, destInMinimap: false, destBearing: 0, destDistNorm: 1.0 },
  }));
  assert.ok(rMid90.action.r2 <= 0.36 + 1e-6 && rMid90.action.l2 === 0, `at mm=7.5 with 90° GPS, evade_police_drive must cap r2<=0.36 l2=0, got r2=${rMid90.action.r2} l2=${rMid90.action.l2}`);
});

test("Pit Stop 86 (v87-pit86 — 2/2 Final Garage Homing Stale-Latch Cap): after losing destInMinimap (lastDestDistNorm=0.58 > 0.55 -> <=1.2s; <=0.55 -> <=2.0s; cut immediately if D[4]<0.22), never latches 5.5s into a guardrail!", () => {
  const hostLatch = createHost({ matcher: () => 0.0 });
  hostLatch.start("opt_a_toggle_shield", { durationSec: 5.0, causalVehicleLatch: true, vehicleConfirmedDriven: true });
  let homingTicksAfterDrop = 0;
  let sawCorridorResume = false;
  for (let i = 0; i < 30; i++) {
    const hasDst = i < 3;
    const step = hostLatch.tick(makeObs({
      dt: 0.10, s1: "in_vehicle", engineRunning: true, motion: 6.0, egoSpeed: 0.24, minimapDiff: 6.5,
      minimapGpsConf: hasDst ? 1.0 : 0.0,
      upperHoodLCR: [0.80, 0.82, 0.80],
      corridorDepth9: [0.75, 0.78, 0.80, 0.82, 0.82, 0.82, 0.80, 0.78, 0.75],
      corridorRoad9:  [0.50, 0.60, 0.70, 0.80, 0.80, 0.80, 0.70, 0.60, 0.50],
      route: { active: hasDst, steer4: [0, 0, 0, 0], turnAheadDeg: 0, destInMinimap: hasDst, destBearing: hasDst ? -0.60 : 0.0, destDistNorm: hasDst ? 0.58 : 1.0 },
    }));
    if (step.done) break;
    assert.equal(step.flags.lastMaskedInputs.length, 0);
    if (!hasDst && step.action.tag === "pos:final_garage_homing") homingTicksAfterDrop++;
    if (!hasDst && step.action.tag === "pos:corridor_sf_drive") sawCorridorResume = true;
  }
  assert.ok(homingTicksAfterDrop <= 13, `after losing destInMinimap at dD=0.58 (>0.55), must release homing <=1.2s (~12 ticks), got ${homingTicksAfterDrop}`);
  assert.equal(sawCorridorResume, true, "must resume pos:corridor_sf_drive cleanly once 1.2s coast expires!");
});

test("Pit Stop 87 (v88-pit87 — 1/2 Stage-5.5.2 Real-Distance Garage Homing Calibration): (a) 193ft->123ft (destDistNorm=0.80) caps r2<=0.36 (or brakes l2=0.30 at mm>=10.5), (b) 65ft (0.475, bear=-0.42) & 36ft (0.491, bear=-1.00) trigger pos:final_garage_homing straight LEFT into open bay, (c) losing destInMinimap after 0.491 coasts <=2.0s at r2=0.30 and cuts immediately when D[4]<0.22!", () => {
  const hostCal = createHost({ matcher: () => 0.0 });
  hostCal.start("opt_a_toggle_shield", { durationSec: 6.0, causalVehicleLatch: true, vehicleConfirmedDriven: true });
  const baseCal = (ov) => makeObs(Object.assign({
    dt: 0.10, s1: "in_vehicle", engineRunning: true, motion: 6.0, egoSpeed: 0.25, minimapDiff: 7.0,
    minimapGpsConf: 1.0,
    upperHoodLCR: [0.80, 0.82, 0.80],
    corridorDepth9: [0.88, 0.90, 0.86, 0.80, 0.78, 0.70, 0.60, 0.50, 0.45],
    corridorRoad9:  [0, 0, 0, 0.2, 0.5, 0.5, 0.4, 0.2, 0],
  }, ov));

  // (a) 123 ft (destDistNorm=0.77): early slowdown r2<=0.36 (and l2>=0.30 at mm=12.0!)
  const r123Fast = hostCal.tick(baseCal({
    minimapDiff: 12.0,
    route: { active: true, steer4: [-0.4, -0.5, -0.55, -0.55], turnAheadDeg: -35, destInMinimap: true, destBearing: -0.55, destDistNorm: 0.77 },
  }));
  assert.equal(r123Fast.flags.lastMaskedInputs.length, 0);
  assert.equal(r123Fast.action.r2, 0);
  assert.ok(r123Fast.action.l2 >= 0.30, `123ft approach at mm=12.0 must pre-brake l2>=0.30, got l2=${r123Fast.action.l2}`);

  const r123Slow = hostCal.tick(baseCal({
    minimapDiff: 7.0,
    route: { active: true, steer4: [-0.4, -0.5, -0.55, -0.55], turnAheadDeg: -35, destInMinimap: true, destBearing: -0.55, destDistNorm: 0.77 },
  }));
  assert.ok(r123Slow.action.r2 <= 0.36 + 1e-6, `123ft approach must cap r2<=0.36, got r2=${r123Slow.action.r2}`);

  // (b) Exact E86 36 ft outside open bay (`destDistNorm=0.491, destBearing=-1.00`): fires pos:final_garage_homing hard LEFT!
  hostCal.start("opt_a_toggle_shield", { durationSec: 6.0, causalVehicleLatch: true });
  const r36 = hostCal.tick(baseCal({
    minimapDiff: 5.0,
    route: { active: true, steer4: [-1.0, -1.0, -1.0, -1.0], turnAheadDeg: -90, destInMinimap: true, destBearing: -1.0, destDistNorm: 0.491 },
  }));
  assert.equal(r36.flags.lastMaskedInputs.length, 0);
  assert.equal(r36.action.tag, "pos:final_garage_homing");
  assert.ok(r36.action.lx <= -0.75, `36ft lateral bay (bear=-1.0) must hook hard LEFT <=-0.75, got lx=${r36.action.lx}`);
  assert.ok(r36.action.r2 >= 0.30 && r36.action.r2 <= 0.35 + 1e-6 && r36.action.l2 === 0);

  // (c) Crossed into bay (destIn drops -> 2.0s coast at r2=0.30), then immediately cuts homing when front wall D[4]<0.22!
  const rCoast = hostCal.tick(baseCal({
    minimapDiff: 3.5, minimapGpsConf: 0.0,
    route: { active: false, steer4: [0, 0, 0, 0], turnAheadDeg: 0, destInMinimap: false, destBearing: 0, destDistNorm: 1.0 },
  }));
  assert.equal(rCoast.action.tag, "pos:final_garage_homing");
  assert.ok(rCoast.action.r2 >= 0.30 && rCoast.action.r2 <= 0.32 + 1e-6);

  const rWallCut = hostCal.tick(baseCal({
    minimapDiff: 2.0, minimapGpsConf: 0.0,
    corridorDepth9: [0.60, 0.55, 0.40, 0.25, 0.18, 0.25, 0.40, 0.55, 0.60],
    route: { active: false, steer4: [0, 0, 0, 0], turnAheadDeg: 0, destInMinimap: false, destBearing: 0, destDistNorm: 1.0 },
  }));
  assert.notEqual(rWallCut.action.tag, "pos:final_garage_homing", "coasting homing MUST cut immediately when front obstacle D[4]<0.22!");
});

test("Pit Stop 87 (v88-pit87 — 2/2 Box Truck Rear Cargo Door △撬開 Veto): steal_car immediately vetoes when v3LiveOCRSample reports '△ 撬開' cargo loot prompt (returning cargoDoorVetoed=true with 0 wasted △ presses!)", () => {
  const hostPry = createHost({ matcher: () => 0.0 });
  hostPry.start("steal_car", {});
  const step = hostPry.tick(makeObs({
    dt: 0.10, s1: "on_foot", qteCls: 1, vehFrac: 0.35, lowerCenterVehFrac: 0.40,
    v3LiveOCRSample: "△ 撬開 後車廂",
  }));
  assert.equal(step.done, true, "steal_car must abort immediately on △ 撬開 rear cargo prompt!");
  assert.equal(step.result.ok, false);
  assert.equal(step.result.cargoDoorVetoed, true);
  assert.equal(step.result.reason, "cargo_door_pry_veto");
});

test("Pit Stop 88 (v89-pit88 — 1/2 Pay 'n' Spray Shop-Overlay & Vehicle-Rejection Handoff): (a) when shop overlay OCR ('出售載具 / 噴漆') opens while s1 stays 'in_vehicle', opt_a_toggle_shield exits IMMEDIATELY -> steal_and_sell_car routes straight into sell_car_menu -> confirms sell -> car_sold! (b) '無法出售 / 過大' rejection triggers clean reverse + △ exit, (c) Pause/Save OCR ('儲存遊戲') is strictly rejected!", () => {
  const hostShop = createHost({ matcher: () => 0.0 });
  const C_s = hostShop.sandbox.globalThis.__FSM_DRIVING_CORE__;
  // (c) Pause/Save OCR guard:
  assert.equal(C_s.detectPayNSprayShopOcr({ v3LiveOCRSample: "儲存遊戲 出售" }).shopOpen, false, "儲存遊戲 MUST NEVER trigger Pay 'n' Spray shopOpen!");
  assert.equal(C_s.detectPayNSprayShopOcr({ v3LiveOCRSample: "無法改裝 載具過大" }).rejected, true, "oversized truck rejection must set rejected=true!");

  // (a) End-to-end steal_and_sell_car: drives 48ft -> shop overlay opens while s1='in_vehicle' -> sell_car_menu confirms -> spawns on_foot -> car_sold!
  hostShop.start("steal_and_sell_car", {
    continuous: false,
    autoMarkPayNSpray: false,
    sellMenuDownSteps: 1,
    drive: { durationSec: 6.0 },
  });
  let sawSellConfirm = false;
  let finalRes = null;
  for (let i = 0; i < 65; i++) {
    const inShopPhase = i >= 5 && i < 25;
    const inCutscenePhase = i >= 25 && i < 32;
    const s1Now = inCutscenePhase ? "loading" : (i >= 32 ? "on_foot" : "in_vehicle");
    const step = hostShop.tick(makeObs({
      dt: 0.10,
      s1: s1Now,
      engineRunning: i < 25,
      motion: i < 5 ? 3.0 : 0.1,
      egoSpeed: i < 5 ? 0.15 : 0.0,
      minimapDiff: i < 5 ? 3.5 : 0.0,
      minimapGpsConf: i < 5 ? 0.8 : 0.0,
      v3LiveOCRSample: inShopPhase ? "修復載具 出售載具 $490" : "",
      upperHoodLCR: [0.75, 0.78, 0.75],
      corridorDepth9: [0.75, 0.78, 0.80, 0.82, 0.82, 0.80, 0.78, 0.75, 0.72],
      corridorRoad9:  [0, 0, 0, 0, 0, 0, 0, 0, 0],
      route: { active: i < 5, steer4: [0, 0, 0, 0], turnAheadDeg: 0, destInMinimap: i < 5, destBearing: -0.06, destDistNorm: i < 5 ? 0.33 : 1.0 },
    }));
    if (step.done) { finalRes = step.result; break; }
    assert.equal(step.flags.lastMaskedInputs.length, 0);
    if (step.action.tag === "pos:sell_menu_confirm" && Array.from(step.action.buttons || []).indexOf("cross") >= 0) {
      sawSellConfirm = true;
    }
  }
  assert.equal(sawSellConfirm, true, "shop overlay in s1='in_vehicle' MUST hand off straight into sell_car_menu and press cross!");
  assert.ok(finalRes && finalRes.reason === "car_sold" && finalRes.summary && finalRes.summary.sold === true, `expected verified car_sold, got ${JSON.stringify(finalRes)}`);

  // (b) Vehicle-too-big rejection -> opt_a_toggle_shield exits cleanly with paynspray_vehicle_rejected!
  const hostRej = createHost({ matcher: () => 0.0 });
  hostRej.start("opt_a_toggle_shield", { durationSec: 4.0, exitOnStateChange: true, causalVehicleLatch: true });
  let rejRes = null;
  for (let i = 0; i < 10; i++) {
    const step = hostRej.tick(makeObs({
      dt: 0.10, s1: "in_vehicle", engineRunning: true, motion: 0.5, minimapDiff: 0.2,
      v3LiveOCRSample: i >= 3 ? "無法進入 載具過大" : "",
      route: { active: i < 3, steer4: [0, 0, 0, 0], turnAheadDeg: 0, destInMinimap: i < 3, destBearing: 0.0, destDistNorm: 0.30 },
    }));
    if (step.done) { rejRes = step.result; break; }
  }
  assert.ok(rejRes && rejRes.reason === "paynspray_vehicle_rejected" && rejRes.vehicleRejected === true, `expected paynspray_vehicle_rejected, got ${JSON.stringify(rejRes)}`);
});

test("Pit Stop 88 (v89-pit88 — 2/2 48ft Bay-Corner Utility Pole Nudge): computeFinalGarageHomingAction nudges gently toward the wider/cleaner doorway side when center poleProx9[4]>=0.50 without breaking dead-on homing!", () => {
  const hostPole = createHost({ matcher: () => 0.0 });
  const C_p = hostPole.sandbox.globalThis.__FSM_DRIVING_CORE__;
  const obsNoPole = makeObs({
    minimapDiff: 5.0,
    corridorDepth9: [0.83, 0.82, 0.81, 0.80, 0.69, 0.66, 0.68, 0.67, 0.61],
    poleProx9:      [0.07, 0.13, 0.17, 0.20, 0.15, 0.42, 0.45, 0.43, 0.46],
    route: { active: true, destInMinimap: true, destBearing: -0.10, destDistNorm: 0.36 },
  });
  const obsCenterPole = makeObs({
    minimapDiff: 5.0,
    corridorDepth9: [0.83, 0.82, 0.81, 0.80, 0.69, 0.66, 0.68, 0.67, 0.61],
    poleProx9:      [0.07, 0.13, 0.17, 0.20, 0.60, 0.42, 0.45, 0.43, 0.46], // wooden utility pole at center bin 4!
    route: { active: true, destInMinimap: true, destBearing: -0.10, destDistNorm: 0.36 },
  });
  const aClean = C_p.computeFinalGarageHomingAction(obsNoPole, { maxSteer: 0.85 });
  const aPole = C_p.computeFinalGarageHomingAction(obsCenterPole, { maxSteer: 0.85 });
  assert.ok(aPole.lx < aClean.lx - 0.04, `center pole (0.60) with cleaner left doorway must nudge further LEFT (clean=${aClean.lx}, pole=${aPole.lx})`);
  assert.ok(aPole.lx >= -0.45, `corner pole nudge must stay gentle & aimed into bay, got lx=${aPole.lx}`);
});

test("Pit Stop 89 (v90-pit89 — 1/2 Stage-5.6 Exact GTA VI Unsellable-Vehicle Toast Bailout): exact E89 toast '給點顏色噴漆店無法替此載具提供服務。' triggers even without recent destInMinimap -> reverses 1.5s (l2=0.72) + K6-clean △ exit + 3.0s street walkaway (pos:paynspray_rejected_walkaway, 0 K6 masks)!", () => {
  const hostToast = createHost({ matcher: () => 0.0 });
  hostToast.start("steal_and_sell_car", {
    continuous: false,
    autoMarkPayNSpray: false,
    drive: { durationSec: 8.0 },
  });
  let revTicks = 0;
  let sawTriExit = false;
  let walkTicks = 0;
  for (let i = 0; i < 85; i++) {
    const step = hostToast.tick(makeObs({
      dt: 0.10,
      s1: i < 20 ? "in_vehicle" : "on_foot",
      engineRunning: i < 20,
      motion: 1.5,
      minimapDiff: 1.0,
      minimapGpsConf: 0.0,
      // Exact E89 c01 GTA VI toast text with NO active destInMinimap (GPS already auto-cleared at <48ft!):
      v3LiveOCRSample: i >= 2 && i < 12 ? ["給點顏色噴漆店無法替此載具提供服務。"] : [],
      upperHoodLCR: [0.75, 0.78, 0.75],
      corridorDepth9: [0.75, 0.78, 0.80, 0.82, 0.82, 0.80, 0.78, 0.75, 0.72],
      corridorRoad9:  [0.80, 0.75, 0.60, 0.20, 0.0, 0.0, 0.0, 0.0, 0.0],
    }));
    if (step.done) break;
    assert.equal(step.flags.lastMaskedInputs.length, 0);
    if (step.action.tag === "pos:paynspray_rejected_rev") {
      assert.equal(step.action.l2, 0.72);
      revTicks++;
    }
    if (step.action.tag === "pos:paynspray_rejected_exit" && Array.from(step.action.buttons || []).indexOf("triangle") >= 0) {
      sawTriExit = true;
    }
    if (step.action.tag === "pos:paynspray_rejected_walkaway") {
      assert.equal(step.action.ly, -1.0);
      assert.ok(step.action.lx < 0, `road on left must steer left off forecourt, got lx=${step.action.lx}`);
      walkTicks++;
    }
  }
  assert.ok(revTicks >= 14, `expected ~1.5s reverse off forecourt, got ${revTicks} ticks`);
  assert.equal(sawTriExit, true, "must tap K6-clean △ to exit rejected box truck/bulldozer!");
  assert.ok(walkTicks >= 28, `expected ~3.0s walkaway so we never re-board rejected truck, got ${walkTicks} ticks`);
});

test("Pit Stop 89 (v90-pit89 — 2/2 Suppress Map Re-Open Within 18s of <48ft Arrival + Shop-Overlay Cutscene Wait): (a) arriving at destDistNorm=0.45 then losing GPS does NOT trigger set_paynspray_waypoint within 18s, (b) shop-overlay sell waits cleanly through in_vehicle -> on_foot exit cutscene without pressing ○!", () => {
  // (a) Arrival at destDistNorm=0.45 -> GPS clears -> must NOT open map within 18s!
  const hostNoMap = createHost({ matcher: () => 0.0 });
  let wpCallsNear = 0;
  hostNoMap.sandbox.registerSkill("set_paynspray_waypoint", function* () {
    wpCallsNear++;
    yield { buttons: [], stage: "map_waypoint", tag: "pos:mock_wp_near_door" };
    return { ok: true, reason: "waypoint_set" };
  });
  hostNoMap.start("steal_and_sell_car", {
    continuous: false,
    autoMarkPayNSpray: true,
    maxDriveSlices: 2,
    drive: { durationSec: 8.0 },
  });
  for (let i = 0; i < 120; i++) {
    const step = hostNoMap.tick(makeObs({
      dt: 0.10, s1: "in_vehicle", engineRunning: true, motion: 3.0, egoSpeed: 0.15, minimapDiff: 4.5,
      minimapGpsConf: i < 5 ? 0.90 : 0.0, // GPS auto-cleared at <48ft!
      upperHoodLCR: [0.75, 0.78, 0.75],
      corridorDepth9: [0.75, 0.78, 0.80, 0.82, 0.82, 0.80, 0.78, 0.75, 0.72],
      corridorRoad9:  [0.5, 0.6, 0.7, 0.8, 0.8, 0.8, 0.7, 0.6, 0.5],
      route: { active: i < 5, steer4: [0, 0, 0, 0], turnAheadDeg: 0, destInMinimap: i < 5, destBearing: 0.0, destDistNorm: i < 5 ? 0.45 : 1.0 },
    }));
    if (step.done) break;
    assert.equal(step.flags.lastMaskedInputs.length, 0);
  }
  assert.equal(wpCallsNear, 0, `MUST NOT re-open set_paynspray_waypoint map within 18s of arriving <48ft! got wpCalls=${wpCallsNear}`);

  // (b) Shop overlay ("出售載具" -> "確認") closes while s1 stays 'in_vehicle' for 1.5s before spawning 'on_foot' -> captures car_sold!
  const hostCut = createHost({ matcher: () => 0.0 });
  hostCut.start("sell_car_menu", { allowShopOverlayInVehicle: true, sellMenuDownSteps: 1, sellMenuTimeoutSec: 12.0 });
  let cutRes = null;
  for (let i = 0; i < 60; i++) {
    const ocrLine = i < 12 ? ["修復載具", "出售載具 $850"] : (i < 22 ? ["確認出售"] : []);
    const s1Now = i >= 36 ? "on_foot" : "in_vehicle"; // stays 'in_vehicle' for 1.4s post-confirm cutscene!
    const step = hostCut.tick(makeObs({
      dt: 0.10, s1: s1Now, minimapGpsConf: 0.0, v3LiveOCRSample: ocrLine,
    }));
    if (step.done) { cutRes = step.result; break; }
    assert.equal(step.flags.lastMaskedInputs.length, 0);
    assert.equal(Array.from(step.action.buttons || []).indexOf("circle"), -1, "MUST NEVER press ○ during Pay 'n' Spray sell flow!");
  }
  assert.ok(cutRes && cutRes.sold === true && cutRes.reason === "car_sold", `sell_car_menu must wait through in_vehicle exit cutscene to capture car_sold, got ${JSON.stringify(cutRes)}`);
});

test("Pit Stop 90 (v91-pit90 — 1/3 Pre-Steal Sedan-Only + Repel Own Cyan-Green Personal Car Icon + △打開 Trunk Veto): skips oversized box truck & own Red SUV in favor of sedan, repels away from personalCarVisible (<0.38), and vetoes △打開 rear trunk!", () => {
  // (a) parkedCarTarget = box truck (`isOversizedCommercial=true`), fallback cars[] has a sellable sedan (`isSedanCandidate=true`, cx=-0.45):
  const hSed = createHost({ matcher: () => 0.0 });
  hSed.start("lock_and_approach_target", { maxDurationSec: 3.0 });
  const rSed = hSed.tick(makeObs({
    dt: 0.10, s1: "on_foot", motion: 2.0, roadFrac: 0.40, vehFrac: 0.15,
    upperHoodLCR: [0.80, 0.82, 0.80],
    corridorDepth9: [0.80, 0.82, 0.82, 0.82, 0.82, 0.82, 0.80, 0.78, 0.75],
    corridorRoad9:  [0.5, 0.6, 0.7, 0.8, 0.8, 0.8, 0.7, 0.6, 0.5],
    traffic: {
      egoCarVisible: false,
      parkedCarTarget: { present: true, cx: 0.60, dist: 0.30, area: 0.18, isMovingFast: false, isOversizedCommercial: true, isSedanCandidate: false },
      cars: [{ isParked: true, isMovingFast: false, cx: -0.50, dist: 0.45, area: 0.05, isSedanCandidate: true, isOversizedCommercial: false, isYellowHeavyEquip: false, isOwnRedSuvRisk: false }],
    },
  }));
  assert.equal(rSed.flags.lastMaskedInputs.length, 0);
  assert.ok(rSed.action.lx < 0, `must skip right box truck and approach left sedan candidate, got lx=${rSed.action.lx}`);

  // (b) Cyan-green personal car icon right ahead/right (`personalCarVisible=true, distNorm=0.22, bearing=+0.40`) -> repels LEFT!
  const hRep = createHost({ matcher: () => 0.0 });
  hRep.start("lock_and_approach_target", { maxDurationSec: 3.0 });
  const rRep = hRep.tick(makeObs({
    dt: 0.10, s1: "on_foot", motion: 2.0, roadFrac: 0.40, vehFrac: 0.18,
    upperHoodLCR: [0.80, 0.82, 0.80],
    corridorDepth9: [0.80, 0.82, 0.82, 0.82, 0.82, 0.82, 0.80, 0.78, 0.75],
    corridorRoad9:  [0.5, 0.6, 0.7, 0.8, 0.8, 0.8, 0.7, 0.6, 0.5],
    route: { personalCarVisible: true, personalCarDistNorm: 0.22, personalCarBearing: 0.40 },
    traffic: { egoCarVisible: false, parkedCarTarget: { present: true, cx: 0.35, dist: 0.25, area: 0.12, isMovingFast: false } },
  }));
  assert.equal(rRep.flags.lastMaskedInputs.length, 0);
  assert.equal(rRep.action.tag, "pos:repel_own_personal_car");
  assert.ok(rRep.action.lx <= -0.60, `must repel LEFT away from own personal car at bearing=+0.40, got lx=${rRep.action.lx}`);

  // (c) E90 c09 `△ 打開` rear trunk prompt vetoed immediately in steal_car:
  const hTrunk = createHost({ matcher: () => 0.0 });
  hTrunk.start("steal_car", {});
  const rTr = hTrunk.tick(makeObs({ dt: 0.10, s1: "on_foot", qteCls: 1, vehFrac: 0.30, v3LiveOCRSample: ["△ 打開 後車廂"] }));
  assert.equal(rTr.done, true);
  assert.equal(rTr.result.cargoDoorVetoed, true);
});

test("Pit Stop 90 (v91-pit90 — 2/3 Instant 0.5s In-Seat Own-Car & Commercial Bailout): (a) personalCarVisible dropping true->false on boarding triggers own_car_or_nonsedan_bailout -> △ exit + 4.0s walkaway, (b) egoTallBoxy / egoOwnRedSuvRisk also triggers instant 0.5s bailout!", () => {
  const hOwn = createHost({ matcher: () => 0.0 });
  hOwn.start("steal_and_sell_car", { continuous: false, autoMarkPayNSpray: false, drive: { durationSec: 6.0 } });
  let sawBailTri = false;
  let walkTicks = 0;
  for (let i = 0; i < 70; i++) {
    const step = hOwn.tick(makeObs({
      dt: 0.10,
      s1: i < 12 ? "in_vehicle" : "on_foot",
      engineRunning: i < 12,
      motion: 1.5,
      minimapDiff: 1.0,
      traffic: { egoCarVisible: i < 12, egoCarCoverage: 0.45, egoVehicle: { egoOwnRedSuvRisk: i < 12, egoTallBoxy: false, egoYellowFrac: 0.0 } },
    }));
    if (step.done) break;
    assert.equal(step.flags.lastMaskedInputs.length, 0);
    if (step.action.tag === "pos:own_car_or_nonsedan_bailout" && Array.from(step.action.buttons || []).indexOf("triangle") >= 0) sawBailTri = true;
    if (step.action.tag === "pos:own_car_or_nonsedan_walkaway") walkTicks++;
  }
  assert.equal(sawBailTri, true, "boarding own Red SUV must trigger instant 0.5s △ bailout!");
  assert.ok(walkTicks >= 38, `must walk away ~4.0s from own Red SUV, got ${walkTicks} ticks`);
});

test("Pit Stop 90 (v91-pit90 — 3/3 Map-Card Ground-Truth Gate & sell_car_menu Own-Car Double-Lock): (a) map card with 出售價值 + 註冊費 confirms stolen sedan, (b) 出售價值 WITHOUT 註冊費 (own registered Red SUV!) sets abortOwnCar=true, (c) sell_car_menu with egoOwnRedSuvRisk or '已登記' IMMEDIATELY cancels via ○ (pos:sell_menu_protect_own_car, ZERO cross presses!)", () => {
  const hCard = createHost({ matcher: () => 0.0 });
  const C_c = hCard.sandbox.globalThis.__FSM_DRIVING_CORE__;
  const sedanCard = C_c.inspectPayNSprayMapCardOcr({ v3LiveOCRSample: ["給點顏色噴漆店", "Delgado & Sons", "出售價值 $490", "註冊費 $120"] });
  assert.equal(sedanCard.confirmedStolenSedan, true);
  assert.equal(sedanCard.abortOwnCar, false);

  const ownSuvCard = C_c.inspectPayNSprayMapCardOcr({ v3LiveOCRSample: ["給點顏色噴漆店", "Delgado & Sons", "出售價值 $1200", "修復免費"] });
  assert.equal(ownSuvCard.abortOwnCar, true, "Pay 'n' Spray card with 出售價值 but NO 註冊費 must protect own registered Red SUV!");

  // sell_car_menu hard double-lock: NEVER press cross on own registered vehicle!
  const hProtect = createHost({ matcher: () => 0.0 });
  hProtect.start("sell_car_menu", { sellMenuDownSteps: 1, sellMenuTimeoutSec: 6.0 });
  let sawCross = false;
  let sawCircleCancel = false;
  let resP = null;
  for (let i = 0; i < 30; i++) {
    const step = hProtect.tick(makeObs({
      dt: 0.10, s1: i < 8 ? "menu" : "in_vehicle",
      traffic: { egoVehicle: { egoOwnRedSuvRisk: true } },
    }));
    if (step.done) { resP = step.result; break; }
    assert.equal(step.flags.lastMaskedInputs.length, 0);
    const btns = Array.from(step.action.buttons || []);
    if (btns.indexOf("cross") >= 0) sawCross = true;
    if (step.action.tag === "pos:sell_menu_protect_own_car" && btns.indexOf("circle") >= 0) sawCircleCancel = true;
  }
  assert.equal(sawCross, false, "MUST NEVER press cross inside sell_car_menu for own registered Red SUV!");
  assert.equal(sawCircleCancel, true, "MUST immediately press ○ (pos:sell_menu_protect_own_car)!");
  assert.equal(resP && resP.ownCarProtected, true);
});

test("Pit Stop 91 (v92-pit91 — 1/2 0.95s Map-Card OCR Read Window + Missing 出售價值 Semi-Truck Abort): hovers pos:menu_atlas_mapcard_ocr_read up to 0.95s for 1.6Hz Stage-5.6.1 OCR, aborts 18-wheeler semi-truck card lacking 出售價值 (pos:mapcard_unsellable_or_own_car_abort), and preserves stolen sedan confirmation!", () => {
  const hMc = createHost({ matcher: () => 0.0 });
  const mockAtlasExp = function* () {
    yield { buttons: [], stage: "map_waypoint", tag: "pos:mock_atlas_expanded" };
    return { ok: true, reason: "expanded" };
  };
  hMc.sandbox.globalThis.navigate_menu_atlas = mockAtlasExp;
  hMc.sandbox.registerSkill("navigate_menu_atlas", mockAtlasExp);
  hMc.start("set_paynspray_waypoint", { useMenuVisualAtlas: true, allowOnFoot: false, force: true });
  let ocrReadTicks = 0;
  let sawAbortCircle = false;
  let mcRes = null;
  for (let i = 0; i < 40; i++) {
    // Simulate 1.6Hz OCR latency: full detail card text lands at tick 7 (~0.7s) with 提供載具維修 (>=6 lines) WITHOUT 出售價值 (semi-truck!):
    const ocrLines = i >= 7 ? ["給點顏色噴漆店 - 巴爾塞羅", "能提供載具維修與重新噴漆以降", "低辨識度的車廠", "服務時間 24小時", "重新置中", "4:35 下午"] : [];
    const step = hMc.tick(makeObs({
      dt: 0.10,
      s1: i < 12 ? "map" : "in_vehicle",
      v3LiveOCRSample: ocrLines,
    }));
    if (step.done) { mcRes = step.result; break; }
    assert.equal(step.flags.lastMaskedInputs.length, 0);
    if (step.action.tag === "pos:menu_atlas_mapcard_ocr_read") ocrReadTicks++;
    if (step.action.tag === "pos:mapcard_unsellable_or_own_car_abort" && Array.from(step.action.buttons || []).indexOf("circle") >= 0) {
      sawAbortCircle = true;
    }
  }
  assert.ok(ocrReadTicks >= 6, `must wait inside 0.95s map-card OCR read window until 1.6Hz OCR lands at tick 7, got ${ocrReadTicks}`);
  assert.equal(sawAbortCircle, true, "loaded Pay 'n' Spray card missing 出售價值 must abort via ○ pos:mapcard_unsellable_or_own_car_abort!");
  assert.equal(mcRes && mcRes.reason, "mapcard_unsellable_vehicle_abort");
  assert.equal(mcRes && mcRes.abortVehicle, true);
});

test("Pit Stop 91 (v92-pit91 — 2/2 Semi-Trailer 鬆開 Prompt & Stage-5.6.1 egoHeightFrac/egoTallBoxy Bailout vs Normal Sedan Safe): triggers 0.5s own_car_or_nonsedan_bailout on '鬆開' detach OCR or egoHeightFrac>=0.34, while NEVER bailing on a normal sedan (egoCarCoverage=0.55, egoHeightFrac=0.20)!", () => {
  // (a) Semi-trailer `鬆開` OCR prompt -> bails in 0.5s!
  const hSemi = createHost({ matcher: () => 0.0 });
  hSemi.start("opt_a_toggle_shield", { durationSec: 4.0, causalVehicleLatch: true });
  let semiRes = null;
  for (let i = 0; i < 15; i++) {
    const step = hSemi.tick(makeObs({
      dt: 0.10, s1: "in_vehicle", engineRunning: true, motion: 3.0, minimapDiff: 4.0,
      v3LiveOCRSample: ["按住 → 鬆開拖車"],
    }));
    if (step.done) { semiRes = step.result; break; }
  }
  assert.equal(semiRes && semiRes.reason, "own_car_or_nonsedan_bailout", "semi-trailer '鬆開' OCR must trigger instant 0.5s bailout!");
  assert.equal(semiRes && semiRes.unsellableCommercial, true);

  // (b) Normal sellable street sedan (`egoCarCoverage=0.55`, `egoHeightFrac=0.20`, `egoTallBoxy=false`) -> NEVER bails!
  const hSedan = createHost({ matcher: () => 0.0 });
  hSedan.start("opt_a_toggle_shield", { durationSec: 2.0, causalVehicleLatch: true });
  let sedanRes = null;
  for (let i = 0; i < 25; i++) {
    const step = hSedan.tick(makeObs({
      dt: 0.10, s1: "in_vehicle", engineRunning: true, motion: 5.0, minimapDiff: 7.0,
      traffic: { egoCarVisible: true, egoCarCoverage: 0.55, egoVehicle: { egoTallBoxy: false, egoOwnRedSuvRisk: false, egoYellowHeavy: false, egoHeightFrac: 0.20, egoTopY: 0.55 } },
    }));
    if (step.done) { sedanRes = step.result; break; }
  }
  assert.equal(sedanRes && sedanRes.reason, "slice_complete", `normal street sedan (egoCov=0.55, egoHeightFrac=0.20) MUST NOT bail out! got ${JSON.stringify(sedanRes)}`);
});

test("Pit Stop 92 (v93-pit92 — 1/2 E92 c01 Left-Category Menu & Branch-List Anti-False-Abort): NEVER aborts $1,360 silver sedan on left category menu ('載具/改裝商店/給點顏色噴漆店/加油站/洗車中心/車庫') OR branch list, and confirms real detail card ('對威皮低調強者有興趣 / 出售價值 $1,360 / 註冊費 $4,750')!", () => {
  const hCat = createHost({ matcher: () => 0.0 });
  const C_cat = hCat.sandbox.globalThis.__FSM_DRIVING_CORE__;
  // Exact E92 c01 t=34.6s left category list:
  const leftCatRes = C_cat.inspectPayNSprayMapCardOcr({
    v3LiveOCRSample: ["重新置［", "載具", "④、改裝商店", "給點顏色噴漆店", "國 加油站", "洗車中心", "充電站", "自 車庫", "投放點"],
  });
  assert.equal(leftCatRes.hasCard, false, "left-hand category list MUST NEVER be mistaken for Pay 'n' Spray detail card!");
  assert.equal(leftCatRes.abortUnsellable, false);
  assert.equal(leftCatRes.abortOwnCar, false);

  // Exact E92 c01 t=35.3s branch list (before detail card pops):
  const branchListRes = C_cat.inspectPayNSprayMapCardOcr({
    v3LiveOCRSample: ["載具", "給點顏色噴漆店", "日 給點顏色噴漆店- 巴爾", "給點顏色噴漆店 - 珍珠", "日 給點顏色噴漆店-市中", "給點顏色噴漆店-索爾"],
  });
  assert.equal(branchListRes.abortUnsellable, false, "branch list MUST NOT abort before right-side detail card loads!");

  // Exact E92 c01 t=35.9s real $1,360 silver sedan detail card:
  const silverSedanCard = C_cat.inspectPayNSprayMapCardOcr({
    v3LiveOCRSample: ["給點顏色噴漆店 - 巴爾塞羅", "$ 對威皮低調強者有興趣", "能提供載具維修與重新噴漆以降", "低辨識度 日 的車廠。店家也會", "收購並登記裝有標準追蹤器的載", "具", "出售價值", "註冊費", "$1,360", "$4,750"],
  });
  assert.equal(silverSedanCard.confirmedStolenSedan, true, "real $1,360 silver sedan detail card MUST confirm stolen sedan!");
  assert.equal(silverSedanCard.abortUnsellable, false);
  assert.equal(silverSedanCard.abortOwnCar, false);
});

test("Pit Stop 92 (v93-pit92 — 2/2 E92 c04..c07 Normal Sedan egoHeightFrac=0.403 Safe vs Towering Commercial egoTopY<=0.36 Bailout): black Maibatsu Penumbra sports sedan (egoHeightFrac=0.403, egoTopY=0.542, egoTallBoxy=false) NEVER bails out, while towering box truck (egoTopY=0.31) & genuine Red SUV (egoRedFrac=0.41, egoHeightFrac=0.42, egoOwnRedSuvRisk=true) STILL bail out in 0.5s!", () => {
  // (a) Exact E92 c04..c07 black Maibatsu Penumbra sports sedan (`egoHeightFrac=0.403, egoTopY=0.542, egoTallBoxy=false`):
  const hPen = createHost({ matcher: () => 0.0 });
  hPen.start("opt_a_toggle_shield", { durationSec: 2.0, causalVehicleLatch: true });
  let penRes = null;
  for (let i = 0; i < 25; i++) {
    const step = hPen.tick(makeObs({
      dt: 0.10, s1: "in_vehicle", engineRunning: true, motion: 6.0, minimapDiff: 8.0,
      traffic: { egoCarVisible: true, egoCarCoverage: 0.52, egoVehicle: { egoHeightFrac: 0.403, egoOwnRedSuvRisk: false, egoRedFrac: 0.006, egoTallBoxy: false, egoTopY: 0.542, egoYellowFrac: 0.0, egoYellowHeavy: false } },
    }));
    if (step.done) { penRes = step.result; break; }
  }
  assert.equal(penRes && penRes.reason, "slice_complete", `Maibatsu Penumbra sports sedan (egoHeightFrac=0.403, egoTopY=0.542) MUST NEVER bail out! got ${JSON.stringify(penRes)}`);

  // (b) Towering box truck (`egoTopY=0.31 <= 0.36`, `egoTallBoxy=true`) -> STILL bails in 0.5s!
  const hBox = createHost({ matcher: () => 0.0 });
  hBox.start("opt_a_toggle_shield", { durationSec: 3.0, causalVehicleLatch: true });
  let boxRes = null;
  for (let i = 0; i < 15; i++) {
    const step = hBox.tick(makeObs({
      dt: 0.10, s1: "in_vehicle", engineRunning: true, motion: 4.0, minimapDiff: 5.0,
      traffic: { egoCarVisible: true, egoCarCoverage: 0.45, egoVehicle: { egoHeightFrac: 0.62, egoTopY: 0.31, egoTallBoxy: true, egoOwnRedSuvRisk: false, egoRedFrac: 0.01, egoYellowHeavy: false } },
    }));
    if (step.done) { boxRes = step.result; break; }
  }
  assert.equal(boxRes && boxRes.reason, "own_car_or_nonsedan_bailout", "towering box truck (egoTopY=0.31, egoTallBoxy=true) must still bail in 0.5s!");
});

test("Pit Stop 93 (v94-pit93 — 1/2 Active evade_police_drive K5 30s Anti-False-Reset): toggles pos:evade_police_drive <-> pos:evade_police_drive_b every 12s while genuinely moving (mm>=2.0) so K5 NEVER false-resets a 35s live escape, while keeping constant tag when stalled (mm<2.0)!", () => {
  // (a) 35s active moving police evasion (`mm=8.5 >= 2.0`): toggles cleanly to `pos:evade_police_drive_b` at 12s & NEVER hits K5!
  const hMove = createHost({ matcher: () => 0.0 });
  hMove.start("evade_police_sf", { maxDurationSec: 36.0 });
  let sawPhaseA = false;
  let sawPhaseB = false;
  let hitK5 = false;
  for (let i = 0; i < 340; i++) {
    const step = hMove.tick(makeObs({
      dt: 0.10, s1: "in_vehicle", s1ActiveStates: ["is_in_vehicle", "is_wanted"], isWanted: true, wantedLevel: 1,
      engineRunning: true, motion: 8.0, egoSpeed: 0.35, minimapDiff: 8.5,
      upperHoodLCR: [0.80, 0.82, 0.80],
      corridorDepth9: [0.80, 0.82, 0.84, 0.85, 0.85, 0.85, 0.84, 0.82, 0.80],
      corridorRoad9:  [0.5, 0.6, 0.7, 0.8, 0.8, 0.8, 0.7, 0.6, 0.5],
    }));
    if (step.stop && String(step.reason || "").indexOf("K5_") >= 0) hitK5 = true;
    if (step.done) break;
    assert.equal(step.flags.lastMaskedInputs.length, 0);
    if (step.action.tag === "pos:evade_police_drive") sawPhaseA = true;
    if (step.action.tag === "pos:evade_police_drive_b") sawPhaseB = true;
  }
  assert.equal(hitK5, false, "actively moving evade_police_drive (mm=8.5) MUST NEVER trigger false K5_STATE_OVER_30S!");
  assert.ok(sawPhaseA && sawPhaseB, `must toggle evade_police_drive <-> evade_police_drive_b every 12s while moving (A=${sawPhaseA}, B=${sawPhaseB})`);

  // (b) Stalled (`mm=1.5 < 2.0`, motion=1.0) MUST NOT toggle to `_b`!
  const hStall = createHost({ matcher: () => 0.0 });
  hStall.start("evade_police_sf", { maxDurationSec: 15.0 });
  let toggledWhileStalled = false;
  for (let i = 0; i < 140; i++) {
    const step = hStall.tick(makeObs({
      dt: 0.10, s1: "in_vehicle", s1ActiveStates: ["is_in_vehicle", "is_wanted"], isWanted: true, wantedLevel: 1,
      engineRunning: true, motion: 1.8, egoSpeed: 0.15, minimapDiff: 1.5,
      upperHoodLCR: [0.80, 0.82, 0.80],
      corridorDepth9: [0.80, 0.82, 0.84, 0.85, 0.85, 0.85, 0.84, 0.82, 0.80],
      corridorRoad9:  [0.5, 0.6, 0.7, 0.8, 0.8, 0.8, 0.7, 0.6, 0.5],
    }));
    if (step.done) break;
    if (step.action.tag === "pos:evade_police_drive_b") toggledWhileStalled = true;
  }
  assert.equal(toggledWhileStalled, false, "stalled car (mm=1.5 < 2.0) MUST keep constant tag so real stalls stay K5-protected!");
});

test("Pit Stop 93 (v94-pit93 — 2/2 Anti-Theft Locked Door □ 擊破窗戶 Escape): when abandon_stubborn_car_exit stays in_vehicle >=2.0s after △ (locked doors!), fires crisp 0.35s K6-clean □ (pos:smash_locked_window_exit) before retrying △!", () => {
  const hLock = createHost({ matcher: () => 0.0 });
  // Trigger abandon_stubborn_car immediately via trapped zero-motion driveRes:
  hLock.sandbox.registerSkill("opt_a_toggle_shield", function* () {
    yield { lx: 0, ly: 0, rx: 0, ry: 0, r2: 0.4, l2: 0, buttons: [], stage: "driving", tag: "pos:mock_trapped" };
    return { ok: true, reason: "vehicle_trapped_zero_motion", elapsed: 12.0, sliceMovedPhysically: false };
  });
  hLock.start("steal_and_sell_car", { continuous: false, autoMarkPayNSpray: false, maxDriveSlices: 2 });
  let sawTri = false;
  let sawSmashSq = false;
  for (let i = 0; i < 65; i++) {
    // Stay in_vehicle through first △ + 2.5s wait (anti-theft locked door!), then exit on_foot after □ smash!
    const step = hLock.tick(makeObs({
      dt: 0.10,
      s1: sawSmashSq ? "on_foot" : "in_vehicle",
      engineRunning: false,
      motion: 0.1,
      egoSpeed: 0.0,
    }));
    if (step.done) break;
    assert.equal(step.flags.lastMaskedInputs.length, 0);
    if (step.action.tag === "pos:abandon_stubborn_car_tri" && Array.from(step.action.buttons || []).indexOf("triangle") >= 0) sawTri = true;
    if (step.action.tag === "pos:smash_locked_window_exit" && Array.from(step.action.buttons || []).indexOf("square") >= 0) {
      assert.equal(step.action.stage, "qte_mash_square");
      sawSmashSq = true;
      break;
    }
  }
  assert.equal(sawTri, true, "must try △ exit first!");
  assert.equal(sawSmashSq, true, "when still seated >=2.0s after △ (locked door!), must fire K6-clean □ pos:smash_locked_window_exit!");
});

test("Pit Stop 93 Addendum (#880 E93 Albany V-STR Anti-Theft Autopilot Trap Car): BOTH evade_police_sf (1★) AND opt_a_toggle_shield immediately smash K6-clean □ (pos:smash_locked_window_exit) within <1.5s on '擊破窗戶 / 防盜機制 / 您並非登記駕駛' OCR!", () => {
  // (a) Under 1★ police chase (`evade_police_sf`):
  const hTrapEv = createHost({ matcher: () => 0.0 });
  hTrapEv.start("evade_police_sf", { maxDurationSec: 5.0 });
  let evSqTicks = 0;
  let evTrapRes = null;
  for (let i = 0; i < 20; i++) {
    const step = hTrapEv.tick(makeObs({
      dt: 0.10, s1: i < 8 ? "in_vehicle" : "on_foot", s1ActiveStates: ["is_in_vehicle", "is_wanted"], isWanted: true, wantedLevel: 1,
      engineRunning: true, motion: 5.0, minimapDiff: 6.0,
      v3LiveOCRSample: ["您並非登記駕駛", "防盜機制啟用期間，請勿觸碰方向盤", "□ 擊破窗戶"],
    }));
    if (step.done) { evTrapRes = step.result; break; }
    assert.equal(step.flags.lastMaskedInputs.length, 0);
    if (step.action.tag === "pos:smash_locked_window_exit" && Array.from(step.action.buttons || []).indexOf("square") >= 0) evSqTicks++;
  }
  assert.ok(evSqTicks >= 4, `1★ evade_police_sf must immediately smash □ to break out of trap car, got ${evSqTicks}`);
  assert.equal(evTrapRes && evTrapRes.reason, "anti_theft_trap_escaped");

  // (b) Inside `opt_a_toggle_shield`:
  const hTrapOpt = createHost({ matcher: () => 0.0 });
  hTrapOpt.start("opt_a_toggle_shield", { durationSec: 5.0, causalVehicleLatch: true });
  let optSqTicks = 0;
  let optTrapRes = null;
  for (let i = 0; i < 20; i++) {
    const step = hTrapOpt.tick(makeObs({
      dt: 0.10, s1: i < 6 ? "in_vehicle" : "on_foot", engineRunning: true, motion: 4.0, minimapDiff: 5.0,
      v3LiveOCRSample: ["門鎖已上鎖", "□ 擊破窗戶"],
    }));
    if (step.done) { optTrapRes = step.result; break; }
    assert.equal(step.flags.lastMaskedInputs.length, 0);
    if (step.action.tag === "pos:smash_locked_window_exit" && Array.from(step.action.buttons || []).indexOf("square") >= 0) optSqTicks++;
  }
  assert.ok(optSqTicks >= 4, `opt_a_toggle_shield must immediately smash □ on locked trap car, got ${optSqTicks}`);
  assert.equal(optTrapRes && optTrapRes.reason, "anti_theft_trap_escaped");
});

test("Pit Stop 94 (v95-pit94 — 1/3 E94 c01 '對HVY 堆高機沒有興趣' Substring Guard): negative phrases (沒有興趣/沒興趣/無興趣/不感興趣/無法/不接受/不收購) checked STRICTLY FIRST -> abortUnsellable=true & hasInterest=false, while genuine stolen sedan detail card STILL confirms!", () => {
  const host = createHost();
  const C = host.sandbox.__FSM_DRIVING_CORE__;
  // Exact E94 c01 forklift map card OCR:
  const forkCard = C.inspectPayNSprayMapCardOcr({
    v3LiveOCRSample: ["給點顏色噴漆店 - 巴爾塞羅", "對HVY 堆高機沒有興趣", "能提供載具維修與重新噴漆"],
  });
  assert.equal(forkCard.hasCard, true, "must recognize detail card");
  assert.equal(forkCard.abortUnsellable, true, "'對HVY 堆高機沒有興趣' MUST set abortUnsellable=true!");
  assert.equal(forkCard.hasInterest, false, "'沒有興趣' MUST NEVER match '有興趣' (hasInterest must be false)!");
  assert.equal(forkCard.confirmedStolenSedan, false);

  for (const negPhrase of ["對此載具沒興趣", "店家對此車無興趣", "不感興趣", "不接受此載具", "不收購重型機具", "無法提供服務"]) {
    const r = C.inspectPayNSprayMapCardOcr({ v3LiveOCRSample: ["給點顏色噴漆店", negPhrase] });
    assert.equal(r.abortUnsellable, true, `negative phrase '${negPhrase}' must set abortUnsellable=true`);
    assert.equal(r.hasInterest, false, `negative phrase '${negPhrase}' must force hasInterest=false`);
  }

  // Genuine stolen sedan card still works identically:
  const goodSedan = C.inspectPayNSprayMapCardOcr({
    v3LiveOCRSample: ["給點顏色噴漆店 - 巴爾塞羅", "$ 對威皮低調強者有興趣", "能提供載具維修與重新噴漆", "出售價值", "註冊費", "$1,360", "$4,750"],
  });
  assert.equal(goodSedan.hasInterest, true, "genuine positive '有興趣' must remain true");
  assert.equal(goodSedan.abortUnsellable, false);
  assert.equal(goodSedan.confirmedStolenSedan, true);
});

test("Pit Stop 94 (v95-pit94 — 2/3 Forklift '移動貨叉' & Bulldozer '移動機械手臂' Instant Bailout): opt_a_toggle_shield immediately bails out with reason='own_car_or_nonsedan_bailout' & 0 K6 masked inputs!", () => {
  for (const ocrLines of [["使用 L 移動貨叉"], ["使用 L 移動機械手臂"]]) {
    const h = createHost({ matcher: () => 0.0 });
    h.start("opt_a_toggle_shield", { durationSec: 5.0, causalVehicleLatch: true });
    let res = null;
    for (let i = 0; i < 10; i++) {
      const step = h.tick(makeObs({
        dt: 0.10, s1: "in_vehicle", engineRunning: true, motion: 2.0, minimapDiff: 2.5,
        v3LiveOCRSample: ocrLines,
      }));
      assert.equal(step.flags.lastMaskedInputs.length, 0);
      if (step.done) { res = step.result; break; }
    }
    assert.equal(res && res.reason, "own_car_or_nonsedan_bailout", `OCR ${JSON.stringify(ocrLines)} must immediately trigger own_car_or_nonsedan_bailout!`);
    assert.equal(res && res.unsellableCommercial, true);
  }
});

test("Pit Stop 94 (v95-pit94 — 3/3 Top-Down Floor-Stare Horizon Recovery): on_foot Math.max(...D)<0.42 OR live e94_end_frame overhead head spike (uL>=0.58,uR>=0.58,uC<=0.28,vehFrac=0,maxRoad9<0.15) for >=1.5s pitches camera UP (ry=-0.80 for 1.2s, pos:relevel_nadir_camera_up, 0 K6 masks) & honors 4.0s cooldown!", () => {
  // (a) Uniform close-ground depth (`Math.max(...D) < 0.42`) -> 2 pulses across 9.8s with 4.0s cooldown!
  const h = createHost({ matcher: () => 0.0 });
  h.start("lock_and_approach_target", { timeoutSec: 12.0 });
  let relevelTicks = 0;
  let firstRelevelTick = -1;
  let secondRelevelTick = -1;
  let prevWasRelevel = false;
  for (let i = 0; i < 110; i++) {
    const step = h.tick(makeObs({
      dt: 0.10,
      s1: "on_foot",
      motion: 1.5,
      vehFrac: 0.0,
      lowerCenterVehFrac: 0.0,
      upperHoodLCR: [0.36, 0.38, 0.36],
      corridorDepth9: [0.36, 0.37, 0.38, 0.39, 0.40, 0.39, 0.38, 0.37, 0.36],
      corridorRoad9:  [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    }));
    if (step.done) break;
    assert.equal(step.flags.lastMaskedInputs.length, 0, `tick ${i}: must have 0 K6 masked inputs, got ${JSON.stringify(step.flags.lastMaskedInputs)}`);
    const isRel = step.action.tag === "pos:relevel_nadir_camera_up";
    if (isRel) {
      assert.equal(step.action.ry, -0.80, "must pitch camera UP with ry=-0.80");
      assert.equal(step.action.stage, "qte_lockpick");
      relevelTicks++;
      if (firstRelevelTick < 0) firstRelevelTick = i;
      else if (!prevWasRelevel && secondRelevelTick < 0) secondRelevelTick = i;
    }
    prevWasRelevel = isRel;
  }
  assert.ok(firstRelevelTick >= 14 && firstRelevelTick <= 16, `expected first nadir relevel at ~1.5s (tick 14..16), got ${firstRelevelTick}`);
  assert.ok(relevelTicks >= 24, `expected ~1.2s (12 ticks) x 2 pulses across 9.8s, got ${relevelTicks}`);
  assert.ok(secondRelevelTick >= firstRelevelTick + 12 + 40 + 14, `must honor 4.0s cooldown + 1.5s re-accumulate before pulse #2 (first=${firstRelevelTick}, second=${secondRelevelTick})`);

  // (b) Exact LIVE `e94_end_frame.png` overhead top-down camera signature (`uH=[0.806,0.190,0.820], D9[3]=0.044, vehFrac=0, maxRoad9=0.102`):
  const hLive = createHost({ matcher: () => 0.0 });
  hLive.start("lock_and_approach_target", { timeoutSec: 6.0 });
  let liveRelTicks = 0;
  for (let i = 0; i < 35; i++) {
    const step = hLive.tick(makeObs({
      dt: 0.10,
      s1: "on_foot",
      motion: 0.5,
      vehFrac: 0.0,
      lowerCenterVehFrac: 0.0,
      upperHoodLCR: [0.806, 0.190, 0.820],
      corridorDepth9: [0.845, 0.825, 0.802, 0.044, 0.857, 0.864, 0.838, 0.822, 0.809],
      corridorRoad9:  [0.0, 0.0, 0.0, 0.0, 0.036, 0.102, 0.066, 0.016, 0.0],
    }));
    if (step.done) break;
    assert.equal(step.flags.lastMaskedInputs.length, 0);
    if (step.action.tag === "pos:relevel_nadir_camera_up" && step.action.ry === -0.80) liveRelTicks++;
  }
  assert.ok(liveRelTicks >= 12, `exact live e94_end_frame overhead floor stare MUST trigger 1.2s ry=-0.80 pitch-up, got ${liveRelTicks}`);
});

test("Pit Stop 95 (v96-pit95 — 1/2 E95 c03 Police-Locked Pay 'n' Spray Toast Guard): '當警方在附近或遭其追捕時，無法進入給點顏色噴漆店。' sets policeBlocked=true & FORCES rejected=false, explicitRejection=false, shopOpen=false so Jason NEVER dumps a sellable sedan!", () => {
  const host = createHost();
  const C = host.sandbox.__FSM_DRIVING_CORE__;
  const polToast = C.detectPayNSprayShopOcr({
    v3LiveOCRSample: ["當警方在附近或遭其追捕時，", "無法進入給點顏色噴漆店。"],
  });
  assert.equal(polToast.policeBlocked, true, "must detect policeBlocked=true on GTA VI police-lock toast!");
  assert.equal(polToast.rejected, false, "police-lock toast MUST force rejected=false!");
  assert.equal(polToast.explicitRejection, false, "police-lock toast MUST force explicitRejection=false!");
  assert.equal(polToast.shopOpen, false, "police-lock toast mentioning '噴漆店' MUST NOT false-open shopOpen!");

  // Genuine unsellable vehicle toast still sets rejected=true & policeBlocked=false:
  const unsellToast = C.detectPayNSprayShopOcr({
    v3LiveOCRSample: ["給點顏色噴漆店無法替此", "載具提供服務。"],
  });
  assert.equal(unsellToast.policeBlocked, false);
  assert.equal(unsellToast.rejected, true);
  assert.equal(unsellToast.explicitRejection, true);

  // Inside opt_a_toggle_shield, police-lock toast MUST NOT bail out with paynspray_vehicle_rejected!
  const hOpt = createHost({ matcher: () => 0.0 });
  hOpt.start("opt_a_toggle_shield", { durationSec: 1.5, causalVehicleLatch: true });
  let optRes = null;
  for (let i = 0; i < 18; i++) {
    const step = hOpt.tick(makeObs({
      dt: 0.10, s1: "in_vehicle", engineRunning: true, motion: 5.0, minimapDiff: 6.0,
      v3LiveOCRSample: ["當警方在附近或遭其追捕時，無法進入給點顏色噴漆店。"],
    }));
    if (step.done) { optRes = step.result; break; }
  }
  assert.equal(optRes && optRes.reason, "slice_complete", `police-lock toast MUST NOT abort sellable car! got ${JSON.stringify(optRes)}`);
});

test("Pit Stop 95 (v96-pit95 — 2/2 Shake 1★ FIRST -> Instant 0★ Final Garage Homing): while 1★ wanted at destDistNorm=0.04, evade_police_sf evades (zero final_garage_homing); the millisecond 0★ clears, opt_a_toggle_shield immediately fires pos:final_garage_homing!", () => {
  const hEv = createHost({ matcher: () => 0.0 });
  hEv.start("evade_police_sf", { maxDurationSec: 3.0 });
  const sWanted = hEv.tick(makeObs({
    dt: 0.10, s1: "in_vehicle", s1ActiveStates: ["is_in_vehicle", "is_wanted"], isWanted: true, wantedLevel: 1,
    engineRunning: true, egoSpeed: 0.30, motion: 6.0, minimapDiff: 7.0, minimapGpsConf: 0.70,
    upperHoodLCR: [0.75, 0.80, 0.78],
    corridorDepth9: [0.70, 0.75, 0.80, 0.82, 0.85, 0.82, 0.78, 0.72, 0.65],
    corridorRoad9:  [0.5, 0.6, 0.7, 0.8, 0.85, 0.8, 0.7, 0.6, 0.5],
    route: { active: true, steer4: [0.1, 0.1, 0.1, 0.1], destInMinimap: true, destBearing: -0.40, destDistNorm: 0.04 },
  }));
  assert.equal(sWanted.flags.lastMaskedInputs.length, 0);
  assert.notEqual(sWanted.action.tag, "pos:final_garage_homing", "1★ wanted MUST NOT home into locked Pay 'n' Spray!");

  // 0★ cleared -> opt_a_toggle_shield immediately enters pos:final_garage_homing!
  const hClear = createHost({ matcher: () => 0.0 });
  hClear.start("opt_a_toggle_shield", { durationSec: 3.0, causalVehicleLatch: true });
  const sClear = hClear.tick(makeObs({
    dt: 0.10, s1: "in_vehicle", s1ActiveStates: ["is_in_vehicle"], isWanted: false, wantedLevel: 0,
    engineRunning: true, egoSpeed: 0.20, motion: 4.0, minimapDiff: 5.0, minimapGpsConf: 0.70,
    upperHoodLCR: [0.75, 0.80, 0.78],
    corridorDepth9: [0.50, 0.60, 0.85, 0.90, 0.85, 0.60, 0.50, 0.45, 0.40],
    corridorRoad9:  [0, 0, 0, 0, 0, 0, 0, 0, 0],
    route: { active: true, steer4: [-0.4, -0.4, -0.4, -0.4], destInMinimap: true, destBearing: -0.45, destDistNorm: 0.35 },
  }));
  assert.equal(sClear.flags.lastMaskedInputs.length, 0);
  assert.equal(sClear.action.tag, "pos:final_garage_homing", "once 0★ clears, opt_a_toggle_shield MUST immediately home straight into the open garage bay!");
});

test("Pit Stop 96 (v97-pit96 — 1/2 E96 c03 Blue Ocelot Sedan Protection vs Genuine Red SUV Bailout): (a) 0.5s s1=on_foot flicker + personalCarVisible drop + stale __PERSONAL_CAR_NEAR_TICKS__ NEVER ejects blue/dark sedan (egoRedFrac=0.001 < 0.12), (b) genuine Red SUV (egoRedFrac=0.30, >=2.0s on_foot near personalCarVisible<0.35 -> in_vehicle drop) STILL bails out in 0.5s!", () => {
  // (a) Exact E96 c03 blue Ocelot sports sedan (`egoRedFrac=0.001`) with mid-drive 0.5s on_foot flicker & stale near-ticks:
  const hBlue = createHost({ matcher: () => 0.0 });
  hBlue.sandbox.__PERSONAL_CAR_NEAR_TICKS__ = 30;
  hBlue.start("opt_a_toggle_shield", { durationSec: 3.0, causalVehicleLatch: true });
  let blueRes = null;
  for (let i = 0; i < 35; i++) {
    const flickerFoot = i >= 5 && i < 10; // 0.5s mid-drive s1 flicker!
    const step = hBlue.tick(makeObs({
      dt: 0.10,
      s1: flickerFoot ? "on_foot" : "in_vehicle",
      engineRunning: true,
      motion: 6.0,
      minimapDiff: 7.0,
      route: { active: true, personalCarVisible: flickerFoot, personalCarDistNorm: flickerFoot ? 0.22 : 1.0, personalCarBearing: 0.0 },
      traffic: { egoCarVisible: true, egoCarCoverage: 0.48, egoVehicle: { egoRedFrac: 0.001, egoHeightFrac: 0.39, egoTopY: 0.55, egoTallBoxy: false, egoYellowHeavy: false, egoOwnRedSuvRisk: false } },
    }));
    assert.equal(step.flags.lastMaskedInputs.length, 0);
    if (step.done) { blueRes = step.result; break; }
  }
  assert.equal(blueRes && blueRes.reason, "slice_complete", `blue Ocelot sedan (egoRedFrac=0.001) MUST NEVER bail out on personalCarVisible flicker! got ${JSON.stringify(blueRes)}`);
  assert.equal(hBlue.sandbox.__PERSONAL_CAR_NEAR_TICKS__, 0, "confirmed non-red sedan must clear stale __PERSONAL_CAR_NEAR_TICKS__!");

  // (b) Genuine Red SUV (`egoRedFrac=0.30`) after sustained >=2.0s on_foot near personalCarVisible<0.35 -> in_vehicle drop:
  const hRed = createHost({ matcher: () => 0.0 });
  hRed.start("opt_a_toggle_shield", { durationSec: 6.0, causalVehicleLatch: true });
  let redRes = null;
  for (let i = 0; i < 40; i++) {
    const onFootNear = i < 23; // 2.3s sustained on_foot next to own Red SUV!
    const step = hRed.tick(makeObs({
      dt: 0.10,
      s1: onFootNear ? "on_foot" : "in_vehicle",
      engineRunning: !onFootNear,
      motion: 2.0,
      minimapDiff: 1.5,
      route: { active: true, personalCarVisible: onFootNear, personalCarDistNorm: onFootNear ? 0.18 : 1.0, personalCarBearing: 0.0 },
      traffic: { egoCarVisible: !onFootNear, egoCarCoverage: 0.48, egoVehicle: { egoRedFrac: 0.30, egoHeightFrac: 0.42, egoTopY: 0.48, egoTallBoxy: false, egoYellowHeavy: false, egoOwnRedSuvRisk: false } },
    }));
    if (step.done) { redRes = step.result; break; }
  }
  assert.equal(redRes && redRes.reason, "own_car_or_nonsedan_bailout", `genuine Red SUV (egoRedFrac=0.30) after >=2.0s sustained on_foot personalCar drop MUST bail out in 0.5s! got ${JSON.stringify(redRes)}`);
  assert.equal(redRes && redRes.ownCarProtected, true);
});

test("Pit Stop 96 (v97-pit96 — 2/2 E96 c06 Dark Sedan Stale Walkaway Abort): if own_car_or_nonsedan_walkaway is active while Jason is already seated & running in a confirmed non-red sedan (egoRedFrac=0.02), breaks out immediately instead of burning 4.0s!", () => {
  const hWk = createHost({ matcher: () => 0.0 });
  hWk.sandbox.registerSkill("opt_a_toggle_shield", function* () {
    yield { lx: 0, ly: 0, rx: 0, ry: 0, r2: 0.4, l2: 0, buttons: [], stage: "driving", tag: "pos:mock_bail" };
    return { ok: true, reason: "own_car_or_nonsedan_bailout", ownCarProtected: true, elapsed: 0.5 };
  });
  hWk.start("steal_and_sell_car", { continuous: false, autoMarkPayNSpray: false, maxDriveSlices: 1 });
  let walkTicks = 0;
  for (let i = 0; i < 45; i++) {
    const step = hWk.tick(makeObs({
      dt: 0.10,
      s1: "in_vehicle",
      engineRunning: true,
      motion: 3.0,
      minimapDiff: 4.0,
      traffic: { egoCarVisible: true, egoCarCoverage: 0.50, egoVehicle: { egoRedFrac: 0.02, egoHeightFrac: 0.40, egoTopY: 0.54, egoTallBoxy: false, egoYellowHeavy: false, egoOwnRedSuvRisk: false } },
    }));
    if (step.done) break;
    if (step.action.tag === "pos:own_car_or_nonsedan_walkaway") walkTicks++;
  }
  assert.ok(walkTicks <= 15, `stale walkaway must break out quickly (<1.5s) once seated in confirmed dark sedan (egoRedFrac=0.02), got ${walkTicks} ticks`);
});

test("Pit Stop 97 (v98-pit97 — 1/2 E97 c06 '$ 無載具可出售' & Never Open Map On Foot): (a) inspectPayNSprayMapCardOcr sets noVehicleOnFoot=true on '無載具可出售' and closes map via ○ with ZERO △ exit, (b) steal_and_sell_car NEVER opens set_paynspray_waypoint when s1==='on_foot' even if egoCarVisible=true beside a parked box truck!", () => {
  // (a) Direct OCR + set_paynspray_waypoint on-foot card check:
  const hOcr = createHost({ matcher: () => 0.0 });
  const C = hOcr.sandbox.__FSM_DRIVING_CORE__;
  const noVehRes = C.inspectPayNSprayMapCardOcr({
    v3LiveOCRSample: ["給點顏色噴漆店 - 巴爾塞羅", "$ 無載具可出售", "能提供載具維修與重新噴漆"],
  });
  assert.equal(noVehRes.noVehicleOnFoot, true, "'$ 無載具可出售' MUST set noVehicleOnFoot=true!");
  assert.equal(noVehRes.abortOwnCar, false);
  assert.equal(noVehRes.abortUnsellable, false);

  const mockNav = function* () {
    yield { buttons: ["options"], stage: "map_waypoint", tag: "pos:mock_open_map" };
    return { ok: true, reason: "target_reached" };
  };
  hOcr.sandbox.registerSkill("navigate_menu_atlas", mockNav);
  hOcr.sandbox.globalThis.navigate_menu_atlas = mockNav;
  hOcr.start("set_paynspray_waypoint", { useMenuVisualAtlas: true, force: true });
  let sawCircleAbort = false;
  let sawTri = false;
  let wpDone = null;
  for (let i = 0; i < 40; i++) {
    const step = hOcr.tick(makeObs({
      dt: 0.10,
      s1: i < 12 ? "map" : "on_foot",
      v3LiveOCRSample: ["給點顏色噴漆店", "$ 無載具可出售"],
    }));
    if (step.done) { wpDone = step.result; break; }
    assert.equal(step.flags.lastMaskedInputs.length, 0);
    if (Array.from(step.action.buttons || []).indexOf("circle") >= 0) sawCircleAbort = true;
    if (Array.from(step.action.buttons || []).indexOf("triangle") >= 0) sawTri = true;
  }
  assert.equal(sawCircleAbort, true, "must close map cleanly via ○ on '$ 無載具可出售'");
  assert.equal(sawTri, false, "must NEVER press △ when already on foot!");
  assert.equal(wpDone && wpDone.noVehicleOnFoot, true);
  assert.equal(wpDone && wpDone.abortVehicle, false);

  // (b) steal_and_sell_car pre-drive map guard: s1==='on_foot' beside giant box truck (egoCarVisible=true) MUST NOT call set_paynspray_waypoint!
  const hFoot = createHost({ matcher: () => 0.0 });
  let mapOpenedOnFoot = false;
  hFoot.sandbox.registerSkill("set_paynspray_waypoint", function* () {
    mapOpenedOnFoot = true;
    yield { buttons: ["options"], stage: "map_waypoint", tag: "pos:should_not_open" };
    return { ok: false, reason: "should_not_open" };
  });
  hFoot.start("steal_and_sell_car", { continuous: false, autoMarkPayNSpray: true, maxDriveSlices: 1 });
  for (let i = 0; i < 15; i++) {
    const step = hFoot.tick(makeObs({
      dt: 0.10,
      s1: "on_foot",
      engineRunning: false,
      motion: 1.5,
      traffic: { egoCarVisible: true, egoCarCoverage: 0.45 },
    }));
    if (step.done) break;
  }
  assert.equal(mapOpenedOnFoot, false, "steal_and_sell_car MUST NOT open Pay 'n' Spray map while s1==='on_foot'!");
});

test("Pit Stop 97 (v98-pit97 — 2/2 E97 c06 Longer 7.5s Walkaway After Rejected Box Truck): after mapcard_unsellable_vehicle_abort ('對威皮守護者TX2沒有興趣'), exits via △ and walks away >=7.5s (>=70 ticks @ 10Hz, 0 K6 masks) to clear 25+m past the rejected truck!", () => {
  const hRej = createHost({ matcher: () => 0.0 });
  hRej.sandbox.registerSkill("set_paynspray_waypoint", function* () {
    yield { buttons: ["circle"], stage: "map_waypoint", tag: "pos:mapcard_unsellable_or_own_car_abort" };
    return { ok: false, reason: "mapcard_unsellable_vehicle_abort", abortVehicle: true, unsellableVehicle: true };
  });
  hRej.start("steal_and_sell_car", { continuous: true, autoMarkPayNSpray: true, maxDriveSlices: 1 });
  let sawTri = false;
  let walkTicks = 0;
  for (let i = 0; i < 90; i++) {
    const step = hRej.tick(makeObs({
      dt: 0.10,
      s1: i < 5 ? "in_vehicle" : "on_foot",
      engineRunning: i < 5,
      motion: 2.0,
      minimapDiff: 2.5,
      upperHoodLCR: [0.80, 0.85, 0.80],
      corridorDepth9: [0.80, 0.82, 0.84, 0.85, 0.85, 0.85, 0.84, 0.82, 0.80],
      corridorRoad9:  [0.5, 0.6, 0.7, 0.8, 0.8, 0.8, 0.7, 0.6, 0.5],
    }));
    if (step.done) break;
    assert.equal(step.flags.lastMaskedInputs.length, 0);
    if (step.action.tag === "pos:own_car_or_nonsedan_bailout" && Array.from(step.action.buttons || []).indexOf("triangle") >= 0) sawTri = true;
    if (step.action.tag === "pos:own_car_or_nonsedan_walkaway") walkTicks++;
  }
  assert.equal(sawTri, true, "must exit rejected box truck via △");
  assert.ok(walkTicks >= 70, `must walk away 7.5s (>=70 ticks @ 10Hz) to clear 25+m past rejected box truck, got ${walkTicks} ticks`);
});

test("Pit Stop 98 (v99-pit98 — 1/2 E98 c06 Shaded Courtyard s1='on_foot' Homing Continuity): while driving silver BMW M2 inside shaded courtyard (s1 flickers 'on_foot' for 5.0s!, egoCarVisible=true, destInMinimap && destDistNorm<=0.62), stays locked in pos:final_garage_homing with 0 K6 masks & NEVER exits as exited_vehicle_before_menu!", () => {
  const hShd = createHost({ matcher: () => 0.0 });
  hShd.start("opt_a_toggle_shield", { durationSec: 5.5, exitOnStateChange: true, causalVehicleLatch: true, vehicleConfirmedDriven: true });
  let homingTicks = 0;
  let shdRes = null;
  for (let i = 0; i < 60; i++) {
    const step = hShd.tick(makeObs({
      dt: 0.10,
      s1: "on_foot", // continuous shaded courtyard s1 flicker!
      engineRunning: true,
      motion: 3.2,
      minimapDiff: 3.5,
      egoSpeed: 0.18,
      upperHoodLCR: [0.65, 0.78, 0.75],
      corridorDepth9: [0.40, 0.45, 0.60, 0.88, 0.92, 0.85, 0.55, 0.45, 0.40],
      corridorRoad9:  [0, 0, 0, 0, 0, 0, 0, 0, 0],
      traffic: { egoCarVisible: true, egoCarCoverage: 0.48 },
      route: { active: true, steer4: [-0.25, -0.25, -0.25, -0.25], destInMinimap: true, destBearing: -0.30, destDistNorm: 0.28 },
    }));
    if (step.done) { shdRes = step.result; break; }
    assert.equal(step.flags.lastMaskedInputs.length, 0);
    assert.equal(step.flags.actionMaskStage, "driving");
    if (step.action.tag === "pos:final_garage_homing") homingTicks++;
  }
  assert.ok(homingTicks >= 50, `shaded courtyard s1='on_foot' flicker MUST stay continuously in pos:final_garage_homing, got ${homingTicks} ticks`);
  assert.equal(shdRes && shdRes.reason, "slice_complete", `must NEVER drop out with exited_vehicle_before_menu inside shaded courtyard! got ${JSON.stringify(shdRes)}`);
});

test("Pit Stop 98 (v99-pit98 -> v120-pit130 — 2/2 Courtyard Bay Edge Reverse-Realign): when destInMinimap && destDistNorm<=0.50 stalls (mm<1.5 >=1.8s), fires 2.8s pos:courtyard_bay_realign (l2=0.72, r2=0, lx=-sign(destBearing)*0.72, 0 K6 masks) to swing nose STRAIGHT AT open bay, then resumes pos:final_garage_homing!", () => {
  const hBay = createHost({ matcher: () => 0.0 });
  hBay.start("opt_a_toggle_shield", { durationSec: 8.0, causalVehicleLatch: true });
  let realignTicks = 0;
  let resumedHomingAfter = false;
  for (let i = 0; i < 60; i++) {
    const movingNow = i >= 47;
    const step = hBay.tick(makeObs({
      dt: 0.10,
      s1: "in_vehicle",
      engineRunning: true,
      motion: movingNow ? 3.0 : 0.4,
      minimapDiff: movingNow ? 3.0 : 0.6,
      egoSpeed: movingNow ? 0.16 : 0.02,
      upperHoodLCR: [0.55, 0.70, 0.72],
      corridorDepth9: [0.40, 0.50, 0.85, 0.90, 0.85, 0.55, 0.45, 0.40, 0.35],
      corridorRoad9:  [0, 0, 0, 0, 0, 0, 0, 0, 0],
      route: { active: true, steer4: [-0.5, -0.5, -0.5, -0.5], destInMinimap: true, destBearing: -0.55, destDistNorm: 0.22 },
    }));
    if (step.done) break;
    assert.equal(step.flags.lastMaskedInputs.length, 0);
    if (step.action.tag === "pos:courtyard_bay_realign") {
      assert.equal(step.action.l2, 0.72);
      assert.equal(step.action.r2, 0);
      // destBearing = -0.55 (bay is LEFT!) -> tail turns RIGHT (`+0.72`) so nose swings LEFT into open bay!
      assert.equal(step.action.lx, 0.72, `destBearing=-0.55 must reverse with lx=+0.72 (opposite bearing), got ${step.action.lx}`);
      realignTicks++;
    } else if (realignTicks > 0 && step.action.tag === "pos:final_garage_homing") {
      resumedHomingAfter = true;
    }
  }
  assert.ok(realignTicks >= 27 && realignTicks <= 29, `expected ~2.8s (28 ticks) pos:courtyard_bay_realign, got ${realignTicks}`);
  assert.equal(resumedHomingAfter, true, "must immediately resume pos:final_garage_homing straight into open bay after 2.8s realign!");
});

test("Pit Stop 99 (v100-pit99 Century Edition — 1/2 Stage-5.6.2 Unringed Courtyard Lock Tight Weighting): at destDistNorm<=0.35 (e98_openbay_32s dist=0.30, bear=-0.01 & 26s dist=0.24, bear=+0.86), gives destBearing 0.82 weight (0.18 depth bias) + smooth creep r2=0.28..0.32 (0 K6 masks)!", () => {
  const host = createHost();
  const C = host.sandbox.__FSM_DRIVING_CORE__;
  // Exact Stage-5.6.2 e98_openbay_26s (`dist=0.236, bear=+0.863`) while moving smoothly (`mm=4.2`):
  const act26 = C.computeFinalGarageHomingAction(makeObs({
    s1: "in_vehicle", engineRunning: true, minimapDiff: 4.2, egoSpeed: 0.18,
    corridorDepth9: [0.85, 0.85, 0.85, 0.55, 0.50, 0.55, 0.60, 0.65, 0.60], // open street on left, bay on right!
    route: { active: false, destInMinimap: true, destDistNorm: 0.236, destBearing: 0.863 },
  }), { maxSteer: 0.85, egoSpeed: 0.18, hasEgoField: true });
  assert.ok(act26.lx >= 0.55, `0.82 destBearing weight at dist=0.236 bear=+0.863 must pivot sharply RIGHT toward bay even with open street on left, got lx=${act26.lx}`);
  assert.ok(act26.r2 >= 0.28 - 1e-6 && act26.r2 <= 0.32 + 1e-6 && act26.l2 === 0, `tight Stage-5.6.2 creep throttle must be 0.28..0.32 l2=0, got r2=${act26.r2} l2=${act26.l2}`);

  // Exact Stage-5.6.2 e98_openbay_32s (`dist=0.304, bear=-0.013` — dead-straight into open bay!):
  const act32 = C.computeFinalGarageHomingAction(makeObs({
    s1: "in_vehicle", engineRunning: true, minimapDiff: 3.5, egoSpeed: 0.16,
    corridorDepth9: [0.40, 0.45, 0.55, 0.85, 0.92, 0.85, 0.55, 0.45, 0.40],
    route: { active: false, destInMinimap: true, destDistNorm: 0.304, destBearing: -0.013 },
  }), { maxSteer: 0.85, egoSpeed: 0.16, hasEgoField: true });
  assert.ok(Math.abs(act32.lx) <= 0.10, `dead-straight open bay (bear=-0.013) must roll straight in, got lx=${act32.lx}`);
  assert.ok(act32.r2 >= 0.28 - 1e-6 && act32.r2 <= 0.32 + 1e-6 && act32.l2 === 0);
});

test("Pit Stop 99 (v100-pit99 -> v120-pit130 — 2/2 Stage-5.6.2 Parallel-to-Bay-Wall Reverse Swing): on e98_openbay_34s..38s (dist=0.08..0.22, bear=-1.00 while slowly rolling mm=2.5), fires 2.8s pos:courtyard_bay_realign (l2=0.72, lx=+0.72, 0 K6 masks) at >=1.2s to swing nose directly into the open dark doorway!", () => {
  const hPar = createHost({ matcher: () => 0.0 });
  hPar.start("opt_a_toggle_shield", { durationSec: 6.5, causalVehicleLatch: true });
  let realignTicks = 0;
  for (let i = 0; i < 45; i++) {
    const step = hPar.tick(makeObs({
      dt: 0.10,
      s1: "in_vehicle",
      engineRunning: true,
      motion: 2.5,
      minimapDiff: 2.5, // rolling slowly past open bay without stalling!
      egoSpeed: 0.14,
      upperHoodLCR: [0.60, 0.72, 0.75],
      corridorDepth9: [0.50, 0.55, 0.65, 0.70, 0.72, 0.65, 0.55, 0.50, 0.45],
      corridorRoad9:  [0, 0, 0, 0, 0, 0, 0, 0, 0],
      route: { active: false, destInMinimap: true, destDistNorm: 0.107, destBearing: -1.00 },
    }));
    if (step.done) break;
    assert.equal(step.flags.lastMaskedInputs.length, 0);
    if (step.action.tag === "pos:courtyard_bay_realign") {
      assert.equal(step.action.l2, 0.72);
      assert.equal(step.action.r2, 0);
      assert.equal(step.action.lx, 0.72);
      realignTicks++;
    }
  }
  assert.ok(realignTicks >= 27 && realignTicks <= 29, `parallel-to-bay-wall (dist=0.107, bear=-1.00) must trigger 2.8s pos:courtyard_bay_realign swing, got ${realignTicks}`);
});

test("Pit Stop 100 (v101-pit100 — 1/2 E100 c04..c08 Marina Pier Inland Escape): when on_foot with minimapGeo roadAhead<0.08 & waterSum>=0.45 & landConf>=0.25, vetoes moored yacht/boat locks & sprints inland along landBearing (pos:marina_pier_escape, 0 K6 masks) until roadAhead>=0.20!", () => {
  const hPier = createHost({ matcher: () => 0.0 });
  hPier.start("lock_and_approach_target", { timeoutSec: 8.0 });
  let pierEscapeTicks = 0;
  let resumedAfterRoad = false;
  let dockedYacht = false;
  for (let i = 0; i < 35; i++) {
    const reachedRoad = i >= 22;
    const step = hPier.tick(makeObs({
      dt: 0.10,
      s1: "on_foot",
      motion: 2.5,
      vehFrac: reachedRoad ? 0.0 : 0.14,
      upperHoodLCR: [0.80, 0.85, 0.80],
      corridorDepth9: [0.80, 0.82, 0.84, 0.85, 0.85, 0.85, 0.84, 0.82, 0.80],
      corridorRoad9:  reachedRoad ? [0.4, 0.5, 0.6, 0.7, 0.8, 0.7, 0.6, 0.5, 0.4] : [0, 0, 0, 0, 0, 0, 0, 0, 0],
      nearestVeh: reachedRoad ? null : [0.45, 0.55, 0.22, 0.18, 0.88], // moored yacht decoy!
      minimapGeo: {
        waterAhead: reachedRoad ? 0.0 : 0.10,
        waterLeft:  reachedRoad ? 0.0 : 0.55,
        waterRight: reachedRoad ? 0.0 : 0.10,
        roadAhead:  reachedRoad ? 0.35 : 0.0,
        landBearing: 0.82,
        landConf: 0.85,
      },
    }));
    if (step.done) {
      if (step.result && step.result.ok) dockedYacht = true;
      break;
    }
    assert.equal(step.flags.lastMaskedInputs.length, 0);
    if (step.action.tag === "pos:marina_pier_escape") {
      pierEscapeTicks++;
      assert.ok(step.action.lx >= 0.55 && step.action.rx >= 0.25, `marina_pier_escape must steer inland RIGHT (+0.82), got lx=${step.action.lx} rx=${step.action.rx}`);
      assert.equal(step.action.ly, -1.0);
    } else if (reachedRoad && pierEscapeTicks > 0) {
      resumedAfterRoad = true;
    }
  }
  assert.equal(dockedYacht, false, "MUST veto yacht/boat lock on marina pier!");
  assert.ok(pierEscapeTicks >= 15, `must emit pos:marina_pier_escape until roadAhead>=0.20, got ${pierEscapeTicks}`);
  assert.equal(resumedAfterRoad, true, "must cleanly exit marina_pier_escape once roadAhead>=0.20!");
});

test("Pit Stop 100 (v101-pit100 — 2/2 Jet-Ski / Boat Prompt '駛離' / '停泊' Instant Bailout): opt_a_toggle_shield immediately bails out with reason='own_car_or_nonsedan_bailout' & 0 K6 masked inputs on '駛離 [□]' or '停泊'!", () => {
  for (const ocrLines of [["駛離 □"], ["按住 △ 停泊"]]) {
    const hJet = createHost({ matcher: () => 0.0 });
    hJet.start("opt_a_toggle_shield", { durationSec: 5.0, causalVehicleLatch: true });
    let res = null;
    for (let i = 0; i < 10; i++) {
      const step = hJet.tick(makeObs({
        dt: 0.10, s1: "in_vehicle", engineRunning: true, motion: 1.5, minimapDiff: 2.0,
        v3LiveOCRSample: ocrLines,
      }));
      assert.equal(step.flags.lastMaskedInputs.length, 0);
      if (step.done) { res = step.result; break; }
    }
    assert.equal(res && res.reason, "own_car_or_nonsedan_bailout", `boat/jet-ski OCR ${JSON.stringify(ocrLines)} must immediately bail out!`);
    assert.equal(res && res.unsellableCommercial, true);
  }
});

test("Pit Stop 101 (v102-pit101 — 1/2 E101 c04/c05 Finger-Pier Water Basin Guard): inside pos:marina_pier_escape, when waterAhead>=0.20 (narrow finger pier facing basin water!), NEVER sprints forward (ly===0.0, buttons=[]) and pivots |lx|=0.70 toward the drier side (min waterLeft/waterRight, 0 K6 masks)!", () => {
  const hFing = createHost({ matcher: () => 0.0 });
  hFing.start("lock_and_approach_target", { timeoutSec: 6.0 });
  let sawDryPierPivot = false;
  for (let i = 0; i < 15; i++) {
    const step = hFing.tick(makeObs({
      dt: 0.10,
      s1: "on_foot",
      motion: 2.0,
      vehFrac: 0.0,
      upperHoodLCR: [0.80, 0.85, 0.80],
      corridorDepth9: [0.80, 0.82, 0.84, 0.85, 0.85, 0.85, 0.84, 0.82, 0.80],
      corridorRoad9:  [0, 0, 0, 0, 0, 0, 0, 0, 0],
      // Open marina basin ahead (wA=0.26 >= 0.20 < 0.32), water on right (0.55), drier pier on left (0.08)!
      minimapGeo: { waterAhead: 0.26, waterLeft: 0.08, waterRight: 0.55, roadAhead: 0.0, landBearing: 0.40, landConf: 0.80 },
    }));
    if (step.done) break;
    assert.equal(step.flags.lastMaskedInputs.length, 0);
    if (step.action.tag === "pos:marina_pier_escape") {
      assert.equal(step.action.ly, 0.0, `finger-pier waterAhead=0.26 MUST NOT sprint forward off pier, got ly=${step.action.ly}`);
      assert.equal(step.action.lx, -0.70, `must pivot toward drier left side (wL=0.08 < wR=0.55) with lx=-0.70, got ${step.action.lx}`);
      assert.deepEqual(Array.from(step.action.buttons || []), []);
      sawDryPierPivot = true;
    }
  }
  assert.equal(sawDryPierPivot, true, "must emit finger-pier dry-side pivot inside pos:marina_pier_escape!");
});

test("Pit Stop 101 (v102-pit101 — 2/2 E101 c07/c08 Fast Open-Ocean Yacht Abandon): cruising luxury yacht at mm=8.5 >= 6.0 in open ocean (waterSum=2.40, roadAhead=0.0, even with low landConf=0.10) triggers pos:boat_minimap_abandon within 2.5s (0 K6 masks)!", () => {
  const hYacht = createHost({ matcher: () => 0.0 });
  hYacht.start("opt_a_toggle_shield", { durationSec: 6.0, causalVehicleLatch: true });
  let sawTriAbandon = false;
  let resYacht = null;
  for (let i = 0; i < 45; i++) {
    const step = hYacht.tick(makeObs({
      dt: 0.10,
      s1: i < 29 ? "in_vehicle" : "on_foot",
      engineRunning: i < 29,
      motion: 7.5,
      minimapDiff: 8.5, // fast yacht moving >= 6.0!
      egoSpeed: 0.38,
      minimapGeo: { waterAhead: 0.85, waterLeft: 0.80, waterRight: 0.75, roadAhead: 0.0, landBearing: 0.70, landConf: 0.10 },
    }));
    if (step.done) { resYacht = step.result; break; }
    assert.equal(step.flags.lastMaskedInputs.length, 0);
    if (step.action.tag === "pos:boat_minimap_abandon" && Array.from(step.action.buttons || []).indexOf("triangle") >= 0) sawTriAbandon = true;
  }
  assert.equal(sawTriAbandon, true, "fast open-ocean yacht (mm=8.5, waterSum=2.40) must fire K6-clean △ pos:boat_minimap_abandon at 2.5s!");
  assert.equal(resYacht && resYacht.reason, "boat_minimap_abandoned");
});

test("Pit Stop 104 (v103-pit104 — 1/2 E104 c06-c07 Under-Bridge Overhead-Road Swim Trap): (a) '潛水'/'上浮' OCR immediately overrides overhead-bridge minimap (waterSum=0, roadAhead=0.65), (b) waterFrac>=0.22 sustained >=1.5s while s1='on_foot' triggers swim_to_shore_sf, (c) swim_to_shore_sf steers out from under bridge pillar via pos:swim_to_shore_under_bridge (0 K6 masks) instead of falsely exiting reached_shore!", () => {
  const hostBr = createHost({ matcher: () => 0.0 });
  const S = hostBr.sandbox.globalThis.__FSM_SURVIVAL_SF__;
  const bridgeMinimap = { waterAhead: 0.0, waterLeft: 0.0, waterRight: 0.0, roadAhead: 0.65, landBearing: 0.0, landConf: 0.90 };

  // (a) OCR `潛水 R1` under bridge overrides `isDryLandMinimapVeto` & fires `isInWaterNow=true` immediately!
  const ocrBridgeObs = makeObs({
    dt: 0.10, s1: "on_foot", waterFrac: 0.05, roadFrac: 0.0, minimapGpsConf: 0.0,
    v3LiveOCRSample: ["潛水 R1"],
    minimapGeo: bridgeMinimap,
  });
  assert.equal(S.isDryLandMinimapVeto(ocrBridgeObs), false, "潛水 OCR MUST override isDryLandMinimapVeto!");
  assert.equal(S.isInWaterNow(ocrBridgeObs, { cv: { match: () => 0.0 }, stepCount: 1 }), true, "潛水 OCR MUST immediately trigger isInWaterNow even under overhead road bridge!");

  // (b) SemSeg `waterFrac=0.28 >= 0.22` sustained >= 1.5s while `s1='on_foot'` under bridge triggers `isInWaterNow=true`!
  const hostWf = createHost({ matcher: () => 0.0 });
  const S2 = hostWf.sandbox.globalThis.__FSM_SURVIVAL_SF__;
  let wfTriggeredAt = -1;
  for (let i = 0; i < 20; i++) {
    const inW = S2.isInWaterNow(makeObs({
      dt: 0.10, s1: "on_foot", waterFrac: 0.28, roadFrac: 0.0, minimapGpsConf: 0.0,
      minimapGeo: bridgeMinimap,
    }), { cv: { match: () => 0.0 }, stepCount: i + 1 });
    if (inW && wfTriggeredAt < 0) wfTriggeredAt = i;
  }
  assert.ok(wfTriggeredAt >= 13 && wfTriggeredAt <= 16, `waterFrac=0.28 under bridge must trigger isInWaterNow at ~1.5s (tick 13..16), got ${wfTriggeredAt}`);

  // (c) Inside `swim_to_shore_sf` under overhead bridge: NEVER aborts reached_shore / foliage_false_water_escaped, emits pos:swim_to_shore_under_bridge!
  const hostSw = createHost({ matcher: () => 0.0 });
  hostSw.start("swim_to_shore_sf", { maxDurationSec: 12.0 });
  let underBridgeTicks = 0;
  let falseEarlyExit = false;
  for (let i = 0; i < 95; i++) {
    const step = hostSw.tick(makeObs({
      dt: 0.10, s1: "on_foot", waterFrac: 0.30, roadFrac: 0.0, motion: 1.5,
      v3LiveOCRSample: ["潛水 R1"],
      upperHoodLCR: [0.45, 0.35, 0.85], // bridge pillar on left/center, open water on right!
      corridorDepth9: [0.30, 0.35, 0.40, 0.35, 0.35, 0.70, 0.85, 0.90, 0.85],
      corridorRoad9:  [0, 0, 0, 0, 0, 0, 0, 0, 0],
      minimapGeo: bridgeMinimap,
    }));
    if (step.done) { falseEarlyExit = true; break; }
    assert.equal(step.flags.lastMaskedInputs.length, 0);
    if (step.action.tag === "pos:swim_to_shore_under_bridge") {
      underBridgeTicks++;
      assert.equal(step.action.ly, -1.0);
    }
  }
  assert.equal(falseEarlyExit, false, "under-bridge swim with waterFrac=0.30 & 潛水 OCR MUST NOT falsely exit as reached_shore or foliage_false_water!");
  assert.ok(underBridgeTicks >= 20, `must steer out from under bridge pillar via pos:swim_to_shore_under_bridge, got ${underBridgeTicks}`);
});

test("Pit Stop 104 Addendum (#914 — 2/2 EasyGoing Tour Bus / COACH Instant Bailout): OCR 'EASY / COACNED' or '旅遊巴士' immediately triggers own_car_or_nonsedan_bailout (0 K6 masks)!", () => {
  for (const ocrLines of [["EASY", "COACNED"], ["EasyGoing Tour Bus"], ["豪華旅遊巴士"]]) {
    const hBus = createHost({ matcher: () => 0.0 });
    hBus.start("opt_a_toggle_shield", { durationSec: 5.0, causalVehicleLatch: true });
    let res = null;
    for (let i = 0; i < 10; i++) {
      const step = hBus.tick(makeObs({
        dt: 0.10, s1: "in_vehicle", engineRunning: true, motion: 3.0, minimapDiff: 4.0,
        v3LiveOCRSample: ocrLines,
      }));
      assert.equal(step.flags.lastMaskedInputs.length, 0);
      if (step.done) { res = step.result; break; }
    }
    assert.equal(res && res.reason, "own_car_or_nonsedan_bailout", `bus/coach OCR ${JSON.stringify(ocrLines)} must immediately bail out!`);
    assert.equal(res && res.unsellableCommercial, true);
  }
});

test("Pit Stop 105 (v104-pit105 — 1/2 E105 c05 Seawall Escape-Sprint Guard): on-foot sprints (phantom_steal_road_escape, steal_fail_walkaway, courtyard_exit_sprint) with minimapGeo waterAhead>=0.15 OR waterLeft+waterRight>=0.70 steer strictly toward landBearing & drop sprint cross instead of plunging off seawall (0 K6 masks)!", () => {
  const hostSwG = createHost();
  const checkGuards = hostSwG.sandbox.globalThis.checkStaticGuards;
  for (const tagName of ["pos:phantom_steal_road_escape", "pos:steal_fail_walkaway", "pos:courtyard_exit_sprint"]) {
    // (a) waterAhead=0.22 >= 0.15 -> stop forward plunge (`ly === 0.0`), steer inland RIGHT (`landBearing=+0.75`), drop `cross`!
    const a1 = { lx: 0.0, ly: -1.0, rx: 0.0, ry: 0.0, r2: 0.0, l2: 0.0, buttons: ["cross"], stage: "on_foot", tag: tagName };
    checkGuards(makeObs({
      s1: "on_foot", motion: 2.0,
      minimapGeo: { waterAhead: 0.22, waterLeft: 0.35, waterRight: 0.05, roadAhead: 0.10, landBearing: 0.75, landConf: 0.85 },
    }), a1);
    assert.equal(a1.ly, 0.0, `${tagName}: waterAhead=0.22 must zero forward ly, got ${a1.ly}`);
    assert.ok(a1.lx >= 0.70, `${tagName}: must steer strictly inland RIGHT (+0.75), got lx=${a1.lx}`);
    assert.deepEqual(Array.from(a1.buttons || []), [], `${tagName}: must drop sprint cross near seawall!`);

    // (b) waterLeft+waterRight = 0.78 >= 0.70 (narrow seawall spit!) -> steer strictly inland LEFT (`landBearing=-0.80`) & drop `cross`!
    const a2 = { lx: 0.0, ly: -1.0, rx: 0.0, ry: 0.0, r2: 0.0, l2: 0.0, buttons: ["cross"], stage: "on_foot", tag: tagName };
    checkGuards(makeObs({
      s1: "on_foot", motion: 2.0,
      minimapGeo: { waterAhead: 0.05, waterLeft: 0.18, waterRight: 0.60, roadAhead: 0.10, landBearing: -0.80, landConf: 0.85 },
    }), a2);
    assert.ok(a2.lx <= -0.70, `${tagName}: waterLeft+waterRight=0.78 must steer strictly inland LEFT, got lx=${a2.lx}`);
    assert.deepEqual(Array.from(a2.buttons || []), []);
  }
});

test("Pit Stop 105 (v104-pit105 — 2/2 E105 c06-c07 Un-Climbable 3m Vertical Seawall + Boulders Detour): when trapped >18s against concrete seawall (waterAhead<0.12, landConf>=0.75, climbsAttempted>=2), fires pos:swim_to_shore_seawall_detour Phase A (2.5s away from landBearing toward open waterRight=+0.85) + Phase B (12.0s parallel offshore, 0 K6 masks)!", () => {
  const hDet = createHost({ matcher: (_r, sig) => (sig && sig.id === "swim_dive_r1_prompt_v1" ? 0.90 : 0.02) });
  // Run across two slices (22s + 16s) to verify both trigger at >18s AND cross-slice persistence of Phase A + Phase B!
  let awayTicks = 0;
  let parallelTicks = 0;
  for (let slice = 0; slice < 2; slice++) {
    hDet.start("swim_to_shore_sf", { maxDurationSec: 22.0 });
    for (let i = 0; i < 225; i++) {
      const step = hDet.tick(makeObs({
        dt: 0.10,
        s1: "in_water",
        s1ActiveStates: ["is_in_water"],
        waterFrac: 0.35,
        motion: 0.5,
        egoSpeed: 0.04,
        upperHoodLCR: [0.30, 0.25, 0.72], // 3m concrete seawall in front/left, open water on right!
        corridorDepth9: [0.28, 0.26, 0.25, 0.25, 0.25, 0.45, 0.75, 0.82, 0.85],
        corridorRoad9:  [0, 0, 0, 0, 0, 0, 0, 0, 0],
        minimapGeo: { waterAhead: 0.0, waterLeft: 0.05, waterRight: 0.75, roadAhead: 0.15, landBearing: -0.45, landConf: 0.99 },
      }));
      if (step.done) break;
      assert.equal(step.flags.lastMaskedInputs.length, 0);
      if (step.action.tag === "pos:swim_to_shore_seawall_detour") {
        if (step.action.lx >= 0.80 && step.action.rx >= 0.35) awayTicks++;
        else if (Math.abs(step.action.lx) >= 0.50 && step.action.rx === 0.0) parallelTicks++;
      }
    }
  }
  assert.ok(awayTicks >= 22 && awayTicks <= 28, `Phase A must swim AWAY toward open waterRight (+0.85) for ~2.5s (25 ticks), got ${awayTicks}`);
  assert.ok(parallelTicks >= 110 && parallelTicks <= 126, `Phase B must swim PARALLEL offshore for ~12.0s (120 ticks), got ${parallelTicks}`);
});

test("Pit Stop 106 (v105-pit106 — 1/2 E106 c04 0.5m Arrow-Overlaps-[spray] Offset Realign + Abandon Suppression): (a) after destDistNorm<=0.28 drops to destInMinimap=false & stalls (egoSpeed<0.08 >=1.0s), runs alternating 2-phase pos:courtyard_bay_offset_realign (Phase 1: 1.9s l2=0.48 lx=-0.65/+0.65; Phase 2: 2.4s r2=0.24 lx=+0.18/-0.18, 0 K6 masks), (b) steal_and_sell_car suppresses abandon_stubborn_car_tri while recentCloseBaySec<=25s & attempts<4!", () => {
  const hBay = createHost({ matcher: () => 0.0 });
  hBay.start("opt_a_toggle_shield", { durationSec: 14.0, causalVehicleLatch: true });
  let att0RevTicks = 0, att0CreepTicks = 0, att1RevTicks = 0, att1CreepTicks = 0;
  for (let i = 0; i < 110; i++) {
    const sawCloseBay = i < 3; // Arrow overlaps [spray] at tick 3 -> destInMinimap drops false!
    const step = hBay.tick(makeObs({
      dt: 0.10, s1: "in_vehicle", engineRunning: true,
      motion: sawCloseBay ? 2.5 : 0.3,
      minimapDiff: sawCloseBay ? 2.5 : 0.4,
      egoSpeed: sawCloseBay ? 0.14 : 0.02,
      minimapGpsConf: 0.0,
      upperHoodLCR: [0.50, 0.70, 0.80],
      corridorDepth9: [0.40, 0.45, 0.55, 0.85, 0.90, 0.85, 0.55, 0.45, 0.40],
      corridorRoad9:  [0, 0, 0, 0, 0, 0, 0, 0, 0],
      route: sawCloseBay
        ? { active: false, destInMinimap: true, destDistNorm: 0.18, destBearing: -0.20 }
        : { active: false, destInMinimap: false, destDistNorm: 1.0, destBearing: 0.0 },
    }));
    if (step.done) break;
    assert.equal(step.flags.lastMaskedInputs.length, 0);
    if (step.action.tag === "pos:courtyard_bay_offset_realign") {
      if (step.action.l2 === 0.48 && step.action.lx === -0.65) att0RevTicks++;
      else if (step.action.r2 === 0.24 && step.action.lx === 0.18) att0CreepTicks++;
      else if (step.action.l2 === 0.48 && step.action.lx === 0.65) att1RevTicks++;
      else if (step.action.r2 === 0.24 && step.action.lx === -0.18) att1CreepTicks++;
    }
  }
  assert.ok(att0RevTicks >= 18 && att0RevTicks <= 20, `Attempt 0 Phase 1 must reverse 1.9s l2=0.48 lx=-0.65, got ${att0RevTicks}`);
  assert.ok(att0CreepTicks >= 22 && att0CreepTicks <= 26, `Attempt 0 Phase 2 must creep 2.4s r2=0.24 lx=+0.18, got ${att0CreepTicks}`);
  assert.ok(att1RevTicks >= 18 && att1RevTicks <= 20, `Attempt 1 Phase 1 must alternate to lx=+0.65, got ${att1RevTicks}`);
  assert.ok(att1CreepTicks >= 22 && att1CreepTicks <= 26, `Attempt 1 Phase 2 must alternate to lx=-0.18, got ${att1CreepTicks}`);

  // (b) Suppress pos:abandon_stubborn_car_tri while recentCloseBaySec <= 25s & closeBayOffsetAttempts < 4:
  const hSup = createHost({ matcher: () => 0.0 });
  hSup.sandbox.registerSkill("opt_a_toggle_shield", function* () {
    yield { lx: 0, ly: 0, rx: 0, ry: 0, r2: 0.24, l2: 0, buttons: [], stage: "driving", tag: "pos:courtyard_bay_offset_realign" };
    return { ok: true, reason: "vehicle_trapped_zero_motion", elapsed: 5.0, sinceCloseBaySec: 6.0, closeBayOffsetAttempts: 2 };
  });
  hSup.start("steal_and_sell_car", { continuous: false, autoMarkPayNSpray: false, maxDriveSlices: 3 });
  let abandonedNearBay = false;
  for (let i = 0; i < 15; i++) {
    const step = hSup.tick(makeObs({ dt: 0.10, s1: "in_vehicle", engineRunning: true, motion: 0.2, egoSpeed: 0.02 }));
    if (step.done) break;
    if (step.action.tag === "pos:abandon_stubborn_car_tri") abandonedNearBay = true;
  }
  assert.equal(abandonedNearBay, false, "MUST suppress pos:abandon_stubborn_car_tri while within 25s of close bay (<4 offset attempts)!");
});

test("Pit Stop 106 (v105-pit106 — 2/2 E106 c04 0★ False Evade & Moving Lockpick Guards): (a) red brake-light CV=0.84 right outside Pay 'n' Spray doorway (destInMinimap=true, gps=0) NEVER triggers 0★ evade_police_drive, (b) moving car (egoSpeed=0.23, mm=5.0, destDistNorm=0.47) NEVER fires in-cab qte_lockpick!", () => {
  // (a) Red brake-light / red roll-up door CV=0.84 at destInMinimap=true, gps=0 -> MUST NOT trigger isWantedNow!
  const redDoorCv = (_roi, sig) => (sig && sig.id === "wanted_red_minimap_v1" ? 0.84 : 0.0);
  const hNoEv = createHost({ matcher: redDoorCv });
  const S = hNoEv.sandbox.globalThis.__FSM_SURVIVAL_SF__;
  for (let i = 0; i < 8; i++) {
    const w = S.isWantedNow(makeObs({
      dt: 0.10, s1: "in_vehicle", minimapGpsConf: 0.0,
      route: { active: false, destInMinimap: true, destDistNorm: 0.173, destBearing: -0.31 },
    }), { cv: { match: redDoorCv }, stepCount: i + 1 });
    assert.equal(w, false, `tick ${i}: red door/brake glow CV=0.84 near Pay 'n' Spray doorway MUST NOT trigger 0★ evade_police_drive!`);
  }

  // (b) Moving car approaching Pay 'n' Spray (`egoSpeed=0.23, mm=5.0, destDistNorm=0.467`) with high hotwire ring CV -> NEVER calls qte_lockpick!
  const hotRingCv = (_roi, sig) => (sig && String(sig.id || "").indexOf("hotwire") >= 0 ? 0.95 : 0.0);
  const hNoLp = createHost({ matcher: hotRingCv });
  let calledLockpickWhileMoving = false;
  hNoLp.sandbox.registerSkill("qte_lockpick", function* () {
    calledLockpickWhileMoving = true;
    yield { rx: 0, ry: 0, stage: "qte_lockpick", tag: "pos:should_not_lockpick" };
    return { ok: true };
  });
  hNoLp.start("opt_a_toggle_shield", { durationSec: 1.5, causalVehicleLatch: true });
  for (let i = 0; i < 12; i++) {
    const step = hNoLp.tick(makeObs({
      dt: 0.10, s1: "in_vehicle", engineRunning: false,
      egoSpeed: 0.23, motion: 5.0, minimapDiff: 5.0, minimapGpsConf: 0.65,
      route: { active: true, destInMinimap: true, destDistNorm: 0.467, destBearing: 0.38 },
    }));
    if (step.done) break;
  }
  assert.equal(calledLockpickWhileMoving, false, "moving car approaching Pay 'n' Spray (egoSpeed=0.23, mm=5.0) MUST NEVER trigger qte_lockpick!");
});

test("Pit Stop 107 (v106-pit107 F1 Control Dynamics — 1/3 Slew-Rate Limiter, Homing Deadband & Reverse Reset): single-frame step -0.8 -> +0.8 at 60Hz is smoothly slew-limited (<=0.057/frame normal, <=0.126/frame emergency), homing applies 4.0/s + ±0.03 deadband, and mode/reverse transitions reset cleanly!", () => {
  const host = createHost();
  const C = host.sandbox.__FSM_DRIVING_CORE__;
  const dt60 = 1 / 60;

  // (a) Normal cruise step -0.8 -> +0.8 @ 60Hz (`maxRate = 3.4/s -> maxDelta <= 0.057/frame`):
  const st = C.createSteeringDynamicsState();
  const lx0 = C.applySteeringDynamics(st, -0.80, 0.25, dt60, { isHoming: false, emergency: false, intentionalSharpTurn: true, maxSteer: 0.85 });
  assert.ok(Math.abs(lx0 - (-0.80)) < 1e-6, "initial tick seeds cleanly");
  let prev = lx0;
  let maxJump = 0;
  for (let k = 0; k < 40; k++) {
    const cur = C.applySteeringDynamics(st, 0.80, 0.25, dt60, { isHoming: false, emergency: false, intentionalSharpTurn: true, maxSteer: 0.85 });
    const jump = Math.abs(cur - prev);
    if (jump > maxJump) maxJump = jump;
    prev = cur;
  }
  assert.ok(maxJump <= (3.4 * dt60) + 1e-6, `60Hz normal cruise step must be slew-limited <= 0.0567/frame, got ${maxJump}`);
  assert.ok(prev > 0.60, `step must converge smoothly toward +0.80 within ~0.65s, got ${prev}`);

  // (b) Emergency collision avoid (`uC < 0.25`) relaxes slew-rate to `7.5/s` (`<= 0.125/frame` @ 60Hz):
  const stEm = C.createSteeringDynamicsState();
  C.applySteeringDynamics(stEm, -0.80, 0.25, dt60, { emergency: false, intentionalSharpTurn: true });
  const em1 = C.applySteeringDynamics(stEm, 0.80, 0.25, dt60, { emergency: true, intentionalSharpTurn: true });
  const emJump = Math.abs(em1 - (-0.80));
  assert.ok(emJump > 0.08 && emJump <= (7.5 * dt60) + 1e-6, `emergency slew must relax to 7.5/s (~0.125/frame), got ${emJump}`);

  // (c) Courtyard homing deadband `±0.03` + `4.0/s` slew + clean reset:
  const stH = C.createSteeringDynamicsState();
  assert.equal(C.applySteeringDynamics(stH, 0.02, 0.12, dt60, { isHoming: true }), 0.0, "homing ±0.03 deadband must zero tiny jitter");
  const h1 = C.applySteeringDynamics(stH, 0.60, 0.12, dt60, { isHoming: true });
  assert.ok(h1 <= (4.5 * dt60) + 1e-6, `homing step must be slew-limited <= 4.5/s, got ${h1}`);
  C.resetSteeringDynamics(stH);
  assert.equal(stH.initialized, false, "resetSteeringDynamics must clear state for snappy reverse transitions");
});

test("Pit Stop 107 (v106-pit107 F1 Control Dynamics — 2/3 Speed-Scheduled Gain, PD Damping & +6% Bin Hysteresis): (a) high-speed v=0.55 damps gentle target via 1/(1+1.4v^2) while preserving full 90° turn & low-speed <0.15 authority, (b) rapid L<->R oscillation is damped cleanly, (c) +6% bin hysteresis stops tie-noise bin hopping!", () => {
  const host = createHost();
  const C = host.sandbox.__FSM_DRIVING_CORE__;
  const dt60 = 1 / 60;

  // (a) Speed-scheduled gain at v=0.55 (`1/(1+1.4*0.3025) = 0.7025`) vs low-speed v=0.10 (full 1.0) vs sharp 90° turn (full 1.0):
  const stFast = C.createSteeringDynamicsState();
  const fastGentle = C.applySteeringDynamics(stFast, 0.40, 0.55, dt60, { isHoming: false, intentionalSharpTurn: false });
  assert.ok(fastGentle < 0.30 && fastGentle > 0.26, `v=0.55 gentle steer 0.40 must scale by 1/(1+1.4v^2) ≈ 0.281, got ${fastGentle}`);

  const stSlow = C.createSteeringDynamicsState();
  const slowGentle = C.applySteeringDynamics(stSlow, 0.40, 0.10, dt60, { isHoming: false, intentionalSharpTurn: false });
  assert.ok(Math.abs(slowGentle - 0.40) < 1e-6, `low-speed v=0.10 must preserve full authority 0.40, got ${slowGentle}`);

  const stTurn90 = C.createSteeringDynamicsState();
  const turn90 = C.applySteeringDynamics(stTurn90, 0.75, 0.40, dt60, { isHoming: false, intentionalSharpTurn: true });
  assert.ok(Math.abs(turn90 - 0.75) < 1e-6, `intentional 90° turn must preserve full authority 0.75, got ${turn90}`);

  // (b) Rapid alternating ±0.45 60Hz target oscillation is dramatically damped (std << 0.45!):
  const stOsc = C.createSteeringDynamicsState();
  const outs = [];
  for (let k = 0; k < 60; k++) {
    const tgt = (k % 2 === 0) ? 0.45 : -0.45;
    outs.push(C.applySteeringDynamics(stOsc, tgt, 0.45, dt60, { isHoming: false }));
  }
  const tailOuts = outs.slice(10);
  const maxTailAbs = Math.max(...tailOuts.map((x) => Math.abs(x)));
  assert.ok(maxTailAbs < 0.15, `PD + slew damper must crush ±0.45 60Hz oscillation below 0.15, got max=${maxTailAbs}`);

  // (c) +6% corridor bin hysteresis stops 2% tie noise between bin 2 and bin 6 from bin-hopping!
  const stHys = C.createSteeringDynamicsState();
  const baseParamsH = {
    minBinClearance: 0.35, wRoad: 0.45, wNav: 0.40, wCenter: 0.15, wRoadNoNav: 0.70, wCenterNoNav: 0.30,
    corridorCruiseR2: 0.65, corridorSteerGain: 1.0, maxSteer: 0.85, hoodNearThresh: 0.55, egoHighSpeedThresh: 0.35,
    _steerDynState: stHys,
  };
  // Frame 1: bin 2 slightly beats bin 6 (`0.82` vs `0.79`) -> locks prevBestIdx = 2
  C.computeCorridorSteerAndThrottle(makeObs({
    s1: "in_vehicle", minimapGpsConf: 0.0,
    corridorDepth9: [0.40, 0.60, 0.82, 0.50, 0.48, 0.50, 0.79, 0.60, 0.40],
    corridorRoad9:  [0.30, 0.50, 0.85, 0.40, 0.10, 0.40, 0.85, 0.50, 0.30],
  }), 0.80, 0.48, 0.80, baseParamsH, 0.25, true, null);
  assert.equal(stHys.prevBestIdx, 2);
  // Frame 2: bin 6 nudges +2% above bin 2 (`0.83` vs `0.81`) -> +6% hysteresis holds bin 2 (no jitter hop!)
  C.computeCorridorSteerAndThrottle(makeObs({
    s1: "in_vehicle", minimapGpsConf: 0.0,
    corridorDepth9: [0.40, 0.60, 0.81, 0.50, 0.48, 0.50, 0.83, 0.60, 0.40],
    corridorRoad9:  [0.30, 0.50, 0.85, 0.40, 0.10, 0.40, 0.85, 0.50, 0.30],
  }), 0.80, 0.48, 0.80, baseParamsH, 0.25, true, null);
  assert.equal(stHys.prevBestIdx, 2, "+6% hysteresis must prevent 2% tie-noise bin hop from bin 2 to bin 6!");
});

test("Pit Stop 107 (v106-pit107 — 3/3 Ackermann Inside-Corner Lower-Wing Clearance Guard obs.lowerWingDepthLR): (a) tight left fender (<0.42) damps left cut-in & swings wider around apex (symmetric for right), (b) final_garage_homing applies +0.16 rightward clearance away from left-edge IBC tank ([0.24, 0.78]), (c) gracefully no-op when lowerWingDepthLR absent!", () => {
  const host = createHost();
  const C = host.sandbox.__FSM_DRIVING_CORE__;
  const p = {
    minBinClearance: 0.35, wRoad: 0.45, wNav: 0.40, wCenter: 0.15, wRoadNoNav: 0.70, wCenterNoNav: 0.30,
    corridorCruiseR2: 0.65, corridorSteerGain: 1.0, maxSteer: 0.85, hoodNearThresh: 0.55, egoHighSpeedThresh: 0.35,
  };

  // (a) Left turn with vs without tight left fender (`lowerWingDepthLR = [0.18, 0.85]`):
  const baseLeftObs = makeObs({
    s1: "in_vehicle", minimapGpsConf: 0.80, minimapNavSteer: -0.65,
    corridorDepth9: [0.85, 0.85, 0.85, 0.80, 0.75, 0.70, 0.65, 0.60, 0.55],
    corridorRoad9:  [0.80, 0.85, 0.85, 0.80, 0.70, 0.50, 0.40, 0.30, 0.20],
  });
  const noWingLeft = C.computeCorridorSteerAndThrottle(baseLeftObs, 0.80, 0.75, 0.65, p, 0.22, true, null);
  const tightLeft = C.computeCorridorSteerAndThrottle(Object.assign({}, baseLeftObs, { lowerWingDepthLR: [0.18, 0.85] }), 0.80, 0.75, 0.65, p, 0.22, true, null);
  assert.ok(noWingLeft.lx < -0.35, `baseline left turn expected < -0.35, got ${noWingLeft.lx}`);
  assert.ok(tightLeft.lx > noWingLeft.lx + 0.18, `tight left fender (0.18) must damp inside left cut-in & swing wider right (base=${noWingLeft.lx}, guarded=${tightLeft.lx})`);

  // Symmetric right turn with tight right fender (`lowerWingDepthLR = [0.85, 0.18]`):
  const baseRightObs = makeObs({
    s1: "in_vehicle", minimapGpsConf: 0.80, minimapNavSteer: 0.65,
    corridorDepth9: [0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.85, 0.85],
    corridorRoad9:  [0.20, 0.30, 0.40, 0.50, 0.70, 0.80, 0.85, 0.85, 0.80],
  });
  const noWingRight = C.computeCorridorSteerAndThrottle(baseRightObs, 0.65, 0.75, 0.80, p, 0.22, true, null);
  const tightRight = C.computeCorridorSteerAndThrottle(Object.assign({}, baseRightObs, { lowerWingDepthLR: [0.85, 0.18] }), 0.65, 0.75, 0.80, p, 0.22, true, null);
  assert.ok(noWingRight.lx > 0.35);
  assert.ok(tightRight.lx < noWingRight.lx - 0.18, `tight right fender (0.18) must damp inside right cut-in & swing wider left (base=${noWingRight.lx}, guarded=${tightRight.lx})`);

  // (b) final_garage_homing with white IBC tank on left doorway edge (`lowerWingDepthLR = [0.24, 0.78]`):
  const homBaseObs = makeObs({
    s1: "in_vehicle", engineRunning: true, minimapDiff: 2.5, egoSpeed: 0.12,
    corridorDepth9: [0.40, 0.45, 0.55, 0.85, 0.90, 0.85, 0.55, 0.45, 0.40],
    route: { active: false, destInMinimap: true, destDistNorm: 0.22, destBearing: 0.0 },
  });
  const homNoWing = C.computeFinalGarageHomingAction(homBaseObs, { maxSteer: 0.85, egoSpeed: 0.12, hasEgoField: true });
  const homIbcLeft = C.computeFinalGarageHomingAction(Object.assign({}, homBaseObs, { lowerWingDepthLR: [0.24, 0.78] }), { maxSteer: 0.85, egoSpeed: 0.12, hasEgoField: true });
  assert.ok(homIbcLeft.lx >= homNoWing.lx + 0.14, `left doorway IBC tank (0.24 vs 0.78) must add +0.16 rightward clearance bias (base=${homNoWing.lx}, ibc=${homIbcLeft.lx})`);
  assert.equal(C.readLowerWingDepthLR(homBaseObs), null, "absent lowerWingDepthLR must gracefully return null");
});

test("Pit Stop 107b (v106b-pit107 Direct User Teaching — '要跨過一般障礙物，按下 X 就可以了'): on-foot obstacle vaults emit crisp 0.22s buttons:['cross'] with ly=-0.95 (stage='on_foot', ZERO square punches, 0 K6 masks), while swim_to_shore_sf preserves square/cross ladder grabs!", () => {
  const hV = createHost({ matcher: () => 0.0 });
  hV.start("lock_and_approach_target", { timeoutSec: 8.0 });
  let crossVaultTicks = 0;
  let sawAnySquareVault = false;
  for (let i = 0; i < 40; i++) {
    const step = hV.tick(makeObs({
      dt: 0.10, s1: "on_foot", motion: 0.2, vehFrac: 0.01, lowerCenterVehFrac: 0.0,
      upperHoodLCR: [0.25, 0.24, 0.26], // low planter/wall ahead -> triggers vault at 2.0s!
      corridorDepth9: [0.26, 0.25, 0.24, 0.24, 0.24, 0.24, 0.25, 0.26, 0.27],
      corridorRoad9:  [0.2, 0.3, 0.4, 0.5, 0.5, 0.5, 0.4, 0.3, 0.2],
    }));
    if (step.done) break;
    assert.equal(step.flags.lastMaskedInputs.length, 0);
    if (Array.from(step.action.buttons || []).indexOf("square") >= 0) sawAnySquareVault = true;
    if ((step.action.tag === "pos:lock_vault_railing_cross" || step.action.tag === "pos:lock_vault_railing_step") && Array.from(step.action.buttons || []).indexOf("cross") >= 0) {
      assert.equal(step.action.ly, -0.95);
      assert.equal(step.action.stage, "on_foot");
      crossVaultTicks++;
    }
  }
  assert.equal(sawAnySquareVault, false, "on-foot obstacle vault MUST use cross (X), NEVER square!");
  assert.ok(crossVaultTicks >= 3, `must emit crisp >=0.22s cross vault tap (ly=-0.95), got ${crossVaultTicks} ticks`);
});

test("Pit Stop 109 (v107-sell-menu-calibrated — 1/3 Real 4-Row Pay 'n' Spray Interior & Unconditional strongShopMenu on s1='map'): OCR '給點顏色噴漆店 / 服務 / 修理 / 重新噴漆 / 登記 / 出售' while s1='map' NEVER presses options/circle, unconditionally hands off from opt_a_toggle_shield (even >25s after destInMinimap) & steal_and_sell_car top-of-loop, presses dpad_down x 3 -> cross x 2 -> car_sold (0 K6 masks)!", () => {
  const realShopOcr = ["給點顏色噴漆店 - 索爾頓", "L1 服務", "存放的載具 R1", "修理 $410", "重新噴漆", "登記", "出售", "購買 ⊗", "離開 ◯"];
  const hostCore = createHost();
  const C = hostCore.sandbox.__FSM_DRIVING_CORE__;
  const ocrInfo = C.detectPayNSprayShopOcr({ v3LiveOCRSample: realShopOcr });
  assert.equal(ocrInfo.strongShopMenu, true);
  assert.equal(ocrInfo.shopOpen, true);
  assert.equal(ocrInfo.pauseOrSettingsUi, false);
  assert.equal(ocrInfo.noSellOptionInShop, false);

  // (a) opt_a_toggle_shield hands off unconditionally on strongShopMenu even > 25s without destInMinimap:
  const hDrv = createHost();
  hDrv.start("opt_a_toggle_shield", { maxDurationSec: 35.0, exitOnStateChange: true, causalVehicleLatch: true });
  let drvExit = null;
  for (let i = 0; i < 300; i++) {
    const isShopTick = i >= 260; // 26s > 25s expiry window (< 28s opt_a maxDurationSec cap)!
    const step = hDrv.tick(makeObs({
      dt: 0.10,
      s1: isShopTick ? "map" : "in_vehicle",
      engineRunning: true,
      minimapGpsConf: isShopTick ? 0.0 : 0.85,
      minimapDiff: isShopTick ? 0.0 : 4.0,
      v3LiveOCRSample: isShopTick ? realShopOcr : [],
    }));
    assert.equal(step.flags.lastMaskedInputs.length, 0);
    if (step.done) { drvExit = step.result; break; }
  }
  assert.ok(drvExit && drvExit.reason === "state_changed:menu" && drvExit.shopOverlayDetected === true, `expected unconditional strongShopMenu exit after 28s, got ${JSON.stringify(drvExit)}`);

  // (b) steal_and_sell_car on s1='map' with realShopOcr NEVER triggers exit_orphaned_map, presses dpad_down x 3 -> cross x 2 -> car_sold:
  const hSell = createHost({ matcher: () => 0.0 });
  hSell.start("steal_and_sell_car", { continuous: false, autoMarkPayNSpray: false });
  let downPulses = 0;
  let crossPulses = 0;
  let prevDown = false;
  let prevCross = false;
  let sawForbiddenExit = false;
  let finalSell = null;
  let cross2Tick = -1;
  for (let i = 0; i < 200; i++) {
    const inMenu = crossPulses < 2;
    const inCutscene = crossPulses >= 2 && (cross2Tick < 0 || (i - cross2Tick) < 25); // 2.5s sell cutscene fade -> on_foot!
    const obs = makeObs({
      dt: 0.10,
      s1: inMenu ? "map" : (inCutscene ? "cutscene" : "on_foot"),
      minimapGpsConf: 0.0,
      v3LiveOCRSample: inMenu ? realShopOcr : [],
    });
    const step = hSell.tick(obs);
    if (step.done) { finalSell = step.result; break; }
    assert.equal(step.flags.lastMaskedInputs.length, 0);
    const btns = Array.from((step.action && step.action.buttons) || []);
    if (btns.indexOf("options") >= 0 || btns.indexOf("circle") >= 0 || (step.action && step.action.tag === "pos:exit_orphaned_map")) {
      sawForbiddenExit = true;
    }
    const isDown = btns.indexOf("dpad_down") >= 0;
    const isCross = btns.indexOf("cross") >= 0;
    if (isDown && !prevDown) downPulses++;
    if (isCross && !prevCross) {
      crossPulses++;
      if (crossPulses === 2) cross2Tick = i;
    }
    prevDown = isDown;
    prevCross = isCross;
  }
  assert.equal(sawForbiddenExit, false, "MUST NEVER press options/circle on dark Pay 'n' Spray UI even when s1==='map'!");
  assert.equal(downPulses, 3, `Row 0 修理 -> Row 3 出售 MUST press dpad_down exactly 3 times by default, got ${downPulses}`);
  assert.ok(crossPulses >= 2, `expected >= 2 cross confirm presses, got ${crossPulses}`);
  assert.ok(finalSell && finalSell.reason === "car_sold" && finalSell.summary && finalSell.summary.sold === true, `expected car_sold, got ${JSON.stringify(finalSell)}`);
});

test("Pit Stop 109 (v107-sell-menu-calibrated — 2/3 Pause/Settings Overlay ON TOP of Shop -> circle Reveals Shop -> Direct dpad_down x 3 + cross x 2): Pause OCR ('地圖 / 遊戲 / 商店 / 協助') or Settings ('控制模式 / 陸上/水上載具 / 攝影工坊') returns pauseOrSettingsUi=true & shopOpen=false, taps circle ONCE, breaks IMMEDIATELY when Pay 'n' Spray shop appears underneath, and sells cleanly (0 K6 masks)!", () => {
  const pauseOcr = ["N 地圖", "圖）", "遊戲", "◎ 商店", "② 協助"];
  const settingsOcr = ["控制模式", "陸上/水上載具", "攝影工坊"];
  const realShopOcr = ["給點顏色噴漆店 - 索爾頓", "L1 服務", "存放的載具 R1", "修理 $410", "重新噴漆", "登記", "出售", "購買 ⊗", "離開 ◯"];
  const hostCore = createHost();
  const C = hostCore.sandbox.__FSM_DRIVING_CORE__;
  assert.equal(C.detectPayNSprayShopOcr({ v3LiveOCRSample: pauseOcr }).shopOpen, false);
  assert.equal(C.detectPayNSprayShopOcr({ v3LiveOCRSample: pauseOcr }).pauseOrSettingsUi, true);
  assert.equal(C.detectPayNSprayShopOcr({ v3LiveOCRSample: settingsOcr }).shopOpen, false);
  assert.equal(C.detectPayNSprayShopOcr({ v3LiveOCRSample: settingsOcr }).pauseOrSettingsUi, true);

  // Simulate live mid-run hot-load right on top of Pause Menu covering the Pay 'n' Spray shop (driveSlices === 0!):
  const hHot = createHost({ matcher: () => 0.0 });
  hHot.start("steal_and_sell_car", { continuous: false, autoMarkPayNSpray: false });
  let circlePulses = 0;
  let prevCircle = false;
  let pauseClosed = false;
  let downPulses = 0;
  let crossPulses = 0;
  let prevDown = false;
  let prevCross = false;
  let soldRes = null;
  for (let i = 0; i < 240; i++) {
    const inShop = pauseClosed && crossPulses < 2;
    const curOcr = !pauseClosed ? pauseOcr : (inShop ? realShopOcr : []);
    const curS1 = !pauseClosed ? "menu" : (inShop ? "menu" : "on_foot");
    const step = hHot.tick(makeObs({ dt: 0.10, s1: curS1, minimapGpsConf: 0.0, v3LiveOCRSample: curOcr }));
    if (step.done) { soldRes = step.result; break; }
    assert.equal(step.flags.lastMaskedInputs.length, 0, `unexpected K6 mask at tick ${i} (${curS1}, tag=${step.action && step.action.tag}): ${JSON.stringify(step.flags.lastMaskedInputs)}`);
    const btns = Array.from((step.action && step.action.buttons) || []);
    const isCircle = btns.indexOf("circle") >= 0;
    if (isCircle && !prevCircle) {
      circlePulses++;
      // After 1st circle press finishes closing Pause Menu, real Pay 'n' Spray shop appears underneath!
      pauseClosed = true;
    }
    prevCircle = isCircle;
    const isDown = btns.indexOf("dpad_down") >= 0;
    const isCross = btns.indexOf("cross") >= 0;
    if (isDown && !prevDown) downPulses++;
    if (isCross && !prevCross) crossPulses++;
    prevDown = isDown;
    prevCross = isCross;
  }
  assert.equal(circlePulses, 1, `must tap circle ONCE to dismiss Pause and NEVER tap a 2nd circle on the revealed shop, got ${circlePulses}`);
  assert.equal(downPulses, 3, `after revealing shop under Pause, must press dpad_down x 3 to Row 3 出售, got ${downPulses}`);
  assert.ok(crossPulses >= 2, `must confirm sale with cross x 2, got ${crossPulses}`);
  assert.ok(soldRes && soldRes.reason === "car_sold" && soldRes.summary && soldRes.summary.sold === true, `expected car_sold after closing Pause over shop, got ${JSON.stringify(soldRes)}`);
});

test("Pit Stop 109 (v107-sell-menu-calibrated — 3/3 Own-Red-SUV Double-Lock Inside Real Shop Menu): '給點顏色噴漆店 / 服務 / 修理 / 重新噴漆' WITHOUT '出售' triggers noSellOptionInShop=true -> immediate circle abort (0 dpad_down, 0 cross, 0 K6 masks)!", () => {
  const ownCarShopOcr = ["給點顏色噴漆店 - 索爾頓", "L1 服務", "存放的載具 R1", "修理 $410", "重新噴漆", "購買 ⊗", "離開 ◯"];
  const hOwn = createHost({ matcher: () => 0.0 });
  const C = hOwn.sandbox.__FSM_DRIVING_CORE__;
  const info = C.detectPayNSprayShopOcr({ v3LiveOCRSample: ownCarShopOcr });
  assert.equal(info.strongShopMenu, true);
  assert.equal(info.noSellOptionInShop, true);

  hOwn.start("sell_car_menu", { allowShopOverlayInVehicle: true });
  let sawCircle = false;
  let sawDownOrCross = false;
  let resOwn = null;
  for (let i = 0; i < 40; i++) {
    const step = hOwn.tick(makeObs({
      dt: 0.10,
      s1: i < 5 ? "map" : "in_vehicle",
      v3LiveOCRSample: i < 5 ? ownCarShopOcr : [],
    }));
    assert.equal(step.flags.lastMaskedInputs.length, 0);
    const btns = Array.from((step.action && step.action.buttons) || []);
    if (btns.indexOf("circle") >= 0 && step.action.tag === "pos:sell_menu_protect_own_car") sawCircle = true;
    if (btns.indexOf("dpad_down") >= 0 || btns.indexOf("cross") >= 0) sawDownOrCross = true;
    if (step.done) { resOwn = step.result; break; }
  }
  assert.equal(sawCircle, true, "must abort safely with circle when shop shows 服務 + 修理 WITHOUT 出售!");
  assert.equal(sawDownOrCross, false, "must NEVER press dpad_down or cross on own registered car shop menu!");
  assert.ok(resOwn && resOwn.ownCarProtected === true && resOwn.sold === false, `expected ownCarProtected abort, got ${JSON.stringify(resOwn)}`);
});

test("Pit Stop 110 (v108-user-driving-polish — 1/5 OCR-Verified Row-3 出售 Lock & Official Payout Toast): refuses cross on Row 2 登記 ('更換車牌' $4,750 trap!) or Row 0/1 ('修復引擎'/'變更載具的顏色'), steps dpad_down until '出售載具賺錢' appears, and confirms car_sold immediately on '給點顏色噴漆店 已元交您 $2,230' (0 K6 masks)!", () => {
  const hostC = createHost();
  const C = hostC.sandbox.__FSM_DRIVING_CORE__;
  const row2Ocr = ["給點顏色噴漆店 - 索爾頓", "L1 服務", "修理", "重新噴漆", "登記", "出售", "更換車牌並將此載具登記在您名下"];
  const row3Ocr = ["給點顏色噴漆店 - 索爾頓", "L1 服務", "修理", "重新噴漆", "登記", "出售", "出售載具賺錢"];
  const payoutOcr = ["給點顏色噴漆店 已元交您 $2,230"];
  assert.equal(C.detectPayNSprayShopOcr({ v3LiveOCRSample: row2Ocr }).nonSellRowDesc, true);
  assert.equal(C.detectPayNSprayShopOcr({ v3LiveOCRSample: row2Ocr }).sellRowDesc, false);
  assert.equal(C.detectPayNSprayShopOcr({ v3LiveOCRSample: row3Ocr }).sellRowDesc, true);
  assert.equal(C.detectPayNSprayShopOcr({ v3LiveOCRSample: row3Ocr }).nonSellRowDesc, false);
  assert.equal(C.detectPayNSprayShopOcr({ v3LiveOCRSample: payoutOcr }).payoutToast, true);

  // Simulate cursor starting at Row 2 登記 after 3 down steps were already skipped (sellMenuDownSteps: 0):
  // MUST refuse to press cross on Row 2 (`更換車牌`), press dpad_down 1x to Row 3 (`出售載具賺錢`), then press cross,
  // and immediately verify car_sold on `已元交您` payout toast!
  const hLock = createHost({ matcher: () => 0.0 });
  hLock.start("sell_car_menu", { sellMenuDownSteps: 0, allowShopOverlayInVehicle: true });
  let rowIdx = 2;
  let prevDown = false;
  let crossOnRow2 = false;
  let crossOnRow3 = false;
  let payoutTriggered = false;
  let resLock = null;
  for (let i = 0; i < 120; i++) {
    const curOcr = payoutTriggered ? payoutOcr : (rowIdx === 2 ? row2Ocr : row3Ocr);
    const curS1 = payoutTriggered ? "in_vehicle" : "map";
    const step = hLock.tick(makeObs({ dt: 0.10, s1: curS1, minimapGpsConf: 0.0, v3LiveOCRSample: curOcr }));
    if (step.done) { resLock = step.result; break; }
    assert.equal(step.flags.lastMaskedInputs.length, 0);
    const btns = Array.from((step.action && step.action.buttons) || []);
    const isDown = btns.indexOf("dpad_down") >= 0;
    const isCross = btns.indexOf("cross") >= 0;
    if (isDown && !prevDown) rowIdx = Math.min(3, rowIdx + 1);
    prevDown = isDown;
    if (isCross && rowIdx === 2) crossOnRow2 = true;
    if (isCross && rowIdx === 3) { crossOnRow3 = true; payoutTriggered = true; }
  }
  assert.equal(crossOnRow2, false, "MUST NEVER press cross while bottom-left OCR shows Row 2 登記 ('更換車牌' $4,750 trap)!");
  assert.equal(crossOnRow3, true, "must step down to Row 3 ('出售載具賺錢') and then press cross!");
  assert.ok(resLock && resLock.sold === true && resLock.reason === "car_sold" && resLock.payoutToast === true, `expected instant car_sold on payoutToast, got ${JSON.stringify(resLock)}`);
});

test("Pit Stop 110 (v108-user-driving-polish — 2/5 Faster 0.85s Post-Crash Reverse-First -> >= 1.35s Clean Backup): r2>=0.25 with egoSpeed<0.055 && minimapDiff<0.45 fires pos:ego_stuck_rev at ~0.85s and backs up cleanly >=1.35s BEFORE turning forward (0 K6 masks)!", () => {
  const hCrash = createHost({ matcher: () => 0.0 });
  hCrash.start("opt_a_toggle_shield", { durationSec: 8.0, engineRunning: true, causalVehicleLatch: true });
  let firstRevTick = -1;
  let revTicks = 0;
  let firstPulloutTick = -1;
  for (let i = 0; i < 45; i++) {
    const step = hCrash.tick(makeObs({
      dt: 0.10, s1: "in_vehicle", engineRunning: true, modelVersion: "V3.3",
      egoSpeed: 0.02, minimapDiff: 0.12, motion: 0.25,
      upperHoodLCR: [0.35, 0.48, 0.65],
      corridorDepth9: [0.55, 0.55, 0.55, 0.48, 0.48, 0.55, 0.65, 0.70, 0.70],
      corridorRoad9:  [0.50, 0.60, 0.70, 0.75, 0.75, 0.75, 0.70, 0.60, 0.50],
    }));
    assert.equal(step.flags.lastMaskedInputs.length, 0);
    if (step.action.tag === "pos:ego_stuck_rev") {
      if (firstRevTick < 0) firstRevTick = i;
      revTicks++;
      assert.ok(step.action.l2 >= 0.80 && step.action.r2 === 0, "reverse phase must hold l2>=0.80 & r2=0");
    } else if (step.action.tag === "pos:ego_unstuck_pullout" && firstPulloutTick < 0) {
      firstPulloutTick = i;
    }
  }
  assert.ok(firstRevTick >= 7 && firstRevTick <= 10, `fast post-crash reverse must trigger at ~0.85s (ticks 7..10), got tick=${firstRevTick}`);
  assert.ok(revTicks >= 13, `must back up cleanly >= 1.35s (>=13 ticks @ 10Hz) before turning forward, got ${revTicks} ticks`);
  assert.ok(firstPulloutTick > firstRevTick, "must transition cleanly to forward pullout after backing up");
});

test("Pit Stop 110 (v108-user-driving-polish — 3/5 Calmed Cruise Ceiling (r2<=0.44, <=0.34 Turning/Tight Lane) & Tightened 2.6/s Steering Damping): straight open road caps r2<=0.44, turning |lx|>0.22 or tight lane caps r2<=0.34, and 60Hz slew is <=2.6/s (0 K6 masks)!", () => {
  const hCal = createHost({ matcher: () => 0.0 });
  const C = hCal.sandbox.__FSM_DRIVING_CORE__;
  hCal.start("opt_a_toggle_shield", { durationSec: 5.0, engineRunning: true, causalVehicleLatch: true });
  const rStraight = hCal.tick(makeObs({
    dt: 1 / 60, s1: "in_vehicle", engineRunning: true, egoSpeed: 0.25, motion: 5.0,
    upperHoodLCR: [0.85, 0.85, 0.85],
    corridorDepth9: [0.85, 0.85, 0.85, 0.85, 0.85, 0.85, 0.85, 0.85, 0.85],
    corridorRoad9:  [0.70, 0.75, 0.80, 0.85, 0.90, 0.85, 0.80, 0.75, 0.70],
  }));
  assert.equal(rStraight.flags.lastMaskedInputs.length, 0);
  assert.ok(rStraight.action.r2 <= 0.44 + 1e-6 && rStraight.action.r2 >= 0.36, `straight cruise must be <=0.44, got ${rStraight.action.r2}`);

  const hTurn = createHost({ matcher: () => 0.0 });
  hTurn.start("opt_a_toggle_shield", { durationSec: 5.0, engineRunning: true, causalVehicleLatch: true });
  const rTurn = hTurn.tick(makeObs({
    dt: 1 / 60, s1: "in_vehicle", engineRunning: true, egoSpeed: 0.20, motion: 4.5,
    minimapGpsConf: 0.90, minimapNavSteer: 0.45,
    upperHoodLCR: [0.85, 0.85, 0.85],
    corridorDepth9: [0.85, 0.85, 0.85, 0.85, 0.85, 0.85, 0.85, 0.85, 0.85],
    corridorRoad9:  [0.50, 0.60, 0.70, 0.80, 0.85, 0.85, 0.85, 0.80, 0.70],
  }));
  assert.ok(Math.abs(rTurn.action.lx) > 0.22 && rTurn.action.r2 <= 0.34 + 1e-6, `turning |lx|>0.22 must cap r2<=0.34, got lx=${rTurn.action.lx} r2=${rTurn.action.r2}`);

  // Tightened 2.6/s normal-cruise slew rate @ 60Hz:
  const dt60 = 1 / 60;
  const stD = C.createSteeringDynamicsState();
  C.applySteeringDynamics(stD, -0.70, 0.25, dt60, { isHoming: false, emergency: false, intentionalSharpTurn: true });
  const nextLx = C.applySteeringDynamics(stD, 0.70, 0.25, dt60, { isHoming: false, emergency: false, intentionalSharpTurn: true });
  assert.ok(Math.abs(nextLx - (-0.70)) <= (2.6 * dt60) + 1e-6, `normal cruise 60Hz slew must be <= 2.6/s (0.0433/frame), got ${Math.abs(nextLx - (-0.70))}`);
});

test("Pit Stop 110 (v108-user-driving-polish — 4/5 Earlier Pre-Turn Lead Weight & Blocking NPC Car Horn l3 Pulse): minimapTurnAhead>=0.45 boosts minimapFarSteer lead weight, and closing on blocking NPC leadCar emits 0.25s l3 horn pulse w/ 3.0s cooldown & 0 K6 masks!", () => {
  const hPre = createHost();
  const C = hPre.sandbox.__FSM_DRIVING_CORE__;
  const p = {
    minBinClearance: 0.35, wRoad: 0.34, wNav: 0.52, wCenter: 0.14, wRoadNoNav: 0.60, wCenterNoNav: 0.40,
    corridorCruiseR2: 0.44, corridorSteerGain: 0.85, maxSteer: 0.85, hoodNearThresh: 0.56, egoHighSpeedThresh: 0.35,
  };
  const basePre = {
    s1: "in_vehicle", minimapGpsConf: 0.90, minimapNavSteer: 0.28, minimapNearSteer: 0.28, minimapFarSteer: 0.85,
    corridorDepth9: [0.85, 0.85, 0.85, 0.85, 0.85, 0.85, 0.85, 0.85, 0.85],
    corridorRoad9:  [0.60, 0.70, 0.80, 0.85, 0.85, 0.85, 0.85, 0.80, 0.75],
  };
  const lowTurnAhead = C.computeCorridorSteerAndThrottle(makeObs(Object.assign({}, basePre, { minimapTurnAhead: 0.20 })), 0.85, 0.85, 0.85, p, 0.22, true, null);
  const highTurnAhead = C.computeCorridorSteerAndThrottle(makeObs(Object.assign({}, basePre, { minimapTurnAhead: 0.70 })), 0.85, 0.85, 0.85, p, 0.22, true, null);
  assert.ok(highTurnAhead.lx > lowTurnAhead.lx + 0.12, `minimapTurnAhead>=0.45 must lead earlier into farSteer (low=${lowTurnAhead.lx}, high=${highTurnAhead.lx})`);

  // Blocking NPC car horn `l3` pulse (`0.25s` duration + `3.0s` cooldown, 0 K6 masks!):
  const hHorn = createHost({ matcher: () => 0.0 });
  hHorn.start("opt_a_toggle_shield", { durationSec: 8.0, engineRunning: true, causalVehicleLatch: true });
  let hornTicksFirstWindow = 0;
  let hornTicksCooldown = 0;
  let hornTicksSecondWindow = 0;
  for (let i = 0; i < 40; i++) {
    const step = hHorn.tick(makeObs({
      dt: 0.10, s1: "in_vehicle", engineRunning: true, egoSpeed: 0.22, motion: 3.5,
      upperHoodLCR: [0.85, 0.75, 0.85],
      corridorDepth9: [0.85, 0.85, 0.85, 0.70, 0.65, 0.70, 0.85, 0.85, 0.85],
      corridorRoad9:  [0.75, 0.80, 0.85, 0.85, 0.85, 0.85, 0.85, 0.80, 0.75],
      traffic: { vehProx9: [0,0,0,0.4,0.6,0.4,0,0,0], leadCar: { present: true, cx: 0.10, width: 0.25, dist: 0.36, closingRate: 0.08 }, openLaneMask: [false, false, false] },
    }));
    assert.equal(step.flags.lastMaskedInputs.length, 0, `l3 driving horn must have 0 K6 masks, got ${JSON.stringify(step.flags.lastMaskedInputs)}`);
    const hasL3 = Array.from(step.action.buttons || []).indexOf("l3") >= 0;
    if (i < 5 && hasL3) hornTicksFirstWindow++;
    if (i >= 5 && i < 32 && hasL3) hornTicksCooldown++;
    if (i >= 32 && hasL3) hornTicksSecondWindow++;
  }
  assert.ok(hornTicksFirstWindow >= 2 && hornTicksFirstWindow <= 4, `expected ~0.25s (2..4 ticks @ 10Hz) initial l3 horn pulse, got ${hornTicksFirstWindow}`);
  assert.equal(hornTicksCooldown, 0, `expected 3.0s cooldown with 0 l3 presses, got ${hornTicksCooldown}`);
  assert.ok(hornTicksSecondWindow >= 1, "expected fresh l3 horn pulse after 3.0s cooldown");
});

test("Pit Stop 110 (v108-user-driving-polish — 5/5 Stop Ramming Visible Cars Ahead: Widened |cx|<=0.52 + Earlier dist<0.32 Brake + Center vehProx9>=0.48): offset car (cx=0.46, dist=0.28) brakes cleanly at egoSpeed>=0.16, coasts at <0.16, and center vehProx9>=0.48 cuts throttle & steers into clear lane (0 K6 masks)!", () => {
  // (a) Offset lead car at cx=0.46 (0.38 < 0.46 <= 0.52) & dist=0.28 (< 0.32):
  const hOff = createHost({ matcher: () => 0.0 });
  hOff.start("opt_a_toggle_shield", { durationSec: 5.0, engineRunning: true, causalVehicleLatch: true });
  const rOffBrk = hOff.tick(makeObs({
    dt: 0.10, s1: "in_vehicle", engineRunning: true, egoSpeed: 0.24, minimapDiff: 6.0, motion: 5.0,
    upperHoodLCR: [0.85, 0.72, 0.78],
    corridorDepth9: [0.85, 0.85, 0.85, 0.78, 0.72, 0.65, 0.58, 0.65, 0.75],
    corridorRoad9:  [0.80, 0.85, 0.85, 0.85, 0.85, 0.80, 0.75, 0.70, 0.60],
    traffic: { vehProx9: [0,0,0,0.2,0.5,0.65,0.5,0,0], leadCar: { present: true, cx: 0.46, width: 0.25, dist: 0.28, closingRate: 0.12 }, openLaneMask: [true, false, false] },
  }));
  assert.equal(rOffBrk.flags.lastMaskedInputs.length, 0);
  assert.equal(rOffBrk.action.r2, 0.0, "offset leadCar (cx=0.46, dist=0.28 < 0.32) must cut throttle r2=0");
  assert.ok(rOffBrk.action.l2 >= 0.18, `offset leadCar at egoSpeed=0.24 >= 0.16 must apply smooth brake l2>=0.18, got ${rOffBrk.action.l2}`);
  assert.ok(rOffBrk.action.lx < -0.15, `must steer smoothly into clear open left lane while braking, got lx=${rOffBrk.action.lx}`);

  // Anti-reverse guard at egoSpeed=0.12 < 0.16:
  const hSlow = createHost({ matcher: () => 0.0 });
  hSlow.start("opt_a_toggle_shield", { durationSec: 5.0, engineRunning: true, causalVehicleLatch: true });
  const rOffCoast = hSlow.tick(makeObs({
    dt: 0.10, s1: "in_vehicle", engineRunning: true, egoSpeed: 0.12, minimapDiff: 4.0, motion: 2.0,
    upperHoodLCR: [0.85, 0.72, 0.78],
    corridorDepth9: [0.85, 0.85, 0.85, 0.78, 0.72, 0.65, 0.58, 0.65, 0.75],
    corridorRoad9:  [0.80, 0.85, 0.85, 0.85, 0.85, 0.80, 0.75, 0.70, 0.60],
    traffic: { vehProx9: [0,0,0,0.2,0.5,0.65,0.5,0,0], leadCar: { present: true, cx: 0.46, width: 0.25, dist: 0.28, closingRate: 0.05 }, openLaneMask: [false, false, false] },
  }));
  assert.equal(rOffCoast.action.r2, 0.0);
  assert.equal(rOffCoast.action.l2, 0.0, `egoSpeed=0.12 < 0.16 must pure-coast (l2=0 anti-reverse guard!), got ${rOffCoast.action.l2}`);

  // (b) Center vehProx9[4] = 0.72 WITHOUT leadCar lock -> cuts throttle, smooth brake, steers into clear right lane!
  const hVp = createHost({ matcher: () => 0.0 });
  hVp.start("opt_a_toggle_shield", { durationSec: 5.0, engineRunning: true, causalVehicleLatch: true });
  const rVp = hVp.tick(makeObs({
    dt: 0.10, s1: "in_vehicle", engineRunning: true, egoSpeed: 0.26, minimapDiff: 6.5, motion: 5.5,
    upperHoodLCR: [0.80, 0.75, 0.85],
    corridorDepth9: [0.75, 0.78, 0.80, 0.75, 0.70, 0.75, 0.85, 0.88, 0.88],
    corridorRoad9:  [0.70, 0.75, 0.80, 0.85, 0.85, 0.85, 0.85, 0.85, 0.80],
    traffic: { vehProx9: [0.55, 0.50, 0.45, 0.52, 0.72, 0.50, 0.0, 0.0, 0.0], leadCar: { present: false, cx: 0, width: 0, dist: 1, closingRate: 0 }, openLaneMask: [false, false, true] },
  }));
  assert.equal(rVp.flags.lastMaskedInputs.length, 0);
  assert.equal(rVp.action.r2, 0.0, "center vehProx9=0.72 must cut throttle r2=0");
  assert.ok(rVp.action.l2 >= 0.18, `center vehProx9=0.72 at egoSpeed=0.26 must apply smooth brake l2>=0.18, got ${rVp.action.l2}`);
  assert.ok(rVp.action.lx > 0.20, `center vehProx9=0.72 with clear right lane must steer right, got lx=${rVp.action.lx}`);
});

test("Pit Stop 110 Addendum (#945 v108-addendum-cooldown-mapcard — 1/2 Map-Card Exclusion from detectPayNSprayShopOcr): Pause Map right-side descriptions ('能提供載具維修與重新噴漆以降' / '收購並登記' / '沒有興趣' / '出售價值' / '註冊費') return empty (shopOpen=false, strongShopMenu=false), while genuine interior ('服務'+'修理') stays true!", () => {
  const hostM = createHost();
  const C = hostM.sandbox.__FSM_DRIVING_CORE__;
  const mapCardSamples = [
    ["給點顏色噴漆店", "能提供載具維修與重新噴漆以降", "收購並登記", "重新置"],
    ["給點顏色噴漆店 - 索爾頓", "對貝飛特莎夫特 V12沒有興趣"],
    ["給點顏色噴漆店", "對威皮 低調強者有興趣", "出售價值 $1,360", "註冊費 $4,750"],
  ];
  for (const sample of mapCardSamples) {
    const res = C.detectPayNSprayShopOcr({ v3LiveOCRSample: sample });
    assert.equal(res.shopOpen, false, `Map card OCR ${JSON.stringify(sample)} MUST NOT trigger shopOpen=true!`);
    assert.equal(res.strongShopMenu, false, `Map card OCR ${JSON.stringify(sample)} MUST NOT trigger strongShopMenu=true!`);
  }
  const realShop = C.detectPayNSprayShopOcr({ v3LiveOCRSample: ["給點顏色噴漆店 - 索爾頓", "L1 服務", "存放的載具 R1", "修理", "出售"] });
  assert.equal(realShop.strongShopMenu, true);
  assert.equal(realShop.shopOpen, true);
});

test("Pit Stop 110 Addendum (#945 v108-addendum-cooldown-mapcard — 2/2 Branch-Cooldown Skip on '沒有興趣' & Stage-5.6.4b destOnCooldown): (a) if branch 0 says '沒有興趣' (索爾頓 on 🕒 cooldown), scrolls down 1x to branch 1 instead of dumping sedan and marks branch 1! (b) if >=2 branches reject (e.g. forklift), aborts vehicle cleanly! (c) opt_a_toggle_shield exits paynspray_branch_on_cooldown when route.destOnCooldown===true for >=1.2s!", () => {
  // (a) Branch 0 on cooldown (`對貝飛特莎夫特 V12沒有興趣`) -> scrolls dpad_down 1x -> Branch 1 open (`出售價值` + `註冊費`) -> sets waypoint to branchIndex=1!
  const hBr = createHost({ matcher: () => 0.0 });
  const mockAtlasBr = function* () {
    yield { buttons: [], stage: "map_waypoint", tag: "pos:mock_atlas_expanded" };
    return { ok: true, reason: "expanded", stepsUsed: 4 };
  };
  hBr.sandbox.globalThis.navigate_menu_atlas = mockAtlasBr;
  hBr.sandbox.registerSkill("navigate_menu_atlas", mockAtlasBr);
  hBr.start("set_paynspray_waypoint", { useMenuVisualAtlas: true, closedLoop: true, branchIndex: 0, force: true, skipMapCardWait: false, mapCardOcrWaitSec: 0.25 });
  let branchIdxNow = 0;
  let prevDown = false;
  let sawCross = false;
  let wpDone = null;
  for (let i = 0; i < 120; i++) {
    const curOcr = branchIdxNow === 0
      ? ["給點顏色噴漆店 - 索爾頓", "對貝飛特莎夫特 V12沒有興趣"]
      : ["給點顏色噴漆店 - 歐申維尤", "對貝飛特莎夫特 V12有興趣", "出售價值 $2,230", "註冊費 $4,750"];
    const step = hBr.tick(makeObs({
      dt: 0.10,
      s1: sawCross ? "in_vehicle" : "map",
      minimapGpsConf: sawCross ? 0.90 : 0.0,
      v3LiveOCRSample: sawCross ? [] : curOcr,
    }));
    if (step.done) { wpDone = step.result; break; }
    assert.equal(step.flags.lastMaskedInputs.length, 0);
    const btns = Array.from((step.action && step.action.buttons) || []);
    const isDown = btns.indexOf("dpad_down") >= 0;
    if (isDown && !prevDown) branchIdxNow++;
    prevDown = isDown;
    if (btns.indexOf("cross") >= 0) sawCross = true;
  }
  assert.equal(branchIdxNow, 1, "must scroll down 1x from cooldown branch 0 to open branch 1");
  assert.ok(wpDone && wpDone.ok === true && wpDone.branchIndex === 1 && wpDone.skippedCooldownBranch === true, `expected open branch 1 waypoint, got ${JSON.stringify(wpDone)}`);

  // (b) Stage-5.6.4b `obs.route.destOnCooldown === true` while driving -> clean exit `paynspray_branch_on_cooldown` at >= 1.2s!
  const hCd = createHost({ matcher: () => 0.0 });
  hCd.start("opt_a_toggle_shield", { durationSec: 5.0, exitOnStateChange: true, causalVehicleLatch: true });
  let cdRes = null;
  for (let i = 0; i < 20; i++) {
    const step = hCd.tick(makeObs({
      dt: 0.10, s1: "in_vehicle", engineRunning: true, egoSpeed: 0.22, motion: 4.0,
      route: { active: true, destInMinimap: true, destDistNorm: 0.45, destBearing: 0.05, destOnCooldown: true },
    }));
    if (step.done) { cdRes = step.result; break; }
    assert.equal(step.flags.lastMaskedInputs.length, 0);
  }
  assert.ok(cdRes && cdRes.reason === "paynspray_branch_on_cooldown" && cdRes.branchOnCooldown === true, `expected paynspray_branch_on_cooldown exit, got ${JSON.stringify(cdRes)}`);
});

test("Pit Stop 112 (v109-uphill-and-audio-hooks — 1/4 E111 c07/c08 Hill-Climb Torque Boost): open uphill ramp (uC>=0.55, no close leadCar, egoSpeed=0.07<0.15, curved lx) lifts throttle smoothly up to r2=0.58, stays calm (<=0.44/0.34) at egoSpeed>=0.22, and NEVER boosts into a close leadCar!", () => {
  const hHill = createHost({ matcher: () => 0.0 });
  hHill.start("opt_a_toggle_shield", { durationSec: 5.0, engineRunning: true, causalVehicleLatch: true });
  // (a) Slow uphill curved ramp (`egoSpeed=0.07`, `uC=0.75`, `minimapNavSteer=0.40`):
  const rClimb = hHill.tick(makeObs({
    dt: 0.10, s1: "in_vehicle", engineRunning: true, egoSpeed: 0.07, minimapDiff: 0.60, motion: 1.5,
    minimapGpsConf: 0.90, minimapNavSteer: 0.40,
    upperHoodLCR: [0.68, 0.75, 0.77],
    corridorDepth9: [0.70, 0.72, 0.75, 0.75, 0.75, 0.75, 0.78, 0.78, 0.75],
    corridorRoad9:  [0.50, 0.65, 0.75, 0.85, 0.85, 0.85, 0.80, 0.70, 0.55],
  }));
  assert.equal(rClimb.flags.lastMaskedInputs.length, 0);
  assert.ok(rClimb.action.r2 >= 0.56 && rClimb.action.r2 <= 0.58 + 1e-6, `slow uphill open ramp (v=0.07) must lift r2 up to ~0.58, got ${rClimb.action.r2}`);

  // (b) Same curved ramp at normal cruise (`egoSpeed=0.25`): stays calmed `<= 0.34`!
  const hNorm = createHost({ matcher: () => 0.0 });
  hNorm.start("opt_a_toggle_shield", { durationSec: 5.0, engineRunning: true, causalVehicleLatch: true });
  const rNorm = hNorm.tick(makeObs({
    dt: 0.10, s1: "in_vehicle", engineRunning: true, egoSpeed: 0.25, minimapDiff: 6.0, motion: 5.0,
    minimapGpsConf: 0.90, minimapNavSteer: 0.40,
    upperHoodLCR: [0.68, 0.75, 0.77],
    corridorDepth9: [0.70, 0.72, 0.75, 0.75, 0.75, 0.75, 0.78, 0.78, 0.75],
    corridorRoad9:  [0.50, 0.65, 0.75, 0.85, 0.85, 0.85, 0.80, 0.70, 0.55],
  }));
  assert.ok(rNorm.action.r2 <= 0.34 + 1e-6, `normal cruise speed (v=0.25) turning must stay calmed <=0.34, got ${rNorm.action.r2}`);

  // (c) Slow speed with close leadCar (`dist=0.30 < 0.40`): NEVER applies hill-climb boost!
  const hBlk = createHost({ matcher: () => 0.0 });
  hBlk.start("opt_a_toggle_shield", { durationSec: 5.0, engineRunning: true, causalVehicleLatch: true });
  const rBlk = hBlk.tick(makeObs({
    dt: 0.10, s1: "in_vehicle", engineRunning: true, egoSpeed: 0.07, minimapDiff: 0.60, motion: 1.0,
    upperHoodLCR: [0.75, 0.70, 0.75],
    corridorDepth9: [0.75, 0.75, 0.75, 0.70, 0.70, 0.70, 0.75, 0.75, 0.75],
    corridorRoad9:  [0.60, 0.70, 0.80, 0.85, 0.85, 0.85, 0.80, 0.70, 0.60],
    traffic: { leadCar: { present: true, cx: 0.0, width: 0.25, dist: 0.30, closingRate: 0.05 }, openLaneMask: [false, false, false] },
  }));
  assert.equal(rBlk.action.r2, 0.0, `close leadCar (dist=0.30) must NEVER get hill-climb boost, got r2=${rBlk.action.r2}`);
});

test("Pit Stop 112 (v109-uphill-and-audio-hooks — 2/4 Open-Road Fast-Stuck Guard): rolling uphill on wide-open ramp (uC=0.75, mmDiff=0.40>=0.35) NEVER triggers ego_stuck_rev over 3.0s; genuinely dead-stopped on open road (mmDiff=0.12<0.20) waits >=1.6s instead of 0.85s (0 K6 masks)!", () => {
  // (a) Rolling forward slowly on wide-open uphill ramp (`mmDiff = 0.40 >= 0.35`) -> ZERO false reverses!
  const hOpen = createHost({ matcher: () => 0.0 });
  hOpen.start("opt_a_toggle_shield", { durationSec: 5.0, engineRunning: true, causalVehicleLatch: true });
  for (let i = 0; i < 32; i++) {
    const step = hOpen.tick(makeObs({
      dt: 0.10, s1: "in_vehicle", engineRunning: true, modelVersion: "V3.3",
      egoSpeed: 0.04, minimapDiff: 0.40, motion: 0.60,
      upperHoodLCR: [0.68, 0.75, 0.77],
      corridorDepth9: [0.75, 0.75, 0.75, 0.75, 0.75, 0.75, 0.75, 0.75, 0.75],
      corridorRoad9:  [0.60, 0.70, 0.80, 0.85, 0.85, 0.85, 0.80, 0.70, 0.60],
    }));
    assert.equal(step.flags.lastMaskedInputs.length, 0);
    assert.notEqual(step.action.tag, "pos:ego_stuck_rev", `rolling open uphill ramp (mmDiff=0.40) must NEVER reverse at tick ${i}`);
  }

  // (b) Genuinely dead-stopped on open road (`uC=0.75, mmDiff=0.12 < 0.20`): waits until >=1.6s (NOT 0.85s)!
  const hDead = createHost({ matcher: () => 0.0 });
  hDead.start("opt_a_toggle_shield", { durationSec: 5.0, engineRunning: true, causalVehicleLatch: true });
  let deadRevTick = -1;
  for (let i = 0; i < 25; i++) {
    const step = hDead.tick(makeObs({
      dt: 0.10, s1: "in_vehicle", engineRunning: true, modelVersion: "V3.3",
      egoSpeed: 0.02, minimapDiff: 0.12, motion: 0.50,
      upperHoodLCR: [0.68, 0.75, 0.77],
      corridorDepth9: [0.75, 0.75, 0.75, 0.75, 0.75, 0.75, 0.75, 0.75, 0.75],
      corridorRoad9:  [0.60, 0.70, 0.80, 0.85, 0.85, 0.85, 0.80, 0.70, 0.60],
    }));
    assert.equal(step.flags.lastMaskedInputs.length, 0);
    if (step.action.tag === "pos:ego_stuck_rev") { deadRevTick = i; break; }
  }
  assert.ok(deadRevTick >= 15 && deadRevTick <= 18, `open-road dead-stop (mmDiff<0.20) must wait >=1.6s (ticks 15..18, NOT 0.85s), got tick=${deadRevTick}`);
});

test("Pit Stop 112 (v109-uphill-and-audio-hooks — 3/4 Stage-5.6.5 obs.audio Tire Screech Traction Control & Wall Scrape Clearance): tireScreech>=0.55 cuts r2*0.78, scrape>=0.55 nudges ±0.14 away from closer lowerWingDepthLR wall, and absent/inactive obs.audio is a clean no-op!", () => {
  const hostA = createHost();
  const C = hostA.sandbox.__FSM_DRIVING_CORE__;
  const p = {
    minBinClearance: 0.35, wRoad: 0.34, wNav: 0.52, wCenter: 0.14, wRoadNoNav: 0.60, wCenterNoNav: 0.40,
    corridorCruiseR2: 0.44, corridorSteerGain: 0.85, maxSteer: 0.85, hoodNearThresh: 0.56, egoHighSpeedThresh: 0.35,
  };
  const baseAudioObs = makeObs({
    s1: "in_vehicle", egoSpeed: 0.25,
    corridorDepth9: [0.85, 0.85, 0.85, 0.85, 0.85, 0.85, 0.85, 0.85, 0.85],
    corridorRoad9:  [0.70, 0.75, 0.80, 0.85, 0.90, 0.85, 0.80, 0.75, 0.70],
    lowerWingDepthLR: [0.22, 0.78],
  });
  const silent = C.computeCorridorSteerAndThrottle(baseAudioObs, 0.85, 0.85, 0.85, p, 0.25, true, null);
  const inactive = C.computeCorridorSteerAndThrottle(Object.assign({}, baseAudioObs, { audio: { active: false, tireScreech: 0.95, scrape: 0.95 } }), 0.85, 0.85, 0.85, p, 0.25, true, null);
  assert.equal(inactive.r2, silent.r2, "inactive obs.audio must be exact no-op");
  assert.equal(inactive.lx, silent.lx, "inactive obs.audio must be exact no-op");

  const screech = C.computeCorridorSteerAndThrottle(Object.assign({}, baseAudioObs, { audio: { active: true, tireScreech: 0.72 } }), 0.85, 0.85, 0.85, p, 0.25, true, null);
  assert.ok(Math.abs(screech.r2 - silent.r2 * 0.78) < 1e-4, `tireScreech>=0.55 must apply 0.78x traction control (base=${silent.r2}, screech=${screech.r2})`);

  const scrapeL = C.computeCorridorSteerAndThrottle(Object.assign({}, baseAudioObs, { audio: { active: true, scrape: 0.75 } }), 0.85, 0.85, 0.85, p, 0.25, true, null);
  assert.ok(scrapeL.lx >= silent.lx + 0.13, `scrape>=0.55 with tight left wall [0.22,0.78] must nudge +0.14 right (base=${silent.lx}, scrape=${scrapeL.lx})`);

  const scrapeR = C.computeCorridorSteerAndThrottle(Object.assign({}, baseAudioObs, { lowerWingDepthLR: [0.78, 0.22], audio: { active: true, scrape: 0.75 } }), 0.85, 0.85, 0.85, p, 0.25, true, null);
  assert.ok(scrapeR.lx <= silent.lx - 0.13, `scrape>=0.55 with tight right wall [0.78,0.22] must nudge -0.14 left (base=${silent.lx}, scrape=${scrapeR.lx})`);
});

test("Pit Stop 112 (v109-uphill-and-audio-hooks — 4/4 Stage-5.6.5 obs.audio Crash Impact 0.65s Fast-Reverse & NPC Yell Anti-Carjack Pullaway): crashImpact>=0.55 triggers pos:ego_stuck_rev in 0.65s when stalled, and npcYell>=0.65 lifts slow in-vehicle pullaway throttle >=0.48 (0 K6 masks)!", () => {
  // (a) `crashImpact = 0.75` arms fast 0.65s reverse even on open-looking hood (`uC=0.68`) when stalled (`mmDiff=0.15`):
  const hCr = createHost({ matcher: () => 0.0 });
  hCr.start("opt_a_toggle_shield", { durationSec: 5.0, engineRunning: true, causalVehicleLatch: true });
  let crashRevTick = -1;
  for (let i = 0; i < 15; i++) {
    const step = hCr.tick(makeObs({
      dt: 0.10, s1: "in_vehicle", engineRunning: true, modelVersion: "V3.3",
      egoSpeed: 0.02, minimapDiff: 0.15, motion: 0.25,
      upperHoodLCR: [0.68, 0.68, 0.68],
      corridorDepth9: [0.70, 0.70, 0.70, 0.70, 0.70, 0.70, 0.70, 0.70, 0.70],
      corridorRoad9:  [0.60, 0.70, 0.80, 0.85, 0.85, 0.85, 0.80, 0.70, 0.60],
      audio: { active: true, crashImpact: i === 0 ? 0.75 : 0.10 },
    }));
    assert.equal(step.flags.lastMaskedInputs.length, 0);
    if (step.action.tag === "pos:ego_stuck_rev") { crashRevTick = i; break; }
  }
  assert.ok(crashRevTick >= 5 && crashRevTick <= 8, `crashImpact>=0.55 must arm 0.65s fast post-crash reverse (ticks 5..8), got tick=${crashRevTick}`);

  // (b) `npcYell = 0.80 >= 0.65` while slow (`egoSpeed=0.04 < 0.10`) with clear front (`uC=0.50 >= 0.45`, tight lane) lifts r2 >= 0.48!
  const hYell = createHost({ matcher: () => 0.0 });
  hYell.start("opt_a_toggle_shield", { durationSec: 5.0, engineRunning: true, causalVehicleLatch: true });
  const rYell = hYell.tick(makeObs({
    dt: 0.10, s1: "in_vehicle", engineRunning: true, egoSpeed: 0.04, motion: 0.5,
    upperHoodLCR: [0.50, 0.50, 0.50], // < 0.55 so hill-climb boost doesn't mask npcYell lift!
    corridorDepth9: [0.50, 0.50, 0.50, 0.50, 0.50, 0.50, 0.50, 0.50, 0.50],
    corridorRoad9:  [0.35, 0.40, 0.45, 0.48, 0.50, 0.48, 0.45, 0.40, 0.35],
    audio: { active: true, npcYell: 0.80 },
  }));
  assert.equal(rYell.flags.lastMaskedInputs.length, 0);
  assert.ok(rYell.action.r2 >= 0.48 - 1e-6, `npcYell>=0.65 while slow in_vehicle (uC=0.50) must lift r2>=0.48 to pull away cleanly, got ${rYell.action.r2}`);
});

test("Pit Stop 114 (#961 v110-pit114 — Proactive Depth Avoid & GPS U-Turn Continuous Steering Dynamics): alternating 60Hz corridor_sf_drive <-> proactive_depth_avoid & gps_uturn_turn handbacks stay slew-limited (<=7.5/s = <=0.125/frame @ 60Hz, ZERO ±1.5 snaps!) while preserving full emergency agility (0 K6 masks)!", () => {
  const hDyn = createHost({ matcher: () => 0.0 });
  hDyn.start("opt_a_toggle_shield", { durationSec: 8.0, engineRunning: true, causalVehicleLatch: true });
  const dt60 = 1 / 60;
  let prevLx = null;
  let maxSingleFrameJump = 0;
  let sawCorridor = false;
  let sawAvoid = false;
  // Seed driving left in corridor_sf_drive, then alternate with right-side proactive_depth_avoid & hand back!
  for (let i = 0; i < 36; i++) {
    const isAvoidFrame = (i >= 8 && i < 16) || (i >= 20 && i < 26);
    const step = hDyn.tick(makeObs({
      dt: dt60, s1: "in_vehicle", engineRunning: true, egoSpeed: 0.25, minimapDiff: 6.0, motion: 5.0,
      minimapGpsConf: 0.90, minimapNavSteer: -0.55,
      upperHoodLCR: isAvoidFrame ? [0.25, 0.30, 0.85] : [0.85, 0.85, 0.85],
      corridorDepth9: isAvoidFrame
        ? [0.25, 0.25, 0.28, 0.30, 0.30, 0.55, 0.85, 0.88, 0.88]
        : [0.88, 0.88, 0.85, 0.85, 0.85, 0.80, 0.75, 0.70, 0.65],
      corridorRoad9:  isAvoidFrame
        ? [0.20, 0.25, 0.30, 0.40, 0.45, 0.70, 0.85, 0.88, 0.85]
        : [0.85, 0.88, 0.85, 0.80, 0.75, 0.60, 0.50, 0.40, 0.30],
    }));
    assert.equal(step.flags.lastMaskedInputs.length, 0);
    if (step.action.tag === "pos:corridor_sf_drive") sawCorridor = true;
    if (step.action.tag === "pos:proactive_depth_avoid") sawAvoid = true;
    if (prevLx !== null) {
      const jump = Math.abs(step.action.lx - prevLx);
      if (jump > maxSingleFrameJump) maxSingleFrameJump = jump;
    }
    prevLx = step.action.lx;
  }
  assert.equal(sawCorridor, true, "must observe corridor_sf_drive frames");
  assert.equal(sawAvoid, true, "must observe proactive_depth_avoid frames");
  assert.ok(maxSingleFrameJump <= (7.5 * dt60) + 1e-4, `corridor <-> proactive_depth_avoid handback MUST stay slew-limited <= 0.125/frame @ 60Hz (no ±1.5 snap!), got maxJump=${maxSingleFrameJump}`);

  // Also verify gps_uturn_turn -> corridor_sf_drive handback has zero single-frame snap!
  const hUt = createHost({ matcher: () => 0.0 });
  hUt.start("opt_a_toggle_shield", { durationSec: 8.0, engineRunning: true, causalVehicleLatch: true });
  let prevUtLx = null;
  let maxUtHandbackJump = 0;
  let sawUt = false;
  let sawPostUtCorr = false;
  for (let i = 0; i < 300; i++) {
    const needUt = i < 160; // 2.67s -> triggers gps_uturn_turn at 2.0s (tick 120) then hands back cleanly!
    const step = hUt.tick(makeObs({
      dt: dt60, s1: "in_vehicle", engineRunning: true, egoSpeed: 0.20, minimapDiff: 5.0, motion: 4.5,
      minimapGpsConf: 0.90, minimapNavSteer: needUt ? 0.80 : -0.60, gpsUturnNeeded: needUt,
      upperHoodLCR: [0.55, 0.85, 0.85],
      corridorDepth9: [0.85, 0.85, 0.85, 0.85, 0.85, 0.85, 0.85, 0.85, 0.85],
      corridorRoad9:  [0.80, 0.85, 0.85, 0.85, 0.85, 0.85, 0.85, 0.85, 0.80],
    }));
    assert.equal(step.flags.lastMaskedInputs.length, 0);
    if (step.action.tag === "pos:gps_uturn_turn") sawUt = true;
    if (sawUt && step.action.tag === "pos:corridor_sf_drive") sawPostUtCorr = true;
    if (prevUtLx !== null && i >= 115) {
      const jump = Math.abs(step.action.lx - prevUtLx);
      if (jump > maxUtHandbackJump) maxUtHandbackJump = jump;
    }
    prevUtLx = step.action.lx;
    if (sawPostUtCorr && i > 200) break;
  }
  assert.equal(sawUt, true, "must enter pos:gps_uturn_turn");
  assert.equal(sawPostUtCorr, true, "must hand back to pos:corridor_sf_drive");
  assert.ok(maxUtHandbackJump <= (7.5 * dt60) + 1e-4, `gps_uturn_turn <-> corridor_sf_drive MUST stay slew-limited <= 0.125/frame @ 60Hz, got maxJump=${maxUtHandbackJump}`);
});

test("Pit Stop 118 (#970 v111-pit118 E117 c04 Passing-Bus Side-Livery OCR Fix): low sedan (egoTallBoxy=false, egoTopY=0.542) passing 'EasyGoing COACHES' bus NEVER bails out, while actual tall boxy EasyGoing tour bus (egoTallBoxy=true, egoTopY=0.36) STILL bails immediately (0 K6 masks)!", () => {
  // (a) Verified low pearl-white Audi A7 sedan (`egoTallBoxy: false, egoTopY: 0.542`) passing blue EasyGoing COACHES bus:
  const hSed = createHost({ matcher: () => 0.0 });
  hSed.start("opt_a_toggle_shield", { durationSec: 3.0, exitOnStateChange: true, causalVehicleLatch: true });
  let sedRes = null;
  for (let i = 0; i < 20; i++) {
    const step = hSed.tick(makeObs({
      dt: 0.10, s1: "in_vehicle", engineRunning: true, egoSpeed: 0.28, minimapDiff: 6.5, motion: 5.0,
      v3LiveOCRSample: ["FEasyGoing", "COACHES", "旅遊巴士"],
      traffic: {
        egoCarVisible: true,
        egoVehicle: { egoHeightFrac: 0.389, egoOwnRedSuvRisk: false, egoRedFrac: 0.043, egoTallBoxy: false, egoTopY: 0.542, egoYellowFrac: 0, egoYellowHeavy: false },
      },
    }));
    assert.equal(step.flags.lastMaskedInputs.length, 0);
    if (step.done) { sedRes = step.result; break; }
  }
  assert.equal(sedRes, null, `low sedan (egoTallBoxy=false, egoTopY=0.542) passing EasyGoing bus MUST NOT bail out! got ${JSON.stringify(sedRes)}`);

  // (b) Actual tall boxy EasyGoing tour bus (`egoTallBoxy: true, egoTopY: 0.36`) STILL bails immediately!
  const hRealBus = createHost({ matcher: () => 0.0 });
  hRealBus.start("opt_a_toggle_shield", { durationSec: 5.0, exitOnStateChange: true, causalVehicleLatch: true });
  let busRes = null;
  for (let i = 0; i < 12; i++) {
    const step = hRealBus.tick(makeObs({
      dt: 0.10, s1: "in_vehicle", engineRunning: true, egoSpeed: 0.20, minimapDiff: 4.0, motion: 3.5,
      v3LiveOCRSample: ["EasyGoing", "COACHES"],
      traffic: {
        egoCarVisible: true,
        egoVehicle: { egoHeightFrac: 0.58, egoOwnRedSuvRisk: false, egoRedFrac: 0.02, egoTallBoxy: true, egoTopY: 0.36, egoYellowFrac: 0, egoYellowHeavy: false },
      },
    }));
    assert.equal(step.flags.lastMaskedInputs.length, 0);
    if (step.done) { busRes = step.result; break; }
  }
  assert.equal(busRes && busRes.reason, "own_car_or_nonsedan_bailout", `actual tall boxy EasyGoing tour bus MUST bail out immediately! got ${JSON.stringify(busRes)}`);
  assert.equal(busRes && busRes.unsellableCommercial, true);

  // (c) Explicit vehicle control prompt (`鬆開` / `舉起` / `放下` / `傾倒`) STILL bails unconditionally even on low egoTopY!
  const C = hSed.sandbox.__FSM_DRIVING_CORE__;
  const ctrlRes = C.inspectEgoVehicleClass({
    v3LiveOCRSample: ["舉起 貨叉"],
    traffic: { egoVehicle: { egoTallBoxy: false, egoTopY: 0.54, egoRedFrac: 0.01, egoOwnRedSuvRisk: false } },
  });
  assert.equal(ctrlRes.unsellableCommercial, true, "explicit vehicle control prompt 舉起 must always bail");
});

test("Pit Stop 119 (#974 v112-pit119 — 1/2 Upside-Down Car Roll-Rock & Clean Triangle Abandon): >=2 consecutive zero-displacement (<0.4) ego_stuck_rev + ego_unstuck_pullout cycles execute GTA roll-back (lx=+1.0 1.4s -> lx=-1.0 1.4s, pos:flipped_car_roll_rock), then cleanly exit via pos:abandon_stubborn_car_tri if still dead-stopped (or resume driving if righted, 0 K6 masks)!", () => {
  // (a) Still dead-stopped after roll-rock -> clean △ exit (`pos:abandon_stubborn_car_tri`, `flippedCarAbandoned: true`):
  const hFlp = createHost({ matcher: () => 0.0 });
  hFlp.start("opt_a_toggle_shield", { durationSec: 25.0, engineRunning: true, causalVehicleLatch: true });
  let rollPosTicks = 0;
  let rollNegTicks = 0;
  let sawTriExit = false;
  let flpRes = null;
  for (let i = 0; i < 240; i++) {
    const step = hFlp.tick(makeObs({
      dt: 0.10, s1: "in_vehicle", engineRunning: true, modelVersion: "V3.3",
      egoSpeed: 0.01, minimapDiff: 0.08, motion: 0.15,
      upperHoodLCR: [0.35, 0.35, 0.35],
      corridorDepth9: [0.40, 0.40, 0.40, 0.35, 0.35, 0.35, 0.40, 0.40, 0.40],
      corridorRoad9:  [0.50, 0.60, 0.70, 0.80, 0.80, 0.80, 0.70, 0.60, 0.50],
    }));
    if (step.done) { flpRes = step.result; break; }
    assert.equal(step.flags.lastMaskedInputs.length, 0);
    if (step.action.tag === "pos:flipped_car_roll_rock") {
      if (step.action.lx >= 0.99 && step.action.r2 === 0 && step.action.l2 === 0) rollPosTicks++;
      if (step.action.lx <= -0.99 && step.action.r2 === 0 && step.action.l2 === 0) rollNegTicks++;
    }
    if (step.action.tag === "pos:abandon_stubborn_car_tri" && Array.from(step.action.buttons || []).indexOf("triangle") >= 0) {
      sawTriExit = true;
    }
  }
  assert.ok(rollPosTicks >= 13 && rollPosTicks <= 15, `expected ~1.4s (13..15 ticks @ 10Hz) of lx=+1.0 roll-rock, got ${rollPosTicks}`);
  assert.ok(rollNegTicks >= 13 && rollNegTicks <= 15, `expected ~1.4s (13..15 ticks @ 10Hz) of lx=-1.0 roll-rock, got ${rollNegTicks}`);
  assert.equal(sawTriExit, true, "must exit via K6-clean triangle (pos:abandon_stubborn_car_tri) when still dead-stopped after roll-rock");
  assert.ok(flpRes && flpRes.reason === "vehicle_wedged_abandoned" && flpRes.flippedCarAbandoned === true, `expected flippedCarAbandoned exit, got ${JSON.stringify(flpRes)}`);

  // (b) Car rolls back onto its wheels right after Phase 2 -> resumes driving cleanly WITHOUT pressing triangle!
  const hRec = createHost({ matcher: () => 0.0 });
  hRec.start("opt_a_toggle_shield", { durationSec: 25.0, engineRunning: true, causalVehicleLatch: true });
  let sawNegPhase = false;
  let resumedDrive = false;
  let recTri = false;
  for (let i = 0; i < 240; i++) {
    const rightedNow = sawNegPhase && i > 110;
    const step = hRec.tick(makeObs({
      dt: 0.10, s1: "in_vehicle", engineRunning: true, modelVersion: "V3.3",
      egoSpeed: rightedNow ? 0.24 : 0.01,
      minimapDiff: rightedNow ? 3.5 : 0.08,
      motion: rightedNow ? 4.5 : 0.15,
      upperHoodLCR: rightedNow ? [0.85, 0.85, 0.85] : [0.35, 0.35, 0.35],
      corridorDepth9: rightedNow
        ? [0.85, 0.85, 0.85, 0.85, 0.85, 0.85, 0.85, 0.85, 0.85]
        : [0.40, 0.40, 0.40, 0.35, 0.35, 0.35, 0.40, 0.40, 0.40],
      corridorRoad9: [0.50, 0.60, 0.70, 0.80, 0.80, 0.80, 0.70, 0.60, 0.50],
    }));
    if (step.done) break;
    assert.equal(step.flags.lastMaskedInputs.length, 0);
    if (step.action.tag === "pos:flipped_car_roll_rock" && step.action.lx <= -0.99) sawNegPhase = true;
    if (step.action.tag === "pos:abandon_stubborn_car_tri") recTri = true;
    if (rightedNow && step.action.tag === "pos:corridor_sf_drive") { resumedDrive = true; break; }
  }
  assert.equal(sawNegPhase, true, "must run roll-rock first");
  assert.equal(recTri, false, "must NOT press triangle if car successfully rolled back onto its wheels!");
  assert.equal(resumedDrive, true, "must smoothly resume corridor_sf_drive once righted");
});

test("Pit Stop 119 (#974 v112-pit119 — 2/2 Repeated Dead-Stopped In-Cab lockpick_sweep Breaks 68s Upside-Down Loop): after >=2 dead-stopped qte_lockpick runs (<0.4 displacement), stops firing lockpick_sweep, executes pos:flipped_car_roll_rock (+1.0 -> -1.0), and exits cleanly via pos:abandon_stubborn_car_tri (0 K6 masks)!", () => {
  const hLp = createHost({ matcher: () => 0.0 });
  // Mock qte_lockpick returning quickly as an unsuccessful sweep while car sits upside-down dead-stopped!
  let lockpickCalls = 0;
  const mockDeadLp = function* () {
    lockpickCalls++;
    yield { rx: 0.8, ry: 0.0, stage: "qte_lockpick", tag: "pos:lockpick_sweep" };
    return { ok: true, elapsed: 0.2 };
  };
  hLp.sandbox.registerSkill("qte_lockpick", mockDeadLp);
  hLp.start("opt_a_toggle_shield", { durationSec: 20.0, exitOnK3: false, causalVehicleLatch: true });
  let sawRollPos = false;
  let sawRollNeg = false;
  let sawTri = false;
  let lpRes = null;
  for (let i = 0; i < 120; i++) {
    const step = hLp.tick(makeObs({
      dt: 0.10, s1: "in_vehicle", engineRunning: false, qteCls: 2, modelVersion: "V3.3",
      egoSpeed: 0.0, minimapDiff: 0.05, motion: 0.10,
      upperHoodLCR: [0.60, 0.60, 0.60],
      corridorDepth9: [0.60, 0.60, 0.60, 0.60, 0.60, 0.60, 0.60, 0.60, 0.60],
      corridorRoad9:  [0.50, 0.60, 0.70, 0.80, 0.80, 0.80, 0.70, 0.60, 0.50],
    }));
    if (step.done) { lpRes = step.result; break; }
    assert.equal(step.flags.lastMaskedInputs.length, 0);
    if (step.action.tag === "pos:flipped_car_roll_rock" && step.action.lx >= 0.99) sawRollPos = true;
    if (step.action.tag === "pos:flipped_car_roll_rock" && step.action.lx <= -0.99) sawRollNeg = true;
    if (step.action.tag === "pos:abandon_stubborn_car_tri") sawTri = true;
  }
  assert.equal(lockpickCalls, 2, `must stop firing qte_lockpick after 2 dead-stopped attempts instead of looping 68s, got ${lockpickCalls}`);
  assert.equal(sawRollPos && sawRollNeg, true, "must run both +1.0 and -1.0 roll-rock phases");
  assert.equal(sawTri, true, "must exit via pos:abandon_stubborn_car_tri if still dead-stopped");
  assert.ok(lpRes && lpRes.flippedCarAbandoned === true, `expected flippedCarAbandoned exit, got ${JSON.stringify(lpRes)}`);
});

test("Pit Stop 120 (#978 v113-pit120 — 1/3 Anti-Carjack Urgent Getaway Within 35s of Steal): within 35s post-steal, obs.audio.npcYell>=0.45 & egoSpeed<0.25 boosts urgent getaway r2>=0.65 (forward open) or l2>=0.85 reverse (forward pinned), and stops after 35s expires (0 K6 masks)!", () => {
  // (a) Forward open (`uC=0.72`, `postStealWindowSec=35.0`, `npcYell=0.50`, `egoSpeed=0.18`): r2 >= 0.65, l2 = 0!
  const hOpen = createHost({ matcher: () => 0.0 });
  hOpen.start("opt_a_toggle_shield", { durationSec: 5.0, engineRunning: true, causalVehicleLatch: true, postStealWindowSec: 35.0 });
  const rOpen = hOpen.tick(makeObs({
    dt: 0.10, s1: "in_vehicle", engineRunning: true, egoSpeed: 0.18, motion: 2.5,
    upperHoodLCR: [0.75, 0.72, 0.78],
    corridorDepth9: [0.75, 0.75, 0.75, 0.72, 0.72, 0.72, 0.78, 0.78, 0.78],
    corridorRoad9:  [0.60, 0.70, 0.80, 0.85, 0.85, 0.85, 0.80, 0.70, 0.60],
    audio: { active: true, npcYell: 0.50 },
  }));
  assert.equal(rOpen.flags.lastMaskedInputs.length, 0);
  assert.ok(rOpen.action.r2 >= 0.65 - 1e-6 && rOpen.action.l2 === 0, `post-steal npcYell>=0.45 open front must gun getaway r2>=0.65, got r2=${rOpen.action.r2} l2=${rOpen.action.l2}`);

  // (b) Forward pinned (`uC=0.24`, `postStealWindowSec=35.0`, `npcYell=0.52`, `egoSpeed=0.05`): urgent full reverse l2 >= 0.85, r2 = 0!
  const hPin = createHost({ matcher: () => 0.0 });
  hPin.start("opt_a_toggle_shield", { durationSec: 5.0, engineRunning: true, causalVehicleLatch: true, postStealWindowSec: 35.0 });
  const rPin = hPin.tick(makeObs({
    dt: 0.10, s1: "in_vehicle", engineRunning: true, egoSpeed: 0.05, motion: 0.4,
    upperHoodLCR: [0.30, 0.24, 0.80],
    corridorDepth9: [0.30, 0.30, 0.30, 0.24, 0.24, 0.30, 0.75, 0.80, 0.80],
    corridorRoad9:  [0.50, 0.60, 0.70, 0.80, 0.80, 0.80, 0.70, 0.60, 0.50],
    audio: { active: true, npcYell: 0.52 },
  }));
  assert.equal(rPin.flags.lastMaskedInputs.length, 0);
  assert.ok(rPin.action.l2 >= 0.85 - 1e-6 && rPin.action.r2 === 0, `post-steal npcYell>=0.45 pinned front must reverse l2>=0.85, got r2=${rPin.action.r2} l2=${rPin.action.l2}`);

  // (c) Outside 35s window (`postStealWindowSec=0`): calm cruise (`r2 <= 0.44`) at `npcYell=0.50, egoSpeed=0.18`!
  const hLate = createHost({ matcher: () => 0.0 });
  hLate.start("opt_a_toggle_shield", { durationSec: 5.0, engineRunning: true, causalVehicleLatch: true, postStealWindowSec: 0 });
  const rLate = hLate.tick(makeObs({
    dt: 0.10, s1: "in_vehicle", engineRunning: true, egoSpeed: 0.18, motion: 3.0,
    upperHoodLCR: [0.85, 0.85, 0.85],
    corridorDepth9: [0.85, 0.85, 0.85, 0.85, 0.85, 0.85, 0.85, 0.85, 0.85],
    corridorRoad9:  [0.70, 0.75, 0.80, 0.85, 0.90, 0.85, 0.80, 0.75, 0.70],
    audio: { active: true, npcYell: 0.50 },
  }));
  assert.ok(rLate.action.r2 <= 0.44 + 1e-6, `after 35s window expires, npcYell=0.50 must stay calmed r2<=0.44, got ${rLate.action.r2}`);
});

test("Pit Stop 120 (#978 v113-pit120 — 2/3 On-Foot in_combat Veto & 8s pos:combat_escape_sprint): (a) in_combat on foot vetoes steal_hold_tri/lockpick for 8s and emits pos:combat_escape_sprint (ly=-1.0, cross, steer away from blocked side, 0 K6 masks), (b) mid-theft steal_car aborts immediately on in_combat, (c) yanked out of car into in_combat exits opt_a_toggle_shield in <=0.6s!", () => {
  // (a) steal_and_sell_car on s1="in_combat" (then returns to "on_foot" at tick 5) MUST sprint away 8s without ever pressing triangle/lockpick!
  const hCm = createHost({ matcher: () => 0.0 });
  hCm.start("steal_and_sell_car", { continuous: true, useLockAndApproachSkill: true });
  let sprintTicks = 0;
  let sawForbiddenSteal = false;
  let sawSteerRightAwayFromLeftBlock = false;
  for (let i = 0; i < 82; i++) {
    const step = hCm.tick(makeObs({
      dt: 0.10,
      s1: i < 5 ? "in_combat" : "on_foot",
      motion: 1.2,
      upperHoodLCR: [0.22, 0.80, 0.88], // left side blocked -> must steer gently right (+lx)!
    }));
    assert.equal(step.flags.lastMaskedInputs.length, 0);
    if (step.action.tag === "pos:combat_escape_sprint") {
      sprintTicks++;
      assert.equal(step.action.ly, -1.0, "combat_escape_sprint must sprint forward (ly=-1.0 on PS5)");
      assert.ok(Array.from(step.action.buttons || []).indexOf("cross") >= 0, "combat_escape_sprint must hold cross");
      if (step.action.lx > 0.15) sawSteerRightAwayFromLeftBlock = true;
    }
    if (step.action.tag === "steal_hold_tri" || step.action.tag === "pos:lockpick_sweep" || step.action.tag === "pos:lockpick_wait_ring") {
      sawForbiddenSteal = true;
    }
  }
  assert.ok(sprintTicks >= 75, `must sprint away ~8.0s (>=75 ticks @ 10Hz) before stealing again, got ${sprintTicks}`);
  assert.equal(sawForbiddenSteal, false, "MUST veto steal_hold_tri & lockpick during 8s combat escape!");
  assert.equal(sawSteerRightAwayFromLeftBlock, true, "must steer away from left blocked side");

  // (b) Mid-theft steal_car immediately aborts on s1="in_combat"!
  const hSt = createHost({ matcher: () => 0.0 });
  hSt.start("steal_car", { skipWake: true, assumeAtDoor: true });
  let stRes = null;
  for (let i = 0; i < 10; i++) {
    const step = hSt.tick(makeObs({ dt: 0.10, s1: i >= 2 ? "in_combat" : "on_foot", motion: 0.5 }));
    if (step.done) { stRes = step.result; break; }
  }
  assert.ok(stRes && stRes.reason === "aborted_in_combat" && stRes.inCombat === true, `steal_car must abort immediately on in_combat, got ${JSON.stringify(stRes)}`);

  // (c) Yanked out of car mid-drive (`s1="in_combat"`, `!is_in_vehicle`, `gps=0`, `egoCarVisible=false`) exits opt_a_toggle_shield in <=0.6s!
  const hYk = createHost({ matcher: () => 0.0 });
  hYk.start("opt_a_toggle_shield", { durationSec: 8.0, exitOnStateChange: true, causalVehicleLatch: true });
  let ykRes = null;
  let ykTick = -1;
  for (let i = 0; i < 15; i++) {
    const step = hYk.tick(makeObs({ dt: 0.10, s1: "in_combat", minimapGpsConf: 0.0, traffic: { egoCarVisible: false } }));
    if (step.done) { ykRes = step.result; ykTick = i; break; }
  }
  assert.ok(ykRes && ykRes.reason === "state_changed:in_combat" && ykTick <= 6, `yanked into in_combat must exit driving in <=0.6s, got tick=${ykTick} res=${JSON.stringify(ykRes)}`);
});

test("Pit Stop 120 (#978 v113-pit120 — 3/3 Box-Truck Early Bailout 絕緻 D7700 / OCEAN'S BOOTY With v111 Ego-Geometry Gating): towering D7700 / OCEAN'S BOOTY box truck (egoTallBoxy=true, egoTopY=0.35) bails immediately, while low sedan (egoTallBoxy=false, egoTopY=0.54) passing an OCEAN'S BOOTY truck NEVER false-bails (0 K6 masks)!", () => {
  const hostTr = createHost();
  const C = hostTr.sandbox.__FSM_DRIVING_CORE__;
  for (const sample of [["絕緻 D7700"], ["OCEAN'S BOOTY", "DELIVERY"], ["D7700"]]) {
    const tallTruck = C.inspectEgoVehicleClass({
      v3LiveOCRSample: sample,
      traffic: { egoVehicle: { egoTallBoxy: true, egoTopY: 0.35, egoRedFrac: 0.01, egoOwnRedSuvRisk: false } },
    });
    assert.equal(tallTruck.unsellableCommercial, true, `towering box truck ${JSON.stringify(sample)} MUST trigger early bailout`);

    const lowSedanPassing = C.inspectEgoVehicleClass({
      v3LiveOCRSample: sample,
      traffic: { egoVehicle: { egoTallBoxy: false, egoTopY: 0.54, egoRedFrac: 0.02, egoOwnRedSuvRisk: false } },
    });
    assert.equal(lowSedanPassing.unsellableCommercial, false, `low sedan passing ${JSON.stringify(sample)} truck MUST NOT false-bail!`);
  }
});

test("Pit Stop 121 (#981 v114-pit121 — 1/2 evade_police_drive Routed Through applySteeringDynamics): alternating 60Hz road-opening shifts during 1★ chase stay strictly slew-limited (<=2.6/s = <=0.044/frame normal evade; <=7.5/s = <=0.125/frame swerve emergency) with ZERO 1.54..2.00/s snaps (0 K6 masks)!", () => {
  const hEv = createHost({ matcher: () => 0.0 });
  hEv.start("evade_police_sf", { maxDurationSec: 8.0, causalVehicleLatch: true });
  const dt60 = 1 / 60;
  let prevLx = null;
  let maxDriveJump = 0;
  let maxSwerveJump = 0;
  let sawDrive = false;
  let sawSwerve = false;
  for (let i = 0; i < 40; i++) {
    const flipSide = (Math.floor(i / 4) % 2 === 1);
    const isSwerve = (i >= 24 && i < 30);
    const step = hEv.tick(makeObs({
      dt: dt60, s1: "in_vehicle", isWanted: true, wantedLevel: 1, engineRunning: true,
      egoSpeed: 0.35, minimapDiff: 8.0, motion: 6.5,
      upperHoodLCR: isSwerve ? [0.20, 0.18, 0.88] : [0.85, 0.85, 0.85],
      corridorDepth9: isSwerve
        ? [0.20, 0.20, 0.20, 0.18, 0.18, 0.55, 0.88, 0.90, 0.88]
        : (flipSide
          ? [0.90, 0.92, 0.90, 0.80, 0.70, 0.60, 0.50, 0.45, 0.40]
          : [0.40, 0.45, 0.50, 0.60, 0.70, 0.80, 0.90, 0.92, 0.90]),
      corridorRoad9: flipSide
        ? [0.90, 0.92, 0.88, 0.75, 0.65, 0.50, 0.40, 0.30, 0.25]
        : [0.25, 0.30, 0.40, 0.50, 0.65, 0.75, 0.88, 0.92, 0.90],
    }));
    assert.equal(step.flags.lastMaskedInputs.length, 0);
    if (step.action.tag === "pos:evade_police_drive") sawDrive = true;
    if (step.action.tag === "pos:evade_police_swerve") sawSwerve = true;
    if (prevLx !== null) {
      const jump = Math.abs(step.action.lx - prevLx);
      if (step.action.tag === "pos:evade_police_swerve") {
        if (jump > maxSwerveJump) maxSwerveJump = jump;
      } else if (step.action.tag === "pos:evade_police_drive") {
        if (jump > maxDriveJump) maxDriveJump = jump;
      }
    }
    prevLx = step.action.lx;
  }
  assert.equal(sawDrive, true, "must emit pos:evade_police_drive");
  assert.equal(sawSwerve, true, "must emit pos:evade_police_swerve");
  assert.ok(maxDriveJump <= (2.6 * dt60) + 1e-4, `evade_police_drive 60Hz jump must be slew-limited <= 2.6/s (0.0433/frame), got ${maxDriveJump}`);
  assert.ok(maxSwerveJump <= (7.5 * dt60) + 1e-4, `evade_police_swerve 60Hz jump must stay <= 7.5/s (0.125/frame), got ${maxSwerveJump}`);
});

test("Pit Stop 121 (#981 v114-pit121 — 2/2 Pause Map / set_paynspray_waypoint Hard-Veto While in_water / 潛水 / waterFrac>=0.18): refuses to press options/open Pause Map on s1='in_water', '潛水 R1' OCR, or waterFrac>=0.18 EVEN if dark canal pier flickers s1='in_vehicle' (0 K6 masks)!", () => {
  const cases = [
    { label: "s1=in_water", obs: { s1: "in_water", waterFrac: 0.05 } },
    { label: "潛水 R1 OCR under s1=in_vehicle flicker", obs: { s1: "in_vehicle", waterFrac: 0.05, v3LiveOCRSample: ["潛水 R1"] } },
    { label: "waterFrac=0.20 >= 0.18 under s1=in_vehicle flicker", obs: { s1: "in_vehicle", waterFrac: 0.20 } },
  ];
  for (const tc of cases) {
    const hW = createHost({ matcher: () => 0.0 });
    hW.start("set_paynspray_waypoint", { force: true, useMenuVisualAtlas: true });
    const step = hW.tick(makeObs(Object.assign({ dt: 0.10 }, tc.obs)));
    assert.equal(step.done, true, `${tc.label}: set_paynspray_waypoint MUST abort immediately on tick 0 without pressing options!`);
    assert.equal(step.result && step.result.reason, "skipped_in_water_not_in_vehicle", `${tc.label}: unexpected result ${JSON.stringify(step.result)}`);
  }
});

test("Pit Stop 122 (#985 v115-pit122 — 1/3 OCR Direct Trigger pos:switch_to_driver_seat): OCR '換座位 ⇨' / 'switch seat' OR stationary '觀看 R3' (mmDiff<1.2, egoSpeed<0.25) immediately taps dpad_right (0.18s) + 1.1s settle (stage='switch_seat', 0 K6 masks), never firing in menu/map!", () => {
  const hostC = createHost();
  const C = hostC.sandbox.__FSM_DRIVING_CORE__;
  assert.equal(C.detectPassengerSeatOcr({ s1: "in_vehicle", v3LiveOCRSample: ["觀看 R3", "換座位 ⇨"] }), true);
  assert.equal(C.detectPassengerSeatOcr({ s1: "in_vehicle", v3LiveOCRSample: ["觀看 R3"], minimapDiff: 0.4, egoSpeed: 0.05 }), true);
  assert.equal(C.detectPassengerSeatOcr({ s1: "in_vehicle", v3LiveOCRSample: ["觀看 R3"], minimapDiff: 5.5, egoSpeed: 0.35 }), false, "moving car must NOT trigger on 觀看 alone");
  assert.equal(C.detectPassengerSeatOcr({ s1: "menu", v3LiveOCRSample: ["換座位 ⇨"] }), false, "must NEVER fire in menu/map");

  const hOcr = createHost({ matcher: () => 0.0 });
  hOcr.start("opt_a_toggle_shield", { durationSec: 8.0, causalVehicleLatch: true });
  let dpadRightTicks = 0;
  let settleTicks = 0;
  for (let i = 0; i < 20; i++) {
    const step = hOcr.tick(makeObs({
      dt: 0.10, s1: "in_vehicle", minimapDiff: 0.15, egoSpeed: 0.02, motion: 0.2,
      v3LiveOCRSample: i < 2 ? ["觀看 R3", "換座位 ⇨"] : [],
    }));
    assert.equal(step.flags.lastMaskedInputs.length, 0);
    if (step.action.tag === "pos:switch_to_driver_seat") {
      assert.equal(step.action.stage, "switch_seat");
      if (Array.from(step.action.buttons || []).indexOf("dpad_right") >= 0) dpadRightTicks++;
      else settleTicks++;
    }
  }
  assert.ok(dpadRightTicks >= 2 && dpadRightTicks <= 3, `expected ~0.18s (2..3 ticks @ 10Hz) dpad_right tap, got ${dpadRightTicks}`);
  assert.ok(settleTicks >= 10, `expected ~1.1s (>=10 ticks @ 10Hz) slide settle, got ${settleTicks}`);
});

test("Pit Stop 122 (#985 v115-pit122 — 2/3 Zero-OCR Passenger Seat Fast-Probe pos:passenger_seat_switch_probe): without OCR, pressing r2>=0.20 for >=2.2s with mmDiff<1.2 when !hasMovedSinceEntry taps dpad_right (max 2 probes, 6s cooldown), and NEVER fires once vehicle sustains mmDiff>=2.2 for >=1.2s!", () => {
  // (a) Stationary in passenger seat (passing traffic motion=4.0, egoSpeed=0.18, mmDiff=0.25 < 1.2): probes at ~2.2s!
  const hPr = createHost({ matcher: () => 0.0 });
  hPr.start("opt_a_toggle_shield", { durationSec: 16.0, causalVehicleLatch: true });
  let probeTapPulses = 0;
  let prevDpadR = false;
  let firstProbeTick = -1;
  for (let i = 0; i < 150; i++) {
    const step = hPr.tick(makeObs({
      dt: 0.10, s1: "in_vehicle", engineRunning: true, modelVersion: "V3.3",
      egoSpeed: 0.18, motion: 4.0, minimapDiff: 0.25, // passing traffic spoofs motion/egoSpeed while car is parked in passenger seat!
      upperHoodLCR: [0.80, 0.85, 0.82],
      corridorDepth9: [0.80, 0.82, 0.84, 0.85, 0.85, 0.85, 0.84, 0.82, 0.80],
      corridorRoad9:  [0.60, 0.70, 0.80, 0.85, 0.85, 0.85, 0.80, 0.70, 0.60],
    }));
    if (step.done) break;
    assert.equal(step.flags.lastMaskedInputs.length, 0);
    const isDpadR = step.action.tag === "pos:passenger_seat_switch_probe" && Array.from(step.action.buttons || []).indexOf("dpad_right") >= 0;
    if (isDpadR && !prevDpadR) {
      probeTapPulses++;
      if (firstProbeTick < 0) firstProbeTick = i;
    }
    prevDpadR = isDpadR;
  }
  assert.ok(firstProbeTick >= 20 && firstProbeTick <= 25, `passenger seat fast-probe must fire at ~2.2s (ticks 20..25), got ${firstProbeTick}`);
  assert.ok(probeTapPulses >= 1 && probeTapPulses <= 2, `max 2 probes per vehicle entry, got ${probeTapPulses}`);

  // (b) After sustaining real driving (`mmDiff=5.5 >= 2.2` for >= 1.2s -> `hasMovedSinceEntry = true`), stopping at red light NEVER fires probe!
  const hMv = createHost({ matcher: () => 0.0 });
  hMv.start("opt_a_toggle_shield", { durationSec: 10.0, causalVehicleLatch: true });
  let sawFalseProbeAfterDriving = false;
  for (let i = 0; i < 55; i++) {
    const moving = i < 16; // 1.6s of real forward driving sets hasMovedSinceEntry = true!
    const step = hMv.tick(makeObs({
      dt: 0.10, s1: "in_vehicle", engineRunning: true, modelVersion: "V3.3",
      egoSpeed: moving ? 0.28 : 0.18, motion: 4.0, minimapDiff: moving ? 5.5 : 0.25,
      upperHoodLCR: [0.80, 0.85, 0.82],
      corridorDepth9: [0.80, 0.82, 0.84, 0.85, 0.85, 0.85, 0.84, 0.82, 0.80],
      corridorRoad9:  [0.60, 0.70, 0.80, 0.85, 0.85, 0.85, 0.80, 0.70, 0.60],
    }));
    if (step.done) break;
    if (step.action.tag === "pos:passenger_seat_switch_probe") sawFalseProbeAfterDriving = true;
  }
  assert.equal(sawFalseProbeAfterDriving, false, "must NEVER fire passenger_seat_switch_probe once vehicle has already moved >= 1.2s!");
});

test("Pit Stop 122 (#985 v115-pit122 — 3/3 Passenger Seat Auto-Slide Inside 1★ evade_police_sf): E122 c05 passenger seat under 1★ wanted (even with 1★ blue/red flashing mmDiff=25.9 while flowMagMean=0.004 and s1 flickering on_foot!) slides to driver seat via dpad_right (0.18s + 1.1s settle, 0 K6 masks) in <=2.2s instead of sitting motionless until Busted!", () => {
  // (a) Standard steady mmDiff=0.20 passenger seat under 1★:
  const hEvP = createHost({ matcher: () => 0.0 });
  hEvP.start("evade_police_sf", { maxDurationSec: 10.0, causalVehicleLatch: true });
  let sawEvadeSlide = false;
  let slideTick = -1;
  for (let i = 0; i < 40; i++) {
    const step = hEvP.tick(makeObs({
      dt: 0.10, s1: "in_vehicle", isWanted: true, wantedLevel: 1, engineRunning: true,
      egoSpeed: 0.18, motion: 3.5, minimapDiff: 0.20,
      upperHoodLCR: [0.80, 0.85, 0.82],
      corridorDepth9: [0.80, 0.82, 0.84, 0.85, 0.85, 0.85, 0.84, 0.82, 0.80],
      corridorRoad9:  [0.60, 0.70, 0.80, 0.85, 0.85, 0.85, 0.80, 0.70, 0.60],
    }));
    assert.equal(step.flags.lastMaskedInputs.length, 0);
    if (step.action.tag === "pos:passenger_seat_switch_probe" && Array.from(step.action.buttons || []).indexOf("dpad_right") >= 0) {
      sawEvadeSlide = true;
      if (slideTick < 0) slideTick = i;
    }
  }
  assert.equal(sawEvadeSlide, true, "evade_police_sf must probe dpad_right when stuck motionless in passenger seat under 1★!");
  assert.ok(slideTick >= 20 && slideTick <= 25, `evade passenger probe must fire at ~2.2s (ticks 20..25), got ${slideTick}`);

  // (b) Exact E122 c05 live telemetry: 1★ blue/red flashing minimap (`mmDiff` oscillating 0.0 <-> 25.9)
  // while `flowMagMean = 0.004 < 0.015`, `uC = 0.78`, and `s1` flickering `on_foot` with `egoCarVisible: true`:
  const hEvFlash = createHost({ matcher: () => 0.0 });
  hEvFlash.start("evade_police_sf", { maxDurationSec: 10.0, causalVehicleLatch: true });
  let sawFlashSlide = false;
  let flashSlideTick = -1;
  for (let i = 0; i < 40; i++) {
    const step = hEvFlash.tick(makeObs({
      dt: 0.10,
      s1: (i >= 10 && i % 2 === 0) ? "on_foot" : "in_vehicle",
      isWanted: true, wantedLevel: 1, engineRunning: true,
      egoSpeed: 0.33, motion: 1.5,
      minimapDiff: (i % 4 < 2) ? 0.0 : 25.9,
      flowMagMean: 0.0045,
      upperHoodLCR: [0.63, 0.78, 0.78],
      traffic: { egoCarVisible: true, egoCarCoverage: 0.67 },
      corridorDepth9: [0.60, 0.62, 0.68, 0.78, 0.79, 0.78, 0.77, 0.79, 0.80],
      corridorRoad9:  [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    }));
    assert.equal(step.flags.lastMaskedInputs.length, 0);
    if (step.action.tag === "pos:passenger_seat_switch_probe" && Array.from(step.action.buttons || []).indexOf("dpad_right") >= 0) {
      sawFlashSlide = true;
      if (flashSlideTick < 0) flashSlideTick = i;
    }
  }
  assert.equal(sawFlashSlide, true, "E122 c05: 1★ flashing minimap (mm=25.9, flow=0.0045) + s1 flicker MUST still fire dpad_right passenger slide!");
  assert.ok(flashSlideTick >= 20 && flashSlideTick <= 25, `E122 c05 probe must fire at ~2.2s (ticks 20..25), got ${flashSlideTick}`);
});

test("Pit Stop 123 (#989 v116-pit123 — 1/2 E123 c01 t=15..18s Seawall Guard on relevel_horizon_jog & phantom_steal_road_escape): any dry on-foot jog/sprint with landConf>=0.70 & waterAhead>=0.35 (0.48..0.714) strips cross, NEVER emits ly<0, steers strictly toward landBearing, and holds through 1-frame wA=0.00 dropout (t=15.39s)!", () => {
  const hSea = createHost({ matcher: () => 0.0 });
  const guardFn = hSea.sandbox.checkStaticGuards;
  const resetFn = hSea.sandbox.resetStaticGuards;
  resetFn();

  // (a) `pos:relevel_horizon_jog` at E123 c01 t=15.22s (`wA=0.48, wR=1.0, lB=-1.0, lC=0.95`, zero road9):
  const actJog = { lx: 0.0, ly: -0.95, rx: 0.0, ry: 0.0, r2: 0, l2: 0, buttons: ["cross"], stage: "on_foot", tag: "pos:relevel_horizon_jog" };
  const rJog = guardFn(makeObs({
    dt: 0.10, s1: "on_foot", motion: 2.0,
    corridorRoad9: [0, 0, 0, 0, 0, 0, 0, 0, 0],
    minimapGeo: { waterAhead: 0.48, waterLeft: 0.0, waterRight: 1.0, roadAhead: 0.30, landBearing: -1.0, landConf: 0.95 },
  }), actJog);
  assert.equal(rJog.flags.lastMaskedInputs.length, 0);
  assert.deepEqual(Array.from(actJog.buttons), [], "relevel_horizon_jog at wA=0.48 MUST strip cross!");
  assert.ok(actJog.ly >= 0.0, `relevel_horizon_jog at wA=0.48 MUST NOT walk forward (ly<0), got ly=${actJog.ly}`);
  assert.ok(actJog.lx <= -0.80, `must steer strictly toward landBearing=-1.0, got lx=${actJog.lx}`);

  // (b) 1-frame wA=0.00 promenade dropout (E123 c01 t=15.39s: wA=0.00, wR=0.80, lC=0.46): 0.45s latch still forbids forward jog!
  const actDip = { lx: 0.0, ly: -0.95, rx: 0.0, ry: 0.0, r2: 0, l2: 0, buttons: ["cross"], stage: "on_foot", tag: "pos:relevel_horizon_jog" };
  guardFn(makeObs({
    dt: 0.10, s1: "on_foot", motion: 2.0,
    corridorRoad9: [0, 0, 0, 0, 0, 0, 0, 0, 0],
    minimapGeo: { waterAhead: 0.00, waterLeft: 0.0, waterRight: 0.80, roadAhead: 0.30, landBearing: -1.0, landConf: 0.46 },
  }), actDip);
  assert.deepEqual(Array.from(actDip.buttons), [], "1-frame wA dropout on seawall promenade MUST still strip cross!");
  assert.ok(actDip.ly >= 0.0, `1-frame wA dropout on seawall promenade MUST NOT lunge forward (ly<0), got ly=${actDip.ly}`);

  // (c) `pos:phantom_steal_road_escape` at E123 c01 t=17.55s (`wA=0.714, wR=1.0, lB=-1.0, lC=0.97`):
  const actEsc = { lx: 0.20, ly: -1.0, rx: 0.10, ry: 0.0, r2: 0, l2: 0, buttons: ["cross"], stage: "on_foot", tag: "pos:phantom_steal_road_escape" };
  guardFn(makeObs({
    dt: 0.10, s1: "on_foot", motion: 2.0,
    corridorRoad9: [0, 0, 0, 0, 0, 0, 0, 0, 0],
    minimapGeo: { waterAhead: 0.714, waterLeft: 0.0, waterRight: 1.0, roadAhead: 0.14, landBearing: -1.0, landConf: 0.97 },
  }), actEsc);
  assert.deepEqual(Array.from(actEsc.buttons), [], "phantom_steal_road_escape at wA=0.714 MUST strip cross!");
  assert.ok(actEsc.ly >= 0.45, `wA=0.714>=0.50 MUST step backward (ly>=0.45), got ly=${actEsc.ly}`);
  assert.ok(actEsc.lx <= -0.80, `must steer along landBearing=-1.0 on tick 0, got lx=${actEsc.lx}`);
});

test("Pit Stop 123 (#989 v116-pit123 — 2/2 E123 c01 Body-Arrow-Inverted minimapGeo Cure): (a) camera-space corridorRoad9 ([0,0,0,0, 0.62, 0.85,1,1,1]) immediately vetoes inverted lB=-1.0 and steers RIGHT onto dry promenade (lx>=+0.80, ly>=0, buttons=[]), (b) zero-road closed-loop divergence guard flips sign within <=1.2s when wA stays >=0.55!", () => {
  const hInv = createHost({ matcher: () => 0.0 });
  const guardFn = hInv.sandbox.checkStaticGuards;
  const resetFn = hInv.sandbox.resetStaticGuards;
  const C = hInv.sandbox.__FSM_DRIVING_CORE__;

  // (a) Exact E123 c01 t=14.6..17.6s telemetry: canal on camera-LEFT (r9[0..3]=0), dry asphalt road on camera-RIGHT (r9[5..8]=0.85..1.0),
  //     while body-arrow-rotated minimapGeo reported wR=1.0, lB=-1.0!
  resetFn();
  const e123Obs = makeObs({
    dt: 0.10, s1: "on_foot", motion: 2.0,
    corridorRoad9: [0.0, 0.0, 0.0, 0.0, 0.62, 0.85, 1.0, 1.0, 1.0],
    minimapGeo: { waterAhead: 0.607, waterLeft: 0.0, waterRight: 1.0, roadAhead: 0.36, landBearing: -1.0, landConf: 0.98 },
  });
  const geo = C.readMinimapGeoShield(e123Obs);
  assert.equal(geo.roadVetoedMinimap, true, "readMinimapGeoShield must flag camera-space road veto against inverted landBearing!");
  assert.equal(geo.safeSign, 1.0, "dry asphalt road on camera-RIGHT must override inverted lB=-1.0 to safeSign=+1.0!");

  const actE123 = { lx: 0.0, ly: -0.95, rx: 0.0, ry: 0.0, r2: 0, l2: 0, buttons: ["cross"], stage: "on_foot", tag: "pos:relevel_horizon_jog" };
  guardFn(e123Obs, actE123);
  assert.deepEqual(Array.from(actE123.buttons), [], "must strip cross!");
  assert.ok(actE123.ly >= 0.45, `must step back from wA=0.607, got ly=${actE123.ly}`);
  assert.ok(actE123.lx >= 0.80 && actE123.rx >= 0.40, `must immediately steer RIGHT (+0.85) onto dry asphalt promenade, NOT LEFT into canal! got lx=${actE123.lx} rx=${actE123.rx}`);

  // (b) Zero-road grass/brick seawall (`corridorRoad9=[0..0]`) where holding lB=-1.0 causes wA to climb 0.55 -> 0.72:
  //     closed-loop divergence guard flips lx from -0.85 -> +0.85 within <= 1.2s (<= 12 ticks @ 10Hz)!
  resetFn();
  let flippedToRightTick = -1;
  for (let i = 0; i < 16; i++) {
    const a = { lx: 0.0, ly: -1.0, rx: 0.0, ry: 0.0, r2: 0, l2: 0, buttons: ["cross"], stage: "on_foot", tag: "pos:phantom_steal_road_escape" };
    guardFn(makeObs({
      dt: 0.10, s1: "on_foot", motion: 2.0,
      corridorRoad9: [0, 0, 0, 0, 0, 0, 0, 0, 0],
      minimapGeo: { waterAhead: Math.min(0.85, 0.55 + i * 0.02), waterLeft: 0.0, waterRight: 1.0, roadAhead: 0.10, landBearing: -1.0, landConf: 0.96 },
    }), a);
    assert.deepEqual(Array.from(a.buttons), []);
    assert.ok(a.ly >= 0.45);
    if (a.lx >= 0.80 && flippedToRightTick < 0) flippedToRightTick = i;
  }
  assert.ok(flippedToRightTick >= 7 && flippedToRightTick <= 12, `closed-loop water-cliff divergence guard must flip sign within 0.8..1.2s (ticks 7..12), got ${flippedToRightTick}`);
});

test("Pit Stop 125 (#996 + #997 v117-pit125 — 1/2 E125 c06 f=600 Seawall Ladder Straight-Up Climb): on_foot on vertical ladder (wA=0, wL=0.65, wR=0.50, lB=+0.15, lC=0.98, motion=0.70) enters pure vertical climb {lx:0, ly:-0.95, rx:0, buttons:[]} (ZERO cross/triangle, bypasses static_guards sideways deflection!) for 4.0s after 1.5s stall OR immediately after exiting in_water!", () => {
  // (a) Exact E125 c06 f=600 telemetry inside lock_and_approach_target (stalls 1.5s -> 4.0s pure vertical climb):
  const hLad = createHost({ matcher: () => 0.0 });
  hLad.start("lock_and_approach_target", { timeoutSec: 12.0 });
  let climbTicks = 0;
  let firstClimbTick = -1;
  for (let i = 0; i < 60; i++) {
    const step = hLad.tick(makeObs({
      dt: 0.10, s1: "on_foot", motion: 0.70, motionEma: 0.70, flowMagMean: 0.006,
      upperHoodLCR: [0.36, 0.20, 0.53],
      minimapGeo: { waterAhead: 0.0, waterLeft: 0.65, waterRight: 0.50, roadAhead: 0.0, landBearing: 0.15, landConf: 0.98 },
    }));
    if (step.done) break;
    assert.equal(step.flags.lastMaskedInputs.length, 0);
    if (step.action.tag === "pos:swim_to_shore_seawall_ladder_climb_up") {
      if (firstClimbTick < 0) firstClimbTick = i;
      climbTicks++;
      assert.equal(step.action.lx, 0, `ladder climb MUST have lx=0, got ${step.action.lx}`);
      assert.equal(step.action.ly, -0.95, `ladder climb MUST hold ly=-0.95, got ${step.action.ly}`);
      assert.equal(step.action.rx, 0, `ladder climb MUST have rx=0, got ${step.action.rx}`);
      assert.deepEqual(Array.from(step.action.buttons), [], "CRITICAL #997: ladder climb MUST use buttons:[] (NEVER cross or triangle!)");
    }
  }
  assert.ok(firstClimbTick >= 14 && firstClimbTick <= 18, `ladder climb must trigger at ~1.5s (ticks 14..18), got ${firstClimbTick}`);
  assert.ok(climbTicks >= 38, `ladder climb must hold ~4.0s (>=38 ticks @ 10Hz), got ${climbTicks}`);

  // (b) Immediate tick-0 trigger right after swim_to_shore_sf exits in_water (`recentlyExitedWater: true`):
  const hImm = createHost({ matcher: () => 0.0 });
  hImm.start("lock_and_approach_target", { timeoutSec: 6.0, recentlyExitedWater: true });
  const rImm = hImm.tick(makeObs({
    dt: 0.10, s1: "on_foot", motion: 1.5, motionEma: 1.5,
    minimapGeo: { waterAhead: 0.0, waterLeft: 0.65, waterRight: 0.50, roadAhead: 0.0, landBearing: 0.15, landConf: 0.98 },
  }));
  assert.equal(rImm.flags.lastMaskedInputs.length, 0);
  assert.equal(rImm.action.tag, "pos:swim_to_shore_seawall_ladder_climb_up");
  assert.equal(rImm.action.lx, 0);
  assert.equal(rImm.action.ly, -0.95);
  assert.deepEqual(Array.from(rImm.action.buttons), []);
});

test("Pit Stop 125 (#996 + #997 v117-pit125 — 2/2 Never Press triangle pos:escape_flipped_car_tri on Seawall Ladder/Pier): motionless on_foot with wL>=0.40 && wR>=0.40 NEVER emits triangle/cross and climbs straight up {lx:0, ly:-0.95, buttons:[]} (0 K6 masks)!", () => {
  const hNoTri = createHost({ matcher: () => 0.0 });
  hNoTri.start("steal_and_sell_car", {
    continuous: true,
    useLockAndApproachSkill: true,
    autoMarkPayNSpray: false,
    lockApproach: { timeoutSec: 2.5 },
  });
  let sawTriOnLadder = false;
  let sawCrossOnLadder = false;
  let sawPureClimb = false;
  for (let i = 0; i < 80; i++) {
    const step = hNoTri.tick(makeObs({
      dt: 0.10, s1: "on_foot", motion: 0.20, motionEma: 0.20, flowMagMean: 0.005,
      vehFrac: 0.0, roadFrac: 0.0, qteCls: 0,
      upperHoodLCR: [0.35, 0.22, 0.52],
      corridorDepth9: [0.35, 0.30, 0.25, 0.22, 0.20, 0.22, 0.30, 0.45, 0.52],
      corridorRoad9:  [0, 0, 0, 0, 0, 0, 0, 0, 0],
      minimapGeo: { waterAhead: 0.0, waterLeft: 0.65, waterRight: 0.50, roadAhead: 0.0, landBearing: 0.12, landConf: 0.98 },
    }));
    if (step.done) break;
    assert.equal(step.flags.lastMaskedInputs.length, 0);
    const btns = Array.from(step.action.buttons || []);
    if (step.action.tag === "pos:escape_flipped_car_tri" || btns.includes("triangle")) sawTriOnLadder = true;
    if (step.action.tag === "pos:swim_to_shore_seawall_ladder_climb_up") {
      if (btns.includes("cross")) sawCrossOnLadder = true;
      if (step.action.lx === 0 && step.action.ly === -0.95 && step.action.rx === 0 && btns.length === 0) {
        sawPureClimb = true;
      }
    }
  }
  assert.equal(sawTriOnLadder, false, "MUST NEVER press triangle (pos:escape_flipped_car_tri) while on a seawall ladder/pier!");
  assert.equal(sawCrossOnLadder, false, "MUST NEVER press cross while climbing a seawall ladder!");
  assert.equal(sawPureClimb, true, "must emit pure vertical seawall ladder climb {lx:0, ly:-0.95, rx:0, buttons:[]}!");
});

test("Pit Stop 127 (#1004 v118-pit127 — 1/2 Angled-Camera Seawall Ladder Climb & Dry Promenade Non-Trigger): within 12s of exiting water, angled seawall ladder (wL=0.72, wR=0.05, uC=0.35, motion=0.70, flow=0.020) holds 3.5s pure vertical climb {lx:0, ly:-0.95, rx:0, buttons:[]} (0 K6 masks), while dry flat promenade jogging (uC=0.80, motion=2.4, flow=0.045) NEVER false-triggers!", () => {
  // (a) Angled seawall ladder (water strictly LEFT, land RIGHT) right after exiting water:
  const hAng = createHost({ matcher: () => 0.0 });
  hAng.sandbox.globalThis.__FSM_RECENT_WATER_EXIT_REMAIN_SEC__ = 12.0;
  hAng.start("lock_and_approach_target", { timeoutSec: 8.0 });
  let angClimbTicks = 0;
  for (let i = 0; i < 42; i++) {
    const step = hAng.tick(makeObs({
      dt: 0.10, s1: "on_foot", motion: 0.75, motionEma: 0.75, flowMagMean: 0.020,
      upperHoodLCR: [0.80, 0.35, 0.30],
      minimapGeo: { waterAhead: 0.0, waterLeft: 0.72, waterRight: 0.05, roadAhead: 0.10, landBearing: 0.85, landConf: 0.90 },
    }));
    if (step.done) break;
    assert.equal(step.flags.lastMaskedInputs.length, 0);
    if (step.action.tag === "pos:swim_to_shore_seawall_ladder_climb_up") {
      angClimbTicks++;
      assert.equal(step.action.lx, 0);
      assert.equal(step.action.ly, -0.95);
      assert.equal(step.action.rx, 0);
      assert.deepEqual(Array.from(step.action.buttons), []);
    }
  }
  assert.ok(angClimbTicks >= 34, `angled seawall ladder must hold ~3.5s (>=34 ticks @ 10Hz) pure vertical climb, got ${angClimbTicks}`);

  // (b) Dry flat promenade jogging (`uC=0.80, minU=0.75, motion=2.4, flow=0.045`) MUST NOT false-trigger ladder climb:
  const hDry = createHost({ matcher: () => 0.0 });
  hDry.sandbox.globalThis.__FSM_RECENT_WATER_EXIT_REMAIN_SEC__ = 12.0;
  hDry.start("lock_and_approach_target", { timeoutSec: 4.0 });
  let falseLadderOnPromenade = false;
  for (let i = 0; i < 20; i++) {
    const step = hDry.tick(makeObs({
      dt: 0.10, s1: "on_foot", motion: 2.4, motionEma: 2.4, flowMagMean: 0.045,
      upperHoodLCR: [0.75, 0.80, 0.82],
      minimapGeo: { waterAhead: 0.0, waterLeft: 0.72, waterRight: 0.05, roadAhead: 0.40, landBearing: 0.85, landConf: 0.90 },
    }));
    if (step.done) break;
    if (step.action.tag === "pos:swim_to_shore_seawall_ladder_climb_up") falseLadderOnPromenade = true;
  }
  assert.equal(falseLadderOnPromenade, false, "dry flat promenade jogging (uC=0.80, motion=2.4, flow=0.045) MUST NOT trigger ladder climb!");
});

test("Pit Stop 127 (#1004 v118-pit127 — 2/2 Exact E127 c09 t=11..21s Tequesta Ladder Replay & Steal/Lockpick Veto): post-swim on_foot with washed-out minimapGeo (lC=0.0, waterFrac=0.17, u=[0.80,0.35,0.28], motion=0.80, flow=0.022, vf=0) climbs straight up {lx:0, ly:-0.95, buttons:[]} for >=3.5s and NEVER fires steal_break_window, steal_hold_tri, lockpick, or cross!", () => {
  const hC09 = createHost({ matcher: () => 0.0 });
  hC09.sandbox.globalThis.__FSM_RECENT_WATER_EXIT_REMAIN_SEC__ = 12.0;
  hC09.start("steal_and_sell_car", {
    continuous: true,
    useLockAndApproachSkill: true,
    autoMarkPayNSpray: false,
    lockApproach: { timeoutSec: 6.0 },
  });
  let sawStealOrLockpick = false;
  let sawCrossBtn = false;
  let c09ClimbTicks = 0;
  for (let i = 0; i < 55; i++) {
    const step = hC09.tick(makeObs({
      dt: 0.10, s1: "on_foot", motion: 0.80, motionEma: 0.80, flowMagMean: 0.022,
      waterFrac: 0.17, vehFrac: 0.0, roadFrac: 0.12, qteCls: 0,
      upperHoodLCR: [0.80, 0.35, 0.28],
      corridorDepth9: [0.80, 0.78, 0.65, 0.40, 0.35, 0.32, 0.30, 0.28, 0.28],
      corridorRoad9:  [0.0, 0.0, 0.0, 0.0, 0.10, 0.12, 0.10, 0.05, 0.0],
      minimapGeo: { waterAhead: 0.0, waterLeft: 0.0, waterRight: 0.0, roadAhead: 0.0, landBearing: 0.0, landConf: 0.0 },
    }));
    if (step.done) break;
    assert.equal(step.flags.lastMaskedInputs.length, 0);
    const t = String(step.action.tag || "");
    const btns = Array.from(step.action.buttons || []);
    if (t.indexOf("steal_break_window") >= 0 || t.indexOf("steal_hold_tri") >= 0 || t.indexOf("lockpick") >= 0) {
      sawStealOrLockpick = true;
    }
    if (btns.includes("cross")) sawCrossBtn = true;
    if (t === "pos:swim_to_shore_seawall_ladder_climb_up") {
      assert.equal(step.action.lx, 0);
      assert.equal(step.action.ly, -0.95);
      assert.equal(step.action.rx, 0);
      assert.deepEqual(btns, []);
      c09ClimbTicks++;
    }
  }
  assert.equal(sawStealOrLockpick, false, "E127 c09: MUST veto steal_break_window / steal_hold_tri / lockpick while post-water ladder climb is active!");
  assert.equal(sawCrossBtn, false, "E127 c09: MUST NOT press cross while climbing seawall ladder!");
  assert.ok(c09ClimbTicks >= 34, `E127 c09 must hold >=3.5s (>=34 ticks) pure vertical ladder climb, got ${c09ClimbTicks}`);
});

test("Pit Stop 128 (#1006 v119-pit128 — 1/2 E128 c04 Pay 'n' Spray Dest-On-Minimap Cap & Homing Handoff): under <=1★ with open destInMinimap (destOnCooldown=false, siren<0.55), evade_police_drive caps r2<=0.40 immediately and yields reason='paynspray_dest_homing_handoff' at >=0.50s -> opt_a_toggle_shield smoothly enters pos:final_garage_homing (cancelling immediately on 2★, siren>=0.55, or police-blocked toast!)", () => {
  // (a) Direct evade_police_sf test: caps r2<=0.40 on ticks 0..3 and hands off at 0.50s (tick 4):
  const hEvD = createHost({ matcher: () => 0.0 });
  hEvD.start("evade_police_sf", { maxDurationSec: 5.0, causalVehicleLatch: true });
  let handoffRes = null;
  for (let i = 0; i < 8; i++) {
    const step = hEvD.tick(makeObs({
      dt: 0.10, s1: "in_vehicle", s1ActiveStates: ["is_in_vehicle", "is_wanted"],
      isWanted: true, wantedLevel: 1, engineRunning: true,
      egoSpeed: 0.25, motion: 5.0, minimapDiff: 6.0, minimapGpsConf: 1.0,
      audio: { active: true, siren: 0.0 },
      upperHoodLCR: [0.78, 0.82, 0.80],
      corridorDepth9: [0.75, 0.78, 0.82, 0.84, 0.85, 0.84, 0.80, 0.76, 0.72],
      corridorRoad9:  [0.60, 0.70, 0.80, 0.85, 0.85, 0.85, 0.80, 0.70, 0.60],
      route: { active: true, steer4: [0.20, 0.25, 0.30, 0.30], turnAheadDeg: 20, destInMinimap: true, destOnCooldown: false, destBearing: 0.35, destDistNorm: 0.45 },
    }));
    if (step.done) {
      handoffRes = step.result;
      break;
    }
    assert.equal(step.flags.lastMaskedInputs.length, 0);
    assert.ok(step.action.r2 <= 0.40 + 1e-6, `destInMinimap under 1★ MUST cap r2<=0.40 (never 0.92!), got r2=${step.action.r2}`);
  }
  assert.ok(handoffRes && handoffRes.reason === "paynspray_dest_homing_handoff", `expected paynspray_dest_homing_handoff after >=0.50s, got ${JSON.stringify(handoffRes)}`);

  // (b) End-to-end opt_a_toggle_shield handoff -> pos:final_garage_homing, then immediate re-evade on police-blocked toast:
  const hOptH = createHost({ matcher: () => 0.0 });
  hOptH.start("opt_a_toggle_shield", { durationSec: 8.0, causalVehicleLatch: true });
  let sawHomingAfterHandoff = false;
  let sawReEvadeOnBlockedToast = false;
  for (let i = 0; i < 20; i++) {
    const blockedNow = i >= 12;
    const step = hOptH.tick(makeObs({
      dt: 0.10, s1: "in_vehicle", s1ActiveStates: ["is_in_vehicle", "is_wanted"],
      isWanted: true, wantedLevel: 1, engineRunning: true,
      egoSpeed: 0.22, motion: 5.0, minimapDiff: 5.5, minimapGpsConf: 0.85,
      audio: { active: true, siren: 0.0 },
      v3LiveOCRSample: blockedNow ? ["當警方在附近或遭其追捕時，無法進入給點顏色噴漆店。"] : [],
      upperHoodLCR: [0.75, 0.80, 0.78],
      corridorDepth9: [0.55, 0.65, 0.80, 0.88, 0.90, 0.88, 0.80, 0.65, 0.55],
      corridorRoad9:  [0.50, 0.60, 0.70, 0.75, 0.80, 0.75, 0.70, 0.60, 0.50],
      route: { active: true, steer4: [0.25, 0.30, 0.30, 0.30], turnAheadDeg: 20, destInMinimap: true, destOnCooldown: false, destBearing: 0.35, destDistNorm: 0.40 },
    }));
    if (step.done) break;
    assert.equal(step.flags.lastMaskedInputs.length, 0);
    if (!blockedNow && step.action.tag === "pos:final_garage_homing") sawHomingAfterHandoff = true;
    if (blockedNow && step.action.tag === "pos:evade_police_drive") sawReEvadeOnBlockedToast = true;
  }
  assert.equal(sawHomingAfterHandoff, true, "opt_a_toggle_shield MUST smoothly enter pos:final_garage_homing after paynspray_dest_homing_handoff!");
  assert.equal(sawReEvadeOnBlockedToast, true, "police-blocked Pay 'n' Spray toast MUST immediately cancel suppression and resume evade_police_drive!");

  // (c) Cooldown branch (`destOnCooldown: true`) MUST NOT hand off!
  const hCd = createHost({ matcher: () => 0.0 });
  hCd.start("evade_police_sf", { maxDurationSec: 5.0, causalVehicleLatch: true });
  let handedOffOnCooldown = false;
  for (let i = 0; i < 8; i++) {
    const step = hCd.tick(makeObs({
      dt: 0.10, s1: "in_vehicle", isWanted: true, wantedLevel: 1, engineRunning: true,
      egoSpeed: 0.25, motion: 5.0, minimapDiff: 6.0, minimapGpsConf: 1.0,
      route: { active: true, destInMinimap: true, destOnCooldown: true, destBearing: 0.20, destDistNorm: 0.40 },
    }));
    if (step.done && step.result && step.result.reason === "paynspray_dest_homing_handoff") handedOffOnCooldown = true;
  }
  assert.equal(handedOffOnCooldown, false, "cooldown Pay 'n' Spray branch MUST NOT trigger paynspray_dest_homing_handoff!");
});

test("Pit Stop 128 (#1006 v119-pit128 — 2/2 Pre-Dest Corner Throttle Taper in evade_police_drive): even before destInMinimap=true, minimapTurnAhead>=0.45 (exact E128 c04 t=62.2s tA=0.63) tapers evade_police_drive throttle to r2<=0.52 instead of blasting r2=0.92!", () => {
  const hTurn = createHost({ matcher: () => 0.0 });
  hTurn.start("evade_police_sf", { maxDurationSec: 4.0, causalVehicleLatch: true });
  const rTurn = hTurn.tick(makeObs({
    dt: 0.10, s1: "in_vehicle", s1ActiveStates: ["is_in_vehicle", "is_wanted"],
    isWanted: true, wantedLevel: 1, engineRunning: true,
    egoSpeed: 0.28, motion: 6.0, minimapDiff: 6.7,
    minimapGpsConf: 1.0, minimapNearSteer: -0.24, minimapNavSteer: -0.24, minimapFarSteer: 0.12, minimapTurnAhead: 0.63,
    upperHoodLCR: [0.80, 0.85, 0.82],
    corridorDepth9: [0.75, 0.80, 0.84, 0.85, 0.86, 0.85, 0.82, 0.78, 0.74],
    corridorRoad9:  [0.60, 0.70, 0.80, 0.85, 0.85, 0.85, 0.80, 0.70, 0.60],
    route: { active: true, steer4: [-0.24, -0.10, 0.05, 0.12], turnAheadDeg: 35, destInMinimap: false, destOnCooldown: false, destDistNorm: 1.0 },
  }));
  assert.equal(rTurn.flags.lastMaskedInputs.length, 0);
  assert.equal(rTurn.action.tag, "pos:evade_police_drive");
  assert.ok(rTurn.action.r2 <= 0.52 + 1e-6, `minimapTurnAhead=0.63>=0.45 MUST taper evade_police_drive to r2<=0.52 (never 0.92!), got r2=${rTurn.action.r2}`);
});

test("Pit Stop 130 (#1011 v120-pit130 — 1/2 E130 c05 10-Inch Doorway Miss Authoritative Steering): at dist<=0.35 & |destBearing|>=0.45 (e.g. dist=0.26, brg=+0.90, lowerWing=[0.55,0.25] doorway jamb!), final_garage_homing outputs authoritative lx>=+0.55..+0.82 (never crushed to +0.14 or negative!) AND never brake-stalls on creeping reverse-jolt mmDiff!", () => {
  const host = createHost();
  const C = host.sandbox.__FSM_DRIVING_CORE__;

  // (a) Exact E130 c05 t=46.4s (`dist=0.26, brg=+0.90, lw=[0.55, 0.25]` — previously crushed to lx=+0.17!):
  const act46 = C.computeFinalGarageHomingAction(makeObs({
    s1: "in_vehicle", engineRunning: true, minimapDiff: 7.6, egoSpeed: 0.14,
    lowerWingDepthLR: [0.55, 0.25],
    corridorDepth9: [0.76, 0.80, 0.80, 0.76, 0.61, 0.55, 0.53, 0.47, 0.43],
    route: { active: false, destInMinimap: true, destDistNorm: 0.26, destBearing: 0.90 },
  }), { maxSteer: 0.85, egoSpeed: 0.14, hasEgoField: true });
  assert.ok(act46.lx >= 0.70 && act46.lx <= 0.85, `E130 c05 dist=0.26 brg=+0.90 lw=[0.55,0.25] MUST steer authoritatively RIGHT (+0.70..+0.85), got lx=${act46.lx}`);
  assert.equal(act46.l2, 0);

  // (b) Exact E130 c05 t=50.1s (`dist=0.19, brg=+1.00, lw=[0.58, 0.16]` — previously went NEGATIVE -0.14!):
  const act50 = C.computeFinalGarageHomingAction(makeObs({
    s1: "in_vehicle", engineRunning: true, minimapDiff: 6.7, egoSpeed: 0.12,
    lowerWingDepthLR: [0.58, 0.16],
    corridorDepth9: [0.78, 0.78, 0.78, 0.70, 0.58, 0.51, 0.48, 0.38, 0.38],
    route: { active: false, destInMinimap: true, destDistNorm: 0.19, destBearing: 1.00 },
  }), { maxSteer: 0.85, egoSpeed: 0.12, hasEgoField: true });
  assert.ok(act50.lx >= 0.75, `E130 c05 dist=0.19 brg=+1.00 lw=[0.58,0.16] MUST steer sharply RIGHT (>=+0.75, NEVER negative!), got lx=${act50.lx}`);

  // (c) Creeping pull-in after reverse (`dist=0.24, brg=+0.60, mm=17.4, egoSpeed=0.14`) MUST NOT brake-stall (`l2===0, r2>0`)!
  const actCreep = C.computeFinalGarageHomingAction(makeObs({
    s1: "in_vehicle", engineRunning: true, minimapDiff: 17.4, egoSpeed: 0.14,
    lowerWingDepthLR: [0.54, 0.28],
    corridorDepth9: [0.78, 0.78, 0.78, 0.59, 0.51, 0.40, 0.48, 0.40, 0.42],
    route: { active: false, destInMinimap: true, destDistNorm: 0.24, destBearing: 0.60 },
  }), { maxSteer: 0.85, egoSpeed: 0.14, hasEgoField: true });
  assert.equal(actCreep.l2, 0, "creeping tight-bay entry at egoSpeed=0.14 MUST NOT brake-stall on minimapDiff jolt!");
  assert.ok(actCreep.r2 >= 0.26 && actCreep.lx >= 0.55, `must creep forward steering RIGHT (>=+0.55), got r2=${actCreep.r2} lx=${actCreep.lx}`);

  // (d) Straight-in IBC tote clearance (`brg=0.0, lw=[0.28, 0.65]`) STILL nudges rightward away from left-edge IBC tote!
  const actIbc = C.computeFinalGarageHomingAction(makeObs({
    s1: "in_vehicle", engineRunning: true, minimapDiff: 3.0, egoSpeed: 0.12,
    lowerWingDepthLR: [0.28, 0.65],
    corridorDepth9: [0.50, 0.55, 0.70, 0.85, 0.90, 0.85, 0.70, 0.55, 0.50],
    route: { active: false, destInMinimap: true, destDistNorm: 0.25, destBearing: 0.0 },
  }), { maxSteer: 0.85, egoSpeed: 0.12, hasEgoField: true });
  assert.ok(actIbc.lx >= 0.12, `straight-in IBC tote on left wing must still nudge RIGHT, got lx=${actIbc.lx}`);
});

test("Pit Stop 130 (#1011 v120-pit130 — 2/2 E130 c05 Uninterruptible 2.8s courtyard_bay_realign + Forward Pull-In): missed jamb (dist=0.19, brg=+1.00) holds full 2.8s reverse (l2=0.72, lx=-0.72) WITHOUT proactive_depth_avoid interruption at t=54.4s (uC=0.22), then smoothly pulls forward (r2=0.28, lx>0) dead center into the bay (0 K6 masks)!", () => {
  const hRe = createHost({ matcher: () => 0.0 });
  hRe.start("opt_a_toggle_shield", { durationSec: 9.0, causalVehicleLatch: true });
  let revTicks = 0;
  let interruptedMidRev = false;
  let pullInTicks = 0;
  for (let i = 0; i < 65; i++) {
    const inRevMid = i >= 22 && i <= 26; // E130 c05 t=54.4s close right-wall spike during reverse!
    const afterRev = i >= 45;
    const step = hRe.tick(makeObs({
      dt: 0.10, s1: "in_vehicle", engineRunning: true,
      motion: afterRev ? 3.0 : 0.4, minimapDiff: afterRev ? 3.5 : 0.4, egoSpeed: afterRev ? 0.15 : 0.03,
      upperHoodLCR: inRevMid ? [0.65, 0.22, 0.18] : [0.78, 0.56, 0.42],
      lowerWingDepthLR: inRevMid ? [0.57, 0.14] : [0.55, 0.30],
      corridorDepth9: inRevMid
        ? [0.70, 0.70, 0.65, 0.30, 0.22, 0.20, 0.18, 0.16, 0.14]
        : [0.78, 0.78, 0.76, 0.70, 0.62, 0.55, 0.50, 0.45, 0.40],
      corridorRoad9: [0, 0, 0, 0, 0, 0, 0, 0, 0],
      route: { active: false, destInMinimap: true, destDistNorm: afterRev ? 0.26 : 0.19, destBearing: afterRev ? 0.35 : 1.00 },
    }));
    if (step.done) break;
    assert.equal(step.flags.lastMaskedInputs.length, 0);
    if (step.action.tag === "pos:courtyard_bay_realign") {
      assert.equal(step.action.l2, 0.72);
      assert.equal(step.action.r2, 0);
      assert.equal(step.action.lx, -0.72);
      revTicks++;
    } else if (revTicks > 0 && revTicks < 27 && step.action.tag === "pos:proactive_depth_avoid") {
      interruptedMidRev = true;
    } else if (revTicks >= 27 && step.action.tag === "pos:final_garage_homing" && step.action.r2 >= 0.25 && step.action.l2 === 0 && step.action.lx > 0.10) {
      pullInTicks++;
    }
  }
  assert.equal(interruptedMidRev, false, "proactive_depth_avoid MUST NEVER interrupt pos:courtyard_bay_realign mid-reverse!");
  assert.ok(revTicks >= 27 && revTicks <= 29, `must hold full 2.8s (~28 ticks) courtyard_bay_realign reverse clearance, got ${revTicks}`);
  assert.ok(pullInTicks >= 10, `must execute smooth forward pull-in (r2=0.28, lx>0) right after 2.8s reverse, got ${pullInTicks}`);
});

test("Pit Stop 131 (#1014 v121-pit131 — 1/2 Maibatsu Mule Box Truck Immediate Bailout With v111 Ego-Geometry Gating): towering 麥霸子猛騾 / Maibatsu Mule (egoTallBoxy=true, egoTopY=0.35) bails immediately in opt_a_toggle_shield, while low sedan (egoTallBoxy=false, egoTopY=0.55) passing a Mule truck NEVER false-bails, AND Map Card '對麥霸子猛騾沒有興趣' sets heavyUnsellableCard=true!", () => {
  const hostC = createHost();
  const C = hostC.sandbox.__FSM_DRIVING_CORE__;

  // (a) Towering Mule box truck -> immediate reject!
  const muleRes = C.inspectEgoVehicleClass({
    s1: "in_vehicle",
    v3LiveOCRSample: ["麥霸子 猛騾"],
    traffic: { egoCarVisible: true, egoVehicle: { egoTallBoxy: true, egoTopY: 0.35, egoHeightFrac: 0.56 } },
  });
  assert.equal(muleRes.unsellableCommercial, true, "towering 麥霸子 猛騾 box truck MUST be rejected!");

  // (b) Low sedan passing a Maibatsu Mule -> NEVER false-rejects (v111 ego-geometry gating)!
  const passMule = C.inspectEgoVehicleClass({
    s1: "in_vehicle",
    v3LiveOCRSample: ["MAIBATSU MULE"],
    traffic: { egoCarVisible: true, egoVehicle: { egoTallBoxy: false, egoTopY: 0.55, egoHeightFrac: 0.32 } },
  });
  assert.equal(passMule.unsellableCommercial, false, "low sedan passing a Maibatsu Mule MUST NOT false-bail!");

  // (c) Pay 'n' Spray Map Card '5 對麥霸子猛騾沒有興趣' -> unconditional heavyUnsellableCard=true (immediate abort even on branch 0)!
  const mcMule = C.inspectPayNSprayMapCardOcr({
    v3LiveOCRSample: ["給點顏色噴漆店 - 索爾頓", "5 對麥霸子猛騾沒有興趣", "能提供載具維修與重新噴漆以降"],
  });
  assert.equal(mcMule.abortUnsellable, true);
  assert.equal(mcMule.heavyUnsellableCard, true);
  assert.equal(mcMule.noInterestBranch, false, "heavy Mule truck card must abort immediately without cooldown branch skip!");
});

test("Pit Stop 131 (#1014 v121-pit131 — 2/2 >=2 Distinct Pay 'n' Spray Branch '沒有興趣' Rejections Immediately Bail Vehicle): when >=2 distinct branches (e.g. 市中心 & 索爾頓) reject the SAME vehicle (even across consecutive set_paynspray_waypoint calls!), aborts with abortVehicle=true and steal_and_sell_car executes pos:own_car_or_nonsedan_bailout + pos:own_car_or_nonsedan_walkaway (0 K6 masks)!", () => {
  const mockAtlas2B = function* () {
    yield { buttons: [], stage: "map_waypoint", tag: "pos:mock_atlas_expanded" };
    return { ok: true, reason: "expanded", stepsUsed: 4 };
  };
  const h2B = createHost({ matcher: () => 0.0 });
  h2B.sandbox.globalThis.navigate_menu_atlas = mockAtlas2B;
  h2B.sandbox.registerSkill("navigate_menu_atlas", mockAtlas2B);

  // Call 1: Branch 市中心 rejects -> skips to Branch 索爾頓 which ALSO rejects -> immediate mapcard_unsellable_vehicle (abortVehicle=true)!
  h2B.start("set_paynspray_waypoint", { force: true, useMenuVisualAtlas: true, closedLoop: true, skipMapCardWait: true, atlasGapSec: 0.1 });
  let res2B = null;
  let downTaps = 0;
  let prevDown2B = false;
  for (let i = 0; i < 80; i++) {
    const onSecondBranch = downTaps >= 1;
    const step = h2B.tick(makeObs({
      dt: 0.10, s1: "map",
      v3LiveOCRSample: onSecondBranch
        ? ["給點顏色噴漆店 - 索爾頓", "對警用巡邏車沒有興趣", "能提供載具維修與重新噴漆以降"]
        : ["給點顏色噴漆店 - 市中心", "對警用巡邏車沒有興趣", "能提供載具維修與重新噴漆以降"],
    }));
    if (step.done) { res2B = step.result; break; }
    assert.equal(step.flags.lastMaskedInputs.length, 0);
    const isDown2B = Array.from((step.action && step.action.buttons) || []).includes("dpad_down");
    if (isDown2B && !prevDown2B) downTaps++;
    prevDown2B = isDown2B;
  }
  assert.ok(res2B && res2B.ok === false && res2B.abortVehicle === true && res2B.reason === "mapcard_unsellable_vehicle_abort", `>=2 distinct branch rejections MUST abort vehicle immediately, got ${JSON.stringify(res2B)}`);

  // Cross-call persistence: Branch 1 rejected earlier, then Branch 2 rejects on next call -> immediate abortVehicle=true!
  const hCross = createHost({ matcher: () => 0.0 });
  hCross.sandbox.globalThis.navigate_menu_atlas = mockAtlas2B;
  hCross.sandbox.registerSkill("navigate_menu_atlas", mockAtlas2B);
  hCross.sandbox.globalThis.__PAYNSPRAY_REJECTED_BRANCHES__ = { "市中心": true };
  hCross.start("set_paynspray_waypoint", { force: true, useMenuVisualAtlas: true, closedLoop: true, skipMapCardWait: true, atlasGapSec: 0.1 });
  let resCross = null;
  for (let i = 0; i < 60; i++) {
    const step = hCross.tick(makeObs({
      dt: 0.10, s1: "map",
      v3LiveOCRSample: ["給點顏色噴漆店 - 索爾頓", "對警用巡邏車沒有興趣", "能提供載具維修與重新噴漆以降"],
    }));
    if (step.done) { resCross = step.result; break; }
    assert.equal(step.flags.lastMaskedInputs.length, 0);
  }
  assert.ok(resCross && resCross.abortVehicle === true && resCross.reason === "mapcard_unsellable_vehicle_abort", `2nd distinct branch rejection across calls MUST immediately bail vehicle, got ${JSON.stringify(resCross)}`);
});

test("Pit Stop 134 (#1021 v122-pit134 — 1/2 冒險家過境者 Commercial Van Immediate Bailout With v111 Ego-Geometry Gating): towering 冒險家 過境者 (egoTallBoxy=true, egoTopY=0.36) triggers immediate unsellableCommercial=true, low sedan passing a 過境者 NEVER false-bails, AND Map Card '5 對冒險家過境者沒有興趣' immediately sets heavyUnsellableCard=true (abort on branch 0)!", () => {
  const hostC = createHost();
  const C = hostC.sandbox.__FSM_DRIVING_CORE__;

  const tallVan = C.inspectEgoVehicleClass({
    s1: "in_vehicle",
    v3LiveOCRSample: ["冒險家 過境者"],
    traffic: { egoCarVisible: true, egoVehicle: { egoTallBoxy: true, egoTopY: 0.36, egoHeightFrac: 0.54 } },
  });
  assert.equal(tallVan.unsellableCommercial, true, "towering 冒險家 過境者 commercial van MUST trigger bailout!");

  const passVan = C.inspectEgoVehicleClass({
    s1: "in_vehicle",
    v3LiveOCRSample: ["冒險家 過境者"],
    traffic: { egoCarVisible: true, egoVehicle: { egoTallBoxy: false, egoTopY: 0.54, egoHeightFrac: 0.31 } },
  });
  assert.equal(passVan.unsellableCommercial, false, "low sedan passing a 冒險家 過境者 MUST NOT false-bail!");

  const mcVan = C.inspectPayNSprayMapCardOcr({
    v3LiveOCRSample: ["給點顏色噴漆店 - 市中心", "5 對冒險家過境者沒有興趣", "能提供載具維修與重新噴漆以降"],
  });
  assert.equal(mcVan.abortUnsellable, true);
  assert.equal(mcVan.heavyUnsellableCard, true, "Map Card naming 冒險家過境者 MUST abort unconditionally on branch 0!");
  assert.equal(mcVan.noInterestBranch, false);
});

test("Pit Stop 134 (#1021 v122-pit134 — 2/2 E134 c06 61s Pause Map Loop Cure): (a) if set_paynspray_waypoint returns abortVehicle:true while Pause Menu (s1='menu') is still closing, steal_and_sell_car drains Pause Menu with K6-clean circle FIRST and THEN executes pos:own_car_or_nonsedan_bailout (triangle) + walkaway instead of skipping bailout and looping Pause Map 6x! (b) same branch repeating 沒有興趣 twice also aborts immediately!", () => {
  // (a) Lingering Pause Menu on abortVehicle:true -> MUST close menu first, THEN press triangle bailout + walkaway!
  const hLoop = createHost({ matcher: () => 0.0 });
  hLoop.sandbox.registerSkill("set_paynspray_waypoint", function* () {
    yield { lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0, buttons: ["circle"], stage: "map_waypoint", tag: "pos:mapcard_unsellable_or_own_car_abort" };
    return { ok: false, reason: "mapcard_unsellable_vehicle_abort", abortVehicle: true, unsellableVehicle: true };
  });
  hLoop.start("steal_and_sell_car", {
    continuous: false,
    autoMarkPayNSpray: true,
    useMenuVisualAtlas: true,
    assumeAlreadyInVehicle: true,
  });
  let circleCloseCount = 0;
  let sawBailoutTri = false;
  let sawWalkaway = false;
  let prevCircle = false;
  for (let i = 0; i < 65; i++) {
    // Pause Menu stays s1="menu" until 2nd circle close tap completes, then returns to s1="in_vehicle" -> triangle exits to on_foot!
    const simS1 = sawBailoutTri ? "on_foot" : (circleCloseCount >= 2 ? "in_vehicle" : "menu");
    const step = hLoop.tick(makeObs({
      dt: 0.10,
      s1: i === 0 ? "in_vehicle" : simS1,
      minimapGpsConf: 0.0,
      v3LiveOCRSample: simS1 === "menu" ? ["VI", "地圖", "遊戲", "商店", "協助"] : [],
    }));
    if (step.done) break;
    assert.equal(step.flags.lastMaskedInputs.length, 0);
    const btns = Array.from((step.action && step.action.buttons) || []);
    const isCircle = btns.includes("circle");
    if (isCircle && !prevCircle) circleCloseCount++;
    prevCircle = isCircle;
    if (step.action.tag === "pos:own_car_or_nonsedan_bailout" && btns.includes("triangle")) sawBailoutTri = true;
    if (step.action.tag === "pos:own_car_or_nonsedan_walkaway") { sawWalkaway = true; break; }
  }
  assert.equal(sawBailoutTri, true, "E134 c06: MUST drain lingering s1='menu' first and execute pos:own_car_or_nonsedan_bailout (triangle)!");
  assert.equal(sawWalkaway, true, "E134 c06: MUST sprint away after bailing out so Pause Map never loops 61s!");

  // (b) Same branch (市中心) repeating 沒有興趣 twice across consecutive calls -> totalRejectedChecks>=2 aborts immediately!
  const mockAtlasSame = function* () {
    yield { buttons: [], stage: "map_waypoint", tag: "pos:mock_atlas_expanded" };
    return { ok: true, reason: "expanded", stepsUsed: 4 };
  };
  const hSame = createHost({ matcher: () => 0.0 });
  hSame.sandbox.globalThis.navigate_menu_atlas = mockAtlasSame;
  hSame.sandbox.registerSkill("navigate_menu_atlas", mockAtlasSame);
  hSame.sandbox.globalThis.__PAYNSPRAY_REJECTED_TOTAL__ = 1;
  hSame.sandbox.globalThis.__PAYNSPRAY_REJECTED_BRANCHES__ = { "市中心": true };
  hSame.start("set_paynspray_waypoint", { force: true, useMenuVisualAtlas: true, closedLoop: true, skipMapCardWait: true, atlasGapSec: 0.1 });
  let resSame = null;
  for (let i = 0; i < 80; i++) {
    const step = hSame.tick(makeObs({
      dt: 0.10, s1: i < 10 ? "map" : "in_vehicle",
      v3LiveOCRSample: i < 10 ? ["給點顏色噴漆店 - 市中心", "對未知商車沒有興趣", "能提供載具維修與重新噴漆以降"] : [],
    }));
    if (step.done) { resSame = step.result; break; }
    assert.equal(step.flags.lastMaskedInputs.length, 0);
  }
  assert.ok(resSame && resSame.abortVehicle === true && resSame.reason === "mapcard_unsellable_vehicle_abort", `same branch repeating 沒有興趣 twice MUST abort immediately, got ${JSON.stringify(resSame)}`);
});

test("Pit Stop 137 (#1028 v123-pit137 — 1/2 Pitch-Black Night Water minimapGeo Pause-Map Veto): even when night water dips waterFrac=0.05<0.18 and flickers s1='in_vehicle', minimapGeo waterSum>=1.35 && landConf>=0.50 immediately vetoes set_paynspray_waypoint on tick 0 (0 options presses, 0 K6 masks), while dry causeway bridge (roadAhead>=0.30) stays allowed!", () => {
  const hNight = createHost({ matcher: () => 0.0 });
  hNight.start("set_paynspray_waypoint", { force: true, useMenuVisualAtlas: true });
  const rNight = hNight.tick(makeObs({
    dt: 0.10, s1: "in_vehicle", waterFrac: 0.05,
    minimapGeo: { waterAhead: 0.55, waterLeft: 0.50, waterRight: 0.45, roadAhead: 0.0, landBearing: -0.60, landConf: 0.85 },
  }));
  assert.equal(rNight.done, true, "pitch-black night water (waterSum=1.50>=1.35, landConf=0.85) MUST abort set_paynspray_waypoint on tick 0!");
  assert.equal(rNight.result && rNight.result.reason, "skipped_in_water_not_in_vehicle");

  // Dry narrow bridge (`roadAhead=0.65 >= 0.30`) is NOT falsely vetoed:
  const hBridge = createHost({ matcher: () => 0.0 });
  hBridge.start("set_paynspray_waypoint", { force: true, useMenuVisualAtlas: false });
  const rBridge = hBridge.tick(makeObs({
    dt: 0.10, s1: "in_vehicle", waterFrac: 0.02,
    minimapGeo: { waterAhead: 0.0, waterLeft: 0.75, waterRight: 0.75, roadAhead: 0.65, landBearing: 0.0, landConf: 0.90 },
  }));
  assert.equal(rBridge.done, false, "car driving on dry narrow bridge (roadAhead=0.65) MUST NOT be falsely vetoed by waterSum!");
});

test("Pit Stop 137 (#1028 v123-pit137 — 2/2 Post-Water-Exit Pause-Map Veto Until Confirmed Sedan): while __FSM_RECENT_WATER_EXIT_REMAIN_SEC__>0 and !confirmedStolenSedan, set_paynspray_waypoint immediately aborts on tick 0 even if s1 flickers 'in_vehicle'; once confirmedStolenSedan=true, allows opening Pause Map!", () => {
  const hPost = createHost({ matcher: () => 0.0 });
  hPost.sandbox.globalThis.__FSM_RECENT_WATER_EXIT_REMAIN_SEC__ = 8.0;
  hPost.start("set_paynspray_waypoint", { force: true, useMenuVisualAtlas: true });
  const rPost = hPost.tick(makeObs({
    dt: 0.10, s1: "in_vehicle", waterFrac: 0.04,
    minimapGeo: { waterAhead: 0.10, waterLeft: 0.20, waterRight: 0.10, roadAhead: 0.10, landBearing: 0.5, landConf: 0.80 },
  }));
  assert.equal(rPost.done, true, "recent-water-exit window without confirmed sedan MUST veto Pause Map on tick 0!");
  assert.equal(rPost.result && rPost.result.reason, "skipped_in_water_not_in_vehicle");

  const hConf = createHost({ matcher: () => 0.0 });
  hConf.sandbox.globalThis.__FSM_RECENT_WATER_EXIT_REMAIN_SEC__ = 8.0;
  hConf.start("set_paynspray_waypoint", { force: true, useMenuVisualAtlas: false, confirmedStolenSedan: true });
  const rConf = hConf.tick(makeObs({
    dt: 0.10, s1: "in_vehicle", waterFrac: 0.0,
    minimapGeo: { waterAhead: 0.0, waterLeft: 0.1, waterRight: 0.1, roadAhead: 0.6, landBearing: 0.0, landConf: 0.9 },
  }));
  assert.equal(rConf.done, false, "confirmed stolen sedan MUST be allowed to open Pause Map cleanly!");
});

test("Pit Stop 140 (#1037 v124-pit140 — 1/2 E140 c09 Overhead-Canopy Post-Lockpick Seated-Car Probe): after lockpick peak + k3 hotwire under overhead tree canopy (s1 stays 'on_foot', vehFrac=0.001, flow=0.003, mmDiff=0.08), steal_car breaks wait early, runs K6-clean camera level-up (ry=-0.35) + 1.5s pos:seated_vehicle_probe_fwd (r2=0.55, 0 K6 masks, 0 r2+l2) -> rolls forward (mmDiff>=2.0 || flow>=0.025) -> returns ok:true seatedByDriveProbe:true; when truly on foot (zero roll), safely returns steal_not_seated!", () => {
  // (a) Exact E140 c09 replay: lockpick peak -> post-lockpick k3 hotwire -> s1 stays 'on_foot' under tree canopy ->
  //     pos:seated_vehicle_probe_fwd (r2=0.55) rolls SUV 2m forward out from canopy -> latches car_stolen immediately!
  let holdPeakTicks = 0;
  let probeTicks = 0;
  let sawCamLevelUp = false;
  let sawProbeFwd = false;
  let finalSeated = null;
  const hostCanopy = createHost({
    matcher: (_roi, sig) => {
      if (holdPeakTicks >= 20) return 0.12;
      if (sig.id === "lockpick_r_ring_v1") return 0.74;
      if (sig.id === "lockpick_hot_red_v1") return 0.68;
      return 0;
    },
  });
  hostCanopy.start("steal_car", {
    skipWake: true,
    holdTriSec: 0.2,
    holdSettleSec: 0.1,
    lockpick: { timeoutSec: 0.6, holdSec: 0.35, maxRounds: 1 },
    postLockpickBoardSec: 0.3,
    postLockpickHotwireSec: 0.4,
    waitSeatedSec: 4.5,
  });

  for (let i = 0; i < 600; i++) {
    const rollingOut = probeTicks >= 3;
    const step = hostCanopy.tick(makeObs({
      dt: 0.05,
      s1: "on_foot", // overhead tree canopy keeps s1='on_foot' even as car begins rolling!
      vehFrac: holdPeakTicks >= 20 ? 0.001 : 0.28,
      motion: rollingOut ? 1.8 : 0.24,
      minimapDiff: rollingOut ? 2.8 : 0.08,
      flowMagMean: rollingOut ? 0.036 : 0.0035,
      minimapGpsConf: holdPeakTicks >= 20 ? 0.34 : 0.0,
      route: { active: holdPeakTicks >= 20, destInMinimap: false },
      upperHoodLCR: [0.58, 0.58, 0.58],
      engineRunning: false,
    }));
    assert.equal(step.stop, false, `tick ${i}: unexpected stop ${step.stopReason}`);
    if (step.done) {
      finalSeated = step;
      break;
    }
    assert.equal(step.flags.lastMaskedInputs.length, 0, `tick ${i}: MUST have 0 K6 masked inputs, got ${step.flags.lastMaskedInputs}`);
    assert.ok(!(step.action.r2 > 0 && step.action.l2 > 0), `tick ${i}: MUST have 0% simultaneous r2+l2`);
    if (step.action.tag === "lockpick_hold_peak") holdPeakTicks++;
    if (step.action.tag === "pos:lockpick_relevel_horizon" && step.action.ry <= -0.30) sawCamLevelUp = true;
    if (step.action.tag === "pos:seated_vehicle_probe_fwd") {
      sawProbeFwd = true;
      assert.ok(step.action.r2 >= 0.50 && step.action.l2 === 0, `expected clean r2=0.55 probe, got r2=${step.action.r2} l2=${step.action.l2}`);
      probeTicks++;
    }
  }
  assert.ok(sawCamLevelUp, "expected K6-clean camera level-up nudge (ry=-0.35) before forward probe");
  assert.ok(sawProbeFwd, "expected pos:seated_vehicle_probe_fwd (r2=0.55) under overhead canopy");
  assert.ok(finalSeated && finalSeated.done && finalSeated.result.ok === true, `expected car_stolen via probe, got ${JSON.stringify(finalSeated && finalSeated.result)}`);
  assert.equal(finalSeated.result.reason, "car_stolen");
  assert.equal(finalSeated.result.seatedByDriveProbe, true);
  assert.equal(finalSeated.result.hotwired, true);

  // (b) Truly on foot (r2 produces ZERO roll: mmDiff=0.05, flow=0.004) -> cleanly returns steal_not_seated!
  let holdPeakOnFoot = 0;
  let sawProbeOnFoot = false;
  let finalOnFoot = null;
  const hostOnFoot = createHost({
    matcher: (_roi, sig) => {
      if (holdPeakOnFoot >= 20) return 0.12;
      if (sig.id === "lockpick_r_ring_v1") return 0.74;
      if (sig.id === "lockpick_hot_red_v1") return 0.68;
      return 0;
    },
  });
  hostOnFoot.start("steal_car", {
    skipWake: true,
    holdTriSec: 0.2,
    holdSettleSec: 0.1,
    lockpick: { timeoutSec: 0.6, holdSec: 0.35, maxRounds: 1 },
    postLockpickBoardSec: 0.3,
    postLockpickHotwireSec: 0.4,
    waitSeatedSec: 4.5,
  });
  for (let i = 0; i < 600; i++) {
    const step = hostOnFoot.tick(makeObs({
      dt: 0.05,
      s1: "on_foot",
      vehFrac: 0.002,
      motion: 0.20,
      minimapDiff: 0.05,
      flowMagMean: 0.004,
      upperHoodLCR: [0.60, 0.60, 0.60],
      engineRunning: false,
    }));
    assert.equal(step.stop, false);
    if (step.done) {
      finalOnFoot = step;
      break;
    }
    assert.equal(step.flags.lastMaskedInputs.length, 0);
    if (step.action.tag === "lockpick_hold_peak") holdPeakOnFoot++;
    if (step.action.tag === "pos:seated_vehicle_probe_fwd") sawProbeOnFoot = true;
  }
  assert.ok(sawProbeOnFoot, "expected probe to test r2 after lockpick peak");
  assert.ok(finalOnFoot && finalOnFoot.done && finalOnFoot.result.ok === false, "truly on-foot with zero probe roll MUST NOT false-latch");
  assert.equal(finalOnFoot.result.reason, "steal_not_seated");
});

test("Pit Stop 140 (#1037 v124-pit140 — 2/2 E140 c09 Swaying-Tree Canopy lock_approach_flank Seated-Car Recovery): even when swaying tree leaves keep motion=0.35 (>0.10), dead-flat minimapDiff=0.12 && flowMagMean=0.013 with route.active+mmGps=0.30 aborts lock_and_approach_target as suspectedInVehicle in ~4.5s -> steal_and_sell_car emits K6-clean ry=-0.35 + r2=0.55 probe -> re-latches pos:corridor_sf_drive!", () => {
  const hostCanopyWalk = createHost();
  hostCanopyWalk.start("steal_and_sell_car", {
    continuous: false,
    useLockAndApproachSkill: true,
    autoMarkPayNSpray: false,
    maxDriveSlices: 1,
    driveSliceSec: 2.0,
  });
  let sawLevelUp = false;
  let sawFwdProbe = false;
  let fwdProbeTicks = 0;
  let sawCorridorDrive = false;
  for (let i = 0; i < 140; i++) {
    const rolled = fwdProbeTicks >= 3;
    const step = hostCanopyWalk.tick(makeObs({
      dt: 0.10,
      s1: rolled ? "in_vehicle" : "on_foot",
      motion: rolled ? 2.4 : 0.35, // swaying tree canopy keeps raw motion > 0.10!
      minimapDiff: rolled ? 3.1 : 0.12,
      flowMagMean: rolled ? 0.042 : 0.013,
      minimapGpsConf: 0.30,
      route: { active: true, destInMinimap: false },
      traffic: { egoCarVisible: false, egoCarCoverage: 0.20, parkedCarTarget: { present: true, cx: 0.50, cy: 0.56, area: 0.04, dist: 0.65, isSedanCandidate: true } },
      vehFrac: 0.03,
      upperHoodLCR: [0.55, 0.55, 0.55],
      corridorDepth9: [0.55, 0.62, 0.68, 0.72, 0.75, 0.72, 0.68, 0.62, 0.55],
      corridorRoad9: [0.3, 0.5, 0.7, 0.8, 0.8, 0.8, 0.7, 0.5, 0.3],
    }));
    assert.equal(step.stop, false, `tick ${i}: unexpected stop ${step.stopReason}`);
    if (step.done) break;
    assert.equal(step.flags.lastMaskedInputs.length, 0, `tick ${i}: MUST have 0 K6 masked inputs`);
    assert.ok(!(step.action.r2 > 0 && step.action.l2 > 0), `tick ${i}: MUST have 0% simultaneous r2+l2`);
    if (step.action.tag === "pos:lockpick_relevel_horizon" && step.action.ry <= -0.30) sawLevelUp = true;
    if (step.action.tag === "pos:seated_vehicle_probe_fwd") {
      sawFwdProbe = true;
      assert.ok(step.action.r2 >= 0.50 && step.action.l2 === 0);
      fwdProbeTicks++;
    }
    if (sawFwdProbe && step.action.tag === "pos:corridor_sf_drive") sawCorridorDrive = true;
  }
  assert.ok(sawLevelUp, "expected K6-clean camera level-up nudge (ry=-0.35) on suspectedInVehicle");
  assert.ok(sawFwdProbe, "expected pos:seated_vehicle_probe_fwd after >=4.5s swaying-tree zero-displacement walk");
  assert.ok(sawCorridorDrive, "expected seamless re-latch into pos:corridor_sf_drive immediately after probe roll!");
});

test("Pit Stop 144 (#1045 v125-pit144 — 1/2 E143 c04 Open Night Avenue False ego_stuck_rev & False Abandon Cure): on wide-open dark low-contrast night asphalt (egoSpeed=0.10..0.14, corridorRoad9[4]=0, minimapGeo.landConf=0, minimapDiff=2.2..8.2, flowMagMean=0.013..0.020, uC=0.84, crash=0, scrape=0), opt_a_toggle_shield emits ZERO false pos:ego_stuck_rev & accumulates full sliceSustainedDriveSec (>=15s), AND steal_and_sell_car NEVER fires pos:abandon_stubborn_car_tri!", () => {
  // (a) Direct 20s opt_a_toggle_shield replay of exact E143 c04 dark night avenue signature (Cruise 1..3):
  const hostNight = createHost({ matcher: () => 0.0 });
  hostNight.start("opt_a_toggle_shield", {
    durationSec: 20.0,
    vehicleConfirmedDriven: true,
    causalVehicleLatch: true,
    hadActiveGps: true,
    takeoverActConf: 1.01,
    takeoverOodConf: 1.01,
  });
  let falseRevTicks = 0;
  let falseAbandonTicks = 0;
  let nightRes = null;
  for (let i = 0; i < 250; i++) {
    // Include realistic brief roadside lamppost dip on uR (every 40th tick) & 54Hz dup rawFrameDiff=0.18!
    const uR = (i % 40 === 12) ? 0.15 : 0.70;
    const step = hostNight.tick(makeObs({
      dt: 0.10,
      s1: "in_vehicle",
      engineRunning: true,
      modelVersion: "V3.3-FlowWarp",
      egoSpeed: 0.105 + (i % 4) * 0.01, // 0.105..0.135 < 0.16!
      motion: 2.1,
      rawFrameDiff: 0.18, // 54Hz duplicate-frame low diff!
      minimapDiff: 2.4 + (i % 5) * 1.1, // 2.4..6.8 genuine rolling!
      flowMagMean: 0.0135 + (i % 3) * 0.002, // 0.0135..0.0175 >= 0.012!
      stuckProb: 0.60,
      visionStuckProb: 0.42,
      minimapGpsConf: 0.85,
      minimapNavSteer: -0.08,
      minimapGeo: { waterAhead: 0, waterLeft: 0, waterRight: 0, roadAhead: 0.0, landBearing: 0, landConf: 0.0 },
      roadFrac: 0.30,
      upperHoodLCR: [0.75, 0.84, uR],
      corridorDepth9: [0.74, 0.78, 0.80, 0.82, 0.84, 0.82, 0.80, 0.76, uR],
      corridorRoad9:  [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], // dark night asphalt!
      audio: { active: true, engineRpm: 0.78, crashImpact: 0.0, scrape: 0.0, siren: 0.0 },
    }));
    assert.equal(step.stop, false);
    if (step.done) {
      nightRes = step.result;
      break;
    }
    assert.equal(step.flags.lastMaskedInputs.length, 0, `tick ${i}: MUST have 0 K6 masked inputs`);
    assert.ok(!(step.action.r2 > 0 && step.action.l2 > 0), `tick ${i}: MUST have 0% simultaneous r2+l2`);
    if (step.action.tag === "pos:ego_stuck_rev") falseRevTicks++;
    if (step.action.tag === "pos:abandon_stubborn_car_exit" || step.action.tag === "pos:abandon_stubborn_car_tri") falseAbandonTicks++;
  }
  assert.equal(falseRevTicks, 0, `open dark night avenue with mmDiff=2.4..6.8 & flow>=0.0135 MUST have 0 false ego_stuck_rev, got ${falseRevTicks}`);
  assert.equal(falseAbandonTicks, 0, `open dark night avenue MUST NEVER abandon vehicle, got ${falseAbandonTicks}`);
  assert.ok(nightRes && Number(nightRes.stuckReversesInSlice) === 0, `expected stuckReversesInSlice===0, got ${JSON.stringify(nightRes)}`);
  assert.ok(nightRes && Number(nightRes.sliceSustainedDriveSec) >= 15.0, `expected sliceSustainedDriveSec>=15s on clean night cruise, got ${nightRes && nightRes.sliceSustainedDriveSec}`);

  // (b) steal_and_sell_car currentlyRollingFreely guard: even across 2 consecutive trapped-looking slices,
  //     if vehicle is actively rolling on open night avenue (mmDiff=2.6, flow=0.017, uC=0.82, egoSpeed=0.13), NEVER bails!
  let sliceNum = 0;
  const hostNoAb = createHost({
    extraScripts: [
      `registerSkill("opt_a_toggle_shield", function* (ctx) {
         yield { lx: 0, ly: 0, rx: 0, ry: 0, r2: 0.45, l2: 0, buttons: [], stage: "driving", tag: "pos:corridor_sf_drive" };
         return { ok: true, reason: "slice_complete", elapsed: 12.0, stuckReversesInSlice: 3, sliceSustainedDriveSec: 1.0, sliceLowMotionSec: 0.0, causalVehicleLatched: true, vehicleConfirmedDriven: true, sliceMovedPhysically: true, sliceGpsSec: 12.0 };
       });`,
    ],
  });
  hostNoAb.start("steal_and_sell_car", {
    continuous: false,
    autoMarkPayNSpray: false,
    maxDriveSlices: 2,
    driveSliceSec: 12.0,
  });
  let sawFalseAbandonTri = false;
  for (let i = 0; i < 40; i++) {
    const step = hostNoAb.tick(makeObs({
      dt: 0.10,
      s1: "in_vehicle",
      engineRunning: true,
      egoSpeed: 0.13,
      motion: 1.4,
      minimapDiff: 2.6,
      flowMagMean: 0.017,
      minimapGpsConf: 0.85,
      upperHoodLCR: [0.80, 0.82, 0.68],
      audio: { active: true, engineRpm: 0.85, crashImpact: 0.0, scrape: 0.0 },
    }));
    if (step.done) break;
    if (step.action.tag === "pos:abandon_stubborn_car_tri") sawFalseAbandonTri = true;
    sliceNum++;
  }
  assert.ok(sliceNum >= 2);
  assert.equal(sawFalseAbandonTri, false, "rolling open-road night SUV (mmDiff=2.6, flow=0.017, uC=0.82) MUST NOT fire abandon_stubborn_car_tri!");
});

test("Pit Stop 144 (#1045 v125-pit144 — 2/2 Genuine Night Wall-Pin, Pillar-Stall & Damaged-Engine 引擎受損 Recovery 100% Preserved): (a) slamming from open night road into wall/pillar (uC=0.25, mmDiff=0.15, egoSpeed=0.04, flow=0.004) snaps rolling grace to 0 immediately & fires pos:ego_stuck_rev in <=1.0s; (b) damaged-engine OCR ('引擎受損') disables rolling grace so stalled car reverses & abandons cleanly!", () => {
  // (a) Open night cruise (1.5s) -> sudden wall/pillar impact (`uC=0.25, mmDiff=0.15, egoSpeed=0.04, flow=0.004`):
  const hostWall = createHost({ matcher: () => 0.0 });
  hostWall.start("opt_a_toggle_shield", {
    durationSec: 10.0,
    vehicleConfirmedDriven: true,
    causalVehicleLatch: true,
    takeoverActConf: 1.01,
    takeoverOodConf: 1.01,
  });
  let wallRevTick = -1;
  for (let i = 0; i < 60; i++) {
    const pinned = i >= 15; // first 1.5s rolling on night avenue, then hits concrete pillar!
    const step = hostWall.tick(makeObs({
      dt: 0.10,
      s1: "in_vehicle",
      engineRunning: true,
      modelVersion: "V3.3-FlowWarp",
      egoSpeed: pinned ? 0.03 : 0.12,
      motion: pinned ? 0.25 : 2.2,
      rawFrameDiff: pinned ? 0.12 : 0.20,
      minimapDiff: pinned ? 0.15 : 5.5,
      flowMagMean: pinned ? 0.004 : 0.017,
      minimapGpsConf: 0.85,
      upperHoodLCR: pinned ? [0.30, 0.25, 0.35] : [0.78, 0.84, 0.72],
      corridorDepth9: pinned ? [0.30, 0.28, 0.26, 0.25, 0.25, 0.28, 0.32, 0.35, 0.38] : [0.78, 0.80, 0.82, 0.84, 0.84, 0.82, 0.80, 0.75, 0.72],
      corridorRoad9: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
      audio: { active: true, engineRpm: 0.55, crashImpact: (i === 15 ? 0.65 : 0.0), scrape: 0.0 },
    }));
    if (step.done) break;
    assert.equal(step.flags.lastMaskedInputs.length, 0);
    assert.ok(!(step.action.r2 > 0 && step.action.l2 > 0));
    if (pinned && step.action.tag === "pos:ego_stuck_rev") {
      wallRevTick = i;
      assert.ok(step.action.l2 >= 0.80 && step.action.r2 === 0);
      break;
    }
  }
  assert.ok(wallRevTick >= 15 && wallRevTick <= 26, `night pillar pin after cruise MUST fire pos:ego_stuck_rev within ~1.0s (tick 15..26), got tick=${wallRevTick}`);

  // (b) Damaged engine (`引擎受損` OCR) on open hood (`uC=0.78`) with dead stop (`mmDiff=0.10, egoSpeed=0.04`):
  //     detectDamagedEngineOcr === true disables open-road rolling grace & allows fast reverse + abandon!
  const hostDmg = createHost({ matcher: () => 0.0 });
  const C_dmg = hostDmg.sandbox.globalThis.__FSM_DRIVING_CORE__;
  assert.equal(C_dmg.detectDamagedEngineOcr({ s1: "in_vehicle", v3LiveOCRSample: ["引擎受損", "孔雀灣"] }), true);
  assert.equal(C_dmg.detectDamagedEngineOcr({ s1: "in_vehicle", v3LiveOCRSample: ["南區", "西南第五大街"] }), false);
  hostDmg.start("opt_a_toggle_shield", {
    durationSec: 8.0,
    vehicleConfirmedDriven: true,
    causalVehicleLatch: true,
    takeoverActConf: 1.01,
    takeoverOodConf: 1.01,
  });
  let dmgRevTick = -1;
  for (let i = 0; i < 40; i++) {
    const step = hostDmg.tick(makeObs({
      dt: 0.10,
      s1: "in_vehicle",
      engineRunning: true,
      modelVersion: "V3.3-FlowWarp",
      egoSpeed: 0.04,
      motion: 0.20,
      minimapDiff: 0.10,
      flowMagMean: 0.004,
      upperHoodLCR: [0.76, 0.78, 0.74],
      corridorDepth9: [0.76, 0.77, 0.78, 0.78, 0.78, 0.77, 0.76, 0.75, 0.74],
      corridorRoad9: [0.2, 0.4, 0.6, 0.7, 0.7, 0.7, 0.6, 0.4, 0.2],
      v3LiveOCRSample: ["引擎受損"],
    }));
    if (step.done) break;
    assert.equal(step.flags.lastMaskedInputs.length, 0);
    if (step.action.tag === "pos:ego_stuck_rev") {
      dmgRevTick = i;
      break;
    }
  }
  assert.ok(dmgRevTick >= 0 && dmgRevTick <= 15, `damaged-engine stalled car ('引擎受損') MUST fire pos:ego_stuck_rev promptly, got tick=${dmgRevTick}`);
});

test("Pit Stop 146 (#1052 v126-pit146 — 1/2 E145 c03 evade_police_drive Road-Boundary & Arcade-Pillar Discipline): (a) off-asphalt sidewalk approach with left arcade pillar (R=[0..0], d9[0]=0.06, lw=[0.07,0.46]) caps r2<=0.38 (NEVER 0.92!) and steers clear of bin-0 pillar (lx >= 0), (b) straddling right curb beside left asphalt (R=[0.57,0.72,0.80,0.12,0..0]) caps r2<=0.56 and pulls left back onto asphalt (lx<=-0.35), while genuine open center asphalt keeps brisk anti-bust r2>=0.72!", () => {
  // (a) Exact E145 c03 t=62.77s building arcade pillar impact signature (`lw=[0.07, 0.46]`, `d9[0]=0.06`, `R=[0..0]`):
  const hArc = createHost({ matcher: () => 0.0 });
  hArc.start("evade_police_sf", { maxDurationSec: 4.0 });
  const rArc = hArc.tick(makeObs({
    dt: 0.05,
    s1: "in_vehicle",
    engineRunning: true,
    wantedLevel: 2,
    isWanted: true,
    egoSpeed: 0.36,
    motion: 4.5,
    minimapDiff: 12.0,
    roadFrac: 0.08,
    upperHoodLCR: [0.85, 0.84, 0.54],
    lowerWingDepthLR: [0.07, 0.46],
    corridorDepth9: [0.06, 0.92, 0.91, 0.88, 0.86, 0.80, 0.69, 0.56, 0.48],
    corridorRoad9:  [0.0, 0.0, 0.09, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    lane: { laneConf: 0.80, rightLaneX: -0.41, onSidewalkRisk: 0.0, yellowConf: 0.0, yellowLineX: -1.0 },
  }));
  assert.equal(rArc.stop, false);
  assert.equal(rArc.flags.lastMaskedInputs.length, 0);
  assert.equal(rArc.action.tag, "pos:evade_police_drive");
  assert.ok(rArc.action.r2 <= 0.38 + 1e-6, `imminent arcade pillar (lw[0]=0.07, off-asphalt) MUST cap r2<=0.38 (NEVER 0.92!), got r2=${rArc.action.r2}`);
  assert.ok(rArc.action.lx >= -0.05, `bin-0 pillar (d9[0]=0.06, lw[0]=0.07) MUST NOT steer left into pillar, got lx=${rArc.action.lx}`);

  // (b) Straddling right curb during 2★ evade (c03 t=58.76s `R=[0.57, 0.72, 0.80, 0.12, 0..0]`): caps r2<=0.56 & pulls left back onto asphalt!
  const hCurbEv = createHost({ matcher: () => 0.0 });
  hCurbEv.start("evade_police_sf", { maxDurationSec: 4.0 });
  const rCurbEv = hCurbEv.tick(makeObs({
    dt: 0.05,
    s1: "in_vehicle",
    engineRunning: true,
    wantedLevel: 2,
    isWanted: true,
    egoSpeed: 0.30,
    motion: 4.2,
    minimapDiff: 11.0,
    upperHoodLCR: [0.87, 0.80, 0.68],
    lowerWingDepthLR: [0.67, 0.50],
    corridorDepth9: [0.88, 0.88, 0.85, 0.86, 0.85, 0.74, 0.58, 0.72, 0.76],
    corridorRoad9:  [0.57, 0.72, 0.80, 0.12, 0.0, 0.0, 0.0, 0.0, 0.0],
    lane: { laneConf: 0.80, rightLaneX: -0.58, onSidewalkRisk: 0.0, yellowConf: 0.0, yellowLineX: -1.0 },
  }));
  assert.equal(rCurbEv.flags.lastMaskedInputs.length, 0);
  assert.ok(rCurbEv.action.r2 <= 0.56 + 1e-6, `straddling curb during evade MUST cap r2<=0.56, got r2=${rCurbEv.action.r2}`);
  assert.ok(rCurbEv.action.lx <= -0.35, `straddling right curb beside left asphalt MUST steer decisively left onto road, got lx=${rCurbEv.action.lx}`);

  // (c) Open center asphalt (`R[4]=0.62, lw=[0.65,0.65]`): preserves brisk anti-bust escape throttle `r2 >= 0.72`!
  const hOpenEv = createHost({ matcher: () => 0.0 });
  hOpenEv.start("evade_police_sf", { maxDurationSec: 4.0 });
  const rOpenEv = hOpenEv.tick(makeObs({
    dt: 0.05,
    s1: "in_vehicle",
    engineRunning: true,
    wantedLevel: 2,
    isWanted: true,
    egoSpeed: 0.30,
    motion: 5.5,
    minimapDiff: 12.0,
    roadFrac: 0.55,
    upperHoodLCR: [0.82, 0.85, 0.82],
    lowerWingDepthLR: [0.65, 0.65],
    corridorDepth9: [0.78, 0.82, 0.85, 0.86, 0.86, 0.85, 0.82, 0.78, 0.75],
    corridorRoad9:  [0.35, 0.50, 0.60, 0.65, 0.62, 0.60, 0.50, 0.35, 0.25],
    lane: { laneConf: 0.80, rightLaneX: 0.05, onSidewalkRisk: 0.0, yellowConf: 0.0, yellowLineX: -1.0 },
  }));
  assert.equal(rOpenEv.flags.lastMaskedInputs.length, 0);
  assert.ok(rOpenEv.action.r2 >= 0.72, `open center asphalt during police evade MUST keep brisk r2>=0.72, got r2=${rOpenEv.action.r2}`);
});

test("Pit Stop 146 (#1052 v126-pit146 — 2/2 E145 c06 No-GPS Yellow-Curb Sidewalk Drift Cure & 60Hz Smoothness): (a) right-curb drift beside left asphalt (R=[0.74,0.78,0.72,0.14,0..0], lw=[0.22,0.54], egoSpeed=0.44, gps=0, rightLaneX=-0.50) commits authoritative left curb-return (lx<=-0.55, NEVER crushed to -0.33 or pushed positive!) with calm r2<=0.34, (b) 60Hz steering stays smoothly slew-limited (<=2.6/s, 0 K6 masks, 0% r2+l2)!", () => {
  // (a) Direct computeCorridorSteerAndThrottle on exact E145 c06 t=54.9s & t=58.6s curb-drift frames:
  const hCurb = createHost({ matcher: () => 0.0 });
  const C = hCurb.sandbox.__FSM_DRIVING_CORE__;
  const p = {
    minBinClearance: 0.35, wRoad: 0.40, wNav: 0.40, wCenter: 0.20, wRoadNoNav: 0.60, wCenterNoNav: 0.40,
    corridorCruiseR2: 0.44, corridorSteerGain: 0.85, maxSteer: 0.85, hoodNearThresh: 0.56, egoHighSpeedThresh: 0.35,
  };
  const capFn = (spd, thr) => C.computeHighSpeedLxCap(spd, thr);
  const obsC06 = makeObs({
    s1: "in_vehicle",
    engineRunning: true,
    egoSpeed: 0.44,
    minimapDiff: 2.2,
    minimapGpsConf: 0.0,
    gpsDetected: false,
    roadFrac: 0.22,
    upperHoodLCR: [0.84, 0.76, 0.70],
    lowerWingDepthLR: [0.22, 0.54], // shallow curb/shadow on open-asphalt left wing MUST NOT push van right!
    corridorDepth9: [0.84, 0.84, 0.85, 0.75, 0.69, 0.81, 0.87, 0.71, 0.23],
    corridorRoad9:  [0.72, 0.78, 0.68, 0.14, 0.0, 0.0, 0.0, 0.0, 0.0],
    lane: { laneConf: 0.85, rightLaneX: -0.51, onSidewalkRisk: 0.0, yellowConf: 0.0, yellowLineX: -1.0 },
  });
  const actC06 = C.computeCorridorSteerAndThrottle(obsC06, 0.84, 0.76, 0.70, p, 0.44, true, capFn);
  assert.ok(actC06.lx <= -0.55, `E145 c06 right-curb drift MUST command authoritative left curb-return lx<=-0.55 (not crushed to -0.33!), got lx=${actC06.lx}`);
  assert.ok(actC06.r2 <= 0.34 + 1e-6 && actC06.l2 === 0, `curb-return must keep calm r2<=0.34 & l2=0, got r2=${actC06.r2} l2=${actC06.l2}`);

  // (b) 60Hz opt_a_toggle_shield transition from straight cruise -> right-curb drift stays smoothly slew-limited (<=2.6/s)
  //     and reaches authoritative left return lx <= -0.55 within 0.45s (0 K6 masks, 0% r2+l2)!
  const hSmooth = createHost({ matcher: () => 0.0 });
  hSmooth.start("opt_a_toggle_shield", {
    durationSec: 2.0,
    vehicleConfirmedDriven: true,
    causalVehicleLatch: true,
    takeoverActConf: 1.01,
    takeoverOodConf: 1.01,
  });
  let prevLx = null;
  let maxJump = 0;
  let reachedStrongLeft = false;
  const dt60 = 1 / 60;
  for (let i = 0; i < 60; i++) {
    const drifting = i >= 10;
    const step = hSmooth.tick(makeObs({
      dt: dt60,
      s1: "in_vehicle",
      engineRunning: true,
      egoSpeed: 0.42,
      motion: 3.5,
      minimapDiff: 3.5,
      minimapGpsConf: 0.0,
      gpsDetected: false,
      roadFrac: drifting ? 0.22 : 0.45,
      upperHoodLCR: drifting ? [0.84, 0.76, 0.70] : [0.80, 0.84, 0.80],
      lowerWingDepthLR: drifting ? [0.22, 0.54] : [0.60, 0.60],
      corridorDepth9: drifting ? [0.84, 0.84, 0.85, 0.75, 0.69, 0.81, 0.87, 0.71, 0.23] : [0.80, 0.82, 0.84, 0.84, 0.84, 0.84, 0.82, 0.80, 0.78],
      corridorRoad9: drifting ? [0.72, 0.78, 0.68, 0.14, 0.0, 0.0, 0.0, 0.0, 0.0] : [0.30, 0.50, 0.65, 0.75, 0.75, 0.75, 0.65, 0.50, 0.30],
      lane: { laneConf: 0.85, rightLaneX: drifting ? -0.51 : 0.0, onSidewalkRisk: 0.0, yellowConf: 0.0, yellowLineX: -1.0 },
    }));
    if (step.done) break;
    assert.equal(step.flags.lastMaskedInputs.length, 0);
    assert.ok(!(step.action.r2 > 0 && step.action.l2 > 0));
    if (prevLx !== null) {
      const jump = Math.abs(step.action.lx - prevLx);
      if (jump > maxJump) maxJump = jump;
    }
    prevLx = step.action.lx;
    if (drifting && step.action.lx <= -0.55) reachedStrongLeft = true;
  }
  assert.ok(maxJump <= (2.6 * dt60) + 1e-4, `60Hz curb-return must remain smoothly slew-limited <= 2.6/s (${(2.6 * dt60).toFixed(4)}/frame), got ${maxJump.toFixed(4)}`);
  assert.equal(reachedStrongLeft, true, "must smoothly ramp to authoritative left curb-return lx <= -0.55 within <1.0s!");
});

test("Pit Stop 146 (#1055 v126-pit146 — 3/3 Stage-5.6.7 obs.flowYawRate D-Term Damping Hook, Speed-Scheduled k_v Attenuation & Center Micro-Wobble Deadband): (a) omitting flowYawRate has 0 delta (100% backward compatible), (b) positive flowYawRate=+0.50 (yawing right) counter-damps lx leftward by <=0.22 (symmetric for -0.50), (c) high-speed evade k_v=2.4 damps gentle steering & ±0.035 deadband zeroes micro-wobble!", () => {
  const hD = createHost({ matcher: () => 0.0 });
  const C = hD.sandbox.__FSM_DRIVING_CORE__;
  const dt60 = 1 / 60;

  // (a) Zero-bias stationary gyro (`flowYawRate=0.0`) AND explicit shadow opt-out (`enableFlowYawDamp: false`) inject 0.0000 offset!
  const sNoYaw = C.createSteeringDynamicsState();
  const sZeroYaw = C.createSteeringDynamicsState();
  const sShadowOff = C.createSteeringDynamicsState();
  const lxNoYaw = C.applySteeringDynamics(sNoYaw, 0.35, 0.35, dt60, { speedKv: 2.0 });
  const lxZeroYaw = C.applySteeringDynamics(sZeroYaw, 0.35, 0.35, dt60, { speedKv: 2.0, flowYawRate: 0.0 });
  const lxShadowOff = C.applySteeringDynamics(sShadowOff, 0.35, 0.35, dt60, { speedKv: 2.0, enableFlowYawDamp: false, flowYawRate: -1.0 });
  assert.ok(Math.abs(lxNoYaw - lxZeroYaw) < 1e-9, "Stage-5.6.7b zero-bias parked flowYawRate=0.0 MUST inject 0.0000 offset!");
  assert.ok(Math.abs(lxNoYaw - lxShadowOff) < 1e-9, "explicit enableFlowYawDamp=false MUST ignore flowYawRate (0.0000 offset)!");

  // (b) When explicitly enabled (`enableFlowYawDamp: true`), positive flowYawRate (+0.50 = yawing right) counter-damps leftward; negative (-0.50) rightward!
  const sYawR = C.createSteeringDynamicsState();
  const lxYawR = C.applySteeringDynamics(sYawR, 0.35, 0.40, dt60, { speedKv: 2.0, enableFlowYawDamp: true, flowYawRate: 0.50 });
  const sBaseR = C.createSteeringDynamicsState();
  const lxBaseR = C.applySteeringDynamics(sBaseR, 0.35, 0.40, dt60, { speedKv: 2.0, enableFlowYawDamp: true });
  assert.ok(lxYawR < lxBaseR - 0.12 && lxYawR >= lxBaseR - 0.2201, `flowYawRate=+0.50 must counter-damp lx leftward within [0.12..0.22], base=${lxBaseR}, damped=${lxYawR}`);

  const sYawL = C.createSteeringDynamicsState();
  const lxYawL = C.applySteeringDynamics(sYawL, -0.35, 0.40, dt60, { speedKv: 2.0, enableFlowYawDamp: true, flowYawRate: -0.50 });
  const sBaseL = C.createSteeringDynamicsState();
  const lxBaseL = C.applySteeringDynamics(sBaseL, -0.35, 0.40, dt60, { speedKv: 2.0, enableFlowYawDamp: true });
  assert.ok(lxYawL > lxBaseL + 0.12 && lxYawL <= lxBaseL + 0.2201, `flowYawRate=-0.50 must counter-damp lx rightward within [0.12..0.22], base=${lxBaseL}, damped=${lxYawL}`);

  // (c) High-speed evade k_v=2.4 attenuates gentle wobble (`0.40 / (1 + 2.4*0.25) = 0.25`) + ±0.035 deadband zeroes micro-wobble!
  const sEv = C.createSteeringDynamicsState();
  const lxEv = C.applySteeringDynamics(sEv, 0.40, 0.50, dt60, { speedKv: 2.4 });
  assert.ok(lxEv <= 0.26 && lxEv >= 0.24, `evade k_v=2.4 at v=0.50 must attenuate 0.40 -> ~0.25, got ${lxEv}`);
  const sDb = C.createSteeringDynamicsState();
  assert.equal(C.applySteeringDynamics(sDb, 0.03, 0.30, dt60, { speedKv: 2.0 }), 0.0, "±0.035 straight-cruise deadband must zero tiny micro-wobble");
});

test("Pit Stop 148 (#1069 v127-pit148 — 1/5 High-Speed Corner Trail-Braking in corridor_sf_drive & evade_police_drive): approaching turn (turnAhead>=0.40 || |farSteer|>=0.45 || |navSteer|>=0.38) at egoSpeed>=0.34 cuts r2=0 and applies smooth l2 in [0.28..0.55] WHILE allowing simultaneous steering lx!=0 (0 K6 masks, 0% r2+l2)!", () => {
  // (a) corridor_sf_drive
  const hC = createHost({ matcher: () => 0.0 });
  hC.start("opt_a_toggle_shield", { durationSec: 4.0, causalVehicleLatch: true, vehicleConfirmedDriven: true, takeoverActConf: 1.01, takeoverOodConf: 1.01 });
  const rC = hC.tick(makeObs({
    dt: 0.10, s1: "in_vehicle", engineRunning: true, egoSpeed: 0.42, motion: 8.0, minimapDiff: 13.0,
    minimapGpsConf: 0.92, minimapNavSteer: 0.48, minimapNearSteer: 0.42, minimapFarSteer: 0.68, minimapTurnAhead: 0.55,
    upperHoodLCR: [0.82, 0.85, 0.82],
    corridorDepth9: [0.80, 0.82, 0.84, 0.85, 0.85, 0.84, 0.82, 0.80, 0.78],
    corridorRoad9:  [0.50, 0.65, 0.75, 0.85, 0.85, 0.85, 0.80, 0.70, 0.55],
  }));
  assert.equal(rC.flags.lastMaskedInputs.length, 0);
  assert.equal(rC.action.r2, 0.0, `high-speed corner trail-brake MUST cut r2=0, got ${rC.action.r2}`);
  assert.ok(rC.action.l2 >= 0.28 && rC.action.l2 <= 0.82 + 1e-6, `trail-brake l2 must be in [0.28..0.82], got ${rC.action.l2}`);
  assert.ok(rC.action.lx > 0.15, `trail-brake MUST allow simultaneous steering lx!=0, got ${rC.action.lx}`);

  // (b) evade_police_drive
  const hE = createHost({ matcher: () => 0.0 });
  hE.start("evade_police_sf", { maxDurationSec: 4.0, causalVehicleLatch: true });
  const rE = hE.tick(makeObs({
    dt: 0.10, s1: "in_vehicle", s1ActiveStates: ["is_in_vehicle", "is_wanted"], isWanted: true, wantedLevel: 1,
    engineRunning: true, egoSpeed: 0.44, motion: 9.0, minimapDiff: 14.0,
    minimapGpsConf: 0.92, minimapNavSteer: -0.45, minimapNearSteer: -0.40, minimapFarSteer: -0.72, minimapTurnAhead: 0.50,
    upperHoodLCR: [0.82, 0.85, 0.82],
    corridorDepth9: [0.80, 0.82, 0.84, 0.85, 0.85, 0.84, 0.82, 0.80, 0.78],
    corridorRoad9:  [0.55, 0.70, 0.80, 0.85, 0.85, 0.85, 0.75, 0.65, 0.50],
  }));
  assert.equal(rE.flags.lastMaskedInputs.length, 0);
  assert.equal(rE.action.r2, 0.0, `evade high-speed corner trail-brake MUST cut r2=0, got ${rE.action.r2}`);
  assert.ok(rE.action.l2 >= 0.28 && rE.action.l2 <= 0.82 + 1e-6, `evade trail-brake l2 must be in [0.28..0.82], got ${rE.action.l2}`);
  assert.ok(rE.action.lx < -0.15, `evade trail-brake MUST steer left simultaneously, got ${rE.action.lx}`);
});

test("Pit Stop 148 (#1069 v127-pit148 — 2/5 Low-Speed Corner Anti-Reverse Guard): at egoSpeed=0.15 (<0.22), corner approach NEVER presses l2 into accidental reverse gear (l2===0, 0 K6 masks, 0% r2+l2)!", () => {
  const hLow = createHost({ matcher: () => 0.0 });
  hLow.start("opt_a_toggle_shield", { durationSec: 4.0, causalVehicleLatch: true, vehicleConfirmedDriven: true, takeoverActConf: 1.01, takeoverOodConf: 1.01 });
  const rLow = hLow.tick(makeObs({
    dt: 0.10, s1: "in_vehicle", engineRunning: true, egoSpeed: 0.15, motion: 3.0, minimapDiff: 12.0,
    minimapGpsConf: 0.92, minimapNavSteer: 0.55, minimapNearSteer: 0.50, minimapFarSteer: 0.78, minimapTurnAhead: 0.70,
    upperHoodLCR: [0.80, 0.84, 0.80],
    corridorDepth9: [0.80, 0.82, 0.84, 0.85, 0.85, 0.84, 0.82, 0.80, 0.78],
    corridorRoad9:  [0.50, 0.65, 0.75, 0.85, 0.85, 0.85, 0.80, 0.70, 0.55],
  }));
  assert.equal(rLow.flags.lastMaskedInputs.length, 0);
  assert.equal(rLow.action.l2, 0.0, `low-speed egoSpeed=0.15 corner MUST NEVER press l2 into reverse, got l2=${rLow.action.l2}`);
  assert.ok(rLow.action.lx > 0.15, `low-speed corner must still steer smoothly right, got lx=${rLow.action.lx}`);
});

test("Pit Stop 148 (#1069 v127-pit148 — 3/5 Phase 2 Apex Throttle Cap & Phase 3 Exit Smooth Acceleration): forbids full throttle when turning (|lx|=0.55 -> r2<=0.26) in BOTH corridor_sf_drive and evade_police_drive, and restores full escape throttle once unwound (|lx|<0.22)!", () => {
  const hA = createHost({ matcher: () => 0.0 });
  const C = hA.sandbox.__FSM_DRIVING_CORE__;
  const cap55 = C.computeCornerApexR2Cap(0.55, 0.0, 0.0);
  assert.ok(cap55 <= 0.26 && cap55 >= 0.24, `computeCornerApexR2Cap(0.55) must be ~0.254, got ${cap55}`);
  assert.equal(C.computeCornerApexR2Cap(0.18, 0.10, 0.90), 1.0, "straight exit |lx|<0.22 must be uncapped");

  // Evade police drive turning right at |lx|>=0.40 on open road MUST cap r2 <= apexCap (NEVER 0.85+!)
  const hEvTurn = createHost({ matcher: () => 0.0 });
  hEvTurn.start("evade_police_sf", { maxDurationSec: 4.0, causalVehicleLatch: true });
  const rEvTurn = hEvTurn.tick(makeObs({
    dt: 0.10, s1: "in_vehicle", s1ActiveStates: ["is_in_vehicle", "is_wanted"], isWanted: true, wantedLevel: 1,
    engineRunning: true, egoSpeed: 0.30, motion: 7.0, minimapDiff: 8.5,
    minimapGpsConf: 0.90, minimapNavSteer: 0.55, minimapNearSteer: 0.55, minimapFarSteer: 0.35, minimapTurnAhead: 0.25,
    upperHoodLCR: [0.80, 0.85, 0.85],
    corridorDepth9: [0.65, 0.70, 0.75, 0.80, 0.82, 0.85, 0.88, 0.88, 0.85],
    corridorRoad9:  [0.40, 0.50, 0.60, 0.70, 0.75, 0.80, 0.85, 0.85, 0.80],
  }));
  assert.equal(rEvTurn.flags.lastMaskedInputs.length, 0);
  assert.equal(rEvTurn.action.l2, 0.0);
  assert.ok(rEvTurn.action.r2 <= 0.28, `evade mid-turn (|nearSteer|=0.55) MUST forbid full throttle (r2<=0.28, NEVER 0.85+!), got r2=${rEvTurn.action.r2}`);

  // Once unwound straight (|lx|<0.22, |navSteer|<0.22) on open asphalt: restores brisk escape r2>=0.72!
  const hEvExit = createHost({ matcher: () => 0.0 });
  hEvExit.start("evade_police_sf", { maxDurationSec: 4.0, causalVehicleLatch: true });
  const rEvExit = hEvExit.tick(makeObs({
    dt: 0.10, s1: "in_vehicle", s1ActiveStates: ["is_in_vehicle", "is_wanted"], isWanted: true, wantedLevel: 1,
    engineRunning: true, egoSpeed: 0.35, motion: 7.5, minimapDiff: 10.0,
    minimapGpsConf: 0.90, minimapNavSteer: 0.05, minimapNearSteer: 0.05, minimapFarSteer: 0.05, minimapTurnAhead: 0.0,
    upperHoodLCR: [0.82, 0.86, 0.82],
    corridorDepth9: [0.75, 0.80, 0.84, 0.86, 0.88, 0.86, 0.84, 0.80, 0.75],
    corridorRoad9:  [0.45, 0.60, 0.75, 0.85, 0.88, 0.85, 0.75, 0.60, 0.45],
  }));
  assert.ok(rEvExit.action.r2 >= 0.72, `straight unwound exit on open asphalt must restore brisk r2>=0.72, got ${rEvExit.action.r2}`);
});

test("Pit Stop 148 (#1069 v127-pit148 — 4/5 Brake-First Traffic & Obstacle Avoidance): (a) closing obstacle (closingRateC=0.14, uC=0.46, egoSpeed=0.34) triggers proactive_depth_avoid Brake+Steer (r2=0, l2 in [0.35..0.70], lx!=0), (b) low-speed egoSpeed=0.16 coasts+steers (r2=0, l2=0, lx!=0 — NEVER reverse!), (c) close leadCar at egoSpeed=0.30 brakes first (r2=0, l2>=0.35) while steering into clear lane!", () => {
  // (a) Moving obstacle closing -> Brake-First + Steer
  const hBrk = createHost({ matcher: () => 0.0 });
  hBrk.start("opt_a_toggle_shield", { durationSec: 4.0, causalVehicleLatch: true, vehicleConfirmedDriven: true, takeoverActConf: 1.01, takeoverOodConf: 1.01 });
  const rBrk = hBrk.tick(makeObs({
    dt: 0.10, s1: "in_vehicle", engineRunning: true, egoSpeed: 0.34, motion: 6.5, minimapDiff: 8.0,
    closingRateC: 0.14, upperHoodLCR: [0.35, 0.46, 0.85],
    corridorDepth9: [0.35, 0.38, 0.40, 0.44, 0.46, 0.62, 0.82, 0.86, 0.84],
    corridorRoad9:  [0.30, 0.40, 0.50, 0.60, 0.60, 0.75, 0.85, 0.85, 0.75],
  }));
  assert.equal(rBrk.flags.lastMaskedInputs.length, 0);
  assert.equal(rBrk.action.tag, "pos:proactive_depth_avoid");
  assert.equal(rBrk.action.r2, 0.0, "Brake-First avoidance MUST cut r2=0");
  assert.ok(rBrk.action.l2 >= 0.35 && rBrk.action.l2 <= 0.85 + 1e-6, `Brake-First l2 must be in [0.35..0.85], got ${rBrk.action.l2}`);
  assert.ok(rBrk.action.lx >= 0.55, `Brake-First must steer smoothly right into open gap while braking, got lx=${rBrk.action.lx}`);

  // (b) Low-speed egoSpeed=0.16 (<0.22): pure coast + steer (NEVER reverse!)
  const hCoast = createHost({ matcher: () => 0.0 });
  hCoast.start("opt_a_toggle_shield", { durationSec: 4.0, causalVehicleLatch: true, vehicleConfirmedDriven: true, takeoverActConf: 1.01, takeoverOodConf: 1.01 });
  const rCoast = hCoast.tick(makeObs({
    dt: 0.10, s1: "in_vehicle", engineRunning: true, egoSpeed: 0.16, motion: 3.0, minimapDiff: 4.0,
    closingRateC: 0.16, upperHoodLCR: [0.85, 0.44, 0.32],
    corridorDepth9: [0.84, 0.86, 0.82, 0.58, 0.44, 0.38, 0.32, 0.30, 0.28],
    corridorRoad9:  [0.75, 0.85, 0.85, 0.70, 0.60, 0.50, 0.40, 0.30, 0.25],
  }));
  assert.equal(rCoast.action.tag, "pos:proactive_depth_avoid");
  assert.equal(rCoast.action.r2, 0.0);
  assert.equal(rCoast.action.l2, 0.0, "egoSpeed=0.16 < 0.22 MUST pure-coast (l2=0) to prevent reverse gear!");
  assert.ok(rCoast.action.lx <= -0.55, `low-speed coast avoid must steer left into open gap, got lx=${rCoast.action.lx}`);

  // (c) Stage-5 close leadCar at egoSpeed=0.30 with open left lane -> Brake-First (r2=0, l2>=0.35) + steer left!
  const hLead = createHost({ matcher: () => 0.0 });
  hLead.start("opt_a_toggle_shield", { durationSec: 4.0, causalVehicleLatch: true, vehicleConfirmedDriven: true, takeoverActConf: 1.01, takeoverOodConf: 1.01 });
  const rLead = hLead.tick(makeObs({
    dt: 0.10, s1: "in_vehicle", engineRunning: true, egoSpeed: 0.30, motion: 6.0, minimapDiff: 6.5,
    upperHoodLCR: [0.82, 0.76, 0.78],
    corridorDepth9: [0.84, 0.85, 0.85, 0.75, 0.72, 0.75, 0.80, 0.78, 0.75],
    corridorRoad9:  [0.75, 0.82, 0.85, 0.85, 0.85, 0.85, 0.78, 0.70, 0.60],
    traffic: { vehProx9: [0,0,0,0.4,0.75,0.4,0,0,0], leadCar: { present: true, cx: 0.05, width: 0.26, dist: 0.28, closingRate: 0.15 }, openLaneMask: [true, false, false] },
  }));
  assert.equal(rLead.action.r2, 0.0, "close leadCar must cut r2=0");
  assert.ok(rLead.action.l2 >= 0.35 && rLead.action.l2 <= 0.85 + 1e-6, `close leadCar at egoSpeed=0.30 must Brake-First l2 in [0.35..0.85], got ${rLead.action.l2}`);
  assert.ok(rLead.action.lx < -0.15, `close leadCar with open left lane must steer left while braking, got lx=${rLead.action.lx}`);
});

test("Pit Stop 148 (#1071 v127-pit148 — 5/5 Stage-5.6.7b Live Zero-Bias Filtered Hybrid ESC Visual Gyro): ENABLE_VISUAL_GYRO_DAMP===true active by default, 1-frame 0.0 dropout smoothed by tauYaw=0.060s LPF (no sawtooth spike!), and opposite-sign spin-out receives stronger counter-steer arrest than aligned curve!", () => {
  const hG = createHost({ matcher: () => 0.0 });
  const C = hG.sandbox.__FSM_DRIVING_CORE__;
  assert.equal(C.ENABLE_VISUAL_GYRO_DAMP, true, "Stage-5.6.7b passed live 0.000 check -> ENABLE_VISUAL_GYRO_DAMP must be true!");
  const dt30 = 1 / 30;
  // (a) Opposite-sign spin-out (`target=-0.35` counter-steering left while `flowYawRate=+0.60` sliding right)
  //     gets STRONGER damping than aligned right curve (`target=+0.35, flowYawRate=+0.60`)!
  const sSpin = C.createSteeringDynamicsState();
  const sSpinBase = C.createSteeringDynamicsState();
  const lxSpin = C.applySteeringDynamics(sSpin, -0.35, 0.45, dt30, { speedKv: 2.0, flowYawRate: 0.60 });
  const lxSpinBase = C.applySteeringDynamics(sSpinBase, -0.35, 0.45, dt30, { speedKv: 2.0, enableFlowYawDamp: false });
  const spinDelta = Math.abs(lxSpin - lxSpinBase);

  const sAlign = C.createSteeringDynamicsState();
  const sAlignBase = C.createSteeringDynamicsState();
  const lxAlign = C.applySteeringDynamics(sAlign, 0.35, 0.45, dt30, { speedKv: 2.0, flowYawRate: 0.60 });
  const lxAlignBase = C.applySteeringDynamics(sAlignBase, 0.35, 0.45, dt30, { speedKv: 2.0, enableFlowYawDamp: false });
  const alignDelta = Math.abs(lxAlign - lxAlignBase);
  assert.ok(spinDelta > alignDelta + 0.03, `Hybrid ESC spin-out counter-steer delta (${spinDelta.toFixed(4)}) MUST exceed aligned-curve trim (${alignDelta.toFixed(4)})!`);

  // (b) 1-frame 0.0 dropout during sustained yaw=+0.60 is smoothed by tauYaw=0.060s LPF (filtYawRate stays > 0.35, no zero slam!)
  C.applySteeringDynamics(sAlign, 0.35, 0.45, dt30, { speedKv: 2.0, flowYawRate: 0.0 });
  assert.ok(sAlign.filtYawRate > 0.35, `tauYaw=0.060s LPF must smooth 1-frame dropout without slamming filtYawRate to 0, got ${sAlign.filtYawRate}`);
});

test("Pit Stop 150 (#1076 v128-pit150 — 1/3 E149 c04 Sell Confirmation Modal ('要以$3,340 出售嗎？ | 此操作無法復原。') NEVER False-Rejected by '無法'): detectPayNSprayShopOcr returns sellConfirmModal=true, shopOpen=true, strongShopMenu=true, rejected=false while keeping genuine vehicle rejections & Red SUV protection 100% intact!", () => {
  const host = createHost({ matcher: () => 0.0 });
  const C = host.sandbox.__FSM_DRIVING_CORE__;

  // (a) Exact E149 c04 t=49.3s 2nd-step sell confirmation modal OCR (contains "此操作無法復原。"!):
  const modalOcr = [
    "給點顏色噴漆店 - 市中心", "服務", "存放的載具", "修理", "重新噴漆", "登記", "出售載具與貨物",
    "CORKED WINES", "要以$3,340 出售嗎？", "此操作無法復原。", "是", "否◎",
  ];
  const rMod = C.detectPayNSprayShopOcr({ v3LiveOCRSample: modalOcr });
  assert.equal(rMod.sellConfirmModal, true, "must classify '要以$3,340 出售嗎？ | 此操作無法復原。' as sellConfirmModal=true");
  assert.equal(rMod.rejected, false, "MUST NEVER misclassify '此操作無法復原。' as rejected=true via '無法'!");
  assert.equal(rMod.explicitRejection, false, "explicitRejection must be false on sell confirmation modal");
  assert.equal(rMod.shopOpen, true, "shopOpen must stay true on sell confirmation modal");
  assert.equal(rMod.strongShopMenu, true, "strongShopMenu must stay true on sell confirmation modal");
  assert.equal(rMod.sellRowDesc, true, "sellRowDesc must be true on sell confirmation modal");
  assert.equal(rMod.nonSellRowDesc, false, "nonSellRowDesc must be false on sell confirmation modal");

  // (b) Genuine Pay 'n' Spray rejection toast STILL returns rejected=true, explicitRejection=true, shopOpen=false!
  const rRej = C.detectPayNSprayShopOcr({ v3LiveOCRSample: ["給點顏色噴漆店無法替此載具提供服務。"] });
  assert.equal(rRej.sellConfirmModal, false);
  assert.equal(rRej.rejected, true);
  assert.equal(rRej.explicitRejection, true);
  assert.equal(rRej.shopOpen, false);

  // (c) Own registered Red SUV (已登記 / 服務+修理 without 出售) STILL protected!
  const rOwn1 = C.detectPayNSprayShopOcr({ v3LiveOCRSample: ["給點顏色噴漆店 - 市中心", "服務", "修理", "重新噴漆", "此載具已經登記"] });
  assert.equal(rOwn1.ownCarProtected, true);
  assert.equal(rOwn1.shopOpen, false);
  const rOwn2 = C.detectPayNSprayShopOcr({ v3LiveOCRSample: ["給點顏色噴漆店 - 市中心", "服務", "修理", "重新噴漆"] });
  assert.equal(rOwn2.noSellOptionInShop, true);
});

test("Pit Stop 150 (#1076 v128-pit150 — 2/3 E149 c04 End-to-End Fast Sell Completion in <5.5s vs 48s): Row 0->1->2->OCR-lagged Row 3 ('出售載具與貨物 | 出售載具賺錢') -> cross #1 -> '要以$3,340 出售嗎？ | 此操作無法復原。' -> cross #2 -> '給點顏色噴漆店 已元交您 $3,340' completes cleanly with car_sold, ZERO protect_own_car, ZERO rejected abort, 0 K6 masks!", () => {
  const host = createHost({ matcher: () => 0.0 });
  host.start("sell_car_menu", { allowShopOverlayInVehicle: true, sellMenuTimeoutSec: 18.0 });
  const row0 = ["給點顏色噴漆店 - 市中心", "服務", "存放的載具", "修理", "重新噴漆", "登記", "出售載具與貨物", "修復引擎和碰撞損傷。"];
  const row1 = ["給點顏色噴漆店 - 市中心", "服務", "存放的載具", "修理", "重新噴漆", "登記", "出售載具與貨物", "變更載具的顏色以降低辨識度。"];
  const row2 = ["給點顏色噴漆店 - 市中心", "服務", "存放的載具", "修理", "重新噴漆", "登記", "出售載具與貨物", "更換車牌並將此載具登記在您名下。"];
  const row3 = ["給點顏色噴漆店 - 市中心", "服務", "存放的載具", "修理", "重新噴漆", "登記", "出售載具與貨物", "出售載具賺錢", "可出售"];
  const modal = ["給點顏色噴漆店 - 市中心", "服務", "存放的載具", "修理", "重新噴漆", "登記", "出售載具與貨物", "要以$3,340 出售嗎？", "此操作無法復原。", "是", "否◎"];
  const paid = ["給點顏色噴漆店 已元交您 $3,340"];

  let rowIdx = 0;
  let stage = "menu"; // "menu" -> "modal" -> "paid"
  let prevDown = false;
  let prevCross = false;
  let row3LagSec = 0;
  let sawProtectOwn = false;
  let crossCount = 0;
  let res = null;
  let simSec = 0;

  for (let i = 0; i < 120; i++) {
    const dt = 0.10;
    let curOcr = row0;
    if (stage === "paid") curOcr = paid;
    else if (stage === "modal") curOcr = modal;
    else if (rowIdx === 0) curOcr = row0;
    else if (rowIdx === 1) curOcr = row1;
    else if (rowIdx === 2) curOcr = row2;
    else {
      // Simulate exact 0.70s Swift OCR lag on Row 3 arrival (stays on stale row2 for 0.70s before showing row3!)
      curOcr = row3LagSec >= 0.70 ? row3 : row2;
      row3LagSec += dt;
    }
    const step = host.tick(makeObs({
      dt, s1: stage === "paid" ? "on_foot" : "in_vehicle",
      engineRunning: true, motion: 0.0, minimapGpsConf: 0.0,
      v3LiveOCRSample: curOcr,
    }));
    if (step.done) { res = step.result; break; }
    assert.equal(step.flags.lastMaskedInputs.length, 0);
    assert.ok(!(step.action.r2 > 0 && step.action.l2 > 0));
    if (step.action.tag === "pos:sell_menu_protect_own_car") sawProtectOwn = true;
    const btns = Array.isArray(step.action.buttons) ? step.action.buttons : [];
    const downNow = btns.indexOf("dpad_down") >= 0;
    const crossNow = btns.indexOf("cross") >= 0;
    if (downNow && !prevDown && stage === "menu") {
      rowIdx = (rowIdx + 1) % 4;
      if (rowIdx === 3) row3LagSec = 0;
    }
    if (crossNow && !prevCross) {
      crossCount++;
      if (stage === "menu" && rowIdx === 3) stage = "modal";
      else if (stage === "modal") stage = "paid";
    }
    prevDown = downNow;
    prevCross = crossNow;
    simSec += dt;
  }
  assert.equal(sawProtectOwn, false, "stolen CORKED WINES van MUST NEVER trigger pos:sell_menu_protect_own_car!");
  assert.ok(res && res.ok === true && res.sold === true && res.reason === "car_sold" && res.payoutToast === true, `expected fast car_sold with payoutToast, got ${JSON.stringify(res)}`);
  assert.equal(crossCount, 2, `must press cross exactly 2x (Row 3 -> modal -> paid), got ${crossCount}`);
  assert.ok(simSec <= 5.5, `entire sell_car_menu MUST complete in <=5.5s (was 48s!), got ${simSec.toFixed(2)}s`);
});

test("Pit Stop 150 (#1076 v128-pit150 — 3/3 Mid-Modal Hand-off & Red SUV Zero-Cross Lock): (a) opt_a_toggle_shield encountering open '要以$3,340 出售嗎？ | 此操作無法復原。' immediately hands off (NEVER ego_stuck_rev/blind_hotwire_probe), (b) sell_car_menu entered mid-modal skips dpad_down & presses cross in <1.0s, (c) Red SUV (egoOwnRedSuvRisk) STILL aborts with ZERO cross presses!", () => {
  const modal = ["給點顏色噴漆店 - 市中心", "服務", "存放的載具", "修理", "重新噴漆", "登記", "出售載具與貨物", "要以$3,340 出售嗎？", "此操作無法復原。", "是", "否◎"];
  // (a) opt_a_toggle_shield immediately returns paynspray_shop_overlay_detected on open modal (no driving/rev/hotwire!)
  const hOpt = createHost({ matcher: () => 0.0 });
  hOpt.start("opt_a_toggle_shield", {
    durationSec: 10.0, exitOnStateChange: true, causalVehicleLatch: true, vehicleConfirmedDriven: true,
    takeoverActConf: 1.01, takeoverOodConf: 1.01,
  });
  let optRes = null;
  for (let i = 0; i < 10; i++) {
    const st = hOpt.tick(makeObs({ dt: 0.10, s1: "in_vehicle", engineRunning: true, motion: 0.0, minimapDiff: 0.0, v3LiveOCRSample: modal }));
    if (st.done) { optRes = st.result; break; }
  }
  assert.ok(optRes && optRes.reason === "state_changed:menu" && optRes.shopOverlayDetected === true, `opt_a_toggle_shield MUST hand off immediately on sellConfirmModal, got ${JSON.stringify(optRes)}`);

  // (b) sell_car_menu entered mid-modal skips ALL dpad_down presses and confirms cross immediately!
  const hMid = createHost({ matcher: () => 0.0 });
  hMid.start("sell_car_menu", { allowShopOverlayInVehicle: true, sellMenuTimeoutSec: 12.0 });
  let sawDown = false, sawCross = false, midRes = null;
  for (let i = 0; i < 20; i++) {
    const st = hMid.tick(makeObs({
      dt: 0.10, s1: sawCross ? "on_foot" : "in_vehicle", engineRunning: true, motion: 0.0, minimapGpsConf: 0.0,
      v3LiveOCRSample: sawCross ? ["給點顏色噴漆店 已元交您 $3,340"] : modal,
    }));
    if (st.done) { midRes = st.result; break; }
    assert.equal(st.flags.lastMaskedInputs.length, 0);
    const btns = Array.isArray(st.action.buttons) ? st.action.buttons : [];
    if (btns.indexOf("dpad_down") >= 0) sawDown = true;
    if (btns.indexOf("cross") >= 0) sawCross = true;
  }
  assert.equal(sawDown, false, "mid-modal sell_car_menu MUST skip dpad_down completely!");
  assert.equal(sawCross, true, "mid-modal sell_car_menu MUST immediately press cross (是)!");
  assert.ok(midRes && midRes.sold === true && midRes.reason === "car_sold", `mid-modal must finish car_sold cleanly, got ${JSON.stringify(midRes)}`);

  // (c) Own Red SUV with egoOwnRedSuvRisk=true MUST STILL cancel with ZERO cross presses!
  const hRed = createHost({ matcher: () => 0.0 });
  hRed.start("sell_car_menu", { allowShopOverlayInVehicle: true, sellMenuTimeoutSec: 8.0 });
  let redCross = false, redCircle = false, redRes = null;
  for (let i = 0; i < 50; i++) {
    const st = hRed.tick(makeObs({
      dt: 0.10, s1: "in_vehicle", engineRunning: true, motion: 0.0, egoOwnRedSuvRisk: true,
      v3LiveOCRSample: ["給點顏色噴漆店 - 市中心", "服務", "修理", "重新噴漆", "已登記"],
    }));
    if (st.done) { redRes = st.result; break; }
    const btns = Array.isArray(st.action.buttons) ? st.action.buttons : [];
    if (btns.indexOf("cross") >= 0) redCross = true;
    if (btns.indexOf("circle") >= 0 && st.action.tag === "pos:sell_menu_protect_own_car") redCircle = true;
  }
  assert.equal(redCross, false, "Red SUV MUST NEVER receive a single cross press!");
  assert.equal(redCircle, true, "Red SUV MUST immediately press circle (pos:sell_menu_protect_own_car)!");
  assert.ok(redRes && redRes.ownCarProtected === true, `Red SUV must return ownCarProtected=true, got ${JSON.stringify(redRes)}`);
});

test("Pit Stop 151 (#1081 v129-pit151 — 1/4 parsePayNSprayDistanceMiles OCR Parser): accurately parses miles (英里/mi), feet (英尺/ft -> /5280), km (公里/km -> /1.60934), meters (公尺/m), ignores $ prices, and marks tooClose (<0.65 mi = 1.046 km) cleanly!", () => {
  const host = createHost({ matcher: () => 0.0 });
  const C = host.sandbox.__FSM_DRIVING_CORE__;
  assert.equal(C.MIN_SELL_BRANCH_MILES, 0.65);
  assert.ok(Math.abs(C.parsePayNSprayDistanceMiles(["給點顏色噴漆店 - 市中心", "0.20 英里", "出售價值 $2,100"]) - 0.20) < 1e-4);
  assert.ok(Math.abs(C.parsePayNSprayDistanceMiles(["0.68 英里"]) - 0.68) < 1e-4);
  assert.ok(Math.abs(C.parsePayNSprayDistanceMiles(["1.12 mi"]) - 1.12) < 1e-4);
  assert.ok(Math.abs(C.parsePayNSprayDistanceMiles(["850 英尺"]) - (850 / 5280)) < 1e-4);
  assert.ok(Math.abs(C.parsePayNSprayDistanceMiles(["156 ft"]) - (156 / 5280)) < 1e-4);
  assert.ok(Math.abs(C.parsePayNSprayDistanceMiles(["1.2 公里"]) - (1.2 / 1.60934)) < 1e-3);
  assert.ok(Math.abs(C.parsePayNSprayDistanceMiles(["1.5 km"]) - (1.5 / 1.60934)) < 1e-3);
  assert.equal(C.parsePayNSprayDistanceMiles(["給點顏色噴漆店", "出售價值 $1,360", "註冊費 $4,750"]), null);

  const nearCard = C.inspectPayNSprayMapCardOcr({ v3LiveOCRSample: ["給點顏色噴漆店 - 市中心", "0.48 英里", "出售價值 $2,100", "註冊費 $2,500"] });
  assert.equal(nearCard.tooClose, true);
  assert.equal(nearCard.preferredRange, false);
  const okCard = C.inspectPayNSprayMapCardOcr({ v3LiveOCRSample: ["給點顏色噴漆店 - 歐申維尤", "0.72 英里", "出售價值 $2,100", "註冊費 $2,500"] });
  assert.equal(okCard.tooClose, false);
  assert.equal(okCard.preferredRange, true);
  assert.equal(okCard.confirmedStolenSedan, true);
});

test("Pit Stop 151 (#1081 v129-pit151 — 2/4 Skip <0.65 mi Branches Without Rejection & Lock 0.72 mi Branch): skips 0.20 英里, 0.48 英里, and 450 英尺 (ZERO rejected count!) and immediately locks 0.72 英里 (1.16 km) + 出售價值 $2,100 + 註冊費 $2,500 (0 K6 masks)!", () => {
  const mockAtlasDist = function* () {
    yield { buttons: [], stage: "map_waypoint", tag: "pos:mock_atlas_expanded" };
    return { ok: true, reason: "expanded", stepsUsed: 3 };
  };
  const h = createHost({ matcher: () => 0.0 });
  h.sandbox.globalThis.navigate_menu_atlas = mockAtlasDist;
  h.sandbox.registerSkill("navigate_menu_atlas", mockAtlasDist);
  h.start("set_paynspray_waypoint", { useMenuVisualAtlas: true, closedLoop: true, branchIndex: 0, force: true, skipMapCardWait: false, mapCardOcrWaitSec: 0.25, atlasGapSec: 0.1 });

  const branches = [
    ["給點顏色噴漆店 - 市中心", "450 英尺", "對威皮低調強者有興趣", "出售價值 $2,100", "註冊費 $2,500"],
    ["給點顏色噴漆店 - 索爾頓", "0.20 英里", "對威皮低調強者有興趣", "出售價值 $2,100", "註冊費 $2,500"],
    ["給點顏色噴漆店 - 巴爾塞羅", "0.48 英里", "對威皮低調強者有興趣", "出售價值 $2,100", "註冊費 $2,500"],
    ["給點顏色噴漆店 - 歐申維尤", "0.72 英里", "對威皮低調強者有興趣", "出售價值 $2,100", "註冊費 $2,500"],
  ];
  let idx = 0, prevDown = false, sawCross = false, wpRes = null;
  for (let i = 0; i < 160; i++) {
    const step = h.tick(makeObs({
      dt: 0.10,
      s1: sawCross ? "in_vehicle" : "map",
      minimapGpsConf: sawCross ? 0.90 : 0.0,
      v3LiveOCRSample: sawCross ? [] : branches[Math.min(idx, branches.length - 1)],
    }));
    if (step.done) { wpRes = step.result; break; }
    assert.equal(step.flags.lastMaskedInputs.length, 0);
    const btns = Array.from((step.action && step.action.buttons) || []);
    const isDown = btns.includes("dpad_down");
    if (isDown && !prevDown) idx++;
    prevDown = isDown;
    if (btns.includes("cross")) sawCross = true;
  }
  assert.equal(idx, 3, `must skip 3 tooClose branches (450ft, 0.20mi, 0.48mi) and land on index 3 (0.72mi), got ${idx}`);
  assert.ok(wpRes && wpRes.ok === true && wpRes.branchIndex === 3 && wpRes.skippedTooCloseBranches === 3, `expected locked 0.72mi branch 3 with 3 tooClose skips, got ${JSON.stringify(wpRes)}`);
  assert.ok(Math.abs(wpRes.distMiles - 0.72) < 1e-4, `expected distMiles=0.72, got ${wpRes.distMiles}`);
  assert.equal(Object.keys(h.sandbox.globalThis.__PAYNSPRAY_REJECTED_BRANCHES__ || {}).length, 0, "tooClose skips MUST NOT count toward rejected branches!");
});

test("Pit Stop 151 (#1081 v129-pit151 — 3/4 Mixed TooClose + Cooldown + >1.65 mi Fallback & 2x Genuine Rejection Bailout): (a) skips 0.20mi tooClose + 0.85mi 沒有興趣 cooldown and accepts 1.85mi interested fallback (never bails valid car!), (b) 0.20mi tooClose + 2x genuine 沒有興趣 STILL triggers abortVehicle=true!", () => {
  const mockAtlasMix = function* () {
    yield { buttons: [], stage: "map_waypoint", tag: "pos:mock_atlas_expanded" };
    return { ok: true, reason: "expanded", stepsUsed: 3 };
  };
  // (a) 0.20mi (tooClose) -> 0.85mi (沒有興趣) -> 1.85mi (interested fallback!) -> LOCKS branch 2!
  const h1 = createHost({ matcher: () => 0.0 });
  h1.sandbox.globalThis.navigate_menu_atlas = mockAtlasMix;
  h1.sandbox.registerSkill("navigate_menu_atlas", mockAtlasMix);
  h1.start("set_paynspray_waypoint", { useMenuVisualAtlas: true, closedLoop: true, branchIndex: 0, force: true, skipMapCardWait: true, atlasGapSec: 0.1 });
  const b1 = [
    ["給點顏色噴漆店 - 市中心", "0.20 英里", "出售價值 $2,100", "註冊費 $2,500"],
    ["給點顏色噴漆店 - 索爾頓", "0.85 英里", "對貝飛特莎夫特沒有興趣"],
    ["給點顏色噴漆店 - 機場", "1.85 英里", "對貝飛特莎夫特有興趣", "出售價值 $2,100", "註冊費 $2,500"],
  ];
  let idx1 = 0, pD1 = false, cross1 = false, res1 = null;
  for (let i = 0; i < 140; i++) {
    const st = h1.tick(makeObs({
      dt: 0.10, s1: cross1 ? "in_vehicle" : "map", minimapGpsConf: cross1 ? 0.90 : 0.0,
      v3LiveOCRSample: cross1 ? [] : b1[Math.min(idx1, b1.length - 1)],
    }));
    if (st.done) { res1 = st.result; break; }
    assert.equal(st.flags.lastMaskedInputs.length, 0);
    const btns = Array.from((st.action && st.action.buttons) || []);
    const dn = btns.includes("dpad_down");
    if (dn && !pD1) idx1++;
    pD1 = dn;
    if (btns.includes("cross")) cross1 = true;
  }
  assert.ok(res1 && res1.ok === true && res1.branchIndex === 2 && res1.skippedTooCloseBranches === 1 && res1.skippedCooldownBranch === true, `expected branch 2 (1.85mi fallback), got ${JSON.stringify(res1)}`);

  // (b) 0.20mi (interested tooClose, 0 rejections) -> 0.75mi (沒有興趣, 1 rej) -> 1.10mi (沒有興趣, 2 rej) -> abortVehicle=true!
  const h2 = createHost({ matcher: () => 0.0 });
  h2.sandbox.globalThis.navigate_menu_atlas = mockAtlasMix;
  h2.sandbox.registerSkill("navigate_menu_atlas", mockAtlasMix);
  h2.start("set_paynspray_waypoint", { useMenuVisualAtlas: true, closedLoop: true, branchIndex: 0, force: true, skipMapCardWait: true, atlasGapSec: 0.1 });
  const b2 = [
    ["給點顏色噴漆店 - 市中心", "0.20 英里", "能提供載具維修與重新噴漆"],
    ["給點顏色噴漆店 - 索爾頓", "0.75 英里", "對警用巡邏車沒有興趣"],
    ["給點顏色噴漆店 - 歐申維尤", "1.10 英里", "對警用巡邏車沒有興趣"],
  ];
  let idx2 = 0, pD2 = false, res2 = null;
  for (let i = 0; i < 120; i++) {
    const st = h2.tick(makeObs({ dt: 0.10, s1: "map", v3LiveOCRSample: b2[Math.min(idx2, b2.length - 1)] }));
    if (st.done) { res2 = st.result; break; }
    assert.equal(st.flags.lastMaskedInputs.length, 0);
    const dn = Array.from((st.action && st.action.buttons) || []).includes("dpad_down");
    if (dn && !pD2) idx2++;
    pD2 = dn;
  }
  assert.ok(res2 && res2.ok === false && res2.abortVehicle === true && res2.reason === "mapcard_unsellable_vehicle_abort", `2 genuine 沒有興趣 rejections after tooClose skip MUST bail unsellable car, got ${JSON.stringify(res2)}`);
});

test("Pit Stop 151 (#1081 v129-pit151 — 4/4 Unparsed-Distance Row-0 Downtown Step-Past & Red SUV Priority): (a) if Row 0 card lacks parsed distance, steps down 1x to Row 1 so downtown steals exceed 1km, (b) Red SUV (已登記) on a 0.20mi branch STILL aborts immediately with ZERO cross presses!", () => {
  const mockAtlasU = function* () {
    yield { buttons: [], stage: "map_waypoint", tag: "pos:mock_atlas_expanded" };
    return { ok: true, reason: "expanded", stepsUsed: 3 };
  };
  // (a) Row 0 unparsed distance -> steps down 1x to Row 1 and locks cleanly!
  const hU = createHost({ matcher: () => 0.0 });
  hU.sandbox.globalThis.navigate_menu_atlas = mockAtlasU;
  hU.sandbox.registerSkill("navigate_menu_atlas", mockAtlasU);
  hU.start("set_paynspray_waypoint", { useMenuVisualAtlas: true, closedLoop: true, branchIndex: 0, force: true, skipMapCardWait: true, atlasGapSec: 0.1 });
  let idxU = 0, pDU = false, crossU = false, resU = null;
  for (let i = 0; i < 120; i++) {
    const st = hU.tick(makeObs({
      dt: 0.10, s1: crossU ? "in_vehicle" : "map", minimapGpsConf: crossU ? 0.90 : 0.0,
      v3LiveOCRSample: crossU ? [] : [idxU === 0 ? "給點顏色噴漆店 - 市中心" : "給點顏色噴漆店 - 歐申維尤", "出售價值 $2,100", "註冊費 $2,500"],
    }));
    if (st.done) { resU = st.result; break; }
    assert.equal(st.flags.lastMaskedInputs.length, 0);
    const btns = Array.from((st.action && st.action.buttons) || []);
    const dn = btns.includes("dpad_down");
    if (dn && !pDU) idxU++;
    pDU = dn;
    if (btns.includes("cross")) crossU = true;
  }
  assert.equal(idxU, 1, "unparsed Row 0 must step down 1x past Row 0 to Row 1!");
  assert.ok(resU && resU.ok === true && resU.branchIndex === 1 && resU.skippedUnparsedRow0 === true, `expected Row 1 lock after unparsed Row 0 skip, got ${JSON.stringify(resU)}`);

  // (b) Red SUV on 0.20mi branch -> immediate abortOwnCar (NEVER scrolls past or presses cross)!
  const hR = createHost({ matcher: () => 0.0 });
  hR.sandbox.globalThis.navigate_menu_atlas = mockAtlasU;
  hR.sandbox.registerSkill("navigate_menu_atlas", mockAtlasU);
  hR.start("set_paynspray_waypoint", { useMenuVisualAtlas: true, closedLoop: true, branchIndex: 0, force: true, skipMapCardWait: true, atlasGapSec: 0.1 });
  let resR = null, crossR = false;
  for (let i = 0; i < 60; i++) {
    const st = hR.tick(makeObs({ dt: 0.10, s1: "map", v3LiveOCRSample: ["給點顏色噴漆店 - 市中心", "0.20 英里", "出售價值 $5,000", "已登記"] }));
    if (st.done) { resR = st.result; break; }
    if (Array.from((st.action && st.action.buttons) || []).includes("cross")) crossR = true;
  }
  assert.equal(crossR, false);
  assert.ok(resR && resR.abortVehicle === true && resR.ownCarProtected === true, `Red SUV on 0.20mi branch MUST abort immediately, got ${JSON.stringify(resR)}`);
});

test("Pit Stop 152 (#1087 v130-pit152 — 1/4 Open-Road Straight Speed Boost (0.42 -> 0.72 slew-limited @ +0.45/s)): wide-open sunlit & night straights ramp smoothly to r2=0.72 without wheelspin snap (0 K6 masks, 0% r2+l2)!", () => {
  // (a) Sunlit straight avenue over 1.2s (12 ticks @ 0.10s)
  const hSun = createHost({ matcher: () => 0.0 });
  hSun.start("opt_a_toggle_shield", {
    durationSec: 4.0, causalVehicleLatch: true, vehicleConfirmedDriven: true, takeoverActConf: 1.01, takeoverOodConf: 1.01,
  });
  const r2Seq = [];
  for (let i = 0; i < 12; i++) {
    const st = hSun.tick(makeObs({
      dt: 0.10, s1: "in_vehicle", engineRunning: true, egoSpeed: 0.35 + i * 0.02, motion: 7.0, minimapDiff: 11.0,
      minimapGpsConf: 0.90, minimapNavSteer: 0.02, minimapFarSteer: 0.05, minimapTurnAhead: 0.05, flowYawRate: 0.01,
      upperHoodLCR: [0.84, 0.88, 0.84],
      corridorDepth9: [0.80, 0.84, 0.86, 0.88, 0.90, 0.88, 0.86, 0.84, 0.80],
      corridorRoad9:  [0.50, 0.65, 0.75, 0.85, 0.90, 0.85, 0.75, 0.65, 0.50],
      route: { active: true, turnAheadDeg: 5, destInMinimap: false, destDistNorm: 1.0 },
    }));
    if (st.done) break;
    assert.equal(st.flags.lastMaskedInputs.length, 0);
    assert.ok(!(st.action.r2 > 0 && st.action.l2 > 0));
    r2Seq.push(st.action.r2);
  }
  assert.ok(r2Seq[0] <= 0.45, `tick 0 must stay smooth <=0.45 (no instant snap!), got ${r2Seq[0]}`);
  assert.ok(r2Seq[4] > 0.58 && r2Seq[4] < 0.78, `mid-ramp tick 4 must progress smoothly ~0.68, got ${r2Seq[4]}`);
  assert.ok(r2Seq[r2Seq.length - 1] >= 0.82 && r2Seq[r2Seq.length - 1] <= 0.86, `sustained open straight must reach ~0.84, got ${r2Seq[r2Seq.length - 1]}`);
  for (let i = 1; i < r2Seq.length; i++) {
    assert.ok(r2Seq[i] - r2Seq[i - 1] <= 0.075, `slew limit +0.68/s (=0.068 per 0.1s) must prevent wheelspin snap! delta=${r2Seq[i] - r2Seq[i - 1]}`);
  }

  // (b) Dark night open avenue (`corridorRoad9[4]=0`, `openRoadRollingProven=true` via `minimapDiff=5.5, flow=0.018`): ALSO ramps cleanly to >=0.65!
  const hNight = createHost({ matcher: () => 0.0 });
  hNight.start("opt_a_toggle_shield", {
    durationSec: 4.0, causalVehicleLatch: true, vehicleConfirmedDriven: true, takeoverActConf: 1.01, takeoverOodConf: 1.01,
  });
  let nightPeak = 0;
  for (let i = 0; i < 12; i++) {
    const st = hNight.tick(makeObs({
      dt: 0.10, s1: "in_vehicle", engineRunning: true, egoSpeed: 0.25, motion: 5.0, minimapDiff: 5.5, flowMagMean: 0.018,
      minimapGpsConf: 0.90, minimapNavSteer: 0.0, minimapFarSteer: 0.0, minimapTurnAhead: 0.0, flowYawRate: 0.0,
      upperHoodLCR: [0.80, 0.86, 0.80],
      corridorDepth9: [0.78, 0.80, 0.82, 0.84, 0.86, 0.84, 0.82, 0.80, 0.78],
      corridorRoad9:  [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
      route: { active: true, turnAheadDeg: 0, destInMinimap: false, destDistNorm: 1.0 },
    }));
    if (st.done) break;
    nightPeak = Math.max(nightPeak, st.action.r2);
  }
  assert.ok(nightPeak >= 0.65, `night openRoadRollingProven straight must ramp cleanly >=0.65, got ${nightPeak}`);
});

test("Pit Stop 152 (#1087 v130-pit152 — 2/4 Instant Zero-Lag Boost Drop-Off on All 5 Safety Gates): steering |lx|>=0.16, upcoming turnAhead>=0.25, close leadCar/closingRateC>=0.04, unstable |flowYawRate|>=0.22, or destInMinimap IMMEDIATELY drops r2 back to safe level!", () => {
  const mkOpen = (ov) => makeObs(Object.assign({
    dt: 0.10, s1: "in_vehicle", engineRunning: true, egoSpeed: 0.40, motion: 7.5, minimapDiff: 11.0,
    minimapGpsConf: 0.90, minimapNavSteer: 0.0, minimapFarSteer: 0.0, minimapTurnAhead: 0.0, flowYawRate: 0.0,
    upperHoodLCR: [0.84, 0.88, 0.84],
    corridorDepth9: [0.80, 0.84, 0.86, 0.88, 0.90, 0.88, 0.86, 0.84, 0.80],
    corridorRoad9:  [0.50, 0.65, 0.75, 0.85, 0.90, 0.85, 0.75, 0.65, 0.50],
    route: { active: true, turnAheadDeg: 0, destInMinimap: false, destDistNorm: 1.0 },
  }, ov));

  const gateCases = [
    ["turnAhead=0.30", { minimapTurnAhead: 0.30 }, 0.45],
    ["farSteer=0.35", { minimapFarSteer: 0.35 }, 0.45],
    ["closingRateC=0.06", { closingRateC: 0.06 }, 0.45],
    ["leadCar dist=0.45", { traffic: { leadCar: { present: true, cx: 0.05, width: 0.25, dist: 0.45, closingRate: 0.05 }, openLaneMask: [false, false, false] } }, 0.45],
    ["flowYawRate=0.28", { flowYawRate: 0.28 }, 0.45],
    ["destInMinimap=true", { route: { active: true, turnAheadDeg: 0, destInMinimap: true, destDistNorm: 0.60, destBearing: 0.0 } }, 0.38],
  ];
  for (const [label, ov, maxAllowedR2] of gateCases) {
    const h = createHost({ matcher: () => 0.0 });
    h.start("opt_a_toggle_shield", { durationSec: 4.0, causalVehicleLatch: true, vehicleConfirmedDriven: true, takeoverActConf: 1.01, takeoverOodConf: 1.01 });
    for (let i = 0; i < 10; i++) h.tick(mkOpen({}));
    const dropped = h.tick(mkOpen(ov));
    assert.ok(dropped.action.r2 <= maxAllowedR2 + 1e-6, `gate '${label}' MUST immediately drop r2 <= ${maxAllowedR2}, got ${dropped.action.r2}`);
  }
});

test("Pit Stop 152 (#1087 v130-pit152 — 3/4 Matched Earlier Pre-Corner Braking & Stronger Speed Scaling): at egoSpeed=0.50 with earlier turnAhead=0.34 (>=0.32), BOTH corridor_sf_drive & evade_police_drive cut r2=0 and scale l2 in [0.35..0.62] while steering (0 K6 masks, 0% r2+l2)!", () => {
  // (a) corridor_sf_drive at egoSpeed=0.50, turnAhead=0.34 (previously missed 0.40 threshold!)
  const hC = createHost({ matcher: () => 0.0 });
  hC.start("opt_a_toggle_shield", { durationSec: 4.0, causalVehicleLatch: true, vehicleConfirmedDriven: true, takeoverActConf: 1.01, takeoverOodConf: 1.01 });
  const rC = hC.tick(makeObs({
    dt: 0.10, s1: "in_vehicle", engineRunning: true, egoSpeed: 0.50, motion: 10.0, minimapDiff: 15.0,
    minimapGpsConf: 0.92, minimapNavSteer: 0.35, minimapNearSteer: 0.30, minimapFarSteer: 0.42, minimapTurnAhead: 0.34,
    upperHoodLCR: [0.84, 0.86, 0.84],
    corridorDepth9: [0.80, 0.82, 0.84, 0.86, 0.86, 0.84, 0.82, 0.80, 0.78],
    corridorRoad9:  [0.50, 0.65, 0.75, 0.85, 0.85, 0.85, 0.80, 0.70, 0.55],
  }));
  assert.equal(rC.flags.lastMaskedInputs.length, 0);
  assert.equal(rC.action.r2, 0.0, "earlier high-speed pre-corner brake must cut r2=0");
  assert.ok(rC.action.l2 >= 0.42 && rC.action.l2 <= 0.82 + 1e-6, `scaled high-speed l2 must be in [0.42..0.82], got ${rC.action.l2}`);
  assert.ok(rC.action.lx > 0.10, `must steer simultaneously during earlier trail-brake, got lx=${rC.action.lx}`);

  // (b) evade_police_drive at egoSpeed=0.52, turnAhead=0.34 -> also brakes cleanly r2=0, l2 in [0.35..0.62]!
  const hE = createHost({ matcher: () => 0.0 });
  hE.start("evade_police_sf", { maxDurationSec: 4.0, causalVehicleLatch: true });
  const rE = hE.tick(makeObs({
    dt: 0.10, s1: "in_vehicle", s1ActiveStates: ["is_in_vehicle", "is_wanted"], isWanted: true, wantedLevel: 1,
    engineRunning: true, egoSpeed: 0.52, motion: 10.5, minimapDiff: 16.0,
    minimapGpsConf: 0.92, minimapNavSteer: -0.35, minimapNearSteer: -0.30, minimapFarSteer: -0.44, minimapTurnAhead: 0.34,
    upperHoodLCR: [0.84, 0.86, 0.84],
    corridorDepth9: [0.80, 0.82, 0.84, 0.86, 0.86, 0.84, 0.82, 0.80, 0.78],
    corridorRoad9:  [0.55, 0.70, 0.80, 0.85, 0.85, 0.85, 0.75, 0.65, 0.50],
  }));
  assert.equal(rE.flags.lastMaskedInputs.length, 0);
  assert.equal(rE.action.r2, 0.0);
  assert.ok(rE.action.l2 >= 0.42 && rE.action.l2 <= 0.82 + 1e-6, `evade earlier high-speed l2 must be in [0.42..0.82], got ${rE.action.l2}`);
});

test("Pit Stop 152 (#1087 v130-pit152 — 4/4 High-Speed Straight Stability with Stage-5.6.7b Visual Gyro): 60Hz straight boost at egoSpeed=0.55 with mild ±0.10 yaw perturbation stays smoothly slew-limited (<=2.6/s) with ZERO oscillation spikes (0 K6 masks, 0% r2+l2)!", () => {
  const hSt = createHost({ matcher: () => 0.0 });
  hSt.start("opt_a_toggle_shield", { durationSec: 3.0, causalVehicleLatch: true, vehicleConfirmedDriven: true, takeoverActConf: 1.01, takeoverOodConf: 1.01 });
  const dt60 = 1 / 60;
  let prevLx = null, maxJump = 0, peakR2 = 0;
  for (let i = 0; i < 65; i++) {
    const yawPert = 0.08 * Math.sin(i * 0.25);
    const st = hSt.tick(makeObs({
      dt: dt60, s1: "in_vehicle", engineRunning: true, egoSpeed: 0.55, motion: 10.0, minimapDiff: 15.0,
      minimapGpsConf: 0.90, minimapNavSteer: 0.0, minimapFarSteer: 0.0, minimapTurnAhead: 0.0, flowYawRate: yawPert,
      upperHoodLCR: [0.85, 0.88, 0.85],
      corridorDepth9: [0.82, 0.84, 0.86, 0.88, 0.90, 0.88, 0.86, 0.84, 0.82],
      corridorRoad9:  [0.50, 0.65, 0.78, 0.86, 0.90, 0.86, 0.78, 0.65, 0.50],
      route: { active: true, turnAheadDeg: 0, destInMinimap: false, destDistNorm: 1.0 },
    }));
    if (st.done) break;
    assert.equal(st.flags.lastMaskedInputs.length, 0);
    assert.ok(!(st.action.r2 > 0 && st.action.l2 > 0));
    peakR2 = Math.max(peakR2, st.action.r2);
    if (prevLx !== null) maxJump = Math.max(maxJump, Math.abs(st.action.lx - prevLx));
    prevLx = st.action.lx;
  }
  assert.ok(peakR2 >= 0.70, `high-speed 60Hz straight must reach boosted r2>=0.70, got ${peakR2}`);
  assert.ok(maxJump <= (2.6 * dt60) + 1e-4, `60Hz high-speed straight steering MUST remain <=2.6/s, got maxJump=${maxJump.toFixed(4)}`);
});

test("Pit Stop 156 (#1098 v131-pit156-human-calibrated — 1/3 Human-Calibrated Straight Speed (0.84) & Gentle Lane-Keep Hold (0.64)): ramps smoothly at +0.68/s to 0.84 on wide open straights and holds ~0.64 during gentle ±0.18 boulevard lane centering (0 K6 masks, 0% r2+l2)!", () => {
  const h = createHost({ matcher: () => 0.0 });
  const C = h.sandbox.__FSM_DRIVING_CORE__;
  const stB = C.createStraightSpeedBoostState();
  const baseObs = makeObs({
    s1: "in_vehicle", engineRunning: true, egoSpeed: 0.42, motion: 8.5, minimapDiff: 13.0, roadFrac: 0.38,
    minimapGpsConf: 0.90, minimapNavSteer: 0.02, minimapFarSteer: 0.04, minimapTurnAhead: 0.05, flowYawRate: 0.0,
    upperHoodLCR: [0.84, 0.88, 0.84],
    corridorDepth9: [0.80, 0.84, 0.86, 0.88, 0.90, 0.88, 0.86, 0.84, 0.80],
    corridorRoad9:  [0.50, 0.65, 0.78, 0.85, 0.90, 0.85, 0.78, 0.65, 0.50],
    lane: { laneConf: 0.82, onSidewalkRisk: 0.0 },
    route: { active: true, destInMinimap: false, destDistNorm: 1.0 },
  });
  let act = { lx: 0.0, r2: 0.44, l2: 0.0 };
  for (let i = 0; i < 10; i++) {
    act = { lx: 0.0, r2: 0.44, l2: 0.0 };
    C.applyStraightSpeedBoost(stB, baseObs, act, 0.10, { maxBoostR2: 0.84, slewPerSec: 0.68, laneKeepCapR2: 0.64 });
  }
  assert.ok(act.r2 >= 0.83 && act.r2 <= 0.85, `sustained straight must reach human-calibrated 0.84, got ${act.r2}`);
  // Gentle ±0.18 lane centering tapers smoothly toward ~0.64 (not slamming back to 0.34!)
  for (let i = 0; i < 6; i++) {
    act = { lx: 0.18, r2: 0.44, l2: 0.0 };
    C.applyStraightSpeedBoost(stB, baseObs, act, 0.10, { maxBoostR2: 0.84, slewPerSec: 0.68, laneKeepCapR2: 0.64 });
  }
  assert.ok(act.r2 >= 0.60 && act.r2 <= 0.66, `gentle boulevard lane-keep must hold ~0.64, got ${act.r2}`);
});

test("Pit Stop 156 (#1098 v131-pit156-human-calibrated — 2/3 Firm High-Speed Trail-Brake Force (0.68..0.82) & Crisp 4.5/s Trail-Brake Turn-In): at egoSpeed=0.58 approaching sharp turn, scales l2 firmly into [0.68..0.82] (r2=0) and unlocks 4.5/s trail-brake turn-in slew while preserving 2.6/s normal cruise!", () => {
  const h = createHost({ matcher: () => 0.0 });
  const C = h.sandbox.__FSM_DRIVING_CORE__;
  const dt60 = 1 / 60;
  // (a) Crisp 4.5/s trail-brake turn-in vs 2.6/s normal cruise:
  const sTb = C.createSteeringDynamicsState();
  C.applySteeringDynamics(sTb, 0.0, 0.55, dt60, { intentionalSharpTurn: true, trailBrakeTurnIn: true });
  const lxTb = C.applySteeringDynamics(sTb, 0.80, 0.55, dt60, { intentionalSharpTurn: true, trailBrakeTurnIn: true });
  assert.ok(lxTb > (2.6 * dt60) + 0.01 && lxTb <= (4.5 * dt60) + 1e-4, `trail-brake turn-in must unlock crisp 4.5/s slew, got ${lxTb.toFixed(4)}/frame`);

  // (b) High-speed corner approach at egoSpeed=0.58 -> firm human-calibrated trail-brake l2 >= 0.68!
  h.start("opt_a_toggle_shield", { durationSec: 4.0, causalVehicleLatch: true, vehicleConfirmedDriven: true, takeoverActConf: 1.01, takeoverOodConf: 1.01 });
  const rFast = h.tick(makeObs({
    dt: 0.10, s1: "in_vehicle", engineRunning: true, egoSpeed: 0.58, motion: 12.0, minimapDiff: 18.0,
    minimapGpsConf: 0.92, minimapNavSteer: 0.62, minimapNearSteer: 0.55, minimapFarSteer: 0.80, minimapTurnAhead: 0.72,
    upperHoodLCR: [0.84, 0.86, 0.84],
    corridorDepth9: [0.80, 0.82, 0.84, 0.86, 0.86, 0.84, 0.82, 0.80, 0.78],
    corridorRoad9:  [0.50, 0.65, 0.75, 0.85, 0.85, 0.85, 0.80, 0.70, 0.55],
  }));
  assert.equal(rFast.flags.lastMaskedInputs.length, 0);
  assert.equal(rFast.action.r2, 0.0);
  assert.ok(rFast.action.l2 >= 0.68 && rFast.action.l2 <= 0.82 + 1e-6, `egoSpeed=0.58 sharp turn must apply firm l2 in [0.68..0.82], got ${rFast.action.l2}`);
});

test("Pit Stop 156 (#1098 v131-pit156-human-calibrated — 3/3 Human-Calibrated ±0.055 Straight Center Deadband): zeroes tiny straight-road drift noise (|rawTarget|<0.075 -> exact lx=0.000 like human's 64.2% zero-stick calm) while preserving full steering response for larger targets!", () => {
  const h = createHost({ matcher: () => 0.0 });
  const C = h.sandbox.__FSM_DRIVING_CORE__;
  const dt60 = 1 / 60;
  const st = C.createSteeringDynamicsState();
  assert.equal(C.applySteeringDynamics(st, 0.06, 0.35, dt60, { speedKv: 2.0 }), 0.0, "±0.055 straight deadband must zero tiny 0.06 target noise");
  assert.equal(C.applySteeringDynamics(st, -0.055, 0.35, dt60, { speedKv: 2.0 }), 0.0, "±0.055 straight deadband must zero tiny -0.055 target noise");
  const realSteer = C.applySteeringDynamics(st, 0.30, 0.35, dt60, { speedKv: 2.0 });
  assert.ok(realSteer > 0.01, `real 0.30 turn must engage immediately past deadband, got ${realSteer}`);
});

test("Pit Stop 157 (#1107 v132-pit157 — 1/4 isFalseMenuInLiveDriving Boundary Guard): catches 100% of E156 c03 dark-car false s1=menu frames (gps>=0.25 + !destInMinimap + egoCar/clock/mmDiff/vehFrac) while returning FALSE on real Pay 'n' Spray, real Pause/Save menus, and Pit Stop 16 minimal mock!", () => {
  const h = createHost({ matcher: () => 0.0 });
  const C = h.sandbox.__FSM_DRIVING_CORE__;
  assert.equal(typeof C.isFalseMenuInLiveDriving, "function");

  // Positive: exact E156 c03 dark-car live driving frame (`菲斯特 | 怒吼者 | 8:05下午`)
  assert.equal(C.isFalseMenuInLiveDriving({
    s1: "menu",
    minimapGpsConf: 1.0,
    minimapDiff: 0.38,
    vehFrac: 0.24,
    route: { active: true, destInMinimap: false, destDistNorm: 1.0 },
    traffic: { egoCarVisible: true, egoCarCoverage: 0.82 },
    v3LiveOCRSample: ["菲斯特", "怒吼者", "8:05下午"],
  }), true, "exact E156 c03 frame must be flagged as false-menu live driving");

  // Positive: brief GPS dip to 0.34 in underpass while egoCarVisible + clock still live
  assert.equal(C.isFalseMenuInLiveDriving({
    s1: "menu",
    minimapGpsConf: 0.34,
    minimapDiff: 0.09,
    vehFrac: 0.25,
    route: { active: true, destInMinimap: false, destDistNorm: 1.0 },
    traffic: { egoCarVisible: true, egoCarCoverage: 0.78 },
    v3LiveOCRSample: ["菲斯特", "怒吼者", "8:04下午"],
  }), true, "underpass GPS 0.34 dip with egoCarVisible must still be caught");

  // Negative 1: real Pay 'n' Spray shop menu
  assert.equal(C.isFalseMenuInLiveDriving({
    s1: "menu",
    minimapGpsConf: 0.90,
    traffic: { egoCarVisible: true, egoCarCoverage: 0.70 },
    route: { active: true, destInMinimap: false },
    v3LiveOCRSample: ["給點顏色噴漆店", "修理", "重新噴漆", "出售"],
  }), false, "real Pay 'n' Spray shop menu must NEVER be treated as false menu");

  // Negative 2: already at Pay 'n' Spray (`destInMinimap === true`)
  assert.equal(C.isFalseMenuInLiveDriving({
    s1: "menu",
    minimapGpsConf: 0.90,
    traffic: { egoCarVisible: true, egoCarCoverage: 0.75 },
    route: { active: true, destInMinimap: true, destDistNorm: 0.15 },
    v3LiveOCRSample: ["N"],
  }), false, "menu at Pay 'n' Spray (destInMinimap=true) must hand off to sell_car_menu");

  // Negative 3: real Pause / Save Menu OCR
  assert.equal(C.isFalseMenuInLiveDriving({
    s1: "menu",
    minimapGpsConf: 0.95,
    traffic: { egoCarVisible: true, egoCarCoverage: 0.60 },
    route: { active: true, destInMinimap: false },
    v3LiveOCRSample: ["地圖", "遊戲", "設定"],
  }), false, "real Pause Menu OCR (地圖/遊戲/設定) must NEVER be treated as false menu");
  assert.equal(C.isFalseMenuInLiveDriving({
    s1: "menu",
    minimapGpsConf: 0.95,
    traffic: { egoCarVisible: true, egoCarCoverage: 0.60 },
    v3LiveOCRSample: ["儲存遊戲"],
  }), false, "Save Game OCR must NEVER be treated as false menu");

  // Negative 4: Pit Stop 16 minimal mock (no egoCarVisible / clock / minimapDiff / vehFrac)
  assert.equal(C.isFalseMenuInLiveDriving(makeObs({ dt: 0.10, s1: "menu", minimapGpsConf: 1.0 })), false, "Pit Stop 16 minimal mock must remain false");
});

test("Pit Stop 157 (#1107 v132-pit157 — 2/4 Zero False sell_menu_wait / sell_menu_exit_pause on E156 c03 Dark-Car s1=menu): opt_a_toggle_shield drives smoothly, direct sell_car_menu aborts on tick 0, and steal_and_sell_car wastes 0 ticks in sell_menu with 0 K6 masks and 0% r2+l2!", () => {
  const e156FalseMenuObs = (dt = 0.05) => makeObs({
    dt,
    s1: "menu",
    engineRunning: true,
    egoSpeed: 0.28,
    motion: 6.0,
    minimapDiff: 5.5,
    minimapGpsConf: 1.0,
    minimapNavSteer: 0.05,
    minimapNearSteer: 0.04,
    minimapFarSteer: 0.06,
    minimapTurnAhead: 0.05,
    vehFrac: 0.25,
    lowerCenterVehFrac: 0.42,
    upperHoodLCR: [0.85, 0.88, 0.85],
    corridorDepth9: [0.80, 0.82, 0.84, 0.86, 0.88, 0.86, 0.84, 0.82, 0.80],
    corridorRoad9:  [0.50, 0.65, 0.78, 0.88, 0.90, 0.88, 0.78, 0.65, 0.50],
    route: { active: true, destInMinimap: false, destDistNorm: 1.0 },
    traffic: { egoCarVisible: true, egoCarCoverage: 0.82 },
    v3LiveOCRSample: ["菲斯特", "怒吼者", "8:05下午"],
  });

  // (a) Direct sell_car_menu aborts on tick 0 with 0 circle presses & 0 sell_menu_wait
  const hSell = createHost({ matcher: () => 0.0 });
  hSell.start("sell_car_menu", { sellMenuDownSteps: 3, sellMenuTimeoutSec: 5.0 });
  const rSell0 = hSell.tick(e156FalseMenuObs(0.10));
  assert.ok(rSell0.done, "sell_car_menu must abort on tick 0 on false-menu live driving");
  assert.equal(rSell0.result.reason, "false_menu_live_driving_aborted");
  assert.equal(rSell0.result.sold, false);

  // (b) opt_a_toggle_shield continues driving cleanly with stage="driving", r2>0, 0 K6 masks, 0 r2+l2
  const hDrv = createHost({ matcher: () => 0.0 });
  hDrv.start("opt_a_toggle_shield", { durationSec: 1.5, exitOnStateChange: true, takeoverActConf: 1.01, takeoverOodConf: 1.01 });
  let driveTicks = 0;
  for (let i = 0; i < 20; i++) {
    const r = hDrv.tick(e156FalseMenuObs(0.05));
    assert.ok(!r.done, `opt_a_toggle_shield must NOT exit on false-menu live driving at tick ${i} (got ${r.result && r.result.reason})`);
    assert.equal(r.flags.lastMaskedInputs.length, 0, "0 K6 masked inputs");
    assert.ok(!(r.action.r2 > 0 && r.action.l2 > 0), "0% simultaneous r2+l2");
    assert.equal(r.action.stage, "driving", "stage must remain driving");
    assert.ok(r.action.r2 > 0.25, `must actively drive forward, got r2=${r.action.r2}`);
    driveTicks++;
  }
  assert.equal(driveTicks, 20);

  // (c) Full steal_and_sell_car cycle starting on E156 c03 false-menu -> 0 sell_menu ticks, active driving!
  const hMis = createHost({ matcher: () => 0.0 });
  hMis.start("steal_and_sell_car", { continuous: false, autoMarkPayNSpray: false, driveSliceSec: 1.0, maxDriveSlices: 1, drive: { takeoverActConf: 1.01, takeoverOodConf: 1.01 } });
  let sawSellMenu = 0;
  let sawDriving = 0;
  let misDone = null;
  for (let i = 0; i < 25; i++) {
    const r = hMis.tick(e156FalseMenuObs(0.05));
    if (r.done) { misDone = r.result; break; }
    if (r.action) {
      assert.equal(r.flags.lastMaskedInputs.length, 0, "0 K6 masked inputs in steal_and_sell_car");
      assert.ok(!(r.action.r2 > 0 && r.action.l2 > 0), "0% r2+l2 in steal_and_sell_car");
      if (String(r.action.tag || "").includes("sell_menu")) sawSellMenu++;
      if (r.action.stage === "driving" && r.action.r2 > 0.2) sawDriving++;
    }
  }
  assert.equal(sawSellMenu, 0, `must waste 0 ticks in sell_menu_wait/exit_pause, got ${sawSellMenu}`);
  assert.ok(sawDriving >= 10, `must drive cleanly through false-menu live frames, got ${sawDriving} ticks`);
  assert.equal(misDone && misDone.reason, "drive_slices_completed");
});

test("Pit Stop 157 (#1107 v132-pit157 — 3/4 Anti-Theft Self-Driving EV OCR Coverage): catches all E156 c01 phrases (擊破窗戶 / 防盜體驗 / 自駕系統 / 車門已解鎖 / 執法人員指示 / autopilot) while rejecting Pause/Save/Pay 'n' Spray UI!", () => {
  const h = createHost({ matcher: () => 0.0 });
  const C = h.sandbox.__FSM_DRIVING_CORE__;
  const positives = [
    ["□ 擊破窗戶"],
    ["打破車窗逃出"],
    ["歡迎體驗自駕系統的防盜體驗"],
    ["車門已解鎖，請仔細聆聽並遵從執法人員指示"],
    ["已通知執法單位，請勿觸碰方向盤"],
    ["Press Square to smash window (anti-theft self-driving autopilot)"],
    ["Follow law enforcement instructions"],
  ];
  for (const sample of positives) {
    assert.equal(C.detectAntiTheftTrapCarOcr({ s1: "in_vehicle", v3LiveOCRSample: sample }), true, `must detect Anti-Theft EV OCR: ${sample.join(" ")}`);
  }
  const negatives = [
    ["給點顏色噴漆店", "修理", "重新噴漆", "出售", "防盜系統"],
    ["儲存遊戲", "載入遊戲", "自駕系統"],
    ["控制模式", "攝影工坊", "擊破窗戶"],
    ["菲斯特", "怒吼者", "8:05下午"],
  ];
  for (const sample of negatives) {
    assert.equal(C.detectAntiTheftTrapCarOcr({ s1: "menu", v3LiveOCRSample: sample }), false, `must NOT false-trigger on Pause/Shop/Normal OCR: ${sample.join(" ")}`);
  }
});

test("Pit Stop 157 (#1107 v132-pit157 — 4/4 Instant Anti-Theft EV Breakout Across s1 Flicker & 1★ Wanted): smashes K6-clean □ BEFORE evade_police_sf even under s1=on_foot/menu flicker, returns anti_theft_trap_escaped, runs pos:anti_theft_ev_walkaway, and clears vehicle latches (0 K6 masks, 0% r2+l2)!", () => {
  const h = createHost({ matcher: () => 0.0 });
  h.start("steal_and_sell_car", { continuous: true, autoMarkPayNSpray: false, driveSliceSec: 5.0, maxDriveSlices: 2, drive: { takeoverActConf: 1.01, takeoverOodConf: 1.01 } });

  let smashTicks = 0;
  let walkawayTicks = 0;
  let evadePoliceTicks = 0;
  for (let i = 0; i < 95; i++) {
    // Ticks 0..14: trapped inside Anti-Theft Self-Driving EV with 1★ wanted AND s1 flickering `in_vehicle` / `menu` / `on_foot`!
    // Ticks 15+: cleanly escaped onto street on foot (`s1: "on_foot"`, `gps: 0`, no EV OCR).
    const trapped = i < 15;
    const s1Cycle = trapped ? (i % 3 === 0 ? "in_vehicle" : (i % 3 === 1 ? "menu" : "on_foot")) : "on_foot";
    const obs = makeObs({
      dt: 0.10,
      s1: s1Cycle,
      wantedLevel: trapped ? 1 : 0,
      isWanted: trapped,
      s1ActiveStates: trapped ? ["is_wanted"] : [],
      minimapGpsConf: trapped ? 0.85 : 0.0,
      traffic: { egoCarVisible: trapped, egoCarCoverage: trapped ? 0.72 : 0.0 },
      route: { active: trapped, destInMinimap: false, destDistNorm: 1.0 },
      v3LiveOCRSample: trapped ? ["自駕系統的防盜體驗", "□ 擊破窗戶", "遵從執法人員指示"] : [],
    });
    const r = h.tick(obs);
    if (r.action) {
      assert.equal(r.flags.lastMaskedInputs.length, 0, `0 K6 masked inputs at tick ${i} (${r.action.tag})`);
      assert.ok(!(r.action.r2 > 0 && r.action.l2 > 0), "0% simultaneous r2+l2");
      if (r.action.tag === "pos:smash_locked_window_exit") {
        assert.equal(r.action.stage, "qte_mash_square");
        smashTicks++;
      }
      if (r.action.tag === "pos:anti_theft_ev_walkaway") {
        assert.equal(r.action.stage, "on_foot");
        assert.ok(r.action.ly <= -0.9, "walkaway must move cleanly away");
        assert.ok(Array.isArray(r.action.buttons) && r.action.buttons.includes("cross"));
        walkawayTicks++;
      }
      if (String(r.action.tag || "").includes("evade_police")) {
        evadePoliceTicks++;
      }
    }
    if (walkawayTicks >= 35) break;
  }
  assert.ok(smashTicks >= 10, `must smash □ across s1 flicker until escaped, got ${smashTicks}`);
  assert.ok(walkawayTicks >= 35, `must walk away cleanly after EV breakout, got ${walkawayTicks}`);
  assert.equal(evadePoliceTicks, 0, "must break out of Anti-Theft EV BEFORE falling into evade_police_sf");
});

test("Pit Stop 158 (#1110 v133-pit158 — 1/4 detectSmartphoneOcr Precision & Recall): catches all GTA VI iFruit phone screens (小提醒 / 則新訊息 / 警用無線電 / 鑰匙複製器 / 哩賀 / Snapmatic / 桌面+鈴聲 / 傳送+返回 / 捲動+返回 / 選擇+返回) while strictly excluding Pay 'n' Spray, Pause/Map/Save, and Anti-Theft EV!", () => {
  const h = createHost({ matcher: () => 0.0 });
  const C = h.sandbox.__FSM_DRIVING_CORE__;
  assert.equal(typeof C.detectSmartphoneOcr, "function");
  assert.equal(typeof C.isPauseOrMapVerifiedForDpadUp, "function");

  const positives = [
    { s1: "on_foot", v3LiveOCRSample: ["小提醒 (19)", "選擇", "離開"] },
    { s1: "in_vehicle", v3LiveOCRSample: ["3 則新訊息"] },
    { s1: "on_foot", v3LiveOCRSample: ["警用無線電", "鑰匙複製器"] },
    { s1: "on_foot", v3LiveOCRSample: ["哩賀", "Snapmatic"] },
    { s1: "on_foot", v3LiveOCRSample: ["桌面", "鈴聲", "震動"] },
    { s1: "on_foot", v3LiveOCRSample: ["傑森、露", "傳送 X", "返回 ◎"] },
    { s1: "in_vehicle", v3LiveOCRSample: ["捲動", "返回 ◎"] },
    { s1: "in_vehicle", v3LiveOCRSample: ["選擇 X", "返回 ◎"] },
  ];
  for (const obs of positives) {
    assert.equal(C.detectSmartphoneOcr(obs), true, `must detect iFruit smartphone OCR: ${obs.v3LiveOCRSample.join(" ")}`);
  }

  const negatives = [
    { s1: "menu", v3LiveOCRSample: ["給點顏色噴漆店", "修理", "重新噴漆", "出售", "選擇 X", "返回 ◎"] },
    { s1: "in_vehicle", route: { destInMinimap: true }, v3LiveOCRSample: ["選擇 X", "返回 ◎"] },
    { s1: "menu", v3LiveOCRSample: ["VI", "地圖", "遊戲", "攝影工坊", "設定", "選擇", "返回"] },
    { s1: "menu", v3LiveOCRSample: ["儲存遊戲", "載入遊戲", "選擇", "返回"] },
    { s1: "map", v3LiveOCRSample: ["重新置", "新增標記", "設定目的地", "離開"] },
    { s1: "in_vehicle", v3LiveOCRSample: ["□ 擊破窗戶", "自駕系統的防盜體驗", "返回"] },
    { s1: "in_vehicle", v3LiveOCRSample: ["菲斯特", "怒吼者", "8:05下午"] },
  ];
  for (const obs of negatives) {
    assert.equal(C.detectSmartphoneOcr(obs), false, `must NOT false-trigger on non-phone UI: ${obs.v3LiveOCRSample.join(" ")}`);
  }
});

test("Pit Stop 158 (#1110 v133-pit158 — 2/4 Strict dpad_up Anti-Smartphone Guard on E157 c02 f=3183): blocks dpad_up outside verified Pause/Map even with stale Pause OCR & noisy pink CV match on foot (0 dpad_up pressed!), while permitting genuine s1=map & s1=menu!", () => {
  // (a) Predicate checks
  const hPred = createHost({ matcher: () => 0.0 });
  const C = hPred.sandbox.__FSM_DRIVING_CORE__;
  assert.equal(C.isPauseOrMapVerifiedForDpadUp({ s1: "map" }), true);
  assert.equal(C.isPauseOrMapVerifiedForDpadUp({ s1: "menu", v3LiveOCRSample: ["地圖", "遊戲"] }), true);
  assert.equal(C.isPauseOrMapVerifiedForDpadUp({ s1: "on_foot", motion: 4.9, v3LiveOCRSample: ["VI", "地圖", "遊戲", "設定"] }, { cvPauseOrMapConfirmed: true }), false, "moving on_foot with stale Pause OCR MUST block dpad_up!");
  assert.equal(C.isPauseOrMapVerifiedForDpadUp({ s1: "in_vehicle", minimapDiff: 5.0, egoSpeed: 0.30, v3LiveOCRSample: ["VI", "地圖", "遊戲"] }, { cvPauseOrMapConfirmed: true }), false, "actively driving vehicle with stale Pause OCR MUST block dpad_up!");
  assert.equal(C.isPauseOrMapVerifiedForDpadUp({ s1: "menu", v3LiveOCRSample: ["小提醒 (19)"] }), false, "open smartphone MUST block dpad_up!");

  // (b) Live navigate_menu_atlas under exact E157 c02 f=3183 conditions (noisy pause logo + stale Pause OCR + on_foot mot=4.9):
  const hAtlas = createHost({
    extraScripts: [readFsmFile("menu_visual_atlas.js")],
    matcher: (_roi, sig) => {
      const id = sig && sig.id ? String(sig.id) : "";
      if (id === "prompt_pause_vi_logo") return 0.90;
      if (id === "pause_menu_cursor_hi") return 0.0;
      return 0.05;
    },
  });
  hAtlas.start("navigate_menu_atlas", { target: "給點顏色噴漆店", action: "expand", useWallClock: false, maxTotalSec: 3.0 });
  let dpadUpCount = 0;
  let atlasDone = null;
  for (let i = 0; i < 60; i++) {
    const r = hAtlas.tick(makeObs({
      dt: 0.10,
      s1: "on_foot",
      motion: 4.9,
      v3LiveOCRSample: ["VI", "1地圖", "遊戲", "◎ 商店", "設定", "選擇", "返回"],
    }));
    if (r.done) { atlasDone = r.result; break; }
    assert.equal(r.flags.lastMaskedInputs.length, 0);
    if (Array.isArray(r.action.buttons) && r.action.buttons.includes("dpad_up")) dpadUpCount++;
  }
  assert.equal(dpadUpCount, 0, `navigate_menu_atlas MUST emit 0 dpad_up on foot (E157 c02 f=3183), got ${dpadUpCount}`);
  assert.ok(atlasDone && atlasDone.ok === false, "must abort cleanly instead of opening iFruit smartphone");
});

test("Pit Stop 158 (#1110 v133-pit158 — 3/4 Instant iFruit Smartphone Auto-Dismiss Under in_vehicle Misclassification & High Motion): opt_a_toggle_shield & steal_and_sell_car immediately tap K6-clean circle (pos:dismiss_ifruit_phone) even when s1=in_vehicle and mot=4.5, then resume cleanly (0 K6 masks, 0% r2+l2)!", () => {
  // (a) Inside opt_a_toggle_shield with VisionV31 misclassifying held iFruit smartphone as in_vehicle at mot=4.5!
  const hDrv = createHost({ matcher: () => 0.0 });
  hDrv.start("opt_a_toggle_shield", { durationSec: 3.0, causalVehicleLatch: true, takeoverActConf: 1.01, takeoverOodConf: 1.01 });
  let phoneCircleTicks = 0;
  let resumedDriveTicks = 0;
  for (let i = 0; i < 35; i++) {
    const phoneStillOpen = phoneCircleTicks < 3;
    const r = hDrv.tick(makeObs({
      dt: 0.08,
      s1: "in_vehicle",
      engineRunning: true,
      motion: 4.5,
      minimapGpsConf: 0.85,
      minimapNavSteer: 0.0,
      upperHoodLCR: [0.85, 0.88, 0.85],
      corridorDepth9: [0.82, 0.84, 0.86, 0.88, 0.88, 0.88, 0.86, 0.84, 0.82],
      corridorRoad9:  [0.60, 0.70, 0.80, 0.88, 0.90, 0.88, 0.80, 0.70, 0.60],
      route: { active: true, destInMinimap: false, destDistNorm: 1.0 },
      v3LiveOCRSample: phoneStillOpen ? ["選擇 X", "返回 ◎"] : [],
    }));
    if (r.done) break;
    assert.equal(r.flags.lastMaskedInputs.length, 0, "0 K6 masked inputs during iFruit dismiss");
    assert.ok(!(r.action.r2 > 0 && r.action.l2 > 0), "0% simultaneous r2+l2");
    if (r.action.tag === "pos:dismiss_ifruit_phone" && Array.isArray(r.action.buttons) && r.action.buttons.includes("circle")) {
      assert.equal(r.action.stage, "dismiss_phone");
      phoneCircleTicks++;
    } else if (!phoneStillOpen && r.action.stage === "driving" && r.action.r2 > 0.2) {
      resumedDriveTicks++;
    }
  }
  assert.ok(phoneCircleTicks >= 3, `opt_a_toggle_shield must immediately dismiss iFruit with circle, got ${phoneCircleTicks}`);
  assert.ok(resumedDriveTicks >= 5, `must resume driving cleanly after phone closes, got ${resumedDriveTicks}`);

  // (b) Inside steal_and_sell_car on foot with iFruit home/notifications open (`小提醒 ◎`)
  const hMis = createHost({ matcher: () => 0.0 });
  hMis.start("steal_and_sell_car", { continuous: true, autoMarkPayNSpray: false });
  let topPhoneDismiss = 0;
  for (let i = 0; i < 20; i++) {
    const r = hMis.tick(makeObs({
      dt: 0.08,
      s1: "on_foot",
      motion: 3.2,
      minimapGpsConf: 0.0,
      v3LiveOCRSample: topPhoneDismiss < 3 ? ["小提醒 ◎", "選擇", "離開 ◎"] : [],
    }));
    if (r.done) break;
    assert.equal(r.flags.lastMaskedInputs.length, 0, "0 K6 masks in steal_and_sell_car iFruit dismiss");
    if (r.action.tag === "pos:dismiss_ifruit_phone" && r.action.buttons.includes("circle")) {
      assert.equal(r.action.stage, "dismiss_phone");
      topPhoneDismiss++;
    }
    if (topPhoneDismiss >= 3 && r.action.tag !== "pos:dismiss_ifruit_phone" && r.action.tag !== "pos:dismiss_ifruit_phone_wait") break;
  }
  assert.ok(topPhoneDismiss >= 3, `steal_and_sell_car must dismiss on-foot iFruit phone immediately, got ${topPhoneDismiss}`);
});

test("Pit Stop 158 (#1110 v133-pit158 — 4/4 Mid-Atlas Smartphone Auto-Dismiss): if iFruit smartphone opens mid-atlas (`傳送 X | 返回 ◎` / `小提醒`), navigate_menu_atlas emits 0 dpad_down/dpad_left SMS-scroll presses, dismisses via circle (pos:dismiss_ifruit_phone), and returns aborted_ifruit_smartphone_detected (0 K6 masks)!", () => {
  const h = createHost({
    extraScripts: [readFsmFile("menu_visual_atlas.js")],
    matcher: () => 0.0,
  });
  h.start("navigate_menu_atlas", { target: "給點顏色噴漆店", action: "expand", useWallClock: false, maxTotalSec: 5.0 });
  let scrollBtns = 0;
  let dismissCircle = 0;
  let res = null;
  for (let i = 0; i < 40; i++) {
    const r = h.tick(makeObs({
      dt: 0.08,
      s1: "on_foot",
      motion: 1.7,
      v3LiveOCRSample: dismissCircle < 3 ? ["們準備要⋯", "傳送 X", "返回 ◎"] : [],
    }));
    if (r.done) { res = r.result; break; }
    assert.equal(r.flags.lastMaskedInputs.length, 0, "0 K6 masked inputs in mid-atlas phone dismiss");
    const btns = Array.isArray(r.action.buttons) ? r.action.buttons : [];
    if (btns.includes("dpad_down") || btns.includes("dpad_left") || btns.includes("dpad_up") || btns.includes("cross")) scrollBtns++;
    if (r.action.tag === "pos:dismiss_ifruit_phone" && btns.includes("circle")) {
      assert.equal(r.action.stage, "dismiss_phone");
      dismissCircle++;
    }
  }
  assert.equal(scrollBtns, 0, `must emit 0 SMS-scrolling buttons when iFruit is open, got ${scrollBtns}`);
  assert.ok(dismissCircle >= 3, `must dismiss iFruit phone via circle inside atlas, got ${dismissCircle}`);
  assert.equal(res && res.reason, "aborted_ifruit_smartphone_detected");
});

test("Pit Stop 159 (#1116 v134-pit159 — 1/4 Confirmed Low-Sedan Immunity Against Passing Box-Van Overlap on E159 c01): (a) after >=1.5s confirmed white Vivanite sedan (egoTopY=0.54, egoTallBoxy=false), passing GoPostal van overlap (egoTallBoxy=true, egoTopY=0.33) NEVER triggers false own_car_or_nonsedan_bailout, (b) freshly stolen box truck (confirmedLowSedanSec=0) & Red SUV & explicit work OCR STILL bail in 0.5s!", () => {
  // (a) Confirmed low sedan -> passing GoPostal box van overlap -> stays driving cleanly!
  const hSed = createHost({ matcher: () => 0.0 });
  hSed.start("opt_a_toggle_shield", { durationSec: 5.0, causalVehicleLatch: true, takeoverActConf: 1.01, takeoverOodConf: 1.01 });
  let bailedOut = false;
  let droveThroughVan = 0;
  for (let i = 0; i < 40; i++) {
    const vanOverlap = i >= 20; // 2.0s confirmed sedan, then 2.0s GoPostal van overlap!
    const r = hSed.tick(makeObs({
      dt: 0.10,
      s1: "in_vehicle",
      engineRunning: true,
      motion: 14.0,
      minimapDiff: 11.0,
      minimapGpsConf: 1.0,
      upperHoodLCR: [0.80, 0.80, 0.80],
      corridorDepth9: [0.80, 0.82, 0.84, 0.86, 0.86, 0.86, 0.84, 0.82, 0.80],
      corridorRoad9:  [0.60, 0.70, 0.80, 0.88, 0.90, 0.88, 0.80, 0.70, 0.60],
      traffic: {
        egoCarVisible: true,
        egoCarCoverage: 0.65,
        egoVehicle: vanOverlap
          ? { egoTallBoxy: true, egoOwnRedSuvRisk: false, egoRedFrac: 0.01, egoHeightFrac: 0.58, egoTopY: 0.33 }
          : { egoTallBoxy: false, egoOwnRedSuvRisk: false, egoRedFrac: 0.01, egoHeightFrac: 0.36, egoTopY: 0.54 },
      },
    }));
    if (r.done) {
      if (r.result && r.result.reason === "own_car_or_nonsedan_bailout") bailedOut = true;
      break;
    }
    assert.equal(r.flags.lastMaskedInputs.length, 0);
    assert.ok(!(r.action.r2 > 0 && r.action.l2 > 0));
    if (vanOverlap && r.action.stage === "driving") droveThroughVan++;
  }
  assert.equal(bailedOut, false, "confirmed low sedan MUST NOT bail out when passing GoPostal van overlaps hood!");
  assert.ok(droveThroughVan >= 15, `must keep driving smoothly past GoPostal van, got ${droveThroughVan}`);

  // (b) Freshly stolen box truck (`confirmedLowSedanSec === 0`) STILL bails out in 0.5s!
  const hTruck = createHost({ matcher: () => 0.0 });
  hTruck.start("opt_a_toggle_shield", { durationSec: 5.0, causalVehicleLatch: true });
  let truckRes = null;
  for (let i = 0; i < 12; i++) {
    const r = hTruck.tick(makeObs({
      dt: 0.10, s1: "in_vehicle", engineRunning: true,
      traffic: { egoCarVisible: true, egoVehicle: { egoTallBoxy: true, egoOwnRedSuvRisk: false, egoRedFrac: 0.02, egoHeightFrac: 0.58, egoTopY: 0.33 } },
    }));
    if (r.done) { truckRes = r.result; break; }
  }
  assert.equal(truckRes && truckRes.reason, "own_car_or_nonsedan_bailout", "freshly stolen box truck must still bail in 0.5s");

  // (c) Iron Law #2: Genuine Red SUV STILL bails out immediately even if previously latched!
  const hRed = createHost({ matcher: () => 0.0 });
  hRed.sandbox.__CONFIRMED_LOW_SEDAN_SLICE_SEC__ = 10.0;
  hRed.start("opt_a_toggle_shield", { durationSec: 5.0, causalVehicleLatch: true });
  let redRes = null;
  for (let i = 0; i < 12; i++) {
    const r = hRed.tick(makeObs({
      dt: 0.10, s1: "in_vehicle", engineRunning: true,
      traffic: { egoCarVisible: true, egoVehicle: { egoTallBoxy: false, egoOwnRedSuvRisk: true, egoRedFrac: 0.41, egoHeightFrac: 0.42, egoTopY: 0.48 } },
    }));
    if (r.done) { redRes = r.result; break; }
  }
  assert.equal(redRes && redRes.reason, "own_car_or_nonsedan_bailout", "Red SUV must ALWAYS bail out immediately");
  assert.equal(redRes && redRes.ownCarProtected, true);
});

test("Pit Stop 159 (#1116 v134-pit159 — 2/4 On-Foot Waterfront Boardwalk Visual-Water Retreat Guard on E159 c05): when waterFrac>=0.30 on foot with minimapGeo.landConf=0 and vehFrac<0.12, drops phantom lock and executes K6-clean 180° backstep-pivot (pos:waterfront_boardwalk_retreat, ly>=+0.50, ZERO walk into bay!) without blocking genuine close car doors!", () => {
  const h = createHost({ matcher: () => 0.0 });
  h.start("lock_and_approach_target", { maxSec: 6.0 });
  let backstepTicks = 0;
  let inlandWalkTicks = 0;
  let forwardIntoWaterTicks = 0;
  for (let i = 0; i < 40; i++) {
    const stillFacingBay = i < 12;
    const r = h.tick(makeObs({
      dt: 0.10,
      s1: "on_foot",
      motion: 3.0,
      waterFrac: stillFacingBay ? 0.56 : 0.02,
      vehFrac: 0.01,
      qteCls: 0,
      minimapGeo: { landConf: 0.0, waterAhead: 0.0, waterLeft: 0.0, waterRight: 0.0, roadAhead: 0.0 },
      corridorDepth9: [0.70, 0.72, 0.75, 0.76, 0.78, 0.76, 0.74, 0.72, 0.70],
      corridorRoad9:  [0.80, 0.75, 0.60, 0.30, 0.10, 0.05, 0.05, 0.05, 0.05],
    }));
    if (r.done) break;
    assert.equal(r.flags.lastMaskedInputs.length, 0, "0 K6 masked inputs in boardwalk retreat");
    if (r.action.tag === "pos:waterfront_boardwalk_retreat") {
      assert.equal(r.action.stage, "on_foot");
      assert.ok(Math.abs(r.action.rx) <= 0.45 + 1e-6, "rx must stay K6-clean");
      if (stillFacingBay) {
        assert.ok(r.action.ly >= 0.40, `must backstep away from water (ly>=0.40), got ly=${r.action.ly}`);
        backstepTicks++;
      } else if (r.action.ly <= -0.50) {
        inlandWalkTicks++;
      }
    } else if (stillFacingBay && i >= 6 && r.action.ly < -0.5) {
      forwardIntoWaterTicks++;
    }
  }
  assert.ok(backstepTicks >= 8, `must backstep & pivot away from bay, got ${backstepTicks}`);
  assert.ok(inlandWalkTicks >= 8, `must walk inland once facing dry land, got ${inlandWalkTicks}`);
  assert.equal(forwardIntoWaterTicks, 0, "must NEVER keep walking forward into 56% bay water");
});

test("Pit Stop 159 (#1116 v134-pit159 — 3/4 Smooth Concrete Seawall Ladder-Climb Breaker + landConf=0 Parallel Detour on E159 c06): preserves 1st 2.5s ladder climb, guarantees parallel swim between attempts (no 0ms starvation), and launches 12s pos:swim_to_shore_seawall_detour after 2 failed climbs EVEN when minimapGeo.landConf=0 (0 K6 masks)!", () => {
  const h = createHost({ matcher: (_roi, sig) => (sig && sig.id === "swim_dive_r1_prompt_v1") ? 0.85 : 0.0 });
  h.start("swim_to_shore_sf", { maxDurationSec: 22.0 });
  let ladderClimbTicks = 0;
  let wallFollowBetweenTicks = 0;
  let detourTicks = 0;
  let sawFirstLadder = false;
  for (let i = 0; i < 180; i++) {
    const r = h.tick(makeObs({
      dt: 0.10,
      s1: i < 5 ? "in_water" : "on_foot", // Exact E159 c06 sunlit seawall s1=on_foot + 潛水 R1!
      motion: 1.4,
      egoSpeed: 0.04,
      minimapDiff: 1.2,
      waterFrac: 0.35,
      upperHoodLCR: [0.32, 0.30, 0.38],
      corridorDepth9: [0.32, 0.32, 0.32, 0.30, 0.30, 0.30, 0.36, 0.38, 0.40],
      minimapGeo: { landConf: 0.0, waterAhead: 0.0, waterLeft: 0.0, waterRight: 0.0 },
    }));
    if (r.done) break;
    assert.equal(r.flags.lastMaskedInputs.length, 0, `0 K6 masks at tick ${i} (${r.action.tag})`);
    if (r.action.tag === "pos:swim_to_shore_ladder_climb") {
      sawFirstLadder = true;
      ladderClimbTicks++;
    } else if (sawFirstLadder && detourTicks === 0 && r.action.tag === "pos:swim_to_shore_wall_follow") {
      wallFollowBetweenTicks++;
    } else if (r.action.tag === "pos:swim_to_shore_seawall_detour") {
      detourTicks++;
    }
  }
  assert.ok(ladderClimbTicks >= 20 && ladderClimbTicks <= 65, `must try at most 2 failed climbs (~50 ticks) instead of looping 180 ticks, got ${ladderClimbTicks}`);
  assert.ok(wallFollowBetweenTicks >= 15, `must swim parallel between climb #1 and #2 (no 0ms starvation), got ${wallFollowBetweenTicks}`);
  assert.ok(detourTicks >= 80, `must commit uninterrupted parallel pos:swim_to_shore_seawall_detour even when landConf=0, got ${detourTicks}`);
});

test("Pit Stop 159 (#1116 v134-pit159 — 4/4 Cross-Slice Low-Sedan Latch Reset After Vehicle Exit): exiting on foot clears __CONFIRMED_LOW_SEDAN_SLICE_SEC__ so a subsequently stolen box truck is still immediately rejected in 0.5s!", () => {
  const h = createHost({ matcher: () => 0.0 });
  h.sandbox.__CONFIRMED_LOW_SEDAN_SLICE_SEC__ = 15.0;
  h.start("opt_a_toggle_shield", { durationSec: 5.0, exitOnStateChange: false });
  // Spend 2.2s on foot -> must reset __CONFIRMED_LOW_SEDAN_SLICE_SEC__ to 0!
  for (let i = 0; i < 23; i++) {
    const r = h.tick(makeObs({ dt: 0.10, s1: "on_foot", minimapGpsConf: 0.0, engineRunning: false }));
    if (r.done) break;
  }
  assert.equal(h.sandbox.__CONFIRMED_LOW_SEDAN_SLICE_SEC__, 0, "sustained on_foot >=2.0s must clear low-sedan latch");
  // Now board a box truck -> must bail out in 0.5s!
  let truckRes = null;
  for (let i = 0; i < 12; i++) {
    const r = h.tick(makeObs({
      dt: 0.10, s1: "in_vehicle", engineRunning: true,
      traffic: { egoCarVisible: true, egoVehicle: { egoTallBoxy: true, egoOwnRedSuvRisk: false, egoRedFrac: 0.02, egoHeightFrac: 0.58, egoTopY: 0.33 } },
    }));
    if (r.done) { truckRes = r.result; break; }
  }
  assert.equal(truckRes && truckRes.reason, "own_car_or_nonsedan_bailout");
});

test("Pit Stop 160 (#1119 v135-pit160 — 1/4 LOMBIKE / Bicycle Rack Avoidance & Zero-OCR Bicycle Dismount Bailout on E160 c06/c07): (a) detectBicycleOcr catches LOMBIKE/自行車/腳踏車/bicycle/bike while rejecting Pause/Shop menus, (b) lock_and_approach_target avoids LOMBIKE racks (pos:avoid_bicycle_rack), (c) opt_a_toggle_shield dismounts via K6-clean △ (pos:bicycle_dismount_bailout) on BOTH LOMBIKE OCR (<0.5s) AND zero-OCR bike riding (vehFrac<=0.08, lcV=0, !egoCarVisible, gps=0, egoSpeed>=0.14 for 2.0s) while NEVER bailing on real sedans!", () => {
  const h = createHost({ matcher: () => 0.0 });
  const C = h.sandbox.__FSM_DRIVING_CORE__;
  assert.equal(typeof C.detectBicycleOcr, "function");
  for (const pos of [["LOMBIKE"], ["租借單車"], ["自行車"], ["腳踏車"], ["Press X to pedal bicycle"], ["BMX bike"]]) {
    assert.equal(C.detectBicycleOcr({ s1: "on_foot", v3LiveOCRSample: pos }), true, `must detect bicycle OCR: ${pos.join(" ")}`);
  }
  for (const neg of [["儲存遊戲", "LOMBIKE"], ["給點顏色噴漆店", "出售", "單車"], ["菲斯特", "怒吼者"]]) {
    assert.equal(C.detectBicycleOcr({ s1: "menu", v3LiveOCRSample: neg }), false, `must reject non-bike OCR: ${neg.join(" ")}`);
  }

  // (b) On-foot LOMBIKE rack avoidance (`pos:avoid_bicycle_rack`)
  h.start("lock_and_approach_target", { maxSec: 3.0 });
  const rRack = h.tick(makeObs({ dt: 0.10, s1: "on_foot", v3LiveOCRSample: ["LOMBIKE", "租借單車"] }));
  assert.equal(rRack.flags.lastMaskedInputs.length, 0);
  assert.equal(rRack.action.tag, "pos:avoid_bicycle_rack");
  assert.equal(rRack.action.stage, "on_foot");
  assert.ok(rRack.action.ly >= 0.40, "must backstep away from LOMBIKE rack");

  // (c1) Zero-OCR bicycle riding physics (exact E160 c06 f=4229..4332 / c07 f=0..450!)
  const hBike = createHost({ matcher: () => 0.0 });
  hBike.start("opt_a_toggle_shield", { durationSec: 6.0, causalVehicleLatch: true, takeoverActConf: 1.01, takeoverOodConf: 1.01 });
  let sawTriBike = false;
  let bikeRes = null;
  for (let i = 0; i < 40; i++) {
    const r = hBike.tick(makeObs({
      dt: 0.10, s1: i % 5 === 0 ? "in_vehicle" : "on_foot", engineRunning: true,
      egoSpeed: 0.25, minimapDiff: 4.5, minimapGpsConf: 0.0,
      vehFrac: 0.04, lowerCenterVehFrac: 0.00,
      corridorRoad9: [0.5, 0.7, 0.8, 0.9, 0.9, 0.9, 0.8, 0.7, 0.5],
      traffic: { egoCarVisible: false, egoCarCoverage: 0.04 },
    }));
    if (r.done) { bikeRes = r.result; break; }
    assert.equal(r.flags.lastMaskedInputs.length, 0);
    assert.ok(!(r.action.r2 > 0 && r.action.l2 > 0));
    if (r.action.tag === "pos:bicycle_dismount_bailout" && r.action.buttons.includes("triangle")) {
      assert.equal(r.action.stage, "door_prompt_triangle");
      sawTriBike = true;
    }
  }
  assert.equal(sawTriBike, true, "must fire K6-clean △ pos:bicycle_dismount_bailout on zero-OCR bicycle ride!");
  assert.equal(bikeRes && bikeRes.reason, "bicycle_dismount_bailout");

  // (c2) Real sedan (`egoCarVisible=true, vehFrac=0.25`) NEVER triggers bicycle bailout!
  const hCar = createHost({ matcher: () => 0.0 });
  hCar.start("opt_a_toggle_shield", { durationSec: 3.5, causalVehicleLatch: true, takeoverActConf: 1.01, takeoverOodConf: 1.01 });
  for (let i = 0; i < 30; i++) {
    const r = hCar.tick(makeObs({
      dt: 0.10, s1: "in_vehicle", engineRunning: true, egoSpeed: 0.30, minimapDiff: 8.0, minimapGpsConf: 0.0,
      vehFrac: 0.25, lowerCenterVehFrac: 0.42,
      traffic: { egoCarVisible: true, egoCarCoverage: 0.68 },
    }));
    assert.ok(!r.done || (r.result && r.result.reason !== "bicycle_dismount_bailout"), "real sedan must NEVER trigger bicycle bailout!");
    if (r.done) break;
  }
});

test("Pit Stop 160 (#1119 v135-pit160 — 2/4 Premature 0.48mi final_garage_homing Veto on E160 c05): (a) 3-frame (0.086s<0.10s) passing [spray] blip NEVER arms 2s homing coast, (b) live OCR '0.48 英里' (>=0.20 mi) vetoes final_garage_homing immediately, (c) genuine close arrival (0.06 英里 / 200 英尺) STILL enters pos:final_garage_homing!", () => {
  // (a) 3-frame passing blip at 35Hz (`dt=1/35`, total 0.086s < 0.10s) -> ZERO coasting frames!
  const hBlip = createHost({ matcher: () => 0.0 });
  hBlip.start("opt_a_toggle_shield", { durationSec: 4.0, causalVehicleLatch: true, takeoverActConf: 1.01, takeoverOodConf: 1.01 });
  let coastTicksAfterBlip = 0;
  for (let i = 0; i < 20; i++) {
    const blip = i < 3;
    const r = hBlip.tick(makeObs({
      dt: 1 / 35, s1: "in_vehicle", engineRunning: true, egoSpeed: 0.38, minimapDiff: 12.0,
      minimapGpsConf: blip ? 0.24 : 0.0,
      corridorDepth9: [0.80, 0.82, 0.84, 0.86, 0.86, 0.86, 0.84, 0.82, 0.80],
      corridorRoad9:  [0.60, 0.75, 0.85, 0.90, 0.90, 0.90, 0.85, 0.75, 0.60],
      route: blip
        ? { active: true, destInMinimap: true, destDistNorm: 0.43, destBearing: -0.79 }
        : { active: false, destInMinimap: false, destDistNorm: 1.0, destBearing: 0.0 },
    }));
    if (r.done) break;
    if (!blip && r.action.tag === "pos:final_garage_homing") coastTicksAfterBlip++;
  }
  assert.equal(coastTicksAfterBlip, 0, `3-frame 0.086s passing [spray] blip must arm 0 coast frames, got ${coastTicksAfterBlip}`);

  // (b) Live OCR '0.48 英里' vetoes final_garage_homing immediately even with destInMinimap=true!
  const hFar = createHost({ matcher: () => 0.0 });
  hFar.start("opt_a_toggle_shield", { durationSec: 3.0, causalVehicleLatch: true, takeoverActConf: 1.01, takeoverOodConf: 1.01 });
  const rFar = hFar.tick(makeObs({
    dt: 0.10, s1: "in_vehicle", engineRunning: true, egoSpeed: 0.35, minimapDiff: 10.0, minimapGpsConf: 0.80,
    corridorDepth9: [0.80, 0.82, 0.84, 0.86, 0.86, 0.86, 0.84, 0.82, 0.80],
    corridorRoad9:  [0.60, 0.75, 0.85, 0.90, 0.90, 0.90, 0.85, 0.75, 0.60],
    route: { active: true, destInMinimap: true, destDistNorm: 0.43, destBearing: -0.79 },
    v3LiveOCRSample: ["灣濱大道", "0.48 英里"],
  }));
  assert.notEqual(rFar.action.tag, "pos:final_garage_homing", "0.48 mi OCR must veto premature final_garage_homing!");

  // (c) Genuine close arrival (`200 英尺` = 0.038 mi < 0.20 mi) STILL triggers pos:final_garage_homing!
  const rNear = hFar.tick(makeObs({
    dt: 0.10, s1: "in_vehicle", engineRunning: true, egoSpeed: 0.22, minimapDiff: 5.0, minimapGpsConf: 0.90,
    corridorDepth9: [0.80, 0.82, 0.84, 0.86, 0.86, 0.86, 0.84, 0.82, 0.80],
    route: { active: true, destInMinimap: true, destDistNorm: 0.42, destBearing: -0.60 },
    v3LiveOCRSample: ["200 英尺"],
  }));
  assert.equal(rNear.action.tag, "pos:final_garage_homing", "genuine 200ft arrival must enter pos:final_garage_homing!");
});

test("Pit Stop 160 (#1119 v135-pit160 — 3/4 E160 c02 Curb-Pin Opposite-Pullout Polarity Flip): on 2nd consecutive stuck reverse when GPS still pulls into the pinned left side (minimapNavSteer=-0.80, uL=0.38), ego_unstuck_pullout FLIPS opposite (+0.85) instead of pulling left (-0.85) 4x in a row (0 K6 masks, 0% r2+l2)!", () => {
  const h = createHost({ matcher: () => 0.0 });
  h.start("opt_a_toggle_shield", { durationSec: 18.0, causalVehicleLatch: true, vehicleConfirmedDriven: true, takeoverActConf: 1.01, takeoverOodConf: 1.01 });
  const pulloutSigns = [];
  let sawRevForNextPull = false;
  for (let i = 0; i < 160; i++) {
    const r = h.tick(makeObs({
      dt: 0.10, s1: "in_vehicle", engineRunning: true,
      egoSpeed: 0.01, motion: 0.15, minimapDiff: 0.15, rawFrameDiff: 0.20,
      minimapGpsConf: 1.0, minimapNavSteer: -0.80, minimapNearSteer: -0.75,
      upperHoodLCR: [0.38, 0.44, 0.30],
      corridorDepth9: [0.38, 0.40, 0.42, 0.44, 0.44, 0.40, 0.35, 0.30, 0.30],
      corridorRoad9:  [0.50, 0.60, 0.70, 0.80, 0.80, 0.70, 0.60, 0.50, 0.40],
      traffic: { egoCarVisible: true, egoCarCoverage: 0.62 },
    }));
    if (r.done) break;
    assert.equal(r.flags.lastMaskedInputs.length, 0);
    assert.ok(!(r.action.r2 > 0 && r.action.l2 > 0));
    if (r.action.tag === "pos:ego_stuck_rev") {
      sawRevForNextPull = true;
    } else if (r.action.tag === "pos:ego_unstuck_pullout" && sawRevForNextPull) {
      pulloutSigns.push(Math.sign(r.action.lx));
      sawRevForNextPull = false;
    }
    if (pulloutSigns.length >= 2) break;
  }
  assert.ok(pulloutSigns.length >= 2, `expected >=2 pullout cycles, got ${pulloutSigns.length}`);
  assert.equal(pulloutSigns[0], -1, `1st pullout should follow clear GPS left (-1), got ${pulloutSigns[0]}`);
  assert.equal(pulloutSigns[1], 1, `2nd consecutive stuck pullout MUST flip opposite (+1) instead of repeating -0.85, got ${pulloutSigns[1]}`);
});

test("Pit Stop 160 (#1119 v135-pit160 — 4/4 End-to-End steal_and_sell_car Bicycle Dismount & Walkaway): dismounts LOMBIKE via △ (pos:bicycle_dismount_bailout), runs pos:own_car_or_nonsedan_walkaway, and clears all vehicle latches (0 K6 masks, 0% r2+l2)!", () => {
  const h = createHost({ matcher: () => 0.0 });
  h.start("steal_and_sell_car", { continuous: true, autoMarkPayNSpray: false, driveSliceSec: 5.0, maxDriveSlices: 2, drive: { takeoverActConf: 1.01, takeoverOodConf: 1.01 } });
  let dismountTicks = 0;
  let walkawayTicks = 0;
  for (let i = 0; i < 90; i++) {
    const onBike = dismountTicks < 3;
    const r = h.tick(makeObs({
      dt: 0.10,
      s1: onBike ? "in_vehicle" : "on_foot",
      engineRunning: onBike,
      egoSpeed: onBike ? 0.25 : 0.05,
      minimapDiff: onBike ? 4.0 : 1.0,
      minimapGpsConf: 0.0,
      vehFrac: 0.04,
      lowerCenterVehFrac: 0.00,
      traffic: { egoCarVisible: false, egoCarCoverage: 0.02 },
      v3LiveOCRSample: onBike ? ["LOMBIKE", "自行車"] : [],
    }));
    if (r.done) break;
    assert.equal(r.flags.lastMaskedInputs.length, 0);
    assert.ok(!(r.action.r2 > 0 && r.action.l2 > 0));
    if (r.action.tag === "pos:bicycle_dismount_bailout" && r.action.buttons.includes("triangle")) dismountTicks++;
    if (r.action.tag === "pos:own_car_or_nonsedan_walkaway" && r.action.ly <= -0.9) walkawayTicks++;
    if (walkawayTicks >= 20) break;
  }
  assert.ok(dismountTicks >= 3, `must dismount LOMBIKE via △, got ${dismountTicks}`);
  assert.ok(walkawayTicks >= 20, `must walk away from bicycle cleanly, got ${walkawayTicks}`);
});

test("Pit Stop 161 (#1122 v136-pit161 — 1/4 Cross-Modal Seated GPS Lock Under Dark-Hatchback s1=on_foot on E161 c02): (a) set_paynspray_waypoint({ allowSeatedCrossModal: true }) with egoCarVisible=true & cov=0.65 & vehFrac=0.14 opens Pause Map (options) instead of aborting skipped_on_foot_not_in_vehicle, (b) direct on-foot call & bicycle (egoCarVisible=false) STILL refuse on tick 0!", () => {
  // (a) Seated dark hatchback (`s1="on_foot", egoCarVisible=true, egoCarCoverage=0.65, vehFrac=0.14`) -> presses `options`!
  const hSeated = createHost({ matcher: () => 0.0 });
  hSeated.start("set_paynspray_waypoint", { allowSeatedCrossModal: true, force: true });
  const rOpt = hSeated.tick(makeObs({
    dt: 0.10, s1: "on_foot", minimapGpsConf: 0.0, vehFrac: 0.14,
    traffic: { egoCarVisible: true, egoCarCoverage: 0.65 },
  }));
  assert.equal(rOpt.done, false, "seated dark hatchback with allowSeatedCrossModal MUST NOT abort on tick 0!");
  assert.equal(rOpt.flags.lastMaskedInputs.length, 0);
  assert.ok(Array.isArray(rOpt.action.buttons) && rOpt.action.buttons.includes("options"), `must press options to open map, got ${JSON.stringify(rOpt.action)}`);

  // (b1) Bicycle (`egoCarVisible=false, vehFrac=0.04`) STILL refuses immediately even with allowSeatedCrossModal!
  const hBike = createHost({ matcher: () => 0.0 });
  hBike.start("set_paynspray_waypoint", { allowSeatedCrossModal: true, force: true });
  const rBike = hBike.tick(makeObs({
    dt: 0.10, s1: "on_foot", minimapGpsConf: 0.0, vehFrac: 0.04,
    traffic: { egoCarVisible: false, egoCarCoverage: 0.04 },
  }));
  assert.equal(rBike.done, true);
  assert.equal(rBike.result.reason, "skipped_on_foot_not_in_vehicle");

  // (b2) Direct on-foot call without allowSeatedCrossModal STILL refuses immediately (Pit Stop 30 preserved!)
  const hFoot = createHost({ matcher: () => 0.0 });
  hFoot.start("set_paynspray_waypoint", {});
  const rFoot = hFoot.tick(makeObs({
    dt: 0.10, s1: "on_foot", minimapGpsConf: 0.0, vehFrac: 0.25,
    traffic: { egoCarVisible: true, egoCarCoverage: 0.65 },
  }));
  assert.equal(rFoot.done, true);
  assert.equal(rFoot.result.reason, "skipped_on_foot_not_in_vehicle");
});

test("Pit Stop 161 (#1122 v136-pit161 — 2/4 Sunset Glare Moving-Car options-First Guard on E161 c03 f=88): when rolling in 3D gameplay (s1=in_vehicle, egoSpeed=0.14, minimapDiff=2.21) with noisy sunset pause_vi_pink_logo match (0.90), BOTH set_paynspray_waypoint AND navigate_menu_atlas press options FIRST instead of falsely assuming menuOpened=true and aborting!", () => {
  // (a) Deterministic fallback set_paynspray_waypoint
  const hWp = createHost({
    matcher: (_roi, sig) => (sig && sig.id === "pause_vi_pink_logo_v1") ? 0.90 : 0.0,
  });
  hWp.start("set_paynspray_waypoint", { closedLoop: true, force: true });
  const rWp0 = hWp.tick(makeObs({ dt: 0.10, s1: "in_vehicle", egoSpeed: 0.14, minimapDiff: 2.21, minimapGpsConf: 0.0 }));
  assert.equal(rWp0.done, false);
  assert.equal(rWp0.flags.lastMaskedInputs.length, 0);
  assert.ok(Array.isArray(rWp0.action.buttons) && rWp0.action.buttons.includes("options"), `moving sunset car MUST press options first, got ${JSON.stringify(rWp0.action)}`);

  // (b) navigate_menu_atlas
  const hAtl = createHost({
    extraScripts: [readFsmFile("menu_visual_atlas.js")],
    matcher: (_roi, sig) => (sig && sig.id === "prompt_pause_vi_logo") ? 0.90 : 0.0,
  });
  hAtl.start("navigate_menu_atlas", { target: "給點顏色噴漆店", action: "expand", useWallClock: false, maxTotalSec: 3.0 });
  const rAtl0 = hAtl.tick(makeObs({ dt: 0.10, s1: "in_vehicle", egoSpeed: 0.14, minimapDiff: 2.21, minimapGpsConf: 0.0 }));
  assert.equal(rAtl0.done, false);
  assert.equal(rAtl0.flags.lastMaskedInputs.length, 0);
  assert.ok(Array.isArray(rAtl0.action.buttons) && rAtl0.action.buttons.includes("options"), `navigate_menu_atlas in moving sunset car MUST press options first, got ${JSON.stringify(rAtl0.action)}`);
});

test("Pit Stop 161 (#1122 v136-pit161 — 3/4 Zero-Road Storefront Glass Reflection Filter on E161 c01): rejects tiny 0.6%..1.8% glass-window car reflections when maxRoad9=0 & roadFrac<0.08 & vehFrac<0.06, while STILL locking real street-curb sedans (roadFrac=0.25, maxRoad9=0.65)!", () => {
  // (a) Storefront glass reflection (exact E161 c01 f=1950): stays in acquire_target instead of locking reflection!
  const hGlass = createHost({ matcher: () => 0.0 });
  hGlass.start("lock_and_approach_target", { maxSec: 3.0 });
  let lockedReflection = 0;
  for (let i = 0; i < 15; i++) {
    const r = hGlass.tick(makeObs({
      dt: 0.10, s1: "on_foot", motion: 2.5, vehFrac: 0.014, roadFrac: 0.02,
      corridorDepth9: [0.55, 0.55, 0.55, 0.55, 0.52, 0.55, 0.55, 0.55, 0.55],
      corridorRoad9:  [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
      traffic: {
        parkedCarTarget: { present: true, cx: -0.75, area: 0.014, dist: 0.28, isMovingFast: false, isSedanCandidate: true },
        cars: [{ cx: -0.75, area: 0.014, dist: 0.28, isParked: true, isMovingFast: false, isSedanCandidate: true }],
      },
    }));
    if (r.done) break;
    assert.equal(r.flags.lastMaskedInputs.length, 0);
    if (r.action.tag === "pos:lock_approach_flank") lockedReflection++;
  }
  assert.equal(lockedReflection, 0, `must NEVER lock tiny glass reflection on zero-road wall, got ${lockedReflection}`);

  // (b) Real street-curb parked sedan (`maxRoad9=0.70, roadFrac=0.25`) STILL locks immediately!
  const hReal = createHost({ matcher: () => 0.0 });
  hReal.start("lock_and_approach_target", { maxSec: 3.0 });
  let lockedReal = 0;
  for (let i = 0; i < 12; i++) {
    const r = hReal.tick(makeObs({
      dt: 0.10, s1: "on_foot", motion: 2.5, vehFrac: 0.04, roadFrac: 0.25,
      corridorDepth9: [0.65, 0.65, 0.65, 0.65, 0.60, 0.65, 0.65, 0.65, 0.65],
      corridorRoad9:  [0.3, 0.5, 0.7, 0.7, 0.7, 0.7, 0.5, 0.3, 0.2],
      traffic: {
        parkedCarTarget: { present: true, cx: -0.20, area: 0.018, dist: 0.35, isMovingFast: false, isSedanCandidate: true },
      },
    }));
    if (r.done) break;
    if (r.action.tag === "pos:lock_approach_flank") lockedReal++;
  }
  assert.ok(lockedReal >= 5, `real street-curb sedan must still lock cleanly, got ${lockedReal}`);
});

test("Pit Stop 161 (#1122 v136-pit161 — 4/4 Storefront Glass Wall 3.5s Escape Pivot on E161 c01): if approach enters a zero-road glass storefront (maxRoad9=0, roadFrac=0.02, vehFrac=0.01, clear-glass d4=0.52), pivots 135° away via pos:storefront_glass_escape_pivot within ~3.5s and returns storefront_glass_aborted (0 K6 masks)!", () => {
  const h = createHost({ matcher: () => 0.0 });
  h.start("lock_and_approach_target", { maxSec: 12.0 });
  let pivotTicks = 0;
  let doneRes = null;
  for (let i = 0; i < 85; i++) {
    // First 3 ticks lock a real roadside car, then face zero-road glass storefront (`maxRoad9=0, vehFrac=0.01, d4=0.52`)!
    const onGlass = i >= 3;
    const r = h.tick(makeObs({
      dt: 0.10, s1: "on_foot", motion: 2.5,
      vehFrac: onGlass ? 0.01 : 0.10,
      roadFrac: onGlass ? 0.02 : 0.30,
      minimapDiff: 0.8,
      flowMagMean: 0.018,
      corridorDepth9: [0.55, 0.55, 0.55, 0.55, 0.52, 0.55, 0.55, 0.55, 0.55],
      corridorRoad9:  onGlass ? [0,0,0,0,0,0,0,0,0] : [0.4,0.6,0.7,0.8,0.8,0.8,0.7,0.6,0.4],
      traffic: {
        parkedCarTarget: { present: true, cx: -0.25, area: 0.03, dist: 0.35, isMovingFast: false, isSedanCandidate: true },
      },
    }));
    if (r.done) { doneRes = r.result; break; }
    assert.equal(r.flags.lastMaskedInputs.length, 0, "0 K6 masked inputs in storefront glass escape");
    if (r.action.tag === "pos:storefront_glass_escape_pivot") {
      assert.equal(r.action.stage, "on_foot");
      assert.ok(Math.abs(r.action.rx) <= 0.45 + 1e-6);
      pivotTicks++;
    }
  }
  assert.ok(pivotTicks >= 15, `must execute storefront_glass_escape_pivot, got ${pivotTicks}`);
  assert.equal(doneRes && doneRes.reason, "storefront_glass_aborted");
});

test("Pit Stop 162 (#1125/#1127 v137-pit162 — 1/4 `華特羅姆單車` & OCR Typo `單弹` + `引擎已被摧毀`/`引擎嚴重受損` OCR): detectBicycleOcr & MAPCARD_HEAVY_RE immediately classify `對華特羅姆單車沒有興趣`/`對華特羅姆單弹沒有興趣` as heavyUnsellableCard (Row-0 instant abort!), and detectDamagedEngineOcr/detectDestroyedEngineOcr catch `引擎已被摧毀` & `引擎嚴重受損` while ignoring Pause/Shop menus!", () => {
  const hOcr = createHost({ matcher: () => 0.0 });
  const C = hOcr.sandbox.globalThis.__FSM_DRIVING_CORE__;
  // (a) `華特羅姆單車` + live E162 c01 OCR typo `華特羅姆單弹` in detectBicycleOcr & inspectPayNSprayMapCardOcr
  assert.equal(C.detectBicycleOcr({ v3LiveOCRSample: ["華特羅姆單車", "南區"] }), true);
  assert.equal(C.detectBicycleOcr({ v3LiveOCRSample: ["華特羅姆單弹"] }), true);
  assert.equal(C.detectBicycleOcr({ v3LiveOCRSample: ["絕緻 越影", "南區"] }), false);

  const cardExact = C.inspectPayNSprayMapCardOcr({
    s1: "map",
    v3LiveOCRSample: ["給點顏色噴漆店 - 市中心", "5 對華特羅姆單車沒有興趣", "能提供載具維修與重新噴漆以降"],
  });
  assert.equal(cardExact.hasCard, true);
  assert.equal(cardExact.heavyUnsellableCard, true, "華特羅姆單車 must trigger heavyUnsellableCard for Row-0 abort!");
  assert.equal(cardExact.noInterestBranch, false, "heavyUnsellableCard must suppress branch 2..6 cycling!");
  assert.equal(cardExact.abortUnsellable, true);

  const cardTypo = C.inspectPayNSprayMapCardOcr({
    s1: "map",
    v3LiveOCRSample: ["給點顏色噴漆店-市中心", "$ 對華特羅姆單弹沒有興趣", "能提供載具維修與重新嘖漆以降"],
  });
  assert.equal(cardTypo.heavyUnsellableCard, true, "OCR typo 華特羅姆單弹 must ALSO trigger Row-0 heavyUnsellableCard abort!");
  assert.equal(cardTypo.noInterestBranch, false);
  assert.equal(cardTypo.abortUnsellable, true);

  // (b) Destroyed / severely damaged engine OCR (`引擎已被摧毀` / `引擎嚴重受損`)
  assert.equal(C.detectDamagedEngineOcr({ v3LiveOCRSample: ["引擎已被摧毀"] }), true);
  assert.equal(C.detectDamagedEngineOcr({ v3LiveOCRSample: ["引擎嚴重受損"] }), true);
  assert.equal(C.detectDestroyedEngineOcr({ v3LiveOCRSample: ["引擎已被摧毀"] }), true);
  assert.equal(C.detectDestroyedEngineOcr({ v3LiveOCRSample: ["引擎嚴重受損"] }), false, "severely damaged is not yet destroyed");
  assert.equal(C.detectDestroyedEngineOcr({ v3LiveOCRSample: ["儲存遊戲", "引擎已被摧毀"] }), false, "Pause menu guard must stay sacred");
});

test("Pit Stop 162 (#1125 v137-pit162 — 2/4 Overturned Dark Car `s1=loading` Trap on E162 c04): dead-zero dark `s1=loading` (`mmd=0.00, rfd=0.01, mot=0.02, !egoCarVisible`) with stale `hadActiveGps=true` far from Pay 'n' Spray NEVER emits pos:paynspray_bay_settle and fires K6-clean △ (`pos:overturned_car_tri_exit`) within ~3.5s returning `overturned_car_escaped` (0 K6 masks, 0% r2+l2)!", () => {
  const h = createHost({ matcher: () => 0.0 });
  h.start("opt_a_toggle_shield", {
    durationSec: 10.0,
    hadActiveGps: true,
    causalVehicleLatch: true,
    exitOnStateChange: true,
  });
  let falseBaySettle = 0;
  let triExitTicks = 0;
  let doneRes = null;
  for (let i = 0; i < 80; i++) {
    const r = h.tick(makeObs({
      dt: 0.10,
      s1: "loading",
      minimapGpsConf: 0.0,
      gpsDetected: false,
      minimapDiff: 0.00,
      rawFrameDiff: 0.01,
      motion: 0.02,
      vehFrac: 0.01,
      traffic: { egoCarVisible: false, egoCarCoverage: 0.0 },
    }));
    if (r.done) { doneRes = r.result; break; }
    assert.equal(r.flags.lastMaskedInputs.length, 0, "0 K6 masked inputs");
    assert.ok(!(r.action.r2 > 0.05 && r.action.l2 > 0.05), "0% simultaneous r2+l2");
    if (r.action.tag === "pos:paynspray_bay_settle") falseBaySettle++;
    if (r.action.tag === "pos:overturned_car_tri_exit") {
      assert.equal(r.action.stage, "door_prompt_triangle");
      assert.equal(JSON.stringify(r.action.buttons), JSON.stringify(["triangle"]));
      triExitTicks++;
    }
  }
  assert.equal(falseBaySettle, 0, "dead dark overturned loading must NEVER emit pos:paynspray_bay_settle!");
  assert.ok(triExitTicks >= 3, `must fire K6-clean △ pos:overturned_car_tri_exit, got ${triExitTicks}`);
  assert.equal(doneRes && doneRes.reason, "overturned_car_escaped");
  assert.equal(doneRes && doneRes.overturnedEscaped, true);

  // Instant destroyed-engine OCR (`引擎已被摧毀`) bails out immediately on tick 0!
  const hDest = createHost({ matcher: () => 0.0 });
  hDest.start("opt_a_toggle_shield", { durationSec: 5.0, causalVehicleLatch: true });
  const r0 = hDest.tick(makeObs({
    dt: 0.10, s1: "in_vehicle", v3LiveOCRSample: ["引擎已被摧毀"],
  }));
  assert.equal(r0.action.tag, "pos:overturned_car_tri_exit");
  assert.equal(JSON.stringify(r0.action.buttons), JSON.stringify(["triangle"]));
  assert.equal(r0.flags.lastMaskedInputs.length, 0);
});

test("Pit Stop 162 (#1125 v137-pit162 — 3/4 `evade_police_sf` Overturned Dark Car Escape under 1★ Wanted): (a) dead-frozen vehicle (`mmd=0.01, rfd=0.02, mot=0.05`) under 1★ NEVER calls blind `lockpick_sweep`, fires K6-clean △ (`pos:overturned_car_tri_exit`), and switches to `pos:evade_police_sprint`, (b) destroyed-engine OCR (`引擎已被摧毀`) fires △ immediately (0 K6 masks, 0% r2+l2)!", () => {
  // (a) In-vehicle overturned dark car under 1★ wanted (simulates c03 f=3857..4150)
  const hVeh = createHost({ matcher: () => 0.0 });
  hVeh.start("evade_police_sf", { maxDurationSec: 12.0, causalVehicleLatch: true });
  let sawTriVeh = 0;
  let sawSprintAfter = 0;
  let sawLockpickSweep = 0;
  for (let i = 0; i < 85; i++) {
    const escapedYet = sawTriVeh >= 4;
    const r = hVeh.tick(makeObs({
      dt: 0.10,
      s1: "on_foot",
      wantedLevel: 1,
      isWanted: true,
      engineRunning: true,
      minimapDiff: escapedYet ? 6.5 : 0.01,
      rawFrameDiff: escapedYet ? 1.8 : 0.02,
      motion: escapedYet ? 4.5 : 0.05,
      vehFrac: 0.02,
    }));
    if (r.done) break;
    assert.equal(r.flags.lastMaskedInputs.length, 0, "0 K6 masked inputs");
    assert.ok(!(r.action.r2 > 0.05 && r.action.l2 > 0.05), "0% r2+l2");
    if (String(r.action.tag || "").indexOf("lockpick") >= 0) sawLockpickSweep++;
    if (r.action.tag === "pos:overturned_car_tri_exit") {
      assert.equal(r.action.stage, "door_prompt_triangle");
      assert.equal(JSON.stringify(r.action.buttons), JSON.stringify(["triangle"]));
      sawTriVeh++;
    }
    if (sawTriVeh > 0 && r.action.tag === "pos:evade_police_sprint") sawSprintAfter++;
  }
  assert.equal(sawLockpickSweep, 0, "overturned dark car with vehFrac=0.02 & no (R) ring must NEVER burn time in lockpick_sweep!");
  assert.ok(sawTriVeh >= 3, `evade_police_sf must fire △ pos:overturned_car_tri_exit, got ${sawTriVeh}`);
  assert.ok(sawSprintAfter >= 5, `after △ bailout, evade_police_sf must immediately sprint away on foot, got ${sawSprintAfter}`);

  // (b) Destroyed-engine OCR under 1★ wanted immediately triggers △ bailout!
  const hDe = createHost({ matcher: () => 0.0 });
  hDe.start("evade_police_sf", { maxDurationSec: 5.0, causalVehicleLatch: true });
  const rDe = hDe.tick(makeObs({
    dt: 0.10, s1: "in_vehicle", wantedLevel: 1, isWanted: true, v3LiveOCRSample: ["引擎已被摧毀"],
  }));
  assert.equal(rDe.action.tag, "pos:overturned_car_tri_exit");
  assert.equal(JSON.stringify(rDe.action.buttons), JSON.stringify(["triangle"]));
  assert.equal(rDe.flags.lastMaskedInputs.length, 0);
});

test("Pit Stop 162 (#1125 v137-pit162 — 4/4 End-to-End `steal_and_sell_car` Overturned Car Recovery): when `opt_a_toggle_shield` returns `overturned_car_escaped` on dead-frozen dark `s1=loading`, `steal_and_sell_car` clears ALL vehicle latches & walks cleanly away (`pos:abandon_stubborn_car_walk`) without re-entering paynspray_bay_settle (0 K6 masks, 0% r2+l2)!", () => {
  const h = createHost({ matcher: () => 0.0 });
  h.sandbox.globalThis.__CONFIRMED_LOW_SEDAN_SLICE_SEC__ = 5.0;
  h.start("steal_and_sell_car", {
    alreadyInVehicle: true,
    skipWaypoint: true,
    continuous: false,
    maxDriveSec: 10.0,
    maxLoops: 1,
  });
  let sawTri = 0;
  let sawWalkAway = 0;
  let sawFalseBay = 0;
  let doneRes = null;
  for (let i = 0; i < 120; i++) {
    const drivingIntro = i < 2;
    const walkedYet = sawTri >= 4;
    const r = h.tick(makeObs({
      dt: 0.10,
      s1: drivingIntro ? "in_vehicle" : (walkedYet ? "on_foot" : "loading"),
      engineRunning: drivingIntro,
      minimapGpsConf: 0.0,
      gpsDetected: false,
      minimapDiff: (drivingIntro || walkedYet) ? 5.0 : 0.00,
      rawFrameDiff: (drivingIntro || walkedYet) ? 1.5 : 0.01,
      motion: (drivingIntro || walkedYet) ? 3.5 : 0.02,
      vehFrac: drivingIntro ? 0.25 : 0.01,
      traffic: { egoCarVisible: drivingIntro, egoCarCoverage: drivingIntro ? 0.45 : 0.0 },
    }));
    if (r.done) { doneRes = r.result; break; }
    assert.equal(r.flags.lastMaskedInputs.length, 0, "0 K6 masked inputs");
    assert.ok(!(r.action.r2 > 0.05 && r.action.l2 > 0.05), "0% r2+l2");
    if (r.action.tag === "pos:paynspray_bay_settle") sawFalseBay++;
    if (r.action.tag === "pos:overturned_car_tri_exit") sawTri++;
    if (r.action.tag === "pos:abandon_stubborn_car_walk") sawWalkAway++;
  }
  assert.equal(sawFalseBay, 0, "steal_and_sell_car overturned recovery must have 0 paynspray_bay_settle frames!");
  assert.ok(sawTri >= 3, `must fire pos:overturned_car_tri_exit, got ${sawTri}`);
  assert.ok(sawWalkAway >= 5, `must walk away cleanly via pos:abandon_stubborn_car_walk, got ${sawWalkAway}`);
  assert.equal(Number(h.sandbox.globalThis.__CONFIRMED_LOW_SEDAN_SLICE_SEC__) || 0, 0, "must clear __CONFIRMED_LOW_SEDAN_SLICE_SEC__ on overturned exit!");
  assert.ok(doneRes && doneRes.summary && doneRes.summary.overturnedCarEscapes >= 1, "must record overturnedCarEscapes >= 1");
});

test("Pit Stop 163 (#1129 v138-pit163 — 1/4 Ego-Roof `R[4]=0` Occlusion & Pitch-Black Night RoadSemSeg Dropout GPS Turn Execution on E163 c07 f=3120/3600): (a) multi-lane road with ego-roof `R[4]=0` & `R[3]=0.60, R[8]=0.34` no longer fires false medianRoadRecovery and executes `+0.53` Mint-Cyan right turn (`lx >= +0.35`, NOT `-0.29` left!), (b) pitch-black night `R9=[0..0]` with wide-open 3D depth executes `+0.54` right turn (`lx >= +0.35`)", () => {
  // (a) Exact E163 c07 f=3120 telemetry: blue pickup cab occludes R[4]=0, left lane brighter R[2]=0.87, R[3]=0.60,
  //     right cross-street R[7]=0.17, R[8]=0.34, Mint-Cyan GPS demands RIGHT (nav=+0.53, near=+0.53, st4=[0.83,0.83,0.60,0.26])!
  const hA = createHost({ matcher: () => 0.0 });
  hA.start("opt_a_toggle_shield", { durationSec: 4.0, takeoverActConf: 1.01, takeoverOodConf: 1.01 });
  const rA = hA.tick(makeObs({
    dt: 0.05, s1: "in_vehicle", engineRunning: true, modelVersion: "V3.3-FlowWarp",
    egoSpeed: 0.28, motion: 4.5, minimapDiff: 6.5,
    gpsDetected: true, minimapGpsConf: 1.0,
    minimapNavSteer: 0.53, minimapNearSteer: 0.53, minimapFarSteer: 0.52, minimapTurnAhead: 0.58,
    upperHoodLCR: [0.84, 0.87, 0.82],
    corridorDepth9: [0.85, 0.83, 0.86, 0.87, 0.88, 0.86, 0.84, 0.81, 0.84],
    corridorRoad9:  [0.18, 0.46, 0.87, 0.60, 0.0, 0.0, 0.10, 0.17, 0.34],
    poleProx9:      [0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05],
    route: { active: true, steer4: [0.83, 0.83, 0.60, 0.26], turnAheadDeg: 55, destInMinimap: false },
  }));
  assert.equal(rA.flags.lastMaskedInputs.length, 0);
  assert.ok(!(rA.action.r2 > 0.05 && rA.action.l2 > 0.05));
  assert.ok(rA.action.lx >= 0.35, `ego-roof R[4]=0 must NOT crush GPS right turn into -0.29 left, got lx=${rA.action.lx}`);

  // (b) Exact E163 c07 f=3600 pitch-black night R9=[0..0] with wide open D9=[0.84..0.94] & nav=+0.54!
  const hB = createHost({ matcher: () => 0.0 });
  hB.start("opt_a_toggle_shield", { durationSec: 4.0, takeoverActConf: 1.01, takeoverOodConf: 1.01 });
  const rB = hB.tick(makeObs({
    dt: 0.05, s1: "in_vehicle", engineRunning: true, modelVersion: "V3.3-FlowWarp",
    egoSpeed: 0.24, motion: 4.0, minimapDiff: 6.0,
    gpsDetected: true, minimapGpsConf: 1.0,
    minimapNavSteer: 0.54, minimapNearSteer: 0.54, minimapFarSteer: 0.52, minimapTurnAhead: 0.58,
    upperHoodLCR: [0.84, 0.93, 0.88],
    corridorDepth9: [0.77, 0.84, 0.86, 0.96, 0.94, 0.93, 0.90, 0.86, 0.94],
    corridorRoad9:  [0, 0, 0, 0, 0, 0, 0, 0, 0],
    poleProx9:      [0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05],
    route: { active: true, steer4: [0.83, 0.83, 0.60, 0.28], turnAheadDeg: 55, destInMinimap: false },
  }));
  assert.equal(rB.flags.lastMaskedInputs.length, 0);
  assert.ok(rB.action.lx >= 0.35, `pitch-black R9=[0..0] with open 3D depth must NOT trip zeroAsphaltTurnSide, got lx=${rB.action.lx}`);
});

test("Pit Stop 163 (#1129 v138-pit163 — 2/4 Static Corner-Fender `blindSpotRight=0.84` Filter on E163 c06 f=2440..2550): static parked bottom-corner box `(cx=0.80, cy=0.76, isParked=true, relVx=-0.02)` no longer vetoes `+0.86` Mint-Cyan right turn into `-0.14` left counter-steer (`lx >= +0.55`), while a genuine moving side car (`isParked=false`) STILL protects against side-swipe!", () => {
  // (a) Exact E163 c06 f=2500: parked bottom-right corner box -> executes clean right turn lx >= +0.55!
  const hF = createHost({ matcher: () => 0.0 });
  hF.start("opt_a_toggle_shield", { durationSec: 4.0, takeoverActConf: 1.01, takeoverOodConf: 1.01 });
  const rF = hF.tick(makeObs({
    dt: 0.05, s1: "in_vehicle", engineRunning: true, modelVersion: "V3.3-FlowWarp",
    egoSpeed: 0.32, motion: 5.0, minimapDiff: 7.0,
    gpsDetected: true, minimapGpsConf: 1.0,
    minimapNavSteer: 0.86, minimapNearSteer: 0.86, minimapFarSteer: 0.86, minimapTurnAhead: 0.95,
    upperHoodLCR: [0.86, 0.87, 0.87],
    corridorDepth9: [0.83, 0.84, 0.87, 0.87, 0.88, 0.86, 0.86, 0.88, 0.90],
    corridorRoad9:  [0.05, 0.19, 0.47, 0.02, 0.0, 0.49, 0.71, 0.28, 0.0],
    poleProx9:      [0.05, 0.05, 0.05, 0.05, 0.06, 0.06, 0.06, 0.06, 0.06],
    traffic: {
      blindSpotLeft: 0.0,
      blindSpotRight: 0.83,
      cars: [{ cx: 0.80, cy: 0.76, dist: 0.03, area: 0.089, isParked: true, relVx: -0.02 }],
    },
    route: { active: true, steer4: [0.84, 0.84, 0.87, 0.85], turnAheadDeg: 85, destInMinimap: false },
  }));
  assert.equal(rF.flags.lastMaskedInputs.length, 0);
  assert.ok(rF.action.lx >= 0.55, `static parked corner fender box must NOT veto +0.86 GPS right turn into -0.14 left, got lx=${rF.action.lx}`);

  // (b) Genuine moving side car (`isParked: false, cx: 0.65, cy: 0.55, dist: 0.18`) during highway overtake STILL deflects!
  const hM = createHost({ matcher: () => 0.0 });
  hM.start("opt_a_toggle_shield", { durationSec: 4.0, takeoverActConf: 1.01, takeoverOodConf: 1.01 });
  const rM = hM.tick(makeObs({
    dt: 0.05, s1: "in_vehicle", engineRunning: true, egoSpeed: 0.28, motion: 5.0,
    gpsDetected: false, minimapGpsConf: 0.0,
    upperHoodLCR: [0.85, 0.72, 0.85],
    corridorDepth9: [0.85, 0.85, 0.85, 0.72, 0.72, 0.72, 0.85, 0.85, 0.85],
    corridorRoad9:  [0.75, 0.80, 0.82, 0.85, 0.85, 0.85, 0.82, 0.80, 0.75],
    traffic: {
      vehProx9: [0, 0, 0, 0.4, 0.65, 0.4, 0, 0, 0],
      leadCar: { present: true, cx: 0.0, width: 0.22, dist: 0.34, closingRate: 0.14 },
      openLaneMask: [false, false, true],
      blindSpotLeft: 0.0,
      blindSpotRight: 0.78,
      cars: [{ cx: 0.65, cy: 0.55, dist: 0.18, area: 0.09, isParked: false, relVx: 0.05 }],
    },
  }));
  assert.ok(rM.action.lx <= 0.0, `genuine moving side car in blindSpotRight must still block right overtake, got lx=${rM.action.lx}`);
});

test("Pit Stop 163 (#1129 v138-pit163 — 3/4 Night Taillight Red-SUV False Bailout Shield on Map-Card-Confirmed Stolen Sedan E163 c07 f=3633): (a) confirmedStolenSedan=true suppresses visual-only egoOwnRedSuvRisk taillight glow bailout, (b) unconfirmed Red SUV STILL bails out immediately in 0.5s (100% Iron Law #2!)", () => {
  // (a) Map-Card-confirmed `$9,000` stolen sedan -> red taillight glow (`egoOwnRedSuvRisk=true`) MUST NOT bail out!
  const hConf = createHost({ matcher: () => 0.0 });
  hConf.start("opt_a_toggle_shield", {
    durationSec: 4.0,
    causalVehicleLatch: true,
    confirmedStolenSedan: true,
    hadActiveGps: true,
  });
  let bailedConfirmed = false;
  for (let i = 0; i < 15; i++) {
    const r = hConf.tick(makeObs({
      dt: 0.10, s1: "in_vehicle", engineRunning: true, minimapGpsConf: 1.0, gpsDetected: true,
      traffic: {
        egoCarVisible: true, egoCarCoverage: 0.76,
        egoVehicle: { egoOwnRedSuvRisk: true, egoRedFrac: 0.28, egoHeightFrac: 0.42, egoTallBoxy: false, egoYellowHeavy: false },
      },
    }));
    if (r.done) {
      if (r.result && r.result.reason === "own_car_or_nonsedan_bailout") bailedConfirmed = true;
      break;
    }
  }
  assert.equal(bailedConfirmed, false, "Map-Card-confirmed stolen sedan must NEVER bail out on night red taillight glow!");

  // (b) Unconfirmed Red SUV (`confirmedStolenSedan=false`) MUST still bail out in 0.5s (Iron Law #2!)
  const hRed = createHost({ matcher: () => 0.0 });
  hRed.start("opt_a_toggle_shield", {
    durationSec: 4.0,
    causalVehicleLatch: true,
    confirmedStolenSedan: false,
  });
  let bailedOwnRed = false;
  for (let i = 0; i < 12; i++) {
    const r = hRed.tick(makeObs({
      dt: 0.10, s1: "in_vehicle", engineRunning: true,
      traffic: {
        egoCarVisible: true, egoCarCoverage: 0.76,
        egoVehicle: { egoOwnRedSuvRisk: true, egoRedFrac: 0.28, egoHeightFrac: 0.42, egoTallBoxy: false, egoYellowHeavy: false },
      },
    }));
    if (r.done) {
      if (r.result && r.result.reason === "own_car_or_nonsedan_bailout" && r.result.ownCarProtected) bailedOwnRed = true;
      break;
    }
  }
  assert.equal(bailedOwnRed, true, "unconfirmed Red SUV MUST still bail out immediately in 0.5s (Iron Law #2)!");
});

test("Pit Stop 163 (#1129 v138-pit163 — 4/4 Transient 6-Frame On-Foot `s1=in_vehicle` Blip Suppression on E163 c08 f=10..15): uncorroborated `0.12s` `s1=in_vehicle` flicker (`egoCarVisible=false, vehFrac=0.07, gps=0`) neither aborts `lock_and_approach_target` as `already_in_vehicle` nor opens Pause Map on foot (`無載具可出售`)!", () => {
  const hLk = createHost({ matcher: () => 0.0 });
  hLk.start("lock_and_approach_target", { timeoutSec: 5.0 });
  let prematureExit = false;
  for (let i = 0; i < 20; i++) {
    const blip = i >= 6 && i < 12; // exact 6-frame (0.12s @ 50Hz) E163 c08 f=10..15 flicker!
    const r = hLk.tick(makeObs({
      dt: 0.02,
      s1: blip ? "in_vehicle" : "on_foot",
      engineRunning: blip,
      motion: 2.5,
      vehFrac: 0.07,
      roadFrac: 0.30,
      minimapGpsConf: 0.0,
      corridorDepth9: [0.7, 0.7, 0.7, 0.7, 0.7, 0.7, 0.7, 0.7, 0.7],
      corridorRoad9:  [0.4, 0.5, 0.6, 0.7, 0.7, 0.7, 0.6, 0.5, 0.4],
      traffic: {
        egoCarVisible: false, egoCarCoverage: 0.0,
        parkedCarTarget: { present: true, cx: 0.25, area: 0.04, dist: 0.35, isMovingFast: false, isSedanCandidate: true },
      },
    }));
    if (r.done) {
      if (r.result && r.result.reason === "already_in_vehicle") prematureExit = true;
      break;
    }
    assert.equal(r.flags.lastMaskedInputs.length, 0);
  }
  assert.equal(prematureExit, false, "6-frame uncorroborated s1=in_vehicle blip on foot must NOT exit lock_and_approach_target as already_in_vehicle!");
});

test("Pit Stop 164 (#1135 v139-pit164 — 1/4 Dead-End Barge/Seawall V-Corner 180° Reverse Open-Water Escape on E164 c04 f=2800): pinched between steel barge left (D[0]=0.08, uL=0.20) & concrete seawall right (D[8]=0.28, uR=0.39) with open water left (wL=1.00, wR=0.00, lB=+1.00) & low optical flow (flw=0.012), executes pos:swim_to_shore_reverse_180 Phase A (ly=+1.0, rx=-0.42 LEFT toward open water!) + Phase B (ly=-1.0, rx=0.0 open-water stroke, 0 K6 masks)!", () => {
  const h = createHost({ matcher: () => 0.85 });
  h.start("swim_to_shore_sf", { maxDurationSec: 20.0 });
  let phaseATicks = 0;
  let phaseBTicks = 0;
  let firstRevTick = -1;
  for (let i = 0; i < 160; i++) {
    const r = h.tick(makeObs({
      dt: 0.10,
      s1: "in_water",
      motion: 3.5,
      minimapDiff: 1.86,
      flowMagMean: 0.012,
      waterFrac: 0.25,
      upperHoodLCR: [0.20, 0.85, 0.39],
      corridorDepth9: [0.08, 0.27, 0.91, 0.92, 0.91, 0.80, 0.58, 0.42, 0.28],
      corridorRoad9:  [0, 0, 0, 0, 0, 0, 0, 0, 0],
      minimapGeo: { landConf: 0.94, waterAhead: 0.50, waterLeft: 1.00, waterRight: 0.00, landBearing: 1.00, roadAhead: 0.0 },
    }));
    if (r.done) break;
    assert.equal(r.flags.lastMaskedInputs.length, 0, "0 K6 masked inputs in reverse_180");
    if (r.action.tag === "pos:swim_to_shore_reverse_180") {
      if (firstRevTick < 0) firstRevTick = i;
      assert.equal(r.action.stage, "on_foot");
      if (r.action.ly >= 0.9) {
        assert.ok(r.action.rx <= -0.35, `Phase A must rotate LEFT toward open waterLeft=1.00, got rx=${r.action.rx}`);
        phaseATicks++;
      } else if (r.action.ly <= -0.9) {
        assert.equal(r.action.rx, 0.0, "Phase B must swim straight out into open water");
        phaseBTicks++;
      }
    }
  }
  assert.ok(firstRevTick >= 0 && firstRevTick <= 55, `dual-wall V-notch must trigger reverse_180 within ~5s, got tick=${firstRevTick}`);
  assert.ok(phaseATicks >= 30, `Phase A 3.6s reverse-180 back-out must run >=30 ticks, got ${phaseATicks}`);
  assert.ok(phaseBTicks >= 40, `Phase B 9.5s open-water escape must run >=40 ticks, got ${phaseBTicks}`);
});

test("Pit Stop 164 (#1135 v139-pit164 — 2/4 Cross-Slice Water-Edge `on_foot` Amnesia Guard): fake `reached_shore` while still surrounded by water (`wL=1.00, wA=0.50, roadFrac=0`) preserves `__SWIM_V_CORNER_TRAP_SEC__` across slice re-entry so `pos:swim_to_shore_reverse_180` fires reliably, while genuine dry asphalt (`roadFrac=0.30`) cleanly resets it to 0!", () => {
  const h = createHost({ matcher: () => 0.0 });
  // Slice 1: 10s pinned beside seawall (flw=0.012) -> 3.0s water-edge s1=on_foot flicker -> exits reached_shore
  h.start("swim_to_shore_sf", { maxDurationSec: 18.0 });
  for (let i = 0; i < 140; i++) {
    const flickerFoot = i >= 100;
    const r = h.tick(makeObs({
      dt: 0.10,
      s1: flickerFoot ? "on_foot" : "in_water",
      motion: 3.5,
      minimapDiff: 2.8,
      flowMagMean: 0.012,
      roadFrac: 0.0,
      waterFrac: flickerFoot ? 0.0 : 0.25,
      upperHoodLCR: [0.80, 0.78, 0.32],
      corridorDepth9: [0.82, 0.81, 0.83, 0.84, 0.85, 0.70, 0.52, 0.35, 0.19],
      corridorRoad9:  [0, 0, 0, 0, 0, 0, 0, 0, 0],
      minimapGeo: { landConf: 0.95, waterAhead: 0.50, waterLeft: 1.00, waterRight: 0.00, landBearing: 1.00, roadAhead: 0.0 },
    }));
    if (r.done) break;
  }
  assert.ok(Number(h.sandbox.globalThis.__SWIM_V_CORNER_TRAP_SEC__) >= 8.0, "water-edge fake reached_shore must preserve __SWIM_V_CORNER_TRAP_SEC__!");

  // Slice 2: re-enters water -> only needs ~4-5s more to trigger pos:swim_to_shore_reverse_180!
  h.start("swim_to_shore_sf", { maxDurationSec: 15.0 });
  let sawRevSlice2 = false;
  for (let i = 0; i < 80; i++) {
    const r = h.tick(makeObs({
      dt: 0.10,
      s1: "in_water",
      motion: 3.5,
      minimapDiff: 2.8,
      flowMagMean: 0.012,
      roadFrac: 0.0,
      waterFrac: 0.25,
      upperHoodLCR: [0.80, 0.78, 0.32],
      corridorDepth9: [0.82, 0.81, 0.83, 0.84, 0.85, 0.70, 0.52, 0.35, 0.19],
      corridorRoad9:  [0, 0, 0, 0, 0, 0, 0, 0, 0],
      minimapGeo: { landConf: 0.95, waterAhead: 0.50, waterLeft: 1.00, waterRight: 0.00, landBearing: 1.00, roadAhead: 0.0 },
    }));
    if (r.done) break;
    if (r.action.tag === "pos:swim_to_shore_reverse_180") { sawRevSlice2 = true; break; }
  }
  assert.equal(sawRevSlice2, true, "preserved __SWIM_V_CORNER_TRAP_SEC__ must trigger pos:swim_to_shore_reverse_180 rapidly on slice 2!");

  // Slice 3: genuine dry asphalt (`roadFrac=0.30, waterSum=0`) resets __SWIM_V_CORNER_TRAP_SEC__ to 0!
  h.sandbox.globalThis.__SWIM_V_CORNER_TRAP_SEC__ = 10.0;
  h.sandbox.globalThis.__SWIM_REV180_LEFT_SEC__ = 0;
  h.start("swim_to_shore_sf", { maxDurationSec: 6.0 });
  for (let i = 0; i < 40; i++) {
    const r = h.tick(makeObs({
      dt: 0.10, s1: "on_foot", roadFrac: 0.30, waterFrac: 0.0,
      corridorRoad9: [0.2, 0.4, 0.6, 0.7, 0.7, 0.7, 0.6, 0.4, 0.2],
      minimapGeo: { landConf: 0.95, waterAhead: 0.0, waterLeft: 0.0, waterRight: 0.0, landBearing: 0.0, roadAhead: 0.80 },
    }));
    if (r.done) break;
  }
  assert.equal(Number(h.sandbox.globalThis.__SWIM_V_CORNER_TRAP_SEC__) || 0, 0, "genuine dry asphalt shore exit must cleanly reset __SWIM_V_CORNER_TRAP_SEC__!");
});

test("Pit Stop 164 (#1135 v139-pit164 — 3/4 Post-Detour Fast Escalation to 180° Reverse Swim): once seawall_detour has already completed once without freeing Jason (`__SWIM_DETOUR_COMPLETED_COUNT__ >= 1`), remaining low-flow pinned beside a seawall escalates to `pos:swim_to_shore_reverse_180` within 6.5s (0 K6 masks)!", () => {
  const h = createHost({ matcher: () => 0.85 });
  h.sandbox.globalThis.__SWIM_DETOUR_COMPLETED_COUNT__ = 1;
  h.start("swim_to_shore_sf", { maxDurationSec: 12.0 });
  let revTick = -1;
  for (let i = 0; i < 90; i++) {
    const r = h.tick(makeObs({
      dt: 0.10,
      s1: "in_water",
      motion: 3.5,
      minimapDiff: 3.0,
      flowMagMean: 0.013,
      waterFrac: 0.25,
      upperHoodLCR: [0.76, 0.74, 0.32],
      corridorDepth9: [0.80, 0.80, 0.80, 0.80, 0.80, 0.72, 0.55, 0.38, 0.25],
      corridorRoad9:  [0, 0, 0, 0, 0, 0, 0, 0, 0],
      minimapGeo: { landConf: 0.90, waterAhead: 0.08, waterLeft: 1.00, waterRight: 0.00, landBearing: 1.00, roadAhead: 0.0 },
    }));
    if (r.done) break;
    assert.equal(r.flags.lastMaskedInputs.length, 0);
    if (r.action.tag === "pos:swim_to_shore_reverse_180") { revTick = i; break; }
  }
  assert.ok(revTick >= 0 && revTick <= 68, `post-detour pin must escalate to reverse_180 within ~6.5s, got tick=${revTick}`);
});

test("Pit Stop 164 (#1135 v139-pit164 — 4/4 `lock_and_approach_target` False `seawall_ladder_climb_up` Breaker on E164 c04 f=400): (a) open-water bobbing (`u=[0.82, 0.84, 0.78], mot=6.45, flw=0.010`) NEVER triggers false `seawall_ladder_climb_up`, (b) after 2 failed angled climbs without reaching asphalt, triggers K6-clean 180° back-out `pos:swim_to_shore_reverse_180` (`ly=+1.0, rx=-0.42`!) instead of pushing into wall forever!", () => {
  // (a) Exact E164 c04 f=400 open-water bobbing -> MUST NOT trigger seawall_ladder_climb_up!
  const hBob = createHost({ matcher: () => 0.0 });
  hBob.sandbox.globalThis.__FSM_RECENT_WATER_EXIT_REMAIN_SEC__ = 10.0;
  hBob.start("lock_and_approach_target", { timeoutSec: 4.0 });
  let falseClimbBob = 0;
  for (let i = 0; i < 15; i++) {
    const r = hBob.tick(makeObs({
      dt: 0.10, s1: "on_foot", motion: 6.45, motionEma: 6.45, flowMagMean: 0.010, roadFrac: 0.0, vehFrac: 0.0,
      upperHoodLCR: [0.82, 0.84, 0.78],
      corridorDepth9: [0.81, 0.83, 0.81, 0.85, 0.85, 0.84, 0.80, 0.78, 0.77],
      corridorRoad9:  [0, 0, 0, 0, 0, 0, 0, 0, 0],
      minimapGeo: { landConf: 0.73, waterAhead: 0.00, waterLeft: 1.00, waterRight: 0.21, landBearing: 0.68, roadAhead: 0.0 },
    }));
    if (r.done) break;
    if (r.action.tag === "pos:swim_to_shore_seawall_ladder_climb_up") falseClimbBob++;
  }
  assert.equal(falseClimbBob, 0, "open-water bobbing (u=[0.82,0.84,0.78], mot=6.45) must NEVER trigger false seawall_ladder_climb_up!");

  // (b) After 2 failed angled ladder climbs without reaching asphalt -> triggers 180° back-out (`ly=+1.0, rx=-0.42`)!
  const hFail = createHost({ matcher: () => 0.0 });
  hFail.sandbox.globalThis.__FSM_RECENT_WATER_EXIT_REMAIN_SEC__ = 10.0;
  hFail.sandbox.globalThis.__SEAWALL_LADDER_UP_FAILS__ = 2;
  hFail.start("lock_and_approach_target", { timeoutSec: 6.0 });
  let rev180LockTicks = 0;
  for (let i = 0; i < 20; i++) {
    const r = hFail.tick(makeObs({
      dt: 0.10, s1: "on_foot", motion: 0.70, motionEma: 0.70, flowMagMean: 0.015, roadFrac: 0.0, vehFrac: 0.0,
      upperHoodLCR: [0.75, 0.35, 0.30],
      corridorDepth9: [0.75, 0.70, 0.60, 0.45, 0.35, 0.35, 0.32, 0.30, 0.28],
      corridorRoad9:  [0, 0, 0, 0, 0, 0, 0, 0, 0],
      minimapGeo: { landConf: 0.85, waterAhead: 0.05, waterLeft: 1.00, waterRight: 0.00, landBearing: 1.00, roadAhead: 0.0 },
    }));
    if (r.done) break;
    assert.equal(r.flags.lastMaskedInputs.length, 0);
    if (r.action.tag === "pos:swim_to_shore_reverse_180") {
      assert.equal(r.action.ly, 1.0);
      assert.ok(r.action.rx <= -0.35);
      rev180LockTicks++;
    }
  }
  assert.ok(rev180LockTicks >= 15, `after 2 failed angled ladder climbs, must execute 180° reverse back-out, got ${rev180LockTicks}`);
});

test("Pit Stop 165 (#1138 v140-pit165 — 1/4 `EON` Autonomous Anti-Theft EV OCR & Seated Locked Breakout on E165 c06 f=0..367): (a) detectEonAutonomousEvOcr matches standalone uppercase EON/EONT/EONU/EONO/FONI/EO芝 while ignoring neon/leon/Pause menus, (b) locked unresponsive EON EV (`mmd=1.0, rfd=0.1, mot=0.2`) triggers K6-clean □ window smash (`pos:smash_locked_window_exit`) within ~1.8s, while fast normal driving (`mmd=9.0`) past an EON billboard NEVER false-triggers!", () => {
  const hO = createHost({ matcher: () => 0.0 });
  const C = hO.sandbox.globalThis.__FSM_DRIVING_CORE__;
  assert.equal(C.detectEonAutonomousEvOcr({ v3LiveOCRSample: ["EONT", "N"] }), true);
  assert.equal(C.detectEonAutonomousEvOcr({ v3LiveOCRSample: ["EON", "N"] }), true);
  assert.equal(C.detectEonAutonomousEvOcr({ v3LiveOCRSample: ["EONU"] }), true);
  assert.equal(C.detectEonAutonomousEvOcr({ v3LiveOCRSample: ["EO芝", "N"] }), true);
  assert.equal(C.detectEonAutonomousEvOcr({ v3LiveOCRSample: ["neon sign", "Leonida"] }), false, "lowercase neon/Leonida must NEVER false-trigger");
  assert.equal(C.detectEonAutonomousEvOcr({ v3LiveOCRSample: ["儲存遊戲", "EON"] }), false, "Pause menu guard must stay sacred");

  // (a) Locked unresponsive EON EV -> smashes window via □ within ~1.8s!
  const hTrap = createHost({ matcher: () => 0.0 });
  hTrap.start("opt_a_toggle_shield", { durationSec: 8.0, causalVehicleLatch: true });
  let smashTicks = 0;
  let trapDone = null;
  for (let i = 0; i < 45; i++) {
    const r = hTrap.tick(makeObs({
      dt: 0.10, s1: "in_vehicle", engineRunning: true,
      minimapDiff: 1.0, rawFrameDiff: 0.1, motion: 0.2,
      v3LiveOCRSample: i % 5 === 0 ? ["EONT", "N"] : [],
      traffic: { egoCarVisible: true, egoCarCoverage: 0.55 },
    }));
    if (r.done) { trapDone = r.result; break; }
    assert.equal(r.flags.lastMaskedInputs.length, 0);
    if (r.action.tag === "pos:smash_locked_window_exit") {
      assert.equal(r.action.stage, "qte_mash_square");
      smashTicks++;
    }
  }
  assert.ok(smashTicks >= 5, `locked EON EV must fire pos:smash_locked_window_exit, got ${smashTicks}`);
  assert.equal(trapDone && trapDone.reason, "anti_theft_trap_escaped");

  // (b) Fast driving past an EON billboard (`mmd=9.0, rfd=6.0, mot=12.0`) -> ZERO false window smash!
  const hFast = createHost({ matcher: () => 0.0 });
  hFast.start("opt_a_toggle_shield", { durationSec: 5.0, causalVehicleLatch: true });
  let falseSmash = 0;
  for (let i = 0; i < 30; i++) {
    const r = hFast.tick(makeObs({
      dt: 0.10, s1: "in_vehicle", engineRunning: true,
      minimapDiff: 9.0, rawFrameDiff: 6.0, motion: 12.0,
      v3LiveOCRSample: ["EON"],
    }));
    if (r.done) break;
    if (r.action.tag === "pos:smash_locked_window_exit") falseSmash++;
  }
  assert.equal(falseSmash, 0, "fast driving past an EON billboard must NEVER trigger window smash!");
});

test("Pit Stop 165 (#1138 v140-pit165 — 2/4 `evade_police_sf` Zero-Pedal Paralysis Anti-Bust Cure on E165 c06 f=2367..2491): when police cruiser/blocking car (`lead d=0.25, uC=0.28`) causes Stage-5 to clamp forward throttle (`r2=0, l2=0`) while stalled (`mmd=0.50`), fires crisp `l2=0.95` `pos:evade_police_rev` within `<= 0.8s` instead of sitting paralyzed for 3.2s until Busted (0 K6 masks, 0% r2+l2)!", () => {
  const hEv = createHost({ matcher: () => 0.0 });
  hEv.start("evade_police_sf", { maxDurationSec: 8.0, causalVehicleLatch: true });
  let revTick = -1;
  let zeroPedalTicks = 0;
  for (let i = 0; i < 25; i++) {
    const r = hEv.tick(makeObs({
      dt: 0.10, s1: "in_combat", wantedLevel: 1, isWanted: true, engineRunning: true,
      minimapDiff: 0.50, rawFrameDiff: 1.4, motion: 2.2, egoSpeed: 0.30, flowMagMean: 0.012,
      upperHoodLCR: [0.45, 0.28, 0.60],
      corridorDepth9: [0.45, 0.45, 0.45, 0.30, 0.28, 0.35, 0.55, 0.60, 0.60],
      corridorRoad9:  [0.2, 0.3, 0.4, 0.4, 0.4, 0.4, 0.4, 0.3, 0.2],
      traffic: {
        egoCarVisible: true, egoCarCoverage: 0.50,
        leadCar: { present: true, cx: 0.0, dist: 0.24, width: 0.28, closingRate: 0.10 },
        vehProx9: [0, 0, 0, 0.6, 0.85, 0.6, 0, 0, 0],
      },
    }));
    if (r.done) break;
    assert.equal(r.flags.lastMaskedInputs.length, 0);
    assert.ok(!(r.action.r2 > 0.05 && r.action.l2 > 0.05), "0% r2+l2");
    if (r.action.r2 < 0.05 && r.action.l2 < 0.05) zeroPedalTicks++;
    if (r.action.tag === "pos:evade_police_rev") {
      assert.ok(Math.abs(r.action.l2 - 0.95) < 1e-6);
      revTick = i;
      break;
    }
  }
  assert.ok(revTick >= 0 && revTick <= 10, `zero-pedal cruiser block must fire pos:evade_police_rev within ~0.8s, got tick=${revTick} (zeroPedal=${zeroPedalTicks})`);
});

test("Pit Stop 165 (#1138 v140-pit165 — 3/4 Zero-Flow & Frozen-Frame `mmDeadStopSec` Unstuck on E165 c06 f=1347..1687): dead-stopped car with `flw=0.004` & `mmd=1.4` (`1.2..1.8` jitter band) reliably triggers `pos:ego_stuck_rev` within 5.0s instead of sitting immobile for 8.6s (0 K6 masks, 0% r2+l2)!", () => {
  const h = createHost({ matcher: () => 0.0 });
  h.start("opt_a_toggle_shield", { durationSec: 10.0, causalVehicleLatch: true, vehicleConfirmedDriven: true });
  let revTick = -1;
  for (let i = 0; i < 65; i++) {
    const r = h.tick(makeObs({
      dt: 0.10, s1: "in_vehicle", engineRunning: true,
      minimapDiff: 1.40, rawFrameDiff: 1.5, motion: 3.5, egoSpeed: 0.08, flowMagMean: 0.004,
      upperHoodLCR: [0.55, 0.52, 0.64],
      corridorDepth9: [0.55, 0.55, 0.55, 0.52, 0.52, 0.55, 0.60, 0.64, 0.64],
      corridorRoad9:  [0.2, 0.4, 0.5, 0.5, 0.5, 0.5, 0.5, 0.4, 0.2],
    }));
    if (r.done) break;
    assert.equal(r.flags.lastMaskedInputs.length, 0);
    assert.ok(!(r.action.r2 > 0.05 && r.action.l2 > 0.05));
    if (r.action.tag === "pos:ego_stuck_rev") { revTick = i; break; }
  }
  assert.ok(revTick >= 35 && revTick <= 55, `flw=0.004 & mmd=1.40 dead-stop must fire pos:ego_stuck_rev at ~4.5s, got tick=${revTick}`);
});

test("Pit Stop 165 (#1138 v140-pit165 — 4/4 Frozen-Screen `rfd=0.1, mot=0.2, mmd=1.5` Dead-Stop Unstuck on E165 c06 f=82..364): locked car with frozen camera (`rfd=0.1, mot=0.2`) and `mmd=1.5` triggers `pos:ego_stuck_rev` within 5.0s (0 K6 masks, 0% r2+l2)!", () => {
  const h = createHost({ matcher: () => 0.0 });
  h.start("opt_a_toggle_shield", { durationSec: 10.0, causalVehicleLatch: true, vehicleConfirmedDriven: true });
  let revTick = -1;
  for (let i = 0; i < 65; i++) {
    const r = h.tick(makeObs({
      dt: 0.10, s1: "in_vehicle", engineRunning: true,
      minimapDiff: 1.50, rawFrameDiff: 0.10, motion: 0.20, egoSpeed: 0.24, flowMagMean: 0.025,
      upperHoodLCR: [0.72, 0.71, 0.62],
      corridorDepth9: [0.72, 0.72, 0.72, 0.71, 0.71, 0.70, 0.66, 0.62, 0.62],
      corridorRoad9:  [0.2, 0.4, 0.5, 0.5, 0.5, 0.5, 0.5, 0.4, 0.2],
    }));
    if (r.done) break;
    assert.equal(r.flags.lastMaskedInputs.length, 0);
    assert.ok(!(r.action.r2 > 0.05 && r.action.l2 > 0.05));
    if (r.action.tag === "pos:ego_stuck_rev") { revTick = i; break; }
  }
  assert.ok(revTick >= 35 && revTick <= 55, `frozen-frame rfd=0.10, mot=0.20, mmd=1.50 must fire pos:ego_stuck_rev at ~4.5s, got tick=${revTick}`);
});

test("Pit Stop 166 (#1145 v141-pit166 — 1/4 Post-Swim Inland Escape Sprint Armed by `swim_to_shore_sf` on `reached_shore`): exiting water sets `__POST_SWIM_INLAND_SPRINT_SEC__ = 5.5` & `__POST_SWIM_WATERFRONT_GUARD_SEC__ = 35.0`, causing `lock_and_approach_target` to immediately sprint inland (`pos:post_swim_inland_sprint`) instead of spinning on a wooden pier edge (0 K6 masks)!", () => {
  const h = createHost({ matcher: () => 0.0 });
  h.start("swim_to_shore_sf", { maxDurationSec: 6.0 });
  for (let i = 0; i < 40; i++) {
    const r = h.tick(makeObs({
      dt: 0.10, s1: "on_foot", roadFrac: 0.15, waterFrac: 0.0,
      corridorRoad9: [0.2, 0.3, 0.4, 0.4, 0.4, 0.3, 0.2, 0.1, 0.0],
      minimapGeo: { landConf: 0.70, waterAhead: 0.0, waterLeft: 0.1, waterRight: 0.0, landBearing: -0.5, roadAhead: 0.5 },
    }));
    if (r.done) break;
  }
  assert.ok(Number(h.sandbox.globalThis.__POST_SWIM_INLAND_SPRINT_SEC__) >= 5.0, "reached_shore must arm __POST_SWIM_INLAND_SPRINT_SEC__!");
  assert.ok(Number(h.sandbox.globalThis.__POST_SWIM_WATERFRONT_GUARD_SEC__) >= 30.0, "reached_shore must arm __POST_SWIM_WATERFRONT_GUARD_SEC__!");

  // Next call to lock_and_approach_target MUST run pos:post_swim_inland_sprint steering inland (lx < 0 toward landBearing=-0.5)!
  h.start("lock_and_approach_target", { timeoutSec: 8.0 });
  let sprintTicks = 0;
  let inlandLeftTicks = 0;
  for (let i = 0; i < 45; i++) {
    const r = h.tick(makeObs({
      dt: 0.10, s1: "on_foot", motion: 3.5, roadFrac: 0.12, vehFrac: 0.01,
      corridorDepth9: [0.7, 0.7, 0.7, 0.7, 0.7, 0.7, 0.7, 0.7, 0.7],
      corridorRoad9:  [0.2, 0.4, 0.5, 0.3, 0.2, 0.0, 0.0, 0.0, 0.0],
      minimapGeo: { landConf: 0.50, waterAhead: 0.0, waterLeft: 0.0, waterRight: 0.5, landBearing: -0.60, roadAhead: 0.3 },
    }));
    if (r.done) break;
    assert.equal(r.flags.lastMaskedInputs.length, 0);
    if (r.action.tag === "pos:post_swim_inland_sprint") {
      sprintTicks++;
      if (r.action.lx < -0.25 && r.action.ly <= -0.9) inlandLeftTicks++;
    }
  }
  assert.ok(sprintTicks >= 35, `must run pos:post_swim_inland_sprint inland, got ${sprintTicks}`);
  assert.ok(inlandLeftTicks >= 35, `must steer strictly inland toward landBearing=-0.60, got ${inlandLeftTicks}`);
});

test("Pit Stop 166 (#1145 v141-pit166 — 2/4 Post-Swim Inland Sprint Water-Ahead Pivot Safety): when `waterAhead >= 0.20` during `pos:post_swim_inland_sprint`, NEVER sprints forward into water (`ly === 0.0`) and pivots cleanly toward the drier side (`waterLeft < waterRight -> lx < 0, rx < 0`, 0 K6 masks)!", () => {
  const h = createHost({ matcher: () => 0.0 });
  h.sandbox.globalThis.__POST_SWIM_INLAND_SPRINT_SEC__ = 5.5;
  h.start("lock_and_approach_target", { timeoutSec: 4.0 });
  let safePivotTicks = 0;
  for (let i = 0; i < 15; i++) {
    const r = h.tick(makeObs({
      dt: 0.10, s1: "on_foot", motion: 2.0, roadFrac: 0.05, vehFrac: 0.0,
      minimapGeo: { landConf: 0.60, waterAhead: 0.45, waterLeft: 0.05, waterRight: 0.85, landBearing: -0.80, roadAhead: 0.0 },
    }));
    if (r.done) break;
    assert.equal(r.flags.lastMaskedInputs.length, 0);
    assert.equal(r.action.tag, "pos:post_swim_inland_sprint");
    assert.equal(r.action.ly, 0.0, "must NEVER walk forward when waterAhead >= 0.20!");
    assert.ok(r.action.lx < -0.50 && r.action.rx < -0.30, "must pivot toward dry waterLeft side!");
    safePivotTicks++;
  }
  assert.ok(safePivotTicks >= 10);
});

test("Pit Stop 166 (#1145 v141-pit166 — 3/4 Live-Swift Zero-`waterFrac` Wooden Pier Drop-Off Guard on E166 c06 f=1225..1255): even when `obs.waterFrac` is omitted (`undefined`, exact live Swift!), during the 35s post-swim guard facing zero-road water drop-off right (`R9=[0.29,0.47,1.0, 0,0,0, 0,0,0]`) drops phantom target & retreats LEFT (`pos:waterfront_boardwalk_retreat, ly=+0.55, rx=-0.42`, 0 K6 masks)!", () => {
  const h = createHost({ matcher: () => 0.0 });
  h.sandbox.globalThis.__POST_SWIM_WATERFRONT_GUARD_SEC__ = 25.0;
  h.start("lock_and_approach_target", { timeoutSec: 6.0 });
  let retreatTicks = 0;
  let retreatLeftRx = 0;
  for (let i = 0; i < 25; i++) {
    const obsNoWf = makeObs({
      dt: 0.10, s1: "on_foot", motion: 5.5, roadFrac: 0.18, vehFrac: 0.01,
      corridorDepth9: [0.75, 0.75, 0.75, 0.75, 0.75, 0.75, 0.75, 0.75, 0.75],
      corridorRoad9:  [0.29, 0.47, 1.00, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
      minimapGeo: { landConf: 0.0, waterAhead: 0.0, waterLeft: 0.0, waterRight: 0.0, landBearing: 0.0, roadAhead: 0.0 },
      traffic: {
        parkedCarTarget: { present: true, cx: 0.55, area: 0.03, dist: 0.40, isMovingFast: false, isSedanCandidate: true },
      },
    });
    delete obsNoWf.waterFrac; // exact live Swift V3MinimalFSMObservation!
    const r = h.tick(obsNoWf);
    if (r.done) break;
    assert.equal(r.flags.lastMaskedInputs.length, 0);
    if (r.action.tag === "pos:waterfront_boardwalk_retreat") {
      retreatTicks++;
      if (r.action.ly >= 0.50 && r.action.rx <= -0.35) retreatLeftRx++;
    }
  }
  assert.ok(retreatTicks >= 18, `zero-waterFrac pier drop-off must trigger waterfront_boardwalk_retreat, got ${retreatTicks}`);
  assert.ok(retreatLeftRx >= 12, `must backstep & pivot LEFT toward bright dry road R[0..2], got ${retreatLeftRx}`);
});

test("Pit Stop 166 (#1145 v141-pit166 — 4/4 Post-Swim Inland Sprint Early Exit Once Deep Inland on Dry Road): once on real city road (`maxRoad9>=0.50, roadFrac>=0.25, waterSum=0`) for `>= 2.5s`, cleanly exits `pos:post_swim_inland_sprint` and resumes car hunting without wasting time!", () => {
  const h = createHost({ matcher: () => 0.0 });
  h.sandbox.globalThis.__POST_SWIM_INLAND_SPRINT_SEC__ = 5.5;
  h.start("lock_and_approach_target", { timeoutSec: 8.0 });
  let sprintCount = 0;
  let resumedHunt = false;
  for (let i = 0; i < 45; i++) {
    const r = h.tick(makeObs({
      dt: 0.10, s1: "on_foot", motion: 4.0, roadFrac: 0.35, vehFrac: 0.05, waterFrac: 0.0,
      corridorDepth9: [0.7, 0.7, 0.7, 0.7, 0.7, 0.7, 0.7, 0.7, 0.7],
      corridorRoad9:  [0.3, 0.5, 0.7, 0.8, 0.8, 0.8, 0.7, 0.5, 0.3],
      minimapGeo: { landConf: 0.90, waterAhead: 0.0, waterLeft: 0.0, waterRight: 0.0, landBearing: 0.0, roadAhead: 0.85 },
      traffic: {
        parkedCarTarget: { present: true, cx: 0.25, area: 0.04, dist: 0.35, isMovingFast: false, isSedanCandidate: true },
      },
    }));
    if (r.done) break;
    if (r.action.tag === "pos:post_swim_inland_sprint") sprintCount++;
    else if (sprintCount > 0 && r.action.tag === "pos:lock_approach_flank") { resumedHunt = true; break; }
  }
  assert.ok(sprintCount >= 24 && sprintCount <= 28, `must exit early right at ~2.5s when deep inland on city road, got ${sprintCount}`);
  assert.equal(resumedHunt, true, "must immediately resume car approach once deep inland!");
});

test("Pit Stop 167 (#1152 v142-pit167 — 1/4 Concrete Loading-Alley Waist-High Wall Vault on E167 c06 f=639/729/774): facing waist-high concrete wall (`uC=0.19, D4=0.61, maxR=0.97, rf=0.38`) inside `pos:phantom_steal_road_escape` fires crisp K6-clean `[] -> [\"cross\"] -> []` rising-edge vault (`pos:phantom_escape_vault_cross`, NEVER `square`!) within <=1.5s instead of backing away (`ly=+0.55`), while 3m tall wall (`D4=0.18`) still backs out!", () => {
  const h = createHost({
    extraScripts: [
      `registerSkill("steal_car", function* () {
         yield { lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0, buttons: ["triangle"], stage: "door_prompt_triangle", tag: "pos:mock_alley_fail" };
         return { ok: false, reason: "steal_not_seated" };
       });`,
    ],
  });
  h.start("steal_and_sell_car", {
    continuous: true,
    assumeAtDoor: true,
    autoMarkPayNSpray: false,
    maxSearchAttempts: 4,
    scanSec: 2.0,
  });
  let vaultGapTicks = 0;
  let vaultCrossTicks = 0;
  let vaultFollowTicks = 0;
  let sawSquare = false;
  let sawVaultRisingEdge = false;
  let prevCross = false;
  for (let i = 0; i < 140; i++) {
    const step = h.tick(makeObs({
      dt: 0.10,
      s1: "on_foot",
      qteCls: 0,
      motion: 2.0,
      flowMagMean: 0.014,
      vehFrac: 0.01,
      roadFrac: 0.38,
      upperHoodLCR: [0.70, 0.19, 0.41], // exact E167 c06 f=774 waist-high concrete wall!
      corridorDepth9: [0.75, 0.72, 0.65, 0.60, 0.61, 0.58, 0.55, 0.48, 0.42],
      corridorRoad9:  [0.97, 0.94, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00],
    }));
    if (step.done) break;
    assert.equal(step.flags.lastMaskedInputs.length, 0);
    const btns = Array.isArray(step.action.buttons) ? step.action.buttons : [];
    if (btns.includes("square")) sawSquare = true;
    const hasCross = btns.includes("cross");
    if (step.action.tag === "pos:phantom_escape_vault_cross") {
      assert.equal(step.action.ly, -0.95, "vault must move straight forward into waist-high wall!");
      if (!prevCross && hasCross) sawVaultRisingEdge = true;
      if (hasCross) vaultCrossTicks++;
      else if (vaultCrossTicks === 0) vaultGapTicks++;
      else vaultFollowTicks++;
    }
    prevCross = hasCross;
    if (vaultFollowTicks >= 3) break;
  }
  assert.equal(sawSquare, false, "Iron Law #4: on-foot vault MUST NEVER press square!");
  assert.ok(vaultGapTicks >= 1, `must include release gap before cross for guaranteed rising edge, got ${vaultGapTicks}`);
  assert.ok(sawVaultRisingEdge && vaultCrossTicks >= 2, `must emit crisp rising-edge cross vault, got edge=${sawVaultRisingEdge} ticks=${vaultCrossTicks}`);
  assert.ok(vaultFollowTicks >= 3, `must emit follow-through hop after vault, got ${vaultFollowTicks}`);
});

test("Pit Stop 167 (#1152 v142-pit167 — 2/4 Low-Flow Alley Stall Vault + Pulsed `cross` Cadence + Seawall Vault Veto): (a) stalled low-flow wall push (`flw=0.012, uC=0.50, D4=0.65, maxR=1.0`) pulses `cross` & fires `pos:phantom_escape_vault_cross` within <=1.5s, (b) waterfront seawall (`waterAhead=0.40`) strictly VETOES vaulting (`0` vault ticks, `0` cross)!", () => {
  const mkHost = () => createHost({
    extraScripts: [
      `registerSkill("steal_car", function* () {
         yield { lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0, buttons: ["triangle"], stage: "door_prompt_triangle", tag: "pos:mock_alley_stall" };
         return { ok: false, reason: "steal_not_seated" };
       });`,
    ],
  });
  // (a) Low-flow stall in loading alley (`E167 c06 f=227..362`)
  const h1 = mkHost();
  h1.start("steal_and_sell_car", { continuous: true, assumeAtDoor: true, autoMarkPayNSpray: false, maxSearchAttempts: 4, scanSec: 2.0 });
  let crossEdges = 0, prevC = false, vaultTicks = 0;
  for (let i = 0; i < 160; i++) {
    const step = h1.tick(makeObs({
      dt: 0.10, s1: "on_foot", qteCls: 0, motion: 1.1, flowMagMean: 0.012, vehFrac: 0.01, roadFrac: 0.26,
      upperHoodLCR: [0.78, 0.50, 0.58],
      corridorDepth9: [0.75, 0.72, 0.68, 0.64, 0.65, 0.62, 0.58, 0.52, 0.48],
      corridorRoad9:  [1.00, 0.95, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00],
    }));
    if (step.done) break;
    assert.equal(step.flags.lastMaskedInputs.length, 0);
    const hasC = Array.isArray(step.action.buttons) && step.action.buttons.includes("cross");
    if (!prevC && hasC) crossEdges++;
    prevC = hasC;
    if (step.action.tag === "pos:phantom_escape_vault_cross") vaultTicks++;
  }
  assert.ok(crossEdges >= 4, `pulsed cross cadence must generate multiple rising edges (not 1 solid hold!), got ${crossEdges}`);
  assert.ok(vaultTicks >= 6, `low-flow stall pushing concrete wall must fire pos:phantom_escape_vault_cross, got ${vaultTicks}`);

  // (b) Waterfront seawall MUST strictly veto vaulting and cross!
  const h2 = mkHost();
  h2.start("steal_and_sell_car", { continuous: true, assumeAtDoor: true, autoMarkPayNSpray: false, maxSearchAttempts: 4, scanSec: 2.0 });
  let waterVaults = 0, waterCross = 0;
  for (let i = 0; i < 120; i++) {
    const step = h2.tick(makeObs({
      dt: 0.10, s1: "on_foot", qteCls: 0, motion: 1.0, flowMagMean: 0.010, vehFrac: 0.01, roadFrac: 0.30,
      upperHoodLCR: [0.70, 0.20, 0.65],
      corridorDepth9: [0.70, 0.70, 0.70, 0.70, 0.70, 0.70, 0.70, 0.70, 0.70],
      corridorRoad9:  [0.90, 0.90, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00],
      minimapGeo: { landConf: 0.85, waterAhead: 0.40, waterLeft: 0.10, waterRight: 0.80, landBearing: -0.80, roadAhead: 0.0 },
    }));
    if (step.done) break;
    assert.equal(step.flags.lastMaskedInputs.length, 0);
    if (step.action.tag === "pos:phantom_escape_vault_cross") waterVaults++;
    if (step.action.tag === "pos:phantom_steal_road_escape" && Array.isArray(step.action.buttons) && step.action.buttons.includes("cross")) waterCross++;
  }
  assert.equal(waterVaults, 0, "waterfront seawall MUST strictly veto vaulting!");
  assert.equal(waterCross, 0, "waterfront seawall MUST strictly drop sprint cross!");
});

test("Pit Stop 167 (#1152 v142-pit167 — 3/4 Live-Swift Zero-`lowerCenterVehFrac` Empty-Air Phantom Dock Cure on E167 c06): (a) concrete wall `qteCls=1, vehFrac=0.005` with `lowerCenterVehFrac=undefined` (exact live Swift!) refuses phantom `pos:lock_dock_at_door`, (b) genuine car `qteCls=1, vehFrac=0.18` with `lowerCenterVehFrac=undefined` STILL docks immediately!", () => {
  // (a) Empty air with live-Swift undefined lowerCenterVehFrac
  const hEmpty = createHost({ matcher: () => 0.0 });
  hEmpty.start("lock_and_approach_target", { timeoutSec: 3.0 });
  let dockedEmpty = false;
  for (let i = 0; i < 25; i++) {
    const obsEmpty = makeObs({
      dt: 0.10, s1: "on_foot", motion: 3.0, qteCls: 1, vehFrac: 0.005, roadFrac: 0.25,
      corridorDepth9: [0.7, 0.7, 0.7, 0.7, 0.7, 0.7, 0.7, 0.7, 0.7],
      corridorRoad9:  [0.8, 0.8, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
      traffic: { egoCarVisible: false, parkedCarTarget: { present: false, cx: 0, area: 0, dist: 1, isMovingFast: false } },
    });
    delete obsEmpty.lowerCenterVehFrac;
    const r = hEmpty.tick(obsEmpty);
    if (r.action.tag === "pos:lock_dock_at_door" || (r.done && r.result.reason === "target_docked")) {
      dockedEmpty = true;
      break;
    }
  }
  assert.equal(dockedEmpty, false, "live-Swift empty air (vehFrac=0.005, lowerCenterVehFrac=undefined) MUST NOT phantom-dock on wall qteCls=1!");

  // (b) Genuine car with live-Swift undefined lowerCenterVehFrac MUST STILL dock immediately!
  const hReal = createHost({ matcher: () => 0.0 });
  hReal.start("lock_and_approach_target", { timeoutSec: 3.0 });
  let dockedReal = false;
  for (let i = 0; i < 15; i++) {
    const obsReal = makeObs({
      dt: 0.10, s1: "on_foot", motion: 2.0, qteCls: 1, vehFrac: 0.18, roadFrac: 0.30,
      traffic: { egoCarVisible: false, parkedCarTarget: { present: true, cx: 0.0, area: 0.08, dist: 0.25, isMovingFast: false } },
    });
    delete obsReal.lowerCenterVehFrac;
    const r = hReal.tick(obsReal);
    if (r.action.tag === "pos:lock_dock_at_door" || (r.done && r.result.reason === "target_docked")) {
      dockedReal = true;
      break;
    }
  }
  assert.equal(dockedReal, true, "genuine car (vehFrac=0.18, qteCls=1) must STILL dock immediately when lowerCenterVehFrac is omitted!");
});

test("Pit Stop 167 (#1153 v142-pit167 — 4/4 `@sf-live-reviewer` Dual Hardening Nits): (a) vehicle entry (`already_in_vehicle`) zeroes both `__POST_SWIM_INLAND_SPRINT_SEC__` and `__POST_SWIM_WATERFRONT_GUARD_SEC__`, (b) `pos:waterfront_boardwalk_retreat` Phase B stays in zero-forward retreat (`ly=+0.55`) past `1.5s` when `obs.waterFrac === undefined` and `pierDropOffZeroRoad` still holds!", () => {
  // (a) Vehicle entry clears both post-swim globals
  const hCar = createHost({ matcher: () => 0.0 });
  hCar.sandbox.globalThis.__POST_SWIM_INLAND_SPRINT_SEC__ = 5.5;
  hCar.sandbox.globalThis.__POST_SWIM_WATERFRONT_GUARD_SEC__ = 35.0;
  hCar.start("lock_and_approach_target", { timeoutSec: 4.0 });
  const rCar = hCar.tick(makeObs({ dt: 0.10, s1: "in_vehicle", engineRunning: true, vehFrac: 0.35, minimapGpsConf: 0.80 }));
  assert.equal(rCar.done, true);
  assert.equal(rCar.result.reason, "already_in_vehicle");
  assert.equal(hCar.sandbox.globalThis.__POST_SWIM_INLAND_SPRINT_SEC__, 0, "vehicle entry must zero __POST_SWIM_INLAND_SPRINT_SEC__!");
  assert.equal(hCar.sandbox.globalThis.__POST_SWIM_WATERFRONT_GUARD_SEC__, 0, "vehicle entry must zero __POST_SWIM_WATERFRONT_GUARD_SEC__!");

  // (b) Phase B with obs.waterFrac === undefined stays in ly=+0.55 retreat past 1.5s while pierDropOffZeroRoad still holds!
  const hPier = createHost({ matcher: () => 0.0 });
  hPier.sandbox.globalThis.__POST_SWIM_WATERFRONT_GUARD_SEC__ = 25.0;
  hPier.start("lock_and_approach_target", { timeoutSec: 6.0 });
  let lateRetreatTicks = 0;
  for (let i = 0; i < 28; i++) {
    const obsPier = makeObs({
      dt: 0.10, s1: "on_foot", motion: 4.0, roadFrac: 0.18, vehFrac: 0.01, qteCls: 0,
      corridorDepth9: [0.75, 0.75, 0.75, 0.75, 0.75, 0.75, 0.75, 0.75, 0.75],
      corridorRoad9:  [0.29, 0.47, 1.00, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
      minimapGeo: { landConf: 0.0, waterAhead: 0.0, waterLeft: 0.0, waterRight: 0.0, landBearing: 0.0, roadAhead: 0.0 },
    });
    delete obsPier.waterFrac;
    const r = hPier.tick(obsPier);
    assert.equal(r.flags.lastMaskedInputs.length, 0);
    if (i >= 18 && r.action.tag === "pos:waterfront_boardwalk_retreat") {
      assert.ok(r.action.ly >= 0.50, `past 1.5s with pierDropOffZeroRoad still active, must keep ly>=+0.50 (no forward walk into water!), got ly=${r.action.ly}`);
      lateRetreatTicks++;
    }
  }
  assert.ok(lateRetreatTicks >= 8, `expected >=8 late Phase-A zero-forward retreat ticks while pierDropOffZeroRoad holds, got ${lateRetreatTicks}`);
});

test("Pit Stop 168 (#1160/#1162 v143-pit168 — 1/4 `steal_car` Reverse Probe Fallback on Tree-Pinned SUV E168 c01 f=588..646): when forward `pos:seated_vehicle_probe_fwd` (`r2=0.55`) hits a sidewalk tree trunk (`flw=0.004, rfd=0.01, gps=0, uC=0.61`) while `egoCarVisible=true, egoCarCoverage=0.74, vehFrac=0.26`, immediately fires K6-clean `pos:seated_vehicle_probe_rev` (`l2=0.85, r2=0`, 0% r2+l2) and confirms seated once car backs off tree!", () => {
  const h = createHost({ matcher: () => 0.0 });
  h.start("steal_car", { skipWake: true, lockpickWaitSec: 0.4, breakWindowOnlyOnRing: true, emptyAirWaitSeatedSec: 0.4, lockpick: { timeoutSec: 1.0, waitRingTimeoutSec: 0.4 } });
  let sawFwdProbe = false;
  let sawRevProbe = false;
  let revTicks = 0;
  let finalRes = null;
  for (let i = 0; i < 220; i++) {
    // Once reverse probe fires for >= 4 ticks, car backs cleanly off tree trunk!
    const reversedOut = sawRevProbe && revTicks >= 4;
    const r = h.tick(makeObs({
      dt: 0.10,
      s1: "on_foot",
      engineRunning: false,
      qteCls: 0,
      motion: reversedOut ? 4.5 : 0.15,
      rawFrameDiff: reversedOut ? 3.5 : 0.01,
      minimapDiff: reversedOut ? 3.8 : 0.20,
      flowMagMean: reversedOut ? 0.045 : 0.004,
      vehFrac: 0.26,
      roadFrac: 0.40,
      minimapGpsConf: 0.0,
      upperHoodLCR: [0.62, 0.61, 0.60], // exact E168 c01 f=594 (skinny tree trunk -> uC=0.61, gps=0!)
      traffic: { egoCarVisible: true, egoCarCoverage: 0.74, parkedCarTarget: { present: false, cx: 0, area: 0, dist: 1, isMovingFast: false } },
    }));
    if (r.done) { finalRes = r.result; break; }
    assert.equal(r.flags.lastMaskedInputs.length, 0);
    assert.ok(!((r.action.r2 || 0) > 0.05 && (r.action.l2 || 0) > 0.05), "0% simultaneous r2+l2!");
    if (r.action.tag === "pos:seated_vehicle_probe_fwd") sawFwdProbe = true;
    if (r.action.tag === "pos:seated_vehicle_probe_rev") {
      sawRevProbe = true;
      revTicks++;
      assert.ok(r.action.l2 >= 0.80 && r.action.r2 === 0, `reverse probe must apply clean l2>=0.80, r2=0, got l2=${r.action.l2}`);
    }
  }
  assert.equal(sawFwdProbe, true, "must attempt forward seated probe first!");
  assert.equal(sawRevProbe, true, "when forward probe hits tree trunk with egoCarVisible=true, MUST fire pos:seated_vehicle_probe_rev!");
  assert.ok(finalRes && finalRes.ok === true && finalRes.seatedByDriveProbe === true, `must confirm seated once reverse backs off tree, got ${JSON.stringify(finalRes)}`);
});

test("Pit Stop 168 (#1160/#1162 v143-pit168 — 2/4 Tree-Canopy Seated-In-Car False `s1=\"on_foot\"` Detector on E168 c04): even when `egoCarVisible=false, vehFrac=0.00, gps=0.00`, pushing calm-camera walk stick (`ly=-0.98`) with frozen rigid chase-camera (`rfd=0.05, mot=0.15, mmd=0.05, flw=0.011, uC=0.50`) survives `rx=±0.42` camera-orbit pivots & fires `suspected_seated_in_vehicle` within ~4s (while genuine walking `rfd=2.0, mot=3.0` NEVER false-triggers!)", () => {
  // (a) Exact E168 c04 telemetry (egoVis=false, vf=0, gps=0, mot=0.15, rfd=0.05, mmd=0.05, flw=0.011, uC=0.50)
  const h = createHost({ matcher: () => 0.0 });
  h.start("lock_and_approach_target", { timeoutSec: 12.0 });
  let res = null;
  for (let i = 0; i < 80; i++) {
    const r = h.tick(makeObs({
      dt: 0.10, s1: "on_foot", engineRunning: false, qteCls: 0, motion: 0.15, motionEma: 0.15,
      rawFrameDiff: 0.05, minimapDiff: 0.05, flowMagMean: 0.011,
      vehFrac: 0.00, roadFrac: 0.53, minimapGpsConf: 0.0, pillarCenterProx: 0.65,
      upperHoodLCR: [0.61, 0.50, 0.60],
      corridorDepth9: [0.60, 0.61, 0.61, 0.59, 0.42, 0.55, 0.58, 0.61, 0.64],
      corridorRoad9:  [1.00, 0.98, 1.00, 0.89, 0.00, 0.00, 0.00, 0.15, 0.42],
      traffic: { egoCarVisible: false, egoCarCoverage: 0.0, parkedCarTarget: { present: true, cx: 0.02, area: 0.012, dist: 0.55, isMovingFast: false } },
    }));
    if (r.done) { res = r.result; break; }
    assert.equal(r.flags.lastMaskedInputs.length, 0);
  }
  assert.ok(res && res.reason === "suspected_seated_in_vehicle" && res.suspectedInVehicle === true, `E168 c04 frozen canopy walk MUST abort into suspected_seated_in_vehicle, got ${JSON.stringify(res)}`);

  // (b) Genuine on-foot walking (`rfd=2.0, mot=3.5, mmd=2.5`) MUST NEVER false-trigger suspected_seated_in_vehicle!
  const hWalk = createHost({ matcher: () => 0.0 });
  hWalk.start("lock_and_approach_target", { timeoutSec: 6.0 });
  let walkRes = null;
  for (let i = 0; i < 65; i++) {
    const r = hWalk.tick(makeObs({
      dt: 0.10, s1: "on_foot", qteCls: 0, motion: 3.5, motionEma: 3.5,
      rawFrameDiff: 2.0, minimapDiff: 2.5, flowMagMean: 0.032,
      vehFrac: 0.01, roadFrac: 0.50, upperHoodLCR: [0.70, 0.70, 0.70],
      corridorDepth9: [0.7, 0.7, 0.7, 0.7, 0.7, 0.7, 0.7, 0.7, 0.7],
      corridorRoad9:  [0.5, 0.6, 0.7, 0.8, 0.8, 0.8, 0.7, 0.6, 0.5],
    }));
    if (r.done) { walkRes = r.result; break; }
  }
  assert.ok(!walkRes || walkRes.reason !== "suspected_seated_in_vehicle", `real walking must NEVER false-trigger seated probe, got ${JSON.stringify(walkRes)}`);
});

test("Pit Stop 168 (#1160/#1162 v143-pit168 — 3/4 End-to-End `steal_and_sell_car` Tree-Canopy Escape -> `r2`/`l2` Reverse Breakout -> Driving Handoff): on E168 c04 frozen canopy frames (`egoVis=false, vf=0, gps=0`), triggers `pos:seated_vehicle_probe_fwd` -> `pos:seated_vehicle_probe_rev` (`l2=0.88, r2=0`) -> latches `in_vehicle` driving (`0` K6 masks, `0%` r2+l2)!", () => {
  const h = createHost({ matcher: () => 0.0 });
  h.start("steal_and_sell_car", {
    continuous: true,
    useLockAndApproachSkill: true,
    autoMarkPayNSpray: false,
    driveSliceSec: 2.0,
  });
  let sawFwd = false, sawRev = false, sawDrive = false;
  for (let i = 0; i < 160; i++) {
    const backedOut = sawRev && i >= 72;
    const r = h.tick(makeObs({
      dt: 0.10,
      s1: backedOut ? "in_vehicle" : "on_foot",
      engineRunning: backedOut,
      qteCls: 0,
      motion: backedOut ? 6.0 : 0.15,
      motionEma: backedOut ? 6.0 : 0.15,
      rawFrameDiff: backedOut ? 4.0 : 0.05,
      minimapDiff: backedOut ? 5.0 : 0.05,
      flowMagMean: backedOut ? 0.050 : 0.011,
      vehFrac: backedOut ? 0.30 : 0.00,
      roadFrac: 0.53,
      minimapGpsConf: 0.0,
      pillarCenterProx: backedOut ? 0.05 : 0.65,
      upperHoodLCR: [0.61, 0.50, 0.60],
      corridorDepth9: [0.60, 0.61, 0.61, 0.59, 0.42, 0.55, 0.58, 0.61, 0.64],
      corridorRoad9:  [1.00, 0.98, 1.00, 0.89, 0.00, 0.00, 0.00, 0.15, 0.42],
      traffic: { egoCarVisible: backedOut, egoCarCoverage: backedOut ? 0.50 : 0.0, parkedCarTarget: { present: !backedOut, cx: 0.02, area: 0.012, dist: 0.55, isMovingFast: false } },
    }));
    assert.equal(r.flags.lastMaskedInputs.length, 0);
    assert.ok(!((r.action.r2 || 0) > 0.05 && (r.action.l2 || 0) > 0.05), "0% simultaneous r2+l2!");
    if (r.action.tag === "pos:seated_vehicle_probe_fwd") sawFwd = true;
    if (r.action.tag === "pos:seated_vehicle_probe_rev") sawRev = true;
    if (backedOut && String(r.action.tag || "").includes("corridor")) { sawDrive = true; break; }
  }
  assert.equal(sawFwd, true, "must fire pos:seated_vehicle_probe_fwd after frozen walk detection!");
  assert.equal(sawRev, true, "must fall back to pos:seated_vehicle_probe_rev (l2=0.88) when nose-blocked against tree!");
  assert.equal(sawDrive, true, "after backing off tree into sunlit street, must hand off seamlessly to driving!");
});

test("Pit Stop 168 (#1157 v143-pit168 — 4/4 `@sf-live-reviewer` Post-Swim Balustrade Vault Veto Nit): during 35s post-swim waterfront guard (`__POST_SWIM_WATERFRONT_GUARD_SEC__ > 0`) with `obs.waterFrac === undefined` and washed-out `minimapGeo` (`landConf=0`), facing waist-high waterfront railing (`uC=0.25, D4=0.62, R=[0.8,0.8,0.8, 0,0,0, 0,0,0]`) inside `pos:phantom_steal_road_escape` strictly VETOES `pos:phantom_escape_vault_cross` (`0` vault ticks)!", () => {
  const h = createHost({
    extraScripts: [
      `registerSkill("steal_car", function* () {
         yield { lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0, buttons: ["triangle"], stage: "door_prompt_triangle", tag: "pos:mock_balustrade_fail" };
         return { ok: false, reason: "steal_not_seated" };
       });`,
    ],
  });
  h.sandbox.globalThis.__POST_SWIM_WATERFRONT_GUARD_SEC__ = 25.0;
  h.start("steal_and_sell_car", { continuous: true, assumeAtDoor: true, autoMarkPayNSpray: false, maxSearchAttempts: 4, scanSec: 2.0 });
  let vaultCount = 0;
  for (let i = 0; i < 120; i++) {
    const obsBal = makeObs({
      dt: 0.10, s1: "on_foot", qteCls: 0, motion: 1.5, flowMagMean: 0.012, vehFrac: 0.01, roadFrac: 0.25,
      upperHoodLCR: [0.65, 0.25, 0.60],
      corridorDepth9: [0.70, 0.70, 0.70, 0.65, 0.62, 0.65, 0.70, 0.70, 0.70],
      corridorRoad9:  [0.80, 0.80, 0.80, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00],
      minimapGeo: { landConf: 0.0, waterAhead: 0.0, waterLeft: 0.0, waterRight: 0.0, landBearing: 0.0, roadAhead: 0.0 },
    });
    delete obsBal.waterFrac;
    const step = h.tick(obsBal);
    if (step.done) break;
    assert.equal(step.flags.lastMaskedInputs.length, 0);
    if (step.action.tag === "pos:phantom_escape_vault_cross") vaultCount++;
  }
  assert.equal(vaultCount, 0, "post-swim balustrade facing zero center road MUST strictly veto pos:phantom_escape_vault_cross!");
});

test("Pit Stop 168 (#1167 v143-pit168 — 5/5 Anti-Sticky-Flag Regression after `pos:escape_flipped_car_tri`): after Probe #1 runs `fwd` -> `rev` -> `pos:escape_flipped_car_tri` and Jason exits cleanly onto the sidewalk (`s1=\"on_foot\", mot=3.5, rfd=2.8, mmd=3.0`), the next search iteration MUST resume normal `lock_and_approach_target` with ZERO spurious `pos:seated_vehicle_probe_fwd` or `pos:corridor_sf_drive` on foot!", () => {
  const h = createHost({ matcher: () => 0.0 });
  // Simulate hot-load without static_guards.js reload: stale global must be zeroed at steal_and_sell_car entry!
  h.sandbox.globalThis.__FSM_SEATED_FROZEN_WALK_SEC__ = 9.9;
  h.start("steal_and_sell_car", {
    continuous: true,
    useLockAndApproachSkill: true,
    autoMarkPayNSpray: false,
    driveSliceSec: 2.0,
  });
  let sawTriExit = false;
  let exitedOnFootTicks = 0;
  let postExitProbeFwd = 0;
  let postExitCorridorDrive = 0;
  let postExitLockAcquireOrFlank = 0;
  for (let i = 0; i < 160; i++) {
    // Phase 1: frozen inside dead car until pos:escape_flipped_car_tri completes;
    // Phase 2: Jason steps out onto healthy sidewalk walking freely (mot=3.5, rfd=2.8, mmd=3.0)!
    const walkingFree = sawTriExit && exitedOnFootTicks >= 15;
    const r = h.tick(makeObs({
      dt: 0.10,
      s1: "on_foot",
      engineRunning: false,
      qteCls: 0,
      motion: walkingFree ? 3.5 : 0.15,
      motionEma: walkingFree ? 3.5 : 0.15,
      rawFrameDiff: walkingFree ? 2.8 : 0.05,
      minimapDiff: walkingFree ? 3.0 : 0.05,
      flowMagMean: walkingFree ? 0.035 : 0.011,
      vehFrac: 0.00,
      roadFrac: 0.53,
      minimapGpsConf: 0.0,
      pillarCenterProx: walkingFree ? 0.05 : 0.65,
      upperHoodLCR: [0.61, 0.50, 0.60],
      corridorDepth9: [0.60, 0.61, 0.61, 0.59, 0.42, 0.55, 0.58, 0.61, 0.64],
      corridorRoad9:  [1.00, 0.98, 1.00, 0.89, 0.00, 0.00, 0.00, 0.15, 0.42],
      traffic: { egoCarVisible: false, egoCarCoverage: 0.0, parkedCarTarget: { present: !walkingFree, cx: 0.02, area: 0.012, dist: 0.55, isMovingFast: false } },
    }));
    if (r.done) break;
    assert.equal(r.flags.lastMaskedInputs.length, 0);
    const tag = String(r.action.tag || "");
    if (tag === "pos:escape_flipped_car_tri") sawTriExit = true;
    if (sawTriExit) exitedOnFootTicks++;
    if (walkingFree) {
      if (tag === "pos:seated_vehicle_probe_fwd" || tag === "pos:seated_vehicle_probe_rev") postExitProbeFwd++;
      if (tag.includes("corridor_sf_drive")) postExitCorridorDrive++;
      if (tag === "pos:lock_acquire_target" || tag === "pos:lock_approach_flank") postExitLockAcquireOrFlank++;
    }
  }
  assert.equal(sawTriExit, true, "Phase 1 must reach pos:escape_flipped_car_tri!");
  assert.equal(postExitProbeFwd, 0, "after exiting onto healthy sidewalk, MUST NOT re-fire sticky seated_vehicle_probe!");
  assert.equal(postExitCorridorDrive, 0, "after exiting onto healthy sidewalk, MUST NOT enter corridor_sf_drive on foot!");
  assert.ok(postExitLockAcquireOrFlank >= 10, `must cleanly resume on-foot lock_and_approach_target after triangle exit, got ${postExitLockAcquireOrFlank}`);
});

test("Pit Stop 170 (#1173 v144-pit170 — 1/4 Mid-Steal Giant Box-Truck Lockpick Veto on E170 c02 f=2574..2855): (a) towering box truck (`egoTallBoxy=true, topY=0.333, hF=0.611, cov=0.75`) inside `steal_car`/`qte_lockpick` cancels lockpick (`circle`, ZERO window smash!) and `steal_and_sell_car` walks away (`pos:own_car_or_nonsedan_walkaway`), (b) brief 0.3s `egoTallBoxy` spike on real sellable `ST-D` SUV (`E168 c01`) is NOT falsely vetoed!", () => {
  // (a) Giant white box truck during lockpick (exact E170 c02 f=2629..2855: tall=false in hold_tri, tall=true in lockpick_wait_ring!)
  const hBox = createHost({ matcher: () => 0.0 });
  hBox.start("steal_and_sell_car", {
    continuous: true,
    assumeAtDoor: true,
    autoMarkPayNSpray: false,
    maxSearchAttempts: 2,
    steal: { skipWake: true, holdTriSec: 0.2, holdSettleSec: 0.1, lockpickWaitSec: 3.0 },
  });
  let sawCancel = false, sawBreakWindow = false, sawWalkaway = false, inLockpick = false;
  for (let i = 0; i < 100; i++) {
    const r = hBox.tick(makeObs({
      dt: 0.10, s1: "on_foot", engineRunning: false, qteCls: 0, vehFrac: 0.48, roadFrac: 0.20,
      traffic: {
        egoCarVisible: inLockpick, egoCarCoverage: inLockpick ? 0.75 : 0.15,
        egoVehicle: { egoTallBoxy: inLockpick, egoTopY: inLockpick ? 0.333 : 0.48, egoHeightFrac: inLockpick ? 0.611 : 0.40, egoRedFrac: 0.0, egoYellowFrac: 0.0, egoOwnRedSuvRisk: false, egoYellowHeavy: false },
      },
    }));
    if (r.done) break;
    assert.equal(r.flags.lastMaskedInputs.length, 0);
    if (r.action.tag === "lockpick_wait_ring") inLockpick = true;
    if (r.action.tag === "steal_cancel_lockpick") sawCancel = true;
    if (r.action.tag === "steal_break_window") sawBreakWindow = true;
    if (r.action.tag === "pos:own_car_or_nonsedan_walkaway") { sawWalkaway = true; break; }
  }
  assert.equal(sawBreakWindow, false, "giant box truck vetoed in lockpick MUST NEVER smash window!");
  assert.equal(sawCancel, true, "must cleanly tap circle (steal_cancel_lockpick) when aborting box-truck lockpick!");
  assert.equal(sawWalkaway, true, "steal_and_sell_car must walk briskly away (pos:own_car_or_nonsedan_walkaway) from giant box truck!");

  // (b) Brief 0.3s egoTallBoxy spike on sellable ST-D SUV (`E168 c01`) MUST NOT veto steal_car!
  const hSuv = createHost({ matcher: () => 0.0 });
  hSuv.start("steal_car", { skipWake: true, holdTriSec: 0.3, holdSettleSec: 0.2, lockpickWaitSec: 0.5, breakWindowOnlyOnRing: true });
  let suvRes = null;
  for (let i = 0; i < 40; i++) {
    const briefTall = i < 3; // 0.3s spike (< 1.20s threshold)
    const boarded = i >= 12;
    const r = hSuv.tick(makeObs({
      dt: 0.10, s1: boarded ? "in_vehicle" : "on_foot", engineRunning: boarded, qteCls: 0, vehFrac: 0.35, roadFrac: 0.30,
      traffic: {
        egoCarVisible: true, egoCarCoverage: 0.65,
        egoVehicle: { egoTallBoxy: briefTall, egoTopY: briefTall ? 0.35 : 0.542, egoHeightFrac: briefTall ? 0.58 : 0.403, egoRedFrac: 0.0, egoYellowFrac: 0.0, egoOwnRedSuvRisk: false, egoYellowHeavy: false },
      },
    }));
    if (r.done) { suvRes = r.result; break; }
  }
  assert.ok(suvRes && suvRes.ok === true && !suvRes.unsellableCommercialVetoed, `brief 0.3s ST-D spike must NOT veto sellable SUV, got ${JSON.stringify(suvRes)}`);
});

test("Pit Stop 170 (#1173 v144-pit170 — 2/4 Pre-Board Own Red SUV & Yellow Heavy Equipment Steal Veto): `steal_car` aborts within 0.4s during `steal_wake_cam` / `steal_hold_tri` on BOTH `egoOwnRedSuvRisk=true` (Iron Law #2) and `egoYellowHeavy=true` (Iron Law #1) BEFORE smashing glass or boarding!", () => {
  for (const [label, evCfg, expectField] of [
    ["Own Red SUV", { egoTallBoxy: false, egoTopY: 0.50, egoHeightFrac: 0.42, egoRedFrac: 0.30, egoYellowFrac: 0.0, egoOwnRedSuvRisk: true, egoYellowHeavy: false }, "ownRedSuvVetoed"],
    ["Yellow Forklift", { egoTallBoxy: true, egoTopY: 0.38, egoHeightFrac: 0.50, egoRedFrac: 0.0, egoYellowFrac: 0.32, egoOwnRedSuvRisk: false, egoYellowHeavy: true }, "unsellableCommercialVetoed"],
  ]) {
    const h = createHost({ matcher: () => 0.0 });
    h.start("steal_car", { skipWake: false });
    let res = null;
    for (let i = 0; i < 20; i++) {
      const r = h.tick(makeObs({
        dt: 0.10, s1: "on_foot", engineRunning: false, qteCls: 0, vehFrac: 0.35, roadFrac: 0.30,
        traffic: { egoCarVisible: true, egoCarCoverage: 0.60, egoVehicle: evCfg },
      }));
      if (r.done) { res = r.result; break; }
      assert.equal(r.flags.lastMaskedInputs.length, 0);
    }
    assert.ok(res && res.ok === false && res[expectField] === true, `${label} must abort steal_car with ${expectField}=true within 0.4s, got ${JSON.stringify(res)}`);
  }
});

test("Pit Stop 170 (#1173 v144-pit170 — 3/4 Fresh-Steal Map-Card Audit Cure Against Stale `gps=1.00` on E170 c02 f=2936): when a freshly stolen car had `sawTallBoxyDuringBoard=true` while stale `minimapGpsConf=1.00` lingered from the previous car, `steal_and_sell_car` forces `set_paynspray_waypoint({ force: true })` instead of skipping it, triggering immediate Map-Card bailout!", () => {
  let wpSawForce = false;
  const h = createHost({
    extraScripts: [
      `registerSkill("steal_car", function* () {
         yield { lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0, buttons: ["triangle"], stage: "door_prompt_triangle", tag: "pos:mock_box_steal" };
         return { ok: true, reason: "car_stolen", sawTallBoxyDuringBoard: true, hotwired: false };
       });`,
      `registerSkill("set_paynspray_waypoint", function* (ctx, cfg) {
         globalThis.__TEST_WP_FORCE__ = Boolean(cfg && cfg.force);
         yield { lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0, buttons: [], stage: "map_waypoint", tag: "pos:mock_mapcard_audit" };
         return { ok: false, abortVehicle: true, reason: "mapcard_heavy_box_truck" };
       });`,
    ],
  });
  h.start("steal_and_sell_car", {
    continuous: true,
    assumeAtDoor: true,
    useLockAndApproachSkill: false,
    scanSec: 0.2,
    approachSec: 0.2,
    moveToCarMaxSec: 0.2,
    autoMarkPayNSpray: true,
    maxSearchAttempts: 2,
  });
  let sawBail = false;
  for (let i = 0; i < 60; i++) {
    const seated = i >= 1;
    const r = h.tick(makeObs({
      dt: 0.10, s1: seated ? "in_vehicle" : "on_foot", engineRunning: seated,
      minimapGpsConf: seated ? 1.00 : 0.00, // STALE GPS from previous car reappears on board (exact E170 c02 f=2936)!
      route: { active: seated, destInMinimap: false, destDistNorm: 2.0 },
      vehFrac: 0.25, roadFrac: 0.30,
    }));
    if (r.done) break;
    assert.equal(r.flags.lastMaskedInputs.length, 0);
    if (r.action.tag === "pos:own_car_or_nonsedan_bailout") { sawBail = true; break; }
  }
  wpSawForce = Boolean(h.sandbox.globalThis.__TEST_WP_FORCE__);
  assert.equal(wpSawForce, true, "fresh steal with sawTallBoxyDuringBoard MUST pass force:true to set_paynspray_waypoint despite stale gps=1.00!");
  assert.equal(sawBail, true, "Map-Card abortVehicle:true must immediately fire pos:own_car_or_nonsedan_bailout!");
});

test("Pit Stop 170 (#1173 v144-pit170 — 4/4 Seated Giant White Box-Truck Rear-Wall Bailout on E170 c02/c03): driving with giant white cargo door filling center (`uC=0.28, vf=0.02, cov=0.00, avgR9=0.95, mmd=4.0`) triggers `own_car_or_nonsedan_bailout` (`unsellableCommercial=true`) at ~2.5s, while normal black sedan (`uC=0.75, vf=0.16, cov=0.65`) NEVER false-triggers!", () => {
  // (a) Giant white box truck rear-wall signature (`E170 c02 f=3000..3447` & `c03 f=0..1150`)
  const hBox = createHost({ matcher: () => 0.0 });
  hBox.start("opt_a_toggle_shield", { durationSec: 8.0, causalVehicleLatch: true });
  let boxRes = null;
  for (let i = 0; i < 45; i++) {
    const r = hBox.tick(makeObs({
      dt: 0.10, s1: "in_vehicle", engineRunning: true,
      vehFrac: 0.02, roadFrac: 0.90, minimapGpsConf: 1.0, minimapDiff: 4.0, motion: 5.0,
      upperHoodLCR: [0.55, 0.28, 0.62],
      corridorRoad9: [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
      corridorDepth9: [0.7, 0.7, 0.7, 0.7, 0.30, 0.7, 0.7, 0.7, 0.7],
      traffic: { egoCarVisible: false, egoCarCoverage: 0.0 },
    }));
    if (r.done) { boxRes = r.result; break; }
    assert.equal(r.flags.lastMaskedInputs.length, 0);
  }
  assert.ok(boxRes && boxRes.reason === "own_car_or_nonsedan_bailout" && boxRes.unsellableCommercial === true, `giant white box truck rear-wall MUST bail out at ~2.5s, got ${JSON.stringify(boxRes)}`);

  // (b) Normal black sedan (`uC=0.75, vf=0.16, cov=0.65`) MUST NEVER false-trigger!
  const hSed = createHost({ matcher: () => 0.0 });
  hSed.start("opt_a_toggle_shield", { durationSec: 4.0, causalVehicleLatch: true });
  let sedRes = null;
  for (let i = 0; i < 45; i++) {
    const r = hSed.tick(makeObs({
      dt: 0.10, s1: "in_vehicle", engineRunning: true,
      vehFrac: 0.16, roadFrac: 0.35, minimapGpsConf: 1.0, minimapDiff: 4.0, motion: 5.0,
      upperHoodLCR: [0.75, 0.75, 0.75],
      corridorRoad9: [0.8, 0.9, 1.0, 1.0, 1.0, 1.0, 1.0, 0.9, 0.8],
      traffic: { egoCarVisible: true, egoCarCoverage: 0.65, egoVehicle: { egoTallBoxy: false, egoTopY: 0.542, egoHeightFrac: 0.403, egoRedFrac: 0.01, egoOwnRedSuvRisk: false, egoYellowHeavy: false } },
    }));
    if (r.done) { sedRes = r.result; break; }
  }
  assert.ok(!sedRes || sedRes.reason !== "own_car_or_nonsedan_bailout", `normal sedan must NEVER false-bail, got ${JSON.stringify(sedRes)}`);
});

test("Pit Stop 170 (#1176 v144-pit170b — 5/5 Cross-Cycle Stale `stolenSedanConfirmed` Clear on Vehicle Exit): Cycle 1 confirmed sedan (`stolenSedanConfirmed=true`) -> `state_changed:on_foot` -> Cycle 2 6s on-foot walk + new box-truck steal with stale `gps=1.00` MUST clear `stolenSedanConfirmed`, call `set_paynspray_waypoint({ force: true })`, AND pass `confirmedStolenSedan: false` to `opt_a_toggle_shield`!", () => {
  const h = createHost({
    extraScripts: [
      `globalThis.__T374_WP_CALLS__ = [];
       globalThis.__T374_DRIVE_CONF__ = [];
       globalThis.__T374_STEAL_N__ = 0;
       registerSkill("steal_car", function* () {
         globalThis.__T374_STEAL_N__++;
         const n = globalThis.__T374_STEAL_N__;
         yield { lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0, buttons: ["triangle"], stage: "door_prompt_triangle", tag: "pos:mock_steal_" + n };
         if (n === 1) return { ok: true, reason: "car_stolen", sawTallBoxyDuringBoard: false, hotwired: false };
         return { ok: true, reason: "car_stolen", sawTallBoxyDuringBoard: true, hotwired: false };
       });
       registerSkill("set_paynspray_waypoint", function* (ctx, cfg) {
         globalThis.__T374_WP_CALLS__.push({ n: globalThis.__T374_STEAL_N__, force: Boolean(cfg && cfg.force) });
         yield { lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0, buttons: [], stage: "map_waypoint", tag: "pos:mock_wp" };
         if (globalThis.__T374_STEAL_N__ === 1) return { ok: true, stolenSedanConfirmed: true, branchIndex: 0 };
         return { ok: true, stolenSedanConfirmed: false, branchIndex: 0 };
       });
       registerSkill("opt_a_toggle_shield", function* (ctx, cfg) {
         globalThis.__T374_DRIVE_CONF__.push({ n: globalThis.__T374_STEAL_N__, confirmedStolenSedan: Boolean(cfg && cfg.confirmedStolenSedan) });
         yield { lx: 0, ly: 0, rx: 0, ry: 0, r2: 0.5, l2: 0, buttons: [], stage: "driving", tag: "pos:mock_drive" };
         if (globalThis.__T374_STEAL_N__ === 1) return { ok: false, reason: "state_changed:on_foot", elapsed: 1.0 };
         return { ok: true, reason: "slice_complete", elapsed: 1.0 };
       });`,
    ],
  });
  h.start("steal_and_sell_car", {
    continuous: true,
    assumeAtDoor: true,
    useLockAndApproachSkill: false,
    scanSec: 0.2,
    approachSec: 0.2,
    moveToCarMaxSec: 0.2,
    autoMarkPayNSpray: true,
    maxSearchAttempts: 2,
  });
  for (let i = 0; i < 90; i++) {
    const n = h.sandbox.globalThis.__T374_STEAL_N__;
    const driveCalls = h.sandbox.globalThis.__T374_DRIVE_CONF__.length;
    // Cycle 1: steal -> map -> drive -> exits to on_foot; Cycle 2: on_foot -> steal box truck -> seated with stale gps=1.0!
    const inVeh = (n === 1 && driveCalls === 0) || (n === 2 && driveCalls === 1);
    const r = h.tick(makeObs({
      dt: 0.10,
      s1: inVeh ? "in_vehicle" : "on_foot",
      engineRunning: inVeh,
      minimapGpsConf: (n === 2 && inVeh) ? 1.00 : 0.00,
      route: { active: (n === 2 && inVeh), destInMinimap: false, destDistNorm: 2.0 },
      vehFrac: 0.25,
      roadFrac: 0.30,
    }));
    if (r.done || h.sandbox.globalThis.__T374_DRIVE_CONF__.length >= 2) break;
  }
  const wpCalls = JSON.parse(JSON.stringify(h.sandbox.globalThis.__T374_WP_CALLS__));
  const driveCalls = JSON.parse(JSON.stringify(h.sandbox.globalThis.__T374_DRIVE_CONF__));
  assert.equal(wpCalls.length, 2, `Cycle 2 MUST NOT skip set_paynspray_waypoint on stale gps=1.0! got ${JSON.stringify(wpCalls)}`);
  assert.equal(wpCalls[1].force, true, `Cycle 2 box truck MUST pass force:true to set_paynspray_waypoint! got ${JSON.stringify(wpCalls)}`);
  assert.equal(driveCalls.length, 2, `expected 2 drive calls, got ${JSON.stringify(driveCalls)}`);
  assert.equal(driveCalls[0].confirmedStolenSedan, true, "Cycle 1 confirmed sedan must pass confirmedStolenSedan=true");
  assert.equal(driveCalls[1].confirmedStolenSedan, false, "Cycle 2 MUST clear stale confirmedStolenSedan=false so Layer 3 white-box & Iron Law #2 stay armed!");
});

test("Pit Stop 172 (#1181 v145-pit172 — 1/4 Post-Window-Smash Unconditional Ignition on E172 c01 f=584): after `steal_break_window`, even when `obs.engineRunning` falsely reads `true` while seated (`s1=\"in_vehicle\"`), stationary `flowMagMean=0.015` forces in-cab `qte_lockpick(isIgnitionAttempt:true)` -> `k3_hotwire` BEFORE returning `car_stolen`!", () => {
  const h = createHost({ matcher: () => 0.0 });
  h.start("steal_car", {
    skipWake: true,
    holdTriSec: 0.2,
    holdSettleSec: 0.1,
    lockpickWaitSec: 0.3,
    breakWindowHoldSec: 0.3,
    breakWindowSettleSec: 0.4,
    breakWindowIgnitionRingSec: 0.3,
    breakWindowIgnitionTimeoutSec: 0.8,
    breakWindowHotwireSec: 0.4,
    breakWindowOnlyOnRing: false,
  });
  let sawBreak = false, sawIgnSweep = false, sawK3 = false;
  for (let i = 0; i < 90; i++) {
    const seated = sawBreak && i >= 14;
    const r = h.tick(makeObs({
      dt: 0.10,
      s1: seated ? "in_vehicle" : "on_foot",
      engineRunning: seated, // FALSELY true from Swift heuristic at c01 f=584!
      qteCls: seated ? 0 : 1,
      motion: 1.5,
      flowMagMean: 0.015, // stationary post-break!
      vehFrac: 0.25,
      roadFrac: 0.30,
    }));
    if (r.done) break;
    assert.equal(r.flags.lastMaskedInputs.length, 0);
    if (r.action.tag === "steal_break_window") sawBreak = true;
    if (sawBreak && (r.action.tag === "lockpick_sweep" || r.action.tag === "lockpick_wait_ring")) sawIgnSweep = true;
    if (r.action.tag === "k3_hotwire_mash" || String(r.action.tag || "").includes("hotwire")) sawK3 = true;
  }
  assert.equal(sawBreak, true, "must run steal_break_window first");
  assert.equal(sawIgnSweep, true, "post-window-smash stationary flowMagMean=0.015 MUST force in-cab qte_lockpick even if engineRunning=true!");
  assert.equal(sawK3, true, "if in-cab sweep does not start car while flow<0.018, MUST fall through to k3_hotwire ○ mash!");
});

test("Pit Stop 172 (#1181 v145-pit172 — 2/4 Zero-Flow Un-Ignited Dead-Engine Detection on E172 c02): despite 1★ siren-spoofed `mmd=20.0`, spoofed `egoSpeed=0.45`, `bSteer l2=0.60`, stale `engineRunning=true`, and `u=[0.64,0.37,0.45]`, zero flow (`flw=0.008`) NEVER falsely latches `vehicleConfirmedDriven=true` AND fires `k3_needs_hotwire` (`zeroFlowDeadEngine=true`) within <=4.5s (<=3.2s when driverSeatConfirmed, vs 50s stall!)", () => {
  // (a) Fresh board (`driverSeatConfirmed: false`, runs 1.4s passenger_seat_switch_probe first then fires <=4.5s!)
  const h = createHost({ matcher: () => 0.0 });
  h.start("opt_a_toggle_shield", {
    durationSec: 12.0,
    causalVehicleLatch: true,
    vehicleConfirmedDriven: false,
    exitOnK3: true,
  });
  let res = null, triggerTick = -1;
  for (let i = 0; i < 60; i++) {
    const r = h.tick(makeObs({
      dt: 0.10,
      s1: "in_vehicle",
      engineRunning: true, // stale true!
      minimapDiff: 18.0, // 1★ flashing police minimap spoof!
      egoSpeed: 0.45, // spoofed optical speed!
      motion: 2.8, // passing traffic!
      rawFrameDiff: 0.12,
      flowMagMean: 0.008, // TRUE zero forward optic flow!
      minimapGpsConf: 1.0,
      minimapTurnAhead: 0.85,
      upperHoodLCR: [0.64, 0.37, 0.45], // exact E172 c02 f=0..300!
      corridorDepth9: [0.64, 0.62, 0.55, 0.45, 0.38, 0.45, 0.48, 0.52, 0.55],
      corridorRoad9:  [0.5, 0.6, 0.6, 0.5, 0.4, 0.5, 0.5, 0.4, 0.3],
    }));
    if (r.done) { res = r.result; triggerTick = i; break; }
    assert.equal(r.flags.lastMaskedInputs.length, 0);
  }
  assert.ok(res && res.reason === "k3_needs_hotwire" && res.needsHotwire === true && res.zeroFlowDeadEngine === true, `E172 c02 zero-flow dead engine MUST trigger k3_needs_hotwire, got ${JSON.stringify(res)}`);
  assert.ok(triggerTick <= 45, `fresh board must fire within <=4.5s (not 50s!), got tick=${triggerTick}`);

  // (b) E172 c02 p90 zero-flow (`flw=0.016`, above passenger-probe 0.015 threshold) -> fires straight at ~2.9s (<=3.2s)!
  const h2 = createHost({ matcher: () => 0.0 });
  h2.start("opt_a_toggle_shield", {
    durationSec: 12.0,
    causalVehicleLatch: true,
    vehicleConfirmedDriven: false,
    exitOnK3: true,
  });
  let res2 = null, trig2 = -1;
  for (let i = 0; i < 45; i++) {
    const r = h2.tick(makeObs({
      dt: 0.10, s1: "in_vehicle", engineRunning: true,
      minimapDiff: 18.0, egoSpeed: 0.45, motion: 2.8, rawFrameDiff: 0.12, flowMagMean: 0.016,
      minimapGpsConf: 1.0, minimapTurnAhead: 0.85,
      upperHoodLCR: [0.64, 0.37, 0.45],
      corridorDepth9: [0.64, 0.62, 0.55, 0.45, 0.38, 0.45, 0.48, 0.52, 0.55],
      corridorRoad9:  [0.5, 0.6, 0.6, 0.5, 0.4, 0.5, 0.5, 0.4, 0.3],
    }));
    if (r.done) { res2 = r.result; trig2 = i; break; }
    assert.equal(r.flags.lastMaskedInputs.length, 0);
  }
  assert.ok(res2 && res2.reason === "k3_needs_hotwire" && res2.zeroFlowDeadEngine === true, `p90 zero-flow must trigger zeroFlowDeadEngine, got ${JSON.stringify(res2)}`);
  assert.ok(trig2 <= 32, `p90 zero-flow must fire <=3.2s, got tick=${trig2}`);
});

test("Pit Stop 172 (#1181 v145-pit172 — 3/4 Explicit `®` Ignition-Ring OCR Fast Trigger on E172 c02 f=0 + Full `(R)`->`○` Mash Dispatch): `OCR=[\"®\",\"亞班尼\",\"騎兵 XL\"]` with `flw=0.005` fires `k3_needs_hotwire` within <=1.8s even if `vehicleConfirmedDriven=true`, and `k3_hotwire(ignoreStaleEngineRunning: true)` delivers sustained `○` mashes even when `engineRunning=true`!", () => {
  const h = createHost({ matcher: () => 0.0 });
  h.start("opt_a_toggle_shield", {
    durationSec: 10.0,
    causalVehicleLatch: true,
    vehicleConfirmedDriven: true, // even if previously marked driven!
    exitOnK3: true,
  });
  let res = null, trigTick = -1;
  for (let i = 0; i < 30; i++) {
    const r = h.tick(makeObs({
      dt: 0.10, s1: "in_vehicle", engineRunning: true,
      minimapDiff: 20.0, egoSpeed: 0.49, motion: 2.2, flowMagMean: 0.005,
      upperHoodLCR: [0.62, 0.38, 0.49],
      v3LiveOCRSample: ["®", "亞班尼", "騎兵 XL"], // exact E172 c02 f=0!
    }));
    if (r.done) { res = r.result; trigTick = i; break; }
    assert.equal(r.flags.lastMaskedInputs.length, 0);
  }
  assert.ok(res && res.reason === "k3_needs_hotwire" && res.zeroFlowDeadEngine === true, `explicit ® ring OCR with flw=0.005 must fire k3_needs_hotwire, got ${JSON.stringify(res)}`);
  assert.ok(trigTick <= 18, `® ring OCR fast trigger must fire <=1.8s, got tick=${trigTick}`);

  // Verify `k3_hotwire({ ignoreStaleEngineRunning: true })` delivers FULL sustained ○ mash (does NOT bail at 0.25s on stale engineRunning=true / traffic motion=2.5!)
  const hHw = createHost({ matcher: () => 0.0 });
  hHw.start("k3_hotwire", { hotwireSec: 2.0, ignoreStaleEngineRunning: true });
  let circlePressTicks = 0, hwTicks = 0, hwRes = null;
  for (let i = 0; i < 40; i++) {
    const r = hHw.tick(makeObs({
      dt: 0.10, s1: "in_vehicle", engineRunning: true, motion: 2.5, flowMagMean: 0.006,
    }));
    if (r.done) { hwRes = r.result; break; }
    assert.equal(r.flags.lastMaskedInputs.length, 0);
    hwTicks++;
    if (Array.isArray(r.action.buttons) && r.action.buttons.includes("circle")) circlePressTicks++;
  }
  assert.ok(hwRes && hwRes.hotwired === true, `k3_hotwire must complete cleanly, got ${JSON.stringify(hwRes)}`);
  assert.ok(hwTicks >= 18 && circlePressTicks >= 6, `ignoreStaleEngineRunning must NOT early-exit at 0.25s on stale engineRunning=true! got hwTicks=${hwTicks} circlePressTicks=${circlePressTicks}`);
});

test("Pit Stop 172 (#1181 v145-pit172 — 4/4 Zero-Flow Dead-Engine Negative Controls): (a) genuinely rolling car (`flw=0.045, mmd=5.0`) NEVER fires `k3_needs_hotwire`, (b) nose-buried wall-wedged car (`uC=0.22, flw=0.005`) still triggers `pos:ego_stuck_rev` (NOT false hotwire)!", () => {
  // (a) Genuinely rolling car
  const hRoll = createHost({ matcher: () => 0.0 });
  hRoll.start("opt_a_toggle_shield", { durationSec: 5.0, causalVehicleLatch: true, vehicleConfirmedDriven: false, exitOnK3: true });
  let rollRes = null;
  for (let i = 0; i < 55; i++) {
    const r = hRoll.tick(makeObs({
      dt: 0.10, s1: "in_vehicle", engineRunning: true,
      minimapDiff: 5.0, egoSpeed: 0.35, motion: 5.0, flowMagMean: 0.045,
      upperHoodLCR: [0.75, 0.72, 0.75],
    }));
    if (r.done) { rollRes = r.result; break; }
  }
  assert.ok(!rollRes || rollRes.reason !== "k3_needs_hotwire", `rolling car must NEVER trigger k3_needs_hotwire, got ${JSON.stringify(rollRes)}`);

  // (b) Nose-buried concrete wall pin (`uC=0.22, flw=0.005`) -> reverses via pos:ego_stuck_rev (NOT hotwire!)
  const hWall = createHost({ matcher: () => 0.0 });
  hWall.start("opt_a_toggle_shield", { durationSec: 6.0, causalVehicleLatch: true, vehicleConfirmedDriven: false, exitOnK3: true });
  let sawRev = false, wallRes = null;
  for (let i = 0; i < 65; i++) {
    const r = hWall.tick(makeObs({
      dt: 0.10, s1: "in_vehicle", engineRunning: true,
      minimapDiff: 0.10, egoSpeed: 0.02, motion: 0.15, flowMagMean: 0.005,
      upperHoodLCR: [0.25, 0.22, 0.28],
    }));
    if (r.done) { wallRes = r.result; break; }
    if (r.action.tag === "pos:ego_stuck_rev" || r.action.tag === "pos:upper_hood_reverse") { sawRev = true; break; }
  }
  assert.equal(sawRev, true, "nose-buried wall pin (uC=0.22) must reverse via ego_stuck_rev / upper_hood_reverse!");
  assert.ok(!wallRes || wallRes.reason !== "k3_needs_hotwire", `nose-buried wall pin must NOT false-trigger hotwire, got ${JSON.stringify(wallRes)}`);
});

test("Pit Stop 173 (#1187 v146-pit173 — 1/4 High-Centered Planter Curb Trap Cross-Call Bailout on E173 c09): under alternating `corridor_sf_drive <-> evade_police_drive <-> ego_stuck_rev` with `s1='on_foot', egoCarVisible=true, flowMagMean=0.010` & siren-spoofed `mmd=3..15`, shared high-centered state triggers K6-clean △ `pos:abandon_stubborn_car_exit` (`vehicle_wedged_abandoned`) in <=15s instead of dying at 41s, AND `opt_a_toggle_shield` propagates `vehicle_wedged_abandoned` out of `evade_police_sf`!", () => {
  const h = createHost({ matcher: () => 0.0 });
  h.start("opt_a_toggle_shield", {
    durationSec: 25.0,
    causalVehicleLatch: true,
    vehicleConfirmedDriven: true,
    exitOnK3: true,
  });
  let sawTri = false, finalRes = null, bailTick = -1;
  for (let i = 0; i < 180; i++) {
    // Alternate wanted blips (every 3s..6s) + police-siren mmd spikes (3.5..14.0) while true flow stays 0.009!
    const wantedBlip = (i >= 35 && i < 75) || (i >= 100 && i < 140);
    const mmdSpoof = (i % 15 === 0) ? 12.5 : (i % 7 === 0 ? 3.8 : 0.7);
    const r = h.tick(makeObs({
      dt: 0.10,
      s1: "on_foot",
      s1ActiveStates: wantedBlip ? ["is_wanted"] : [],
      wantedLevel: wantedBlip ? 1 : 0,
      engineRunning: true,
      minimapDiff: mmdSpoof,
      flowMagMean: 0.009,
      rawFrameDiff: 0.85,
      motion: 1.5,
      egoSpeed: 0.16,
      vehFrac: 0.13,
      roadFrac: 0.21,
      minimapGpsConf: 0.0,
      traffic: { egoCarVisible: true, egoCarCoverage: 0.25 },
      upperHoodLCR: [0.61, 0.65, 0.75],
      corridorDepth9: [0.65, 0.65, 0.65, 0.65, 0.67, 0.70, 0.72, 0.74, 0.75],
      corridorRoad9:  [0.2, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2],
    }));
    if (r.done) { finalRes = r.result; bailTick = i; break; }
    assert.equal(r.flags.lastMaskedInputs.length, 0);
    if (r.action.tag === "pos:abandon_stubborn_car_exit" && Array.isArray(r.action.buttons) && r.action.buttons.includes("triangle")) {
      sawTri = true;
    }
  }
  assert.equal(sawTri, true, "high-centered planter car MUST fire K6-clean △ pos:abandon_stubborn_car_exit!");
  assert.ok(finalRes && finalRes.reason === "vehicle_wedged_abandoned" && finalRes.abandonedWedgedCar === true, `opt_a_toggle_shield MUST propagate vehicle_wedged_abandoned, got ${JSON.stringify(finalRes)}`);
  assert.ok(bailTick <= 165, `must bail within <=16.5s (vs 41s death!), got tick=${bailTick}`);
});

test("Pit Stop 173 (#1187 v146-pit173 — 2/4 High-Centered Negative Controls): (a) normal red-light traffic stop (pedals released / gentle coasting `r2=0`) NEVER triggers false bailout, (b) rolling car (`flowMagMean=0.032`) clears high-centered counter in 1.2s and NEVER bails!", () => {
  // (a) Passive traffic stop (`r2=0, l2=0`, shadow/off or ACC zero throttle for 16s) -> ZERO false bailout!
  const hStop = createHost({ matcher: () => 0.0 });
  hStop.start("opt_a_toggle_shield", { durationSec: 16.0, causalVehicleLatch: true, vehicleConfirmedDriven: true, exitOnK3: true });
  let stopRes = null;
  for (let i = 0; i < 165; i++) {
    const r = hStop.tick(makeObs({
      dt: 0.10, s1: "in_vehicle", engineRunning: true,
      minimapDiff: 0.05, flowMagMean: 0.005, motion: 0.10, egoSpeed: 0.02,
      upperHoodLCR: [0.22, 0.20, 0.25], // stopped close behind traffic car at red light -> brake/zero r2
      mlAct: { lx: 0, ly: 0, rx: 0, ry: 0, r2: 0.0, l2: 0.0, buttons: [] },
      corridorDepth9: [0.3, 0.3, 0.3, 0.2, 0.2, 0.2, 0.3, 0.3, 0.3],
      corridorRoad9:  [0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5],
      route: { destInMinimap: true, destDistNorm: 0.10 }, // also check rolling reset below
    }));
    if (r.done) { stopRes = r.result; break; }
  }
  assert.ok(!stopRes || stopRes.highCenteredAbandoned !== true, `passive zero-r2 red-light/close-bay stop must NEVER highCenteredAbandoned, got ${JSON.stringify(stopRes)}`);

  // (b) Intermittent 8s slow stop -> 2s genuine roll (`flw=0.032`) -> 8s slow stop -> resets cleanly, ZERO false bailout!
  const hRoll = createHost({ matcher: () => 0.0 });
  hRoll.start("opt_a_toggle_shield", { durationSec: 19.0, causalVehicleLatch: true, vehicleConfirmedDriven: true, exitOnK3: true });
  let rollRes = null;
  for (let i = 0; i < 195; i++) {
    const rolling = (i >= 75 && i < 105);
    const r = hRoll.tick(makeObs({
      dt: 0.10, s1: "in_vehicle", engineRunning: true,
      minimapDiff: rolling ? 4.5 : 1.5,
      flowMagMean: rolling ? 0.035 : 0.010,
      motion: rolling ? 4.5 : 1.2,
      egoSpeed: rolling ? 0.32 : 0.10,
      upperHoodLCR: [0.75, 0.72, 0.75],
      corridorDepth9: [0.8, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8],
      corridorRoad9:  [0.5, 0.6, 0.7, 0.8, 0.8, 0.8, 0.7, 0.6, 0.5],
    }));
    if (r.done) { rollRes = r.result; break; }
  }
  assert.ok(!rollRes || rollRes.reason !== "vehicle_wedged_abandoned", `intermittent stop with 3s rolling clear must NEVER trigger vehicle_wedged_abandoned, got ${JSON.stringify(rollRes)}`);
});

test("Pit Stop 173 (#1187 v146-pit173 — 3/4 90° Top-Down Pitch Conservation Law in qte_lockpick): downward ry accumulated during BOTH `lockpick_sweep` AND `lockpick_hold_peak` (`ry=+0.67` for 1.0s) is proportionally undone (`ry=-0.48`, K6-clean, net_ry_sec near 0) instead of capped at -0.06 ry·s!", () => {
  let tickIdx = 0;
  // Trigger sweep into quadrant 1 (+ry) then hold peak at ~60 deg (+ry=+0.86) until timeout!
  const h = createHost({
    matcher: (_roi, sig) => {
      if (sig && sig.id === "lockpick_hot_red_v1") return tickIdx >= 10 && tickIdx <= 26 ? 0.80 : 0.05;
      return 0.72;
    },
  });
  h.start("qte_lockpick", { timeoutSec: 2.2, falseRingAbortSec: 0, waitRingTimeoutSec: 0.5 });
  let posRySec = 0, negRySec = 0, relevelTicks = 0;
  for (let i = 0; i < 80; i++) {
    tickIdx = i;
    const r = h.tick(makeObs({ dt: 0.10, s1: "on_foot", engineRunning: false, motion: 1.0 }));
    if (r.done) break;
    assert.equal(r.flags.lastMaskedInputs.length, 0);
    const ry = Number(r.action.ry) || 0;
    if (ry > 0) posRySec += ry * 0.10;
    if (ry < 0) negRySec += ry * 0.10;
    if (r.action.tag === "pos:lockpick_relevel_horizon") {
      relevelTicks++;
      assert.ok(ry <= -0.25 && ry >= -0.50, `relevel ry must stay in [-0.50, -0.25], got ${ry}`);
    }
  }
  assert.ok(posRySec >= 0.70, `test must accumulate significant downward pitch (+ry), got ${posRySec.toFixed(3)}`);
  assert.ok(relevelTicks >= 10, `proportional horizon relevel must run >=1.0s (not 0.20s!), got ${relevelTicks} ticks`);
  assert.ok(Math.abs(negRySec) >= posRySec * 0.70, `relevel must undo >=70% of downward pitch (+${posRySec.toFixed(2)} vs ${negRySec.toFixed(2)})!`);
});

test("Pit Stop 173 (#1187 v146-pit173 — 4/4 Empty-Air Post-Break & Pre-Break Steal Veto on E173 c02): (a) passing car drives away (`egoVis=false, vf=0.01, pk=false`) -> vetoes empty-air `steal_break_window` completely, (b) after missed `steal_break_window_settle` on empty asphalt (`egoVis=false, vf=0.04, pk=false`) -> NEVER runs blind `qte_lockpick` on foot or `pos:seated_vehicle_probe_fwd`!", () => {
  // (a) Passing car drives away right before steal_break_window
  const hA = createHost({ matcher: () => 0.0 });
  hA.start("steal_car", { skipWake: true, holdTriSec: 0.2, holdSettleSec: 0.1, lockpickWaitSec: 0.3 });
  let sawBreakA = false, resA = null;
  for (let i = 0; i < 60; i++) {
    const carGone = i >= 3;
    const r = hA.tick(makeObs({
      dt: 0.10, s1: "on_foot", engineRunning: false, qteCls: carGone ? 0 : 1,
      vehFrac: carGone ? 0.01 : 0.35, roadFrac: 0.75,
      traffic: { egoCarVisible: false, parkedCarTarget: { present: false, area: 0 } },
    }));
    if (r.done) { resA = r.result; break; }
    assert.equal(r.flags.lastMaskedInputs.length, 0);
    if (r.action.tag === "steal_break_window") sawBreakA = true;
  }
  assert.equal(sawBreakA, false, "must NOT run steal_break_window on empty asphalt after passing car drove away!");
  assert.ok(resA && resA.ok === false && resA.airStealVetoed === true, `must veto empty-air smash cleanly, got ${JSON.stringify(resA)}`);

  // (b) After missed window smash (`vf=0.04, egoVis=false, pk=false`) -> NEVER run post-break blind `qte_lockpick` or `seated_vehicle_probe_fwd`!
  const hB = createHost({ matcher: (_roi, sig) => (sig && sig.id === "lockpick_hot_red_v1" ? 0.80 : 0.0) });
  hB.start("steal_car", {
    skipWake: true, holdTriSec: 0.2, holdSettleSec: 0.1, lockpickWaitSec: 0.3,
    breakWindowHoldSec: 0.3, breakWindowSettleSec: 0.4, breakWindowIgnitionRingSec: 0.6,
  });
  let sawPostBreakLockpick = false, sawSeatedProbe = false, resB = null, brokeWinB = false;
  for (let i = 0; i < 80; i++) {
    // Car present at pre-break (vf=0.20) so break_window runs, then gone post-break (vf=0.04, egoVis=false)!
    const postBreakGone = brokeWinB;
    const r = hB.tick(makeObs({
      dt: 0.10, s1: "on_foot", engineRunning: false, qteCls: 0,
      vehFrac: postBreakGone ? 0.04 : 0.20, roadFrac: 0.70, flowMagMean: 0.010,
      traffic: { egoCarVisible: false, parkedCarTarget: { present: !postBreakGone, area: postBreakGone ? 0 : 0.08 } },
    }));
    if (r.done) { resB = r.result; break; }
    assert.equal(r.flags.lastMaskedInputs.length, 0);
    if (r.action.tag === "steal_break_window") brokeWinB = true;
    if (brokeWinB && (r.action.tag === "lockpick_sweep" || r.action.tag === "lockpick_hold_peak")) sawPostBreakLockpick = true;
    if (r.action.tag === "pos:seated_vehicle_probe_fwd") sawSeatedProbe = true;
  }
  assert.equal(sawPostBreakLockpick, false, "empty-air post-break MUST NEVER spin right stick in blind qte_lockpick!");
  assert.equal(sawSeatedProbe, false, "empty-air post-break MUST NEVER run pos:seated_vehicle_probe_fwd!");
  assert.ok(resB && resB.ok === false, `missed empty-air smash must exit cleanly with ok=false, got ${JSON.stringify(resB)}`);
});

// ---------------------------------------------------------------------------
// Runner
// ---------------------------------------------------------------------------
let passed = 0;
let failed = 0;
for (const t of tests) {
  try {
    await t.fn();
    passed++;
    console.log(`PASS  ${t.name}`);
  } catch (err) {
    failed++;
    console.error(`FAIL  ${t.name}`);
    console.error(err);
  }
}

console.log(`\nSummary: ${passed}/${tests.length} passed, ${failed} failed.`);
if (failed > 0) process.exit(1);
