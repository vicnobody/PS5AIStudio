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
        assert.ok(Math.abs(r.action.lx - 0.85) < 1e-6, `${skillName}: expected steerOpen=0.85, got ${r.action.lx}`);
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
    assert.ok(rCenterObs.action.r2 >= 0.45 && rCenterObs.action.r2 <= 0.70, `${skillName}: expected corridor cruise r2, got ${rCenterObs.action.r2}`);
    assert.equal(rCenterObs.action.l2, 0);
    assert.equal(rCenterObs.action.rx, 0);
    assert.equal(rCenterObs.action.ry, 0);
    assert.equal(rCenterObs.action.ly, 0);
    assert.deepEqual(Array.from(rCenterObs.action.buttons), []);

    // (b) GPS pointing hard right (+0.75) straight into a wall blocking right bins 5..8 (D < 0.35 => D_eff = 0!)
    // Depth hard gate MUST veto all right bins so car NEVER steers right into the wall!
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
  assert.equal(Object.keys(diskOv.stageMasks).length, 9);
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
  // 1) gpsDetected === true -> 0 map_waypoint ticks, jumps straight to driving on tick 1!
  for (const gpsObs of [
    { gpsDetected: true, minimapGpsConf: 0.0 },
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
      minimapGpsConf: 0.0,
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
      minimapGpsConf: 0.0,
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
    assert.ok(step.action.r2 >= 0.45 && step.action.l2 === 0, `${skillName}: must ignore mlAct l2=0.80`);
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
        assert.ok(step.action.lx >= 0.65, `${skillName}: closer right hood (uR=0.42 < uL=0.56) in reverse must steer right >= +0.65 to swing nose left away from obstacle, got ${step.action.lx}`);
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
    // Stationary upper_hood_pullout / opt_a_pullout_creep MUST NOT starve wall-wedge reverse OR cancel reverse!
    const hostNose = createHost();
    hostNose.start(skillName, { durationSec: 10.0 });
    let noseRevTick = -1;
    let noseRevTicks = 0;
    for (let i = 0; i < 45; i++) {
      const step = hostNose.tick(makeObs({
        dt: 0.10,
        s1: "in_vehicle",
        modelVersion: "V3.3-FlowWarp-PhysRisk",
        egoSpeed: 0.31,
        motion: 0.04,
        engineRunning: true,
        upperHoodLCR: [0.25, 0.14, 0.68], // left hood closer -> must steer RIGHT >= +0.65!
        mlAct: { lx: 0, r2: 0.5, l2: 0, buttons: [] },
      }));
      if (step.action.tag === expectedRevTag) {
        if (noseRevTick < 0) noseRevTick = i;
        noseRevTicks++;
        assert.equal(step.action.l2, 0.85);
        assert.equal(step.action.r2, 0);
        assert.ok(step.action.lx <= -0.65, `${skillName}: closer left hood (uL=0.25 < uR=0.68) in reverse must steer left <= -0.65 to swing nose right away from obstacle, got ${step.action.lx}`);
      }
    }
    assert.ok(noseRevTick >= 14 && noseRevTick <= 16, `${skillName}: nose-pinned pullout must reverse at 1.5s, got tick ${noseRevTick}`);
    assert.ok(noseRevTicks >= 15, `${skillName}: stationary pullout must NOT cancel active 1.6s reverse, got ${noseRevTicks} ticks`);
  }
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
