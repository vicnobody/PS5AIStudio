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
  "qte_prompt_guard.js",
  "steal_car.js",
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
    doorLockpickQTE: true,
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
      assert.equal(sig.id, "lockpick_r_ring_v1");
      if (lockpickSweepTicks < 10) return 0.62; // weak -> coarse sweep
      if (lockpickSweepTicks < 20) return 0.72; // fine -> slow sweep
      return 0.88; // lock peak -> hold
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
  let sawR2Pulse = false;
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
      if (step.action.r2 > 0.3) sawR2Pulse = true;
    }
    if (step.done) {
      finalStep = step;
      break;
    }
  }

  assert.ok(sawHotwireTag, "expected pos:steal_k3_hotwire tag");
  assert.ok(sawR2Pulse, "expected r2 pulse during hotwire");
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
    mlAct: { lx: -0.44, ly: 0.11, r2: 0.91, l2: 0.37, buttons: ["r1"] },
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
    assert.deepEqual(Array.from(r.action.buttons), ["r1"]);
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
    matcher: () => {
      lockpickTicks++;
      return lockpickTicks >= 10 ? 0.90 : 0.65;
    },
  });

  host.start("steal_and_sell_car", {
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
        mlAct: { lx: 0, ly: 0.7, r2: 0, l2: 0, buttons: [] },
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

  assert.ok(seenTags.has("mission_approach_car"), "expected approach stage");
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
