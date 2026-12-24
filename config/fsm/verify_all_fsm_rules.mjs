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
    matcher: () => {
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
      if (step.action.r2 > 0.3) sawR2DuringHotwire = true;
      if (hotwireTicks >= 84) {
        engineStarted = true;
      }
    }
  }

  assert.ok(circlePressed > 20 && circleReleased > 15, `expected fast circle oscillation, got pressed=${circlePressed} released=${circleReleased}`);
  assert.ok(circleTransitions >= 8, `expected >=8 distinct circle pulses in 1.4s, got ${circleTransitions}`);
  assert.ok(sawR2DuringHotwire, "expected r2 ignition interleaved with circle mash");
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
      assert.equal(step.action.rx, 0.72);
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
  // 1) Solo bailout during normal cruise (r2=0.75) -> strips triangle, preserves r1, tags pos:block_bailout
  const hostOn = createHost();
  hostOn.start("opt_a_toggle_shield", { durationSec: 5.0 });
  const rSolo = hostOn.tick(makeObs({
    s1: "in_vehicle",
    motion: 6.0,
    upperHoodLCR: [0.70, 0.80, 0.78],
    mlAct: { lx: 0.05, r2: 0.75, l2: 0.0, buttons: ["triangle", "r1"] },
  }));
  assert.equal(rSolo.action.tag, "pos:block_bailout");
  assert.deepEqual(Array.from(rSolo.action.buttons), ["r1"]);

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

test("V3.3 opt_a_driving_shield & opt_a_toggle_shield: R2>0.5 && egoSpeed<0.05 for 2.0s triggers 1.6s reverse+steer with 1.2s cooldown", () => {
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
        motion: 5.5, // High noisy pixel-motion (e.g. tire smoke/rain) must NOT block V3.3 egoSpeed stuck detection!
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

test("Zero TriLeak: opt_a_driving_shield strips triangle whenever driveGate > 0 (blockExitTriangle: true default), preserves on_foot", () => {
  const host = createHost();
  host.start("opt_a_driving_shield", {});

  // 1) On foot before ever entering vehicle -> driveGate == 0 -> triangle preserved!
  const rFoot = host.tick(makeObs({
    s1: "on_foot",
    motion: 0.5,
    mlAct: { lx: 0.0, r2: 0.0, l2: 0.0, buttons: ["triangle"] },
  }));
  assert.deepEqual(Array.from(rFoot.action.buttons), ["triangle"], "on_foot must preserve triangle to enter car");

  // 2) In vehicle normal drive -> triangle stripped, other buttons preserved
  const rDrive = host.tick(makeObs({
    s1: "in_vehicle",
    motion: 6.0,
    upperHoodLCR: [0.80, 0.85, 0.80],
    mlAct: { lx: 0.1, r2: 0.75, l2: 0.0, buttons: ["triangle", "r1"] },
  }));
  assert.deepEqual(Array.from(rDrive.action.buttons), ["r1"], "in_vehicle must strip triangle while keeping r1");
  assert.equal(rDrive.action.tag, "opt_a_block_bailout");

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
