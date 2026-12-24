#!/usr/bin/env node
/**
 * replay_telemetry_rules.mjs — Real-Telemetry Offline Replay & A/B Diff Harness
 * =============================================================================
 * Replays real recorded PS5 `telemetry.jsonl` files (from either `toggle_sample_harness.py`
 * or native Swift `V3LiveClipRecorder.swift`) through the EXACT `V3MinimalFSMHost.swift`
 * prelude + Slot 1 `static_guards.js` + any hot-reloadable Slot 2 JS skill stack.
 *
 * Compares Rule Toggle ON vs Rule Toggle OFF (`allOff: true`) on identical real sensor
 * observations in < 0.5s with zero PS5 wait time, reporting:
 *   - Tag breakdown (`pos:*`, `neg:*`, `neural_passthrough`)
 *   - Intervention count & rate (% of frames where JS rule modified raw V3 neural action)
 *   - Mean/Max action deltas (`|Δr2|`, `|Δl2|`, `|Δlx|`, button injections)
 *   - Static Guard K1–K5 trip counts & flags (`k3NeedsHotwire`, etc.)
 *
 * Usage:
 *   node config/fsm/replay_telemetry_rules.mjs
 *   node config/fsm/replay_telemetry_rules.mjs --entry opt_a_toggle_shield \
 *     --scripts rule_toggles.js,opt_a_toggle_shield.js \
 *     --telemetry world_model/v3_live_audit/clips_kept/20261224_172130_step3b_opt_a_toggle_shield_ON_pos/telemetry.jsonl
 */

import fs from "node:fs";
import path from "node:path";
import vm from "node:vm";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(__dirname, "../..");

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

function parseArgs(argv) {
  const args = {
    entry: "opt_a_toggle_shield",
    scripts: ["rule_toggles.js", "opt_a_toggle_shield.js"],
    telemetry: [],
    onCfg: {
      toggles: {
        crashCutBrake: true,
        upperHoodShield: true,
        phantomL2Filter: true,
        oodCaution: true,
        throttleFloor: true,
      },
      durationSec: 60.0,
    },
    offCfg: { allOff: true, durationSec: 60.0 },
    jsonOut: false,
  };

  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === "--entry" && argv[i + 1]) args.entry = argv[++i];
    else if (a === "--scripts" && argv[i + 1]) args.scripts = argv[++i].split(",").map((s) => s.trim()).filter(Boolean);
    else if (a === "--telemetry" && argv[i + 1]) args.telemetry.push(argv[++i]);
    else if (a === "--on-cfg" && argv[i + 1]) args.onCfg = JSON.parse(argv[++i]);
    else if (a === "--off-cfg" && argv[i + 1]) args.offCfg = JSON.parse(argv[++i]);
    else if (a === "--json") args.jsonOut = true;
    else if (a === "--help" || a === "-h") {
      console.log(
        "Usage: node config/fsm/replay_telemetry_rules.mjs [--entry <skill>] [--scripts s1.js,s2.js] " +
        "[--telemetry path/to/telemetry.jsonl ...] [--on-cfg JSON] [--off-cfg JSON] [--json]"
      );
      process.exit(0);
    }
  }
  return args;
}

function discoverDefaultTelemetry() {
  const roots = [
    path.join(REPO_ROOT, "world_model/v3_live_audit/clips_kept"),
    path.join(REPO_ROOT, "world_model/v3_live_audit/clips_native"),
  ];
  const found = [];
  for (const root of roots) {
    if (!fs.existsSync(root)) continue;
    for (const ent of fs.readdirSync(root, { withFileTypes: true })) {
      if (!ent.isDirectory()) continue;
      const candidate = path.join(root, ent.name, "telemetry.jsonl");
      if (fs.existsSync(candidate)) found.push(candidate);
    }
  }
  return found.sort();
}

function normalizeAction(act, fallbackTag = "") {
  if (!act || typeof act !== "object") return null;
  return {
    lx: Number.isFinite(Number(act.lx)) ? Number(act.lx) : 0,
    ly: Number.isFinite(Number(act.ly)) ? Number(act.ly) : 0,
    rx: Number.isFinite(Number(act.rx)) ? Number(act.rx) : 0,
    ry: Number.isFinite(Number(act.ry)) ? Number(act.ry) : 0,
    r2: Number.isFinite(Number(act.r2)) ? Number(act.r2) : 0,
    l2: Number.isFinite(Number(act.l2)) ? Number(act.l2) : 0,
    buttons: Array.isArray(act.buttons) ? act.buttons.map(String) : [],
    tag: act.tag !== undefined && act.tag !== null ? String(act.tag) : fallbackTag,
  };
}

function normalizeRow(raw, prevT, rowIndex, defaultDt) {
  const frameIdx = raw.frameIdx !== undefined
    ? Number(raw.frameIdx)
    : raw.frame !== undefined
      ? Number(raw.frame)
      : rowIndex;
  const t = Number(raw.tSec !== undefined ? raw.tSec : raw.t !== undefined ? raw.t : (prevT >= 0 ? prevT + defaultDt : 0));
  const dt = prevT >= 0 && t > prevT ? Math.min(Math.max(t - prevT, 1 / 120), 0.5) : defaultDt;
  const mlRaw = raw.mlAct && typeof raw.mlAct === "object"
    ? raw.mlAct
    : raw.rawAct && typeof raw.rawAct === "object"
      ? raw.rawAct
      : {};
  const mlAct = normalizeAction(mlRaw, "neural");
  const fsmAction = raw.fsmAction && typeof raw.fsmAction === "object"
    ? normalizeAction(raw.fsmAction, String(raw.fsmTag || ""))
    : null;
  const appliedAction = raw.appliedAction && typeof raw.appliedAction === "object"
    ? normalizeAction(raw.appliedAction, String(raw.fsmTag || ""))
    : null;
  const hood = Array.isArray(raw.upperHoodLCR) && raw.upperHoodLCR.length >= 3
    ? raw.upperHoodLCR.slice(0, 3).map((v) => (Number.isFinite(Number(v)) ? Number(v) : 0.85))
    : [0.85, 0.85, 0.85];
  const isNative =
    raw.frameIdx !== undefined ||
    raw.tSec !== undefined ||
    raw.appliedAction !== undefined ||
    raw.divergenceDetected !== undefined;
  const divergenceDetected = raw.divergenceDetected !== undefined
    ? Boolean(raw.divergenceDetected)
    : Boolean(raw.diverged);

  return {
    frameIdx,
    t,
    isNative,
    obs: {
      s1: String(raw.s1State || raw.s1 || "unknown"),
      motion: Number(raw.motionEma !== undefined ? raw.motionEma : raw.motion || 0),
      zDelta: Number(raw.zDelta !== undefined ? raw.zDelta : 1.0),
      dt,
      engineRunning: Boolean(raw.engineRunning),
      upperHoodLCR: hood,
      rawFrameDiff: Number(raw.rawFrameDiff || 0),
      actConf: raw.actConf !== undefined ? Number(raw.actConf) : 1.0,
      rawActConf: raw.rawActConf !== undefined ? Number(raw.rawActConf) : 1.0,
      oodConf: raw.oodConf !== undefined ? Number(raw.oodConf) : 1.0,
      rawNeuralRiskProb: Number(raw.rawNeuralRiskProb || 0),
      mlAct,
    },
    recorded: {
      fsmActive: Boolean(raw.fsmActive),
      fsmDryRun: Boolean(raw.fsmDryRun),
      fsmTag: String(raw.fsmTag || ""),
      fsmAction,
      appliedAction,
      divergenceDetected,
    },
    recordedMatchScore: Number(raw.lastMatchScore || 0),
  };
}

function resolveTelemetryPath(inputPath) {
  if (fs.existsSync(inputPath) && fs.statSync(inputPath).isDirectory()) {
    return path.join(inputPath, "telemetry.jsonl");
  }
  return inputPath;
}

function loadSiblingMeta(telemetryPath) {
  const metaPath = path.join(path.dirname(telemetryPath), "meta.json");
  if (!fs.existsSync(metaPath)) return null;
  try {
    return JSON.parse(fs.readFileSync(metaPath, "utf8"));
  } catch {
    return null;
  }
}

function loadTelemetryFile(filePath) {
  const resolvedPath = resolveTelemetryPath(filePath);
  const meta = loadSiblingMeta(resolvedPath);
  const metaFps = meta && Number(meta.fps) > 0 ? Number(meta.fps) : 0;
  const defaultDt = metaFps > 0 ? Math.min(Math.max(1 / metaFps, 1 / 120), 0.5) : 0.25;

  const lines = fs.readFileSync(resolvedPath, "utf8").split(/\r?\n/).filter((l) => l.trim().length > 0);
  const frames = [];
  let prevT = -1;
  for (let i = 0; i < lines.length; i++) {
    const raw = JSON.parse(lines[i]);
    const norm = normalizeRow(raw, prevT, i, defaultDt);
    prevT = norm.t;
    frames.push(norm);
  }
  return { resolvedPath, meta, frames };
}

function summarizeRecorded(frames, meta) {
  let isNative = false;
  let divergenceFrames = 0;
  let fsmActiveFrames = 0;
  let fsmDryRunFrames = 0;
  let fsmActionNonNullFrames = 0;
  let appliedActionFrames = 0;
  const tagCounts = {};
  const stateCounts = {};

  for (const f of frames) {
    if (f.isNative) isNative = true;
    const rec = f.recorded;
    if (rec.divergenceDetected) divergenceFrames++;
    if (rec.fsmActive) fsmActiveFrames++;
    if (rec.fsmDryRun) fsmDryRunFrames++;
    if (rec.fsmAction) fsmActionNonNullFrames++;
    if (rec.appliedAction) appliedActionFrames++;
    const tKey = rec.fsmTag || "(none)";
    tagCounts[tKey] = (tagCounts[tKey] || 0) + 1;
    const sKey = f.obs.s1 || "unknown";
    stateCounts[sKey] = (stateCounts[sKey] || 0) + 1;
  }

  return {
    schema: isNative ? "native_swift" : "legacy_harness",
    divergenceFrames,
    fsmActiveFrames,
    fsmDryRunFrames,
    fsmActionNonNullFrames,
    appliedActionFrames,
    tagCounts,
    stateCounts,
    meta: meta ? {
      ok: Boolean(meta.ok),
      clipPath: meta.clipPath || "",
      telemetryPath: meta.telemetryPath || "",
      frameCount: Number(meta.frameCount || 0),
      durationSec: Number(meta.durationSec || 0),
      fps: Number(meta.fps || 0),
      sampleMode: String(meta.sampleMode || ""),
      stepMode: Boolean(meta.stepMode),
      divergenceFrames: Number(meta.divergenceFrames || 0),
      stopReason: String(meta.stopReason || ""),
    } : null,
  };
}

function replayOnce(frames, scriptNames, entrySkill, entryCfg) {
  let currentMatchScore = 0;
  const sandbox = {
    console,
    Math,
    Number,
    String,
    Boolean,
    Object,
    Array,
    Error,
    __nativeMatch: () => currentMatchScore,
  };
  sandbox.globalThis = sandbox;
  const ctx = vm.createContext(sandbox);

  vm.runInContext(HOST_PRELUDE_JS, ctx, { filename: "host_prelude.js" });
  const guardsPath = path.join(__dirname, "static_guards.js");
  if (fs.existsSync(guardsPath)) {
    vm.runInContext(fs.readFileSync(guardsPath, "utf8"), ctx, { filename: "static_guards.js" });
  }
  for (const name of scriptNames) {
    const full = path.isAbsolute(name) ? name : path.join(__dirname, name);
    vm.runInContext(fs.readFileSync(full, "utf8"), ctx, { filename: path.basename(full) });
  }

  ctx.__start(entrySkill, entryCfg);

  const tagCounts = {};
  let guardStops = 0;
  let guardReasons = [];
  let k3Flags = 0;
  let intervenedFrames = 0;
  let sumDr2 = 0;
  let sumDl2 = 0;
  let sumDlx = 0;
  let maxDr2 = 0;
  let maxDl2 = 0;
  let btnFrames = 0;
  let completed = false;
  let lastResult = null;
  const perFrame = [];

  for (let i = 0; i < frames.length; i++) {
    const f = frames[i];
    currentMatchScore = f.recordedMatchScore;
    const res = ctx.__tick(f.obs);
    const a = res.action || {};
    const ml = f.obs.mlAct;
    const tag = String(a.tag || "");
    tagCounts[tag] = (tagCounts[tag] || 0) + 1;

    const dr2 = Math.abs((Number(a.r2) || 0) - ml.r2);
    const dl2 = Math.abs((Number(a.l2) || 0) - ml.l2);
    const dlx = Math.abs((Number(a.lx) || 0) - ml.lx);
    const dly = Math.abs((Number(a.ly) || 0) - ml.ly);
    const drx = Math.abs((Number(a.rx) || 0) - ml.rx);
    const dry = Math.abs((Number(a.ry) || 0) - ml.ry);
    const actBtns = Array.isArray(a.buttons) ? a.buttons.map(String).sort() : [];
    const mlBtns = Array.isArray(ml.buttons) ? ml.buttons.map(String).sort() : [];
    const hasBtns = actBtns.length > 0;
    const btnsChanged = JSON.stringify(actBtns) !== JSON.stringify(mlBtns);
    const changed =
      dr2 >= 0.05 ||
      dl2 >= 0.05 ||
      dlx >= 0.05 ||
      dly >= 0.05 ||
      drx >= 0.05 ||
      dry >= 0.05 ||
      btnsChanged ||
      tag.startsWith("pos:");
    if (changed) intervenedFrames++;
    if (hasBtns) btnFrames++;
    sumDr2 += dr2;
    sumDl2 += dl2;
    sumDlx += dlx;
    if (dr2 > maxDr2) maxDr2 = dr2;
    if (dl2 > maxDl2) maxDl2 = dl2;
    if (res.flags && res.flags.k3NeedsHotwire) k3Flags++;
    if (res.stop) {
      guardStops++;
      if (res.stopReason) guardReasons.push(res.stopReason);
    }
    if (res.done) {
      completed = true;
      lastResult = res.result;
    }
    perFrame.push({
      i: f.frameIdx,
      tag,
      r2: Number(a.r2) || 0,
      l2: Number(a.l2) || 0,
      lx: Number(a.lx) || 0,
      ly: Number(a.ly) || 0,
      rx: Number(a.rx) || 0,
      ry: Number(a.ry) || 0,
      buttons: actBtns,
    });
  }

  const n = Math.max(1, frames.length);
  return {
    frames: frames.length,
    intervenedFrames,
    interventionPct: Number(((intervenedFrames / n) * 100).toFixed(1)),
    buttonFrames: btnFrames,
    meanDeltaR2: Number((sumDr2 / n).toFixed(3)),
    meanDeltaL2: Number((sumDl2 / n).toFixed(3)),
    meanDeltaLx: Number((sumDlx / n).toFixed(3)),
    maxDeltaR2: Number(maxDr2.toFixed(3)),
    maxDeltaL2: Number(maxDl2.toFixed(3)),
    guardStops,
    guardReasons: Array.from(new Set(guardReasons)),
    k3Flags,
    completed,
    lastResult,
    tagCounts,
    perFrame,
  };
}

function compareOnOff(onRun, offRun) {
  let divergedBetweenOnAndOff = 0;
  const n = Math.min(onRun.perFrame.length, offRun.perFrame.length);
  for (let i = 0; i < n; i++) {
    const a = onRun.perFrame[i];
    const b = offRun.perFrame[i];
    const diff =
      Math.abs((a.r2 || 0) - (b.r2 || 0)) >= 0.05 ||
      Math.abs((a.l2 || 0) - (b.l2 || 0)) >= 0.05 ||
      Math.abs((a.lx || 0) - (b.lx || 0)) >= 0.05 ||
      Math.abs((a.ly || 0) - (b.ly || 0)) >= 0.05 ||
      Math.abs((a.rx || 0) - (b.rx || 0)) >= 0.05 ||
      Math.abs((a.ry || 0) - (b.ry || 0)) >= 0.05 ||
      JSON.stringify(a.buttons) !== JSON.stringify(b.buttons);
    if (diff) divergedBetweenOnAndOff++;
  }
  return {
    divergedFrames: divergedBetweenOnAndOff,
    divergedPct: Number(((divergedBetweenOnAndOff / Math.max(1, n)) * 100).toFixed(1)),
  };
}

function main() {
  const t0 = Date.now();
  const args = parseArgs(process.argv.slice(2));
  const files = args.telemetry.length > 0 ? args.telemetry : discoverDefaultTelemetry();

  if (files.length === 0) {
    console.error("No telemetry.jsonl files found.");
    process.exit(1);
  }

  const reports = [];
  let totalFrames = 0;
  let totalOnInterventions = 0;
  let totalOffInterventions = 0;
  let totalAbDivergences = 0;
  let totalGuardStops = 0;

  for (const file of files) {
    const { resolvedPath, meta, frames } = loadTelemetryFile(file);
    if (frames.length === 0) continue;
    const recordedSummary = summarizeRecorded(frames, meta);
    const onRun = replayOnce(frames, args.scripts, args.entry, args.onCfg);
    const offRun = replayOnce(frames, args.scripts, args.entry, args.offCfg);
    const ab = compareOnOff(onRun, offRun);

    totalFrames += frames.length;
    totalOnInterventions += onRun.intervenedFrames;
    totalOffInterventions += offRun.intervenedFrames;
    totalAbDivergences += ab.divergedFrames;
    totalGuardStops += onRun.guardStops;

    const clipName = path.basename(path.dirname(resolvedPath));
    const { perFrame: _a, ...onSummary } = onRun;
    const { perFrame: _b, ...offSummary } = offRun;
    reports.push({
      clip: clipName,
      file: path.relative(REPO_ROOT, resolvedPath),
      frames: frames.length,
      recorded: recordedSummary,
      on: onSummary,
      off: offSummary,
      abDiff: ab,
    });
  }

  const elapsedMs = Date.now() - t0;
  const output = {
    ok: true,
    entrySkill: args.entry,
    scripts: args.scripts,
    clipsReplayed: reports.length,
    totalFrames,
    totalOnInterventions,
    totalOffInterventions,
    totalAbDivergences,
    totalGuardStops,
    elapsedMs,
    clips: reports,
  };

  if (args.jsonOut) {
    console.log(JSON.stringify(output, null, 2));
    return;
  }

  console.log(`\n=== Real-Telemetry JS Rule Offline Replay (${args.entry}) ===`);
  console.log(`Scripts: ${args.scripts.join(", ")} | Clips: ${reports.length} | Frames: ${totalFrames} | Elapsed: ${elapsedMs}ms\n`);
  for (const r of reports) {
    const onTags = Object.entries(r.on.tagCounts).map(([k, v]) => `${k}:${v}`).join(", ");
    const offTags = Object.entries(r.off.tagCounts).map(([k, v]) => `${k}:${v}`).join(", ");
    console.log(`• ${r.clip} (${r.frames} frames, schema=${r.recorded.schema}, recDiv=${r.recorded.divergenceFrames})`);
    console.log(`    ON  : intervened=${r.on.intervenedFrames}/${r.frames} (${r.on.interventionPct}%) Δr2=${r.on.meanDeltaR2} Δl2=${r.on.meanDeltaL2} guards=${r.on.guardStops} | tags=[${onTags}]`);
    console.log(`    OFF : intervened=${r.off.intervenedFrames}/${r.frames} (${r.off.interventionPct}%) Δr2=${r.off.meanDeltaR2} Δl2=${r.off.meanDeltaL2} guards=${r.off.guardStops} | tags=[${offTags}]`);
    console.log(`    A/B : actionDiverged=${r.abDiff.divergedFrames}/${r.frames} (${r.abDiff.divergedPct}%)`);
  }
  console.log(`\nSummary: ON intervened ${totalOnInterventions}/${totalFrames} frames vs OFF ${totalOffInterventions}/${totalFrames} frames | A/B action divergence: ${totalAbDivergences}/${totalFrames} | Guard stops: ${totalGuardStops} | Time: ${elapsedMs}ms`);
}

main();
