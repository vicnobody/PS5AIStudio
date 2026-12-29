#!/usr/bin/env node
/**
 * PS5AIStudio Step 2 — Lightning-Fast Closed-Loop 3D-Scanned Parking Lot, Fenced Driveway & Multi-Story Garage Simulator
 *
 * Tests `config/fsm/unified_lattice_mpc.js` (plus `bev_topo_planner.js` / `bev_safety_cbf.js` when present)
 * and `mouse_maze_escape.js` (on foot) under REAL unmodified `static_guards.js` inside a genuine kinematic
 * bicycle-model vehicle (`L = 2.7m`, footprint `4.5m x 2.0m`, steering lag, GTA VI brake/reverse L2, exact OBB
 * collision) perceiving live rotated `112x64` BEV V3.6/V3.8a grids (`[-12..+32m] x [+-12m]`), live `overheadCells`,
 * `corridorBright9` sunlit ramp cues, `enc=49` white parking stripes, and live `walkedFlat` (`enc=48`) trail stamping.
 *
 * Modes:
 *   - Suite A (Default, 160 episodes across W1..W7 driving [140] + W6/W7 on-foot [20] + W1 on-foot + unit tests):
 *       node world_model/v3_live_audit/sim_closed_loop_3d_parking.mjs
 *   - Targeted world filter (e.g. W6 or W7 while developing `FSM v230`):
 *       node world_model/v3_live_audit/sim_closed_loop_3d_parking.mjs --world W6
 *       node world_model/v3_live_audit/sim_closed_loop_3d_parking.mjs --world W7 --verbose
 *   - Suite B (Real BEV V3.6 `112x64` / V3.5b `96x64` Scan Map Loader, 100 randomized poses):
 *       node world_model/v3_live_audit/sim_closed_loop_3d_parking.mjs --grid <path/to/bev_grids.jsonl> [--episodes 100]
 *
 * Zero external dependencies.
 */

import fs from "node:fs";
import path from "node:path";
import { performance } from "node:perf_hooks";
import { fileURLToPath } from "node:url";

const __filename = fileURLToPath(import.meta.url);
const REPO_ROOT = path.resolve(path.dirname(__filename), "..", "..");
const FSM_DIR = path.join(REPO_ROOT, "config", "fsm");

// ============================================================================
// Deterministic PRNG (Mulberry32) so benchmarks are 100% reproducible
// ============================================================================
function makeRng(seed) {
  let s = seed >>> 0;
  return function () {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function clamp(v, lo, hi) {
  return v < lo ? lo : (v > hi ? hi : v);
}
function wrapAngle(a) {
  while (a > Math.PI) a -= 2 * Math.PI;
  while (a < -Math.PI) a += 2 * Math.PI;
  return a;
}

// ============================================================================
// Sandbox Loader (REAL static_guards.js + optional bev_topo_planner.js / bev_safety_cbf.js + MPC + mouse_maze)
// ============================================================================
function createSimSandbox() {
  const skills = new Map();
  // Execute inside same V8 realm (matching Swift's single JSContext) so TypedArray lookups run at true
  // native speed (~0.10-0.30 ms/tick) while running REAL unmodified `config/fsm/static_guards.js` on every tick!
  const ovPath = path.join(FSM_DIR, "fsm_node_overrides.json");
  if (fs.existsSync(ovPath)) {
    globalThis.__FSM_OVERRIDES__ = JSON.parse(fs.readFileSync(ovPath, "utf8"));
  }
  globalThis.registerSkill = function (name, fn) { skills.set(name, fn); };
  (new Function(fs.readFileSync(path.join(FSM_DIR, "static_guards.js"), "utf8")))();
  if (typeof globalThis.checkStaticGuards !== "function") {
    throw new Error("static_guards.js failed to export checkStaticGuards");
  }
  globalThis.resetStaticGuards();

  // Auto-load FSM v230 modules when present (in manifest dependency order!)
  const topoPath = path.join(FSM_DIR, "bev_topo_planner.js");
  const hasTopoFile = fs.existsSync(topoPath);
  if (hasTopoFile) {
    (new Function(fs.readFileSync(topoPath, "utf8")))();
  }
  const cbfPath = path.join(FSM_DIR, "bev_safety_cbf.js");
  const hasCbfFile = fs.existsSync(cbfPath);
  if (hasCbfFile) {
    (new Function(fs.readFileSync(cbfPath, "utf8")))();
  }

  (new Function(fs.readFileSync(path.join(FSM_DIR, "unified_lattice_mpc.js"), "utf8")))();
  (new Function(fs.readFileSync(path.join(FSM_DIR, "mouse_maze_escape.js"), "utf8")))();

  const topoExport = globalThis.__FSM_BEV_TOPO__ || globalThis.__FSM_TOPO_PLANNER__ || null;
  return {
    sandbox: globalThis,
    skills,
    MPC: globalThis.__FSM_LATTICE_MPC__,
    MM: globalThis.__FSM_MOUSE_MAZE__,
    TOPO: topoExport,
    hasTopoFile,
    hasCbfFile,
  };
}

// ============================================================================
// Fast 2D Metric World Raster (`0.25m` cell resolution) + BEV V3.6/V3.8a (`112x64`) Sensor
// ============================================================================
// Precomputed BEV V3.6 `112x64` local cell centers (exact match to Swift BEV V3.6/V3.8a!)
const BEV_H = 112;
const BEV_W = 64;
const BEV_ROW_FWD = new Float32Array(BEV_H);
const BEV_COL_LAT = new Float32Array(BEV_W);
for (let r = 0; r < 48; r++) BEV_ROW_FWD[r] = 32.0 - (r + 0.5) * 0.50;
for (let r = 0; r < 48; r++) BEV_ROW_FWD[48 + r] = 8.0 - (r + 0.5) * 0.25;
for (let r = 0; r < 16; r++) BEV_ROW_FWD[96 + r] = -4.0 - (r + 0.5) * 0.50;
for (let c = 0; c < 8; c++) BEV_COL_LAT[c] = -12.0 + (c + 0.5) * 0.75;
for (let c = 0; c < 48; c++) BEV_COL_LAT[8 + c] = -6.0 + (c + 0.5) * 0.25;
for (let c = 0; c < 8; c++) BEV_COL_LAT[56 + c] = 6.0 + (c + 0.5) * 0.75;

const FWD_ARC_DEGS = [-48, -32, -16, 0, 16, 32, 48];
const FWD_VEHICLE_KAPPAS = [-0.26, -0.17, -0.085, 0.0, 0.085, 0.17, 0.26];
const REV_VEHICLE_KAPPAS = [-0.18, 0.0, 0.18];
const BRIGHT9_DEGS = [-48, -36, -24, -12, 0, 12, 24, 36, 48];
const DEG2RAD = Math.PI / 180.0;

class WorldMap2D {
  constructor(minX, maxX, minY, maxY, resM = 0.25) {
    this.minX = minX;
    this.minY = minY;
    this.maxX = maxX;
    this.maxY = maxY;
    this.resM = resM;
    this.invRes = 1.0 / resM;
    this.w = Math.ceil((maxX - minX) / resM);
    this.h = Math.ceil((maxY - minY) / resM);
    this.cells = new Uint8Array(this.w * this.h);
    // Fill default drivable asphalt (`25`)
    this.cells.fill(25);
  }
  clone() {
    const copy = new WorldMap2D(this.minX, this.maxX, this.minY, this.maxY, this.resM);
    copy.cells.set(this.cells);
    return copy;
  }
  setRect(x0, y0, x1, y1, code) {
    const ix0 = Math.max(0, Math.floor((Math.min(x0, x1) - this.minX) * this.invRes));
    const ix1 = Math.min(this.w - 1, Math.floor((Math.max(x0, x1) - this.minX) * this.invRes));
    const iy0 = Math.max(0, Math.floor((Math.min(y0, y1) - this.minY) * this.invRes));
    const iy1 = Math.min(this.h - 1, Math.floor((Math.max(y0, y1) - this.minY) * this.invRes));
    for (let iy = iy0; iy <= iy1; iy++) {
      const row = iy * this.w;
      for (let ix = ix0; ix <= ix1; ix++) this.cells[row + ix] = code;
    }
  }
  setCircle(cx, cy, r, code) {
    const ix0 = Math.max(0, Math.floor((cx - r - this.minX) * this.invRes));
    const ix1 = Math.min(this.w - 1, Math.floor((cx + r - this.minX) * this.invRes));
    const iy0 = Math.max(0, Math.floor((cy - r - this.minY) * this.invRes));
    const iy1 = Math.min(this.h - 1, Math.floor((cy + r - this.minY) * this.invRes));
    const r2 = r * r;
    for (let iy = iy0; iy <= iy1; iy++) {
      const wy = this.minY + (iy + 0.5) * this.resM;
      const dy2 = (wy - cy) * (wy - cy);
      const row = iy * this.w;
      for (let ix = ix0; ix <= ix1; ix++) {
        const wx = this.minX + (ix + 0.5) * this.resM;
        if ((wx - cx) * (wx - cx) + dy2 <= r2) this.cells[row + ix] = code;
      }
    }
  }
  // Rasterize a curved concrete wall/drum in `[rMin, rMax]` for `x >= minArcX` (e.g. 180° spiral ramp!)
  setAnnulusHalfRight(cx, cy, rMin, rMax, code) {
    const ix0 = Math.max(0, Math.floor((cx - this.minX) * this.invRes));
    const ix1 = Math.min(this.w - 1, Math.floor((cx + rMax - this.minX) * this.invRes));
    const iy0 = Math.max(0, Math.floor((cy - rMax - this.minY) * this.invRes));
    const iy1 = Math.min(this.h - 1, Math.floor((cy + rMax - this.minY) * this.invRes));
    const rMin2 = rMin * rMin;
    const rMax2 = rMax * rMax;
    for (let iy = iy0; iy <= iy1; iy++) {
      const wy = this.minY + (iy + 0.5) * this.resM;
      const dy = wy - cy;
      const row = iy * this.w;
      for (let ix = ix0; ix <= ix1; ix++) {
        const wx = this.minX + (ix + 0.5) * this.resM;
        if (wx < cx) continue;
        const d2 = (wx - cx) * (wx - cx) + dy * dy;
        if (d2 >= rMin2 && d2 <= rMax2) this.cells[row + ix] = code;
      }
    }
  }
  // Stamp `walkedFlat` (`enc = 48`) on drivable ground (`< 48`) without overwriting obstacles (`>= 50`) or stripes (`49`)
  stampWalkedDisk(cx, cy, r = 0.65) {
    const ix0 = Math.max(0, Math.floor((cx - r - this.minX) * this.invRes));
    const ix1 = Math.min(this.w - 1, Math.floor((cx + r - this.minX) * this.invRes));
    const iy0 = Math.max(0, Math.floor((cy - r - this.minY) * this.invRes));
    const iy1 = Math.min(this.h - 1, Math.floor((cy + r - this.minY) * this.invRes));
    const r2 = r * r;
    for (let iy = iy0; iy <= iy1; iy++) {
      const wy = this.minY + (iy + 0.5) * this.resM;
      const dy2 = (wy - cy) * (wy - cy);
      const row = iy * this.w;
      for (let ix = ix0; ix <= ix1; ix++) {
        const wx = this.minX + (ix + 0.5) * this.resM;
        if ((wx - cx) * (wx - cx) + dy2 <= r2) {
          const cur = this.cells[row + ix];
          if (cur < 48) this.cells[row + ix] = 48;
        }
      }
    }
  }
  // Stamp a continuous `walkedFlat` (`enc = 48`) breadcrumb polyline (used for dead-end garage trail seeding!)
  stampWalkedLine(x0, y0, x1, y1, r = 0.70) {
    const dist = Math.hypot(x1 - x0, y1 - y0);
    const steps = Math.max(1, Math.ceil(dist / 0.35));
    for (let i = 0; i <= steps; i++) {
      const t = i / steps;
      this.stampWalkedDisk(x0 + (x1 - x0) * t, y0 + (y1 - y0) * t, r);
    }
  }
  sample(wx, wy) {
    const ix = Math.floor((wx - this.minX) * this.invRes);
    const iy = Math.floor((wy - this.minY) * this.invRes);
    if (ix < 0 || ix >= this.w || iy < 0 || iy >= this.h) return 0;
    return this.cells[iy * this.w + ix];
  }
  isBlocked(wx, wy) {
    const c = this.sample(wx, wy);
    return (c >= 50 && c <= 229) || c >= 245;
  }
  castRay(ox, oy, ang, maxDist = 24.0, stepM = 0.25) {
    const dx = Math.sin(ang), dy = Math.cos(ang);
    for (let d = stepM; d <= maxDist; d += stepM) {
      if (this.isBlocked(ox + dx * d, oy + dy * d)) return Math.max(0.0, d - stepM);
    }
    return maxDist;
  }
  // Exact Metal BEV V3.7/V3.8a swept vehicle OBB curved-arc clearance (matching V3MetalBEVOccupancySensor.swift!)
  sweepVehicleArcClearM(px, py, heading, kappa, dirSign, maxDistM, dynActors = []) {
    let x = px, y = py, h = heading;
    const stepM = 0.40;
    const maxSteps = Math.ceil(maxDistM / stepM);
    for (let s = 1; s <= maxSteps; s++) {
      const dist = s * stepM;
      h = wrapAngle(h + dirSign * kappa * stepM);
      x += Math.sin(h) * dirSign * stepM;
      y += Math.cos(h) * dirSign * stepM;
      // Check inflated 4.5m x 2.15m car OBB (exact bumper + width sweep!)
      if (this.checkCarCollision(x, y, h, dynActors)) {
        return Math.max(0.0, Number((dist - stepM).toFixed(2)));
      }
    }
    return maxDistM;
  }
  // Pedestrian swept ray clearance (`+-0.38m` shoulder width)
  sweepPedRayClearM(ox, oy, ang, maxDist = 24.0, stepM = 0.30) {
    const dx = Math.sin(ang), dy = Math.cos(ang);
    const nx = dy, ny = -dx;
    for (let d = 0.40; d <= maxDist; d += stepM) {
      const wx = ox + dx * d, wy = oy + dy * d;
      if (
        this.isBlocked(wx, wy) ||
        this.isBlocked(wx + nx * 0.38, wy + ny * 0.38) ||
        this.isBlocked(wx - nx * 0.38, wy - ny * 0.38)
      ) {
        return Math.max(0.0, Number((d - 0.40).toFixed(2)));
      }
    }
    return maxDist;
  }
  // Exact 4.5m x 2.0m oriented bounding box collision check (15 boundary & interior hull points!)
  checkCarCollision(px, py, heading, dynActors = []) {
    const sH = Math.sin(heading), cH = Math.cos(heading);
    const nX = cH, nY = -sH; // right normal
    const lPts = [-2.20, -1.10, 0.0, 1.10, 2.20];
    const wPts = [-0.95, 0.0, 0.95];
    for (let li = 0; li < lPts.length; li++) {
      const lp = lPts[li];
      for (let wi = 0; wi < wPts.length; wi++) {
        const wp = wPts[wi];
        const wx = px + sH * lp + nX * wp;
        const wy = py + cH * lp + nY * wp;
        if (this.isBlocked(wx, wy)) return true;
      }
    }
    for (let di = 0; di < dynActors.length; di++) {
      const d = dynActors[di];
      const dx = px - d.x, dy = py - d.y;
      if (Math.hypot(dx, dy) > 5.5) continue;
      const ds = Math.sin(d.heading), dc = Math.cos(d.heading);
      for (let li = 0; li < lPts.length; li += 2) {
        for (let wi = 0; wi < wPts.length; wi += 2) {
          const wx = px + sH * lPts[li] + nX * wPts[wi] - d.x;
          const wy = py + cH * lPts[li] + nY * wPts[wi] - d.y;
          const locFwd = wx * ds + wy * dc;
          const locLat = wx * dc - wy * ds;
          if (Math.abs(locFwd) <= d.halfL && Math.abs(locLat) <= d.halfW) return true;
        }
      }
    }
    return false;
  }

  // Render exact ego-centric BEV V3.6/V3.8a 112x64 grid + dynamic tracks + parallax + overhead + swept arc clearances
  renderBevV36(px, py, heading, dynActors = [], outGrid = new Uint8Array(BEV_H * BEV_W), sensorMeta = null, mode = "vehicle") {
    const sH = Math.sin(heading), cH = Math.cos(heading);
    const nX = cH, nY = -sH;
    const minX = this.minX, minY = this.minY, invRes = this.invRes, mw = this.w, mh = this.h, cells = this.cells;
    let parCells = 0;
    let parMin = 99.0;
    let staticCells = 0;
    for (let r = 0; r < BEV_H; r++) {
      const fwd = BEV_ROW_FWD[r];
      const baseX = px + sH * fwd - minX;
      const baseY = py + cH * fwd - minY;
      const rowOff = r * BEV_W;
      const checkPar = fwd > 0.5;
      const inNearStat = fwd >= -4.0 && fwd <= 16.0;
      for (let c = 0; c < BEV_W; c++) {
        const lat = BEV_COL_LAT[c];
        const ix = Math.floor((baseX + nX * lat) * invRes);
        const iy = Math.floor((baseY + nY * lat) * invRes);
        const code = (ix >= 0 && ix < mw && iy >= 0 && iy < mh) ? cells[iy * mw + ix] : 0;
        outGrid[rowOff + c] = code;
        if (inNearStat && ((code >= 50 && code <= 99) || (code >= 200 && code <= 229) || code >= 245)) {
          staticCells++;
        }
        if (checkPar && code >= 245 && lat >= -2.2 && lat <= 2.2) {
          parCells++;
          if (fwd < parMin) parMin = fwd;
        }
      }
    }

    // Dynamic traffic tracks
    const tracks = [];
    let minTtcSec = 99.0;
    for (let di = 0; di < dynActors.length; di++) {
      const d = dynActors[di];
      const rx = d.x - px, ry = d.y - py;
      const fwd = rx * sH + ry * cH;
      const lat = rx * nX + ry * nY;
      if (fwd < -12.0 || fwd > 32.0 || Math.abs(lat) > 12.0) continue;
      const vWx = Math.sin(d.heading) * d.v;
      const vWy = Math.cos(d.heading) * d.v;
      const vFwd = vWx * sH + vWy * cH;
      const vLat = vWx * nX + vWy * nY;
      tracks.push({ lat, fwd, vLat, vFwd, halfW: d.halfW, halfL: d.halfL });
      if (fwd > 1.5 && Math.abs(lat) < 3.0 && vFwd < -0.5) {
        const ttc = (fwd - 2.5) / Math.max(0.5, -vFwd);
        if (ttc > 0 && ttc < minTtcSec) minTtcSec = ttc;
      }
    }

    const overheadCells = sensorMeta && typeof sensorMeta.overheadCellsAt === "function"
      ? sensorMeta.overheadCellsAt(px, py)
      : 0;
    const isPed = mode === "pedestrian";

    // Compute physically faithful swept-corridor BEV summary clearances (exact match to Metal BEV V3.7/V3.8a!)
    const fwdArcClearM = new Array(7);
    let bestFwdClearM = 0.0;
    for (let i = 0; i < 7; i++) {
      const d = isPed
        ? this.sweepPedRayClearM(px, py, heading + FWD_ARC_DEGS[i] * DEG2RAD, 24.0, 0.30)
        : this.sweepVehicleArcClearM(px, py, heading, FWD_VEHICLE_KAPPAS[i], 1.0, 16.0, dynActors);
      fwdArcClearM[i] = d;
      if (d > bestFwdClearM) bestFwdClearM = d;
    }
    const revArcClearM = new Array(3);
    let bestRevClearM = 0.0;
    for (let i = 0; i < 3; i++) {
      const d = isPed
        ? this.sweepPedRayClearM(px, py, heading + Math.PI + (i - 1) * 24.0 * DEG2RAD, 8.0, 0.35)
        : this.sweepVehicleArcClearM(px, py, heading, REV_VEHICLE_KAPPAS[i], -1.0, 4.0, dynActors);
      revArcClearM[i] = d;
      if (d > bestRevClearM) bestRevClearM = d;
    }
    const leftClearM = isPed
      ? this.sweepPedRayClearM(px, py, heading - 75.0 * DEG2RAD, 16.0, 0.30)
      : Math.max(0.0, this.castRay(px, py, heading - 75.0 * DEG2RAD, 16.0, 0.30) - 1.05);
    const rightClearM = isPed
      ? this.sweepPedRayClearM(px, py, heading + 75.0 * DEG2RAD, 16.0, 0.30)
      : Math.max(0.0, this.castRay(px, py, heading + 75.0 * DEG2RAD, 16.0, 0.30) - 1.05);
    const cmdArcClearM = fwdArcClearM[3];

    return {
      grid: outGrid,
      gridH: BEV_H,
      gridW: BEV_W,
      bev3dVoxelActive: true,
      tracks,
      parallaxCells: parCells,
      parallaxFrontMinM: parMin,
      minTtcSec,
      staticCells,
      overheadCells,
      fwdArcClearM,
      revArcClearM,
      bestFwdClearM,
      bestRevClearM,
      leftClearM,
      rightClearM,
      cmdArcClearM,
      cmdArcBlocked: cmdArcClearM < 2.0,
      frontStaticMax: cmdArcClearM < 1.2 ? 0.85 : (cmdArcClearM < 2.5 ? 0.45 : 0.12),
      pitchDeg: 0.0,
    };
  }
}

// Compute 9-bin forward brightness cue (`corridorBright9`) pointing toward a sunlit exit portal or open outdoor street
function computeSimCorridorBright9(map, px, py, heading, lightTarget, indoorFactor) {
  const out = new Array(9);
  const baseDark = indoorFactor > 0.5 ? 0.18 : 0.55;
  const targetAng = lightTarget ? Math.atan2(lightTarget.x - px, lightTarget.y - py) : heading;
  for (let i = 0; i < 9; i++) {
    const rayAng = heading + BRIGHT9_DEGS[i] * DEG2RAD;
    const clearM = map.castRay(px, py, rayAng, 22.0, 0.5);
    const angDiff = Math.abs(wrapAngle(rayAng - targetAng));
    const dirBoost = Math.max(0.0, Math.cos(Math.min(Math.PI * 0.5, angDiff * 1.35)));
    const openBoost = clamp(clearM / 20.0, 0.0, 1.0);
    // Bright sunlit portal glow when looking toward ramp exit/street, dim toward dark walls
    const val = baseDark + (indoorFactor > 0.5 ? 0.68 * dirBoost * (0.35 + 0.65 * openBoost) : 0.35 * openBoost);
    out[i] = Number(clamp(val, 0.08, 0.98).toFixed(3));
  }
  return out;
}

// Spawn clearance helpers (prevent unfair t=0 clipping of parked SUVs, pillars, or curbs!)
function isDrivingSpawnClear(map, x, y, heading, marginM = 0.35) {
  if (map.checkCarCollision(x, y, heading, [])) return false;
  if (marginM <= 0) return true;
  const sH = Math.sin(heading), cH = Math.cos(heading);
  const nX = cH, nY = -sH;
  return (
    !map.checkCarCollision(x + sH * marginM, y + cH * marginM, heading, []) &&
    !map.checkCarCollision(x - sH * marginM, y - cH * marginM, heading, []) &&
    !map.checkCarCollision(x + nX * marginM, y + nY * marginM, heading, []) &&
    !map.checkCarCollision(x - nX * marginM, y - nY * marginM, heading, [])
  );
}
function isPedSpawnClear(map, x, y, halfBoxM = 0.50) {
  return (
    !map.isBlocked(x, y) &&
    !map.isBlocked(x + halfBoxM, y) && !map.isBlocked(x - halfBoxM, y) &&
    !map.isBlocked(x, y + halfBoxM) && !map.isBlocked(x, y - halfBoxM) &&
    !map.isBlocked(x + halfBoxM, y + halfBoxM) && !map.isBlocked(x - halfBoxM, y - halfBoxM) &&
    !map.isBlocked(x + halfBoxM, y - halfBoxM) && !map.isBlocked(x - halfBoxM, y + halfBoxM)
  );
}

// ============================================================================
// Suite A: 7 Challenging Procedural Worlds
//   W1..W5: Legacy Baseline Suite (100 driving eps)
//   W6: Fenced Surface Lot w/ Single Narrow 4.5m Off-Axis Driveway Exit (RAW global GPS bearing ONLY!)
//   W7: Multi-Story Concrete Spiral Parking Garage (7m pillars, overheadCells=240, walkedFlat=48, 180° ramp!)
// ============================================================================
function buildSuiteAWorlds() {
  const worlds = [];

  // World 1: Tight 1-Exit Parking Lot (`28m x 24m` concrete walls, parked SUVs, pillars, ONE 5.6m East exit!)
  {
    const m = new WorldMap2D(-16, 26, -16, 16, 0.25);
    m.setRect(-14, 11.5, 14, 12.5, 80);   // North concrete wall
    m.setRect(-14, -12.5, 14, -11.5, 80); // South concrete wall
    m.setRect(-14.5, -12, -13.5, 12, 80); // West concrete wall
    m.setRect(13.5, -12, 14.5, -2.8, 80); // East wall lower
    m.setRect(13.5, 2.8, 14.5, 12, 80);   // East wall upper (5.6m exit gate at y in [-2.8, +2.8]!)
    m.setRect(-6.5, 4.5, -2.0, 6.8, 80);  // Parked SUV #1
    m.setRect(3.0, 5.5, 7.5, 7.8, 80);    // Parked SUV #2
    m.setRect(-5.0, -7.8, -0.5, -5.5, 80);// Parked SUV #3
    m.setCircle(2.5, -5.5, 0.85, 80);     // Concrete pillar #1
    m.setCircle(-8.5, 0.0, 0.85, 80);     // Concrete pillar #2
    worlds.push({
      id: "W1_tight_1exit_parking_lot",
      tier: "legacy",
      map: m,
      waypoints: [{ x: 10.5, y: 0.0 }, { x: 19.5, y: 0.0 }],
      goal: { x: 19.5, y: 0.0, r: 3.2 },
      sampleStart(rng) {
        for (let tries = 0; tries < 60; tries++) {
          const x = -5.5 + rng() * 9.0;
          const y = -2.2 + rng() * 4.4;
          const heading = (Math.PI / 2) + (rng() - 0.5) * 0.9;
          if (isDrivingSpawnClear(m, x, y, heading, 0.35)) {
            return { x, y, heading, v: 0.0 };
          }
        }
        return { x: -1.0, y: 0.0, heading: Math.PI / 2, v: 0.0 };
      },
      spawnDyn: () => [],
      maxSec: 24.0,
    });
  }

  // World 2: 90° Narrow Concrete Alley Turn (`6.4m` wide alley + protruding dumpster -> 90° right turn!)
  {
    const m = new WorldMap2D(-8, 30, -8, 28, 0.25);
    m.setRect(-4.0, -4.0, -3.0, 22.0, 80);
    m.setRect(3.2, -4.0, 4.2, 13.5, 80);
    m.setRect(-4.0, 21.0, 28.0, 22.0, 80);
    m.setRect(3.2, 12.8, 28.0, 13.8, 80);
    m.setRect(-3.0, 6.0, -1.6, 8.2, 80);
    worlds.push({
      id: "W2_90deg_narrow_alley",
      tier: "legacy",
      map: m,
      waypoints: [{ x: 0.6, y: 15.8 }, { x: 19.0, y: 17.4 }],
      goal: { x: 19.0, y: 17.4, r: 3.2 },
      sampleStart(rng) {
        return {
          x: -0.3 + rng() * 1.4,
          y: 0.0 + rng() * 2.5,
          heading: (rng() - 0.5) * 0.28,
          v: 2.0 + rng() * 3.0,
        };
      },
      spawnDyn: () => [],
      maxSec: 20.0,
    });
  }

  // World 3: Oncoming & Crossing Traffic Intersection (3 live moving dynamic traffic cars in `bev.tracks`!)
  {
    const m = new WorldMap2D(-22, 22, -6, 46, 0.25);
    m.setRect(-20, -4, -5.5, 13.0, 80);
    m.setRect(5.5, -4, 20, 13.0, 80);
    m.setRect(-20, 23.5, -5.5, 44.0, 80);
    m.setRect(5.5, 23.5, 20, 44.0, 80);
    worlds.push({
      id: "W3_traffic_intersection",
      tier: "legacy",
      map: m,
      waypoints: [{ x: 1.5, y: 36.0 }],
      goal: { x: 1.5, y: 36.0, r: 3.5 },
      sampleStart(rng) {
        return {
          x: 0.8 + rng() * 1.6,
          y: 0.0 + rng() * 3.0,
          heading: (rng() - 0.5) * 0.16,
          v: 5.0 + rng() * 3.5,
        };
      },
      spawnDyn(rng) {
        return [
          { x: -2.4, y: 32.0 + rng() * 6.0, heading: Math.PI, v: 6.5, halfL: 2.2, halfW: 1.0 },
          { x: -13.0 - rng() * 4.0, y: 16.5, heading: Math.PI / 2, v: 5.5, halfL: 2.2, halfW: 1.0 },
          { x: 14.0 + rng() * 4.0, y: 20.5, heading: -Math.PI / 2, v: 5.0, halfL: 2.2, halfW: 1.0 },
        ];
      },
      maxSec: 18.0,
    });
  }

  // World 4: Chain-Link Fence S-Chicane (`u8=250` parallax fences!)
  {
    const m = new WorldMap2D(-14, 14, -6, 46, 0.25);
    m.setRect(-9.5, -4, -8.5, 44, 250);
    m.setRect(8.5, -4, 9.5, 44, 250);
    m.setRect(-0.5, 11.5, 8.5, 13.0, 250);
    m.setRect(-8.5, 24.5, 0.5, 26.0, 250);
    worlds.push({
      id: "W4_fence_s_chicane",
      tier: "legacy",
      map: m,
      waypoints: [{ x: -4.2, y: 12.2 }, { x: 4.2, y: 25.2 }, { x: 0.0, y: 38.0 }],
      goal: { x: 0.0, y: 38.0, r: 3.5 },
      sampleStart(rng) {
        return {
          x: -1.5 + rng() * 3.0,
          y: 0.0 + rng() * 2.5,
          heading: (rng() - 0.5) * 0.20,
          v: 3.5 + rng() * 3.0,
        };
      },
      spawnDyn: () => [],
      maxSec: 20.0,
    });
  }

  // World 5: Boxed-In Dead-End Parking Bay (starts 1.6m from front wall -> MUST gentle-reverse <= 0.42 & 3-point exit!)
  {
    const m = new WorldMap2D(-12, 20, -18, 12, 0.25);
    m.setRect(-4.0, 6.2, 4.0, 7.2, 80);
    m.setRect(-4.5, -2.0, -3.5, 7.0, 80);
    m.setRect(3.5, -2.0, 4.5, 7.0, 80);
    m.setRect(-10.0, -13.0, 18.0, -12.0, 80);
    worlds.push({
      id: "W5_deadend_3point_reverse",
      tier: "legacy",
      map: m,
      waypoints: [{ x: 10.5, y: -6.5 }],
      goal: { x: 10.5, y: -6.5, r: 3.5 },
      sampleStart(rng) {
        return {
          x: -0.5 + rng() * 1.0,
          y: 2.0 + rng() * 0.35,
          heading: (rng() - 0.5) * 0.14,
          v: 0.0,
        };
      },
      spawnDyn: () => [],
      maxSec: 22.0,
    });
  }

  // ==========================================================================
  // World 6: Fenced Surface Parking Lot w/ Single 4.5m Off-Axis Driveway Exit
  //   - Exact Slot 6 / E291 c08 / E294 c07-c09 topology (`30m x 24m` lot!)
  //   - Continuous chain-link perimeter fence (`u8=70` / `u8=250` parallax!)
  //   - Painted white parking stall stripes (`u8=49`, non-obstacle drivable!) + parked SUVs (`u8=80`)
  //   - ONE narrow `4.5m` off-axis driveway gap at `x in [+7.75, +12.25], y = +12.0`
  //   - ZERO `world.waypoints` crutch: ONLY raw global GPS bearing `(goal.x, goal.y)` across the fence!
  // ==========================================================================
  {
    const m = new WorldMap2D(-18, 22, -16, 26, 0.25);
    // White painted parking stall stripes (`u8=49`, 0-penalty drivable — verifies enc==49 non-obstacle!)
    for (let sx = -13.5; sx <= 13.5; sx += 3.0) {
      m.setRect(sx - 0.12, -11.4, sx + 0.12, -7.2, 49);
    }
    for (let sx = -10.5; sx <= 3.5; sx += 3.5) {
      m.setRect(sx - 0.12, -1.6, sx + 0.12, 1.0, 49);
    }
    m.setRect(-14.0, -7.2, 14.0, -6.95, 49); // South stall baseline stripe
    m.setRect(-10.5, 0.85, 3.5, 1.10, 49);   // Center island stripe

    // Continuous perimeter chain-link fence (`u8=70` side/back, `u8=250` street-facing parallax!)
    m.setRect(-15.5, -12.5, -14.75, 12.5, 70);  // West fence
    m.setRect(14.75, -12.5, 15.5, 12.5, 70);    // East fence
    m.setRect(-15.5, -12.5, 15.5, -11.75, 70);  // South fence
    m.setRect(-15.5, 11.75, 7.75, 12.5, 250);   // North chain-link fence LEFT of 4.5m driveway
    m.setRect(12.25, 11.75, 15.5, 12.5, 250);   // North chain-link fence RIGHT of 4.5m driveway
    // Far North curb wall across exterior street (`y in [12.5, 22.5]` = open street!)
    m.setRect(-18.0, 22.5, 22.0, 23.5, 80);

    // Parked SUVs in stalls (leaving >= 5.5m driving aisles & wide 9.8m North cross-apron!)
    m.setRect(-12.5, -11.3, -10.3, -7.1, 80);   // South parked SUV #1
    m.setRect(-6.5, -11.3, -4.3, -7.1, 80);     // South parked SUV #2
    m.setRect(0.5, -11.3, 2.7, -7.1, 80);       // South parked SUV #3
    m.setRect(-9.8, -1.5, -5.3, 0.7, 80);       // Center parked SUV #4 (horizontal)
    m.setRect(-1.8, -1.5, 2.7, 0.7, 80);        // Center parked SUV #5 (horizontal)

    const sensorMeta = {
      overheadCellsAt: () => 0,
      skyFracAt: () => 0.36,
      roadFracAt: (px, py) => (py >= 12.8 ? 0.45 : 0.05),
      isIndoorsAt: () => false,
      lightTargetAt: () => ({ x: 10.0, y: 18.0 }),
    };

    worlds.push({
      id: "W6_fenced_lot_driveway_exit",
      tier: "v230_topo",
      rawGoalBearingOnly: true,
      stampWalkedTrail: true,
      map: m,
      sensorMeta,
      waypoints: null, // STRICTLY ZERO intermediate waypoints — raw global GPS bearing across fence ONLY!
      goal: { x: -2.0, y: 18.0, r: 4.0 },
      sampleStart(rng, idx = 0) {
        // Mix North-aisle starts facing straight into the fence + West/South starts offset 10..20m from the 4.5m gap,
        // strictly collision-free with >= 0.35m perimeter clearance so t=0 never clips parked SUVs!
        for (let tries = 0; tries < 80; tries++) {
          let x, y, heading;
          if ((idx + tries) % 3 === 0) {
            x = -11.0 + rng() * 9.0;
            y = -5.0 + rng() * 1.6;
            heading = (rng() - 0.5) * 1.2;
          } else {
            x = -10.5 + rng() * 11.5;
            y = 3.4 + rng() * 4.4;
            heading = (rng() - 0.5) * 1.0; // Roughly North -> GPS points straight through chain-link fence!
          }
          if (isDrivingSpawnClear(m, x, y, heading, 0.35)) {
            return { x, y, heading, v: 0.0 };
          }
        }
        return { x: -4.0, y: 5.5, heading: 0.0, v: 0.0 };
      },
      sampleOnFootStart(rng, idx = 0) {
        for (let tries = 0; tries < 80; tries++) {
          let x, y, heading;
          if ((idx + tries) % 2 === 0) {
            x = -10.5 + rng() * 11.0;
            y = 4.0 + rng() * 5.2;
            heading = (rng() - 0.5) * 1.0;
          } else {
            x = -11.0 + rng() * 13.0;
            y = -5.2 + rng() * 2.2;
            heading = (rng() - 0.5) * 1.8;
          }
          if (isPedSpawnClear(m, x, y, 0.50)) {
            return { x, y, heading };
          }
        }
        return { x: -4.0, y: 5.5, heading: 0.0 };
      },
      isOnFootEscaped: (px, py) => py >= 13.2,
      spawnDyn: () => [],
      maxSec: 38.0,
      onFootMaxSec: 42.0,
      onFootEpisodes: 10,
    });
  }

  // ==========================================================================
  // World 7: Multi-Story Concrete Spiral Parking Garage (`E241 c16 / E171 / E209 / E36` topology!)
  //   - Roofed concrete deck (`36m x 18m`, `overheadCells=240`, `skyFrac=0.02`, `isIndoors=true`)
  //   - Dense `7m` concrete pillar grid (`0.8m x 0.8m`, `u8=85`)
  //   - Dead-end parked van bays (`E171`) + white stall stripes (`u8=49`)
  //   - Pre-seeded + live `walkedFlat=48` upper-deck dead-end trail behind ego!
  //   - Constant `6.0m`-wide `180°` concrete spiral exit ramp (`R_mid=6.7m`) climbing to sunlit exterior street
  //     (`overheadCells=0`, `roadFrac=0.38`, bright `corridorBright9` exit portal cue!)
  //   - ZERO `world.waypoints` crutch: ONLY raw global GPS bearing `(goal.x, goal.y)` on sunlit street!
  // ==========================================================================
  {
    const m = new WorldMap2D(-20, 36, -16, 17, 0.25);

    // White parking stall stripes (`u8=49`) along North and South garage bays
    for (let sx = -16.0; sx <= 15.0; sx += 3.5) {
      m.setRect(sx - 0.12, 0.2, sx + 0.12, 3.3, 49);
      m.setRect(sx - 0.12, -13.3, sx + 0.12, -10.2, 49);
    }

    // Perimeter concrete garage walls (`u8=80`)
    m.setRect(-18.5, -14.5, -17.5, 4.5, 80);    // West wall
    m.setRect(-18.5, -14.5, 18.5, -13.5, 80);   // South deck wall
    m.setRect(-18.5, 3.5, 23.5, 4.5, 80);       // North wall separating roofed deck from sunlit street!
    m.setRect(17.5, -14.5, 18.5, -8.9, 80);     // East wall below ramp entrance
    m.setRect(17.5, -2.9, 18.5, 4.5, 80);       // East wall above ramp entrance (`6.0m` mouth at y in [-8.9, -2.9]!)

    // `7m` concrete pillar grid (`0.8m x 0.8m`, `u8=85`) across deck
    const pillarXs = [-10.5, -3.5, 3.5, 10.5];
    const pillarYs = [-9.6, -1.8];
    for (const px of pillarXs) {
      for (const py of pillarYs) {
        m.setRect(px - 0.4, py - 0.4, px + 0.4, py + 0.4, 85);
      }
    }

    // Dead-end parked vans/SUVs (`E171` bay trap topology) along North & South stalls
    m.setRect(-15.5, 1.0, -11.0, 3.2, 80);      // North bay van #1
    m.setRect(-7.5, 1.0, -3.2, 3.2, 80);        // North bay SUV #2
    m.setRect(0.5, 1.0, 4.8, 3.2, 80);          // North bay van #3
    m.setRect(8.2, 1.0, 12.6, 3.2, 80);         // North bay SUV #4
    m.setRect(-15.5, -13.2, -11.0, -11.0, 80);  // South bay van #5
    m.setRect(-6.8, -13.2, -2.5, -11.0, 80);    // South bay SUV #6
    m.setRect(8.2, -13.2, 12.6, -11.0, 80);     // South bay van #7

    // `180°` Concrete Spiral Exit Ramp (`center = (23.5, +0.8)`, `r_in = 3.7m`, `r_out = 9.7m`, constant `6.0m` lane!)
    m.setRect(18.0, -9.8, 23.5, -8.9, 80);      // Lower ramp South concrete wall
    m.setRect(18.0, -2.9, 23.5, 4.5, 80);       // Inner concrete ramp core (divider between lower & upper lanes)
    m.setAnnulusHalfRight(23.5, 0.8, 0.0, 3.7, 80);   // Curved inner concrete drum (`r <= 3.7m`)
    m.setAnnulusHalfRight(23.5, 0.8, 9.7, 10.8, 80);  // Curved outer concrete spiral shell (`9.7..10.8m`)
    // Upper sunlit exit ramp north wall (`x in [14.0, 23.5]`) opening onto sunlit boulevard (`y in [4.5, 15.0]`)
    m.setRect(14.0, 10.5, 23.5, 11.4, 80);
    m.setRect(-20.0, 15.0, 23.5, 16.0, 80);     // Far North boulevard curb

    const sensorMeta = {
      overheadCellsAt(px, py) {
        if (px <= 18.0 && py <= 4.0) return 240;             // Inside roofed garage deck
        if (px > 18.0 && py < 1.5) return 220;               // Lower spiral ramp (roofed)
        if (px > 18.0 && py < 4.8) {
          // Ascending 180° spiral -> ceiling opens linearly toward sunlit upper exit!
          const t = clamp((py - 1.5) / 3.3, 0.0, 1.0);
          return Math.round(220 * (1.0 - t) + 60 * t);
        }
        if (px > 15.5 && py >= 4.8) {
          // Upper ramp exiting portal to sunlight
          const t = clamp((23.5 - px) / 8.0, 0.0, 1.0);
          return Math.round(60 * (1.0 - t));
        }
        return 0;                                            // Sunlit exterior street!
      },
      skyFracAt(px, py) {
        const ov = this.overheadCellsAt(px, py);
        if (ov >= 150) return 0.02;
        if (ov > 0) return Number((0.02 + 0.30 * (1.0 - ov / 150.0)).toFixed(3));
        return 0.36;
      },
      roadFracAt(px, py) {
        const ov = this.overheadCellsAt(px, py);
        if (ov >= 150) return 0.04;
        if (ov > 0) return Number((0.04 + 0.32 * (1.0 - ov / 150.0)).toFixed(3));
        return 0.38;
      },
      isIndoorsAt(px, py) {
        return this.overheadCellsAt(px, py) >= 120;
      },
      lightTargetAt(px, py) {
        if (px <= 17.5 && py <= 4.0) return { x: 20.5, y: -5.9 }; // Bright glow down the East ramp mouth!
        if (px > 17.5 && py < 3.5) return { x: 28.5, y: 5.0 };    // Spiral exit curve daylight
        return { x: 4.0, y: 8.5 };                                // Open sunlit boulevard
      },
    };

    worlds.push({
      id: "W7_multistory_spiral_garage",
      tier: "v230_topo",
      rawGoalBearingOnly: true,
      stampWalkedTrail: true,
      map: m,
      sensorMeta,
      waypoints: null, // STRICTLY ZERO intermediate waypoints — raw sunlit street goal bearing ONLY!
      goal: { x: 6.0, y: 8.0, r: 4.2 },
      seedWalkedTrail(epMap, startPose) {
        // Seed realistic `walkedFlat=48` upper-deck dead-end trail behind ego so anti-revisit memory is exercised!
        const westX = Math.max(-16.5, startPose.x - 6.5);
        epMap.stampWalkedLine(westX, -5.8, startPose.x - 1.8, startPose.y, 0.85);
        epMap.stampWalkedLine(-16.5, -5.8, -16.5, -2.5, 0.85);
      },
      sampleStart(rng, idx = 0) {
        // Distributed across concrete deck aisles between 7m pillars, strictly collision-free (>= 0.35m margin)!
        for (let tries = 0; tries < 80; tries++) {
          const x = -11.5 + rng() * 19.0; // [-11.5, +7.5]
          const y = -6.8 + rng() * 2.4;   // Central clear aisle [-6.8, -4.4] between pillar rows (-9.6 & -1.8)
          const k = idx + tries;
          const baseH = (k % 4 === 0) ? 0.0 : ((k % 4 === 1) ? Math.PI * 0.5 : ((k % 4 === 2) ? -Math.PI * 0.5 : Math.PI * 0.25));
          const heading = wrapAngle(baseH + (rng() - 0.5) * 0.45);
          if (isDrivingSpawnClear(m, x, y, heading, 0.35)) {
            return { x, y, heading, v: 0.0 };
          }
        }
        return { x: -7.0, y: -5.8, heading: Math.PI * 0.5, v: 0.0 };
      },
      sampleOnFootStart(rng, idx = 0) {
        for (let tries = 0; tries < 80; tries++) {
          const x = -11.0 + rng() * 19.5;
          const k = idx + tries;
          const y = (k % 3 === 0) ? (-0.9 + rng() * 0.8) : (-7.2 + rng() * 3.0);
          const heading = (k % 3 === 0) ? 0.0 : wrapAngle((rng() - 0.5) * Math.PI * 1.4);
          if (isPedSpawnClear(m, x, y, 0.50)) {
            return { x, y, heading };
          }
        }
        return { x: -7.0, y: -5.8, heading: 0.0 };
      },
      isOnFootEscaped: (px, py, sm) => (py >= 5.2 && px <= 16.5 && sm.overheadCellsAt(px, py) === 0),
      spawnDyn: () => [],
      maxSec: 50.0,
      onFootMaxSec: 65.0,
      onFootEpisodes: 10,
    });
  }

  return worlds;
}

// ============================================================================
// Closed-Loop Driving Episode Runner (True Bicycle Physics + Steering Lag + Real K6 Guard)
// ============================================================================
function runDrivingEpisode(simEnv, world, startPose, dynInit, opts = {}) {
  const { sandbox, MPC } = simEnv;
  sandbox.resetStaticGuards();
  const mpcState = MPC.createMpcState();
  const bevBuf = new Uint8Array(BEV_H * BEV_W);
  const dt = 0.05;
  const maxSteps = Math.ceil((world.maxSec || 22.0) / dt);
  const L_WHEELBASE = 2.7;
  const MAX_DELTA = 37.0 * (Math.PI / 180.0);

  // Episode-local map clone so `walkedFlat` (`enc=48`) stamping never mutates master world!
  const epMap = world.stampWalkedTrail ? world.map.clone() : world.map;
  if (world.stampWalkedTrail && typeof world.seedWalkedTrail === "function") {
    world.seedWalkedTrail(epMap, startPose);
  }
  const sm = world.sensorMeta || null;

  let px = startPose.x, py = startPose.y, heading = startPose.heading, v = startPose.v || 0.0;
  let steerAct = 0.0;
  let wpIdx = 0;
  const useRawGoalOnly = Boolean(world.rawGoalBearingOnly) || !Array.isArray(world.waypoints) || world.waypoints.length === 0;
  const wps = useRawGoalOnly ? [world.goal] : world.waypoints;
  const dyn = dynInit.map((d) => Object.assign({}, d));
  const trailHistory = [];

  let collided = false, goalReached = false;
  let r2l2 = 0, k6 = 0, nan = 0, maxRevL2 = 0, revTicks = 0, revBursts = 0, prevWasRev = false;
  let jerkSum = 0, prevLx = 0, planMsSum = 0, steps = 0;
  let indoorTicks = 0;

  for (let k = 0; k < maxSteps; k++) {
    if (!useRawGoalOnly) {
      while (wpIdx < wps.length - 1 && Math.hypot(wps[wpIdx].x - px, wps[wpIdx].y - py) < 4.5) {
        wpIdx++;
      }
    }
    const curWp = wps[wpIdx];
    const distGoal = Math.hypot(world.goal.x - px, world.goal.y - py);
    if (distGoal <= (world.goal.r || 3.2)) {
      goalReached = true;
      break;
    }

    // Stamp `walkedFlat` (`enc=48`) trail behind ego (delayed by >= 2.2m so we never paint under front bumper!)
    if (world.stampWalkedTrail) {
      trailHistory.push({ x: px, y: py });
      while (trailHistory.length > 0) {
        const pt = trailHistory[0];
        if (Math.hypot(px - pt.x, py - pt.y) >= 2.4) {
          epMap.stampWalkedDisk(pt.x, pt.y, 0.70);
          trailHistory.shift();
        } else {
          break;
        }
      }
    }

    // Desired bearing to current target (RAW global goal bearing when `rawGoalBearingOnly`!)
    const desiredHeading = Math.atan2(curWp.x - px, curWp.y - py);
    const headingErr = wrapAngle(desiredHeading - heading);
    const targetSteer = clamp(headingErr / (Math.PI / 2.6), -1.0, 1.0);

    // Render live rotated BEV V3.6/V3.8a 112x64 grid + sensor metadata
    const bev = epMap.renderBevV36(px, py, heading, dyn, bevBuf, sm);
    const skyFrac = sm && typeof sm.skyFracAt === "function" ? sm.skyFracAt(px, py) : 0.35;
    const roadFrac = sm && typeof sm.roadFracAt === "function" ? sm.roadFracAt(px, py) : 0.35;
    const isIndoors = sm && typeof sm.isIndoorsAt === "function" ? sm.isIndoorsAt(px, py) : false;
    if (isIndoors) indoorTicks++;
    const lightTarget = sm && typeof sm.lightTargetAt === "function" ? sm.lightTargetAt(px, py) : world.goal;
    const corridorBright9 = sm ? computeSimCorridorBright9(epMap, px, py, heading, lightTarget, isIndoors ? 1.0 : 0.0) : undefined;

    const obs = {
      dt,
      s1: "in_vehicle",
      engineRunning: true,
      motion: Math.abs(v) * 2.5 + 0.5,
      zDelta: 1.0,
      speedMps: v,
      egoSpeed: clamp(Math.abs(v) / 28.0, 0.0, 1.0),
      skyFrac,
      roadFrac,
      isIndoors,
      corridorBright9,
      targetSteer,
      route: { active: true, destBearing: targetSteer, turnAheadDeg: Math.abs(headingErr) * (180 / Math.PI) },
      bev,
    };

    const t0 = performance.now();
    const rawAct = MPC.planLatticeMPC(obs, mpcState, opts.mpcCfg || {});
    planMsSum += (performance.now() - t0);
    steps++;

    // Enforce REAL static_guards.js K6 stage mask & check invariants!
    const actCopy = Object.assign({ lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0, buttons: [], tag: "mpc" }, rawAct);
    for (const key of ["lx", "ly", "rx", "ry", "r2", "l2"]) {
      if (!Number.isFinite(Number(actCopy[key]))) nan++;
    }
    if (actCopy.r2 > 0.05 && actCopy.l2 > 0.05) r2l2++;
    const gRes = sandbox.checkStaticGuards(obs, actCopy);
    if (gRes && gRes.flags && gRes.flags.lastMaskedInputs.length > 0) {
      k6 += gRes.flags.lastMaskedInputs.length;
    }
    const act = gRes && gRes.action ? gRes.action : actCopy;
    if (act.r2 > 0.05 && act.l2 > 0.05) r2l2++;
    const isRevAct = act.tag === "pos:mpc_gentle_reverse" || (act.l2 > 0.05 && v <= 0.05);
    if (act.tag === "pos:mpc_gentle_reverse") {
      revTicks++;
      if (act.l2 > maxRevL2) maxRevL2 = act.l2;
    }
    if (isRevAct && !prevWasRev) revBursts++;
    prevWasRev = isRevAct;

    jerkSum += Math.abs(act.lx - prevLx);
    prevLx = act.lx;

    // Realistic kinematic bicycle physics with steering lag (tau=0.12s) and GTA VI brake/reverse L2!
    steerAct += (act.lx - steerAct) * clamp(dt / 0.12, 0.0, 1.0);
    const delta = steerAct * MAX_DELTA;
    let accel = -0.25 * v - 0.012 * v * Math.abs(v);
    if (act.r2 > 0.01) {
      if (v < -0.15) accel += 10.0 * act.r2;
      else accel += 7.5 * act.r2;
    } else if (act.l2 > 0.01) {
      if (v > 0.15) accel -= 10.5 * act.l2;
      else accel -= 5.8 * act.l2;
    }
    v = clamp(v + accel * dt, -5.5, 22.0);
    if (Math.abs(v) < 0.04 && act.r2 < 0.05 && act.l2 < 0.05) v = 0.0;

    // Sub-step pose integration (2 substeps) for tight collision accuracy
    for (let sub = 0; sub < 2; sub++) {
      const subDt = dt * 0.5;
      const yawRate = (v / L_WHEELBASE) * Math.tan(delta);
      heading = wrapAngle(heading + yawRate * subDt);
      px += Math.sin(heading) * v * subDt;
      py += Math.cos(heading) * v * subDt;
      for (let di = 0; di < dyn.length; di++) {
        dyn[di].x += Math.sin(dyn[di].heading) * dyn[di].v * subDt;
        dyn[di].y += Math.cos(dyn[di].heading) * dyn[di].v * subDt;
      }
      if (epMap.checkCarCollision(px, py, heading, dyn)) {
        collided = true;
        if (opts.verbose) {
          const hitWall = epMap.checkCarCollision(px, py, heading, []);
          console.log(`    [COLLISION] ${world.id} k=${k} pos=(${px.toFixed(2)},${py.toFixed(2)}) h=${(heading * 180 / Math.PI).toFixed(0)}° v=${v.toFixed(1)} hit=${hitWall ? "WALL" : "DYN"} tag=${act.tag} lx=${act.lx} fc=${rawAct.debug && rawAct.debug.bestFwdClearM} rc=${rawAct.debug && rawAct.debug.bestRevClearM}`);
        }
        break;
      }
    }
    if (collided) break;
  }

  if (opts.verbose && !goalReached && !collided) {
    console.log(`    [TIMEOUT] ${world.id} endPos=(${px.toFixed(2)},${py.toFixed(2)}) h=${(heading * 180 / Math.PI).toFixed(0)}° distGoal=${Math.hypot(world.goal.x - px, world.goal.y - py).toFixed(1)}m revBursts=${revBursts} indoorTicks=${indoorTicks}`);
  }

  return {
    collided,
    goalReached,
    r2l2,
    k6,
    nan,
    maxRevL2,
    revTicks,
    revBursts,
    indoorTicks,
    steps,
    meanPlanMs: steps > 0 ? planMsSum / steps : 0,
    smoothness: steps > 0 ? 1.0 / (1.0 + (jerkSum / steps) * 8.0) : 1.0,
  };
}

// ============================================================================
// On-Foot `mouse_maze_escape` Closed-Loop Runner (Live 112x64 BEV + overheadCells + corridorBright9 + walkedFlat=48!)
// ============================================================================
function runOnFootEpisode(simEnv, world, startPose, opts = {}) {
  const { sandbox, skills } = simEnv;
  sandbox.resetStaticGuards();
  const epMap = world.stampWalkedTrail ? world.map.clone() : world.map;
  if (world.stampWalkedTrail && typeof world.seedWalkedTrail === "function") {
    world.seedWalkedTrail(epMap, startPose);
  }
  const sm = world.sensorMeta || null;
  const bevBuf = new Uint8Array(BEV_H * BEV_W);
  const maxSec = opts.maxSec || world.onFootMaxSec || 36.0;
  const dt = 0.05;
  const maxSteps = Math.ceil((maxSec + 1.0) / dt);

  const ctx = { obs: {}, flags: {}, cv: { match: () => 0 } };
  let gen = skills.get("mouse_maze_escape")(ctx, {
    maxDurationSec: maxSec,
    exitDispM: opts.exitDispM || 999.0,
    openHoldSec: opts.openHoldSec || 999.0,
  });

  let px = startPose.x, py = startPose.y, heading = startPose.heading || 0.0;
  let blk = false, k6 = 0, r2l2 = 0, nan = 0, steps = 0, planMsSum = 0;
  let escaped = false;
  let res = null;
  const trailHistory = [];

  for (let k = 0; k < maxSteps; k++) {
    if (typeof world.isOnFootEscaped === "function" && world.isOnFootEscaped(px, py, sm)) {
      escaped = true;
      break;
    }
    if (world.stampWalkedTrail) {
      trailHistory.push({ x: px, y: py });
      while (trailHistory.length > 0) {
        const pt = trailHistory[0];
        if (Math.hypot(px - pt.x, py - pt.y) >= 1.4) {
          epMap.stampWalkedDisk(pt.x, pt.y, 0.60);
          trailHistory.shift();
        } else {
          break;
        }
      }
    }

    const bev = epMap.renderBevV36(px, py, heading, [], bevBuf, sm, "pedestrian");
    bev.wallPinZeroMotion = blk;
    const skyFrac = sm && typeof sm.skyFracAt === "function" ? sm.skyFracAt(px, py) : 0.35;
    const roadFrac = sm && typeof sm.roadFracAt === "function"
      ? sm.roadFracAt(px, py)
      : (px > 14.5 ? 0.50 : 0.04);
    const isIndoors = sm && typeof sm.isIndoorsAt === "function" ? sm.isIndoorsAt(px, py) : false;
    const lightTarget = sm && typeof sm.lightTargetAt === "function" ? sm.lightTargetAt(px, py) : world.goal;
    const corridorBright9 = computeSimCorridorBright9(epMap, px, py, heading, lightTarget, isIndoors ? 1.0 : 0.0);

    // Global goal bearing for topo-aware pedestrian planning (raw bearing only, zero intermediate waypoints!)
    const desiredHeading = Math.atan2(world.goal.x - px, world.goal.y - py);
    const headingErr = wrapAngle(desiredHeading - heading);
    const targetSteer = clamp(headingErr / (Math.PI / 2.6), -1.0, 1.0);

    const obs = {
      dt,
      s1: "on_foot",
      motion: blk ? 0.1 : 3.0,
      zDelta: 1.0,
      egoSpeed: blk ? 0.0 : 0.15,
      flowMagMean: blk ? 0.002 : 0.02,
      skyFrac,
      roadFrac,
      waterFrac: 0.0,
      isIndoors,
      corridorBright9,
      targetSteer,
      route: { active: true, destBearing: targetSteer, turnAheadDeg: Math.abs(headingErr) * (180 / Math.PI) },
      bev,
    };
    ctx.obs = obs;

    const t0 = performance.now();
    let step = gen.next();
    planMsSum += (performance.now() - t0);
    steps++;
    if (step.done) {
      res = step.value;
      // If `mouse_maze_escape` finished an internal leg while Jason is still trapped inside the lot/garage,
      // re-invoke it (just like `steal_and_sell_car` does on PS5 when still inside an enclosed zone!)
      if (typeof world.isOnFootEscaped === "function" && !world.isOnFootEscaped(px, py, sm) && k < maxSteps - 20) {
        gen = skills.get("mouse_maze_escape")(ctx, {
          maxDurationSec: Math.max(8.0, (maxSteps - k) * dt),
          exitDispM: opts.exitDispM || 999.0,
          openHoldSec: opts.openHoldSec || 999.0,
        });
        step = gen.next();
        if (step.done) break;
      } else {
        break;
      }
    }

    const actCopy = Object.assign({ lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0, buttons: [], tag: "maze" }, step.value);
    const g = sandbox.checkStaticGuards(obs, actCopy);
    if (g.flags.lastMaskedInputs.length > 0) k6 += g.flags.lastMaskedInputs.length;
    if (actCopy.r2 > 0.05 && actCopy.l2 > 0.05) r2l2++;
    for (const ax of ["lx", "ly", "rx", "ry", "r2", "l2"]) {
      if (!Number.isFinite(Number(actCopy[ax]))) nan++;
    }

    heading = wrapAngle(heading + actCopy.rx * 2.1 * dt);
    blk = false;
    // Support both forward walking (`ly < -0.15`) and strafe/diagonal left-stick input (`lx, ly`)!
    const stickMag = Math.hypot(actCopy.lx, actCopy.ly);
    if (stickMag > 0.15) {
      const spd = actCopy.buttons.includes("cross") ? 3.2 : 2.2;
      const fwdIn = -actCopy.ly;
      const rightIn = actCopy.lx;
      const sH = Math.sin(heading), cH = Math.cos(heading);
      const nX = cH, nY = -sH;
      const nx = px + (sH * fwdIn + nX * rightIn) * spd * dt;
      const ny = py + (cH * fwdIn + nY * rightIn) * spd * dt;
      const rad = 0.35;
      if (
        !epMap.isBlocked(nx, ny) &&
        !epMap.isBlocked(nx + rad, ny) && !epMap.isBlocked(nx - rad, ny) &&
        !epMap.isBlocked(nx, ny + rad) && !epMap.isBlocked(nx, ny - rad)
      ) {
        px = nx; py = ny;
      } else {
        blk = true;
      }
    }
  }

  const finalEscaped = escaped || (typeof world.isOnFootEscaped === "function"
    ? world.isOnFootEscaped(px, py, sm)
    : (Boolean(res && res.escaped) || px > 14.5));
  if (opts.verbose && !finalEscaped) {
    console.log(`    [ONFOOT-MISS] ${world.id} endPos=(${px.toFixed(2)},${py.toFixed(2)}) h=${(heading * 180 / Math.PI).toFixed(0)}° steps=${steps}`);
  }
  return {
    escaped: finalEscaped,
    finalX: Number(px.toFixed(2)),
    finalY: Number(py.toFixed(2)),
    k6, r2l2, nan, steps,
    meanPlanMs: steps > 0 ? planMsSum / steps : 0,
  };
}

// Legacy W1 single on-foot check (backward-compatible entrypoint)
function runOnFootParkingLotCheck(simEnv, world) {
  return runOnFootEpisode(
    simEnv,
    Object.assign({}, world, { isOnFootEscaped: (px) => px > 14.5, onFootMaxSec: 36.0 }),
    { x: 6.0, y: -2.0, heading: 0.0 },
    { exitDispM: 999.0, openHoldSec: 999.0 }
  );
}

// ============================================================================
// Suite B: Real BEV V3.6 (`112x64`) / V3.5b (`96x64`) JSONL Map Loader
// ============================================================================
function loadWorldFromBevGridJsonl(simEnv, jsonlPath, frameIdx = -1) {
  const { MPC } = simEnv;
  const lines = fs.readFileSync(jsonlPath, "utf8").trim().split("\n").filter(Boolean);
  if (lines.length === 0) throw new Error(`Empty BEV grid file: ${jsonlPath}`);
  const pickIdx = frameIdx >= 0 ? Math.min(lines.length - 1, frameIdx) : (lines.length - 1);
  const rec = JSON.parse(lines[pickIdx]);
  const grid = MPC.extractGrid(rec);
  if (!grid) throw new Error(`No decodable BEV grid in ${jsonlPath} (line ${pickIdx})`);

  const fwdMin = grid.h === 112 ? -12.0 : -4.0;
  const fwdMax = grid.h >= 96 ? 32.0 : (grid.h === 64 ? 16.0 : 8.0);
  const latHalf = grid.w === 64 ? 12.0 : 6.0;
  const worldMap = new WorldMap2D(-latHalf - 2.0, latHalf + 2.0, fwdMin - 2.0, fwdMax + 2.0, 0.25);
  for (let iy = 0; iy < worldMap.h; iy++) {
    const wy = worldMap.minY + (iy + 0.5) * worldMap.resM;
    for (let ix = 0; ix < worldMap.w; ix++) {
      const wx = worldMap.minX + (ix + 0.5) * worldMap.resM;
      if (wx < -latHalf || wx > latHalf || wy < fwdMin || wy > fwdMax) {
        worldMap.cells[iy * worldMap.w + ix] = 80;
      } else {
        worldMap.cells[iy * worldMap.w + ix] = MPC.sampleGridCode(grid, wx, wy);
      }
    }
  }
  return { worldMap, gridH: grid.h, gridW: grid.w, fwdMin, fwdMax, latHalf, frameUsed: pickIdx, totalFrames: lines.length };
}

function runRealScanGridSuite(simEnv, jsonlPath, numEpisodes = 100, frameIdx = -1, verbose = false) {
  const loaded = loadWorldFromBevGridJsonl(simEnv, jsonlPath, frameIdx);
  const rng = makeRng(20261229);
  const { worldMap, fwdMin, fwdMax, latHalf } = loaded;

  const freePoses = [];
  for (let wy = fwdMin + 3.0; wy <= fwdMax - 3.0; wy += 1.0) {
    for (let wx = -latHalf + 3.0; wx <= latHalf - 3.0; wx += 1.0) {
      let clearAllAngles = true;
      for (let a = 0; a < 8; a++) {
        const ang = a * (Math.PI / 8);
        if (worldMap.checkCarCollision(wx, wy, ang) || worldMap.checkCarCollision(wx + Math.sin(ang) * 0.5, wy + Math.cos(ang) * 0.5, ang)) {
          clearAllAngles = false;
          break;
        }
      }
      if (clearAllAngles) freePoses.push({ x: wx, y: wy });
    }
  }
  if (freePoses.length < 2) {
    throw new Error(`Real scan grid ${jsonlPath} had <2 collision-free car poses (${freePoses.length})`);
  }

  let collisions = 0, goals = 0, r2l2 = 0, k6 = 0, nan = 0, maxRevL2 = 0;
  let smoothSum = 0, planMsSum = 0;
  for (let ep = 0; ep < numEpisodes; ep++) {
    const sPt = freePoses[Math.floor(rng() * freePoses.length)];
    let gPt = freePoses[Math.floor(rng() * freePoses.length)];
    for (let tries = 0; tries < 25; tries++) {
      const cand = freePoses[Math.floor(rng() * freePoses.length)];
      const d = Math.hypot(cand.x - sPt.x, cand.y - sPt.y);
      if (d >= 6.0 && d <= 18.0) { gPt = cand; break; }
    }
    const initH = wrapAngle(Math.atan2(gPt.x - sPt.x, gPt.y - sPt.y) + (rng() - 0.5) * 0.8);
    const startPose = { x: sPt.x, y: sPt.y, heading: initH, v: 0.0 };
    const res = runDrivingEpisode(simEnv, {
      id: "real_scan",
      map: worldMap,
      waypoints: [gPt],
      goal: { x: gPt.x, y: gPt.y, r: 3.0 },
      maxSec: 18.0,
    }, startPose, [], { verbose });
    if (res.collided) collisions++;
    if (res.goalReached) goals++;
    r2l2 += res.r2l2; k6 += res.k6; nan += res.nan;
    if (res.maxRevL2 > maxRevL2) maxRevL2 = res.maxRevL2;
    smoothSum += res.smoothness;
    planMsSum += res.meanPlanMs;
  }
  return {
    loaded,
    freePoseCount: freePoses.length,
    episodes: numEpisodes,
    collisionRatePct: Number(((collisions / numEpisodes) * 100).toFixed(2)),
    goalReachPct: Number(((goals / numEpisodes) * 100).toFixed(2)),
    meanSmoothness: Number((smoothSum / numEpisodes).toFixed(3)),
    meanPlanMs: Number((planMsSum / numEpisodes).toFixed(3)),
    r2l2, k6, nan,
    maxRevL2: Number(maxRevL2.toFixed(3)),
  };
}

// ============================================================================
// Built-In Unit Tests (V3.6 112x64 Seams, Non-Zombie Resets, enc=49/48/overheadCells/corridorBright9)
// ============================================================================
function runMpcUnitTests(simEnv, worlds) {
  const { sandbox, MPC } = simEnv;
  const failures = [];
  const check = (name, cond, detail = "") => { if (!cond) failures.push(`${name}: ${detail}`); };

  // 1. V3.6 112x64 Base64 round-trip + exact seam indexing at +8m and -4m
  {
    const raw = new Uint8Array(112 * 64);
    raw[47 * 64 + 32] = 80;
    raw[48 * 64 + 32] = 85;
    raw[95 * 64 + 32] = 90;
    raw[96 * 64 + 32] = 250;
    const b64 = Buffer.from(raw).toString("base64");
    const g = MPC.extractGrid({ grid112x64Base64: b64 });
    check("112x64 decode", g && g.h === 112 && g.w === 64, JSON.stringify(g && [g.h, g.w]));
    check("seam +8.25m", MPC.sampleGridCode(g, 0.1, 8.25) === 80, `got ${MPC.sampleGridCode(g, 0.1, 8.25)}`);
    check("seam +7.85m", MPC.sampleGridCode(g, 0.1, 7.85) === 85, `got ${MPC.sampleGridCode(g, 0.1, 7.85)}`);
    check("seam -3.85m", MPC.sampleGridCode(g, 0.1, -3.85) === 90, `got ${MPC.sampleGridCode(g, 0.1, -3.85)}`);
    check("seam -4.25m", MPC.sampleGridCode(g, 0.1, -4.25) === 250, `got ${MPC.sampleGridCode(g, 0.1, -4.25)}`);
  }

  // 2. Non-zombie reset on menu/map/loading/in_water + 0 K6 + 0 r2+l2
  for (const stName of ["menu", "map", "loading", "in_water"]) {
    const st = MPC.createMpcState();
    st.reverseModeSec = 2.0;
    st.prevLx = 0.8;
    const act = MPC.planLatticeMPC({ s1: stName, dt: 0.05 }, st);
    check(`reset_${stName}`, act.tag === `pos:mpc_reset:${stName}` && st.reverseModeSec === 0 && act.r2 === 0 && act.l2 === 0, JSON.stringify(act));
  }

  // 3. Summary-only fallback respects parallaxFrontMinM & fwdArcClearM[7]
  {
    const st = MPC.createMpcState();
    const act = MPC.planLatticeMPC({
      dt: 0.05, s1: "in_vehicle", speedMps: 10.0, targetSteer: 0.0,
      bev: { fwdArcClearM: [18, 16, 12, 1.5, 1.5, 12, 18], revArcClearM: [6, 6, 6], parallaxCells: 12, parallaxFrontMinM: 1.8 },
    }, st);
    check("summary_steer_away", Math.abs(act.lx) >= 0.10 && !(act.r2 > 0.05 && act.l2 > 0.05), JSON.stringify(act));
  }

  // 4. Dead-end boxed-in triggers gentle reverse strictly <= 0.42 & 0 K6
  {
    sandbox.resetStaticGuards();
    const st = MPC.createMpcState();
    let sawRev = false, maxRev = 0, k6Bad = 0;
    for (let i = 0; i < 20; i++) {
      const obs = {
        dt: 0.05, s1: "in_vehicle", speedMps: 0.0, motion: 0.5, zDelta: 1.0,
        bev: { fwdArcClearM: [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0], revArcClearM: [8.0, 8.0, 8.0] },
      };
      const act = MPC.planLatticeMPC(obs, st, { enableRearPeek: true });
      const g = sandbox.checkStaticGuards(obs, Object.assign({}, act));
      k6Bad += g.flags.lastMaskedInputs.length;
      if (act.tag === "pos:mpc_gentle_reverse") { sawRev = true; maxRev = Math.max(maxRev, act.l2); }
    }
    check("deadend_gentle_rev", sawRev && maxRev <= 0.42 && k6Bad === 0, `sawRev=${sawRev} maxRev=${maxRev} k6=${k6Bad}`);
  }

  // 5. W6 & W7 sensor fidelity checks (zero waypoints, enc=49 stripes non-blocking, overheadCells=240->0, walkedFlat=48!)
  const w6 = worlds.find((w) => w.id === "W6_fenced_lot_driveway_exit");
  const w7 = worlds.find((w) => w.id === "W7_multistory_spiral_garage");
  if (w6) {
    check("w6_no_waypoints_crutch", w6.waypoints === null && w6.rawGoalBearingOnly === true, "W6 must use raw goal bearing only");
    check("w6_driveway_4p5m_clear", !w6.map.checkCarCollision(10.0, 12.0, 0.0), "4.5m driveway gap must fit car cleanly");
    check("w6_fence_solid", w6.map.isBlocked(-2.0, 12.1) && w6.map.sample(-2.0, 12.1) === 250, "North fence must be u8=250");
    check("w6_enc49_stripe_drivable", w6.map.sample(4.5, -9.0) === 49 && !w6.map.isBlocked(4.5, -9.0), `got ${w6.map.sample(4.5, -9.0)}`);
  }
  if (w7) {
    check("w7_no_waypoints_crutch", w7.waypoints === null && w7.rawGoalBearingOnly === true, "W7 must use raw goal bearing only");
    const ovIn = w7.sensorMeta.overheadCellsAt(0.0, -5.5);
    const ovOut = w7.sensorMeta.overheadCellsAt(6.0, 8.0);
    check("w7_overhead_indoor_outdoor", ovIn === 240 && ovOut === 0, `ovIn=${ovIn} ovOut=${ovOut}`);
    // Verify 180° spiral ramp midpoint (23.5 + 6.7 = 30.2, y = 0.8) fits full car cleanly!
    check("w7_spiral_ramp_drivable", !w7.map.checkCarCollision(30.2, 0.8, 0.0) && !w7.map.checkCarCollision(20.5, -5.9, Math.PI / 2), "180° spiral ramp must fit sedan cleanly");
    const w7Clone = w7.map.clone();
    w7.seedWalkedTrail(w7Clone, { x: 0.0, y: -5.8, heading: Math.PI / 2 });
    check("w7_walkedFlat_48_stamped", w7Clone.sample(-3.5, -5.8) === 48 && !w7Clone.isBlocked(-3.5, -5.8), `got ${w7Clone.sample(-3.5, -5.8)}`);
    const b9 = computeSimCorridorBright9(w7Clone, 8.0, -5.8, Math.PI / 2, w7.sensorMeta.lightTargetAt(8.0, -5.8), 1.0);
    check("w7_corridorBright9_portal", b9.length === 9 && b9[4] > 0.65 && b9[4] > b9[0], JSON.stringify(b9));
  }

  // 6. Strict 0/100 t=0 spawn-collision invariant across ALL 7 worlds (driving AND on-foot!)
  {
    const sRng = makeRng(20261230);
    for (const w of worlds) {
      let drvHits = 0;
      for (let i = 0; i < 100; i++) {
        const p = w.sampleStart(sRng, i);
        if (w.map.checkCarCollision(p.x, p.y, p.heading, [])) drvHits++;
      }
      check(`spawn_drv_clear_${w.id}`, drvHits === 0, `${drvHits}/100 t=0 driving spawn collisions`);
      if (typeof w.sampleOnFootStart === "function") {
        let footHits = 0;
        for (let i = 0; i < 100; i++) {
          const fp = w.sampleOnFootStart(sRng, i);
          if (!isPedSpawnClear(w.map, fp.x, fp.y, 0.45)) footHits++;
        }
        check(`spawn_foot_clear_${w.id}`, footHits === 0, `${footHits}/100 t=0 on-foot spawn collisions`);
      }
    }
  }

  return { pass: failures.length === 0, failures };
}

// ============================================================================
// Main CLI
// ============================================================================
const args = process.argv.slice(2);
let gridPath = null;
let numEpisodes = null;
let frameIdx = -1;
let verbose = false;
let worldFilter = null;
let suiteFilter = "all"; // "all" | "legacy" | "topo"
for (let i = 0; i < args.length; i++) {
  if (args[i] === "--grid" && args[i + 1]) { gridPath = args[++i]; }
  else if (args[i] === "--episodes" && args[i + 1]) { numEpisodes = Math.max(1, parseInt(args[++i], 10) || 20); }
  else if (args[i] === "--frame" && args[i + 1]) { frameIdx = parseInt(args[++i], 10); }
  else if (args[i] === "--world" && args[i + 1]) { worldFilter = args[++i]; }
  else if (args[i] === "--suite" && args[i + 1]) { suiteFilter = args[++i]; }
  else if (args[i] === "--verbose") { verbose = true; }
}

const tStart = performance.now();
const simEnv = createSimSandbox();

if (gridPath) {
  const res = runRealScanGridSuite(simEnv, gridPath, numEpisodes || 100, frameIdx, verbose);
  const elapsedMs = Math.round(performance.now() - tStart);
  console.log(`\n=== Suite B: Real BEV Scan Closed-Loop Simulator (${gridPath}) ===`);
  console.log(`  Grid: ${res.loaded.gridH}x${res.loaded.gridW} (frame ${res.loaded.frameUsed}/${res.loaded.totalFrames}) | freePoses=${res.freePoseCount} | topo=${simEnv.hasTopoFile ? "LOADED" : "ABSENT"}`);
  console.log(`  Episodes: ${res.episodes} | collisionRate=${res.collisionRatePct}% | goalReach=${res.goalReachPct}% | smoothness=${res.meanSmoothness} | meanPlan=${res.meanPlanMs}ms`);
  console.log(`  Safety: r2+l2=${res.r2l2} | maxRevL2=${res.maxRevL2} (<=0.44) | K6=${res.k6} | NaN=${res.nan} | Elapsed=${elapsedMs}ms`);
  const ok = res.collisionRatePct === 0 && res.r2l2 === 0 && res.k6 === 0 && res.nan === 0 && res.maxRevL2 <= 0.44;
  console.log(`  Verdict: ${ok ? "PASS" : "FAIL"}`);
  process.exit(ok ? 0 : 1);
}

const allWorlds = buildSuiteAWorlds();
const unitRes = runMpcUnitTests(simEnv, allWorlds);
let worlds = allWorlds;
if (suiteFilter === "legacy") worlds = allWorlds.filter((w) => w.tier === "legacy");
else if (suiteFilter === "topo") worlds = allWorlds.filter((w) => w.tier === "v230_topo");
if (worldFilter) {
  const needle = worldFilter.toLowerCase();
  worlds = worlds.filter((w) => w.id.toLowerCase().includes(needle));
  if (worlds.length === 0) {
    console.error(`Unknown --world filter '${worldFilter}'. Available: ${allWorlds.map((w) => w.id).join(", ")}`);
    process.exit(2);
  }
}

// Default: 20 driving episodes per world (W1..W7 = 140 driving + 20 W6/W7 on-foot = 160 total!)
const epsPerWorld = numEpisodes !== null
  ? Math.max(1, Math.round(numEpisodes / worlds.length))
  : 20;
const rng = makeRng(20261229);

let totalDrvEps = 0, totalCollisions = 0, totalGoals = 0, totalR2L2 = 0, totalK6 = 0, totalNaN = 0;
let maxRevAll = 0, smoothSumAll = 0, planMsSumAll = 0;
const worldReports = [];
const onFootReports = [];

for (const w of worlds) {
  let wCol = 0, wGoal = 0, wR2L2 = 0, wK6 = 0, wNaN = 0, wMaxRev = 0, wSmooth = 0, wPlanMs = 0, wRevEps = 0, wRevBursts = 0;
  for (let e = 0; e < epsPerWorld; e++) {
    const pose = w.sampleStart(rng, e);
    const dyn = w.spawnDyn(rng);
    const r = runDrivingEpisode(simEnv, w, pose, dyn, { verbose });
    if (r.collided) wCol++;
    if (r.goalReached) wGoal++;
    wR2L2 += r.r2l2; wK6 += r.k6; wNaN += r.nan;
    if (r.maxRevL2 > wMaxRev) wMaxRev = r.maxRevL2;
    if (r.revTicks > 0) wRevEps++;
    wRevBursts += r.revBursts;
    wSmooth += r.smoothness;
    wPlanMs += r.meanPlanMs;
  }
  totalDrvEps += epsPerWorld;
  totalCollisions += wCol;
  totalGoals += wGoal;
  totalR2L2 += wR2L2;
  totalK6 += wK6;
  totalNaN += wNaN;
  if (wMaxRev > maxRevAll) maxRevAll = wMaxRev;
  smoothSumAll += wSmooth;
  planMsSumAll += wPlanMs;
  worldReports.push({
    id: w.id,
    tier: w.tier,
    eps: epsPerWorld,
    colPct: Number(((wCol / epsPerWorld) * 100).toFixed(1)),
    goalPct: Number(((wGoal / epsPerWorld) * 100).toFixed(1)),
    smooth: Number((wSmooth / epsPerWorld).toFixed(3)),
    planMs: Number((wPlanMs / epsPerWorld).toFixed(3)),
    maxRevL2: Number(wMaxRev.toFixed(2)),
    revEps: wRevEps,
    meanRevBursts: Number((wRevBursts / epsPerWorld).toFixed(2)),
    r2l2: wR2L2, k6: wK6, nan: wNaN,
  });

  // Run multi-episode on-foot checks for W6 & W7 (10 eps each!)
  if (w.onFootEpisodes && typeof w.sampleOnFootStart === "function") {
    let ofEsc = 0, ofK6 = 0, ofR2L2 = 0, ofNaN = 0, ofPlanMs = 0;
    const nFoot = w.onFootEpisodes;
    for (let fe = 0; fe < nFoot; fe++) {
      const fPose = w.sampleOnFootStart(rng, fe);
      const fr = runOnFootEpisode(simEnv, w, fPose, { verbose });
      if (fr.escaped) ofEsc++;
      ofK6 += fr.k6; ofR2L2 += fr.r2l2; ofNaN += fr.nan;
      ofPlanMs += fr.meanPlanMs;
    }
    totalR2L2 += ofR2L2; totalK6 += ofK6; totalNaN += ofNaN;
    onFootReports.push({
      id: `${w.id}_onfoot`,
      tier: w.tier,
      eps: nFoot,
      escapedCount: ofEsc,
      escapePct: Number(((ofEsc / nFoot) * 100).toFixed(1)),
      planMs: Number((ofPlanMs / nFoot).toFixed(3)),
      r2l2: ofR2L2, k6: ofK6, nan: ofNaN,
    });
  }
}

// Legacy W1 single on-foot check whenever W1 is in the active world list
const w1 = worlds.find((w) => w.id === "W1_tight_1exit_parking_lot");
const onFootW1 = w1 ? runOnFootParkingLotCheck(simEnv, w1) : null;
if (onFootW1) {
  totalR2L2 += onFootW1.r2l2; totalK6 += onFootW1.k6; totalNaN += onFootW1.nan;
}

const totalFootEps = onFootReports.reduce((s, r) => s + r.eps, 0);
const totalAllEps = totalDrvEps + totalFootEps;
const elapsedMs = Math.round(performance.now() - tStart);
const colRatePct = Number(((totalCollisions / Math.max(1, totalDrvEps)) * 100).toFixed(2));
const goalReachPct = Number(((totalGoals / Math.max(1, totalDrvEps)) * 100).toFixed(2));
const meanSmooth = Number((smoothSumAll / Math.max(1, totalDrvEps)).toFixed(3));
const meanPlanMs = Number((planMsSumAll / Math.max(1, totalDrvEps)).toFixed(3));
const planBudgetMs = simEnv.hasTopoFile ? 0.55 : 0.40;

console.log(`\n=== PS5AIStudio Closed-Loop 3D Parking, Fenced Lot & Multi-Story Garage Simulator (${totalAllEps} episodes: ${totalDrvEps} drv + ${totalFootEps} foot, ${elapsedMs} ms) ===`);
console.log(`  Modules: static_guards=REAL | bev_topo_planner=${simEnv.hasTopoFile ? "LOADED" : "ABSENT (pre-v230)"} | bev_safety_cbf=${simEnv.hasCbfFile ? "LOADED" : "ABSENT (pre-v230)"}`);
console.log(`  [UNIT] unified_lattice_mpc + W6/W7 sensor checks: ${unitRes.pass ? "PASS" : "FAIL (" + unitRes.failures.join("; ") + ")"}`);
for (const wr of worldReports) {
  const st = (wr.colPct === 0 && wr.goalPct >= 95 && wr.r2l2 === 0 && wr.k6 === 0 && wr.nan === 0 && wr.maxRevL2 <= 0.44) ? "PASS" : "FAIL";
  console.log(`  [${st}] ${wr.id.padEnd(32)} | eps=${String(wr.eps).padStart(2)} col=${String(wr.colPct).padStart(4)}% goal=${String(wr.goalPct).padStart(5)}% smooth=${wr.smooth.toFixed(3)} plan=${wr.planMs.toFixed(3)}ms revMax=${wr.maxRevL2.toFixed(2)}(revEps=${wr.revEps},avgB=${wr.meanRevBursts}) r2l2=${wr.r2l2} K6=${wr.k6} NaN=${wr.nan}`);
}
if (onFootW1) {
  console.log(`  [${onFootW1.escaped && onFootW1.k6 === 0 ? "PASS" : "FAIL"}] ${"W1_onfoot_mouse_maze_check".padEnd(32)} | escaped=${onFootW1.escaped} final=(${onFootW1.finalX},${onFootW1.finalY}) r2l2=${onFootW1.r2l2} K6=${onFootW1.k6} NaN=${onFootW1.nan}`);
}
for (const ofr of onFootReports) {
  const st = (ofr.escapePct >= 95 && ofr.r2l2 === 0 && ofr.k6 === 0 && ofr.nan === 0) ? "PASS" : "FAIL";
  console.log(`  [${st}] ${ofr.id.padEnd(32)} | eps=${String(ofr.eps).padStart(2)} escaped=${ofr.escapedCount}/${ofr.eps} (${ofr.escapePct}%) plan=${ofr.planMs.toFixed(3)}ms r2l2=${ofr.r2l2} K6=${ofr.k6} NaN=${ofr.nan}`);
}
console.log(`\nSummary: drvEps=${totalDrvEps} footEps=${totalFootEps} total=${totalAllEps} | collisionRate=${colRatePct}% (target 0.0%) | drvGoalReach=${goalReachPct}% | meanSmooth=${meanSmooth} | meanPlan=${meanPlanMs}ms (<=${planBudgetMs}ms) | maxRevL2=${maxRevAll.toFixed(2)} (<=0.44) | r2l2=${totalR2L2} | K6=${totalK6} | NaN=${totalNaN} | Elapsed=${elapsedMs}ms`);

const allDrivingPass = worldReports.every((wr) =>
  wr.colPct === 0 && wr.goalPct >= 95.0 && wr.r2l2 === 0 && wr.k6 === 0 && wr.nan === 0 && wr.maxRevL2 <= 0.44
);
const allOnFootPass = onFootReports.every((ofr) =>
  ofr.escapePct >= 95.0 && ofr.r2l2 === 0 && ofr.k6 === 0 && ofr.nan === 0
);
const allPass = Boolean(
  unitRes.pass &&
  allDrivingPass &&
  allOnFootPass &&
  meanPlanMs <= planBudgetMs &&
  totalR2L2 === 0 &&
  totalK6 === 0 &&
  totalNaN === 0 &&
  maxRevAll <= 0.44 &&
  (!onFootW1 || (onFootW1.escaped && onFootW1.k6 === 0))
);
if (!allPass) process.exit(1);
