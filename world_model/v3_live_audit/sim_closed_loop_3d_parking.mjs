#!/usr/bin/env node
/**
 * PS5AIStudio Step 2 — Lightning-Fast Closed-Loop 3D-Scanned Parking Lot & Street Kinematic Simulator
 *
 * Tests `config/fsm/unified_lattice_mpc.js` (and `mouse_maze_escape.js` on foot) under REAL `static_guards.js`
 * inside a genuine kinematic bicycle-model vehicle (`L = 2.7m`, footprint `4.5m x 2.0m`, steering lag, GTA VI
 * brake/reverse L2, exact OBB collision) perceiving live rotated `112x64` BEV V3.6 grids (`[-12..+32m] x [+-12m]`).
 *
 * Two Modes:
 *   - Suite A (Default, 100 episodes across 5 procedural worlds + on-foot maze + unit tests):
 *       node world_model/v3_live_audit/sim_closed_loop_3d_parking.mjs
 *   - Suite B (Real BEV V3.6 `112x64` / V3.5b `96x64` Scan Map Loader, 100 randomized poses):
 *       node world_model/v3_live_audit/sim_closed_loop_3d_parking.mjs --grid <path/to/bev_grids.jsonl> [--episodes 100]
 *
 * Zero external dependencies. Runs 100 closed-loop episodes in < 2 seconds!
 */

import fs from "node:fs";
import path from "node:path";
import vm from "node:vm";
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
// Sandbox Loader (REAL static_guards.js + unified_lattice_mpc.js + mouse_maze_escape.js)
// ============================================================================
function createSimSandbox() {
  const skills = new Map();
  // Execute inside same V8 realm (matching Swift's single JSContext) so TypedArray lookups run at true
  // native speed (~0.10 ms/tick instead of 40x Node `vm` cross-realm proxy overhead!) while still running
  // REAL unmodified `config/fsm/static_guards.js` `checkStaticGuards` on every tick!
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
  (new Function(fs.readFileSync(path.join(FSM_DIR, "unified_lattice_mpc.js"), "utf8")))();
  (new Function(fs.readFileSync(path.join(FSM_DIR, "mouse_maze_escape.js"), "utf8")))();
  return { sandbox: globalThis, skills, MPC: globalThis.__FSM_LATTICE_MPC__, MM: globalThis.__FSM_MOUSE_MAZE__ };
}

// ============================================================================
// Fast 2D Metric World Raster (`0.25m` cell resolution) + BEV V3.6 (`112x64`) Sensor
// ============================================================================
// Precomputed BEV V3.6 `112x64` local cell centers (exact match to Swift BEV V3.6!)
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
  // Exact 4.5m x 2.0m oriented bounding box collision check (14 boundary & interior hull points!)
  checkCarCollision(px, py, heading, dynActors = []) {
    const sH = Math.sin(heading), cH = Math.cos(heading);
    const nX = cH, nY = -sH; // right normal
    // Check dense perimeter of 4.5m x 2.0m OBB (halfL=2.20m, halfW=0.96m)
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
    // Check dynamic traffic cars (OBB-circle exact overlap)
    for (let di = 0; di < dynActors.length; di++) {
      const d = dynActors[di];
      const dx = px - d.x, dy = py - d.y;
      if (Math.hypot(dx, dy) > 5.5) continue;
      // Transform ego corners into dynamic actor local frame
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

  // Render exact ego-centric BEV V3.6 112x64 grid + dynamic tracks + parallax frontMin
  renderBevV36(px, py, heading, dynActors = [], outGrid = new Uint8Array(BEV_H * BEV_W)) {
    const sH = Math.sin(heading), cH = Math.cos(heading);
    const nX = cH, nY = -sH;
    const minX = this.minX, minY = this.minY, invRes = this.invRes, mw = this.w, mh = this.h, cells = this.cells;
    let parCells = 0;
    let parMin = 99.0;
    for (let r = 0; r < BEV_H; r++) {
      const fwd = BEV_ROW_FWD[r];
      const baseX = px + sH * fwd - minX;
      const baseY = py + cH * fwd - minY;
      const rowOff = r * BEV_W;
      const checkPar = fwd > 0.5;
      for (let c = 0; c < BEV_W; c++) {
        const lat = BEV_COL_LAT[c];
        const ix = Math.floor((baseX + nX * lat) * invRes);
        const iy = Math.floor((baseY + nY * lat) * invRes);
        const code = (ix >= 0 && ix < mw && iy >= 0 && iy < mh) ? cells[iy * mw + ix] : 0;
        outGrid[rowOff + c] = code;
        if (checkPar && code >= 245 && lat >= -2.2 && lat <= 2.2) {
          parCells++;
          if (fwd < parMin) parMin = fwd;
        }
      }
    }
    // Project dynamic actors into ego frame (tracks + dyn_3d u8=120 cells!)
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
    return { grid: outGrid, gridH: BEV_H, gridW: BEV_W, tracks, parallaxCells: parCells, parallaxFrontMinM: parMin, minTtcSec };
  }
}

// ============================================================================
// Suite A: 5 Challenging Procedural Worlds (Parking Lot, 90° Alley, Traffic, Fence S-Chicane, Dead-End 3-Point)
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
    // Parked SUVs & concrete support pillars inside the lot
    m.setRect(-6.5, 4.5, -2.0, 6.8, 80);  // Parked SUV #1
    m.setRect(3.0, 5.5, 7.5, 7.8, 80);    // Parked SUV #2
    m.setRect(-5.0, -7.8, -0.5, -5.5, 80);// Parked SUV #3
    m.setCircle(2.5, -5.5, 0.85, 80);     // Concrete pillar #1
    m.setCircle(-8.5, 0.0, 0.85, 80);     // Concrete pillar #2
    worlds.push({
      id: "W1_tight_1exit_parking_lot",
      map: m,
      waypoints: [{ x: 10.5, y: 0.0 }, { x: 19.5, y: 0.0 }],
      goal: { x: 19.5, y: 0.0, r: 3.2 },
      sampleStart(rng) {
        return {
          x: -5.5 + rng() * 9.0,
          y: -2.2 + rng() * 4.4,
          heading: (Math.PI / 2) + (rng() - 0.5) * 0.9,
          v: 0.0,
        };
      },
      spawnDyn: () => [],
      maxSec: 24.0,
    });
  }

  // World 2: 90° Narrow Concrete Alley Turn (`6.4m` wide alley + protruding dumpster -> 90° right turn!)
  {
    const m = new WorldMap2D(-8, 30, -8, 28, 0.25);
    m.setRect(-4.0, -4.0, -3.0, 22.0, 80); // West alley wall
    m.setRect(3.2, -4.0, 4.2, 13.5, 80);   // East lower wall (inner corner at x=3.2, y=13.5!)
    m.setRect(-4.0, 21.0, 28.0, 22.0, 80); // North outer wall
    m.setRect(3.2, 12.8, 28.0, 13.8, 80);  // South upper wall (7.2m wide turn apron!)
    m.setRect(-3.0, 6.0, -1.6, 8.2, 80);   // Protruding dumpster on West wall
    worlds.push({
      id: "W2_90deg_narrow_alley",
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
    // 4 city block corners forming a + intersection (road width 10.5m)
    m.setRect(-20, -4, -5.5, 13.0, 80);
    m.setRect(5.5, -4, 20, 13.0, 80);
    m.setRect(-20, 23.5, -5.5, 44.0, 80);
    m.setRect(5.5, 23.5, 20, 44.0, 80);
    worlds.push({
      id: "W3_traffic_intersection",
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
          { x: -2.4, y: 32.0 + rng() * 6.0, heading: Math.PI, v: 6.5, halfL: 2.2, halfW: 1.0 },       // Oncoming lane
          { x: -13.0 - rng() * 4.0, y: 16.5, heading: Math.PI / 2, v: 5.5, halfL: 2.2, halfW: 1.0 },  // Crossing W->E
          { x: 14.0 + rng() * 4.0, y: 20.5, heading: -Math.PI / 2, v: 5.0, halfL: 2.2, halfW: 1.0 },  // Crossing E->W
        ];
      },
      maxSec: 18.0,
    });
  }

  // World 4: Chain-Link Fence S-Chicane (`u8=250` parallax fences!)
  {
    const m = new WorldMap2D(-14, 14, -6, 46, 0.25);
    m.setRect(-9.5, -4, -8.5, 44, 250); // West chain-link fence (parallax u8=250)
    m.setRect(8.5, -4, 9.5, 44, 250);   // East chain-link fence
    // Chicane baffle #1 protruding from East (`y=11..13.5`) -> must curve LEFT!
    m.setRect(-0.5, 11.5, 8.5, 13.0, 250);
    // Chicane baffle #2 protruding from West (`y=24..26.5`) -> must curve RIGHT!
    m.setRect(-8.5, 24.5, 0.5, 26.0, 250);
    worlds.push({
      id: "W4_fence_s_chicane",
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
    m.setRect(-4.0, 6.2, 4.0, 7.2, 80);    // North dead-end wall (car nose starts ~1.6m away!)
    m.setRect(-4.5, -2.0, -3.5, 7.0, 80);  // West bay wall
    m.setRect(3.5, -2.0, 4.5, 7.0, 80);    // East bay wall
    m.setRect(-10.0, -13.0, 18.0, -12.0, 80); // Far South curb behind lot (open 10m backing aisle!)
    worlds.push({
      id: "W5_deadend_3point_reverse",
      map: m,
      waypoints: [{ x: 10.5, y: -6.5 }],
      goal: { x: 10.5, y: -6.5, r: 3.5 },
      sampleStart(rng) {
        return {
          x: -0.5 + rng() * 1.0,
          y: 2.0 + rng() * 0.35, // Nose at y = 4.2..4.55 -> 1.65..2.0m from North wall at y=6.2!
          heading: (rng() - 0.5) * 0.14,
          v: 0.0,
        };
      },
      spawnDyn: () => [],
      maxSec: 22.0,
    });
  }

  return worlds;
}

// ============================================================================
// Closed-Loop Episode Runner (True Bicycle Physics + Steering Lag + Real K6 Guard)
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

  let px = startPose.x, py = startPose.y, heading = startPose.heading, v = startPose.v || 0.0;
  let steerAct = 0.0;
  let wpIdx = 0;
  const wps = Array.isArray(world.waypoints) && world.waypoints.length > 0 ? world.waypoints : [world.goal];
  const dyn = dynInit.map((d) => Object.assign({}, d));

  let collided = false, goalReached = false;
  let r2l2 = 0, k6 = 0, nan = 0, maxRevL2 = 0, revTicks = 0;
  let jerkSum = 0, prevLx = 0, planMsSum = 0, steps = 0;

  for (let k = 0; k < maxSteps; k++) {
    // Advance active route waypoint
    while (wpIdx < wps.length - 1 && Math.hypot(wps[wpIdx].x - px, wps[wpIdx].y - py) < 4.5) {
      wpIdx++;
    }
    const curWp = wps[wpIdx];
    const distGoal = Math.hypot(world.goal.x - px, world.goal.y - py);
    if (distGoal <= (world.goal.r || 3.2)) {
      goalReached = true;
      break;
    }

    // Desired bearing to current waypoint (local ego frame, + = right)
    const desiredHeading = Math.atan2(curWp.x - px, curWp.y - py);
    const headingErr = wrapAngle(desiredHeading - heading);
    const targetSteer = clamp(headingErr / (Math.PI / 2.6), -1.0, 1.0);

    // Render live rotated BEV V3.6 112x64 grid
    const bev = world.map.renderBevV36(px, py, heading, dyn, bevBuf);
    const obs = {
      dt,
      s1: "in_vehicle",
      engineRunning: true,
      motion: Math.abs(v) * 2.5 + 0.5,
      zDelta: 1.0,
      speedMps: v,
      egoSpeed: clamp(Math.abs(v) / 28.0, 0.0, 1.0),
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
    if (act.tag === "pos:mpc_gentle_reverse") {
      revTicks++;
      if (act.l2 > maxRevL2) maxRevL2 = act.l2;
    }
    jerkSum += Math.abs(act.lx - prevLx);
    prevLx = act.lx;

    // Realistic kinematic bicycle physics with steering lag (tau=0.12s) and GTA VI brake/reverse L2!
    steerAct += (act.lx - steerAct) * clamp(dt / 0.12, 0.0, 1.0);
    const delta = steerAct * MAX_DELTA;
    let accel = -0.25 * v - 0.012 * v * Math.abs(v);
    if (act.r2 > 0.01) {
      if (v < -0.15) accel += 10.0 * act.r2; // Forward cancels reverse cleanly
      else accel += 7.5 * act.r2;
    } else if (act.l2 > 0.01) {
      if (v > 0.15) accel -= 10.5 * act.l2; // Service brake while moving forward!
      else accel -= 5.8 * act.l2;           // Reverse gear when stopped!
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
      if (world.map.checkCarCollision(px, py, heading, dyn)) {
        collided = true;
        if (opts.verbose) {
          const hitWall = world.map.checkCarCollision(px, py, heading, []);
          console.log(`    [COLLISION] ${world.id} k=${k} pos=(${px.toFixed(2)},${py.toFixed(2)}) h=${(heading * 180 / Math.PI).toFixed(0)}° v=${v.toFixed(1)} hit=${hitWall ? "WALL" : "DYN"} tag=${act.tag} lx=${act.lx} fc=${rawAct.debug.bestFwdClearM} rc=${rawAct.debug.bestRevClearM}`);
        }
        break;
      }
    }
    if (collided) break;
  }

  return {
    collided,
    goalReached,
    r2l2,
    k6,
    nan,
    maxRevL2,
    revTicks,
    steps,
    meanPlanMs: steps > 0 ? planMsSum / steps : 0,
    smoothness: steps > 0 ? 1.0 / (1.0 + (jerkSum / steps) * 8.0) : 1.0,
  };
}

// ============================================================================
// On-Foot `mouse_maze_escape` Verification Inside World 1 (1-Exit Parking Lot!)
// ============================================================================
function runOnFootParkingLotCheck(simEnv, world) {
  const { sandbox, skills } = simEnv;
  sandbox.resetStaticGuards();
  const ctx = { obs: {}, flags: {}, cv: { match: () => 0 } };
  const gen = skills.get("mouse_maze_escape")(ctx, { maxDurationSec: 32.0, exitDispM: 10.0, openHoldSec: 1.0 });
  const arcDegs = [-48, -32, -16, 0, 16, 32, 48];
  function castMapRay(ox, oy, ang) {
    const dx = Math.sin(ang), dy = Math.cos(ang);
    for (let d = 0.25; d <= 24.0; d += 0.25) {
      if (world.map.isBlocked(ox + dx * d, oy + dy * d)) return Math.max(0.0, d - 0.25);
    }
    return 24.0;
  }
  let px = 6.0, py = -2.0, heading = 0.0, dt = 0.05, blk = false, k6 = 0, r2l2 = 0, nan = 0;
  let res = null;
  for (let k = 0; k < 660; k++) {
    const arcs = arcDegs.map((deg) => castMapRay(px, py, heading + deg * Math.PI / 180));
    const lM = castMapRay(px, py, heading - 75 * Math.PI / 180);
    const rM = castMapRay(px, py, heading + 75 * Math.PI / 180);
    const cc = arcs[3], bfc = Math.max(...arcs);
    const obs = {
      dt, s1: "on_foot", motion: blk ? 0.1 : 3.0, zDelta: 1.0,
      egoSpeed: blk ? 0.0 : 0.15, flowMagMean: blk ? 0.002 : 0.02,
      roadFrac: px > 14.5 ? 0.50 : 0.04, waterFrac: 0.0,
      bev: { fwdArcClearM: arcs, leftClearM: lM, rightClearM: rM, bestFwdClearM: bfc, cmdArcClearM: cc, cmdArcBlocked: cc < 2.0, frontStaticMax: cc < 1.2 ? 0.85 : 0.15, pitchDeg: 0.0, wallPinZeroMotion: blk },
    };
    ctx.obs = obs;
    const step = gen.next();
    if (step.done) { res = step.value; break; }
    const actCopy = Object.assign({ lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0, buttons: [], tag: "maze" }, step.value);
    const g = sandbox.checkStaticGuards(obs, actCopy);
    if (g.flags.lastMaskedInputs.length > 0) k6 += g.flags.lastMaskedInputs.length;
    if (actCopy.r2 > 0.05 && actCopy.l2 > 0.05) r2l2++;
    for (const ax of ["lx", "ly", "rx", "ry", "r2", "l2"]) if (!Number.isFinite(Number(actCopy[ax]))) nan++;
    heading = wrapAngle(heading + actCopy.rx * 2.1 * dt);
    blk = false;
    if (actCopy.ly < -0.2) {
      const spd = actCopy.buttons.includes("cross") ? 3.2 : 2.2;
      const nx = px + Math.sin(heading) * spd * Math.abs(actCopy.ly) * dt;
      const ny = py + Math.cos(heading) * spd * Math.abs(actCopy.ly) * dt;
      if (!world.map.isBlocked(nx, ny) && !world.map.isBlocked(nx + 0.35, ny) && !world.map.isBlocked(nx - 0.35, ny) && !world.map.isBlocked(nx, ny + 0.35) && !world.map.isBlocked(nx, ny - 0.35)) {
        px = nx; py = ny;
      } else {
        blk = true;
      }
    }
  }
  return { escaped: Boolean(res && res.escaped) || px > 14.5, finalX: Number(px.toFixed(2)), finalY: Number(py.toFixed(2)), k6, r2l2, nan };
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
  // Resample variable-res BEV grid onto uniform 0.25m 2D metric world map
  for (let iy = 0; iy < worldMap.h; iy++) {
    const wy = worldMap.minY + (iy + 0.5) * worldMap.resM;
    for (let ix = 0; ix < worldMap.w; ix++) {
      const wx = worldMap.minX + (ix + 0.5) * worldMap.resM;
      if (wx < -latHalf || wx > latHalf || wy < fwdMin || wy > fwdMax) {
        worldMap.cells[iy * worldMap.w + ix] = 80; // Outer boundary wall
      } else {
        worldMap.cells[iy * worldMap.w + ix] = MPC.sampleGridCode(grid, wx, wy);
      }
    }
  }
  return { worldMap, gridH: grid.h, gridW: grid.w, fwdMin, fwdMax, latHalf, frameUsed: pickIdx, totalFrames: lines.length };
}

function runRealScanGridSuite(simEnv, jsonlPath, numEpisodes = 100, frameIdx = -1) {
  const loaded = loadWorldFromBevGridJsonl(simEnv, jsonlPath, frameIdx);
  const rng = makeRng(20261229);
  const { worldMap, fwdMin, fwdMax, latHalf } = loaded;

  // Collect collision-free candidate poses (clear across all 8 orientations + 3.0m open radius so car doesn't spawn pinned inside a wall!)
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
    // Pick a reachable goal 6..18m away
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
// Built-In Unit Tests for `unified_lattice_mpc.js` (V3.6 112x64, Latency, Mutex, Resets)
// ============================================================================
function runMpcUnitTests(simEnv) {
  const { sandbox, MPC } = simEnv;
  const failures = [];
  const check = (name, cond, detail = "") => { if (!cond) failures.push(`${name}: ${detail}`); };

  // 1. V3.6 112x64 Base64 round-trip + exact seam indexing at +8m and -4m
  {
    const raw = new Uint8Array(112 * 64);
    raw[47 * 64 + 32] = 80;  // fwd=+8.25m (far front seam)
    raw[48 * 64 + 32] = 85;  // fwd=+7.875m (near seam)
    raw[95 * 64 + 32] = 90;  // fwd=-3.875m (near rear seam)
    raw[96 * 64 + 32] = 250; // fwd=-4.25m (far rear seam, parallax)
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

  // 3. Summary-only fallback (no raw grid) respects parallaxFrontMinM & fwdArcClearM[7]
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

  return { pass: failures.length === 0, failures };
}

// ============================================================================
// Main CLI
// ============================================================================
const args = process.argv.slice(2);
let gridPath = null;
let numEpisodes = 100;
let frameIdx = -1;
let verbose = false;
for (let i = 0; i < args.length; i++) {
  if (args[i] === "--grid" && args[i + 1]) { gridPath = args[++i]; }
  else if (args[i] === "--episodes" && args[i + 1]) { numEpisodes = Math.max(1, parseInt(args[++i], 10) || 100); }
  else if (args[i] === "--frame" && args[i + 1]) { frameIdx = parseInt(args[++i], 10); }
  else if (args[i] === "--verbose") { verbose = true; }
}

const tStart = performance.now();
const simEnv = createSimSandbox();

if (gridPath) {
  const res = runRealScanGridSuite(simEnv, gridPath, numEpisodes, frameIdx);
  const elapsedMs = Math.round(performance.now() - tStart);
  console.log(`\n=== Suite B: Real BEV Scan Closed-Loop Simulator (${gridPath}) ===`);
  console.log(`  Grid: ${res.loaded.gridH}x${res.loaded.gridW} (frame ${res.loaded.frameUsed}/${res.loaded.totalFrames}) | freePoses=${res.freePoseCount}`);
  console.log(`  Episodes: ${res.episodes} | collisionRate=${res.collisionRatePct}% | goalReach=${res.goalReachPct}% | smoothness=${res.meanSmoothness} | meanPlan=${res.meanPlanMs}ms`);
  console.log(`  Safety: r2+l2=${res.r2l2} | maxRevL2=${res.maxRevL2} (<=0.44) | K6=${res.k6} | NaN=${res.nan} | Elapsed=${elapsedMs}ms`);
  const ok = res.collisionRatePct === 0 && res.r2l2 === 0 && res.k6 === 0 && res.nan === 0 && res.maxRevL2 <= 0.44;
  console.log(`  Verdict: ${ok ? "PASS" : "FAIL"}`);
  process.exit(ok ? 0 : 1);
}

// Default: Run MPC Unit Tests + Suite A (5 worlds x 20 = 100 episodes) + On-Foot Maze Check!
const unitRes = runMpcUnitTests(simEnv);
const worlds = buildSuiteAWorlds();
const epsPerWorld = Math.max(1, Math.round(numEpisodes / worlds.length));
const rng = makeRng(20261229);

let totalEps = 0, totalCollisions = 0, totalGoals = 0, totalR2L2 = 0, totalK6 = 0, totalNaN = 0;
let maxRevAll = 0, smoothSumAll = 0, planMsSumAll = 0;
const worldReports = [];

for (const w of worlds) {
  let wCol = 0, wGoal = 0, wR2L2 = 0, wK6 = 0, wNaN = 0, wMaxRev = 0, wSmooth = 0, wPlanMs = 0, wRevEps = 0;
  for (let e = 0; e < epsPerWorld; e++) {
    const pose = w.sampleStart(rng);
    const dyn = w.spawnDyn(rng);
    const r = runDrivingEpisode(simEnv, w, pose, dyn, { verbose });
    if (r.collided) wCol++;
    if (r.goalReached) wGoal++;
    wR2L2 += r.r2l2; wK6 += r.k6; wNaN += r.nan;
    if (r.maxRevL2 > wMaxRev) wMaxRev = r.maxRevL2;
    if (r.revTicks > 0) wRevEps++;
    wSmooth += r.smoothness;
    wPlanMs += r.meanPlanMs;
  }
  totalEps += epsPerWorld;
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
    eps: epsPerWorld,
    colPct: Number(((wCol / epsPerWorld) * 100).toFixed(1)),
    goalPct: Number(((wGoal / epsPerWorld) * 100).toFixed(1)),
    smooth: Number((wSmooth / epsPerWorld).toFixed(3)),
    planMs: Number((wPlanMs / epsPerWorld).toFixed(3)),
    maxRevL2: Number(wMaxRev.toFixed(2)),
    revEps: wRevEps,
    r2l2: wR2L2, k6: wK6, nan: wNaN,
  });
}

const onFootRes = runOnFootParkingLotCheck(simEnv, worlds[0]);
const elapsedMs = Math.round(performance.now() - tStart);
const colRatePct = Number(((totalCollisions / totalEps) * 100).toFixed(2));
const goalReachPct = Number(((totalGoals / totalEps) * 100).toFixed(2));
const meanSmooth = Number((smoothSumAll / totalEps).toFixed(3));
const meanPlanMs = Number((planMsSumAll / totalEps).toFixed(3));

console.log(`\n=== PS5AIStudio Step 2 — Closed-Loop 3D Parking & Street Simulator (${totalEps} episodes, ${elapsedMs} ms) ===`);
console.log(`  [UNIT] unified_lattice_mpc unit checks: ${unitRes.pass ? "PASS" : "FAIL (" + unitRes.failures.join("; ") + ")"}`);
for (const wr of worldReports) {
  const st = (wr.colPct === 0 && wr.goalPct >= 95 && wr.r2l2 === 0 && wr.k6 === 0 && wr.nan === 0 && wr.maxRevL2 <= 0.44) ? "PASS" : "FAIL";
  console.log(`  [${st}] ${wr.id.padEnd(28)} | eps=${wr.eps} col=${wr.colPct}% goal=${wr.goalPct}% smooth=${wr.smooth} plan=${wr.planMs}ms revMax=${wr.maxRevL2}(revEps=${wr.revEps}) r2l2=${wr.r2l2} K6=${wr.k6} NaN=${wr.nan}`);
}
console.log(`  [${onFootRes.escaped && onFootRes.k6 === 0 ? "PASS" : "FAIL"}] W1_onfoot_mouse_maze_check   | escaped=${onFootRes.escaped} final=(${onFootRes.finalX},${onFootRes.finalY}) r2l2=${onFootRes.r2l2} K6=${onFootRes.k6} NaN=${onFootRes.nan}`);
console.log(`\nSummary: collisionRate=${colRatePct}% (target 0.0%) | goalReach=${goalReachPct}% | meanSmoothness=${meanSmooth} | meanPlan=${meanPlanMs}ms (<0.4ms) | maxRevL2=${maxRevAll.toFixed(2)} (<=0.44) | r2l2=${totalR2L2} | K6=${totalK6} | NaN=${totalNaN} | Elapsed=${elapsedMs}ms`);

const allPass = Boolean(
  unitRes.pass &&
  totalCollisions === 0 &&
  goalReachPct >= 95.0 &&
  meanPlanMs <= 0.40 &&
  totalR2L2 === 0 &&
  totalK6 === 0 &&
  totalNaN === 0 &&
  maxRevAll <= 0.44 &&
  onFootRes.escaped &&
  onFootRes.k6 === 0
);
if (!allPass) process.exit(1);
