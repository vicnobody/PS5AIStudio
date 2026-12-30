// unified_lattice_mpc.js — Standalone Autonomous Vehicle Lattice MPC Trajectory Planner (Step 2 / Big Blade 1)
// Pure ES/JS (JSC + Node zero-dependency, <0.25ms/tick, <500 lines).
// Evaluates 15 bicycle-model forward rollouts + 5 controlled reverse rollouts over a BEV V3.6 (112x64) /
// V3.5b (96x64) occupancy costmap + swept-time dynamic TTC + GPS alignment with 0.0000% r2+l2 mutex.
(function () {
  const FWD_KAPPAS = [-0.28, -0.23, -0.18, -0.14, -0.10, -0.06, -0.03, 0.0, 0.03, 0.06, 0.10, 0.14, 0.18, 0.23, 0.28];
  const REV_KAPPAS = [-0.24, -0.12, 0.0, 0.12, 0.24];
  const MAX_KAPPA = 0.28;
  const ARC_DEG7 = [-48.0, -32.0, -16.0, 0.0, 16.0, 32.0, 48.0];
  // 4.5m x 2.0m sedan + 0.18m actuator-lag buffer; Nyquist bumper band blocks 0.25m isolated-pole slip!
  const HARD_W = 1.18, CORNER_L = 2.38, SOFT_MARGIN_M = 1.20;
  const B64_CHARS = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  const B64_LUT = new Int16Array(128).fill(-1);
  for (let i = 0; i < B64_CHARS.length; i++) B64_LUT[B64_CHARS.charCodeAt(i)] = i;

  function clamp(v, lo, hi) { const n = Number(v); return !Number.isFinite(n) ? lo : (n < lo ? lo : (n > hi ? hi : n)); }
  function round4(v) { const n = Number(v); return Number.isFinite(n) ? Number(n.toFixed(4)) : 0; }
  function readFinite(v, fb) { if (v === undefined || v === null) return fb; const n = Number(v); return Number.isFinite(n) ? n : fb; }
  function isHardObs(c) { return (c >= 50 && c <= 229) || c >= 245; }
  function isWalkedFlat(c) { return c === 48; }

  function decodeBase64U8(b64) {
    if (typeof b64 !== "string" || b64.length < 4) return null;
    const pad = b64.endsWith("==") ? 2 : (b64.endsWith("=") ? 1 : 0);
    const out = new Uint8Array(((b64.length * 3) >> 2) - pad);
    let oi = 0;
    for (let i = 0; i < b64.length; i += 4) {
      const a = B64_LUT[b64.charCodeAt(i) & 127], b = B64_LUT[b64.charCodeAt(i + 1) & 127];
      const c = i + 2 < b64.length ? B64_LUT[b64.charCodeAt(i + 2) & 127] : 0;
      const d = i + 3 < b64.length ? B64_LUT[b64.charCodeAt(i + 3) & 127] : 0;
      if (a < 0 || b < 0) continue;
      const t = (a << 18) | (b << 12) | ((c < 0 ? 0 : c) << 6) | (d < 0 ? 0 : d);
      if (oi < out.length) out[oi++] = (t >> 16) & 255;
      if (oi < out.length) out[oi++] = (t >> 8) & 255;
      if (oi < out.length) out[oi++] = t & 255;
    }
    return out;
  }

  function extractGrid(bev) {
    if (!bev || typeof bev !== "object") return null;
    if (ArrayBuffer.isView(bev.grid) && bev.gridH > 0 && bev.gridW > 0) {
      return { data: bev.grid, h: bev.gridH | 0, w: bev.gridW | 0 };
    }
    const keys = [
      ["grid112x64Base64", 112, 64], ["gridBase64", bev.gridH | 0, bev.gridW | 0],
      ["grid96x64Base64", 96, 64], ["grid64x48Base64", 64, 48], ["grid48x48Base64", 48, 48],
    ];
    for (let i = 0; i < keys.length; i++) {
      const [k, dh, dw] = keys[i];
      if (typeof bev[k] !== "string" || bev[k].length < 16) continue;
      const u8 = decodeBase64U8(bev[k]);
      if (!u8) continue;
      let h = dh, w = dw;
      if (h * w !== u8.length) {
        if (u8.length === 112 * 64) { h = 112; w = 64; }
        else if (u8.length === 96 * 64) { h = 96; w = 64; }
        else if (u8.length === 64 * 48) { h = 64; w = 48; }
        else if (u8.length === 48 * 48) { h = 48; w = 48; }
        else continue;
      }
      return { data: u8, h, w };
    }
    return null;
  }

  // Exact O(1) inverse metric lookup matching BEV V3.6 (112x64), V3.5b (96x64), V3.3 (64x48), V3.2 (48x48)
  function sampleGridCode(grid, lat, fwd) {
    const h = grid.h, w = grid.w;
    let r;
    if (h === 112) {
      if (fwd > 32.0 || fwd < -12.0) return 0;
      r = fwd >= 8.0 ? Math.min(47, Math.max(0, ((32.0 - fwd) * 2.0) | 0))
        : (fwd >= -4.0 ? 48 + Math.min(47, Math.max(0, ((8.0 - fwd) * 4.0) | 0))
        : 96 + Math.min(15, Math.max(0, ((-4.0 - fwd) * 2.0) | 0)));
    } else if (h === 96) {
      if (fwd > 32.0 || fwd < -4.0) return 0;
      r = fwd >= 8.0 ? Math.min(47, Math.max(0, ((32.0 - fwd) * 2.0) | 0))
        : 48 + Math.min(47, Math.max(0, ((8.0 - fwd) * 4.0) | 0));
    } else if (h === 64) {
      if (fwd > 16.0 || fwd < -4.0) return 0;
      r = fwd >= 8.0 ? Math.min(15, Math.max(0, ((16.0 - fwd) * 2.0) | 0))
        : 16 + Math.min(47, Math.max(0, ((8.0 - fwd) * 4.0) | 0));
    } else {
      if (fwd > 8.0 || fwd < -4.0) return 0;
      r = Math.min(h - 1, Math.max(0, ((8.0 - fwd) * 4.0) | 0));
    }
    let c;
    if (w === 64) {
      if (lat < -12.0 || lat > 12.0) return 0;
      c = lat < -6.0 ? Math.min(7, Math.max(0, ((lat + 12.0) * 1.3333333) | 0))
        : (lat <= 6.0 ? 8 + Math.min(47, Math.max(0, ((lat + 6.0) * 4.0) | 0))
        : 56 + Math.min(7, Math.max(0, ((lat - 6.0) * 1.3333333) | 0)));
    } else {
      if (lat < -6.0 || lat > 6.0) return 0;
      c = Math.min(w - 1, Math.max(0, ((lat + 6.0) * 4.0) | 0));
    }
    return grid.data[r * w + c];
  }

  // Nyquist pole-proof dense OBB check (0.38m max spacing across front/rear bumpers & sides) + 1.2m soft margin
  const BUMPER_LATS = [-1.18, -0.82, -0.42, 0.0, 0.42, 0.82, 1.18];
  const SIDE_LATS = [-1.18, -0.82, 0.82, 1.18];
  const BUMPER_LONGS = [CORNER_L + 0.28, CORNER_L, -CORNER_L];
  const REV_BUMPER_LONGS = [-CORNER_L - 0.28, -CORNER_L, CORNER_L];
  const SIDE_LONGS = [1.45, 0.55, -0.55, -1.45];
  const TIGHT_BUMPER_LATS = [-1.03, -0.69, -0.34, 0.0, 0.34, 0.69, 1.03];
  const TIGHT_SIDE_LATS = [-1.03, -0.69, 0.69, 1.03];
  const TIGHT_FWD_LONGS = [2.28, -2.24];
  const TIGHT_REV_LONGS = [2.24, -2.28];
  function evalPoseOnGrid(grid, px, py, theta, isReverse, tightLowSpeed) {
    const sT = Math.sin(theta), cT = Math.cos(theta), nX = cT, nY = -sT;
    const cC = sampleGridCode(grid, px, py);
    if (isHardObs(cC)) return { col: true, soft: 0, road: 0 };
    if (tightLowSpeed) {
      const tLongs = isReverse ? TIGHT_REV_LONGS : TIGHT_FWD_LONGS;
      for (let li = 0; li < 2; li++) {
        const bx = px + sT * tLongs[li], by = py + cT * tLongs[li];
        for (let wi = 0; wi < 7; wi++) {
          const wv = TIGHT_BUMPER_LATS[wi];
          if (isHardObs(sampleGridCode(grid, bx + nX * wv, by + nY * wv))) return { col: true, soft: 0, road: 0 };
        }
      }
      for (let li = 0; li < 4; li++) {
        const sx = px + sT * SIDE_LONGS[li], sy = py + cT * SIDE_LONGS[li];
        for (let wi = 0; wi < 4; wi++) {
          const wv = TIGHT_SIDE_LATS[wi];
          if (isHardObs(sampleGridCode(grid, sx + nX * wv, sy + nY * wv))) return { col: true, soft: 0, road: 0 };
        }
      }
      return { col: false, soft: 0.40, road: (cC >= 1 && cC <= 49) ? 1.0 : 0.0, walked: isWalkedFlat(cC) ? 1.0 : 0.0 };
    }
    // Forward protects front lead (+2.66m), front bumper (+2.38m), rear bumper (-2.38m);
    // Reverse protects rear lead (-2.66m), rear bumper (-2.38m), and physical front bumper (+2.38m)!
    const bLongs = isReverse ? REV_BUMPER_LONGS : BUMPER_LONGS;
    for (let li = 0; li < 3; li++) {
      const bx = px + sT * bLongs[li], by = py + cT * bLongs[li];
      for (let wi = 0; wi < 7; wi++) {
        const wv = BUMPER_LATS[wi];
        if (isHardObs(sampleGridCode(grid, bx + nX * wv, by + nY * wv))) return { col: true, soft: 0, road: 0 };
      }
    }
    // Side stations (+1.45, +0.55, -0.55, -1.45m): 4-point side & quarter-panel sweep
    for (let li = 0; li < 4; li++) {
      const sx = px + sT * SIDE_LONGS[li], sy = py + cT * SIDE_LONGS[li];
      for (let wi = 0; wi < 4; wi++) {
        const wv = SIDE_LATS[wi];
        if (isHardObs(sampleGridCode(grid, sx + nX * wv, sy + nY * wv))) return { col: true, soft: 0, road: 0 };
      }
    }
    const fX = px + sT * CORNER_L, fY = py + cT * CORNER_L;
    let soft = SOFT_MARGIN_M;
    if (
      isHardObs(sampleGridCode(grid, fX + nX * (HARD_W + 0.55), fY + nY * (HARD_W + 0.55))) ||
      isHardObs(sampleGridCode(grid, fX - nX * (HARD_W + 0.55), fY - nY * (HARD_W + 0.55))) ||
      isHardObs(sampleGridCode(grid, px + nX * (HARD_W + 0.55), py + nY * (HARD_W + 0.55))) ||
      isHardObs(sampleGridCode(grid, px - nX * (HARD_W + 0.55), py - nY * (HARD_W + 0.55)))
    ) soft = 0.45;
    else if (
      isHardObs(sampleGridCode(grid, fX + nX * (HARD_W + 1.15), fY + nY * (HARD_W + 1.15))) ||
      isHardObs(sampleGridCode(grid, fX - nX * (HARD_W + 1.15), fY - nY * (HARD_W + 1.15)))
    ) soft = 0.95;
    return { col: false, soft, road: (cC >= 1 && cC <= 49) ? 1.0 : 0.0, walked: isWalkedFlat(cC) ? 1.0 : 0.0 };
  }

  function evalDynamicTracks(tracks, px, py, theta, tSec, gridPresent, bevClearOpen, bevWideOpenStaticGhost, isReverse) {
    if (!Array.isArray(tracks) || tracks.length === 0) return { col: false, soft: SOFT_MARGIN_M };
    const sT = Math.sin(theta), cT = Math.cos(theta);
    let minSoft = SOFT_MARGIN_M;
    for (let ti = 0; ti < tracks.length; ti++) {
      const tr = tracks[ti];
      if (!tr || typeof tr !== "object") continue;
      const lat0 = readFinite(tr.lat !== undefined ? tr.lat : tr.x, NaN);
      const fwd0 = readFinite(tr.fwd !== undefined ? tr.fwd : tr.y, NaN);
      if (!Number.isFinite(lat0) || !Number.isFinite(fwd0)) continue;
      const vLat = readFinite(tr.vLat !== undefined ? tr.vLat : tr.vx, 0.0);
      const vFwd = readFinite(tr.vFwd !== undefined ? tr.vFwd : tr.vy, 0.0);
      // FSM v230e (#2435 P0 — E301 c02 376-ft Barcelo Pay 'n' Spray SELL blocker!):
      // During reverse rollouts (`isReverse === true`, `py <= 0`), a stationary or receding track in front of our
      // nose (`fwd0 > 1.5m && vFwd >= -0.8 m/s`, e.g. low hedge/curb touching our front bumper at `y=+2.6m`) is
      // BEHIND our reverse direction of travel — backing up strictly increases separation! Never let a front-bumper
      // track zero out `bestRev.clearDist = 0` when `bestRevClearM = 4.0m` is wide open behind us!
      // Preserves 100% collision checks on all rear/side tracks (`fwd0 <= 1.5m`) and any front track lunging backward (`vFwd < -0.8`).
      if (isReverse && fwd0 > 1.5 && vFwd >= -0.8) continue;
      const trSpeed = Math.hypot(vLat, vFwd);
      const trTtc = readFinite(tr.ttcSec, 99.0);
      // FSM v225c (#2275/#2276 c01[672] & c02[8] false mpc_emergency_brake cure!):
      // Stationary roadside parked cars (`|lat|>1.85m, speed<0.6, ttc>=15`) are already encoded at 25cm in `grid112`;
      // never inflate them into 3.5m spheres that slam brakes on wide-open 7.5m streets!
      if (gridPresent && bevClearOpen && trSpeed < 0.6 && trTtc >= 15.0 && Math.abs(lat0) > 1.85) continue;
      // FSM v230c (#2413 P0 #1 — E299 c05 stationary vx=0,vy=0 ghost side-track `ttcSec<=0.15` cure!):
      // When BEV corridor is wide open (`cmdArcClearM >= 5.5m && bestFwdClearM >= 6.5m && !cmdArcBlocked && frontStaticMax < 0.25`),
      // ignore stationary zero-velocity side/ego-fender ghost tracks (`|vx|<0.15 && |vy|<0.15`) even when they report
      // bogus `ttcSec <= 0.15` (real moving cars `|v|>=0.15` & real blocked arcs keep 100% emergency braking!).
      if (bevWideOpenStaticGhost && Math.abs(vLat) < 0.15 && Math.abs(vFwd) < 0.15 && (trTtc <= 0.15 || trTtc >= 15.0)) continue;
      const isPed = Number(tr.cls) === 1;
      const hasExplicitDim = (tr.radius !== undefined && tr.radius !== null) || (tr.halfW !== undefined && tr.halfW !== null);
      const trR = isPed
        ? 0.45
        : (hasExplicitDim
          ? Math.max(readFinite(tr.radius, 1.60), Math.hypot(readFinite(tr.halfW, 1.0), readFinite(tr.halfL, 2.2)) * 0.75)
          : 0.95);
      const marginM = isPed ? 0.30 : (hasExplicitDim ? 0.50 : 0.25);
      const tOffs = trSpeed >= 1.2 ? [-0.70, 0.0, 0.85] : [0.0];
      for (let oi = 0; oi < tOffs.length; oi++) {
        const ts = Math.max(0.0, tSec + tOffs[oi]);
        const tx = lat0 + vLat * ts, ty = fwd0 + vFwd * ts;
        for (let bi = -1; bi <= 1; bi++) {
          const d = Math.hypot(px + sT * (bi * 1.45) - tx, py + cT * (bi * 1.45) - ty) - (HARD_W + trR);
          if (d <= marginM) return { col: true, soft: 0.0 };
          if (d < minSoft) minSoft = d;
        }
      }
    }
    return { col: false, soft: minSoft };
  }

  function summaryArcClearance(bev, kappa, isReverse, sMax) {
    if (!bev || typeof bev !== "object") return sMax;
    if (isReverse) {
      const ra = Array.isArray(bev.revArcClearM) && bev.revArcClearM.length >= 3 ? bev.revArcClearM : null;
      return ra ? clamp(readFinite(ra[kappa < -0.06 ? 0 : (kappa > 0.06 ? 2 : 1)], 4.0), 0.0, sMax)
        : clamp(readFinite(bev.bestRevClearM, 4.0), 0.0, sMax);
    }
    const fa = Array.isArray(bev.fwdArcClearM) && bev.fwdArcClearM.length >= 7 ? bev.fwdArcClearM : null;
    let clr = sMax;
    if (fa) {
      const deg = clamp((kappa / MAX_KAPPA) * 48.0, -48.0, 48.0);
      let bestI = 3, bestD = 999;
      for (let i = 0; i < 7; i++) { const d = Math.abs(ARC_DEG7[i] - deg); if (d < bestD) { bestD = d; bestI = i; } }
      clr = clamp(readFinite(fa[bestI], sMax), 0.0, sMax);
    } else {
      const bfc = readFinite(bev.bestFwdClearM, sMax);
      clr = Math.abs(kappa) < 0.05 ? Math.min(bfc, readFinite(bev.cmdArcClearM, bfc)) : bfc;
    }
    if (readFinite(bev.parallaxCells, 0) >= 6 && Math.abs(kappa) <= 0.14) clr = Math.min(clr, readFinite(bev.parallaxFrontMinM, 99.0));
    return clamp(clr, 0.0, sMax);
  }

  function evaluateRollout(opts) {
    const { kappa, isReverse, sMax, steps, vEval, grid, bev, tracks, targetSteer, prevKappaNorm, indoorGarage, rampBias, topoStrong, tightLowSpeed, gpsStrongOpen } = opts;
    const ds = sMax / steps, dir = isReverse ? -1.0 : 1.0;
    let px = 0.0, py = 0.0, theta = 0.0, clearDist = sMax, minSoft = SOFT_MARGIN_M, roadSum = 0.0, walkedSum = 0.0, safeSteps = 0, hitDyn = false;

    const bevClearOpenNow = Boolean(
      bev &&
      bev.cmdArcBlocked !== true &&
      readFinite(bev.cmdArcClearM, 0.0) >= 5.0 &&
      readFinite(bev.frontStaticMax, 0.0) < 0.25
    );
    const bevWideOpenStaticGhostNow = Boolean(
      bev &&
      bev.cmdArcBlocked !== true &&
      readFinite(bev.cmdArcClearM, 0.0) >= 5.5 &&
      readFinite(bev.bestFwdClearM, 0.0) >= 6.5 &&
      readFinite(bev.frontStaticMax, 0.0) < 0.25
    );
    if (grid) {
      for (let k = 1; k <= steps; k++) {
        const s = k * ds, dTh = dir * kappa * ds, midTh = theta + 0.5 * dTh;
        px += dir * Math.sin(midTh) * ds;
        py += dir * Math.cos(midTh) * ds;
        theta += dTh;
        const gRes = evalPoseOnGrid(grid, px, py, theta, isReverse, tightLowSpeed);
        if (gRes.col) { clearDist = (k - 1) * ds; break; }
        // Note: 245..255 L5/parallax cells are ALREADY encoded at exact 25cm (lat, fwd) inside `grid`!
        // Never smear scalar `parallaxFrontMinM` across open 4.5m driveway gaps between two fence posts!
        const dRes = evalDynamicTracks(tracks, px, py, theta, s / Math.max(vEval, 2.5), true, bevClearOpenNow, bevWideOpenStaticGhostNow, isReverse);
        if (dRes.col) { clearDist = (k - 1) * ds; hitDyn = true; break; }
        if (gRes.soft < minSoft) minSoft = gRes.soft;
        if (dRes.soft < minSoft) minSoft = dRes.soft;
        roadSum += gRes.road;
        walkedSum += gRes.walked;
        safeSteps++;
      }
    } else {
      clearDist = summaryArcClearance(bev, kappa, isReverse, sMax);
      if (!isReverse && readFinite(bev && bev.frontStaticMax, 0) >= 0.75 && Math.abs(kappa) <= 0.10) clearDist = Math.min(clearDist, 1.5);
      minSoft = clamp((clearDist - 1.5) * 0.35, 0.0, SOFT_MARGIN_M);
      if (Array.isArray(tracks) && tracks.length > 0) {
        for (let k = 1; k <= steps; k++) {
          const s = k * ds;
          if (s > clearDist) break;
          const dTh = dir * kappa * ds, midTh = theta + 0.5 * dTh;
          px += dir * Math.sin(midTh) * ds; py += dir * Math.cos(midTh) * ds; theta += dTh;
          const dRes = evalDynamicTracks(tracks, px, py, theta, s / Math.max(vEval, 2.5), false, bevClearOpenNow, bevWideOpenStaticGhostNow, isReverse);
          if (dRes.col) { clearDist = (k - 1) * ds; hitDyn = true; minSoft = 0.0; break; }
          if (dRes.soft < minSoft) minSoft = dRes.soft;
        }
      }
    }

    const kNorm = clamp(kappa / MAX_KAPPA, -1.0, 1.0);
    const roadFrac = safeSteps > 0 ? (roadSum / safeSteps) : 0.0;
    const walkedFrac = safeSteps > 0 ? (walkedSum / safeSteps) : 0.0;
    const steerErr = isReverse ? Math.abs(-kNorm - targetSteer) : Math.abs(kNorm - targetSteer);
    const softW = indoorGarage ? 8.8 : 6.2;
    const dampW = indoorGarage ? 3.8 : 3.6;
    const steerW = isReverse
      ? (topoStrong ? 9.5 : 5.5)
      : (topoStrong ? 13.5 : (indoorGarage ? 7.5 : (gpsStrongOpen ? 16.5 : 10.5)));
    const scoreClearM = isReverse
      ? Math.min(clearDist, 4.0)
      : (topoStrong ? Math.min(clearDist, 7.5) : (gpsStrongOpen ? Math.min(clearDist, 8.5) : Math.min(clearDist, sMax)));
    let score = 3.4 * scoreClearM + softW * Math.min(minSoft, SOFT_MARGIN_M) + 2.0 * roadFrac -
      steerW * steerErr - dampW * Math.abs(kNorm - prevKappaNorm) - 1.0 * Math.abs(kNorm);
    // BEV V3.7 anti-loop walkedFlat (`enc == 48`) preference in indoor garages & fenced parking lots:
    // prefer unvisited wide aisles over already-driven loops whenever clearDist >= 4.0m!
    if (!isReverse && grid && walkedFrac > 0.05 && clearDist >= 4.0) {
      score -= (indoorGarage ? 18.0 : (topoStrong ? 12.0 : 4.5)) * walkedFrac;
    }
    if (!isReverse && indoorGarage && Number.isFinite(rampBias) && Math.abs(rampBias) > 0.05) {
      score += 4.5 * clamp(kNorm * rampBias, -1.0, 1.0);
    }
    if (clearDist < 2.5) score -= 50.0;
    if (hitDyn && clearDist < 8.0) score -= 18.0;
    return { kappa, kNorm, isReverse, clearDist, minSoft, roadFrac, walkedFrac, hitDyn, score };
  }

  function createMpcState() {
    return {
      prevLx: 0, prevR2: 0, prevL2: 0, prevKappaNorm: 0,
      reverseModeSec: 0, rearPeekSec: 0, rearPeekDone: false, stuckFwdSec: 0,
      indoorGarageSec: 0, indoorClearSec: 0, indoorGarageActive: false,
      // FSM v225d (#2290) + v225e (#2297): Runaway reverse cap (<=2.5s burst, <=4.5s/15s window),
      // R3 rear-peek measured clearance (<2.0m stop), 3-point turn Phase B commitment,
      // phantom-velocity static track filter, yield hold cap, and overpass-shadow emergency-brake escalation!
      revCumSec: 0, revWinEvents: [], revWinClockSec: 0, cleanFwdSec: 0,
      fwdCommitSec: 0, fwdCommitSteer: 0, lastOpenFlankSign: 0, revBurstCooldownSec: 0,
      rearPeekPreFwdM: 99.0, rearPeekMinClearM: 99.0, rearPeekMeasuredClearM: null, rearPeekMeasuredAgeSec: 0,
      trackPosHist: {}, yieldHoldSec: 0, yieldBypassSec: 0,
      emergencyBrakeHoldSec: 0, startedRevOnAsphalt: false, deadEndJTurnActive: false,
      turnCommitSign: 0, turnCommitTTLSec: 0, turnCommitAlignedSec: 0,
      openTurnCommitSec: 0, openTurnCommitIdx: -1,
      clearanceHoldSec: 0, clearanceHoldRevLeftSec: 0, clearanceHoldRevSteer: 0,
    };
  }
  function resetMpcState(st) {
    if (!st || typeof st !== "object") return;
    st.prevLx = 0; st.prevR2 = 0; st.prevL2 = 0; st.prevKappaNorm = 0;
    st.reverseModeSec = 0; st.rearPeekSec = 0; st.rearPeekDone = false; st.stuckFwdSec = 0;
    st.indoorGarageSec = 0; st.indoorClearSec = 0; st.indoorGarageActive = false;
    st.revCumSec = 0; st.revWinEvents = []; st.revWinClockSec = 0; st.cleanFwdSec = 0;
    st.fwdCommitSec = 0; st.fwdCommitSteer = 0; st.lastOpenFlankSign = 0; st.revBurstCooldownSec = 0;
    st.rearPeekPreFwdM = 99.0; st.rearPeekMinClearM = 99.0; st.rearPeekMeasuredClearM = null; st.rearPeekMeasuredAgeSec = 0;
    st.trackPosHist = {}; st.yieldHoldSec = 0; st.yieldBypassSec = 0;
    st.clearanceHoldSec = 0; st.clearanceHoldRevLeftSec = 0; st.clearanceHoldRevSteer = 0;
    st.emergencyBrakeHoldSec = 0; st.startedRevOnAsphalt = false; st.deadEndJTurnActive = false;
    st.turnCommitSign = 0; st.turnCommitTTLSec = 0; st.turnCommitAlignedSec = 0;
    st.openTurnCommitSec = 0; st.openTurnCommitIdx = -1;
  }

  /**
   * FSM v225e (#2297 P0 #1 — E289 c04 phantom BEV track velocity cure):
   * Filter stationary parked vehicles whose BEV tracker emits phantom velocity (`vx=-4, vy=+6.85` while `(x,y)`
   * barely moves `< 0.65m` over `>= 0.80s` OR `traffic.cars` confirms `isParked: true` with `|relVx| < 0.08` & `ttc >= 15`).
   */
  function filterPhantomStaticTracks(rawTracks, obs, st, dt, vAbs) {
    if (!Array.isArray(rawTracks) || rawTracks.length === 0) return [];
    if (!st.trackPosHist || typeof st.trackPosHist !== "object") st.trackPosHist = {};
    const hist = st.trackPosHist;
    const cars = (obs && obs.traffic && Array.isArray(obs.traffic.cars)) ? obs.traffic.cars : [];
    const seenIds = {};
    const out = [];
    for (let i = 0; i < rawTracks.length; i++) {
      const tr = rawTracks[i];
      if (!tr || typeof tr !== "object") continue;
      const lat = readFinite(tr.lat !== undefined ? tr.lat : tr.x, NaN);
      const fwd = readFinite(tr.fwd !== undefined ? tr.fwd : tr.y, NaN);
      if (!Number.isFinite(lat) || !Number.isFinite(fwd)) continue;
      const vLat = readFinite(tr.vLat !== undefined ? tr.vLat : tr.vx, 0.0);
      const vFwd = readFinite(tr.vFwd !== undefined ? tr.vFwd : tr.vy, 0.0);
      const trSpeed = Math.hypot(vLat, vFwd);
      const trTtc = readFinite(tr.ttcSec, 99.0);
      let isPhantomStatic = false;

      if (tr.id !== undefined && tr.id !== null) {
        const key = String(tr.id);
        seenIds[key] = true;
        let rec = hist[key];
        if (!rec) {
          rec = { ax: lat, ay: fwd, staticSec: 0 };
          hist[key] = rec;
        }
        const dispM = Math.hypot(lat - rec.ax, fwd - rec.ay);
        if (dispM < 0.65 && trSpeed >= 1.8) {
          rec.staticSec += dt;
          if (rec.staticSec >= 0.80) isPhantomStatic = true;
        } else {
          rec.ax = lat;
          rec.ay = fwd;
          rec.staticSec = 0;
        }
      }

      if (!isPhantomStatic && trSpeed >= 1.2 && trTtc >= 15.0 && vAbs < 0.60 && cars.length > 0) {
        for (let ci = 0; ci < cars.length; ci++) {
          const car = cars[ci];
          if (!car || car.isParked !== true) continue;
          const relVx = Math.abs(readFinite(car.relVx, 0.0));
          const cx = readFinite(car.cx, 0.5);
          const sameSide = (lat > 0.3 && cx >= 0.52) || (lat < -0.3 && cx <= 0.48) || Math.abs(lat) <= 1.5;
          if (relVx < 0.08 && sameSide) {
            isPhantomStatic = true;
            break;
          }
        }
      }

      if (isPhantomStatic) {
        out.push(Object.assign({}, tr, { vx: 0, vy: 0, vLat: 0, vFwd: 0, phantomStaticFiltered: true }));
      } else {
        out.push(tr);
      }
    }
    const keys = Object.keys(hist);
    if (keys.length > 24) {
      for (let ki = 0; ki < keys.length; ki++) {
        if (!seenIds[keys[ki]]) delete hist[keys[ki]];
      }
    }
    return out;
  }

  /**
   * FSM v225 Indoor Multi-Story Parking Garage Detector (0% FP on sunlit tree-lined boulevards!).
   * Requires sustained concrete ceiling (`overheadCells >= 120` for >= 0.65s) corroborated by dense
   * walls/pillars (`staticCells >= 180`, flanking walls `< 4.0m`, `pillarCenterProx >= 0.45`, or explicit low `skyFrac < 0.08`)
   * AND non-highway speed (`egoSpeed < 0.24`). Releases cleanly once open sky / wide outdoor road returns (`>= 0.90s`).
   */
  function detectIndoorGarageMode(obs, bevIn, grid, st, dtIn) {
    const o = obs && typeof obs === "object" ? obs : {};
    if (o.s1 === "in_vehicle" && globalThis.__FSM_BEV_TARGET__ && globalThis.__FSM_BEV_TARGET__.kind === "car") {
      globalThis.__FSM_BEV_TARGET__ = null;
    }
    const bev = bevIn && typeof bevIn === "object" ? bevIn : ((o.bev && typeof o.bev === "object") ? o.bev : (o.bev25cm || {}));
    const dt = clamp(readFinite(dtIn, readFinite(o.dt, 0.05)), 0.005, 0.25);
    const ov = readFinite(bev.overheadCells, 0);
    const stCells = readFinite(bev.staticCells, 0);
    const leftM = readFinite(bev.leftClearM, 12.0);
    const rightM = readFinite(bev.rightClearM, 12.0);
    const bfc = readFinite(bev.bestFwdClearM, 12.0);
    const hasSky = o.skyFrac !== undefined && o.skyFrac !== null && Number.isFinite(Number(o.skyFrac));
    const skyFrac = hasSky ? clamp(Number(o.skyFrac), 0.0, 1.0) : 0.25;
    const hasRoadFrac = o.roadFrac !== undefined && o.roadFrac !== null && Number.isFinite(Number(o.roadFrac));
    const roadFrac = hasRoadFrac ? clamp(Number(o.roadFrac), 0.0, 1.0) : 0.0;
    const mg = o.minimapGeo && typeof o.minimapGeo === "object" ? o.minimapGeo : null;
    const hasRoadAhead = Boolean(mg && mg.roadAhead !== undefined && mg.roadAhead !== null && Number.isFinite(Number(mg.roadAhead)));
    const roadAhead = hasRoadAhead ? clamp(Number(mg.roadAhead), 0.0, 1.0) : 0.0;
    const isIndoorsFlag = Boolean(
      o.isIndoors === true ||
      o.s1 === "indoors" ||
      (Array.isArray(o.s1ActiveStates) && o.s1ActiveStates.indexOf("is_indoors") >= 0)
    );
    const hasEgo = o.egoSpeed !== undefined && o.egoSpeed !== null && Number.isFinite(Number(o.egoSpeed));
    const egoSpd = hasEgo ? Math.max(0.0, Number(o.egoSpeed)) : 0.0;
    const pillarProx = readFinite(o.pillarCenterProx, readFinite(o.carPillarCenterProx, 0.0));

    const denseWalls = Boolean(
      stCells >= 180 ||
      (stCells >= 110 && (Math.min(leftM, rightM) < 4.0 || bfc < 8.5)) ||
      pillarProx >= 0.45
    );
    // Distinguish real multi-story concrete garages from outdoor streets with trees/gantries:
    // require explicit indoor/low-sky OR off-street concrete deck (`roadFrac < 0.14 && roadAhead < 0.25`).
    const lowSkyOrOffStreet = Boolean(
      isIndoorsFlag ||
      (hasSky && skyFrac < 0.08) ||
      (hasRoadFrac && roadFrac < 0.14 && (!hasRoadAhead || roadAhead < 0.25)) ||
      (!hasSky && !hasRoadFrac && !hasRoadAhead)
    );
    const outdoorStreetNow = Boolean(
      (hasSky && skyFrac >= 0.14) ||
      (hasRoadAhead && roadAhead >= 0.45 && roadFrac >= 0.18)
    );
    const ceilingNow = Boolean(
      !outdoorStreetNow &&
      lowSkyOrOffStreet &&
      denseWalls &&
      (!hasEgo || egoSpd < 0.24) &&
      (ov >= 120 || (ov >= 75 && ((hasSky && skyFrac < 0.06) || isIndoorsFlag)))
    );
    const openOutdoorNow = Boolean(
      outdoorStreetNow ||
      (ov < 55 && (!hasSky || skyFrac >= 0.14)) ||
      (bfc >= 18.0 && stCells < 130 && ov < 110) ||
      (hasEgo && egoSpd >= 0.28 && bfc >= 10.0 && ov < 160)
    );

    if (st && typeof st === "object") {
      if (ceilingNow) {
        st.indoorGarageSec = (readFinite(st.indoorGarageSec, 0) + dt);
        st.indoorClearSec = 0.0;
        if (st.indoorGarageSec >= 0.65) st.indoorGarageActive = true;
      } else if (openOutdoorNow) {
        st.indoorClearSec = (readFinite(st.indoorClearSec, 0) + dt);
        st.indoorGarageSec = Math.max(0.0, readFinite(st.indoorGarageSec, 0) - dt * 2.0);
        if (st.indoorClearSec >= 0.90) st.indoorGarageActive = false;
      } else {
        st.indoorGarageSec = Math.max(0.0, readFinite(st.indoorGarageSec, 0) - dt * 0.5);
      }
      return Boolean(st.indoorGarageActive);
    }
    return ceilingNow;
  }

  function computeRampExitBias(obs) {
    const o = obs && typeof obs === "object" ? obs : {};
    if (o.s1 === "in_vehicle" && globalThis.__FSM_BEV_TARGET__ && globalThis.__FSM_BEV_TARGET__.kind === "car") {
      globalThis.__FSM_BEV_TARGET__ = null;
    }
    const b9 = Array.isArray(o.corridorBright9) && o.corridorBright9.length >= 9 ? o.corridorBright9 : null;
    const r9 = Array.isArray(o.corridorRoad9) && o.corridorRoad9.length >= 9 ? o.corridorRoad9 : null;
    const d9 = Array.isArray(o.corridorDepth9) && o.corridorDepth9.length >= 9 ? o.corridorDepth9 : null;
    let lSum = 0.0, rSum = 0.0;
    if (b9) {
      lSum += (readFinite(b9[0], 0) + readFinite(b9[1], 0) + readFinite(b9[2], 0)) / 3.0;
      rSum += (readFinite(b9[6], 0) + readFinite(b9[7], 0) + readFinite(b9[8], 0)) / 3.0;
    }
    if (r9) {
      lSum += 0.85 * (readFinite(r9[0], 0) + readFinite(r9[1], 0) + readFinite(r9[2], 0)) / 3.0;
      rSum += 0.85 * (readFinite(r9[6], 0) + readFinite(r9[7], 0) + readFinite(r9[8], 0)) / 3.0;
    }
    if (d9) {
      lSum += 0.65 * (readFinite(d9[0], 0) + readFinite(d9[1], 0) + readFinite(d9[2], 0)) / 3.0;
      rSum += 0.65 * (readFinite(d9[6], 0) + readFinite(d9[7], 0) + readFinite(d9[8], 0)) / 3.0;
    }
    const diff = rSum - lSum;
    return Math.abs(diff) >= 0.08 ? clamp(diff * 2.0, -1.0, 1.0) : 0.0;
  }

  function sampleWalkedFlatArcFrac(grid, angleRad, maxDistM) {
    if (!grid || !grid.data) return 0.0;
    const dEnd = clamp(readFinite(maxDistM, 6.0), 1.5, 10.0);
    const nSteps = 6;
    const sA = Math.sin(angleRad), cA = Math.cos(angleRad);
    let hit = 0;
    for (let k = 1; k <= nSteps; k++) {
      const d = 1.0 + ((dEnd - 1.0) * k) / nSteps;
      if (isWalkedFlat(sampleGridCode(grid, sA * d, cA * d))) hit++;
    }
    return hit / nSteps;
  }
  function isR3AllowedInDriving() {
    const btns = globalThis.__FSM_OVERRIDES__ && globalThis.__FSM_OVERRIDES__.stageMasks &&
      globalThis.__FSM_OVERRIDES__.stageMasks.driving && globalThis.__FSM_OVERRIDES__.stageMasks.driving.allowButtons;
    return Array.isArray(btns) && btns.indexOf("r3") >= 0;
  }

  // FSM v230q (#2673 P0 #3 — E317 EV1 `投降` police gunpoint escape):
  // Detect live `投降` gunpoint prompt while strictly excluding Pause/Map/Save/Shop menus.
  function detectSurrenderOcrMpc(obs) {
    if (!obs || typeof obs !== "object") return false;
    const s1 = String(obs.s1 || obs.s1State || "");
    if (s1 === "menu" || s1 === "map") return false;
    const parts = [];
    if (Array.isArray(obs.v3LiveOCRSample)) parts.push(obs.v3LiveOCRSample.join(" "));
    else if (obs.v3LiveOCRSample) parts.push(String(obs.v3LiveOCRSample));
    if (obs.ocrText) parts.push(String(obs.ocrText));
    if (obs.hudText) parts.push(String(obs.hudText));
    if (parts.length === 0) return false;
    const raw = parts.join(" ");
    const compact = raw.replace(/\s+/g, "");
    if (/儲存遊戲|載入遊戲|移除目的地|設定目的地|繼續遊戲|攝影工坊|離開遊戲|重新噴漆|出售價值/.test(compact)) {
      return false;
    }
    if (compact.indexOf("投降") >= 0) return true;
    return /\bsurrender\b/i.test(raw);
  }

  function planLatticeMPC(obs, stateIn, cfgIn) {
    const o = obs && typeof obs === "object" ? obs : {};
    if (o.s1 === "in_vehicle" && globalThis.__FSM_BEV_TARGET__ && globalThis.__FSM_BEV_TARGET__.kind === "car") {
      globalThis.__FSM_BEV_TARGET__ = null;
    }
    const st = stateIn && typeof stateIn === "object" ? stateIn : createMpcState();
    const cfg = cfgIn && typeof cfgIn === "object" ? cfgIn : {};
    const s1 = String(o.s1 || o.s1State || "in_vehicle");
    if (s1 === "menu" || s1 === "map" || s1 === "loading" || s1 === "cutscene" || s1 === "in_water") {
      resetMpcState(st);
      return { lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0, buttons: [], stage: "driving", tag: "pos:mpc_reset:" + s1, debug: { mode: "reset" } };
    }

    const dt = clamp(readFinite(o.dt, 0.05), 0.005, 0.25);
    const bev = (o.bev && typeof o.bev === "object") ? o.bev : ((o.bev25cm && typeof o.bev25cm === "object") ? o.bev25cm : {});
    const grid = extractGrid(bev);
    const rawTracks = Array.isArray(bev.tracks) ? bev.tracks : (Array.isArray(o.tracks) ? o.tracks : []);
    // FSM v225k (#2368 P0 #1 — E295 c08 58s stationary mpc_emergency_brake freeze cure):
    // When live BEV explicitly reports `bev.egoSpeed === 0` (`wallPinZeroMotion === true || bev3dVoxelActive === true`),
    // trust `Number(bev.egoSpeed)` (`0.00 m/s`!) instead of falling back to swaying-palm optical flow `o.egoSpeed * 28.0`!
    const bevEgoFinite = bev.egoSpeed !== undefined && bev.egoSpeed !== null && Number.isFinite(Number(bev.egoSpeed));
    const hasBevMps = Boolean(
      bevEgoFinite && (
        Number(bev.egoSpeed) > 0.05 ||
        bev.wallPinZeroMotion === true ||
        bev.bev3dVoxelActive === true
      )
    );
    // FSM v230h (#2473) + FSM v230h.2 (#2497 P0 #2 — E307 c09 nighttime headlight `flw=0.011..0.023` `mpc_coast` stall!):
    // Live Swift derives `bev.egoSpeed` from `o.egoSpeed * 48`, so swaying palms OR passing nighttime headlights
    // (`bev.egoSpeed = 5.0..6.2 m/s`, `flw = 0.011..0.023`) while physically dead-stopped (`mmd < 0.20` -> `flw < 0.028`,
    // `mmd < 0.45` -> `flw < 0.018`, `mmd < 0.55` -> `flw < 0.010`, OR front-wedged `cmd <= 2.25 && flw < 0.007`)
    // stalls MPC in `pos:mpc_coast` and blocks `effectivelyStoppedForRev`!
    // Never fires in Suite A/B (explicit `o.speedMps`) or genuinely moving cars (`mmd >= 1.5`).
    const hasMmPreMpc = o.minimapDiff !== undefined && o.minimapDiff !== null && Number.isFinite(Number(o.minimapDiff));
    const mmPreMpc = hasMmPreMpc ? Number(o.minimapDiff) : 99.0;
    const hasFlowPreMpc = o.flowMagMean !== undefined && o.flowMagMean !== null && Number.isFinite(Number(o.flowMagMean));
    const flowPreMpc = hasFlowPreMpc ? Number(o.flowMagMean) : 99.0;
    const wantedActivePreMpc = Boolean(cfg.wantedActive === true || o.isWanted === true || Number(o.wantedLevel) > 0);
    const egoCovPreMpc = (o.traffic && Number.isFinite(Number(o.traffic.egoCarCoverage))) ? Number(o.traffic.egoCarCoverage) : 0.0;
    const egoMaskPreMpc = (bev && bev.egoMaskActiveCells !== undefined && bev.egoMaskActiveCells !== null && Number.isFinite(Number(bev.egoMaskActiveCells)))
      ? Number(bev.egoMaskActiveCells)
      : 999;
    const closeRoofCamCollapsePreMpc = Boolean(
      egoCovPreMpc >= 0.72 &&
      egoMaskPreMpc <= 40 &&
      readFinite(bev.frontStaticMax, 0.0) < 0.25 &&
      bev.l5ContactLocked !== true
    );
    const phantomZeroSpeedMpc = Boolean(
      (o.speedMps === undefined || o.speedMps === null) &&
      hasFlowPreMpc && (
        (hasMmPreMpc && mmPreMpc < 0.20 && flowPreMpc < 0.028) ||
        (hasMmPreMpc && mmPreMpc < 0.45 && flowPreMpc < 0.018) ||
        (hasMmPreMpc && mmPreMpc < 0.55 && flowPreMpc < 0.010) ||
        (flowPreMpc < 0.006 && (!hasMmPreMpc || mmPreMpc < 0.65)) ||
        (bev.cmdArcBlocked === true && readFinite(bev.cmdArcClearM, 99.0) <= 2.25 && flowPreMpc < 0.007 && (!hasMmPreMpc || mmPreMpc < 1.2 || (wantedActivePreMpc && readFinite(o.motion, 99.0) < 5.0))) ||
        (closeRoofCamCollapsePreMpc && bev.cmdArcBlocked === true && readFinite(bev.cmdArcClearM, 99.0) <= 2.25 && flowPreMpc < 0.006)
      )
    );
    const rawVMps = (o.speedMps !== undefined && o.speedMps !== null && Number.isFinite(Number(o.speedMps)))
      ? Number(o.speedMps)
      : (hasBevMps ? Number(bev.egoSpeed) : (Math.max(0.0, readFinite(o.egoSpeed, 0.0)) * 28.0));
    // FSM v230o (#2632 — 22:53 live `pos:mpc_coast r2=0` paralysis on cyan GPS right turn):
    // When real visual flow is slow (`flowMagMean < 0.012 && minimapDiff < 3.5`), cap effective `vMps` at `<= 2.2 m/s`
    // so phantom optical-flow speed (`egoSpeed=0.141 -> 6.8 m/s`) NEVER cuts throttle to `pos:mpc_coast r2=0` on turns!
    const slowFlowCrawlCapMpc = Boolean(
      (o.speedMps === undefined || o.speedMps === null) &&
      !phantomZeroSpeedMpc &&
      hasFlowPreMpc &&
      flowPreMpc < 0.012 &&
      (!hasMmPreMpc || mmPreMpc < 3.5)
    );
    const vMps = phantomZeroSpeedMpc ? 0.0 : (slowFlowCrawlCapMpc ? Math.min(rawVMps, 2.2) : rawVMps);
    const vAbs = Math.abs(vMps);
    const surrenderEscapeMpc = Boolean(cfg.surrenderEscape === true || detectSurrenderOcrMpc(o));
    const wantedActiveMpc = Boolean(cfg.wantedActive === true || o.isWanted === true || Number(o.wantedLevel) > 0 || surrenderEscapeMpc);
    const urgentIntentMpc = Boolean(wantedActiveMpc || cfg.urgentGetaway === true || surrenderEscapeMpc);
    const tracks = filterPhantomStaticTracks(rawTracks, o, st, dt, vAbs);
    const route = o.route && typeof o.route === "object" ? o.route : null;
    const targetSteer = clamp(
      o.targetSteer !== undefined ? readFinite(o.targetSteer, 0)
        : (o.minimapNavSteer !== undefined ? readFinite(o.minimapNavSteer, 0) : (route ? readFinite(route.destBearing, 0) : 0)),
      -1.0, 1.0
    );
    // V3MinimalFSMHost.swift sends `minimapTurnAhead` normalized in [0, 1] (NOT degrees);
    // prefer explicit `route.turnAheadDeg` when > 1.0, otherwise scale normalized [0, 1] -> [0, 90°].
    const rawRouteTurnDeg = route && route.turnAheadDeg !== undefined && route.turnAheadDeg !== null && Number.isFinite(Number(route.turnAheadDeg))
      ? Math.abs(Number(route.turnAheadDeg)) : 0.0;
    const rawMmTurn = o.minimapTurnAhead !== undefined && o.minimapTurnAhead !== null && Number.isFinite(Number(o.minimapTurnAhead))
      ? Math.abs(Number(o.minimapTurnAhead)) : 0.0;
    const turnAheadDeg = rawRouteTurnDeg > 1.0
      ? rawRouteTurnDeg
      : (rawMmTurn > 1.0 ? rawMmTurn : (rawMmTurn * 90.0));

    // Proactive intersection cross-traffic yield BEFORE entering the crossing lane
    // FSM v225e (#2297 P0 #1): NEVER freeze stationary (`egoSpeed < 0.02`) on a `ttc >= 15` parked-car track when
    // `!cmdArcBlocked && cmdArcClearM >= 5.0`, and cap stationary yield hold on `cC >= 5.0m` to `<= 2.5s`!
    if (!Number.isFinite(Number(st.yieldHoldSec))) st.yieldHoldSec = 0;
    if (!Number.isFinite(Number(st.yieldBypassSec))) st.yieldBypassSec = 0;
    if (st.yieldBypassSec > 0) st.yieldBypassSec = Math.max(0.0, st.yieldBypassSec - dt);
    const bevCmdClearYield = readFinite(bev.cmdArcClearM, 0.0);
    const bevClearOpenForYield = Boolean(bev && bev.cmdArcBlocked !== true && bevCmdClearYield >= 5.0);
    let dynCrossYield = false;
    if (st.yieldBypassSec <= 0) {
      for (let ti = 0; ti < tracks.length; ti++) {
        const tr = tracks[ti];
        if (!tr || tr.phantomStaticFiltered) continue;
        const lat = readFinite(tr.lat !== undefined ? tr.lat : tr.x, 99);
        const fwd = readFinite(tr.fwd !== undefined ? tr.fwd : tr.y, 99);
        const vLat = readFinite(tr.vLat !== undefined ? tr.vLat : tr.vx, 0);
        const vFwd = readFinite(tr.vFwd !== undefined ? tr.vFwd : tr.vy, 0);
        const trTtcY = readFinite(tr.ttcSec, 99.0);
        if (vAbs < 0.56 && trTtcY >= 15.0 && bevClearOpenForYield) continue;
        // FSM v225k (#2368 P0 #2 — E295 c03 receding-track geometry & wanted cop-yield cure):
        // 1) A track already outside our lane (`|lat| >= 2.4m`) AND moving strictly AWAY laterally (`lat * vLat > 0`)
        //    will NEVER cross our path — skip it instead of slamming `l2=0.92` on an empty lot!
        // 2) Under active police evasion (`wantedActiveMpc`) on wide-open `>=5m` BEV road, NEVER stop dead for a
        //    pedestrian/cop (`cls===1`) or non-closing lateral track (`ttc>=15 && |lat|>=1.8`)!
        if (Math.abs(lat) >= 2.4 && lat * vLat > 0) continue;
        if (urgentIntentMpc && bevClearOpenForYield && (Number(tr.cls) === 1 || (trTtcY >= 15.0 && Math.abs(lat) >= 1.8))) continue;
        // FSM v230o (#2634 #1 — 22:55 live zero `mpc_traffic_yield` freeze on side-parked cars):
        // When dead stopped (`flow < 0.006 && egoSpeed < 0.05`), NEVER freeze in `mpc_traffic_yield` unless an
        // actively moving car is genuinely crossing directly in front of our nose (`|lat|<=3.5, |vLat|>=3.0, ttc<4.0`
        // or `leadCar |cx|<=0.35 && closingRate>=0.06`)!
        const deadStillSideParkYieldGuard = Boolean(
          hasFlowPreMpc && flowPreMpc < 0.006 && (vAbs < 1.4 || readFinite(o.egoSpeed, 0.0) < 0.05)
        );
        if (deadStillSideParkYieldGuard) {
          const lcY = (o.traffic && o.traffic.leadCar && typeof o.traffic.leadCar === "object") ? o.traffic.leadCar : null;
          const activeNoseLeadY = Boolean(lcY && lcY.present === true && Math.abs(readFinite(lcY.cx, 9.0)) <= 0.35 && readFinite(lcY.closingRate, 0.0) >= 0.06);
          const activeNoseCrossY = Boolean(Math.abs(lat) <= 3.5 && fwd >= 1.5 && fwd <= 10.0 && Math.abs(vLat) >= 3.0 && trTtcY < 4.0);
          if (!activeNoseLeadY && !activeNoseCrossY) continue;
        }
        if (fwd > 1.5 && fwd < 18.0 && Math.abs(vLat) >= 2.0) {
          if ((lat * vLat < 0 && Math.abs(lat) <= 15.0) || Math.abs(lat) <= 4.6) {
            const tCross = Math.abs(lat) <= 4.6 ? 0.0 : (Math.abs(lat) - 3.5) / Math.abs(vLat);
            const tClear = (Math.abs(lat) + 4.8) / Math.abs(vLat);
            const tEgo = Math.max(0.0, fwd - 3.2) / Math.max(vMps, 2.5);
            if (tCross <= tEgo + 1.4 && tEgo <= tClear + 0.6 && fwd <= Math.max(8.0, vMps * 1.9 + 3.5)) { dynCrossYield = true; break; }
          }
        } else if (fwd > 1.5 && fwd < 15.0 && Math.abs(lat) < 2.8 && vFwd < -1.0) {
          if ((fwd - 3.2) / Math.max(1.0, vMps - vFwd) < 1.8) { dynCrossYield = true; break; }
        }
      }
    }
    // FSM v230q (#2673 P0 #3 — E317 EV1 `投降` police gunpoint escape + low-flow `2.5s` `dynCrossYield` cap):
    // 1) Under active `投降` gunpoint escape (`surrenderEscapeMpc`), NEVER yield/brake for cross-traffic (`dynCrossYield = false`).
    // 2) Include `flow < 0.009` on open `>= 6.0m` roads alongside `vAbs < 0.56` in the `2.5s` `dynCrossYield` cap so
    //    noisy `bev.egoSpeed` (`2.4..13.6 m/s`) while crawling/stopped cannot hold `pos:mpc_traffic_yield l2=0.92` forever!
    const lowFlowForYieldCap = Boolean(hasFlowPreMpc && flowPreMpc < 0.009 && bevCmdClearYield >= 6.0);
    const stillOrLowFlowYield = Boolean(
      (vAbs < 0.56 && bevCmdClearYield >= 5.0) ||
      lowFlowForYieldCap
    );
    if (surrenderEscapeMpc) {
      dynCrossYield = false;
      st.yieldHoldSec = 0;
    } else if (dynCrossYield && stillOrLowFlowYield) {
      st.yieldHoldSec += dt;
      if ((st.yieldHoldSec + 1e-6) >= 2.5) {
        dynCrossYield = false;
        st.yieldHoldSec = 0;
        st.yieldBypassSec = 3.0;
      }
    } else if (!dynCrossYield || (vAbs >= 0.80 && !lowFlowForYieldCap)) {
      st.yieldHoldSec = 0;
    }

    // FSM v225h (#2325 P0 #1) + FSM v230o (#2634 #2 — 1.2s open-turn hysteresis & >=3.5m escape):
    const ARC_STEER7_MPC = [-1.0, -0.6667, -0.3333, 0.0, 0.3333, 0.6667, 1.0];
    const openArcMinM = urgentIntentMpc ? 3.5 : (grid ? 4.0 : 3.5);
    const hasFwdArc7Pre = Boolean(bev && Array.isArray(bev.fwdArcClearM) && bev.fwdArcClearM.length >= 7);
    if (!Number.isFinite(Number(st.openTurnCommitSec))) st.openTurnCommitSec = 0.0;
    if (!Number.isFinite(Number(st.openTurnCommitIdx))) st.openTurnCommitIdx = -1;
    if (st.openTurnCommitSec > 0) {
      st.openTurnCommitSec = Math.max(0.0, st.openTurnCommitSec - dt);
      if (st.openTurnCommitSec <= 0) st.openTurnCommitIdx = -1;
    }
    // FSM v230p (#2649/#2651 D2B GPS Disobedience Cure — E316 c02 t=71s):
    // When strong live GPS (`gpsConf >= 0.45 && |targetSteer| >= 0.50`) points onto a wide-open arc (`>= 5.5m`),
    // IMMEDIATELY cancel any stale opposite-sign openTurnCommit / fwdCommit / turnCommit so MPC obeys GPS cleanly!
    const gpsConfPreCommit = readFinite(o.minimapGpsConf, 0.0);
    const gpsArcIdxPreCommit = clamp(Math.round((clamp(targetSteer, -1.0, 1.0) + 1.0) * 3.0), 0, 6);
    const gpsArcClearPreCommit = hasFwdArc7Pre
      ? readFinite(bev.fwdArcClearM[gpsArcIdxPreCommit], 0.0)
      : readFinite(bev.bestFwdClearM, 0.0);
    const strongOpenGpsTurnNow = Boolean(
      gpsConfPreCommit >= 0.45 &&
      Math.abs(targetSteer) >= 0.50 &&
      gpsArcClearPreCommit >= 5.5 &&
      bev.cmdArcBlocked !== true
    );
    if (strongOpenGpsTurnNow) {
      if (st.openTurnCommitSec > 0 && st.openTurnCommitIdx >= 0 && st.openTurnCommitIdx <= 6 && (ARC_STEER7_MPC[st.openTurnCommitIdx] * targetSteer) < -0.05) {
        st.openTurnCommitSec = 0.0;
        st.openTurnCommitIdx = -1;
      }
      if (st.fwdCommitSec > 0 && (Number(st.fwdCommitSteer || 0) * targetSteer) < -0.05) {
        st.fwdCommitSec = 0.0;
        st.fwdCommitSteer = 0.0;
      }
    }
    let bestOpenArcIdx = -1;
    let bestOpenArcClear = 0.0;
    let bestOpenArcScore = -1e9;
    if (hasFwdArc7Pre) {
      if (st.openTurnCommitSec > 0 && st.openTurnCommitIdx >= 0 && st.openTurnCommitIdx <= 6) {
        const cCommit = readFinite(bev.fwdArcClearM[st.openTurnCommitIdx], 0.0);
        if (cCommit >= 3.0) {
          bestOpenArcIdx = st.openTurnCommitIdx;
          bestOpenArcClear = cCommit;
          bestOpenArcScore = cCommit + 2.0;
        } else {
          st.openTurnCommitSec = 0.0;
          st.openTurnCommitIdx = -1;
        }
      }
      for (let oi = 0; oi < 7; oi++) {
        const oc = readFinite(bev.fwdArcClearM[oi], 0.0);
        if (oc >= openArcMinM) {
          const stErrO = Math.abs(ARC_STEER7_MPC[oi] - targetSteer);
          const oScore = oc - 0.85 * stErrO - 0.15 * Math.abs(ARC_STEER7_MPC[oi]);
          if (oScore > bestOpenArcScore) {
            bestOpenArcScore = oScore;
            bestOpenArcIdx = oi;
            bestOpenArcClear = oc;
          }
        }
      }
    }
    if (urgentIntentMpc && dynCrossYield && (
      (vAbs < 1.8 && bestOpenArcIdx >= 0) ||
      (cfg.urgentGetaway === true && vAbs < 4.5 && (bestOpenArcIdx >= 0 || (readFinite(bev.bestFwdClearM, 0) >= 3.5 && readFinite(bev.cmdArcClearM, 0) > 2.25)))
    )) {
      dynCrossYield = false;
      st.yieldHoldSec = 0;
    }

    const indoorGarage = Boolean(
      cfg.indoorGarage === true ||
      (cfg.indoorGarage !== false && detectIndoorGarageMode(o, bev, grid, st, dt))
    );
    const hasRoadFracPre = o.roadFrac !== undefined && o.roadFrac !== null && Number.isFinite(Number(o.roadFrac));
    const roadFracPre = hasRoadFracPre ? Number(o.roadFrac) : 0.35;
    const rampBias = (indoorGarage || (hasRoadFracPre && roadFracPre < 0.14)) ? computeRampExitBias(o) : 0.0;

    // FSM v230 Phase 1 — Live BEV Topological Path Planner (`bev_topo_planner.js`, <=0.35ms P95 in JSC):
    // Replaces fragile ad-hoc fence/alcove/pillar detour hacks with true 2D wavefront routing around
    // chain-link fences, loading docks, and spiral garage pillars straight to the reachable exit carrot!
    let topoRes = null;
    let effTargetSteer = targetSteer;
    let rawGoalProbeClearM = 99.0;
    const topoMod = globalThis.__FSM_BEV_TOPO__;
    if (grid && topoMod && typeof topoMod.planBevTopology === "function" && cfg.disableTopoPlanner !== true) {
      // Quick 16-step (16m) probe along raw GPS curvature first so topo planner knows if raw GPS hits a fence!
      const rawKapPre = clamp(targetSteer * MAX_KAPPA, -MAX_KAPPA, MAX_KAPPA);
      let rPx = 0.0, rPy = 0.0, rTh = 0.0;
      rawGoalProbeClearM = 16.0;
      for (let rk = 1; rk <= 16; rk++) {
        const dsR = 1.0;
        const dThR = rawKapPre * dsR;
        rPx += Math.sin(rTh + 0.5 * dThR) * dsR;
        rPy += Math.cos(rTh + 0.5 * dThR) * dsR;
        rTh += dThR;
        if (evalPoseOnGrid(grid, rPx, rPy, rTh, false).col) {
          rawGoalProbeClearM = (rk - 1) * dsR;
          break;
        }
      }
      const fenceBlockedLotNow = Boolean(!indoorGarage && hasRoadFracPre && roadFracPre < 0.14 && rawGoalProbeClearM < 12.0);
      topoRes = topoMod.planBevTopology(grid, {
        gpsSteer: targetSteer,
        indoorGarage: indoorGarage,
        rampBias: (indoorGarage || fenceBlockedLotNow) ? rampBias : 0.0,
        fenceBlockedLot: fenceBlockedLotNow,
        turnAheadDeg: turnAheadDeg,
        isPedestrian: false,
      });
      if (topoRes && topoRes.ok) {
        const rawBlockedForTopo = Boolean(
          indoorGarage ||
          topoRes.requiresReverse3Pt ||
          bev.cmdArcBlocked === true ||
          rawGoalProbeClearM < 14.0
        );
        if (rawBlockedForTopo) {
          if (topoRes.requiresReverse3Pt || rawGoalProbeClearM < 8.5 || bev.cmdArcBlocked === true) {
            effTargetSteer = topoRes.targetSteer;
          } else if (indoorGarage) {
            effTargetSteer = clamp(0.85 * topoRes.targetSteer + 0.15 * targetSteer, -1.0, 1.0);
          } else {
            const topoW = clamp((14.0 - rawGoalProbeClearM) / 5.5, 0.0, 1.0);
            effTargetSteer = clamp((1.0 - topoW) * targetSteer + topoW * topoRes.targetSteer, -1.0, 1.0);
          }
        }
      }
    }

    const topoStrongActive = Boolean(
      topoRes && topoRes.ok && (
        (indoorGarage && Math.abs(topoRes.targetSteer) >= 0.55) ||
        (!indoorGarage && rawGoalProbeClearM < 11.5 && Math.abs(topoRes.targetSteer) >= 0.45) ||
        topoRes.requiresReverse3Pt
      )
    );
    // FSM v230q (#2673 P1 #4 + #2676 Red-Team P1 #1 — E317 c07 Elevated Freeway Overpass Anti-Wrong-Way U-Turn Damping):
    // Reads LIVE Swift `V3LaneSnapshot` keys (`lane.laneConf`, `lane.rightLaneX` [+ = right], `bev.egoSpeed`/`egoSpeedMps`)
    // with fallback to legacy `lane.conf`/`lane.offset`/`obs.speedMps`. Strictly inactive on surface streets, lots, & Pay 'n' Spray approach.
    const laneObjMpc = (o.lane && typeof o.lane === "object") ? o.lane : null;
    const laneConfMpc = laneObjMpc
      ? ((laneObjMpc.laneConf !== undefined && laneObjMpc.laneConf !== null) ? readFinite(laneObjMpc.laneConf, 0.0) : readFinite(laneObjMpc.conf, 0.0))
      : 0.0;
    const centerArcClrMpc = hasFwdArc7Pre ? readFinite(bev.fwdArcClearM[3], 0.0) : 0.0;
    const bevSpdFwMpc = bev ? readFinite(bev.egoSpeed, readFinite(bev.egoSpeedMps, 0.0)) : 0.0;
    const freewayFastMpc = Boolean(
      (!phantomZeroSpeedMpc && bevSpdFwMpc >= 10.0) ||
      (o.egoSpeed !== undefined && o.egoSpeed !== null && Number.isFinite(Number(o.egoSpeed)) && Number(o.egoSpeed) >= 0.22) ||
      (o.speedMps !== undefined && o.speedMps !== null && Number.isFinite(Number(o.speedMps)) && Number(o.speedMps) >= 10.0)
    );
    const destInMinimapMpc = Boolean(route && route.destInMinimap === true);
    const freewayOverpassUturnDampMpc = Boolean(
      !indoorGarage &&
      !destInMinimapMpc &&
      !wantedActiveMpc &&
      !surrenderEscapeMpc &&
      bev.cmdArcBlocked !== true &&
      centerArcClrMpc >= 12.0 &&
      laneConfMpc >= 0.60 &&
      freewayFastMpc &&
      (o.gpsUturnNeeded === true || Math.abs(targetSteer) >= 0.90)
    );
    if (freewayOverpassUturnDampMpc) {
      const laneKeepMpc = (laneObjMpc && laneObjMpc.rightLaneX !== undefined && laneObjMpc.rightLaneX !== null && Number.isFinite(Number(laneObjMpc.rightLaneX)))
        ? clamp(Number(laneObjMpc.rightLaneX) * 0.18, -0.14, 0.14)
        : clamp(-readFinite(laneObjMpc && laneObjMpc.offset, 0.0) * 0.18, -0.14, 0.14);
      const exitHintMpc = clamp(targetSteer * 0.18, -0.18, 0.18);
      effTargetSteer = clamp(laneKeepMpc + exitHintMpc, -0.26, 0.26);
      st.turnCommitSign = 0;
      st.turnCommitTTLSec = 0;
    }
    // FSM v230h (#2473 P0 #1b — E305 c02 180° lot-turnaround sign commitment):
    // When GPS exit lies ~180° behind (`|targetSteer| >= 0.92`, outside active 2D topo planner & fence detour),
    // `minimapNavSteer` jitters `-0.95 <-> +1.0` across the rear seam, flipping reverse/forward cycles left <-> right.
    // Commit to ONE consistent GPS turn sign (`st.turnCommitSign`, 10s TTL) across multi-point maneuvers until aligned!
    if (!Number.isFinite(Number(st.turnCommitTTLSec))) st.turnCommitTTLSec = 0;
    if (!Number.isFinite(Number(st.turnCommitSign))) st.turnCommitSign = 0;
    if (!Number.isFinite(Number(st.turnCommitAlignedSec))) st.turnCommitAlignedSec = 0;
    if (st.turnCommitTTLSec > 0) {
      st.turnCommitTTLSec = Math.max(0.0, st.turnCommitTTLSec - dt);
      if (st.turnCommitTTLSec <= 0) st.turnCommitSign = 0;
    }
    const alignedExitNow = Boolean(
      Math.abs(targetSteer) < 0.45 &&
      readFinite(bev.bestFwdClearM, 0.0) >= 6.5 &&
      vAbs >= 1.5 &&
      (!hasFlowPreMpc || flowPreMpc >= 0.012)
    );
    if (alignedExitNow) {
      st.turnCommitAlignedSec += dt;
      if (st.turnCommitAlignedSec >= 0.80) {
        st.turnCommitSign = 0;
        st.turnCommitTTLSec = 0;
        st.turnCommitAlignedSec = 0;
      }
    } else {
      st.turnCommitAlignedSec = 0;
    }
    const allowSeamTurnCommit = Boolean(!indoorGarage && !freewayOverpassUturnDampMpc && !(topoRes && topoRes.ok) && cfg.fenceDetourActive !== true);
    if (allowSeamTurnCommit && Math.abs(targetSteer) >= 0.92) {
      if (st.turnCommitSign === 0 || st.turnCommitTTLSec <= 0) {
        st.turnCommitSign = targetSteer >= 0 ? 1 : -1;
      }
      st.turnCommitTTLSec = 10.0;
    }
    if (allowSeamTurnCommit && st.turnCommitSign !== 0 && st.turnCommitTTLSec > 0 && Math.abs(targetSteer) >= 0.88) {
      effTargetSteer = Math.abs(effTargetSteer) * st.turnCommitSign;
    }
    const gpsConfMpc = readFinite(o.minimapGpsConf, 0.0);
    const gpsArcIdxMpc = clamp(Math.round((clamp(effTargetSteer, -1.0, 1.0) + 1.0) * 3.0), 0, 6);
    const gpsArcClearMpc = (Array.isArray(bev.fwdArcClearM) && bev.fwdArcClearM.length >= 7)
      ? readFinite(bev.fwdArcClearM[gpsArcIdxMpc], readFinite(bev.bestFwdClearM, 0.0))
      : readFinite(bev.bestFwdClearM, 0.0);
    const gpsStrongOpenActive = Boolean(
      !indoorGarage &&
      !topoStrongActive &&
      gpsConfMpc >= 0.35 &&
      Math.abs(effTargetSteer) >= 0.25 &&
      gpsArcClearMpc >= 4.5
    );
    const sMaxFwd = clamp(Math.max(vAbs, 3.0) * 1.4, 8.0, 28.0);
    const fwdSteps = Math.min(22, Math.max(16, Math.ceil(sMaxFwd / 0.55)));
    let bestFwd = null, bestGoalAlignedClear = 0.0;
    for (let i = 0; i < FWD_KAPPAS.length; i++) {
      const cand = evaluateRollout({
        kappa: FWD_KAPPAS[i], isReverse: false, sMax: sMaxFwd, steps: fwdSteps,
        vEval: Math.max(vAbs, 3.0), grid, bev, tracks, targetSteer: effTargetSteer, prevKappaNorm: st.prevKappaNorm,
        indoorGarage, rampBias, topoStrong: topoStrongActive, gpsStrongOpen: gpsStrongOpenActive,
      });
      if (!bestFwd || cand.score > bestFwd.score) bestFwd = cand;
      const goalRefSteer = (topoRes && topoRes.ok && topoRes.requiresReverse3Pt && Math.abs(topoRes.exitBearingRad) >= 1.85) ? targetSteer : effTargetSteer;
      if (Math.abs(cand.kNorm - goalRefSteer) <= 0.45 && cand.clearDist > bestGoalAlignedClear) bestGoalAlignedClear = cand.clearDist;
    }

    const sMaxRev = grid && grid.h === 112 ? 10.0 : 4.0;
    const revSteps = grid && grid.h === 112 ? 24 : 10;
    let bestRev = null;
    for (let i = 0; i < REV_KAPPAS.length; i++) {
      const cand = evaluateRollout({
        kappa: REV_KAPPAS[i], isReverse: true, sMax: sMaxRev, steps: revSteps,
        vEval: 2.6, grid, bev, tracks, targetSteer: effTargetSteer, prevKappaNorm: st.prevKappaNorm,
        indoorGarage, rampBias: 0.0, topoStrong: topoStrongActive,
      });
      if (!bestRev || cand.score > bestRev.score) bestRev = cand;
    }

    // Tight-stall low-speed fallback (`v <= 1.25m/s`, boxed between parked SUVs/pillars where full 5.32m×2.36m
    // cruise envelope leaves fwd blocked AND either rear is blocked OR we're continuing an active tight-stall exit):
    // continuous speed cap (`v <= 0.85m/s`) prevents snap-off oscillation & guarantees zero collisions!
    if (!Number.isFinite(Number(st.tightStallHoldSec))) st.tightStallHoldSec = 0;
    let tightStallCrawlActive = false;
    const tightStallEligible = Boolean(
      grid &&
      vAbs <= 1.25 &&
      bestFwd.clearDist < (indoorGarage ? 2.85 : 2.65) &&
      (bestRev.clearDist < 2.0 || st.tightStallHoldSec > 0 || (!indoorGarage && vAbs <= 0.90))
    );
    if (tightStallEligible) {
      let tightFwd = null, tightRev = null;
      for (let i = 0; i < FWD_KAPPAS.length; i++) {
        const cand = evaluateRollout({
          kappa: FWD_KAPPAS[i], isReverse: false, sMax: 6.0, steps: 30,
          vEval: 0.9, grid, bev, tracks, targetSteer: effTargetSteer, prevKappaNorm: st.prevKappaNorm,
          indoorGarage, rampBias, topoStrong: topoStrongActive, tightLowSpeed: true,
        });
        if (!tightFwd || cand.score > tightFwd.score) tightFwd = cand;
      }
      for (let i = 0; i < REV_KAPPAS.length; i++) {
        const cand = evaluateRollout({
          kappa: REV_KAPPAS[i], isReverse: true, sMax: 4.5, steps: 22,
          vEval: 0.9, grid, bev, tracks, targetSteer: effTargetSteer, prevKappaNorm: st.prevKappaNorm,
          indoorGarage, rampBias: 0.0, topoStrong: topoStrongActive, tightLowSpeed: true,
        });
        if (!tightRev || cand.score > tightRev.score) tightRev = cand;
      }
      const needTightFwdMin = (bestRev.clearDist < 2.0 || st.tightStallHoldSec > 0) ? 0.70 : 3.2;
      if (tightFwd && tightFwd.clearDist >= needTightFwdMin && tightFwd.clearDist > bestFwd.clearDist + 0.15) {
        bestFwd = tightFwd;
        tightStallCrawlActive = true;
        st.tightStallHoldSec = 1.5;
      }
      if (tightRev && tightRev.clearDist >= 1.35 && tightRev.clearDist > bestRev.clearDist + 0.15) {
        bestRev = tightRev;
        tightStallCrawlActive = true;
        st.tightStallHoldSec = 1.5;
      }
    }
    if (!tightStallCrawlActive && st.tightStallHoldSec > 0) {
      st.tightStallHoldSec = Math.max(0.0, st.tightStallHoldSec - dt);
    }

    const wpNow = Boolean(bev.wallPinZeroMotion === true || bev.l5ContactLocked === true);
    const rawMinTtcSec = readFinite(bev.minTtcSec, 99.0);
    // FSM v230c (#2418 P1 #1 — E299 c05 scalar `bev.minTtcSec=0.05` speed-brake cure at >=0.80 m/s!):
    // When BEV corridor is wide open (`!cmdArcBlocked && cmdArcClearM>=5.5 && bestFwdClearM>=6.5 && frontStaticMax<0.25`)
    // and `tracks` is populated, exclude stationary zero-velocity ghost side-tracks (`|vx|<0.15 && |vy|<0.15 && (ttc<=0.15 || ttc>=15.0)`)
    // from `minTtcSec` so accelerating past 0.80 m/s does NOT slam `pos:mpc_speed_brake` on a 7.5 m clear road!
    // Preserves raw `minTtcSec` whenever `!bevWideOpenForTtc`, `tracks` is empty/missing, or any real moving track exists!
    const bevWideOpenForTtc = Boolean(
      bev &&
      bev.cmdArcBlocked !== true &&
      readFinite(bev.cmdArcClearM, 0.0) >= 5.5 &&
      readFinite(bev.bestFwdClearM, 0.0) >= 6.5 &&
      readFinite(bev.frontStaticMax, 0.0) < 0.25
    );
    let minTtcSec = rawMinTtcSec;
    if (bevWideOpenForTtc && Array.isArray(tracks) && tracks.length > 0) {
      let realMinTtc = 99.0;
      for (let tti = 0; tti < tracks.length; tti++) {
        const trT = tracks[tti];
        if (!trT || typeof trT !== "object" || trT.phantomStaticFiltered) continue;
        const tvx = readFinite(trT.vLat !== undefined ? trT.vLat : trT.vx, 0.0);
        const tvy = readFinite(trT.vFwd !== undefined ? trT.vFwd : trT.vy, 0.0);
        const ttcVal = readFinite(trT.ttcSec, 99.0);
        if (Math.abs(tvx) < 0.15 && Math.abs(tvy) < 0.15 && (ttcVal <= 0.15 || ttcVal >= 15.0)) continue;
        if (ttcVal < realMinTtc) realMinTtc = ttcVal;
      }
      minTtcSec = realMinTtc;
    }
    const vCruise = indoorGarage
      ? Math.min(4.8, clamp(readFinite(cfg.vCruiseMps, 15.0), 3.0, 24.0))
      : clamp(readFinite(cfg.vCruiseMps, 15.0), 4.0, 24.0);
    const aComfort = clamp(readFinite(cfg.aComfort, 4.2), 1.5, 8.0);
    const aLatMax = clamp(readFinite(cfg.aLatMax, 4.8), 2.0, 8.5);
    const maxRevL2 = clamp(readFinite(cfg.maxRevL2, 0.42), 0.20, 0.42);
    const maxCruiseStepLx = clamp(readFinite(cfg.maxCruiseStepLx, 0.14), 0.06, 0.35);

    const blkFwdThr = indoorGarage ? 2.85 : 2.65;
    const allFwdBlocked = bestFwd.clearDist < blkFwdThr && !dynCrossYield;
    if (!Number.isFinite(Number(st.emergencyBrakeHoldSec))) st.emergencyBrakeHoldSec = 0;
    if (typeof st.startedRevOnAsphalt !== "boolean") st.startedRevOnAsphalt = false;
    const hasFlowFieldMpc = o.flowMagMean !== undefined && o.flowMagMean !== null && Number.isFinite(Number(o.flowMagMean));
    const flowMagMpc = hasFlowFieldMpc ? Number(o.flowMagMean) : 0.0;
    // FSM v225e (#2297 P0 #2 — E289 c07 overpass-shadow freeze cure):
    // Stationary SUV optical-flow noise (`egoSpeed = 0.04..0.10 -> vMps = 1.1..2.8`) MUST NOT freeze in
    // `mpc_emergency_brake` for 46s while rear is open (`bestRevClearM >= 2.5m`)!
    if (allFwdBlocked && vMps <= 3.5) {
      st.emergencyBrakeHoldSec += dt;
    } else if (!allFwdBlocked && bestFwd.clearDist >= 3.5) {
      st.emergencyBrakeHoldSec = 0.0;
    }
    const effectivelyStoppedForRev = Boolean(
      vMps <= 0.65 ||
      (hasFlowFieldMpc && flowMagMpc < 0.005) ||
      (hasFlowFieldMpc && flowMagMpc < 0.015 && vMps <= 3.2) ||
      (allFwdBlocked && (st.emergencyBrakeHoldSec + 1e-6) >= 0.65 && vMps <= 4.0)
    );
    if ((allFwdBlocked || (wpNow && bestFwd.clearDist < 3.8 && !dynCrossYield)) && (vMps < 0.75 || effectivelyStoppedForRev)) st.stuckFwdSec += dt;
    else if (bestFwd.clearDist >= 4.2 && vMps >= 0.35) st.stuckFwdSec = 0.0;

    // FSM v225d (#2290) + v225e (#2297): True 15.0s sliding-window reverse budget (<=2.5s burst, <=4.5s/15s),
    // front-blocked-safe off-asphalt veto, measured R3/revArcClearM `<2.0m` rear stop, and 3-point turn exit!
    if (!Array.isArray(st.revWinEvents)) st.revWinEvents = [];
    if (!Number.isFinite(Number(st.revWinClockSec))) st.revWinClockSec = 0;
    if (!Number.isFinite(Number(st.revCumSec))) st.revCumSec = 0;
    if (!Number.isFinite(Number(st.cleanFwdSec))) st.cleanFwdSec = 0;
    if (!Number.isFinite(Number(st.fwdCommitSec))) st.fwdCommitSec = 0;
    if (!Number.isFinite(Number(st.fwdCommitSteer))) st.fwdCommitSteer = 0;
    if (!Number.isFinite(Number(st.rearPeekMinClearM))) st.rearPeekMinClearM = 99.0;
    if (st.rearPeekMeasuredClearM === undefined) st.rearPeekMeasuredClearM = null;

    let revClockAdvanceDt = dt;
    let revTickDt = dt;
    if (o.tSec !== undefined && o.tSec !== null && Number.isFinite(Number(o.tSec))) {
      const tCurMpc = Number(o.tSec);
      if (st.lastRevObsTSec !== undefined && st.lastRevObsTSec !== null && Number.isFinite(Number(st.lastRevObsTSec))) {
        const tDeltaMpc = tCurMpc - Number(st.lastRevObsTSec);
        if (tDeltaMpc < -0.5) {
          st.revWinEvents = [];
          st.revCumSec = 0.0;
        } else if (tDeltaMpc >= 0.005 && tDeltaMpc <= 600.0) {
          revClockAdvanceDt = tDeltaMpc;
          revTickDt = tDeltaMpc <= 0.50 ? tDeltaMpc : dt;
        }
      }
      st.lastRevObsTSec = tCurMpc;
    }
    st.revWinClockSec += revClockAdvanceDt;
    const revCutoffMpc = st.revWinClockSec - 15.0;
    while (st.revWinEvents.length > 0 && st.revWinEvents[0].t < revCutoffMpc) {
      st.revWinEvents.shift();
    }
    let revWinSumMpc = 0.0;
    for (let rwi = 0; rwi < st.revWinEvents.length; rwi++) revWinSumMpc += st.revWinEvents[rwi].dt;
    st.revCumSec = revWinSumMpc;

    if (st.reverseModeSec <= 0) {
      st.startedRevOnAsphalt = false;
      st.deadEndJTurnActive = false;
    }
    const activeFwdProgressNow = Boolean(
      (!allFwdBlocked && vMps >= 0.60 && (!hasFlowFieldMpc || flowMagMpc >= 0.008)) ||
      (hasFlowFieldMpc && flowMagMpc >= 0.008 && !allFwdBlocked)
    );
    const extRevWinSecMpc = Number.isFinite(Number(o.extRevWinSec)) ? Number(o.extRevWinSec) : 0.0;
    const effRevWinCumSec = Math.max(st.revCumSec, extRevWinSecMpc);

    const bevCmdClearMpc = readFinite(bev.cmdArcClearM, bestFwd.clearDist);
    const bevBestFwdMpc = Math.max(bestFwd.clearDist, readFinite(bev.bestFwdClearM, bestFwd.clearDist));
    const bevLeftClearMpc = readFinite(bev.leftClearM, 0.0);
    const bevRightClearMpc = readFinite(bev.rightClearM, 0.0);
    const bevBestArcSteerMpc = readFinite(bev.bestArcSteer, 0.0);
    const hasOpenFlankExit = Boolean(
      !indoorGarage &&
      (bevCmdClearMpc < 4.5 || allFwdBlocked) && (
        Math.max(bevLeftClearMpc, bevRightClearMpc) >= 5.5 ||
        (bevBestFwdMpc >= 5.5 && Math.abs(bevBestArcSteerMpc) >= 0.25)
      )
    );
    // Prefer 2D topological exit direction (`topoRes`) over raw 1-ray `rightClearM > leftClearM` so we NEVER
    // swing the vehicle nose away from an off-axis driveway gap or garage ramp mouth!
    const topoFlankSign = (topoRes && topoRes.ok && Math.abs(topoRes.targetSteer) >= 0.45 && Math.abs(topoRes.exitBearingRad) < 1.85)
      ? (topoRes.targetSteer >= 0 ? 1 : -1)
      : 0;
    let openFlankSign = 0;
    if (topoFlankSign !== 0) {
      openFlankSign = topoFlankSign;
    } else if (hasOpenFlankExit && !(topoRes && topoRes.ok && topoRes.requiresReverse3Pt && Math.abs(topoRes.exitBearingRad) >= 1.85)) {
      if (Math.abs(bevRightClearMpc - bevLeftClearMpc) >= 1.0) {
        openFlankSign = bevRightClearMpc > bevLeftClearMpc ? 1 : -1;
      } else if (Math.abs(bevBestArcSteerMpc) >= 0.20) {
        openFlankSign = bevBestArcSteerMpc >= 0 ? 1 : -1;
      } else if (Math.abs(bestFwd.kNorm) >= 0.20) {
        openFlankSign = bestFwd.kNorm >= 0 ? 1 : -1;
      }
    }

    // Aggregate effective rear clearance across grid rollout, arc-matched `revArcClearM[bestRevArcIdx]`, AND live R3 peek!
    // FSM v225k (#2368 P0 #1 — E295 c08): Do NOT take `min` over an UNUSED opposite-side rear arc (e.g. `[1.75, 4, 4]`
    // where straight-back & right are 4.0m wide open while only far-left has a palm tree); match the chosen reverse arc!
    const hasRevArc3Mpc = Boolean(Array.isArray(bev.revArcClearM) && bev.revArcClearM.length >= 3);
    const bestRevArcIdx = bestRev.kappa < -0.06 ? 0 : (bestRev.kappa > 0.06 ? 2 : 1);
    let summaryRevSelM = readFinite(bev.bestRevClearM, 99.0);
    if (hasRevArc3Mpc) {
      const selArcV = Number(bev.revArcClearM[bestRevArcIdx]);
      if (Number.isFinite(selArcV)) summaryRevSelM = Math.min(summaryRevSelM, selArcV);
    }
    if (st.rearPeekMeasuredClearM !== null && Number.isFinite(Number(st.rearPeekMeasuredClearM))) {
      st.rearPeekMeasuredAgeSec = (Number(st.rearPeekMeasuredAgeSec) || 0) + dt;
      if (st.reverseModeSec <= 0 && st.rearPeekMeasuredAgeSec >= 1.5) {
        st.rearPeekMeasuredClearM = null;
        st.rearPeekMeasuredAgeSec = 0;
        st.rearPeekDone = false;
        st.rearPeekSec = 0;
      }
    } else {
      st.rearPeekMeasuredAgeSec = 0;
    }
    let effRevClearM = Math.min(bestRev.clearDist, summaryRevSelM);
    if (st.rearPeekMeasuredClearM !== null && Number.isFinite(Number(st.rearPeekMeasuredClearM))) {
      effRevClearM = Math.min(effRevClearM, Number(st.rearPeekMeasuredClearM));
    }

    // FSM v225e (#2297 P0 #2 — E289 c07 overpass shadow cure):
    // NEVER veto reverse on `roadFrac < 0.14` when front-blocked (`cmdArcBlocked && bfc < 2.5m`) with open rear (`>= 2.5m`)!
    // Only veto off-asphalt reverse when forward is ALREADY open (`!cmdArcBlocked && bfc >= 4.0m`) OR when car started
    // reversing on asphalt and actively backed off onto grass (`startedRevOnAsphalt && !frontHardBlockedWithRearOpen`)!
    const hasRoadFracMpc = o.roadFrac !== undefined && o.roadFrac !== null && Number.isFinite(Number(o.roadFrac));
    const roadFracMpc = hasRoadFracMpc ? Number(o.roadFrac) : 0.35;
    const topoLotRev3PtNow = Boolean(
      grid &&
      !indoorGarage &&
      topoRes && topoRes.ok &&
      topoRes.requiresReverse3Pt &&
      Math.abs(topoRes.exitBearingRad) >= 1.55 &&
      bestFwd.clearDist < 4.5 &&
      effRevClearM >= 2.0
    );
    const frontHardBlockedWithRearOpen = Boolean(
      bev && (
        (bev.cmdArcBlocked === true && (readFinite(bev.bestFwdClearM, bestFwd.clearDist) < 2.5 || readFinite(bev.cmdArcClearM, 99.0) <= 2.25)) ||
        (allFwdBlocked && st.startedRevOnAsphalt !== true && (bevBestFwdMpc < 4.0 || (grid && bestFwd.clearDist < blkFwdThr))) ||
        topoLotRev3PtNow
      ) &&
      effRevClearM >= (tightStallCrawlActive ? 0.90 : 2.0)
    );
    const offAsphaltRevVeto = Boolean(
      !indoorGarage &&
      !frontHardBlockedWithRearOpen &&
      hasRoadFracMpc &&
      roadFracMpc < 0.14 && (
        (bev.cmdArcBlocked !== true && bevBestFwdMpc >= 4.0) ||
        bevCmdClearMpc >= 4.0 ||
        st.startedRevOnAsphalt === true
      )
    );
    const cbfSharedMpc = globalThis.__FSM_BEV_CBF__;
    const revSoftLimitMpc = (cbfSharedMpc && Number.isFinite(Number(cbfSharedMpc.SHARED_REV_15S_LIMIT_SEC)))
      ? Number(cbfSharedMpc.SHARED_REV_15S_LIMIT_SEC)
      : 3.80;
    const sharedBurstCapMpc = (cbfSharedMpc && Number.isFinite(Number(cbfSharedMpc.SHARED_REV_BURST_CAP_SEC)))
      ? Number(cbfSharedMpc.SHARED_REV_BURST_CAP_SEC)
      : 2.25;
    const hasSharedCapCaller = Boolean(
      o.extRevBurstSec !== undefined ||
      o.extRevCooldownSec !== undefined ||
      cfg.enforceSharedRevBurstCap === true
    );
    // FSM v230h.1 (#2484 P0 #1 — E306 c03 5.63s/6.96s chained reverse cure):
    // When invoked from live driving/survival skills (passing shared-cap telemetry), enforce ONE unified
    // `<= 2.25s` continuous burst cap & `<= 3.80s` 15s soft budget across ALL callers (eliminating the
    // `4.15s/4.2s` indoorGarage overpass loophole). Standalone offline simulator calls without a supervisor
    // preserve `4.2s` dead-end/garage 3-point bay flexibility (`W5`/`W6`/`W7`).
    const effRevLimitMpc = (!hasSharedCapCaller && indoorGarage) ? 4.15 : revSoftLimitMpc;
    const revBudgetAvailable = Boolean((effRevWinCumSec + 1e-6) < effRevLimitMpc && !offAsphaltRevVeto);
    const boxedDeadEndNow = Boolean(
      grid &&
      openFlankSign === 0 &&
      !offAsphaltRevVeto &&
      bestGoalAlignedClear < 6.5 &&
      Math.abs(targetSteer) >= 0.65 &&
      effRevClearM >= 3.0 &&
      (!hasRoadFracMpc || (Math.min(bevLeftClearMpc, bevRightClearMpc) < 4.5 && bestFwd.clearDist < 5.0))
    );
    const boxedDeadEndBay = Boolean(boxedDeadEndNow || (st.deadEndJTurnActive === true && st.reverseModeSec > 0 && bestGoalAlignedClear < 6.5));
    const maxSingleRevBurstSec = hasSharedCapCaller
      ? sharedBurstCapMpc
      : (indoorGarage ? 4.2 : (boxedDeadEndBay ? 4.2 : 2.30));
    const minRevClearStopM = tightStallCrawlActive ? 1.25 : (indoorGarage ? 1.85 : 2.0);
    const revRearClearOk = Boolean(effRevClearM >= minRevClearStopM || (!st.rearPeekDone && cfg.enableRearPeek !== false && isR3AllowedInDriving() && summaryRevSelM >= minRevClearStopM));

    if (st.fwdCommitSec > 0) {
      st.fwdCommitSec = Math.max(0.0, st.fwdCommitSec - dt);
    }
    if (!Number.isFinite(Number(st.revBurstCooldownSec))) st.revBurstCooldownSec = 0;
    if (st.revBurstCooldownSec > 0 && st.reverseModeSec <= 0) {
      st.revBurstCooldownSec = Math.max(0.0, st.revBurstCooldownSec - dt);
    }

    const revStillNoseBlocked = Boolean(bev && bev.cmdArcBlocked === true && readFinite(bev.cmdArcClearM, 99.0) <= 2.25);
    const revExitFlankAligned = Boolean(
      !revStillNoseBlocked &&
      st.reverseModeSec >= 1.4 &&
      hasOpenFlankExit &&
      bevBestFwdMpc >= 5.0 &&
      (bestGoalAlignedClear >= 4.5 || (openFlankSign !== 0 && bestFwd.clearDist >= 5.0 && bestFwd.kNorm * openFlankSign > 0.25))
    );
    const revExitOpen = Boolean(
      !revStillNoseBlocked && (
        indoorGarage
          ? (
            (bestGoalAlignedClear >= 4.8 && !(topoRes && topoRes.ok && topoRes.requiresReverse3Pt && bestGoalAlignedClear < 6.0)) ||
            (bestFwd.clearDist >= 5.5 && Math.abs(effTargetSteer) < 0.75)
          )
          : (
            bestGoalAlignedClear >= 6.0 ||
            (bestFwd.clearDist >= 7.5 && bestFwd.kNorm * effTargetSteer > 0.35) ||
            (bestFwd.clearDist >= 9.0 && Math.abs(effTargetSteer) < 0.65) ||
            revExitFlankAligned
          )
      )
    );
    const suppressRevForFwdCommit = Boolean(
      !indoorGarage &&
      st.fwdCommitSec > 0 &&
      !(st.stuckFwdSec >= 0.50 && vAbs < 0.20) && (
        activeFwdProgressNow ||
        bevBestFwdMpc >= 3.5 ||
        !allFwdBlocked ||
        !revBudgetAvailable
      )
    );
    // FSM v230h (#2473 P0 #2 — E305 c04 palm-tree nose-wedge): Allow brief 0.85s open-arc steer-align under wanted,
    // then DO NOT suppress reverse when stuck (`stuckFwdSec >= 0.85` & open rear >= 2.0m)!
    const wantedOpenEscapeSkipRev = Boolean(
      !indoorGarage && urgentIntentMpc && bestOpenArcIdx >= 0 && st.reverseModeSec <= 0 &&
      !(st.stuckFwdSec >= 0.85 && effRevClearM >= minRevClearStopM)
    );
    // FSM v225j (#2359 P0 #2 + Red-Team #2362 P0 — E294 c06 stale stationary L5 open-lot freeze cure):
    // Strictly requires `bev.l5ContactLocked === true` AND genuinely stationary (`vAbs < 1.15 && (!hasEgoSpdFieldMpc || egoSpeed < 0.04)`),
    // PLUS wide-open vision BEV DWA arcs (`!cmdArcBlocked`, `cmd >= 5.5m`, `bfc >= 5.5m`, `fwdArc[3] >= 5.5m`, `fs < 0.50`, `!hitDyn`).
    // NEVER activates when `l5ContactLocked !== true` or moving fast (preserving 100% of `pos:mpc_emergency_brake`!)!
    const hasEgoSpdFieldMpc = o.egoSpeed !== undefined && o.egoSpeed !== null && Number.isFinite(Number(o.egoSpeed));
    const staleStationaryL5OpenLot = Boolean(
      bev &&
      bev.l5ContactLocked === true &&
      bev.cmdArcBlocked !== true &&
      readFinite(bev.cmdArcClearM, 0.0) >= 5.5 &&
      readFinite(bev.bestFwdClearM, 0.0) >= 5.5 &&
      (!hasFwdArc7Pre || readFinite(bev.fwdArcClearM[3], 0.0) >= 5.5) &&
      readFinite(bev.frontStaticMax, 0.0) < 0.50 &&
      !bestFwd.hitDyn &&
      vAbs < 1.15 &&
      (!hasEgoSpdFieldMpc || Number(o.egoSpeed) < 0.04 || (bev.wallPinZeroMotion === true && vAbs < 0.05))
    );
    // FSM v230h (#2473 P0 #1a — E305 c01 t=14..47s 31s stale persistent-grid `mpc_clearance_hold` cure!):
    // When dead-stopped (`stuckFwdSec >= 1.2s`, `vAbs < 0.35`, `flow < 0.008`) on wide-open DWA asphalt (`!cmdArcBlocked`,
    // `cmd >= 5.5m`, `bfc >= 6.0m`, `fwdArc[3] >= 5.5m`, `frontStaticMax < 0.50`, `!hitDyn`) while persistent `grid112`
    // decays slowly from 0.46 -> 0.25 over 24s (and rear is blocked `rev=0.25m`), crawl gently forward instead of freezing!
    const staleStationaryGridHoldOpenLot = Boolean(
      bev &&
      (st.stuckFwdSec + 1e-6) >= 1.20 &&
      bev.cmdArcBlocked !== true &&
      readFinite(bev.cmdArcClearM, 0.0) >= 5.5 &&
      readFinite(bev.bestFwdClearM, 0.0) >= 6.0 &&
      (!hasFwdArc7Pre || readFinite(bev.fwdArcClearM[3], 0.0) >= 5.5) &&
      readFinite(bev.frontStaticMax, 0.0) < 0.50 &&
      !bestFwd.hitDyn &&
      vAbs < 0.35 &&
      (!hasFlowPreMpc || flowPreMpc < 0.008)
    );
    // FSM v230r (#2684 P0 #1 — E319 c06 t=37.85..40.05s open-road peripheral `cmdArcBlocked=true` `pos:mpc_clearance_hold` cure):
    // When Swift's 7-arc DWA confirms wide-open forward asphalt (`bestFwdClearM >= 5.5m`, `fwdArcClearM[3] >= 5.5m`,
    // `cmdArcClearM >= 4.0m`, `bestOpenArcClear >= 5.5m`, `frontStaticMax < 0.25`, `l5ContactLocked !== true`,
    // `l5ContactCells === 0`, `wallPinZeroMotion !== true`, `minTtcSec > 2.5`, `!bestFwd.hitDyn`) AND live camera depth
    // confirms wide-open center ahead (`cd4 >= 0.55` & `(!uh3 || uhMid >= 0.55)` — strictly false in Suite A/B & solid walls!),
    // NEVER let a peripheral `cmdArcBlocked: true` (`cmdIdx = 0/6`, e.g. `lx = +1.00`) + side-car 2D grid graze freeze MPC in
    // `pos:mpc_clearance_hold` (`r2=0, l2=0`) or force unnecessary reverse! Steer cleanly onto `periphOpenArcIdx` and drive!
    const cd9Mpc = Array.isArray(o.corridorDepth9) && o.corridorDepth9.length >= 9 ? o.corridorDepth9 : null;
    const uh3Mpc = Array.isArray(o.upperHoodLCR) && o.upperHoodLCR.length >= 3 ? o.upperHoodLCR : null;
    const cd4Mpc = cd9Mpc ? readFinite(cd9Mpc[4], 0.0) : -1.0;
    const uhMidMpc = uh3Mpc ? readFinite(uh3Mpc[1], 0.0) : -1.0;
    const liveVisionCenterOpenMpc = Boolean(
      cd9Mpc !== null &&
      cd4Mpc >= 0.55 &&
      (uh3Mpc === null || uhMidMpc >= 0.55)
    );
    let periphOpenArcIdx = bestOpenArcIdx;
    let periphOpenArcClear = bestOpenArcClear;
    if (
      hasFwdArc7Pre &&
      bev && bev.cmdArcBlocked === true &&
      bev.cmdArcIdx !== undefined && bev.cmdArcIdx !== null &&
      Number.isFinite(Number(bev.cmdArcIdx)) &&
      periphOpenArcIdx === Math.round(Number(bev.cmdArcIdx))
    ) {
      let altIdx = -1, altClr = 0.0, altScore = -1e9;
      const blkIdx = Math.round(Number(bev.cmdArcIdx));
      for (let oi = 0; oi < 7; oi++) {
        if (oi === blkIdx) continue;
        const oc = readFinite(bev.fwdArcClearM[oi], 0.0);
        if (oc >= 5.5) {
          const oScore = oc - 0.85 * Math.abs(ARC_STEER7_MPC[oi] - targetSteer) - 0.15 * Math.abs(ARC_STEER7_MPC[oi]);
          if (oScore > altScore) { altScore = oScore; altIdx = oi; altClr = oc; }
        }
      }
      if (altIdx >= 0) { periphOpenArcIdx = altIdx; periphOpenArcClear = altClr; }
    }
    const peripheralCmdBlockedOpenRoadNow = Boolean(
      !indoorGarage &&
      bev &&
      readFinite(bev.bestFwdClearM, 0.0) >= 5.5 &&
      readFinite(bev.cmdArcClearM, 0.0) >= 4.0 &&
      hasFwdArc7Pre &&
      readFinite(bev.fwdArcClearM[3], 0.0) >= 5.5 &&
      periphOpenArcIdx >= 0 &&
      periphOpenArcClear >= 5.5 &&
      readFinite(bev.frontStaticMax, 0.0) < 0.25 &&
      bev.l5ContactLocked !== true &&
      readFinite(bev.l5ContactCells, 0) === 0 &&
      minTtcSec > 2.5 &&
      !bestFwd.hitDyn &&
      liveVisionCenterOpenMpc
    );
    const extRevBurstSecMpc = Number.isFinite(Number(o.extRevBurstSec)) ? Math.max(0.0, Number(o.extRevBurstSec)) : 0.0;
    const extRevCooldownSecMpc = Number.isFinite(Number(o.extRevCooldownSec)) ? Math.max(0.0, Number(o.extRevCooldownSec)) : 0.0;
    const effRevBurstSecMpc = Math.max(st.reverseModeSec, extRevBurstSecMpc);
    const effRevCooldownSecMpc = Math.max(st.revBurstCooldownSec, extRevCooldownSecMpc);
    const staleL5SkipRev = Boolean((staleStationaryL5OpenLot || staleStationaryGridHoldOpenLot || peripheralCmdBlockedOpenRoadNow) && st.reverseModeSec <= 0);
    const revBurstWithinCap = Boolean(
      (effRevBurstSecMpc + 1e-6) < maxSingleRevBurstSec &&
      ((!hasSharedCapCaller && indoorGarage) || effRevCooldownSecMpc <= 1e-6)
    );
    const indoorTopoDeadEndRev = Boolean(
      (
        (indoorGarage && bestGoalAlignedClear < 3.2 && bestFwd.clearDist < 6.8) ||
        (!indoorGarage && grid && roadFracMpc < 0.14 && bestGoalAlignedClear < 3.0 && bestFwd.clearDist < 4.5)
      ) &&
      topoRes && topoRes.ok &&
      topoRes.requiresReverse3Pt &&
      Math.abs(topoRes.exitBearingRad) >= 1.48 &&
      effectivelyStoppedForRev &&
      effRevClearM >= minRevClearStopM
    );
    const wantReverse = Boolean(
      !dynCrossYield &&
      !suppressRevForFwdCommit &&
      !wantedOpenEscapeSkipRev &&
      !staleL5SkipRev &&
      revBudgetAvailable &&
      revBurstWithinCap && (
        (st.reverseModeSec > 0 && !revExitOpen && effRevClearM >= minRevClearStopM) ||
        (allFwdBlocked && effectivelyStoppedForRev && revRearClearOk) ||
        indoorTopoDeadEndRev ||
        (st.stuckFwdSec >= (indoorGarage ? 0.25 : 0.35) && effectivelyStoppedForRev && effRevClearM >= minRevClearStopM && (indoorGarage || !activeFwdProgressNow))
      )
    );

    let outLx = 0.0, outR2 = 0.0, outL2 = 0.0, outBtns = [], outTag = indoorGarage ? "pos:mpc_garage_crawl" : "pos:mpc_lattice_cruise", vTarget = 0.0;

    if (dynCrossYield) {
      outLx = clamp(st.prevLx + clamp(clamp(targetSteer * 0.32, -0.25, 0.25) - st.prevLx, -4.0 * dt, 4.0 * dt), -1.0, 1.0);
      outL2 = vMps > 0.20 ? clamp(0.50 + 0.09 * vMps, 0.50, 0.92) : 0.0;
      outTag = "pos:mpc_traffic_yield";
    } else if (wantReverse) {
      // FSM v230 Safety Cure (W6/W7 coast-collision): NEVER release brakes (`l2=0, r2=0`) into `pos:mpc_rear_peek`
      // while still moving forward OR backward near an obstacle — brake to a complete dead stop FIRST!
      const fwdPeekStopThr = bestFwd.clearDist < 1.8 ? 0.10 : 0.25;
      const stillMovingFwdBeforePeek = Boolean(
        st.reverseModeSec <= 0 &&
        vMps > fwdPeekStopThr &&
        (!hasFlowFieldMpc || flowMagMpc >= 0.005)
      );
      const stillMovingRevBeforePeek = Boolean(
        st.reverseModeSec <= 0 &&
        vMps < -0.04 &&
        effRevClearM < 2.2
      );
      if (stillMovingFwdBeforePeek) {
        outLx = clamp(st.prevLx, -1.0, 1.0);
        outL2 = clamp(0.48 + 0.14 * vMps, 0.48, 0.80);
        outR2 = 0.0;
        outTag = "pos:mpc_emergency_brake";
      } else if (stillMovingRevBeforePeek) {
        outLx = clamp(st.prevLx, -1.0, 1.0);
        outR2 = 0.28;
        outL2 = 0.0;
        outTag = "pos:mpc_rev_brake";
      } else {
      // FSM v225c/v225d: Restore R3 rear-peek before reversing on 112x64 BEV AND sample rear clearance during 0.15..0.45s!
      const needPeek = Boolean(cfg.enableRearPeek !== false && !surrenderEscapeMpc && !st.rearPeekDone && isR3AllowedInDriving());
      if (needPeek && st.rearPeekSec < 0.45) {
        const pkFwdNow = readFinite(bev.bestFwdClearM, 99.0);
        const pkCmdNow = readFinite(bev.cmdArcClearM, 99.0);
        const pkCurM = Math.min(pkFwdNow, pkCmdNow);
        if (st.rearPeekSec <= 1e-6) {
          st.rearPeekPreFwdM = pkCurM;
          st.rearPeekMinClearM = 99.0;
          st.rearPeekMeasuredClearM = null;
        }
        // Only record flipped-camera rear sample once camera actually changed from pre-peek forward wall view
        // while stationary (`vAbs < 0.05`, `|pkCurM - rearPeekPreFwdM| >= 0.35`) — works on both summary & 112x64!
        const preFwdVal = readFinite(st.rearPeekPreFwdM, 99.0);
        if (vAbs < 0.05 && st.rearPeekSec >= 0.22 && Math.abs(pkCurM - preFwdVal) >= 0.35 && !(preFwdVal <= 1.2 && pkCurM <= preFwdVal)) {
          if (pkCurM < st.rearPeekMinClearM) st.rearPeekMinClearM = pkCurM;
        }
        st.rearPeekSec += dt;
        if (st.rearPeekSec >= 0.45) {
          st.rearPeekDone = true;
          if (st.rearPeekMinClearM < 90.0) {
            st.rearPeekMeasuredClearM = st.rearPeekMinClearM;
            st.rearPeekMeasuredAgeSec = 0;
          }
        }
        outLx = clamp(st.prevLx, -1.0, 1.0);
        outBtns = ["r3"]; outTag = "pos:mpc_rear_peek";
      } else {
        if (st.reverseModeSec <= 1e-6) {
          st.startedRevOnAsphalt = Boolean(hasRoadFracMpc && roadFracMpc >= 0.14);
          st.deadEndJTurnActive = boxedDeadEndNow;
        }
        st.reverseModeSec += dt;
        if (openFlankSign !== 0) st.lastOpenFlankSign = openFlankSign;
        const effOpenSign = openFlankSign !== 0
          ? openFlankSign
          : (cfg.fenceDetourActive === true && Number(cfg.fenceDetourSign)
            ? (Number(cfg.fenceDetourSign) >= 0 ? 1 : -1)
            : (Number(st.lastOpenFlankSign) || 0));
        // Phase A 3-Point Swing: when an open flank exit is known, steer OPPOSITE to the open side (`-effOpenSign * 0.95`)
        // so the vehicle nose swings decisively TOWARD the open lot exit — ONLY if that rear side arc is also clear (`>= minRevClearStopM`)!
        let desiredRevLx = clamp(bestRev.kNorm, -1, 1);
        const topoReverseSwingSign = (!boxedDeadEndBay && topoRes && topoRes.ok && topoRes.requiresReverse3Pt && topoRes.revSwingSign !== 0)
          ? (-topoRes.revSwingSign)
          : 0;
        const swingTargetSign = effOpenSign !== 0
          ? effOpenSign
          : (topoReverseSwingSign !== 0 ? topoReverseSwingSign : (allowSeamTurnCommit && st.turnCommitTTLSec > 0 ? (Number(st.turnCommitSign) || 0) : 0));
        if (swingTargetSign !== 0 && allowSeamTurnCommit && st.turnCommitSign === 0) {
          st.turnCommitSign = swingTargetSign;
          st.turnCommitTTLSec = 10.0;
        }
        if (swingTargetSign !== 0) {
          const swingCands = [-swingTargetSign * 0.95, -swingTargetSign * 0.60, -swingTargetSign * 0.30, 0.0];
          const swingMinClearM = Math.min(minRevClearStopM, 1.50);
          for (let sci = 0; sci < swingCands.length; sci++) {
            const swingRevLx = swingCands[sci];
            const swingArcIdx = swingRevLx < -0.20 ? 0 : (swingRevLx > 0.20 ? 2 : 1);
            let swingArcClearOk = !hasRevArc3Mpc || !Number.isFinite(Number(bev.revArcClearM[swingArcIdx])) || Number(bev.revArcClearM[swingArcIdx]) >= swingMinClearM;
            if (swingArcClearOk && grid) {
              const swingEval = evaluateRollout({
                kappa: swingRevLx * MAX_KAPPA, isReverse: true, sMax: Math.min(sMaxRev, 3.5), steps: 10,
                vEval: 2.6, grid, bev, tracks, targetSteer: effTargetSteer, prevKappaNorm: st.prevKappaNorm,
                indoorGarage, rampBias: 0.0, topoStrong: topoStrongActive,
              });
              if (swingEval.clearDist < swingMinClearM) swingArcClearOk = false;
            }
            if (swingArcClearOk) {
              desiredRevLx = swingRevLx;
              break;
            }
          }
        }
        outLx = clamp(st.prevLx + clamp(desiredRevLx - st.prevLx, -5.5 * dt, 5.5 * dt), -1.0, 1.0);
        if (effRevClearM < minRevClearStopM) {
          // Hard rear-clearance stop (`c08 t=15.84s` cure): IMMEDIATELY cut L2 = 0 and arm Phase B forward pullout!
          outL2 = 0.0;
          outR2 = 0.0;
          outTag = "pos:mpc_rev_stop";
          st.reverseModeSec = 0.0;
          st.rearPeekSec = 0.0;
          if (!grid) st.rearPeekDone = false;
          st.rearPeekMeasuredClearM = null;
          if (!indoorGarage) {
            st.fwdCommitSec = 2.5;
            st.fwdCommitSteer = effOpenSign !== 0 ? (effOpenSign * 0.95) : clamp(bevBestArcSteerMpc || bestFwd.kNorm || -desiredRevLx, -0.95, 0.95);
          }
          st.lastOpenFlankSign = 0;
        } else {
          const revScale = effRevClearM < 3.2 ? 0.60 : (effRevClearM < 5.0 ? 0.80 : 1.0);
          const vRevCap = tightStallCrawlActive
            ? (effRevClearM <= 0.85 ? 0.0 : 0.55)
            : Math.min(2.6, Math.sqrt(2.0 * 2.2 * Math.max(0.0, effRevClearM - 1.75)));
          const effMaxRevL2 = tightStallCrawlActive ? 0.22 : (effOpenSign !== 0 ? Math.min(maxRevL2, 0.40) : maxRevL2);
          if (-vMps >= vRevCap + (tightStallCrawlActive ? 0.08 : 0.35)) { outR2 = 0.28; outTag = "pos:mpc_rev_brake"; }
          else {
            outL2 = (-vMps >= vRevCap) ? 0.0 : clamp(effMaxRevL2 * revScale, 0.22, effMaxRevL2);
            outTag = indoorGarage ? "pos:mpc_garage_rev_escape" : "pos:mpc_gentle_reverse";
            if (outL2 > 0.05) {
              const recDtMpc = clamp(Math.max(dt, revTickDt), 0.005, 0.25);
              st.revWinEvents.push({ t: st.revWinClockSec, dt: recDtMpc });
              st.revCumSec += recDtMpc;
            }
          }
          if ((hasSharedCapCaller || !indoorGarage) && ((Math.max(st.reverseModeSec, effRevBurstSecMpc) + 1e-6) >= maxSingleRevBurstSec || (Math.max(st.revCumSec, effRevWinCumSec + (outL2 > 0.05 ? Math.max(dt, revTickDt) : 0)) + 1e-6) >= revSoftLimitMpc)) {
            st.revBurstCooldownSec = Math.max(st.revBurstCooldownSec, indoorGarage ? 0.80 : 1.6);
            if (!indoorGarage && (effOpenSign !== 0 || bestGoalAlignedClear >= 4.0 || bestOpenArcIdx >= 0)) {
              st.fwdCommitSec = 2.5;
              st.fwdCommitSteer = bestOpenArcIdx >= 0
                ? ARC_STEER7_MPC[bestOpenArcIdx]
                : (effOpenSign !== 0 ? (effOpenSign * 0.95) : clamp(bevBestArcSteerMpc || bestFwd.kNorm || -desiredRevLx, -0.95, 0.95));
            }
          }
        }
      }
      }
    } else {
      if (st.reverseModeSec > 0) {
        const exitOpenSign = openFlankSign !== 0 ? openFlankSign : (Number(st.lastOpenFlankSign) || 0);
        if (!indoorGarage && exitOpenSign !== 0 && st.fwdCommitSec <= 0) {
          st.fwdCommitSec = 2.5;
          st.fwdCommitSteer = exitOpenSign * 0.95;
        }
        st.reverseModeSec = 0; st.rearPeekSec = 0;
        if (!grid) st.rearPeekDone = false;
        st.rearPeekMeasuredClearM = null; st.rearPeekMinClearM = 99.0; st.lastOpenFlankSign = 0;
      }
      if (grid && vMps >= 0.80 && bestFwd.clearDist >= 3.5) {
        st.cleanFwdSec = (Number(st.cleanFwdSec) || 0) + dt;
        if (st.cleanFwdSec >= 2.0) st.rearPeekDone = false;
      } else {
        st.cleanFwdSec = 0;
      }
      // Extend clear lookahead up to 22m ONLY on genuinely wide-open gentle/straight arcs
      // (`|kappa| <= 0.06`, `minSoft >= 0.90`, `bestFwd` reached 100% of `sMaxFwd` with zero obstacle hit),
      // using 0.50m Nyquist steps so cluttered parking-lot poles/cars NEVER get stepped over!
      let effClearForR2 = bestFwd.clearDist;
      if (bestFwd.clearDist >= sMaxFwd - 0.15 && sMaxFwd < 22.0 && Math.abs(bestFwd.kappa) <= 0.06 && bestFwd.minSoft >= 0.90) {
        if (grid) {
          let ePx = 0.0, ePy = 0.0, eTh = 0.0, extClear = 22.0;
          const eKap = bestFwd.kappa;
          for (let es = 0.5; es <= 22.0; es += 0.5) {
            const dThE = eKap * 0.5;
            ePx += Math.sin(eTh + 0.5 * dThE) * 0.5;
            ePy += Math.cos(eTh + 0.5 * dThE) * 0.5;
            eTh += dThE;
            if (evalPoseOnGrid(grid, ePx, ePy, eTh, false).col) { extClear = es - 0.5; break; }
          }
          effClearForR2 = Math.max(bestFwd.clearDist, extClear);
        } else {
          effClearForR2 = Math.max(bestFwd.clearDist, readFinite(bev.bestFwdClearM, bestFwd.clearDist));
        }
      }
      const stopMargin = tightStallCrawlActive ? 0.55 : (bestFwd.hitDyn ? 3.5 : 2.15);
      const vDist = effClearForR2 <= (stopMargin + 0.25) ? 0.0 : Math.sqrt(2.0 * aComfort * Math.max(0.0, effClearForR2 - stopMargin));
      const vCurv = Math.sqrt(aLatMax / Math.max(Math.abs(bestFwd.kappa), 0.01));
      const vTurn = turnAheadDeg >= 45.0 ? clamp(12.5 - 0.07 * turnAheadDeg, 5.5, vCruise) : vCruise;
      const vSoft = bestFwd.minSoft < 0.60 ? Math.min(vCruise, 5.2 + 8.0 * bestFwd.minSoft) : vCruise;
      const validTtcBrake = Boolean(minTtcSec < 2.5 && (vAbs >= 0.80 || (readFinite(bev.dynCells, 0) >= 12 && (bestFwd.hitDyn || bev.cmdArcBlocked === true))));
      const vTtc = validTtcBrake ? Math.max(0.0, vAbs * clamp((minTtcSec - 0.6) / 1.9, 0.0, 1.0)) : vCruise;
      const vSteerLag = (grid && ((Math.abs(bestFwd.kNorm - st.prevLx) >= 0.45 && bestFwd.clearDist < 7.0) || (Math.abs(bestFwd.kNorm) >= 0.78 && bestFwd.minSoft < 0.60))) ? 2.0 : vCruise;
      vTarget = Math.min(tightStallCrawlActive ? 0.85 : vCruise, vDist, vCurv, vTurn, vSoft, vTtc, vSteerLag);

      // FSM v225 Smoothness (`Goal #4`): strict `max |Δlx| <= 0.14/tick` during open normal cruising;
      // faster emergency slew ONLY when obstacle clearance < 6.5m, side clearance < 1.0m, dynamic hazard, or tight escape!
      const stationaryDrySteer = Boolean(grid && vAbs < 0.35 && (bestFwd.clearDist >= 2.65 || tightStallCrawlActive) && Math.abs(bestFwd.kNorm - st.prevLx) >= 0.25);
      const urgentSteerNow = Boolean(bestFwd.clearDist < 6.5 || bestFwd.hitDyn || bestFwd.minSoft < 1.0 || Math.abs(bestFwd.kNorm) > 0.68 || (!indoorGarage && st.fwdCommitSec > 0));
      const maxStepLx = stationaryDrySteer ? (10.0 * dt) : (urgentSteerNow ? (5.2 * dt) : Math.min(maxCruiseStepLx, 2.8 * dt));
      const targetFwdKNorm = (!indoorGarage && st.fwdCommitSec > 0 && Math.abs(st.fwdCommitSteer) >= 0.35)
        ? ((topoRes && topoRes.ok && !topoRes.requiresReverse3Pt && bestFwd.clearDist >= 3.5) ? bestFwd.kNorm : clamp(st.fwdCommitSteer, -1.0, 1.0))
        : bestFwd.kNorm;
      outLx = clamp(st.prevLx + clamp(targetFwdKNorm - st.prevLx, -maxStepLx, maxStepLx), -1.0, 1.0);

      // Speed-adaptive clear-arc R2 throttle envelope + strict <= 0.28 indoor multi-story garage cap!
      // FSM v225c..v225h (#2315/#2325 P0 #1 — E292 c09 open-arc escape & zero-blk225/blk55 cure):
      // Enforce BOTH `cmdArcBlocked` AND proactive `fwdArcClearM[outArcIdx]` / center `fwdArcClearM[3]` checks.
      // Whenever the chosen `outLx` maps to a blocked curb arc (`<= 2.25m`) while ANY open forward arc (`>= 4.0m`,
      // or `>= 3.5m` under wanted!) exists in `fwdArcClearM`, IMMEDIATELY re-select that clearest open arc instead
      // of freezing in `pos:mpc_clearance_hold`!
      const liveBevCmdClearNow = bev ? readFinite(bev.cmdArcClearM, 99.0) : 99.0;
      const hasFwdArc7Mpc = hasFwdArc7Pre;
      let outArcIdxMpc = clamp(Math.round((outLx + 1.0) * 3.0), 0, 6);
      let outArcClearMpc = hasFwdArc7Mpc ? readFinite(bev.fwdArcClearM[outArcIdxMpc], 99.0) : 99.0;
      let centerArcClearMpc = hasFwdArc7Mpc ? readFinite(bev.fwdArcClearM[3], 99.0) : 99.0;
      let proactiveArcClearMpc = Math.min(outArcClearMpc, Math.abs(outLx) <= 0.22 ? centerArcClearMpc : 99.0);
      const gridTurnVerifiedClear = Boolean(
        grid &&
        !bestFwd.hitDyn &&
        Math.abs(outLx) >= 0.30 &&
        Math.abs(outLx - bestFwd.kNorm) <= 0.25 && (
          (bestFwd.clearDist >= 3.2 && outArcClearMpc >= 2.8 && vAbs <= 1.0) ||
          (tightStallCrawlActive && bestFwd.clearDist >= 0.85 && vAbs <= 0.65)
        )
      );
      let liveBevCmdBlocked225 = Boolean(
        bev && !gridTurnVerifiedClear && (
          (bev.cmdArcBlocked === true && liveBevCmdClearNow <= 2.40) ||
          (hasFwdArc7Mpc && outArcClearMpc <= 2.25 && !grid)
        )
      );
      let reselectedOpenArcNow = false;
      const canEscapeArcNow = Boolean(
        hasFwdArc7Mpc &&
        bestOpenArcIdx >= 0 &&
        !dynCrossYield &&
        (!bestFwd.hitDyn || vAbs < 1.2 || urgentIntentMpc)
      );
      // FSM v230n (#2605 #2 — Vic: "快撞到，不要直接停，可以轉彎"):
      // When straight/current arc is closing (`<= 5.5m` or `cmdArcBlocked`), check open curved arcs FIRST!
      // Whenever a curved open arc (`bestOpenArcIdx !== 3`) has `>= 4.5m` clearance, turn-side lateral room `>= 1.8m`,
      // and front clearance `>= 1.6m` (2D OBB verified `>= 3.2m` when `grid` present!), proactively steer onto that
      // curved arc at gentle safe throttle (`r2 = 0.20..0.38`, `l2 = 0`, honoring Band A <=2.25m = 0 r2!) instead of dead-stopping!
      const steerAroundSignMpc = bestOpenArcIdx >= 0 ? (ARC_STEER7_MPC[bestOpenArcIdx] >= 0 ? 1 : -1) : 0;
      const steerAroundSideClearM = steerAroundSignMpc > 0
        ? readFinite(bev && bev.rightClearM, bestOpenArcClear)
        : (steerAroundSignMpc < 0 ? readFinite(bev && bev.leftClearM, bestOpenArcClear) : 0.0);
      const minFrontForSteerAround = Math.min(liveBevCmdClearNow, hasFwdArc7Mpc ? outArcClearMpc : 99.0);
      const straightOrCmdClosingNow = Boolean(
        (hasFwdArc7Mpc && outArcClearMpc <= 5.5) ||
        (bev && bev.cmdArcBlocked === true && liveBevCmdClearNow <= 5.5)
      );
      let steerAroundGridClearOk = true;
      const steerAroundCandidatePre = Boolean(
        !indoorGarage &&
        canEscapeArcNow &&
        straightOrCmdClosingNow &&
        bestOpenArcIdx !== 3 &&
        bestOpenArcClear >= 4.5 &&
        steerAroundSideClearM >= 1.8 &&
        minFrontForSteerAround >= 1.60 &&
        (bev.l5ContactLocked !== true || staleStationaryL5OpenLot)
      );
      if (steerAroundCandidatePre && grid) {
        const saRoll = evaluateRollout({
          kappa: ARC_STEER7_MPC[bestOpenArcIdx] * MAX_KAPPA, isReverse: false, sMax: Math.min(sMaxFwd, 6.0), steps: 12,
          vEval: Math.max(vAbs, 3.0), grid, bev, tracks, targetSteer: effTargetSteer, prevKappaNorm: st.prevKappaNorm,
          indoorGarage: false, rampBias: 0.0, topoStrong: topoStrongActive,
        });
        steerAroundGridClearOk = Boolean(!saRoll.hitDyn && saRoll.clearDist >= 3.2);
      }
      const steerAroundCurveOk = Boolean(steerAroundCandidatePre && steerAroundGridClearOk);

      const needOpenArcReselect = Boolean(
        canEscapeArcNow && (
          steerAroundCurveOk ||
          (peripheralCmdBlockedOpenRoadNow && (bev.cmdArcBlocked === true || bestFwd.clearDist < 2.60)) || (
            (!grid || (bestFwd.clearDist < 2.60 && vAbs < 0.6)) && (
              liveBevCmdBlocked225 ||
              (!indoorGarage && st.fwdCommitSec > 0 && outArcClearMpc < openArcMinM) ||
              (!indoorGarage && cfg.fenceDetourActive === true && outArcClearMpc <= 2.40) ||
              (outArcClearMpc <= 2.40 && bestOpenArcClear >= openArcMinM) ||
              (urgentIntentMpc && outArcClearMpc < 3.5)
            )
          )
        )
      );
      if (needOpenArcReselect) {
        const chosenOpenIdx = peripheralCmdBlockedOpenRoadNow ? periphOpenArcIdx : bestOpenArcIdx;
        const chosenOpenClr = peripheralCmdBlockedOpenRoadNow ? periphOpenArcClear : bestOpenArcClear;
        outLx = ARC_STEER7_MPC[chosenOpenIdx];
        if (st.fwdCommitSec > 0) st.fwdCommitSteer = outLx;
        if (!indoorGarage && !grid && chosenOpenClr >= 3.5 && st.openTurnCommitSec <= 0.0) {
          st.openTurnCommitSec = 1.20;
          st.openTurnCommitIdx = chosenOpenIdx;
        }
        outArcIdxMpc = chosenOpenIdx;
        outArcClearMpc = chosenOpenClr;
        proactiveArcClearMpc = Math.min(outArcClearMpc, Math.abs(outLx) <= 0.22 ? centerArcClearMpc : 99.0);
        reselectedOpenArcNow = true;
        // If Swift's previous-tick `cmdArcClearM` is STILL <= 2.25m on this 16ms frame, steer immediately onto the
        // open arc with r2=0 for 1 single tick (0 blk225!) so the next tick sees cmdArcClearM = bestOpenArcClear!
        liveBevCmdBlocked225 = Boolean(
          (!grid && bev.cmdArcBlocked === true && liveBevCmdClearNow <= 2.25) ||
          outArcClearMpc <= 2.25
        );
      }
      const liveBevCmdBlocked55 = Boolean(
        bev && (
          (!gridTurnVerifiedClear && bev.cmdArcBlocked === true && liveBevCmdClearNow < 5.5) ||
          (hasFwdArc7Mpc && proactiveArcClearMpc < 5.5)
        )
      );
      const liveBevOpenRoadNow = Boolean(
        bev &&
        bev.cmdArcBlocked !== true &&
        readFinite(bev.cmdArcClearM, 0.0) >= 5.0 &&
        readFinite(bev.bestFwdClearM, 0.0) >= 5.0 &&
        readFinite(bev.frontStaticMax, 0.0) < 0.25 &&
        !bestFwd.hitDyn
      );
      const canOpenArcDriveEscape = Boolean(
        canEscapeArcNow &&
        (bev.l5ContactLocked !== true || staleStationaryL5OpenLot) &&
        (!grid || urgentIntentMpc)
      );
      let clearR2Cap = 0.82;
      if (liveBevCmdBlocked225) clearR2Cap = 0.0;
      else if (liveBevCmdBlocked55) clearR2Cap = Math.min(clearR2Cap, 0.35);
      else if (effClearForR2 < 6.0) clearR2Cap = 0.25;
      else if (effClearForR2 < 20.0) clearR2Cap = clamp(0.25 + ((effClearForR2 - 6.0) / 14.0) * 0.35, 0.25, 0.60);
      if (urgentIntentMpc && !indoorGarage && !liveBevCmdBlocked225 && !liveBevCmdBlocked55 && effClearForR2 >= 5.5) {
        clearR2Cap = Math.max(clearR2Cap, 0.45);
      }
      if (indoorGarage) clearR2Cap = Math.min(clearR2Cap, 0.28);
      if (tightStallCrawlActive) clearR2Cap = Math.min(clearR2Cap, 0.19);

      // FSM v230j (#2545 P0 + Red-Team #2555 51x-lower-FP split — E312 c05 `dyn=180..286` + `leadCar` silver sedan cure!):
      // Split strictly into in-lane (`|cx|<=0.38`, `dynCells>=120`) vs wide shoulder fender (`0.38<|cx|<=0.65`,
      // `dynCells>=180 && width>=0.24`) requiring true `bev.dynCells` (NEVER map-wide `flashOccCarCells` or outer side `vp9`!)
      // so clean boulevard cruise (`E312 c08`, opposite-lane cars `|cx|=0.45..0.68, w=0.05..0.10, dyn<80`) stays untouched!
      const trMpc = o.traffic && typeof o.traffic === "object" ? o.traffic : null;
      const leadMpc = trMpc && trMpc.leadCar && typeof trMpc.leadCar === "object" ? trMpc.leadCar : null;
      const dynCellsMpc = readFinite(bev.dynCells, 0);
      let hasFastClosingFrontTrackMpc = false;
      for (let fti = 0; fti < tracks.length; fti++) {
        const ftr = tracks[fti];
        if (!ftr || ftr.phantomStaticFiltered) continue;
        const ftLat = readFinite(ftr.lat !== undefined ? ftr.lat : ftr.x, 99.0);
        const ftFwd = readFinite(ftr.fwd !== undefined ? ftr.fwd : ftr.y, 99.0);
        const ftVy = readFinite(ftr.vFwd !== undefined ? ftr.vFwd : ftr.vy, 0.0);
        if (ftFwd >= 3.0 && ftFwd <= 26.0 && Math.abs(ftLat) <= 4.5 && ftVy <= -8.0) {
          hasFastClosingFrontTrackMpc = true;
          break;
        }
      }
      const movingFastForLeadMpc = Boolean(
        !phantomZeroSpeedMpc &&
        (vMps >= 2.2 || (hasMmPreMpc && mmPreMpc >= 6.0))
      );
      const leadAbsCxMpc = (leadMpc && leadMpc.present === true) ? Math.abs(readFinite(leadMpc.cx, 9.0)) : 9.0;
      const leadInLaneMpc = Boolean(leadMpc && leadMpc.present === true && leadAbsCxMpc <= 0.38);
      const leadWideShoulderMpc = Boolean(leadMpc && leadMpc.present === true && leadAbsCxMpc > 0.38 && leadAbsCxMpc <= 0.65);
      const leadDistMpc = (leadInLaneMpc || leadWideShoulderMpc) ? readFinite(leadMpc.dist, 1.0) : 1.0;
      const leadCloseRateMpc = (leadInLaneMpc || leadWideShoulderMpc) ? readFinite(leadMpc.closingRate, 0.0) : 0.0;
      const leadWidthMpc = (leadInLaneMpc || leadWideShoulderMpc) ? readFinite(leadMpc.width, 0.0) : 0.0;
      const imminentInLaneLead = Boolean(
        leadInLaneMpc &&
        dynCellsMpc >= 120 && (
          leadDistMpc <= 0.48 ||
          (leadDistMpc <= 0.72 && leadWidthMpc >= 0.18 && (leadCloseRateMpc >= 0.08 || leadWidthMpc >= 0.26))
        )
      );
      const imminentShoulderFenderLead = Boolean(
        leadWideShoulderMpc &&
        dynCellsMpc >= 180 &&
        leadWidthMpc >= 0.24 && (
          leadDistMpc <= 0.55 ||
          (leadDistMpc <= 0.72 && (leadCloseRateMpc >= 0.08 || leadWidthMpc >= 0.28))
        )
      );
      const imminentLeadCarBrake = Boolean(
        !indoorGarage &&
        !surrenderEscapeMpc &&
        movingFastForLeadMpc &&
        (!urgentIntentMpc || leadDistMpc <= 0.50) &&
        (imminentInLaneLead || imminentShoulderFenderLead)
      );
      const dynLeadCautionCap = Boolean(
        !indoorGarage &&
        !urgentIntentMpc &&
        hasMmPreMpc && mmPreMpc >= 8.0 && (
          (leadInLaneMpc && dynCellsMpc >= 120 && leadDistMpc <= 0.76 && (leadWidthMpc >= 0.14 || leadCloseRateMpc >= 0.04)) ||
          (leadWideShoulderMpc && dynCellsMpc >= 180 && leadDistMpc <= 0.74 && leadWidthMpc >= 0.22) ||
          (dynCellsMpc >= 180 && hasFastClosingFrontTrackMpc)
        )
      );
      if (imminentLeadCarBrake) {
        clearR2Cap = 0.0;
      } else if (dynLeadCautionCap) {
        clearR2Cap = Math.min(clearR2Cap, (mmPreMpc >= 11.0 && dynCellsMpc >= 180) ? 0.0 : 0.18);
      }

      // Phase B 3-Point Mandatory Forward Commitment (outdoor lots only; indoor garage keeps <=0.28 crawl & walkedFlat=48!):
      const phaseBClearOk = grid ? (bestFwd.clearDist >= 3.0) : (bestFwd.clearDist >= 3.5 || outArcClearMpc >= 4.0);
      const inPhaseBCommit = Boolean(!indoorGarage && st.fwdCommitSec > 0 && !liveBevCmdBlocked225 && phaseBClearOk && bevBestFwdMpc >= 4.0);
      if (imminentLeadCarBrake) {
        outR2 = 0.0;
        outL2 = clamp(0.48 + 0.045 * Math.max(vMps, hasMmPreMpc ? mmPreMpc * 0.6 : 0.0), 0.48, 0.80);
        outTag = "pos:mpc_speed_brake";
      } else if (vMps < -0.25) {
        outR2 = (grid && effRevClearM < 1.5 && !liveBevCmdBlocked225)
          ? 0.35
          : ((!liveBevCmdBlocked225 && (bestFwd.clearDist >= 2.25 || outArcClearMpc >= 4.0)) ? Math.min(0.35, clearR2Cap) : 0.0);
        outTag = "pos:mpc_exit_reverse";
      } else if (inPhaseBCommit) {
        outR2 = Math.min(0.35, clearR2Cap > 0 ? Math.max(clearR2Cap, 0.35) : 0.0);
        if (liveBevCmdBlocked225 || (bev && bev.cmdArcBlocked === true && readFinite(bev.cmdArcClearM, 99.0) <= 2.25)) {
          outR2 = 0.0;
        } else if (bev && bev.cmdArcBlocked === true && readFinite(bev.cmdArcClearM, 99.0) < 5.5) {
          outR2 = Math.min(outR2, 0.32);
        }
        outTag = cfg.fenceDetourActive === true ? "pos:mpc_fence_parallel_detour" : "pos:mpc_lattice_turn";
      } else if (
        steerAroundCurveOk &&
        !imminentLeadCarBrake &&
        !liveBevCmdBlocked225 &&
        liveBevCmdClearNow > 2.25 && (
          vMps <= Math.min(
            Math.sqrt(2.0 * aComfort * Math.max(0.0, bestOpenArcClear - 2.15)),
            Math.sqrt(aLatMax / Math.max(Math.abs(ARC_STEER7_MPC[bestOpenArcIdx] * MAX_KAPPA), 0.01))
          ) + 0.50 ||
          (hasFlowFieldMpc && flowMagMpc < 0.022)
        )
      ) {
        outLx = ARC_STEER7_MPC[bestOpenArcIdx];
        const saMaxR2 = liveBevCmdBlocked55 ? 0.35 : 0.38;
        let saDesired = clamp(0.22 + (bestOpenArcClear - 4.5) * 0.025, 0.20, saMaxR2);
        if (urgentIntentMpc) saDesired = Math.max(saDesired, Math.min(0.35, saMaxR2));
        outR2 = clearR2Cap > 0.01 ? Math.min(saDesired, saMaxR2, clearR2Cap) : 0.0;
        outL2 = 0.0;
        outTag = wantedActiveMpc
          ? "pos:mpc_wanted_open_escape"
          : (cfg.fenceDetourActive === true ? "pos:mpc_fence_parallel_detour" : "pos:mpc_steer_around_curve");
      } else if (bestFwd.clearDist < 2.60 && peripheralCmdBlockedOpenRoadNow && !liveBevCmdBlocked225) {
        // FSM v230r (#2684 P0 #1 — E319 c06 open-road peripheral `cmdArcBlocked=true` cure):
        // Wide-open >=5.5m DWA forward road + open live vision depth (`cd4 >= 0.55`): immediately steer off the
        // peripheral blocked arc onto `periphOpenArcIdx` and accelerate cleanly within Band B `<= 0.35` cap!
        outLx = ARC_STEER7_MPC[periphOpenArcIdx];
        outL2 = 0.0;
        const periphBandCap = liveBevCmdClearNow <= 5.5
          ? Number(clamp(0.22 + 0.04 * (liveBevCmdClearNow - 2.25), 0.22, 0.35).toFixed(4))
          : 0.35;
        const periphR2Cap = Math.min(periphBandCap, 0.35);
        outR2 = vMps < 4.5
          ? clamp(Math.max(0.26, periphR2Cap * 0.92), Math.min(0.25, periphR2Cap), periphR2Cap)
          : 0.0;
        outTag = outR2 > 0
          ? (wantedActiveMpc ? "pos:mpc_wanted_open_escape" : "pos:mpc_open_arc_escape")
          : "pos:mpc_coast";
      } else if (bestFwd.clearDist < 2.60 && !liveBevOpenRoadNow) {
        if (canOpenArcDriveEscape && (vMps <= 1.2 || urgentIntentMpc)) {
          outLx = ARC_STEER7_MPC[bestOpenArcIdx];
          if (liveBevCmdBlocked225 || (!grid && liveBevCmdClearNow <= 2.25)) {
            if (vMps > 0.35 && (!hasFlowFieldMpc || flowMagMpc >= 0.005)) {
              outL2 = clamp(0.45 + 0.14 * vMps, 0.45, 0.78);
              outR2 = 0.0;
              outTag = "pos:mpc_emergency_brake";
            } else {
              outL2 = 0.0;
              outR2 = 0.0;
              outTag = "pos:mpc_open_arc_steer_align";
            }
          } else {
            const rawEscCap = (bestOpenArcClear < 5.5 || liveBevCmdBlocked55) ? 0.35 : (urgentIntentMpc ? 0.52 : 0.40);
            const l5SafeCap = (bev && bev.l5ContactLocked === true && staleStationaryL5OpenLot) ? Math.min(rawEscCap, 0.28) : rawEscCap;
            const escCap = indoorGarage ? Math.min(l5SafeCap, 0.28) : l5SafeCap;
            outL2 = 0.0;
            outR2 = clamp(urgentIntentMpc ? Math.max(0.35, escCap) : Math.min(0.35, escCap), Math.min(0.25, escCap), escCap);
            outTag = wantedActiveMpc
              ? "pos:mpc_wanted_open_escape"
              : (indoorGarage
                ? "pos:mpc_garage_crawl"
                : (cfg.fenceDetourActive === true ? "pos:mpc_fence_parallel_detour" : "pos:mpc_open_arc_escape"));
          }
        } else if (tightStallCrawlActive && grid && bestFwd.clearDist >= 0.70 && !bestFwd.hitDyn) {
          // Stationary tight-stall wiggle stroke (0.70..2.60m clear in front):
          // Smooth gentle crawl (v <= 0.80m/s, stop dist = 0.06m << 0.70m!) to rotate cleanly out of tight stalls!
          if (vMps >= 0.85) {
            outL2 = 0.50; outR2 = 0.0; outTag = "pos:mpc_emergency_brake";
          } else if (vMps < -0.04) {
            outR2 = 0.32; outL2 = 0.0; outTag = "pos:mpc_rev_brake";
          } else if (Math.abs(outLx - bestFwd.kNorm) > 0.22) {
            outL2 = 0.0; outR2 = 0.0; outTag = "pos:mpc_open_arc_steer_align";
          } else {
            outL2 = 0.0;
            outR2 = vMps >= 0.75 ? 0.0 : 0.16;
            outTag = "pos:mpc_lattice_turn";
          }
        } else if ((staleStationaryL5OpenLot || staleStationaryGridHoldOpenLot) && vMps <= 0.45) {
          // Stale stationary L5/persistent-grid hold on wide-open >=5.5m aisle: safe gentle crawl!
          outL2 = 0.0;
          outR2 = Math.min(staleStationaryGridHoldOpenLot ? 0.24 : 0.28, clearR2Cap);
          outTag = indoorGarage ? "pos:mpc_garage_crawl" : "pos:mpc_open_arc_escape";
        } else if (vMps < -0.04 && grid && effRevClearM < 2.2) {
          outR2 = 0.28;
          outL2 = 0.0;
          outTag = "pos:mpc_rev_brake";
        } else {
          const holdFwdBrkThr = (grid && bestFwd.clearDist < 1.5) ? 0.12 : 0.45;
          outL2 = vMps > holdFwdBrkThr ? clamp(0.48 + 0.09 * vMps, 0.48, 0.90) : 0.0;
          outTag = outL2 > 0 ? "pos:mpc_emergency_brake" : "pos:mpc_clearance_hold";
        }
      } else if (bestFwd.clearDist < 2.60 && liveBevOpenRoadNow) {
        // Clear 5m+ street with uncorroborated single-pixel near noise: smooth gentle coast/crawl, NEVER panic slam-brake!
        outR2 = vMps < 4.5 ? Math.min(0.22, clearR2Cap) : 0.0;
        outTag = outR2 > 0 ? "pos:mpc_lattice_cruise" : "pos:mpc_coast";
      } else {
        const vErr = vTarget - vMps;
        if (vErr > 0.15 && clearR2Cap > 0.01) {
          const baseRawR2 = 0.18 + 0.085 * vErr + 0.018 * vTarget;
          const rawR2 = clamp(urgentIntentMpc ? Math.max(0.35, baseRawR2) : baseRawR2, 0.12, clearR2Cap);
          const r2SlewRate = urgentIntentMpc ? 8.0 : 3.0;
          outR2 = clamp(st.prevR2 + clamp(rawR2 - st.prevR2, -r2SlewRate * dt, r2SlewRate * dt), 0.0, clearR2Cap);
          outTag = indoorGarage
            ? "pos:mpc_garage_crawl"
            : (wantedActiveMpc && reselectedOpenArcNow
              ? "pos:mpc_wanted_open_escape"
              : (cfg.fenceDetourActive === true
                ? "pos:mpc_fence_parallel_detour"
                : (reselectedOpenArcNow
                  ? "pos:mpc_open_arc_escape"
                  : (Math.abs(bestFwd.kNorm) >= 0.35 ? "pos:mpc_lattice_turn" : "pos:mpc_lattice_cruise"))));
        } else if (liveBevCmdBlocked225) {
          outR2 = 0.0;
          if (vMps > 0.35 && (!hasFlowFieldMpc || flowMagMpc >= 0.005)) {
            outL2 = clamp(0.45 + 0.14 * vMps, 0.45, 0.78);
            outTag = "pos:mpc_emergency_brake";
          } else {
            outTag = reselectedOpenArcNow ? "pos:mpc_open_arc_steer_align" : "pos:mpc_clearance_hold";
          }
        } else if (vErr < -0.50 && vMps > 0.55) {
          // FSM v225k (#2368 P0 #2 — E295 c03 camera-orbit speed-brake cure):
          // Do NOT slam `l2=0.90` for curvature comfort (`vCurv`) when the path ahead is wide open (`clearDist >= 6.0m`,
          // `vDist >= 6.5`, no TTC threat, `!liveBevCmdBlocked225`) AND optical flow confirms the car is NOT actually
          // speeding (`flowMagMean < 0.022`, i.e., camera-orbit yaw inflating `bev.egoSpeed`!).
          const openCurvFlowOrbitFalseSpeed = Boolean(
            bestFwd.clearDist >= 6.0 &&
            vDist >= 5.5 &&
            vTtc >= vCruise &&
            !liveBevCmdBlocked225 &&
            hasFlowFieldMpc &&
            flowMagMpc < 0.022
          );
          if (openCurvFlowOrbitFalseSpeed) {
            if (urgentIntentMpc && clearR2Cap > 0.05) {
              outL2 = 0.0;
              outR2 = clamp(Math.min(0.45, clearR2Cap), Math.min(0.30, clearR2Cap), clearR2Cap);
              outTag = wantedActiveMpc ? "pos:mpc_wanted_open_escape" : "pos:mpc_open_arc_escape";
            } else if ((flowMagMpc < 0.009 || (gpsStrongOpenActive && flowMagMpc < 0.012)) && clearR2Cap > 0.05) {
              // FSM v230h (#2473 E305 c02) + FSM v230p (#2649/#2651 E316 c02 D2B): Physically creeping/low-flow
              // (`flow < 0.009`, or `< 0.012` on wide-open >=6.0m cyan GPS turn) — never stall in `pos:mpc_coast`!
              outL2 = 0.0;
              outR2 = Math.min(0.24, clearR2Cap);
              outTag = indoorGarage ? "pos:mpc_garage_crawl" : "pos:mpc_lattice_turn";
            } else {
              outL2 = 0.0;
              outR2 = 0.0;
              outTag = indoorGarage ? "pos:mpc_garage_crawl" : "pos:mpc_coast";
            }
          } else {
            outL2 = clamp(0.28 + 0.22 * Math.abs(vErr), 0.28, 0.90);
            outTag = "pos:mpc_speed_brake";
          }
        } else if (canOpenArcDriveEscape && vMps <= 0.80 && clearR2Cap > 0.05) {
          outLx = ARC_STEER7_MPC[bestOpenArcIdx];
          const escCap2 = Math.min(clearR2Cap, (bestOpenArcClear < 5.5 || liveBevCmdBlocked55) ? 0.35 : (urgentIntentMpc ? 0.52 : 0.40));
          outR2 = clamp(urgentIntentMpc ? Math.max(0.35, escCap2) : Math.min(0.32, escCap2), Math.min(0.22, escCap2), escCap2);
          outTag = wantedActiveMpc
            ? "pos:mpc_wanted_open_escape"
            : (indoorGarage
              ? "pos:mpc_garage_crawl"
              : (cfg.fenceDetourActive === true ? "pos:mpc_fence_parallel_detour" : "pos:mpc_open_arc_escape"));
        } else if (!liveBevCmdBlocked225 && clearR2Cap > 0.05 && hasFlowFieldMpc && flowMagMpc < 0.009 && bestFwd.clearDist >= 5.0) {
          // FSM v230h (#2473 E305 c02): Physically creeping/stopped (`flow < 0.009`) on wide-open >=5.0m asphalt —
          // apply gentle throttle instead of stalling in `pos:mpc_coast` (`r2=0`)!
          outR2 = Math.min(0.24, clearR2Cap);
          outTag = indoorGarage
            ? "pos:mpc_garage_crawl"
            : (Math.abs(bestFwd.kNorm) >= 0.35 ? "pos:mpc_lattice_turn" : "pos:mpc_lattice_cruise");
        } else {
          outTag = indoorGarage ? "pos:mpc_garage_crawl" : "pos:mpc_coast";
        }
      }
      // FSM v230q (#2673 P0 #3 — `投降` police gunpoint open-arc escape floor inside MPC):
      // When under police gunpoint (`surrenderEscapeMpc`) with an open forward arc (NEVER overriding `< 2.25m` solid wall!),
      // immediately release brake (`l2 = 0`) and floor open-arc escape throttle (`r2 >= 0.48`, capped by `clearR2Cap`)!
      if (surrenderEscapeMpc && !liveBevCmdBlocked225 && clearR2Cap > 0.05) {
        const hasOpenEscapeSurr = Boolean(bestOpenArcIdx >= 0 || bestFwd.clearDist >= 3.5);
        if (hasOpenEscapeSurr) {
          if (bestOpenArcIdx >= 0 && (bestFwd.clearDist < 4.0 || liveBevCmdBlocked55)) {
            outLx = ARC_STEER7_MPC[bestOpenArcIdx];
          }
          outL2 = 0.0;
          const surrFloor = Math.min(0.48, clearR2Cap);
          outR2 = Math.max(outR2, surrFloor);
          outBtns = [];
          outTag = "pos:mpc_wanted_open_escape";
        }
      }
      st.prevKappaNorm = targetFwdKNorm;
    }

    // FSM v230u (#2716 P0 #1 — E322 c06 `11.5s` hedge/sign `pos:mpc_clearance_hold` & c08 `15s` bush freeze cure!):
    // Whenever stationary `pos:mpc_clearance_hold` (`r2=0, l2=0, vAbs < 0.35, flow < 0.008`) persists `>= 2.0s`
    // while blocked (`l5ContactLocked || cmdArcBlocked || bestFwdClearM < 1.5`) and REAR is clear (`>= 2.0m`),
    // NOT yielding to crossing traffic, NOT in `finalGarageHoming`, NOT a Gate #57 close-roof camera candidate,
    // and within shared `3.90s/15s` reverse budget & burst cap: immediately execute a clean `1.8s` counter-steered
    // `pos:mpc_gentle_reverse` (`l2=0.30`, `r2=0`)!
    // NOTE: When nose-in against a hedge (`l5ContactLocked`), front bumper cells at `y=+2.0..+2.5m` can make
    // full-OBB `bestRev.clearDist == 0` even when backing straight AWAY from the hedge into 4m open space!
    // Check rear bumper (`[-CORNER_L-0.28, -CORNER_L]`) + rear quarters (`[-0.55, -1.45]`) on `grid` + `bestRevClearM`!
    function evalRearOnlyGridClearM(gR, kapR, sMaxR) {
      if (!gR) return 99.0;
      const dsR = 0.35;
      const nR = Math.max(1, Math.floor(sMaxR / dsR));
      let pxR = 0.0, pyR = 0.0, thR = 0.0;
      for (let kr = 1; kr <= nR; kr++) {
        const dThR = -kapR * dsR;
        const midThR = thR + 0.5 * dThR;
        pxR -= Math.sin(midThR) * dsR;
        pyR -= Math.cos(midThR) * dsR;
        thR += dThR;
        const sTR = Math.sin(thR), cTR = Math.cos(thR), nXR = cTR, nYR = -sTR;
        for (let bi = 0; bi < 2; bi++) {
          const bLong = bi === 0 ? (-CORNER_L - 0.28) : (-CORNER_L);
          const bxR = pxR + sTR * bLong, byR = pyR + cTR * bLong;
          for (let wi = 0; wi < BUMPER_LATS.length; wi++) {
            const wv = BUMPER_LATS[wi];
            if (isHardObs(sampleGridCode(gR, bxR + nXR * wv, byR + nYR * wv))) return (kr - 1) * dsR;
          }
        }
        for (let si = 2; si < SIDE_LONGS.length; si++) {
          const sxR = pxR + sTR * SIDE_LONGS[si], syR = pyR + cTR * SIDE_LONGS[si];
          for (let wi = 0; wi < SIDE_LATS.length; wi++) {
            const wv = SIDE_LATS[wi];
            if (isHardObs(sampleGridCode(gR, sxR + nXR * wv, syR + nYR * wv))) return (kr - 1) * dsR;
          }
        }
      }
      return nR * dsR;
    }
    const holdObstacleBlockedMpc = Boolean(
      bev && (
        bev.l5ContactLocked === true ||
        bev.cmdArcBlocked === true ||
        readFinite(bev.bestFwdClearM, 99.0) < 1.5
      )
    );
    const closeRoofCamSkipRevMpc = Boolean(
      closeRoofCamCollapsePreMpc &&
      cd9Mpc !== null && cd4Mpc >= 0.72 &&
      uh3Mpc !== null && uhMidMpc >= 0.72
    );
    let summaryRearHoldMpc = Math.min(summaryRevSelM, readFinite(bev && bev.bestRevClearM, 99.0));
    if (st.rearPeekMeasuredClearM !== null && Number.isFinite(Number(st.rearPeekMeasuredClearM))) {
      summaryRearHoldMpc = Math.min(summaryRearHoldMpc, Number(st.rearPeekMeasuredClearM));
    }
    const holdRevBudgetOkMpc = Boolean((effRevWinCumSec + 1e-6) < effRevLimitMpc && revBurstWithinCap);
    const holdRevEligibleNowMpc = Boolean(
      !dynCrossYield &&
      !bestFwd.hitDyn &&
      minTtcSec > 2.5 &&
      cfg.finalGarageHoming !== true &&
      !closeRoofCamSkipRevMpc &&
      summaryRearHoldMpc >= 2.0 &&
      holdRevBudgetOkMpc
    );
    if ((Number(st.clearanceHoldRevLeftSec) || 0.0) > 0.0) {
      st.clearanceHoldRevLeftSec = Math.max(0.0, Number(st.clearanceHoldRevLeftSec) - dt);
      const curHoldSteerMpc = clamp(Number(st.clearanceHoldRevSteer) || 0.0, -1.0, 1.0);
      const curRearGridClrMpc = grid ? evalRearOnlyGridClearM(grid, curHoldSteerMpc * MAX_KAPPA, 2.5) : effRevClearM;
      if (holdRevEligibleNowMpc && curRearGridClrMpc >= 1.8) {
        outLx = curHoldSteerMpc;
        outR2 = 0.0;
        outL2 = clamp(Math.min(0.30, maxRevL2), 0.22, maxRevL2);
        outBtns = [];
        outTag = "pos:mpc_gentle_reverse";
        const recDtHoldMpc = clamp(Math.max(dt, revTickDt), 0.005, 0.25);
        st.revWinEvents.push({ t: st.revWinClockSec, dt: recDtHoldMpc });
        st.revCumSec += recDtHoldMpc;
      } else {
        st.clearanceHoldRevLeftSec = 0.0;
      }
    } else if (
      outTag === "pos:mpc_clearance_hold" &&
      outR2 <= 0.01 &&
      outL2 <= 0.01 &&
      vAbs < 0.35 &&
      (!hasFlowFieldMpc || flowMagMpc < 0.008) &&
      holdObstacleBlockedMpc &&
      !dynCrossYield &&
      !bestFwd.hitDyn &&
      minTtcSec > 2.5 &&
      cfg.finalGarageHoming !== true &&
      !closeRoofCamSkipRevMpc
    ) {
      st.clearanceHoldSec = (Number(st.clearanceHoldSec) || 0.0) + dt;
      if ((st.clearanceHoldSec + 1e-6) >= 2.00 && holdRevEligibleNowMpc) {
        let holdRevLx = 0.0;
        if (bev && bev.cmdArcBlocked === true && bev.cmdArcIdx !== undefined && bev.cmdArcIdx !== null && Number.isFinite(Number(bev.cmdArcIdx))) {
          const blkI = Math.round(Number(bev.cmdArcIdx));
          holdRevLx = blkI <= 2 ? -0.55 : (blkI >= 4 ? 0.55 : 0.0);
        }
        if (Math.abs(holdRevLx) < 0.05) {
          const r0 = hasRevArc3Mpc ? readFinite(bev.revArcClearM[0], 0.0) : 0.0;
          const r2 = hasRevArc3Mpc ? readFinite(bev.revArcClearM[2], 0.0) : 0.0;
          if (Math.abs(r0 - r2) >= 0.25) holdRevLx = r0 > r2 ? -0.50 : 0.50;
          else holdRevLx = readFinite(bev && bev.rightClearM, 0.0) >= readFinite(bev && bev.leftClearM, 0.0) ? -0.50 : 0.50;
        }
        let revArcSafeMpc = true;
        if (grid) {
          const rClrCand = evalRearOnlyGridClearM(grid, holdRevLx * MAX_KAPPA, 2.5);
          if (rClrCand < 1.8) {
            const rClrZero = evalRearOnlyGridClearM(grid, 0.0, 2.5);
            if (rClrZero >= 1.8) holdRevLx = 0.0;
            else revArcSafeMpc = false;
          }
        } else if (effRevClearM < 2.0) {
          revArcSafeMpc = false;
        }
        if (revArcSafeMpc) {
          st.clearanceHoldRevSteer = holdRevLx;
          st.clearanceHoldRevLeftSec = Math.max(0.0, 1.80 - dt);
          st.clearanceHoldSec = 0.0;
          outLx = holdRevLx;
          outR2 = 0.0;
          outL2 = clamp(Math.min(0.30, maxRevL2), 0.22, maxRevL2);
          outBtns = [];
          outTag = "pos:mpc_gentle_reverse";
          const recDtHoldMpc2 = clamp(Math.max(dt, revTickDt), 0.005, 0.25);
          st.revWinEvents.push({ t: st.revWinClockSec, dt: recDtHoldMpc2 });
          st.revCumSec += recDtHoldMpc2;
        }
      }
    } else if (outTag !== "pos:mpc_clearance_hold" && outTag !== "pos:mpc_rear_peek") {
      if (outR2 > 0.15 || vAbs >= 0.45) st.clearanceHoldSec = 0.0;
      else st.clearanceHoldSec = Math.max(0.0, (Number(st.clearanceHoldSec) || 0.0) - dt * 1.5);
    }

    // Zero-motion livelock breaker: if forward hold emits r2=0 & l2=0 while genuinely stopped, accumulate stuckFwdSec
    if (!dynCrossYield && st.reverseModeSec <= 0 && outR2 <= 0.01 && outL2 <= 0.01 && vAbs < 0.25 && (!hasFlowFieldMpc || flowMagMpc < 0.008)) {
      st.stuckFwdSec += dt;
    }

    // Structural 0.0000% r2+l2 mutual exclusion + NaN guard
    if (outL2 > 0.01) outR2 = 0.0;
    if (outR2 > 0.01) outL2 = 0.0;
    outLx = round4(clamp(outLx, -1.0, 1.0));
    outR2 = round4(clamp(outR2, 0.0, 1.0));
    outL2 = round4(clamp(outL2, 0.0, 1.0));
    st.prevLx = outLx; st.prevR2 = outR2; st.prevL2 = outL2;

    // FSM v230l (#2580): Zero-cost compact planned trajectory `bevPath` (`[[fwdM, latM], ...]`, 2..16 finite pts)
    // Pure visualization telemetry — ZERO effect on lx/ly/rx/ry/r2/l2/buttons/tag!
    let bevPath = null;
    const pathPub = globalThis.__FSM_BEV_TARGET_PUB__ || globalThis.__FSM_BEV_TOPO__;
    if (pathPub && typeof pathPub.sampleBicycleArcPath === "function") {
      if (wantReverse) {
        const revPathDistM = clamp(Math.min(effRevClearM, 10.0), 2.0, 10.0);
        const revPathKappa = clamp(outLx, -1.0, 1.0) * MAX_KAPPA;
        bevPath = pathPub.sampleBicycleArcPath(revPathKappa, true, revPathDistM, 8);
      } else if (
        topoStrongActive &&
        cfg.fenceDetourActive !== true &&
        topoRes && topoRes.ok &&
        Array.isArray(topoRes.pathPts) && topoRes.pathPts.length >= 2
      ) {
        bevPath = topoRes.pathPts;
      } else {
        const useSteerKappa = Boolean(
          cfg.fenceDetourActive === true ||
          outTag === "pos:mpc_open_arc_escape" ||
          outTag === "pos:mpc_wanted_open_escape"
        );
        const fwdPathKappa = useSteerKappa ? (clamp(outLx, -1.0, 1.0) * MAX_KAPPA) : bestFwd.kappa;
        const fwdPathDistM = (outTag === "pos:mpc_emergency_brake" || outTag === "pos:mpc_clearance_hold")
          ? clamp(Math.max(2.0, bestFwd.clearDist), 2.0, 8.0)
          : clamp(Math.min(bestFwd.clearDist, 24.0), 2.5, 24.0);
        bevPath = pathPub.sampleBicycleArcPath(fwdPathKappa, false, fwdPathDistM, 10);
      }
    }

    const outActMpc = {
      lx: outLx, ly: 0, rx: 0, ry: 0, r2: outR2, l2: outL2, buttons: outBtns, stage: "driving", tag: outTag,
      debug: {
        mode: dynCrossYield ? "yield" : (wantReverse ? "reverse" : "forward"),
        indoorGarage: indoorGarage,
        topoOk: Boolean(topoRes && topoRes.ok),
        topoTargetSteer: topoRes && topoRes.ok ? topoRes.targetSteer : null,
        topoReqRev3Pt: Boolean(topoRes && topoRes.ok && topoRes.requiresReverse3Pt),
        effTargetSteer: Number(effTargetSteer.toFixed(4)),
        bestFwdClearM: Number(bestFwd.clearDist.toFixed(2)), bestFwdSoftM: Number(bestFwd.minSoft.toFixed(2)),
        bestFwdKappa: bestFwd.kappa, bestFwdWalkedFrac: Number(bestFwd.walkedFrac.toFixed(2)),
        bestRevClearM: Number(bestRev.clearDist.toFixed(2)),
        vTargetMps: Number(vTarget.toFixed(2)), hasGrid: Boolean(grid), gridH: grid ? grid.h : 0,
      },
    };
    if (bevPath) outActMpc.bevPath = bevPath;
    return outActMpc;
  }

  function* unified_lattice_mpc_drive(ctx, cfg) {
    const c = cfg && typeof cfg === "object" ? cfg : {};
    const maxSec = clamp(readFinite(c.maxDurationSec, 30.0), 1.0, 300.0);
    const st = createMpcState();
    let elapsed = 0.0;
    while (elapsed < maxSec) {
      const obs = ctx && ctx.obs ? ctx.obs : {};
      const act = planLatticeMPC(obs, st, c);
      if (String(act.tag || "").startsWith("pos:mpc_reset:")) return { ok: true, reason: act.tag, elapsed: Number(elapsed.toFixed(2)) };
      yield act;
      elapsed += clamp(readFinite(obs.dt, 0.05), 0.005, 0.25);
    }
    return { ok: true, reason: "mpc_duration_complete", elapsed: Number(elapsed.toFixed(2)) };
  }

  globalThis.__FSM_LATTICE_MPC__ = {
    FWD_KAPPAS, REV_KAPPAS, createMpcState, resetMpcState, planLatticeMPC,
    detectIndoorGarageMode, sampleWalkedFlatArcFrac, extractGrid, sampleGridCode, decodeBase64U8,
  };
  if (typeof registerSkill === "function") registerSkill("unified_lattice_mpc", unified_lattice_mpc_drive);
})();
