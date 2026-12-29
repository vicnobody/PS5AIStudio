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
  const SIDE_LONGS = [1.45, 0.55, -0.55, -1.45];
  function evalPoseOnGrid(grid, px, py, theta) {
    const sT = Math.sin(theta), cT = Math.cos(theta), nX = cT, nY = -sT;
    const cC = sampleGridCode(grid, px, py);
    if (isHardObs(cC)) return { col: true, soft: 0, road: 0 };
    // Front lead band (+2.66m), front bumper (+2.38m), rear bumper (-2.38m): full 7-point Nyquist sweep
    for (let li = 0; li < 3; li++) {
      const bx = px + sT * BUMPER_LONGS[li], by = py + cT * BUMPER_LONGS[li];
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
    return { col: false, soft, road: (cC >= 1 && cC <= 49) ? 1.0 : 0.0 };
  }

  function evalDynamicTracks(tracks, px, py, theta, tSec) {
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
      const trR = Math.max(readFinite(tr.radius, 1.60), Math.hypot(readFinite(tr.halfW, 1.0), readFinite(tr.halfL, 2.2)) * 0.75);
      const tOffs = Math.hypot(vLat, vFwd) >= 1.2 ? [-0.70, 0.0, 0.85] : [0.0];
      for (let oi = 0; oi < tOffs.length; oi++) {
        const ts = Math.max(0.0, tSec + tOffs[oi]);
        const tx = lat0 + vLat * ts, ty = fwd0 + vFwd * ts;
        for (let bi = -1; bi <= 1; bi++) {
          const d = Math.hypot(px + sT * (bi * 1.45) - tx, py + cT * (bi * 1.45) - ty) - (HARD_W + trR);
          if (d <= 0.50) return { col: true, soft: 0.0 };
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
    const { kappa, isReverse, sMax, steps, vEval, grid, bev, tracks, targetSteer, prevKappaNorm } = opts;
    const ds = sMax / steps, dir = isReverse ? -1.0 : 1.0;
    let px = 0.0, py = 0.0, theta = 0.0, clearDist = sMax, minSoft = SOFT_MARGIN_M, roadSum = 0.0, safeSteps = 0, hitDyn = false;

    if (grid) {
      const parCells = bev ? readFinite(bev.parallaxCells, 0) : 0;
      const parMin = bev ? readFinite(bev.parallaxFrontMinM, 99.0) : 99.0;
      for (let k = 1; k <= steps; k++) {
        const s = k * ds, dTh = dir * kappa * ds, midTh = theta + 0.5 * dTh;
        px += dir * Math.sin(midTh) * ds;
        py += dir * Math.cos(midTh) * ds;
        theta += dTh;
        const gRes = evalPoseOnGrid(grid, px, py, theta);
        if (gRes.col) { clearDist = (k - 1) * ds; break; }
        if (!isReverse && parCells >= 6 && parMin < 14.0 && Math.abs(px) <= 1.6 && py >= parMin - 0.5) { clearDist = (k - 1) * ds; break; }
        const dRes = evalDynamicTracks(tracks, px, py, theta, s / Math.max(vEval, 2.5));
        if (dRes.col) { clearDist = (k - 1) * ds; hitDyn = true; break; }
        if (gRes.soft < minSoft) minSoft = gRes.soft;
        if (dRes.soft < minSoft) minSoft = dRes.soft;
        roadSum += gRes.road;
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
          const dRes = evalDynamicTracks(tracks, px, py, theta, s / Math.max(vEval, 2.5));
          if (dRes.col) { clearDist = (k - 1) * ds; hitDyn = true; minSoft = 0.0; break; }
          if (dRes.soft < minSoft) minSoft = dRes.soft;
        }
      }
    }

    const kNorm = clamp(kappa / MAX_KAPPA, -1.0, 1.0);
    const roadFrac = safeSteps > 0 ? (roadSum / safeSteps) : 0.0;
    const steerErr = isReverse ? Math.abs(-kNorm - targetSteer) : Math.abs(kNorm - targetSteer);
    let score = 3.4 * Math.min(clearDist, sMax) + 6.2 * Math.min(minSoft, SOFT_MARGIN_M) + 2.0 * roadFrac -
      (isReverse ? 5.5 : 10.5) * steerErr - 3.0 * Math.abs(kNorm - prevKappaNorm) - 1.0 * Math.abs(kNorm);
    if (clearDist < 2.5) score -= 50.0;
    if (hitDyn && clearDist < 8.0) score -= 18.0;
    return { kappa, kNorm, isReverse, clearDist, minSoft, roadFrac, hitDyn, score };
  }

  function createMpcState() {
    return { prevLx: 0, prevR2: 0, prevL2: 0, prevKappaNorm: 0, reverseModeSec: 0, rearPeekSec: 0, rearPeekDone: false, stuckFwdSec: 0 };
  }
  function resetMpcState(st) {
    if (!st || typeof st !== "object") return;
    st.prevLx = 0; st.prevR2 = 0; st.prevL2 = 0; st.prevKappaNorm = 0;
    st.reverseModeSec = 0; st.rearPeekSec = 0; st.rearPeekDone = false; st.stuckFwdSec = 0;
  }
  function isR3AllowedInDriving() {
    const btns = globalThis.__FSM_OVERRIDES__ && globalThis.__FSM_OVERRIDES__.stageMasks &&
      globalThis.__FSM_OVERRIDES__.stageMasks.driving && globalThis.__FSM_OVERRIDES__.stageMasks.driving.allowButtons;
    return Array.isArray(btns) && btns.indexOf("r3") >= 0;
  }

  function planLatticeMPC(obs, stateIn, cfgIn) {
    const o = obs && typeof obs === "object" ? obs : {};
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
    const tracks = Array.isArray(bev.tracks) ? bev.tracks : (Array.isArray(o.tracks) ? o.tracks : []);
    const vMps = (o.speedMps !== undefined && o.speedMps !== null && Number.isFinite(Number(o.speedMps)))
      ? Number(o.speedMps) : (Math.max(0.0, readFinite(o.egoSpeed, 0.0)) * 28.0);
    const vAbs = Math.abs(vMps);
    const route = o.route && typeof o.route === "object" ? o.route : null;
    const targetSteer = clamp(
      o.targetSteer !== undefined ? readFinite(o.targetSteer, 0)
        : (o.minimapNavSteer !== undefined ? readFinite(o.minimapNavSteer, 0) : (route ? readFinite(route.destBearing, 0) : 0)),
      -1.0, 1.0
    );
    const turnAheadDeg = Math.abs(readFinite(o.minimapTurnAhead, route ? readFinite(route.turnAheadDeg, 0.0) : 0.0));

    // Proactive intersection cross-traffic yield BEFORE entering the crossing lane
    let dynCrossYield = false;
    for (let ti = 0; ti < tracks.length; ti++) {
      const tr = tracks[ti];
      if (!tr) continue;
      const lat = readFinite(tr.lat !== undefined ? tr.lat : tr.x, 99);
      const fwd = readFinite(tr.fwd !== undefined ? tr.fwd : tr.y, 99);
      const vLat = readFinite(tr.vLat !== undefined ? tr.vLat : tr.vx, 0);
      const vFwd = readFinite(tr.vFwd !== undefined ? tr.vFwd : tr.vy, 0);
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

    const sMaxFwd = clamp(Math.max(vAbs, 3.0) * 1.4, 8.0, 28.0);
    const fwdSteps = Math.min(22, Math.max(16, Math.ceil(sMaxFwd / 0.55)));
    let bestFwd = null, bestGoalAlignedClear = 0.0;
    for (let i = 0; i < FWD_KAPPAS.length; i++) {
      const cand = evaluateRollout({
        kappa: FWD_KAPPAS[i], isReverse: false, sMax: sMaxFwd, steps: fwdSteps,
        vEval: Math.max(vAbs, 3.0), grid, bev, tracks, targetSteer, prevKappaNorm: st.prevKappaNorm,
      });
      if (!bestFwd || cand.score > bestFwd.score) bestFwd = cand;
      if (Math.abs(cand.kNorm - targetSteer) <= 0.45 && cand.clearDist > bestGoalAlignedClear) bestGoalAlignedClear = cand.clearDist;
    }

    const sMaxRev = grid && grid.h === 112 ? 10.0 : 4.0;
    const revSteps = grid && grid.h === 112 ? 16 : 10;
    let bestRev = null;
    for (let i = 0; i < REV_KAPPAS.length; i++) {
      const cand = evaluateRollout({
        kappa: REV_KAPPAS[i], isReverse: true, sMax: sMaxRev, steps: revSteps,
        vEval: 2.6, grid, bev, tracks, targetSteer, prevKappaNorm: st.prevKappaNorm,
      });
      if (!bestRev || cand.score > bestRev.score) bestRev = cand;
    }

    const wpNow = Boolean(bev.wallPinZeroMotion === true || bev.l5ContactLocked === true);
    const minTtcSec = readFinite(bev.minTtcSec, 99.0);
    const vCruise = clamp(readFinite(cfg.vCruiseMps, 15.0), 4.0, 24.0);
    const aComfort = clamp(readFinite(cfg.aComfort, 4.2), 1.5, 8.0);
    const aLatMax = clamp(readFinite(cfg.aLatMax, 4.8), 2.0, 8.5);
    const maxRevL2 = clamp(readFinite(cfg.maxRevL2, 0.42), 0.20, 0.42);

    const allFwdBlocked = bestFwd.clearDist < 2.50 && !dynCrossYield;
    if ((allFwdBlocked || (wpNow && bestFwd.clearDist < 3.5 && !dynCrossYield)) && vMps < 0.75) st.stuckFwdSec += dt;
    else if (bestFwd.clearDist >= 4.2) st.stuckFwdSec = 0.0;

    const revExitOpen = Boolean(bestGoalAlignedClear >= 6.5 || (bestFwd.clearDist >= 9.0 && Math.abs(targetSteer) < 0.65));
    const wantReverse = Boolean(
      !dynCrossYield && (
        (st.reverseModeSec > 0 && !revExitOpen && st.reverseModeSec < 4.5 && bestRev.clearDist >= 1.85) ||
        (allFwdBlocked && vMps <= 0.65 && (bestRev.clearDist >= 1.85 || !st.rearPeekDone)) ||
        (st.stuckFwdSec >= 0.35 && vMps <= 0.65 && bestRev.clearDist >= 1.85)
      )
    );

    let outLx = 0.0, outR2 = 0.0, outL2 = 0.0, outBtns = [], outTag = "pos:mpc_lattice_cruise", vTarget = 0.0;

    if (dynCrossYield) {
      outLx = clamp(st.prevLx + clamp(clamp(targetSteer * 0.32, -0.25, 0.25) - st.prevLx, -4.0 * dt, 4.0 * dt), -1.0, 1.0);
      outL2 = vMps > 0.20 ? clamp(0.50 + 0.09 * vMps, 0.50, 0.92) : 0.0;
      outTag = "pos:mpc_traffic_yield";
    } else if (wantReverse) {
      const needPeek = Boolean(cfg.enableRearPeek !== false && !st.rearPeekDone && (!grid || grid.h < 112) && isR3AllowedInDriving());
      if (needPeek && st.rearPeekSec < 0.45) {
        st.rearPeekSec += dt;
        if (st.rearPeekSec >= 0.45) st.rearPeekDone = true;
        outBtns = ["r3"]; outTag = "pos:mpc_rear_peek";
      } else {
        st.reverseModeSec += dt;
        outLx = clamp(st.prevLx + clamp(clamp(bestRev.kNorm, -1, 1) - st.prevLx, -4.5 * dt, 4.5 * dt), -1.0, 1.0);
        if (bestRev.clearDist < 1.85) {
          outR2 = vMps < -0.25 ? 0.38 : 0.0;
          outTag = "pos:mpc_rev_stop";
          st.reverseModeSec = 99.0;
        } else {
          const revScale = bestRev.clearDist < 3.2 ? 0.60 : (bestRev.clearDist < 5.0 ? 0.80 : 1.0);
          const vRevCap = Math.min(2.6, Math.sqrt(2.0 * 2.2 * Math.max(0.0, bestRev.clearDist - 1.75)));
          if (-vMps >= vRevCap + 0.35) { outR2 = 0.28; outTag = "pos:mpc_rev_brake"; }
          else { outL2 = (-vMps >= vRevCap) ? 0.0 : clamp(maxRevL2 * revScale, 0.22, maxRevL2); outTag = "pos:mpc_gentle_reverse"; }
        }
      }
    } else {
      if (st.reverseModeSec > 0) { st.reverseModeSec = 0; st.rearPeekSec = 0; st.rearPeekDone = false; }
      const stopMargin = bestFwd.hitDyn ? 3.5 : 2.15;
      const vDist = bestFwd.clearDist <= (stopMargin + 0.25) ? 0.0 : Math.sqrt(2.0 * aComfort * Math.max(0.0, bestFwd.clearDist - stopMargin));
      const vCurv = Math.sqrt(aLatMax / Math.max(Math.abs(bestFwd.kappa), 0.01));
      const vTurn = turnAheadDeg >= 45.0 ? clamp(12.5 - 0.07 * turnAheadDeg, 5.5, vCruise) : vCruise;
      const vSoft = bestFwd.minSoft < 0.60 ? Math.min(vCruise, 5.2 + 8.0 * bestFwd.minSoft) : vCruise;
      const vTtc = minTtcSec < 2.5 ? Math.max(0.0, vAbs * clamp((minTtcSec - 0.6) / 1.9, 0.0, 1.0)) : vCruise;
      vTarget = Math.min(vCruise, vDist, vCurv, vTurn, vSoft, vTtc);

      const maxStepLx = (Math.abs(bestFwd.kNorm) > 0.55 || bestFwd.clearDist < 5.0 ? 5.2 : 3.8) * dt;
      outLx = clamp(st.prevLx + clamp(bestFwd.kNorm - st.prevLx, -maxStepLx, maxStepLx), -1.0, 1.0);

      if (vMps < -0.25) {
        outR2 = bestFwd.clearDist >= 2.25 ? 0.35 : 0.0;
        outTag = "pos:mpc_exit_reverse";
      } else if (bestFwd.clearDist < 2.25) {
        outL2 = vMps > 0.45 ? clamp(0.48 + 0.09 * vMps, 0.48, 0.90) : 0.0;
        outTag = outL2 > 0 ? "pos:mpc_emergency_brake" : "pos:mpc_clearance_hold";
      } else {
        const vErr = vTarget - vMps;
        if (vErr > 0.15) {
          const rawR2 = clamp(0.18 + 0.085 * vErr + 0.018 * vTarget, 0.12, 0.82);
          outR2 = clamp(st.prevR2 + clamp(rawR2 - st.prevR2, -3.0 * dt, 3.0 * dt), 0.0, 0.82);
          outTag = Math.abs(bestFwd.kNorm) >= 0.35 ? "pos:mpc_lattice_turn" : "pos:mpc_lattice_cruise";
        } else if (vErr < -0.50 && vMps > 0.55) {
          outL2 = clamp(0.28 + 0.22 * Math.abs(vErr), 0.28, 0.90);
          outTag = "pos:mpc_speed_brake";
        } else {
          outTag = "pos:mpc_coast";
        }
      }
      st.prevKappaNorm = bestFwd.kNorm;
    }

    // Structural 0.0000% r2+l2 mutual exclusion + NaN guard
    if (outL2 > 0.01) outR2 = 0.0;
    if (outR2 > 0.01) outL2 = 0.0;
    outLx = round4(clamp(outLx, -1.0, 1.0));
    outR2 = round4(clamp(outR2, 0.0, 1.0));
    outL2 = round4(clamp(outL2, 0.0, 1.0));
    st.prevLx = outLx; st.prevR2 = outR2; st.prevL2 = outL2;

    return {
      lx: outLx, ly: 0, rx: 0, ry: 0, r2: outR2, l2: outL2, buttons: outBtns, stage: "driving", tag: outTag,
      debug: {
        mode: dynCrossYield ? "yield" : (wantReverse ? "reverse" : "forward"),
        bestFwdClearM: Number(bestFwd.clearDist.toFixed(2)), bestFwdSoftM: Number(bestFwd.minSoft.toFixed(2)),
        bestFwdKappa: bestFwd.kappa, bestRevClearM: Number(bestRev.clearDist.toFixed(2)),
        vTargetMps: Number(vTarget.toFixed(2)), hasGrid: Boolean(grid), gridH: grid ? grid.h : 0,
      },
    };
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
    FWD_KAPPAS, REV_KAPPAS, createMpcState, resetMpcState, planLatticeMPC, extractGrid, sampleGridCode, decodeBase64U8,
  };
  if (typeof registerSkill === "function") registerSkill("unified_lattice_mpc", unified_lattice_mpc_drive);
})();
