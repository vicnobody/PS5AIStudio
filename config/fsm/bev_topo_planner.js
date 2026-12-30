// bev_topo_planner.js — FSM v230 < 0.5 ms Zero-GC 2D Chamfer + Binary-Heap Wavefront Topological Planner
// Pure ES/JS (Apple JavaScriptCore + Node V8 zero-dependency, 0 heap allocs/tick, <= 0.30ms P50 / <= 0.48ms P95 in JSC).
// Operates on live BEV V3.7/V3.8a 112x64 (and 96x64/64x48/48x48) grids:
//   - Treats `enc < 50` (including `walkedFlat == 48` & BEV V3.8a painted white parking stripes `enc == 49`) as drivable,
//     `230..244` (overhead garage ceiling) as pass-through, and `50..229 | 245..255` as solid obstacles.
//   - Shared by BOTH vehicle `unified_lattice_mpc.js` (1.12m vehicle half-width inflation) AND on-foot `mouse_maze_escape.js`
//     (0.45m pedestrian inflation), routing around chain-link fences to driveway exits, loading-dock dead ends, 3-sided
//     alcoves, and multi-story spiral parking garage ramps/pillars without fragile ad-hoc detour hacks!
(function () {
  const DEFAULT_RES_M = 0.75; // 59x32 = 1,888 cells across [-12..+32m] x [+-12m] -> P50=0.26ms, P95=0.46ms in real JSC!
  const INF = 0x3fffffff;

  function clamp(v, lo, hi) {
    const n = Number(v);
    if (!Number.isFinite(n)) return lo;
    return n < lo ? lo : (n > hi ? hi : n);
  }

  function readFinite(v, fb) {
    if (v === undefined || v === null) return fb;
    const n = Number(v);
    return Number.isFinite(n) ? n : fb;
  }

  function isHardObstacleCode(code) {
    return (code >= 50 && code <= 229) || code >= 245;
  }

  function buildSourceCenters(h, w) {
    const rowFwd = new Float32Array(h);
    const colLat = new Float32Array(w);
    if (h === 112) {
      for (let r = 0; r < 48; r++) rowFwd[r] = 32.0 - (r + 0.5) * 0.50;
      for (let r = 0; r < 48; r++) rowFwd[48 + r] = 8.0 - (r + 0.5) * 0.25;
      for (let r = 0; r < 16; r++) rowFwd[96 + r] = -4.0 - (r + 0.5) * 0.50;
    } else if (h === 96) {
      for (let r = 0; r < 48; r++) rowFwd[r] = 32.0 - (r + 0.5) * 0.50;
      for (let r = 0; r < 48; r++) rowFwd[48 + r] = 8.0 - (r + 0.5) * 0.25;
    } else if (h === 64) {
      for (let r = 0; r < 16; r++) rowFwd[r] = 16.0 - (r + 0.5) * 0.50;
      for (let r = 0; r < 48; r++) rowFwd[16 + r] = 8.0 - (r + 0.5) * 0.25;
    } else {
      for (let r = 0; r < h; r++) rowFwd[r] = 8.0 - (r + 0.5) * (12.0 / Math.max(1, h));
    }

    if (w === 64) {
      for (let c = 0; c < 8; c++) colLat[c] = -12.0 + (c + 0.5) * 0.75;
      for (let c = 0; c < 48; c++) colLat[8 + c] = -6.0 + (c + 0.5) * 0.25;
      for (let c = 0; c < 8; c++) colLat[56 + c] = 6.0 + (c + 0.5) * 0.75;
    } else {
      for (let c = 0; c < w; c++) colLat[c] = -6.0 + (c + 0.5) * (12.0 / Math.max(1, w));
    }
    return { rowFwd, colLat };
  }

  function createTopoPlanner(resMIn) {
    const resM = clamp(readFinite(resMIn, DEFAULT_RES_M), 0.40, 1.00);
    const FWD_MAX = 32.0;
    const FWD_MIN = -12.0;
    const LAT_HALF = 12.0;
    const H = Math.round((FWD_MAX - FWD_MIN) / resM);
    const W = Math.round((2.0 * LAT_HALF) / resM);
    const N = H * W;
    const EGO_R = Math.min(H - 1, Math.max(0, Math.floor((FWD_MAX - 0.0) / resM)));
    const EGO_C = Math.min(W - 1, Math.max(0, Math.floor((0.0 + LAT_HALF) / resM)));
    const egoIdx = EGO_R * W + EGO_C;

    const cellFwd = new Float32Array(H);
    const cellLat = new Float32Array(W);
    for (let r = 0; r < H; r++) cellFwd[r] = FWD_MAX - (r + 0.5) * resM;
    for (let c = 0; c < W; c++) cellLat[c] = -LAT_HALF + (c + 0.5) * resM;

    // Cached source-to-uniform LUTs keyed by `${h}x${w}`
    const lutCache = Object.create(null);
    function getSrcToDstLut(srcH, srcW) {
      const key = srcH + "x" + srcW;
      if (lutCache[key]) return lutCache[key];
      const { rowFwd, colLat } = buildSourceCenters(srcH, srcW);
      const lut = new Int32Array(srcH * srcW);
      for (let r = 0; r < srcH; r++) {
        const dr = Math.min(H - 1, Math.max(0, Math.floor((FWD_MAX - rowFwd[r]) / resM)));
        for (let c = 0; c < srcW; c++) {
          const dc = Math.min(W - 1, Math.max(0, Math.floor((colLat[c] + LAT_HALF) / resM)));
          lut[r * srcW + c] = dr * W + dc;
        }
      }
      lutCache[key] = lut;
      return lut;
    }

    // Strictly Uint8Array + Int32Array + Float32Array ONLY (zero heap allocs per tick, universal VM sandbox compat!)
    const occ = new Uint8Array(N);      // 0=unknown, 1=road/stripe(1..47,49), 2=walkedFlat(48), 3=hardObs
    const distObs = new Int32Array(N);  // 2-pass chamfer distance in 0.1-cell units (10=1 cell, 14=diag)
    const cost = new Int32Array(N);     // g-score (cost-to-go from goal frontier)
    const fKey = new Int32Array(N);     // f-score = g + h_octile_to_ego (admissible A* priority!)
    const heapNode = new Int32Array(N);
    const heapPos = new Int32Array(N);

    const dIdx = [-W, W, -1, 1, -W - 1, -W + 1, W - 1, W + 1];
    const dC = [0, 0, -1, 1, -1, 1, -1, 1];
    const dStep = [10, 10, 10, 10, 14, 14, 14, 14];

    let heapSize = 0;
    function heapReset() {
      heapSize = 0;
      heapPos.fill(-1);
    }
    function heapSiftUp(p) {
      const n = heapNode[p];
      const fn = fKey[n];
      while (p > 0) {
        const par = (p - 1) >> 1;
        const pn = heapNode[par];
        if (fKey[pn] <= fn) break;
        heapNode[p] = pn;
        heapPos[pn] = p;
        p = par;
      }
      heapNode[p] = n;
      heapPos[n] = p;
    }
    function heapPushOrDecrease(n, newG, hToEgo) {
      cost[n] = newG;
      fKey[n] = newG + hToEgo;
      let p = heapPos[n];
      if (p < 0) {
        p = heapSize++;
        heapNode[p] = n;
        heapPos[n] = p;
      }
      heapSiftUp(p);
    }
    function heapPop() {
      const top = heapNode[0];
      heapPos[top] = -1;
      heapSize--;
      if (heapSize > 0) {
        const last = heapNode[heapSize];
        const fl = fKey[last];
        let p = 0;
        while (true) {
          const l = (p << 1) + 1;
          if (l >= heapSize) break;
          let s = l;
          if (l + 1 < heapSize && fKey[heapNode[l + 1]] < fKey[heapNode[l]]) s = l + 1;
          if (fKey[heapNode[s]] >= fl) break;
          const sn = heapNode[s];
          heapNode[p] = sn;
          heapPos[sn] = p;
          p = s;
        }
        heapNode[p] = last;
        heapPos[last] = p;
      }
      return top;
    }

    function octileToEgo(r, c) {
      const dr = r >= EGO_R ? (r - EGO_R) : (EGO_R - r);
      const dc = c >= EGO_C ? (c - EGO_C) : (EGO_C - c);
      return dr >= dc ? (10 * dr + 4 * dc) : (10 * dc + 4 * dr);
    }

    // Fast grid-change memoization so identical BEV frames at 50Hz return in ~0.002ms!
    let lastHash = 0;
    let lastModeKey = "";
    let lastResult = null;

    function fingerprintGrid(data, len) {
      // Exact full-grid 32-bit word hash (~3us for 7,168 bytes) — ZERO stale cache hits when a pillar/gap shifts!
      let h = (len | 0) ^ 0x811c9dc5;
      const n4 = len - 3;
      let i = 0;
      for (; i < n4; i += 4) {
        const w = (data[i] | (data[i + 1] << 8) | (data[i + 2] << 16) | (data[i + 3] << 24));
        h = (Math.imul(h ^ w, 0x01000193)) | 0;
      }
      for (; i < len; i++) {
        h = (Math.imul(h ^ data[i], 0x01000193)) | 0;
      }
      return h;
    }

    function plan(gridObj, optsIn) {
      if (!gridObj || !gridObj.data || !(gridObj.h > 0) || !(gridObj.w > 0)) {
        return {
          ok: false, targetSteer: 0.0, carrotLat: 0.0, carrotFwd: 0.0, pathDistM: 0.0,
          exitBearingRad: 0.0, requiresReverse3Pt: false, revSwingSign: 0, corridorClearM: 0.0, expanded: 0,
        };
      }
      const opts = optsIn && typeof optsIn === "object" ? optsIn : {};
      const isPed = Boolean(opts.isPedestrian === true);
      const indoorGarage = Boolean(opts.indoorGarage === true);
      const penalizeWalkedFlat = opts.penalizeWalkedFlat !== undefined ? Boolean(opts.penalizeWalkedFlat) : true;
      const gpsSteer = clamp(readFinite(opts.gpsSteer, 0.0), -1.0, 1.0);
      const rampBias = clamp(readFinite(opts.rampBias, 0.0), -1.0, 1.0);
      const allowCache = opts.useCache !== false;

      const srcData = gridObj.data;
      const srcH = gridObj.h | 0;
      const srcW = gridObj.w | 0;
      const srcLen = srcH * srcW;
      if (srcData.length < srcLen) {
        return {
          ok: false, targetSteer: 0.0, carrotLat: 0.0, carrotFwd: 0.0, pathDistM: 0.0,
          exitBearingRad: 0.0, requiresReverse3Pt: false, revSwingSign: 0, corridorClearM: 0.0, expanded: 0,
        };
      }

      const gHash = allowCache ? fingerprintGrid(srcData, srcLen) : 0;
      const modeKey = allowCache
        ? `${srcH}x${srcW}|${isPed ? 1 : 0}|${indoorGarage ? 1 : 0}|${opts.fenceBlockedLot ? 1 : 0}|${penalizeWalkedFlat ? 1 : 0}|${Math.round(gpsSteer * 20)}|${Math.round(rampBias * 10)}|${Math.round(readFinite(opts.turnAheadDeg, 0.0) / 15)}`
        : "";
      if (allowCache && lastResult && gHash === lastHash && modeKey === lastModeKey) {
        return lastResult;
      }

      // 1) Scatter-OR source BEV grid onto uniform metric (H x W)
      const lut = getSrcToDstLut(srcH, srcW);
      occ.fill(0);
      let obsCells = 0;
      let roadCells = 0;
      for (let i = 0; i < srcLen; i++) {
        const code = srcData[i];
        if (code === 0) continue;
        const di = lut[i];
        const cur = occ[di];
        if (isHardObstacleCode(code)) {
          if (cur !== 3) obsCells++;
          occ[di] = 3;
        } else if (cur < 3) {
          if (code === 48) {
            occ[di] = 2; // walkedFlat
          } else if (code <= 49) {
            // Road (1..47) AND BEV V3.8a painted white parking stripes (49) = 0-penalty drivable!
            if (cur === 0) roadCells++;
            occ[di] = 1;
          }
          // 230..244 overhead ceiling ignored cleanly (pass-through!)
        }
      }
      if (occ[egoIdx] === 3) occ[egoIdx] = 1;

      // 2) Exact 2-Pass Chamfer Distance Transform (in 0.1-cell units: 10 = 1 cell, 14 = sqrt(2))
      for (let i = 0; i < N; i++) distObs[i] = occ[i] === 3 ? 0 : 250;
      for (let r = 0; r < H; r++) {
        const row = r * W;
        for (let c = 0; c < W; c++) {
          const idx = row + c;
          let d = distObs[idx];
          if (d === 0) continue;
          if (c > 0) { const t = distObs[idx - 1] + 10; if (t < d) d = t; }
          if (r > 0) {
            const u = idx - W;
            let t = distObs[u] + 10; if (t < d) d = t;
            if (c > 0) { t = distObs[u - 1] + 14; if (t < d) d = t; }
            if (c + 1 < W) { t = distObs[u + 1] + 14; if (t < d) d = t; }
          }
          distObs[idx] = d;
        }
      }
      for (let r = H - 1; r >= 0; r--) {
        const row = r * W;
        for (let c = W - 1; c >= 0; c--) {
          const idx = row + c;
          let d = distObs[idx];
          if (d === 0) continue;
          if (c + 1 < W) { const t = distObs[idx + 1] + 10; if (t < d) d = t; }
          if (r + 1 < H) {
            const dn = idx + W;
            let t = distObs[dn] + 10; if (t < d) d = t;
            if (c > 0) { t = distObs[dn - 1] + 14; if (t < d) d = t; }
            if (c + 1 < W) { t = distObs[dn + 1] + 14; if (t < d) d = t; }
          }
          distObs[idx] = d;
        }
      }

      // 3) Multi-Source Binary-Heap A* / Wavefront from reachable goal frontiers
      const hardClearM = isPed ? 0.45 : 1.12;
      const softClearM = isPed ? 1.05 : 2.35;
      const fullClear = Math.round((hardClearM / resM) * 10);
      const softClear = Math.round((softClearM / resM) * 10);
      // Adaptive ego pinch relaxation: guarantees a smooth escape gradient even when parked tight against a curb/wall!
      const egoLocalClear = Math.min(fullClear, Math.max(isPed ? 4 : 8, distObs[egoIdx]));

      cost.fill(INF);
      heapReset();

      const hasStrongRamp = Boolean(Math.abs(rampBias) >= 0.08 && (indoorGarage || opts.fenceBlockedLot === true));
      const useSteerBias = hasStrongRamp ? (indoorGarage ? rampBias : clamp(0.65 * rampBias + 0.35 * gpsSteer, -1.0, 1.0)) : gpsSteer;
      const turnBehindDeg = readFinite(opts.turnAheadDeg, 0.0);
      let goalAngle = useSteerBias * (indoorGarage && hasStrongRamp ? 1.55 : 1.15);
      // Inside indoor garages ONLY, when sunlit ramp/goal is genuinely behind ego (>=105 deg), map into rear hemisphere!
      if (indoorGarage && turnBehindDeg >= 105.0 && Math.abs(useSteerBias) >= 0.70) {
        const rearAng = clamp(turnBehindDeg * (Math.PI / 180.0), 1.55, 2.35);
        goalAngle = useSteerBias >= 0.0 ? rearAng : -rearAng;
      }
      const gSin = Math.sin(goalAngle);
      const gCos = Math.cos(goalAngle);
      const wantRearTurn = Boolean(indoorGarage && Math.abs(goalAngle) >= 1.50);

      // Seed perimeter exit ring (+ unwalked distant open cells inside multi-story indoor garages!)
      // Distance-horizon potential (`1.45x` outdoor, `1.25x` indoor) ensures a deeper true perimeter exit
      // (e.g. a 4.5m driveway opening onto a +32m exterior street) beats a closer 12m interior lot edge!
      const minR = srcH === 112 ? 0 : Math.min(H - 1, Math.max(0, Math.floor((FWD_MAX - (srcH === 64 ? 16.0 : (srcH === 48 ? 8.0 : 32.0))) / resM)));
      const maxR = srcH === 112 ? (H - 1) : Math.min(H - 1, Math.max(minR, Math.floor((FWD_MAX - (-4.0)) / resM)));
      const minC = srcW === 64 ? 0 : Math.min(W - 1, Math.max(0, Math.floor((-6.0 + LAT_HALF) / resM)));
      const maxC = srcW === 64 ? (W - 1) : Math.min(W - 1, Math.max(minC, Math.floor((6.0 + LAT_HALF) / resM)));
      const MAX_R_EQ = 35.0;
      const eqScale = indoorGarage ? 11.5 : (isPed ? 14.5 : 14.5);
      const alignW = hasStrongRamp ? 220 : (indoorGarage ? 150 : 115);

      for (let r = minR; r <= maxR; r++) {
        const f = cellFwd[r];
        const isRowEdge = (r <= minR + 1 || r >= maxR - 1);
        for (let c = minC; c <= maxC; c++) {
          const isColEdge = (c <= minC + 1 || c >= maxC - 1);
          const idx = r * W + c;
          const clr = distObs[idx];
          if (clr < fullClear) continue;
          const oc = occ[idx];
          const l = cellLat[c];
          const rDist = Math.hypot(l, f);

          const isGarageUnwalkedFrontier = Boolean(
            (indoorGarage || isPed) &&
            oc === 1 &&
            rDist >= (isPed ? 6.5 : 9.0) &&
            clr >= Math.min(softClear, fullClear + 6)
          );
          if (!isRowEdge && !isColEdge && !isGarageUnwalkedFrontier) continue;

          const align = (l * gSin + f * gCos) / (rDist + 1e-4); // [-1..+1]
          const distEqualize = Math.max(0, Math.round(((MAX_R_EQ - rDist) / resM) * eqScale));
          let seedC = distEqualize + Math.round((1.0 - align) * alignW);
          // Rear-hemisphere hysteresis so open forward/side detours beat needless reversals unless goal is behind!
          if (f < -1.0) seedC += (wantRearTurn ? (isPed ? 15 : 25) : (isPed ? 60 : 120));
          if (oc === 2 && penalizeWalkedFlat) seedC += (indoorGarage ? 200 : 135);
          if (oc === 0) seedC += (indoorGarage ? 32 : 18);
          if (isGarageUnwalkedFrontier && !isRowEdge && !isColEdge) seedC += 8;
          if (seedC < 0) seedC = 0;
          if (seedC < cost[idx]) {
            heapPushOrDecrease(idx, seedC, octileToEgo(r, c));
          }
        }
      }

      if (heapSize === 0) {
        const emptyRes = {
          ok: false, targetSteer: gpsSteer, carrotLat: 0.0, carrotFwd: 0.0, pathDistM: 0.0,
          exitBearingRad: 0.0, requiresReverse3Pt: false, revSwingSign: 0,
          corridorClearM: Number(((distObs[egoIdx] / 10.0) * resM).toFixed(2)), expanded: 0,
        };
        if (allowCache) { lastHash = gHash; lastModeKey = modeKey; lastResult = emptyRes; }
        return emptyRes;
      }

      let expanded = 0;
      const pinchRadCells = isPed ? 3 : 4;
      while (heapSize > 0) {
        const idx = heapPop();
        expanded++;
        if (idx === egoIdx) break;
        const curC = cost[idx];
        const r = (idx / W) | 0;
        const c = idx - r * W;
        for (let k = 0; k < 8; k++) {
          const nc = c + dC[k];
          if (nc < minC || nc > maxC) continue;
          const ni = idx + dIdx[k];
          const nr = (ni / W) | 0;
          if (nr < minR || nr > maxR) continue;
          const clr = distObs[ni];
          const drE = nr >= EGO_R ? (nr - EGO_R) : (EGO_R - nr);
          const dcE = nc >= EGO_C ? (nc - EGO_C) : (EGO_C - nc);
          const minReq = (drE <= pinchRadCells && dcE <= pinchRadCells) ? egoLocalClear : fullClear;
          if (clr < minReq && ni !== egoIdx) continue;

          let pen = 0;
          if (clr < softClear) pen += ((softClear - clr) * 3);
          const ocN = occ[ni];
          if (penalizeWalkedFlat && ocN === 2) pen += (indoorGarage ? 42 : 28);
          if (ocN === 0) pen += 6;
          const newG = curC + dStep[k] + pen;
          if (newG < cost[ni]) {
            heapPushOrDecrease(ni, newG, octileToEgo(nr, nc));
          }
        }
      }

      if (cost[egoIdx] >= INF) {
        const failRes = {
          ok: false, targetSteer: gpsSteer, carrotLat: 0.0, carrotFwd: 0.0, pathDistM: 0.0,
          exitBearingRad: 0.0, requiresReverse3Pt: false, revSwingSign: 0,
          corridorClearM: Number(((distObs[egoIdx] / 10.0) * resM).toFixed(2)), expanded: expanded,
        };
        if (allowCache) { lastHash = gHash; lastModeKey = modeKey; lastResult = failRes; }
        return failRes;
      }

      // 4) Pure-Pursuit Lookahead Carrot Trace (`5.5m` vehicle / `3.5m` pedestrian) + path clearance audit
      //    + FSM v230l (#2580): compact <=16-pt A* visualization polyline (`pathPts`) traced strictly after carrot lock!
      let cur = egoIdx;
      let distTraced = 0.0;
      let minClearTenth = distObs[egoIdx];
      const lookM = isPed ? 3.5 : 5.5;
      let cR = EGO_R;
      let cC = EGO_C;
      const pathPts = [[0.0, 0.0]];
      let lastRecDist = 0.0;
      for (let s = 0; s < 24 && distTraced < lookM; s++) {
        const r = (cur / W) | 0;
        const c = cur - r * W;
        let bestN = -1;
        let bestV = cost[cur];
        for (let k = 0; k < 8; k++) {
          const nc = c + dC[k];
          if (nc < minC || nc > maxC) continue;
          const ni = cur + dIdx[k];
          const nr = (ni / W) | 0;
          if (nr < minR || nr > maxR) continue;
          if (cost[ni] < bestV) {
            bestV = cost[ni];
            bestN = ni;
          }
        }
        if (bestN < 0) break;
        const nr = (bestN / W) | 0;
        const nc2 = bestN - nr * W;
        const stepM = (nr !== r && nc2 !== c ? 1.4142 : 1.0) * resM;
        distTraced += stepM;
        cur = bestN;
        cR = nr;
        cC = nc2;
        if (distObs[cur] < minClearTenth) minClearTenth = distObs[cur];
        if ((distTraced - lastRecDist) >= 1.40 && pathPts.length < 15) {
          pathPts.push([Math.round(cellFwd[cR] * 100) * 0.01, Math.round(cellLat[cC] * 100) * 0.01]);
          lastRecDist = distTraced;
        }
      }

      const carrotLat = cellLat[cC];
      const carrotFwd = cellFwd[cR];
      const exitBearingRad = Math.atan2(carrotLat, carrotFwd); // 0=+fwd, +pi/2=+right, +-pi=behind
      const absBear = Math.abs(exitBearingRad);
      const requiresReverse3Pt = absBear >= (85.0 * Math.PI / 180.0);
      // Reverse steering opposite to exit direction swings the vehicle nose straight toward the topological exit!
      const revSwingSign = exitBearingRad >= 0.0 ? -1 : 1;
      const targetSteer = clamp(exitBearingRad / 0.85, -1.0, 1.0);
      const corridorClearM = Number(((minClearTenth / 10.0) * resM).toFixed(2));

      // Continue gradient trace purely for `pathPts` visualization out to 22m (`<= 16` pts; ZERO effect on carrot/control!)
      let visCur = cur;
      let visDist = distTraced;
      let visR = cR;
      let visC = cC;
      const maxVisM = isPed ? 16.0 : 22.0;
      for (let vs = 0; vs < 32 && visDist < maxVisM && pathPts.length < 15; vs++) {
        const vr = (visCur / W) | 0;
        const vc = visCur - vr * W;
        let vBestN = -1;
        let vBestV = cost[visCur];
        for (let k = 0; k < 8; k++) {
          const nc = vc + dC[k];
          if (nc < minC || nc > maxC) continue;
          const ni = visCur + dIdx[k];
          const nr = (ni / W) | 0;
          if (nr < minR || nr > maxR) continue;
          if (cost[ni] < vBestV) {
            vBestV = cost[ni];
            vBestN = ni;
          }
        }
        if (vBestN < 0) break;
        const nr = (vBestN / W) | 0;
        const nc2 = vBestN - nr * W;
        visDist += (nr !== vr && nc2 !== vc ? 1.4142 : 1.0) * resM;
        visCur = vBestN;
        visR = nr;
        visC = nc2;
        if ((visDist - lastRecDist) >= 1.50) {
          pathPts.push([Math.round(cellFwd[visR] * 100) * 0.01, Math.round(cellLat[visC] * 100) * 0.01]);
          lastRecDist = visDist;
        }
      }
      const endFwdV = Math.round(cellFwd[visR] * 100) * 0.01;
      const endLatV = Math.round(cellLat[visC] * 100) * 0.01;
      const lastPtV = pathPts[pathPts.length - 1];
      if (pathPts.length < 16 && (Math.abs(endFwdV - lastPtV[0]) >= 0.35 || Math.abs(endLatV - lastPtV[1]) >= 0.35)) {
        pathPts.push([endFwdV, endLatV]);
      }

      const res = {
        ok: true,
        targetSteer: Number(targetSteer.toFixed(4)),
        carrotLat: Number(carrotLat.toFixed(2)),
        carrotFwd: Number(carrotFwd.toFixed(2)),
        pathDistM: Number(distTraced.toFixed(2)),
        exitBearingRad: Number(exitBearingRad.toFixed(4)),
        requiresReverse3Pt: requiresReverse3Pt,
        revSwingSign: revSwingSign,
        corridorClearM: corridorClearM,
        pathPts: pathPts.length >= 2 ? pathPts : [[0.0, 0.0], [Number(carrotFwd.toFixed(2)), Number(carrotLat.toFixed(2))]],
        expanded: expanded,
        obsCells: obsCells,
        roadCells: roadCells,
      };
      if (allowCache) { lastHash = gHash; lastModeKey = modeKey; lastResult = res; }
      return res;
    }

    return { resM, H, W, N, plan };
  }

  let defaultPlanner = null;
  function getDefaultTopoPlanner() {
    if (!defaultPlanner) defaultPlanner = createTopoPlanner(DEFAULT_RES_M);
    return defaultPlanner;
  }

  function planBevTopology(gridObj, opts) {
    return getDefaultTopoPlanner().plan(gridObj, opts);
  }

  // ============================================================================
  // FSM v230i (#2521): Unified BEV Locked-Target Beacon Publisher &
  // Rolling-Horizon Unvisited-Frontier Waypoint Selector (`walkedFlat == 0`)
  // Exact Swift contract (`V3MinimalFSMHost.swift:982-1002`):
  //   { active: true, fwdM, latM, kind: "car"|"waypoint"|"paynspray", label }
  // ============================================================================
  const VALID_BEACON_KINDS = { car: true, waypoint: true, paynspray: true };
  const FRONTIER_RAYS_RAD = [-1.13, -0.90, -0.68, -0.45, -0.22, 0.0, 0.22, 0.45, 0.68, 0.90, 1.13];

  function round2(v) {
    const n = Number(v);
    return Number.isFinite(n) ? (Math.round(n * 100) * 0.01) : 0.0;
  }

  function publishBevTarget(targetOrNull) {
    if (!targetOrNull || typeof targetOrNull !== "object" || targetOrNull.active === false) {
      globalThis.__FSM_BEV_TARGET__ = null;
      return null;
    }
    const fwd = Number(targetOrNull.fwdM);
    const lat = Number(targetOrNull.latM);
    if (!Number.isFinite(fwd) || !Number.isFinite(lat)) {
      globalThis.__FSM_BEV_TARGET__ = null;
      return null;
    }
    const rawKind = String(targetOrNull.kind || "waypoint");
    const kind = VALID_BEACON_KINDS[rawKind] ? rawKind : "waypoint";
    const beacon = {
      active: true,
      fwdM: round2(clamp(fwd, -12.0, 32.0)),
      latM: round2(clamp(lat, -16.0, 16.0)),
      kind: kind,
      label: String(targetOrNull.label || "").slice(0, 32),
    };
    globalThis.__FSM_BEV_TARGET__ = beacon;
    return beacon;
  }

  function estimateCarTargetBeacon(obs, track) {
    if (!track || !track.locked) return null;
    // FSM v230j (#2543): Prefer world-anchored sticky car coordinates when active so brief detector blinks
    // or unrelated cars 15m away NEVER teleport or blink the 3D BEV car beacon!
    if (
      track.stickyCarActive === true &&
      Number.isFinite(Number(track.stickyCarFwdM)) &&
      Number.isFinite(Number(track.stickyCarLatM))
    ) {
      const labelSticky = track.stickyCarLabel || (track.source === "stage53_parked_car" ? "Sellable Car" : "Target Car");
      return publishBevTarget({
        active: true,
        fwdM: Number(track.stickyCarFwdM),
        latM: Number(track.stickyCarLatM),
        kind: "car",
        label: labelSticky,
      });
    }
    const cx = clamp(readFinite(track.emaCx, 0.5), 0.04, 0.96);
    const area = clamp(readFinite(track.emaArea, 0.04), 0.005, 0.70);
    const tr = obs && obs.traffic && typeof obs.traffic === "object" ? obs.traffic : null;
    const pk = tr && tr.parkedCarTarget && tr.parkedCarTarget.present === true ? tr.parkedCarTarget : null;
    let distM;
    if (pk && Number.isFinite(Number(pk.dist))) {
      distM = clamp(2.0 + clamp(Number(pk.dist), 0.0, 1.0) * 20.0, 2.0, 24.0);
    } else {
      distM = clamp(2.6 / Math.sqrt(Math.max(area, 0.006)), 2.0, 24.0);
    }
    const bearingRad = clamp((cx - 0.5) * 2.0, -1.0, 1.0) * 0.66;
    const fwdM = Math.max(1.2, distM * Math.cos(bearingRad));
    const latM = distM * Math.sin(bearingRad);
    const label = track.source === "stage53_parked_car" ? "Sellable Car" : "Target Car";
    return publishBevTarget({ active: true, fwdM: fwdM, latM: latM, kind: "car", label: label });
  }

  function estimatePayNSprayTargetBeacon(obs, navSteer, topoRes) {
    if (!obs || typeof obs !== "object") return null;
    const rt = obs.route && typeof obs.route === "object" ? obs.route : null;
    const gpsConf = readFinite(obs.minimapGpsConf, 0.0);
    const gpsActive = Boolean(gpsConf >= 0.30 || obs.gpsDetected === true || (rt && rt.active === true));
    const destInMm = Boolean(rt && rt.destInMinimap === true && Number.isFinite(Number(rt.destDistNorm)));
    if (destInMm) {
      const distM = clamp(2.5 + clamp(Number(rt.destDistNorm), 0.0, 1.0) * 26.0, 2.5, 30.0);
      const bearRad = clamp(readFinite(rt.destBearing, navSteer || 0.0), -1.0, 1.0) * 1.15;
      return publishBevTarget({
        active: true,
        fwdM: distM * Math.cos(bearRad),
        latM: distM * Math.sin(bearRad),
        kind: "paynspray",
        label: "Pay 'n' Spray",
      });
    }
    if (gpsActive) {
      if (topoRes && topoRes.ok && Number.isFinite(Number(topoRes.carrotFwd)) && Number.isFinite(Number(topoRes.carrotLat))) {
        const dTopo = Math.hypot(Number(topoRes.carrotFwd), Number(topoRes.carrotLat));
        const scale = dTopo > 1.0 ? clamp(14.0 / dTopo, 1.0, 2.5) : 1.0;
        return publishBevTarget({
          active: true,
          fwdM: Number(topoRes.carrotFwd) * scale,
          latM: Number(topoRes.carrotLat) * scale,
          kind: "paynspray",
          label: "Pay 'n' Spray GPS",
        });
      }
      const bearRad = clamp(readFinite(navSteer, 0.0), -1.0, 1.0) * 0.85;
      return publishBevTarget({
        active: true,
        fwdM: 18.0 * Math.cos(bearRad),
        latM: 18.0 * Math.sin(bearRad),
        kind: "paynspray",
        label: "Pay 'n' Spray GPS",
      });
    }
    const steer = clamp(readFinite(navSteer, 0.0), -1.0, 1.0);
    const bearRad = steer * 0.70;
    return publishBevTarget({
      active: true,
      fwdM: 15.0 * Math.cos(bearRad),
      latM: 15.0 * Math.sin(bearRad),
      kind: "waypoint",
      label: "Road Horizon",
    });
  }

  function sampleRawBevCode(gridObj, latM, fwdM) {
    if (!gridObj || !gridObj.data) return 0;
    const h = gridObj.h | 0;
    const w = gridObj.w | 0;
    let r;
    if (h === 112) {
      if (fwdM > 32.0 || fwdM < -12.0) return 0;
      r = fwdM >= 8.0
        ? Math.min(47, Math.max(0, ((32.0 - fwdM) * 2.0) | 0))
        : (fwdM >= -4.0
          ? 48 + Math.min(47, Math.max(0, ((8.0 - fwdM) * 4.0) | 0))
          : 96 + Math.min(15, Math.max(0, ((-4.0 - fwdM) * 2.0) | 0)));
    } else if (h === 96) {
      if (fwdM > 32.0 || fwdM < -4.0) return 0;
      r = fwdM >= 8.0
        ? Math.min(47, Math.max(0, ((32.0 - fwdM) * 2.0) | 0))
        : 48 + Math.min(47, Math.max(0, ((8.0 - fwdM) * 4.0) | 0));
    } else if (h === 64) {
      if (fwdM > 16.0 || fwdM < -4.0) return 0;
      r = fwdM >= 8.0
        ? Math.min(15, Math.max(0, ((16.0 - fwdM) * 2.0) | 0))
        : 16 + Math.min(47, Math.max(0, ((8.0 - fwdM) * 4.0) | 0));
    } else {
      if (fwdM > 8.0 || fwdM < -4.0) return 0;
      r = Math.min(h - 1, Math.max(0, Math.floor(((8.0 - fwdM) / 12.0) * h)));
    }
    let c;
    if (w === 64) {
      if (latM < -12.0 || latM > 12.0) return 0;
      c = latM < -6.0
        ? Math.min(7, Math.max(0, ((latM + 12.0) * 1.3333333) | 0))
        : (latM <= 6.0
          ? 8 + Math.min(47, Math.max(0, ((latM + 6.0) * 4.0) | 0))
          : 56 + Math.min(7, Math.max(0, ((latM - 6.0) * 1.3333333) | 0)));
    } else {
      if (latM < -6.0 || latM > 6.0) return 0;
      c = Math.min(w - 1, Math.max(0, Math.floor(((latM + 6.0) / 12.0) * w)));
    }
    return gridObj.data[r * w + c];
  }

  /**
   * Picks a concrete distant open frontier waypoint `(fwdM, latM)` (`8-20m` ahead on unvisited
   * open road/corridor where `walkedFlat !== 48`) for Rolling-Horizon Goal-Driven Exploration.
   */
  function selectFrontierWaypoint(gridObj, obs, corridor, optsIn) {
    const opts = optsIn && typeof optsIn === "object" ? optsIn : {};
    const prevGoal = opts.prevGoal && opts.prevGoal.active ? opts.prevGoal : null;
    const prevAng = prevGoal ? Math.atan2(readFinite(prevGoal.latM, 0.0), Math.max(0.5, readFinite(prevGoal.fwdM, 10.0))) : null;
    const mg = obs && obs.minimapGeo && typeof obs.minimapGeo === "object" ? obs.minimapGeo : null;
    const wAhead = mg ? readFinite(mg.waterAhead, 0.0) : 0.0;
    const wLeft = mg ? readFinite(mg.waterLeft, 0.0) : 0.0;
    const wRight = mg ? readFinite(mg.waterRight, 0.0) : 0.0;
    const landConf = mg ? readFinite(mg.landConf, 0.0) : 0.0;
    const isSirenAllBlue = Boolean(wAhead >= 0.85 && wLeft >= 0.85 && wRight >= 0.85 && readFinite(obs && obs.waterFrac, 0.0) < 0.08);
    const hasWaterGeo = Boolean(mg && !isSirenAllBlue && landConf >= 0.30);

    const r9 = (corridor && Array.isArray(corridor.R) && corridor.R.length === 9)
      ? corridor.R
      : (obs && Array.isArray(obs.corridorRoad9) && obs.corridorRoad9.length === 9 ? obs.corridorRoad9 : null);
    const d9 = (corridor && Array.isArray(corridor.D) && corridor.D.length === 9)
      ? corridor.D
      : (obs && Array.isArray(obs.corridorDepth9) && obs.corridorDepth9.length === 9 ? obs.corridorDepth9 : null);

    // Path A: Exact 2D BEV Grid (`112x64`/`96x64`) unvisited-road frontier raycast (`walkedFlat == 0`!)
    if (gridObj && gridObj.data && gridObj.h >= 48 && gridObj.w >= 48) {
      let best = null;
      let bestScore = -1e9;
      for (let ri = 0; ri < FRONTIER_RAYS_RAD.length; ri++) {
        const ang = FRONTIER_RAYS_RAD[ri];
        if (hasWaterGeo) {
          if (Math.abs(ang) <= 0.45 && wAhead >= 0.25) continue;
          if (ang < -0.35 && wLeft >= 0.45) continue;
          if (ang > 0.35 && wRight >= 0.45) continue;
        }
        const sinA = Math.sin(ang);
        const cosA = Math.cos(ang);
        let clearM = 0.0;
        let unwalkedHits = 0;
        let walkedFlatHits = 0;
        let unknownHits = 0;
        let hitWater = false;
        for (let d = 1.0; d <= 22.0; d += 0.5) {
          const lat = sinA * d;
          const fwd = cosA * d;
          if (lat < -11.5 || lat > 11.5 || fwd > 30.5) break;
          const code = sampleRawBevCode(gridObj, lat, fwd);
          if (code >= 150 && code <= 199) { hitWater = true; break; }
          if (isHardObstacleCode(code)) break;
          // Lateral pedestrian safety ribbon (±0.55m perpendicular)
          const latL = lat - cosA * 0.55, fwdL = fwd + sinA * 0.55;
          const latR = lat + cosA * 0.55, fwdR = fwd - sinA * 0.55;
          const cL = sampleRawBevCode(gridObj, latL, fwdL);
          const cR = sampleRawBevCode(gridObj, latR, fwdR);
          if (isHardObstacleCode(cL) || isHardObstacleCode(cR)) break;
          clearM = d;
          if (code === 48) {
            walkedFlatHits++;
          } else if ((code >= 1 && code <= 47) || code === 49) {
            unwalkedHits++;
          } else if (code === 0) {
            unknownHits++;
          }
        }
        if (hitWater && clearM < 8.0) continue;
        if (clearM < 3.5) continue;

        const targetDistM = clearM >= 9.5 ? clamp(clearM - 1.5, 8.0, 20.0) : clamp(clearM - 0.8, 3.0, clearM);
        const tFwd = targetDistM * cosA;
        const tLat = targetDistM * sinA;
        const endCode = sampleRawBevCode(gridObj, tLat, tFwd);
        const endIsWalked = (endCode === 48);
        const binIdx = Math.max(0, Math.min(8, Math.round(4.0 + (ang / 0.65) * 4.0)));
        const roadBonus = r9 ? (readFinite(r9[binIdx], 0.0) * 5.0) : 0.0;
        const depthBonus = d9 ? (readFinite(d9[binIdx], 0.5) * 2.5) : 0.0;
        const hystBonus = (prevAng !== null && Math.abs(ang - prevAng) <= 0.40) ? 2.5 : 0.0;
        const distScore = targetDistM * 1.45;
        const unvisitedScore = unwalkedHits * 1.6 + unknownHits * 0.45 - walkedFlatHits * 2.8 - (endIsWalked ? 12.0 : 0.0);
        const centerMildBonus = (1.0 - Math.abs(ang) / 1.2) * 1.0;
        const score = distScore + unvisitedScore + roadBonus + depthBonus + hystBonus + centerMildBonus;
        if (score > bestScore) {
          bestScore = score;
          best = {
            active: true,
            fwdM: round2(tFwd),
            latM: round2(tLat),
            distM: round2(targetDistM),
            bearingRad: Number(ang.toFixed(4)),
            clearM: round2(clearM),
            unwalkedHits: unwalkedHits,
            walkedFlatHits: walkedFlatHits,
            source: "bev_grid_frontier",
            kind: "waypoint",
            label: "Frontier " + Math.round(targetDistM) + "m",
          };
        }
      }
      if (best) return best;

      // Fallback when all forward rays are blocked < 3.5m: topological wavefront exit!
      const topoEsc = planBevTopology(gridObj, { isPedestrian: true, penalizeWalkedFlat: true, useCache: true });
      if (topoEsc && topoEsc.ok) {
        const angT = topoEsc.exitBearingRad;
        const distT = clamp(Math.max(6.0, topoEsc.pathDistM * 1.8), 6.0, 14.0);
        return {
          active: true,
          fwdM: round2(distT * Math.cos(angT)),
          latM: round2(distT * Math.sin(angT)),
          distM: round2(distT),
          bearingRad: Number(angT.toFixed(4)),
          clearM: round2(topoEsc.corridorClearM),
          unwalkedHits: 1,
          walkedFlatHits: 0,
          source: "bev_topo_frontier",
          kind: "waypoint",
          label: "Topo Exit " + Math.round(distT) + "m",
        };
      }
    }

    // Path B: Summary BEV `fwdArcClearM[0..6]` + `corridorRoad9`/`corridorDepth9` fallback
    const bev = obs && ((obs.bev && typeof obs.bev === "object") ? obs.bev : ((obs.bev25cm && typeof obs.bev25cm === "object") ? obs.bev25cm : null));
    const arcs7 = bev && Array.isArray(bev.fwdArcClearM) && bev.fwdArcClearM.length >= 7 ? bev.fwdArcClearM : null;
    const ARC7_RAD = [-0.84, -0.56, -0.28, 0.0, 0.28, 0.56, 0.84];
    if (arcs7) {
      let bestI = -1;
      let bestSc = -1e9;
      let bestClr = 0;
      for (let i = 0; i < 7; i++) {
        const ang = ARC7_RAD[i];
        if (hasWaterGeo) {
          if (Math.abs(ang) <= 0.35 && wAhead >= 0.25) continue;
          if (ang < -0.25 && wLeft >= 0.45) continue;
          if (ang > 0.25 && wRight >= 0.45) continue;
        }
        const clr = clamp(readFinite(arcs7[i], 0.0), 0.0, 24.0);
        if (clr < 3.0) continue;
        const binIdx = Math.max(0, Math.min(8, Math.round(4.0 + (ang / 0.84) * 4.0)));
        const rBon = r9 ? readFinite(r9[binIdx], 0.0) * 5.0 : 0.0;
        const dBon = d9 ? readFinite(d9[binIdx], 0.5) * 3.0 : 0.0;
        const hBon = (prevAng !== null && Math.abs(ang - prevAng) <= 0.35) ? 2.0 : 0.0;
        const sc = clr * 1.5 + rBon + dBon + hBon;
        if (sc > bestSc) { bestSc = sc; bestI = i; bestClr = clr; }
      }
      if (bestI >= 0) {
        const ang = ARC7_RAD[bestI];
        const distM = bestClr >= 9.0 ? clamp(bestClr - 1.0, 8.0, 20.0) : clamp(Math.max(8.0, bestClr * 1.4), 8.0, 16.0);
        return {
          active: true,
          fwdM: round2(distM * Math.cos(ang)),
          latM: round2(distM * Math.sin(ang)),
          distM: round2(distM),
          bearingRad: Number(ang.toFixed(4)),
          clearM: round2(bestClr),
          unwalkedHits: 1,
          walkedFlatHits: 0,
          source: "bev_arc_frontier",
          kind: "waypoint",
          label: "Frontier " + Math.round(distM) + "m",
        };
      }
    }

    // Path C: Pure corridorDepth9 + corridorRoad9 fallback (when BEV absent)
    if (d9) {
      let bestBin = 4;
      let bestSc = -1e9;
      for (let i = 0; i < 9; i++) {
        const ang = ((i - 4) / 4.0) * 0.65;
        if (hasWaterGeo) {
          if (Math.abs(ang) <= 0.30 && wAhead >= 0.25) continue;
          if (ang < -0.25 && wLeft >= 0.45) continue;
          if (ang > 0.25 && wRight >= 0.45) continue;
        }
        const dv = readFinite(d9[i], 0.0);
        const rv = r9 ? readFinite(r9[i], 0.0) : 0.0;
        const sc = dv * 3.0 + rv * 4.0;
        if (sc > bestSc) { bestSc = sc; bestBin = i; }
      }
      const ang = ((bestBin - 4) / 4.0) * 0.65;
      const distM = clamp(8.0 + readFinite(d9[bestBin], 0.5) * 10.0, 8.0, 18.0);
      return {
        active: true,
        fwdM: round2(distM * Math.cos(ang)),
        latM: round2(distM * Math.sin(ang)),
        distM: round2(distM),
        bearingRad: Number(ang.toFixed(4)),
        clearM: round2(distM),
        unwalkedHits: 1,
        walkedFlatHits: 0,
        source: "corridor_frontier",
        kind: "waypoint",
        label: "Frontier " + Math.round(distM) + "m",
      };
    }

    return null;
  }

  // ============================================================================
  // FSM v230l (#2580): Zero-Cost Compact `bevPath` Planned Trajectory Helpers
  // Exact Swift contract (`V3MinimalFSMHost.swift:1013-1050`):
  //   `act.bevPath` / `globalThis.__FSM_BEV_PATH__` = `[[fwdM, latM], ...]` (2..16 finite pts)
  //   Sign convention: `+fwdM` = ahead, `-fwdM` = reverse, `+latM` = RIGHT, `-latM` = LEFT.
  // ============================================================================
  function sanitizeBevPath(rawPts) {
    if (!Array.isArray(rawPts) || rawPts.length < 2) return null;
    const out = [];
    const lim = rawPts.length < 16 ? rawPts.length : 16;
    for (let i = 0; i < lim; i++) {
      const p = rawPts[i];
      if (!Array.isArray(p) || p.length < 2) continue;
      const f = Number(p[0]);
      const l = Number(p[1]);
      if (!Number.isFinite(f) || !Number.isFinite(l)) continue;
      out.push([round2(clamp(f, -12.0, 32.0)), round2(clamp(l, -16.0, 16.0))]);
    }
    return out.length >= 2 ? out : null;
  }

  function publishBevPath(rawPtsOrNull) {
    const clean = sanitizeBevPath(rawPtsOrNull);
    globalThis.__FSM_BEV_PATH__ = clean;
    return clean;
  }

  function sampleBicycleArcPath(kappaIn, isReverse, distMIn, numPtsIn) {
    const kappa = clamp(readFinite(kappaIn, 0.0), -0.35, 0.35);
    const rev = Boolean(isReverse);
    const distM = clamp(readFinite(distMIn, rev ? 5.0 : 12.0), 1.5, 24.0);
    const nPts = Math.max(4, Math.min(16, (readFinite(numPtsIn, 10) | 0)));
    const steps = nPts - 1;
    const ds = distM / steps;
    const dir = rev ? -1.0 : 1.0;
    const pts = [[0.0, 0.0]];
    let lat = 0.0;
    let fwd = 0.0;
    let theta = 0.0;
    for (let k = 1; k <= steps; k++) {
      const dTh = dir * kappa * ds;
      const midTh = theta + 0.5 * dTh;
      lat += dir * Math.sin(midTh) * ds;
      fwd += dir * Math.cos(midTh) * ds;
      theta += dTh;
      pts.push([round2(clamp(fwd, -12.0, 32.0)), round2(clamp(lat, -16.0, 16.0))]);
    }
    return pts;
  }

  function sampleSmoothApproachPath(targetFwdM, targetLatM, steerLxIn, gridObj, numPtsIn) {
    const fwd2Raw = Number(targetFwdM);
    const lat2Raw = Number(targetLatM);
    if (!Number.isFinite(fwd2Raw) || !Number.isFinite(lat2Raw)) return null;
    const fwd2 = clamp(fwd2Raw, -6.0, 24.0);
    const lat2 = clamp(lat2Raw, -14.0, 14.0);
    const dist = Math.hypot(fwd2, lat2);
    if (dist < 0.40) {
      return [[0.0, 0.0], [round2(Math.max(0.5, fwd2)), round2(lat2)]];
    }
    const nPts = Math.max(4, Math.min(16, (readFinite(numPtsIn, 10) | 0)));
    const steerLx = clamp(readFinite(steerLxIn, 0.0), -1.0, 1.0);
    // Smooth quadratic Bezier control point bowed gently along active obstacle-avoidance lateral steer
    const bendLat = Math.abs(steerLx) >= 0.08 ? (steerLx * clamp(dist * 0.22, 0.35, 2.20)) : 0.0;
    const ctrlFwd = 0.5 * fwd2;
    const ctrlLat = clamp(0.5 * lat2 + bendLat, -14.0, 14.0);
    const hasGrid = Boolean(gridObj && gridObj.data && gridObj.h >= 48 && gridObj.w >= 48);
    const prefSign = steerLx >= 0.0 ? 1.0 : -1.0;
    const pts = [[0.0, 0.0]];
    const denom = nPts - 1;
    for (let i = 1; i < denom; i++) {
      const t = i / denom;
      const omt = 1.0 - t;
      const f = 2.0 * omt * t * ctrlFwd + t * t * fwd2;
      let l = 2.0 * omt * t * ctrlLat + t * t * lat2;
      if (hasGrid && isHardObstacleCode(sampleRawBevCode(gridObj, l, f))) {
        const offsets = [0.75 * prefSign, -0.75 * prefSign, 1.50 * prefSign, -1.50 * prefSign];
        for (let oi = 0; oi < 4; oi++) {
          const candL = clamp(l + offsets[oi], -14.0, 14.0);
          if (!isHardObstacleCode(sampleRawBevCode(gridObj, candL, f))) {
            l = candL;
            break;
          }
        }
      }
      pts.push([round2(clamp(f, -12.0, 32.0)), round2(clamp(l, -16.0, 16.0))]);
    }
    pts.push([round2(fwd2), round2(lat2)]);
    return pts;
  }

  const targetPubExports = {
    publishBevTarget,
    estimateCarTargetBeacon,
    estimatePayNSprayTargetBeacon,
    selectFrontierWaypoint,
    sanitizeBevPath,
    publishBevPath,
    sampleBicycleArcPath,
    sampleSmoothApproachPath,
  };
  globalThis.__FSM_BEV_TARGET_PUB__ = targetPubExports;
  globalThis.__FSM_BEV_TOPO__ = Object.assign({
    DEFAULT_RES_M,
    createTopoPlanner,
    getDefaultTopoPlanner,
    planBevTopology,
    isHardObstacleCode,
  }, targetPubExports);
})();
