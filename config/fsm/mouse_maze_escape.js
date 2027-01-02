// mouse_maze_escape.js — FSM v223 Pure-Code "Mouse-in-a-Maze" On-Foot Escape Skill
// Right-Hand Wall-Follower + Tremaux 32x32 @ 1.0m Visited/Dead-End Breadcrumb Grid + Sky-Stare Horizon Cure.
// Escapes 3-sided U-corners, graffiti/dumpster alcoves (E285 c05..c06), and enclosed parking lots with 1 exit
// while guaranteeing 0 K6 mask violations, 0.0000% r2+l2, 0 NaN, and strict non-zombie resets.
(function () {
  const CELL_UNVISITED = 0;
  const CELL_VISITED = 1;
  const CELL_DEADEND = 2;

  const DWA_ARC_STEER7 = [-1.0, -0.654, -0.327, 0.0, 0.327, 0.654, 1.0];
  const DWA_ARC_DEG7 = [-48.0, -32.0, -16.0, 0.0, 16.0, 32.0, 48.0];
  const DEG2RAD = Math.PI / 180.0;

  function clamp(v, lo, hi) {
    const n = Number(v);
    if (!Number.isFinite(n)) return lo;
    return Math.max(lo, Math.min(hi, n));
  }

  function round4(v) {
    const n = Number(v);
    if (!Number.isFinite(n)) return 0;
    return Number(n.toFixed(4));
  }

  function readFinite(v, fallback) {
    if (v === undefined || v === null) return fallback;
    const n = Number(v);
    return Number.isFinite(n) ? n : fallback;
  }

  function stepDt(obs) {
    if (obs && obs.dt !== undefined && obs.dt !== null && Number.isFinite(Number(obs.dt))) {
      return clamp(Number(obs.dt), 0.005, 0.25);
    }
    return 0.05;
  }

  function readObsBev(obs) {
    if (!obs || typeof obs !== "object") return null;
    if (obs.bev && typeof obs.bev === "object") return obs.bev;
    if (obs.bev25cm && typeof obs.bev25cm === "object") return obs.bev25cm;
    return null;
  }

  function readObsPhysSpeedMps(obs) {
    if (!obs || typeof obs !== "object") return null;
    const dtObj = (obs.dynamicTruth && typeof obs.dynamicTruth === "object") ? obs.dynamicTruth : null;
    if (dtObj && dtObj.physSpeedMps !== undefined && dtObj.physSpeedMps !== null && Number.isFinite(Number(dtObj.physSpeedMps))) {
      return Math.max(0.0, Number(dtObj.physSpeedMps));
    }
    if (obs.physSpeedMps !== undefined && obs.physSpeedMps !== null && Number.isFinite(Number(obs.physSpeedMps))) {
      return Math.max(0.0, Number(obs.physSpeedMps));
    }
    return null;
  }

  /**
   * FSM v225 (#2265): BEV V3.7 `112x64` grid extractor + `walkedFlat` (`enc == 48`) arc sampler
   * + thin waist-height fence detector + zero-FP indoor multi-story parking garage detector!
   */
  const B64_LUT_MZ = new Int8Array(128).fill(-1);
  "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/".split("").forEach((ch, idx) => {
    B64_LUT_MZ[ch.charCodeAt(0)] = idx;
  });

  function decodeBase64U8Local(b64) {
    if (typeof b64 !== "string" || !b64.length) return null;
    let n = b64.length;
    while (n > 0 && b64.charCodeAt(n - 1) === 61) n--;
    const out = new Uint8Array((n * 3) >> 2);
    let o = 0, buf = 0, bits = 0;
    for (let i = 0; i < n; i++) {
      const cc = b64.charCodeAt(i);
      if (cc >= 128) continue;
      const v = B64_LUT_MZ[cc];
      if (v < 0) continue;
      buf = (buf << 6) | v;
      bits += 6;
      if (bits >= 8) {
        bits -= 8;
        out[o++] = (buf >> bits) & 255;
      }
    }
    return o === out.length ? out : out.subarray(0, o);
  }

  function extractBevGrid112(bev) {
    const mpc = globalThis.__FSM_LATTICE_MPC__;
    if (mpc && typeof mpc.extractGrid === "function") {
      const g = mpc.extractGrid(bev);
      if (g) return g;
    }
    if (!bev || typeof bev !== "object") return null;
    if (bev.grid && bev.grid.length === 112 * 64) return { data: bev.grid, w: 64, h: 112 };
    if (typeof bev.grid112x64Base64 === "string" && bev.grid112x64Base64.length > 0) {
      const d = decodeBase64U8Local(bev.grid112x64Base64);
      if (d && d.length === 112 * 64) return { data: d, w: 64, h: 112 };
    }
    if (typeof bev.grid96x64Base64 === "string" && bev.grid96x64Base64.length > 0) {
      const d = decodeBase64U8Local(bev.grid96x64Base64);
      if (d && d.length === 96 * 64) return { data: d, w: 64, h: 96 };
    }
    return null;
  }

  // Exact BEV V3.6/V3.7 piecewise metric lookup (delegating to unified_lattice_mpc when loaded)
  function sampleGrid112Code(grid112, latM, fwdM) {
    if (!grid112 || !grid112.data) return 0;
    const mpc = globalThis.__FSM_LATTICE_MPC__;
    if (mpc && typeof mpc.sampleGridCode === "function") {
      return mpc.sampleGridCode(grid112, latM, fwdM);
    }
    const h = grid112.h, w = grid112.w;
    let r;
    if (h === 112) {
      if (fwdM > 32.0 || fwdM < -12.0) return 0;
      r = fwdM >= 8.0 ? Math.min(47, Math.max(0, ((32.0 - fwdM) * 2.0) | 0))
        : (fwdM >= -4.0 ? 48 + Math.min(47, Math.max(0, ((8.0 - fwdM) * 4.0) | 0))
        : 96 + Math.min(15, Math.max(0, ((-4.0 - fwdM) * 2.0) | 0)));
    } else if (h === 96) {
      if (fwdM > 32.0 || fwdM < -4.0) return 0;
      r = fwdM >= 8.0 ? Math.min(47, Math.max(0, ((32.0 - fwdM) * 2.0) | 0))
        : 48 + Math.min(47, Math.max(0, ((8.0 - fwdM) * 4.0) | 0));
    } else {
      return 0;
    }
    let c;
    if (w === 64) {
      if (latM < -12.0 || latM > 12.0) return 0;
      c = latM < -6.0 ? Math.min(7, Math.max(0, ((latM + 12.0) * 1.3333333) | 0))
        : (latM <= 6.0 ? 8 + Math.min(47, Math.max(0, ((latM + 6.0) * 4.0) | 0))
        : 56 + Math.min(7, Math.max(0, ((latM - 6.0) * 1.3333333) | 0)));
    } else {
      return 0;
    }
    return grid112.data[r * w + c];
  }

  // Exact BEV V3.6/V3.7 Metal encoding (`V3MetalBEVOccupancySensor.swift:4749-4768`):
  // 50..99=static_3d, 100..149=dyn_3d, 150..199=water, 200..219=mm_bldg, 220..229=low_curb,
  // 230..244=overhead_3d (PASS-THROUGH garage ceiling!), 245..255=l5_contact.
  function isSolidGrid112Code(c) {
    return (c >= 50 && c <= 229) || c >= 245;
  }

  function raycastGrid112ArcClearM(grid112, angleRad, maxDistM) {
    if (!grid112) return 0.0;
    const lim = clamp(readFinite(maxDistM, 16.0), 1.0, 28.0);
    const sinA = Math.sin(angleRad), cosA = Math.cos(angleRad);
    for (let d = 0.5; d <= lim; d += 0.35) {
      const lat = sinA * d;
      const fwd = cosA * d;
      if (Math.abs(lat) > 11.5 || fwd > 31.5) return d;
      const c0 = sampleGrid112Code(grid112, lat, fwd);
      const cL = sampleGrid112Code(grid112, lat - 0.35, fwd);
      const cR = sampleGrid112Code(grid112, lat + 0.35, fwd);
      if (isSolidGrid112Code(c0) || isSolidGrid112Code(cL) || isSolidGrid112Code(cR)) {
        return Math.max(0.0, d - 0.35);
      }
    }
    return lim;
  }

  function sampleWalkedFlatArcFrac(grid112, angleRad, maxDistM) {
    const mpc = globalThis.__FSM_LATTICE_MPC__;
    if (mpc && typeof mpc.sampleWalkedFlatArcFrac === "function") {
      return mpc.sampleWalkedFlatArcFrac(grid112, angleRad, maxDistM);
    }
    if (!grid112) return 0.0;
    const sinA = Math.sin(angleRad), cosA = Math.cos(angleRad);
    const dLim = clamp(readFinite(maxDistM, 8.0), 1.5, 16.0);
    let hits = 0, total = 0;
    for (let d = 1.0; d <= dLim; d += 0.5) {
      const lat = sinA * d, fwd = cosA * d;
      if (Math.abs(lat) > 11.5 || fwd < 0.25 || fwd > 31.5) break;
      const c = sampleGrid112Code(grid112, lat, fwd);
      total++;
      if (c === 48) hits++;
      if (isSolidGrid112Code(c)) break;
    }
    return total > 0 ? hits / total : 0.0;
  }

  // FSM v225c (#2276 P1 — c05/c09 dead-end 1.5m fence-strip vault cure!):
  // Require BOTH >= 4.0m contiguous open depth beyond the near fence (`d = 1.8..6.2m` along center 0°)
  // AND wide lateral clearance (`>= 3.0m` beyond along at least one ±18° flank) so Jason NEVER vaults over
  // chain-link/wooden perimeter fences into closed 1.5m dead-end strips!
  function hasClearSpaceBeyondThinFence(grid112, bev) {
    if (grid112) {
      let sawNearSolid = false;
      for (let d = 0.4; d <= 1.45; d += 0.35) {
        if (isSolidGrid112Code(sampleGrid112Code(grid112, 0.0, d))) { sawNearSolid = true; break; }
      }
      if (!sawNearSolid) return false;
      let centerFreeM = 0.0;
      for (let d = 1.80; d <= 6.20; d += 0.35) {
        if (isSolidGrid112Code(sampleGrid112Code(grid112, 0.0, d))) break;
        centerFreeM = d - 1.45;
      }
      if (centerFreeM < 4.0) return false;
      let leftFlankM = 0.0, rightFlankM = 0.0;
      const s18 = Math.sin(18.0 * DEG2RAD), c18 = Math.cos(18.0 * DEG2RAD);
      for (let d = 1.80; d <= 5.50; d += 0.35) {
        if (isSolidGrid112Code(sampleGrid112Code(grid112, -s18 * d, c18 * d))) break;
        leftFlankM = d - 1.45;
      }
      for (let d = 1.80; d <= 5.50; d += 0.35) {
        if (isSolidGrid112Code(sampleGrid112Code(grid112, s18 * d, c18 * d))) break;
        rightFlankM = d - 1.45;
      }
      return Math.max(leftFlankM, rightFlankM) >= 3.0;
    }
    const bfc = bev ? readFinite(bev.bestFwdClearM, 0.0) : 0.0;
    const lM = bev ? readFinite(bev.leftClearM, 0.0) : 0.0;
    const rM = bev ? readFinite(bev.rightClearM, 0.0) : 0.0;
    return Boolean(bfc >= 4.0 && Math.max(lM, rM) >= 2.25);
  }

  /**
   * Shared on-foot fence-vault safety gate (`lock_vault_railing`, `dry_street_guardrail_vault`,
   * `phantom_escape_vault_cross`, `mouse_maze_vault`).
   * Returns `true` when legacy tests omit `bev`; when live `bev` is present, blocks vaulting into
   * narrow `< 4.0m` dead-end fence strips, indoor concrete garages, or waterfront cliffs!
   */
  function canSafelyVaultFence(obs, bevIn) {
    const o = obs && typeof obs === "object" ? obs : {};
    const b = bevIn && typeof bevIn === "object" ? bevIn : readObsBev(o);
    if (!b) return true;
    const wf = clamp(readFinite(o.waterFrac, 0.0), 0.0, 1.0);
    const mg = o.minimapGeo && typeof o.minimapGeo === "object" ? o.minimapGeo : null;
    if (wf >= 0.12 || (mg && readFinite(mg.waterAhead, 0.0) >= 0.25)) return false;
    if (detectOnFootIndoorGarage(o, b)) return false;
    const bfc = readFinite(b.bestFwdClearM, 9.0);
    const cC = readFinite(b.cmdArcClearM, bfc);
    const lM = readFinite(b.leftClearM, 9.0);
    const rM = readFinite(b.rightClearM, 9.0);
    const rf = readFinite(o.roadFrac, 0.20);
    const stCellsV = readFinite(b.staticCells, 0);
    // FSM v225d (#2290 P1 `c01 t=34.6s` & `c02 t=46.3s` see-through chain-link perimeter fence cure!):
    // Chain-link mesh lets monocular depth read `cC=5.0..7.5m, bfc=7.5m` straight through the wire while BEV
    // shows a long perimeter fence/retaining-wall boundary (`staticCells >= 350`) AND wide-open parallel lot/sidewalk
    // (`max(leftClearM, rightClearM) >= 3.5m`). Prefer walking along the open parallel flank instead of jumping over
    // the perimeter fence into a `1.5m` retaining-wall strip!
    const seeThroughPerimeterFence = Boolean(
      Math.max(lM, rM) >= 3.5 &&
      stCellsV >= 350 && (
        (cC >= 3.5 && bfc >= 5.0) ||
        (b.bev3dVoxelActive === true && (cC >= 3.0 || Math.min(lM, rM) >= 3.5))
      )
    );
    if (seeThroughPerimeterFence) return false;
    const g112 = extractBevGrid112(b);
    if (g112) {
      // Check beyond near fence (1.8..6.2m) along 0° and ±18°: NEVER vault into a 1.5m closed strip!
      let centerFreeM = 0.0;
      for (let d = 1.80; d <= 6.20; d += 0.35) {
        if (isSolidGrid112Code(sampleGrid112Code(g112, 0.0, d))) break;
        centerFreeM = d - 1.45;
      }
      if (centerFreeM < 4.0) return false;
      let leftFlankM = 0.0, rightFlankM = 0.0;
      const s18 = Math.sin(18.0 * DEG2RAD), c18 = Math.cos(18.0 * DEG2RAD);
      for (let d = 1.80; d <= 5.50; d += 0.35) {
        if (isSolidGrid112Code(sampleGrid112Code(g112, -s18 * d, c18 * d))) break;
        leftFlankM = d - 1.45;
      }
      for (let d = 1.80; d <= 5.50; d += 0.35) {
        if (isSolidGrid112Code(sampleGrid112Code(g112, s18 * d, c18 * d))) break;
        rightFlankM = d - 1.45;
      }
      return Math.max(leftFlankM, rightFlankM) >= 3.0;
    }
    if (bfc < 4.0 || (lM < 2.0 && rM < 2.0 && bfc < 4.5)) return false;
    if (cC < 2.2 && bfc < 4.5 && rf < 0.20) return false;
    return true;
  }

  function detectOnFootIndoorGarage(obs, bevIn) {
    const o = obs && typeof obs === "object" ? obs : {};
    const b = bevIn && typeof bevIn === "object" ? bevIn : readObsBev(o);
    if (!b) return false;
    const wf = clamp(readFinite(o.waterFrac, 0.0), 0.0, 1.0);
    if (wf >= 0.12) return false;
    const pitchDeg = readFinite(b.pitchDeg, 0.0);
    if (pitchDeg > 5.0 || pitchDeg < -24.0) return false;
    const ovCells = Math.max(0, readFinite(b.overheadCells, 0));
    if (ovCells < 120) return false;
    const hasSky = o.skyFrac !== undefined && o.skyFrac !== null && Number.isFinite(Number(o.skyFrac));
    if (hasSky && Number(o.skyFrac) >= 0.10) return false;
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
    const lowSkyOrOffStreet = Boolean(
      isIndoorsFlag ||
      (hasSky && Number(o.skyFrac) < 0.08) ||
      (hasRoadFrac && roadFrac < 0.14 && (!hasRoadAhead || roadAhead < 0.25)) ||
      (!hasSky && !hasRoadFrac && !hasRoadAhead)
    );
    if (!lowSkyOrOffStreet) return false;
    if (hasRoadAhead && roadAhead >= 0.45 && roadFrac >= 0.18) return false;
    const stCells = Math.max(0, readFinite(b.staticCells, 0));
    const leftM = readFinite(b.leftClearM, 8.0);
    const rightM = readFinite(b.rightClearM, 8.0);
    const bfc = readFinite(b.bestFwdClearM, 16.0);
    const denseEnclosure = Boolean(
      stCells >= 140 ||
      (stCells >= 90 && (leftM + rightM < 12.0 || bfc < 8.5)) ||
      (ovCells >= 150 && (leftM < 5.0 || rightM < 5.0 || bfc < 9.0))
    );
    return denseEnclosure;
  }

  function computeGarageRampLightBias(obs) {
    if (!obs || typeof obs !== "object") return 0.0;
    const b9 = Array.isArray(obs.corridorBright9) && obs.corridorBright9.length >= 9 ? obs.corridorBright9 : null;
    const r9 = Array.isArray(obs.corridorRoad9) && obs.corridorRoad9.length >= 9 ? obs.corridorRoad9 : null;
    const d9 = Array.isArray(obs.corridorDepth9) && obs.corridorDepth9.length >= 9 ? obs.corridorDepth9 : null;
    let lSum = 0.0, rSum = 0.0;
    if (b9) {
      lSum += (readFinite(b9[0], 0) + readFinite(b9[1], 0) + readFinite(b9[2], 0)) / 3.0;
      rSum += (readFinite(b9[6], 0) + readFinite(b9[7], 0) + readFinite(b9[8], 0)) / 3.0;
    }
    if (r9) {
      lSum += 0.70 * (readFinite(r9[0], 0) + readFinite(r9[1], 0) + readFinite(r9[2], 0)) / 3.0;
      rSum += 0.70 * (readFinite(r9[6], 0) + readFinite(r9[7], 0) + readFinite(r9[8], 0)) / 3.0;
    }
    if (d9) {
      lSum += 0.55 * (readFinite(d9[0], 0) + readFinite(d9[1], 0) + readFinite(d9[2], 0)) / 3.0;
      rSum += 0.55 * (readFinite(d9[6], 0) + readFinite(d9[7], 0) + readFinite(d9[8], 0)) / 3.0;
    }
    const diff = rSum - lSum;
    return Math.abs(diff) >= 0.08 ? clamp(diff * 1.4, -1.0, 1.0) : 0.0;
  }

  /**
   * 32x32 @ 1.0m Tremaux Breadcrumb Grid (`0=Unvisited`, `1=Visited`, `2=DeadEnd`).
   * Integrates local heading (0 = initial forward +Y, + = clockwise/right matching PS5 `rx > 0`)
   * and walking displacement so Jason remembers dead-end corners and never bounces back into them.
   */
  function createBreadcrumbGrid(sizeOpt, cellMOpt) {
    const size = Math.max(16, Math.min(64, Math.round(readFinite(sizeOpt, 32))));
    const cellM = clamp(readFinite(cellMOpt, 1.0), 0.5, 2.0);
    const half = Math.floor(size / 2);
    const cells = new Uint8Array(size * size);

    const grid = {
      size: size,
      cellM: cellM,
      half: half,
      cells: cells,
      x: 0.0,
      y: 0.0,
      headingRad: 0.0,
      netDispM: 0.0,
      maxRadiusM: 0.0,
      stagnantVisitedSec: 0.0,
      lastCellIdx: -1,
      handedness: 1, // +1 = Right-Hand Wall-Follower, -1 = Left-Hand flip
      handednessFlips: 0,
      wallAcquired: false,
      openSpaceSec: 0.0,
      deadEndsMarked: 0,
      visitedCount: 0,

      worldToCell(wx, wy) {
        const gx = clamp(Math.floor(half + wx / cellM), 0, size - 1);
        const gy = clamp(Math.floor(half + wy / cellM), 0, size - 1);
        return { gx: gx, gy: gy };
      },

      getCell(gx, gy) {
        if (gx < 0 || gx >= size || gy < 0 || gy >= size) return CELL_DEADEND;
        return cells[gy * size + gx];
      },

      setCell(gx, gy, val) {
        if (gx < 0 || gx >= size || gy < 0 || gy >= size) return;
        const idx = gy * size + gx;
        const prev = cells[idx];
        if (val === CELL_DEADEND) {
          if (prev !== CELL_DEADEND) this.deadEndsMarked++;
          cells[idx] = CELL_DEADEND;
        } else if (val === CELL_VISITED && prev === CELL_UNVISITED) {
          cells[idx] = CELL_VISITED;
          this.visitedCount++;
        }
      },

      markCurrentVisited() {
        const c = this.worldToCell(this.x, this.y);
        this.setCell(c.gx, c.gy, CELL_VISITED);
      },

      markCurrentDeadEnd() {
        const c = this.worldToCell(this.x, this.y);
        this.setCell(c.gx, c.gy, CELL_DEADEND);
      },

      markAheadDeadEnd(distM) {
        const d = clamp(readFinite(distM, 1.0), 0.5, 3.0);
        const ax = this.x + Math.sin(this.headingRad) * d;
        const ay = this.y + Math.cos(this.headingRad) * d;
        const c = this.worldToCell(ax, ay);
        this.setCell(c.gx, c.gy, CELL_DEADEND);
      },

      probeCellAtAngle(relAngleRad, distM) {
        const ang = this.headingRad + relAngleRad;
        const px = this.x + Math.sin(ang) * distM;
        const py = this.y + Math.cos(ang) * distM;
        const c = this.worldToCell(px, py);
        return { gx: c.gx, gy: c.gy, state: this.getCell(c.gx, c.gy) };
      },

      integrateStep(opts) {
        const o = opts && typeof opts === "object" ? opts : {};
        const dt = clamp(readFinite(o.dt, 0.05), 0.005, 0.25);
        const rx = clamp(readFinite(o.rx, 0.0), -1.0, 1.0);
        const walkLy = clamp(readFinite(o.ly, 0.0), -1.0, 1.0);
        const egoSpeed = Math.max(0.0, readFinite(o.egoSpeed, 0.0));
        const flowMag = readFinite(o.flowMagMean, -1.0);
        const wallPinned = Boolean(o.wallPinned);
        const hasYaw = o.yawRateRadPerSec !== undefined && o.yawRateRadPerSec !== null && Number.isFinite(Number(o.yawRateRadPerSec));
        const yawRate = hasYaw ? clamp(Number(o.yawRateRadPerSec), -4.0, 4.0) : (rx * 2.1);

        this.headingRad += yawRate * dt;
        // Wrap heading cleanly into [-pi, pi]
        while (this.headingRad > Math.PI) this.headingRad -= 2.0 * Math.PI;
        while (this.headingRad < -Math.PI) this.headingRad += 2.0 * Math.PI;

        let vMps = 0.0;
        const hasPhysSpd = o.physSpeedMps !== undefined && o.physSpeedMps !== null && Number.isFinite(Number(o.physSpeedMps));
        if (!wallPinned && walkLy <= -0.25) {
          if (hasPhysSpd) {
            // FSM v232r (E352 c03 raised loading-dock handrail pin cure): Honor measured physical speed!
            // Never hallucinate 2.0 m/s walking displacement while pinned at 0.00 m/s against a thin pipe handrail!
            const pSpd = Math.max(0.0, Number(o.physSpeedMps));
            vMps = pSpd < 0.25 ? 0.0 : clamp(pSpd, 0.25, 5.0);
          } else if (egoSpeed >= 0.02) {
            vMps = clamp(egoSpeed * 14.0, 0.4, 4.8);
          } else if (flowMag < 0 || flowMag >= 0.006) {
            // Fallback pedestrian brisk walk (~2.0 m/s) when egoSpeed reads 0 on foot
            vMps = 2.0 * Math.abs(walkLy);
          }
        }
        this.x += Math.sin(this.headingRad) * vMps * dt;
        this.y += Math.cos(this.headingRad) * vMps * dt;
        this.netDispM = Math.hypot(this.x, this.y);

        const cur = this.worldToCell(this.x, this.y);
        const curIdx = cur.gy * size + cur.gx;
        const prevState = this.getCell(cur.gx, cur.gy);
        this.setCell(cur.gx, cur.gy, CELL_VISITED);

        if (this.netDispM > this.maxRadiusM + 0.8) {
          this.maxRadiusM = this.netDispM;
          this.stagnantVisitedSec = 0.0;
        }
        // True Tremaux loop detector: walking steadily through brand-new UNVISITED cells (-0.8s/cell) or expanding
        // radius keeps stagnation at 0; circling already-visited cells (even clipping 1 stray edge cell) climbs to 10s -> flip!
        if (curIdx !== this.lastCellIdx && prevState === CELL_UNVISITED) {
          this.stagnantVisitedSec = Math.max(0.0, this.stagnantVisitedSec - 0.8);
        } else {
          this.stagnantVisitedSec += dt;
        }
        this.lastCellIdx = curIdx;
      },

      flipHandedness() {
        this.handedness = -this.handedness;
        this.handednessFlips++;
        this.stagnantVisitedSec = 0.0;
      },
    };

    grid.markCurrentVisited();
    return grid;
  }

  /**
   * Pure helper: reads BEV V3.5b `fwdArcClearM[7]` / `leftClearM` / `rightClearM` + `minimapGeo` +
   * Tremaux Breadcrumb Grid to select either the best wall-following forward arc (`mode: "follow"`)
   * or a smooth corner pivot (`mode: "pivot"`) away from the hugged wall.
   */
  function chooseMazeArc(bev, grid, minimapGeo, optsIn) {
    const b = bev && typeof bev === "object" ? bev : {};
    const mg = minimapGeo && typeof minimapGeo === "object" ? minimapGeo : null;
    const opts = optsIn && typeof optsIn === "object" ? optsIn : {};
    const indoorGarage = Boolean(opts.indoorGarage === true);
    const rampBias = clamp(readFinite(opts.rampBias, 0.0), -1.0, 1.0);
    const grid112 = opts.grid112 || extractBevGrid112(b);
    const hand = grid && grid.handedness === -1 ? -1 : 1;

    const leftM = readFinite(b.leftClearM, grid112 ? raycastGrid112ArcClearM(grid112, -55.0 * DEG2RAD, 12.0) : 0.0);
    const rightM = readFinite(b.rightClearM, grid112 ? raycastGrid112ArcClearM(grid112, 55.0 * DEG2RAD, 12.0) : 0.0);
    const bestFwdM = readFinite(b.bestFwdClearM, Math.max(leftM, rightM));
    const fsMax = clamp(readFinite(b.frontStaticMax, 0.0), 0.0, 1.0);
    const wpNow = Boolean(b.wallPinZeroMotion === true);
    const handClearM = hand === 1 ? rightM : leftM;
    const wallAcquired = Boolean(grid && grid.wallAcquired);

    let arcs = null;
    if (Array.isArray(b.fwdArcClearM) && b.fwdArcClearM.length >= 7) {
      arcs = [];
      for (let i = 0; i < 7; i++) {
        arcs.push(clamp(readFinite(b.fwdArcClearM[i], 0.0), 0.0, 32.0));
      }
    } else if (grid112) {
      arcs = [];
      for (let i = 0; i < 7; i++) {
        arcs.push(raycastGrid112ArcClearM(grid112, DWA_ARC_DEG7[i] * DEG2RAD, 16.0));
      }
    } else {
      // Synthesize 7 arcs cleanly from left/center/right when fwdArcClearM is omitted
      const bestIdx = Number.isFinite(Number(b.bestFwdArcIdx)) ? clamp(Math.round(Number(b.bestFwdArcIdx)), 0, 6) : 3;
      const centerM = bestIdx === 3 ? bestFwdM : Math.min(bestFwdM, Math.max(leftM, rightM));
      arcs = [leftM, leftM, (leftM + centerM) * 0.5, centerM, (rightM + centerM) * 0.5, rightM, rightM];
      arcs[bestIdx] = Math.max(arcs[bestIdx], bestFwdM);
    }

    const waterAhead = mg ? clamp(readFinite(mg.waterAhead, 0.0), 0.0, 1.0) : 0.0;
    const waterLeft = mg ? clamp(readFinite(mg.waterLeft, 0.0), 0.0, 1.0) : 0.0;
    const waterRight = mg ? clamp(readFinite(mg.waterRight, 0.0), 0.0, 1.0) : 0.0;
    const roadAhead = mg ? clamp(readFinite(mg.roadAhead, 0.0), 0.0, 1.0) : 0.0;
    const landBearing = mg && Number.isFinite(Number(mg.landBearing)) ? clamp(Number(mg.landBearing), -1.0, 1.0) : 0.0;
    const landConf = mg ? clamp(readFinite(mg.landConf, 0.0), 0.0, 1.0) : 0.0;

    // FSM v230 Phase 1 — Live 360° BEV Topological Path Planner (`bev_topo_planner.js`) for on-foot escape:
    // Routes cleanly out of 3-sided alcoves, fenced parking lots, and indoor garages without blind wall-bouncing!
    let topoPed = null;
    const topoModPed = globalThis.__FSM_BEV_TOPO__;
    if (grid112 && topoModPed && typeof topoModPed.planBevTopology === "function" && opts.disableTopoPlanner !== true) {
      topoPed = topoModPed.planBevTopology(grid112, {
        gpsSteer: clamp(readFinite(opts.gpsSteer, 0.0), -1.0, 1.0),
        isPedestrian: true,
        indoorGarage: indoorGarage,
        fenceBlockedLot: Boolean(opts.fenceBlockedLot === true),
        rampBias: rampBias,
        penalizeWalkedFlat: true,
      });
    }

    // If actively pinned against the hugged wall (`wpNow && handClearM < 1.15m`), immediately pivot away from it!
    if (wpNow && handClearM < 1.15) {
      let pinPivot = -hand;
      if (waterLeft >= 0.35 && waterRight < 0.20) pinPivot = 1;
      else if (waterRight >= 0.35 && waterLeft < 0.20) pinPivot = -1;
      else if (topoPed && topoPed.ok && Math.abs(topoPed.exitBearingRad) >= 0.55) {
        const tDir = topoPed.exitBearingRad >= 0 ? 1 : -1;
        if (!((tDir < 0 && waterLeft >= 0.35) || (tDir > 0 && waterRight >= 0.35))) pinPivot = tDir;
      }
      return {
        mode: "pivot",
        arcIdx: -1,
        steer: pinPivot,
        clearM: bestFwdM,
        cellState: CELL_VISITED,
        openArcCount: 0,
        pivotDir: pinPivot,
        waterDanger: Boolean(waterAhead >= 0.25 || waterLeft >= 0.40 || waterRight >= 0.40),
      };
    }

    let bestArcIdx = -1;
    let bestScore = -1e9;
    let bestClear = 0.0;
    let bestCellState = CELL_UNVISITED;
    let openArcCount = 0;

    for (let i = 0; i < 7; i++) {
      const clr = arcs[i];
      if (clr < 2.0) continue;
      const steer = DWA_ARC_STEER7[i];
      // Never step into water cliff
      if (waterAhead >= 0.25 && Math.abs(steer) <= 0.35) continue;
      if (waterLeft >= 0.40 && steer < -0.20) continue;
      if (waterRight >= 0.40 && steer > 0.20) continue;

      openArcCount++;
      const relRad = DWA_ARC_DEG7[i] * DEG2RAD;
      const probeDist = clamp(clr * 0.65, 1.0, 2.5);
      const probe = grid ? grid.probeCellAtAngle(relRad, probeDist) : { state: CELL_UNVISITED };
      const st = probe.state;

      let score = 0.0;
      // Tremaux cell priority: Unvisited (+42) > Visited (+0) >> DeadEnd (-100)
      if (st === CELL_UNVISITED) score += 42.0;
      else if (st === CELL_DEADEND) score -= 100.0;

      // FSM v225 (#2265): BEV V3.7 `walkedFlat` (`enc == 48`) anti-backtrack penalty + unwalked corridor boost!
      if (grid112) {
        const walkedFrac = sampleWalkedFlatArcFrac(grid112, relRad, clamp(clr, 2.0, 12.0));
        score -= (indoorGarage ? 34.0 : 26.0) * walkedFrac;
        if (walkedFrac < 0.15 && clr >= 3.5) {
          score += 12.0;
        }
      }

      // Open corridor / exit-gap reward (boosted for wide driving aisles / ramp exits in indoor parking garages)
      if (clr >= 14.0) score += (indoorGarage ? 36.0 : 26.0);
      else if (clr >= 6.0) score += (indoorGarage ? 28.0 : 18.0);
      else if (clr >= 3.0) score += 10.0 + (clr - 3.0) * (indoorGarage ? 2.4 : 1.5);
      else score += clr * 1.2;

      if (indoorGarage && Math.abs(rampBias) >= 0.08) {
        score += 18.0 * (steer * rampBias);
      }

      if (topoPed && topoPed.ok) {
        const absTopoBear = Math.abs(topoPed.exitBearingRad);
        const topoWeight = absTopoBear >= 1.55
          ? 28.0
          : ((indoorGarage || arcs[3] < 4.0 || (absTopoBear < 0.70 && clr >= 6.0)) ? 32.0 : 22.0);
        score += topoWeight * Math.cos(relRad - topoPed.exitBearingRad);
      }

      // True 2-phase Right-Hand Wall-Follower:
      // Phase 1 (!wallAcquired): walk straight toward the first wall or open exit (NEVER spin in circles in an open lot!)
      // Phase 2 (wallAcquired): maintain ~1.35m standoff along the wall, and hook sharply toward `hand` when an exit opens!
      const oppClearM = hand === 1 ? leftM : rightM;
      if (!wallAcquired) {
        score -= 8.0 * Math.abs(steer);
      } else if (handClearM < 1.15) {
        // Too close to hugged wall -> push cleanly AWAY from wall (`-hand`), zero pull toward wall!
        const proxH = clamp((1.15 - handClearM) / 1.15, 0.0, 1.0);
        score -= 36.0 * proxH * (hand * steer + 0.25);
      } else if (handClearM <= 2.40) {
        // Healthy wall-follow band (1.15..2.40m): gentle proportional standoff around 1.45m + brisk forward walk
        const wallErr = clamp((handClearM - 1.45) / 1.0, -0.35, 0.85);
        score += 14.0 * wallErr * (hand * steer);
        score -= 4.0 * Math.abs(steer);
      } else {
        // Hugged wall opened up (>2.40m, doorway/exit gate/alley mouth!) -> hook decisively toward `hand`,
        // EXCEPT when BOTH flanks + center are wide open AND the opposite flank is clearly wider (`>= +1.5m`,
        // E300 c06 alcove exit mouth where `hand` is shorter alcove edge & opposite side is 6.75..7.0m open lot)!
        const oppMuchWiderOpenExit = Boolean(Math.min(leftM, rightM) >= 3.2 && arcs[3] >= 4.5 && oppClearM >= (handClearM + 1.5));
        if (oppMuchWiderOpenExit) {
          // Neutral wall-hook: let clearance + roadAhead pick the wider open exit!
        } else if (clr >= 3.0) {
          score += 30.0 * (hand * steer);
        } else {
          score += 8.0 * (hand * steer);
        }
      }

      // Opposite-side wall standoff cushion so Jason never clips the far wall in a narrow alley
      if (oppClearM < 1.05) {
        const proxO = clamp((1.05 - oppClearM) / 1.05, 0.0, 1.0);
        score += 28.0 * proxO * (hand * steer);
      }

      if (roadAhead >= 0.40 && Math.abs(steer) <= 0.35) {
        score += 4.5 * roadAhead;
      }
      if (landConf >= 0.50 && (waterAhead >= 0.15 || waterLeft >= 0.25 || waterRight >= 0.25)) {
        score += 14.0 * (steer * landBearing);
      }
      // Slight penalty on center if frontStaticMax is screaming right on our nose
      if (fsMax >= 0.70 && i === 3 && clr < 3.0) {
        score -= 18.0;
      }

      if (score > bestScore) {
        bestScore = score;
        bestArcIdx = i;
        bestClear = clr;
        bestCellState = st;
      }
    }

    // Phase 1 front-wall acquisition: before a wall is on our `hand` side, if a front wall blocks us (`centerM <= 2.2m`),
    // ALWAYS pivot `-hand` (turn LEFT for Right-Hand Rule!) so the wall lands cleanly on our `hand` side!
    const centerArcM = arcs[3];
    if (!wallAcquired && centerArcM <= 2.20 && handClearM > 2.60) {
      let acqDir = -hand;
      if (waterLeft >= 0.35 && waterRight < 0.20) acqDir = 1;
      else if (waterRight >= 0.35 && waterLeft < 0.20) acqDir = -1;
      return {
        mode: "pivot",
        arcIdx: -1,
        steer: acqDir,
        clearM: centerArcM,
        cellState: CELL_UNVISITED,
        openArcCount: openArcCount,
        pivotDir: acqDir,
        waterDanger: Boolean(waterAhead >= 0.25 || waterLeft >= 0.40 || waterRight >= 0.40),
      };
    }

    // All forward arcs blocked (< 2.0m) OR only DeadEnd arcs remain -> corner pivot away from hugged wall!
    const allBlocked = Boolean(
      bestArcIdx < 0 ||
      (bestCellState === CELL_DEADEND && bestClear < 6.0) ||
      (fsMax >= 0.72 && bestClear < 2.25)
    );

    if (allBlocked) {
      let pivotDir = -hand; // Right-Hand Wall-Follower turns LEFT (-1) at a corner!
      if (waterLeft >= 0.35 && waterRight < 0.20) pivotDir = 1;
      else if (waterRight >= 0.35 && waterLeft < 0.20) pivotDir = -1;
      else if (topoPed && topoPed.ok && Math.abs(topoPed.exitBearingRad) >= 0.55) {
        // Turn shortest direction straight toward the 360° topological exit!
        const tDir = topoPed.exitBearingRad >= 0 ? 1 : -1;
        if (!((tDir < 0 && waterLeft >= 0.35) || (tDir > 0 && waterRight >= 0.35))) {
          pivotDir = tDir;
        }
      } else if (!wallAcquired && Math.abs(rightM - leftM) >= 1.5 && Math.max(leftM, rightM) >= 2.5) {
        // Before acquiring a wall, turn toward the wider flank if unblocked
        const flankDir = rightM > leftM ? 1 : -1;
        const flankProbe = grid ? grid.probeCellAtAngle(flankDir * 70.0 * DEG2RAD, 2.0) : { state: CELL_UNVISITED };
        if (flankProbe.state !== CELL_DEADEND) {
          pivotDir = flankDir;
        }
      }
      return {
        mode: "pivot",
        arcIdx: -1,
        steer: pivotDir,
        clearM: bestClear,
        cellState: bestCellState,
        openArcCount: openArcCount,
        pivotDir: pivotDir,
        waterDanger: Boolean(waterAhead >= 0.25 || waterLeft >= 0.40 || waterRight >= 0.40),
      };
    }

    // If 360° topological exit is squarely behind us (>=125°) while forward is a tight pocket (<4.2m),
    // pivot cleanly toward the rear exit instead of stepping deeper into a dead-end bay!
    if (
      topoPed &&
      topoPed.ok &&
      topoPed.requiresReverse3Pt &&
      Math.abs(topoPed.exitBearingRad) >= 2.15 &&
      bestClear < 4.2 &&
      arcs[3] < 3.5
    ) {
      let rearDir = topoPed.exitBearingRad >= 0 ? 1 : -1;
      if (waterLeft >= 0.35 && waterRight < 0.20) rearDir = 1;
      else if (waterRight >= 0.35 && waterLeft < 0.20) rearDir = -1;
      return {
        mode: "pivot",
        arcIdx: -1,
        steer: rearDir,
        clearM: bestClear,
        cellState: bestCellState,
        openArcCount: openArcCount,
        pivotDir: rearDir,
        waterDanger: Boolean(waterAhead >= 0.25 || waterLeft >= 0.40 || waterRight >= 0.40),
      };
    }

    return {
      mode: "follow",
      arcIdx: bestArcIdx,
      steer: DWA_ARC_STEER7[bestArcIdx],
      clearM: bestClear,
      cellState: bestCellState,
      openArcCount: openArcCount,
      pivotDir: 0,
      waterDanger: Boolean(waterAhead >= 0.25 || waterLeft >= 0.40 || waterRight >= 0.40),
    };
  }

  /**
   * Reusable on-foot trap trigger tracker (shared by `skill_lock_and_approach.js`, `steal_and_sell_car.js`,
   * and `active_spatial_explore.js`) with strict non-zombie reset whenever leaving `on_foot`.
   */
  function createTrapTracker() {
    return {
      pinTimes: [],
      elapsedSec: 0.0,
      windowSec: 0.0,
      estX: 0.0,
      estY: 0.0,
      estHeading: 0.0,
      skyStareSec: 0.0,
      indoorGarageSec: 0.0,
      cooldownSec: 0.0,
      trappedFramesSec: 0.0,
    };
  }

  function resetTrapTracker(tr) {
    if (!tr || typeof tr !== "object") return;
    tr.pinTimes = [];
    tr.windowSec = 0.0;
    tr.estX = 0.0;
    tr.estY = 0.0;
    tr.estHeading = 0.0;
    tr.skyStareSec = 0.0;
    tr.indoorGarageSec = 0.0;
    tr.trappedFramesSec = 0.0;
  }

  function recordPinEvent(tr) {
    if (!tr || typeof tr !== "object") return;
    const now = readFinite(tr.elapsedSec, 0.0);
    tr.pinTimes.push(now);
    tr.pinTimes = tr.pinTimes.filter((t) => (now - t) <= 15.0);
  }

  function updateTrapTracker(tr, obs, dtIn, cmd) {
    if (!tr || typeof tr !== "object") return { trigger: false, reason: "" };
    const dt = clamp(readFinite(dtIn, 0.05), 0.005, 0.25);
    const o = obs && typeof obs === "object" ? obs : {};
    const s1 = String(o.s1 || o.s1State || "unknown");

    if (tr.cooldownSec > 0) {
      tr.cooldownSec = Math.max(0.0, tr.cooldownSec - dt);
    }
    const bevPre = readObsBev(o);
    const pitchPre = bevPre ? readFinite(bevPre.pitchDeg, 0.0) : 0.0;
    const hasWfPre = o.waterFrac !== undefined && o.waterFrac !== null && Number.isFinite(Number(o.waterFrac));
    const wfPre = hasWfPre ? readFinite(o.waterFrac, 0.0) : 0.0;
    const mgPre = (o.minimapGeo && typeof o.minimapGeo === "object") ? o.minimapGeo : null;
    const wAheadPre = mgPre ? clamp(readFinite(mgPre.waterAhead, 0.0), 0.0, 1.0) : 0.0;
    const wLeftPre = mgPre ? clamp(readFinite(mgPre.waterLeft, 0.0), 0.0, 1.0) : 0.0;
    const wRightPre = mgPre ? clamp(readFinite(mgPre.waterRight, 0.0), 0.0, 1.0) : 0.0;
    const landConfPre = mgPre ? clamp(readFinite(mgPre.landConf, 0.0), 0.0, 1.0) : 0.0;
    // Allow fake sky-stare `in_water` frames (blue sky misclassified as water, `wf<0.12 && pitch>5°`)
    // AND FSM v225l (#2375 P0 #2 — E296 c05 dry warehouse wall-pin sky-stare `wf<0.02 && landConf>=0.35 && wA/wL/wR<0.08`)
    // while strictly resetting non-zombie on REAL water or any vehicle/menu/map/loading/cutscene!
    const dryLandFalseWaterPre = Boolean(
      s1 === "in_water" &&
      hasWfPre && wfPre < 0.02 &&
      landConfPre >= 0.35 &&
      wAheadPre < 0.08 && wLeftPre < 0.08 && wRightPre < 0.08
    );
    const fakeSkyInWater = Boolean(
      dryLandFalseWaterPre ||
      (s1 === "in_water" && wfPre < 0.12 && wAheadPre < 0.35 && pitchPre > 5.0)
    );
    const wantedPre = Boolean(
      o.isWanted === true ||
      Number(o.wantedLevel) > 0 ||
      (Array.isArray(o.s1ActiveStates) && o.s1ActiveStates.indexOf("is_wanted") >= 0)
    );
    if (wantedPre || (s1 !== "on_foot" && !fakeSkyInWater)) {
      resetTrapTracker(tr);
      return { trigger: false, reason: "" };
    }

    tr.elapsedSec += dt;
    const now = tr.elapsedSec;
    tr.pinTimes = tr.pinTimes.filter((t) => (now - t) <= 15.0);

    const bev = readObsBev(o);
    const pitchDeg = bev ? readFinite(bev.pitchDeg, 0.0) : 0.0;
    const bfc = bev ? readFinite(bev.bestFwdClearM, 9.0) : 9.0;
    const fsMax = bev ? clamp(readFinite(bev.frontStaticMax, 0.0), 0.0, 1.0) : 0.0;
    const wp = Boolean(bev && bev.wallPinZeroMotion === true);
    const rf = readFinite(o.roadFrac, 0.30);
    const wf = readFinite(o.waterFrac, 0.0);

    // Trigger 3: Sky-stare (`pitchDeg > +6°`) or GENUINE open-floor nadir (`pitchDeg < -26°`, NOT close-wall `cd4 < 0.35` fake collapse!)
    const hasCd4Pre = Boolean(
      Array.isArray(o.corridorDepth9) &&
      o.corridorDepth9.length >= 9 &&
      Number.isFinite(Number(o.corridorDepth9[4]))
    );
    const cd4Pre = hasCd4Pre ? Number(o.corridorDepth9[4]) : 1.0;
    const closeWallFakeNadirPre = Boolean(pitchDeg < -20.0 && hasCd4Pre && cd4Pre < 0.35);
    const enclosedOrPin = Boolean(bfc < 3.0 || fsMax >= 0.45 || wp || rf < 0.08);
    if ((pitchDeg > 6.0 || (!closeWallFakeNadirPre && pitchDeg < -26.0)) && enclosedOrPin && wf < 0.12) {
      tr.skyStareSec += dt;
    } else {
      tr.skyStareSec = Math.max(0.0, tr.skyStareSec - dt * 2.0);
    }

    // Trigger 4 (FSM v225 #2265): Sustained indoor multi-story parking garage ceiling + dense walls/pillars
    if (detectOnFootIndoorGarage(o, bev) && rf < 0.35) {
      tr.indoorGarageSec = (Number(tr.indoorGarageSec) || 0.0) + dt;
    } else {
      tr.indoorGarageSec = Math.max(0.0, (Number(tr.indoorGarageSec) || 0.0) - dt * 1.5);
    }

    // Track walking net displacement over sliding 12s window
    const c = cmd && typeof cmd === "object" ? cmd : {};
    const ly = readFinite(c.ly, -0.5);
    const rx = readFinite(c.rx, 0.0);
    const sp = Math.max(0.0, readFinite(o.egoSpeed, 0.0));
    const physSpTr = readObsPhysSpeedMps(o);
    const fl = readFinite(o.flowMagMean, -1.0);
    const yawRate = (o.flowYawRate !== undefined && o.flowYawRate !== null && Number.isFinite(Number(o.flowYawRate)))
      ? clamp(Number(o.flowYawRate), -4.0, 4.0)
      : (rx * 2.1);
    tr.estHeading += yawRate * dt;
    const pinnedNow = Boolean(wp || (bfc < 1.25 && fsMax >= 0.55) || (fl >= 0 && fl < 0.005) || (physSpTr !== null && physSpTr < 0.25));
    const vMps = (!pinnedNow && ly <= -0.25)
      ? (physSpTr !== null ? clamp(physSpTr, 0.25, 4.0) : (sp >= 0.02 ? clamp(sp * 14.0, 0.3, 4.0) : 1.5))
      : 0.0;
    tr.estX += Math.sin(tr.estHeading) * vMps * dt;
    tr.estY += Math.cos(tr.estHeading) * vMps * dt;
    tr.windowSec += dt;
    if (enclosedOrPin) tr.trappedFramesSec += dt;

    const netDisp = Math.hypot(tr.estX, tr.estY);
    if (netDisp >= 5.5 && bfc >= 5.0 && !wp) {
      // Clearly making clean open progress -> slide origin forward
      tr.windowSec = 0.0;
      tr.estX = 0.0;
      tr.estY = 0.0;
      tr.trappedFramesSec = 0.0;
    }

    if (tr.cooldownSec > 0) {
      return { trigger: false, reason: "" };
    }
    if (tr.pinTimes.length >= 2) {
      return { trigger: true, reason: "repeated_pin_bounce" };
    }
    if ((tr.skyStareSec + 1e-6) >= 1.8) {
      return { trigger: true, reason: pitchDeg > 6.0 ? "sky_stare_alcove_trap" : "nadir_wall_corner_trap" };
    }
    if (((Number(tr.indoorGarageSec) || 0.0) + 1e-6) >= 4.0 && netDisp < 8.0) {
      return { trigger: true, reason: "indoor_parking_garage_escape" };
    }
    if ((tr.windowSec + 1e-6) >= 12.0 && netDisp < 3.5 && tr.trappedFramesSec >= 4.0) {
      return { trigger: true, reason: "low_displacement_corner_trap" };
    }
    return { trigger: false, reason: "" };
  }

  /**
   * FSM v223 `mouse_maze_escape` Generator Skill
   */
  function* mouse_maze_escape(ctx, cfg) {
    if (cfg && cfg.__warmupOnly === true) return { ok: true, warmup: true };
    const c = cfg && typeof cfg === "object" ? cfg : {};
    const maxDurationSec = clamp(readFinite(c.maxDurationSec, 25.0), 3.0, 35.0);
    const exitDispM = clamp(readFinite(c.exitDispM, 10.0), 4.0, 25.0);
    const openHoldNeedSec = clamp(readFinite(c.openHoldSec, 1.5), 0.3, 4.0);
    const grid = createBreadcrumbGrid(c.gridSize || 32, c.cellM || 1.0);
    if (c.initialHandedness === -1) grid.handedness = -1;

    let elapsed = 0.0;
    let openCorridorSec = 0.0;
    let pitchCureSec = 0.0;
    let pitchCureDir = 0; // +1 = sky down (ry=+0.42), -1 = floor nadir up (ry=-0.55)
    let pitchCureCooldownSec = 0.0;
    let pitchCures = 0;
    let pivotLockSec = 0.0;
    let pivotDirLock = -grid.handedness;
    let allBlockedSec = 0.0;
    let noseFenceBlockedSec = 0.0;
    const allowDryLandSquareVault = Boolean(c.enableDryLandSquareVault === true);
    let vaultCount = 0;
    let vaultCooldownSec = 0.0;
    let vaultLeftSec = 0.0;
    let indoorGarageHoldSec = 0.0;
    let indoorGarageOutSec = 0.0;
    let indoorGarageActive = false;
    let sprintClock = 0.0;
    // FSM v225i (#2347 P0 #2 — E293 c04 ~70s 3-sided dark cinderblock alcove oscillation cure):
    // Track true 2D Euclidean displacement from anchor `(alcoveRefX, alcoveRefY)` (NOT `netDispM` from origin,
    // so perimeter wall-following in an open 12m×12m lot never false-triggers!). When boxed on 2+ sides `< 2.5m`
    // with sustained zero displacement (`< 1.5m` from anchor for `>= 4.0s` OR `>= 2` pitch-level bounces), commit
    // to a continuous single-direction `180°` yaw turn (`tag: "pos:mouse_maze_pivot"`), suppressing `pitch_level <->
    // pivot` oscillation until a deep `>= 4.5m` open corridor appears ahead, then walk briskly out!
    let alcoveBlockedSec = 0.0;
    let singleWallStallSec = 0.0;
    let singleWallSawPitchExt = false;
    let alcoveRefX = 0.0;
    let alcoveRefY = 0.0;
    let alcovePitchBounces = 0;
    let alcoveTurnActive = false;
    let alcoveTurnDir = -grid.handedness;
    let alcoveTurnElapsedSec = 0.0;
    let alcovePitchLevelSec = 0.0;
    let alcoveOpenConfirmSec = 0.0;
    let alcoveWalkoutSec = 0.0;
    let alcoveCooldownSec = 0.0;
    let alcoveBreakouts = 0;
    // FSM v232r (E352 c03 105s raised loading-dock handrail alcove loop cure):
    // Track physical zero-progress forward pin (`physSpeedMps < 0.35` even when BEV sees `7.5m` over a thin yellow
    // pipe handrail!) & sustained tight-dock zero-displacement loop (`staticCells >= 550`), executing a committed
    // `0.65s` water-cliff-guarded back-step + full `150–180°` single-direction pivot (`>= 2.15s`) + walkout!
    let railingZeroProgressSec = 0.0;
    let dockLoopStallSec = 0.0;
    let walkoutZeroSpeedSec = 0.0;
    let alcoveBackstepSec = 0.0;
    let alcoveFromInvisiblePin = false;
    let lastInvisiblePinDir = -grid.handedness;
    let lastMazeOutLy = 0.0;
    // FSM v232i (#2951 P0 #1A — E338 c07..c10 Tree-Canopy Occluded Seated-Car Reverse/Gas Rescue):
    // When holding forward `ly <= -0.5` under dense tree foliage with `!protagonistStandingVisible` and
    // zero vehicle/foot progress for `>= 4.0s`, execute a single `1.0s` K6-clean `l2=0.50` reverse + `r2=0.50`
    // gas probe (`pos:foliage_occluded_vehicle_probe`, `stage: "driving"`, strictly `r2l2=0`) to back 2m out
    // from under leaves and immediately resume driving if motion/egoCarVisible/in_vehicle responds!
    let foliageZeroMmSec = 0.0;
    let foliageProbesUsed = 0;
    let foliageProbeCooldownSec = 0.0;
    let protagStandingMmSec = 0.0;
    // FSM v233g (E370 c06 -> c07): Track freshly-boarded palm-occluded zero-`mm` seated state
    // (exits cleanly to bounded max-1× `(R)` ignition sweep instead of 2 min of `mouse_maze`!)
    let palmSeatedZeroMmSec = 0.0;
    let palmSeatedWalkClearSec = 0.0;
    // FSM v235l (E423 c03–c07 5-min top-down seated-unignited sedan roof spin cure):
    // Track sustained stationary `egoCarVisible && egoCarCoverage >= 0.35 && physSpeedMps < 0.35 && !protagonistStandingVisible`
    // even while `rx` compass spin inflates `minimapDiff` to 2..6; exit cleanly at >=2.2s into `runSeatedEngineOffIgnitionAndCrankMission()`.
    let seatedCarRoofPinSec = 0.0;
    // FSM v233h P0 #2 (#3277 E372 c08->c09 Motorcycle 95s Freeze Escape):
    // Track sustained on-foot zero-displacement (`mm < 0.25 && physSpd < 0.10`) across >= 2 heading pivots while
    // mounted on an unrecognized Iron-Law-#1 motorcycle (`!protagonistStandingVisible`, post-steal or `vehFrac >= 0.08`).
    let motoWalkClearSec = 0.0;
    let motoLastPivotElapsed = -99.0;
    let motoPrevHandednessFlips = 0;
    let motoPrevAlcoveActive = false;
    let lastMazeLoopElapsed = -1.0;
    let mazeNoYieldLoops = 0;

    while (elapsed < maxDurationSec) {
      const obs = (ctx && ctx.obs && typeof ctx.obs === "object") ? ctx.obs : {};
      const dt = stepDt(obs);
      if (elapsed === lastMazeLoopElapsed) {
        mazeNoYieldLoops += 1;
        if (mazeNoYieldLoops >= 3) {
          mazeNoYieldLoops = 0;
          yield {
            lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0,
            buttons: [], stage: "on_foot", tag: "pos:fsm_zero_yield_guard",
          };
          elapsed += stepDt(ctx.obs);
          lastMazeLoopElapsed = elapsed;
          continue;
        }
      } else {
        mazeNoYieldLoops = 0;
        lastMazeLoopElapsed = elapsed;
      }
      const s1 = String(obs.s1 || obs.s1State || "unknown");

      // Step D: Strict non-zombie reset & immediate exit on vehicle/menu/map/loading/cutscene/combat/wanted/real water
      const wantedNow = Boolean(
        obs.isWanted === true ||
        Number(obs.wantedLevel) > 0 ||
        (Array.isArray(obs.s1ActiveStates) && obs.s1ActiveStates.indexOf("is_wanted") >= 0)
      );
      if (s1 === "in_vehicle" || s1 === "menu" || s1 === "map" || s1 === "loading" || s1 === "cutscene" || s1 === "in_combat" || wantedNow) {
        return {
          ok: true,
          escaped: false,
          reason: wantedNow && s1 !== "in_combat" ? "interrupt:is_wanted" : ("interrupt:" + s1),
          netDispM: Number(grid.netDispM.toFixed(2)),
          elapsed: Number(elapsed.toFixed(2)),
          handednessFlips: grid.handednessFlips,
          deadEndsMarked: grid.deadEndsMarked,
          pitchCures: pitchCures,
        };
      }
      // FSM v233g (E370 c06[4052..4111] 60f & c07[147..223] 77f):
      // Exit `mouse_maze_escape` IMMEDIATELY on Tick 1 whenever GPU `dynamicTruth.physSeatedInCar === true`
      // (without `protagonistStandingVisible`), routing straight to `(R)` ignition / driving!
      const dtMazeSeatTop = (obs.dynamicTruth && typeof obs.dynamicTruth === "object") ? obs.dynamicTruth : null;
      if (dtMazeSeatTop && dtMazeSeatTop.physSeatedInCar === true && obs.protagonistStandingVisible !== true) {
        const engOffMazeTop = Boolean(dtMazeSeatTop.physEngineActive === false && obs.engineRunning !== true);
        const palmCanProbeMazeTop = Boolean(
          !(Number(globalThis.__FSM_PALM_SEATED_IGN_PROBES_USED__) >= 1) &&
          !(Number(globalThis.__FSM_PALM_SEATED_IGN_COOLDOWN_SEC__) > 0.0)
        );
        if (!engOffMazeTop || palmCanProbeMazeTop) {
          if (engOffMazeTop && palmCanProbeMazeTop) {
            globalThis.__FSM_RECENT_BOARDING_NO_EXIT_SEC__ = Math.max(
              Number(globalThis.__FSM_RECENT_BOARDING_NO_EXIT_SEC__) || 0.0,
              12.0
            );
          }
          return {
            ok: true,
            escaped: false,
            suspectedInVehicle: true,
            suspectedEngineOffSeated: engOffMazeTop,
            palmOccludedSeated: engOffMazeTop,
            reason: engOffMazeTop ? "interrupt:phys_seated_engine_off" : "interrupt:phys_seated_in_car",
            netDispM: Number(grid.netDispM.toFixed(2)),
            elapsed: Number(elapsed.toFixed(2)),
            handednessFlips: grid.handednessFlips,
            deadEndsMarked: grid.deadEndsMarked,
            pitchCures: pitchCures,
          };
        }
      }
      if ((Number(globalThis.__FSM_ROOF_SEATED_RESCUE_COOLDOWN_SEC__) || 0.0) > 0.0) {
        globalThis.__FSM_ROOF_SEATED_RESCUE_COOLDOWN_SEC__ = Math.max(0.0, Number(globalThis.__FSM_ROOF_SEATED_RESCUE_COOLDOWN_SEC__) - dt);
      }
      const trMazeRoof = (obs.traffic && typeof obs.traffic === "object") ? obs.traffic : null;
      const egoCovMazeRoof = (trMazeRoof && Number.isFinite(Number(trMazeRoof.egoCarCoverage))) ? Number(trMazeRoof.egoCarCoverage) : 0.0;
      const ocrMazeRoof = Array.isArray(obs.v3LiveOCRSample) ? obs.v3LiveOCRSample.join(" ") : String(obs.v3LiveOCRSample || obs.ocrText || "");
      const hasExtDoorPromptMaze = /勾門鎖|撬鎖|破窗|複製鑰匙|搶奪/.test(ocrMazeRoof);
      const roofSeatedPinNow = Boolean(
        s1 === "on_foot" &&
        obs.protagonistStandingVisible !== true &&
        !hasExtDoorPromptMaze &&
        trMazeRoof && trMazeRoof.egoCarVisible === true && egoCovMazeRoof >= 0.35 &&
        dtMazeSeatTop && Number.isFinite(Number(dtMazeSeatTop.physSpeedMps)) && Number(dtMazeSeatTop.physSpeedMps) < 0.35 &&
        !(Number(globalThis.__FSM_ROOF_SEATED_RESCUE_COOLDOWN_SEC__) > 0.0)
      );
      if (roofSeatedPinNow) {
        seatedCarRoofPinSec += dt;
        if ((seatedCarRoofPinSec + 1e-6) >= 2.2) {
          globalThis.__FSM_ROOF_SEATED_RESCUE_COOLDOWN_SEC__ = 18.0;
          return {
            ok: true,
            escaped: false,
            suspectedInVehicle: true,
            suspectedEngineOffSeated: true,
            palmOccludedSeated: false,
            reason: "interrupt:seated_car_roof_pin",
            netDispM: Number(grid.netDispM.toFixed(2)),
            elapsed: Number(elapsed.toFixed(2)),
            handednessFlips: grid.handednessFlips,
            deadEndsMarked: grid.deadEndsMarked,
            pitchCures: pitchCures,
          };
        }
      } else if (obs.protagonistStandingVisible === true) {
        seatedCarRoofPinSec = 0.0;
      } else {
        seatedCarRoofPinSec = Math.max(0.0, seatedCarRoofPinSec - dt * 0.5);
      }
      const bev = readObsBev(obs);
      const pitchDeg = bev ? readFinite(bev.pitchDeg, 0.0) : 0.0;
      const hasWfNow = obs.waterFrac !== undefined && obs.waterFrac !== null && Number.isFinite(Number(obs.waterFrac));
      const wfNow = hasWfNow ? clamp(Number(obs.waterFrac), 0.0, 1.0) : 0.0;
      const mgNow = (obs.minimapGeo && typeof obs.minimapGeo === "object") ? obs.minimapGeo : null;
      const wAheadNow = mgNow ? clamp(readFinite(mgNow.waterAhead, 0.0), 0.0, 1.0) : 0.0;
      const wLeftNow = mgNow ? clamp(readFinite(mgNow.waterLeft, 0.0), 0.0, 1.0) : 0.0;
      const wRightNow = mgNow ? clamp(readFinite(mgNow.waterRight, 0.0), 0.0, 1.0) : 0.0;
      const landConfNow = mgNow ? clamp(readFinite(mgNow.landConf, 0.0), 0.0, 1.0) : 0.0;
      // FSM v225l (#2375 P0 #2 — E296 c05 dry-land sky-stare `in_water` veto):
      // Dry concrete city blocks (`waterFrac < 0.02 && landConf >= 0.35 && wA/wL/wR < 0.08`) are NEVER real water!
      const dryLandFalseWaterNow = Boolean(
        s1 === "in_water" &&
        hasWfNow && wfNow < 0.02 &&
        landConfNow >= 0.35 &&
        wAheadNow < 0.08 && wLeftNow < 0.08 && wRightNow < 0.08
      );
      // #2164 P2 hardening: omitted waterFrac with s1==="in_water" & pitchDeg<=5° is treated as real water,
      // while fake sky-stare blue-sky `in_water` (wf<0.12 && wAhead<0.35 && pitchDeg>5°) & dry-land veto stay alive!
      const realWaterNow = Boolean(
        !dryLandFalseWaterNow && (
          (s1 === "in_water" && (wfNow >= 0.12 || wAheadNow >= 0.35 || (!hasWfNow && pitchDeg <= 5.0))) ||
          wfNow >= 0.35
        )
      );
      if (realWaterNow) {
        return {
          ok: true,
          escaped: false,
          reason: "interrupt_in_water",
          netDispM: Number(grid.netDispM.toFixed(2)),
          elapsed: Number(elapsed.toFixed(2)),
          handednessFlips: grid.handednessFlips,
          deadEndsMarked: grid.deadEndsMarked,
          pitchCures: pitchCures,
        };
      }

      // FSM v232 (#2827/#2830 E330 P0 #1 — Tick-1 Visible Sellable Sedan Interrupt out of `mouse_maze_escape`):
      // If a reachable, non-Red-SUV, non-commercial, non-blacklisted sellable sedan is visible in open forward sight
      // (horizon level, NOT boxed 0m on both sides inside a cinderblock alcove, NOT frozen wall-pin, centered `|cx|<=0.55`),
      // abort `mouse_maze_escape` immediately on Tick-1 -> `1c -> 2a` instead of wandering away for 6,791f!
      if (
        s1 === "on_foot" &&
        !alcoveTurnActive &&
        !(bev && bev.wallPinZeroMotion === true) &&
        obs.traffic && typeof obs.traffic === "object" &&
        !((Number(globalThis.__POST_REJECT_WALK_CLEAR_SEC__) || 0) > 0) &&
        !((Number(globalThis.__SAME_SPOT_STEAL_COOLDOWN_SEC__) || 0) > 0)
      ) {
        const d9Mz = Array.isArray(obs.corridorDepth9) && obs.corridorDepth9.length >= 9 ? obs.corridorDepth9 : null;
        const hoodMz = Array.isArray(obs.upperHoodLCR) && obs.upperHoodLCR.length >= 3 ? obs.upperHoodLCR : null;
        const hasRfdMz = obs.rawFrameDiff !== undefined && obs.rawFrameDiff !== null && Number.isFinite(Number(obs.rawFrameDiff));
        const lClearMz = bev ? readFinite(bev.leftClearM, 3.0) : 3.0;
        const rClearMz = bev ? readFinite(bev.rightClearM, 3.0) : 3.0;
        const openSightMz = Boolean(
          pitchDeg <= 8.0 &&
          (pitchDeg >= -18.0 || (bev && readFinite(bev.bestFwdClearM, 0.0) >= 4.0 && readFinite(obs.roadFrac, 0.0) >= 0.15)) &&
          Math.max(lClearMz, rClearMz) >= 2.5 &&
          (!hasRfdMz || Number(obs.rawFrameDiff) > 0.35) &&
          (d9Mz ? Number(d9Mz[4]) >= 0.55 : (!bev || readFinite(bev.bestFwdClearM, 5.0) >= 3.0)) &&
          (hoodMz ? Number(hoodMz[1]) >= 0.40 : true)
        );
        if (openSightMz) {
          const blMz = Array.isArray(globalThis.__FSM_BLACKLISTED_CARS__) ? globalThis.__FSM_BLACKLISTED_CARS__ : [];
          const isBlMz = (cxM, distMNorm) => {
            if (blMz.length === 0) return false;
            const dM = 2.0 + clamp(Number(distMNorm) || 0.5, 0.0, 1.0) * 20.0;
            const bRad = clamp(Number(cxM) || 0.0, -1.0, 1.0) * 0.60;
            const fM = dM * Math.cos(bRad), lM = dM * Math.sin(bRad);
            for (let bi = 0; bi < blMz.length; bi++) {
              const b = blMz[bi];
              if (b && Number(b.ttlSec) > 0 && Math.hypot((Number(b.fwdM) || 0) - fM, (Number(b.latM) || 0) - lM) <= 3.5) return true;
            }
            return false;
          };
          const isSellableMz = (objM, allowSmallPt) => {
            if (!objM || typeof objM !== "object") return false;
            if (objM.isMovingFast === true || objM.isOwnRedSuvRisk === true || objM.isOversizedCommercial === true || objM.isYellowHeavyEquip === true) return false;
            if ((Number(objM.redFrac) || 0) >= 0.18 || (Number(objM.yellowFrac) || 0) >= 0.18) return false;
            if (Math.abs(Number(objM.cx) || 0.0) > 0.55) return false;
            if (objM.isSedanCandidate === false && objM.isParked !== true) return false;
            const aM = Number(objM.area) || 0.0;
            const dM = Number.isFinite(Number(objM.dist)) ? Number(objM.dist) : 1.0;
            const sizeOk = allowSmallPt ? ((aM >= 0.014 && dM <= 0.75) || (aM >= 0.006 && dM <= 0.55)) : (aM >= 0.015 && dM <= 0.75);
            return sizeOk && !isBlMz(objM.cx, dM);
          };
          const ptMz = obs.traffic.parkedCarTarget;
          let foundSedanMz = Boolean(ptMz && ptMz.present === true && isSellableMz(ptMz, true));
          if (!foundSedanMz && Array.isArray(obs.traffic.cars)) {
            for (let ci = 0; ci < obs.traffic.cars.length; ci++) {
              if (isSellableMz(obs.traffic.cars[ci], false)) { foundSedanMz = true; break; }
            }
          }
          if (foundSedanMz) {
            return {
              ok: true,
              escaped: true,
              reason: "visible_sellable_sedan_interrupt",
              netDispM: Number(grid.netDispM.toFixed(2)),
              elapsed: Number(elapsed.toFixed(2)),
              handednessFlips: grid.handednessFlips,
              deadEndsMarked: grid.deadEndsMarked,
              pitchCures: pitchCures,
            };
          }
        }
      }

      const bfc = bev ? readFinite(bev.bestFwdClearM, 0.0) : 5.0;
      const fsMax = bev ? clamp(readFinite(bev.frontStaticMax, 0.0), 0.0, 1.0) : 0.0;
      const leftM = bev ? readFinite(bev.leftClearM, 0.0) : 2.0;
      const rightM = bev ? readFinite(bev.rightClearM, 0.0) : 2.0;
      const rf = clamp(readFinite(obs.roadFrac, 0.0), 0.0, 1.0);
      const wp = Boolean(bev && bev.wallPinZeroMotion === true);
      if (foliageProbeCooldownSec > 0.0) {
        foliageProbeCooldownSec = Math.max(0.0, foliageProbeCooldownSec - dt);
      }
      if (obs.protagonistStandingVisible === true) {
        protagStandingMmSec += dt;
        foliageZeroMmSec = 0.0;
        palmSeatedZeroMmSec = 0.0;
        globalThis.__FSM_RECENT_BOARDING_NO_EXIT_SEC__ = 0.0;
        if ((protagStandingMmSec + 1e-6) >= 1.0) {
          globalThis.__FSM_RECENT_RUNNING_CAR_NO_TRI_SEC__ = 0.0;
        }
      } else {
        protagStandingMmSec = 0.0;
        if ((Number(globalThis.__FSM_RECENT_RUNNING_CAR_NO_TRI_SEC__) || 0.0) > 0.0) {
          globalThis.__FSM_RECENT_RUNNING_CAR_NO_TRI_SEC__ = Math.max(0.0, Number(globalThis.__FSM_RECENT_RUNNING_CAR_NO_TRI_SEC__) - dt);
        }
        if ((Number(globalThis.__FSM_RECENT_BOARDING_NO_EXIT_SEC__) || 0.0) > 0.0) {
          globalThis.__FSM_RECENT_BOARDING_NO_EXIT_SEC__ = Math.max(0.0, Number(globalThis.__FSM_RECENT_BOARDING_NO_EXIT_SEC__) - dt);
        }
      }
      if ((Number(globalThis.__FSM_PALM_SEATED_IGN_COOLDOWN_SEC__) || 0.0) > 0.0) {
        globalThis.__FSM_PALM_SEATED_IGN_COOLDOWN_SEC__ = Math.max(0.0, Number(globalThis.__FSM_PALM_SEATED_IGN_COOLDOWN_SEC__) - dt);
      }
      if ((Number(globalThis.__FSM_MOTO_DISMOUNT_COOLDOWN_SEC__) || 0.0) > 0.0) {
        globalThis.__FSM_MOTO_DISMOUNT_COOLDOWN_SEC__ = Math.max(0.0, Number(globalThis.__FSM_MOTO_DISMOUNT_COOLDOWN_SEC__) - dt);
      }
      if ((Number(globalThis.__FSM_RECENT_STEAL_ATTEMPT_SEC__) || 0.0) > 0.0) {
        globalThis.__FSM_RECENT_STEAL_ATTEMPT_SEC__ = Math.max(0.0, Number(globalThis.__FSM_RECENT_STEAL_ATTEMPT_SEC__) - dt);
      }

      // FSM v233h P0 #2 (#3277 E372 c08->c09 Iron Law #1 Motorcycle 95s Freeze Escape):
      // Runs at top of loop BEFORE `alcoveTurnActive`/`alcoveWalkoutSec` continues so sustained motorcycle mounts
      // (`s1="on_foot", !protagonistStandingVisible, mm<0.25 && physSpd<0.10` for >= 8.0s across >= 2 heading pivots,
      // corroborated by recent `steal_car` attempt OR `vehFrac>=0.08`/`egoCarCoverage>=0.10`) exit cleanly to a bounded
      // max-1× `0.25s` `△` dismount tap + `3.0s` walkaway (preserving real walking, standing protagonist & brick walls!).
      {
        const hasMmMt = obs.minimapDiff !== undefined && obs.minimapDiff !== null && Number.isFinite(Number(obs.minimapDiff));
        const mmMt = hasMmMt ? Number(obs.minimapDiff) : 99.0;
        const hasFlMt = obs.flowMagMean !== undefined && obs.flowMagMean !== null && Number.isFinite(Number(obs.flowMagMean));
        const flMt = hasFlMt ? Number(obs.flowMagMean) : 0.0;
        const spdMt = readObsPhysSpeedMps(obs);
        const C_mt = globalThis.__FSM_DRIVING_CORE__;
        let doorOcrMt = Boolean(
          (C_mt && typeof C_mt.isOnFootDoorPromptVisible === "function" && C_mt.isOnFootDoorPromptVisible(obs)) ||
          (C_mt && typeof C_mt.detectKeyClonePromptOcr === "function" && C_mt.detectKeyClonePromptOcr(obs))
        );
        if (!doorOcrMt) {
          const fldsMt = [obs.v3LiveOCRSample, obs.ocrText, obs.hudText];
          for (let fi = 0; fi < fldsMt.length; fi++) {
            const vMt = fldsMt[fi];
            if (!vMt) continue;
            const sMt = Array.isArray(vMt) ? vMt.join(" ") : String(vMt);
            const lowMt = sMt.toLowerCase();
            if (
              sMt.indexOf("勾門鎖") >= 0 || sMt.indexOf("勾車鎖") >= 0 || sMt.indexOf("撬鎖") >= 0 ||
              sMt.indexOf("破窗") >= 0 || sMt.indexOf("複製鑰匙") >= 0 || sMt.indexOf("复制钥匙") >= 0 ||
              sMt.indexOf("撬開") >= 0 || sMt.indexOf("打開") >= 0 || lowMt.indexOf("lockpick") >= 0 || lowMt.indexOf("break window") >= 0
            ) {
              doorOcrMt = true;
              break;
            }
          }
        }
        const realWalkMt = Boolean(
          (spdMt !== null && spdMt >= 0.50) ||
          (hasMmMt && mmMt >= 1.5 && hasFlMt && flMt >= 0.012)
        );
        if (obs.protagonistStandingVisible === true || realWalkMt) {
          globalThis.__FSM_MOTO_TRAP_ZERO_MM_SEC__ = 0.0;
          globalThis.__FSM_MOTO_TRAP_PIVOTS__ = 0;
          if (obs.protagonistStandingVisible === true) {
            globalThis.__FSM_RECENT_STEAL_ATTEMPT_SEC__ = 0.0;
            motoWalkClearSec = 0.0;
          } else {
            motoWalkClearSec += dt;
            if ((motoWalkClearSec + 1e-6) >= 1.50) {
              globalThis.__FSM_RECENT_STEAL_ATTEMPT_SEC__ = 0.0;
            }
          }
        } else {
          motoWalkClearSec = Math.max(0.0, motoWalkClearSec - dt);
          const vfMt = Number.isFinite(Number(obs.vehFrac)) ? Number(obs.vehFrac) : 0.0;
          const covMt = (obs.traffic && Number.isFinite(Number(obs.traffic.egoCarCoverage))) ? Number(obs.traffic.egoCarCoverage) : 0.0;
          const motoCorrobMt = Boolean(
            (Number(globalThis.__FSM_RECENT_STEAL_ATTEMPT_SEC__) || 0.0) > 0.0 ||
            vfMt >= 0.08 ||
            covMt >= 0.10
          );
          const motoEligibleMt = Boolean(
            s1 === "on_foot" &&
            obs.protagonistStandingVisible !== true &&
            !wantedNow &&
            !doorOcrMt &&
            !(Number(globalThis.__FSM_MOTO_DISMOUNT_COOLDOWN_SEC__) > 0.0) &&
            motoCorrobMt &&
            hasMmMt
          );
          const spdZeroMt = (spdMt !== null) ? (spdMt < 0.10) : (readFinite(obs.egoSpeed, 0.0) < 0.05);
          if (motoEligibleMt && mmMt < 0.25 && spdZeroMt && (!hasFlMt || flMt < 0.018)) {
            globalThis.__FSM_MOTO_TRAP_ZERO_MM_SEC__ = (Number(globalThis.__FSM_MOTO_TRAP_ZERO_MM_SEC__) || 0.0) + dt;
            const pivotEventNow = Boolean(
              (alcoveTurnActive && !motoPrevAlcoveActive) ||
              (grid.handednessFlips > motoPrevHandednessFlips) ||
              ((alcoveTurnActive || pivotLockSec > 0.05) && (elapsed - motoLastPivotElapsed) >= 1.50)
            );
            if (pivotEventNow && Number(globalThis.__FSM_MOTO_TRAP_ZERO_MM_SEC__) >= 0.50) {
              globalThis.__FSM_MOTO_TRAP_PIVOTS__ = (Number(globalThis.__FSM_MOTO_TRAP_PIVOTS__) || 0) + 1;
              motoLastPivotElapsed = elapsed;
            }
          } else if (motoEligibleMt && mmMt < 1.5 && (spdMt === null || spdMt < 0.30)) {
            globalThis.__FSM_MOTO_TRAP_ZERO_MM_SEC__ = Math.max(0.0, (Number(globalThis.__FSM_MOTO_TRAP_ZERO_MM_SEC__) || 0.0) - dt * 0.5);
          } else {
            globalThis.__FSM_MOTO_TRAP_ZERO_MM_SEC__ = Math.max(0.0, (Number(globalThis.__FSM_MOTO_TRAP_ZERO_MM_SEC__) || 0.0) - dt * 1.5);
          }
          motoPrevHandednessFlips = grid.handednessFlips;
          motoPrevAlcoveActive = alcoveTurnActive;
          if (
            motoEligibleMt &&
            (Number(globalThis.__FSM_MOTO_TRAP_ZERO_MM_SEC__) || 0.0) >= 8.0 &&
            (Number(globalThis.__FSM_MOTO_TRAP_PIVOTS__) || 0) >= 2
          ) {
            return {
              ok: false,
              escaped: false,
              motoTrapDismount: true,
              reason: "moto_mount_trap_dismount",
              zeroMmSec: Number((Number(globalThis.__FSM_MOTO_TRAP_ZERO_MM_SEC__) || 0.0).toFixed(2)),
              pivots: Number(globalThis.__FSM_MOTO_TRAP_PIVOTS__) || 0,
              netDispM: Number(grid.netDispM.toFixed(2)),
              elapsed: Number(elapsed.toFixed(2)),
              handednessFlips: grid.handednessFlips,
              deadEndsMarked: grid.deadEndsMarked,
              pitchCures: pitchCures,
            };
          }
        }
      }

      // FSM v230t + FSM v232e (#2894 E334 P0 #1 — Close-Wall Fake -59° Nadir Sky Pitch-Up & INT-4 Alcove Deadlock Cure):
      // 1) Require genuine open floor/depth (`cd4 >= 0.40`) before EVER firing `ry = -0.55` (`pos:mouse_maze_pitch_level`
      //    pitch-UP)! Close-wall horizon collapse (`E334 c02/d7b`: `cd4 = 0.00..0.35`, `100% < 0.40`) emits ZERO `ry = -0.55`
      //    sky pitch-ups, while genuine open-floor nadir (`Gate #08` `cd4 = 0.40..0.63`, `Gate #42` `cd4 = 0.40..0.57`,
      //    `Gate #62` `cd4 = 0.45`) still recovers cleanly!
      // 2) Close-wall fake negative pitch (`cd4 < 0.35 && effPitch < -20°`) NEVER triggers `alcoveSqueezedNow` /
      //    `singleWallSkyBreakoutReady` and NEVER blocks `deepExitAhead` or early pivot release!
      if ((Number(globalThis.__SKY_DOWN_NO_UP_COOLDOWN_SEC__) || 0.0) > 0.0) {
        globalThis.__SKY_DOWN_NO_UP_COOLDOWN_SEC__ = Math.max(0.0, Number(globalThis.__SKY_DOWN_NO_UP_COOLDOWN_SEC__) - dt);
      }
      const dtMazeCam = (obs.dynamicTruth && typeof obs.dynamicTruth === "object") ? obs.dynamicTruth : null;
      const gpuHorizonOkMaze = Boolean(dtMazeCam && dtMazeCam.physCameraHorizonOk === true);
      const effPitchMaze = (dtMazeCam && Number.isFinite(Number(dtMazeCam.physPitchDeg)))
        ? Number(dtMazeCam.physPitchDeg)
        : pitchDeg;
      const hasCd4Mm = Boolean(
        Array.isArray(obs.corridorDepth9) &&
        obs.corridorDepth9.length >= 9 &&
        Number.isFinite(Number(obs.corridorDepth9[4]))
      );
      const cd4Mm = hasCd4Mm ? Number(obs.corridorDepth9[4]) : 1.0;
      const closeWallFakeNadirMm = Boolean(
        Number.isFinite(effPitchMaze) &&
        effPitchMaze < -20.0 &&
        hasCd4Mm &&
        cd4Mm < 0.35
      );
      const hasOpenFloorForPitchUpMm = Boolean(
        !hasCd4Mm || cd4Mm >= 0.40
      );
      const suppressPitchUpMm = Boolean(
        gpuHorizonOkMaze ||
        (Number(globalThis.__SKY_DOWN_NO_UP_COOLDOWN_SEC__) || 0.0) > 0.0 ||
        !hasOpenFloorForPitchUpMm ||
        (Number.isFinite(effPitchMaze) && effPitchMaze >= -5.0)
      );

      if (pitchCureCooldownSec > 0) {
        pitchCureCooldownSec = Math.max(0.0, pitchCureCooldownSec - dt);
      }
      if (alcoveCooldownSec > 0) {
        alcoveCooldownSec = Math.max(0.0, alcoveCooldownSec - dt);
      }

      const centerAlcoveM = (bev && Array.isArray(bev.fwdArcClearM) && bev.fwdArcClearM.length >= 7)
        ? readFinite(bev.fwdArcClearM[3], bfc)
        : (bev ? readFinite(bev.cmdArcClearM, bfc) : bfc);
      const physSpdNow = readObsPhysSpeedMps(obs);
      const staticCellsNow = bev ? Math.max(0, readFinite(bev.staticCells, 0)) : 0;
      const blockedSidesCount = (centerAlcoveM < 2.5 ? 1 : 0) + (leftM < 2.5 ? 1 : 0) + (rightM < 2.5 ? 1 : 0);
      const dispSinceAlcoveAnchor = Math.hypot((Number(grid.x) || 0) - alcoveRefX, (Number(grid.y) || 0) - alcoveRefY);
      if (dispSinceAlcoveAnchor >= 2.0) {
        // Genuine walking displacement along a corridor or lot perimeter -> reset alcove & single-wall anchor cleanly!
        alcoveBlockedSec = 0.0;
        singleWallStallSec = 0.0;
        singleWallSawPitchExt = false;
        alcovePitchBounces = 0;
        railingZeroProgressSec = 0.0;
        dockLoopStallSec = 0.0;
        alcoveRefX = Number(grid.x) || 0;
        alcoveRefY = Number(grid.y) || 0;
      } else if (!alcoveTurnActive && alcoveWalkoutSec <= 0) {
        const realPitchExtAlc = Boolean(pitchDeg > 5.0 || (!closeWallFakeNadirMm && pitchDeg < -22.0));
        const alcoveSqueezedNow = Boolean(
          (blockedSidesCount >= 2 && (bfc < 2.5 || wp || realPitchExtAlc || readFinite(obs.egoSpeed, 0.0) < 0.05)) ||
          (realPitchExtAlc && (blockedSidesCount >= 1 || bfc < 4.5 || wp))
        );
        if (alcoveSqueezedNow) {
          alcoveBlockedSec += dt;
        } else if (bfc >= 4.5 && centerAlcoveM >= 4.5 && blockedSidesCount === 0) {
          alcoveBlockedSec = Math.max(0.0, alcoveBlockedSec - dt * 1.5);
        }
        // FSM v225l (#2375 P0 #2 — E296 c05 single-wall warehouse pin + sky-stare breakout):
        // Track sustained single-wall (`blockedSidesCount >= 1 || bfc < 3.0 || wp`) stall within `< 2.0m` anchor!
        if (blockedSidesCount >= 1 || bfc < 3.0 || wp) {
          singleWallStallSec += dt;
          if (pitchDeg > 8.0 || (!closeWallFakeNadirMm && pitchDeg < -24.0)) singleWallSawPitchExt = true;
        } else if (bfc >= 4.5 && centerAlcoveM >= 4.5 && blockedSidesCount === 0 && (pitchDeg >= -16.0 || closeWallFakeNadirMm) && pitchDeg <= 5.0) {
          singleWallStallSec = Math.max(0.0, singleWallStallSec - dt * 1.5);
        }
        // FSM v232r (E352 c03): Detect invisible thin-handrail zero-speed forward pin (`physSpeedMps < 0.35`)
        // AND dense raised loading-dock alcove loop (`staticCells >= 550`, off-road `rf < 0.08`, `< 2.0m` displacement)!
        // Yield priority to `foliage_occluded_vehicle_probe` (Gate #80) when recently in a running car under dense canopy!
        const canopyProbePriorityNow = Boolean(
          (
            foliageProbesUsed < 2 &&
            foliageProbeCooldownSec <= 0.0 &&
            obs.protagonistStandingVisible !== true &&
            (
              (Number(globalThis.__FSM_RECENT_RUNNING_CAR_NO_TRI_SEC__) || 0.0) > 0.0 ||
              (hasCd4Mm && cd4Mm <= 0.05 && rf < 0.05) ||
              foliageZeroMmSec > 0.0
            )
          ) || (
            Number(globalThis.__FSM_RECENT_BOARDING_NO_EXIT_SEC__) > 0.0 &&
            !(Number(globalThis.__FSM_PALM_SEATED_IGN_PROBES_USED__) >= 1) &&
            !(Number(globalThis.__FSM_PALM_SEATED_IGN_COOLDOWN_SEC__) > 0.0) &&
            obs.protagonistStandingVisible !== true
          )
        );
        if (!canopyProbePriorityNow && physSpdNow !== null && physSpdNow < 0.35 && lastMazeOutLy <= -0.5) {
          railingZeroProgressSec += dt;
          if ((railingZeroProgressSec + 1e-6) >= 1.50) {
            grid.markAheadDeadEnd(1.0);
          }
        } else if (canopyProbePriorityNow || (physSpdNow !== null && physSpdNow >= 0.90)) {
          railingZeroProgressSec = Math.max(0.0, railingZeroProgressSec - dt * 2.0);
        }
        if (!canopyProbePriorityNow && rf < 0.08 && (staticCellsNow >= 550 || (physSpdNow !== null && physSpdNow < 0.50))) {
          dockLoopStallSec += dt;
        } else if (canopyProbePriorityNow || rf >= 0.18 || (physSpdNow !== null && physSpdNow >= 1.40 && staticCellsNow < 450 && bfc >= 5.0)) {
          dockLoopStallSec = Math.max(0.0, dockLoopStallSec - dt * 1.5);
        }
      }

      // Trigger committed single-direction 150°..180° breakout turn after:
      //  (a) >= 4.0s squeezed/bouncing in 2+ side alcove (or >= 2 pitch-level bounces within < 2.0m), OR
      //  (b) FSM v225l: >= 5.0s single-wall stall (`blockedSidesCount >= 1 || bfc < 3.0 || wp`) with `< 2.0m`
      //      anchor displacement AND sky/real-nadir pitch (NEVER close-wall fake negative pitch!), OR
      //  (c) FSM v232r (E352 c03): >= 2.40s invisible-railing zero-speed forward pin (`physSpeedMps < 0.35`) OR
      //      >= 9.0s dense loading-dock alcove loop (`staticCells >= 550`, `rf < 0.08`, `< 2.0m` displacement)!
      const singleWallSkyBreakoutReady = Boolean(
        (singleWallStallSec + 1e-6) >= 5.0 &&
        dispSinceAlcoveAnchor < 2.0 &&
        (singleWallSawPitchExt || pitchDeg > 8.0 || (!closeWallFakeNadirMm && pitchDeg < -22.0))
      );
      const invisibleRailingPinReady = Boolean(
        (railingZeroProgressSec + 1e-6) >= 2.40 ||
        ((dockLoopStallSec + 1e-6) >= 9.0 && dispSinceAlcoveAnchor < 2.0)
      );
      if (
        !alcoveTurnActive &&
        alcoveWalkoutSec <= 0 &&
        alcoveCooldownSec <= 0 && (
          alcoveBlockedSec >= 4.0 ||
          (alcovePitchBounces >= 2 && dispSinceAlcoveAnchor < 2.0 && alcoveBlockedSec >= 2.0) ||
          singleWallSkyBreakoutReady ||
          invisibleRailingPinReady
        )
      ) {
        alcoveTurnActive = true;
        alcoveBreakouts++;
        alcoveFromInvisiblePin = invisibleRailingPinReady;
        alcoveBackstepSec = invisibleRailingPinReady ? 0.65 : 0.0;
        alcoveTurnElapsedSec = 0.0;
        alcovePitchLevelSec = 0.0;
        alcoveOpenConfirmSec = 0.0;
        alcoveBlockedSec = 0.0;
        singleWallStallSec = 0.0;
        singleWallSawPitchExt = false;
        railingZeroProgressSec = 0.0;
        dockLoopStallSec = 0.0;
        walkoutZeroSpeedSec = 0.0;
        alcovePitchBounces = 0;
        alcoveRefX = Number(grid.x) || 0;
        alcoveRefY = Number(grid.y) || 0;
        pitchCureSec = 0.0;
        pitchCureDir = 0;
        // Pick ONE locked away-from-wall turn direction biased toward brighter/wider exit (never oscillating!)
        const rampBrightBias = computeGarageRampLightBias(obs);
        if (invisibleRailingPinReady) {
          // On thin-railing / loading-dock breakouts, pick dominant open wing (`>= 1.5m` margin) or alternate
          // cleanly away from the previous breakout side so we never spin back into the same shutter/railing corner!
          if (Math.abs(rightM - leftM) >= 1.5) {
            alcoveTurnDir = rightM > leftM ? 1 : -1;
          } else {
            lastInvisiblePinDir = -lastInvisiblePinDir;
            alcoveTurnDir = lastInvisiblePinDir;
          }
          grid.markAheadDeadEnd(1.0);
        } else if (Math.abs(rightM - leftM) >= 0.8) {
          alcoveTurnDir = rightM > leftM ? 1 : -1;
        } else if (Math.abs(rampBrightBias) >= 0.06) {
          alcoveTurnDir = rampBrightBias >= 0 ? 1 : -1;
        } else {
          alcoveTurnDir = -grid.handedness;
        }
        grid.markCurrentDeadEnd();
      }

      if (alcoveTurnActive) {
        // FSM v225l + FSM v230d (#2426 Fix 2B — E300 c06/c07 `-45°..-59°` floor-nadir cinderblock alcove cure!):
        // At breakout entry, level BOTH sky-stare (`pitchDeg > +8°`, `ry=+0.42`) AND genuine open-floor nadir
        // (`!suppressPitchUpMm && pitchDeg < -24°`, `ry=-0.55`) up to `1.10s` via K6-clean `qte_lockpick` BEFORE
        // executing the committed 150°..180° yaw turn so BEV sees the true exit corridor without fighting sky-down!
        const needAlcoveSkyDown = !gpuHorizonOkMaze && effPitchMaze > 8.0 && alcovePitchLevelSec < 0.85;
        const needAlcoveFloorUp = !suppressPitchUpMm && effPitchMaze < -24.0 && alcovePitchLevelSec < 1.10;
        const needAlcovePitchLevel = Boolean(
          alcoveTurnElapsedSec <= 1e-6 &&
          (needAlcoveSkyDown || needAlcoveFloorUp)
        );
        if (needAlcovePitchLevel) {
          if (alcovePitchLevelSec <= 1e-6) pitchCures++;
          alcovePitchLevelSec += dt;
          const alcoveRyCmd = needAlcoveFloorUp ? -0.55 : 0.42;
          if (alcoveRyCmd > 0) {
            globalThis.__SKY_DOWN_NO_UP_COOLDOWN_SEC__ = Math.max(Number(globalThis.__SKY_DOWN_NO_UP_COOLDOWN_SEC__) || 0.0, 3.0);
          }
          yield {
            lx: 0,
            ly: 0,
            rx: 0,
            ry: alcoveRyCmd,
            r2: 0,
            l2: 0,
            buttons: [],
            stage: "qte_lockpick",
            tag: "pos:mouse_maze_pitch_level",
          };
          lastMazeOutLy = 0.0;
          elapsed += dt;
          continue;
        }
        // FSM v232r (E352 c03): On thin-handrail / raised-dock corner breakouts, back-step cleanly off the
        // railing/electrical-box corner (`0.65s`, water-cliff guarded) BEFORE executing the 150–180° pivot!
        if (alcoveBackstepSec > 0.0) {
          alcoveBackstepSec = Math.max(0.0, alcoveBackstepSec - dt);
          const aDirB = alcoveTurnDir >= 0 ? 1 : -1;
          const waterNearBack = Boolean(wAheadNow >= 0.30 || wLeftNow >= 0.45 || wRightNow >= 0.45);
          const outLyB = waterNearBack ? 0.0 : 0.75;
          const outRxB = round4(clamp(aDirB * 0.44, -0.45, 0.45));
          const outLxB = round4(clamp(aDirB * 0.65, -0.75, 0.75));
          grid.integrateStep({
            dt: dt,
            rx: outRxB,
            ly: outLyB,
            egoSpeed: readFinite(obs.egoSpeed, 0.0),
            physSpeedMps: physSpdNow,
            flowMagMean: obs.flowMagMean,
            wallPinned: true,
            yawRateRadPerSec: obs.flowYawRate,
          });
          lastMazeOutLy = outLyB;
          yield {
            lx: outLxB,
            ly: outLyB,
            rx: outRxB,
            ry: 0,
            r2: 0,
            l2: 0,
            buttons: [],
            stage: "on_foot",
            tag: "pos:mouse_maze_pivot",
          };
          elapsed += dt;
          continue;
        }
        alcoveTurnElapsedSec += dt;
        const deepExitAhead = Boolean(
          centerAlcoveM >= 4.5 &&
          bfc >= 4.5 &&
          fsMax < 0.45 &&
          pitchDeg <= 5.0 &&
          (pitchDeg >= -20.0 || closeWallFakeNadirMm || (centerAlcoveM >= 4.5 && bfc >= 4.5))
        );
        const wideOpenExitAhead = Boolean(
          deepExitAhead &&
          centerAlcoveM >= 4.5 &&
          bfc >= 5.75 &&
          Math.min(leftM, rightM) >= 3.0
        );
        // On invisible-railing breakouts, commit a full >= 2.15s (~150–180°) yaw turn before letting
        // wide-open BEV rays over the railing cancel the turn prematurely!
        const minConfirmPivotSec = alcoveFromInvisiblePin ? 2.15 : 1.25;
        const minWidePivotSec = alcoveFromInvisiblePin ? 2.15 : 0.70;
        if ((deepExitAhead && alcoveTurnElapsedSec >= minConfirmPivotSec) || (wideOpenExitAhead && alcoveTurnElapsedSec >= minWidePivotSec)) {
          alcoveOpenConfirmSec += dt;
        } else {
          alcoveOpenConfirmSec = Math.max(0.0, alcoveOpenConfirmSec - dt * 2.0);
        }
        if (
          (alcoveOpenConfirmSec + 1e-6) >= 0.16 ||
          (alcoveTurnElapsedSec >= 3.00 && (bfc >= 1.5 || centerAlcoveM >= 1.5)) ||
          alcoveTurnElapsedSec >= 4.20
        ) {
          alcoveTurnActive = false;
          alcoveFromInvisiblePin = false;
          alcoveWalkoutSec = 3.50;
          alcoveCooldownSec = 2.50;
          walkoutZeroSpeedSec = 0.0;
          alcoveRefX = Number(grid.x) || 0;
          alcoveRefY = Number(grid.y) || 0;
          pivotLockSec = 0.0;
        } else {
          const aDir = alcoveTurnDir >= 0 ? 1 : -1;
          const outRxA = round4(clamp(aDir * (alcoveFromInvisiblePin ? 0.44 : 0.42), -0.45, 0.45));
          const outLxA = round4(clamp(aDir * (alcoveFromInvisiblePin ? 0.65 : 0.55), -0.75, 0.75));
          grid.integrateStep({
            dt: dt,
            rx: outRxA,
            ly: 0.0,
            egoSpeed: readFinite(obs.egoSpeed, 0.0),
            physSpeedMps: physSpdNow,
            flowMagMean: obs.flowMagMean,
            wallPinned: true,
            yawRateRadPerSec: obs.flowYawRate,
          });
          lastMazeOutLy = 0.0;
          yield {
            lx: outLxA,
            ly: 0.0,
            rx: outRxA,
            ry: 0,
            r2: 0,
            l2: 0,
            buttons: [],
            stage: "on_foot",
            tag: "pos:mouse_maze_pivot",
          };
          elapsed += dt;
          continue;
        }
      }

      if (alcoveWalkoutSec > 0) {
        alcoveWalkoutSec = Math.max(0.0, alcoveWalkoutSec - dt);
        if (physSpdNow !== null && physSpdNow < 0.35) {
          walkoutZeroSpeedSec += dt;
        } else {
          walkoutZeroSpeedSec = Math.max(0.0, walkoutZeroSpeedSec - dt * 2.0);
        }
        if ((bfc < 1.5 && centerAlcoveM < 1.5) || (walkoutZeroSpeedSec + 1e-6) >= 1.60) {
          alcoveWalkoutSec = 0.0;
          if ((walkoutZeroSpeedSec + 1e-6) >= 1.60) {
            railingZeroProgressSec = Math.max(railingZeroProgressSec, 2.40);
            alcoveCooldownSec = 0.0;
          }
          walkoutZeroSpeedSec = 0.0;
        } else {
          let walkSteerAlc = (bev && Number.isFinite(Number(bev.bestArcSteer))) ? clamp(Number(bev.bestArcSteer), -0.65, 0.65) : 0.0;
          // FSM v230d (#2426 Fix 2B): When facing an open exit (`center >= 4.0m && max(l,r) >= 4.0m`), bias gently
          // toward the wider open flank instead of hugging back into the close alcove wall!
          if (centerAlcoveM >= 4.0 && Math.max(leftM, rightM) >= 4.0 && Math.abs(rightM - leftM) >= 0.75) {
            const wideSign = rightM > leftM ? 1 : -1;
            if (walkSteerAlc * wideSign < 0) walkSteerAlc = wideSign * 0.22;
          }
          const walkRxA = round4(clamp(walkSteerAlc * 0.30, -0.35, 0.35));
          const walkLxA = round4(clamp(walkSteerAlc * 0.55, -0.65, 0.65));
          sprintClock += dt;
          const walkBtnsA = (centerAlcoveM >= 2.5 && ((sprintClock % 0.40) < 0.16)) ? ["cross"] : [];
          grid.integrateStep({
            dt: dt,
            rx: walkRxA,
            ly: -0.95,
            egoSpeed: readFinite(obs.egoSpeed, 0.0),
            physSpeedMps: physSpdNow,
            flowMagMean: obs.flowMagMean,
            wallPinned: Boolean(wp || centerAlcoveM < 1.25),
            yawRateRadPerSec: obs.flowYawRate,
          });
          lastMazeOutLy = -0.95;
          yield {
            lx: walkLxA,
            ly: -0.95,
            rx: walkRxA,
            ry: 0,
            r2: 0,
            l2: 0,
            buttons: walkBtnsA,
            stage: "on_foot",
            tag: "pos:mouse_maze_alcove_walkout",
          };
          elapsed += dt;
          continue;
        }
      }

      // Step A (FSM v224 #2169 E286 c07 + FSM v230t #2703 E321 c04 Sky-Zenith Overpass Cure):
      // Genuine open-floor Nadir (`!suppressPitchUpMm && pitchDeg < -24°`) sustains `ry = -0.55` up to `1.40s`
      // until `pitchDeg >= -16°` (`0.90s` cooldown); Sky-Stare (`pitchDeg > +5°`) sustains `ry = +0.42` up to
      // `0.85s` until `pitchDeg <= +2°` (`1.20s` cooldown) and arms the shared `3.0s` no-pitch-UP cooldown!
      // Strictly K6-clean `stage: "qte_lockpick"` (`lx=0, ly=0, r2=0, l2=0, buttons=[]`, pure `ry`)!
      const needSkyDown = !gpuHorizonOkMaze && effPitchMaze > 5.0;
      const needFloorUp = !suppressPitchUpMm && effPitchMaze < -24.0;
      const maxCureDur = (pitchCureDir < 0 || needFloorUp) ? 1.40 : 0.85;
      const stillLeveling = Boolean(
        !gpuHorizonOkMaze &&
        pitchCureSec > 0 &&
        pitchCureSec < maxCureDur && (
          (pitchCureDir > 0 && effPitchMaze > 2.0) ||
          (pitchCureDir < 0 && !suppressPitchUpMm && effPitchMaze < -16.0)
        )
      );
      if ((needSkyDown || needFloorUp || stillLeveling) && pitchCureCooldownSec <= 0 && pitchCureSec < maxCureDur) {
        if (pitchCureSec <= 0) {
          pitchCures++;
          alcovePitchBounces++;
          pitchCureDir = needFloorUp ? -1 : 1;
        }
        const ryCmd = pitchCureDir < 0 ? -0.55 : 0.42;
        if (ryCmd > 0) {
          globalThis.__SKY_DOWN_NO_UP_COOLDOWN_SEC__ = Math.max(Number(globalThis.__SKY_DOWN_NO_UP_COOLDOWN_SEC__) || 0.0, 3.0);
        }
        pitchCureSec += dt;
        if (pitchCureSec >= maxCureDur) {
          pitchCureCooldownSec = pitchCureDir < 0 ? 0.90 : 1.20;
          pitchCureSec = 0.0;
          pitchCureDir = 0;
        }
        yield {
          lx: 0,
          ly: 0,
          rx: 0,
          ry: ryCmd,
          r2: 0,
          l2: 0,
          buttons: [],
          stage: "qte_lockpick",
          tag: "pos:mouse_maze_pitch_level",
        };
        elapsed += dt;
        continue;
      } else if (pitchCureSec > 0) {
        pitchCureCooldownSec = pitchCureDir < 0 ? 0.90 : 1.20;
        pitchCureSec = 0.0;
        pitchCureDir = 0;
      }

      // Optional single low-obstacle vault (`stage: "qte_mash_square"`, 0 K6 masks!) — OFF by default in FSM v230o (#2629 #1)
      if (allowDryLandSquareVault && vaultLeftSec > 0) {
        vaultLeftSec = Math.max(0.0, vaultLeftSec - dt);
        yield {
          lx: 0,
          ly: 0,
          rx: 0,
          ry: 0,
          r2: 0,
          l2: 0,
          buttons: ["square"],
          stage: "qte_mash_square",
          tag: "pos:mouse_maze_vault",
        };
        elapsed += dt;
        continue;
      }

      // Step C: Handedness flip (`Right-Hand -> Left-Hand`) if trapped in a closed inner loop >= 10s without growing radius!
      if ((grid.stagnantVisitedSec + 1e-6) >= 10.0) {
        grid.flipHandedness();
        pivotDirLock = -grid.handedness;
        pivotLockSec = 0.85;
      }

      // Update wall-follower acquisition state: latch `wallAcquired=true` ONLY once a wall is genuinely on our `hand` side
      // (`handClearNow <= 2.6m`), and release `wallAcquired=false` once fully exited into wide-open space!
      const handClearNow = grid.handedness === 1 ? rightM : leftM;
      const centerNowM = (bev && Array.isArray(bev.fwdArcClearM) && bev.fwdArcClearM.length >= 7)
        ? readFinite(bev.fwdArcClearM[3], bfc)
        : (bev ? readFinite(bev.cmdArcClearM, bfc) : bfc);
      if (handClearNow <= 2.6) {
        grid.wallAcquired = true;
        grid.openSpaceSec = 0.0;
      } else if (leftM >= 5.0 && rightM >= 5.0 && centerNowM >= 8.0) {
        grid.openSpaceSec += dt;
        if (grid.openSpaceSec >= 0.80) {
          grid.wallAcquired = false;
        }
      } else {
        grid.openSpaceSec = 0.0;
      }

      // Update indoor multi-story parking garage latch (FSM v225 #2265)
      const grid112Now = extractBevGrid112(bev);
      const ovCellsNow = bev ? Math.max(0, readFinite(bev.overheadCells, 0)) : 0;
      if (detectOnFootIndoorGarage(obs, bev)) {
        indoorGarageHoldSec += dt;
        indoorGarageOutSec = 0.0;
        if (indoorGarageHoldSec >= 0.45) indoorGarageActive = true;
      } else if (ovCellsNow < 60) {
        indoorGarageHoldSec = Math.max(0.0, indoorGarageHoldSec - dt * 1.5);
        indoorGarageOutSec += dt;
        if (indoorGarageOutSec >= 1.0) indoorGarageActive = false;
      }
      if (vaultCooldownSec > 0) {
        vaultCooldownSec = Math.max(0.0, vaultCooldownSec - dt);
      }

      // Choose next arc via Right-Hand Wall-Follower + Tremaux Breadcrumb Grid + BEV V3.7 walkedFlat + Garage Ramp bias + BEV Topo
      const pedGpsSteer = obs.targetSteer !== undefined
        ? readFinite(obs.targetSteer, 0.0)
        : (obs.route && obs.route.destBearing !== undefined ? readFinite(obs.route.destBearing, 0.0) : 0.0);
      const pedFenceLot = Boolean(!indoorGarageActive && rf < 0.14);
      const decision = chooseMazeArc(bev, grid, mgNow, {
        grid112: grid112Now,
        indoorGarage: indoorGarageActive,
        fenceBlockedLot: pedFenceLot,
        rampBias: (indoorGarageActive || pedFenceLot) ? computeGarageRampLightBias(obs) : 0.0,
        gpsSteer: clamp(pedGpsSteer, -1.0, 1.0),
      });

      // Clean escape exit check (Step D) — never exit prematurely while still under dense indoor garage ceiling
      const stillUnderGarageCeiling = Boolean(indoorGarageActive && ovCellsNow >= 120 && bfc < 14.0);
      const openCorridorNow = Boolean(
        !stillUnderGarageCeiling && (
          (bfc >= 8.0 && (!bev || bev.cmdArcBlocked !== true) && fsMax < 0.35) ||
          (rf >= 0.25 && bfc >= 4.0 && fsMax < 0.40)
        )
      );
      if (openCorridorNow) {
        openCorridorSec += dt;
      } else {
        openCorridorSec = Math.max(0.0, openCorridorSec - dt * 2.0);
      }
      if (grid.netDispM >= exitDispM && !stillUnderGarageCeiling && ((openCorridorSec + 1e-6) >= openHoldNeedSec || (rf >= 0.25 && bfc >= 4.5))) {
        return {
          ok: true,
          escaped: true,
          reason: indoorGarageActive ? "escaped_indoor_garage" : "escaped_maze",
          netDispM: Number(grid.netDispM.toFixed(2)),
          elapsed: Number(elapsed.toFixed(2)),
          handednessFlips: grid.handednessFlips,
          deadEndsMarked: grid.deadEndsMarked,
          pitchCures: pitchCures,
          vaultCount: vaultCount,
        };
      }

      const centerClearPreVault = (bev && Array.isArray(bev.fwdArcClearM) && bev.fwdArcClearM.length >= 7)
        ? readFinite(bev.fwdArcClearM[3], bfc)
        : (bev ? readFinite(bev.cmdArcClearM, bfc) : bfc);

      // Clean waist-height fence vault (`stage: "qte_mash_square"`, 0 K6 masks!):
      // Fires ONLY when !waterDanger, cooldown elapsed (<= 2 vaults), AND either:
      //  (a) boxed in on all 3 sides `< 1.5m` for >= 2.0s, OR
      //  (b) outdoor nose stuck `< 1.20m` for >= 1.50s with verified clear space beyond the fence!
      if (bfc < 1.5 && leftM < 1.5 && rightM < 1.5 && !decision.waterDanger) {
        allBlockedSec += dt;
      } else {
        allBlockedSec = Math.max(0.0, allBlockedSec - dt * 2.0);
      }
      if (!indoorGarageActive && !decision.waterDanger && centerClearPreVault < 1.20 && (wp || fsMax >= 0.45) && hasClearSpaceBeyondThinFence(grid112Now, bev)) {
        noseFenceBlockedSec += dt;
      } else {
        noseFenceBlockedSec = Math.max(0.0, noseFenceBlockedSec - dt * 2.0);
      }
      const wantVaultNow = Boolean(
        allowDryLandSquareVault &&
        !decision.waterDanger &&
        vaultCooldownSec <= 0 &&
        vaultCount < 2 && (
          ((allBlockedSec + 1e-6) >= 2.0 && vaultCount === 0) ||
          (noseFenceBlockedSec + 1e-6) >= 1.50
        )
      );
      if (wantVaultNow) {
        vaultCount++;
        vaultCooldownSec = 6.0;
        vaultLeftSec = 0.22;
        allBlockedSec = 0.0;
        noseFenceBlockedSec = 0.0;
        yield {
          lx: 0,
          ly: 0,
          rx: 0,
          ry: 0,
          r2: 0,
          l2: 0,
          buttons: ["square"],
          stage: "qte_mash_square",
          tag: "pos:mouse_maze_vault",
        };
        elapsed += dt;
        continue;
      }

      let outLx = 0.0;
      let outLy = 0.0;
      let outRx = 0.0;
      let outBtns = [];
      let outTag = "pos:mouse_maze_follow";

      if (decision.mode === "pivot" || pivotLockSec > 0) {
        if (decision.mode === "pivot") {
          if (bfc < 2.25) {
            grid.markCurrentDeadEnd();
            if (bfc < 1.5) grid.markAheadDeadEnd(1.0);
          }
          if (pivotLockSec <= 0) {
            pivotDirLock = decision.pivotDir || -grid.handedness;
            // Smooth 90°–135° corner pivot (~0.90s at rx=0.42 -> ~1.5..2.0 rad)
            pivotLockSec = 0.75;
          }
        }
        // Release pivot early once wall is acquired on hand side AND a wide open unvisited exit gap (>= 3.5m) appears,
        // OR IMMEDIATELY when a wide-open `>= 5.5m` exit corridor opens directly ahead (`E300 c06 t=80.09` cure!)!
        if (
          decision.mode === "follow" &&
          decision.cellState !== CELL_DEADEND && (
            (decision.clearM >= 3.5 && pivotLockSec <= 0.45) ||
            (bfc >= 5.5 && Math.min(leftM, rightM) >= 3.0 && decision.clearM >= 5.0 && pitchDeg <= 5.0 && (pitchDeg >= -18.0 || closeWallFakeNadirMm || (bfc >= 5.5 && fsMax < 0.45)))
          )
        ) {
          pivotLockSec = 0.0;
        }
      }

      const centerClearM = (bev && Array.isArray(bev.fwdArcClearM) && bev.fwdArcClearM.length >= 7)
        ? readFinite(bev.fwdArcClearM[3], bfc)
        : (bev ? readFinite(bev.cmdArcClearM, bfc) : bfc);

      if (decision.mode === "pivot" || pivotLockSec > 0) {
        pivotLockSec = Math.max(0.0, pivotLockSec - dt);
        const pDir = pivotDirLock >= 0 ? 1 : -1;
        outRx = round4(clamp(pDir * 0.42, -0.42, 0.42));
        outLx = round4(clamp(pDir * 0.55, -0.75, 0.75));
        outLy = 0.0;
        outBtns = [];
        outTag = grid.handednessFlips > 0 && pivotLockSec > 0.45 ? "pos:mouse_maze_flip_hand" : "pos:mouse_maze_pivot";
      } else if (centerClearM < 1.60 && Math.abs(decision.steer) >= 0.30) {
        // Nose ray < 1.60m while steering toward an open side arc: turn cleanly in place before walking forward!
        const tDir = decision.steer >= 0 ? 1 : -1;
        outRx = round4(clamp(tDir * 0.42, -0.42, 0.42));
        outLx = round4(clamp(tDir * 0.45, -0.75, 0.75));
        outLy = 0.0;
        outBtns = [];
        outTag = "pos:mouse_maze_pivot";
      } else {
        // Wall-follow walking mode
        const stCmd = clamp(decision.steer, -1.0, 1.0);
        outRx = round4(clamp(stCmd * 0.42, -0.42, 0.42));
        outLx = round4(clamp(stCmd * 0.65, -0.75, 0.75));
        outLy = -0.95;
        sprintClock += dt;
        if (decision.clearM >= 4.0 && centerClearM >= 2.5 && !decision.waterDanger && ((sprintClock % 0.40) < 0.16)) {
          outBtns = ["cross"];
        }
        outTag = indoorGarageActive ? "pos:mouse_maze_garage_exit" : "pos:mouse_maze_follow";
      }

      // FSM v232i (#2951 P0 #1A — E338 c07..c10 Tree-Canopy Occluded Seated-Car Reverse/Gas Rescue):
      // If holding forward `outLy <= -0.5` under dense foliage with `!protagonistStandingVisible` and sustained
      // zero-progress (`>= 4.0s`) — either strict canopy occlusion (`cd4 <= 0.05 && mm < 0.60`) OR recent running
      // car without `△` exit (`__FSM_RECENT_RUNNING_CAR_NO_TRI_SEC__ > 0` + dense foliage `cd4 <= 0.45` + low flow/mm) —
      // run ONE `1.0s` K6-clean `l2=0.50` reverse + `r2=0.50` gas probe (`pos:foliage_occluded_vehicle_probe`,
      // `stage: "driving"`, strictly `r2l2=0`)! If the car responds, immediately abort `mouse_maze_escape` back to driving!
      const hasMmFol = obs.minimapDiff !== undefined && obs.minimapDiff !== null && Number.isFinite(Number(obs.minimapDiff));
      const mmFol = hasMmFol ? Number(obs.minimapDiff) : 99.0;
      const hasFlowFol = obs.flowMagMean !== undefined && obs.flowMagMean !== null && Number.isFinite(Number(obs.flowMagMean));
      const flowFol = hasFlowFol ? Number(obs.flowMagMean) : 99.0;
      const hasMotFol = (obs.motionEma !== undefined && obs.motionEma !== null && Number.isFinite(Number(obs.motionEma))) ||
        (obs.motion !== undefined && obs.motion !== null && Number.isFinite(Number(obs.motion)));
      const motFol = Number(obs.motionEma !== undefined && obs.motionEma !== null ? obs.motionEma : obs.motion) || 0.0;
      const recentRunningCarFol = (Number(globalThis.__FSM_RECENT_RUNNING_CAR_NO_TRI_SEC__) || 0.0) > 0.0;
      const strictFoliageZeroFol = Boolean(
        hasCd4Mm && cd4Mm <= 0.05 &&
        rf < 0.05 &&
        ((hasMmFol && mmFol < 0.60) || (!hasMmFol && hasMotFol && motFol < 0.50))
      );
      const recentCarFoliageZeroFol = Boolean(
        recentRunningCarFol &&
        hasCd4Mm && cd4Mm <= 0.45 &&
        rf < 0.12 &&
        (
          (hasMmFol && mmFol < 0.60) ||
          (hasFlowFol && flowFol < 0.008) ||
          (!hasMmFol && !hasFlowFol && hasMotFol && motFol < 0.50)
        )
      );
      const parkedCarVisFol = Boolean(obs.traffic && obs.traffic.parkedCarTarget && obs.traffic.parkedCarTarget.present === true);
      let doorPromptOcrMz = false;
      {
        const fldsMz = [obs.v3LiveOCRSample, obs.ocrText, obs.hudText];
        for (let fi = 0; fi < fldsMz.length; fi++) {
          const v = fldsMz[fi];
          if (!v) continue;
          const s = Array.isArray(v) ? v.join(" ") : String(v);
          const low = s.toLowerCase();
          if (
            s.indexOf("勾門鎖") >= 0 || s.indexOf("勾車鎖") >= 0 || s.indexOf("撬鎖") >= 0 ||
            s.indexOf("破窗") >= 0 || s.indexOf("複製鑰匙") >= 0 || s.indexOf("复制钥匙") >= 0 ||
            s.indexOf("撬開") >= 0 || s.indexOf("打開") >= 0 || low.indexOf("lockpick") >= 0 || low.indexOf("break window") >= 0
          ) {
            doorPromptOcrMz = true;
            break;
          }
        }
      }
      // FSM v233g (E370 c06 -> c07): When freshly boarded (`__FSM_RECENT_BOARDING_NO_EXIT_SEC__ > 0`, `<= 12s`,
      // `0` intentional `△` exit, max-1× unused) and palm fronds hide the unignited car so on-foot sticks yield
      // near-zero `mm < 0.45` & `flow < 0.012` for `>= 1.20s` with `!protagonistStandingVisible`, exit `mouse_maze`
      // immediately so `steal_and_sell_car` runs the bounded max-1× `(R)` ignition sweep + camera level probe!
      if (hasMmFol && mmFol >= 1.5 && ((hasFlowFol && flowFol >= 0.012) || (physSpdNow !== null && physSpdNow >= 0.80))) {
        palmSeatedWalkClearSec += dt;
        palmSeatedZeroMmSec = 0.0;
        if ((palmSeatedWalkClearSec + 1e-6) >= 0.60) {
          globalThis.__FSM_RECENT_BOARDING_NO_EXIT_SEC__ = 0.0;
        }
      } else {
        palmSeatedWalkClearSec = Math.max(0.0, palmSeatedWalkClearSec - dt);
        const palmZeroNow = Boolean(
          Number(globalThis.__FSM_RECENT_BOARDING_NO_EXIT_SEC__) > 0.0 &&
          !(Number(globalThis.__FSM_PALM_SEATED_IGN_PROBES_USED__) >= 1) &&
          !(Number(globalThis.__FSM_PALM_SEATED_IGN_COOLDOWN_SEC__) > 0.0) &&
          obs.protagonistStandingVisible !== true &&
          !doorPromptOcrMz &&
          !decision.waterDanger &&
          !parkedCarVisFol &&
          hasMmFol && mmFol < 0.45 &&
          (!hasFlowFol || flowFol < 0.012) &&
          (physSpdNow === null || physSpdNow < 0.30)
        );
        if (palmZeroNow) {
          palmSeatedZeroMmSec += dt;
          if ((palmSeatedZeroMmSec + 1e-6) >= 1.20) {
            return {
              ok: true,
              escaped: false,
              suspectedInVehicle: true,
              suspectedEngineOffSeated: true,
              palmOccludedSeated: true,
              reason: "palm_occluded_fresh_seated_ignition_needed",
              netDispM: Number(grid.netDispM.toFixed(2)),
              elapsed: Number(elapsed.toFixed(2)),
              handednessFlips: grid.handednessFlips,
              deadEndsMarked: grid.deadEndsMarked,
              pitchCures: pitchCures,
            };
          }
        } else {
          palmSeatedZeroMmSec = Math.max(0.0, palmSeatedZeroMmSec - dt * 1.5);
        }
      }
      const foliageZeroNow = Boolean(
        outLy <= -0.5 &&
        obs.protagonistStandingVisible !== true &&
        !parkedCarVisFol &&
        !decision.waterDanger &&
        (strictFoliageZeroFol || recentCarFoliageZeroFol)
      );
      if (foliageZeroNow) {
        foliageZeroMmSec += dt;
      } else if (obs.protagonistStandingVisible === true || (hasFlowFol && flowFol >= 0.018) || rf >= 0.25) {
        foliageZeroMmSec = 0.0;
      } else {
        foliageZeroMmSec = Math.max(0.0, foliageZeroMmSec - dt * 0.5);
      }

      if ((foliageZeroMmSec + 1e-6) >= 4.0 && foliageProbesUsed < 2 && foliageProbeCooldownSec <= 0.0 && !decision.waterDanger) {
        foliageProbesUsed++;
        foliageZeroMmSec = 0.0;
        foliageProbeCooldownSec = 6.0;
        const preProbeMm = hasMmFol ? mmFol : 99.0;
        const preProbeFlow = hasFlowFol ? flowFol : 99.0;
        let probeElapsed = 0.0;
        let probeRecovered = false;
        let probeSoftMoveSec = 0.0;
        while (probeElapsed < 1.0 && elapsed < maxDurationSec) {
          const isRevHalf = probeElapsed < 0.55;
          const probeAct = {
            lx: 0,
            ly: 0,
            rx: 0,
            ry: 0,
            r2: isRevHalf ? 0.0 : 0.50,
            l2: isRevHalf ? 0.50 : 0.0,
            buttons: [],
            stage: "driving",
            tag: "pos:foliage_occluded_vehicle_probe",
          };
          if (globalThis.__FSM_HFSM__ && typeof globalThis.__FSM_HFSM__.stamp === "function") {
            globalThis.__FSM_HFSM__.stamp(probeAct, "5c-1");
          }
          yield probeAct;
          const pObs = (ctx && ctx.obs && typeof ctx.obs === "object") ? ctx.obs : {};
          const pDt = stepDt(pObs);
          probeElapsed += pDt;
          elapsed += pDt;
          const pS1 = String(pObs.s1 || pObs.s1State || "unknown");
          const pWanted = Boolean(
            pObs.isWanted === true ||
            Number(pObs.wantedLevel) > 0 ||
            (Array.isArray(pObs.s1ActiveStates) && pObs.s1ActiveStates.indexOf("is_wanted") >= 0)
          );
          if (
            pObs.protagonistStandingVisible === true ||
            pS1 === "menu" || pS1 === "map" || pS1 === "loading" || pS1 === "cutscene" || pS1 === "in_combat" || pS1 === "in_water" ||
            pWanted
          ) {
            break;
          }
          const hasMmPr = pObs.minimapDiff !== undefined && pObs.minimapDiff !== null && Number.isFinite(Number(pObs.minimapDiff));
          const mmPr = hasMmPr ? Number(pObs.minimapDiff) : 0.0;
          const hasFlowPr = pObs.flowMagMean !== undefined && pObs.flowMagMean !== null && Number.isFinite(Number(pObs.flowMagMean));
          const flowPr = hasFlowPr ? Number(pObs.flowMagMean) : 0.0;
          const pDtTruth = (pObs.dynamicTruth && typeof pObs.dynamicTruth === "object") ? pObs.dynamicTruth : null;
          const hardSeatedOrMovingPr = Boolean(
            pS1 === "in_vehicle" ||
            (pObs.traffic && pObs.traffic.egoCarVisible === true) ||
            (pDtTruth && (pDtTruth.physSeatedInCar === true || (pDtTruth.physMoving === true && Number(pDtTruth.physSpeedMps) >= 1.2)))
          );
          const softMotionPr = Boolean(
            (hasMmPr && mmPr >= 0.80 && preProbeMm < 0.60) ||
            (hasFlowPr && flowPr >= 0.014 && preProbeFlow < 0.008)
          );
          if (softMotionPr) {
            probeSoftMoveSec += pDt;
          } else {
            probeSoftMoveSec = Math.max(0.0, probeSoftMoveSec - pDt);
          }
          const movedDuringProbe = Boolean(hardSeatedOrMovingPr || (probeSoftMoveSec + 1e-6) >= 0.12);
          if (movedDuringProbe) {
            probeRecovered = true;
            break;
          }
        }
        if (probeRecovered) {
          return {
            ok: true,
            escaped: true,
            suspectedInVehicle: true,
            foliageVehicleRecovered: true,
            reason: "foliage_occluded_vehicle_recovered",
            netDispM: Number(grid.netDispM.toFixed(2)),
            elapsed: Number(elapsed.toFixed(2)),
            handednessFlips: grid.handednessFlips,
            deadEndsMarked: grid.deadEndsMarked,
            pitchCures: pitchCures,
            foliageProbesUsed: foliageProbesUsed,
          };
        }
        if (foliageProbesUsed >= 2) {
          globalThis.__FSM_RECENT_RUNNING_CAR_NO_TRI_SEC__ = 0.0;
        }
        continue;
      }

      grid.integrateStep({
        dt: dt,
        rx: outRx,
        ly: outLy,
        egoSpeed: readFinite(obs.egoSpeed, 0.0),
        physSpeedMps: physSpdNow,
        flowMagMean: obs.flowMagMean,
        wallPinned: Boolean(wp || decision.mode === "pivot" || bfc < 1.25 || centerClearM < 1.25),
        yawRateRadPerSec: obs.flowYawRate,
      });
      lastMazeOutLy = outLy;

      yield {
        lx: outLx,
        ly: outLy,
        rx: outRx,
        ry: 0,
        r2: 0,
        l2: 0,
        buttons: outBtns,
        stage: "on_foot",
        tag: outTag,
      };
      elapsed += dt;
    }

    return {
      ok: true,
      escaped: grid.netDispM >= 6.0,
      reason: "maze_budget_complete",
      netDispM: Number(grid.netDispM.toFixed(2)),
      elapsed: Number(elapsed.toFixed(2)),
      handednessFlips: grid.handednessFlips,
      deadEndsMarked: grid.deadEndsMarked,
      pitchCures: pitchCures,
      alcoveBreakouts: alcoveBreakouts,
    };
  }

  globalThis.__FSM_MOUSE_MAZE__ = {
    CELL_UNVISITED: CELL_UNVISITED,
    CELL_VISITED: CELL_VISITED,
    CELL_DEADEND: CELL_DEADEND,
    createBreadcrumbGrid: createBreadcrumbGrid,
    chooseMazeArc: chooseMazeArc,
    createTrapTracker: createTrapTracker,
    resetTrapTracker: resetTrapTracker,
    recordPinEvent: recordPinEvent,
    updateTrapTracker: updateTrapTracker,
    extractBevGrid112: extractBevGrid112,
    isSolidGrid112Code: isSolidGrid112Code,
    raycastGrid112ArcClearM: raycastGrid112ArcClearM,
    sampleWalkedFlatArcFrac: sampleWalkedFlatArcFrac,
    detectOnFootIndoorGarage: detectOnFootIndoorGarage,
    computeGarageRampLightBias: computeGarageRampLightBias,
    hasClearSpaceBeyondThinFence: hasClearSpaceBeyondThinFence,
    canSafelyVaultFence: canSafelyVaultFence,
  };

  if (typeof registerSkill === "function") {
    registerSkill("mouse_maze_escape", mouse_maze_escape);
  }
  // FSM v235f: Pre-compile mouse_maze_escape generator bytecode at load time!
  try { mouse_maze_escape({}, { __warmupOnly: true }).next(); } catch (_) {}
})();
