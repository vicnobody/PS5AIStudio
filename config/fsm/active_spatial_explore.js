// active_spatial_explore.js — Pure-Code Active-Perception & Spatial-Memory Exploration Intent Chain (FSM v213)
// Independent intent chain (`entrySkill: "active_spatial_explore"`) leaving `main_loop` & `steal_and_sell_car` 100% intact.
//
// Core Loop per Waypoint Spot (`cfg.mode`: "on_foot" | "driving" | "mixed", `cfg.roundIndex`: 1..10):
//   1. Standing 360° + Bird's-Eye RY Scan (`L=0`, K6-clean `stage: "qte_lockpick"` allowing `rx, ry`):
//      - Verifies RY bird's-eye polarity against live `obs.bev.pitchDeg` / `camPitchEst` / `vHorPx`
//      - Sweeps 360° with bird's-eye tilt + gentle ±5° (`rx = ±0.18`) micro-parallax wobble to populate 3D voxels
//        into an ego-anchored 48×48 @ 0.5m (±12m) Local Spatial Memory Grid (`UNKNOWN / FREE / OCCUPIED / VERIFIED / CONFLICT`)
//   2. Pure-Code A* Route Planner: plans unobstructed waypoint 5–12m away (water-cliff & obstacle clearance safe)
//   3. Execute Move + Real-Time Memory Consistency Check & Conflict Correction:
//      - Continuously compares live `obs.bev` / depth / `wallPinZeroMotion` / `cmdArcBlocked` against predicted FREE cells
//      - On ANY conflict: stops/backs out immediately, corrects the grid cell(s), runs a slow/idle ±5° micro-parallax
//        scan (`L=0`, NEVER at high speed!) to refine voxel geometry, re-plans around the obstacle, and advances to a new spot!
//
// Strict Invariants: 0% r2+l2, 0 K6 masks, 0 NaN, logical dt timers (never Date.now()), live-Swift `obs.bev` first,
// non-zombie resets on menu/map/loading/cutscene.

(function () {
  const CELL_UNKNOWN = 0;
  const CELL_FREE = 1;
  const CELL_OCCUPIED = 2;
  const CELL_VERIFIED = 3;
  const CELL_CONFLICT = 4;

  const GRID_SIZE = 48;
  const CELL_M = 0.5;
  const HALF_GRID = GRID_SIZE >> 1; // 24 cells = 12.0m
  const CORRIDOR_ANGLES_RAD = [-0.63, -0.47, -0.31, -0.16, 0.0, 0.16, 0.31, 0.47, 0.63];

  function clamp(v, lo, hi) {
    return v < lo ? lo : (v > hi ? hi : v);
  }

  function round4(v) {
    return Number.isFinite(v) ? Number(v.toFixed(4)) : 0;
  }

  function readFinite(val, fallback) {
    return (val !== undefined && val !== null && Number.isFinite(Number(val)))
      ? Number(val)
      : fallback;
  }

  function readObsBevSpatial(obs) {
    if (!obs || typeof obs !== "object") return null;
    if (obs.bev && typeof obs.bev === "object") return obs.bev;
    if (obs.bev25cm && typeof obs.bev25cm === "object") return obs.bev25cm;
    return null;
  }

  function safeDt(obs) {
    const raw = obs && obs.dt !== undefined && obs.dt !== null ? Number(obs.dt) : NaN;
    if (Number.isFinite(raw) && raw > 0.001 && raw <= 0.25) return raw;
    return 1.0 / 30.0;
  }

  function makeDtTracker() {
    let lastTSec = null;
    return function stepDt(obs) {
      const hasT = obs && obs.tSec !== undefined && obs.tSec !== null && Number.isFinite(Number(obs.tSec));
      if (hasT) {
        const t = Number(obs.tSec);
        if (lastTSec !== null && t > lastTSec && (t - lastTSec) <= 0.25) {
          const d = t - lastTSec;
          lastTSec = t;
          return d;
        }
        lastTSec = t;
      }
      return safeDt(obs);
    };
  }

  function wrapAngleRad(a) {
    let x = a;
    while (x > Math.PI) x -= 2.0 * Math.PI;
    while (x < -Math.PI) x += 2.0 * Math.PI;
    return x;
  }

  function readPitchInfo(obs) {
    const bev = readObsBevSpatial(obs);
    const hasPitchDeg = Boolean(bev && bev.pitchDeg !== undefined && bev.pitchDeg !== null && Number.isFinite(Number(bev.pitchDeg)));
    const hasCamPitch = Boolean(bev && bev.camPitchEst !== undefined && bev.camPitchEst !== null && Number.isFinite(Number(bev.camPitchEst)));
    const hasVHor = Boolean(bev && bev.vHorPx !== undefined && bev.vHorPx !== null && Number.isFinite(Number(bev.vHorPx)));
    const hasTopProb = Boolean(bev && bev.topdownProb !== undefined && bev.topdownProb !== null && Number.isFinite(Number(bev.topdownProb)));
    const pitchDeg = hasPitchDeg ? Number(bev.pitchDeg) : (hasCamPitch ? Number(bev.camPitchEst) : null);
    const vHorPx = hasVHor ? Number(bev.vHorPx) : null;
    const topdownProb = hasTopProb ? Number(bev.topdownProb) : 0.0;
    const topDownActive = Boolean(
      (bev && bev.topDownActive === true) ||
      (pitchDeg !== null && pitchDeg <= -25.0) ||
      topdownProb >= 0.55
    );
    return {
      hasSignal: hasPitchDeg || hasCamPitch || hasVHor || hasTopProb,
      pitchDeg: pitchDeg,
      vHorPx: vHorPx,
      topdownProb: topdownProb,
      topDownActive: topDownActive,
    };
  }

  /**
   * Verifies `RY` bird's-eye camera polarity directly from pre-probe vs post-probe live pitch telemetry.
   * Convention (PS5 GTA VI default): `ry > 0` tilts camera UP/overhead looking down (`pitchDeg` decreases
   * toward `-70°`, `vHorPx` decreases, `topdownProb` increases). If inverted camera moves pitch the opposite way,
   * automatically returns `-1.0` so bird's-eye scanning always tilts overhead cleanly!
   */
  function verifyPitchPolarity(beforeInfo, afterInfo, probedRy) {
    const sign = probedRy >= 0 ? 1.0 : -1.0;
    if (!beforeInfo || !afterInfo) {
      return { verified: false, birdseyeSign: 1.0, deltaPitchDeg: 0.0 };
    }
    if (beforeInfo.pitchDeg !== null && afterInfo.pitchDeg !== null) {
      const dp = afterInfo.pitchDeg - beforeInfo.pitchDeg;
      if (Math.abs(dp) >= 2.0) {
        // Negative dp = steeper overhead bird's-eye look-down
        const proposedSign = dp < 0 ? sign : -sign;
        if (proposedSign < 0) {
          // #2068 Guard: PS5 GTA VI hardware proved ry>0 (+1) = bird's-eye in R1 (-63°) & R2 (-58°).
          // NEVER flip +1 -> -1 on brief spawn/dismount rebound! Require sustained rise >= +6.0° AND
          // post-probe pitchDeg >= +2.0° with topDownActive === false (genuine inverted Y-axis camera only!).
          const validFlip = (probedRy >= 0)
            ? (dp >= 6.0 && afterInfo.pitchDeg >= 2.0 && !afterInfo.topDownActive)
            : (dp <= -6.0 && beforeInfo.pitchDeg >= 2.0 && !beforeInfo.topDownActive);
          if (!validFlip) {
            return { verified: false, birdseyeSign: 1.0, deltaPitchDeg: round4(dp) };
          }
        }
        return {
          verified: true,
          birdseyeSign: proposedSign,
          deltaPitchDeg: round4(dp),
        };
      }
    }
    if (beforeInfo.vHorPx !== null && afterInfo.vHorPx !== null) {
      const dv = afterInfo.vHorPx - beforeInfo.vHorPx;
      if (Math.abs(dv) >= 8.0) {
        const proposedSignV = dv < 0 ? sign : -sign;
        if (proposedSignV < 0 && (Math.abs(dv) < 40.0 || afterInfo.topDownActive)) {
          return { verified: false, birdseyeSign: 1.0, deltaPitchDeg: 0.0 };
        }
        return {
          verified: true,
          birdseyeSign: proposedSignV,
          deltaPitchDeg: 0.0,
        };
      }
    }
    if (afterInfo.topDownActive && !beforeInfo.topDownActive) {
      return { verified: true, birdseyeSign: sign, deltaPitchDeg: -25.0 };
    }
    return { verified: false, birdseyeSign: 1.0, deltaPitchDeg: 0.0 };
  }

  /**
   * Ego-Anchored Local Spatial Memory Grid (`48×48` @ `0.5m` = `±12m`).
   * World local frame: `+Y` = initial forward, `+X` = initial right.
   */
  function createSpatialMemoryGrid() {
    const n = GRID_SIZE * GRID_SIZE;
    const cells = new Uint8Array(n);
    const hits = new Uint8Array(n);
    const clearStreak = new Uint8Array(n);
    return {
      size: GRID_SIZE,
      cellM: CELL_M,
      halfCells: HALF_GRID,
      egoX: 0.0,
      egoY: 0.0,
      worldEgoX: 0.0,
      worldEgoY: 0.0,
      distWalkedM: 0.0,
      egoYaw: 0.0,
      cells: cells,
      hits: hits,
      clearStreak: clearStreak,
      stats: {
        memSpots: 0,
        memChecked: 0,
        memConsistent: 0,
        memConflicts: 0,
        memCorrected: 0,
        memConsistencyPct: 100.0,
        parallaxScans: 0,
        ryPolarityVerified: false,
        ryBirdseyeSign: 1.0,
        pitchMinDeg: null,
        pitchMaxDeg: null,
        deadCarBailouts: 0,
      },
      worldToCell: function (wx, wy) {
        const gx = Math.floor(wx / CELL_M) + HALF_GRID;
        const gy = Math.floor(wy / CELL_M) + HALF_GRID;
        return { gx: gx, gy: gy };
      },
      cellToWorld: function (gx, gy) {
        return {
          wx: (gx - HALF_GRID + 0.5) * CELL_M,
          wy: (gy - HALF_GRID + 0.5) * CELL_M,
        };
      },
      inBounds: function (gx, gy) {
        return gx >= 0 && gx < GRID_SIZE && gy >= 0 && gy < GRID_SIZE;
      },
      getCell: function (gx, gy) {
        if (!this.inBounds(gx, gy)) return CELL_OCCUPIED;
        return this.cells[gy * GRID_SIZE + gx];
      },
      setCell: function (gx, gy, state) {
        if (!this.inBounds(gx, gy)) return;
        const idx = gy * GRID_SIZE + gx;
        this.cells[idx] = state;
        if (this.hits[idx] < 255) this.hits[idx]++;
      },
      recomputePct: function () {
        this.stats.memConsistencyPct = this.stats.memChecked > 0
          ? Number(((this.stats.memConsistent / this.stats.memChecked) * 100.0).toFixed(1))
          : 100.0;
      },
      /**
       * Shifts the grid so ego remains near center `(0, 0)` while preserving overlapping memory cells!
       */
      recenterOnEgo: function () {
        const shiftX = Math.trunc(this.egoX / CELL_M);
        const shiftY = Math.trunc(this.egoY / CELL_M);
        if (shiftX === 0 && shiftY === 0) return;
        const nextCells = new Uint8Array(GRID_SIZE * GRID_SIZE);
        const nextHits = new Uint8Array(GRID_SIZE * GRID_SIZE);
        const nextStreak = new Uint8Array(GRID_SIZE * GRID_SIZE);
        for (let gy = 0; gy < GRID_SIZE; gy++) {
          const srcY = gy + shiftY;
          if (srcY < 0 || srcY >= GRID_SIZE) continue;
          for (let gx = 0; gx < GRID_SIZE; gx++) {
            const srcX = gx + shiftX;
            if (srcX < 0 || srcX >= GRID_SIZE) continue;
            const dstIdx = gy * GRID_SIZE + gx;
            const srcIdx = srcY * GRID_SIZE + srcX;
            nextCells[dstIdx] = this.cells[srcIdx];
            nextHits[dstIdx] = this.hits[srcIdx];
            nextStreak[dstIdx] = this.clearStreak[srcIdx];
          }
        }
        this.cells = nextCells;
        this.hits = nextHits;
        this.clearStreak = nextStreak;
        this.egoX -= shiftX * CELL_M;
        this.egoY -= shiftY * CELL_M;
      },
      /**
       * Marks an obstacle cell and checks whether memory previously predicted FREE/VERIFIED there.
       */
      observeOccupied: function (wx, wy, inflateRadiusCells, checkConflict) {
        const pt = this.worldToCell(wx, wy);
        let sawConflict = false;
        const rad = Math.max(0, inflateRadiusCells || 0);
        for (let dy = -rad; dy <= rad; dy++) {
          for (let dx = -rad; dx <= rad; dx++) {
            const gx = pt.gx + dx;
            const gy = pt.gy + dy;
            if (!this.inBounds(gx, gy)) continue;
            const idx = gy * GRID_SIZE + gx;
            const prev = this.cells[idx];
            if (checkConflict && dx === 0 && dy === 0 && (prev === CELL_FREE || prev === CELL_VERIFIED)) {
              sawConflict = true;
              this.stats.memChecked++;
              this.stats.memConflicts++;
              this.cells[idx] = CELL_CONFLICT;
              // Correct immediately to OCCUPIED after recording conflict so A* blocks it cleanly!
              this.cells[idx] = CELL_OCCUPIED;
              this.stats.memCorrected++;
              this.clearStreak[idx] = 0;
            } else {
              this.cells[idx] = CELL_OCCUPIED;
              this.clearStreak[idx] = 0;
              if (this.hits[idx] < 255) this.hits[idx]++;
            }
          }
        }
        this.recomputePct();
        return sawConflict;
      },
      /**
       * Marks a free ray cell; upgrades FREE -> VERIFIED on re-confirmation, or corrects stale OCCUPIED on 3-hit opening!
       */
      observeFree: function (wx, wy, verifyConsistency) {
        const pt = this.worldToCell(wx, wy);
        if (!this.inBounds(pt.gx, pt.gy)) return false;
        const idx = pt.gy * GRID_SIZE + pt.gx;
        const prev = this.cells[idx];
        if (prev === CELL_UNKNOWN) {
          this.cells[idx] = CELL_FREE;
          this.hits[idx] = 1;
          this.clearStreak[idx] = 1;
          return false;
        }
        if (prev === CELL_FREE || prev === CELL_VERIFIED) {
          if (verifyConsistency) {
            this.stats.memChecked++;
            this.stats.memConsistent++;
          }
          if (this.hits[idx] < 255) this.hits[idx]++;
          if (this.hits[idx] >= 2) this.cells[idx] = CELL_VERIFIED;
          this.clearStreak[idx] = Math.min(255, this.clearStreak[idx] + 1);
          this.recomputePct();
          return false;
        }
        if (prev === CELL_OCCUPIED || prev === CELL_CONFLICT) {
          // Surprise opening: require >= 3 consistent clear rays before correcting OCCUPIED -> FREE
          this.clearStreak[idx] = Math.min(255, this.clearStreak[idx] + 1);
          if (this.clearStreak[idx] >= 3) {
            if (verifyConsistency) {
              this.stats.memChecked++;
              this.stats.memConflicts++;
              this.stats.memCorrected++;
            }
            this.cells[idx] = CELL_FREE;
            this.hits[idx] = 1;
            this.recomputePct();
            return true;
          }
        }
        return false;
      },
    };
  }

  /**
   * Projects live BEV 3D occupancy + 9-bin corridor depth + minimap water sectors into the Local Spatial Memory Grid.
   * Returns `{ conflict: boolean, reason: string, blockedAheadM: number, waterCliffAhead: boolean }`.
   */
  function fuseObsIntoSpatialGrid(grid, obs, opts) {
    const o = opts && typeof opts === "object" ? opts : {};
    const checkConflict = Boolean(o.checkConflict);
    const softConflictGrace = Boolean(o.softConflictGrace === true);
    const verifyFree = Boolean(o.verifyFree);
    const allowWallPin = Boolean(o.allowWallPin === true);
    const bev = readObsBevSpatial(obs);
    const pInfo = readPitchInfo(obs);
    const s1Str = String((obs && (obs.s1 || obs.s1State)) || "unknown");
    const onFootMode = (s1Str === "on_foot");
    if (pInfo.pitchDeg !== null) {
      if (grid.stats.pitchMinDeg === null || pInfo.pitchDeg < grid.stats.pitchMinDeg) {
        grid.stats.pitchMinDeg = round4(pInfo.pitchDeg);
      }
      if (grid.stats.pitchMaxDeg === null || pInfo.pitchDeg > grid.stats.pitchMaxDeg) {
        grid.stats.pitchMaxDeg = round4(pInfo.pitchDeg);
      }
    }

    // Ego cell itself is always VERIFIED when standing on dry ground
    grid.observeFree(grid.egoX, grid.egoY, false);

    const hasBfc = Boolean(bev && bev.bestFwdClearM !== undefined && bev.bestFwdClearM !== null && Number.isFinite(Number(bev.bestFwdClearM)));
    const bfcM = hasBfc ? clamp(Number(bev.bestFwdClearM), 0.0, 11.0) : null;
    const hasCmdC = Boolean(bev && bev.cmdArcClearM !== undefined && bev.cmdArcClearM !== null && Number.isFinite(Number(bev.cmdArcClearM)));
    const cmdClearM = hasCmdC ? clamp(Number(bev.cmdArcClearM), 0.0, 11.0) : null;
    const cmdBlocked = Boolean(bev && bev.cmdArcBlocked === true);
    const fsMax = readFinite(bev && bev.frontStaticMax, 0.0);
    const l5Locked = Boolean(bev && bev.l5ContactLocked === true);
    const rawWpZero = Boolean((obs && obs.wallPinZeroMotion === true) || (bev && bev.wallPinZeroMotion === true));
    const hasFl = Boolean(obs && obs.flowMagMean !== undefined && obs.flowMagMean !== null && Number.isFinite(Number(obs.flowMagMean)));
    const flMag = hasFl ? Number(obs.flowMagMean) : 0.02;
    const hasLeftC = Boolean(bev && bev.leftClearM !== undefined && bev.leftClearM !== null && Number.isFinite(Number(bev.leftClearM)));
    const hasRightC = Boolean(bev && bev.rightClearM !== undefined && bev.rightClearM !== null && Number.isFinite(Number(bev.rightClearM)));
    const leftClearM = hasLeftC ? clamp(Number(bev.leftClearM), 0.0, 10.0) : null;
    const rightClearM = hasRightC ? clamp(Number(bev.rightClearM), 0.0, 10.0) : null;

    const d9 = Array.isArray(obs && obs.corridorDepth9) && obs.corridorDepth9.length >= 9 ? obs.corridorDepth9 : null;
    const hood = Array.isArray(obs && obs.upperHoodLCR) && obs.upperHoodLCR.length >= 3 ? obs.upperHoodLCR : [0.85, 0.85, 0.85];
    const uC = readFinite(hood[1], 0.85);
    const centerDepthMax = d9
      ? Math.max(readFinite(d9[3], 0.70), readFinite(d9[4], 0.70), readFinite(d9[5], 0.70))
      : uC;
    const steepCamera = Boolean(pInfo.topDownActive || (pInfo.pitchDeg !== null && pInfo.pitchDeg <= -12.0));

    // P0 #1 (Round 1 E272 #2059): `wallPinZeroMotion` is ALWAYS true after standing L=0 scans and on 79%+ of normal
    // slow on-foot walking frames. Gate it strictly on active forward push (`allowWallPin === true`, i.e. pushedFwdSec >= 0.75s)
    // AND corroborate on foot with proximity/static occupancy or genuinely near-zero flow!
    const effWpZero = Boolean(
      allowWallPin && rawWpZero && (
        !onFootMode ||
        fsMax >= 0.35 ||
        (bfcM !== null && bfcM <= 1.75) ||
        l5Locked ||
        (hasFl && flMag < 0.0035)
      )
    );

    // P0 #2 (Round 1 E272 #2059): On foot (`s1 === "on_foot"`), GTA VI's 3rd-person over-shoulder camera places
    // Jason's own torso in `d9[3]` (0.07–0.28) and sometimes `d9[2]`, ghosting `cmdArcBlocked=true, cmdArcClearM=1.5m`
    // even in a wide-open parking lot (`frontStaticMax=0, bestFwdClearM=5.5m`)! Require corroborated obstacle on foot.
    const onFootOpenCorridor = Boolean(
      onFootMode && fsMax < 0.45 && (bfcM === null || bfcM >= 2.5) && !l5Locked && !effWpZero
    );
    const bfcSolid = Boolean(
      bfcM !== null && (
        fsMax >= 0.45 ||
        (bfcM <= 1.75 && (!onFootMode || fsMax >= 0.20 || centerDepthMax < 0.45))
      )
    );
    const onFootObstacleCorroborated = Boolean(
      !onFootMode || fsMax >= 0.45 || bfcSolid || l5Locked || effWpZero
    );

    let conflictFound = false;
    let conflictReason = "";

    // 1) Raycast 9 forward corridor rays (combining depth + corroborated BEV front clearance)
    for (let bi = 0; bi < 9; bi++) {
      const ang = grid.egoYaw + CORRIDOR_ANGLES_RAD[bi];
      const sinA = Math.sin(ang);
      const cosA = Math.cos(ang);
      let dBin = d9 ? clamp(readFinite(d9[bi], 0.70), 0.0, 1.0) : 0.70;
      // Filter 3rd-person ego-torso ghost in bin 3 (and left shoulder in bin 2) on open on-foot corridors
      if (onFootOpenCorridor && d9) {
        if (bi === 3 && dBin < 0.35) {
          const openRightCtr = Math.max(readFinite(d9[4], 0.70), readFinite(d9[5], 0.70));
          if (openRightCtr >= 0.42) dBin = openRightCtr;
        } else if (bi === 2 && dBin < 0.35) {
          const shoulderMin = Math.min(readFinite(d9[1], 0.70), readFinite(d9[4], 0.70));
          if (shoulderMin >= 0.45) dBin = shoulderMin;
        }
      }
      let rayDistM = clamp(dBin * 10.0, 0.5, 10.0);
      let hitWall = dBin < 0.35 && (!onFootOpenCorridor || bi < 2 || bi > 5);
      if (bi >= 3 && bi <= 5) {
        if (cmdBlocked && cmdClearM !== null && onFootObstacleCorroborated && cmdClearM < rayDistM) {
          rayDistM = cmdClearM;
          hitWall = true;
        }
        if (bfcSolid && bfcM !== null && bfcM < rayDistM) {
          rayDistM = bfcM;
          hitWall = true;
        }
        if (l5Locked || effWpZero) {
          rayDistM = Math.min(rayDistM, 0.75);
          hitWall = true;
        }
      }
      const freeLimit = Math.max(0.0, rayDistM - CELL_M);
      for (let r = CELL_M; r <= freeLimit && r <= 9.5; r += CELL_M) {
        const wx = grid.egoX + sinA * r;
        const wy = grid.egoY + cosA * r;
        const verifyThisRay = verifyFree && bi === 4 && r <= 3.0;
        // Surprise opening (`OCCUPIED -> FREE`) self-corrects memory cleanly inside `observeFree`
        // without triggering a false obstacle backout!
        grid.observeFree(wx, wy, verifyThisRay);
      }
      if (hitWall && rayDistM <= 6.0) {
        const obsDist = Math.max(CELL_M, rayDistM);
        const wx = grid.egoX + sinA * obsDist;
        const wy = grid.egoY + cosA * obsDist;
        const isCenterClose = (bi >= 3 && bi <= 5 && obsDist <= 2.2);
        const allowRayConflict = Boolean(checkConflict && !conflictFound && isCenterClose && onFootObstacleCorroborated && (!softConflictGrace || l5Locked));
        const hitConf = grid.observeOccupied(wx, wy, isCenterClose ? 1 : 0, allowRayConflict);
        if (hitConf && !conflictFound) {
          conflictFound = true;
          conflictReason = l5Locked ? "l5_contact_conflict" : (effWpZero ? "wall_pin_conflict" : "bev_obstacle_conflict");
        }
      }
    }

    // 2) Lateral BEV clearance rays (±70°)
    if (leftClearM !== null) {
      const angL = grid.egoYaw - 1.22;
      for (let r = CELL_M; r <= Math.min(leftClearM - CELL_M, 8.0); r += CELL_M) {
        grid.observeFree(grid.egoX + Math.sin(angL) * r, grid.egoY + Math.cos(angL) * r, false);
      }
      if (leftClearM <= 4.0) {
        grid.observeOccupied(grid.egoX + Math.sin(angL) * Math.max(CELL_M, leftClearM), grid.egoY + Math.cos(angL) * Math.max(CELL_M, leftClearM), 0, false);
      }
    }
    if (rightClearM !== null) {
      const angR = grid.egoYaw + 1.22;
      for (let r = CELL_M; r <= Math.min(rightClearM - CELL_M, 8.0); r += CELL_M) {
        grid.observeFree(grid.egoX + Math.sin(angR) * r, grid.egoY + Math.cos(angR) * r, false);
      }
      if (rightClearM <= 4.0) {
        grid.observeOccupied(grid.egoX + Math.sin(angR) * Math.max(CELL_M, rightClearM), grid.egoY + Math.cos(angR) * Math.max(CELL_M, rightClearM), 0, false);
      }
    }

    // 3) Minimap water-cliff hazard projection (excluding 1★ blue all-3 police siren flash!)
    const mg = (obs && obs.minimapGeo && typeof obs.minimapGeo === "object") ? obs.minimapGeo : null;
    const wA = mg ? readFinite(mg.waterAhead, 0.0) : 0.0;
    const wL = mg ? readFinite(mg.waterLeft, 0.0) : 0.0;
    const wR = mg ? readFinite(mg.waterRight, 0.0) : 0.0;
    const lConf = mg ? readFinite(mg.landConf, 0.0) : 0.0;
    const wf = readFinite(obs && obs.waterFrac, 0.0);
    const sirenAll3 = Boolean(wA >= 0.85 && wL >= 0.85 && wR >= 0.85 && wf < 0.08);
    const waterCliffAhead = Boolean(!sirenAll3 && lConf >= 0.30 && wA >= 0.25);
    if (!sirenAll3 && lConf >= 0.30) {
      if (wA >= 0.25) {
        const hitW = grid.observeOccupied(grid.egoX + Math.sin(grid.egoYaw) * 1.5, grid.egoY + Math.cos(grid.egoYaw) * 1.5, 1, checkConflict);
        if (hitW && !conflictFound) {
          conflictFound = true;
          conflictReason = "water_cliff_conflict";
        }
      }
      if (wL >= 0.40) {
        grid.observeOccupied(grid.egoX + Math.sin(grid.egoYaw - 1.35) * 1.5, grid.egoY + Math.cos(grid.egoYaw - 1.35) * 1.5, 1, false);
      }
      if (wR >= 0.40) {
        grid.observeOccupied(grid.egoX + Math.sin(grid.egoYaw + 1.35) * 1.5, grid.egoY + Math.cos(grid.egoYaw + 1.35) * 1.5, 1, false);
      }
    }

    // 4) Direct hard-contact conflict check (corroborated on foot; steep bird's-eye camera never mistakes ground uC for wall!)
    // During post-detour turn grace (`softConflictGrace === true`), hard safety (`l5Locked` / `waterCliffAhead`) stays immediate
    // while residual edge BEV proximity (`blockedAheadM`) gets 0.75s fresh-push grace to walk past the obstacle corner!
    const blockedAheadM = Math.min(
      (cmdBlocked && cmdClearM !== null && onFootObstacleCorroborated) ? cmdClearM : 99.0,
      (bfcSolid && bfcM !== null) ? bfcM : 99.0,
      (!steepCamera && (!onFootMode || fsMax >= 0.45) && uC < 0.28) ? 0.8 : 99.0,
      (l5Locked || effWpZero) ? 0.6 : 99.0
    );
    const softTriggerNow = Boolean(!softConflictGrace && (effWpZero || blockedAheadM <= 1.20));
    if (checkConflict && !conflictFound && (l5Locked || waterCliffAhead || softTriggerNow)) {
      const distC = Math.max(CELL_M, Math.min(blockedAheadM, 1.5));
      grid.observeOccupied(grid.egoX + Math.sin(grid.egoYaw) * distC, grid.egoY + Math.cos(grid.egoYaw) * distC, 1, false);
      grid.stats.memChecked++;
      grid.stats.memConflicts++;
      grid.stats.memCorrected++;
      grid.recomputePct();
      conflictFound = true;
      conflictReason = waterCliffAhead ? "water_cliff_conflict" : (l5Locked ? "l5_contact_conflict" : (effWpZero ? "wall_pin_conflict" : "close_wall_conflict"));
    }

    return {
      conflict: conflictFound,
      reason: conflictReason,
      blockedAheadM: blockedAheadM,
      waterCliffAhead: waterCliffAhead,
    };
  }

  /**
   * Pure-Code 8-Connected A* Route Planner on the `48×48` Spatial Memory Grid.
   * Soft-penalizes cells adjacent to `OCCUPIED` (+2.5) so paths stay centered in open corridors.
   */
  function planAStarPath(grid, startGx, startGy, goalGx, goalGy, maxExpansions) {
    if (!grid.inBounds(startGx, startGy) || !grid.inBounds(goalGx, goalGy)) return null;
    if (grid.getCell(goalGx, goalGy) === CELL_OCCUPIED || grid.getCell(goalGx, goalGy) === CELL_CONFLICT) return null;
    const total = GRID_SIZE * GRID_SIZE;
    const gScore = new Float32Array(total);
    gScore.fill(1e9);
    const fScore = new Float32Array(total);
    fScore.fill(1e9);
    const cameFrom = new Int32Array(total);
    cameFrom.fill(-1);
    const closed = new Uint8Array(total);
    const inOpen = new Uint8Array(total);

    const startIdx = startGy * GRID_SIZE + startGx;
    const goalIdx = goalGy * GRID_SIZE + goalGx;
    gScore[startIdx] = 0;
    fScore[startIdx] = Math.hypot(goalGx - startGx, goalGy - startGy);
    const openList = [startIdx];
    inOpen[startIdx] = 1;

    const DIRS = [
      [0, 1, 1.0], [1, 0, 1.0], [0, -1, 1.0], [-1, 0, 1.0],
      [1, 1, 1.414], [1, -1, 1.414], [-1, 1, 1.414], [-1, -1, 1.414],
    ];
    const budget = Math.max(100, Number(maxExpansions) || 1200);
    let expanded = 0;

    while (openList.length > 0 && expanded < budget) {
      let bestPos = 0;
      let bestF = fScore[openList[0]];
      for (let i = 1; i < openList.length; i++) {
        const fi = fScore[openList[i]];
        if (fi < bestF) {
          bestF = fi;
          bestPos = i;
        }
      }
      const curIdx = openList[bestPos];
      openList[bestPos] = openList[openList.length - 1];
      openList.pop();
      inOpen[curIdx] = 0;
      if (curIdx === goalIdx) {
        const path = [];
        let c = curIdx;
        while (c !== -1) {
          path.push({ gx: c % GRID_SIZE, gy: Math.floor(c / GRID_SIZE) });
          c = cameFrom[c];
        }
        path.reverse();
        return path;
      }
      closed[curIdx] = 1;
      expanded++;
      const cx = curIdx % GRID_SIZE;
      const cy = Math.floor(curIdx / GRID_SIZE);

      for (let d = 0; d < DIRS.length; d++) {
        const nx = cx + DIRS[d][0];
        const ny = cy + DIRS[d][1];
        if (!grid.inBounds(nx, ny)) continue;
        const nIdx = ny * GRID_SIZE + nx;
        if (closed[nIdx]) continue;
        const cellVal = grid.cells[nIdx];
        if (cellVal === CELL_OCCUPIED || cellVal === CELL_CONFLICT) continue;

        // Soft obstacle clearance margin (+2.5 if touching any OCCUPIED neighbor)
        let clearancePen = cellVal === CELL_UNKNOWN ? 0.8 : 0.0;
        for (let oy = -1; oy <= 1; oy++) {
          for (let ox = -1; ox <= 1; ox++) {
            if (ox === 0 && oy === 0) continue;
            const ax = nx + ox;
            const ay = ny + oy;
            if (grid.inBounds(ax, ay) && grid.cells[ay * GRID_SIZE + ax] === CELL_OCCUPIED) {
              clearancePen += 2.5;
              oy = 2;
              break;
            }
          }
        }
        const tentG = gScore[curIdx] + DIRS[d][2] + clearancePen;
        if (tentG < gScore[nIdx]) {
          cameFrom[nIdx] = curIdx;
          gScore[nIdx] = tentG;
          fScore[nIdx] = tentG + Math.hypot(goalGx - nx, goalGy - ny);
          if (!inOpen[nIdx]) {
            openList.push(nIdx);
            inOpen[nIdx] = 1;
          }
        }
      }
    }
    return null;
  }

  /**
   * Selects the highest-value unobstructed exploration waypoint `5–11m` away and returns an A* path.
   */
  function pickExplorationWaypointAndPath(grid, obs, preferredYawRad) {
    const start = grid.worldToCell(grid.egoX, grid.egoY);
    const mg = (obs && obs.minimapGeo && typeof obs.minimapGeo === "object") ? obs.minimapGeo : null;
    const lConf = mg ? readFinite(mg.landConf, 0.0) : 0.0;
    const landBearing = mg ? clamp(readFinite(mg.landBearing, 0.0), -1.0, 1.0) : 0.0;
    const hasWaterNear = Boolean(mg && lConf >= 0.30 && (readFinite(mg.waterAhead, 0) + readFinite(mg.waterLeft, 0) + readFinite(mg.waterRight, 0)) >= 0.25);

    const candidates = [];
    for (let gy = 2; gy < GRID_SIZE - 2; gy += 2) {
      for (let gx = 2; gx < GRID_SIZE - 2; gx += 2) {
        const val = grid.getCell(gx, gy);
        if (val !== CELL_FREE && val !== CELL_VERIFIED) continue;
        const w = grid.cellToWorld(gx, gy);
        const distM = Math.hypot(w.wx - grid.egoX, w.wy - grid.egoY);
        if (distM < 5.0 || distM > 11.2) continue;

        // Must have >= 1.0m clearance around goal cell
        let nearOcc = false;
        let unknownNeighbors = 0;
        for (let oy = -2; oy <= 2; oy++) {
          for (let ox = -2; ox <= 2; ox++) {
            const nv = grid.getCell(gx + ox, gy + oy);
            if (Math.abs(ox) <= 1 && Math.abs(oy) <= 1 && (nv === CELL_OCCUPIED || nv === CELL_CONFLICT)) {
              nearOcc = true;
            }
            if (nv === CELL_UNKNOWN) unknownNeighbors++;
          }
        }
        if (nearOcc) continue;

        const targetYaw = Math.atan2(w.wx - grid.egoX, w.wy - grid.egoY);
        const prefDiff = Math.abs(wrapAngleRad(targetYaw - preferredYawRad));
        let score = 2.0 * Math.min(distM, 9.5) + 0.35 * unknownNeighbors - 1.2 * prefDiff;
        if (val === CELL_FREE) score += 1.5; // prefer fresh frontier over already-revisited cells
        // FSM v225 (#2265): BEV V3.7 `walkedFlat` (`enc == 48`) anti-backtrack preference!
        const mzHelpersWp = globalThis.__FSM_MOUSE_MAZE__;
        const bevWp = readObsBevSpatial(obs);
        if (mzHelpersWp && typeof mzHelpersWp.extractBevGrid112 === "function" && bevWp) {
          const g112Wp = mzHelpersWp.extractBevGrid112(bevWp);
          if (g112Wp) {
            const relYawWp = wrapAngleRad(targetYaw - grid.egoYaw);
            if (Math.abs(relYawWp) <= 1.35) {
              const wfWp = mzHelpersWp.sampleWalkedFlatArcFrac(g112Wp, relYawWp, Math.min(distM, 10.0));
              score -= 4.5 * wfWp;
              if (wfWp < 0.10) score += 1.8;
            }
          }
        }
        if (hasWaterNear) {
          const relYaw = wrapAngleRad(targetYaw - grid.egoYaw);
          const inlandYaw = landBearing * 1.35;
          score -= 2.5 * Math.abs(wrapAngleRad(relYaw - inlandYaw));
        }
        candidates.push({ gx: gx, gy: gy, wx: w.wx, wy: w.wy, distM: distM, score: score });
      }
    }
    candidates.sort(function (a, b) { return b.score - a.score; });

    for (let i = 0; i < Math.min(candidates.length, 6); i++) {
      const cand = candidates[i];
      const path = planAStarPath(grid, start.gx, start.gy, cand.gx, cand.gy, 900);
      if (path && path.length >= 2) {
        return { goal: cand, path: path };
      }
    }

    // Fallback: pick deepest clear direction `6.0m` away along preferred heading
    const d9 = Array.isArray(obs && obs.corridorDepth9) && obs.corridorDepth9.length >= 9 ? obs.corridorDepth9 : null;
    let bestAng = preferredYawRad;
    if (d9) {
      let bestD = -1.0;
      for (let bi = 0; bi < 9; bi++) {
        const dv = readFinite(d9[bi], 0.5);
        if (dv > bestD) { bestD = dv; bestAng = grid.egoYaw + CORRIDOR_ANGLES_RAD[bi]; }
      }
    }
    const fbWx = clamp(grid.egoX + Math.sin(bestAng) * 6.0, -10.5, 10.5);
    const fbWy = clamp(grid.egoY + Math.cos(bestAng) * 6.0, -10.5, 10.5);
    const fbCell = grid.worldToCell(fbWx, fbWy);
    return {
      goal: { gx: fbCell.gx, gy: fbCell.gy, wx: fbWx, wy: fbWy, distM: 6.0, score: 0 },
      path: [start, fbCell],
    };
  }

  function publishSpatialStats(grid, mode, roundIndex, phaseName) {
    globalThis.__FSM_SPATIAL_MEMORY_STATS__ = Object.assign({}, grid.stats, {
      mode: mode,
      roundIndex: roundIndex,
      phase: phaseName,
      egoX: round4(grid.worldEgoX),
      egoY: round4(grid.worldEgoY),
      distWalkedM: round4(grid.distWalkedM),
      egoYawDeg: round4(grid.egoYaw * 180.0 / Math.PI),
    });
  }

  function formatSpatialTag(baseTag, stats) {
    const st = stats || {};
    return String(baseTag || "pos:spatial_explore") +
      "|memSpots=" + (Number(st.memSpots) || 0) +
      ",memChecked=" + (Number(st.memChecked) || 0) +
      ",memConsistent=" + (Number(st.memConsistent) || 0) +
      ",memConflicts=" + (Number(st.memConflicts) || 0) +
      ",memCorrected=" + (Number(st.memCorrected) || 0) +
      ",memConsistencyPct=" + (Number.isFinite(Number(st.memConsistencyPct)) ? Number(st.memConsistencyPct).toFixed(1) : "100.0");
  }

  function hasPassengerWatchOcr(obs) {
    const sample = obs && Array.isArray(obs.v3LiveOCRSample) ? obs.v3LiveOCRSample : null;
    if (!sample || sample.length === 0) return false;
    for (let i = 0; i < sample.length; i++) {
      const tok = String(sample[i] || "");
      if (tok.indexOf("觀看") >= 0) return true;
    }
    return false;
  }

  /**
   * Evaluates whether a driving exploration slice was trapped in a dead-engine,
   * stuck passenger-seat (`觀看`/`R3`), or motionless vehicle (ignoring hallucinated `egoSpeed`!).
   */
  function evaluateDeadVehicleSlice(m) {
    if (!m || typeof m !== "object") return { dead: false, reason: "" };
    if (m.deadAudioEngineSec >= 8.0) {
      return { dead: true, reason: "dead_audio_engine" };
    }
    if ((m.switchSeatSec >= 0.40 && m.watchAfterSwitchSec >= 2.0) || (m.watchOcrSec >= 6.0 && m.motionlessSec >= 5.0)) {
      return { dead: true, reason: "passenger_seat_watch_trapped" };
    }
    if (m.motionlessSec >= 10.0) {
      return { dead: true, reason: "motionless_car_stall" };
    }
    if (m.sliceFinished && m.sliceSec >= 6.0 && m.flowCount >= 10 && m.rfdCount >= 10) {
      if (m.meanFlow < 0.0070 && m.meanRfd < 3.0) {
        return { dead: true, reason: "zero_progress_slice" };
      }
      if (m.audioCount >= 10 && m.meanEngineRpm < 0.25 && m.meanRmsDb < -40.0 && m.meanFlow < 0.0085 && m.meanRfd < 4.0) {
        return { dead: true, reason: "dead_audio_engine_slice" };
      }
    }
    return { dead: false, reason: "" };
  }

  function resolveDrivingSliceSec(mode, cfgVal) {
    const defSec = (mode === "driving") ? 25.0 : 15.0;
    return clamp(readFinite(cfgVal, defSec), 6.0, 90.0);
  }

  const EXPLICIT_DRIVE_BAILOUT_REASONS = {
    own_car_or_nonsedan_bailout: true,
    bicycle_dismount_bailout: true,
    boat_minimap_abandoned: true,
    abandoned_watercraft: true,
    vehicle_wedged_abandoned: true,
    overturned_car_escaped: true,
    anti_theft_trap_escaped: true,
  };

  /**
   * FSM v220 (#2136/#2137): Classifies whether a finished `opt_a_toggle_shield` slice returned
   * an explicit vehicle bailout (`own_car_or_nonsedan_bailout` / `ownCarProtected` / wedged / boat / bicycle /
   * overturned / anti-theft) OR hit `>= 2` consecutive sub-3s early exits while still seated `in_vehicle`.
   * Prevents the E283 279s Red-SUV `2.45s` `spot_sync` loop & fake `memSpots` inflation!
   */
  function classifyDrivingSliceBailout(drvRes, sliceSec, requestedSliceDur, stillInVehicle, prevEarlyExits) {
    const res = drvRes && typeof drvRes === "object" ? drvRes : {};
    const reason = String(res.reason || "");
    if (EXPLICIT_DRIVE_BAILOUT_REASONS[reason] === true || res.ownCarProtected === true) {
      return {
        bailout: true,
        skipSpotIncrement: true,
        nextEarlyExits: 0,
        reason: reason || "own_car_or_nonsedan_bailout",
      };
    }
    const isInterrupt = Boolean(
      reason.indexOf("state_changed:") === 0 ||
      reason.indexOf("interrupt_") === 0 ||
      reason.indexOf("survival_") === 0
    );
    const sSec = readFinite(sliceSec, 0.0);
    const reqSec = readFinite(requestedSliceDur, 25.0);
    if (isInterrupt) {
      return {
        bailout: false,
        skipSpotIncrement: sSec < 3.0,
        nextEarlyExits: 0,
        reason: reason,
      };
    }
    if (stillInVehicle && reqSec >= 3.0 && sSec < 3.0) {
      const nextE = (Number(prevEarlyExits) || 0) + 1;
      if (nextE >= 2) {
        return {
          bailout: true,
          skipSpotIncrement: true,
          nextEarlyExits: 0,
          reason: "repeated_early_drive_exit:" + (reason || "short_slice"),
        };
      }
      return {
        bailout: false,
        skipSpotIncrement: true,
        nextEarlyExits: nextE,
        reason: "early_drive_exit_1",
      };
    }
    return {
      bailout: false,
      skipSpotIncrement: false,
      nextEarlyExits: 0,
      reason: "",
    };
  }

  /**
   * Independent Active-Perception & Spatial-Memory Exploration Skill (`active_spatial_explore`).
   * Modes: `"on_foot"` | `"driving"` | `"mixed"`.
   */
  function* active_spatial_explore(ctx, cfg) {
    const c = cfg && typeof cfg === "object" ? cfg : {};
    const stepDt = makeDtTracker();
    const mode = (c.mode === "on_foot" || c.mode === "driving" || c.mode === "mixed") ? c.mode : "mixed";
    const roundIndex = clamp(Math.round(readFinite(c.roundIndex, 1)), 1, 10);
    const maxDurationSec = readFinite(c.maxDurationSec, Infinity);
    const maxSpots = Math.max(1, readFinite(c.maxSpots, Infinity));
    const walkSpeedMps = clamp(readFinite(c.walkSpeedMps, 2.8), 1.0, 5.0);
    const yawRateScaleRad = clamp(readFinite(c.yawRateScaleRad, 2.2), 0.8, 4.5);
    const spotMoveMaxSec = clamp(readFinite(c.spotMoveMaxSec, 7.5), 2.0, 15.0);
    const drivingSliceSec = resolveDrivingSliceSec(mode, c.drivingSliceSec);

    const grid = createSpatialMemoryGrid();
    let elapsed = 0.0;
    let spotIdx = 0;
    let drivingPhaseCounter = 0;
    let consecutiveEarlyDriveExits = 0;
    let ryPolarityProbed = false;
    let ryBirdseyeSign = 1.0;

    function resetNonZombieOnInterrupt() {
      grid.egoX = 0.0;
      grid.egoY = 0.0;
      grid.egoYaw = 0.0;
      consecutiveEarlyDriveExits = 0;
      publishSpatialStats(grid, mode, roundIndex, "reset");
    }

    function* runSpotTelemetrySync(durSec) {
      // Frozen >= 1.15s spot-sync checkpoint so 1 Hz epoch_scoreboard_runner.py polling ALWAYS captures updated mem* stats!
      const syncDur = clamp(readFinite(durSec, 1.15), 0.20, 2.0);
      const frozenSyncTag = formatSpatialTag("pos:spatial_spot_sync", grid.stats);
      let st = 0.0;
      while (st < syncDur && elapsed < maxDurationSec) {
        const s1Sy = String((ctx.obs && (ctx.obs.s1 || ctx.obs.s1State)) || "unknown");
        if (s1Sy === "menu" || s1Sy === "map" || s1Sy === "loading" || s1Sy === "cutscene") {
          resetNonZombieOnInterrupt();
          break;
        }
        yield {
          lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0,
          buttons: [],
          stage: "qte_lockpick",
          tag: frozenSyncTag,
        };
        const dt = stepDt(ctx.obs);
        st += dt;
        elapsed += dt;
      }
    }

    function* ensureOnFootDismount(dismountOpts) {
      // P1 #2 (#2051) + v216 (#2082): Guarantee vehicle is stopped & exited (`s1 !== "in_vehicle"`).
      // When `skipBrakeIfStationary` is true (dead/parked car bailout where neural `egoSpeed` can falsely read 0.20..0.37),
      // skip braking if live flow/frameDiff prove the vehicle is already physically stationary!
      const dOpts = dismountOpts && typeof dismountOpts === "object" ? dismountOpts : {};
      for (let attempt = 0; attempt < 2 && elapsed < maxDurationSec && ctx.obs && ctx.obs.s1 === "in_vehicle"; attempt++) {
        const o0 = ctx.obs || {};
        const hasFl0 = o0.flowMagMean !== undefined && o0.flowMagMean !== null && Number.isFinite(Number(o0.flowMagMean));
        const hasRfd0 = o0.rawFrameDiff !== undefined && o0.rawFrameDiff !== null && Number.isFinite(Number(o0.rawFrameDiff));
        const physStationary = Boolean(
          dOpts.skipBrakeIfStationary === true &&
          (!hasFl0 || Number(o0.flowMagMean) < 0.0070) &&
          (!hasRfd0 || Number(o0.rawFrameDiff) < 3.5)
        );
        if (!physStationary) {
          let brkT = 0.0;
          const brkTag = formatSpatialTag("pos:spatial_dismount_brake", grid.stats);
          while (brkT < 1.20 && elapsed < maxDurationSec && ctx.obs && ctx.obs.s1 === "in_vehicle" && readFinite(ctx.obs.egoSpeed, 0.0) >= 0.08) {
            yield { lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0.65, buttons: [], stage: "driving", tag: brkTag };
            const dt = stepDt(ctx.obs);
            brkT += dt;
            elapsed += dt;
          }
        }
        if (!ctx.obs || ctx.obs.s1 !== "in_vehicle" || elapsed >= maxDurationSec) break;
        let triT = 0.0;
        const triTag = formatSpatialTag("pos:spatial_dismount_tri", grid.stats);
        while (triT < 0.25 && elapsed < maxDurationSec && ctx.obs && ctx.obs.s1 === "in_vehicle") {
          yield { lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0, buttons: ["triangle"], stage: "door_prompt_triangle", tag: triTag };
          const dt = stepDt(ctx.obs);
          triT += dt;
          elapsed += dt;
        }
        // Wait up to 2.2s for GTA VI's ~1.5s door-exit animation to flip s1 !== "in_vehicle"
        let waitT = 0.0;
        const waitTag = formatSpatialTag("pos:spatial_dismount_wait", grid.stats);
        while (waitT < 2.20 && elapsed < maxDurationSec && ctx.obs && ctx.obs.s1 === "in_vehicle") {
          yield { lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0, buttons: [], stage: "on_foot", tag: waitTag };
          const dt = stepDt(ctx.obs);
          waitT += dt;
          elapsed += dt;
        }
      }
    }

    function* runDeadCarWalkaway(walkawaySec) {
      // v216 (#2082): After abandoning a dead-engine / passenger-seat-trapped vehicle, walk cleanly away for 4.0s
      // (K6-clean `stage: "on_foot"`, water-cliff safe & obstacle-avoiding) so we steal a FRESH car!
      const dur = clamp(readFinite(walkawaySec, 4.0), 1.0, 8.0);
      const turnDirInit = ((grid.stats.deadCarBailouts + spotIdx) % 2 === 0) ? 1.0 : -1.0;
      const frozenWalkawayTag = formatSpatialTag("pos:spatial_dead_car_walkaway", grid.stats);
      let wt = 0.0;
      while (wt < dur && elapsed < maxDurationSec) {
        const oW = ctx.obs || {};
        const s1W = String(oW.s1 || oW.s1State || "unknown");
        if (s1W === "menu" || s1W === "map" || s1W === "loading" || s1W === "cutscene" || isSurvivalInterruptNow(oW)) {
          resetNonZombieOnInterrupt();
          return;
        }
        if (s1W === "in_vehicle") break;
        const C_geoW = globalThis.__FSM_DRIVING_CORE__;
        const geoW = (C_geoW && typeof C_geoW.readMinimapGeoShield === "function") ? C_geoW.readMinimapGeoShield(oW) : null;
        const waterDangerW = Boolean(geoW && (geoW.cliffActive || geoW.waterAhead >= 0.25));
        const bevW = readObsBevSpatial(oW);
        const bfcW = readFinite(bevW && bevW.bestFwdClearM, 5.0);
        const fsW = readFinite(bevW && bevW.frontStaticMax, 0.0);
        const steerW = readFinite(bevW && bevW.bestArcSteer, 0.0);
        const blockedW = Boolean(fsW >= 0.45 && bfcW <= 1.75);
        const steerSignW = waterDangerW
          ? geoW.safeSign
          : (Math.abs(steerW) >= 0.15 ? (steerW > 0 ? 1.0 : -1.0) : turnDirInit);
        const lyW = (waterDangerW || blockedW) ? 0.0 : -0.90;
        const lxW = (waterDangerW || blockedW)
          ? round4(steerSignW * 0.65)
          : (wt < 1.0 ? round4(steerSignW * 0.35) : round4(clamp(steerW * 0.55, -0.60, 0.60)));
        const rxW = (waterDangerW || blockedW)
          ? round4(clamp(steerSignW * 0.42, -0.42, 0.42))
          : (wt < 1.0 ? round4(clamp(steerSignW * 0.38, -0.42, 0.42)) : round4(clamp(steerW * 0.30, -0.42, 0.42)));
        yield {
          lx: lxW,
          ly: lyW,
          rx: rxW,
          ry: 0, r2: 0, l2: 0,
          buttons: (!waterDangerW && !blockedW && wt >= 1.0 && ((wt % 0.40) < 0.16)) ? ["cross"] : [],
          stage: "on_foot",
          tag: frozenWalkawayTag,
        };
        const dt = stepDt(ctx.obs);
        wt += dt;
        elapsed += dt;
      }
    }

    function isSurvivalInterruptNow(oChk) {
      const S_chk = globalThis.__FSM_SURVIVAL_SF__;
      if (!S_chk) return false;
      return Boolean(
        (typeof S_chk.isInWaterNow === "function" && S_chk.isInWaterNow(oChk, ctx)) ||
        (typeof S_chk.isWantedNow === "function" && S_chk.isWantedNow(oChk, ctx))
      );
    }

    function* runStandingMicroParallax(durSec, tag) {
      grid.stats.parallaxScans++;
      const totalDur = clamp(readFinite(durSec, 0.80), 0.20, 2.0);
      const halfDur = totalDur * 0.5;
      const frozenParTag = formatSpatialTag(tag || "pos:spatial_micro_parallax", grid.stats);
      let t = 0.0;
      while (t < totalDur && elapsed < maxDurationSec) {
        const obsP = ctx.obs || {};
        const s1P = String(obsP.s1 || obsP.s1State || "unknown");
        if (s1P === "menu" || s1P === "map" || s1P === "loading" || s1P === "cutscene" || isSurvivalInterruptNow(obsP)) {
          resetNonZombieOnInterrupt();
          break;
        }
        // v219 (#2114): Strict highSpeedVeto guard on in-vehicle idle parallax transitions!
        if (s1P === "in_vehicle" && readFinite(obsP.egoSpeed, 0.0) >= 0.10) {
          break;
        }
        const rxCmd = t < halfDur ? 0.18 : -0.18;
        yield {
          lx: 0, ly: 0, rx: rxCmd, ry: 0, r2: 0, l2: 0,
          buttons: [],
          stage: "qte_lockpick",
          tag: frozenParTag,
        };
        const dt = stepDt(ctx.obs);
        const fy = readFinite(obsP.flowYawRate, NaN);
        grid.egoYaw = wrapAngleRad(grid.egoYaw + (Number.isFinite(fy) ? fy * dt : rxCmd * yawRateScaleRad * dt));
        fuseObsIntoSpatialGrid(grid, ctx.obs || obsP, { checkConflict: false, verifyFree: false });
        t += dt;
        elapsed += dt;
      }
      publishSpatialStats(grid, mode, roundIndex, "parallax");
    }

    function* runStanding360AndBirdseyeScan() {
      const scanDir = ((roundIndex + spotIdx) % 2 === 0) ? 1.0 : -1.0;
      const frozenScanTag = formatSpatialTag("pos:spatial_scan_360_ry", grid.stats);
      const s1Entry = String((ctx.obs && (ctx.obs.s1 || ctx.obs.s1State)) || "unknown");
      if (s1Entry === "menu" || s1Entry === "map" || s1Entry === "loading" || s1Entry === "cutscene" || isSurvivalInterruptNow(ctx.obs)) {
        resetNonZombieOnInterrupt();
        return;
      }
      const probeStartPitch = readPitchInfo(ctx.obs || {});

      // Step 1a (P1 #3 #2059): Verify RY bird's-eye polarity once cleanly on `on_foot` (`0.75s` @ `ry=+0.70`,
      // breaking early once `pt >= 0.35s && |dp| >= 4.0°` so slow camera ramp-up never leaves `ryPolarityVerified=false`!).
      if (!ryPolarityProbed && s1Entry === "on_foot") {
        const frozenProbeTag = formatSpatialTag("pos:spatial_ry_polarity_probe", grid.stats);
        let pt = 0.0;
        let lastPol = { verified: false, birdseyeSign: 1.0, deltaPitchDeg: 0.0 };
        while (pt < 0.78 && elapsed < maxDurationSec) {
          const s1Pr = String((ctx.obs && (ctx.obs.s1 || ctx.obs.s1State)) || "unknown");
          if (s1Pr === "menu" || s1Pr === "map" || s1Pr === "loading" || s1Pr === "cutscene" || isSurvivalInterruptNow(ctx.obs)) {
            resetNonZombieOnInterrupt();
            return;
          }
          yield {
            lx: 0, ly: 0, rx: 0, ry: 0.70, r2: 0, l2: 0,
            buttons: [],
            stage: "qte_lockpick",
            tag: frozenProbeTag,
          };
          const dt = stepDt(ctx.obs);
          fuseObsIntoSpatialGrid(grid, ctx.obs || {}, { checkConflict: false, verifyFree: false, allowWallPin: false });
          pt += dt;
          elapsed += dt;
          if (pt >= 0.35) {
            const curPol = verifyPitchPolarity(probeStartPitch, readPitchInfo(ctx.obs || {}), 0.70);
            // Only early-exit when confirming default +1 bird's-eye sign; a -1 flip MUST sustain the full 0.78s probe (#2068)!
            if (curPol.verified && curPol.birdseyeSign > 0 && Math.abs(curPol.deltaPitchDeg) >= 4.0) {
              lastPol = curPol;
              break;
            }
          }
        }
        const postPitch = readPitchInfo(ctx.obs || {});
        const pol = (lastPol.verified && lastPol.birdseyeSign > 0)
          ? lastPol
          : verifyPitchPolarity(probeStartPitch, postPitch, 0.70);
        ryPolarityProbed = true;
        ryBirdseyeSign = pol.birdseyeSign;
        grid.stats.ryPolarityVerified = pol.verified;
        grid.stats.ryBirdseyeSign = ryBirdseyeSign;
      }

      // Step 1b: Tilt into bird's-eye view (`topDownActive || pitchDeg <= -25°`, capped at 0.85s)
      let tiltT = 0.0;
      const preTiltPitch = readPitchInfo(ctx.obs || {});
      while (tiltT < 0.85 && elapsed < maxDurationSec) {
        const oT = ctx.obs || {};
        const s1T = String(oT.s1 || oT.s1State || "unknown");
        if (s1T === "menu" || s1T === "map" || s1T === "loading" || s1T === "cutscene" || isSurvivalInterruptNow(oT)) {
          resetNonZombieOnInterrupt();
          return;
        }
        const piT = readPitchInfo(oT);
        if (piT.topDownActive) break;
        // #2068 Sky-Stare Self-Heal: if inverted sign ever pushes pitch skyward (>= +8°), revert immediately to +1.0!
        if (ryBirdseyeSign < 0 && piT.pitchDeg !== null && piT.pitchDeg >= 8.0 && !piT.topDownActive) {
          ryBirdseyeSign = 1.0;
          grid.stats.ryBirdseyeSign = 1.0;
        }
        yield {
          lx: 0, ly: 0, rx: 0, ry: round4(ryBirdseyeSign * 0.65), r2: 0, l2: 0,
          buttons: [],
          stage: "qte_lockpick",
          tag: frozenScanTag,
        };
        const dt = stepDt(ctx.obs);
        fuseObsIntoSpatialGrid(grid, ctx.obs || oT, { checkConflict: false, verifyFree: false, allowWallPin: false });
        tiltT += dt;
        elapsed += dt;
      }
      // Cross-verify RY polarity using Step 1b full tilt delta if Step 1a was still ramping up (confirm +1 only, never noise-flip to -1)
      if (!grid.stats.ryPolarityVerified) {
        const postTiltPol = verifyPitchPolarity(probeStartPitch.hasSignal ? probeStartPitch : preTiltPitch, readPitchInfo(ctx.obs || {}), ryBirdseyeSign * 0.65);
        if (postTiltPol.verified && postTiltPol.birdseyeSign > 0) {
          ryBirdseyeSign = postTiltPol.birdseyeSign;
          grid.stats.ryPolarityVerified = true;
          grid.stats.ryBirdseyeSign = ryBirdseyeSign;
        }
      }

      // Step 1c: Smooth 360° yaw scan (4 quadrants × ~0.72s sweep + 0.44s ±5° micro-parallax wobble per quadrant!)
      for (let q = 0; q < 4 && elapsed < maxDurationSec; q++) {
        let swT = 0.0;
        while (swT < 0.72 && elapsed < maxDurationSec) {
          const oS = ctx.obs || {};
          const s1S = String(oS.s1 || oS.s1State || "unknown");
          if (s1S === "menu" || s1S === "map" || s1S === "loading" || s1S === "cutscene" || isSurvivalInterruptNow(oS)) {
            resetNonZombieOnInterrupt();
            return;
          }
          const rxSweep = round4(scanDir * 0.58);
          yield {
            lx: 0, ly: 0, rx: rxSweep, ry: 0, r2: 0, l2: 0,
            buttons: [],
            stage: "qte_lockpick",
            tag: frozenScanTag,
          };
          const dt = stepDt(ctx.obs);
          const fyS = readFinite(oS.flowYawRate, NaN);
          grid.egoYaw = wrapAngleRad(grid.egoYaw + (Number.isFinite(fyS) ? fyS * dt : rxSweep * yawRateScaleRad * dt));
          fuseObsIntoSpatialGrid(grid, ctx.obs || oS, { checkConflict: false, verifyFree: false, allowWallPin: false });
          swT += dt;
          elapsed += dt;
        }
        yield* runStandingMicroParallax(0.44, "pos:spatial_micro_parallax");
      }

      // Step 1d (P1 #3 #2059): Fully re-level camera back to walking horizon (`pitchDeg >= -12°`, up to `1.85s` @ `ry = -sign * 0.68`)
      let lvlT = 0.0;
      const preLvlPitch = readPitchInfo(ctx.obs || {});
      while (lvlT < 1.85 && elapsed < maxDurationSec) {
        const oL = ctx.obs || {};
        const s1L = String(oL.s1 || oL.s1State || "unknown");
        if (s1L === "menu" || s1L === "map" || s1L === "loading" || s1L === "cutscene" || isSurvivalInterruptNow(oL)) {
          resetNonZombieOnInterrupt();
          return;
        }
        const piL = readPitchInfo(oL);
        if (piL.pitchDeg !== null && piL.pitchDeg >= -12.0 && !piL.topDownActive) break;
        yield {
          lx: 0, ly: 0, rx: 0, ry: round4(-ryBirdseyeSign * 0.68), r2: 0, l2: 0,
          buttons: [],
          stage: "qte_lockpick",
          tag: frozenScanTag,
        };
        const dt = stepDt(ctx.obs);
        fuseObsIntoSpatialGrid(grid, ctx.obs || oL, { checkConflict: false, verifyFree: false, allowWallPin: false });
        lvlT += dt;
        elapsed += dt;
      }
      if (!grid.stats.ryPolarityVerified && lvlT >= 0.20) {
        const postLvlPol = verifyPitchPolarity(preLvlPitch, readPitchInfo(ctx.obs || {}), -ryBirdseyeSign * 0.68);
        if (postLvlPol.verified && postLvlPol.birdseyeSign > 0) {
          ryBirdseyeSign = postLvlPol.birdseyeSign;
          grid.stats.ryPolarityVerified = true;
          grid.stats.ryBirdseyeSign = ryBirdseyeSign;
        }
      }
      publishSpatialStats(grid, mode, roundIndex, "scan_complete");
    }

    function* runOnFootSpotMove() {
      const prefYaw = wrapAngleRad(((roundIndex * 0.618 + spotIdx * 0.785) % (2.0 * Math.PI)) - Math.PI);
      let plan = pickExplorationWaypointAndPath(grid, ctx.obs || {}, prefYaw);
      let pathStepIdx = 1;
      let moveSec = 0.0;
      let pushedFwdSec = 0.0;
      let lowFlowSec = 0.0;
      let indoorGarageSpotSec = 0.0;
      let postDetourGraceSec = 0.0;
      let conflictsInSpot = 0;
      let frozenWalkTag = formatSpatialTag("pos:spatial_walk_exec", grid.stats);

      while (moveSec < spotMoveMaxSec && elapsed < maxDurationSec) {
        const obsM = ctx.obs || {};
        const s1M = String(obsM.s1 || obsM.s1State || "unknown");
        if (s1M === "menu" || s1M === "map" || s1M === "loading" || s1M === "cutscene") {
          resetNonZombieOnInterrupt();
          return;
        }
        if (s1M === "in_vehicle") {
          yield* ensureOnFootDismount();
          if (ctx.obs && ctx.obs.s1 === "in_vehicle") return;
          continue;
        }
        // High-priority survival interrupts (swim_to_shore_sf & evade_police_sf)
        const S = globalThis.__FSM_SURVIVAL_SF__;
        if (S && typeof S.isInWaterNow === "function" && S.isInWaterNow(obsM, ctx) && typeof ctx.call === "function") {
          yield* ctx.call("swim_to_shore_sf", { maxDurationSec: 16.0 });
          resetNonZombieOnInterrupt();
          return;
        }
        if (S && typeof S.isWantedNow === "function" && S.isWantedNow(obsM, ctx) && typeof ctx.call === "function") {
          yield* ctx.call("evade_police_sf", { maxDurationSec: 14.0, causalVehicleLatch: false });
          resetNonZombieOnInterrupt();
          return;
        }
        // FSM v225 (#2265): Sustained multi-story indoor parking garage on-foot escalation -> `mouse_maze_escape`!
        const mzSp = globalThis.__FSM_MOUSE_MAZE__;
        const bevSpNow = readObsBevSpatial(obsM);
        if (mzSp && typeof mzSp.detectOnFootIndoorGarage === "function" && mzSp.detectOnFootIndoorGarage(obsM, bevSpNow)) {
          indoorGarageSpotSec += safeDt(obsM);
          if ((indoorGarageSpotSec + 1e-6) >= 2.5 && typeof ctx.call === "function") {
            const mzGarageRes = yield* ctx.call("mouse_maze_escape", { maxDurationSec: 24.0 });
            if (mzGarageRes && Number.isFinite(Number(mzGarageRes.elapsed))) {
              elapsed += Number(mzGarageRes.elapsed);
            }
            indoorGarageSpotSec = 0.0;
            grid.recenterOnEgo();
            break;
          }
        } else {
          indoorGarageSpotSec = Math.max(0.0, indoorGarageSpotSec - safeDt(obsM) * 1.5);
        }

        // Real-time spatial memory consistency check against live BEV/depth/water sensors
        // P0 #1 (#2059): Gate `allowWallPin` strictly on active forward push (`pushedFwdSec >= 0.75s`)!
        // v214b (#2066): Apply `0.75s` `softConflictGrace` immediately after `spatial_conflict_detour_turn`
        // (hard water-cliff & L5 contact stay immediate!).
        const check = fuseObsIntoSpatialGrid(grid, obsM, {
          checkConflict: true,
          softConflictGrace: postDetourGraceSec > 0.0,
          verifyFree: true,
          allowWallPin: pushedFwdSec >= 0.75,
        });
        const hasFlM = obsM.flowMagMean !== undefined && obsM.flowMagMean !== null && Number.isFinite(Number(obsM.flowMagMean));
        const flM = hasFlM ? Number(obsM.flowMagMean) : 0.02;
        const mmM = readFinite(obsM.minimapDiff, 3.0);
        const lowFlowNow = Boolean(
          hasFlM && (
            flM < 0.0040 ||
            (flM < 0.0080 && (check.blockedAheadM <= 2.20 || mmM < 1.0))
          )
        );
        if (pushedFwdSec >= 0.75 && lowFlowNow) {
          lowFlowSec += safeDt(obsM);
        } else {
          lowFlowSec = Math.max(0.0, lowFlowSec - safeDt(obsM) * 2.0);
        }

        const stallConflict = Boolean(!check.conflict && pushedFwdSec >= 0.75 && lowFlowSec >= 0.85);
        if (stallConflict) {
          lowFlowSec = 0.0;
          grid.observeOccupied(grid.egoX + Math.sin(grid.egoYaw) * 1.0, grid.egoY + Math.cos(grid.egoYaw) * 1.0, 1, false);
          grid.stats.memChecked++;
          grid.stats.memConflicts++;
          grid.stats.memCorrected++;
          grid.recomputePct();
        }

        if (check.conflict || stallConflict) {
          conflictsInSpot++;
          pushedFwdSec = 0.0;
          lowFlowSec = 0.0;
          // P1 #4 (#2059): Steer/rotate toward live open space (`bestArcSteer` / wider lateral clearance)
          // instead of backing blindly (`ly=+0.65`) into fences/poles/bushes behind Jason!
          const bevC = readObsBevSpatial(obsM);
          const bfcC = readFinite(bevC && bevC.bestFwdClearM, 0.0);
          const bestSteerC = readFinite(bevC && bevC.bestArcSteer, 0.0);
          const leftC = readFinite(bevC && bevC.leftClearM, 0.0);
          const rightC = readFinite(bevC && bevC.rightClearM, 0.0);
          const d9C = Array.isArray(obsM.corridorDepth9) && obsM.corridorDepth9.length >= 9 ? obsM.corridorDepth9 : null;
          let openTurnSign = (conflictsInSpot % 2 === 1) ? -1.0 : 1.0;
          if (Math.abs(bestSteerC) >= 0.15) {
            openTurnSign = bestSteerC > 0 ? 1.0 : -1.0;
          } else if (Math.abs(rightC - leftC) >= 0.75) {
            openTurnSign = rightC > leftC ? 1.0 : -1.0;
          } else if (d9C) {
            const lSum = readFinite(d9C[0], 0.5) + readFinite(d9C[1], 0.5);
            const rSum = readFinite(d9C[7], 0.5) + readFinite(d9C[8], 0.5);
            if (Math.abs(rSum - lSum) >= 0.15) openTurnSign = rSum > lSum ? 1.0 : -1.0;
          }
          const rotateTowardOpen = Boolean(bfcC >= 2.5 && !check.waterCliffAhead && !stallConflict);
          const frozenBackTag = formatSpatialTag("pos:spatial_conflict_backout", grid.stats);
          let bt = 0.0;
          const backDur = rotateTowardOpen ? 0.65 : 0.55;
          while (bt < backDur && elapsed < maxDurationSec) {
            const oB = ctx.obs || {};
            const s1B = String(oB.s1 || oB.s1State || "unknown");
            if (s1B === "menu" || s1B === "map" || s1B === "loading" || s1B === "cutscene") {
              resetNonZombieOnInterrupt();
              return;
            }
            const C_geo = globalThis.__FSM_DRIVING_CORE__;
            const geoB = (C_geo && typeof C_geo.readMinimapGeoShield === "function") ? C_geo.readMinimapGeoShield(oB) : null;
            const safeSignB = (geoB && (geoB.cliffActive || geoB.waterAhead >= 0.20)) ? geoB.safeSign : openTurnSign;
            const nearWaterB = Boolean(geoB && (geoB.waterLeft >= 0.35 || geoB.waterRight >= 0.35 || geoB.waterAhead >= 0.25));
            const safeLyB = (rotateTowardOpen || nearWaterB) ? 0.0 : 0.45;
            const safeLxB = rotateTowardOpen ? round4(safeSignB * 0.45) : round4(safeSignB * 0.65);
            const safeRxB = round4(clamp(safeSignB * 0.42, -0.42, 0.42));
            yield {
              lx: safeLxB,
              ly: safeLyB,
              rx: safeRxB,
              ry: 0, r2: 0, l2: 0,
              buttons: [],
              stage: "on_foot",
              tag: frozenBackTag,
            };
            const bdt = stepDt(ctx.obs);
            const fyB = readFinite(oB.flowYawRate, NaN);
            grid.egoYaw = wrapAngleRad(grid.egoYaw + (Number.isFinite(fyB) ? fyB * bdt : safeRxB * yawRateScaleRad * bdt));
            bt += bdt;
            elapsed += bdt;
          }
          // Refine 3D voxels around the conflict with standing L=0 ±5° micro-parallax scan
          yield* runStandingMicroParallax(0.80, "pos:spatial_conflict_parallax");
          // Re-plan A* detour around the newly marked OCCUPIED cells toward open side!
          const detourPrefYaw = wrapAngleRad(grid.egoYaw + openTurnSign * 1.15);
          plan = pickExplorationWaypointAndPath(grid, ctx.obs || {}, detourPrefYaw);
          pathStepIdx = 1;
          if (conflictsInSpot >= 3) {
            if (typeof ctx.call === "function" && globalThis.__FSM_MOUSE_MAZE__) {
              const mzRem = 22.0;
              const mzResSp = yield* ctx.call("mouse_maze_escape", { maxDurationSec: mzRem });
              if (mzResSp && Number.isFinite(Number(mzResSp.elapsed))) {
                elapsed += Number(mzResSp.elapsed);
              }
              grid.recenterOnEgo();
            }
            break;
          }

          // v214b (#2066): Execute a crisp `pos:spatial_conflict_detour_turn` (`ly=0, rx=±0.42`, K6-clean `stage:"on_foot"`,
          // capped `1.35s` until aligned `<= 25°` to new A* detour heading OR open BEV `bfc >= 2.5m && fs < 0.45`)
          // BEFORE resuming `spatial_walk_exec`, preventing chained backout/parallax loops on real walls!
          const detourCell = plan.path[Math.min(1, plan.path.length - 1)];
          const detourW = grid.cellToWorld(detourCell.gx, detourCell.gy);
          const detourYawTarget = Math.atan2(detourW.wx - grid.egoX, detourW.wy - grid.egoY);
          const initYawErr = wrapAngleRad(detourYawTarget - grid.egoYaw);
          const baseTurnSign = Math.abs(initYawErr) >= 0.35 ? (initYawErr > 0 ? 1.0 : -1.0) : openTurnSign;
          const frozenTurnTag = formatSpatialTag("pos:spatial_conflict_detour_turn", grid.stats);
          let turnT = 0.0;
          while (turnT < 1.35 && elapsed < maxDurationSec) {
            const oT = ctx.obs || {};
            const s1T = String(oT.s1 || oT.s1State || "unknown");
            if (s1T === "menu" || s1T === "map" || s1T === "loading" || s1T === "cutscene" || isSurvivalInterruptNow(oT)) {
              resetNonZombieOnInterrupt();
              return;
            }
            const C_geoT = globalThis.__FSM_DRIVING_CORE__;
            const geoT = (C_geoT && typeof C_geoT.readMinimapGeoShield === "function") ? C_geoT.readMinimapGeoShield(oT) : null;
            const waterAheadT = Boolean(geoT && (geoT.cliffActive || geoT.waterAhead >= 0.25));
            const safeTurnSign = waterAheadT ? geoT.safeSign : baseTurnSign;
            const bevT = readObsBevSpatial(oT);
            const bfcT = readFinite(bevT && bevT.bestFwdClearM, 0.0);
            const fsT = readFinite(bevT && bevT.frontStaticMax, 0.0);
            const l5T = Boolean(bevT && bevT.l5ContactLocked === true);
            const bevOpenNow = Boolean(bfcT >= 2.5 && fsT < 0.45 && !l5T);
            const yawErrAbs = Math.abs(wrapAngleRad(detourYawTarget - grid.egoYaw));
            if (turnT >= 0.35 && !waterAheadT) {
              if ((bevOpenNow && yawErrAbs <= 0.436) || (bevOpenNow && turnT >= 0.65) || (yawErrAbs <= 0.436 && turnT >= 0.90 && fsT < 0.45)) {
                break;
              }
            }
            const turnRx = round4(clamp(safeTurnSign * 0.42, -0.42, 0.42));
            yield {
              lx: 0,
              ly: 0,
              rx: turnRx,
              ry: 0, r2: 0, l2: 0,
              buttons: [],
              stage: "on_foot",
              tag: frozenTurnTag,
            };
            const tdt = stepDt(ctx.obs);
            const fyT = readFinite(oT.flowYawRate, NaN);
            const yawStep = (Number.isFinite(fyT) && fyT * turnRx > 0 && Math.abs(fyT) >= 0.20)
              ? fyT * tdt
              : turnRx * yawRateScaleRad * tdt;
            grid.egoYaw = wrapAngleRad(grid.egoYaw + yawStep);
            fuseObsIntoSpatialGrid(grid, ctx.obs || oT, { checkConflict: false, verifyFree: false, allowWallPin: false });
            turnT += tdt;
            elapsed += tdt;
          }
          // Re-anchor A* path along freshly cleared heading & arm 0.75s fresh-push grace!
          plan = pickExplorationWaypointAndPath(grid, ctx.obs || {}, grid.egoYaw);
          pathStepIdx = 1;
          pushedFwdSec = 0.0;
          lowFlowSec = 0.0;
          postDetourGraceSec = 0.75;
          frozenWalkTag = formatSpatialTag("pos:spatial_walk_exec", grid.stats);
          publishSpatialStats(grid, mode, roundIndex, "detour_turn_done");
          continue;
        }

        // Advance along A* path
        const distToGoal = Math.hypot(plan.goal.wx - grid.egoX, plan.goal.wy - grid.egoY);
        if (distToGoal <= 1.50) {
          break;
        }
        let targetCell = plan.path[Math.min(pathStepIdx, plan.path.length - 1)];
        let targetW = grid.cellToWorld(targetCell.gx, targetCell.gy);
        while (pathStepIdx < plan.path.length - 1 && Math.hypot(targetW.wx - grid.egoX, targetW.wy - grid.egoY) < 1.25) {
          pathStepIdx++;
          targetCell = plan.path[pathStepIdx];
          targetW = grid.cellToWorld(targetCell.gx, targetCell.gy);
        }

        const desiredYaw = Math.atan2(targetW.wx - grid.egoX, targetW.wy - grid.egoY);
        const yawErr = wrapAngleRad(desiredYaw - grid.egoYaw);
        const lxCmd = round4(clamp(yawErr * 0.70, -0.82, 0.82));
        const rxCmd = round4(clamp(yawErr * 0.36, -0.42, 0.42));
        const lyCmd = Math.abs(yawErr) >= 1.15 ? 0.0 : -0.90;
        const sprintOk = Boolean(Math.abs(yawErr) < 0.40 && check.blockedAheadM >= 3.5 && !check.waterCliffAhead);

        yield {
          lx: lxCmd,
          ly: lyCmd,
          rx: rxCmd,
          ry: 0, r2: 0, l2: 0,
          buttons: sprintOk && ((moveSec % 0.40) < 0.16) ? ["cross"] : [],
          stage: "on_foot",
          tag: frozenWalkTag,
        };
        const dt = stepDt(ctx.obs);
        const fyM = readFinite(obsM.flowYawRate, NaN);
        grid.egoYaw = wrapAngleRad(grid.egoYaw + (Number.isFinite(fyM) ? fyM * dt : rxCmd * yawRateScaleRad * dt));
        if (lyCmd < -0.25) {
          pushedFwdSec += dt;
        } else {
          pushedFwdSec = Math.max(0.0, pushedFwdSec - dt);
        }
        if (postDetourGraceSec > 0.0) {
          postDetourGraceSec = Math.max(0.0, postDetourGraceSec - dt);
        }
        // Only integrate forward odometry when actually moving (not wall-pinned!), calibrated to live on-foot flow!
        const movedNow = (!hasFlM || flM >= 0.0032 || mmM >= 2.5) && !(check.blockedAheadM <= 1.0);
        if (lyCmd < -0.20 && movedNow) {
          const stepM = (-lyCmd) * walkSpeedMps * dt;
          const dxW = Math.sin(grid.egoYaw) * stepM;
          const dyW = Math.cos(grid.egoYaw) * stepM;
          grid.egoX += dxW;
          grid.egoY += dyW;
          grid.worldEgoX += dxW;
          grid.worldEgoY += dyW;
          grid.distWalkedM += stepM;
        }
        publishSpatialStats(grid, mode, roundIndex, "walk_exec");
        moveSec += dt;
        elapsed += dt;
      }

      grid.stats.memSpots++;
      grid.recenterOnEgo();
      publishSpatialStats(grid, mode, roundIndex, "spot_done");
      yield* runSpotTelemetrySync(1.15);
    }

    function* runDrivingExploreSegment() {
      // If on foot, acquire and steal a car cleanly via existing battle-tested skills
      if (ctx.obs && ctx.obs.s1 !== "in_vehicle" && typeof ctx.call === "function") {
        const lkRes = yield* ctx.call("lock_and_approach_target", { timeoutSec: 16.0 });
        elapsed += readFinite(lkRes && lkRes.stats && lkRes.stats.elapsedSec, 2.0);
        if (ctx.obs && ctx.obs.s1 === "on_foot" && lkRes && lkRes.ok) {
          const stRes = yield* ctx.call("steal_car", { skipWake: false, breakWindowOnlyOnRing: true });
          elapsed += readFinite(stRes && stRes.elapsed, 2.0);
        }
      }
      if (!ctx.obs || ctx.obs.s1 !== "in_vehicle") {
        // Fallback smoothly to on-foot exploration if no vehicle found nearby
        yield* runOnFootSpotMove();
        return;
      }
      // Stationary/idle ±5° micro-parallax voxel refinement BEFORE driving off (L=0, r2=0, l2=0, NEVER at high speed!)
      const preSpd = readFinite(ctx.obs.egoSpeed, 0.0);
      if (preSpd < 0.10) {
        yield* runStandingMicroParallax(0.80, "pos:spatial_driving_idle_parallax");
      }
      if (typeof ctx.call === "function") {
        // v216 (#2082): Wrap `opt_a_toggle_shield` generator to monitor REAL physical driving progress
        // (`meanFlow`, `meanRfd`, `audio.engineRpm/rmsDb`, persistent `觀看`/`R3` passenger-seat OCR,
        // failed `switch_to_driver_seat`) — NEVER trusting hallucinated `egoSpeed`!
        const requestedSliceDur = Math.min(drivingSliceSec, Math.max(2.0, maxDurationSec - elapsed));
        const drvGen = ctx.call("opt_a_toggle_shield", {
          durationSec: requestedSliceDur,
          causalVehicleLatch: true,
          exitOnStateChange: true,
          enableDrivingMicroParallax: true,
        });
        let drvRes = null;
        let sliceSec = 0.0;
        let flowSum = 0.0, flowCount = 0;
        let rfdSum = 0.0, rfdCount = 0;
        let engSum = 0.0, dbSum = 0.0, audioCount = 0;
        let deadAudioEngineSec = 0.0;
        let watchOcrSec = 0.0;
        let switchSeatSec = 0.0;
        let watchAfterSwitchSec = 0.0;
        let motionlessSec = 0.0;
        let earlyAbortVerdict = { dead: false, reason: "" };

        try {
          while (elapsed < maxDurationSec) {
            const stepD = drvGen.next();
            if (stepD.done) {
              drvRes = stepD.value;
              break;
            }
            const actD = stepD.value;
            const oD = ctx.obs || {};
            const actTagD = String((actD && actD.tag) || "");

            yield actD;

            const dtD = stepDt(ctx.obs);
            sliceSec += dtD;
            elapsed += dtD;

            const obsNowD = ctx.obs || oD;
            const hasFlD = obsNowD.flowMagMean !== undefined && obsNowD.flowMagMean !== null && Number.isFinite(Number(obsNowD.flowMagMean));
            const flD = hasFlD ? Number(obsNowD.flowMagMean) : NaN;
            if (hasFlD) { flowSum += flD; flowCount++; }

            const hasRfdD = obsNowD.rawFrameDiff !== undefined && obsNowD.rawFrameDiff !== null && Number.isFinite(Number(obsNowD.rawFrameDiff));
            const rfdD = hasRfdD ? Number(obsNowD.rawFrameDiff) : NaN;
            if (hasRfdD) { rfdSum += rfdD; rfdCount++; }

            const audD = (obsNowD.audio && typeof obsNowD.audio === "object" && obsNowD.audio.active === true) ? obsNowD.audio : null;
            const hasEngD = Boolean(audD && audD.engineRpm !== undefined && audD.engineRpm !== null && Number.isFinite(Number(audD.engineRpm)));
            const hasDbD = Boolean(audD && audD.rmsDb !== undefined && audD.rmsDb !== null && Number.isFinite(Number(audD.rmsDb)));
            const engD = hasEngD ? Number(audD.engineRpm) : NaN;
            const dbD = hasDbD ? Number(audD.rmsDb) : NaN;
            if (hasEngD && hasDbD) { engSum += engD; dbSum += dbD; audioCount++; }

            const lowMotionD = (!hasFlD || flD < 0.0085) && (!hasRfdD || rfdD < 4.5);
            const strictMotionlessD = (hasFlD && flD < 0.0070) && (hasRfdD && rfdD < 3.0);

            if (hasEngD && hasDbD && engD < 0.25 && dbD < -40.0 && lowMotionD) {
              deadAudioEngineSec += dtD;
            } else {
              deadAudioEngineSec = Math.max(0.0, deadAudioEngineSec - dtD * 2.0);
            }

            if (strictMotionlessD) {
              motionlessSec += dtD;
            } else if ((hasFlD && flD >= 0.0090) || (hasRfdD && rfdD >= 4.5)) {
              motionlessSec = Math.max(0.0, motionlessSec - dtD * 2.0);
            }

            if (actTagD.indexOf("switch_to_driver_seat") >= 0) {
              switchSeatSec += dtD;
            }
            if (hasPassengerWatchOcr(obsNowD) && lowMotionD) {
              watchOcrSec += dtD;
              if (switchSeatSec >= 0.40) {
                watchAfterSwitchSec += dtD;
              }
            }

            const midVerdict = evaluateDeadVehicleSlice({
              sliceFinished: false,
              sliceSec: sliceSec,
              flowCount: flowCount,
              meanFlow: flowCount > 0 ? flowSum / flowCount : 0.02,
              rfdCount: rfdCount,
              meanRfd: rfdCount > 0 ? rfdSum / rfdCount : 5.0,
              audioCount: audioCount,
              meanEngineRpm: audioCount > 0 ? engSum / audioCount : 0.60,
              meanRmsDb: audioCount > 0 ? dbSum / audioCount : -30.0,
              deadAudioEngineSec: deadAudioEngineSec,
              watchOcrSec: watchOcrSec,
              switchSeatSec: switchSeatSec,
              watchAfterSwitchSec: watchAfterSwitchSec,
              motionlessSec: motionlessSec,
            });
            if (midVerdict.dead) {
              earlyAbortVerdict = midVerdict;
              break;
            }
          }
        } finally {
          if (drvGen && typeof drvGen.return === "function") {
            try { drvGen.return(); } catch (_) {}
          }
        }

        const stillInVehAfterDrv = Boolean(ctx.obs && ctx.obs.s1 === "in_vehicle");
        const bailCheck = classifyDrivingSliceBailout(
          drvRes,
          sliceSec,
          requestedSliceDur,
          stillInVehAfterDrv,
          consecutiveEarlyDriveExits
        );
        consecutiveEarlyDriveExits = bailCheck.nextEarlyExits;

        if (bailCheck.bailout) {
          // v220 (#2136/#2137): Own Red Personal SUV / commercial / boat / bicycle / wedged / repeated <3s early-exit
          // bailout -> DO NOT increment memSpots++! Immediately dismount & walk 4.0s away to steal a valid street car!
          grid.stats.deadCarBailouts++;
          grid.stats.memChecked++;
          grid.stats.memConflicts++;
          grid.stats.memCorrected++;
          grid.recomputePct();
          publishSpatialStats(grid, mode, roundIndex, "vehicle_bailout:" + bailCheck.reason);
          if (ctx.obs && ctx.obs.s1 === "in_vehicle") {
            yield* ensureOnFootDismount({ skipBrakeIfStationary: true });
          }
          if (ctx.obs && ctx.obs.s1 !== "in_vehicle" && elapsed < maxDurationSec) {
            yield* runDeadCarWalkaway(4.0);
          }
          return;
        }
        if (bailCheck.skipSpotIncrement && !earlyAbortVerdict.dead) {
          // Sub-3s early exit or interrupt: never inflate memSpots or waste 1.15s in spot_sync!
          publishSpatialStats(grid, mode, roundIndex, "early_drive_exit:" + bailCheck.reason);
          return;
        }

        const finalVerdict = earlyAbortVerdict.dead
          ? earlyAbortVerdict
          : evaluateDeadVehicleSlice({
            sliceFinished: true,
            sliceSec: sliceSec,
            flowCount: flowCount,
            meanFlow: flowCount > 0 ? flowSum / flowCount : 0.02,
            rfdCount: rfdCount,
            meanRfd: rfdCount > 0 ? rfdSum / rfdCount : 5.0,
            audioCount: audioCount,
            meanEngineRpm: audioCount > 0 ? engSum / audioCount : 0.60,
            meanRmsDb: audioCount > 0 ? dbSum / audioCount : -30.0,
            deadAudioEngineSec: deadAudioEngineSec,
            watchOcrSec: watchOcrSec,
            switchSeatSec: switchSeatSec,
            watchAfterSwitchSec: watchAfterSwitchSec,
            motionlessSec: motionlessSec,
          });

        if (finalVerdict.dead) {
          // Dead-engine / stuck passenger-seat / zero-progress car -> DO NOT increment memSpots++!
          // Immediately dismount (skipping brake if physically stationary!) + walk 4.0s away to steal a fresh car!
          grid.stats.deadCarBailouts++;
          grid.stats.memChecked++;
          grid.stats.memConflicts++;
          grid.stats.memCorrected++;
          grid.recomputePct();
          publishSpatialStats(grid, mode, roundIndex, "dead_car_bailout:" + finalVerdict.reason);
          if (ctx.obs && ctx.obs.s1 === "in_vehicle") {
            yield* ensureOnFootDismount({ skipBrakeIfStationary: true });
          }
          if (ctx.obs && ctx.obs.s1 !== "in_vehicle" && elapsed < maxDurationSec) {
            yield* runDeadCarWalkaway(4.0);
          }
          return;
        }

        // Update spatial consistency accounting from live driving segment
        const checkD = fuseObsIntoSpatialGrid(grid, ctx.obs || {}, { checkConflict: true, verifyFree: true });
        if (drvRes && Number(drvRes.stuckReversesInSlice) > 0 && !checkD.conflict) {
          grid.stats.memChecked++;
          grid.stats.memConflicts++;
          grid.stats.memCorrected++;
          grid.recomputePct();
        } else {
          grid.stats.memChecked++;
          grid.stats.memConsistent++;
          grid.recomputePct();
        }
      }
      grid.stats.memSpots++;
      grid.recenterOnEgo();
      publishSpatialStats(grid, mode, roundIndex, "driving_spot_done");

      // In mixed mode, cleanly stop & dismount (waiting for s1 !== "in_vehicle"!) after 2 driving segments
      drivingPhaseCounter++;
      if (mode === "mixed" && drivingPhaseCounter >= 2 && ctx.obs && ctx.obs.s1 === "in_vehicle") {
        drivingPhaseCounter = 0;
        yield* ensureOnFootDismount();
      }
      yield* runSpotTelemetrySync(1.15);
    }

    while (elapsed < maxDurationSec && grid.stats.memSpots < maxSpots) {
      const obsTop = ctx.obs || {};
      const s1Top = String(obsTop.s1 || obsTop.s1State || "unknown");
      if (s1Top === "menu" || s1Top === "map") {
        resetNonZombieOnInterrupt();
        yield { lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0, buttons: ["circle"], stage: "map_waypoint", tag: formatSpatialTag("pos:spatial_exit_menu", grid.stats) };
        elapsed += stepDt(ctx.obs);
        continue;
      }
      if (s1Top === "loading" || s1Top === "cutscene") {
        resetNonZombieOnInterrupt();
        yield { lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0, buttons: [], stage: "on_foot", tag: formatSpatialTag("pos:spatial_wait_loading", grid.stats) };
        elapsed += stepDt(ctx.obs);
        continue;
      }

      // P2 Nit #1 (#2051): Run high-priority survival interrupts BEFORE standing 360° scan so water/police never wait 6.4s!
      const S_top = globalThis.__FSM_SURVIVAL_SF__;
      if (S_top && typeof S_top.isInWaterNow === "function" && S_top.isInWaterNow(obsTop, ctx) && typeof ctx.call === "function") {
        yield* ctx.call("swim_to_shore_sf", { maxDurationSec: 16.0 });
        resetNonZombieOnInterrupt();
        continue;
      }
      if (S_top && typeof S_top.isWantedNow === "function" && S_top.isWantedNow(obsTop, ctx) && typeof ctx.call === "function") {
        yield* ctx.call("evade_police_sf", { maxDurationSec: 14.0, causalVehicleLatch: s1Top === "in_vehicle" });
        resetNonZombieOnInterrupt();
        continue;
      }

      const wantDrivingNow = (mode === "driving") || (mode === "mixed" && ((spotIdx % 4) >= 2));
      if (wantDrivingNow) {
        yield* runDrivingExploreSegment();
      } else {
        // P1 #2 (#2051): If currently seated inside a vehicle when entering an on-foot spot, dismount cleanly first!
        if (ctx.obs && ctx.obs.s1 === "in_vehicle") {
          yield* ensureOnFootDismount();
          if (ctx.obs && ctx.obs.s1 === "in_vehicle") {
            continue;
          }
        }
        yield* runStanding360AndBirdseyeScan();
        if (elapsed < maxDurationSec) {
          yield* runOnFootSpotMove();
        }
      }
      spotIdx++;
    }

    publishSpatialStats(grid, mode, roundIndex, "completed");
    return {
      ok: true,
      reason: grid.stats.memSpots >= maxSpots ? "max_spots_reached" : "duration_complete",
      mode: mode,
      roundIndex: roundIndex,
      elapsed: round4(elapsed),
      stats: Object.assign({}, grid.stats),
    };
  }

  globalThis.__FSM_ACTIVE_SPATIAL_EXPLORE__ = {
    CELL_UNKNOWN: CELL_UNKNOWN,
    CELL_FREE: CELL_FREE,
    CELL_OCCUPIED: CELL_OCCUPIED,
    CELL_VERIFIED: CELL_VERIFIED,
    CELL_CONFLICT: CELL_CONFLICT,
    GRID_SIZE: GRID_SIZE,
    CELL_M: CELL_M,
    createSpatialMemoryGrid: createSpatialMemoryGrid,
    fuseObsIntoSpatialGrid: fuseObsIntoSpatialGrid,
    planAStarPath: planAStarPath,
    pickExplorationWaypointAndPath: pickExplorationWaypointAndPath,
    verifyPitchPolarity: verifyPitchPolarity,
    readPitchInfo: readPitchInfo,
    formatSpatialTag: formatSpatialTag,
    resolveDrivingSliceSec: resolveDrivingSliceSec,
    classifyDrivingSliceBailout: classifyDrivingSliceBailout,
    hasPassengerWatchOcr: hasPassengerWatchOcr,
    evaluateDeadVehicleSlice: evaluateDeadVehicleSlice,
  };

  if (typeof registerSkill === "function") {
    registerSkill("active_spatial_explore", active_spatial_explore);
  }
})();
