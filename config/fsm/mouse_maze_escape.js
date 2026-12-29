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
        if (!wallPinned && walkLy <= -0.25) {
          if (egoSpeed >= 0.02) {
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
  function chooseMazeArc(bev, grid, minimapGeo) {
    const b = bev && typeof bev === "object" ? bev : {};
    const mg = minimapGeo && typeof minimapGeo === "object" ? minimapGeo : null;
    const hand = grid && grid.handedness === -1 ? -1 : 1;

    const leftM = readFinite(b.leftClearM, 0.0);
    const rightM = readFinite(b.rightClearM, 0.0);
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

    // If actively pinned against the hugged wall (`wpNow && handClearM < 1.15m`), immediately pivot away from it!
    if (wpNow && handClearM < 1.15) {
      let pinPivot = -hand;
      if (waterLeft >= 0.35 && waterRight < 0.20) pinPivot = 1;
      else if (waterRight >= 0.35 && waterLeft < 0.20) pinPivot = -1;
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

      // Open corridor / exit-gap reward
      if (clr >= 14.0) score += 26.0;
      else if (clr >= 6.0) score += 18.0;
      else if (clr >= 3.0) score += 10.0 + (clr - 3.0) * 1.5;
      else score += clr * 1.2;

      // True 2-phase Right-Hand Wall-Follower:
      // Phase 1 (!wallAcquired): walk straight toward the first wall or open exit (NEVER spin in circles in an open lot!)
      // Phase 2 (wallAcquired): maintain ~1.35m standoff along the wall, and hook sharply toward `hand` when an exit opens!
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
        // Hugged wall opened up (>2.40m, doorway/exit gate/alley mouth!) -> hook decisively toward `hand`!
        if (clr >= 3.0) {
          score += 30.0 * (hand * steer);
        } else {
          score += 8.0 * (hand * steer);
        }
      }

      // Opposite-side wall standoff cushion so Jason never clips the far wall in a narrow alley
      const oppClearM = hand === 1 ? leftM : rightM;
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
      else if (!wallAcquired && Math.abs(rightM - leftM) >= 1.5 && Math.max(leftM, rightM) >= 2.5) {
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
    const wfPre = readFinite(o.waterFrac, 0.0);
    const mgPre = (o.minimapGeo && typeof o.minimapGeo === "object") ? o.minimapGeo : null;
    const wAheadPre = mgPre ? clamp(readFinite(mgPre.waterAhead, 0.0), 0.0, 1.0) : 0.0;
    // Allow fake sky-stare `in_water` frames (blue sky misclassified as water, `wf<0.12 && pitch>5°`)
    // while strictly resetting non-zombie on REAL water or any vehicle/menu/map/loading/cutscene!
    const fakeSkyInWater = Boolean(s1 === "in_water" && wfPre < 0.12 && wAheadPre < 0.35 && pitchPre > 5.0);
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

    // Trigger 3: Sky-stare (`pitchDeg > +6°`) or floor-nadir (`pitchDeg < -26°`) wall-corner trap (E285 c05..c06!)
    const enclosedOrPin = Boolean(bfc < 3.0 || fsMax >= 0.45 || wp || rf < 0.08);
    if ((pitchDeg > 6.0 || pitchDeg < -26.0) && enclosedOrPin && wf < 0.12) {
      tr.skyStareSec += dt;
    } else {
      tr.skyStareSec = Math.max(0.0, tr.skyStareSec - dt * 2.0);
    }

    // Track walking net displacement over sliding 12s window
    const c = cmd && typeof cmd === "object" ? cmd : {};
    const ly = readFinite(c.ly, -0.5);
    const rx = readFinite(c.rx, 0.0);
    const sp = Math.max(0.0, readFinite(o.egoSpeed, 0.0));
    const fl = readFinite(o.flowMagMean, -1.0);
    const yawRate = (o.flowYawRate !== undefined && o.flowYawRate !== null && Number.isFinite(Number(o.flowYawRate)))
      ? clamp(Number(o.flowYawRate), -4.0, 4.0)
      : (rx * 2.1);
    tr.estHeading += yawRate * dt;
    const pinnedNow = Boolean(wp || (bfc < 1.25 && fsMax >= 0.55) || (fl >= 0 && fl < 0.005));
    const vMps = (!pinnedNow && ly <= -0.25) ? (sp >= 0.02 ? clamp(sp * 14.0, 0.3, 4.0) : 1.5) : 0.0;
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
    if ((tr.windowSec + 1e-6) >= 12.0 && netDisp < 3.5 && tr.trappedFramesSec >= 4.0) {
      return { trigger: true, reason: "low_displacement_corner_trap" };
    }
    return { trigger: false, reason: "" };
  }

  /**
   * FSM v223 `mouse_maze_escape` Generator Skill
   */
  function* mouse_maze_escape(ctx, cfg) {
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
    let vaultUsed = false;
    let vaultLeftSec = 0.0;
    let sprintClock = 0.0;

    while (elapsed < maxDurationSec) {
      const obs = (ctx && ctx.obs && typeof ctx.obs === "object") ? ctx.obs : {};
      const dt = stepDt(obs);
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
      const bev = readObsBev(obs);
      const pitchDeg = bev ? readFinite(bev.pitchDeg, 0.0) : 0.0;
      const hasWfNow = obs.waterFrac !== undefined && obs.waterFrac !== null && Number.isFinite(Number(obs.waterFrac));
      const wfNow = hasWfNow ? clamp(Number(obs.waterFrac), 0.0, 1.0) : 0.0;
      const mgNow = (obs.minimapGeo && typeof obs.minimapGeo === "object") ? obs.minimapGeo : null;
      const wAheadNow = mgNow ? clamp(readFinite(mgNow.waterAhead, 0.0), 0.0, 1.0) : 0.0;
      // #2164 P2 hardening: omitted waterFrac with s1==="in_water" & pitchDeg<=5° is treated as real water,
      // while fake sky-stare blue-sky `in_water` (wf<0.12 && wAhead<0.35 && pitchDeg>5°) stays alive for pitch cure!
      const realWaterNow = Boolean(
        (s1 === "in_water" && (wfNow >= 0.12 || wAheadNow >= 0.35 || (!hasWfNow && pitchDeg <= 5.0))) ||
        wfNow >= 0.35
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

      const bfc = bev ? readFinite(bev.bestFwdClearM, 0.0) : 5.0;
      const fsMax = bev ? clamp(readFinite(bev.frontStaticMax, 0.0), 0.0, 1.0) : 0.0;
      const leftM = bev ? readFinite(bev.leftClearM, 0.0) : 2.0;
      const rightM = bev ? readFinite(bev.rightClearM, 0.0) : 2.0;
      const rf = clamp(readFinite(obs.roadFrac, 0.0), 0.0, 1.0);
      const wp = Boolean(bev && bev.wallPinZeroMotion === true);

      if (pitchCureCooldownSec > 0) {
        pitchCureCooldownSec = Math.max(0.0, pitchCureCooldownSec - dt);
      }

      // Step A (FSM v224 #2169 E286 c07 `-64°` floor-nadir cure!):
      // Floor-Nadir (`pitchDeg < -24°`) sustains `ry = -0.55` up to `1.40s` until `pitchDeg >= -16°` (`0.90s` cooldown);
      // Sky-Stare (`pitchDeg > +5°`) sustains `ry = +0.42` up to `0.85s` until `pitchDeg <= +2°` (`1.20s` cooldown).
      // Strictly K6-clean `stage: "qte_lockpick"` (`lx=0, ly=0, r2=0, l2=0, buttons=[]`, pure `ry`)!
      const needSkyDown = pitchDeg > 5.0;
      const needFloorUp = pitchDeg < -24.0;
      const maxCureDur = (pitchCureDir < 0 || needFloorUp) ? 1.40 : 0.85;
      const stillLeveling = Boolean(
        pitchCureSec > 0 &&
        pitchCureSec < maxCureDur && (
          (pitchCureDir > 0 && pitchDeg > 2.0) ||
          (pitchCureDir < 0 && pitchDeg < -16.0)
        )
      );
      if ((needSkyDown || needFloorUp || stillLeveling) && pitchCureCooldownSec <= 0 && pitchCureSec < maxCureDur) {
        if (pitchCureSec <= 0) {
          pitchCures++;
          pitchCureDir = needFloorUp ? -1 : 1;
        }
        const ryCmd = pitchCureDir < 0 ? -0.55 : 0.42;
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

      // Optional single low-obstacle vault (`stage: "qte_mash_square"`, 0 K6 masks!) if boxed on all 3 sides >= 2.0s
      if (vaultLeftSec > 0) {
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

      // Choose next arc via Right-Hand Wall-Follower + Tremaux Breadcrumb Grid
      const decision = chooseMazeArc(bev, grid, mgNow);

      // Clean escape exit check (Step D)
      const openCorridorNow = Boolean(
        (bfc >= 8.0 && (!bev || bev.cmdArcBlocked !== true) && fsMax < 0.35) ||
        (rf >= 0.25 && bfc >= 4.0 && fsMax < 0.40)
      );
      if (openCorridorNow) {
        openCorridorSec += dt;
      } else {
        openCorridorSec = Math.max(0.0, openCorridorSec - dt * 2.0);
      }
      if (grid.netDispM >= exitDispM && ((openCorridorSec + 1e-6) >= openHoldNeedSec || (rf >= 0.25 && bfc >= 4.5))) {
        return {
          ok: true,
          escaped: true,
          reason: "escaped_maze",
          netDispM: Number(grid.netDispM.toFixed(2)),
          elapsed: Number(elapsed.toFixed(2)),
          handednessFlips: grid.handednessFlips,
          deadEndsMarked: grid.deadEndsMarked,
          pitchCures: pitchCures,
        };
      }

      // Check all-sides boxed-in for optional single vault
      if (bfc < 1.5 && leftM < 1.5 && rightM < 1.5 && !decision.waterDanger) {
        allBlockedSec += dt;
        if ((allBlockedSec + 1e-6) >= 2.0 && !vaultUsed) {
          vaultUsed = true;
          vaultLeftSec = 0.22;
          allBlockedSec = 0.0;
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
      } else {
        allBlockedSec = Math.max(0.0, allBlockedSec - dt * 2.0);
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
        // Release pivot early once wall is acquired on hand side AND a wide open unvisited exit gap (>= 3.5m) appears!
        if (decision.mode === "follow" && decision.clearM >= 3.5 && decision.cellState !== CELL_DEADEND && pivotLockSec <= 0.45) {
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
        outTag = "pos:mouse_maze_follow";
      }

      grid.integrateStep({
        dt: dt,
        rx: outRx,
        ly: outLy,
        egoSpeed: readFinite(obs.egoSpeed, 0.0),
        flowMagMean: obs.flowMagMean,
        wallPinned: Boolean(wp || decision.mode === "pivot" || bfc < 1.25 || centerClearM < 1.25),
        yawRateRadPerSec: obs.flowYawRate,
      });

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
  };

  if (typeof registerSkill === "function") {
    registerSkill("mouse_maze_escape", mouse_maze_escape);
  }
})();
