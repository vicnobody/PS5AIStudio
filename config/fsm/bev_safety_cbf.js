// bev_safety_cbf.js — FSM v230 Single Un-Bypassable Final BEV Safety CBF + Shared Reverse Budget
// Pure ES/JS (Apple JSC + Node V8 zero-dependency, < 0.02 ms/tick).
// Enforces 4 hard invariants across EVERY driving caller (`v230_driving_supervisor.js`, `opt_a_legacy_fallback.js`,
// `steal_and_sell_car.js`, `skill_survival_sf.js`, `steal_car.js`):
//   1. Hard Band A (`effClearM <= 2.25m`): `r2 = 0.0` (un-bypassable by brake cooldown or stale `cmdArcBlocked:false`).
//   2. Hard Band B (`effClearM < 5.50m`): `r2 <= 0.35` (and `r2 = 0.0` + proportional brake at high speed `egoSpeed >= 0.20`).
//   3. Non-Forward Exemption Gate: `isExempt: true` NEVER exempts `r2 > 0.05` unless `allowForwardExempt: true` (open Pay 'n' Spray bay).
//   4. Structural `0.0000%` `r2 + l2` mutual exclusion + `0 NaN` + shared `<= 3.90s / 15.0s` (hard <=4.30s live) sliding reverse budget.
(function () {
  const DWA_ARC_STEER7 = [-1.0, -0.654, -0.327, 0.0, 0.327, 0.654, 1.0];
  const SHARED_REV_BURST_CAP_SEC = 2.25;
  const SHARED_REV_BURST_COOLDOWN_SEC = 0.75;
  const SHARED_REV_15S_LIMIT_SEC = 3.80;
  const SHARED_REV_15S_HARD_CAP_SEC = 3.90;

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

  function readObsBev(obs) {
    if (!obs || typeof obs !== "object") return null;
    if (obs.bev && typeof obs.bev === "object") return obs.bev;
    if (obs.bev25cm && typeof obs.bev25cm === "object") return obs.bev25cm;
    return null;
  }

  function enforceDriveMutex(act) {
    if (!act || typeof act !== "object") return act;
    let r2 = clamp(act.r2, 0.0, 1.0);
    let l2 = clamp(act.l2, 0.0, 1.0);
    if (l2 > 0.05) {
      r2 = 0.0;
    } else if (r2 > 0.05) {
      l2 = 0.0;
    } else if (r2 > 0.0 && l2 > 0.0) {
      if (l2 >= r2) r2 = 0.0;
      else l2 = 0.0;
    }
    act.lx = Number(clamp(act.lx, -1.0, 1.0).toFixed(4));
    act.ly = Number(clamp(act.ly, -1.0, 1.0).toFixed(4));
    act.rx = Number(clamp(act.rx, -1.0, 1.0).toFixed(4));
    act.ry = Number(clamp(act.ry, -1.0, 1.0).toFixed(4));
    act.r2 = Number(r2.toFixed(4));
    act.l2 = Number(l2.toFixed(4));
    return act;
  }

  function computeFinalBevSafetyCBF(p) {
    const x = p && typeof p === "object" ? p : {};
    const bev = x.bev && typeof x.bev === "object" ? x.bev : null;
    const state = x.state && typeof x.state === "object" ? x.state : {};
    const dt = clamp(readFinite(x.dt, 0.033), 0.005, 0.10);
    const hasEgoField = x.hasEgoField !== undefined ? Boolean(x.hasEgoField) : Number.isFinite(Number(x.egoSpeed));
    const egoSpeed = Number.isFinite(Number(x.egoSpeed)) ? Math.max(0.0, Number(x.egoSpeed)) : 0.0;
    const origLx = clamp(readFinite(x.actLx, 0.0), -1.0, 1.0);
    const origR2 = clamp(readFinite(x.actR2, 0.0), 0.0, 1.0);
    const origL2 = clamp(readFinite(x.actL2, 0.0), 0.0, 1.0);
    const canBrakeFwd = x.canBrakeFwd !== false;
    const fwdBrakeCooldownSec = Number.isFinite(Number(x.fwdBrakeCooldownSec)) ? Math.max(0.0, Number(x.fwdBrakeCooldownSec)) : 0.0;
    // Law 3: Non-Forward Exemption Gate — a non-forward tag (`isExempt: true`) can NEVER leak `r2 > 0.05`
    // unless `allowForwardExempt: true` is explicitly set for verified open-bay Pay 'n' Spray homing!
    const isExempt = Boolean(x.isExempt && (origR2 <= 0.05 || x.allowForwardExempt === true));

    if (!Number.isFinite(Number(state.parallaxDwellSec))) state.parallaxDwellSec = 0.0;
    if (!Number.isFinite(Number(state.emaParFrontMinM))) state.emaParFrontMinM = 32.0;
    if (!Number.isFinite(Number(state.stallRevSec))) state.stallRevSec = 0.0;

    if (!bev || isExempt) {
      if (!bev || x.hardResetState === true) {
        state.parallaxDwellSec = 0.0;
        state.emaParFrontMinM = 32.0;
      }
      state.stallRevSec = 0.0;
      return {
        applied: false,
        steerOverridden: false,
        r2Cut: false,
        r2Capped: false,
        braked: false,
        lx: origLx,
        r2: origR2,
        l2: origL2,
        r2Cap: 1.0,
        tag: null,
        escalateRev: false,
        effClearM: 32.0,
        band: "exempt",
      };
    }

    const subVer = String(bev.bevSubVersion || "");
    const hasBevRange = bev.bevRangeM !== undefined && bev.bevRangeM !== null && Number.isFinite(Number(bev.bevRangeM));
    const hasDwaH = bev.dwaHorizonM !== undefined && bev.dwaHorizonM !== null && Number.isFinite(Number(bev.dwaHorizonM));
    const rawDwaH = hasDwaH ? Number(bev.dwaHorizonM) : 13.5;
    const isV35 = Boolean(
      subVer.indexOf("3.5") === 0 ||
      (hasBevRange && Number(bev.bevRangeM) > 18.0) ||
      rawDwaH > 16.5
    );
    const bevRangeM = hasBevRange
      ? clamp(Number(bev.bevRangeM), 12.0, 40.0)
      : (isV35 ? 32.0 : 16.0);

    const hasCmdClear = bev.cmdArcClearM !== undefined && bev.cmdArcClearM !== null && Number.isFinite(Number(bev.cmdArcClearM));
    const rawCmdClearM = hasCmdClear ? clamp(Number(bev.cmdArcClearM), 0.0, bevRangeM) : bevRangeM;

    let hasBestClear = bev.bestFwdClearM !== undefined && bev.bestFwdClearM !== null && Number.isFinite(Number(bev.bestFwdClearM));
    let bestFwdClearM = hasBestClear ? clamp(Number(bev.bestFwdClearM), 0.0, bevRangeM) : rawCmdClearM;
    let hasBestSteer = bev.bestArcSteer !== undefined && bev.bestArcSteer !== null && Number.isFinite(Number(bev.bestArcSteer));
    let bestArcSteer = hasBestSteer ? clamp(Number(bev.bestArcSteer), -1.0, 1.0) : 0.0;
    if (!hasBestSteer && bev.bestFwdArcIdx !== undefined && bev.bestFwdArcIdx !== null && Number.isFinite(Number(bev.bestFwdArcIdx))) {
      bestArcSteer = DWA_ARC_STEER7[clamp(Math.round(Number(bev.bestFwdArcIdx)), 0, 6)];
      hasBestSteer = true;
    }
    const hasFwd7 = Array.isArray(bev.fwdArcClearM) && bev.fwdArcClearM.length >= 7;
    if (hasFwd7) {
      let scanBestIdx = 3;
      let scanBestM = -1.0;
      for (let ai = 0; ai < 7; ai++) {
        const av = Number(bev.fwdArcClearM[ai]);
        if (Number.isFinite(av) && av > scanBestM) {
          scanBestM = av;
          scanBestIdx = ai;
        }
      }
      if (scanBestM >= 0.0) {
        if (!hasBestClear) {
          bestFwdClearM = clamp(scanBestM, 0.0, bevRangeM);
          hasBestClear = true;
        }
        if (!hasBestSteer) {
          bestArcSteer = DWA_ARC_STEER7[scanBestIdx];
          hasBestSteer = true;
        }
      }
    }

    const hasFs = bev.frontStaticMax !== undefined && bev.frontStaticMax !== null && Number.isFinite(Number(bev.frontStaticMax));
    const fsMax = hasFs ? clamp(Number(bev.frontStaticMax), 0.0, 1.0) : 0.0;
    const hasSt = bev.staticCells !== undefined && bev.staticCells !== null && Number.isFinite(Number(bev.staticCells));
    const staticCells = hasSt ? Number(bev.staticCells) : 0;
    const hasDyn = bev.dynCells !== undefined && bev.dynCells !== null && Number.isFinite(Number(bev.dynCells));
    const dynCells = hasDyn ? Number(bev.dynCells) : 0;
    const hasFar = bev.farCells !== undefined && bev.farCells !== null && Number.isFinite(Number(bev.farCells));
    const farCells = hasFar ? Number(bev.farCells) : 0;
    const hasWaterC = bev.waterCells !== undefined && bev.waterCells !== null && Number.isFinite(Number(bev.waterCells));
    const waterCells = hasWaterC ? Number(bev.waterCells) : 0;

    // Parallax hazard integration (`>= 0.08s` for `< 3.0m`, `>= 0.10s` for `3..12m`)
    const pCells = readFinite(bev.parallaxCells, 0);
    const hasPMin = bev.parallaxFrontMinM !== undefined && bev.parallaxFrontMinM !== null && Number.isFinite(Number(bev.parallaxFrontMinM));
    const pMinM = hasPMin ? Number(bev.parallaxFrontMinM) : 99.0;
    const rawPar = Boolean(pCells >= 6 && hasPMin && pMinM > 0.10 && pMinM < 12.0);
    if (rawPar) {
      state.parallaxDwellSec += dt;
      state.emaParFrontMinM = state.parallaxDwellSec <= (dt * 1.5)
        ? pMinM
        : (0.50 * state.emaParFrontMinM + 0.50 * pMinM);
    } else {
      state.parallaxDwellSec = Math.max(0.0, state.parallaxDwellSec - dt * 3.0);
      if (state.parallaxDwellSec <= 0.0) state.emaParFrontMinM = 32.0;
    }
    const parNeedSec = pMinM < 3.0 ? 0.08 : 0.10;
    const sustainedPar = Boolean(rawPar && (state.parallaxDwellSec + 1e-6) >= parNeedSec);

    // Zero-grid glitch guard: STRICTLY empty grid (`st<4 && dyn<2 && water<2 && fs<0.20 && !l5 && !wp`)
    const isZeroGridGlitch = Boolean(
      rawCmdClearM <= 0.01 &&
      bestFwdClearM <= 0.01 &&
      staticCells < 4 &&
      dynCells < 2 &&
      waterCells < 2 &&
      fsMax < 0.20 &&
      !sustainedPar &&
      bev.l5ContactLocked !== true &&
      bev.wallPinZeroMotion !== true
    );
    const hasAnyOccFields = hasSt || hasDyn || hasFar || hasFs;
    const hasRealObstacle = Boolean(
      !hasAnyOccFields ||
      staticCells >= 4 ||
      dynCells >= 2 ||
      farCells >= 4 ||
      fsMax >= 0.20 ||
      sustainedPar ||
      bev.l5ContactLocked === true ||
      bev.wallPinZeroMotion === true
    );
    const cmdBlockedNow = bev.cmdArcBlocked === true;

    // Unconditional corroborated-hazard clearance check (closes stale `cmdArcBlocked: false` leaks across ALL callers!)
    const hasExplicitCmdArcBlk = bev.cmdArcBlocked === true || bev.cmdArcBlocked === false;
    const bevCorroboratedHazard = Boolean(
      !isZeroGridGlitch && (
        cmdBlockedNow ||
        (hasExplicitCmdArcBlk && (staticCells >= 60 || dynCells >= 40 || fsMax >= 0.30 || bev.l5ContactLocked === true || bev.wallPinZeroMotion === true))
      )
    );
    function computeCorroboratedArcMinM(lxVal) {
      if (!bevCorroboratedHazard) return 99.0;
      const idx = clamp(Math.round((lxVal + 1.0) * 3.0), 0, 6);
      const arcClr = hasFwd7 && Number.isFinite(Number(bev.fwdArcClearM[idx])) ? Number(bev.fwdArcClearM[idx]) : 99.0;
      const ctrClr = hasFwd7 && Number.isFinite(Number(bev.fwdArcClearM[3])) ? Number(bev.fwdArcClearM[3]) : 99.0;
      const cC = hasCmdClear ? rawCmdClearM : 99.0;
      return Math.min(cC, arcClr, Math.abs(lxVal) <= 0.22 ? ctrClr : 99.0);
    }

    if (isZeroGridGlitch || !hasRealObstacle || (!cmdBlockedNow && !sustainedPar)) {
      state.stallRevSec = Math.max(0.0, state.stallRevSec - dt * 3.0);
      // Even when `!cmdBlockedNow && !sustainedPar`, enforce corroborated-hazard <=2.25m & <5.5m R2 clamp!
      if (!isZeroGridGlitch && bevCorroboratedHazard && origR2 > 0.01) {
        const minEff = computeCorroboratedArcMinM(origLx);
        if (minEff <= 2.25) {
          return {
            applied: true,
            steerOverridden: false,
            r2Cut: true,
            r2Capped: true,
            braked: false,
            lx: origLx,
            r2: 0.0,
            l2: origL2,
            r2Cap: 0.0,
            tag: "bev_cbf_r2_cut",
            escalateRev: false,
            effClearM: Number(minEff.toFixed(2)),
            band: "A_critical",
          };
        }
        if (minEff < 5.5 && origR2 > 0.35) {
          return {
            applied: true,
            steerOverridden: false,
            r2Cut: false,
            r2Capped: true,
            braked: false,
            lx: origLx,
            r2: 0.35,
            l2: 0.0,
            r2Cap: 0.35,
            tag: "bev_cbf_r2_cap",
            escalateRev: false,
            effClearM: Number(minEff.toFixed(2)),
            band: "B_danger",
          };
        }
      }
      return {
        applied: false,
        steerOverridden: false,
        r2Cut: false,
        r2Capped: false,
        braked: false,
        lx: origLx,
        r2: origR2,
        l2: origL2,
        r2Cap: 1.0,
        tag: null,
        escalateRev: false,
        effClearM: bevRangeM,
        band: "open",
      };
    }

    const cmdClearM = cmdBlockedNow ? rawCmdClearM : bevRangeM;
    const effClearM = sustainedPar ? Math.min(cmdClearM, state.emaParFrontMinM) : cmdClearM;

    if (effClearM >= 12.0) {
      state.stallRevSec = Math.max(0.0, state.stallRevSec - dt * 3.0);
      return {
        applied: false,
        steerOverridden: false,
        r2Cut: false,
        r2Capped: false,
        braked: false,
        lx: origLx,
        r2: origR2,
        l2: origL2,
        r2Cap: 1.0,
        tag: null,
        escalateRev: false,
        effClearM: Number(effClearM.toFixed(2)),
        band: "open",
      };
    }

    // Pillar 1 — Un-Bypassable Arc-Rejection Steering Override (`lx` CBF)
    let outLx = origLx;
    let steerOverridden = false;
    const speedForSteerCbf = (!hasEgoField && origR2 >= 0.15) || egoSpeed >= 0.03;
    const steerZoneActive = Boolean(
      speedForSteerCbf &&
      hasBestClear &&
      hasBestSteer && (
        effClearM < 5.5 ||
        (egoSpeed >= 0.20 && effClearM < 9.0)
      )
    );
    const minEscapeClearM = effClearM < 2.25
      ? Math.max(4.5, effClearM + 2.5)
      : Math.max(6.5, effClearM + 3.5);
    if (steerZoneActive && bestFwdClearM >= minEscapeClearM) {
      let w = 0.0;
      if (effClearM < 3.0) {
        w = 1.00;
      } else if (effClearM < 5.5) {
        w = 0.90 - 0.10 * ((effClearM - 3.0) / 2.5);
      } else {
        w = 0.80 - 0.15 * ((effClearM - 5.5) / 3.5);
      }
      const blendedLx = Number(clamp(origLx * (1.0 - w) + bestArcSteer * w, -1.0, 1.0).toFixed(4));
      if (Math.abs(blendedLx - origLx) >= 0.08) {
        outLx = blendedLx;
        steerOverridden = true;
      }
    }

    // Pillar 2 — Hard Physics `r2` Ceiling & Speed-Proportional Braking (NEVER bypassed by cooldown!)
    let r2Cap = 1.0;
    let outR2 = origR2;
    let outL2 = origL2;
    let braked = false;
    let band = "open";
    let tag = null;
    let escalateRev = false;

    if (effClearM <= 2.25) {
      band = "A_critical";
      r2Cap = 0.0;
      outR2 = 0.0;
      if ((!hasEgoField || egoSpeed < 0.06) && bestFwdClearM < 4.5) {
        state.stallRevSec += dt;
        if ((state.stallRevSec + 1e-6) >= 0.25) {
          escalateRev = true;
        }
      } else {
        state.stallRevSec = Math.max(0.0, state.stallRevSec - dt * 3.0);
      }
      if (egoSpeed >= 0.12 && fwdBrakeCooldownSec <= 0 && canBrakeFwd) {
        const sevA = clamp((2.25 - effClearM) / 2.25, 0.0, 1.0);
        const l2TargetA = Number(clamp(0.45 + 0.30 * sevA, 0.45, 0.75).toFixed(3));
        if (l2TargetA > outL2) {
          outL2 = l2TargetA;
          braked = true;
        }
        tag = "bev_cbf_emergency_brake";
      } else if (origR2 > 0.02 || steerOverridden) {
        tag = steerOverridden ? "bev_cbf_steer_avoid" : "bev_cbf_r2_cut";
      }
    } else if (effClearM <= 5.5) {
      band = "B_danger";
      state.stallRevSec = Math.max(0.0, state.stallRevSec - dt * 3.0);
      if (egoSpeed >= 0.20) {
        r2Cap = 0.0;
        outR2 = 0.0;
        if (egoSpeed >= 0.24 && fwdBrakeCooldownSec <= 0 && canBrakeFwd && bestFwdClearM < 8.5) {
          const sevB = clamp((5.5 - effClearM) / 3.25, 0.0, 1.0);
          const l2TargetB = Number(clamp(0.30 + 0.25 * sevB, 0.30, 0.55).toFixed(3));
          if (l2TargetB > outL2) {
            outL2 = l2TargetB;
            braked = true;
          }
          tag = "bev_cbf_brake";
        } else if (origR2 > 0.02 || steerOverridden) {
          tag = steerOverridden ? "bev_cbf_steer_avoid" : "bev_cbf_r2_cut";
        }
      } else {
        r2Cap = Number(clamp(0.22 + 0.04 * (effClearM - 2.25), 0.22, 0.35).toFixed(4));
        if (outR2 > r2Cap) {
          outR2 = r2Cap;
        }
        if (steerOverridden) {
          tag = "bev_cbf_steer_avoid";
        } else if ((origR2 - outR2) >= 0.02) {
          tag = "bev_cbf_r2_cap";
        }
      }
    } else {
      band = "C_caution";
      state.stallRevSec = Math.max(0.0, state.stallRevSec - dt * 3.0);
      if (egoSpeed >= 0.24) {
        r2Cap = Number(clamp(0.35 + 0.06 * (effClearM - 5.5), 0.35, 0.74).toFixed(4));
        if (outR2 > r2Cap) {
          outR2 = r2Cap;
        }
      }
      if (steerOverridden) {
        tag = "bev_cbf_steer_avoid";
      } else if ((origR2 - outR2) >= 0.02) {
        tag = "bev_cbf_r2_cap";
      }
    }

    // Final corroborated-arc sanity sweep on the post-CBF `outLx`
    if (bevCorroboratedHazard && outR2 > 0.0) {
      const postMinM = computeCorroboratedArcMinM(outLx);
      if (postMinM <= 2.25 || (cmdBlockedNow && rawCmdClearM <= 2.40)) {
        r2Cap = 0.0;
        outR2 = 0.0;
        if (!tag) tag = "bev_cbf_r2_cut";
      } else if ((postMinM < 5.5 || (cmdBlockedNow && rawCmdClearM < 5.5)) && outR2 > 0.35) {
        r2Cap = Math.min(r2Cap, 0.35);
        outR2 = Math.min(outR2, r2Cap);
        if (!tag) tag = "bev_cbf_r2_cap";
      }
    }

    // Law 4: Structural 0.0000% r2 + l2 mutual exclusion
    if (outL2 > 0.05) {
      outR2 = 0.0;
    } else if (outR2 > 0.05) {
      outL2 = 0.0;
    } else if (outR2 > 0 && outL2 > 0) {
      if (outL2 >= outR2) outR2 = 0.0;
      else outL2 = 0.0;
    }

    const r2Cut = Boolean(r2Cap === 0.0 && origR2 > 0.02);
    const r2Capped = Boolean((origR2 - outR2) >= 0.02);
    const applied = Boolean(steerOverridden || r2Cut || r2Capped || braked || escalateRev);
    return {
      applied: applied,
      steerOverridden: steerOverridden,
      r2Cut: r2Cut,
      r2Capped: r2Capped,
      braked: braked,
      lx: outLx,
      r2: outR2,
      l2: outL2,
      r2Cap: r2Cap,
      tag: tag,
      escalateRev: escalateRev,
      effClearM: Number(effClearM.toFixed(2)),
      band: band,
    };
  }

  function clampRelayForwardActionByBev(obs, rawAct) {
    const out = Object.assign({ lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0, buttons: [], stage: "driving" }, rawAct || {});
    const bev = readObsBev(obs);
    if (!bev || bev.bev3dVoxelActive !== true) return enforceDriveMutex(out);
    const cbf = computeFinalBevSafetyCBF({
      bev: bev,
      state: {},
      dt: 0.04,
      hasEgoField: Boolean(obs && Number.isFinite(Number(obs.egoSpeed))),
      egoSpeed: obs && Number.isFinite(Number(obs.egoSpeed)) ? Number(obs.egoSpeed) : 0.0,
      actLx: Number(out.lx) || 0.0,
      actR2: Number(out.r2) || 0.0,
      actL2: Number(out.l2) || 0.0,
      canBrakeFwd: false,
      fwdBrakeCooldownSec: 0.0,
      isExempt: false,
      hardResetState: false,
    });
    if (cbf.applied) {
      out.r2 = cbf.r2;
      out.l2 = cbf.l2;
    }
    return enforceDriveMutex(out);
  }

  // Shared 15.0s sliding-window reverse budget (`<= 3.80s` soft / `<= 3.90s` hard cap) +
  // ONE shared continuous-reverse burst cap (`<= 2.25s` -> mandatory `>= 0.75s` non-reverse cooldown) across ALL
  // driving & survival callers (`evade_police_sf`, `v230_driving_supervisor`, `unified_lattice_mpc`)!
  function getSharedRevWindowState() {
    let st = globalThis.__FSM_REV_WIN_STATE__;
    if (!st || typeof st !== "object" || !Array.isArray(st.events)) {
      st = {
        events: [],
        clockSec: 0.0,
        cumSec: 0.0,
        lastObsTSec: null,
        lastWallMs: null,
        lastStepDt: 0.05,
        burstSec: 0.0,
        burstCooldownSec: 0.0,
        nonRevGapSec: 0.0,
      };
      globalThis.__FSM_REV_WIN_STATE__ = st;
    }
    if (!Number.isFinite(Number(st.burstSec))) st.burstSec = 0.0;
    if (!Number.isFinite(Number(st.burstCooldownSec))) st.burstCooldownSec = 0.0;
    if (!Number.isFinite(Number(st.nonRevGapSec))) st.nonRevGapSec = 0.0;
    if (st.lastWallMs === undefined) st.lastWallMs = null;
    return st;
  }

  function pruneSharedRevWindow(dtIn, obsTSec) {
    const st = getSharedRevWindowState();
    const nomDt = clamp(readFinite(dtIn, 0.05), 0.0, 0.50);
    let clockAdvanceDt = nomDt;
    let stepTickDt = clamp(nomDt > 0 ? nomDt : 0.05, 0.005, 0.25);
    if (obsTSec !== undefined && obsTSec !== null && Number.isFinite(Number(obsTSec))) {
      const tVal = Number(obsTSec);
      if (st.lastObsTSec !== null && Number.isFinite(Number(st.lastObsTSec))) {
        const delta = tVal - Number(st.lastObsTSec);
        if (delta < -0.5) {
          // New episode / clip `tSec` reset -> flush stale reverse window & burst cleanly
          st.events = [];
          st.cumSec = 0.0;
          st.burstSec = 0.0;
          st.burstCooldownSec = 0.0;
          st.nonRevGapSec = 0.0;
        } else if (Math.abs(delta) < 1e-6) {
          // Duplicate prune on the exact same `obs.tSec` tick -> ZERO double-advance!
          clockAdvanceDt = 0.0;
        } else if (delta >= 0.005 && delta <= 600.0) {
          clockAdvanceDt = delta;
          stepTickDt = clamp(delta <= 0.50 ? delta : readFinite(dtIn, 0.05), 0.005, 0.25);
          if (delta >= 0.75) {
            st.burstSec = 0.0;
            st.burstCooldownSec = Math.max(0.0, st.burstCooldownSec - delta);
            st.nonRevGapSec = delta;
          }
        }
      }
      st.lastObsTSec = tVal;
      st.lastWallMs = null;
    } else if (typeof Date !== "undefined" && typeof Date.now === "function") {
      // Live PS5 JSC lacks `obs.tSec`: use real wall-clock delta when ticks run at live cadence (`>= 8ms`)
      // so nominal 60Hz `obs.dt=0.0167` never under-counts a 39Hz live reverse burst (`E306 c03` 5.63s cure!),
      // while fast offline unit tests (`< 8ms/tick`) stay 100% deterministic using `nomDt`!
      const nowMs = Date.now();
      if (st.lastWallMs !== null && Number.isFinite(Number(st.lastWallMs))) {
        const wallDelta = (nowMs - Number(st.lastWallMs)) / 1000.0;
        if (wallDelta >= 0.008 && wallDelta <= 600.0) {
          if (wallDelta > clockAdvanceDt) clockAdvanceDt = wallDelta;
          if (wallDelta <= 0.50 && wallDelta > stepTickDt) stepTickDt = clamp(wallDelta, 0.005, 0.25);
          if (wallDelta >= 0.75) {
            st.burstSec = 0.0;
            st.burstCooldownSec = Math.max(0.0, st.burstCooldownSec - wallDelta);
            st.nonRevGapSec = wallDelta;
          }
        }
      }
      st.lastWallMs = nowMs;
    }
    st.lastStepDt = stepTickDt;
    st.clockSec = readFinite(st.clockSec, 0.0) + clockAdvanceDt;
    const cutoff = st.clockSec - 15.0;
    while (st.events.length > 0 && st.events[0].t < cutoff) {
      st.events.shift();
    }
    let sum = 0.0;
    for (let i = 0; i < st.events.length; i++) sum += Number(st.events[i].dt) || 0.0;
    st.cumSec = sum;
    return st;
  }

  function recordSharedRevTick(dtIn) {
    const st = getSharedRevWindowState();
    const rawDt = clamp(readFinite(dtIn, 0.05), 0.005, 0.25);
    const dt = clamp(Math.max(rawDt, readFinite(st.lastStepDt, rawDt)), 0.005, 0.25);
    st.events.push({ t: st.clockSec, dt: dt });
    st.cumSec = readFinite(st.cumSec, 0.0) + dt;
    st.burstSec = readFinite(st.burstSec, 0.0) + dt;
    st.nonRevGapSec = 0.0;
    return st.cumSec;
  }

  function recordSharedNonRevTick(dtIn) {
    const st = getSharedRevWindowState();
    const rawDt = clamp(readFinite(dtIn, 0.05), 0.005, 0.25);
    const dt = clamp(Math.max(rawDt, readFinite(st.lastStepDt, rawDt)), 0.005, 0.25);
    st.nonRevGapSec = readFinite(st.nonRevGapSec, 0.0) + dt;
    if ((st.nonRevGapSec + 1e-6) >= 0.35) {
      st.burstSec = 0.0;
    }
    if (st.burstCooldownSec > 0) {
      st.burstCooldownSec = Math.max(0.0, st.burstCooldownSec - dt);
    }
    return st;
  }

  function enforceSharedRevCap(dtIn, obsTSec, isRevNow, opts) {
    const o = opts && typeof opts === "object" ? opts : {};
    const st = o.skipPrune === true ? getSharedRevWindowState() : pruneSharedRevWindow(dtIn, obsTSec);
    const rawDt = clamp(readFinite(dtIn, 0.05), 0.005, 0.25);
    const stepDt = clamp(Math.max(rawDt, readFinite(st.lastStepDt, rawDt)), 0.005, 0.25);
    const burstCap = Number.isFinite(Number(o.burstCapSec)) ? Number(o.burstCapSec) : SHARED_REV_BURST_CAP_SEC;
    const hard15sCap = Number.isFinite(Number(o.hard15sCapSec)) ? Number(o.hard15sCapSec) : SHARED_REV_15S_HARD_CAP_SEC;
    if (!isRevNow) {
      recordSharedNonRevTick(stepDt);
      return {
        allowed: true,
        cut: false,
        reason: null,
        burstSec: st.burstSec,
        burstCooldownSec: st.burstCooldownSec,
        cumSec: st.cumSec,
      };
    }
    if (st.burstCooldownSec > 1e-6) {
      recordSharedNonRevTick(stepDt);
      return {
        allowed: false,
        cut: true,
        reason: "burst_cooldown",
        burstSec: st.burstSec,
        burstCooldownSec: st.burstCooldownSec,
        cumSec: st.cumSec,
      };
    }
    if ((readFinite(st.burstSec, 0.0) + stepDt) > (burstCap + 1e-6)) {
      st.burstSec = 0.0;
      st.burstCooldownSec = Math.max(readFinite(st.burstCooldownSec, 0.0), SHARED_REV_BURST_COOLDOWN_SEC);
      st.nonRevGapSec = stepDt;
      return {
        allowed: false,
        cut: true,
        reason: "burst_cap",
        burstSec: st.burstSec,
        burstCooldownSec: st.burstCooldownSec,
        cumSec: st.cumSec,
      };
    }
    if ((readFinite(st.cumSec, 0.0) + stepDt) > (hard15sCap + 1e-6)) {
      recordSharedNonRevTick(stepDt);
      return {
        allowed: false,
        cut: true,
        reason: "window_15s_cap",
        burstSec: st.burstSec,
        burstCooldownSec: st.burstCooldownSec,
        cumSec: st.cumSec,
      };
    }
    recordSharedRevTick(stepDt);
    return {
      allowed: true,
      cut: false,
      reason: null,
      burstSec: st.burstSec,
      burstCooldownSec: st.burstCooldownSec,
      cumSec: st.cumSec,
    };
  }

  globalThis.__FSM_BEV_CBF__ = {
    SHARED_REV_BURST_CAP_SEC: SHARED_REV_BURST_CAP_SEC,
    SHARED_REV_BURST_COOLDOWN_SEC: SHARED_REV_BURST_COOLDOWN_SEC,
    SHARED_REV_15S_LIMIT_SEC: SHARED_REV_15S_LIMIT_SEC,
    SHARED_REV_15S_HARD_CAP_SEC: SHARED_REV_15S_HARD_CAP_SEC,
    computeFinalBevSafetyCBF: computeFinalBevSafetyCBF,
    clampRelayForwardActionByBev: clampRelayForwardActionByBev,
    enforceDriveMutex: enforceDriveMutex,
    getSharedRevWindowState: getSharedRevWindowState,
    pruneSharedRevWindow: pruneSharedRevWindow,
    recordSharedRevTick: recordSharedRevTick,
    recordSharedNonRevTick: recordSharedNonRevTick,
    enforceSharedRevCap: enforceSharedRevCap,
  };
})();
