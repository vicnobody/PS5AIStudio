// opt_a_legacy_fallback.js — Frozen Pre-BEV-V3.7 & Toggle-Ablation Legacy Fallback (FSM v230 Strangler-Fig)
// Live BEV V3.7/V3.8a driving routes 100% through v230_driving_supervisor.js (Topo -> Lattice MPC -> Single CBF).
// opt_a_toggle_shield.js — Toggleable Option A driving safety shield for Minimal Core v0.1
// Delegates shared 3-in-1 corridor fusion, egoSpeed stuck predicate, high-speed steer cap & switch-seat gating
// to globalThis.__FSM_DRIVING_CORE__ (defined in rule_toggles.js).

(function () {
  const DRIVING_TOGGLE_KEYS = [
    "crashCutBrake",
    "upperHoodShield",
    "phantomL2Filter",
    "oodCaution",
    "throttleFloor",
    "blockVehicleBailout",
    "bumperUnstuck",
  ];

  // Epoch 10 Mid-Run Hotfix #1 — Pure-CPU Turn-by-Turn GPS Arrow HUD Reader (`0.14ms` CPU, 0 Swift rebuild!):
  // Compensates for Swift `minimapGpsConf=0` on GTA VI's neon-cyan Pay 'n' Spray route by reading the game's
  // own bright cyan turn-arrow box `[0.138, 0.670, 0.178, 0.752]` (`右轉 [↱]` vs `左轉 [↰]`):
  //   RIGHT: onRight=1.0000 / onRight2=0.7773 vs onLeft=0.7503 vs maxNeg=0.1800
  //   LEFT : onLeft =1.0000                   vs onRight=0.7503 vs maxNeg=0.2639
  const GPS_HUD_TURN_RIGHT_SIG = {
    id: "gps_hud_turn_right_v1",
    version: 1,
    roi: [0.138, 0.67, 0.178, 0.752],
    defaultRoi: [0.138, 0.67, 0.178, 0.752],
    gateBase: 1.0,
    brightCoreTarget: 0.55,
    brightCoreThreshold: 0.7200000286102295,
    matchThreshold: 0.64,
    lockThreshold: 0.8,
    weakThreshold: 0.58,
    patchSize: 12,
    peakNorm: [0.1664, 0.7194],
    weights: { patchNCC: 0.82, brightCore: 0.18, chromaTint: 0.0, radialContrast: 0.0 },
    chromaTint: { minLuma: 0.30000001192092896, minRG: 9, refRatio: 0.0381, hotRedMinR: 135, hotRedMinRG: 24, hotRedMinLuma: 0.25, minBG: -4, targetRatio: 0.20000000298023224 },
    radialContrast: { rOuterFracH: 0.08, refContrast: 0.0571, midWeight: 0.4000000059604645, targetContrast: 0.42, rCoreFracH: 0.02, refInnerLuma: 0.6848, rMidFracH: 0.05, refOuterLuma: 0.5897, outerWeight: 0.6000000238418579, refMidLuma: 0.6864 },
    patchLuma: [
      -0.3196, -0.3196, 0.0984, 0.0749, 0.0931, 0.0843, -0.4594, -0.5572, -0.5572, -0.5572, -0.5572, -0.5572,
      -0.3196, -0.3196, 0.0984, 0.0749, 0.0931, 0.0843, -0.4594, -0.5572, -0.5572, -0.5572, -0.5572, -0.5572,
      -1.8971, -1.8971, 1.0946, 1.0689, 1.047, 1.1061, 0.8016, -0.5958, -0.5958, -0.5958, -0.5958, -0.5958,
      -2.1102, -2.1102, 1.3804, 1.0663, 1.074, 1.0964, 1.1298, -0.2208, -0.2208, -0.2208, -0.2208, -0.2208,
      -2.1306, -2.1306, 1.3976, 1.0644, 0.8574, 1.2933, 1.0809, -0.4862, -0.4862, -0.4862, -0.4862, -0.4862,
      -2.1481, -2.1481, 1.352, 1.106, 0.2879, 0.4308, 1.1023, -0.1756, -0.1756, -0.1756, -0.1756, -0.1756,
      -2.1069, -2.1069, 1.3164, 1.1023, 0.3078, 1.1209, 1.0508, 0.0937, 0.0937, 0.0937, 0.0937, 0.0937,
      -2.092, -2.092, 1.3666, 1.0873, 1.1209, 1.091, 1.1054, 0.058, 0.058, 0.058, 0.058, 0.058,
      -1.84, -1.84, 1.2188, 1.0694, 1.0719, 1.0539, 0.7996, 0.0514, 0.0514, 0.0514, 0.0514, 0.0514,
      -1.84, -1.84, 1.2188, 1.0694, 1.0719, 1.0539, 0.7996, 0.0514, 0.0514, 0.0514, 0.0514, 0.0514,
      -1.84, -1.84, 1.2188, 1.0694, 1.0719, 1.0539, 0.7996, 0.0514, 0.0514, 0.0514, 0.0514, 0.0514,
      -1.84, -1.84, 1.2188, 1.0694, 1.0719, 1.0539, 0.7996, 0.0514, 0.0514, 0.0514, 0.0514, 0.0514,
    ],
  };

  const GPS_HUD_TURN_LEFT_SIG = {
    id: "gps_hud_turn_left_v1",
    version: 1,
    roi: [0.138, 0.67, 0.178, 0.752],
    defaultRoi: [0.138, 0.67, 0.178, 0.752],
    gateBase: 1.0,
    brightCoreTarget: 0.55,
    brightCoreThreshold: 0.7200000286102295,
    matchThreshold: 0.64,
    lockThreshold: 0.8,
    weakThreshold: 0.58,
    patchSize: 12,
    peakNorm: [0.1664, 0.7194],
    weights: { patchNCC: 0.82, brightCore: 0.18, chromaTint: 0.0, radialContrast: 0.0 },
    chromaTint: { minLuma: 0.30000001192092896, minRG: 9, refRatio: 0, hotRedMinR: 135, hotRedMinRG: 24, hotRedMinLuma: 0.25, minBG: -4, targetRatio: 0.20000000298023224 },
    radialContrast: { refOuterLuma: 0.4951, refContrast: 0.0687, targetContrast: 0.42, refInnerLuma: 0.6095, rCoreFracH: 0.02, refMidLuma: 0.6553, rMidFracH: 0.05, midWeight: 0.4000000059604645, outerWeight: 0.6000000238418579, rOuterFracH: 0.08 },
    patchLuma: [
      -0.9622, -0.9622, -0.7013, -0.6327, -0.6184, -0.5904, -0.9085, -0.9594, -0.9594, -0.9594, -0.9594, -0.9594,
      -0.9622, -0.9622, -0.7013, -0.6327, -0.6184, -0.5904, -0.9085, -0.9594, -0.9594, -0.9594, -0.9594, -0.9594,
      -0.3437, -0.3437, 1.5269, 1.4493, 1.4249, 1.4233, 0.9964, -0.8794, -0.8794, -0.8794, -0.8794, -0.8794,
      -0.5016, -0.5016, 1.5384, 1.4405, 1.4339, 1.4333, 1.5151, -0.867, -0.867, -0.867, -0.867, -0.867,
      -0.4875, -0.4875, 1.5526, 0.7988, -0.7274, 0.6845, 1.5111, -0.923, -0.923, -0.923, -0.923, -0.923,
      -0.454, -0.454, 1.5515, 1.4138, 1.4193, -1.063, 1.5145, -0.7494, -0.7494, -0.7494, -0.7494, -0.7494,
      -0.4245, -0.4245, 1.5843, 1.4383, 1.4357, 0.1713, 1.5411, -0.6279, -0.6279, -0.6279, -0.6279, -0.6279,
      -0.4167, -0.4167, 1.5512, 1.4451, 1.4413, 1.4393, 1.4988, -0.5771, -0.5771, -0.5771, -0.5771, -0.5771,
      -0.4629, -0.4629, 1.5767, 1.4496, 1.4827, 1.4773, 1.0327, -0.6018, -0.6018, -0.6018, -0.6018, -0.6018,
      -0.4629, -0.4629, 1.5767, 1.4496, 1.4827, 1.4773, 1.0327, -0.6018, -0.6018, -0.6018, -0.6018, -0.6018,
      -0.4629, -0.4629, 1.5767, 1.4496, 1.4827, 1.4773, 1.0327, -0.6018, -0.6018, -0.6018, -0.6018, -0.6018,
      -0.4629, -0.4629, 1.5767, 1.4496, 1.4827, 1.4773, 1.0327, -0.6018, -0.6018, -0.6018, -0.6018, -0.6018,
    ],
  };

  const GPS_HUD_BLIND_PROBE_SIG = {
    id: "gps_hud_blind_probe_v1",
    roi: [0.02, 0.02, 0.08, 0.08],
    gateBase: 1.0,
    patchSize: 4,
    patchLuma: [1, -1, 1, -1, -1, 1, -1, 1, 1, -1, 1, -1, -1, 1, -1, 1],
    weights: { patchNCC: 1.0, brightCore: 0.0, chromaTint: 0.0, radialContrast: 0.0 },
  };

  function readGpsTurnHudHint(ctx, obs) {
    const empty = { active: false, steer: 0.0, rightScore: 0.0, leftScore: 0.0 };
    if (!ctx || !ctx.cv || typeof ctx.cv.match !== "function") return empty;
    const s1 = String((obs && (obs.s1 || obs.s1State)) || "");
    if (s1 === "menu" || s1 === "map" || s1 === "loading" || s1 === "cutscene" || s1 === "in_water") return empty;
    let rSc = 0.0;
    let lSc = 0.0;
    try {
      rSc = Number(ctx.cv.match(GPS_HUD_TURN_RIGHT_SIG.roi, GPS_HUD_TURN_RIGHT_SIG)) || 0.0;
      lSc = Number(ctx.cv.match(GPS_HUD_TURN_LEFT_SIG.roi, GPS_HUD_TURN_LEFT_SIG)) || 0.0;
      const topSc = Math.max(rSc, lSc);
      if (topSc < 0.62) return { active: false, steer: 0.0, rightScore: rSc, leftScore: lSc };
      // Reject blind constant test matchers
      const probe = Number(ctx.cv.match(GPS_HUD_BLIND_PROBE_SIG.roi, GPS_HUD_BLIND_PROBE_SIG)) || 0.0;
      if (probe >= topSc - 0.08 && probe >= 0.45) return empty;
    } catch (err) {
      if (typeof globalThis.__FSM_IS_FATAL_WATCHDOG_ERROR__ === "function" ? globalThis.__FSM_IS_FATAL_WATCHDOG_ERROR__(err) : (err && /K7_NATIVE_MATCH_BUDGET_EXCEEDED|FSM_ZERO_YIELD_WATCHDOG/.test(String(err.message || err)))) throw err;
      return empty;
    }
    let steer = 0.0;
    if (rSc >= 0.64 && rSc >= lSc + 0.08) {
      steer = 0.78;
    } else if (lSc >= 0.64 && lSc >= rSc + 0.08) {
      steer = -0.78;
    }
    return { active: true, steer: steer, rightScore: rSc, leftScore: lSc };
  }

  globalThis.__FSM_GPS_TURN_HUD__ = {
    GPS_HUD_TURN_RIGHT_SIG: GPS_HUD_TURN_RIGHT_SIG,
    GPS_HUD_TURN_LEFT_SIG: GPS_HUD_TURN_LEFT_SIG,
    readGpsTurnHudHint: readGpsTurnHudHint,
  };

  function core() {
    return globalThis.__FSM_DRIVING_CORE__;
  }

  function clamp(v, lo, hi) {
    return v < lo ? lo : (v > hi ? hi : v);
  }

  function readObsBevTop(o) {
    if (!o || typeof o !== "object") return null;
    if (o.bev && typeof o.bev === "object") return o.bev;
    if (o.bev25cm && typeof o.bev25cm === "object") return o.bev25cm;
    return null;
  }

  function readAudioPeakVal(obs, key) {
    if (!obs || !obs.audio || typeof obs.audio !== "object" || obs.audio.active !== true) return 0.0;
    const raw = obs.audio[key];
    return (raw !== undefined && raw !== null && Number.isFinite(Number(raw))) ? Number(raw) : 0.0;
  }

  /**
   * FSM v218 (#2096 Gentle Controlled Blind Reverse):
   * Softens blind reverse creep from `0.72..0.90` -> `0.24..0.44`:
   * - Unknown rear clearance OR `bestRevClearM < 2.0m`: starts gently at `0.36`.
   * - Confirmed rear clearance `bestRevClearM >= 2.0m`: starts gently at `0.42`.
   * - Dynamically tapers to `0.24–0.30` once the vehicle begins rolling backward
   *   (`egoSpeed >= 0.08 || flowMagMean >= 0.014 || minimapDiff >= 3.5`).
   * Forward emergency braking (`crashCutBrake`, `upper_hood_brake`, `proactive_depth_avoid`,
   * `bev_pre_impact_cutoff`, `quay_water_cliff_brake_rev`) is NEVER passed through this helper!
   */
  function computeControlledReverseL2(obs, bev, baseL2) {
    const o = obs && typeof obs === "object" ? obs : {};
    const b = (bev && typeof bev === "object") ? bev : readObsBevTop(o);
    const hasRevClear = Boolean(
      b &&
      b.bestRevClearM !== undefined &&
      b.bestRevClearM !== null &&
      Number.isFinite(Number(b.bestRevClearM))
    );
    const revClearM = hasRevClear ? Number(b.bestRevClearM) : 0.0;
    const rearClearOk = Boolean(hasRevClear && revClearM >= 2.0);
    const startL2 = rearClearOk ? 0.42 : 0.36;
    const hasSpd = o.egoSpeed !== undefined && o.egoSpeed !== null && Number.isFinite(Number(o.egoSpeed));
    const spd = hasSpd ? Number(o.egoSpeed) : 0.0;
    const hasFl = o.flowMagMean !== undefined && o.flowMagMean !== null && Number.isFinite(Number(o.flowMagMean));
    const fl = hasFl ? Number(o.flowMagMean) : 0.0;
    const hasMm = o.minimapDiff !== undefined && o.minimapDiff !== null && Number.isFinite(Number(o.minimapDiff));
    const mm = hasMm ? Number(o.minimapDiff) : 0.0;
    const rollingBackNow = Boolean(spd >= 0.08 || fl >= 0.014 || mm >= 3.5);
    let outL2 = startL2;
    if (rollingBackNow) {
      const rollMetric = Math.max(spd, fl * 6.0, mm * 0.025);
      const spdFrac = clamp((rollMetric - 0.08) / 0.14, 0.0, 1.0);
      const hiRoll = rearClearOk ? 0.30 : 0.28;
      const loRoll = rearClearOk ? 0.26 : 0.24;
      outL2 = hiRoll - (hiRoll - loRoll) * spdFrac;
    }
    const maxCap = (baseL2 !== undefined && baseL2 !== null && Number.isFinite(Number(baseL2)))
      ? Math.min(0.44, Math.max(0.24, Number(baseL2)))
      : 0.44;
    return Number(clamp(outL2, 0.24, maxCap).toFixed(3));
  }

  /**
   * FSM v218 (#2096 Rear-Impact Instant Reverse Cut):
   * Immediately cuts `l2 = 0` and ends an active reverse burst if:
   *  (A) Audio V3.4 detects a genuine NEW rear impact (`crashImpactPeak1s >= 0.40`) or scrape
   *      (`scrapePeak1s >= 0.35`) after `>= 0.25s` of reversing (ignoring a lingering pre-reverse front-hit peak), OR
   *  (B) Reverse stalls with zero rear clearance (`bestRevClearM <= 0.75m`) for `>= 0.60s`.
   */
  function checkRearImpactReverseCut(obs, bev, revElapsedSec, revRearStallSec, startCrashPeak1s, startScrapePeak1s) {
    const o = obs && typeof obs === "object" ? obs : {};
    const b = (bev && typeof bev === "object") ? bev : readObsBevTop(o);
    const elSec = Number(revElapsedSec) || 0.0;
    const stallSec = Number(revRearStallSec) || 0.0;
    const baseCr = Number(startCrashPeak1s) || 0.0;
    const baseSc = Number(startScrapePeak1s) || 0.0;
    if (o.audio && typeof o.audio === "object" && o.audio.active === true && (elSec + 1e-6) >= 0.25) {
      const rawCr = readAudioPeakVal(o, "crashImpact");
      const pkCr = readAudioPeakVal(o, "crashImpactPeak1s");
      const rawSc = readAudioPeakVal(o, "scrape");
      const pkSc = readAudioPeakVal(o, "scrapePeak1s");
      const newCrashHit = Boolean(
        rawCr >= 0.40 ||
        (pkCr >= 0.40 && (baseCr < 0.35 || pkCr > baseCr + 0.05 || elSec >= 1.05))
      );
      const newScrapeHit = Boolean(
        rawSc >= 0.35 ||
        (pkSc >= 0.35 && (baseSc < 0.30 || pkSc > baseSc + 0.05 || elSec >= 1.05))
      );
      if (newCrashHit) return { cut: true, reason: "rear_audio_crash" };
      if (newScrapeHit) return { cut: true, reason: "rear_audio_scrape" };
    }
    const hasRevC = Boolean(
      b &&
      b.bestRevClearM !== undefined &&
      b.bestRevClearM !== null &&
      Number.isFinite(Number(b.bestRevClearM))
    );
    if (hasRevC && Number(b.bestRevClearM) <= 0.75 && (elSec + 1e-6) >= 0.60 && (stallSec + 1e-6) >= 0.60) {
      return { cut: true, reason: "rear_zero_clear_stall" };
    }
    return { cut: false, reason: "" };
  }

  /**
   * FSM v218 (#2097 R3 Rear-View Distance Peek Planner):
   * Uses live 180° rear-camera BEV/depth readings sampled during `0.15s..0.45s` of holding `R3`:
   *   - 180° mirror kinematics: `avgLeftM` (left of rear-view screen) = car's RIGHT (passenger side)
   *     -> reversing with `lx > 0` swings the rear bumper toward car's RIGHT (into `avgLeftM`).
   *     `avgRightM` (right of rear-view screen) = car's LEFT (driver side)
   *     -> reversing with `lx < 0` swings the rear bumper toward car's LEFT (into `avgRightM`).
   *   - Blocked rear (`<= 1.20m` or `frontStaticMax >= 0.70`): skips reverse for open-flank pullout if
   *     forward flank `>= 2.50m`, else ultra-gentle `l2 <= 0.26` creep for `<= 0.45s`.
   *   - Open rear (`>= 2.20m`): controlled gentle reverse (`l2 <= 0.42`, tapering `0.26–0.30` once rolling)
   *     with duration scaled proportionally to measured `measuredClearM`, steering toward wider rear side.
   */
  function planReverseFromRearPeek(p) {
    const x = p && typeof p === "object" ? p : {};
    const hasSamples = (Number(x.sampleCount) || 0) > 0;
    const clearM = hasSamples && Number.isFinite(Number(x.measuredClearM)) ? clamp(Number(x.measuredClearM), 0.0, 12.0) : 1.50;
    const fsMax = hasSamples && Number.isFinite(Number(x.measuredFs)) ? clamp(Number(x.measuredFs), 0.0, 1.0) : 0.0;
    const avgL = hasSamples && Number.isFinite(Number(x.avgLeftM)) ? Number(x.avgLeftM) : 0.0;
    const avgR = hasSamples && Number.isFinite(Number(x.avgRightM)) ? Number(x.avgRightM) : 0.0;
    const fallbackSteer = Number.isFinite(Number(x.pendingRevSteer)) ? clamp(Number(x.pendingRevSteer), -0.95, 0.95) : 0.0;
    const fallbackDur = Number.isFinite(Number(x.pendingRevDur)) ? clamp(Number(x.pendingRevDur), 0.45, 3.0) : 1.35;
    const fwdBfc = Number.isFinite(Number(x.forwardBfc)) ? Number(x.forwardBfc) : 0.0;
    const fwdSteer = Number.isFinite(Number(x.forwardBestArcSteer)) ? clamp(Number(x.forwardBestArcSteer), -1.0, 1.0) : 0.0;

    // 180° mirrored rear-view steer: left of rear screen = car RIGHT -> lx > 0 swings tail right into open space!
    const steerFromRear = (hasSamples && Math.abs(avgL - avgR) >= 0.50)
      ? (avgL > avgR ? 0.78 : -0.78)
      : fallbackSteer;

    if (clearM <= 1.20 || fsMax >= 0.70) {
      if (fwdBfc >= 2.50 && Math.abs(fwdSteer) >= 0.20) {
        return {
          action: "flank_pullout",
          pulloutSteer: Number(clamp(fwdSteer * 0.85, -0.85, 0.85).toFixed(4)),
          pulloutR2: 0.36,
          pulloutDur: 0.85,
          revL2Cap: 0.0,
          revDur: 0.0,
          revSteer: 0.0,
          measuredClearM: Number(clearM.toFixed(2)),
        };
      }
      return {
        action: "ultra_gentle_rev",
        revL2Cap: 0.26,
        revDur: 0.45,
        revSteer: steerFromRear,
        measuredClearM: Number(clearM.toFixed(2)),
      };
    }
    if (clearM >= 2.20) {
      const scaledDur = clamp(0.85 + (clearM - 2.20) * 0.25, 0.90, Math.min(Math.max(fallbackDur, 1.35), 2.20));
      return {
        action: "controlled_rev",
        revL2Cap: 0.42,
        revDur: Number(scaledDur.toFixed(3)),
        revSteer: steerFromRear,
        measuredClearM: Number(clearM.toFixed(2)),
      };
    }
    const modDur = clamp(clearM * 0.45, 0.55, 1.00);
    return {
      action: "controlled_rev",
      revL2Cap: 0.36,
      revDur: Number(modDur.toFixed(3)),
      revSteer: steerFromRear,
      measuredClearM: Number(clearM.toFixed(2)),
    };
  }

  function canEmitR3RearPeek(cfg) {
    if (cfg && cfg.enableRearLookR3Peek === false) return false;
    const ov = globalThis.__FSM_OVERRIDES__;
    const drvMask = ov && ov.stageMasks && ov.stageMasks.driving;
    if (drvMask && Array.isArray(drvMask.allowButtons) && drvMask.allowButtons.indexOf("r3") >= 0) {
      return true;
    }
    return Boolean(cfg && cfg.enableRearLookR3Peek === true);
  }

  /**
   * FSM v219 (#2114 — Stage 0 Wide-Range `32m × ±12m` Early-Horizon Smooth Avoidance + Real `BEV V3.5` Parallax Hazard):
   * 100% backward-compatible on BOTH `16m` (`V3.3`/`V3.4`) and `32m` (`V3.5-parallax-32m`):
   *  - Computes dynamic safe horizon `safeHorizonM = min(dwaHorizonM, clamp(egoSpeed * 38.0, 9.0, 24.0))` on 32m BEV
   *    (preserving legacy `10..14m` curve on 16m BEV for bit-clean Pit Stop 252/253/254 parity).
   *  - Integrates `bev.parallaxFrontMinM` (`parallaxCells >= 6`, finite `(0.10, 14.0)m`) with conservative `>= 0.12s`
   *    hysteresis so single-frame speckles never cause false brake taps on clean roads while chain-link fences / low
   *    concrete barriers trigger authoritative early pre-slowing & steering!
   *  - Open bypass arc (`bestFwdClearM >= effCmdClearM + 3.5m` on 32m / `+2.2m` on 16m): smoothly feathers `r2`
   *    and blends steer toward `bestArcSteer` (`l2 = 0`, NEVER slamming `l2` unless `< 7.5m` or `TTC < 1.3s`).
   *  - All forward arcs pinched `< 12.0m` at `egoSpeed >= 0.25` (or imminent parallax barrier `< 7.5m`):
   *    coasts/feathers `r2` in `7.5..12.0m`, and cuts `r2 = 0` + applies gentle progressive `l2` (`0.24..0.56`)
   *    below `< 7.5m` or `TTC < 1.3s` with strict ZERO `r2 + l2` overlap!
   */
  function computeStage0HorizonAvoidance(p) {
    const x = p && typeof p === "object" ? p : {};
    const bev = x.bev && typeof x.bev === "object" ? x.bev : null;
    const state = x.state && typeof x.state === "object" ? x.state : {};
    const dt = clamp(Number(x.dt) || 0.033, 0.005, 0.10);
    const egoSpeed = Number.isFinite(Number(x.egoSpeed)) ? Number(x.egoSpeed) : 0.0;
    const origR2 = clamp(Number(x.actR2) || 0.0, 0.0, 1.0);
    const origLx = clamp(Number(x.actLx) || 0.0, -1.0, 1.0);
    const fallbackLx = clamp(Number(x.fallbackLx) || origLx, -1.0, 1.0);
    const motion = Number.isFinite(Number(x.motion)) ? Number(x.motion) : 0.0;
    const gpsConf = Number.isFinite(Number(x.gpsConf)) ? Number(x.gpsConf) : 0.0;
    const navSteer = Number.isFinite(Number(x.navSteer)) ? Number(x.navSteer) : 0.0;
    const canBrakeFwd = x.canBrakeFwd !== false;
    const fwdBrakeCooldownSec = Number.isFinite(Number(x.fwdBrakeCooldownSec)) ? Number(x.fwdBrakeCooldownSec) : 0.0;
    const movingForBrake = x.movingForBrake !== undefined ? Boolean(x.movingForBrake) : (motion >= 3.5);

    if (!bev) {
      return { r2: origR2, l2: 0.0, lx: origLx, tag: null, parallaxConfirmed: false, effCmdClearM: 16.0 };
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
    const hasHalfW = bev.bevHalfWidthM !== undefined && bev.bevHalfWidthM !== null && Number.isFinite(Number(bev.bevHalfWidthM));
    const bevHalfWidthM = hasHalfW
      ? clamp(Number(bev.bevHalfWidthM), 5.0, 16.0)
      : (isV35 ? 12.0 : 6.0);
    const dwaHorizonM = clamp(rawDwaH, 5.5, bevRangeM);

    const ARC_GEO_MAX_M = bevHalfWidthM >= 10.0
      ? [15.0, 18.0, 24.5, 28.0, 24.5, 18.0, 15.0]
      : [8.25, 9.25, 12.25, 13.50, 12.25, 9.25, 8.25];
    const DWA_ARC_STEER7 = [-1.0, -0.654, -0.327, 0.0, 0.327, 0.654, 1.0];

    const hasCmdClearS0 = bev.cmdArcClearM !== undefined && bev.cmdArcClearM !== null && Number.isFinite(Number(bev.cmdArcClearM));
    const rawCmdClearM = hasCmdClearS0 ? clamp(Number(bev.cmdArcClearM), 0.0, bevRangeM) : bevRangeM;
    const cmdArcIdx = (
      bev.cmdArcIdx !== undefined &&
      bev.cmdArcIdx !== null &&
      Number.isFinite(Number(bev.cmdArcIdx))
    )
      ? clamp(Math.round(Number(bev.cmdArcIdx)), 0, 6)
      : clamp(Math.round(fallbackLx * 3.0 + 3.0), 0, 6);
    const arcGeoCapM = Math.min(dwaHorizonM, ARC_GEO_MAX_M[cmdArcIdx]) - 0.50;
    const cmdArcUnblocked = Boolean(
      bev.cmdArcBlocked === false ||
      (bev.cmdArcBlocked !== true && rawCmdClearM >= arcGeoCapM)
    );
    const cmdClearM = cmdArcUnblocked ? bevRangeM : rawCmdClearM;

    // Pillar 2: Real BEV V3.5 Parallax Hazard Integration (`parallaxCells >= 6 && parallaxFrontMinM < 14m`) with >=0.12s hysteresis!
    const pCells = (bev.parallaxCells !== undefined && bev.parallaxCells !== null && Number.isFinite(Number(bev.parallaxCells)))
      ? Number(bev.parallaxCells) : 0;
    const hasPMin = Boolean(
      bev.parallaxFrontMinM !== undefined &&
      bev.parallaxFrontMinM !== null &&
      Number.isFinite(Number(bev.parallaxFrontMinM))
    );
    const pMinM = hasPMin ? Number(bev.parallaxFrontMinM) : 99.0;
    const rawParallaxHazard = Boolean(pCells >= 6 && hasPMin && pMinM > 0.10 && pMinM < 14.0);
    if (!Number.isFinite(Number(state.parallaxHazardDwellSec))) state.parallaxHazardDwellSec = 0.0;
    if (!Number.isFinite(Number(state.emaParallaxFrontMinM))) state.emaParallaxFrontMinM = 32.0;
    if (!Number.isFinite(Number(state.pinchBrakeDwellSec))) state.pinchBrakeDwellSec = 0.0;
    if (rawParallaxHazard) {
      state.parallaxHazardDwellSec += dt;
      state.emaParallaxFrontMinM = state.parallaxHazardDwellSec <= (dt * 1.5)
        ? pMinM
        : (0.55 * state.emaParallaxFrontMinM + 0.45 * pMinM);
    } else {
      state.parallaxHazardDwellSec = Math.max(0.0, state.parallaxHazardDwellSec - dt * 3.0);
      if (state.parallaxHazardDwellSec <= 0.0) state.emaParallaxFrontMinM = 32.0;
    }
    const parNeedSecS0 = pMinM < 3.0 ? 0.08 : 0.12;
    const parallaxConfirmed = Boolean(
      rawParallaxHazard &&
      (state.parallaxHazardDwellSec + 1e-6) >= parNeedSecS0
    );
    const effCmdClearM = parallaxConfirmed ? Math.min(cmdClearM, state.emaParallaxFrontMinM) : cmdClearM;

    // Dynamic safe lookahead: 32m uses `clamp(egoSpeed * 38.0, 9.0, 24.0)` capped by `dwaHorizonM`;
    // 16m preserves proven `clamp(10.0 + (egoSpeed - 0.24) * 14.0, 10.0, 14.0)`.
    const safeHorizonM = isV35
      ? Math.min(dwaHorizonM, clamp(egoSpeed * 38.0, 9.0, 24.0))
      : Math.min(dwaHorizonM, clamp(10.0 + (egoSpeed - 0.24) * 14.0, 10.0, 14.0));

    if ((Number(state.nearDwellSec) || 0) <= 0.0 && effCmdClearM >= safeHorizonM) {
      state.emaCmdClearM = Math.max(Number(state.emaCmdClearM) || bevRangeM, effCmdClearM);
    } else {
      const prevEma = Number.isFinite(Number(state.emaCmdClearM)) ? Number(state.emaCmdClearM) : bevRangeM;
      const alphaCmd = effCmdClearM < prevEma ? 0.28 : 0.55;
      state.emaCmdClearM = prevEma + alphaCmd * (effCmdClearM - prevEma);
    }

    const hasBevOccSupport = Boolean(
      (Number(bev.farCells) || 0) > 0 ||
      (Number(bev.staticCells) || 0) >= 4 ||
      (Number(bev.dynCells) || 0) >= 2 ||
      parallaxConfirmed
    );

    // Best forward arc across `fwdArcClearM[7]` / `bestFwdClearM`
    let bestClearM = Number.isFinite(Number(bev.bestFwdClearM))
      ? clamp(Number(bev.bestFwdClearM), 0.0, bevRangeM)
      : effCmdClearM;
    let bestArcSteer = Number.isFinite(Number(bev.bestArcSteer))
      ? clamp(Number(bev.bestArcSteer), -1.0, 1.0)
      : (Number.isFinite(Number(bev.bestFwdArcIdx))
        ? DWA_ARC_STEER7[clamp(Math.round(Number(bev.bestFwdArcIdx)), 0, 6)]
        : 0.0);
    if (Array.isArray(bev.fwdArcClearM) && bev.fwdArcClearM.length >= 7) {
      let scanBestIdx = 3;
      let scanBestM = -1.0;
      for (let ai = 0; ai < 7; ai++) {
        const av = Number(bev.fwdArcClearM[ai]);
        if (Number.isFinite(av) && av > scanBestM) {
          scanBestM = av;
          scanBestIdx = ai;
        }
      }
      if (scanBestM >= 0.0 && !Number.isFinite(Number(bev.bestFwdClearM))) {
        bestClearM = clamp(scanBestM, 0.0, bevRangeM);
      }
      if (scanBestM >= 0.0 && !Number.isFinite(Number(bev.bestArcSteer)) && !Number.isFinite(Number(bev.bestFwdArcIdx))) {
        bestArcSteer = DWA_ARC_STEER7[scanBestIdx];
      }
    }
    const clearAdvM = bestClearM - effCmdClearM;
    const minBypassAdvM = isV35 ? 3.5 : 2.2;
    const hasOpenBypassArc = Boolean(clearAdvM >= minBypassAdvM && Math.abs(bestArcSteer) >= 0.20);
    const minTtcSec = (
      bev.minTtcSec !== undefined &&
      bev.minTtcSec !== null &&
      Number.isFinite(Number(bev.minTtcSec)) &&
      Number(bev.minTtcSec) > 0.0
    )
      ? Number(bev.minTtcSec) : 99.0;

    // Smooth steer bias toward open bypass arc (`|Δlx| <= 0.34` on 32m, `<= 0.18` on 16m)
    const steerMaxM = isV35 ? Math.min(safeHorizonM, 24.0) : 11.0;
    const maxBias = isV35 ? 0.34 : 0.18;
    const biasRate = isV35 ? 1.35 : 0.90;
    if (hasOpenBypassArc && effCmdClearM <= steerMaxM && hasBevOccSupport) {
      state.biasDwellSec = (Number(state.biasDwellSec) || 0.0) + dt;
    } else {
      state.biasDwellSec = Math.max(0.0, (Number(state.biasDwellSec) || 0.0) - dt * 2.5);
    }
    let biasTarget = 0.0;
    if ((state.biasDwellSec + 1e-6) >= 0.20 && hasOpenBypassArc && effCmdClearM <= steerMaxM && hasBevOccSupport) {
      const conflictsGps = Boolean(gpsConf >= 0.45 && Math.abs(navSteer) >= 0.20 && (bestArcSteer * navSteer) < 0);
      const conflictsDelib = Boolean(Math.abs(origLx) >= 0.30 && (bestArcSteer * origLx) < 0);
      if (!conflictsGps && !conflictsDelib) {
        const biasGain = clamp((clearAdvM - minBypassAdvM) / (isV35 ? 6.5 : 5.0), 0.0, 1.0);
        const urgBoost = isV35 ? clamp((safeHorizonM - effCmdClearM) / Math.max(4.0, safeHorizonM - 6.0), 0.35, 1.0) : 1.0;
        biasTarget = clamp(bestArcSteer * maxBias * Math.max(biasGain, isV35 ? urgBoost * 0.75 : 0.0), -maxBias, maxBias);
      }
    }
    const effDtBias = clamp(dt, 0.005, 0.050);
    const maxBiasStep = biasRate * effDtBias;
    const prevBias = Number.isFinite(Number(state.biasLx)) ? Number(state.biasLx) : 0.0;
    state.biasLx = Number(clamp(
      prevBias + clamp(biasTarget - prevBias, -maxBiasStep, maxBiasStep),
      -maxBias,
      maxBias
    ).toFixed(4));
    const outLx = Math.abs(state.biasLx) >= 0.005
      ? Number(clamp(origLx + state.biasLx, -1.0, 1.0).toFixed(4))
      : origLx;

    // Branch 1: All forward arcs pinched `< 12.0m` at speed `>= 0.25` OR imminent confirmed parallax fence/barrier `< 7.5m`
    // Anti-FP guard: ignore 0.0m empty-grid glitches (`rawCmdClearM<=0.01 && bestClearM<=0.01 && fs<0.20`) and require
    // real V3.5 / parallax obstacle corroboration so legacy 16m overhead underpass shadows emit 0 false brake taps!
    const bevFsStage0 = (bev.frontStaticMax !== undefined && bev.frontStaticMax !== null && Number.isFinite(Number(bev.frontStaticMax)))
      ? Number(bev.frontStaticMax) : 0.0;
    const isZeroGridGlitch = Boolean(rawCmdClearM <= 0.01 && bestClearM <= 0.01 && bevFsStage0 < 0.20 && !parallaxConfirmed);
    const pinchedObstacleCorroborated = Boolean(
      !isZeroGridGlitch &&
      (isV35 || parallaxConfirmed) && (
        bevFsStage0 >= 0.20 ||
        parallaxConfirmed ||
        (Number(bev.staticCells) || 0) >= 16 ||
        (Number(bev.dynCells) || 0) >= 6
      )
    );
    const allArcsPinched12 = Boolean(
      pinchedObstacleCorroborated &&
      bestClearM < 12.0 &&
      effCmdClearM < 12.0 &&
      (bev.cmdArcBlocked === true || parallaxConfirmed) &&
      hasBevOccSupport &&
      egoSpeed >= 0.25
    );
    const parallaxImminentWall = Boolean(
      parallaxConfirmed &&
      state.emaParallaxFrontMinM < 7.5 &&
      (!hasOpenBypassArc || state.emaParallaxFrontMinM < 4.5) &&
      egoSpeed >= 0.22
    );
    const wantEarlyBrake = Boolean(
      (allArcsPinched12 && (effCmdClearM < 7.5 || minTtcSec < 1.3)) ||
      parallaxImminentWall
    );
    if (wantEarlyBrake) {
      state.pinchBrakeDwellSec += dt;
    } else {
      state.pinchBrakeDwellSec = Math.max(0.0, state.pinchBrakeDwellSec - dt * 3.0);
    }
    if (wantEarlyBrake && (state.pinchBrakeDwellSec + 1e-6) >= 0.12 && canBrakeFwd && fwdBrakeCooldownSec <= 0 && movingForBrake) {
      const distForBrk = parallaxImminentWall ? Math.min(effCmdClearM, state.emaParallaxFrontMinM) : effCmdClearM;
      const dSev = clamp((7.5 - Math.min(distForBrk, 7.5)) / 5.5, 0.0, 1.0);
      const tSev = minTtcSec < 1.3 ? clamp((1.3 - minTtcSec) / 0.8, 0.0, 1.0) : 0.0;
      const brakeL2 = Number(clamp(0.24 + 0.30 * Math.max(dSev, tSev), 0.24, 0.56).toFixed(3));
      return {
        r2: 0.0,
        l2: brakeL2,
        lx: outLx,
        tag: parallaxImminentWall ? "bev_parallax_pre_brake" : "bev_horizon_pre_brake",
        parallaxConfirmed: parallaxConfirmed,
        effCmdClearM: Number(effCmdClearM.toFixed(2)),
        safeHorizonM: Number(safeHorizonM.toFixed(2)),
      };
    }

    // Branch 2: Smooth progressive throttle feathering (`r2` ONLY, strictly `l2 = 0`)
    if (effCmdClearM < safeHorizonM && hasBevOccSupport) {
      state.nearDwellSec = (Number(state.nearDwellSec) || 0.0) + dt;
    } else {
      state.nearDwellSec = Math.max(0.0, (Number(state.nearDwellSec) || 0.0) - dt * 2.0);
    }
    let outR2 = origR2;
    if (allArcsPinched12 && (state.nearDwellSec + 1e-6) >= 0.12) {
      // Pinched `7.5 .. 12.0m` coast/feather zone -> arrive slow & controlled with `l2 = 0`!
      const pinchFrac = clamp((effCmdClearM - 7.5) / 4.5, 0.0, 1.0);
      const pinchScale = 0.20 + 0.50 * pinchFrac;
      outR2 = Number(Math.min(origR2, Math.max(0.12, origR2 * pinchScale)).toFixed(4));
    } else if ((state.nearDwellSec + 1e-6) >= 0.18 && state.emaCmdClearM < safeHorizonM && hasBevOccSupport) {
      const taperFrac = clamp((state.emaCmdClearM - 4.5) / Math.max(1.0, safeHorizonM - 4.5), 0.0, 1.0);
      const r2Scale = 0.42 + 0.58 * taperFrac;
      // v206 (#1916/#1918): Never lift origR2 ∈ (0.15, 0.18) upward while tapering!
      outR2 = Number(Math.min(origR2, Math.max(0.18, origR2 * r2Scale)).toFixed(4));
    }
    return {
      r2: outR2,
      l2: 0.0,
      lx: outLx,
      tag: null,
      parallaxConfirmed: parallaxConfirmed,
      effCmdClearM: Number(effCmdClearM.toFixed(2)),
      safeHorizonM: Number(safeHorizonM.toFixed(2)),
    };
  }

  /**
   * FSM v221 (#2144 — True BEV-First Hard Safety Envelope / Control Barrier Function):
   * Un-bypassable final-stage BEV obstacle & parallax barrier executing right AFTER Rule H (`highspeed_steer`)
   * and BEFORE Rule F (`fwdBrakeCooldownSec` / `r2 vs l2` mutex) & unified `7.5/s` emergency slew across ALL
   * forward driving paths (`neural_passthrough`, `pos:highspeed_steer`, `pos:cruise_floor`, `pos:corridor_sf_drive`,
   * `pos:evade_police_drive`, `pos:guardrail_escape_detour`, `pos:ego_unstuck_pullout`, `pos:gps_uturn_turn`,
   * `pos:proactive_depth_avoid`).
   *
   * Pillar 1 — Arc-Rejection Steering Override (`lx` CBF) at ALL speeds (`egoSpeed >= 0.03`):
   *   When `(cmdArcBlocked || sustainedPar)` and `(effClearM < 5.5 || (egoSpeed >= 0.20 && effClearM < 9.0))`,
   *   and `bestFwdClearM >= max(6.5, effClearM + 3.5)` (or `<2.25m` with `bestFwdClearM >= max(4.5, effClearM + 2.5)`),
   *   INCLUDING `bestArcSteer === 0.00` straight ahead, blend `lx` strongly toward `bestArcSteer`
   *   (`w = 1.00` for `<3.0m`, `0.80..0.90` for `3.0..5.5m`, `0.65..0.80` for `5.5..9.0m`).
   *
   * Pillar 2 — Hard Physics `r2` Ceiling & Speed-Proportional Braking (`r2/l2` CBF, NEVER bypassed by cooldown!):
   *   - Band A (`effClearM < 2.25m`): `r2Cap = 0.0` ALWAYS (even during `fwdBrakeCooldownSec > 0`!);
   *     if `egoSpeed >= 0.12 && cooldown <= 0 && canBrakeFwd` -> progressive `l2 = 0.45..0.75` (`bev_cbf_emergency_brake`);
   *     if `egoSpeed < 0.06 && bestFwdClearM < 4.5m` for `>= 0.25s` -> `escalateRev = true` (arms `v218b` R3 rear-peek + gentle reverse).
   *   - Band B (`effClearM ∈ [2.25..5.5m)`):
   *     if `egoSpeed >= 0.20` -> `r2Cap = 0.0` (+ progressive `l2 = 0.30..0.55` when `egoSpeed >= 0.24 && cooldown <= 0 && canBrakeFwd && bestFwdClearM < 8.5m`);
   *     else -> `r2Cap = 0.22 + 0.04 * (effClearM - 2.25)` (`0.22..0.35`).
   *   - Band C (`effClearM ∈ [5.5..12.0m)`):
   *     if `egoSpeed >= 0.24` -> `r2Cap = 0.35 + 0.06 * (effClearM - 5.5)` (`0.35..0.74`).
   *   - Open road (`effClearM >= 12.0m` or `(!cmdArcBlocked && !sustainedPar)`): ZERO cap (`r2Cap = 1.0`).
   *   - Strict `0.0000%` `r2 + l2` mutual exclusion (`if (outL2 > 0.05) outR2 = 0.0`).
   */
  function computeFinalBevSafetyCBF(p) {
    if (globalThis.__FSM_BEV_CBF__ && typeof globalThis.__FSM_BEV_CBF__.computeFinalBevSafetyCBF === "function") {
      return globalThis.__FSM_BEV_CBF__.computeFinalBevSafetyCBF(p);
    }
    const x = p && typeof p === "object" ? p : {};
    const bev = x.bev && typeof x.bev === "object" ? x.bev : null;
    const state = x.state && typeof x.state === "object" ? x.state : {};
    const dt = clamp(Number(x.dt) || 0.033, 0.005, 0.10);
    const hasEgoField = x.hasEgoField !== undefined ? Boolean(x.hasEgoField) : Number.isFinite(Number(x.egoSpeed));
    const egoSpeed = Number.isFinite(Number(x.egoSpeed)) ? Math.max(0.0, Number(x.egoSpeed)) : 0.0;
    const origLx = clamp(Number(x.actLx) || 0.0, -1.0, 1.0);
    const origR2 = clamp(Number(x.actR2) || 0.0, 0.0, 1.0);
    const origL2 = clamp(Number(x.actL2) || 0.0, 0.0, 1.0);
    const canBrakeFwd = x.canBrakeFwd !== false;
    const fwdBrakeCooldownSec = Number.isFinite(Number(x.fwdBrakeCooldownSec)) ? Math.max(0.0, Number(x.fwdBrakeCooldownSec)) : 0.0;
    const isExempt = Boolean(x.isExempt);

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

    const DWA_ARC_STEER7 = [-1.0, -0.654, -0.327, 0.0, 0.327, 0.654, 1.0];
    let hasBestClear = bev.bestFwdClearM !== undefined && bev.bestFwdClearM !== null && Number.isFinite(Number(bev.bestFwdClearM));
    let bestFwdClearM = hasBestClear ? clamp(Number(bev.bestFwdClearM), 0.0, bevRangeM) : rawCmdClearM;
    let hasBestSteer = bev.bestArcSteer !== undefined && bev.bestArcSteer !== null && Number.isFinite(Number(bev.bestArcSteer));
    let bestArcSteer = hasBestSteer ? clamp(Number(bev.bestArcSteer), -1.0, 1.0) : 0.0;
    if (!hasBestSteer && bev.bestFwdArcIdx !== undefined && bev.bestFwdArcIdx !== null && Number.isFinite(Number(bev.bestFwdArcIdx))) {
      bestArcSteer = DWA_ARC_STEER7[clamp(Math.round(Number(bev.bestFwdArcIdx)), 0, 6)];
      hasBestSteer = true;
    }
    if (Array.isArray(bev.fwdArcClearM) && bev.fwdArcClearM.length >= 7) {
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

    // Parallax hazard integration: require genuine temporal persistence (`>=0.08s` for `<3.0m`, `>=0.10s` for `3..12m`)
    // NEVER bypass dwell via whole-grid `parallaxCells >= 18` (city streets routinely have 30..150 sidewalk parallax cells)!
    const pCells = (bev.parallaxCells !== undefined && bev.parallaxCells !== null && Number.isFinite(Number(bev.parallaxCells)))
      ? Number(bev.parallaxCells) : 0;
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
    const sustainedPar = Boolean(
      rawPar && (state.parallaxDwellSec + 1e-6) >= parNeedSec
    );

    // Zero-grid glitch guard: STRICTLY empty grid (`staticCells<4 && dynCells<2 && waterCells<2 && fs<0.20 && !l5 && !wp`)
    // NEVER disable CBF when pressed 0.00m against a real 365..926-cell wall/vehicle whose frontStaticMax cone reads 0!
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

    if (isZeroGridGlitch || !hasRealObstacle || (!cmdBlockedNow && !sustainedPar)) {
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

    // Pillar 1 — Un-Bypassable Arc-Rejection Steering Override (`lx` CBF) at ALL speeds (`egoSpeed >= 0.03`)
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

    // Pillar 2 — Hard Physics `r2` Ceiling & Speed-Proportional Braking (`r2/l2` CBF, NEVER bypassed by cooldown!)
    let r2Cap = 1.0;
    let outR2 = origR2;
    let outL2 = origL2;
    let braked = false;
    let band = "open";
    let tag = null;
    let escalateRev = false;

    if (effClearM < 2.25) {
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
    } else if (effClearM < 5.5) {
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

  function getToggles(cfg) {
    if (typeof globalThis.resolveToggles === "function") {
      return globalThis.resolveToggles(cfg);
    }
    const c = cfg && typeof cfg === "object" ? cfg : {};
    const off = !!(c.allOff || c.dryRun || c.mode === "shadow" || c.mode === "off");
    const t = c.toggles && typeof c.toggles === "object" ? c.toggles : {};
    const out = {};
    for (let i = 0; i < DRIVING_TOGGLE_KEYS.length; i++) {
      const k = DRIVING_TOGGLE_KEYS[i];
      out[k] = off ? false : (t[k] !== undefined ? Boolean(t[k]) : true);
    }
    return out;
  }

  function anyDrivingToggleOn(toggles) {
    if (typeof globalThis.hasAnyToggleEnabled === "function") {
      return globalThis.hasAnyToggleEnabled(toggles, DRIVING_TOGGLE_KEYS);
    }
    for (let i = 0; i < DRIVING_TOGGLE_KEYS.length; i++) {
      if (toggles[DRIVING_TOGGLE_KEYS[i]] === true) return true;
    }
    return false;
  }

  function makeTag(base, toggles, intervened) {
    if (typeof globalThis.tagWithSampleMode === "function") {
      return globalThis.tagWithSampleMode(base, toggles, intervened);
    }
    if (intervened) return "pos:" + base;
    if (base === "neural_passthrough") {
      return anyDrivingToggleOn(toggles) ? "neural_passthrough" : "neg:neural_passthrough";
    }
    return "neg:" + base;
  }

  function copyMlAct(mlAct, overrides) {
    if (typeof globalThis.cloneMlAct === "function") {
      return globalThis.cloneMlAct(mlAct, overrides);
    }
    const ml = mlAct && typeof mlAct === "object" ? mlAct : {};
    return Object.assign({
      lx: Number(ml.lx) || 0,
      ly: Number(ml.ly) || 0,
      rx: Number(ml.rx) || 0,
      ry: Number(ml.ry) || 0,
      r2: Number(ml.r2) || 0,
      l2: Number(ml.l2) || 0,
      buttons: Array.isArray(ml.buttons) ? ml.buttons.slice() : [],
      tag: ml.tag ? String(ml.tag) : "neural_passthrough",
    }, overrides || {});
  }

  const BLIND_MATCHER_PROBE_DRIVE_SIG = {
    id: "__blind_matcher_probe_drive_v1",
    roi: [0.0, 0.0, 0.02, 0.02],
    brightCoreThreshold: 0.98,
    brightCoreTarget: 1.0,
    chromaTint: {
      minLuma: 0.10,
      minRG: 200.0,
      minBG: 200.0,
      hotRedMinLuma: 0.99,
      hotRedMinR: 255.0,
      hotRedMinRG: 200.0,
      targetRatio: 1.0,
    },
    weights: { brightCore: 0.5, chromaTint: 0.5, radialContrast: 0.0, patchNCC: 0.0 },
    gateBase: 0.0,
  };

  // Epoch 15 Mid-Run Hotfix #2 (live_t7m.jpg): Pure-CPU `返回 ○` Smartphone Overlay Detector (`0.18ms` vImage CPU, 0% GPU!)
  // Extracted live at 1280x720 -> POS patchNCC=0.9983 vs MAX NEG=0.2298 across 6 daytime/nighttime frames (MARGIN +0.7685!).
  // Dismisses accidental in-car smartphone screens (`留言` / `瀏覽器` / `社群`) with K6-clean `circle` taps so driving resumes immediately!
  const PHONE_BACK_CIRCLE_SIG = {
    id: "phone_back_circle_v1",
    version: 1,
    roi: [0.905, 0.915, 0.988, 0.975],
    defaultRoi: [0.905, 0.915, 0.988, 0.975],
    gateBase: 1.0,
    brightCoreTarget: 0.05,
    brightCoreThreshold: 0.7200000286102295,
    matchThreshold: 0.65,
    lockThreshold: 0.80,
    weakThreshold: 0.58,
    patchSize: 12,
    peakNorm: [0.9375, 0.9653],
    weights: { patchNCC: 1.0, brightCore: 0.0, chromaTint: 0.0, radialContrast: 0.0 },
    chromaTint: { hotRedMinLuma: 0.25, minRG: 9, refRatio: 0, hotRedMinR: 135, targetRatio: 0.20000000298023224, minBG: -4, hotRedMinRG: 24, minLuma: 0.30000001192092896 },
    radialContrast: { refOuterLuma: 0.1831, midWeight: 0.4000000059604645, rOuterFracH: 0.08, rCoreFracH: 0.02, rMidFracH: 0.05, outerWeight: 0.6000000238418579, refMidLuma: 0.2601, refInnerLuma: 0.4785, targetContrast: 0.42, refContrast: 0.2646 },
    patchLuma: [
      -0.1958, -0.1958, -0.1697, -0.1281, -0.0913, -0.0972, -0.1694, -0.2758, -0.6321, -0.6678, -0.6678, -0.66,
      -0.1958, -0.1958, -0.1697, -0.1281, -0.0913, -0.0972, -0.1694, -0.2758, -0.6321, -0.6678, -0.6678, -0.66,
      -0.1958, -0.1958, -0.1697, -0.1359, -0.0913, -0.105, -0.1694, -0.2341, -0.5644, -0.6369, -0.66, -0.6678,
      -0.2296, -0.2296, -0.1958, -0.1544, -0.0916, -0.1251, -0.0972, -0.1832, -0.6013, -0.6708, -0.7016, -0.6726,
      -0.2634, -0.2634, -0.3279, 1.4865, 2.7782, 2.5776, 2.156, 0.626, -0.5854, 1.773, 1.3272, -0.7016,
      -0.3185, -0.3185, -0.4641, 4.1956, 5.7586, 2.7677, 4.5711, 0.7198, -0.5929, 0.5227, 3.9612, -0.2838,
      -0.3599, -0.3599, -0.3706, -0.6705, 0.4504, 0.0808, -0.5467, -0.1407, -0.188, -0.4793, 0.4302, -0.4159,
      -0.3599, -0.3599, -0.3706, -0.6705, 0.4504, 0.0808, -0.5467, -0.1407, -0.188, -0.4793, 0.4302, -0.4159,
      -0.3599, -0.3599, -0.3706, -0.6705, 0.4504, 0.0808, -0.5467, -0.1407, -0.188, -0.4793, 0.4302, -0.4159,
      -0.3599, -0.3599, -0.3706, -0.6705, 0.4504, 0.0808, -0.5467, -0.1407, -0.188, -0.4793, 0.4302, -0.4159,
      -0.3599, -0.3599, -0.3706, -0.6705, 0.4504, 0.0808, -0.5467, -0.1407, -0.188, -0.4793, 0.4302, -0.4159,
      -0.3599, -0.3599, -0.3706, -0.6705, 0.4504, 0.0808, -0.5467, -0.1407, -0.188, -0.4793, 0.4302, -0.4159,
    ],
  };

  function matchPhoneBackCircle(ctx, obs) {
    if (!ctx || !obs || obs.s1 === "menu" || obs.s1 === "map") return false;
    // FSM v230s (#2693 P0 #2a — E320 c03 t=11.87..12.07s Pause Menu `返回 ○` misread cure):
    // Never classify Pause/Map menu bottom-right `返回 ○` as an accidental on-foot phone/scanner overlay when
    // Pause/Map OCR (`地圖`/`遊戲`/`商店`/`設定`/`攝影工坊`) is visible without iFruit smartphone OCR!
    const C_pbc = globalThis.__FSM_DRIVING_CORE__;
    const isPhoneOcrPbc = Boolean(C_pbc && typeof C_pbc.detectSmartphoneOcr === "function" && C_pbc.detectSmartphoneOcr(obs));
    if (!isPhoneOcrPbc && C_pbc && typeof C_pbc.detectPauseOrMapMenuOcr === "function" && C_pbc.detectPauseOrMapMenuOcr(obs)) {
      return false;
    }
    if (!ctx.cv || typeof ctx.cv.match !== "function") return false;
    try {
      const sc = Number(ctx.cv.match(PHONE_BACK_CIRCLE_SIG.roi, PHONE_BACK_CIRCLE_SIG));
      if (!Number.isFinite(sc) || sc < PHONE_BACK_CIRCLE_SIG.matchThreshold) return false;
      const ps = Number(ctx.cv.match(BLIND_MATCHER_PROBE_DRIVE_SIG.roi, BLIND_MATCHER_PROBE_DRIVE_SIG));
      if (Number.isFinite(ps) && Math.abs(sc - ps) <= 0.15) return false;
      return true;
    } catch (err) {
      if (typeof globalThis.__FSM_IS_FATAL_WATCHDOG_ERROR__ === "function" ? globalThis.__FSM_IS_FATAL_WATCHDOG_ERROR__(err) : (err && /K7_NATIVE_MATCH_BUDGET_EXCEEDED|FSM_ZERO_YIELD_WATCHDOG/.test(String(err.message || err)))) throw err;
      return false;
    }
  }
  globalThis.PHONE_BACK_CIRCLE_SIG = PHONE_BACK_CIRCLE_SIG;
  globalThis.matchPhoneBackCircle = matchPhoneBackCircle;

  function detectInCabHotwireRingDuringDrive(ctx, obs) {
    if (!ctx || !obs || obs.s1 === "menu" || obs.s1 === "map") return false;
    if (obs.s1 === "in_vehicle" && Number(obs.qteCls) === 2) return true;
    if (!ctx.cv || typeof ctx.cv.match !== "function") return false;
    const checks = [
      { sig: globalThis.HOTWIRE_TOPDOWN_R_RING_SIG, thresh: 0.64 },
      { sig: globalThis.HOTWIRE_FRONTHOOD_R_RING_SIG, thresh: 0.64 },
      { sig: globalThis.HOTWIRE_HIGHROOF_R_RING_SIG, thresh: 0.72 },
    ];
    let best = 0.0;
    let passed = false;
    for (let i = 0; i < checks.length; i++) {
      const item = checks[i];
      if (!item.sig) continue;
      try {
        const sc = Number(ctx.cv.match(item.sig.roi || item.sig.defaultRoi, item.sig));
        if (Number.isFinite(sc)) {
          if (sc > best) best = sc;
          if (sc >= item.thresh) passed = true;
        }
      } catch (err) {
        if (typeof globalThis.__FSM_IS_FATAL_WATCHDOG_ERROR__ === "function" ? globalThis.__FSM_IS_FATAL_WATCHDOG_ERROR__(err) : (err && /K7_NATIVE_MATCH_BUDGET_EXCEEDED|FSM_ZERO_YIELD_WATCHDOG/.test(String(err.message || err)))) throw err;
      }
    }
    if (!passed) return false;
    let probeSc = 0.0;
    try {
      const ps = Number(ctx.cv.match(BLIND_MATCHER_PROBE_DRIVE_SIG.roi, BLIND_MATCHER_PROBE_DRIVE_SIG));
      if (Number.isFinite(ps)) probeSc = ps;
    } catch (err) {
      if (typeof globalThis.__FSM_IS_FATAL_WATCHDOG_ERROR__ === "function" ? globalThis.__FSM_IS_FATAL_WATCHDOG_ERROR__(err) : (err && /K7_NATIVE_MATCH_BUDGET_EXCEEDED|FSM_ZERO_YIELD_WATCHDOG/.test(String(err.message || err)))) throw err;
    }
    if (Math.abs(best - probeSc) <= 0.15) return false;
    return true;
  }

  function* opt_a_toggle_shield(ctx, cfg) {
    const C = core();
    const c = cfg && typeof cfg === "object" ? cfg : {};
    const toggles = getToggles(c);
    const allDrivingOff = !anyDrivingToggleOn(toggles);
    const durationSec = Math.max(Number(c.durationSec) || 28.0, 0.1);
    const exitOnStateChange = Boolean(c.exitOnStateChange);
    const exitOnFootFrames = Math.max(0, Math.floor(Number(c.exitOnFootFrames) || 0));
    const exitOnFootSec = c.exitOnFootSec !== undefined ? Math.max(0, Number(c.exitOnFootSec) || 0) : 0;
    const exitOnK3 = Boolean(c.exitOnK3);
    const bumperStuckMotionThresh = c.bumperStuckMotionThresh !== undefined ? Number(c.bumperStuckMotionThresh) : 3.0;
    const bumperStuckBlockedSec = c.bumperStuckBlockedSec !== undefined ? Number(c.bumperStuckBlockedSec) : 1.8;
    const bumperStuckSec = c.bumperStuckSec !== undefined ? Number(c.bumperStuckSec) : 2.5;
    const bumperUnstuckSec = c.bumperUnstuckSec !== undefined ? Number(c.bumperUnstuckSec) : 1.6;
    const bumperUnstuckCooldownSec = c.bumperUnstuckCooldownSec !== undefined ? Number(c.bumperUnstuckCooldownSec) : 1.2;

    const nestedToggles = c.toggles && typeof c.toggles === "object" ? c.toggles : {};
    const highSpeedSteerClampOn = allDrivingOff
      ? false
      : (nestedToggles.highSpeedSteerClamp !== undefined
        ? Boolean(nestedToggles.highSpeedSteerClamp)
        : (c.highSpeedSteerClamp !== undefined ? Boolean(c.highSpeedSteerClamp) : true));
    const highSpeedSteerThresh = c.highSpeedSteerThresh !== undefined ? Number(c.highSpeedSteerThresh) : 0.35;
    const highSpeedSteerTightenAt = c.highSpeedSteerTightenAt !== undefined ? Number(c.highSpeedSteerTightenAt) : 0.65;
    const highSpeedMaxLx = c.highSpeedMaxLx !== undefined ? Number(c.highSpeedMaxLx) : 0.45;
    const highSpeedMinLx = c.highSpeedMinLx !== undefined ? Number(c.highSpeedMinLx) : 0.30;
    const egoStuckRecoveryOn = allDrivingOff
      ? false
      : (nestedToggles.egoStuckRecovery !== undefined
        ? Boolean(nestedToggles.egoStuckRecovery)
        : (c.egoStuckRecovery !== undefined ? Boolean(c.egoStuckRecovery) : Boolean(toggles.bumperUnstuck)));
    const egoStuckSpeedMax = c.egoStuckSpeedMax !== undefined ? Number(c.egoStuckSpeedMax) : 0.24;
    const egoStuckMotionMax = c.egoStuckMotionMax !== undefined ? Number(c.egoStuckMotionMax) : 1.2;
    const egoStuckR2Thresh = c.egoStuckR2Thresh !== undefined ? Number(c.egoStuckR2Thresh) : 0.50;
    const egoStuckSec = c.egoStuckSec !== undefined ? Number(c.egoStuckSec) : 2.0;
    const egoUnstuckSec = c.egoUnstuckSec !== undefined ? Number(c.egoUnstuckSec) : 1.6;
    const egoUnstuckCooldownCfg = c.egoUnstuckCooldownSec !== undefined ? Number(c.egoUnstuckCooldownSec) : 1.2;
    const wallWedgeR2Thresh = c.wallWedgeR2Thresh !== undefined ? Number(c.wallWedgeR2Thresh) : 0.18;
    const wallWedgeMotionMax = c.wallWedgeMotionMax !== undefined ? Number(c.wallWedgeMotionMax) : 0.35;
    const wallWedgeSec = c.wallWedgeSec !== undefined ? Number(c.wallWedgeSec) : 1.5;

    const corridorDefaults = {
      takeoverActConf: c.takeoverActConf !== undefined ? Number(c.takeoverActConf) : 1.01,
      takeoverOodConf: c.takeoverOodConf !== undefined ? Number(c.takeoverOodConf) : 1.01,
      wRoad: c.wRoad !== undefined ? Number(c.wRoad) : 0.34,
      wNav: c.wNav !== undefined ? Number(c.wNav) : 0.52,
      wCenter: c.wCenter !== undefined ? Number(c.wCenter) : 0.14,
      wRoadNoNav: c.wRoadNoNav !== undefined ? Number(c.wRoadNoNav) : 0.60,
      wCenterNoNav: c.wCenterNoNav !== undefined ? Number(c.wCenterNoNav) : 0.40,
      corridorCruiseR2: c.corridorCruiseR2 !== undefined ? Number(c.corridorCruiseR2) : 0.44,
      corridorSteerGain: c.corridorSteerGain !== undefined ? Number(c.corridorSteerGain) : 0.85,
      maxSteer: c.maxSteer !== undefined ? Number(c.maxSteer) : 0.85,
      minBinClearance: c.minBinClearance !== undefined ? Number(c.minBinClearance) : 0.35,
      hoodNearThresh: c.hoodNearThresh !== undefined ? Number(c.hoodNearThresh) : 0.56,
      egoHighSpeedThresh: c.egoHighSpeedThresh !== undefined ? Number(c.egoHighSpeedThresh) : highSpeedSteerThresh,
    };

    function capHighSpeedLx(spd, thresh) {
      const th = thresh !== undefined ? thresh : highSpeedSteerThresh;
      return C.computeHighSpeedLxCap(spd, th, highSpeedSteerTightenAt, highSpeedMaxLx, highSpeedMinLx);
    }

    let elapsed = 0;
    let sawK3 = false;
    let interventions = 0;
    let survivalInterrupts = 0;
    let nonVehicleStreak = 0;
    let nonVehicleSec = Math.max(0, Number(c.initialNonVehicleSec) || 0);
    let inVehicleConfirmSec = 0;
    let everInVehicle = false;
    let causalVehicleLatched = Boolean(c.causalVehicleLatch || c.assumeInVehicle);
    let everSawGps = Boolean(c.hadActiveGps);
    let sawLiveGpsInSlice = false;
    let lastGpsSeenSec = Boolean(c.payNSprayMarked || c.hadActiveGps) ? 0.0 : 999.0;
    let staleGpsOnFootSec = 0;
    let gpsClearedSec = 0;
    const latchedExitOnFootSec = Math.max(exitOnFootSec, 3.5);
    let stuckThrottleSec = 0;
    let unstuckLeftSec = 0;
    let unstuckCooldownSec = 0;
    let unstuckSteer = -0.75;
    let unstuckCount = 0;
    let everPositiveEgoSpeed = false;
    let egoStuckTimer = 0;
    let wallWedgeTimer = 0;
    let egoUnstuckLeftSec = 0;
    let egoUnstuckElapsedSec = 0;
    let egoRevBlockedSec = 0;
    let egoRevMovedOnce = false;
    let egoUnstuckCooldownSec = 0;
    let egoUnstuckSteer = 0.45;
    let unstuckElapsedSec = 0;
    let hoodBlockedPinSec = 0;
    let trafficImmuneNosePinSec = 0;
    let qte2HoldSec = 0;
    let blindHotwireDeadSec = 0;
    let blindHotwireCooldownSec = 0;
    let blindHotwireAttempts = 0;
    let zeroDispWedgedSec = 0;
    let highRiskAlleyPinSec = 0;
    let mmDeadStopSec = 0;
    let zeroDispUnstuckFails = 0;
    let zeroDispMoveConfirmSec = 0;
    let everDisplacedInSlice = Boolean(c.preserveHighCenteredState && globalThis.__FSM_VEHICLE_EVER_MOVED__);
    let wedgedHeadingAnchor = null;
    let sidePinAnchor = null;
    let sidePinFrozenSec = 0;
    let unstuckPulloutLeftSec = 0;
    let unstuckPulloutSteer = 0;
    let unstuckPulloutR2 = 0.55;
    let sinceDestInMinimapSec = 999;
    // Pit Stop 106 (#923 E106 c04 0.5m open-bay arrow-overlap blindness + IBC tank loop!)
    // + v201 P0 (E235 c07 80-95ft forecourt bay homing persistence across 12s slices):
    // Track 25s close-bay window (`destInMinimap && destDistNorm <= 0.28` at 0★) + alternating 2-phase offset realign!
    let sinceCloseBaySec = Number.isFinite(Number(c.initialSinceCloseBaySec)) ? Number(c.initialSinceCloseBaySec) : 999;
    let lastDestBearing = (sinceCloseBaySec <= 25.0 && Number.isFinite(Number(globalThis.__FSM_LAST_BAY_BEARING__)))
      ? clamp(Number(globalThis.__FSM_LAST_BAY_BEARING__), -1.0, 1.0)
      : 0.0;
    // v203 Catch B (#1865/#1866 E247 c06[0..25s]): Preserve the last non-shallow (`|bear| >= 0.12`) Pay 'n' Spray
    // approach bearing so a dead-ahead forklift/doorframe pin with noisy `+0.02..+0.04` bearing NEVER flips
    // `courtyard_bay_realign` reverse steering to the wrong sign!
    let lastSignificantDestBearing = (sinceCloseBaySec <= 25.0 && Number.isFinite(Number(globalThis.__FSM_LAST_SIG_BAY_BEARING__)))
      ? clamp(Number(globalThis.__FSM_LAST_SIG_BAY_BEARING__), -1.0, 1.0)
      : (Math.abs(lastDestBearing) >= 0.12 ? lastDestBearing : 0.0);
    let lastDestDistNorm = (sinceCloseBaySec <= 25.0 && Number.isFinite(Number(globalThis.__FSM_LAST_BAY_DIST__)))
      ? clamp(Number(globalThis.__FSM_LAST_BAY_DIST__), 0.0, 1.0)
      : 1.0;
    let garageHomingStuckSec = 0;
    let courtyardParallelBaySec = 0;
    let courtyardBayRealignLeftSec = 0;
    let courtyardBayRealignElapsedSec = 0;
    let courtyardBayRealignLx = 0;
    let courtyardBayRealignCooldownSec = 0;
    let courtyardBayPullInLeftSec = 0;
    let courtyardBayPullInSign = 1.0;
    let closeBayOffsetAttempts = Number.isFinite(Number(c.initialCloseBayOffsetAttempts)) ? Number(c.initialCloseBayOffsetAttempts) : 0;
    let closeBayStallSec = 0;
    let forecourtZeroDispSec = 0;
    let closeBayOffsetPhase1LeftSec = 0;
    let closeBayOffsetPhase2LeftSec = 0;
    let closeBayOffsetPhase1L2 = 0.48;
    let closeBayOffsetPhase1Lx = -0.65;
    let closeBayOffsetPhase2Lx = 0.18;
    let closeBayOffsetActiveAttempt = 0;
    let zeroPedalPillarFreezeSec = 0;
    globalThis.__CLOSE_BAY_SINCE_SEC__ = sinceCloseBaySec;
    // Pit Stop 107 (#926 v106-pit107 F1 Control Dynamics): Per-slice 2nd-order steering damper + bin hysteresis!
    // v204 (#1891 SELL #7 steering-wobble cure): Persist unified forward steering slew state + crash_cut_brake
    // 0.45s direction-lock across 12s slices (cleanly reset on non-dark on_foot/loading/cutscene — non-zombie!).
    const steerDynState = (C && typeof C.createSteeringDynamicsState === "function")
      ? C.createSteeringDynamicsState()
      : null;
    if (
      !c.preserveHighCenteredState ||
      !globalThis.__FSM_UNIFIED_STEER_SLEW__ ||
      typeof globalThis.__FSM_UNIFIED_STEER_SLEW__ !== "object"
    ) {
      globalThis.__FSM_UNIFIED_STEER_SLEW__ = {
        initialized: false,
        lx: 0.0,
        holdSign: 0,
        holdSec: 0.0,
        crashCutLockSec: 0.0,
        crashCutLockedSign: 0,
        upperHoodLockSec: 0.0,
        upperHoodLockedSign: 0,
      };
    }
    const unifiedSlew = globalThis.__FSM_UNIFIED_STEER_SLEW__;
    if (unifiedSlew.upperHoodLockSec === undefined) unifiedSlew.upperHoodLockSec = 0.0;
    if (unifiedSlew.upperHoodLockedSign === undefined) unifiedSlew.upperHoodLockedSign = 0;
    if (
      !c.preserveHighCenteredState ||
      !globalThis.__FSM_BEV16M_SMOOTH_STATE__ ||
      typeof globalThis.__FSM_BEV16M_SMOOTH_STATE__ !== "object"
    ) {
      globalThis.__FSM_BEV16M_SMOOTH_STATE__ = {
        emaCmdClearM: 16.0,
        nearDwellSec: 0.0,
        biasDwellSec: 0.0,
        biasLx: 0.0,
        pinchBrakeDwellSec: 0.0,
        parallaxHazardDwellSec: 0.0,
        emaParallaxFrontMinM: 32.0,
      };
    }
    const bevSmoothState = globalThis.__FSM_BEV16M_SMOOTH_STATE__;
    if (!c.preserveHighCenteredState || !globalThis.__FSM_BEV_CBF_STATE__ || typeof globalThis.__FSM_BEV_CBF_STATE__ !== "object") {
      globalThis.__FSM_BEV_CBF_STATE__ = {
        parallaxDwellSec: 0.0,
        emaParFrontMinM: 32.0,
        stallRevSec: 0.0,
      };
    }
    const bevCbfState = globalThis.__FSM_BEV_CBF_STATE__;
    const MPC = globalThis.__FSM_LATTICE_MPC__;
    if (!c.preserveHighCenteredState || !globalThis.__FSM_LATTICE_MPC_STATE__ || typeof globalThis.__FSM_LATTICE_MPC_STATE__ !== "object") {
      globalThis.__FSM_LATTICE_MPC_STATE__ = (MPC && typeof MPC.createMpcState === "function")
        ? MPC.createMpcState()
        : null;
    }
    const latticeMpcState = globalThis.__FSM_LATTICE_MPC_STATE__;
    let latticeMpcActivePrevTick = false;
    let bevCbfStallRevArmed = false;
    function resetBevSmoothState() {
      bevSmoothState.emaCmdClearM = 16.0;
      bevSmoothState.nearDwellSec = 0.0;
      bevSmoothState.biasDwellSec = 0.0;
      bevSmoothState.biasLx = 0.0;
      bevSmoothState.pinchBrakeDwellSec = 0.0;
      bevSmoothState.parallaxHazardDwellSec = 0.0;
      bevSmoothState.emaParallaxFrontMinM = 32.0;
      bevCbfState.parallaxDwellSec = 0.0;
      bevCbfState.emaParFrontMinM = 32.0;
      bevCbfState.stallRevSec = 0.0;
      bevCbfStallRevArmed = false;
    }
    function resetLatticeMpcState() {
      latticeMpcActivePrevTick = false;
      if (MPC && typeof MPC.resetMpcState === "function" && latticeMpcState) {
        MPC.resetMpcState(latticeMpcState);
      }
    }
    function readObsBev(o) {
      if (!o || typeof o !== "object") return null;
      if (o.bev && typeof o.bev === "object") return o.bev;
      if (o.bev25cm && typeof o.bev25cm === "object") return o.bev25cm;
      return null;
    }
    if (steerDynState && unifiedSlew.initialized && Number.isFinite(Number(unifiedSlew.lx))) {
      steerDynState.initialized = true;
      steerDynState.prevOutLx = Number(unifiedSlew.lx);
      steerDynState.prevTargetLx = Number(unifiedSlew.lx);
      steerDynState.lpTarget = Number(unifiedSlew.lx);
    }
    // Pit Stop 152 (#1087 v130-pit152 Open-Road Straight Speed Boost): Per-slice slew-limited straight throttle state!
    const straightBoostState = (C && typeof C.createStraightSpeedBoostState === "function")
      ? C.createStraightSpeedBoostState()
      : null;
    let repeatStuckStreak = 0;
    let sinceLastStuckSec = 999;
    let healthyDriveSec = 0;
    let lastRevSteerUsed = -0.75;
    let cutsceneSettleSec = 0;
    let cutsceneWakeLeftSec = 0;
    let prevCmdDrivingActuation = false;
    let driverSeatConfirmedInSlice = Boolean(c.driverSeatConfirmed);
    let switchSeatProbeCooldownSec = 0;
    let hotwireRingProbeCooldownSec = 0;
    let openHoodDeadEngineSec = 0;
    let frozenSceneAnchor = null;
    let frozenLowMotionSec = 0;
    let sustainedHighMotionSec = 0;
    let sliceHoodAnchor = null;
    let sliceMaxHoodDrift = 0;
    let sliceSustainedMoveSec = 0;
    let sliceSustainedDriveSec = 0;
    let sliceLowMotionSec = 0;
    let stuckReversesInSlice = 0;
    let sliceGpsSec = 0;
    let sliceMovedPhysically = false;
    let vehicleConfirmedDriven = Boolean(c.vehicleConfirmedDriven);
    let gpsUturnStreakSec = 0;
    let gpsUturnLeftSec = 0;
    let gpsUturnRevLeftSec = 0;
    let gpsUturnDir = 1;
    let gpsUturnCooldownSec = 0;
    let waterInterruptSec = 0;
    let phoneOverlaySec = 0;
    let phoneDismissCooldownSec = 0;
    let phonePostMapCooldownSec = Math.max(0, Number(c.postMapPhoneCooldownSec) || (c.hadActiveGps ? 3.0 : 0));
    let zeroMotionTrappedSec = 0;
    let overheadCamGpsSec = 0;
    const exitOnTrapped = Boolean(c.exitOnTrapped);
    // v185 / v191: Entering driving shield cleanly resets prior on-foot waterfront promenade & park-exit accumulators.
    globalThis.__WATERFRONT_PROMENADE_NO_CAR_SEC__ = 0;
    globalThis.__WATERFRONT_PROMENADE_WATER_SEC__ = 0;
    globalThis.__WATERFRONT_PROMENADE_ESCAPE_LEFT_SEC__ = 0;
    globalThis.__WATERFRONT_PROMENADE_PIVOT_EXTRA_SEC__ = 0;
    globalThis.__WATERFRONT_PROMENADE_STALL_SEC__ = 0;
    globalThis.__MARINA_PIER_TRAP_COUNT__ = 0;
    globalThis.__ONFOOT_WANTED_FLASH_SEC__ = 0;
    globalThis.__PATIO_WALL_PIN_COUNT__ = 0;
    globalThis.__PATIO_LOW_FLOW_SEC__ = 0;
    globalThis.__PATIO_OPEN_STREET_SEC__ = 0;
    globalThis.__PATIO_ROAD_EXIT_LEFT_SEC__ = 0;
    globalThis.__PATIO_ROAD_EXIT_PIVOT_SEC__ = 0;
    globalThis.__PATIO_ROAD_EXIT_STALL_SEC__ = 0;
    globalThis.__PARK_NO_ROAD_SEC__ = 0;
    globalThis.__PARK_REAL_VEH_SEC__ = 0;
    globalThis.__PARK_REAL_ROAD_SEC__ = 0;
    globalThis.__PARK_ROAD_EXIT_LEFT_SEC__ = 0;
    globalThis.__PARK_ROAD_EXIT_SWEEP_SEC__ = 0;
    globalThis.__PARK_ROAD_EXIT_STALL_SEC__ = 0;
    globalThis.__PARK_ROAD_EXIT_ROAD_LOCK_SEC__ = 0;
    let hotwireRingConfirmStreak = 0;
    let treeCanopyPinSec = 0;
    let physicalZeroDispPinSec = 0;
    let bevWallPinFastSec = 0;
    let bevPreImpactSec = 0;
    let bevParallaxCloseDwellSec = 0;
    let bevPreImpactHoldSec = 0;
    let audioCrashWallPinSec = 0;
    let bevStaticBlockedPinSec = 0;
    let audioBurnoutFastSec = 0;
    let egoRevRearStallSec = 0;
    let egoRevStartCrashPeak1s = 0;
    let egoRevStartScrapePeak1s = 0;
    let bumperRevRearStallSec = 0;
    let bumperRevStartCrashPeak1s = 0;
    let bumperRevStartScrapePeak1s = 0;
    let upperHoodRevElapsedSec = 0;
    let upperHoodRevRearStallSec = 0;
    let upperHoodRevStartCrashPeak1s = 0;
    let upperHoodRevStartScrapePeak1s = 0;
    // v218 (#2097 R3 Rear-View Distance Peek state): continuous 0.45s R3 hold + 0.10s settle + 2.5s cooldown
    let rearPeekActive = false;
    let rearPeekElapsedSec = 0;
    let rearPeekSettleLeftSec = 0;
    let rearPeekCooldownSec = 0;
    let rearPeekPendingRevSteer = 0;
    let rearPeekPendingRevDur = 1.35;
    let rearPeekMinClearM = 99.0;
    let rearPeekMaxFs = 0.0;
    let rearPeekLeftSum = 0.0;
    let rearPeekRightSum = 0.0;
    let rearPeekSampleCount = 0;
    let rearPeekMeasuredClearM = null;
    let rearPeekSavedFwdBfc = 0.0;
    let rearPeekSavedFwdSteer = 0.0;
    let drivingParallaxLeftSec = 0;
    let drivingParallaxCooldownSec = 0;
    let drivingParallaxTotalDur = 0.80;
    let grassHedgeWheelspinSec = 0;
    let falseInVehImpostorSec = 0;
    let recentHotwireGraceSec = Number(c.recentHotwireGraceSec) || 0;
    let gpsOnFootStreak = 0;
    let unstuckNonVehHoldSec = 0;
    let mapStateSec = 0;
    let onFootNoGpsNoEngineSec = 0;
    let onFootOwnRedSuvSec = 0;
    let onFootStationaryNoCarSec = 0;
    let sustainedS1InVehSec = 0;
    let everSawS1InVehicle = Boolean(c.vehicleConfirmedDriven || c.engineRunning);
    let wreckedFrozenSec = 0;
    let wreckedTriTried = false;
    let frozenPunchImpostorSec = 0;
    let frozenPunchAnchor = null;
    // v161-pit188 (#1294 E188 c03/c04 154s parallel-parked brake-creep resonant oscillator cure):
    let brakeCreepRockScore = 0;
    let brakeCreepRockPrevL2High = false;
    let brakeCreepRockSinceEdgeSec = 999;
    let brakeCreepRockHealthySec = 0;
    let brakeCreepCooldownPulsePending = false;
    let everIndoorsInSlice = false;
    let nonBayLoadingSec = 0;
    // v137-pit162 (#1125 E162 c04 overturned dark car `s1="loading"` trap):
    // Track dead-zero dark loading (`mmd < 0.20, rfd < 0.08, mot < 0.25, !egoCarVisible`) far from Pay 'n' Spray
    // + failed `cutscene_wake_pulse` cycles so we fire K6-clean △ (`pos:overturned_car_tri_exit`) instead of looping 363f!
    let deadDarkLoadingSec = 0;
    let cutsceneWakeCycles = 0;
    // v140-pit165 (#1138 E165 c06 f=0..367 `EON`/`EONT`/`EONU` autonomous anti-theft EV breakout):
    let eonEvOcrGraceSec = 0;
    let eonEvLockedSec = 0;
    let sinceWantedSec = 999;
    let sinceOnFootSec = 999;
    let burnoutPinSec = 0;
    let burnoutHighDiffGraceSec = 0;
    let boatOnWaterSec = 0;
    let boatMinimapGeoSec = 0;
    let boatZeroLandConfRecentSec = 0;
    // Pit Stop 90 (#865/#867/#868 Direct User Iron Laws #1 & #2): Instant 0.5s in-seat own-Red-SUV & non-sedan bailout!
    // v134-pit159 (#1116 E159 c01 f=1253..1273): Track `confirmedLowSedanSec` so a passing GoPostal box van / truck
    // overlapping our confirmed low sedan (`isConfirmedNonRedSedan >= 1.5s`) NEVER triggers a false geometry-only bailout!
    // v135-pit160 (#1119 E160 c02/c05/c06/c07): Track `bicycleRiderSec`, `destInMinimapHoldSec`/`destHomingCoastArmed`,
    // and `lastPulloutSteerUsed` to break bicycle rides, premature 0.48mi homing coasts, and repeated same-side curb pins!
    let ownOrNonSedanEgoSec = 0;
    let whiteBoxWallDriveSec = 0;
    let zeroFlowDeadEngineSec = 0;
    let zeroFlowDeadEngineAnchor = null;
    // v146-pit173 (#1187 E173 c08->c09 41s High-Centered Planter Curb Trap):
    // Shared cross-call high-centered state across `opt_a_toggle_shield <-> evade_police_sf` on the SAME vehicle.
    // Fresh standalone calls / fresh cars (`!c.preserveHighCenteredState`) always reset cleanly to `{0, 0, 0}`!
    if (!c.preserveHighCenteredState || !globalThis.__FSM_HIGH_CENTERED_STATE__ || typeof globalThis.__FSM_HIGH_CENTERED_STATE__ !== "object") {
      globalThis.__FSM_HIGH_CENTERED_STATE__ = { zeroFlowSec: 0, failedUnstucks: 0, moveResetSec: 0, evadeInterrupted: false };
    }
    if (!c.preserveHighCenteredState || !globalThis.__FSM_CANOPY_STUCK_STATE__ || typeof globalThis.__FSM_CANOPY_STUCK_STATE__ !== "object") {
      globalThis.__FSM_CANOPY_STUCK_STATE__ = { stuckSec: 0, trapCycles: 0, progressSec: 0, anchorHudMiles: null };
    }
    if (!c.preserveHighCenteredState || !globalThis.__FSM_BARRICADE_REV_STATE__ || typeof globalThis.__FSM_BARRICADE_REV_STATE__ !== "object") {
      globalThis.__FSM_BARRICADE_REV_STATE__ = { streak: 0, lastSign: 1, movedSec: 0 };
    }
    if (!c.preserveHighCenteredState) {
      globalThis.__INVEH_POLICE_FLASH_VETO_SEC__ = 0;
      globalThis.__INVEH_POLICE_BLUE_FLASH_SEC__ = 0;
      globalThis.__INVEH_POLICE_LAST_STEP__ = -1;
      globalThis.__INVEH_POLICE_LAST_TSEC__ = -1;
      globalThis.__INVEH_POLICE_ONFOOT_CLEAR_SEC__ = 0;
      globalThis.__FSM_EVADE_BLUE_REV_STATE__ = { count: 0, lastSign: 1 };
    }
    const hcOpt = globalThis.__FSM_HIGH_CENTERED_STATE__;
    const canopyOpt = globalThis.__FSM_CANOPY_STUCK_STATE__;
    const barricadeRevState = globalThis.__FSM_BARRICADE_REV_STATE__;
    if (!Number.isFinite(Number(barricadeRevState.streak))) barricadeRevState.streak = 0;
    if (!Number.isFinite(Number(barricadeRevState.lastSign)) || barricadeRevState.lastSign === 0) barricadeRevState.lastSign = 1;
    if (!Number.isFinite(Number(barricadeRevState.movedSec))) barricadeRevState.movedSec = 0;
    let barricadeEscActive = false;
    let blueFlashBoxedSec = 0;
    // v197b (#1682): Persist lastStep & lastTSec across live 12s slices (`preserveHighCenteredState: true`)
    // and run idempotent-per-step decay BEFORE `blueFlashLatchedTop` so a +9s Pause Map gap decays straight to 0 on Slice 2 Frame 0!
    function syncInVehPoliceFlashLatches(obsCur, dtCur, extraWantedNow) {
      if (!obsCur || typeof obsCur !== "object") return { solidBlueNow: false, siren: 0, crimeOcr: false, wantedMapGuard: false };
      const s1Cur = String(obsCur.s1 || obsCur.s1State || "");
      const stepP = (ctx && ctx.stepCount !== undefined && ctx.stepCount !== null && Number.isFinite(Number(ctx.stepCount)))
        ? Number(ctx.stepCount)
        : ((typeof __stepCount === "number" && Number.isFinite(__stepCount)) ? __stepCount : NaN);
      const tSecP = (obsCur.tSec !== undefined && obsCur.tSec !== null && Number.isFinite(Number(obsCur.tSec))) ? Number(obsCur.tSec) : NaN;
      const lastStep = Number.isFinite(Number(globalThis.__INVEH_POLICE_LAST_STEP__)) ? Number(globalThis.__INVEH_POLICE_LAST_STEP__) : -1;
      const lastTSec = Number.isFinite(Number(globalThis.__INVEH_POLICE_LAST_TSEC__)) ? Number(globalThis.__INVEH_POLICE_LAST_TSEC__) : -1;
      const sirenCur = (obsCur.audio && Number.isFinite(Number(obsCur.audio.siren))) ? Number(obsCur.audio.siren) : 0.0;
      const ocrCur = Array.isArray(obsCur.v3LiveOCRSample) ? obsCur.v3LiveOCRSample.join(" ") : "";
      const crimeCur = /犯罪行為遭通報|通緝|警方/.test(ocrCur);
      const mgCur = (obsCur.minimapGeo && typeof obsCur.minimapGeo === "object") ? obsCur.minimapGeo : null;
      const solidBlueNow = Boolean(
        s1Cur !== "in_water" &&
        mgCur &&
        (Number(mgCur.waterAhead) || 0) >= 0.90 &&
        (Number(mgCur.waterLeft) || 0) >= 0.90 &&
        (Number(mgCur.waterRight) || 0) >= 0.90 &&
        (Number(obsCur.waterFrac) || 0) < 0.08
      );
      const S_pol = globalThis.__FSM_SURVIVAL_SF__;
      const wantedMapGuard = Boolean(
        S_pol && typeof S_pol.isWantedForMapGuard === "function" && S_pol.isWantedForMapGuard(obsCur, ctx)
      );
      const wantedBase = Boolean(
        extraWantedNow ||
        (Number(obsCur.wantedLevel) || 0) > 0 ||
        (Array.isArray(obsCur.s1ActiveStates) && obsCur.s1ActiveStates.some(st => String(st || "").toLowerCase() === "is_wanted")) ||
        sinceWantedSec <= 4.0 ||
        (S_pol && typeof S_pol.isWantedNow === "function" && S_pol.isWantedNow(obsCur, ctx))
      );
      if (s1Cur === "loading" || s1Cur === "cutscene" || s1Cur === "menu" || s1Cur === "map") {
        globalThis.__INVEH_POLICE_FLASH_VETO_SEC__ = 0;
        globalThis.__INVEH_POLICE_BLUE_FLASH_SEC__ = 0;
        globalThis.__INVEH_POLICE_ONFOOT_CLEAR_SEC__ = 0;
        if (Number.isFinite(stepP)) globalThis.__INVEH_POLICE_LAST_STEP__ = stepP;
        if (Number.isFinite(tSecP)) globalThis.__INVEH_POLICE_LAST_TSEC__ = tSecP;
        return { solidBlueNow: false, siren: sirenCur, crimeOcr: crimeCur, wantedMapGuard: wantedMapGuard };
      }
      const isNewStep = !Number.isFinite(stepP) || stepP !== lastStep;
      let decayAppliedP = 0;
      if (isNewStep) {
        let decayP = dtCur;
        if (Number.isFinite(stepP)) {
          if (lastStep >= 0 && stepP > lastStep) {
            decayP = Math.max(decayP, Math.min(stepP - lastStep, 10000) * dtCur);
          }
          globalThis.__INVEH_POLICE_LAST_STEP__ = stepP;
        }
        if (Number.isFinite(tSecP)) {
          if (lastTSec >= 0 && tSecP > lastTSec) {
            decayP = Math.max(decayP, Math.min(tSecP - lastTSec, 60.0));
          }
          globalThis.__INVEH_POLICE_LAST_TSEC__ = tSecP;
        }
        decayAppliedP = decayP;
        const prevV = Number(globalThis.__INVEH_POLICE_FLASH_VETO_SEC__) || 0;
        const prevB = Number(globalThis.__INVEH_POLICE_BLUE_FLASH_SEC__) || 0;
        globalThis.__INVEH_POLICE_FLASH_VETO_SEC__ = Math.max(0, prevV - decayP);
        globalThis.__INVEH_POLICE_BLUE_FLASH_SEC__ = Math.max(0, prevB - decayP);
      }
      // v198 P1 (E229 c14..c15@712 pillar camera-clip `s1="on_foot"` flicker while `w=[1,1,1]` is live!):
      // NEVER clear police-flash latches on frame 1 of `s1="on_foot"` — refuse to clear while `solidBlueNow` (`w111`)
      // is active (refreshing both latches!), and debounce genuine non-blue `on_foot` (`minimapGpsConf < 0.45`)
      // clearing by `>= 2.0s` continuous on-foot!
      if (solidBlueNow) {
        globalThis.__INVEH_POLICE_ONFOOT_CLEAR_SEC__ = 0;
        globalThis.__INVEH_POLICE_BLUE_FLASH_SEC__ = 6.0;
        globalThis.__INVEH_POLICE_FLASH_VETO_SEC__ = 6.0;
      } else if (s1Cur === "on_foot") {
        if ((Number(obsCur.minimapGpsConf) || 0) < 0.45) {
          if (isNewStep) {
            const nextOnFootClr = (Number(globalThis.__INVEH_POLICE_ONFOOT_CLEAR_SEC__) || 0) + decayAppliedP;
            globalThis.__INVEH_POLICE_ONFOOT_CLEAR_SEC__ = nextOnFootClr;
            if ((nextOnFootClr + 1e-6) >= 2.0) {
              globalThis.__INVEH_POLICE_FLASH_VETO_SEC__ = 0;
              globalThis.__INVEH_POLICE_BLUE_FLASH_SEC__ = 0;
            }
          }
        } else {
          // Pillar camera-clip `s1="on_foot"` with active GPS: hold existing latch without prematurely wiping it,
          // and refresh ONLY on real wanted/crime (never on a 0★ distant siren blip like E225 c10@2500!).
          globalThis.__INVEH_POLICE_ONFOOT_CLEAR_SEC__ = 0;
          if (wantedBase || wantedMapGuard || crimeCur) {
            globalThis.__INVEH_POLICE_FLASH_VETO_SEC__ = 6.0;
          }
        }
      } else {
        globalThis.__INVEH_POLICE_ONFOOT_CLEAR_SEC__ = 0;
        if (wantedBase || wantedMapGuard || sirenCur >= 0.35 || crimeCur) {
          globalThis.__INVEH_POLICE_FLASH_VETO_SEC__ = 6.0;
        }
      }
      return { solidBlueNow: solidBlueNow, siren: sirenCur, crimeOcr: crimeCur, wantedMapGuard: wantedMapGuard };
    }
    if (!Number.isFinite(Number(canopyOpt.stuckSec))) canopyOpt.stuckSec = 0;
    if (!Number.isFinite(Number(canopyOpt.trapCycles))) canopyOpt.trapCycles = 0;
    if (!Number.isFinite(Number(canopyOpt.progressSec))) canopyOpt.progressSec = 0;
    if (canopyOpt.anchorHudMiles === undefined) canopyOpt.anchorHudMiles = null;
    let hcFastRollOptSec = 0;
    function resetHcAfterIgnition() {
      hcOpt.zeroFlowSec = 0;
      hcOpt.failedUnstucks = 0;
      hcOpt.moveResetSec = 0;
      hcFastRollOptSec = 0;
      hcOpt.evadeInterrupted = false;
      canopyOpt.stuckSec = 0;
      canopyOpt.trapCycles = 0;
      canopyOpt.progressSec = 0;
      canopyOpt.anchorHudMiles = null;
      barricadeRevState.streak = 0;
      barricadeRevState.movedSec = 0;
      if (globalThis.__FSM_EVADE_BLUE_REV_STATE__ && typeof globalThis.__FSM_EVADE_BLUE_REV_STATE__ === "object") {
        globalThis.__FSM_EVADE_BLUE_REV_STATE__.count = 0;
      }
      zeroDispUnstuckFails = 0;
    }
    let prevStuckRevCountHc = 0;
    let sustainedOnFootSec = 0;
    let confirmedLowSedanSec = Number(globalThis.__CONFIRMED_LOW_SEDAN_SLICE_SEC__) || 0;
    // FSM v225f (#2304 P0 #2 — E290 c02/c03 silver 卡林奧蘭德 SUV 0.5s neighbor Red SUV bleed cure):
    // Track sustained confirmed non-red seated time (`redF < 0.06 && !ownRed && cov >= 0.35`) across waypoint pauses;
    // cleared on `sustainedOnFootSec >= 2.0`, bailout, or boarding a new car so genuine Red SUVs STILL bail in 0.5s!
    let boardedNonRedVehicleSec = Number(globalThis.__BOARDED_NON_RED_CAR_SEC__) || 0;
    // v138-pit163 (#1129 E163 c07 f=3633): Protect Map-Card-confirmed stolen sellable sedans (`出售價值` + `註冊費`,
    // zero `已登記`) from nighttime red taillight/brake-light false `egoOwnRedSuvRisk` bailouts!
    // Strictly cleared on ANY vehicle exit (`sustainedOnFootSec >= 2.0`, bailout, or overturned escape) so unconfirmed
    // Red SUVs STILL bail out instantly in 0.5s (100% Iron Law #2 compliant!).
    let confirmedStolenSedanInSeat = Boolean(c.confirmedStolenSedan || globalThis.__CONFIRMED_STOLEN_SEDAN_IN_SEAT__);
    let bicycleRiderSec = 0;
    let destInMinimapHoldSec = 0;
    let destInMinimapCloseHoldSec = 0;
    let destInMinimapCloseFrames = 0;
    let fastLoopEmaDt = 0;
    let recentOcrFarFromShopSec = 0;
    let destHomingCoastArmed = false;
    let lastPulloutSteerUsed = 0;
    // v155-pit182 (#1242/#1243 E182 c07 89s grassy highway embankment guardrail pin cure!):
    // Track consecutive off-road (`max(r9[3..5]) < 0.12 && roadFrac <= 0.25`) unstucks outside Pay 'n' Spray
    // courtyards (`sinceDestInMinimapSec > 12s`). On >=2nd consecutive off-road stuck, reverse with active
    // counter-steer swinging the nose AWAY from the blocked guardrail side (`barrierSideSign * 0.80`), then arm
    // a 4.5s `pos:guardrail_escape_detour` (suppressing `gps_uturn_turn` & side-edge `r9` across the barrier!)
    // driving down the open grass corridor until genuine center asphalt (`max(r9[3..5]) >= 0.45`) re-opens!
    let offRoadGuardrailStuckCount = 0;
    let offRoadCenterAsphaltSec = 0;
    let guardrailEscapeLeftSec = 0;
    let guardrailEscapeSign = -1;
    let guardrailClearAsphaltSec = 0;
    let guardrailActiveRevSteer = false;
    let lastGuardrailAvoidSign = 1;
    // v196 P1 (E227 c07@540..960 `corridor_sf_drive` driving clean 0.83mi silver SUV off Bayside concrete quay!):
    // Confirm high-confidence quay edge (`lc>=0.75, wA>=0.60, rd<=0.15, max(wL,wR)>=0.65, rf<0.15, maxR9<0.20`,
    // excluding 1★ solid-blue `w111` siren flash & Pay 'n' Spray bay approach!) for >= 0.14s (0 FP on SELL #5/#6
    // & E226 all 19 clips!), then brake+reverse with inland-nose steer (`r2=0, l2=0.90`, 0 r2+l2!) followed by
    // gentle inland pull-away once `wA < 0.45`!
    let quayCliffConfirmSec = 0;
    let quayCliffRevLeftSec = 0;
    let quayCliffTurnLeftSec = 0;
    let quayCliffInlandSign = -1;
    let quayCliffCooldownSec = 0;
    function inspectOffRoadGuardrailState(oGr, uLGr, uRGr) {
      const r9Gr = Array.isArray(oGr && oGr.corridorRoad9) && oGr.corridorRoad9.length === 9 ? oGr.corridorRoad9 : null;
      if (!r9Gr) return { isOffRoad: false, centerRoadMax: 1.0, barrierSideSign: 1, escapeSign: -1 };
      const centerRoadMax = Math.max(Number(r9Gr[3]) || 0, Number(r9Gr[4]) || 0, Number(r9Gr[5]) || 0);
      const hasRfGr = oGr.roadFrac !== undefined && oGr.roadFrac !== null && Number.isFinite(Number(oGr.roadFrac));
      const rfGr = hasRfGr ? Number(oGr.roadFrac) : 0.0;
      const isOffRoad = Boolean(centerRoadMax < 0.12 && (!hasRfGr || rfGr <= 0.25));
      const rLGr = ((Number(r9Gr[0]) || 0) + (Number(r9Gr[1]) || 0) + (Number(r9Gr[2]) || 0)) / 3.0;
      const rRGr = ((Number(r9Gr[6]) || 0) + (Number(r9Gr[7]) || 0) + (Number(r9Gr[8]) || 0)) / 3.0;
      const gpsConfGr = Number(oGr.minimapGpsConf) || 0;
      const navGr = Number(oGr.minimapNavSteer) || 0;
      let barrierSideSign = lastGuardrailAvoidSign >= 0 ? -1 : 1;
      if (Math.abs(rRGr - rLGr) >= 0.20) {
        barrierSideSign = rRGr > rLGr ? 1 : -1;
      } else if (gpsConfGr >= 0.45 && Math.abs(navGr) >= 0.40) {
        barrierSideSign = navGr > 0 ? 1 : -1;
      } else if (Math.abs(uLGr - uRGr) >= 0.12) {
        barrierSideSign = uRGr < uLGr ? 1 : -1;
      }
      return {
        isOffRoad: isOffRoad,
        centerRoadMax: centerRoadMax,
        barrierSideSign: barrierSideSign,
        escapeSign: -barrierSideSign,
      };
    }
    function armGuardrailReverseIfNeeded(oGr, uLGr, uRGr, curRevSteer, curRevDur) {
      if (sinceDestInMinimapSec <= 12.0) {
        guardrailActiveRevSteer = false;
        return { revSteer: curRevSteer, revDur: curRevDur };
      }
      const gr = inspectOffRoadGuardrailState(oGr, uLGr, uRGr);
      if (!gr.isOffRoad) {
        guardrailActiveRevSteer = false;
        return { revSteer: curRevSteer, revDur: curRevDur };
      }
      offRoadGuardrailStuckCount++;
      guardrailEscapeSign = gr.escapeSign;
      lastGuardrailAvoidSign = gr.escapeSign;
      if (offRoadGuardrailStuckCount >= 2) {
        guardrailActiveRevSteer = true;
        return {
          revSteer: gr.barrierSideSign * 0.80,
          revDur: Math.max(curRevDur, 2.6),
        };
      }
      guardrailActiveRevSteer = false;
      return {
        revSteer: gr.barrierSideSign * 0.72,
        revDur: curRevDur,
      };
    }
    // v180-no-suicide-bailout-and-curb-rev-cure (#1515 E210 c16 0.35mi `敦追里追捕者 XL` curb straddle!):
    // When nose is OPEN ahead (`uC >= 0.55`) and one side is pinned against a curb/wall while the opposite side
    // has wide-open highway lanes (`rOpen >= 0.30, rOpen - rPin >= 0.25` AND `lwPin < 0.35 && lwOpen >= 0.45` OR `dOpen - dPin >= 0.25`),
    // reverse rear OFF the curb into the open highway on Cycle 1 (`-0.90` for right-curb pin, `+0.90` for left-curb pin)
    // instead of backing the rear tire deeper into the curb (`+0.65 / +0.95`)!
    function computeCurbStraddleOpenRoadRevSteer(oCurb, uCC) {
      if (sinceDestInMinimapSec <= 12.0 || uCC < 0.55 || !oCurb) return null;
      const r9c = Array.isArray(oCurb.corridorRoad9) && oCurb.corridorRoad9.length === 9 ? oCurb.corridorRoad9 : null;
      if (!r9c) return null;
      const rL = ((Number(r9c[0]) || 0) + (Number(r9c[1]) || 0) + (Number(r9c[2]) || 0)) / 3.0;
      const rR = ((Number(r9c[6]) || 0) + (Number(r9c[7]) || 0) + (Number(r9c[8]) || 0)) / 3.0;
      const d9c = Array.isArray(oCurb.corridorDepth9) && oCurb.corridorDepth9.length === 9 ? oCurb.corridorDepth9 : null;
      const dL = d9c ? (((Number(d9c[0]) || 0) + (Number(d9c[1]) || 0) + (Number(d9c[2]) || 0)) / 3.0) : 0.0;
      const dR = d9c ? (((Number(d9c[6]) || 0) + (Number(d9c[7]) || 0) + (Number(d9c[8]) || 0)) / 3.0) : 0.0;
      const lwC = Array.isArray(oCurb.lowerWingDepthLR) && oCurb.lowerWingDepthLR.length >= 2 ? oCurb.lowerWingDepthLR : null;
      const lwL = lwC ? (Number(lwC[0]) || 0) : 0.0;
      const lwR = lwC ? (Number(lwC[1]) || 0) : 0.0;
      // Right-curb pin, open road LEFT -> steer -0.90 in reverse (backs rear LEFT onto open highway!)
      if (rL >= 0.30 && (rL - rR) >= 0.25 && ((lwC && lwR < 0.35 && lwL >= 0.45) || (d9c && (dL - dR) >= 0.25))) {
        return -0.90;
      }
      // Left-curb pin, open road RIGHT -> steer +0.90 in reverse (backs rear RIGHT onto open highway!)
      if (rR >= 0.30 && (rR - rL) >= 0.25 && ((lwC && lwL < 0.35 && lwR >= 0.45) || (d9c && (dR - dL) >= 0.25))) {
        return 0.90;
      }
      return null;
    }
    let personalCarNearOnFootSec = Number(globalThis.__PERSONAL_CAR_NEAR_TICKS__) > 0 ? 3.0 : 0.0;
    let personalCarVanishedOnBoard = false;
    const boatAbandonSec = (c.boatAbandonSec !== undefined && Number.isFinite(Number(c.boatAbandonSec)))
      ? Math.max(1.0, Number(c.boatAbandonSec))
      : 15.0;
    let egoUnstuckRevL2 = 0.42;
    // Pit Stop 77 (#815): Hard non-unstuck forward-brake pulse cap (`0.65s` max hold + `1.20s` cooldown)
    // so `L2` can NEVER hold long enough to shift a forward-driving car into Reverse Gear!
    let fwdBrakePulseSec = 0;
    let fwdBrakeCooldownSec = 0;
    // v108-user-driving-polish (#941 Items 2 & 4):
    // - `fastCrashStuckSec`: faster 0.85s post-crash reverse-first trigger (`r2 >= 0.25 && egoSpeed < 0.055 && minimapDiff < 0.45`) backing up >= 1.35s cleanly before steering forward!
    // - `hornPulseLeftSec` / `hornCooldownSec`: crisp 0.25s `l3` horn pulse (3.0s cooldown) when closing on a blocking NPC car!
    let fastCrashStuckSec = 0;
    let audioBurnoutStuckSec = 0;
    let hybridSharpCornerHoldSec = 0;
    let openRoadDeadStopSec = 0;
    let recentCrashAudioSec = 999;
    let nightOpenRoadRollingGraceSec = 0;
    let bestDestDistForProgress = null;
    let destProgressRecentSec = 999;
    let hornPulseLeftSec = 0;
    let hornCooldownSec = 0;
    let destCooldownBadgeSec = 0;
    // Pit Stop 119 (#974 v112-pit119 E118 c04..c05 68s upside-down SUV escape)
    // + v203 Catch C (#1853/#1866 90°-flipped car bailout):
    // Promote flipped-car counters to `globalThis` so they persist across 12s slices, NEVER wipe on noisy
    // `egoSpeed >= 0.16` or `minimapDiff >= 1.5` when real optical flow is present, and reset ONLY on real
    // sustained optical flow (`flowMagMean >= 0.012` for `>= 0.8s`), non-dark `on_foot`, or `loading`/`cutscene`!
    if (!Number.isFinite(Number(globalThis.__FLIPPED_ROLL_CYCLE_COUNT__))) globalThis.__FLIPPED_ROLL_CYCLE_COUNT__ = 0;
    if (!Number.isFinite(Number(globalThis.__FLIPPED_ZERO_FLOW_PUSH_SEC__))) globalThis.__FLIPPED_ZERO_FLOW_PUSH_SEC__ = 0;
    if (!Number.isFinite(Number(globalThis.__FLIPPED_REAL_FLOW_RESET_SEC__))) globalThis.__FLIPPED_REAL_FLOW_RESET_SEC__ = 0;
    if (!Number.isFinite(Number(globalThis.__FLIPPED_HIGH_MOVE_RESET_SEC__))) globalThis.__FLIPPED_HIGH_MOVE_RESET_SEC__ = 0;
    if (!Number.isFinite(Number(globalThis.__FLIPPED_MOTIONLESS_SEC__))) globalThis.__FLIPPED_MOTIONLESS_SEC__ = 0;
    if (typeof globalThis.__FLIPPED_SAW_REV__ !== "boolean") globalThis.__FLIPPED_SAW_REV__ = false;
    if (!Number.isFinite(Number(globalThis.__FSM_PCAR_SPOOF_CONFIRM_SEC__))) globalThis.__FSM_PCAR_SPOOF_CONFIRM_SEC__ = 0;
    if (!Number.isFinite(Number(globalThis.__FSM_PCAR_SPOOF_LATCH_SEC__))) globalThis.__FSM_PCAR_SPOOF_LATCH_SEC__ = 0;
    let cycleHadDisplacement = false;
    let deadStoppedLockpickCount = 0;
    let flippedRollPhase1LeftSec = 0;
    let flippedRollPhase2LeftSec = 0;
    let flippedRollPostCheckSec = 0;
    let flippedOcrArmedRoll = false;
    let prevCmdR2Flip = 0;
    let prevCmdL2Flip = 0;
    let prevWasCorridorSlew = false;
    function detectFlippedCarOcr(oFlip) {
      if (!oFlip || typeof oFlip !== "object") return false;
      const parts = [];
      if (Array.isArray(oFlip.v3LiveOCRSample)) parts.push(oFlip.v3LiveOCRSample.join(" "));
      else if (oFlip.v3LiveOCRSample) parts.push(String(oFlip.v3LiveOCRSample));
      if (oFlip.ocrText) parts.push(String(oFlip.ocrText));
      if (oFlip.hudText) parts.push(String(oFlip.hudText));
      if (parts.length === 0) return false;
      return /側翻|翻覆|推正/.test(parts.join(" "));
    }
    // Pit Stop 120 (#978 v113-pit120 E120 c04 anti-carjack yankout & rapid in_combat exit):
    // Track remaining seconds in 35s post-steal getaway guard + on-foot yankout combat timer.
    let postStealGuardLeftSec = c.postStealWindowSec !== undefined
      ? Math.max(0, Number(c.postStealWindowSec))
      : (c.recentlyStolen ? 35.0 : 0.0);
    // FSM v225i (#2347 P0 #1 — E293 c06 t=6.4..11.0s post-Map-close anti-pullout driveaway):
    // Re-arm a 4.0s driveaway window right after Pause Map closes (either passed from `steal_and_sell_car`
    // OR detected on `map/menu -> in_vehicle` transition!) overriding stationary `mpc_traffic_yield` /
    // `camera_align_to_car_nose` / low-speed `mpc_emergency_brake` when forward road is open (`bfc >= 3.5m`)!
    let postMapCloseDriveawaySec = Math.max(0, Number(c.postMapCloseDriveawaySec) || 0.0);
    let prevRawS1ForMapClose = "";
    let yankedInCombatSec = 0;
    let npcDragoutSec = 0;
    let everSawEgoCarVisible = false;
    // Pit Stop 122 (#985 v115-pit122 E122 c03/c05 Passenger Seat `換座位 ⇨` Auto-Slide to Driver Seat!):
    let hasMovedSinceEntry = Boolean(c.vehicleConfirmedDriven || c.hasMovedSinceEntry);
    let movedSinceEntrySec = 0;
    let highMmDarkMoveSec = 0;
    let prevCmdMoveThrottle = false;
    let passengerProbeStallSec = 0;
    let passengerSeatProbesUsed = 0;
    let passengerSeatProbeCooldownSec = 0;
    // Pit Stop 128 (#1006 v119-pit128): Brief evade-reentry suppression after `paynspray_dest_homing_handoff`
    // so `final_garage_homing` glides calmly into the open Pay 'n' Spray bay (cancelled immediately on 2★+,
    // nearby siren >= 0.55, leaving destInMinimap, or GTA VI's police-locked-shop toast!).
    let destHomingEvadeSuppressSec = 0;
    // FSM v225d..v225g (#2290/#2297/#2315 P1 #3): True 15.0s sliding-window cumulative reverse budget (`<= 4.35s/15s`)
    // PERSISTED across 20s `opt_a_toggle_shield` slices (no early 3s wipe, natural 15.0s expiration only!) +
    // P0 #1a Fence-Parallel Aisle Detour state (`>= 2` reverse bursts in 18s -> `6.0s` parallel aisle cruise)!
    if (!globalThis.__FSM_REV_WIN_STATE__ || typeof globalThis.__FSM_REV_WIN_STATE__ !== "object") {
      globalThis.__FSM_REV_WIN_STATE__ = { clockSec: 0, events: [] };
    }
    const revWinGlobal = globalThis.__FSM_REV_WIN_STATE__;
    if (!Array.isArray(revWinGlobal.events)) revWinGlobal.events = [];
    if (!Number.isFinite(Number(revWinGlobal.clockSec))) revWinGlobal.clockSec = 0;
    let egoRevWindowCumSec = 0;
    let egoCleanFwdWindowSec = 0;
    let egoThreePointOpenSign = 0;
    let unifiedRevBurstSec = 0;
    let egoStartedRevOnAsphalt = false;
    function advanceEgoRevWindow(dtStep, addRevDt) {
      revWinGlobal.clockSec += dtStep;
      if (addRevDt > 0) {
        revWinGlobal.events.push({ t: revWinGlobal.clockSec, dt: addRevDt });
      }
      const cutoff = revWinGlobal.clockSec - 15.0;
      while (revWinGlobal.events.length > 0 && revWinGlobal.events[0].t < cutoff) {
        revWinGlobal.events.shift();
      }
      let s = 0;
      for (let i = 0; i < revWinGlobal.events.length; i++) s += revWinGlobal.events[i].dt;
      egoRevWindowCumSec = s;
      return s;
    }
    if (!globalThis.__FSM_FENCE_DETOUR_STATE__ || typeof globalThis.__FSM_FENCE_DETOUR_STATE__ !== "object") {
      globalThis.__FSM_FENCE_DETOUR_STATE__ = {
        clockSec: 0, revBursts: [], detourLeftSec: 0, detourArmedClockSec: -99, detourSign: 1,
        lastDetourEndClockSec: -99, cleanStreetSec: 0, activeRevDurSec: 0, lastBurstClockSec: -99,
      };
    }
    const fenceDetourSt = globalThis.__FSM_FENCE_DETOUR_STATE__;
    if (!Array.isArray(fenceDetourSt.revBursts)) fenceDetourSt.revBursts = [];
    function resetRevAndFenceDetourState() {
      revWinGlobal.events.length = 0;
      egoRevWindowCumSec = 0;
      fenceDetourSt.revBursts.length = 0;
      fenceDetourSt.detourLeftSec = 0;
      fenceDetourSt.cleanStreetSec = 0;
      fenceDetourSt.activeRevDurSec = 0;
    }
    // FSM v225e..v225h (#2297 P0 #3 & #2325 P0 #2 — E289 c08/c09 & E292 c01 1-frame `s1=in_vehicle` flicker cure):
    // Require `>= 0.35s` continuous `curObs.s1 === "in_vehicle"` (`liveS1InVehConfirmSec >= 0.35`) BEFORE latching
    // `everSawLiveS1InVehAmbient = true`, so a 0.02s 1-frame flicker beside an SUV NEVER locks on-foot phantom driving!
    let everSawLiveS1InVehAmbient = false;
    let liveS1InVehConfirmSec = 0;
    let onFootAmbientRpmStallSec = 0;
    let onFootBevCutStallSec = 0;
    let prevTickZeroPedalOrCbfCut = false;
    function updateAmbientOnFootStall(curObs, curDt, zeroPedalCutFlag) {
      if (!curObs || typeof curObs !== "object") return;
      const hasE = curObs.egoSpeed !== undefined && curObs.egoSpeed !== null && Number.isFinite(Number(curObs.egoSpeed));
      const eVal = hasE ? Number(curObs.egoSpeed) : 99;
      const hasF = curObs.flowMagMean !== undefined && curObs.flowMagMean !== null && Number.isFinite(Number(curObs.flowMagMean));
      const fVal = hasF ? Number(curObs.flowMagMean) : 99;
      const seatedHighCovCar = Boolean(
        (everSawLiveS1InVehAmbient || vehicleConfirmedDriven || hasMovedSinceEntry) &&
        curObs.traffic && curObs.traffic.egoCarVisible === true &&
        Number(curObs.traffic.egoCarCoverage) >= 0.65
      );
      const unconfirmedNoEgoCarOnFoot = Boolean(
        curObs.s1 === "on_foot" &&
        !everSawLiveS1InVehAmbient &&
        !vehicleConfirmedDriven &&
        !hasMovedSinceEntry &&
        ((hasF && fVal >= 0.004) || (hasE && eVal >= 0.02)) &&
        curObs.traffic &&
        curObs.traffic.egoCarVisible === false &&
        (!Number.isFinite(Number(curObs.traffic.egoCarCoverage)) || Number(curObs.traffic.egoCarCoverage) < 0.25)
      );
      const unconfirmedRedBesideOnFoot = Boolean(
        curObs.s1 === "on_foot" &&
        !everSawLiveS1InVehAmbient &&
        !vehicleConfirmedDriven &&
        !hasMovedSinceEntry &&
        curObs.traffic && curObs.traffic.egoVehicle &&
        (curObs.traffic.egoVehicle.egoOwnRedSuvRisk === true || (Number(curObs.traffic.egoVehicle.egoRedFrac) || 0) >= 0.12)
      );
      if (curObs.s1 === "in_vehicle") {
        liveS1InVehConfirmSec += curDt;
        if ((liveS1InVehConfirmSec + 1e-6) >= 0.35 || vehicleConfirmedDriven || hasMovedSinceEntry) {
          everSawLiveS1InVehAmbient = true;
          onFootAmbientRpmStallSec = 0;
          onFootBevCutStallSec = 0;
        }
      } else {
        liveS1InVehConfirmSec = 0;
        if (unconfirmedNoEgoCarOnFoot || unconfirmedRedBesideOnFoot) {
          onFootAmbientRpmStallSec += curDt;
          if (zeroPedalCutFlag) onFootBevCutStallSec += curDt;
        } else if (
          curObs.s1 === "on_foot" &&
          !seatedHighCovCar && (
            (hasF && fVal < 0.004 && (!hasE || eVal < 0.035)) ||
            (hasE && eVal < 0.015 && (!hasF || fVal < 0.008))
          )
        ) {
          if (!everSawLiveS1InVehAmbient && !vehicleConfirmedDriven && !hasMovedSinceEntry) onFootAmbientRpmStallSec += curDt;
          if (zeroPedalCutFlag && !vehicleConfirmedDriven && !hasMovedSinceEntry) onFootBevCutStallSec += curDt;
        } else if (hasE && eVal >= 0.06 && (!hasF || fVal >= 0.012) && (curObs.s1 !== "on_foot" || everSawLiveS1InVehAmbient || vehicleConfirmedDriven || hasMovedSinceEntry)) {
          onFootAmbientRpmStallSec = 0;
          onFootBevCutStallSec = 0;
        } else if (curObs.s1 !== "on_foot" || seatedHighCovCar || (hasF && fVal >= 0.010)) {
          onFootAmbientRpmStallSec = Math.max(0, onFootAmbientRpmStallSec - curDt * 0.5);
          onFootBevCutStallSec = Math.max(0, onFootBevCutStallSec - curDt * 0.5);
        }
      }
    }
    function detectBevOpenFlankExitSign(bObj) {
      if (!bObj || typeof bObj !== "object" || bObj.bev3dVoxelActive !== true) return 0;
      const cC = (bObj.cmdArcClearM !== undefined && bObj.cmdArcClearM !== null && Number.isFinite(Number(bObj.cmdArcClearM))) ? Number(bObj.cmdArcClearM) : 99.0;
      const bfc = (bObj.bestFwdClearM !== undefined && bObj.bestFwdClearM !== null && Number.isFinite(Number(bObj.bestFwdClearM))) ? Number(bObj.bestFwdClearM) : 0.0;
      const lM = (bObj.leftClearM !== undefined && bObj.leftClearM !== null && Number.isFinite(Number(bObj.leftClearM))) ? Number(bObj.leftClearM) : 0.0;
      const rM = (bObj.rightClearM !== undefined && bObj.rightClearM !== null && Number.isFinite(Number(bObj.rightClearM))) ? Number(bObj.rightClearM) : 0.0;
      const bSt = (bObj.bestArcSteer !== undefined && bObj.bestArcSteer !== null && Number.isFinite(Number(bObj.bestArcSteer))) ? Number(bObj.bestArcSteer) : 0.0;
      if (cC >= 4.5 && bObj.cmdArcBlocked !== true) return 0;
      if (Math.max(lM, rM) < 5.5 && !(bfc >= 5.5 && Math.abs(bSt) >= 0.25)) return 0;
      if (Math.abs(rM - lM) >= 1.0) return rM > lM ? 1 : -1;
      if (Math.abs(bSt) >= 0.20) return bSt >= 0 ? 1 : -1;
      return 0;
    }
    let closeBayDriveAwaySec = 0;
    // v173-vehicle-frame-depth (#1419/#1421/#1423 Option A — Camera-First Friendly-View Pre-Align):
    // When `in_vehicle` & trusted minimap arrow shows severe misalignment (`|arrowHeadingDeg| > 32°`),
    // pause throttle (`r2=0, l2=0, lx=0`, K6-clean `stage: "qte_lockpick"`) and slew `rx` in the verified
    // same-sign direction until `|arrowHeadingDeg| <= 18°` (max 2.5s hold + cooldown; exempted under wanted/unstuck).
    let camAlignActive = false;
    let camAlignElapsedSec = 0;
    let camAlignCooldownSec = 0;
    let camAlignLastSign = 1;
    let camAlignKeepLx = false;
    // v173 (#1433/#1434 Pay 'n' Spray Stealth-First + Hidden Alley Cover)
    // + v209 Fix 2D (#1981/#1982 E258 c01 46.5s & E260 c11..c12 45.7s infinite cross-slice stealth freeze cure!):
    // Persist cumulative `alleyStealthWaitSec` & `alleyStealthCooldownSec` across 8s/20s slices (non-zombie: cleanly
    // reset on loading/cutscene/menu/map, `!wantedNowOpt`, or `!inHiddenAlleyOpt`) so the 20.0s cap is reachable!
    let policeBoxedInSec = 0;
    let alleyStealthWaitSec = c.preserveHighCenteredState
      ? Math.max(0, Number(globalThis.__FSM_ALLEY_STEALTH_WAIT_SEC__) || 0)
      : 0;
    let alleyStealthCooldownSec = c.preserveHighCenteredState
      ? Math.max(0, Number(globalThis.__FSM_ALLEY_STEALTH_COOLDOWN_SEC__) || 0)
      : 0;
    if (!c.preserveHighCenteredState) {
      globalThis.__FSM_ALLEY_STEALTH_WAIT_SEC__ = 0;
      globalThis.__FSM_ALLEY_STEALTH_COOLDOWN_SEC__ = 0;
    }
    let alleyHighSirenSec = 0;
    // v180-no-suicide-bailout-and-curb-rev-cure (#1515 E210 c07 119ft & c16 0.35mi):
    // Track physical vehicle motion during `ego_stuck_rev` so a car actively backing free always gets a clean
    // `2.0s` `ego_unstuck_pullout` drive-away grace window instead of instant `triangle` suicide into `1★` cops!
    let revMovedThisBurstSec = 0;
    let postRevBreakoutGraceSec = 0;
    let prevWasActiveRev = false;

    function* executePassengerSlideToDriver(tagName) {
      let pt = 0;
      while (pt < 0.18 && elapsed < durationSec) {
        const pObs = ctx.obs || {};
        if (pObs.s1 === "menu" || pObs.s1 === "map") break;
        yield {
          lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0,
          buttons: ["dpad_right"],
          stage: "switch_seat",
          tag: tagName,
        };
        const pdt = stepDt(ctx.obs);
        pt += pdt;
        elapsed += pdt;
        advanceEgoRevWindow(pdt, 0);
        updateAmbientOnFootStall(pObs, pdt, true);
      }
      let wt = 0;
      while (wt < 1.10 && elapsed < durationSec) {
        const wObs = ctx.obs || {};
        if (wObs.s1 === "menu" || wObs.s1 === "map") break;
        const hasWFlow = wObs.flowMagMean !== undefined && wObs.flowMagMean !== null && Number.isFinite(Number(wObs.flowMagMean));
        const wFlow = hasWFlow ? Number(wObs.flowMagMean) : null;
        if (
          wObs.minimapDiff !== undefined && wObs.minimapDiff !== null &&
          Number.isFinite(Number(wObs.minimapDiff)) && Number(wObs.minimapDiff) >= 2.2 &&
          (!hasWFlow || wFlow >= 0.018)
        ) {
          break;
        }
        yield {
          lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0,
          buttons: [],
          stage: "switch_seat",
          tag: tagName,
        };
        const wdt = stepDt(ctx.obs);
        wt += wdt;
        elapsed += wdt;
        advanceEgoRevWindow(wdt, 0);
        updateAmbientOnFootStall(wObs, wdt, true);
      }
      egoStuckTimer = 0;
      fastCrashStuckSec = 0;
      audioBurnoutStuckSec = 0;
      openRoadDeadStopSec = 0;
      wallWedgeTimer = 0;
      // v140-pit165 (#1138 E165 c06 f=1435): Do not wipe dead-stop/wedged timers completely to 0 on a useless
      // passenger-seat probe inside a locked/trapped vehicle — preserve half credit so unstuck still fires promptly!
      mmDeadStopSec = Math.min(mmDeadStopSec, 2.0);
      zeroDispWedgedSec = Math.min(zeroDispWedgedSec, 2.5);
      passengerProbeStallSec = 0;
    }
    // Pit Stop 81 (#827 E81 c08 89s GPS-less blue Lexus cruise): track clean moving time with gps=0 & !wanted!
    let cleanDriveNoGpsSec = Math.max(0, Number(c.initialCleanDriveNoGpsSec) || 0);
    const retryGpsThresholdSec = (c.retryGpsNoGpsSec !== undefined && Number.isFinite(Number(c.retryGpsNoGpsSec)))
      ? Math.max(2.0, Number(c.retryGpsNoGpsSec))
      : 22.0;
    const enableRetryGpsLock = Boolean(c.enableRetryGpsLock);
    // Epoch 31 Mid-Run Hotfix #1 (c07 6.3x time dilation!): use wall-clock stepDt tracker (up to 0.65s/tick)
    // so slow live PS5 ticks (~634ms clamped to obs.dt=0.10s) never stretch 3s stuck timers to 19s or 20s slices to 132s!
    const stepDt = (C && typeof C.createStepDtTracker === "function") ? C.createStepDtTracker(0.5) : C.safeDt;

    // v209 Fix 1D (#1981/#1982 E261 c10 f=474..502 -> f=503): Never slice-truncate an active close-bay reverse
    // (`courtyard_bay_realign` or `courtyard_bay_offset_realign` Phase 1) at 0.57s! Grant bounded `+3.5s` grace
    // ONLY while reversing in live gameplay (immediately cancelled on menu/map/loading/cutscene/in_water).
    let lastOptALoopElapsed = -1.0;
    let optANoYieldLoops = 0;

    while (
      elapsed < durationSec ||
      ((courtyardBayRealignLeftSec > 0 || closeBayOffsetPhase1LeftSec > 0) && elapsed < durationSec + 3.5)
    ) {
      const obs = ctx.obs || {};
      const dt = stepDt(obs);
      if (elapsed === lastOptALoopElapsed) {
        optANoYieldLoops += 1;
        if (optANoYieldLoops >= 3) {
          optANoYieldLoops = 0;
          if (elapsed >= durationSec) {
            courtyardBayRealignLeftSec = 0;
            closeBayOffsetPhase1LeftSec = 0;
          }
          yield {
            lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0,
            buttons: [], stage: "driving", tag: "pos:fsm_zero_yield_guard",
          };
          elapsed += stepDt(ctx.obs);
          lastOptALoopElapsed = elapsed;
          continue;
        }
      } else {
        optANoYieldLoops = 0;
        lastOptALoopElapsed = elapsed;
      }
      const forceCorridorSF = Boolean(ctx.flags && ctx.flags.forceCorridorSF);
      const liveCfg = C.readCorridorLiveConfig("opt_a_toggle_shield", corridorDefaults, c, forceCorridorSF);

      if (ctx.flags && ctx.flags.k3NeedsHotwire) {
        sawK3 = true;
        if (exitOnK3) {
          return {
            ok: true,
            reason: "k3_needs_hotwire",
            needsHotwire: true,
            causalVehicleLatched: causalVehicleLatched,
            interventions: interventions,
            elapsed: elapsed,
          };
        }
      }

      // Pit Stop 19 (#531) + v206 (#1910/#1918 E252 c09..c18 19-min Slot-6 personal-car GPS spoof cure):
      // Parse top-compass Pay 'n' Spray HUD distance banner FIRST so weak cyan personal-car icon spoofs
      // (`minimapGpsConf < 0.70` + `personalCarVisible` + ZERO HUD banner) are cleanly treated as `NO_GPS`
      // (`gpsActiveNow = false`, `sliceGpsSec` not inflated -> `set_paynspray_waypoint` triggers cleanly!),
      // while genuine Pay 'n' Spray routes (`minimapGpsConf >= 0.70` OR HUD distance banner) are 100% preserved!
      fastLoopEmaDt = fastLoopEmaDt <= 0 ? dt : (0.7 * fastLoopEmaDt + 0.3 * dt);
      const ocrDistTrack = (C && typeof C.parsePayNSprayDistanceMiles === "function")
        ? C.parsePayNSprayDistanceMiles(obs)
        : null;
      const ocrDistMilesNow = (typeof ocrDistTrack === "number" && Number.isFinite(ocrDistTrack))
        ? ocrDistTrack
        : (ocrDistTrack && Number.isFinite(Number(ocrDistTrack.miles)) ? Number(ocrDistTrack.miles) : null);
      // v194: Maintain cross-call HUD Pay 'n' Spray distance state (`__FSM_HUD_DIST_STATE__`) across 1Hz live OCR
      // intervals so mid-drive lockpick veto (`< 0.50 mi`), canopy zero-displacement progress checks, and `<= 0.08 mi`
      // 1★ Finish-to-Bay priority remain rock-solid between OCR samples!
      const hasMinimapConfField = obs.minimapGpsConf !== undefined && obs.minimapGpsConf !== null && Number.isFinite(Number(obs.minimapGpsConf));
      const rawGpsConfNow = hasMinimapConfField ? Number(obs.minimapGpsConf) : 0.0;
      const rawGpsActivePreSpoof = hasMinimapConfField
        ? (rawGpsConfNow >= 0.35)
        : Boolean(obs.gpsDetected);
      if (obs.s1 === "menu" || obs.s1 === "map") {
        globalThis.__FSM_ALLEY_STEALTH_WAIT_SEC__ = 0;
        globalThis.__FSM_ALLEY_STEALTH_COOLDOWN_SEC__ = 0;
        alleyStealthWaitSec = 0;
        alleyStealthCooldownSec = 0;
        courtyardBayRealignLeftSec = 0;
        courtyardBayRealignElapsedSec = 0;
        courtyardBayPullInLeftSec = 0;
        closeBayOffsetPhase1LeftSec = 0;
        closeBayOffsetPhase2LeftSec = 0;
        bevWallPinFastSec = 0;
        bevPreImpactSec = 0;
        bevParallaxCloseDwellSec = 0;
        bevPreImpactHoldSec = 0;
        audioCrashWallPinSec = 0;
        bevStaticBlockedPinSec = 0;
        audioBurnoutFastSec = 0;
        egoRevRearStallSec = 0;
        bumperRevRearStallSec = 0;
        upperHoodRevElapsedSec = 0;
        upperHoodRevRearStallSec = 0;
        rearPeekActive = false;
        rearPeekElapsedSec = 0;
        rearPeekSettleLeftSec = 0;
        rearPeekMeasuredClearM = null;
        drivingParallaxLeftSec = 0;
        bevCbfState.parallaxDwellSec = 0.0;
        bevCbfState.emaParFrontMinM = 32.0;
        bevCbfState.stallRevSec = 0.0;
        bevCbfStallRevArmed = false;
      }
      if (obs.s1 === "loading" || obs.s1 === "cutscene") {
        globalThis.__FSM_HUD_DIST_STATE__ = null;
        globalThis.__FSM_PCAR_GPS_SPOOF_CONFIRM_SEC__ = 0;
        globalThis.__FSM_PCAR_GPS_SPOOF_LATCH_SEC__ = 0;
        globalThis.__FSM_ALLEY_STEALTH_WAIT_SEC__ = 0;
        globalThis.__FSM_ALLEY_STEALTH_COOLDOWN_SEC__ = 0;
        alleyStealthWaitSec = 0;
        alleyStealthCooldownSec = 0;
        courtyardBayRealignLeftSec = 0;
        courtyardBayRealignElapsedSec = 0;
        courtyardBayPullInLeftSec = 0;
        closeBayOffsetPhase1LeftSec = 0;
        closeBayOffsetPhase2LeftSec = 0;
        bevWallPinFastSec = 0;
        bevPreImpactSec = 0;
        bevParallaxCloseDwellSec = 0;
        bevPreImpactHoldSec = 0;
        audioCrashWallPinSec = 0;
        bevStaticBlockedPinSec = 0;
        audioBurnoutFastSec = 0;
        egoRevRearStallSec = 0;
        bumperRevRearStallSec = 0;
        upperHoodRevElapsedSec = 0;
        upperHoodRevRearStallSec = 0;
        rearPeekActive = false;
        rearPeekElapsedSec = 0;
        rearPeekSettleLeftSec = 0;
        rearPeekMeasuredClearM = null;
        drivingParallaxLeftSec = 0;
        unifiedSlew.initialized = false;
        unifiedSlew.lx = 0.0;
        unifiedSlew.holdSign = 0;
        unifiedSlew.holdSec = 0.0;
        unifiedSlew.crashCutLockSec = 0.0;
        unifiedSlew.crashCutLockedSign = 0;
        unifiedSlew.upperHoodLockSec = 0.0;
        unifiedSlew.upperHoodLockedSign = 0;
        resetBevSmoothState();
        resetLatticeMpcState();
      } else if (
        ocrDistMilesNow !== null &&
        obs.s1 !== "menu" &&
        obs.s1 !== "map" &&
        (rawGpsActivePreSpoof || obs.s1 === "in_vehicle" || causalVehicleLatched || everInVehicle)
      ) {
        globalThis.__FSM_HUD_DIST_STATE__ = { miles: ocrDistMilesNow, staleSec: 0 };
      } else if (globalThis.__FSM_HUD_DIST_STATE__ && typeof globalThis.__FSM_HUD_DIST_STATE__ === "object") {
        globalThis.__FSM_HUD_DIST_STATE__.staleSec = Math.min(999, (Number(globalThis.__FSM_HUD_DIST_STATE__.staleSec) || 0) + dt);
        if (globalThis.__FSM_HUD_DIST_STATE__.staleSec > 45.0) {
          globalThis.__FSM_HUD_DIST_STATE__ = null;
        }
      }
      const hudStateOpt = (globalThis.__FSM_HUD_DIST_STATE__ && typeof globalThis.__FSM_HUD_DIST_STATE__ === "object")
        ? globalThis.__FSM_HUD_DIST_STATE__
        : null;
      const activeHudDistMilesOpt = (ocrDistMilesNow !== null && obs.s1 !== "menu" && obs.s1 !== "map")
        ? ocrDistMilesNow
        : (hudStateOpt && Number.isFinite(Number(hudStateOpt.miles)) && Number(hudStateOpt.staleSec) <= 40.0
          ? Number(hudStateOpt.miles)
          : null);
      const hasAnyPayNSprayHudBannerOpt = Boolean(
        activeHudDistMilesOpt !== null ||
        (C && typeof C.hasLivePayNSprayHudBanner === "function" && C.hasLivePayNSprayHudBanner(obs))
      );
      const pCarGpsInfoPre = (C && typeof C.readPersonalCarMinimap === "function")
        ? C.readPersonalCarMinimap(obs)
        : {
          visible: Boolean(obs.route && obs.route.personalCarVisible === true),
          distNorm: (obs.route && Number.isFinite(Number(obs.route.personalCarDistNorm)))
            ? clamp(Number(obs.route.personalCarDistNorm), 0.0, 1.0) : 1.0,
          bearing: (obs.route && Number.isFinite(Number(obs.route.personalCarBearing)))
            ? clamp(Number(obs.route.personalCarBearing), -1.0, 1.0) : 0.0,
        };
      if (obs.s1 === "loading" || obs.s1 === "cutscene" || hasAnyPayNSprayHudBannerOpt || (hasMinimapConfField && rawGpsConfNow >= 0.70)) {
        globalThis.__FSM_PCAR_GPS_SPOOF_CONFIRM_SEC__ = 0;
        globalThis.__FSM_PCAR_GPS_SPOOF_LATCH_SEC__ = 0;
      } else if (hasMinimapConfField && rawGpsConfNow >= 0.15 && rawGpsConfNow < 0.70 && pCarGpsInfoPre.visible) {
        globalThis.__FSM_PCAR_GPS_SPOOF_CONFIRM_SEC__ = Math.min(10.0, (Number(globalThis.__FSM_PCAR_GPS_SPOOF_CONFIRM_SEC__) || 0) + dt);
        if ((Number(globalThis.__FSM_PCAR_GPS_SPOOF_CONFIRM_SEC__) + 1e-6) >= 0.35) {
          globalThis.__FSM_PCAR_GPS_SPOOF_LATCH_SEC__ = 10.5;
        }
      } else {
        globalThis.__FSM_PCAR_GPS_SPOOF_CONFIRM_SEC__ = Math.max(0, (Number(globalThis.__FSM_PCAR_GPS_SPOOF_CONFIRM_SEC__) || 0) - dt * 0.5);
        if ((Number(globalThis.__FSM_PCAR_GPS_SPOOF_LATCH_SEC__) || 0) > 0) {
          globalThis.__FSM_PCAR_GPS_SPOOF_LATCH_SEC__ = Math.max(0, Number(globalThis.__FSM_PCAR_GPS_SPOOF_LATCH_SEC__) - dt);
        }
      }
      const personalCarSpoofingGpsNow = Boolean(
        C && typeof C.isPersonalCarSpoofingGps === "function" &&
        C.isPersonalCarSpoofingGps(obs, { hasHudBanner: hasAnyPayNSprayHudBannerOpt })
      );
      const gpsActiveNow = !personalCarSpoofingGpsNow && rawGpsActivePreSpoof;
      if (gpsActiveNow) {
        everSawGps = true;
        sawLiveGpsInSlice = true;
        gpsClearedSec = 0;
        sliceGpsSec += dt;
      } else if (everSawGps) {
        gpsClearedSec += dt;
      }
      const midDriveNearPayNSprayHudOpt = Boolean(
        gpsActiveNow &&
        activeHudDistMilesOpt !== null &&
        activeHudDistMilesOpt < 0.50
      );
      // v185-promenade-breakout-and-dest-debounce (#1566 E215 c14 f=1830..2626 false intersection destInMinimap cure!):
      // 1) Reject >= 0.15 英里 (>= 792 ft) AND hold a 6.0s recent-OCR far latch across ~1.3s live OCR intervals
      //    (cleared immediately on any close OCR < 0.15 mi such as "200 英尺"), aborting any stale bay-realign too!
      // 2) Require sustained `destInMinimap === true && destDistNorm <= 0.65` for `>= 0.40s` (and >= 12 frames at live
      //    20-60Hz `fastLoopEmaDt <= 0.065`) on live PS5 or street speed (`mm >= 5.5`) BEFORE arming `final_garage_homing`,
      //    `destHomingCoastArmed`, or `sinceCloseBaySec` (`courtyard_bay_offset_realign`)!
      const ocrFarNowRaw = Boolean(
        ocrDistMilesNow !== null &&
        ocrDistMilesNow >= 0.15
      );
      if (ocrFarNowRaw) {
        recentOcrFarFromShopSec = 6.0;
      } else if (ocrDistMilesNow !== null && ocrDistMilesNow < 0.15) {
        recentOcrFarFromShopSec = 0;
      } else if (recentOcrFarFromShopSec > 0) {
        recentOcrFarFromShopSec = Math.max(0, recentOcrFarFromShopSec - dt);
      }
      const ocrFarFromShopNow = Boolean(ocrFarNowRaw || recentOcrFarFromShopSec > 0);
      // v203 Catch A (#1865/#1866 E247 c09..c14 12-min Slot-6 personal-car orbit cure!):
      // Guard `final_garage_homing` / `courtyard_bay_realign` against false `route.destInMinimap === true` triggers
      // caused by Jason's own bright-cyan `personalCar` icon (`|destBearing - personalCarBearing| < 0.45` circularly,
      // plus rolling `10.5s` latch across 2..9.5s personal-car visibility flicker gaps once sustained `>= 0.35s`) when
      // ZERO close Pay 'n' Spray HUD distance banner (`activeHudDistMilesOpt <= 0.12`) is present!
      // Preserves 100% of genuine Pay 'n' Spray sells (all 6/6 GOLD sells + E247 c06 where `|dBear - pBear| = 0.98`!).
      const rawDestInNowUnchecked = Boolean(obs.route && typeof obs.route === "object" && obs.route.destInMinimap === true);
      const rawDestBearForPC = (rawDestInNowUnchecked && Number.isFinite(Number(obs.route.destBearing)))
        ? clamp(Number(obs.route.destBearing), -1.0, 1.0)
        : null;
      const pCarInfoOpt = (C && typeof C.readPersonalCarMinimapInfo === "function")
        ? C.readPersonalCarMinimapInfo(obs)
        : {
          visible: Boolean(obs.route && obs.route.personalCarVisible === true),
          distNorm: (obs.route && Number.isFinite(Number(obs.route.personalCarDistNorm)))
            ? clamp(Number(obs.route.personalCarDistNorm), 0.0, 1.0) : 1.0,
          bearing: (obs.route && Number.isFinite(Number(obs.route.personalCarBearing)))
            ? clamp(Number(obs.route.personalCarBearing), -1.0, 1.0) : 0.0,
        };
      const hasRecentCloseShopHudOpt = Boolean(
        activeHudDistMilesOpt !== null &&
        activeHudDistMilesOpt > 0.0 &&
        activeHudDistMilesOpt <= 0.12
      );
      let directPersonalCarSpoofNow = false;
      if (obs.s1 === "loading" || obs.s1 === "cutscene" || hasRecentCloseShopHudOpt) {
        globalThis.__FSM_PCAR_SPOOF_CONFIRM_SEC__ = 0;
        globalThis.__FSM_PCAR_SPOOF_LATCH_SEC__ = 0;
      } else {
        const pCarBearDiffRaw = (rawDestBearForPC !== null && pCarInfoOpt.visible)
          ? Math.abs(rawDestBearForPC - pCarInfoOpt.bearing)
          : 9.9;
        const pCarCircBearDiff = Math.min(pCarBearDiffRaw, 2.0 - pCarBearDiffRaw);
        directPersonalCarSpoofNow = Boolean(
          rawDestInNowUnchecked &&
          pCarInfoOpt.visible &&
          pCarCircBearDiff < 0.45
        );
        if (directPersonalCarSpoofNow) {
          globalThis.__FSM_PCAR_SPOOF_CONFIRM_SEC__ = Math.min(10.0, (Number(globalThis.__FSM_PCAR_SPOOF_CONFIRM_SEC__) || 0) + dt);
          if ((Number(globalThis.__FSM_PCAR_SPOOF_CONFIRM_SEC__) + 1e-6) >= 0.35) {
            globalThis.__FSM_PCAR_SPOOF_LATCH_SEC__ = 10.5;
          }
        } else {
          globalThis.__FSM_PCAR_SPOOF_CONFIRM_SEC__ = Math.max(0, (Number(globalThis.__FSM_PCAR_SPOOF_CONFIRM_SEC__) || 0) - dt * 0.5);
          if (pCarInfoOpt.visible && pCarInfoOpt.distNorm <= 0.65 && (Number(globalThis.__FSM_PCAR_SPOOF_LATCH_SEC__) || 0) > 0) {
            globalThis.__FSM_PCAR_SPOOF_LATCH_SEC__ = 10.5;
          } else if ((Number(globalThis.__FSM_PCAR_SPOOF_LATCH_SEC__) || 0) > 0) {
            globalThis.__FSM_PCAR_SPOOF_LATCH_SEC__ = Math.max(0, Number(globalThis.__FSM_PCAR_SPOOF_LATCH_SEC__) - dt);
          }
        }
      }
      const personalCarSpoofingDestNow = Boolean(
        !hasRecentCloseShopHudOpt && (
          directPersonalCarSpoofNow ||
          (Number(globalThis.__FSM_PCAR_SPOOF_LATCH_SEC__) || 0) > 0
        )
      );
      const rawDestInNow = Boolean(rawDestInNowUnchecked && !personalCarSpoofingDestNow);
      const rawDestDistNow = (rawDestInNow && Number.isFinite(Number(obs.route.destDistNorm)))
        ? clamp(Number(obs.route.destDistNorm), 0.0, 1.0)
        : 1.0;
      const hasMmDestNow = obs.minimapDiff !== undefined && obs.minimapDiff !== null && Number.isFinite(Number(obs.minimapDiff));
      const mmDestNow = hasMmDestNow ? Number(obs.minimapDiff) : 0;
      const requireSustainedCloseDest = Boolean((hasMmDestNow && mmDestNow >= 5.5) || fastLoopEmaDt <= 0.065);
      let destCloseSustainedNow = false;
      if (rawDestInNow && !ocrFarFromShopNow) {
        destInMinimapHoldSec += dt;
        closeBayDriveAwaySec = 0;
        if (Number.isFinite(Number(obs.route.destBearing))) {
          const curSigBear = clamp(Number(obs.route.destBearing), -1.0, 1.0);
          if (Math.abs(curSigBear) >= 0.12) {
            lastSignificantDestBearing = curSigBear;
          }
        }
        if (rawDestDistNow <= 0.65) {
          destInMinimapCloseHoldSec += dt;
          destInMinimapCloseFrames += 1;
        } else {
          destInMinimapCloseHoldSec = 0;
          destInMinimapCloseFrames = 0;
        }
        // v209 Fix 1B (#1981/#1982 E261 c10 f=505..529, f=1219..1458 & c11 f=2263..2634):
        // Once ALREADY hot-locked inside the close Pay 'n' Spray bay (`sinceCloseBaySec <= 8.0`,
        // `gpsConf < 0.35`, `rawDestDistNow <= 0.45`), bypass the cold-start `0.40s / 12-frame` street-glint
        // debounce across 1–2 frame `destInMinimap` flickers so `final_garage_homing` stays rock-solid instead
        // of chattering into `neural_passthrough` / `cruise_floor` / `drop_phantom_l2` 20x in 5s!
        const closeBayHotLockedNow = Boolean(
          rawDestDistNow <= 0.45 &&
          sinceCloseBaySec <= 8.0 &&
          (Number(obs.minimapGpsConf) || 0) < 0.35
        );
        destCloseSustainedNow = (requireSustainedCloseDest && !closeBayHotLockedNow)
          ? Boolean(rawDestDistNow <= 0.65 && (destInMinimapCloseHoldSec + 1e-6) >= 0.40 && (fastLoopEmaDt > 0.065 || destInMinimapCloseFrames >= 12))
          : Boolean(rawDestDistNow <= 0.65);
        if (destCloseSustainedNow && (requireSustainedCloseDest || (destInMinimapHoldSec + 1e-6) >= 0.10)) {
          destHomingCoastArmed = true;
        }
        if (destCloseSustainedNow || rawDestDistNow > 0.65) {
          sinceDestInMinimapSec = 0;
          if (Number.isFinite(Number(obs.route.destBearing))) {
            lastDestBearing = clamp(Number(obs.route.destBearing), -1.0, 1.0);
          }
          if (Number.isFinite(Number(obs.route.destDistNorm))) {
            lastDestDistNorm = rawDestDistNow;
            if (destCloseSustainedNow && lastDestDistNorm <= 0.28 && (obs.s1 === "in_vehicle" || causalVehicleLatched || everInVehicle) && !(obs.isWanted === true || Number(obs.wantedLevel) > 0)) {
              sinceCloseBaySec = 0;
            } else if (lastDestDistNorm > 0.65) {
              closeBayOffsetAttempts = 0;
            }
          }
        }
      } else {
        destInMinimapHoldSec = 0;
        destInMinimapCloseHoldSec = 0;
        destInMinimapCloseFrames = 0;
        if (ocrFarFromShopNow || personalCarSpoofingDestNow) {
          destHomingCoastArmed = false;
          sinceDestInMinimapSec = 999;
          sinceCloseBaySec = 999;
          closeBayOffsetAttempts = 0;
          closeBayDriveAwaySec = 0;
          closeBayOffsetPhase1LeftSec = 0;
          closeBayOffsetPhase2LeftSec = 0;
          forecourtZeroDispSec = 0;
          courtyardBayRealignLeftSec = 0;
          courtyardBayRealignElapsedSec = 0;
          courtyardBayPullInLeftSec = 0;
          lastSignificantDestBearing = 0.0;
        } else {
          sinceDestInMinimapSec = Math.min(999, sinceDestInMinimapSec + dt);
          // v167-pit195 (#1338 E195 c05 f=2999..3400): A 0.22s overpass `destDistNorm <= 0.28` blip armed
          // `sinceCloseBaySec = 0`, then 10s of open-street driving (`gps>=0.70 & mm>=5.0` or `mm>=10.0`) left
          // `sinceCloseBaySec <= 25s` active and zeroed ALL stuck/reverse timers at `0.34 mi`! Clear stale
          // `sinceCloseBaySec` after `2.0s` of open-street drive-away (preserving real bay stalls at `mm < 2.0`
          // AND v201 P0 forecourt zero-flow pins where passing traffic jitters `mm >= 10` while `flow < 0.015`!).
          if (sinceCloseBaySec < 999) {
            const hasMmCbDa = obs.minimapDiff !== undefined && obs.minimapDiff !== null && Number.isFinite(Number(obs.minimapDiff));
            const mmCbDa = hasMmCbDa ? Number(obs.minimapDiff) : 0;
            const gpsCbDa = Number(obs.minimapGpsConf) || 0;
            const hasFlowCbDa = obs.flowMagMean !== undefined && obs.flowMagMean !== null && Number.isFinite(Number(obs.flowMagMean));
            const flowCbDa = hasFlowCbDa ? Number(obs.flowMagMean) : 1.0;
            if (((gpsCbDa >= 0.70 && mmCbDa >= 5.0) || mmCbDa >= 10.0) && (!hasFlowCbDa || flowCbDa >= 0.015)) {
              closeBayDriveAwaySec += dt;
              if ((closeBayDriveAwaySec + 1e-6) >= 2.0) {
                sinceCloseBaySec = 999;
                closeBayOffsetAttempts = 0;
                closeBayDriveAwaySec = 0;
              }
            } else {
              closeBayDriveAwaySec = Math.max(0, closeBayDriveAwaySec - dt * 0.5);
            }
          } else {
            closeBayDriveAwaySec = 0;
          }
        }
      }
      if (sinceCloseBaySec < 999) {
        sinceCloseBaySec = Math.min(999, sinceCloseBaySec + dt);
        if (sinceCloseBaySec > 25.0) closeBayOffsetAttempts = 0;
      }
      // v201 P0 (E235 c07 1★ -> 0★ clearance right outside open Pay 'n' Spray bay at <= 95 ft!):
      // While waiting out 1★ in the Pay 'n' Spray alley (`destDistNorm <= 0.25`), `sinceCloseBaySec` was gated off
      // by `isWanted`. The instant 1★ clears (`0★`), if we were just at `lastDestDistNorm <= 0.25` (`<= 12s` ago,
      // `gps < 0.25`, `!ocrFarFromShopNow`) OR HUD reads `<= 0.018 mi (95 ft)`, arm `sinceCloseBaySec` immediately
      // and persist `lastDestBearing`/`lastDestDistNorm` across 12s slices so bay homing stays locked into the bay!
      const hudForecourtArmNow = Boolean(
        activeHudDistMilesOpt !== null &&
        activeHudDistMilesOpt > 0.0 &&
        activeHudDistMilesOpt <= 0.018
      );
      if (
        !ocrFarFromShopNow &&
        !(obs.isWanted === true || Number(obs.wantedLevel) > 0) &&
        (obs.s1 === "in_vehicle" || causalVehicleLatched || everInVehicle) &&
        sinceCloseBaySec > 25.0 && (
          (lastDestDistNorm <= 0.25 && sinceDestInMinimapSec <= 12.0 && (Number(obs.minimapGpsConf) || 0) < 0.25 && closeBayDriveAwaySec < 1.0) ||
          (hudForecourtArmNow && (Number(obs.minimapGpsConf) || 0) < 0.25)
        )
      ) {
        sinceCloseBaySec = Math.min(sinceDestInMinimapSec, 2.0);
        if (lastDestDistNorm > 0.25 && hudForecourtArmNow) {
          lastDestDistNorm = 0.16;
        }
      }
      if (sinceCloseBaySec <= 25.0 && !ocrFarFromShopNow && !personalCarSpoofingDestNow) {
        globalThis.__FSM_LAST_BAY_BEARING__ = lastDestBearing;
        globalThis.__FSM_LAST_BAY_DIST__ = lastDestDistNorm;
        globalThis.__FSM_LAST_SIG_BAY_BEARING__ = Math.abs(lastSignificantDestBearing) >= 0.12 ? lastSignificantDestBearing : null;
      } else {
        globalThis.__FSM_LAST_BAY_BEARING__ = null;
        globalThis.__FSM_LAST_BAY_DIST__ = null;
        globalThis.__FSM_LAST_SIG_BAY_BEARING__ = null;
      }
      globalThis.__CLOSE_BAY_SINCE_SEC__ = sinceCloseBaySec;
      // Pit Stop 35 (#608 Fix A — c07 `落網` arrest false paynspray_bay_settle guard):
      // Track recency of wanted state (<=20s) & on-foot state right before loading (<=3.0s) so police arrests
      // NEVER impersonate Pay 'n' Spray garage cutscenes even if we had Mint-Cyan GPS earlier in the slice!
      if (obs.s1 === "on_foot" || obs.s1 === "in_combat") {
        sinceOnFootSec = 0;
      } else if (obs.s1 !== "loading") {
        sinceOnFootSec = Math.min(999, sinceOnFootSec + dt);
      }
      const S_wantedCheck = globalThis.__FSM_SURVIVAL_SF__;
      const wantedActiveThisTick = Boolean(
        obs.isWanted === true ||
        Number(obs.wantedLevel) > 0 ||
        (S_wantedCheck && (
          (typeof S_wantedCheck.isWantedNow === "function" && S_wantedCheck.isWantedNow(obs, ctx)) ||
          (typeof S_wantedCheck.isWantedForMapGuard === "function" && S_wantedCheck.isWantedForMapGuard(obs, ctx))
        ))
      );
      if (wantedActiveThisTick) {
        sinceWantedSec = 0;
      } else {
        sinceWantedSec = Math.min(999, sinceWantedSec + dt);
      }

      // v132-pit157 (#1107): Compute shop OCR & false-menu live-driving guard ONCE at top of tick,
      // and run Anti-Theft Self-Driving EV instant window-smash breakout BEFORE `evade_police_sf` and `s1 === "menu"` exit!
      const shopOcrRaw = (C && typeof C.detectPayNSprayShopOcr === "function")
        ? C.detectPayNSprayShopOcr(obs)
        : null;
      const falseMenuLiveDriveNow = Boolean(
        C && typeof C.isFalseMenuInLiveDriving === "function" &&
        C.isFalseMenuInLiveDriving(obs, shopOcrRaw)
      );
      const isRealMenuNow = obs.s1 === "menu" && !falseMenuLiveDriveNow;

      // v140-pit165 (#1138 E165 c06 f=0..367 `EON`/`EONT`/`EONU` autonomous self-driving EV trap):
      // When standalone uppercase `EON` EV branding is seen while seated AND unresponsive (`mm < 2.0` or frozen
      // `rfd < 0.35 && motion < 1.0`) for `>= 1.8s`, treat as a locked anti-theft EV and immediately smash out (`□`)!
      const seatedForAntiTheft = Boolean(
        obs.s1 === "in_vehicle" ||
        causalVehicleLatched ||
        everInVehicle ||
        falseMenuLiveDriveNow ||
        (Number(obs.minimapGpsConf) || 0) >= 0.35 ||
        Boolean(obs.traffic && obs.traffic.egoCarVisible === true)
      );
      const eonEvHitNow = Boolean(
        !allDrivingOff &&
        !isRealMenuNow &&
        obs.s1 !== "map" &&
        seatedForAntiTheft &&
        C && typeof C.detectEonAutonomousEvOcr === "function" &&
        C.detectEonAutonomousEvOcr(obs)
      );
      if (eonEvHitNow) {
        eonEvOcrGraceSec = 2.5;
      } else if (eonEvOcrGraceSec > 0) {
        eonEvOcrGraceSec = Math.max(0, eonEvOcrGraceSec - dt);
      }
      const hasMmEon = obs.minimapDiff !== undefined && obs.minimapDiff !== null && Number.isFinite(Number(obs.minimapDiff));
      const mmEon = hasMmEon ? Number(obs.minimapDiff) : 99.0;
      const hasRfdEon = obs.rawFrameDiff !== undefined && obs.rawFrameDiff !== null && Number.isFinite(Number(obs.rawFrameDiff));
      const rfdEon = hasRfdEon ? Number(obs.rawFrameDiff) : 99.0;
      const motEon = Number(obs.motion) || 0.0;
      const eonUnresponsiveNow = Boolean(
        eonEvOcrGraceSec > 0 &&
        seatedForAntiTheft &&
        ((hasMmEon && mmEon < 2.0) || (hasRfdEon && rfdEon < 0.35 && motEon < 1.0))
      );
      if (eonUnresponsiveNow) {
        eonEvLockedSec += dt;
      } else if ((hasMmEon && mmEon >= 3.5) || !seatedForAntiTheft) {
        eonEvLockedSec = 0;
      }
      const eonEvTrapTriggered = (eonEvLockedSec + 1e-6) >= 1.8;

      const antiTheftTrappedNow = Boolean(
        !allDrivingOff &&
        !isRealMenuNow &&
        obs.s1 !== "map" &&
        seatedForAntiTheft && (
          eonEvTrapTriggered ||
          (C && typeof C.detectAntiTheftTrapCarOcr === "function" && C.detectAntiTheftTrapCarOcr(obs))
        )
      );
      if (antiTheftTrappedNow) {
        eonEvLockedSec = 0;
        eonEvOcrGraceSec = 0;
        const stillTrappedInEv = function (curO) {
          if (!curO || curO.s1 === "map") return false;
          if (curO.s1 === "in_vehicle") return true;
          if ((Number(curO.minimapGpsConf) || 0) >= 0.35) return true;
          if (curO.traffic && curO.traffic.egoCarVisible === true) return true;
          return false;
        };
        for (let swC = 0; swC < 3 && elapsed < durationSec && stillTrappedInEv(ctx.obs); swC++) {
          let swH = 0;
          while (swH < 0.45 && elapsed < durationSec && stillTrappedInEv(ctx.obs)) {
            yield { lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0, buttons: ["square"], stage: "qte_mash_square", tag: "pos:smash_locked_window_exit" };
            const sdt = stepDt(ctx.obs);
            swH += sdt;
            elapsed += sdt;
          }
          let swR = 0;
          while (swR < 0.25 && elapsed < durationSec && stillTrappedInEv(ctx.obs)) {
            yield { lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0, buttons: [], stage: "qte_mash_square", tag: "pos:smash_locked_window_exit" };
            const sdt2 = stepDt(ctx.obs);
            swR += sdt2;
            elapsed += sdt2;
          }
        }
        causalVehicleLatched = false;
        vehicleConfirmedDriven = false;
        return {
          ok: true,
          reason: "anti_theft_trap_escaped",
          antiTheftEscaped: true,
          s1: (ctx.obs && ctx.obs.s1) || "on_foot",
          needsHotwire: false,
          causalVehicleLatched: false,
          vehicleConfirmedDriven: false,
          interventions: interventions + 1,
          elapsed: elapsed,
        };
      }

      // v133-pit158 (#1110 E157 c02..c07 8-min iFruit Smartphone Auto-Dismiss):
      // Overrides driving/walking immediately (even when VisionV31 misclassifies held phone as `in_vehicle` or
      // motion is 2.8..5.4!) and taps K6-clean `circle` (`stage: "dismiss_phone"`, `pos:dismiss_ifruit_phone`)
      // until the smartphone closes! Strictly excludes real Pay 'n' Spray / Pause / Save UI.
      if (
        !allDrivingOff &&
        !isRealMenuNow &&
        obs.s1 !== "map" &&
        C && typeof C.detectSmartphoneOcr === "function" &&
        C.detectSmartphoneOcr(obs, { nearPayNSpray: sinceDestInMinimapSec <= 15.0 })
      ) {
        for (let ipTap = 0; ipTap < 5 && elapsed < durationSec; ipTap++) {
          if (ipTap > 0 && (!ctx.obs || !C.detectSmartphoneOcr(ctx.obs, { nearPayNSpray: sinceDestInMinimapSec <= 15.0 }))) {
            break;
          }
          let ipH = 0;
          while (ipH < 0.18 && elapsed < durationSec) {
            yield { lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0, buttons: ["circle"], stage: "dismiss_phone", tag: "pos:dismiss_ifruit_phone" };
            const ipDt = stepDt(ctx.obs);
            ipH += ipDt;
            elapsed += ipDt;
          }
          let ipW = 0;
          while (ipW < 0.40 && elapsed < durationSec) {
            if (ctx.obs && !C.detectSmartphoneOcr(ctx.obs, { nearPayNSpray: sinceDestInMinimapSec <= 15.0 })) break;
            yield { lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0, buttons: [], stage: "dismiss_phone", tag: "pos:dismiss_ifruit_phone_wait" };
            const ipDt2 = stepDt(ctx.obs);
            ipW += ipDt2;
            elapsed += ipDt2;
          }
        }
        interventions++;
        if (ctx.obs && ctx.obs.s1 === "on_foot" && (Number(ctx.obs.minimapGpsConf) || 0) < 0.35 && !(ctx.obs.traffic && ctx.obs.traffic.egoCarVisible === true)) {
          causalVehicleLatched = false;
          vehicleConfirmedDriven = false;
        }
        continue;
      }

      // High-priority Survival Reflex Interrupts (swim_to_shore_sf -> evade_police_sf)
      // Epoch 14 Mid-Run Hotfix #1: Debounce `isInWaterNow` (`>= 0.45s` while driving/latched) so a 1-frame VisionV31
      // `is_in_water` blip on sunny concrete/silver paint NEVER aborts a Pay 'n' Spray drive and wipes `causalVehicleLatched`!
      // Pit Stop 55 (#708 Epoch 55 c06/c07 54s swimming `corridor_sf_drive` leak):
      // Whenever `matchSwimDivePromptCv` (`潛水 R1`) is active (while not `s1==="in_vehicle"` & `minimapGpsConf < 0.35`)
      // OR `s1 === "in_water"` without seated vehicle proof (`vehFrac < 0.08 && minimapGpsConf < 0.35 && !engineRunning`),
      // IMMEDIATELY abort driving (0s debounce, clear `causalVehicleLatched`) and hand off to `swim_to_shore_sf`!
      const S = globalThis.__FSM_SURVIVAL_SF__;
      if (!allDrivingOff && c.disableSurvivalReflex !== true && S && !isRealMenuNow && obs.s1 !== "map") {
        const divePromptScNow = (typeof S.matchSwimDivePromptCv === "function") ? S.matchSwimDivePromptCv(obs, ctx) : 0.0;
        const hasSeatedVehProofWater = Boolean(
          obs.s1 === "in_vehicle" ||
          (Number(obs.vehFrac) || 0) >= 0.08 ||
          (Number(obs.minimapGpsConf) || 0) >= 0.35 ||
          Boolean(obs.engineRunning)
        );
        const dryLandVetoNow = Boolean(typeof S.isDryLandMinimapVeto === "function" && S.isDryLandMinimapVeto(obs));
        const dryPoliceBlueFlashVetoNow = Boolean(
          typeof S.isDryPoliceBlueFlashWaterVeto === "function" &&
          S.isDryPoliceBlueFlashWaterVeto(obs, ctx, {
            divePromptSc: divePromptScNow,
            fromDriving: Boolean(causalVehicleLatched || everInVehicle),
            wantedRecent: Boolean(wantedActiveThisTick || sinceWantedSec <= 20.0),
          })
        );
        // v152-pit179 (#1221/#1222 E179 c06 f=1105..2260 & c08 f=320..406):
        // Explicit `潛水`/`浮上水面`/`上浮`/`游泳` OCR with no live driving GPS (`minimapGpsConf < 0.25`)
        // ALWAYS triggers 0s-debounce `swim_to_shore_sf` handoff EVEN when nighttime dark water / moored boat
        // hulls fool VisionV31 into `s1 === "in_vehicle"` (57-clip sweep: 5/5 TP, 0/52 FP!)!
        const swimOcrNoGpsNow = Boolean(
          typeof S.detectSwimOcrPrompt === "function" &&
          S.detectSwimOcrPrompt(obs) &&
          (Number(obs.minimapGpsConf) || 0) < 0.25
        );
        const immediateSwimNoCar = Boolean(
          swimOcrNoGpsNow || (
            !dryPoliceBlueFlashVetoNow &&
            (!dryLandVetoNow || divePromptScNow >= 0.78) && (
              (divePromptScNow >= 0.66 && obs.s1 !== "in_vehicle" && (Number(obs.minimapGpsConf) || 0) < 0.35) ||
              (obs.s1 === "in_water" && !hasSeatedVehProofWater)
            )
          )
        );
        const rawInWater = immediateSwimNoCar || (!dryPoliceBlueFlashVetoNow && typeof S.isInWaterNow === "function" && S.isInWaterNow(obs, ctx));
        if (rawInWater) {
          waterInterruptSec += dt;
        } else {
          waterInterruptSec = 0;
        }
        const waterConfirmedInDrive = immediateSwimNoCar || (rawInWater && (
          waterInterruptSec >= 0.45 ||
          (!everInVehicle && !causalVehicleLatched && obs.s1 === "in_water")
        ));
        if (waterConfirmedInDrive) {
          waterInterruptSec = 0;
          survivalInterrupts++;
          egoStuckTimer = 0;
          fastCrashStuckSec = 0;
          openRoadDeadStopSec = 0;
          wallWedgeTimer = 0;
          egoUnstuckLeftSec = 0;
          stuckThrottleSec = 0;
          unstuckLeftSec = 0;
          if (immediateSwimNoCar) {
            causalVehicleLatched = false;
            vehicleConfirmedDriven = false;
          }
          const swimRes = yield* ctx.call("swim_to_shore_sf", Object.assign({ maxDurationSec: 18.0 }, c.swim || {}));
          elapsed += (swimRes && Number(swimRes.elapsed)) ? Number(swimRes.elapsed) : dt;
          if (ctx.obs && ctx.obs.s1 !== "in_vehicle") {
            causalVehicleLatched = false;
            vehicleConfirmedDriven = false;
            if (exitOnStateChange) {
              return {
                ok: true,
                reason: "survival_recovery:swim_to_shore",
                s1: ctx.obs.s1,
                needsHotwire: sawK3,
                causalVehicleLatched: false,
                survivalInterrupts: survivalInterrupts,
                interventions: interventions,
                elapsed: elapsed,
              };
            }
          }
          continue;
        }
        if (destHomingEvadeSuppressSec > 0) {
          destHomingEvadeSuppressSec = Math.max(0, destHomingEvadeSuppressSec - dt);
          const rtSup = (obs.route && typeof obs.route === "object") ? obs.route : null;
          const sirenSup = (obs.audio && Number.isFinite(Number(obs.audio.siren))) ? Number(obs.audio.siren) : 0.0;
          const nearBayHudSup = Boolean(
            activeHudDistMilesOpt !== null &&
            activeHudDistMilesOpt <= 0.08 &&
            (gpsActiveNow || lastGpsSeenSec <= 12.0 || Boolean(c.payNSprayMarked || c.hadActiveGps)) &&
            (Number(obs.wantedLevel) || 0) <= 1 &&
            !(rtSup && rtSup.destOnCooldown === true)
          );
          if (
            (!(rtSup && rtSup.destInMinimap === true && rtSup.destOnCooldown !== true) && !nearBayHudSup) ||
            (Number(obs.wantedLevel) || 0) >= 3 ||
            sirenSup >= 0.78
          ) {
            destHomingEvadeSuppressSec = 0;
          }
        }
        const wantedNowOpt = Boolean(typeof S.isWantedNow === "function" && S.isWantedNow(obs, ctx));
        const wantedLvlOpt = Number(obs.wantedLevel) || 0;
        const rtStealthOpt = (obs.route && typeof obs.route === "object") ? obs.route : null;
        // v209 Fix 2B (#1981/#1982 E258 c01 & E260 c11..c12): Respect `!personalCarSpoofingDestNow` AND veto
        // Slot-6 own Red SUV spawn without any Pay 'n' Spray HUD/GPS proof from spoofing `destOpenStealthOpt`!
        const ownRedSuvBehindMmOpt = Boolean(
          typeof S.hasOwnRedSuvBehindMinimap === "function" && S.hasOwnRedSuvBehindMinimap(obs)
        );
        const ownRedSuvSpawnVetoOpt = Boolean(
          ownRedSuvBehindMmOpt &&
          !hasRecentCloseShopHudOpt &&
          !hasAnyPayNSprayHudBannerOpt &&
          rawGpsConfNow < 0.50
        );
        const destOpenStealthOpt = Boolean(
          !personalCarSpoofingDestNow &&
          !ownRedSuvSpawnVetoOpt &&
          rtStealthOpt &&
          rtStealthOpt.destInMinimap === true &&
          rtStealthOpt.destOnCooldown !== true
        );
        const destDistStealthOpt = (destOpenStealthOpt && Number.isFinite(Number(rtStealthOpt.destDistNorm))) ? Number(rtStealthOpt.destDistNorm) : 1.0;
        const inVehStealthOpt = Boolean(obs.s1 === "in_vehicle" || causalVehicleLatched);
        if (obs.s1 === "menu" || obs.s1 === "map") {
          alleyStealthWaitSec = 0;
          alleyStealthCooldownSec = 0;
          globalThis.__FSM_ALLEY_STEALTH_WAIT_SEC__ = 0;
          globalThis.__FSM_ALLEY_STEALTH_COOLDOWN_SEC__ = 0;
        } else if (alleyStealthCooldownSec > 0) {
          alleyStealthCooldownSec = Math.max(0, alleyStealthCooldownSec - dt);
          globalThis.__FSM_ALLEY_STEALTH_COOLDOWN_SEC__ = alleyStealthCooldownSec;
        }
        // v177-stealth-gps-and-conversion-cure (#1490 E207 c07 f=1767 1★ flash washout & c09 f=3992 map-close repaint):
        // Latch `lastGpsSeenSec` (<= 12.0s grace across red/blue minimap flash washouts) AND honor `c.payNSprayMarked`
        // / `c.hadActiveGps` so 1-frame GPS dropouts under 1★/2★ NEVER hijack a Pay 'n' Spray drive into `evade_police_drive`!
        if (gpsActiveNow || destOpenStealthOpt) {
          lastGpsSeenSec = 0;
        } else {
          lastGpsSeenSec = Math.min(999, lastGpsSeenSec + dt);
        }
        const hasPayNSprayRouteOpt = Boolean(
          gpsActiveNow ||
          destOpenStealthOpt ||
          lastGpsSeenSec <= 12.0 ||
          Boolean(c.payNSprayMarked || c.hadActiveGps)
        );
        const shopOcrStealthOpt = (C && typeof C.detectPayNSprayShopOcr === "function") ? C.detectPayNSprayShopOcr(obs) : null;
        const sirenStealthOpt = (obs.audio && Number.isFinite(Number(obs.audio.siren))) ? Number(obs.audio.siren) : 0.0;
        const inHiddenAlleyOpt = Boolean(
          obs.s1 === "in_vehicle" &&
          !ownRedSuvSpawnVetoOpt &&
          !personalCarSpoofingDestNow && (
            (destOpenStealthOpt && destDistStealthOpt <= 0.42) ||
            sinceCloseBaySec <= 15.0
          )
        );
        // v173 (#1433/#1434 Hidden Pay 'n' Spray Alley Cover) + v209 Fix 2B–2D (#1981/#1982):
        // 1) Require genuine `obs.s1 === "in_vehicle"` (NEVER freeze `on_foot` and skip `exitOnFootSec`!).
        // 2) Require `!personalCarSpoofingDestNow && !ownRedSuvSpawnVetoOpt` + real Pay 'n' Spray context
        //    (`shopOcr.policeBlocked` OR `destDist <= 0.18` with HUD/marked/driven proof).
        // 3) Enforce cross-slice global 20.0s cap + 15.0s cooldown so `8s`/`20s` slices can NEVER loop infinitely!
        if (wantedNowOpt && inHiddenAlleyOpt && wantedLvlOpt <= 2) {
          if (sirenStealthOpt >= 0.78) {
            alleyHighSirenSec += dt;
          } else {
            alleyHighSirenSec = 0;
          }
          const genuineBayProximityStealth = Boolean(
            destOpenStealthOpt &&
            destDistStealthOpt <= 0.18 && (
              hasRecentCloseShopHudOpt ||
              hasAnyPayNSprayHudBannerOpt ||
              Boolean(c.payNSprayMarked || c.hadActiveGps) ||
              vehicleConfirmedDriven
            )
          );
          const needAlleyCoverNow = Boolean(
            (Boolean(shopOcrStealthOpt && shopOcrStealthOpt.policeBlocked === true) || genuineBayProximityStealth) &&
            alleyStealthCooldownSec <= 0 &&
            alleyStealthWaitSec < 20.0 &&
            alleyHighSirenSec < 2.0
          );
          if (needAlleyCoverNow) {
            alleyStealthWaitSec += dt;
            globalThis.__FSM_ALLEY_STEALTH_WAIT_SEC__ = alleyStealthWaitSec;
            if (alleyStealthWaitSec >= 20.0) {
              alleyStealthCooldownSec = 15.0;
              globalThis.__FSM_ALLEY_STEALTH_COOLDOWN_SEC__ = alleyStealthCooldownSec;
            }
            policeBoxedInSec = 0;
            egoStuckTimer = 0;
            fastCrashStuckSec = 0;
            openRoadDeadStopSec = 0;
            wallWedgeTimer = 0;
            hoodBlockedPinSec = 0;
            wreckedFrozenSec = 0;
            interventions++;
            yield {
              lx: 0,
              ly: 0,
              rx: 0,
              ry: 0,
              r2: 0,
              l2: 0,
              buttons: [],
              stage: "driving",
              tag: makeTag("paynspray_alley_stealth_wait", toggles, true),
            };
            elapsed += dt;
            continue;
          }
        } else if (!wantedNowOpt || !inHiddenAlleyOpt) {
          alleyStealthWaitSec = 0;
          globalThis.__FSM_ALLEY_STEALTH_WAIT_SEC__ = 0;
          if (!wantedNowOpt) {
            alleyStealthCooldownSec = 0;
            globalThis.__FSM_ALLEY_STEALTH_COOLDOWN_SEC__ = 0;
            alleyHighSirenSec = 0;
            policeBoxedInSec = 0;
          }
        }
        // Track physical police box-in/pin while staying on Pay 'n' Spray route (`egoSpeed < 0.04` for >= 2.0s)
        // v194 (E225 c18 `191 ft` / `362 ft` 1★ Finish-to-Bay Priority):
        // When `hudDist <= 0.08 mi` (~422 ft) under `1★` ONLY (with active Pay 'n' Spray route & siren < 0.78),
        // keep `corridor_sf_drive` / `ego_stuck_rev` finishing the final turn straight into the Pay 'n' Spray bay
        // instead of letting a brief 2.0s cone/curb bump hijack into `evade_police_drive` (`7.5s` box-in tolerance,
        // paused while actively reversing off a curb/cone!). `2★`/`3★` and `> 0.08 mi` keep exact `2.0s` box-in breakout!
        const nearBayFinish1StarOpt = Boolean(
          inVehStealthOpt &&
          hasPayNSprayRouteOpt &&
          wantedLvlOpt <= 1 &&
          sirenStealthOpt < 0.78 &&
          !(rtStealthOpt && rtStealthOpt.destOnCooldown === true) &&
          (
            (activeHudDistMilesOpt !== null && activeHudDistMilesOpt <= 0.08) ||
            (destOpenStealthOpt && destDistStealthOpt <= 0.55)
          )
        );
        const egoStealthInfo = (C && typeof C.detectV33EgoSpeed === "function") ? C.detectV33EgoSpeed(obs, everPositiveEgoSpeed) : { hasEgoField: false, egoSpeed: 0 };
        const hasMmStealthOpt = obs.minimapDiff !== undefined && obs.minimapDiff !== null && Number.isFinite(Number(obs.minimapDiff));
        const mmStealthOpt = hasMmStealthOpt ? Number(obs.minimapDiff) : 99.0;
        if (wantedNowOpt && inVehStealthOpt && hasPayNSprayRouteOpt && wantedLvlOpt <= 2) {
          const boxedNow = egoStealthInfo.hasEgoField
            ? (egoStealthInfo.egoSpeed < 0.04 && (!hasMmStealthOpt || mmStealthOpt < 1.2))
            : (hasMmStealthOpt && mmStealthOpt < 0.50);
          if (boxedNow) {
            if (!(nearBayFinish1StarOpt && (egoUnstuckLeftSec > 0 || unstuckPulloutLeftSec > 0))) {
              policeBoxedInSec += dt;
            }
          } else if ((egoStealthInfo.hasEgoField && egoStealthInfo.egoSpeed >= 0.08) || (hasMmStealthOpt && mmStealthOpt >= 1.8)) {
            policeBoxedInSec = 0;
          }
        } else {
          policeBoxedInSec = 0;
        }
        // v173 (#1433/#1434 Stealth-First Direct Drive-Through) + v194 (`<= 0.08 mi` 1★ Finish-to-Bay Priority):
        // When `in_vehicle` with active Pay 'n' Spray GPS/dest, stay on route through `1★` & non-pinned `2★`!
        // Only break away to `evade_police_sf` on `>= 3★`, physical police box-in (`>= 2.0s`, or `>= 7.5s` within
        // `<= 0.08 mi` under `1★`), loud alley cruiser siren (`>= 0.78` for `>= 2.0s`), alley cover timeout (`>= 20.0s`),
        // `on_foot`, or no Pay 'n' Spray GPS yet!
        // v197 P0 + v197b (#1682): Decay & sync cross-slice police-flash latches BEFORE checking `blueFlashLatchedTop`
        // so Slice 2 Frame 0 after a +9s map gap decays straight to 0 (zero false red-light detours!), while live
        // Cop `219` `w111` box-in (`flow < 0.014` for >= 2.0s) routes straight into `evade_police_sf`!
        syncInVehPoliceFlashLatches(obs, dt, wantedNowOpt);
        const blueFlashLatchedTop = (Number(globalThis.__INVEH_POLICE_BLUE_FLASH_SEC__) || 0) > 0;
        const hasFlowTopBox = obs.flowMagMean !== undefined && obs.flowMagMean !== null && Number.isFinite(Number(obs.flowMagMean));
        const flowTopBox = hasFlowTopBox ? Number(obs.flowMagMean) : 99.0;
        if (blueFlashLatchedTop && inVehStealthOpt && hasFlowTopBox && flowTopBox < 0.014 && (!egoStealthInfo.hasEgoField || egoStealthInfo.egoSpeed < 0.12)) {
          blueFlashBoxedSec += dt;
        } else if (!blueFlashLatchedTop || (hasFlowTopBox && flowTopBox >= 0.025)) {
          blueFlashBoxedSec = 0;
        } else {
          blueFlashBoxedSec = Math.max(0, blueFlashBoxedSec - dt * 0.5);
        }
        const blueFlashBoxedBreakout = Boolean(
          !nearBayFinish1StarOpt &&
          blueFlashLatchedTop &&
          inVehStealthOpt &&
          (blueFlashBoxedSec + 1e-6) >= 2.0
        );
        // FSM v225h (#2325 P0 #1 — E292 c09 wanted open-road breakout):
        // Under active wanted (`wantedNowOpt`), when open forward road (`>= 3.5m`) exists ahead, cap `policeBoxedInSec`
        // suppression to `<= 1.5s` (NEVER freeze for 7.5s while open street is right in front -> immediate escape!).
        const rawBevWantedOpt = readObsBev(obs);
        let openRoadAheadWantedOpt = false;
        if (rawBevWantedOpt && rawBevWantedOpt.bev3dVoxelActive === true) {
          if (Number.isFinite(Number(rawBevWantedOpt.bestFwdClearM)) && Number(rawBevWantedOpt.bestFwdClearM) >= 3.5) {
            openRoadAheadWantedOpt = true;
          } else if (Array.isArray(rawBevWantedOpt.fwdArcClearM)) {
            for (let wi = 0; wi < rawBevWantedOpt.fwdArcClearM.length; wi++) {
              if (Number.isFinite(Number(rawBevWantedOpt.fwdArcClearM[wi])) && Number(rawBevWantedOpt.fwdArcClearM[wi]) >= 3.5) {
                openRoadAheadWantedOpt = true;
                break;
              }
            }
          }
        }
        const boxInBreakSecOpt = (wantedNowOpt && openRoadAheadWantedOpt)
          ? 1.5
          : (nearBayFinish1StarOpt ? 7.5 : 2.0);
        const stayOnPayNSprayStealthOpt = Boolean(
          !blueFlashBoxedBreakout &&
          inVehStealthOpt &&
          hasPayNSprayRouteOpt &&
          wantedLvlOpt <= 2 &&
          (policeBoxedInSec + 1e-6) < boxInBreakSecOpt &&
          alleyStealthWaitSec < 20.0 &&
          alleyHighSirenSec < 2.0
        );
        if (
          destHomingEvadeSuppressSec <= 0 &&
          !(flippedRollPhase1LeftSec > 0 || flippedRollPhase2LeftSec > 0 || flippedRollPostCheckSec > 0) &&
          (wantedNowOpt || blueFlashBoxedBreakout) &&
          !stayOnPayNSprayStealthOpt
        ) {
          blueFlashBoxedSec = 0;
          survivalInterrupts++;
          egoStuckTimer = 0;
          fastCrashStuckSec = 0;
          openRoadDeadStopSec = 0;
          wallWedgeTimer = 0;
          egoUnstuckLeftSec = 0;
          stuckThrottleSec = 0;
          unstuckLeftSec = 0;
          hcOpt.evadeInterrupted = true;
          const evRes = yield* ctx.call("evade_police_sf", Object.assign({
            maxDurationSec: 18.0,
            causalVehicleLatch: causalVehicleLatched || obs.s1 === "in_vehicle" || gpsActiveNow,
            preserveHighCenteredState: true,
          }, c.evadePolice || {}));
          sinceWantedSec = 0;
          elapsed += (evRes && Number(evRes.elapsed)) ? Number(evRes.elapsed) : dt;
          if (evRes && (evRes.reason === "anti_theft_trap_escaped" || evRes.antiTheftEscaped === true)) {
            causalVehicleLatched = false;
            vehicleConfirmedDriven = false;
            hcOpt.zeroFlowSec = 0;
            hcOpt.failedUnstucks = 0;
            hcOpt.moveResetSec = 0;
            hcFastRollOptSec = 0;
            hcOpt.evadeInterrupted = false;
            return {
              ok: true,
              reason: "anti_theft_trap_escaped",
              antiTheftEscaped: true,
              s1: (ctx.obs && ctx.obs.s1) || "on_foot",
              needsHotwire: false,
              causalVehicleLatched: false,
              vehicleConfirmedDriven: false,
              survivalInterrupts: survivalInterrupts,
              interventions: interventions + 1,
              elapsed: elapsed,
            };
          }
          if (evRes && (evRes.reason === "vehicle_wedged_abandoned" || evRes.abandonedWedgedCar === true || evRes.reason === "overturned_car_escaped" || evRes.overturnedEscaped === true)) {
            causalVehicleLatched = false;
            vehicleConfirmedDriven = false;
            hcOpt.zeroFlowSec = 0;
            hcOpt.failedUnstucks = 0;
            hcOpt.moveResetSec = 0;
            hcFastRollOptSec = 0;
            hcOpt.evadeInterrupted = false;
            return {
              ok: true,
              reason: evRes.reason || "vehicle_wedged_abandoned",
              vehicleTrapped: true,
              abandonedWedgedCar: Boolean(evRes.abandonedWedgedCar || evRes.reason === "vehicle_wedged_abandoned"),
              highCenteredAbandoned: Boolean(evRes.highCenteredAbandoned),
              overturnedEscaped: Boolean(evRes.overturnedEscaped || evRes.reason === "overturned_car_escaped"),
              s1: (ctx.obs && ctx.obs.s1) || "on_foot",
              needsHotwire: false,
              causalVehicleLatched: false,
              vehicleConfirmedDriven: false,
              survivalInterrupts: survivalInterrupts,
              interventions: interventions + 1,
              elapsed: elapsed,
            };
          }
          if (evRes && evRes.reason === "paynspray_dest_homing_handoff") {
            destHomingEvadeSuppressSec = 10.0;
          }
          if (evRes && evRes.inVehicle) {
            causalVehicleLatched = true;
            nonVehicleSec = 0;
            nonVehicleStreak = 0;
          }
          continue;
        }
      }

      // Pit Stop 78 (#818 Epoch 78 c06/c07 `重設 [TOUCHPAD]` concrete-stairs frozen camera trap, mm=0.03, mot=0.02):
      // Track dead-zero movement (`minimapDiff < 0.35 && motion < 0.50`) EVEN if `s1==="on_foot"` & `egoVis===false`!
      // At >= 8.0s: stop looping `dismiss_smartphone_wait` and fire K6-clean △ (`pos:wrecked_car_tri_exit`);
      // if still frozen at >= 14.0s: fire K6-clean `touchpad` (`pos:wrecked_car_touchpad_reset`, `stage: "map_waypoint"`)!
      // v167-pit195 (#1338 E195 c06 f=380 `0.34 mi` near-sell): NEVER eject Jason via △ from a visible, running
      // drivable vehicle (`egoCarVisible === true && !k3EngineOff && stuckReversesInSlice === 0`) before a single
      // reverse has even been attempted (`Pit Stop 78` concrete-stairs `egoVis=false` stays 100% intact!).
      const hasMmWreckPre = obs.minimapDiff !== undefined && obs.minimapDiff !== null && Number.isFinite(Number(obs.minimapDiff));
      const mmWreckPre = hasMmWreckPre ? Number(obs.minimapDiff) : 99.0;
      const motWreckPre = Number(obs.motion) || 0;
      const egoVisWreckPre = Boolean(obs.traffic && obs.traffic.egoCarVisible === true);
      const k3OffWreckPre = Boolean(ctx.flags && ctx.flags.k3NeedsHotwire && !obs.engineRunning);
      const drivingCtxWreckPre = Boolean(obs.s1 === "in_vehicle" || causalVehicleLatched || everInVehicle);
      const hasEgoWreckPre = obs.egoSpeed !== undefined && obs.egoSpeed !== null && Number.isFinite(Number(obs.egoSpeed));
      const hasFlowWreckPre = obs.flowMagMean !== undefined && obs.flowMagMean !== null && Number.isFinite(Number(obs.flowMagMean));
      const egoCovWreckPre = (obs.traffic && Number.isFinite(Number(obs.traffic.egoCarCoverage))) ? Number(obs.traffic.egoCarCoverage) : 0.0;
      // FSM v225f (#2304 P0 #1 — E290 c06 t=9.88s seated brown sedan moving sp=0.09..0.23, cov=0.78, fl=0.0064):
      // NEVER fire `pos:wrecked_car_tri_exit` while visibly seated inside a moving/rolling vehicle!
      const seatedVisibleMovingCarWreckGuard = Boolean(
        drivingCtxWreckPre &&
        egoVisWreckPre &&
        egoCovWreckPre >= 0.45 &&
        !k3OffWreckPre && (
          (hasEgoWreckPre && Number(obs.egoSpeed) >= 0.05) ||
          (hasFlowWreckPre && Number(obs.flowMagMean) >= 0.004)
        )
      );
      const blockWreckTriBeforeFirstRev = Boolean(
        seatedVisibleMovingCarWreckGuard || (
          drivingCtxWreckPre &&
          egoVisWreckPre &&
          !k3OffWreckPre &&
          stuckReversesInSlice === 0
        )
      );
      if (
        !allDrivingOff &&
        !blockWreckTriBeforeFirstRev &&
        !(flippedRollPhase1LeftSec > 0 || flippedRollPhase2LeftSec > 0 || flippedRollPostCheckSec > 0) &&
        hasMmWreckPre &&
        mmWreckPre < 0.35 &&
        motWreckPre < 0.50 &&
        !isRealMenuNow && obs.s1 !== "map" && obs.s1 !== "loading" && obs.s1 !== "cutscene"
      ) {
        wreckedFrozenSec += dt;
        if ((wreckedFrozenSec + 1e-6) >= 8.0 && !wreckedTriTried) {
          wreckedTriTried = true;
          phoneOverlaySec = 0;
          let wtTri = 0;
          while (wtTri < 0.35 && elapsed < durationSec) {
            const wObs = ctx.obs || {};
            if (wObs.s1 === "menu" || wObs.s1 === "map") break;
            yield {
              lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0,
              buttons: ["triangle"],
              stage: "door_prompt_triangle",
              tag: "pos:wrecked_car_tri_exit",
            };
            const wdt = stepDt(ctx.obs);
            wtTri += wdt;
            elapsed += wdt;
          }
          continue;
        }
        if ((wreckedFrozenSec + 1e-6) >= 14.0) {
          wreckedFrozenSec = 0;
          wreckedTriTried = false;
          phoneOverlaySec = 0;
          let wtTp = 0;
          while (wtTp < 0.35 && elapsed < durationSec) {
            const wObs = ctx.obs || {};
            if (wObs.s1 === "menu" || wObs.s1 === "map") break;
            yield {
              lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0,
              buttons: ["touchpad"],
              stage: "map_waypoint",
              tag: "pos:wrecked_car_touchpad_reset",
            };
            const wdt = stepDt(ctx.obs);
            wtTp += wdt;
            elapsed += wdt;
          }
          causalVehicleLatched = false;
          vehicleConfirmedDriven = false;
          return {
            ok: true,
            reason: "wrecked_car_touchpad_reset",
            wreckedEscaped: true,
            causalVehicleLatched: false,
            vehicleConfirmedDriven: false,
            interventions: interventions + 1,
            elapsed: elapsed,
          };
        }
      } else if ((hasMmWreckPre && mmWreckPre >= 1.2) || motWreckPre >= 1.0) {
        wreckedFrozenSec = 0;
        wreckedTriTried = false;
      }

      // Pit Stop 15 (#510 Fix 1+2) + Pit Stop 32 (#595 Fix B): Auto-dismiss accidental in-car smartphone (`返回 ○`)
      // when stationary (`motion < 2.0`), using dedicated K6 stage `"dismiss_phone"` (allows ONLY `["circle"]`!),
      // gated by a 3.0s post-map-exit cooldown AND >= 0.35s continuous match (immune to 15Hz 2-tick Map `關閉選單 ○`
      // fade-out false triggers!) plus a 2.5s cooldown after dismissal!
      if (isRealMenuNow || obs.s1 === "map") {
        phonePostMapCooldownSec = 3.0;
        phoneOverlaySec = 0;
      } else if (phonePostMapCooldownSec > 0) {
        phonePostMapCooldownSec = Math.max(0, phonePostMapCooldownSec - dt);
      }
      if (phoneDismissCooldownSec > 0) {
        phoneDismissCooldownSec = Math.max(0, phoneDismissCooldownSec - dt);
      }
      const phoneMotionNow = Number(obs.motion) || 0;
      // Pit Stop 83 (#833 Fix #2): NEVER press `◯` (`dismiss_smartphone`) within 15s of Pay 'n' Spray `destInMinimap`
      // so a garage shop menu's `返回 ○` prompt is NEVER closed before `sell_car_menu` takes over!
      if (!allDrivingOff && sinceDestInMinimapSec > 15.0 && wreckedFrozenSec < 2.0 && !isRealMenuNow && obs.s1 !== "map" && phonePostMapCooldownSec <= 0 && phoneDismissCooldownSec <= 0 && phoneMotionNow < 2.0) {
        if (matchPhoneBackCircle(ctx, obs)) {
          phoneOverlaySec += dt;
          if (phoneOverlaySec >= 0.35) {
            phoneOverlaySec = 0;
            phoneDismissCooldownSec = 2.5;
            for (let pTap = 0; pTap < 4 && elapsed < durationSec; pTap++) {
              if (pTap > 0) {
                const curObsP = ctx.obs || obs;
                const stillPhone = matchPhoneBackCircle(ctx, curObsP) ||
                  (pTap === 1 && curObsP.s1 === "on_foot" && (Number(curObsP.minimapGpsConf) || 0) >= 0.45 && (Number(curObsP.motion) || 0) < 1.5);
                if (!stillPhone || curObsP.s1 === "in_vehicle" || curObsP.s1 === "menu" || curObsP.s1 === "map") {
                  break;
                }
              }
              let pt = 0;
              let pticks = 0;
              const minHoldTicks = dt < 0.05 ? 5 : 1;
              while ((pt < 0.18 || pticks < minHoldTicks) && pticks < 9 && elapsed < durationSec) {
                yield {
                  lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0,
                  buttons: ["circle"],
                  stage: "dismiss_phone",
                  tag: makeTag("dismiss_smartphone", toggles, true),
                };
                const rawPdt = ctx.obs && Number(ctx.obs.dt);
                const pdt = (rawPdt > 0 && rawPdt <= 0.5) ? rawPdt : (1 / 60);
                pt += pdt;
                elapsed += pdt;
                pticks++;
              }
              let wt = 0;
              while (wt < 0.35 && elapsed < durationSec) {
                yield {
                  lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0,
                  buttons: [],
                  stage: "dismiss_phone",
                  tag: makeTag("dismiss_smartphone_wait", toggles, true),
                };
                const rawWdt = ctx.obs && Number(ctx.obs.dt);
                const wdt = (rawWdt > 0 && rawWdt <= 0.5) ? rawWdt : (1 / 60);
                wt += wdt;
                elapsed += wdt;
              }
            }
            continue;
          }
        } else {
          phoneOverlaySec = 0;
        }
      } else {
        phoneOverlaySec = 0;
      }

      // Pay 'n' Spray garage entry cutscene/loading transition guard:
      // Pit Stop 31 (#589 c08 canal drowning -> s1=loading): ONLY enter `paynspray_bay_settle` on `s1 === "loading"`
      // if we had a genuine Pay 'n' Spray GPS lock or indoor bay approach (`everSawGps || c.hadActiveGps || everIndoorsInSlice`).
      // On dark-canal drowning/respawn `loading` with NO recent GPS/bay, wait neutrally (`pos:loading_transition_wait`)
      // and clear stale vehicle latch after 2.5s so respawn on foot immediately resumes car hunting!
      if (obs.s1 === "indoors" && (causalVehicleLatched || everInVehicle)) {
        everIndoorsInSlice = true;
      }
      // Pit Stop 35 (#608 Fix A): Block `paynspray_bay_settle` on `s1 === "loading"` if wanted within last 20s
      // OR if player was on foot within 3.0s right before loading (classic `落網` arrest pull-out -> black screen!).
      // v137-pit162 (#1125/#1127 E162 c03/c04 river-plunge overturned dark car):
      // 1) If irreversible destroyed-engine OCR (`引擎已被摧毀`/`載具已被摧毀`) appears while in vehicle, immediately
      //    fire K6-clean △ (`pos:overturned_car_tri_exit`) and return `overturned_car_escaped`!
      // 2) On dead-frozen dark `s1 === "loading"` far from Pay 'n' Spray (`mmd < 0.20 && rfd < 0.08 && mot < 0.25 &&
      //    !egoCarVisible && !everIndoorsInSlice && sinceDestInMinimapSec > 25.0`), NEVER let stale `c.hadActiveGps`
      //    masquerade as `pos:paynspray_bay_settle` — and after `>= 4.0s` (or 1 failed `cutscene_wake_pulse` cycle),
      //    fire K6-clean △ (`pos:overturned_car_tri_exit`) to bail out of the overturned car!
      const destroyedEngineNow = Boolean(
        !isRealMenuNow &&
        obs.s1 !== "map" &&
        (obs.s1 === "in_vehicle" || causalVehicleLatched || everInVehicle) &&
        C && typeof C.detectDestroyedEngineOcr === "function" &&
        C.detectDestroyedEngineOcr(obs)
      );
      if (destroyedEngineNow) {
        let deTri = 0;
        while (deTri < 0.35 && elapsed < durationSec) {
          const deObs = ctx.obs || {};
          if (deObs.s1 === "menu" || deObs.s1 === "map") break;
          yield {
            lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0,
            buttons: ["triangle"],
            stage: "door_prompt_triangle",
            tag: "pos:overturned_car_tri_exit",
          };
          const deDt = stepDt(ctx.obs);
          deTri += deDt;
          elapsed += deDt;
        }
        causalVehicleLatched = false;
        vehicleConfirmedDriven = false;
        globalThis.__CONFIRMED_LOW_SEDAN_SLICE_SEC__ = 0;
        globalThis.__CONFIRMED_STOLEN_SEDAN_IN_SEAT__ = false;
        return {
          ok: true,
          reason: "overturned_car_escaped",
          overturnedEscaped: true,
          engineDestroyed: true,
          causalVehicleLatched: false,
          interventions: interventions,
          elapsed: elapsed,
        };
      }

      const hasMmLoad = obs.minimapDiff !== undefined && obs.minimapDiff !== null && Number.isFinite(Number(obs.minimapDiff));
      const mmLoad = hasMmLoad ? Number(obs.minimapDiff) : 99.0;
      const hasRfdLoad = obs.rawFrameDiff !== undefined && obs.rawFrameDiff !== null && Number.isFinite(Number(obs.rawFrameDiff));
      const rfdLoad = hasRfdLoad ? Number(obs.rawFrameDiff) : 99.0;
      const motLoad = Number(obs.motion) || 0.0;
      const egoCarVisLoad = Boolean(obs.traffic && typeof obs.traffic === "object" && obs.traffic.egoCarVisible === true);
      const deadDarkOverturnedLoad = Boolean(
        obs.s1 === "loading" &&
        !everIndoorsInSlice &&
        sinceDestInMinimapSec > 25.0 &&
        !egoCarVisLoad &&
        hasMmLoad && mmLoad < 0.25 &&
        hasRfdLoad && rfdLoad < 0.10 &&
        motLoad < 0.30
      );
      const darkNoGpsLoadingFarFromShop = Boolean(
        obs.s1 === "loading" &&
        !sawLiveGpsInSlice &&
        !everIndoorsInSlice &&
        sinceDestInMinimapSec > 25.0 &&
        !egoCarVisLoad &&
        hasMmLoad && mmLoad < 0.35 &&
        hasRfdLoad && rfdLoad < 0.20
      );
      if (deadDarkOverturnedLoad && (causalVehicleLatched || everInVehicle || c.hadActiveGps)) {
        deadDarkLoadingSec += dt;
      } else if (!deadDarkOverturnedLoad) {
        deadDarkLoadingSec = 0;
      }
      if (
        deadDarkOverturnedLoad &&
        (causalVehicleLatched || everInVehicle || c.hadActiveGps) &&
        ((deadDarkLoadingSec + 1e-6) >= 3.5 || cutsceneWakeCycles >= 1)
      ) {
        deadDarkLoadingSec = 0;
        cutsceneWakeCycles = 0;
        let ovTri = 0;
        while (ovTri < 0.35 && elapsed < durationSec) {
          const ovObs = ctx.obs || {};
          if (ovObs.s1 === "menu" || ovObs.s1 === "map") break;
          yield {
            lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0,
            buttons: ["triangle"],
            stage: "door_prompt_triangle",
            tag: "pos:overturned_car_tri_exit",
          };
          const ovDt = stepDt(ctx.obs);
          ovTri += ovDt;
          elapsed += ovDt;
        }
        causalVehicleLatched = false;
        vehicleConfirmedDriven = false;
        globalThis.__CONFIRMED_LOW_SEDAN_SLICE_SEC__ = 0;
        globalThis.__CONFIRMED_STOLEN_SEDAN_IN_SEAT__ = false;
        return {
          ok: true,
          reason: "overturned_car_escaped",
          overturnedEscaped: true,
          causalVehicleLatched: false,
          interventions: interventions,
          elapsed: elapsed,
        };
      }

      const wasWantedRecently = sinceWantedSec <= 20.0;
      const wasOnFootBeforeLoading = sinceOnFootSec <= 3.0;
      const hadRecentPayNSprayContext = Boolean(
        (everSawGps || c.hadActiveGps || everIndoorsInSlice) &&
        !wasWantedRecently &&
        !wasOnFootBeforeLoading &&
        !deadDarkOverturnedLoad &&
        !darkNoGpsLoadingFarFromShop
      );
      if (obs.s1 === "loading" && !hadRecentPayNSprayContext) {
        nonBayLoadingSec += dt;
        if (nonBayLoadingSec >= 2.5) {
          causalVehicleLatched = false;
          vehicleConfirmedDriven = false;
        }
        yield {
          lx: 0,
          ly: 0,
          rx: 0,
          ry: 0,
          r2: 0,
          l2: 0,
          buttons: [],
          stage: "driving",
          tag: makeTag("loading_transition_wait", toggles, true),
        };
        elapsed += dt;
        continue;
      } else {
        nonBayLoadingSec = 0;
      }

      // v107-sell-menu-calibrated (#936): Unconditional immediate handoff when real Pay 'n' Spray interior OCR
      // (`strongShopMenu`: `服務` + `修理`/`重新噴漆`/`出售`/`存放的載具`) is visible — BEFORE `cutscene`/`paynspray_bay_settle`
      // and with ZERO `sinceDestInMinimapSec <= 25s` expiry!
      if (exitOnStateChange && C && typeof C.detectPayNSprayShopOcr === "function") {
        const earlyShopOcr = C.detectPayNSprayShopOcr(obs);
        if (earlyShopOcr && earlyShopOcr.strongShopMenu) {
          return {
            ok: true,
            reason: "state_changed:menu",
            s1: "menu",
            shopOverlayDetected: true,
            nearPayNSprayDest: true,
            sinceDestInMinimapSec: sinceDestInMinimapSec,
            lastDestDistNorm: lastDestDistNorm,
            needsHotwire: false,
            causalVehicleLatched: causalVehicleLatched,
            interventions: interventions,
            elapsed: elapsed,
          };
        }
      }

      // Bound `paynspray_bay_settle` to max 4.0s — if `cutscene` lasts > 4.0s without entering `menu`,
      // break out of GTA VI's idle cinematic camera with a decisive K6-clean wake reverse/steer pulse!
      if ((obs.s1 === "cutscene" || (obs.s1 === "loading" && hadRecentPayNSprayContext)) && (causalVehicleLatched || everInVehicle)) {
        egoStuckTimer = 0;
        wallWedgeTimer = 0;
        stuckThrottleSec = 0;
        if (cutsceneWakeLeftSec > 0) {
          cutsceneWakeLeftSec = Math.max(0, cutsceneWakeLeftSec - dt);
          const wakeSteer = (unstuckCount % 2 === 0) ? 0.85 : -0.85;
          yield {
            lx: wakeSteer,
            ly: 0,
            rx: 0,
            ry: 0,
            r2: 0,
            l2: 0.85,
            buttons: [],
            stage: "driving",
            tag: makeTag("cutscene_wake_pulse", toggles, true),
          };
          if (cutsceneWakeLeftSec <= 0) {
            cutsceneSettleSec = 0;
            cutsceneWakeCycles++;
            unstuckCount++;
          }
          elapsed += dt;
          continue;
        }
        cutsceneSettleSec += dt;
        // Pit Stop 14 (#504): if GPS just cleared on Pay 'n' Spray arrival (`everSawGps && gpsClearedSec <= 8.0`),
        // hold neutral bay settle up to 6.5s so a 4-6s garage entry animation NEVER triggers a reverse wake pulse!
        const baySettleCap = (everSawGps && gpsClearedSec <= 8.0) ? 6.5 : 4.0;
        if (cutsceneSettleSec >= baySettleCap) {
          cutsceneWakeLeftSec = Math.max(0, 0.70 - dt);
          const wakeSteer = (unstuckCount % 2 === 0) ? 0.85 : -0.85;
          yield {
            lx: wakeSteer,
            ly: 0,
            rx: 0,
            ry: 0,
            r2: 0,
            l2: 0.85,
            buttons: [],
            stage: "driving",
            tag: makeTag("cutscene_wake_pulse", toggles, true),
          };
          elapsed += dt;
          continue;
        }
        yield {
          lx: 0,
          ly: 0,
          rx: 0,
          ry: 0,
          r2: 0,
          l2: 0,
          buttons: [],
          stage: "driving",
          tag: makeTag("paynspray_bay_settle", toggles, true),
        };
        elapsed += dt;
        continue;
      } else {
        cutsceneSettleSec = 0;
        cutsceneWakeLeftSec = 0;
        cutsceneWakeCycles = 0;
      }

      const inGarageBayTransition = Boolean(
        obs.s1 === "indoors" &&
        (causalVehicleLatched || everInVehicle)
      );
      // Debounce 1-frame purple-shop-icon / cyan-water-pool false-positive `gpsDetected` blips while on foot
      // (Epoch 2 c02 cafe patio + Epoch 5 c04_12s cyan pool fix!):
      // NEVER let GPS override `s1 === "on_foot"` when semseg confirms 0% vehicle pixels (`vehFrac < 0.08 && lowerCenterVehFrac < 0.08`)!
      const hasVehSegPre = obs.vehFrac !== undefined && Number(obs.vehFrac) >= 0 &&
        obs.lowerCenterVehFrac !== undefined && Number(obs.lowerCenterVehFrac) >= 0;
      const semSegSaysNoCar = hasVehSegPre && Number(obs.vehFrac) < 0.08 && Number(obs.lowerCenterVehFrac) < 0.08;
      if (gpsActiveNow && !semSegSaysNoCar) {
        gpsOnFootStreak++;
      } else {
        gpsOnFootStreak = 0;
      }
      const gpsConfirmedOnFoot = Boolean(
        !isRealMenuNow &&
        obs.s1 !== "map" &&
        gpsActiveNow &&
        !semSegSaysNoCar &&
        ((Number(obs.minimapGpsConf) || 0) >= 0.40 || gpsOnFootStreak >= 3)
      ) || Boolean(
        // Pit Stop 59 (#724 Epoch 59 c07/c08 0.14mi G-Wagon behind streetlight pole):
        // Native 60Hz Swift Mint-Cyan GPS (`minimapGpsConf >= 0.45`, 0% water/patio FP!) while seated/latched
        // PROVES we are still inside our vehicle even when a giant pole/overpass occludes the car (`vehFrac < 0.08`)
        // or palm fronds flip `s1="in_water"` — NEVER fall through to `neural_passthrough` or `stage="on_foot"`!
        !isRealMenuNow &&
        obs.s1 !== "map" &&
        (Number(obs.minimapGpsConf) || 0) >= 0.45 &&
        (obs.s1 === "in_water" || causalVehicleLatched || everInVehicle)
      );
      // First-Principles Physics Invariant: ONLY trust R2/L2 actuation motion when s1 is NOT "on_foot"
      // (on foot, R2=punch & L2=aim-zoom produce motion 1.5..37.0 — NEVER let punching/zooming keep vehicle latched!)
      const obsMotionPre = Number(obs.motion) || 0;
      // Stage-5.3 (#774) + Pit Stop 73 (#801 Epoch 73 c05 94.3% shaded-palm s1=on_foot with 100% egoCarVisible=true!):
      // Cross-Modal Ego Vehicle Latch: `isEffectivelyInVehicle = (s1 === "in_vehicle") || (egoCarVisible && egoCarCoverage >= 0.22 && !menu/map/water)`
      // Holds seated driving + ALL stuck/wall-pin/reverse detectors (`ego_stuck_rev`, `ego_unstuck_pullout`, `wallWedge`, `mmDeadStop`)
      // cleanly across shaded-palm `s1="on_foot"` misclassifications even when `gps=0` and `engineRunning=false`!
      const egoCarCrossModalLatch = Boolean(
        obs.traffic && typeof obs.traffic === "object" &&
        obs.traffic.egoCarVisible === true &&
        (Number(obs.traffic.egoCarCoverage) || 0) >= 0.22 &&
        !isRealMenuNow &&
        obs.s1 !== "map" &&
        obs.s1 !== "in_water"
      );
      const isEffectivelyInVehicle = obs.s1 === "in_vehicle" || falseMenuLiveDriveNow || egoCarCrossModalLatch;
      const physicsProvesInVehicle = Boolean(
        (causalVehicleLatched || everInVehicle) &&
        (isEffectivelyInVehicle || obs.s1 === "indoors") &&
        prevCmdDrivingActuation &&
        obsMotionPre >= 1.2
      );
      if (physicsProvesInVehicle && obsMotionPre >= 2.0) {
        driverSeatConfirmedInSlice = true;
      }
      // Pit Stop 7 + Epoch 8 Mid-Run Hotfix #1: At night under palm shadows OR wedged behind low road hazards
      // (e.g. Black Sedan reading `lowerCenterVehFrac = 0.49, vehFrac = 0.16`), S1 flickers to `on_foot` while seated!
      // Hold `effectiveInVeh = true` when already confirmed in-vehicle AND semseg still sees our own car filling lower-center!
      const nightShadowInVeh = Boolean(
        hasVehSegPre &&
        (causalVehicleLatched || everInVehicle || vehicleConfirmedDriven) &&
        !isRealMenuNow &&
        obs.s1 !== "map" &&
        obs.s1 !== "in_water" &&
        Number(obs.lowerCenterVehFrac) >= 0.35 &&
        Number(obs.vehFrac) >= 0.14
      );
      const effectiveInVeh = isEffectivelyInVehicle || gpsConfirmedOnFoot || inGarageBayTransition || physicsProvesInVehicle || nightShadowInVeh;
      if (gpsConfirmedOnFoot || physicsProvesInVehicle || falseMenuLiveDriveNow) {
        causalVehicleLatched = true;
      }
      const activeUnstuckManeuver = Boolean(egoUnstuckLeftSec > 0 || unstuckLeftSec > 0 || unstuckPulloutLeftSec > 0);
      if (effectiveInVeh) {
        everInVehicle = true;
        inVehicleConfirmSec += dt;
        unstuckNonVehHoldSec = 0;
        if (nonVehicleSec < 0.40 || inVehicleConfirmSec >= 0.25 || Boolean(obs.engineRunning) || gpsConfirmedOnFoot || inGarageBayTransition || physicsProvesInVehicle) {
          nonVehicleStreak = 0;
          nonVehicleSec = 0;
        } else {
          // Decay rather than hard-zero on a single 1-frame S1 in_vehicle roof-reflection blip while on foot
          nonVehicleSec = Math.max(0, nonVehicleSec - dt * 2.0);
        }
      } else if (activeUnstuckManeuver && causalVehicleLatched && !isRealMenuNow && obs.s1 !== "map" && unstuckNonVehHoldSec < 2.2) {
        // Hold nonVehicleSec briefly (<=2.2s) during an active reverse / 3-point-turn unstuck maneuver in dark garages
        inVehicleConfirmSec = 0;
        unstuckNonVehHoldSec += dt;
      } else {
        inVehicleConfirmSec = 0;
        // Pit Stop 98 (#896 E98 c06 Shaded Courtyard s1="on_foot" Flicker Guard):
        // Inside a shaded Pay 'n' Spray courtyard (`destInMinimap && destDistNorm <= 0.62`),
        // cap `nonVehicleSec` while driving (`egoCarVisible || causalVehicleLatched || everInVehicle`)
        // so shaded-courtyard `s1="on_foot"` flickers NEVER drop out of `pos:final_garage_homing`!
        const shadedCourtyardFlicker = Boolean(
          obs.s1 === "on_foot" &&
          obs.route && typeof obs.route === "object" &&
          obs.route.destInMinimap === true &&
          Number.isFinite(Number(obs.route.destDistNorm)) &&
          Number(obs.route.destDistNorm) <= 0.62 &&
          (causalVehicleLatched || everInVehicle || vehicleConfirmedDriven || Boolean(obs.engineRunning) || Boolean(obs.traffic && obs.traffic.egoCarVisible === true))
        );
        if (shadedCourtyardFlicker) {
          nonVehicleSec = Math.min(nonVehicleSec, 0.5);
        } else {
          nonVehicleStreak++;
          nonVehicleSec += dt;
        }
      }
      if (obs.s1 === "map") {
        mapStateSec += dt;
      } else {
        mapStateSec = 0;
      }
      // Pit Stop 29 (#580) + Pit Stop 73 (#801) + Pit Stop 78 (#818): Keep seated driving & unstuck alive whenever
      // `egoCarCrossModalLatch` is active OR while `wreckedFrozenSec >= 4.0` is arming `wrecked_car_tri_exit`/`touchpad_reset`!
      // FSM v222..v225h (#2150/#2325 P0 #2 — E285/E292 c01 1-frame `s1=in_vehicle` & ambient RPM cure):
      // Require >=0.50s continuous `s1 === "in_vehicle"` (NEVER let ambient audio `engineRunning` latch
      // `everSawS1InVehicle` on a 1-frame Red SUV flicker or while `s1 === "on_foot"` with no ego car!).
      const engineConfirmsSeated = Boolean(
        Boolean(obs.engineRunning) &&
        !(obs.s1 === "on_foot" && obs.traffic && (
          (obs.traffic.egoCarVisible === false && (!Number.isFinite(Number(obs.traffic.egoCarCoverage)) || Number(obs.traffic.egoCarCoverage) < 0.25)) ||
          (obs.traffic.egoVehicle && (obs.traffic.egoVehicle.egoOwnRedSuvRisk === true || (Number(obs.traffic.egoVehicle.egoRedFrac) || 0) >= 0.12))
        )) &&
        !(obs.s1 === "in_vehicle" && obs.traffic && obs.traffic.egoVehicle && (obs.traffic.egoVehicle.egoOwnRedSuvRisk === true || (Number(obs.traffic.egoVehicle.egoRedFrac) || 0) >= 0.12))
      );
      if (obs.s1 === "in_vehicle" || engineConfirmsSeated) {
        sustainedS1InVehSec += dt;
        if ((sustainedS1InVehSec + 1e-6) >= 0.50 || (engineConfirmsSeated && obs.s1 !== "in_vehicle")) {
          everSawS1InVehicle = true;
        }
      } else {
        sustainedS1InVehSec = 0;
      }
      if (obs.s1 === "on_foot" && !gpsActiveNow && !obs.engineRunning && !egoCarCrossModalLatch && wreckedFrozenSec < 2.5) {
        onFootNoGpsNoEngineSec += dt;
      } else {
        onFootNoGpsNoEngineSec = 0;
      }
      // FSM v221 Pillar 3 (#2144) + FSM v222 (#2150/#2151 — E285 c01 27s Running-on_foot Leak Cure):
      // 1) Own Red Personal SUV (`ownRedSuvP3`) on `s1 === "on_foot"` exits cleanly at `1.5s` REGARDLESS of running
      //    speed (`sp=0.10..0.32`) or `destInMinimap` (we NEVER want to drive our own Red SUV into Pay 'n' Spray!),
      //    decaying gently across camera-turn flickers instead of hard-zeroing.
      // 2) Unconfirmed `s1 === "on_foot"` (`!everSawS1InVehicle && !vehicleConfirmedDriven && !engineRunning &&
      //    rawGpsConfNow < 0.55 && !hasAnyPayNSprayHudBannerOpt`) exits at `2.0s` even when running on foot
      //    (`hasEgoSpP3` live telemetry outside shaded courtyards with open hood `uC >= 0.45`, OR when `!egoCarCrossModalLatch`!),
      //    while preserving `Pit Stop 98` (confirmed shaded courtyard), `Stage-5.3` (`mm=8.5`), and `Pit Stop 73` (`uC=0.24`)!
      const hasEgoSpP3 = obs.egoSpeed !== undefined && obs.egoSpeed !== null && Number.isFinite(Number(obs.egoSpeed));
      const hasMmP3 = obs.minimapDiff !== undefined && obs.minimapDiff !== null && Number.isFinite(Number(obs.minimapDiff));
      const mmP3 = hasMmP3 ? Number(obs.minimapDiff) : 99.0;
      const hasFlowP3 = obs.flowMagMean !== undefined && obs.flowMagMean !== null && Number.isFinite(Number(obs.flowMagMean));
      const flowP3 = hasFlowP3 ? Number(obs.flowMagMean) : 99.0;
      const uCP3 = (Array.isArray(obs.upperHoodLCR) && obs.upperHoodLCR.length >= 2 && Number.isFinite(Number(obs.upperHoodLCR[1])))
        ? Number(obs.upperHoodLCR[1])
        : 0.85;
      const shadedCourtyardP3 = Boolean(
        obs.s1 === "on_foot" &&
        obs.route && typeof obs.route === "object" &&
        obs.route.destInMinimap === true &&
        Number.isFinite(Number(obs.route.destDistNorm)) &&
        Number(obs.route.destDistNorm) <= 0.62
      );
      const egoClsP3 = (C && typeof C.classifyEgoVehicle === "function") ? C.classifyEgoVehicle(obs) : null;
      const ownRedSuvP3 = Boolean(
        (egoClsP3 && egoClsP3.ownRedSuv) ||
        (obs.traffic && obs.traffic.egoVehicle && obs.traffic.egoVehicle.egoOwnRedSuvRisk === true)
      );
      const ownRedSuvOnFootNow = Boolean(
        obs.s1 === "on_foot" &&
        !obs.engineRunning &&
        !vehicleConfirmedDriven &&
        !confirmedStolenSedanInSeat &&
        ownRedSuvP3 &&
        rawGpsConfNow < 0.55 &&
        !hasAnyPayNSprayHudBannerOpt &&
        wreckedFrozenSec < 2.5
      );
      const unconfirmedBlipDecayOk = Boolean(
        !everSawS1InVehicle &&
        !obs.engineRunning &&
        !vehicleConfirmedDriven &&
        rawGpsConfNow < 0.55 &&
        !hasAnyPayNSprayHudBannerOpt
      );
      if (ownRedSuvOnFootNow) {
        onFootOwnRedSuvSec += dt;
      } else if (unconfirmedBlipDecayOk && (obs.s1 === "on_foot" || obs.s1 === "in_vehicle")) {
        onFootOwnRedSuvSec = Math.max(0, onFootOwnRedSuvSec - dt * 0.4);
      } else {
        onFootOwnRedSuvSec = 0;
      }
      const unconfirmedOnFootNow = Boolean(
        obs.s1 === "on_foot" &&
        !obs.engineRunning &&
        !everSawS1InVehicle &&
        !vehicleConfirmedDriven &&
        rawGpsConfNow < 0.55 &&
        !hasAnyPayNSprayHudBannerOpt &&
        uCP3 >= 0.45 &&
        wreckedFrozenSec < 2.5 && (
          (shadedCourtyardP3 && !egoCarCrossModalLatch) ||
          (egoCarCrossModalLatch && !shadedCourtyardP3 && (hasEgoSpP3 || (hasMmP3 && mmP3 < 1.2 && hasFlowP3 && flowP3 < 0.008)))
        )
      );
      if (unconfirmedOnFootNow) {
        onFootStationaryNoCarSec += dt;
      } else if (unconfirmedBlipDecayOk && obs.s1 === "in_vehicle") {
        onFootStationaryNoCarSec = Math.max(0, onFootStationaryNoCarSec - dt * 0.4);
      } else {
        onFootStationaryNoCarSec = 0;
      }

      // Pit Stop 81 (#827 E81 c08 89s GPS-less cruise): When driving cleanly (`isEffectivelyInVehicle && minimapDiff >= 4.0`)
      // with `minimapGpsConf < 0.12` for >= 22s (and `!wanted`), return cleanly (`reason: "retry_gps_lock"`) so
      // `steal_and_sell_car` immediately locks Pay 'n' Spray GPS instead of cruising aimlessly for 89s!
      const hasMmRetryGps = obs.minimapDiff !== undefined && obs.minimapDiff !== null && Number.isFinite(Number(obs.minimapDiff));
      const mmRetryGps = hasMmRetryGps ? Number(obs.minimapDiff) : 0.0;
      const gpsConfRetry = personalCarSpoofingGpsNow ? 0.0 : (Number(obs.minimapGpsConf) || 0.0);
      const wantedRetryNow = Boolean(
        S_wantedCheck && (
          (typeof S_wantedCheck.isWantedNow === "function" && S_wantedCheck.isWantedNow(obs, ctx)) ||
          (typeof S_wantedCheck.isWantedForMapGuard === "function" && S_wantedCheck.isWantedForMapGuard(obs, ctx))
        )
      );
      // Pit Stop 89 (#861 Fix 2): Suppress `retry_gps_lock` for 18s right after arriving at Pay 'n' Spray (`destDistNorm <= 0.65`)
      // so we finish rolling into the bay or reading the rejection toast without re-opening the map right outside the door!
      const recentDestArrivalSuppressMap = Boolean(sinceDestInMinimapSec <= 18.0 && lastDestDistNorm <= 0.65);
      if (gpsConfRetry >= 0.25 || gpsActiveNow || recentDestArrivalSuppressMap) {
        cleanDriveNoGpsSec = 0;
      } else if (isEffectivelyInVehicle && hasMmRetryGps && mmRetryGps >= 4.0 && gpsConfRetry < 0.12 && !wantedRetryNow) {
        cleanDriveNoGpsSec += dt;
        if (enableRetryGpsLock && (cleanDriveNoGpsSec + 1e-6) >= retryGpsThresholdSec) {
          return {
            ok: true,
            reason: "retry_gps_lock",
            needsHotwire: sawK3,
            causalVehicleLatched: causalVehicleLatched,
            vehicleConfirmedDriven: vehicleConfirmedDriven,
            nonVehicleSec: nonVehicleSec,
            cleanDriveNoGpsSec: cleanDriveNoGpsSec,
            sinceDestInMinimapSec: sinceDestInMinimapSec,
            lastDestDistNorm: lastDestDistNorm,
            sliceMovedPhysically: sliceMovedPhysically,
            sliceMaxHoodDrift: sliceMaxHoodDrift,
            sliceLowMotionSec: sliceLowMotionSec,
            sliceSustainedDriveSec: sliceSustainedDriveSec,
            stuckReversesInSlice: stuckReversesInSlice,
            sliceGpsSec: sliceGpsSec,
            sliceGpsRatio: elapsed > 0 ? (sliceGpsSec / elapsed) : 0,
            survivalInterrupts: survivalInterrupts,
            interventions: interventions,
            elapsed: elapsed,
          };
        }
      }

      if (postStealGuardLeftSec > 0) {
        postStealGuardLeftSec = Math.max(0, postStealGuardLeftSec - dt);
      }
      const curRawS1ForMapClose = String(obs.s1 || "");
      if (postMapCloseDriveawaySec > 0) {
        postMapCloseDriveawaySec = Math.max(0, postMapCloseDriveawaySec - dt);
      }
      if ((prevRawS1ForMapClose === "map" || prevRawS1ForMapClose === "menu") && curRawS1ForMapClose !== "map" && curRawS1ForMapClose !== "menu") {
        postMapCloseDriveawaySec = Math.max(postMapCloseDriveawaySec, 4.0);
      }
      prevRawS1ForMapClose = curRawS1ForMapClose;
      // FSM v225e (#2297 P0 #3 — E289 c08/c09 ambient idling car `aud_rpm=0.40` on_foot trap cure):
      // Accumulate BEFORE `exitOnStateChange` & `passenger_seat_switch_probe` so dead-stopped `on_foot` beside an
      // idling car exits cleanly in `<= 3.2s`! Also advance the exact 15.0s sliding-window reverse clock once per tick.
      advanceEgoRevWindow(dt, 0);
      updateAmbientOnFootStall(obs, dt, prevTickZeroPedalOrCbfCut);

      if (exitOnStateChange) {
        // Pit Stop 120 (#978 v113-pit120) + v151-pit178 (#1216/#1217 E178 c06 0.13mi NPC carjack drag-out!):
        // Exit driving rapidly into `state_changed:in_combat` (`pos:combat_escape_sprint`) when:
        // (a) `s1 === "in_combat"` OR on-foot hostile NPC OCR (`警告 本地人`/`激怒 本地人`/`挑釁 遊客`) for `>= 0.45s`, OR
        // (b) Stage-5.3 abrupt drag-out ejection: after driving with live GPS + egoCarVisible (`everInVehicle && everSawGps
        //     && everSawEgoCarVisible`), `s1 === "on_foot"` AND `gps < 0.15` AND `!egoCarVisible` AND `cov < 0.25` persists
        //     `>= 1.35s` outside Pay 'n' Spray courtyards! (0% FP on dark overpasses where GPS stays active!)
        const s1ActiveArrC = Array.isArray(obs.s1ActiveStates) ? obs.s1ActiveStates : [];
        const stillMarkedInVehC = s1ActiveArrC.indexOf("is_in_vehicle") >= 0;
        const egoVisCombat = Boolean(obs.traffic && obs.traffic.egoCarVisible === true);
        if (egoVisCombat) everSawEgoCarVisible = true;
        const egoCovCombat = (obs.traffic && Number.isFinite(Number(obs.traffic.egoCarCoverage)))
          ? Number(obs.traffic.egoCarCoverage) : 1.0;
        const hostileNpcOcrNow = Boolean(C && typeof C.detectHostileNpcCombatOcr === "function" && C.detectHostileNpcCombatOcr(obs));
        const inCombatOrHostileNow = Boolean(obs.s1 === "in_combat" || (obs.s1 === "on_foot" && hostileNpcOcrNow));
        if (inCombatOrHostileNow && !stillMarkedInVehC && !gpsActiveNow && !egoVisCombat) {
          yankedInCombatSec += dt;
          if ((yankedInCombatSec + 1e-6) >= 0.45) {
            causalVehicleLatched = false;
            vehicleConfirmedDriven = false;
            return {
              ok: true,
              reason: "state_changed:in_combat",
              s1: "in_combat",
              yankedIntoCombat: true,
              npcDragoutDetected: true,
              needsHotwire: false,
              causalVehicleLatched: false,
              vehicleConfirmedDriven: false,
              interventions: interventions,
              elapsed: elapsed,
            };
          }
        } else {
          yankedInCombatSec = 0;
        }
        // v156-pit183 (#1250 E183 c04 f=982..1140 I-97 overpass drag-out -> 死亡 cure!):
        // Do NOT keep an 18s drag-out blindspot after passing an overpass above Pay 'n' Spray once `destInMinimap`
        // has already cleared (`destInMinimap === false`)! Require live `destInMinimap === true && destDistNorm <= 0.65`
        // OR very recent bay entry (`sinceDestInMinimapSec <= 4.0 && uC < 0.45`).
        const uCDragNow = (Array.isArray(obs.upperHoodLCR) && obs.upperHoodLCR.length >= 2 && Number.isFinite(Number(obs.upperHoodLCR[1])))
          ? Number(obs.upperHoodLCR[1])
          : 0.85;
        const nearPayNSprayDragGuard = Boolean(
          (obs.route && typeof obs.route === "object" && obs.route.destInMinimap === true && Number(obs.route.destDistNorm) <= 0.65) ||
          (sinceDestInMinimapSec <= 4.0 && uCDragNow < 0.45)
        );
        const abruptNpcDragoutNow = Boolean(
          everInVehicle &&
          everSawGps &&
          everSawEgoCarVisible &&
          obs.traffic && typeof obs.traffic === "object" &&
          obs.s1 === "on_foot" &&
          !stillMarkedInVehC &&
          !gpsActiveNow &&
          (Number(obs.minimapGpsConf) || 0) < 0.15 &&
          !egoVisCombat &&
          egoCovCombat < 0.25 &&
          !nearPayNSprayDragGuard &&
          wreckedFrozenSec < 2.5
        );
        if (abruptNpcDragoutNow) {
          npcDragoutSec += dt;
          if ((npcDragoutSec + 1e-6) >= 1.35) {
            causalVehicleLatched = false;
            vehicleConfirmedDriven = false;
            return {
              ok: true,
              reason: "state_changed:in_combat",
              s1: "in_combat",
              yankedIntoCombat: true,
              npcDragoutDetected: true,
              needsHotwire: false,
              causalVehicleLatched: false,
              vehicleConfirmedDriven: false,
              interventions: interventions,
              elapsed: elapsed,
            };
          }
        } else if (obs.s1 === "in_vehicle" || gpsActiveNow || (egoVisCombat && egoCovCombat >= 0.35)) {
          npcDragoutSec = 0;
        } else if (npcDragoutSec > 0) {
          npcDragoutSec = Math.max(0, npcDragoutSec - dt * 0.5);
        }

        // v108-addendum (#945 + Stage-5.6.4b `obs.route.destOnCooldown`): If targeted `[spray]` icon shows the `🕒` cooldown clock
        // badge continuously for >= 1.2s while seated & not wanted, exit cleanly so `steal_and_sell_car` rotates to the NEXT open branch!
        const destCooldownNow = Boolean(
          obs.route && typeof obs.route === "object" &&
          obs.route.destInMinimap === true &&
          obs.route.destOnCooldown === true &&
          obs.s1 === "in_vehicle" &&
          !(obs.isWanted === true || Number(obs.wantedLevel) > 0)
        );
        if (destCooldownNow) {
          destCooldownBadgeSec += dt;
          if ((destCooldownBadgeSec + 1e-6) >= 1.2) {
            return {
              ok: true,
              reason: "paynspray_branch_on_cooldown",
              branchOnCooldown: true,
              s1: obs.s1,
              needsHotwire: false,
              causalVehicleLatched: causalVehicleLatched,
              interventions: interventions,
              elapsed: elapsed,
            };
          }
        } else {
          destCooldownBadgeSec = 0;
        }

        // Pit Stop 88 (#856) + Pit Stop 89 (#861 Stage-5.6 Event-Gated ROI OCR!):
        // 1) Explicit Pay 'n' Spray rejection toast (`「給點顏色噴漆店無法替此載具提供服務。」` / `無法替此載具` / `提供服務` / `載具過大`)
        //    fires UNCONDITIONALLY even if `sinceDestInMinimapSec > 15s` (e.g. Epoch started at 48ft and GPS auto-cleared!).
        // 2) Generic rejection (`無法`/`不能`/`過大`) & shop overlay (`出售`/`噴漆`/`修復`/`確認`) fire within `25s` of `destInMinimap`!
        const nearPayNSprayOcr = sinceDestInMinimapSec <= 25.0;
        if (shopOcrRaw && (shopOcrRaw.explicitRejection || (nearPayNSprayOcr && shopOcrRaw.rejected))) {
          return {
            ok: true,
            reason: "paynspray_vehicle_rejected",
            s1: obs.s1,
            vehicleRejected: true,
            nearPayNSprayDest: true,
            sinceDestInMinimapSec: sinceDestInMinimapSec,
            lastDestDistNorm: lastDestDistNorm,
            needsHotwire: false,
            causalVehicleLatched: causalVehicleLatched,
            interventions: interventions,
            elapsed: elapsed,
          };
        }
        if (shopOcrRaw && (shopOcrRaw.strongShopMenu || (nearPayNSprayOcr && shopOcrRaw.shopOpen))) {
          return {
            ok: true,
            reason: "state_changed:menu",
            s1: "menu",
            shopOverlayDetected: true,
            nearPayNSprayDest: true,
            sinceDestInMinimapSec: sinceDestInMinimapSec,
            lastDestDistNorm: lastDestDistNorm,
            needsHotwire: false,
            causalVehicleLatched: causalVehicleLatched,
            interventions: interventions,
            elapsed: elapsed,
          };
        }
        // v177-stealth-gps-and-conversion-cure (#1490 E207 c16) + FSM v225g (#2315 P0 #1b E291 c08 t=53.4..77s):
        // Never let stale `minimapGpsConf >= 0.35` sustain driving while truly standing on foot outside an open door
        // (`E207 c16`: `!everSawLiveS1InVehAmbient`, `engineRunning: false`, or explicit `觀看`/`打開`/`複製鑰匙` OCR),
        // BUT NEVER eject a confirmed seated running car under tree/fence shade occlusion (`everSawLiveS1InVehAmbient &&
        // (vehicleConfirmedDriven || hasMovedSinceEntry)` + running engine/overhead shade + ZERO on-foot OCR prompts)
        // unless sustained actual walking optical flow (`flowMagMean >= 0.010 && egoSpeed < 0.04`) persists `>= 4.0s`!
        const trStaleGps = (obs.traffic && typeof obs.traffic === "object") ? obs.traffic : null;
        const evStaleGps = (trStaleGps && trStaleGps.egoVehicle && typeof trStaleGps.egoVehicle === "object") ? trStaleGps.egoVehicle : null;
        const rawBevStaleGps = readObsBev(obs);
        const noEgoCarStandingOnFoot = Boolean(
          obs.s1 === "on_foot" &&
          gpsActiveNow &&
          trStaleGps &&
          trStaleGps.egoCarVisible === false &&
          (!Number.isFinite(Number(trStaleGps.egoCarCoverage)) || Number(trStaleGps.egoCarCoverage) <= 0.08) &&
          (!evStaleGps || !Number.isFinite(Number(evStaleGps.egoHeightFrac)) || Number(evStaleGps.egoHeightFrac) <= 0.05) &&
          (obs.vehFrac === undefined || obs.vehFrac === null || Number(obs.vehFrac) < 0.08)
        );
        const onFootPromptStanding = Boolean(
          noEgoCarStandingOnFoot &&
          Array.isArray(obs.v3LiveOCRSample) &&
          /(?:觀看|打開|複製鑰匙)/.test(obs.v3LiveOCRSample.join(" ").replace(/\s+/g, ""))
        );
        const seatedShadeOcclusionVeto = Boolean(
          everSawLiveS1InVehAmbient &&
          (vehicleConfirmedDriven || hasMovedSinceEntry) &&
          !onFootPromptStanding && (
            Boolean(obs.engineRunning) ||
            (obs.audio && Number.isFinite(Number(obs.audio.engineRpm)) && Number(obs.audio.engineRpm) >= 0.10) ||
            (rawBevStaleGps && rawBevStaleGps.cmdArcBlocked === true && (Number(rawBevStaleGps.overheadCells) || 0) >= 80)
          )
        );
        const actualWalkingFlowStale = Boolean(
          obs.flowMagMean !== undefined && obs.flowMagMean !== null && Number.isFinite(Number(obs.flowMagMean)) &&
          Number(obs.flowMagMean) >= 0.010 &&
          (!Number.isFinite(Number(obs.egoSpeed)) || Number(obs.egoSpeed) < 0.04)
        );
        if (noEgoCarStandingOnFoot) {
          if (seatedShadeOcclusionVeto) {
            if (actualWalkingFlowStale) staleGpsOnFootSec += dt;
            else staleGpsOnFootSec = Math.max(0, staleGpsOnFootSec - dt * 1.5);
          } else {
            staleGpsOnFootSec += dt;
          }
        } else {
          staleGpsOnFootSec = 0;
        }
        const staleGpsNeedSec = onFootPromptStanding ? 0.50 : (seatedShadeOcclusionVeto ? 4.0 : 2.0);
        if ((staleGpsOnFootSec + 1e-6) >= staleGpsNeedSec) {
          causalVehicleLatched = false;
          vehicleConfirmedDriven = false;
          resetRevAndFenceDetourState();
          return {
            ok: true,
            reason: "stale_gps_standing_on_foot",
            s1: "on_foot",
            needsHotwire: sawK3,
            causalVehicleLatched: false,
            vehicleConfirmedDriven: false,
            interventions: interventions,
            elapsed: elapsed,
          };
        }
        if (obs.s1 === "map" && (mapStateSec + 1e-6) >= 1.0) {
          // Pit Stop 27 (#571 c05 33.9s map zoom-out): Return state_changed:map after 1.0s debounce
          // so steal_and_sell_car immediately closes the Map with K6-clean circle taps!
          return {
            ok: true,
            reason: "state_changed:map",
            s1: "map",
            needsHotwire: sawK3,
            causalVehicleLatched: causalVehicleLatched,
            interventions: interventions,
            elapsed: elapsed,
          };
        } else if ((onFootOwnRedSuvSec + 1e-6) >= 1.5 || (onFootStationaryNoCarSec + 1e-6) >= 2.0) {
          const isOwnRedExit = (onFootOwnRedSuvSec + 1e-6) >= 1.5;
          onFootOwnRedSuvSec = 0;
          onFootStationaryNoCarSec = 0;
          causalVehicleLatched = false;
          vehicleConfirmedDriven = false;
          resetBevSmoothState();
          return {
            ok: true,
            reason: "false_in_vehicle_on_foot",
            ownCarProtected: isOwnRedExit,
            s1: "on_foot",
            needsHotwire: sawK3,
            causalVehicleLatched: false,
            vehicleConfirmedDriven: false,
            interventions: interventions,
            elapsed: elapsed,
          };
        } else if ((onFootAmbientRpmStallSec + 1e-6) >= 3.0 || (onFootBevCutStallSec + 1e-6) >= 3.0) {
          // FSM v225e (#2297 P0 #3 — E289 c08/c09 ambient idling car `aud_rpm=0.40 -> engineRunning:true` trap cure!):
          // Exit cleanly even when `obs.engineRunning === true` & nearby car fills `egoCarVisible` if Jason is
          // continuously standing dead-stopped `s1 === "on_foot"` (`egoSpeed < 0.015 && flowMagMean < 0.004`) >= 3.0s!
          onFootAmbientRpmStallSec = 0;
          onFootBevCutStallSec = 0;
          causalVehicleLatched = false;
          vehicleConfirmedDriven = false;
          globalThis.__FSM_VEHICLE_EVER_MOVED__ = false;
          resetBevSmoothState();
          return {
            ok: true,
            reason: "false_in_vehicle_on_foot_ambient_rpm",
            s1: "on_foot",
            needsHotwire: sawK3,
            causalVehicleLatched: false,
            vehicleConfirmedDriven: false,
            interventions: interventions,
            elapsed: elapsed,
          };
        } else if ((onFootNoGpsNoEngineSec + 1e-6) >= 6.0) {
          causalVehicleLatched = false;
          vehicleConfirmedDriven = false;
          return {
            ok: true,
            reason: "false_in_vehicle_on_foot",
            s1: "on_foot",
            needsHotwire: sawK3,
            causalVehicleLatched: false,
            vehicleConfirmedDriven: false,
            interventions: interventions,
            elapsed: elapsed,
          };
        } else if (isRealMenuNow) {
          // Pit Stop 83 (#833 Fix #2) + v132-pit157 (#1107): Exit IMMEDIATELY on genuine `s1 === "menu"`
          // (NEVER on dark-car false-menu live driving!), so real Pay 'n' Spray hands off cleanly to `sell_car_menu`.
          return {
            ok: true,
            reason: "state_changed:menu",
            s1: obs.s1,
            nearPayNSprayDest: sinceDestInMinimapSec <= 15.0,
            needsHotwire: sawK3,
            causalVehicleLatched: causalVehicleLatched,
            interventions: interventions,
            elapsed: elapsed,
          };
        } else if (effectiveInVeh) {
          // stay in driving slice (GTA VI only draws minimap GPS route line when seated inside a vehicle!)
        } else if (causalVehicleLatched) {
          // Causal Vehicle Latch: dark-overpass s1="on_foot" flickers MUST persist >= 3.5s with gpsDetected === false before exiting driving!
          // Pit Stop 78 (#818): If frozen wrecked car (`wreckedFrozenSec >= 2.5`) is arming △/touchpad escape, do NOT exit early!
          if (!gpsActiveNow && (nonVehicleSec + 1e-6) >= latchedExitOnFootSec && wreckedFrozenSec < 2.5) {
            causalVehicleLatched = false;
            return {
              ok: true,
              reason: "state_changed:" + String(obs.s1 || "unknown"),
              s1: obs.s1,
              needsHotwire: sawK3,
              causalVehicleLatched: false,
              interventions: interventions,
              elapsed: elapsed,
            };
          }
        } else if (
          (exitOnFootFrames <= 0 && exitOnFootSec <= 0) ||
          (exitOnFootFrames > 0 && nonVehicleStreak >= exitOnFootFrames) ||
          (exitOnFootSec > 0 && (nonVehicleSec + 1e-6) >= exitOnFootSec)
        ) {
          return {
            ok: true,
            reason: "state_changed:" + String(obs.s1 || "unknown"),
            s1: obs.s1,
            needsHotwire: sawK3,
            causalVehicleLatched: false,
            interventions: interventions,
            elapsed: elapsed,
          };
        }
      }

      if (obs.s1 === "map") {
        // Pit Stop 27 (#571): NEVER actuate driving triggers (L2 zooms map out!) while s1 === "map" is debouncing!
        yield { lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0, buttons: [], stage: "map_waypoint", tag: "pos:map_debounce_wait" };
        elapsed += dt;
        continue;
      }

      if (allDrivingOff) {
        yield copyMlAct(obs.mlAct, { tag: "neg:neural_passthrough", allowUnmaskedNegSample: true });
        elapsed += dt;
        continue;
      }

      const vfdNow = (C && typeof C.resolveVehicleFrameSensors === "function")
        ? C.resolveVehicleFrameSensors(obs)
        : null;
      const hood = (vfdNow && vfdNow.useRotatedDepth && vfdNow.absHeadingDeg > 4.0)
        ? vfdNow.upperHoodLCR
        : (Array.isArray(obs.upperHoodLCR) && obs.upperHoodLCR.length >= 3 ? obs.upperHoodLCR : [0.85, 0.85, 0.85]);
      const uL = Number(hood[0]);
      const uC = Number(hood[1]);
      const uR = Number(hood[2]);
      const depthInvalidNow = Boolean(vfdNow && vfdNow.depthInvalidOutOfFov);
      if (camAlignCooldownSec > 0) {
        camAlignCooldownSec = Math.max(0, camAlignCooldownSec - dt);
      }
      const rawDiff = Number(obs.rawFrameDiff) || 0;
      const riskProb = Number(obs.rawNeuralRiskProb) || 0;
      const motion = Number(obs.motion) || 0;
      const semSegSaysNoCarNow = obs.vehFrac !== undefined && Number(obs.vehFrac) >= 0 &&
        obs.lowerCenterVehFrac !== undefined && Number(obs.lowerCenterVehFrac) >= 0 &&
        Number(obs.vehFrac) < 0.08 && Number(obs.lowerCenterVehFrac) < 0.08;
      // Pit Stop 144 (#1045 v125-pit144 E143 c04 dark low-contrast night avenue false ego_stuck_rev / abandon!):
      // Evaluate crash/scrape audio, damaged-engine OCR, Pay 'n' Spray destDistNorm monotonic progress, and
      // minimap-proven open-road rolling ONCE per tick at top-level so ALL stuck-reverse & slice-progress checks
      // respect real forward motion over dark night asphalt (while snapping grace to 0 immediately on wall/pillar,
      // crash/scrape, damaged engine, or dead stop `mm < 0.50`!).
      const audioTopNow = (C && typeof C.readAudioEvents === "function") ? C.readAudioEvents(obs) : null;
      if (audioTopNow && audioTopNow.crashImpact >= 0.50) {
        recentCrashAudioSec = 0;
      } else {
        recentCrashAudioSec = Math.min(999, recentCrashAudioSec + dt);
      }
      const damagedEngineTopNow = Boolean(C && typeof C.detectDamagedEngineOcr === "function" && C.detectDamagedEngineOcr(obs));
      const hasMmTopNow = obs.minimapDiff !== undefined && obs.minimapDiff !== null && Number.isFinite(Number(obs.minimapDiff));
      const mmTopNow = hasMmTopNow ? Number(obs.minimapDiff) : 99.0;
      const hasFlowTopNow = obs.flowMagMean !== undefined && obs.flowMagMean !== null && Number.isFinite(Number(obs.flowMagMean));
      const flowTopNow = hasFlowTopNow ? Number(obs.flowMagMean) : 99.0;
      const leadTopC = (obs.traffic && obs.traffic.leadCar && typeof obs.traffic.leadCar === "object") ? obs.traffic.leadCar : null;
      const leadTopBlocked = Boolean(
        leadTopC &&
        leadTopC.present === true &&
        Math.abs(Number(leadTopC.cx) || 0.0) <= 0.52 &&
        Number(leadTopC.dist !== undefined ? leadTopC.dist : 1.0) < 0.30
      );
      const audioCrashArmedTop = Boolean((audioTopNow && audioTopNow.crashImpact >= 0.50) || recentCrashAudioSec <= 3.0);
      const audioScrapeArmedTop = Boolean(audioTopNow && audioTopNow.scrape >= 0.40);
      const destInMapTop = Boolean(
        obs.route && typeof obs.route === "object" &&
        obs.route.destInMinimap === true &&
        Number.isFinite(Number(obs.route.destDistNorm)) &&
        Number(obs.route.destDistNorm) < 0.99
      );
      if (destInMapTop) {
        const curDestD = Number(obs.route.destDistNorm);
        if (bestDestDistForProgress === null || curDestD > bestDestDistForProgress + 0.08) {
          bestDestDistForProgress = curDestD;
        } else if (curDestD <= bestDestDistForProgress - 0.015) {
          bestDestDistForProgress = curDestD;
          destProgressRecentSec = 0;
        } else {
          destProgressRecentSec = Math.min(999, destProgressRecentSec + dt);
        }
      } else {
        bestDestDistForProgress = null;
        destProgressRecentSec = Math.min(999, destProgressRecentSec + dt);
      }
      const openCenterAheadForRolling = Boolean(
        !leadTopBlocked &&
        !audioCrashArmedTop &&
        !audioScrapeArmedTop &&
        !damagedEngineTopNow &&
        uC >= 0.55
      );
      const minimapRollingOpenNow = Boolean(
        egoUnstuckLeftSec <= 0 &&
        unstuckLeftSec <= 0 &&
        openCenterAheadForRolling &&
        hasMmTopNow &&
        mmTopNow >= 1.5 &&
        (!hasFlowTopNow || flowTopNow >= 0.012)
      );
      if (minimapRollingOpenNow || (egoUnstuckLeftSec <= 0 && unstuckLeftSec <= 0 && openCenterAheadForRolling && destProgressRecentSec <= 3.0)) {
        nightOpenRoadRollingGraceSec = 0.85;
      } else if (
        uC < 0.45 ||
        leadTopBlocked ||
        audioCrashArmedTop ||
        audioScrapeArmedTop ||
        damagedEngineTopNow ||
        (hasMmTopNow && mmTopNow < 0.50) ||
        egoUnstuckLeftSec > 0 ||
        unstuckLeftSec > 0
      ) {
        nightOpenRoadRollingGraceSec = 0;
      } else {
        nightOpenRoadRollingGraceSec = Math.max(0, nightOpenRoadRollingGraceSec - dt);
      }
      const openRoadRollingProven = Boolean(
        egoUnstuckLeftSec <= 0 &&
        unstuckLeftSec <= 0 &&
        openCenterAheadForRolling &&
        (minimapRollingOpenNow || nightOpenRoadRollingGraceSec > 0)
      );
      // Pit Stop 10 Fix + v145-pit172 (#1181 E172 c02 1★ siren-spoofed `mmd=20` lockout cure!):
      // Anchor `sliceHoodAnchor` ONLY after `elapsed >= 0.8` AND NEVER set `vehicleConfirmedDriven = true` while
      // optical flow confirms the car is stationary (`hasFlowTopNow && flowTopNow < 0.018`) — otherwise 1★ police
      // siren flashes on the minimap (`mmd=5..22`) + passing traffic spoof `vehicleConfirmedDriven = true` and
      // lock out `(R)` ignition for 50+ seconds!
      const flowAllowsConfirmedDrive = !hasFlowTopNow || flowTopNow >= 0.018;
      // FSM v222b..v225h (#2158/#2325 P0 #2 — E292 c01 1-frame `s1=in_vehicle` flicker + ambient RPM cure):
      // NEVER falsely latch `vehicleConfirmedDriven = true` on `s1 === "on_foot"` with `egoCarVisible === false && cov < 0.25`
      // before `everSawLiveS1InVehAmbient` (>= 0.35s continuous `s1 === "in_vehicle"`) — ambient engine RPM MUST NOT lock on-foot!
      const unconfirmedOnFootNoCarDriveVeto = Boolean(
        obs.s1 === "on_foot" &&
        !everSawLiveS1InVehAmbient &&
        !everSawS1InVehicle &&
        obs.traffic && (
          (obs.traffic.egoCarVisible === false && (!Number.isFinite(Number(obs.traffic.egoCarCoverage)) || Number(obs.traffic.egoCarCoverage) < 0.25)) ||
          (obs.traffic.egoVehicle && (obs.traffic.egoVehicle.egoOwnRedSuvRisk === true || (Number(obs.traffic.egoVehicle.egoRedFrac) || 0) >= 0.12))
        )
      );
      const seatedAllowsConfirmedDrive = Boolean(
        !unconfirmedOnFootNoCarDriveVeto && (
          Boolean(obs.engineRunning) ||
          everSawS1InVehicle ||
          rawGpsConfNow >= 0.55
        )
      );
      if (elapsed >= 0.8) {
        if (!sliceHoodAnchor) {
          sliceHoodAnchor = [uL, uC, uR];
        } else {
          const sd = (Math.abs(uL - sliceHoodAnchor[0]) + Math.abs(uC - sliceHoodAnchor[1]) + Math.abs(uR - sliceHoodAnchor[2])) / 3.0;
          if (sd > sliceMaxHoodDrift) sliceMaxHoodDrift = sd;
          if (sd >= 0.10 && motion >= 2.2 && flowAllowsConfirmedDrive) {
            sliceMovedPhysically = true;
            if (!semSegSaysNoCarNow && seatedAllowsConfirmedDrive) vehicleConfirmedDriven = true;
          }
        }
      }
      if ((motion >= 2.2 || openRoadRollingProven) && elapsed >= 0.8) {
        sliceSustainedMoveSec += dt;
        if ((motion >= 3.5 || openRoadRollingProven) && egoUnstuckLeftSec <= 0 && unstuckLeftSec <= 0) {
          sliceSustainedDriveSec += dt;
        }
        if (sliceSustainedMoveSec >= 2.5 && flowAllowsConfirmedDrive) {
          sliceMovedPhysically = true;
          if (!semSegSaysNoCarNow && seatedAllowsConfirmedDrive && (sliceMaxHoodDrift >= 0.06 || Boolean(obs.engineRunning) || openRoadRollingProven)) {
            vehicleConfirmedDriven = true;
          }
        }
      } else {
        sliceSustainedMoveSec = 0;
        if (motion < 1.2 && !openRoadRollingProven) sliceLowMotionSec += dt;
      }
      const oodConf = obs.oodConf === undefined ? 1.0 : Number(obs.oodConf);
      const actConf = obs.actConf === undefined ? 1.0 : Number(obs.actConf);
      const egoInfo = C.detectV33EgoSpeed(obs, everPositiveEgoSpeed);
      everPositiveEgoSpeed = egoInfo.everPositiveEgoSpeed;

      const act = copyMlAct(obs.mlAct);
      const rawLx = Number(act.lx) || 0;
      const rawR2 = act.r2;
      const rawL2 = act.l2;
      const steerOpen = C.computeOpenSteer(uL, uR, act.lx);
      let activeTag = null;
      let shadowTag = null;
      let emergencyShieldActive = false;

      // v204 (#1891) + v205 (#1908): Non-zombie reset of unified forward steering slew, crash-cut/upper-hood locks & BEV smooth state
      if (obs.s1 === "loading" || obs.s1 === "cutscene" || (obs.s1 === "on_foot" && !causalVehicleLatched && !everInVehicle)) {
        unifiedSlew.initialized = false;
        unifiedSlew.lx = 0.0;
        unifiedSlew.holdSign = 0;
        unifiedSlew.holdSec = 0.0;
        unifiedSlew.crashCutLockSec = 0.0;
        unifiedSlew.crashCutLockedSign = 0;
        unifiedSlew.upperHoodLockSec = 0.0;
        unifiedSlew.upperHoodLockedSign = 0;
        resetBevSmoothState();
        resetLatticeMpcState();
      } else {
        if (unifiedSlew.crashCutLockSec > 0) {
          unifiedSlew.crashCutLockSec = Math.max(0, Number(unifiedSlew.crashCutLockSec) - dt);
          if (unifiedSlew.crashCutLockSec <= 0) unifiedSlew.crashCutLockedSign = 0;
        }
        if (unifiedSlew.upperHoodLockSec > 0) {
          unifiedSlew.upperHoodLockSec = Math.max(0, Number(unifiedSlew.upperHoodLockSec) - dt);
          if (unifiedSlew.upperHoodLockSec <= 0) unifiedSlew.upperHoodLockedSign = 0;
        }
      }

      // Rule A: crashCutBrake
      // v204 Cure #1 (#1891 SELL #7 c08 t=4.0s/4.9s/7.0s):
      // 1) NEVER interrupt active reverse/pullout/bay-realign/roll-rock escapes with 1-frame opposite-sign crash_cut_brake!
      // 2) Lock `crashCutLockedSign` for `>= 0.45s` with `0.08` uR/uL hysteresis deadband so `crash_cut_brake` and
      //    `corridor_sf_drive` NEVER ping-pong `+0.65 <-> -0.65` at 10 Hz!
      const crashCutBlockedByActiveEscape = Boolean(
        egoUnstuckLeftSec > 0 ||
        unstuckPulloutLeftSec > 0 ||
        unstuckLeftSec > 0 ||
        courtyardBayRealignLeftSec > 0 ||
        courtyardBayPullInLeftSec > 0 ||
        closeBayOffsetPhase1LeftSec > 0 ||
        closeBayOffsetPhase2LeftSec > 0 ||
        flippedRollPhase1LeftSec > 0 ||
        flippedRollPhase2LeftSec > 0 ||
        flippedRollPostCheckSec > 0
      );
      if (rawDiff > 35.0 && !crashCutBlockedByActiveEscape) {
        if (toggles.crashCutBrake) {
          act.l2 = 0.88;
          act.r2 = 0;
          let ccSign = Number(unifiedSlew.crashCutLockedSign) || 0;
          const strongOppOpening = Boolean(ccSign !== 0 && ((uR - uL) * ccSign) <= -0.30);
          if (ccSign === 0 || Number(unifiedSlew.crashCutLockSec) <= 0 || strongOppOpening) {
            if (Math.abs(uR - uL) >= 0.08) {
              ccSign = uR > uL ? 1 : -1;
            } else if (unifiedSlew.initialized && Math.abs(Number(unifiedSlew.lx) || 0) >= 0.15) {
              ccSign = Number(unifiedSlew.lx) >= 0 ? 1 : -1;
            } else {
              ccSign = uR > uL ? 1 : -1;
            }
          }
          unifiedSlew.crashCutLockedSign = ccSign;
          unifiedSlew.crashCutLockSec = 0.45;
          act.lx = ccSign * 0.65;
          activeTag = makeTag("crash_cut_brake", toggles, true);
          emergencyShieldActive = true;
        } else if (!shadowTag) {
          shadowTag = makeTag("crash_cut_brake", toggles, false);
        }
      }

      // v173-vehicle-frame-depth (#1419/#1421/#1423 Option A — Camera-First Friendly-View Pre-Alignment):
      // v173-vehicle-frame-depth (#1419/#1421/#1423) + v178-fast-cam-align-cure (#1498 E208 c14/c15/c20 42.7s dead-stop cure!):
      // Trigger ONLY when genuinely sideways/facing camera (`|arrowHeadingDeg| >= 55°`, NEVER forward-facing `32°..54°`
      // where throttle natively centers GTA's chase cam in 0.4s!), while `s1 === "in_vehicle"` and NOT under wanted pursuit,
      // fresh steal/Map-close pull-away, or active reverse/unstuck/bay-realign.
      // Emits K6-clean `stage: "qte_lockpick"` (`r2=0, l2=0, lx=0`, fast `[0.82..0.95]` slew with `camAlignLastSign` LOCKED
      // for the entire burst so noisy mid-burst sign flips in c15/c20 can NEVER ping-pong!) until `|θ| <= 28°` or `1.4s` timeout!
      // v177-stealth-gps-and-conversion-cure (#1490 E207 c05->c06 f=0..18 `賽樂斯特 PMP 700` drag-out in 0.3s!):
      // Suppress stationary `r2=0` `camera_align_to_car_nose` for the first 3.5s after a fresh steal or Map close
      // (`suppressEarlyCameraAlignSec` / `postStealWindowSec > 0`) so angry owners cannot yank Jason out!
      const earlyCameraAlignSuppressSec = Number(c.suppressEarlyCameraAlignSec) > 0
        ? Number(c.suppressEarlyCameraAlignSec)
        : (Number(c.postStealWindowSec) > 0 ? 3.5 : 0);
      const inActiveEscapeOrBayAlign = Boolean(
        egoUnstuckLeftSec > 0 || unstuckLeftSec > 0 || guardrailEscapeLeftSec > 0 ||
        courtyardBayRealignLeftSec > 0 || courtyardBayPullInLeftSec > 0 ||
        closeBayOffsetPhase1LeftSec > 0 || closeBayOffsetPhase2LeftSec > 0 ||
        flippedRollPhase1LeftSec > 0 || flippedRollPhase2LeftSec > 0 ||
        wantedActiveThisTick ||
        sinceWantedSec <= 3.5 ||
        (earlyCameraAlignSuppressSec > 0 && elapsed < earlyCameraAlignSuppressSec)
      );
      const k3EngineOffAlign = Boolean(ctx.flags && ctx.flags.k3NeedsHotwire && !obs.engineRunning);
      const canCameraAlignNow = Boolean(
        !activeTag &&
        !isRealMenuNow &&
        obs.s1 === "in_vehicle" &&
        !k3EngineOffAlign &&
        !allDrivingOff &&
        !inActiveEscapeOrBayAlign &&
        vfdNow && vfdNow.trustedArrow
      );
      if (camAlignActive) {
        if (!canCameraAlignNow || vfdNow.absHeadingDeg <= 28.0 || camAlignElapsedSec >= 1.4) {
          const timedOutAlign = Boolean(canCameraAlignNow && vfdNow.absHeadingDeg > 28.0 && camAlignElapsedSec >= 1.4);
          camAlignActive = false;
          camAlignKeepLx = false;
          camAlignElapsedSec = 0;
          camAlignCooldownSec = timedOutAlign ? 4.5 : 1.0;
        }
      } else if (canCameraAlignNow && camAlignCooldownSec <= 0 && vfdNow.absHeadingDeg >= 55.0) {
        camAlignActive = true;
        camAlignElapsedSec = 0;
        camAlignLastSign = vfdNow.arrowHeadingDeg >= 0 ? 1 : -1;
        // v205 Win #3 (#1907/#1908 E251 7/7 mid-burst `±0.85 -> 0` snap cure!):
        // Latch `camAlignKeepLx` at burst entry so coasting (`r2=0`) dipping `egoSpeed` from `0.13 -> 0.11`
        // mid-burst NEVER flips stage `on_foot -> qte_lockpick` or snaps `lx` to `0`!
        const movingEntryCamAl = Boolean(
          (egoInfo.hasEgoField && egoInfo.egoSpeed >= 0.12) ||
          (!egoInfo.hasEgoField && motion >= 2.2)
        );
        const nearWaterEntryCamAl = Boolean(
          obs.minimapGeo && typeof obs.minimapGeo === "object" &&
          (Number(obs.minimapGeo.waterAhead) || 0) >= 0.30
        );
        const entrySlewLxCamAl = unifiedSlew.initialized ? clamp(Number(unifiedSlew.lx) || 0, -0.85, 0.85) : 0.0;
        camAlignKeepLx = Boolean(movingEntryCamAl && !nearWaterEntryCamAl && Math.abs(entrySlewLxCamAl) >= 0.05);
        // v194 (E225 c09..c12 Palm-Tree Canopy Zero-Displacement Bailout Cap):
        // Count stationary `camera_align_to_car_nose` activations toward cumulative canopy trap cycles
        // (NEVER near open Pay 'n' Spray bay `destInMinimap` / `<= 0.08 mi`!).
        const inBayCanopyCamAl = Boolean(
          (obs.route && obs.route.destInMinimap === true) ||
          (activeHudDistMilesOpt !== null && activeHudDistMilesOpt <= 0.08) ||
          sinceCloseBaySec <= 25.0
        );
        if (!wantedActiveThisTick && sinceWantedSec > 4.0 && !inBayCanopyCamAl) {
          canopyOpt.trapCycles = (Number(canopyOpt.trapCycles) || 0) + 1;
        }
      }
      if (camAlignActive) {
        camAlignElapsedSec += dt;
        // v194 (E225 c09..c12): Accumulate canopy trap time during stationary `camera_align_to_car_nose`
        // (camera pan spins minimap `mm=3..10` while the car itself stays at `flow<0.016, egoSpeed<0.08`!).
        const hasFlowCamAl = obs.flowMagMean !== undefined && obs.flowMagMean !== null && Number.isFinite(Number(obs.flowMagMean));
        const flowCamAl = hasFlowCamAl ? Number(obs.flowMagMean) : 0.0;
        const inBayCamAlTick = Boolean(
          (obs.route && obs.route.destInMinimap === true) ||
          (activeHudDistMilesOpt !== null && activeHudDistMilesOpt <= 0.08) ||
          sinceCloseBaySec <= 25.0
        );
        if (
          !wantedActiveThisTick &&
          sinceWantedSec > 4.0 &&
          !inBayCamAlTick &&
          (!hasFlowCamAl || flowCamAl < 0.016) &&
          (!egoInfo.hasEgoField || egoInfo.egoSpeed < 0.08)
        ) {
          canopyOpt.stuckSec = (Number(canopyOpt.stuckSec) || 0) + dt;
          canopyOpt.progressSec = Math.max(0, (Number(canopyOpt.progressSec) || 0) - dt * 0.5);
        }
        // Empirically verified `#1426` + `#1498`: push `rx` SAME SIGN as initial `arrowHeadingDeg`, LOCKING
        // `camAlignLastSign` for the entire <=1.4s burst (`[0.82..0.95]` fast pan -> ~3x faster than 0.55 crawl, 0 ping-pong!).
        const rxMagAlign = clamp(0.82 + ((Math.max(55.0, vfdNow.absHeadingDeg) - 55.0) / 125.0) * 0.13, 0.82, 0.95);
        const alignRx = Number((camAlignLastSign * rxMagAlign).toFixed(3));
        egoStuckTimer = 0;
        wallWedgeTimer = 0;
        openRoadDeadStopSec = 0;
        hoodBlockedPinSec = 0;
        fastCrashStuckSec = 0;
        audioBurnoutStuckSec = 0;
        // v204 Cure #3 + v205 Win #3 (#1907/#1908):
        // Preserve latched `camAlignKeepLx` across the entire moving camera-align burst (releasing ONLY on
        // waterfront danger OR true dead-stop `egoSpeed < 0.05 && motion < 1.2`) using K6-clean `stage: "on_foot"`
        // (`rx ∈ [-0.45, +0.45]` -> 0 K6 masks, 0 mid-burst `±0.85 -> 0` snaps!).
        const nearWaterCamAlign = Boolean(
          obs.minimapGeo && typeof obs.minimapGeo === "object" &&
          (Number(obs.minimapGeo.waterAhead) || 0) >= 0.30
        );
        const genuinelyStoppedCamAlign = Boolean(
          (egoInfo.hasEgoField ? egoInfo.egoSpeed < 0.05 : true) &&
          motion < 1.2
        );
        if (nearWaterCamAlign || genuinelyStoppedCamAlign) {
          camAlignKeepLx = false;
        }
        const curSlewLxCam = unifiedSlew.initialized ? clamp(Number(unifiedSlew.lx) || 0, -0.85, 0.85) : 0.0;
        const alignLx = (camAlignKeepLx && Math.abs(curSlewLxCam) >= 0.05)
          ? Number(curSlewLxCam.toFixed(4))
          : 0;
        const alignStage = alignLx !== 0 ? "on_foot" : "qte_lockpick";
        const alignRxSafe = alignLx !== 0
          ? Number(clamp(alignRx, -0.45, 0.45).toFixed(3))
          : alignRx;
        if (alignLx === 0) {
          if (steerDynState && typeof C.resetSteeringDynamics === "function") {
            C.resetSteeringDynamics(steerDynState);
          }
          unifiedSlew.lx = 0.0;
        } else {
          unifiedSlew.initialized = true;
          unifiedSlew.lx = alignLx;
          if (steerDynState) {
            steerDynState.initialized = true;
            steerDynState.prevOutLx = alignLx;
            steerDynState.prevTargetLx = alignLx;
            steerDynState.lpTarget = alignLx;
          }
        }
        if (straightBoostState && typeof C.resetStraightSpeedBoostState === "function") {
          C.resetStraightSpeedBoostState(straightBoostState);
        }
        interventions++;
        yield {
          lx: alignLx,
          ly: 0,
          rx: alignRxSafe,
          ry: 0,
          r2: 0,
          l2: 0,
          buttons: [],
          stage: alignStage,
          tag: makeTag("camera_align_to_car_nose", toggles, true),
        };
        elapsed += dt;
        continue;
      }

      let rearPeekStartedThisTick = false;
      let rearPeekFinishedThisTick = false;

      // Rule B: upperHoodShield (User Feedback #508 Fix 1 + Pit Stop 59 #724 active reverse on close pole/center pin)
      // v173: Suppressed when `!carHeadingDepthValid` (`depthInvalidNow`) so sideways/rear camera depth NEVER triggers phantom braking!
      if (!activeTag && !depthInvalidNow) {
        const pilCenterNow = vfdNow ? vfdNow.pillarCenterProx : (Number(obs.pillarCenterProx) || 0);
        const upperHoodCond =
          uC < 0.16 ||
          (uC < 0.26 && riskProb >= 0.55) ||
          (Math.min(uL, uR) < 0.16 && uC < 0.30);

        if (upperHoodCond) {
          const isMoving = motion >= 2.2;
          // v218 (#2097): When stationary (`!isMoving`), defer `upper_hood_reverse` / `upper_hood_pullout`
          // while an `R3` rear-view peek or peek-planned reverse / flank-pullout is already executing;
          // moving forward emergency brake (`upper_hood_brake`, `isMoving === true`) ALWAYS stays highest priority!
          if (!isMoving && (rearPeekActive || egoUnstuckLeftSec > 0 || unstuckPulloutLeftSec > 0)) {
            // Let active R3 rear peek / planned reverse / planned flank pullout execute uninterrupted below.
          } else {
          const frontWallReverse =
            !isMoving &&
            (uC < 0.16 || (uC < 0.26 && riskProb >= 0.55) || uC < 0.28 || pilCenterNow >= 0.75) &&
            (obs.engineRunning || recentHotwireGraceSec > 0 || vehicleConfirmedDriven || (Number(obs.minimapGpsConf) || 0) >= 0.45);
          const base = isMoving
            ? "upper_hood_brake"
            : ((frontWallReverse && toggles.upperHoodShield) ? "upper_hood_reverse" : "upper_hood_pullout");
          if (toggles.upperHoodShield) {
            if (isMoving) {
              act.l2 = 0.84;
              act.r2 = 0;
              // v205 Win #2 (#1907/#1908 E251 c13/c15/c06 42x upper_hood_brake ±0.72 45Hz ping-pong cure!):
              // Lock `upperHoodLockedSign` for `>= 0.45s` (`0.08` |uR-uL| deadband, `0.30` strong opposing override)
              // matching `crash_cut_brake` so near-tie depth noise NEVER slams `+0.72 <-> -0.72` at 45 Hz!
              let uhSign = Number(unifiedSlew.upperHoodLockedSign) || 0;
              const strongOppUh = Boolean(uhSign !== 0 && ((uR - uL) * uhSign) <= -0.30);
              if (uhSign === 0 || Number(unifiedSlew.upperHoodLockSec) <= 0 || strongOppUh) {
                if (Math.abs(uR - uL) >= 0.08) {
                  uhSign = uR > uL ? 1 : -1;
                } else if (unifiedSlew.initialized && Math.abs(Number(unifiedSlew.lx) || 0) >= 0.15) {
                  uhSign = Number(unifiedSlew.lx) >= 0 ? 1 : -1;
                } else {
                  uhSign = uL < uR ? 1 : -1;
                }
              }
              unifiedSlew.upperHoodLockedSign = uhSign;
              unifiedSlew.upperHoodLockSec = 0.45;
              act.lx = uhSign * 0.72;
            } else if (frontWallReverse) {
              const uhBev = readObsBev(obs);
              // FSM v225k (#2368): Respect the unified 15.0s live-BEV reverse budget (`<= 4.15s/15s`) in
              // `upper_hood_reverse` too so combined `ego_stuck_rev + mpc_gentle_reverse + upper_hood_reverse`
              // NEVER exceeds `4.5s/15s`!
              const uhRevBudgetExhausted = Boolean(uhBev && uhBev.bev3dVoxelActive === true && (egoRevWindowCumSec + 1e-6) >= 4.15);
              if (uhRevBudgetExhausted) {
                act.r2 = 0.0;
                act.l2 = 0.0;
                act.lx = uL < uR ? 0.65 : -0.65;
                upperHoodRevElapsedSec = 0;
                upperHoodRevRearStallSec = 0;
                activeTag = makeTag("upper_hood_pullout", toggles, true);
              } else {
              // v218 (#2097): If R3 rear-view peek is allowed & off cooldown (outside Pay 'n' Spray bay),
              // peek behind with R3 FIRST before initiating blind upper_hood_reverse!
              const uhCanR3 = Boolean(
                !isRealMenuNow &&
                obs.s1 === "in_vehicle" &&
                upperHoodRevElapsedSec <= 0 &&
                !rearPeekActive &&
                rearPeekCooldownSec <= 0 &&
                canEmitR3RearPeek(c) &&
                sinceCloseBaySec > 25.0 &&
                !(obs.route && obs.route.destInMinimap === true) &&
                egoUnstuckLeftSec <= 0 &&
                unstuckLeftSec <= 0
              );
              if (uhCanR3) {
                rearPeekActive = true;
                rearPeekStartedThisTick = true;
                rearPeekElapsedSec = dt;
                rearPeekSettleLeftSec = 0;
                rearPeekPendingRevSteer = (uC < 0.16) ? 0.0 : (uL < uR ? -0.65 : 0.65);
                rearPeekPendingRevDur = 1.25;
                rearPeekMinClearM = 99.0;
                rearPeekMaxFs = 0.0;
                rearPeekLeftSum = 0.0;
                rearPeekRightSum = 0.0;
                rearPeekSampleCount = 0;
                rearPeekMeasuredClearM = null;
                rearPeekSavedFwdBfc = (uhBev && uhBev.bestFwdClearM !== undefined && uhBev.bestFwdClearM !== null && Number.isFinite(Number(uhBev.bestFwdClearM)))
                  ? Number(uhBev.bestFwdClearM) : 0.0;
                rearPeekSavedFwdSteer = (uhBev && uhBev.bestArcSteer !== undefined && uhBev.bestArcSteer !== null && Number.isFinite(Number(uhBev.bestArcSteer)))
                  ? Number(uhBev.bestArcSteer) : 0.0;
                act.lx = 0.0;
                act.r2 = 0.0;
                act.l2 = 0.0;
                act.buttons = ["r3"];
                activeTag = makeTag("rear_look_r3_peek", toggles, true);
              } else {
              if (upperHoodRevElapsedSec <= 0) {
                upperHoodRevStartCrashPeak1s = readAudioPeakVal(obs, "crashImpactPeak1s");
                upperHoodRevStartScrapePeak1s = readAudioPeakVal(obs, "scrapePeak1s");
                upperHoodRevRearStallSec = 0;
              }
              const uhHasRevC = Boolean(uhBev && uhBev.bestRevClearM !== undefined && uhBev.bestRevClearM !== null && Number.isFinite(Number(uhBev.bestRevClearM)));
              const uhHasFlow = obs.flowMagMean !== undefined && obs.flowMagMean !== null && Number.isFinite(Number(obs.flowMagMean));
              const uhFlow = uhHasFlow ? Number(obs.flowMagMean) : 0.0;
              const uhStalledRear = Boolean(uhHasRevC && Number(uhBev.bestRevClearM) <= 0.75 && (!egoInfo.hasEgoField || egoInfo.egoSpeed < 0.08) && (!uhHasFlow || uhFlow < 0.010));
              if (uhStalledRear) upperHoodRevRearStallSec += dt;
              else upperHoodRevRearStallSec = 0;
              const uhRearCut = checkRearImpactReverseCut(obs, uhBev, upperHoodRevElapsedSec, upperHoodRevRearStallSec, upperHoodRevStartCrashPeak1s, upperHoodRevStartScrapePeak1s);
              if (uhRearCut.cut) {
                act.l2 = 0.0;
                act.r2 = 0.0;
                act.lx = 0.0;
                upperHoodRevElapsedSec = 0;
                upperHoodRevRearStallSec = 0;
                activeTag = makeTag("rev_rear_impact_cut", toggles, true);
              } else {
                const uhBevForRev = (rearPeekMeasuredClearM !== null)
                  ? Object.assign({}, uhBev || {}, { bestRevClearM: rearPeekMeasuredClearM })
                  : uhBev;
                act.l2 = computeControlledReverseL2(obs, uhBevForRev, 0.44);
                act.r2 = 0;
                act.lx = (uC < 0.16) ? 0.0 : (uL < uR ? -0.65 : 0.65);
                upperHoodRevElapsedSec += dt;
                activeTag = makeTag(base, toggles, true);
              }
              }
              }
            } else {
              upperHoodRevElapsedSec = 0;
              upperHoodRevRearStallSec = 0;
              // Active pullout / reverse when center-blocked (`uC < 0.28 || pil >= 0.75`): NEVER coast at r2=0, l2=0!
              if (uC < 0.28 || pilCenterNow >= 0.75) {
                act.l2 = computeControlledReverseL2(obs, readObsBev(obs), 0.42);
                act.r2 = 0;
                act.lx = uL < uR ? -0.65 : 0.65;
              } else {
                act.r2 = 0.38;
                act.l2 = 0;
                act.lx = uL < uR ? 0.65 : -0.65;
              }
            }
            if (!activeTag) {
              activeTag = makeTag(base, toggles, true);
            }
            emergencyShieldActive = true;
          } else if (!shadowTag) {
            upperHoodRevElapsedSec = 0;
            upperHoodRevRearStallSec = 0;
            shadowTag = makeTag(base, toggles, false);
          }
          }
        } else {
          upperHoodRevElapsedSec = 0;
          upperHoodRevRearStallSec = 0;
        }
      } else {
        upperHoodRevElapsedSec = 0;
        upperHoodRevRearStallSec = 0;
      }

      // Rule B2 (User High-Priority Driving Audit #482 + v127-pit148 #1069 Direct User Driving Physics):
      // Proactive Brake-First Obstacle & Oncoming-Car Avoidance ("閃避車子也是，煞車是第一步，也可以煞車時轉向!"):
      // Fires BEFORE bumper impact when moving (`motion >= 2.2`):
      //   uC < 0.36 OR (closingRateC > 0.25 && uC < 0.48) OR (riskProb >= 0.48 && uC < 0.42)
      //   OR (egoInfo.hasEgoField && egoInfo.egoSpeed >= 0.14 && closingRateC >= 0.08 && uC < 0.55)
      // Step 1 is ALWAYS Brake + Steer (`r2 = 0, l2 = 0.35..0.70` when `egoSpeed >= 0.22` & moving forward)
      // OR Pure Coast + Steer (`r2 = 0, l2 = 0` when `egoSpeed < 0.22`, anti-reverse guard!) — NEVER full-throttle swerve!
      if (!activeTag && !depthInvalidNow && motion >= 2.2 && !(guardrailEscapeLeftSec > 0 && uC >= 0.28)) {
        const closingRateC = Math.max(
          Number(obs.closingRateC) || 0,
          (Array.isArray(obs.depthCue6) && obs.depthCue6.length >= 5 && Number(obs.depthCue6[4]) > 0)
            ? Number(obs.depthCue6[4])
            : 0
        );
        const proactiveAvoidCond =
          uC < 0.36 ||
          (closingRateC > 0.25 && uC < 0.48) ||
          (riskProb >= 0.48 && uC < 0.42) ||
          (egoInfo.hasEgoField && egoInfo.egoSpeed >= 0.14 && closingRateC >= 0.08 && uC < 0.55);
        if (proactiveAvoidCond && toggles.upperHoodShield) {
          let leftDepth = uL;
          let rightDepth = uR;
          const d9B2 = vfdNow ? vfdNow.depth9 : obs.corridorDepth9;
          const r9B2 = vfdNow ? vfdNow.road9 : obs.corridorRoad9;
          const visB2 = vfdNow ? vfdNow.binVisible9 : null;
          if (Array.isArray(d9B2) && d9B2.length === 9) {
            let lD = 0; let lN = 0; let rD = 0; let rN = 0;
            for (let k = 0; k < 3; k++) { if (!visB2 || visB2[k] !== false) { lD += (Number(d9B2[k]) || 0); lN++; } }
            for (let k = 6; k < 9; k++) { if (!visB2 || visB2[k] !== false) { rD += (Number(d9B2[k]) || 0); rN++; } }
            leftDepth = 0.55 * (lN > 0 ? (lD / lN) : uL) + 0.45 * uL;
            rightDepth = 0.55 * (rN > 0 ? (rD / rN) : uR) + 0.45 * uR;
          }
          // Pit Stop 14 (#504): Road-Aware Passing Side Selection (Epoch 14 c08 t=52s red box truck!)
          // When passing slow traffic ahead, prefer a clear adjacent ASPHALT lane (`corridorRoad9`/`carRoad9`) over off-road grass aprons!
          let leftClear = leftDepth;
          let rightClear = rightDepth;
          if (Array.isArray(r9B2) && r9B2.length === 9) {
            let lR = 0; let lRN = 0; let rR = 0; let rRN = 0;
            for (let k = 0; k < 3; k++) { if (!visB2 || visB2[k] !== false) { lR += (Number(r9B2[k]) || 0); lRN++; } }
            for (let k = 6; k < 9; k++) { if (!visB2 || visB2[k] !== false) { rR += (Number(r9B2[k]) || 0); rRN++; } }
            const leftRoadAvg = lRN > 0 ? (lR / lRN) : 0.0;
            const rightRoadAvg = rRN > 0 ? (rR / rRN) : 0.0;
            if (leftDepth >= 0.40) leftClear += 0.35 * leftRoadAvg;
            if (rightDepth >= 0.40) rightClear += 0.35 * rightRoadAvg;
          }
          const avoidSign = (rightClear >= leftClear) ? 1.0 : -1.0;
          const rollingForAvoidBrake = (obs.minimapDiff === undefined || obs.minimapDiff === null || !Number.isFinite(Number(obs.minimapDiff)))
            ? true
            : (Number(obs.minimapDiff) >= 3.5);
          let rawAvoidLx = 0.0;
          if (egoInfo.hasEgoField) {
            // v127-pit148 Brake-First + Simultaneous Steer:
            const avoidSev = clamp(
              Math.max((0.55 - uC) / 0.35, (closingRateC - 0.08) / 0.35, (riskProb - 0.45) / 0.35),
              0.0,
              1.0
            );
            rawAvoidLx = avoidSign * clamp(0.62 + 0.16 * avoidSev, 0.62, 0.78);
            if (egoInfo.egoSpeed >= 0.22 && rollingForAvoidBrake) {
              act.r2 = 0.0;
              act.l2 = clamp(0.42 + 0.43 * avoidSev, 0.42, 0.85);
            } else {
              // Below egoSpeed < 0.22 (or dead-slow mmDiff): pure coast + steer (NEVER reverse gear, NEVER >0.25 throttle!)
              act.r2 = 0.0;
              act.l2 = 0.0;
            }
          } else {
            // Backward-compatible legacy path when obs.egoSpeed is omitted
            const needLightBrake = ((uC < 0.28) || (closingRateC > 0.35 && uC < 0.42) || (riskProb >= 0.60)) && C.canBrakeForward(obs);
            if (needLightBrake) {
              act.l2 = 0.45;
              act.r2 = 0;
              rawAvoidLx = avoidSign * 0.78;
            } else {
              act.r2 = Math.min(act.r2 > 0 ? act.r2 : 0.25, 0.25);
              act.l2 = 0;
              rawAvoidLx = avoidSign * 0.72;
            }
          }
          // Pit Stop 114 (#961 v110-pit114): Route `proactive_depth_avoid` through `applySteeringDynamics` (`emergency: true`, `7.5/s`!)
          // so alternating `proactive_depth_avoid <-> corridor_sf_drive` NEVER causes `±1.5` 1-frame snaps while keeping full emergency agility!
          act.lx = (steerDynState && typeof C.applySteeringDynamics === "function")
            ? C.applySteeringDynamics(steerDynState, rawAvoidLx, egoInfo.egoSpeed, dt, {
              isHoming: false,
              emergency: true,
              intentionalSharpTurn: true,
              mode: "avoid",
              maxSteer: 0.85,
            })
            : rawAvoidLx;
          activeTag = makeTag("proactive_depth_avoid", toggles, true);
          emergencyShieldActive = true;
        }
      }

      const flickerDebounceCap = exitOnFootFrames > 0 ? exitOnFootFrames : 30;
      const notMenuOrMap = !isRealMenuNow && obs.s1 !== "map";
      const inDrivingContext =
        notMenuOrMap && (
          Boolean(c.assumeInVehicle) ||
          effectiveInVeh ||
          ((Number(obs.minimapGpsConf) || 0) >= 0.45 && (causalVehicleLatched || everInVehicle || forceCorridorSF || liveCfg.fullCorridorSF)) ||
          (causalVehicleLatched && (nonVehicleSec < latchedExitOnFootSec || wreckedFrozenSec >= 2.5)) ||
          (everInVehicle && (
            nonVehicleStreak < flickerDebounceCap ||
            (exitOnFootSec > 0 && nonVehicleSec < exitOnFootSec)
          ))
        );

      // Strict △ door prompt lock on foot outside driving
      if (!inDrivingContext && (obs.s1 === "on_foot" || obs.s1 === "unknown") && Number(obs.qteCls) === 1) {
        yield {
          lx: 0,
          ly: 0,
          rx: 0,
          ry: 0,
          r2: 0,
          l2: 0,
          buttons: ["triangle"],
          stage: "door_prompt_triangle",
          tag: makeTag("door_prompt_triangle", toggles, true),
        };
        elapsed += dt;
        continue;
      }

      // Pit Stop 48 (#678 Fix A — c02_20s.jpg post-GPS `(R)` hotwire ring persisting 24s!):
      // Whenever `obs.s1 === "in_vehicle"` AND `Number(obs.qteCls) === 2` persists >= 0.25s with `egoSpeed < 0.08`
      // (EVEN AFTER `waypoint_set` / regardless of `vehicleConfirmedDriven`!), immediately return `k3_needs_hotwire`
      // so `qte_lockpick` hotwires the engine in ~2s instead of pressing R2 into a dead engine for 24s!
      const isQte2DeadEngineNow = Boolean(
        obs.s1 === "in_vehicle" &&
        Number(obs.qteCls) === 2 &&
        (!egoInfo.hasEgoField || egoInfo.egoSpeed < 0.08)
      );
      if (isQte2DeadEngineNow) {
        qte2HoldSec += dt;
        if ((qte2HoldSec + 1e-6) >= 0.25 && exitOnK3) {
          sawK3 = true;
          return {
            ok: true,
            reason: "k3_needs_hotwire",
            needsHotwire: true,
            qte2DirectHotwire: true,
            causalVehicleLatched: causalVehicleLatched,
            vehicleConfirmedDriven: vehicleConfirmedDriven,
            interventions: interventions,
            elapsed: elapsed,
          };
        }
      } else {
        qte2HoldSec = 0;
      }

      // Live In-Cab (R) Hotwire Ring Rescue (#427 Fix 1 + Pit Stop 4 vehicleConfirmedDriven lockout!):
      // Once `vehicleConfirmedDriven === true`, the engine is physically verified running -> NEVER probe (R) mid-drive
      // (prevents dappled sunlight through tree leaves from falsely firing lockpick_sweep and spinning the chase cam!).
      // Before `vehicleConfirmedDriven`, probes unconditionally (regardless of passing-traffic motion) with 2-tick debounce
      // AND sets falseRingMotionThresh=20.0 (passing traffic <=12 never aborts; chase-cam spin 33..55 aborts in 0.35s!).
      if (hotwireRingProbeCooldownSec > 0) {
        hotwireRingProbeCooldownSec = Math.max(0, hotwireRingProbeCooldownSec - dt);
      }
      if (recentHotwireGraceSec > 0) {
        recentHotwireGraceSec = Math.max(0, recentHotwireGraceSec - dt);
      }
      // Pit Stop 106 (#923 E106 c04 f622..f932 `lockpick_sweep` firing while ALREADY DRIVING at ego=0.23, mm=5.0, dest=0.467!):
      // NEVER probe in-cab `(R)` hotwire ring while the vehicle is physically moving (`egoSpeed >= 0.10` or `minimapDiff >= 2.0`)
      // OR within Pay 'n' Spray close-bay approach (`destDistNorm <= 0.65` or `sinceCloseBaySec <= 25.0`)!
      const hasMmHw = obs.minimapDiff !== undefined && obs.minimapDiff !== null && Number.isFinite(Number(obs.minimapDiff));
      const movingInVehHw = Boolean((egoInfo.hasEgoField && egoInfo.egoSpeed >= 0.10) || (hasMmHw && Number(obs.minimapDiff) >= 2.0));
      const inCloseBayNoLockpick = Boolean(
        sinceCloseBaySec <= 25.0 ||
        (rawDestInNow && Number.isFinite(Number(obs.route.destDistNorm)) && Number(obs.route.destDistNorm) <= 0.65)
      );
      // Reset cross-slice dead-stopped lockpick counter once vehicle moves physically or exits to on_foot
      const hasMmRollTrack = obs.minimapDiff !== undefined && obs.minimapDiff !== null && Number.isFinite(Number(obs.minimapDiff));
      const mmRollTrack = hasMmRollTrack ? Number(obs.minimapDiff) : 99.0;
      const hasFlowRollTrack = obs.flowMagMean !== undefined && obs.flowMagMean !== null && Number.isFinite(Number(obs.flowMagMean));
      const flowRollTrack = hasFlowRollTrack ? Number(obs.flowMagMean) : null;
      const trulyMovingSinceEntry = hasMmRollTrack && mmRollTrack >= 2.2 && (!hasFlowRollTrack || flowRollTrack >= 0.018);
      // v170-pit198 (#1364 E198 c05 f=1781..1940 dark burgundy G-Wagon `s1="on_foot"` flicker):
      // Do NOT wipe `hasMovedSinceEntry` / `movedSinceEntrySec` during dark-SUV `s1="on_foot"` flickers when
      // `inDrivingContext && (egoCarVisible || vehFrac >= 0.10)`, AND latch `__FSM_VEHICLE_EVER_MOVED__ = true`
      // on sustained `minimapDiff >= 8.0` for `>= 1.0s` even if dark-night `flowMagMean < 0.018`!
      const seatedDarkVehOnFoot = Boolean(
        inDrivingContext &&
        !unconfirmedOnFootNoCarDriveVeto &&
        (gpsActiveNow || (obs.traffic && obs.traffic.egoCarVisible === true) || (Number(obs.vehFrac) || 0) >= 0.10)
      );
      if (obs.s1 === "on_foot") {
        passengerProbeStallSec = 0;
        passengerSeatProbesUsed = 0;
      }
      if (obs.s1 === "on_foot" && !seatedDarkVehOnFoot) {
        hasMovedSinceEntry = false;
        movedSinceEntrySec = 0;
        highMmDarkMoveSec = 0;
      } else {
        if (trulyMovingSinceEntry && prevCmdMoveThrottle) {
          movedSinceEntrySec += dt;
          if ((movedSinceEntrySec + 1e-6) >= 1.2) {
            hasMovedSinceEntry = true;
            globalThis.__FSM_VEHICLE_EVER_MOVED__ = true;
          }
        } else if ((hasMmRollTrack && mmRollTrack < 1.5) || (hasFlowRollTrack && flowRollTrack < 0.015)) {
          movedSinceEntrySec = 0;
        }
        const darkDriveRfd = (obs.rawFrameDiff !== undefined && obs.rawFrameDiff !== null && Number.isFinite(Number(obs.rawFrameDiff)))
          ? Number(obs.rawFrameDiff)
          : 0;
        if (hasMmRollTrack && mmRollTrack >= 8.0 && (motion >= 4.0 || darkDriveRfd >= 2.0) && (obs.s1 === "in_vehicle" || seatedDarkVehOnFoot)) {
          highMmDarkMoveSec += dt;
          if ((highMmDarkMoveSec + 1e-6) >= 0.65) {
            hasMovedSinceEntry = true;
            globalThis.__FSM_VEHICLE_EVER_MOVED__ = true;
          }
        } else if (hasMmRollTrack && mmRollTrack < 4.0) {
          highMmDarkMoveSec = 0;
        }
      }
      if (passengerSeatProbeCooldownSec > 0) {
        passengerSeatProbeCooldownSec = Math.max(0, passengerSeatProbeCooldownSec - dt);
      }
      if (obs.s1 === "loading" || obs.s1 === "cutscene" || (obs.s1 === "on_foot" && !seatedDarkVehOnFoot)) {
        deadStoppedLockpickCount = 0;
        globalThis.__DEAD_STOPPED_LOCKPICK_STREAK__ = 0;
        globalThis.__FLIPPED_ROLL_CYCLE_COUNT__ = 0;
        globalThis.__FLIPPED_ZERO_FLOW_PUSH_SEC__ = 0;
        globalThis.__FLIPPED_REAL_FLOW_RESET_SEC__ = 0;
        globalThis.__FLIPPED_HIGH_MOVE_RESET_SEC__ = 0;
        globalThis.__FLIPPED_MOTIONLESS_SEC__ = 0;
        globalThis.__FLIPPED_SAW_REV__ = false;
        flippedOcrArmedRoll = false;
      } else if (hasFlowRollTrack) {
        // v203b Catch C (#1853/#1872): Never wipe flipped-car counters on noisy E246 c08 wheel-spin
        // (`egoSpeed <= 0.176 < 0.20`) or icon-blink (`mm <= 2.92 < 3.5`), BUT DO reset cleanly on sunlit-concrete
        // moving upright cars (`egoSpeed >= 0.20 && mm >= 3.5` OR `mm >= 4.5` sustained `>= 0.4s`, OR real optical flow
        // `flowMagMean >= 0.012` sustained `>= 0.8s`), and decay `__FLIPPED_MOTIONLESS_SEC__` whenever moving!
        const flipClearHighMoveNow = Boolean(
          (hasMmRollTrack && mmRollTrack >= 4.5) ||
          (egoInfo.hasEgoField && egoInfo.egoSpeed >= 0.20 && hasMmRollTrack && mmRollTrack >= 3.5)
        );
        if (flowRollTrack >= 0.012) {
          globalThis.__FLIPPED_REAL_FLOW_RESET_SEC__ = (Number(globalThis.__FLIPPED_REAL_FLOW_RESET_SEC__) || 0) + dt;
        } else {
          globalThis.__FLIPPED_REAL_FLOW_RESET_SEC__ = 0;
        }
        if (flipClearHighMoveNow) {
          globalThis.__FLIPPED_HIGH_MOVE_RESET_SEC__ = (Number(globalThis.__FLIPPED_HIGH_MOVE_RESET_SEC__) || 0) + dt;
        } else {
          globalThis.__FLIPPED_HIGH_MOVE_RESET_SEC__ = 0;
        }
        if (
          (Number(globalThis.__FLIPPED_REAL_FLOW_RESET_SEC__) + 1e-6) >= 0.8 ||
          (Number(globalThis.__FLIPPED_HIGH_MOVE_RESET_SEC__) + 1e-6) >= 0.4
        ) {
          deadStoppedLockpickCount = 0;
          globalThis.__DEAD_STOPPED_LOCKPICK_STREAK__ = 0;
          globalThis.__FLIPPED_ROLL_CYCLE_COUNT__ = 0;
          globalThis.__FLIPPED_ZERO_FLOW_PUSH_SEC__ = 0;
          globalThis.__FLIPPED_MOTIONLESS_SEC__ = 0;
          globalThis.__FLIPPED_SAW_REV__ = false;
          flippedOcrArmedRoll = false;
        } else {
          const trulyMotionlessFlipTick = Boolean(
            flowRollTrack < 0.006 &&
            (!egoInfo.hasEgoField || egoInfo.egoSpeed < 0.20) &&
            (!hasMmRollTrack || mmRollTrack < 3.5) &&
            inDrivingContext && !isRealMenuNow && obs.s1 !== "map" && obs.s1 !== "in_water"
          );
          if (trulyMotionlessFlipTick) {
            globalThis.__FLIPPED_MOTIONLESS_SEC__ = (Number(globalThis.__FLIPPED_MOTIONLESS_SEC__) || 0) + dt;
          } else {
            globalThis.__FLIPPED_MOTIONLESS_SEC__ = Math.max(0, (Number(globalThis.__FLIPPED_MOTIONLESS_SEC__) || 0) - dt * 1.5);
          }
        }
      } else if ((hasMmRollTrack && mmRollTrack >= 1.5) || egoInfo.egoSpeed >= 0.16) {
        deadStoppedLockpickCount = 0;
        globalThis.__FLIPPED_ROLL_CYCLE_COUNT__ = 0;
        globalThis.__FLIPPED_ZERO_FLOW_PUSH_SEC__ = 0;
        globalThis.__DEAD_STOPPED_LOCKPICK_STREAK__ = 0;
      }

      // Pit Stop 122 (#985 v115-pit122 Trigger 1 — Direct OCR Passenger Seat `換座位 ⇨` / `觀看` Slide to Driver!):
      if (
        inDrivingContext &&
        !isRealMenuNow &&
        obs.s1 !== "map" &&
        !(obs.s1 === "on_foot" && obs.traffic && obs.traffic.egoCarVisible === false && (!Number.isFinite(Number(obs.traffic.egoCarCoverage)) || Number(obs.traffic.egoCarCoverage) <= 0.08) && (obs.vehFrac === undefined || obs.vehFrac === null || Number(obs.vehFrac) < 0.08)) &&
        passengerSeatProbeCooldownSec <= 0 &&
        passengerSeatProbesUsed < 2 &&
        C && typeof C.detectPassengerSeatOcr === "function" &&
        C.detectPassengerSeatOcr(obs)
      ) {
        passengerSeatProbesUsed++;
        passengerSeatProbeCooldownSec = 6.0;
        yield* executePassengerSlideToDriver("pos:switch_to_driver_seat");
        continue;
      }
      if (
        inDrivingContext &&
        !vehicleConfirmedDriven &&
        !hasMovedSinceEntry &&
        globalThis.__FSM_VEHICLE_EVER_MOVED__ !== true &&
        !midDriveNearPayNSprayHudOpt &&
        !movingInVehHw &&
        !inCloseBayNoLockpick &&
        !(isQte2DeadEngineNow && exitOnK3) &&
        hotwireRingProbeCooldownSec <= 0 &&
        !emergencyShieldActive &&
        egoUnstuckLeftSec <= 0 &&
        unstuckLeftSec <= 0 &&
        flippedRollPhase1LeftSec <= 0 &&
        flippedRollPhase2LeftSec <= 0 &&
        flippedRollPostCheckSec <= 0 &&
        typeof globalThis.HOTWIRE_HIGHROOF_R_RING_SIG === "object"
      ) {
        if (detectInCabHotwireRingDuringDrive(ctx, obs)) {
          hotwireRingConfirmStreak++;
          if (hotwireRingConfirmStreak >= 2 || Number(obs.qteCls) === 2) {
            hotwireRingConfirmStreak = 0;
            // v112-pit119 (#974): If in-cab lockpick already fired >= 2x while dead-stopped (< 0.4 displacement),
            // STOP burning 68s on upside-down `lockpick_sweep` — rock the car (`+1.0` 1.4s -> `-1.0` 1.4s) then abandon via △!
            const priorDeadLockpicks = Math.max(deadStoppedLockpickCount, Number(globalThis.__DEAD_STOPPED_LOCKPICK_STREAK__) || 0);
            const deadStoppedBeforeHw = Boolean(
              (hasMmRollTrack && mmRollTrack < 0.4) ||
              (!hasMmRollTrack && motion < 1.0 && egoInfo.egoSpeed < 0.08)
            );
            if (deadStoppedBeforeHw && priorDeadLockpicks >= 2) {
              flippedRollPhase1LeftSec = 1.4;
              flippedRollPhase2LeftSec = 1.4;
              flippedRollPostCheckSec = 0.45;
              hotwireRingProbeCooldownSec = 6.0;
            } else {
              hotwireRingProbeCooldownSec = 0.60;
              egoStuckTimer = 0;
              fastCrashStuckSec = 0;
              openRoadDeadStopSec = 0;
              wallWedgeTimer = 0;
              openHoodDeadEngineSec = 0;
              frozenLowMotionSec = 0;
              egoUnstuckLeftSec = 0;
              unstuckPulloutLeftSec = 0;
              stuckThrottleSec = 0;
              unstuckLeftSec = 0;
              const hwRes = yield* ctx.call("qte_lockpick", {
                isIgnitionAttempt: true,
                exitOnInVehicle: false,
                allowBlindIgnitionSweep: true,
                falseRingMotionThresh: 20.0,
                falseRingAbortSec: 0.35,
                waitRingTimeoutSec: 0.4,
                timeoutSec: 14.0,
              });
              causalVehicleLatched = true;
              resetHcAfterIgnition();
              recentHotwireGraceSec = 20.0;
              egoStuckTimer = 0;
              fastCrashStuckSec = 0;
              openRoadDeadStopSec = 0;
              wallWedgeTimer = 0;
              openHoodDeadEngineSec = 0;
              frozenLowMotionSec = 0;
              egoUnstuckLeftSec = 0;
              unstuckPulloutLeftSec = 0;
              stuckThrottleSec = 0;
              unstuckLeftSec = 0;
              hotwireRingProbeCooldownSec = (hwRes && hwRes.ok) ? 3.5 : 2.0;
              elapsed += (hwRes && Number(hwRes.elapsed)) ? Number(hwRes.elapsed) : dt;
              const postHwObs = ctx.obs || obs;
              const hasPostMm = postHwObs.minimapDiff !== undefined && postHwObs.minimapDiff !== null && Number.isFinite(Number(postHwObs.minimapDiff));
              const postDeadStopped = Boolean(
                (hasPostMm && Number(postHwObs.minimapDiff) < 0.4) ||
                (!hasPostMm && Number(postHwObs.motion || 0) < 1.0 && Number(postHwObs.egoSpeed || 0) < 0.08)
              );
              if (postDeadStopped) {
                deadStoppedLockpickCount++;
                globalThis.__DEAD_STOPPED_LOCKPICK_STREAK__ = (Number(globalThis.__DEAD_STOPPED_LOCKPICK_STREAK__) || 0) + 1;
                if (deadStoppedLockpickCount >= 2 || Number(globalThis.__DEAD_STOPPED_LOCKPICK_STREAK__) >= 2) {
                  flippedRollPhase1LeftSec = 1.4;
                  flippedRollPhase2LeftSec = 1.4;
                  flippedRollPostCheckSec = 0.45;
                  hotwireRingProbeCooldownSec = 6.0;
                  continue;
                }
              }
              if (!(hwRes && hwRes.ok) && exitOnK3) {
                return {
                  ok: true,
                  reason: "k3_needs_hotwire",
                  needsHotwire: true,
                  hotwireRingFailed: true,
                  causalVehicleLatched: causalVehicleLatched,
                  vehicleConfirmedDriven: vehicleConfirmedDriven,
                  interventions: interventions,
                  elapsed: elapsed,
                };
              }
              continue;
            }
          }
        } else {
          hotwireRingConfirmStreak = 0;
          hotwireRingProbeCooldownSec = 0.60;
        }
      }

      // Stationary passenger-seat check: strictly obs.s1 === "in_vehicle" && motion < 1.5
      // AND NEVER after driverSeatConfirmedInSlice (you cannot start engine / drive from passenger seat — blocks smartphone 離開 ◯ false positives!)
      if (switchSeatProbeCooldownSec > 0) {
        switchSeatProbeCooldownSec = Math.max(0, switchSeatProbeCooldownSec - dt);
      }
      if (!driverSeatConfirmedInSlice && C.canProbeSwitchSeat(obs, motion, switchSeatProbeCooldownSec, emergencyShieldActive || egoUnstuckLeftSec > 0 || unstuckLeftSec > 0 || unstuckPulloutLeftSec > 0)) {
        switchSeatProbeCooldownSec = 0.45;
        if (detectSwitchSeatPrompt(ctx, obs)) {
          egoStuckTimer = 0;
          fastCrashStuckSec = 0;
          openRoadDeadStopSec = 0;
          wallWedgeTimer = 0;
          egoUnstuckLeftSec = 0;
          unstuckPulloutLeftSec = 0;
          stuckThrottleSec = 0;
          unstuckLeftSec = 0;
          const swRes = yield* ctx.call("switch_seat", { skipInitialCheck: true });
          causalVehicleLatched = true;
          egoStuckTimer = 0;
          fastCrashStuckSec = 0;
          openRoadDeadStopSec = 0;
          wallWedgeTimer = 0;
          egoUnstuckLeftSec = 0;
          unstuckPulloutLeftSec = 0;
          stuckThrottleSec = 0;
          unstuckLeftSec = 0;
          // If prompt failed to clear (e.g. smartphone 離開 ◯ false match!), long 25s cooldown prevents 18s dpad spam!
          switchSeatProbeCooldownSec = (swRes && swRes.ok) ? 1.5 : 25.0;
          elapsed += dt;
          continue;
        }
      }

      // Track 25s sliding window & sustained healthy driving for escalating 3-point-turn streak
      sinceLastStuckSec += dt;
      if (sinceLastStuckSec > 25.0) {
        repeatStuckStreak = 0;
      }
      const grTickState = inspectOffRoadGuardrailState(obs, uL, uR);
      if (inDrivingContext && egoUnstuckLeftSec <= 0 && grTickState.centerRoadMax >= 0.45 && (motion >= 2.0 || (hasMmRollTrack && mmRollTrack >= 3.0))) {
        offRoadCenterAsphaltSec += dt;
        if (offRoadCenterAsphaltSec >= 2.0) {
          offRoadGuardrailStuckCount = 0;
        }
      } else if (grTickState.isOffRoad) {
        offRoadCenterAsphaltSec = 0;
      }
      if (inDrivingContext && egoUnstuckLeftSec <= 0 && unstuckLeftSec <= 0 && motion >= 2.0) {
        healthyDriveSec += dt;
        if (healthyDriveSec >= 10.0) {
          repeatStuckStreak = 0;
          lastPulloutSteerUsed = 0;
        }
      } else if (motion < 0.8) {
        healthyDriveSec = 0;
      }

      // Active V3.3 / Wall-Wedge 2-Phase Reverse Unstuck (User Feedback #508 Fix 2):
      // Phase 1 (first 0.85s): PURE STRAIGHT REVERSE (l2=0.85, r2=0, lx=0.0) to clear walls/poles/railings!
      // Phase 2 (after 0.85s): TURNED REVERSE (l2=0.85, r2=0, lx=egoUnstuckSteer) to swing nose into open space!
      // Active reverse MUST NEVER be interrupted/cancelled by forward hood shields (upper_hood_brake / proactive_depth_avoid / pullout)!
      const activeIsOverridableForReverse =
        activeTag === "pos:upper_hood_pullout" ||
        activeTag === "pos:upper_hood_reverse" ||
        activeTag === "pos:upper_hood_brake" ||
        activeTag === "pos:proactive_depth_avoid";
      const STRAIGHT_BACK_SEC = 0.85;
      // Pit Stop 106 (#923 E106 c04 0.5m arrow-overlaps-`[spray]` blindness + alternating 2-phase offset realign!):
      // Phase 1 (1.9s): angled reverse `l2=0.48, r2=0, lx=-0.65/+0.65` (alternating each attempt to clear left-edge IBC tote!).
      // Phase 2 (2.4s): gentle straight-in creep `r2=0.24, l2=0, lx=+0.18/-0.18` (or `0.55*destBearing` if `destInMinimap` returns!).
      if (closeBayOffsetPhase1LeftSec > 0 || closeBayOffsetPhase2LeftSec > 0) {
        if (!notMenuOrMap || obs.s1 === "in_water") {
          closeBayOffsetPhase1LeftSec = 0;
          closeBayOffsetPhase2LeftSec = 0;
        } else if (!activeTag || (closeBayOffsetPhase1LeftSec > 0 && activeIsOverridableForReverse)) {
          if (closeBayOffsetPhase1LeftSec > 0) {
            // v209 Fix 1C (#1981/#1982 E261 c10 f=1760..1800 & E259 c08 f=257..680):
            // Uninterruptible Phase 1 reverse over `upper_hood_brake`/`proactive_depth_avoid` + closed-loop live
            // bearing sign guard so reversing NEVER widens `|destBearing|` away from the open bay!
            const rtOffP1 = (obs.route && typeof obs.route === "object") ? obs.route : null;
            const liveDestOffP1 = Boolean(rtOffP1 && rtOffP1.destInMinimap === true && !personalCarSpoofingDestNow);
            const liveBearOffP1 = (liveDestOffP1 && Number.isFinite(Number(rtOffP1.destBearing)))
              ? clamp(Number(rtOffP1.destBearing), -1.0, 1.0)
              : null;
            if (liveBearOffP1 !== null && Math.abs(liveBearOffP1) >= 0.15 && (closeBayOffsetPhase1Lx * liveBearOffP1) > 0) {
              const p1BayDir = liveBearOffP1 >= 0 ? 1.0 : -1.0;
              const p1Mag = Math.max(0.45, Math.min(0.65, Math.abs(closeBayOffsetPhase1Lx) || 0.65));
              closeBayOffsetPhase1Lx = Number((-p1BayDir * p1Mag).toFixed(4));
              closeBayOffsetPhase2Lx = Number((p1BayDir * 0.24).toFixed(4));
            }
            act.l2 = closeBayOffsetPhase1L2;
            act.r2 = 0;
            act.lx = closeBayOffsetPhase1Lx;
            closeBayOffsetPhase1LeftSec = Math.max(0, closeBayOffsetPhase1LeftSec - dt);
          } else {
            const liveDestP2 = Boolean(obs.route && obs.route.destInMinimap === true && Number.isFinite(Number(obs.route.destBearing)));
            act.l2 = 0;
            act.r2 = 0.24;
            act.lx = liveDestP2
              ? clamp(0.55 * Number(obs.route.destBearing), -0.55, 0.55)
              : closeBayOffsetPhase2Lx;
            closeBayOffsetPhase2LeftSec = Math.max(0, closeBayOffsetPhase2LeftSec - dt);
          }
          activeTag = makeTag("courtyard_bay_offset_realign", toggles, true);
          emergencyShieldActive = true;
          egoStuckTimer = 0;
          fastCrashStuckSec = 0;
          openRoadDeadStopSec = 0;
          wallWedgeTimer = 0;
          hoodBlockedPinSec = 0;
          trafficImmuneNosePinSec = 0;
          burnoutPinSec = 0;
          stuckThrottleSec = 0;
          openHoodDeadEngineSec = 0;
          frozenLowMotionSec = 0;
          mmDeadStopSec = 0;
          garageHomingStuckSec = 0;
          closeBayStallSec = 0;
          forecourtZeroDispSec = 0;
        }
      }
      if (courtyardBayRealignCooldownSec > 0) {
        courtyardBayRealignCooldownSec = Math.max(0, courtyardBayRealignCooldownSec - dt);
      }
      if (courtyardBayRealignLeftSec > 0) {
        if (!notMenuOrMap || obs.s1 === "in_water" || personalCarSpoofingDestNow) {
          courtyardBayRealignLeftSec = 0;
          courtyardBayRealignElapsedSec = 0;
          courtyardBayPullInLeftSec = 0;
        } else if (!activeTag || activeIsOverridableForReverse) {
          // v203 Catch B (#1865/#1866 E247 c06[0..25s]): Closed-loop live reverse sign correction + early dead-center
          // exit so reversing ALWAYS swings the front nose TOWARD the open bay (`lx = -sign(liveBearCr) * 0.72`) and
          // never blindly holds a wrong-sign steer while `destBearing` runs away to `-0.55..-1.00`!
          const rtCr = (obs.route && typeof obs.route === "object") ? obs.route : null;
          const liveDestCr = Boolean(rtCr && rtCr.destInMinimap === true && !personalCarSpoofingDestNow);
          const liveBearCr = (liveDestCr && Number.isFinite(Number(rtCr.destBearing)))
            ? clamp(Number(rtCr.destBearing), -1.0, 1.0)
            : null;
          const liveDistCr = (liveDestCr && Number.isFinite(Number(rtCr.destDistNorm)))
            ? clamp(Number(rtCr.destDistNorm), 0.0, 1.0)
            : null;
          if (liveBearCr !== null && Math.abs(liveBearCr) >= 0.12) {
            const clTailOpp = liveBearCr >= 0 ? -1.0 : 1.0;
            courtyardBayRealignLx = Number((clTailOpp * 0.72).toFixed(4));
            courtyardBayPullInSign = -clTailOpp;
          }
          act.l2 = computeControlledReverseL2(obs, readObsBev(obs), 0.42);
          act.r2 = 0;
          act.lx = courtyardBayRealignLx;
          activeTag = makeTag("courtyard_bay_realign", toggles, true);
          emergencyShieldActive = true;
          courtyardBayRealignElapsedSec += dt;
          courtyardBayRealignLeftSec -= dt;
          const earlyAlignedClear = Boolean(
            courtyardBayRealignElapsedSec >= 1.2 &&
            liveBearCr !== null &&
            Math.abs(liveBearCr) <= 0.12 &&
            liveDistCr !== null &&
            liveDistCr >= 0.28
          );
          if (courtyardBayRealignLeftSec <= 0 || earlyAlignedClear) {
            courtyardBayRealignLeftSec = 0;
            courtyardBayRealignElapsedSec = 0;
            courtyardBayRealignCooldownSec = 2.0;
            garageHomingStuckSec = 0;
            egoStuckTimer = 0;
            wallWedgeTimer = 0;
          }
        }
      } else if (courtyardBayPullInLeftSec > 0) {
        if (!notMenuOrMap || obs.s1 === "in_water" || personalCarSpoofingDestNow) {
          courtyardBayPullInLeftSec = 0;
        } else if (!activeTag) {
          // Pit Stop 130 (#1011 v120-pit130): Clean forward pull-in right after 2.8s reverse clearance!
          // Steers smoothly from `sign(brg)*0.45 -> 0` tracking live `destBearing` straight through the open bay door!
          const rtPi = (obs.route && typeof obs.route === "object") ? obs.route : null;
          const liveBearPi = (rtPi && rtPi.destInMinimap === true && !personalCarSpoofingDestNow && Number.isFinite(Number(rtPi.destBearing)))
            ? clamp(Number(rtPi.destBearing), -1.0, 1.0)
            : null;
          const pullFrac = clamp(courtyardBayPullInLeftSec / 1.6, 0.0, 1.0);
          const rawPullLx = liveBearPi !== null
            ? clamp(liveBearPi * 0.80, -0.75, 0.75)
            : Number((courtyardBayPullInSign * 0.45 * pullFrac).toFixed(4));
          act.l2 = 0;
          act.r2 = 0.28;
          act.lx = (steerDynState && C && typeof C.applySteeringDynamics === "function")
            ? C.applySteeringDynamics(steerDynState, rawPullLx, egoInfo.egoSpeed, dt, {
              isHoming: true,
              intentionalSharpTurn: Math.abs(rawPullLx) >= 0.45,
              maxSteer: 0.85,
            })
            : rawPullLx;
          activeTag = makeTag("final_garage_homing", toggles, true);
          courtyardBayPullInLeftSec = Math.max(0, courtyardBayPullInLeftSec - dt);
        }
      }
      // v203 Catch C (#1853/#1866 90°-Flipped Car Bailout):
      // Accumulate cumulative zero-flow pedal-push duration (`r2 > 0.15 || l2 > 0.30` with `flowMagMean < 0.006`
      // and BEV `wallPinZeroMotion` / zero-motion), or direct flipped OCR (`/側翻|翻覆|推正/`). At `>= 9.0s`
      // (or `>= 2` zero-flow rev/pullout cycles), fire `flipped_car_roll_rock` (`lx=+1.0 1.4s -> -1.0 1.4s -> 0.45s`)
      // and bail cleanly via K6 `triangle` (`pos:abandon_stubborn_car_tri`) if optical flow remains `< 0.006`!
      const bevNowFlip = readObsBev(obs);
      const bevWallPinFlipNow = Boolean(
        obs.wallPinZeroMotion === true ||
        (bevNowFlip && bevNowFlip.wallPinZeroMotion === true)
      );
      const flippedOcrNow = detectFlippedCarOcr(obs);
      const inCloseBayFlipVeto = Boolean(
        !flippedOcrNow && (
          (rawDestInNow && rawDestDistNow <= 0.50) ||
          sinceCloseBaySec <= 25.0 ||
          (activeHudDistMilesOpt !== null && activeHudDistMilesOpt <= 0.08)
        )
      );
      const leadCarFlip = (obs.traffic && obs.traffic.leadCar && typeof obs.traffic.leadCar === "object") ? obs.traffic.leadCar : null;
      const inTrafficLeadWaitFlip = Boolean(
        !flippedOcrNow &&
        leadCarFlip &&
        leadCarFlip.present === true &&
        Number(leadCarFlip.width || 0) >= 0.10 &&
        Number(leadCarFlip.dist || 1.0) >= 0.25 &&
        Number(leadCarFlip.dist || 1.0) <= 0.80
      );
      const lowFlowZeroMotionFlipNow = Boolean(
        hasFlowRollTrack &&
        flowRollTrack < 0.006 &&
        bevWallPinFlipNow &&
        !inTrafficLeadWaitFlip &&
        (!egoInfo.hasEgoField || egoInfo.egoSpeed < 0.20) &&
        (!hasMmRollTrack || mmRollTrack < 3.5)
      );
      const pushingPedalFlipNow = Boolean(prevCmdR2Flip > 0.15 || prevCmdL2Flip >= 0.22);
      if (
        inDrivingContext &&
        !isRealMenuNow &&
        obs.s1 !== "map" &&
        obs.s1 !== "in_water" &&
        !k3OffWreckPre &&
        flippedRollPhase1LeftSec <= 0 &&
        flippedRollPhase2LeftSec <= 0 &&
        flippedRollPostCheckSec <= 0
      ) {
        if (lowFlowZeroMotionFlipNow && pushingPedalFlipNow && !inCloseBayFlipVeto) {
          globalThis.__FLIPPED_ZERO_FLOW_PUSH_SEC__ = (Number(globalThis.__FLIPPED_ZERO_FLOW_PUSH_SEC__) || 0) + dt;
        } else if (!lowFlowZeroMotionFlipNow) {
          globalThis.__FLIPPED_ZERO_FLOW_PUSH_SEC__ = Math.max(0, (Number(globalThis.__FLIPPED_ZERO_FLOW_PUSH_SEC__) || 0) - dt * 1.5);
        }
        const ocrFlippedArm = Boolean(
          flippedOcrNow &&
          (!egoInfo.hasEgoField || egoInfo.egoSpeed < 0.20) &&
          (!hasMmRollTrack || mmRollTrack < 3.5) &&
          (hasFlowRollTrack ? flowRollTrack < 0.008 : (!hasMmRollTrack || mmRollTrack < 0.6))
        );
        const pushFlippedArm = Boolean(
          !inCloseBayFlipVeto &&
          lowFlowZeroMotionFlipNow &&
          (stuckReversesInSlice >= 1 || globalThis.__FLIPPED_SAW_REV__ === true) &&
          ((Number(globalThis.__FLIPPED_ZERO_FLOW_PUSH_SEC__) || 0) + 1e-6) >= 9.0
        );
        if (ocrFlippedArm || pushFlippedArm) {
          flippedRollPhase1LeftSec = 1.4;
          flippedRollPhase2LeftSec = 1.4;
          flippedRollPostCheckSec = 0.45;
          flippedOcrArmedRoll = ocrFlippedArm;
        }
      }
      // Pit Stop 119 (#974 v112-pit119 E118 c04..c05 Upside-Down Car Roll-Back & Escape!):
      // Phase 1 (1.4s): hold `lx = +1.0, r2 = 0, l2 = 0` (`pos:flipped_car_roll_rock`)
      // Phase 2 (1.4s): hold `lx = -1.0, r2 = 0, l2 = 0` (`pos:flipped_car_roll_rock`)
      // Phase 3 (0.45s): test forward throttle — if STILL dead-stopped, tap K6-clean `triangle` (`pos:abandon_stubborn_car_tri`)!
      const highSpeedUprightAbortFlip = Boolean(
        hasFlowRollTrack && (
          (hasMmRollTrack && mmRollTrack >= 4.5) ||
          (egoInfo.hasEgoField && egoInfo.egoSpeed >= 0.20 && hasMmRollTrack && mmRollTrack >= 3.5)
        )
      );
      if (flippedRollPhase1LeftSec > 0 || flippedRollPhase2LeftSec > 0 || flippedRollPostCheckSec > 0) {
        if (!inDrivingContext || isRealMenuNow || obs.s1 === "map" || obs.s1 === "in_water" || highSpeedUprightAbortFlip) {
          flippedRollPhase1LeftSec = 0;
          flippedRollPhase2LeftSec = 0;
          flippedRollPostCheckSec = 0;
          flippedOcrArmedRoll = false;
          if (highSpeedUprightAbortFlip) {
            globalThis.__FLIPPED_ROLL_CYCLE_COUNT__ = 0;
            globalThis.__FLIPPED_ZERO_FLOW_PUSH_SEC__ = 0;
            globalThis.__FLIPPED_MOTIONLESS_SEC__ = 0;
            globalThis.__FLIPPED_SAW_REV__ = false;
          }
        } else {
          egoStuckTimer = 0;
          fastCrashStuckSec = 0;
          openRoadDeadStopSec = 0;
          wallWedgeTimer = 0;
          mmDeadStopSec = 0;
          zeroDispWedgedSec = 0;
          sidePinFrozenSec = 0;
          hoodBlockedPinSec = 0;
          trafficImmuneNosePinSec = 0;
          if (flippedRollPhase1LeftSec > 0) {
            act.lx = 1.0;
            act.ly = 0;
            act.r2 = 0;
            act.l2 = 0;
            act.buttons = [];
            activeTag = makeTag("flipped_car_roll_rock", toggles, true);
            emergencyShieldActive = true;
            flippedRollPhase1LeftSec = Math.max(0, flippedRollPhase1LeftSec - dt);
          } else if (flippedRollPhase2LeftSec > 0) {
            act.lx = -1.0;
            act.ly = 0;
            act.r2 = 0;
            act.l2 = 0;
            act.buttons = [];
            activeTag = makeTag("flipped_car_roll_rock", toggles, true);
            emergencyShieldActive = true;
            flippedRollPhase2LeftSec = Math.max(0, flippedRollPhase2LeftSec - dt);
          } else if (flippedRollPostCheckSec > 0) {
            // v203b Catch C (#1853/#1872): Recognize genuine recovery on `flow >= 0.012`, OR upright moving speed
            // (`mm >= 4.5` or `egoSpeed >= 0.20 && mm >= 3.5`), while ignoring E246 c08 wheel-spin (`spd<=0.176, mm<=2.92`)!
            const recoveredFromFlip = hasFlowRollTrack
              ? Boolean(
                flowRollTrack >= 0.012 ||
                (hasMmRollTrack && mmRollTrack >= 4.5) ||
                (egoInfo.hasEgoField && egoInfo.egoSpeed >= 0.20 && hasMmRollTrack && mmRollTrack >= 3.5)
              )
              : Boolean(
                (hasMmRollTrack && mmRollTrack >= 0.6) ||
                (!hasMmRollTrack && (egoInfo.egoSpeed >= 0.14 || motion >= 2.0))
              );
            if (recoveredFromFlip) {
              flippedRollPostCheckSec = 0;
              flippedOcrArmedRoll = false;
              globalThis.__FLIPPED_ROLL_CYCLE_COUNT__ = 0;
              globalThis.__FLIPPED_ZERO_FLOW_PUSH_SEC__ = 0;
              globalThis.__FLIPPED_MOTIONLESS_SEC__ = 0;
              deadStoppedLockpickCount = 0;
              globalThis.__DEAD_STOPPED_LOCKPICK_STREAK__ = 0;
            } else {
              flippedRollPostCheckSec = Math.max(0, flippedRollPostCheckSec - dt);
              if (flippedRollPostCheckSec <= 0) {
                // v198 P1 + v203 Catch C (#1853): Preserve `w111` solid-blue police bailout veto EXCEPT when a
                // genuinely 90°-flipped car has been motionless (`flow < 0.006`) for `>= 12.0s` (or explicit flipped OCR)
                // under `<= 1★`, where staying trapped inside a flipped car guarantees `Busted`!
                const flipPolSync = syncInVehPoliceFlashLatches(ctx.obs, dt, false);
                const allow1StarFlippedBail = Boolean(
                  Number(obs.wantedLevel || 0) <= 1 && (
                    flippedOcrArmedRoll ||
                    (hasFlowRollTrack && flowRollTrack < 0.006 && (Number(globalThis.__FLIPPED_MOTIONLESS_SEC__) || 0) >= 12.0)
                  )
                );
                if (!allow1StarFlippedBail && (flipPolSync.solidBlueNow || (Number(globalThis.__INVEH_POLICE_BLUE_FLASH_SEC__) || 0) > 0)) {
                  flippedRollPostCheckSec = 0;
                  flippedOcrArmedRoll = false;
                  globalThis.__FLIPPED_ROLL_CYCLE_COUNT__ = 0;
                  globalThis.__FLIPPED_ZERO_FLOW_PUSH_SEC__ = 0;
                  deadStoppedLockpickCount = 0;
                  globalThis.__DEAD_STOPPED_LOCKPICK_STREAK__ = 0;
                  continue;
                }
                // Still dead-stopped after full ±1.0 roll-rock -> exit cleanly via K6 `door_prompt_triangle`!
                let flpTri = 0;
                while (flpTri < 0.35 && elapsed < durationSec) {
                  const fObs = ctx.obs || {};
                  if (fObs.s1 === "menu" || fObs.s1 === "map") break;
                  yield {
                    lx: 0,
                    ly: 0,
                    rx: 0,
                    ry: 0,
                    r2: 0,
                    l2: 0,
                    buttons: ["triangle"],
                    stage: "door_prompt_triangle",
                    tag: "pos:abandon_stubborn_car_tri",
                  };
                  const fdt = stepDt(ctx.obs);
                  flpTri += fdt;
                  elapsed += fdt;
                }
                deadStoppedLockpickCount = 0;
                flippedOcrArmedRoll = false;
                globalThis.__DEAD_STOPPED_LOCKPICK_STREAK__ = 0;
                globalThis.__FLIPPED_ROLL_CYCLE_COUNT__ = 0;
                globalThis.__FLIPPED_ZERO_FLOW_PUSH_SEC__ = 0;
                globalThis.__FLIPPED_MOTIONLESS_SEC__ = 0;
                globalThis.__FLIPPED_SAW_REV__ = false;
                return {
                  ok: true,
                  reason: "vehicle_wedged_abandoned",
                  vehicleTrapped: true,
                  abandonedWedgedCar: true,
                  flippedCarAbandoned: true,
                  causalVehicleLatched: false,
                  vehicleConfirmedDriven: false,
                  stuckReversesInSlice: stuckReversesInSlice,
                  interventions: interventions,
                  elapsed: elapsed,
                };
              }
              act.lx = 0;
              act.ly = 0;
              act.r2 = 0.42;
              act.l2 = 0;
              act.buttons = [];
              activeTag = makeTag("flipped_car_roll_rock", toggles, true);
              emergencyShieldActive = true;
            }
          }
        }
      }

      if (egoUnstuckCooldownSec > 0) {
        egoUnstuckCooldownSec = Math.max(0, egoUnstuckCooldownSec - dt);
      }
      if (rearPeekCooldownSec > 0) {
        rearPeekCooldownSec = Math.max(0, rearPeekCooldownSec - dt);
      }

      // v218 (#2097 `pos:rear_look_r3_peek`): Hold R3 continuously for 0.45s (sampling 180° rear BEV/depth
      // during 0.15s..0.45s after camera-flip transient), release for 0.10s settle, then act on measured rear clearance!
      if (rearPeekActive && !rearPeekStartedThisTick) {
        if (!inDrivingContext || isRealMenuNow || obs.s1 !== "in_vehicle" || k3EngineOffAlign) {
          rearPeekActive = false;
          rearPeekElapsedSec = 0;
          rearPeekSettleLeftSec = 0;
          rearPeekMeasuredClearM = null;
        } else if (rearPeekSettleLeftSec > 0) {
          // 0.10s release settle so GTA's camera flips back forward before rolling
          act.lx = 0.0;
          act.r2 = 0.0;
          act.l2 = 0.0;
          act.buttons = [];
          activeTag = makeTag("rear_look_r3_settle", toggles, true);
          emergencyShieldActive = true;
          rearPeekSettleLeftSec = Math.max(0, rearPeekSettleLeftSec - dt);
          if (rearPeekSettleLeftSec <= 0) {
            rearPeekActive = false;
            rearPeekFinishedThisTick = true;
            rearPeekElapsedSec = 0;
            rearPeekCooldownSec = 2.5;
            const fwdBevAfterPeek = readObsBev(obs);
            const fwdBfcAfter = (fwdBevAfterPeek && fwdBevAfterPeek.bestFwdClearM !== undefined && fwdBevAfterPeek.bestFwdClearM !== null && Number.isFinite(Number(fwdBevAfterPeek.bestFwdClearM)))
              ? Number(fwdBevAfterPeek.bestFwdClearM) : 0.0;
            const fwdSteerAfter = (fwdBevAfterPeek && fwdBevAfterPeek.bestArcSteer !== undefined && fwdBevAfterPeek.bestArcSteer !== null && Number.isFinite(Number(fwdBevAfterPeek.bestArcSteer)))
              ? Number(fwdBevAfterPeek.bestArcSteer) : 0.0;
            const effFwdBfc = Math.max(fwdBfcAfter, rearPeekSavedFwdBfc);
            const effFwdSteer = (fwdBfcAfter >= 2.50 && Math.abs(fwdSteerAfter) >= 0.20) ? fwdSteerAfter : rearPeekSavedFwdSteer;
            const avgLeftRear = rearPeekSampleCount > 0 ? (rearPeekLeftSum / rearPeekSampleCount) : 0.0;
            const avgRightRear = rearPeekSampleCount > 0 ? (rearPeekRightSum / rearPeekSampleCount) : 0.0;
            const peekPlan = planReverseFromRearPeek({
              measuredClearM: rearPeekMinClearM,
              measuredFs: rearPeekMaxFs,
              avgLeftM: avgLeftRear,
              avgRightM: avgRightRear,
              sampleCount: rearPeekSampleCount,
              pendingRevSteer: rearPeekPendingRevSteer,
              pendingRevDur: rearPeekPendingRevDur,
              forwardBfc: effFwdBfc,
              forwardBestArcSteer: effFwdSteer,
            });
            rearPeekMeasuredClearM = peekPlan.measuredClearM;
            if (peekPlan.action === "flank_pullout") {
              egoUnstuckLeftSec = 0;
              egoUnstuckElapsedSec = 0;
              egoUnstuckCooldownSec = egoUnstuckCooldownCfg;
              unstuckPulloutSteer = peekPlan.pulloutSteer;
              unstuckPulloutR2 = peekPlan.pulloutR2;
              unstuckPulloutLeftSec = peekPlan.pulloutDur;
            } else {
              egoUnstuckSteer = peekPlan.revSteer;
              egoUnstuckRevL2 = peekPlan.revL2Cap;
              egoRevRearStallSec = 0;
              egoRevStartCrashPeak1s = readAudioPeakVal(obs, "crashImpactPeak1s");
              egoRevStartScrapePeak1s = readAudioPeakVal(obs, "scrapePeak1s");
              egoUnstuckElapsedSec = 0;
              egoUnstuckLeftSec = peekPlan.revDur;
            }
          }
        } else {
          // Continuous R3 hold (`0.0s .. 0.45s`), sampling live rear BEV/depth during `0.15s .. 0.45s`
          if (rearPeekElapsedSec >= 0.15) {
            const pkBev = readObsBev(obs);
            const pkD9 = (Array.isArray(obs.corridorDepth9) && obs.corridorDepth9.length >= 9) ? obs.corridorDepth9 : null;
            let sampleClearM = null;
            if (pkBev) {
              const hasBfcP = pkBev.bestFwdClearM !== undefined && pkBev.bestFwdClearM !== null && Number.isFinite(Number(pkBev.bestFwdClearM));
              const hasCmdP = pkBev.cmdArcClearM !== undefined && pkBev.cmdArcClearM !== null && Number.isFinite(Number(pkBev.cmdArcClearM));
              if (hasBfcP && hasCmdP) sampleClearM = Math.min(Number(pkBev.bestFwdClearM), Number(pkBev.cmdArcClearM));
              else if (hasBfcP) sampleClearM = Number(pkBev.bestFwdClearM);
              else if (hasCmdP) sampleClearM = Number(pkBev.cmdArcClearM);
              if (pkBev.frontStaticMax !== undefined && pkBev.frontStaticMax !== null && Number.isFinite(Number(pkBev.frontStaticMax))) {
                rearPeekMaxFs = Math.max(rearPeekMaxFs, Number(pkBev.frontStaticMax));
              }
            }
            if (sampleClearM === null && pkD9) {
              sampleClearM = clamp(Number(pkD9[4]) || 0.5, 0.0, 1.0) * 10.0;
            }
            if (sampleClearM !== null) {
              rearPeekMinClearM = Math.min(rearPeekMinClearM, sampleClearM);
              const lVal = (pkBev && pkBev.leftClearM !== undefined && pkBev.leftClearM !== null && Number.isFinite(Number(pkBev.leftClearM)))
                ? Number(pkBev.leftClearM)
                : (pkD9 ? ((Number(pkD9[1]) + Number(pkD9[2])) * 5.0) : sampleClearM);
              const rVal = (pkBev && pkBev.rightClearM !== undefined && pkBev.rightClearM !== null && Number.isFinite(Number(pkBev.rightClearM)))
                ? Number(pkBev.rightClearM)
                : (pkD9 ? ((Number(pkD9[6]) + Number(pkD9[7])) * 5.0) : sampleClearM);
              rearPeekLeftSum += lVal;
              rearPeekRightSum += rVal;
              rearPeekSampleCount++;
            }
          }
          act.lx = 0.0;
          act.r2 = 0.0;
          act.l2 = 0.0;
          act.buttons = ["r3"];
          activeTag = makeTag("rear_look_r3_peek", toggles, true);
          emergencyShieldActive = true;
          rearPeekElapsedSec += dt;
          if ((rearPeekElapsedSec + 1e-6) >= 0.45) {
            rearPeekSettleLeftSec = 0.10;
          }
        }
      }

      if (egoUnstuckLeftSec <= 0) {
        egoStartedRevOnAsphalt = false;
        egoCleanFwdWindowSec = 0;
      }

      if (egoUnstuckLeftSec > 0 && !rearPeekActive && !rearPeekFinishedThisTick) {
        if (!inDrivingContext) {
          egoUnstuckLeftSec = 0;
          egoUnstuckElapsedSec = 0;
          egoRevBlockedSec = 0;
          egoRevRearStallSec = 0;
          rearPeekMeasuredClearM = null;
          egoRevMovedOnce = false;
          unstuckPulloutLeftSec = 0;
          egoStuckTimer = 0;
          fastCrashStuckSec = 0;
          openRoadDeadStopSec = 0;
          wallWedgeTimer = 0;
          hoodBlockedPinSec = 0;
          trafficImmuneNosePinSec = 0;
        } else if (!activeTag || activeIsOverridableForReverse) {
          const egoRevBev = readObsBev(obs);
          const egoRevBevLive = Boolean(egoRevBev && egoRevBev.bev3dVoxelActive === true);
          const egoHasRevC = Boolean(egoRevBev && egoRevBev.bestRevClearM !== undefined && egoRevBev.bestRevClearM !== null && Number.isFinite(Number(egoRevBev.bestRevClearM)));
          let egoMinRevClearM = egoHasRevC ? Number(egoRevBev.bestRevClearM) : 99.0;
          if (egoRevBev && Array.isArray(egoRevBev.revArcClearM) && egoRevBev.revArcClearM.length >= 3) {
            for (let eri = 0; eri < egoRevBev.revArcClearM.length; eri++) {
              const erv = Number(egoRevBev.revArcClearM[eri]);
              if (Number.isFinite(erv) && erv < egoMinRevClearM) egoMinRevClearM = erv;
            }
          }
          if (rearPeekMeasuredClearM !== null && Number.isFinite(Number(rearPeekMeasuredClearM))) {
            egoMinRevClearM = Math.min(egoMinRevClearM, Number(rearPeekMeasuredClearM));
          }
          const hasRfRevEgo = obs.roadFrac !== undefined && obs.roadFrac !== null && Number.isFinite(Number(obs.roadFrac));
          const rfRevEgo = hasRfRevEgo ? Number(obs.roadFrac) : 0.35;
          const egoRevCmdC = (egoRevBev && egoRevBev.cmdArcClearM !== undefined && egoRevBev.cmdArcClearM !== null && Number.isFinite(Number(egoRevBev.cmdArcClearM))) ? Number(egoRevBev.cmdArcClearM) : 99.0;
          const egoRevBfc = (egoRevBev && egoRevBev.bestFwdClearM !== undefined && egoRevBev.bestFwdClearM !== null && Number.isFinite(Number(egoRevBev.bestFwdClearM))) ? Number(egoRevBev.bestFwdClearM) : 0.0;
          const egoRevIndoors = Boolean(latticeMpcState && latticeMpcState.indoorGarageActive === true);
          const egoFrontHardBlkWithRearOpen = Boolean(
            egoRevBevLive &&
            egoRevBev.cmdArcBlocked === true &&
            egoRevBfc < 2.5 &&
            egoMinRevClearM >= 2.5
          );
          const offAsphaltRevCut = Boolean(
            egoRevBevLive &&
            !egoRevIndoors &&
            !egoFrontHardBlkWithRearOpen &&
            hasRfRevEgo &&
            rfRevEgo < 0.14 && (
              (egoRevBev.cmdArcBlocked !== true && egoRevBfc >= 4.0) ||
              egoRevCmdC >= 4.0 ||
              egoStartedRevOnAsphalt === true
            )
          );
          const rearTooClose2mCut = Boolean(egoRevBevLive && !egoRevIndoors && egoMinRevClearM < 2.0);
          const revWindowCapCut = Boolean(egoRevBevLive && ((egoRevWindowCumSec + 1e-6) >= 4.15 || (!egoRevIndoors && ((egoUnstuckElapsedSec + 1e-6) >= 2.30 || (unifiedRevBurstSec + 1e-6) >= 2.30))));
          if (egoHasRevC && Number(egoRevBev.bestRevClearM) <= 0.75 && (!egoInfo.hasEgoField || egoInfo.egoSpeed < 0.08) && (!hasFlowRollTrack || flowRollTrack < 0.010)) {
            egoRevRearStallSec += dt;
          } else {
            egoRevRearStallSec = 0;
          }
          const egoRearCut = checkRearImpactReverseCut(obs, egoRevBev, egoUnstuckElapsedSec, egoRevRearStallSec, egoRevStartCrashPeak1s, egoRevStartScrapePeak1s);
          if (egoRearCut.cut || rearTooClose2mCut || offAsphaltRevCut || revWindowCapCut) {
            // v218 (#2096) + v225d (#2290): Instant reverse stop on rear impact, `<2.0m` rear obstacle,
            // off-asphalt grass embankment (`roadFrac < 0.14`), or 2.5s burst / 4.5s cumulative reverse cap!
            act.l2 = 0.0;
            act.r2 = 0.0;
            act.lx = 0.0;
            activeTag = makeTag("rev_rear_impact_cut", toggles, true);
            emergencyShieldActive = true;
            egoUnstuckLeftSec = 0;
            egoUnstuckElapsedSec = 0;
            egoRevBlockedSec = 0;
            egoRevRearStallSec = 0;
            rearPeekMeasuredClearM = null;
            egoRevMovedOnce = false;
            barricadeEscActive = false;
            egoUnstuckCooldownSec = egoUnstuckCooldownCfg;
            stuckThrottleSec = 0;
            wallWedgeTimer = 0;
            hoodBlockedPinSec = 0;
            trafficImmuneNosePinSec = 0;
            if (rearTooClose2mCut || offAsphaltRevCut || revWindowCapCut) {
              const openPullSign = egoThreePointOpenSign !== 0
                ? egoThreePointOpenSign
                : (detectBevOpenFlankExitSign(egoRevBev) || (egoUnstuckSteer >= 0 ? -1 : 1));
              unstuckPulloutSteer = clamp(openPullSign * 0.95, -0.95, 0.95);
              unstuckPulloutR2 = 0.35;
              unstuckPulloutLeftSec = 2.5;
              egoThreePointOpenSign = 0;
            }
          } else {
          const effStraightBackSec = guardrailActiveRevSteer ? 0.30 : (barricadeEscActive ? 0.35 : (rearPeekMeasuredClearM !== null ? 0.25 : STRAIGHT_BACK_SEC));
          const inStraightBackPhase = egoUnstuckElapsedSec < effStraightBackSec;
          const bevForRevL2 = (rearPeekMeasuredClearM !== null && (!egoHasRevC || rearPeekMeasuredClearM < Number(egoRevBev.bestRevClearM)))
            ? Object.assign({}, egoRevBev || {}, { bestRevClearM: rearPeekMeasuredClearM })
            : egoRevBev;
          act.l2 = computeControlledReverseL2(obs, bevForRevL2, egoUnstuckRevL2);
          act.r2 = 0;
          act.lx = inStraightBackPhase ? 0.0 : egoUnstuckSteer;
          activeTag = makeTag("ego_stuck_rev", toggles, true);
          emergencyShieldActive = true;
          egoUnstuckElapsedSec += dt;
          egoUnstuckLeftSec -= dt;
          globalThis.__FLIPPED_SAW_REV__ = true;
          const revRealDispNow = hasFlowRollTrack
            ? Boolean(flowRollTrack >= 0.012 || (hasMmRollTrack && mmRollTrack >= 4.0))
            : ((hasMmRollTrack && mmRollTrack >= 0.4) || (!hasMmRollTrack && egoInfo.egoSpeed >= 0.12));
          if (revRealDispNow) {
            cycleHadDisplacement = true;
          }
          // Pit Stop 17 (c07_sheet.jpg): Rear-Bumper Wall Early-Cut into 3-Point Pullout!
          // Once reverse has actually rolled backward (`egoRevMovedOnce`), if rear bumper hits a back wall
          // (`motion < 0.35 && egoSpeed < 0.08` for >= 0.70s) while front is clear (`uC >= 0.30`), cut early into pullout!
          if (motion >= 0.75 || egoInfo.egoSpeed >= 0.12) {
            egoRevMovedOnce = true;
            egoRevBlockedSec = 0;
          } else if (egoRevMovedOnce && !inStraightBackPhase && motion < 0.35 && egoInfo.egoSpeed < 0.08 && uC >= 0.30) {
            egoRevBlockedSec += dt;
          } else {
            egoRevBlockedSec = 0;
          }
          const rearWallHitCut = egoRevMovedOnce && (egoRevBlockedSec + 1e-6) >= 0.70;
          if (egoUnstuckLeftSec <= 0 || rearWallHitCut) {
            egoUnstuckLeftSec = 0;
            egoUnstuckElapsedSec = 0;
            egoRevBlockedSec = 0;
            egoRevRearStallSec = 0;
            rearPeekMeasuredClearM = null;
            egoRevMovedOnce = false;
            barricadeEscActive = false;
            egoUnstuckCooldownSec = egoUnstuckCooldownCfg;
            stuckThrottleSec = 0;
            wallWedgeTimer = 0;
            hoodBlockedPinSec = 0;
          trafficImmuneNosePinSec = 0;
            // Pit Stop 70 (#791 Epoch 70 c02 5m `DELGADO & SONS` garage doorway bump alignment):
            // When `destInMinimap` was true within the last 12s and we just backed off the wall beside the Pay 'n' Spray bay,
            // align `ego_unstuck_pullout` directly into the deepest open doorway sector (`corridorDepth9` max bin!) at gentle `r2 = 0.32`!
            const gpsPullConf = Number(obs.minimapGpsConf) || 0;
            const gpsPullNav = Number(obs.minimapNavSteer) || 0;
            const gpsPullSign = gpsPullNav >= 0 ? 1 : -1;
            const gpsSideClear = gpsPullSign > 0 ? uR : uL;
            if (sinceDestInMinimapSec <= 12.0 && Array.isArray(obs.corridorDepth9) && obs.corridorDepth9.length === 9) {
              const destBearBay = (obs.route && Number.isFinite(Number(obs.route.destBearing)))
                ? clamp(Number(obs.route.destBearing), -1.0, 1.0)
                : null;
              let bestBayIdx = 4;
              let bestBayScore = -1.0;
              for (let bi = 0; bi < 9; bi++) {
                const dv = Number(obs.corridorDepth9[bi]) || 0.0;
                const bBias = destBearBay !== null ? (0.12 * Math.max(0.0, 1.0 - Math.abs(C.CORRIDOR_X[bi] - destBearBay))) : 0.0;
                const sc = dv + bBias;
                if (sc > bestBayScore) { bestBayScore = sc; bestBayIdx = bi; }
              }
              unstuckPulloutSteer = clamp(C.CORRIDOR_X[bestBayIdx] * 0.92, -0.85, 0.85);
              unstuckPulloutR2 = 0.32;
              unstuckPulloutLeftSec = 1.45;
            } else if (sinceDestInMinimapSec > 12.0 && offRoadGuardrailStuckCount >= 2 && grTickState.isOffRoad) {
              // v155-pit182 (#1242/#1243 E182 c07): Arm 4.5s `pos:guardrail_escape_detour` steering AWAY from the
              // blocked highway guardrail down the open grass corridor until center asphalt (`r9[3..5]>=0.45`) opens!
              guardrailActiveRevSteer = false;
              guardrailEscapeLeftSec = 4.5;
              guardrailClearAsphaltSec = 0;
              unstuckPulloutLeftSec = 0;
            } else if (sinceDestInMinimapSec > 12.0 && offRoadGuardrailStuckCount === 1 && grTickState.isOffRoad) {
              // On 1st off-road guardrail stuck, pull AWAY from the blocked barrier side instead of back into `r9[6..8]`!
              guardrailActiveRevSteer = false;
              unstuckPulloutSteer = clamp(guardrailEscapeSign * 0.68, -0.85, 0.85);
              unstuckPulloutR2 = 0.52;
              unstuckPulloutLeftSec = rearWallHitCut ? 1.60 : 1.25;
            } else if (egoRevBevLive && egoThreePointOpenSign !== 0) {
              // FSM v225d (#2290 P0): Phase B mandatory >= 2.5s full-lock forward commitment TOWARD open lot exit!
              unstuckPulloutSteer = clamp(egoThreePointOpenSign * 0.95, -0.95, 0.95);
              unstuckPulloutR2 = 0.35;
              unstuckPulloutLeftSec = 2.5;
              egoThreePointOpenSign = 0;
            } else if (repeatStuckStreak <= 1 && gpsPullConf >= 0.45 && Math.abs(gpsPullNav) >= 0.25 && gpsSideClear >= 0.35) {
              unstuckPulloutSteer = clamp(gpsPullSign * 0.85, -0.85, 0.85);
              unstuckPulloutR2 = 0.55;
              unstuckPulloutLeftSec = rearWallHitCut ? 1.60 : 0.85;
            } else if (repeatStuckStreak >= 2 && Math.abs(lastPulloutSteerUsed) >= 0.25) {
              // v135-pit160 (#1119 E160 c02 40s curb-pin fix): On repeated consecutive stuck cycles, NEVER pull
              // back into the exact same GPS-pinned side 4x in a row — flip OPPOSITE `lastPulloutSteerUsed`!
              unstuckPulloutSteer = clamp((lastPulloutSteerUsed >= 0 ? -1 : 1) * 0.85, -0.85, 0.85);
              unstuckPulloutR2 = 0.55;
              unstuckPulloutLeftSec = rearWallHitCut ? 1.60 : 1.25;
            } else {
              unstuckPulloutSteer = clamp(-egoUnstuckSteer * 0.85, -0.85, 0.85);
              unstuckPulloutR2 = 0.55;
              unstuckPulloutLeftSec = rearWallHitCut ? 1.60 : (repeatStuckStreak >= 2 ? 1.25 : 0.85);
            }
          }
          }
        }
      } else if (unstuckPulloutLeftSec > 0 && !rearPeekActive && !rearPeekFinishedThisTick) {
        // v217 (#2088 E277 c09 f=3824..3868): Abort `ego_unstuck_pullout` immediately on live 3D-voxel BEV
        // hard blockage (`l5ContactLocked` or `cmdArcBlocked && cC <= 1.25 && bfc <= 1.75`, outside Pay 'n' Spray bay),
        // or redirect steering onto open `bestArcSteer` when `cC <= 2.0 && bfc >= 2.5` instead of ramming `r2=0.55` into walls!
        const bevPullNow = sinceDestInMinimapSec > 12.0 ? readObsBev(obs) : null;
        const bevPullCmdC = (bevPullNow && bevPullNow.cmdArcClearM !== undefined && bevPullNow.cmdArcClearM !== null && Number.isFinite(Number(bevPullNow.cmdArcClearM)))
          ? Number(bevPullNow.cmdArcClearM) : 99.0;
        const bevPullBfc = (bevPullNow && bevPullNow.bestFwdClearM !== undefined && bevPullNow.bestFwdClearM !== null && Number.isFinite(Number(bevPullNow.bestFwdClearM)))
          ? Number(bevPullNow.bestFwdClearM) : 99.0;
        const bevPullBlockedHard = Boolean(
          inDrivingContext &&
          bevPullNow && (
            bevPullNow.l5ContactLocked === true ||
            (bevPullNow.cmdArcBlocked === true && bevPullCmdC <= 1.25 && bevPullBfc <= 1.75)
          )
        );
        if (bevPullBlockedHard) {
          unstuckPulloutLeftSec = 0;
          act.r2 = 0.0;
          act.l2 = 0.0;
          activeTag = makeTag("bev_pre_impact_cutoff", toggles, true);
          emergencyShieldActive = true;
        } else if (!inDrivingContext || (uC < 0.24 && !(bevPullNow && bevPullBfc >= 2.50))) {
          unstuckPulloutLeftSec = 0;
          const pullAbortDeadStop = hasFlowRollTrack
            ? Boolean(
              flowRollTrack < 0.006 &&
              !inTrafficLeadWaitFlip &&
              (!hasMmRollTrack || mmRollTrack < 3.5) &&
              (!egoInfo.hasEgoField || egoInfo.egoSpeed < 0.20) &&
              !cycleHadDisplacement
            )
            : (hasMmRollTrack && mmRollTrack < 0.4 && !cycleHadDisplacement);
          if (pullAbortDeadStop) {
            globalThis.__FLIPPED_ROLL_CYCLE_COUNT__ = (Number(globalThis.__FLIPPED_ROLL_CYCLE_COUNT__) || 0) + 1;
            if (Number(globalThis.__FLIPPED_ROLL_CYCLE_COUNT__) >= 2 && !(sinceCloseBaySec <= 25.0 && !rawDestInNow && !wantedRetryNow)) {
              flippedRollPhase1LeftSec = 1.4;
              flippedRollPhase2LeftSec = 1.4;
              flippedRollPostCheckSec = 0.45;
              flippedOcrArmedRoll = false;
            }
          } else if (cycleHadDisplacement) {
            globalThis.__FLIPPED_ROLL_CYCLE_COUNT__ = 0;
          }
          cycleHadDisplacement = false;
        } else if (!activeTag) {
          if (bevPullNow && bevPullNow.cmdArcBlocked === true && bevPullCmdC <= 2.0 && bevPullBfc >= 2.5 &&
              bevPullNow.bestArcSteer !== undefined && bevPullNow.bestArcSteer !== null && Number.isFinite(Number(bevPullNow.bestArcSteer)) &&
              Math.abs(Number(bevPullNow.bestArcSteer)) >= 0.20) {
            unstuckPulloutSteer = clamp(Number(bevPullNow.bestArcSteer) * 0.85, -0.85, 0.85);
          }
          // FSM v225d..v225i (#2290/#2297/#2315/#2347 P1 #3): Under live 3D-voxel BEV, cut `r2=0` at `cC <= 2.25`
          // (or `cmdArcBlocked && cC <= 2.40`, or pinched 1-arc corner with >=6/7 arcs <= 1.5m & `cC <= 3.75m`!),
          // cap blocked `<5.5m` to `<= 0.28` (`0.20` if rolling `egoSpeed >= 0.16`), and `<= 0.35` open!
          let pulloutR2Out = unstuckPulloutR2;
          if (bevPullNow && bevPullNow.bev3dVoxelActive === true) {
            const pullArcs7 = Array.isArray(bevPullNow.fwdArcClearM) && bevPullNow.fwdArcClearM.length >= 7 ? bevPullNow.fwdArcClearM : null;
            const pinchedCornerPull = Boolean(
              pullArcs7 &&
              bevPullNow.cmdArcBlocked === true &&
              bevPullCmdC <= 3.75 &&
              pullArcs7.filter((v) => Number.isFinite(Number(v)) && Number(v) <= 1.5).length >= 6
            );
            if (bevPullCmdC <= 2.25 || (bevPullNow.cmdArcBlocked === true && bevPullCmdC <= 2.40) || pinchedCornerPull) pulloutR2Out = 0.0;
            else if (bevPullNow.cmdArcBlocked === true && bevPullCmdC < 5.5) {
              pulloutR2Out = Math.min(pulloutR2Out, (egoInfo.hasEgoField && egoInfo.egoSpeed >= 0.16) ? 0.20 : 0.28);
            } else {
              pulloutR2Out = Math.min(pulloutR2Out, 0.35);
            }
          }
          act.r2 = pulloutR2Out;
          act.l2 = 0;
          act.lx = unstuckPulloutSteer;
          activeTag = makeTag("ego_unstuck_pullout", toggles, true);
          const pullRealDispNow = hasFlowRollTrack
            ? Boolean(flowRollTrack >= 0.012 || (hasMmRollTrack && mmRollTrack >= 4.0))
            : ((hasMmRollTrack && mmRollTrack >= 0.4) || (!hasMmRollTrack && egoInfo.egoSpeed >= 0.12));
          if (pullRealDispNow) {
            cycleHadDisplacement = true;
          }
          unstuckPulloutLeftSec = Math.max(0, unstuckPulloutLeftSec - dt);
          if (unstuckPulloutLeftSec <= 0) {
            const pullEndDeadStop = hasFlowRollTrack
              ? Boolean(
                flowRollTrack < 0.006 &&
                !inTrafficLeadWaitFlip &&
                (!hasMmRollTrack || mmRollTrack < 3.5) &&
                (!egoInfo.hasEgoField || egoInfo.egoSpeed < 0.20) &&
                !cycleHadDisplacement
              )
              : (hasMmRollTrack && mmRollTrack < 0.4 && !cycleHadDisplacement);
            if (pullEndDeadStop) {
              globalThis.__FLIPPED_ROLL_CYCLE_COUNT__ = (Number(globalThis.__FLIPPED_ROLL_CYCLE_COUNT__) || 0) + 1;
              if (Number(globalThis.__FLIPPED_ROLL_CYCLE_COUNT__) >= 2 && !(sinceCloseBaySec <= 25.0 && !rawDestInNow && !wantedRetryNow)) {
                flippedRollPhase1LeftSec = 1.4;
                flippedRollPhase2LeftSec = 1.4;
                flippedRollPostCheckSec = 0.45;
                flippedOcrArmedRoll = false;
              }
            } else if (cycleHadDisplacement) {
              globalThis.__FLIPPED_ROLL_CYCLE_COUNT__ = 0;
            }
            cycleHadDisplacement = false;
          }
        }
      }

      // Active fallback bumper-unstuck 2-phase reverse maneuver (straight back 0.85s first, then turn!)
      if (unstuckCooldownSec > 0) {
        unstuckCooldownSec = Math.max(0, unstuckCooldownSec - dt);
      }
      if (unstuckLeftSec > 0) {
        if (!inDrivingContext) {
          unstuckLeftSec = 0;
          unstuckElapsedSec = 0;
          bumperRevRearStallSec = 0;
          stuckThrottleSec = 0;
          wallWedgeTimer = 0;
          hoodBlockedPinSec = 0;
          trafficImmuneNosePinSec = 0;
        } else if (!activeTag || activeIsOverridableForReverse) {
          const bumpRevBev = readObsBev(obs);
          const bumpHasRevC = Boolean(bumpRevBev && bumpRevBev.bestRevClearM !== undefined && bumpRevBev.bestRevClearM !== null && Number.isFinite(Number(bumpRevBev.bestRevClearM)));
          if (bumpHasRevC && Number(bumpRevBev.bestRevClearM) <= 0.75 && (!egoInfo.hasEgoField || egoInfo.egoSpeed < 0.08) && (!hasFlowRollTrack || flowRollTrack < 0.010)) {
            bumperRevRearStallSec += dt;
          } else {
            bumperRevRearStallSec = 0;
          }
          const bumpRearCut = checkRearImpactReverseCut(obs, bumpRevBev, unstuckElapsedSec, bumperRevRearStallSec, bumperRevStartCrashPeak1s, bumperRevStartScrapePeak1s);
          if (bumpRearCut.cut) {
            act.l2 = 0.0;
            act.r2 = 0.0;
            act.lx = 0.0;
            activeTag = makeTag("rev_rear_impact_cut", toggles, true);
            emergencyShieldActive = true;
            unstuckLeftSec = 0;
            unstuckElapsedSec = 0;
            bumperRevRearStallSec = 0;
            unstuckCooldownSec = bumperUnstuckCooldownSec;
            wallWedgeTimer = 0;
            hoodBlockedPinSec = 0;
            trafficImmuneNosePinSec = 0;
          } else {
          const inStraightPhaseFallback = unstuckElapsedSec < STRAIGHT_BACK_SEC;
          act.l2 = computeControlledReverseL2(obs, bumpRevBev, 0.44);
          act.r2 = 0;
          act.lx = inStraightPhaseFallback ? 0.0 : unstuckSteer;
          activeTag = makeTag("bumper_unstuck", toggles, true);
          emergencyShieldActive = true;
          unstuckElapsedSec += dt;
          unstuckLeftSec -= dt;
          if (unstuckLeftSec <= 0) {
            unstuckLeftSec = 0;
            unstuckElapsedSec = 0;
            bumperRevRearStallSec = 0;
            unstuckCooldownSec = bumperUnstuckCooldownSec;
            wallWedgeTimer = 0;
            hoodBlockedPinSec = 0;
          trafficImmuneNosePinSec = 0;
          }
          }
        }
      }

      const k3EngineOff = Boolean(ctx.flags && ctx.flags.k3NeedsHotwire && !obs.engineRunning);

      // v196 P1 (E227 c07@733..960 concrete quay water-cliff brake+reverse/inland guard, K6-clean, 0 r2+l2!):
      if (quayCliffCooldownSec > 0) {
        quayCliffCooldownSec = Math.max(0, quayCliffCooldownSec - dt);
      }
      {
        const mgQc = (obs.minimapGeo && typeof obs.minimapGeo === "object") ? obs.minimapGeo : null;
        const qcWA = mgQc ? (Number(mgQc.waterAhead) || 0.0) : 0.0;
        const qcWL = mgQc ? (Number(mgQc.waterLeft) || 0.0) : 0.0;
        const qcWR = mgQc ? (Number(mgQc.waterRight) || 0.0) : 0.0;
        const qcLc = mgQc ? (Number(mgQc.landConf) || 0.0) : 0.0;
        const qcRd = mgQc ? (Number(mgQc.roadAhead) || 0.0) : 1.0;
        const qcSirenAll3 = qcWA >= 0.85 && qcWL >= 0.85 && qcWR >= 0.85 && (Number(obs.waterFrac) || 0) < 0.08;
        let qcMaxR9 = Number(obs.roadFrac) || 0.0;
        if (Array.isArray(obs.corridorRoad9) && obs.corridorRoad9.length >= 9) {
          qcMaxR9 = 0.0;
          for (let qri = 0; qri < 9; qri++) {
            const qrv = Number(obs.corridorRoad9[qri]) || 0.0;
            if (qrv > qcMaxR9) qcMaxR9 = qrv;
          }
        }
        const qcRf = (obs.roadFrac !== undefined && obs.roadFrac !== null && Number.isFinite(Number(obs.roadFrac)))
          ? Number(obs.roadFrac) : 0.0;
        const qcNearBay = Boolean(
          (obs.route && obs.route.destInMinimap === true) ||
          (activeHudDistMilesOpt !== null && activeHudDistMilesOpt <= 0.08)
        );
        const quayCliffActiveNow = Boolean(
          inDrivingContext &&
          !isRealMenuNow &&
          obs.s1 === "in_vehicle" &&
          !k3EngineOff &&
          !qcNearBay &&
          mgQc &&
          !qcSirenAll3 &&
          qcLc >= 0.75 &&
          qcWA >= 0.60 &&
          qcRd <= 0.15 &&
          Math.max(qcWL, qcWR) >= 0.65 &&
          qcRf < 0.15 &&
          qcMaxR9 < 0.20
        );
        if (!inDrivingContext || isRealMenuNow || obs.s1 !== "in_vehicle" || k3EngineOff || qcNearBay) {
          quayCliffConfirmSec = 0;
          quayCliffRevLeftSec = 0;
          quayCliffTurnLeftSec = 0;
        } else {
          if (quayCliffActiveNow) {
            quayCliffConfirmSec += dt;
            if (quayCliffRevLeftSec <= 0 && quayCliffTurnLeftSec <= 0 && quayCliffCooldownSec <= 0 && (quayCliffConfirmSec + 1e-6) >= 0.14) {
              const qcLb = Number(mgQc.landBearing);
              if (Number.isFinite(qcLb) && Math.abs(qcLb) >= 0.15) {
                quayCliffInlandSign = qcLb >= 0 ? 1.0 : -1.0;
              } else {
                quayCliffInlandSign = qcWR >= qcWL ? -1.0 : 1.0;
              }
              quayCliffRevLeftSec = 1.40;
              quayCliffTurnLeftSec = 0.70;
              quayCliffConfirmSec = 0;
            }
          } else {
            quayCliffConfirmSec = Math.max(0, quayCliffConfirmSec - dt * 2.0);
          }

          if (!activeTag && quayCliffRevLeftSec > 0) {
            // Reverse with opposite steering lock (`-quayCliffInlandSign`) to swing car nose INLAND away from quay water!
            act.r2 = 0.0;
            act.l2 = 0.90;
            act.lx = clamp(-quayCliffInlandSign * 0.78, -0.85, 0.85);
            act.buttons = [];
            activeTag = makeTag("quay_water_cliff_brake_rev", toggles, true);
            emergencyShieldActive = true;
            quayCliffRevLeftSec = Math.max(0, quayCliffRevLeftSec - dt);
            if (qcWA < 0.25 && qcRd >= 0.35 && quayCliffRevLeftSec <= 0.75) {
              quayCliffRevLeftSec = 0;
            } else if (quayCliffRevLeftSec <= 0 && qcLc >= 0.60 && qcWA >= 0.55 && !qcSirenAll3) {
              // Water still directly ahead — keep reversing rather than driving into the bay!
              quayCliffRevLeftSec = 0.60;
            }
          } else if (!activeTag && quayCliffTurnLeftSec > 0) {
            if (qcLc >= 0.60 && qcWA >= 0.45 && !qcSirenAll3) {
              // Abort forward pull-away immediately if water re-enters nose cone
              quayCliffRevLeftSec = 0.90;
              act.r2 = 0.0;
              act.l2 = 0.90;
              act.lx = clamp(-quayCliffInlandSign * 0.78, -0.85, 0.85);
              act.buttons = [];
              activeTag = makeTag("quay_water_cliff_brake_rev", toggles, true);
              emergencyShieldActive = true;
            } else {
              act.r2 = 0.36;
              act.l2 = 0.0;
              act.lx = clamp(quayCliffInlandSign * 0.85, -0.85, 0.85);
              act.buttons = [];
              activeTag = makeTag("quay_water_cliff_brake_rev", toggles, true);
              emergencyShieldActive = true;
              quayCliffTurnLeftSec = Math.max(0, quayCliffTurnLeftSec - dt);
              if (quayCliffTurnLeftSec <= 0) {
                quayCliffCooldownSec = 2.0;
              }
            }
          }
        }
      }

      // v155-pit182 (#1242/#1243 E182 c07 89s grassy highway embankment guardrail pin cure!):
      // After >=2nd off-road guardrail reverse, drive 4.5s (`pos:guardrail_escape_detour`) along the open grass depth
      // corridor biased toward `guardrailEscapeSign` (suppressing `gps_uturn_turn`, `minimapNavSteer`, and side-edge
      // across-barrier `r9` pull!) until genuine center asphalt (`max(r9[3..5]) >= 0.45`) re-opens!
      if (guardrailEscapeLeftSec > 0) {
        // v156-pit183 (#1248/#1250 nit): Cancel `guardrail_escape_detour` on real riverside waterfront cliff
        // (`landConf >= 0.35 && waterAhead >= 0.35`) while staying immune to 1★ blue siren flash saturation (`wA>=0.95, wL>=0.95, wR>=0.90`)!
        const mgGr = (obs.minimapGeo && typeof obs.minimapGeo === "object") ? obs.minimapGeo : null;
        const grRealWaterCliff = Boolean(
          mgGr &&
          Number(mgGr.landConf) >= 0.35 &&
          Number(mgGr.waterAhead) >= 0.35 &&
          !(Number(mgGr.waterAhead) >= 0.95 && Number(mgGr.waterLeft) >= 0.95 && Number(mgGr.waterRight) >= 0.90)
        );
        const bevGrNow = readObsBev(obs);
        const bevGrCmdC = (bevGrNow && bevGrNow.cmdArcClearM !== undefined && bevGrNow.cmdArcClearM !== null && Number.isFinite(Number(bevGrNow.cmdArcClearM)))
          ? Number(bevGrNow.cmdArcClearM) : 99.0;
        const bevGrBfc = (bevGrNow && bevGrNow.bestFwdClearM !== undefined && bevGrNow.bestFwdClearM !== null && Number.isFinite(Number(bevGrNow.bestFwdClearM)))
          ? Number(bevGrNow.bestFwdClearM) : 99.0;
        const bevGrFs = (bevGrNow && bevGrNow.frontStaticMax !== undefined && bevGrNow.frontStaticMax !== null && Number.isFinite(Number(bevGrNow.frontStaticMax)))
          ? Number(bevGrNow.frontStaticMax) : 0.0;
        const bevGrBlockedHard = Boolean(
          bevGrNow && (
            (bevGrNow.l5ContactLocked === true && (bevGrFs >= 0.45 || bevGrBfc <= 1.75)) ||
            (bevGrNow.cmdArcBlocked === true && bevGrCmdC <= 1.25 && bevGrBfc <= 1.75 && bevGrFs >= 0.45)
          )
        );
        if (!inDrivingContext || isRealMenuNow || obs.s1 === "map" || obs.s1 === "in_water" || k3EngineOff || sinceDestInMinimapSec <= 12.0 || uC < 0.24 || grRealWaterCliff || bevGrBlockedHard) {
          guardrailEscapeLeftSec = 0;
          guardrailClearAsphaltSec = 0;
        } else if (!activeTag) {
          if (grTickState.centerRoadMax >= 0.45 && uC >= 0.50) {
            guardrailClearAsphaltSec += dt;
          } else {
            guardrailClearAsphaltSec = 0;
          }
          if (guardrailClearAsphaltSec >= 0.35) {
            guardrailEscapeLeftSec = 0;
            guardrailClearAsphaltSec = 0;
            offRoadGuardrailStuckCount = 0;
          } else {
            let depthBiasSteer = guardrailEscapeSign * 0.55;
            if (Array.isArray(obs.corridorDepth9) && obs.corridorDepth9.length === 9) {
              let bestGrIdx = guardrailEscapeSign >= 0 ? 6 : 2;
              let bestGrScore = -1.0;
              for (let bi = 0; bi < 9; bi++) {
                const bx = C.CORRIDOR_X[bi];
                // Never steer back toward the blocked guardrail side (`bx * guardrailEscapeSign < -0.25`)
                if (bx * guardrailEscapeSign < -0.25) continue;
                const dv = Number(obs.corridorDepth9[bi]) || 0.0;
                const sideBonus = (bx * guardrailEscapeSign >= 0) ? 0.14 : 0.0;
                const sc = dv + sideBonus;
                if (sc > bestGrScore) { bestGrScore = sc; bestGrIdx = bi; }
              }
              depthBiasSteer = clamp(0.45 * guardrailEscapeSign + 0.55 * C.CORRIDOR_X[bestGrIdx], -0.80, 0.80);
            }
            const rawGrLx = clamp(depthBiasSteer, -0.80, 0.80);
            act.lx = (steerDynState && typeof C.applySteeringDynamics === "function")
              ? C.applySteeringDynamics(steerDynState, rawGrLx, egoInfo.egoSpeed, dt, {
                isHoming: false,
                emergency: false,
                intentionalSharpTurn: Math.abs(rawGrLx) >= 0.50,
                maxSteer: 0.80,
              })
              : rawGrLx;
            act.r2 = 0.46;
            act.l2 = 0.0;
            act.buttons = [];
            activeTag = makeTag("guardrail_escape_detour", toggles, true);
            gpsUturnStreakSec = 0;
            gpsUturnLeftSec = 0;
            gpsUturnRevLeftSec = 0;
            guardrailEscapeLeftSec = Math.max(0, guardrailEscapeLeftSec - dt);
          }
        }
      }

      // Pit Stop 12 (#490): Native 60Hz Swift Mint-Cyan GPS Wrong-Way 3-Point U-Turn (`obs.gpsUturnNeeded`)
      // When the Pay 'n' Spray Mint-Cyan route exits strictly BEHIND the car for >= 2.0s (clear ahead uC >= 0.40, 12s cooldown),
      // execute a crisp 3-Point U-Turn (`pos:gps_uturn_turn` slow r2=0.38 + full lock ±0.95 for 2.2s, with automatic
      // narrow-road 1.2s opposite-lock `pos:gps_uturn_rev` if curb uC < 0.28 approaches mid-turn!).
      if (gpsUturnCooldownSec > 0) {
        gpsUturnCooldownSec = Math.max(0, gpsUturnCooldownSec - dt);
      }
      if (!inDrivingContext || k3EngineOff) {
        gpsUturnStreakSec = 0;
        gpsUturnLeftSec = 0;
        gpsUturnRevLeftSec = 0;
      } else if (!activeTag) {
        if (gpsUturnRevLeftSec > 0) {
          act.l2 = computeControlledReverseL2(obs, readObsBev(obs), 0.44);
          act.r2 = 0;
          act.lx = clamp(-gpsUturnDir * 0.95, -0.95, 0.95);
          activeTag = makeTag("gps_uturn_rev", toggles, true);
          emergencyShieldActive = true;
          gpsUturnRevLeftSec = Math.max(0, gpsUturnRevLeftSec - dt);
          if (!obs.gpsUturnNeeded && gpsUturnRevLeftSec <= 0.30) {
            gpsUturnRevLeftSec = 0;
            gpsUturnLeftSec = 0;
            gpsUturnCooldownSec = 8.0;
          }
        } else if (gpsUturnLeftSec > 0) {
          if (!obs.gpsUturnNeeded && gpsUturnLeftSec < 1.65) {
            gpsUturnLeftSec = 0;
            gpsUturnCooldownSec = 8.0;
          } else if (uC < 0.28) {
            gpsUturnRevLeftSec = 1.2;
            const inBayUturnCanopy = Boolean(
              (obs.route && obs.route.destInMinimap === true) ||
              (activeHudDistMilesOpt !== null && activeHudDistMilesOpt <= 0.08) ||
              sinceCloseBaySec <= 25.0
            );
            if (!wantedActiveThisTick && sinceWantedSec > 4.0 && !inBayUturnCanopy) {
              canopyOpt.trapCycles = (Number(canopyOpt.trapCycles) || 0) + 1;
            }
            act.l2 = computeControlledReverseL2(obs, readObsBev(obs), 0.44);
            act.r2 = 0;
            act.lx = clamp(-gpsUturnDir * 0.95, -0.95, 0.95);
            activeTag = makeTag("gps_uturn_rev", toggles, true);
            emergencyShieldActive = true;
          } else {
            // FSM v225k (#2368 P1 #3 — E295 c08 5f gps_uturn_turn blk55 @ r2=0.380 cure):
            // Cap full-lock U-turn throttle at `0.34 <= 0.35` whenever live BEV is present so 60Hz arc-flicker never leaks `blk55`!
            const uturnBaseR2Cont = readObsBev(obs) ? 0.34 : 0.38;
            act.r2 = (egoInfo.egoSpeed > 0.38 && C.canBrakeForward(obs)) ? 0.0 : uturnBaseR2Cont;
            act.l2 = (egoInfo.egoSpeed > 0.42 && C.canBrakeForward(obs)) ? 0.35 : 0.0;
            const rawUturnLx = clamp(gpsUturnDir * 0.95, -0.95, 0.95);
            act.lx = (steerDynState && typeof C.applySteeringDynamics === "function")
              ? C.applySteeringDynamics(steerDynState, rawUturnLx, egoInfo.egoSpeed, dt, {
                isHoming: false,
                emergency: true,
                intentionalSharpTurn: true,
                mode: "uturn",
                maxSteer: 0.95,
              })
              : rawUturnLx;
            activeTag = makeTag("gps_uturn_turn", toggles, true);
            gpsUturnLeftSec = Math.max(0, gpsUturnLeftSec - dt);
            if (gpsUturnLeftSec <= 0) {
              gpsUturnCooldownSec = 12.0;
            }
          }
        } else {
          const uturnWantedNow = Boolean(obs.gpsUturnNeeded) && (Number(obs.minimapGpsConf) || 0) >= 0.35;
          if (uturnWantedNow && gpsUturnCooldownSec <= 0) {
            gpsUturnStreakSec += dt;
            if ((gpsUturnStreakSec + 1e-6) >= 2.0 && uC >= 0.40 && toggles.oodCaution !== false) {
              if (Math.abs(uR - uL) >= 0.20) {
                gpsUturnDir = uR > uL ? 1 : -1;
              } else {
                gpsUturnDir = (Number(obs.minimapNavSteer) || 0) >= 0 ? 1 : -1;
              }
              gpsUturnStreakSec = 0;
              gpsUturnLeftSec = Math.max(0, 2.2 - dt);
              const uturnBaseR2Init = readObsBev(obs) ? 0.34 : 0.38;
              act.r2 = (egoInfo.egoSpeed > 0.38) ? 0.0 : uturnBaseR2Init;
              act.l2 = (egoInfo.egoSpeed > 0.42) ? 0.35 : 0.0;
              const rawUturnInitLx = clamp(gpsUturnDir * 0.95, -0.95, 0.95);
              act.lx = (steerDynState && typeof C.applySteeringDynamics === "function")
                ? C.applySteeringDynamics(steerDynState, rawUturnInitLx, egoInfo.egoSpeed, dt, {
                  isHoming: false,
                  emergency: true,
                  intentionalSharpTurn: true,
                  mode: "uturn",
                  maxSteer: 0.95,
                })
                : rawUturnInitLx;
              activeTag = makeTag("gps_uturn_turn", toggles, true);
            }
          } else {
            gpsUturnStreakSec = Math.max(0, gpsUturnStreakSec - dt * 2.0);
          }
        }
      }

      // Pit Stop 87 (#850 v88-pit87 — Stage-5.5.2 Real-Minimap Calibration!):
      // Ground-truth Stage-5.5.2 distances: `193->123 ft` = `0.77..0.91`, `65 ft` = `0.475`, `36 ft` (open bay!) = `0.491`!
      // 1) Active `pos:final_garage_homing` widened to `destInMinimap && destDistNorm <= 0.62` (`0.68*destBearing + 0.32*openDoorwayDepthBias`).
      // 2) Coast after losing `destInMinimap`: `2.0s` (`r2=0.30`) when `lastDestDistNorm <= 0.55` (crossed into lot/doorway),
      //    capped at `1.2s` if `lastDestDistNorm > 0.55`, and cut immediately if front obstacle `D[4] < 0.22`!
      const routeHoming = (obs.route && typeof obs.route === "object") ? obs.route : null;
      const liveDestInH = Boolean(routeHoming && routeHoming.destInMinimap === true && !personalCarSpoofingDestNow);
      const liveDestDistH = (routeHoming && Number.isFinite(Number(routeHoming.destDistNorm)))
        ? Number(routeHoming.destDistNorm)
        : 1.0;
      const d4FrontH = (Array.isArray(obs.corridorDepth9) && obs.corridorDepth9.length === 9 && Number.isFinite(Number(obs.corridorDepth9[4])))
        ? Number(obs.corridorDepth9[4])
        : uC;
      const maxHomingCoastSec = lastDestDistNorm <= 0.55 ? 2.15 : 1.2;
      const homingCoastingNow = Boolean(
        !liveDestInH &&
        !ocrFarFromShopNow &&
        !personalCarSpoofingDestNow &&
        destHomingCoastArmed &&
        sinceDestInMinimapSec <= maxHomingCoastSec &&
        (Number(obs.minimapGpsConf) || 0) < 0.15 &&
        lastDestDistNorm <= 0.62 &&
        d4FrontH >= 0.22
      );
      // v201 P0 (E235 c07 80-95ft Pay 'n' Spray forecourt bay homing continuity + 1.2s lateral-offset reverse):
      // Inside the forecourt (`activeHudDistMilesOpt <= 0.018` / `<= 95 ft` OR `sinceCloseBaySec <= 25s && lastDestDistNorm <= 0.25`)
      // when `gpsConf < 0.25` at `0★`, stay in `pos:final_garage_homing` steering toward the deepest open bay gap
      // (NEVER fall back to straight `corridor_sf_drive` or `neural_passthrough`!), and if optical flow stays zero
      // (`flowMagMean < 0.012`) for `>= 2.0s` without entering `sell_car_menu`, fire crisp `1.2s` lateral-offset
      // reverse (`l2=0.55, r2=0.0, |lx|=0.45`) swinging nose ~15° toward the bay + `1.8s` gentle re-approach!
      const gpsConfForeH = Number(obs.minimapGpsConf) || 0.0;
      const hudInForecourtNow = Boolean(
        activeHudDistMilesOpt !== null &&
        activeHudDistMilesOpt > 0.0 &&
        activeHudDistMilesOpt <= 0.018
      );
      const forecourtBayHomingNow = Boolean(
        !liveDestInH &&
        !ocrFarFromShopNow &&
        !personalCarSpoofingDestNow &&
        !wantedRetryNow &&
        gpsConfForeH < 0.25 &&
        d4FrontH >= 0.22 && (
          hudInForecourtNow ||
          (sinceCloseBaySec <= 25.0 && lastDestDistNorm <= 0.25)
        )
      );
      // Pit Stop 98 (#896 E98 c06 Shaded Courtyard s1="on_foot" Homing Continuity!):
      // Fire `pos:final_garage_homing` cleanly regardless of shaded-courtyard `s1="on_foot"` flicker whenever
      // `destInMinimap && destDistNorm <= 0.62` (or `forecourtBayHomingNow`) and we are in a vehicle!
      const inCourtyardVehicleNow = Boolean(
        inDrivingContext ||
        (notMenuOrMap && obs.s1 !== "in_water" && ((liveDestInH && liveDestDistH <= 0.62 && destCloseSustainedNow) || forecourtBayHomingNow) &&
          (causalVehicleLatched || everInVehicle || vehicleConfirmedDriven || Boolean(obs.engineRunning) || Boolean(obs.traffic && obs.traffic.egoCarVisible === true)))
      );
      const inCloseBayArrowOverlapWindow = Boolean(
        !activeTag &&
        !allDrivingOff &&
        !k3EngineOff &&
        !wantedRetryNow &&
        !ocrFarFromShopNow &&
        !personalCarSpoofingDestNow &&
        notMenuOrMap && obs.s1 !== "in_water" &&
        (sinceCloseBaySec <= 25.0 || hudInForecourtNow) &&
        (inDrivingContext || causalVehicleLatched || everInVehicle || vehicleConfirmedDriven || Boolean(obs.engineRunning) || Boolean(obs.traffic && obs.traffic.egoCarVisible === true))
      );
      if (inCloseBayArrowOverlapWindow && !liveDestInH) {
        egoStuckTimer = 0;
        wallWedgeTimer = 0;
        hoodBlockedPinSec = 0;
        trafficImmuneNosePinSec = 0;
        burnoutPinSec = 0;
        stuckThrottleSec = 0;
        const hasMmCb = obs.minimapDiff !== undefined && obs.minimapDiff !== null && Number.isFinite(Number(obs.minimapDiff));
        const hasRawDiffCb = obs.rawFrameDiff !== undefined && obs.rawFrameDiff !== null && Number.isFinite(Number(obs.rawFrameDiff));
        const rawDiffCb = hasRawDiffCb ? Number(obs.rawFrameDiff) : 0;
        const hasFlowCb = obs.flowMagMean !== undefined && obs.flowMagMean !== null && Number.isFinite(Number(obs.flowMagMean));
        const flowMagCb = hasFlowCb ? Number(obs.flowMagMean) : 99.0;
        // v167-pit195 (#1338 E195 c06): Passing street traffic can inflate V3.3 `egoSpeed` (`0.18..0.28`) while
        // bumper-pinned (`mm < 0.65, motion < 1.0, rawFrameDiff < 0.8`)! Trust minimap/frame-diff truth too!
        const mmFrozenCloseBay = Boolean(
          hasMmCb &&
          Number(obs.minimapDiff) < 0.65 &&
          motion < 1.0 &&
          (!hasRawDiffCb || rawDiffCb < 0.8)
        );
        const stalledCloseBayNow = egoInfo.hasEgoField
          ? (egoInfo.egoSpeed < 0.08 || mmFrozenCloseBay)
          : (hasMmCb && Number(obs.minimapDiff) < 1.5);
        if (stalledCloseBayNow) {
          closeBayStallSec += dt;
        } else {
          closeBayStallSec = 0;
        }
        if (gpsConfForeH < 0.25 && hasFlowCb && flowMagCb < 0.012) {
          forecourtZeroDispSec += dt;
        } else {
          forecourtZeroDispSec = 0;
        }
        if ((closeBayStallSec + 1e-6) >= 1.0) {
          closeBayOffsetActiveAttempt = closeBayOffsetAttempts;
          closeBayOffsetAttempts++;
          closeBayStallSec = 0;
          forecourtZeroDispSec = 0;
          garageHomingStuckSec = 0;
          egoStuckTimer = 0;
          fastCrashStuckSec = 0;
          openRoadDeadStopSec = 0;
          wallWedgeTimer = 0;
          unstuckCount++;
          stuckReversesInSlice++;
          const isEvenInit = (closeBayOffsetActiveAttempt % 2) === 0;
          const liveBearOffInit = (liveDestInH && routeHoming && Number.isFinite(Number(routeHoming.destBearing)))
            ? clamp(Number(routeHoming.destBearing), -1.0, 1.0)
            : null;
          // v209 Fix 1C (#1981/#1982 E261 c10 f=1002/f=1714, c11 f=3068 & E259 c07):
          // When live `destInMinimap` shows which side the bay is on (`|liveBear| >= 0.06`), OR when asymmetric
          // street-beside-bay depth confirms a known prior approach bearing (`|lastSignificantDestBearing| >= 0.12`),
          // steer tail OPPOSITE the bay (`lx = -bayDir * 0.65` -> nose INTO the open bay!) on attempts 0 & 1!
          // Preserves Pit Stop 106 blind alternating (`-0.65 / +0.65`) when `!liveDestInH` & symmetric bay!
          const d9Off = (Array.isArray(obs.corridorDepth9) && obs.corridorDepth9.length === 9) ? obs.corridorDepth9 : null;
          const asymOpenStreetBay = Boolean(
            d9Off &&
            Math.abs(lastSignificantDestBearing) >= 0.12 && (
              (lastSignificantDestBearing < 0 && Math.max(Number(d9Off[6]) || 0, Number(d9Off[7]) || 0, Number(d9Off[8]) || 0) >= 0.78 && ((Number(d9Off[7]) || 0) - (Number(d9Off[1]) || 0)) >= 0.22) ||
              (lastSignificantDestBearing > 0 && Math.max(Number(d9Off[0]) || 0, Number(d9Off[1]) || 0, Number(d9Off[2]) || 0) >= 0.78 && ((Number(d9Off[1]) || 0) - (Number(d9Off[7]) || 0)) >= 0.22)
            )
          );
          const knownBayBearInit = (liveBearOffInit !== null && Math.abs(liveBearOffInit) >= 0.06)
            ? liveBearOffInit
            : (asymOpenStreetBay ? lastSignificantDestBearing : null);
          closeBayOffsetPhase1L2 = 0.48;
          if (knownBayBearInit !== null && closeBayOffsetActiveAttempt < 2) {
            const bayDirInit = knownBayBearInit >= 0 ? 1.0 : -1.0;
            closeBayOffsetPhase1Lx = Number((-bayDirInit * 0.65).toFixed(4));
            closeBayOffsetPhase2Lx = Number((bayDirInit * 0.24).toFixed(4));
          } else {
            closeBayOffsetPhase1Lx = isEvenInit ? -0.65 : 0.65;
            closeBayOffsetPhase2Lx = isEvenInit ? 0.18 : -0.18;
          }
          closeBayOffsetPhase1LeftSec = Math.max(0, 1.9 - dt);
          closeBayOffsetPhase2LeftSec = 2.4;
          act.l2 = closeBayOffsetPhase1L2;
          act.r2 = 0;
          act.lx = closeBayOffsetPhase1Lx;
          activeTag = makeTag("courtyard_bay_offset_realign", toggles, true);
          emergencyShieldActive = true;
        } else if ((forecourtZeroDispSec + 1e-6) >= 2.0) {
          // v201 P0 (E235 c07 2m-right forecourt zero-displacement stall where egoSpeed/mm jittered while flow<0.012):
          // Crisp 1.2s lateral-offset reverse (`l2=0.55, r2=0.0, |lx|=0.45`) swinging nose ~15° toward the open bay
          // (`liveBear` / `lastDestBearing` or deeper `corridorDepth9`/`corridorRoad9` side) + 1.8s pull-in!
          closeBayOffsetActiveAttempt = closeBayOffsetAttempts;
          closeBayOffsetAttempts++;
          forecourtZeroDispSec = 0;
          closeBayStallSec = 0;
          garageHomingStuckSec = 0;
          egoStuckTimer = 0;
          fastCrashStuckSec = 0;
          openRoadDeadStopSec = 0;
          wallWedgeTimer = 0;
          unstuckCount++;
          stuckReversesInSlice++;
          const liveBearForeOff = (liveDestInH && routeHoming && Number.isFinite(Number(routeHoming.destBearing)))
            ? clamp(Number(routeHoming.destBearing), -1.0, 1.0)
            : null;
          let bayTargetSide = 0.0;
          const hasLiveForeSide = Boolean(liveBearForeOff !== null && Math.abs(liveBearForeOff) >= 0.08);
          if (hasLiveForeSide) {
            bayTargetSide = liveBearForeOff >= 0 ? 1.0 : -1.0;
          } else if (Math.abs(lastDestBearing) >= 0.08) {
            bayTargetSide = lastDestBearing >= 0 ? 1.0 : -1.0;
          } else if (Math.abs(lastSignificantDestBearing) >= 0.12) {
            bayTargetSide = lastSignificantDestBearing >= 0 ? 1.0 : -1.0;
          } else if (Array.isArray(obs.corridorDepth9) && obs.corridorDepth9.length === 9) {
            const d9Bay = obs.corridorDepth9;
            const r9Bay = (Array.isArray(obs.corridorRoad9) && obs.corridorRoad9.length === 9) ? obs.corridorRoad9 : null;
            const lBaySc = (Number(d9Bay[1]) || 0) + (Number(d9Bay[2]) || 0) + (Number(d9Bay[3]) || 0) +
              (r9Bay ? 0.5 * ((Number(r9Bay[1]) || 0) + (Number(r9Bay[2]) || 0) + (Number(r9Bay[3]) || 0)) : 0);
            const rBaySc = (Number(d9Bay[5]) || 0) + (Number(d9Bay[6]) || 0) + (Number(d9Bay[7]) || 0) +
              (r9Bay ? 0.5 * ((Number(r9Bay[5]) || 0) + (Number(r9Bay[6]) || 0) + (Number(r9Bay[7]) || 0)) : 0);
            bayTargetSide = rBaySc > lBaySc + 0.05 ? 1.0 : -1.0;
          } else {
            bayTargetSide = -1.0;
          }
          // v209 Fix 1C (E261 c10 f=1465): When we JUST saw a clear bay bearing (`|lastSignificantDestBearing| >= 0.12`
          // within `<= 2.5s` ago, e.g. 1-frame arrow overlap right before trigger), do NOT blindly flip away from
          // the open bay on attempt #1 (`closeBayOffsetActiveAttempt < 2`)!
          const recentClearBayBearFore = Boolean(
            Math.abs(lastSignificantDestBearing) >= 0.12 &&
            sinceDestInMinimapSec <= 2.5
          );
          if ((closeBayOffsetActiveAttempt % 2) === 1 && !(recentClearBayBearFore && closeBayOffsetActiveAttempt < 2)) {
            bayTargetSide = -bayTargetSide;
          }
          closeBayOffsetPhase1L2 = 0.55;
          closeBayOffsetPhase1Lx = Number((-bayTargetSide * 0.45).toFixed(4));
          closeBayOffsetPhase2Lx = Number((bayTargetSide * 0.22).toFixed(4));
          closeBayOffsetPhase1LeftSec = Math.max(0, 1.2 - dt);
          closeBayOffsetPhase2LeftSec = 1.8;
          act.l2 = closeBayOffsetPhase1L2;
          act.r2 = 0;
          act.lx = closeBayOffsetPhase1Lx;
          activeTag = makeTag("courtyard_bay_offset_realign", toggles, true);
          emergencyShieldActive = true;
        }
      } else if (!inCloseBayArrowOverlapWindow) {
        closeBayStallSec = 0;
        forecourtZeroDispSec = 0;
      }

      // v148-pit175 (#1195/#1196 E175 c03 f=1465..1510 & f=2120..2260 Downtown Pay 'n' Spray 21ft early right-turn cure!):
      // When the Pay 'n' Spray garage is recessed behind a storefront building (`BRAWLS LIBERTY CITY`), `destInMinimap`
      // turns true `54..94 ft` BEFORE the alley opening (`destDistNorm=0.37..0.52, destBearing=+0.65..+0.82`) while live
      // Mint-Cyan GPS (`gps >= 0.45`) still directs STRAIGHT along the street (`|minimapNearSteer| <= 0.28` or opposite
      // `destBearing`), `minimapFarSteer` points toward the upcoming alley, and the building side has ZERO asphalt
      // (`sideRoadMax < 0.18`). Defer crow-flies `final_garage_homing` until the alley opens or GPS clears!
      const liveBearHom = (routeHoming && Number.isFinite(Number(routeHoming.destBearing)))
        ? clamp(Number(routeHoming.destBearing), -1.0, 1.0)
        : 0.0;
      const gpsConfHom = Number(obs.minimapGpsConf) || 0.0;
      const nearSteerHom = (obs.minimapNearSteer !== undefined && obs.minimapNearSteer !== null && Number.isFinite(Number(obs.minimapNearSteer)))
        ? clamp(Number(obs.minimapNearSteer), -1.0, 1.0)
        : ((obs.minimapNavSteer !== undefined && obs.minimapNavSteer !== null && Number.isFinite(Number(obs.minimapNavSteer)))
          ? clamp(Number(obs.minimapNavSteer), -1.0, 1.0)
          : 0.0);
      const farSteerHom = (obs.minimapFarSteer !== undefined && obs.minimapFarSteer !== null && Number.isFinite(Number(obs.minimapFarSteer)))
        ? clamp(Number(obs.minimapFarSteer), -1.0, 1.0)
        : 0.0;
      const r9Hom = (Array.isArray(obs.corridorRoad9) && obs.corridorRoad9.length === 9) ? obs.corridorRoad9 : null;
      let sideRoadMaxHom = 1.0;
      if (r9Hom) {
        sideRoadMaxHom = liveBearHom >= 0
          ? Math.max(Number(r9Hom[6]) || 0, Number(r9Hom[7]) || 0, Number(r9Hom[8]) || 0)
          : Math.max(Number(r9Hom[0]) || 0, Number(r9Hom[1]) || 0, Number(r9Hom[2]) || 0);
      }
      const routeSteer0Hom = (routeHoming && Array.isArray(routeHoming.steer4) && routeHoming.steer4.length >= 1 && Number.isFinite(Number(routeHoming.steer4[0])))
        ? clamp(Number(routeHoming.steer4[0]), -1.0, 1.0)
        : 0.0;
      const deferHomingForBuildingWall = Boolean(
        liveDestInH &&
        liveDestDistH >= 0.22 &&
        gpsConfHom >= 0.45 &&
        Math.abs(liveBearHom) >= 0.50 &&
        (Math.abs(nearSteerHom) <= 0.28 || (nearSteerHom * liveBearHom) <= 0.05) &&
        (routeSteer0Hom * liveBearHom) < 0.35 &&
        (farSteerHom * liveBearHom) >= 0.45 &&
        (!r9Hom || sideRoadMaxHom < 0.20 || Math.abs(nearSteerHom) <= 0.22)
      );

      // FSM v225h (#2325 P0 #3 Hole B — E292 c03 EXPRESS warehouse loading dock premature coasting homing cure):
      // NEVER blindly coast into a solid dead-end wall (`!liveDestInH && bestFwdClearM < 2.0m`) at `0.10 mi`!
      const rawBevHomGate = readObsBev(obs);
      const closedWallCoastVeto = Boolean(
        !liveDestInH &&
        rawBevHomGate &&
        rawBevHomGate.bev3dVoxelActive === true &&
        Number.isFinite(Number(rawBevHomGate.bestFwdClearM)) &&
        Number(rawBevHomGate.bestFwdClearM) < 2.0 &&
        (activeHudDistMilesOpt === null || activeHudDistMilesOpt > 0.025)
      );
      const inFinalGarageHoming = Boolean(
        !activeTag &&
        !ocrFarFromShopNow &&
        !personalCarSpoofingDestNow &&
        !deferHomingForBuildingWall &&
        !closedWallCoastVeto &&
        inCourtyardVehicleNow &&
        !k3EngineOff &&
        !allDrivingOff &&
        C && typeof C.computeFinalGarageHomingAction === "function" && (
          (liveDestInH && liveDestDistH <= 0.62 && destCloseSustainedNow) ||
          homingCoastingNow ||
          forecourtBayHomingNow
        )
      );
      if (inFinalGarageHoming) {
        egoStuckTimer = 0;
        wallWedgeTimer = 0;
        const hasMmHom = obs.minimapDiff !== undefined && obs.minimapDiff !== null && Number.isFinite(Number(obs.minimapDiff));
        const mmHom = hasMmHom ? Number(obs.minimapDiff) : 99.0;
        const inTightCourtyardBay = Boolean(liveDestInH && liveDestDistH <= 0.50);
        const stallMmThresh = inTightCourtyardBay ? 1.5 : 1.2;
        if (hasMmHom && mmHom < stallMmThresh) {
          garageHomingStuckSec += dt;
        } else {
          garageHomingStuckSec = 0;
        }
        // Pit Stop 99 (#900 v100-pit99 — Stage-5.6.2 Parallel-to-Bay-Wall Realign `e98_openbay_34s..38s`!):
        // When right beside the open bay (`destDistNorm <= 0.30`) at steep lateral bearing (`|destBearing| >= 0.70`)
        // for `>= 1.2s`, fire crisp 1.4s `pos:courtyard_bay_realign` turning tail OPPOSITE `destBearing` so nose
        // swings straight into the open dark doorway even before hitting the far courtyard wall!
        const liveBearCourtyard = (routeHoming && Number.isFinite(Number(routeHoming.destBearing)))
          ? Number(routeHoming.destBearing)
          : lastDestBearing;
        if (inTightCourtyardBay && liveDestDistH <= 0.30 && Math.abs(liveBearCourtyard) >= 0.70) {
          courtyardParallelBaySec += dt;
        } else {
          courtyardParallelBaySec = 0;
        }
        const needBayRealignNow = Boolean(
          inTightCourtyardBay &&
          courtyardBayRealignCooldownSec <= 0 && (
            (garageHomingStuckSec + 1e-6) >= 1.8 ||
            (courtyardParallelBaySec + 1e-6) >= 1.2
          )
        );
        if (needBayRealignNow) {
          // Pit Stop 98 + Pit Stop 99 + Pit Stop 130 (#1011 v120-pit130 E130 c05 10-Inch Doorway Miss!)
          // + v203 Catch B (#1865/#1866 E247 c06[0..25s] 47ft Open-Bay Forklift Pin Wrong-Sign Reverse Cure!):
          // When pinned nearly straight ahead (`|liveBearCourtyard| < 0.12`, e.g. `+0.02..+0.04` forklift noise right
          // after approaching from `dBear = -0.49 -> -0.15` LEFT), preserve `lastSignificantDestBearing` (`|.| >= 0.12`)
          // so reversing (`lx = -sign(bayBear) * 0.72`) swings the FRONT NOSE TOWARD THE OPEN BAY (`lx = +0.72` ->
          // tail RIGHT -> nose LEFT!), NOT away into the street! Use crisp `1.8s` reverse on shallow straight-ahead
          // pins (`|liveBearCourtyard| < 0.15`) vs full `2.8s` on steep doorway angles (`|liveBearCourtyard| >= 0.15`)!
          const shallowBayPinNow = Math.abs(liveBearCourtyard) < 0.15;
          const effBayBearRealign = Math.abs(liveBearCourtyard) >= 0.12
            ? liveBearCourtyard
            : (Math.abs(lastSignificantDestBearing) >= 0.12 ? lastSignificantDestBearing : liveBearCourtyard);
          const tailOppSign = effBayBearRealign >= 0 ? -1.0 : 1.0;
          const bayRealignDurSec = shallowBayPinNow ? 1.8 : 2.8;
          courtyardBayRealignLx = Number((tailOppSign * 0.72).toFixed(4));
          courtyardBayPullInSign = -tailOppSign;
          courtyardBayRealignElapsedSec = dt;
          courtyardBayRealignLeftSec = Math.max(0, bayRealignDurSec - dt);
          courtyardBayPullInLeftSec = 1.6;
          garageHomingStuckSec = 0;
          courtyardParallelBaySec = 0;
          unstuckCount++;
          stuckReversesInSlice++;
          act.l2 = computeControlledReverseL2(obs, readObsBev(obs), 0.42);
          act.r2 = 0;
          act.lx = courtyardBayRealignLx;
          activeTag = makeTag("courtyard_bay_realign", toggles, true);
          emergencyShieldActive = true;
        } else if (!inTightCourtyardBay && (garageHomingStuckSec + 1e-6) >= 2.0 && egoUnstuckCooldownSec <= 0) {
          garageHomingStuckSec = 0;
          unstuckCount++;
          stuckReversesInSlice++;
          egoUnstuckSteer = clamp(-lastDestBearing * 0.75, -0.75, 0.75);
          egoUnstuckRevL2 = 0.44;
          egoRevRearStallSec = 0;
          egoRevStartCrashPeak1s = readAudioPeakVal(obs, "crashImpactPeak1s");
          egoRevStartScrapePeak1s = readAudioPeakVal(obs, "scrapePeak1s");
          egoUnstuckElapsedSec = dt;
          egoUnstuckLeftSec = Math.max(0, 1.2 - dt);
          act.l2 = computeControlledReverseL2(obs, readObsBev(obs), 0.44);
          act.r2 = 0;
          act.lx = 0.0;
          activeTag = makeTag("ego_stuck_rev", toggles, true);
          emergencyShieldActive = true;
        } else {
          const homAct = C.computeFinalGarageHomingAction(obs, {
            maxSteer: 0.85,
            fallbackDestBearing: Math.abs(lastDestBearing) >= 0.08 ? lastDestBearing : lastSignificantDestBearing,
            fallbackDestDistNorm: lastDestDistNorm,
            isCoasting: homingCoastingNow,
            forecourtNoDestMode: Boolean(forecourtBayHomingNow && !liveDestInH),
            egoSpeed: egoInfo.egoSpeed,
            hasEgoField: egoInfo.hasEgoField,
          });
          Object.assign(act, homAct);
          if (steerDynState && typeof C.applySteeringDynamics === "function") {
            act.lx = C.applySteeringDynamics(steerDynState, act.lx, egoInfo.egoSpeed, dt, {
              isHoming: true,
              emergency: uC < 0.25,
              maxSteer: 0.85,
            });
          }
          activeTag = makeTag("final_garage_homing", toggles, true);
        }
      } else {
        garageHomingStuckSec = 0;
        courtyardParallelBaySec = 0;
      }

      // FSM v225 (#2265): Continuous indoor multi-story parking garage detector + BEV V3.7 112x64 Lattice MPC tracking
      const rawBevMpcNow = readObsBev(obs);
      const mpcGridNow = (MPC && typeof MPC.extractGrid === "function") ? MPC.extractGrid(rawBevMpcNow) : null;
      const isRollRockPreMpc = Boolean(
        activeTag === "pos:flipped_car_roll_rock" ||
        flippedRollPhase1LeftSec > 0 ||
        flippedRollPhase2LeftSec > 0 ||
        flippedRollPostCheckSec > 0
      );
      // FSM v225c..v225g (#2276/#2304/#2315 P0 #1): Keep `unified_lattice_mpc` active across BOTH:
      //  (a) seated `s1==="on_foot"` flickers (`cov>=0.50` or `egoSpeed>=0.08`), AND
      //  (b) seated tree/fence shade-occlusion flickers (`gpsActiveNow && everSawLiveS1InVehAmbient && (vehicleConfirmedDriven || hasMovedSinceEntry)` + running engine/overhead shade, ZERO on-foot prompts — `E291 c08 t=53.4..77s` cure!)
      // while STILL blocking MPC on unconfirmed pre-board / standing `on_foot` (`Gate 14` & `Gate 21` 100% preserved!).
      const onFootOcrShadeChk = Boolean(
        Array.isArray(obs.v3LiveOCRSample) &&
        /(?:觀看|打開|複製鑰匙)/.test(obs.v3LiveOCRSample.join(" ").replace(/\s+/g, ""))
      );
      const seatedShadeOcclusionMpcOk = Boolean(
        obs.s1 === "on_foot" &&
        gpsActiveNow &&
        everSawLiveS1InVehAmbient &&
        (vehicleConfirmedDriven || hasMovedSinceEntry) &&
        !onFootOcrShadeChk && (
          Boolean(obs.engineRunning) ||
          (obs.audio && Number.isFinite(Number(obs.audio.engineRpm)) && Number(obs.audio.engineRpm) >= 0.10) ||
          (rawBevMpcNow && rawBevMpcNow.cmdArcBlocked === true && (Number(rawBevMpcNow.overheadCells) || 0) >= 80)
        )
      );
      const seatedOnFootMpcFlickerOk = Boolean(
        seatedShadeOcclusionMpcOk || (
          obs.s1 === "on_foot" &&
          (everSawLiveS1InVehAmbient || vehicleConfirmedDriven || hasMovedSinceEntry) && (
            (obs.traffic && obs.traffic.egoCarVisible === true && Number(obs.traffic.egoCarCoverage) >= 0.50) ||
            (egoInfo.hasEgoField && egoInfo.egoSpeed >= 0.08 && (!obs.traffic || obs.traffic.egoCarVisible !== false))
          )
        )
      );
      const canEvalMpcNow = Boolean(
        inDrivingContext &&
        (obs.s1 === "in_vehicle" || seatedOnFootMpcFlickerOk) &&
        !allDrivingOff &&
        !k3EngineOff &&
        !isRealMenuNow &&
        !isRollRockPreMpc
      );
      const indoorGarageMpcNow = Boolean(
        canEvalMpcNow &&
        MPC &&
        typeof MPC.detectIndoorGarageMode === "function" &&
        latticeMpcState &&
        rawBevMpcNow &&
        MPC.detectIndoorGarageMode(obs, rawBevMpcNow, mpcGridNow, latticeMpcState, dt)
      );
      const payNSprayCloseMpcExempt = Boolean(
        (liveDestInH && liveDestDistH <= 0.45) ||
        (activeHudDistMilesOpt !== null && activeHudDistMilesOpt <= 0.025) ||
        (sinceCloseBaySec <= 12.0 && (Number(obs.minimapGpsConf) || 0) < 0.50)
      );

      // Normal cruise / Unified Lattice MPC (v225) / 3-in-1 Corridor SF / Hybrid GF+SF 2.0 Sharp-GPS Handoff / stuck recovery
      if (!activeTag) {
        let oodIntervened = false;
        let corridorTookOver = false;
        let mpcActiveRevOrPeek = false;
        const mpcSummaryFallbackNow = Boolean(
          rawBevMpcNow &&
          rawBevMpcNow.bev3dVoxelActive === true &&
          Array.isArray(rawBevMpcNow.fwdArcClearM) &&
          rawBevMpcNow.fwdArcClearM.length >= 7 && (
            indoorGarageMpcNow ||
            c.enableLatticeMpcSummaryFallback === true ||
            String(rawBevMpcNow.bevSubVersion || "").indexOf("3.7") === 0
          )
        );
        const mpcLiveEligible = Boolean(
          canEvalMpcNow &&
          !payNSprayCloseMpcExempt &&
          !liveCfg.corridorTakeoverDisabled &&
          MPC &&
          typeof MPC.planLatticeMPC === "function" &&
          latticeMpcState &&
          (mpcGridNow !== null || indoorGarageMpcNow || mpcSummaryFallbackNow)
        );
        if (mpcLiveEligible) {
          let mpcTargetSteer = 0.0;
          const gpsConfMpc = Number(obs.minimapGpsConf) || 0.0;
          if (gpsConfMpc >= 0.45) {
            const nearMpc = (obs.minimapNearSteer !== undefined && obs.minimapNearSteer !== null && Number.isFinite(Number(obs.minimapNearSteer)))
              ? Number(obs.minimapNearSteer) : 0.0;
            const navMpc = (obs.minimapNavSteer !== undefined && obs.minimapNavSteer !== null && Number.isFinite(Number(obs.minimapNavSteer)))
              ? Number(obs.minimapNavSteer) : 0.0;
            mpcTargetSteer = clamp(Math.abs(nearMpc) >= 0.08 ? nearMpc : navMpc, -1.0, 1.0);
          } else if (obs.route && obs.route.destInMinimap === true && Number.isFinite(Number(obs.route.destBearing))) {
            mpcTargetSteer = clamp(Number(obs.route.destBearing), -1.0, 1.0);
          } else if (!indoorGarageMpcNow) {
            // P1 #4a (#2267): Seed curving outdoor streets without GPS from corridor road/center sensors
            // (never defaulting blindly to 0.0 on city_cruise / lost-GPS curves!).
            if (C && typeof C.hasActiveCorridorSensors === "function" && C.hasActiveCorridorSensors(obs)) {
              const cSeedMpc = C.computeCorridorSteerAndThrottle(
                obs, uL, uC, uR, liveCfg.corridorParams, egoInfo.egoSpeed, egoInfo.hasEgoField, capHighSpeedLx
              );
              mpcTargetSteer = clamp(Number(cSeedMpc && cSeedMpc.lx) || 0.0, -0.75, 0.75);
            } else if (
              obs.roadCenterX !== undefined && obs.roadCenterX !== null &&
              Number.isFinite(Number(obs.roadCenterX)) && (Number(obs.roadFrac) || 0.0) >= 0.08
            ) {
              mpcTargetSteer = clamp((Number(obs.roadCenterX) - 0.5) * 1.4, -0.65, 0.65);
            }
          }
          // FSM v225g (#2315 P0 #1a — E291 c08 see-through perimeter-fence lot loop escape):
          // When `fenceDetourSt.detourLeftSec > 0` (armed after >=2 reverse bursts in 18s), override GPS heading
          // across the fence by steering `±0.85` PARALLEL to the fence along the wider open aisle (`leftClearM`/`rightClearM`)!
          const fenceDetourActiveNow = Boolean(!indoorGarageMpcNow && !payNSprayCloseMpcExempt && fenceDetourSt.detourLeftSec > 0);
          if (fenceDetourActiveNow) {
            mpcTargetSteer = clamp((Number(fenceDetourSt.detourSign) || 1) * 0.85, -0.90, 0.90);
          }
          if (!latticeMpcActivePrevTick && unifiedSlew.initialized && Number.isFinite(Number(unifiedSlew.lx))) {
            latticeMpcState.prevLx = clamp(Number(unifiedSlew.lx), -1.0, 1.0);
          }
          // FSM v225d/v225e (#2290/#2297 P0): Pass exact unified 15.0s sliding-window reverse usage (`extRevWinSec`)
          // into `unified_lattice_mpc` so ALL reverse paths share ONE strict `<= 4.35s/15s` budget!
          if (!indoorGarageMpcNow && unifiedRevBurstSec > 0) {
            latticeMpcState.reverseModeSec = Math.max(Number(latticeMpcState.reverseModeSec) || 0, unifiedRevBurstSec);
          }
          const obsForMpc = Object.assign({}, obs, {
            dt: dt,
            s1: seatedOnFootMpcFlickerOk ? "in_vehicle" : obs.s1,
            targetSteer: mpcTargetSteer,
            egoSpeed: egoInfo.hasEgoField ? egoInfo.egoSpeed : (Number(obs.egoSpeed) || 0.0),
            extRevWinSec: egoRevWindowCumSec,
          });
          const mpcRes = MPC.planLatticeMPC(obsForMpc, latticeMpcState, {
            indoorGarage: indoorGarageMpcNow,
            fenceDetourActive: fenceDetourActiveNow,
            fenceDetourSign: fenceDetourActiveNow ? (Number(fenceDetourSt.detourSign) || 1) : 0,
            wantedActive: Boolean(wantedActiveThisTick || (Number(globalThis.__INVEH_POLICE_BLUE_FLASH_SEC__) || 0) > 0),
            maxCruiseStepLx: 0.14,
            enableRearPeek: canEmitR3RearPeek(c),
          });
          const mpcRawTag = String(mpcRes && mpcRes.tag ? mpcRes.tag : "pos:mpc_lattice_cruise");
          if (mpcRawTag.indexOf("pos:mpc_reset:") !== 0) {
            act.lx = clamp(Number(mpcRes.lx) || 0.0, -1.0, 1.0);
            act.r2 = clamp(Number(mpcRes.r2) || 0.0, 0.0, 1.0);
            act.l2 = clamp(Number(mpcRes.l2) || 0.0, 0.0, 1.0);
            act.buttons = Array.isArray(mpcRes.buttons) ? mpcRes.buttons.slice() : [];
            let cleanMpcName = mpcRawTag.replace(/^(pos|neg):/, "");
            // FSM v225h (#2325 P0 #1 — Wanted open-road hard override): NEVER freeze under active wanted in
            // `mpc_clearance_hold` / `mpc_rear_peek` / `mpc_traffic_yield` when any forward arc >= 3.5m is open!
            if (
              wantedActiveThisTick &&
              (cleanMpcName === "mpc_clearance_hold" || cleanMpcName === "mpc_rear_peek" || cleanMpcName === "mpc_traffic_yield") &&
              rawBevMpcNow && Array.isArray(rawBevMpcNow.fwdArcClearM) && rawBevMpcNow.fwdArcClearM.length >= 7
            ) {
              const arcStW = [-1.0, -0.6667, -0.3333, 0.0, 0.3333, 0.6667, 1.0];
              let wBestI = -1, wBestC = 0;
              for (let wi = 0; wi < 7; wi++) {
                const wc = Number(rawBevMpcNow.fwdArcClearM[wi]);
                if (Number.isFinite(wc) && wc >= 3.5 && wc > wBestC) { wBestC = wc; wBestI = wi; }
              }
              if (wBestI >= 0) {
                const wCmdC = Number.isFinite(Number(rawBevMpcNow.cmdArcClearM)) ? Number(rawBevMpcNow.cmdArcClearM) : 99.0;
                act.lx = arcStW[wBestI];
                act.l2 = 0.0;
                act.buttons = [];
                if (rawBevMpcNow.cmdArcBlocked === true && wCmdC <= 2.25) {
                  act.r2 = 0.0;
                  cleanMpcName = "mpc_open_arc_steer_align";
                } else {
                  act.r2 = (wBestC < 5.5 || (rawBevMpcNow.cmdArcBlocked === true && wCmdC < 5.5)) ? 0.35 : 0.50;
                  cleanMpcName = "mpc_wanted_open_escape";
                }
              }
            }
            activeTag = makeTag(cleanMpcName, toggles, true);
            corridorTookOver = true;
            latticeMpcActivePrevTick = true;
            mpcActiveRevOrPeek = Boolean(
              cleanMpcName === "mpc_gentle_reverse" ||
              cleanMpcName === "mpc_garage_rev_escape" ||
              cleanMpcName === "mpc_rear_peek" ||
              cleanMpcName === "mpc_rev_stop" ||
              cleanMpcName === "mpc_rev_brake"
            );
            if (
              cleanMpcName === "mpc_emergency_brake" ||
              cleanMpcName === "mpc_traffic_yield" ||
              cleanMpcName === "mpc_gentle_reverse" ||
              cleanMpcName === "mpc_garage_rev_escape"
            ) {
              emergencyShieldActive = true;
            }
          } else {
            latticeMpcActivePrevTick = false;
          }
        } else {
          latticeMpcActivePrevTick = false;
        }
        const hasCorridorInputs = C.hasActiveCorridorSensors(obs);
        const fullCorridorNow = Boolean(
          forceCorridorSF ||
          (liveCfg.fullCorridorSF && (hasCorridorInputs || liveCfg.hasExplicitTakeoverCfg))
        );
        const lowConfCorridorCond =
          !liveCfg.corridorTakeoverDisabled &&
          (hasCorridorInputs || liveCfg.hasExplicitTakeoverCfg) &&
          (actConf < liveCfg.takeoverActConf || oodConf < liveCfg.takeoverOodConf);

        // v188-hybrid-mutex-audio-burnout-fast-menu (#1600/#1601 Fix 4 — Hybrid GF+SF 2.0 Sharp-GPS-Corner SF Handoff)
        // + v201 P1 (V4.1-NavCond-SinglePedal Hybrid 2.5 Mid-Turn Autonomy when `liveCfg.v41NavCondActive === true`):
        // Keep V4.0 `neural_passthrough` on open straights & gentle curves (`0.45 / 0.65`). When V4.1-NavCond-SinglePedal
        // is live (`liveCfg.v41NavCondActive === true`) AND `nav_valid` outside `<= 0.08 mi` final 90° turns, relax forced
        // SF corner takeover to `|nav| >= 0.58 / turnAhead >= 0.80` so V4.1 drives mid-turns natively while keeping exact
        // `0.45 / 0.65` safety on hairpins, U-turns, and final `<= 0.08 mi` Pay 'n' Spray turns (and exact V4.0 parity when off!).
        const gpsConfHyb = Number(obs.minimapGpsConf) || 0.0;
        const turnAheadHyb = Number(obs.minimapTurnAhead) || 0.0;
        const navSteerHyb = Number(obs.minimapNavSteer) || 0.0;
        const absNavHyb = Math.abs(navSteerHyb);
        const v41NavValidHyb = Boolean(
          liveCfg.v41NavCondActive === true &&
          (gpsConfHyb >= 0.25 || obs.gpsDetected === true || Boolean(obs.route && obs.route.active === true))
        );
        const v41NearShopFinalTurn = Boolean(
          (activeHudDistMilesOpt !== null && activeHudDistMilesOpt <= 0.08) ||
          (liveDestInH && liveDestDistH <= 0.70)
        );
        const v41RelaxSharpNow = Boolean(v41NavValidHyb && !v41NearShopFinalTurn);
        const sharpTurnAheadThHyb = v41RelaxSharpNow ? 0.80 : 0.65;
        const sharpAbsNavThHyb = v41RelaxSharpNow ? 0.58 : 0.45;
        const sharpGpsImminentHyb = Boolean(
          gpsConfHyb >= 0.55 && (
            turnAheadHyb >= sharpTurnAheadThHyb ||
            absNavHyb >= sharpAbsNavThHyb ||
            Boolean(obs.gpsUturnNeeded)
          )
        );
        const sharpGpsNeuralDisagreeHyb = Boolean(
          gpsConfHyb >= 0.50 &&
          (absNavHyb >= sharpAbsNavThHyb || turnAheadHyb >= sharpTurnAheadThHyb) && (
            (absNavHyb >= (v41RelaxSharpNow ? 0.35 : 0.25) && (navSteerHyb * rawLx) < 0.08) ||
            (absNavHyb >= sharpAbsNavThHyb && Math.abs(rawLx) < 0.28)
          )
        );
        if (!inDrivingContext || k3EngineOff || fullCorridorNow || liveCfg.corridorTakeoverDisabled) {
          hybridSharpCornerHoldSec = 0;
        } else if (sharpGpsImminentHyb || sharpGpsNeuralDisagreeHyb) {
          hybridSharpCornerHoldSec = 0.35;
        } else if (gpsConfHyb < 0.35 || (turnAheadHyb < 0.35 && absNavHyb < 0.22 && !obs.gpsUturnNeeded)) {
          hybridSharpCornerHoldSec = 0;
        } else if (hybridSharpCornerHoldSec > 0) {
          hybridSharpCornerHoldSec = Math.max(0, hybridSharpCornerHoldSec - dt);
        }
        const hybridSharpGpsCorridorCond = Boolean(
          !fullCorridorNow &&
          !liveCfg.corridorTakeoverDisabled &&
          (hasCorridorInputs || liveCfg.hasExplicitTakeoverCfg) &&
          (sharpGpsImminentHyb || sharpGpsNeuralDisagreeHyb || hybridSharpCornerHoldSec > 0)
        );

        let obsForCorridor = obs;
        if (!corridorTookOver && inDrivingContext && !k3EngineOff && (fullCorridorNow || lowConfCorridorCond || hybridSharpGpsCorridorCond)) {
          if ((Number(obs.minimapGpsConf) || 0) < 0.25) {
            const hudTurn = readGpsTurnHudHint(ctx, obs);
            if (hudTurn.active) {
              if (!gpsActiveNow) sliceGpsSec += dt;
              if (hudTurn.steer !== 0.0) {
                obsForCorridor = Object.assign({}, obs, {
                  gpsDetected: true,
                  minimapGpsConf: 0.90,
                  minimapNavSteer: hudTurn.steer,
                });
              }
            }
          }
        }
        const corridorParamsWithDyn = Object.assign({}, liveCfg.corridorParams, {
          _steerDynState: steerDynState || undefined,
          activeHudDistMiles: activeHudDistMilesOpt,
        });

        const runUnifiedCorridorSfChassis = function () {
          const cAct = C.computeCorridorSteerAndThrottle(
            obsForCorridor, uL, uC, uR, corridorParamsWithDyn, egoInfo.egoSpeed, egoInfo.hasEgoField, capHighSpeedLx
          );
          Object.assign(act, cAct);
          if (forceCorridorSF && !prevWasCorridorSlew && steerDynState && typeof C.resetSteeringDynamics === "function") {
            C.resetSteeringDynamics(steerDynState);
          }
          if (steerDynState && typeof C.applySteeringDynamics === "function") {
            const r9Sharp = Array.isArray(obsForCorridor.corridorRoad9) && obsForCorridor.corridorRoad9.length === 9 ? obsForCorridor.corridorRoad9 : null;
            let maxR9Sharp = 1.0;
            if (r9Sharp) {
              maxR9Sharp = 0.0;
              for (let sri = 0; sri < 9; sri++) {
                const srv = Number(r9Sharp[sri]) || 0.0;
                if (srv > maxR9Sharp) maxR9Sharp = srv;
              }
            }
            const nightBlindSharpNow = Boolean(
              r9Sharp && maxR9Sharp < 0.08 &&
              (Number(obsForCorridor.minimapGpsConf) || 0) >= 0.70 &&
              (Number(obsForCorridor.minimapTurnAhead) || 0) >= 0.45 &&
              Math.abs(Number(obsForCorridor.minimapNearSteer) || 0) >= 0.40 &&
              uC >= 0.45
            );
            const sharpIntentNow = Boolean(
              cAct._v200Final90Active === true ||
              Math.abs(act.lx) >= 0.55 ||
              (Number(obsForCorridor.minimapTurnAhead) || 0) >= 0.65 ||
              nightBlindSharpNow ||
              Boolean(obsForCorridor.gpsUturnNeeded)
            );
            const urgentAvoidDyn = Boolean(
              uC < 0.25 ||
              (Array.isArray(obsForCorridor.poleProx9) && Number(obsForCorridor.poleProx9[4]) >= 0.65) ||
              (Number(obsForCorridor.pillarCenterProx) || 0) >= 0.68 ||
              (obsForCorridor.lane && Number(obsForCorridor.lane.onSidewalkRisk) >= 0.45)
            );
            const committed90CornerTurnIn = Boolean(
              cAct._v200Final90Active === true || (
                Math.abs(act.lx) >= 0.65 &&
                (Number(obsForCorridor.minimapGpsConf) || 0) >= 0.55 &&
                (Number(obsForCorridor.minimapTurnAhead) || 0) >= 0.85 &&
                Math.abs(Number(obsForCorridor.minimapNearSteer) || 0) >= 0.25
              )
            );
            act.lx = C.applySteeringDynamics(steerDynState, act.lx, egoInfo.egoSpeed, dt, {
              isHoming: false,
              emergency: urgentAvoidDyn,
              intentionalSharpTurn: sharpIntentNow,
              trailBrakeTurnIn: Boolean((Number(act.l2) >= 0.28 && sharpIntentNow) || committed90CornerTurnIn),
              speedKv: 2.0,
              enableFlowYawDamp: C.ENABLE_VISUAL_GYRO_DAMP,
              flowYawRate: obsForCorridor.flowYawRate,
              maxSteer: liveCfg.corridorParams.maxSteer,
            });
          }
          // v127-pit148 (#1069 Phase 2 Post-Dynamics Apex Throttle Cap): enforce angle-coupled cap on final smoothed lx
          // when genuinely moving (`motion >= 1.5 && egoSpeed >= 0.22`, preserving boat shore-return, dead-stop launch, & blind-90 slow glide)!
          const geoBoatHNow = Boolean(
            obs.minimapGeo && typeof obs.minimapGeo === "object" &&
            (Number(obs.minimapGeo.landConf) || 0) >= 0.35 &&
            (Number(obs.minimapGeo.waterAhead) || 0) >= 0.50 &&
            (Number(obs.minimapGeo.roadAhead) || 0) < 0.05
          );
          if (typeof C.computeCornerApexR2Cap === "function" && Number(act.l2) <= 0.05 && !geoBoatHNow && motion >= 1.5 && (!egoInfo.hasEgoField || egoInfo.egoSpeed >= 0.22)) {
            const mmNowApex = (obs.minimapDiff !== undefined && obs.minimapDiff !== null && Number.isFinite(Number(obs.minimapDiff)))
              ? Number(obs.minimapDiff)
              : 99.0;
            const isDeadStopLaunchNow = mmNowApex < 4.5 && uC >= 0.55;
            const isDarkFov90Slow = (Number(obsForCorridor.minimapGpsConf) || 0) >= 0.55 && (Number(obsForCorridor.minimapTurnAhead) || 0) >= 0.65 && egoInfo.hasEgoField && egoInfo.egoSpeed < 0.28;
            if (!isDeadStopLaunchNow && !isDarkFov90Slow) {
              const postDynCap = C.computeCornerApexR2Cap(act.lx, obsForCorridor.minimapNearSteer, obsForCorridor.minimapGpsConf);
              if (postDynCap < 1.0) {
                act.r2 = Math.min(Number(act.r2) || 0.0, postDynCap);
              }
            }
          }
          // v131-pit156-human-calibrated (#1098): Open-Road Straight Speed Boost (`0.42 -> 0.84 @ +0.68/s`, lane-keep `0.64`):
          // v200 P0: Also suppress & reset straight boost during final-approach `<= 0.10 mi` sharp 90° turns!
          if (depthInvalidNow || cAct._v200Final90Active === true) {
            if (straightBoostState && typeof C.resetStraightSpeedBoostState === "function") {
              C.resetStraightSpeedBoostState(straightBoostState);
            }
          } else if (straightBoostState && typeof C.applyStraightSpeedBoost === "function") {
            C.applyStraightSpeedBoost(straightBoostState, obsForCorridor, act, dt, {
              uL: uL,
              uC: uC,
              uR: uR,
              openRoadRollingProven: openRoadRollingProven,
              corridorCruiseR2: liveCfg.corridorParams.corridorCruiseR2,
              steerDynState: steerDynState,
              maxBoostR2: 0.84,
              slewPerSec: 0.68,
              laneKeepCapR2: 0.64,
            });
          }
          // Pit Stop 87 (#850 Stage-5.5.2 Early Approach Slowdown `193ft -> 123ft`, `destDistNorm <= 0.90`):
          if (liveDestInH && liveDestDistH <= 0.90) {
            if (straightBoostState && typeof C.resetStraightSpeedBoostState === "function") {
              C.resetStraightSpeedBoostState(straightBoostState);
            }
            const hasMmEarlyH = obs.minimapDiff !== undefined && obs.minimapDiff !== null && Number.isFinite(Number(obs.minimapDiff));
            const mmEarlyH = hasMmEarlyH ? Number(obs.minimapDiff) : 0.0;
            if (hasMmEarlyH && mmEarlyH >= 10.5 && C.canBrakeForward(obs)) {
              act.r2 = 0.0;
              act.l2 = Math.max(Number(act.l2) || 0.0, 0.30);
            } else {
              act.r2 = Math.min(Number(act.r2) || 0.0, 0.36);
            }
          }
        };

        if (!corridorTookOver && inDrivingContext && !k3EngineOff && fullCorridorNow) {
          runUnifiedCorridorSfChassis();
          activeTag = makeTag("corridor_sf_drive", toggles, true);
          corridorTookOver = true;
        } else if (!corridorTookOver && inDrivingContext && !k3EngineOff && (lowConfCorridorCond || hybridSharpGpsCorridorCond)) {
          if (toggles.oodCaution) {
            runUnifiedCorridorSfChassis();
            activeTag = makeTag("corridor_sf_drive", toggles, true);
            corridorTookOver = true;
          } else if (!shadowTag) {
            shadowTag = makeTag("corridor_sf_drive", toggles, false);
          }
        }

        if (!corridorTookOver) {
          // Rule C: phantomL2Filter
          // v201 P1: V4.1-NavCond-SinglePedal uses a single-axis pedal (`0.0000%` native `r2+l2`), so pure neural
          // corner/traffic braking (`rawR2 <= 0.01`) while genuinely moving (`egoSpeed >= 0.14 && mm >= 4.0`) is
          // intentional braking rather than dual-pedal phantom-L2 bleed! Stopped/slow braking STILL drops phantom L2.
          const hasMmPhL2 = obs.minimapDiff !== undefined && obs.minimapDiff !== null && Number.isFinite(Number(obs.minimapDiff));
          const mmPhL2 = hasMmPhL2 ? Number(obs.minimapDiff) : 99.0;
          const v41PureNeuralBrakeNow = Boolean(
            liveCfg.v41NavCondActive === true &&
            rawR2 <= 0.01 &&
            (!egoInfo.hasEgoField || egoInfo.egoSpeed >= 0.14) &&
            mmPhL2 >= 4.0
          );
          const phantomL2Cond =
            !v41PureNeuralBrakeNow &&
            uC >= 0.45 &&
            uL >= 0.32 &&
            uR >= 0.32 &&
            rawDiff <= 15.0 &&
            rawL2 >= 0.35;
          if (phantomL2Cond) {
            if (toggles.phantomL2Filter) {
              act.l2 = 0;
              act.r2 = Math.max(rawR2, 0.42);
              activeTag = makeTag("drop_phantom_l2", toggles, true);
            } else if (!shadowTag) {
              shadowTag = makeTag("drop_phantom_l2", toggles, false);
            }
          }

          // Rule D: legacy OOD caution slowdown when corridor sensors & overrides are absent
          if (!(hasCorridorInputs || liveCfg.hasExplicitTakeoverCfg) && !liveCfg.corridorTakeoverDisabled) {
            const oodCond = oodConf < 0.55 || (actConf < 0.45 && oodConf < 0.72);
            if (oodCond) {
              if (toggles.oodCaution) {
                act.r2 = act.r2 * 0.65;
                oodIntervened = true;
                if (!activeTag) {
                  activeTag = makeTag("ood_caution", toggles, true);
                }
              } else if (!shadowTag) {
                shadowTag = makeTag("ood_caution", toggles, false);
              }
            }
          }

          // v188 + v190 (#1620/#1621 Fix 2 — Zero Sub-Deadzone r2+l2 Bleed on Hybrid neural_passthrough):
          // Resolve ANY simultaneous r2>0 && l2>0 emitted by V4.0 neural_passthrough BEFORE Rule E & stuck/audio-burnout checks!
          if (inDrivingContext && !allDrivingOff && toggles.phantomL2Filter && Number(act.r2) > 0 && Number(act.l2) > 0) {
            const openRoadMutexPre = uC >= 0.45 && uL >= 0.32 && uR >= 0.32 && rawDiff <= 15.0;
            if (Number(act.r2) >= Number(act.l2) || openRoadMutexPre) {
              act.l2 = 0;
            } else {
              act.r2 = 0;
            }
          }

          // Rule E: throttleFloor
          const throttleFloorCond =
            inDrivingContext &&
            uC >= 0.40 &&
            act.r2 < 0.32 &&
            act.l2 < 0.1;
          if (throttleFloorCond && !oodIntervened) {
            if (toggles.throttleFloor) {
              act.r2 = 0.36;
              if (!activeTag) {
                activeTag = makeTag("cruise_floor", toggles, true);
              }
            } else if (!shadowTag) {
              shadowTag = makeTag("cruise_floor", toggles, false);
            }
          }
        }

        // Rule G0 (V3.3): strict egoSpeed stuck recovery (ONLY when commanded act.r2 >= 0.50 && act.l2 < 0.20 && motion < 1.2)
        // Gated on open-hood un-ignited cars (uC >= 0.45 && !obs.engineRunning && recentHotwireGraceSec <= 0 -> hotwire instead of reverse!)
        const hoodBlockedForStuck = uC < 0.45 || Math.min(uL, uR) < 0.32;
        // Pit Stop 13 Fix + Epoch 17 Mid-Run Hotfix #1: once `vehicleConfirmedDriven` OR `gpsConfirmedOnFoot`
        // (overhead camera hiding engineRunning while minimapGpsConf>=0.45) is true, NEVER block reverse unstuck!
        if (obs.s1 !== "in_vehicle" && Number(obs.minimapGpsConf) >= 0.45) {
          overheadCamGpsSec += dt;
        } else if (obs.s1 === "in_vehicle") {
          overheadCamGpsSec = 0;
        }
        const overheadCamGpsSeated = overheadCamGpsSec >= 1.0;
        const allowStuckReverseNow = Boolean(hoodBlockedForStuck || obs.engineRunning || recentHotwireGraceSec > 0 || vehicleConfirmedDriven || overheadCamGpsSeated || egoCarCrossModalLatch);
        // Pit Stop 13 + Epoch 31 Mid-Run Hotfix #1 (c07 off-road wall pin at r2=0.45, |lx|=0.19):
        // Both sharp GPS cornering (|lx|>=0.45) AND corridor off-road/near-obstacle cap (corridorTookOver, r2=0.45)
        // lower act.r2 below 0.50 -> accept >=0.42 whenever corridorCruiseR2>=0.55 so off-road wall pins unstuck in 1.5s!
        // v108-user-driving-polish (#941): Calibrated for new smooth `corridorCruiseR2 = 0.44` (`0.34` on turns/tight lanes)
        // while keeping `corridorCruiseR2 === 0.42` explicit slow-crawl test (`Audit Fix 1c Case B`) at `egoStuckR2Thresh = 0.50`!
        const effEgoStuckR2Thresh = ((corridorTookOver || Math.abs(act.lx) >= 0.45) && liveCfg.corridorParams.corridorCruiseR2 >= 0.43)
          ? Math.min(egoStuckR2Thresh, 0.28)
          : egoStuckR2Thresh;
        const egoStuckCond = allowStuckReverseNow && C.isEgoStuckFrame({
          inDriving: inDrivingContext,
          isV33Active: egoInfo.isV33Active,
          cooldownSec: egoUnstuckCooldownSec,
          k3EngineOff: k3EngineOff,
          cmdR2: act.r2,
          cmdL2: act.l2,
          r2Thresh: effEgoStuckR2Thresh,
          motion: motion,
          motionMax: egoStuckMotionMax,
          egoSpeed: egoInfo.egoSpeed,
          speedMax: egoStuckSpeedMax,
        });
        // v108 + v109-uphill-and-audio-hooks (#952 Open-Road Fast-Stuck Guard & Stage-5.6.5 Crash Audio Awareness):
        // - Track `obs.audio.crashImpact >= 0.50` (`0.55+` arms crisp `0.65s` post-crash fast-reverse if stalled!).
        // - Require EITHER obstacle ahead (`uC < 0.48 || Math.min(uL, uR) < 0.38 || (leadCar.present && dist < 0.30)`)
        //   OR `crashImpact >= 0.50` for fast `0.65s`/`0.85s` reverse, OR genuinely dead-stopped (`mmDiff < 0.20` for `>= 1.6s`)
        //   on open road — NEVER reverse down a wide-open uphill highway ramp while still rolling (`mmDiff >= 0.35`)!
        const audioStuckNow = audioTopNow;
        const hasMmFastPin = hasMmTopNow;
        const mmFastPin = mmTopNow;
        const leadFastBlocked = leadTopBlocked;
        const audioCrashArmed = audioCrashArmedTop;
        const audioCrashHard = Boolean((audioStuckNow && audioStuckNow.crashImpact >= 0.55) || recentCrashAudioSec <= 2.5);
        const obstacleAheadForFast = Boolean(uC < 0.48 || Math.min(uL, uR) < 0.38 || leadFastBlocked || audioCrashArmed || damagedEngineTopNow);
        const openRoadRollingUphill = Boolean((!obstacleAheadForFast && uC >= 0.55 && hasMmFastPin && mmFastPin >= 0.35) || openRoadRollingProven);

        const fastCrashBaseCond = Boolean(
          inDrivingContext &&
          egoStuckRecoveryOn &&
          egoUnstuckCooldownSec <= 0 &&
          !k3EngineOff &&
          allowStuckReverseNow &&
          !(sinceCloseBaySec <= 25.0 && !liveDestInH && !wantedRetryNow) &&
          act.r2 >= 0.25 &&
          act.l2 < 0.20 &&
          egoInfo.isV33Active &&
          egoInfo.egoSpeed < 0.055 &&
          hasMmFastPin
        );
        if (fastCrashBaseCond && obstacleAheadForFast && mmFastPin < 0.45) {
          fastCrashStuckSec += dt;
        } else {
          fastCrashStuckSec = 0;
        }
        if (fastCrashBaseCond && !obstacleAheadForFast && mmFastPin < 0.20) {
          openRoadDeadStopSec += dt;
        } else {
          openRoadDeadStopSec = 0;
        }
        const needFastObstacleSec = audioCrashHard ? 0.65 : 0.85;
        const fastCrashTriggered = Boolean(
          (fastCrashBaseCond && obstacleAheadForFast && mmFastPin < 0.45 && (fastCrashStuckSec + 1e-6) >= needFastObstacleSec) ||
          (fastCrashBaseCond && !obstacleAheadForFast && mmFastPin < 0.20 && (openRoadDeadStopSec + 1e-6) >= 1.60)
        );
        // v188-hybrid-mutex-audio-burnout-fast-menu + v213 Stage 3 (#2046 Ultra-Fast 0.35s Burnout Cutoff):
        // - Live zero-flow path (`hasFlowTopNow && flow < 0.012 && mm < 0.45`): `tireScreech >= 0.25 || engineRpm >= 0.60`
        //   cuts `r2 = 0` and reverses in **`0.35s`**!
        // - Legacy fallback (when `flowMagMean` is absent): retains `1.0s` (`tireScreech >= 0.28 || engineRpm >= 0.65`).
        const audioTireScreechHot = Boolean(
          audioStuckNow && (Number(audioStuckNow.tireScreech) || 0) >= 0.28
        );
        const audioTireScreechFast = Boolean(
          audioStuckNow && (Number(audioStuckNow.tireScreech) || 0) >= 0.25
        );
        const audioWheelspinActive = Boolean(
          audioStuckNow &&
          (audioTireScreechHot || (Number(audioStuckNow.engineRpm) || 0) >= 0.65)
        );
        const audioWheelspinFast = Boolean(
          audioStuckNow &&
          (audioTireScreechFast || (Number(audioStuckNow.engineRpm) || 0) >= 0.60)
        );
        const audioMmStalled = hasMmFastPin ? (mmFastPin < 0.55) : true;
        const audioEgoStalled = egoInfo.hasEgoField ? (egoInfo.egoSpeed < 0.09) : true;
        const audioBurnoutUphillSafe = Boolean(!openRoadRollingUphill || audioTireScreechHot || (hasMmFastPin && mmFastPin < 0.35));
        const audioBurnoutFastCond = Boolean(
          inDrivingContext &&
          egoStuckRecoveryOn &&
          egoUnstuckCooldownSec <= 0 &&
          !k3EngineOff &&
          (allowStuckReverseNow || audioTireScreechFast) &&
          !(sinceCloseBaySec <= 25.0 && !liveDestInH && !wantedRetryNow) &&
          audioWheelspinFast &&
          audioBurnoutUphillSafe &&
          egoInfo.isV33Active &&
          Number(act.r2) >= 0.20 &&
          Number(act.l2) < 0.15 &&
          audioEgoStalled &&
          hasFlowTopNow &&
          flowTopNow < 0.012 &&
          hasMmFastPin &&
          mmFastPin < 0.45 &&
          motion < 1.8
        );
        if (audioBurnoutFastCond) {
          audioBurnoutFastSec += dt;
        } else {
          audioBurnoutFastSec = 0;
        }
        const audioBurnoutFastTriggered = Boolean(audioBurnoutFastCond && (audioBurnoutFastSec + 1e-6) >= 0.35);
        const audioBurnoutBaseCond = Boolean(
          inDrivingContext &&
          egoStuckRecoveryOn &&
          egoUnstuckCooldownSec <= 0 &&
          !k3EngineOff &&
          (allowStuckReverseNow || audioTireScreechHot) &&
          !(sinceCloseBaySec <= 25.0 && !liveDestInH && !wantedRetryNow) &&
          audioWheelspinActive &&
          audioBurnoutUphillSafe &&
          egoInfo.isV33Active &&
          Number(act.r2) >= 0.20 &&
          Number(act.l2) < 0.15 &&
          audioEgoStalled &&
          audioMmStalled &&
          motion < 1.3
        );
        if (audioBurnoutBaseCond) {
          audioBurnoutStuckSec += dt;
        } else {
          audioBurnoutStuckSec = 0;
        }
        const audioBurnoutTriggered = Boolean(
          audioBurnoutFastTriggered ||
          (audioBurnoutBaseCond && (audioBurnoutStuckSec + 1e-6) >= 1.0)
        );
        // v194 + v210 + v213 Stage 2 (#2046 Ultra-Fast 0.18s–0.25s BEV Wall-Pin Impact Reverse):
        //   Path A (all BEV versions): `(wallPin || l5 || blk<=1.25)` + strict zero-minimap stall
        //          (`(flow < 0.010 && mm < 0.45) || (egoSpeed < 0.08 && mm < 0.55)`).
        //   Path B (3D-voxel hard contact, immune to minimap traffic jitter):
        //          `((l5 && (wallPin || bestFwdClearM <= 2.5)) || blk<=1.25)` + `flow < 0.008 && egoSpeed < 0.12`.
        // Triggers crisp 2-phase `pos:ego_stuck_rev` in `0.18s` (`l5`/`audioCrashHard`) or `0.25s` (`wallPin`/`blk<=1.25`)!
        const bevWpNow = readObsBev(obs);
        const bevWpFlag = Boolean(obs.wallPinZeroMotion === true || (bevWpNow && bevWpNow.wallPinZeroMotion === true));
        const bevL5Flag = Boolean(bevWpNow && bevWpNow.l5ContactLocked === true);
        const bevHasCmdClear = Boolean(
          bevWpNow &&
          bevWpNow.cmdArcClearM !== null &&
          bevWpNow.cmdArcClearM !== undefined &&
          Number.isFinite(Number(bevWpNow.cmdArcClearM))
        );
        const bevCmdClearMVal = bevHasCmdClear ? Number(bevWpNow.cmdArcClearM) : 99.0;
        const bevBlk125Flag = Boolean(bevWpNow && bevWpNow.cmdArcBlocked === true && bevHasCmdClear && bevCmdClearMVal <= 1.25);
        const bevBestFwdClearM = (
          bevWpNow &&
          bevWpNow.bestFwdClearM !== null &&
          bevWpNow.bestFwdClearM !== undefined &&
          Number.isFinite(Number(bevWpNow.bestFwdClearM))
        )
          ? Number(bevWpNow.bestFwdClearM)
          : 99.0;
        const bevFsMaxNow = (
          bevWpNow &&
          bevWpNow.frontStaticMax !== null &&
          bevWpNow.frontStaticMax !== undefined &&
          Number.isFinite(Number(bevWpNow.frontStaticMax))
        )
          ? Number(bevWpNow.frontStaticMax)
          : 0.0;
        const bevWpObstacleCorroborated = Boolean(
          bevFsMaxNow >= 0.35 ||
          bevBestFwdClearM <= 2.5 ||
          uC < 0.50 ||
          Math.min(uL, uR) < 0.40
        );
        const bevAnyPinNow = Boolean((bevWpFlag && bevWpObstacleCorroborated) || bevL5Flag || bevBlk125Flag);
        const bevHardContactNow = Boolean(
          bevBlk125Flag ||
          (bevL5Flag && (bevWpFlag || bevBestFwdClearM <= 2.5))
        );
        const bevZeroDispPathA = Boolean(
          (hasFlowTopNow && flowTopNow < 0.010 && hasMmFastPin && mmFastPin < 0.45) ||
          (egoInfo.hasEgoField && egoInfo.egoSpeed < 0.08 && hasMmFastPin && mmFastPin < 0.55)
        );
        const bevZeroDispPathB = Boolean(
          bevHardContactNow &&
          hasFlowTopNow &&
          flowTopNow < 0.008 &&
          (!egoInfo.hasEgoField || egoInfo.egoSpeed < 0.12) &&
          !(hasMmFastPin && mmFastPin >= 8.0 && bevBestFwdClearM >= 3.5 && !bevBlk125Flag)
        );
        const bevUphillSafeNow = Boolean(
          !openRoadRollingProven &&
          (!openRoadRollingUphill || bevHardContactNow)
        );
        const bevWallPinFastBase = Boolean(
          inDrivingContext &&
          egoStuckRecoveryOn &&
          egoUnstuckCooldownSec <= 0 &&
          !k3EngineOff &&
          allowStuckReverseNow &&
          bevUphillSafeNow &&
          !liveDestInH &&
          !(obs.route && obs.route.destInMinimap === true) &&
          sinceCloseBaySec > 25.0 &&
          Number(act.r2) >= 0.22 &&
          Number(act.l2) < 0.15 &&
          bevAnyPinNow &&
          (bevZeroDispPathA || bevZeroDispPathB)
        );
        if (bevWallPinFastBase) {
          bevWallPinFastSec += dt;
        } else {
          bevWallPinFastSec = 0;
        }
        const bevWallPinNeedSec = (bevL5Flag || audioCrashHard) ? 0.18 : 0.25;
        const bevWallPinFastTriggered = Boolean(
          bevWallPinFastBase && (bevWallPinFastSec + 1e-6) >= bevWallPinNeedSec
        );
        // v213 Stage 1 (#2046 Pre-Impact Predictive Throttle Cut < 0.10s):
        // When `cmdArcBlocked && cmdArcClearM <= 1.50m` (no immediate open turn `bestFwdClearM <= 2.20m`) OR
        // `l5ContactLocked` with imminent closing (`closingRateC >= 0.06 || fs >= 0.55 || uC < 0.48 || wallPinZeroMotion`),
        // immediately cut `r2 = 0` in `< 0.10s` (`0.05s` dwell) BEFORE pressing gas into the wall!
        // Evaluated cleanly AFTER `bevWallPinFastBase` reads `act.r2` so Stage 2 0.18s–0.25s reverse is never starved!
        const hasClosingPreImp = obs.closingRateC !== undefined && obs.closingRateC !== null && Number.isFinite(Number(obs.closingRateC));
        const closingPreImp = hasClosingPreImp ? Number(obs.closingRateC) : 0.0;
        const bevNoEscapeArc15 = Boolean(
          bevWpNow &&
          bevWpNow.cmdArcBlocked === true &&
          bevHasCmdClear &&
          bevCmdClearMVal <= 1.50 &&
          bevBestFwdClearM <= 2.20 &&
          (bevFsMaxNow >= 0.45 || uC < 0.50 || (egoInfo.hasEgoField && egoInfo.egoSpeed < 0.12))
        );
        const bevForwardWideOpenClear = Boolean(
          !(bevWpNow && bevWpNow.cmdArcBlocked === true) &&
          uC >= 0.65 && (
            (bevBestFwdClearM >= 3.5 && bevFsMaxNow < 0.25) ||
            (
              bevHasCmdClear &&
              bevCmdClearMVal >= 5.5 &&
              bevBestFwdClearM >= 5.5 &&
              (!Array.isArray(bevWpNow && bevWpNow.fwdArcClearM) || bevWpNow.fwdArcClearM.length < 7 || Number(bevWpNow.fwdArcClearM[3]) >= 5.5) &&
              bevFsMaxNow < 0.50 &&
              (!egoInfo.hasEgoField || egoInfo.egoSpeed < 0.04 || (bevWpNow && bevWpNow.wallPinZeroMotion === true && Number(bevWpNow.egoSpeed) <= 0.05))
            )
          )
        );
        const bevL5ClosingImp = Boolean(
          bevL5Flag &&
          !bevForwardWideOpenClear && (
            closingPreImp >= 0.06 ||
            bevFsMaxNow >= 0.55 ||
            uC < 0.48 ||
            bevWpFlag ||
            bevBestFwdClearM <= 1.80
          )
        );
        const bevParCellsPre = (
          bevWpNow &&
          bevWpNow.parallaxCells !== undefined &&
          bevWpNow.parallaxCells !== null &&
          Number.isFinite(Number(bevWpNow.parallaxCells))
        ) ? Number(bevWpNow.parallaxCells) : 0;
        const bevParFrontMinPre = (
          bevWpNow &&
          bevWpNow.parallaxFrontMinM !== undefined &&
          bevWpNow.parallaxFrontMinM !== null &&
          Number.isFinite(Number(bevWpNow.parallaxFrontMinM))
        ) ? Number(bevWpNow.parallaxFrontMinM) : 99.0;
        const bevParCloseRaw = Boolean(
          inDrivingContext &&
          obs.s1 === "in_vehicle" &&
          !liveDestInH &&
          !(obs.route && obs.route.destInMinimap === true) &&
          sinceCloseBaySec > 25.0 &&
          bevParCellsPre >= 12 &&
          bevParFrontMinPre > 0.10 &&
          bevParFrontMinPre <= 1.80
        );
        if (bevParCloseRaw) {
          bevParallaxCloseDwellSec += dt;
        } else if (!inDrivingContext || obs.s1 !== "in_vehicle" || liveDestInH || (obs.route && obs.route.destInMinimap === true) || sinceCloseBaySec <= 25.0) {
          bevParallaxCloseDwellSec = 0;
        } else {
          bevParallaxCloseDwellSec = Math.max(0, bevParallaxCloseDwellSec - dt * 3.0);
        }
        const bevParallaxClose18 = Boolean(
          bevParCloseRaw &&
          (bevParallaxCloseDwellSec + 1e-6) >= 0.12 &&
          (bevFsMaxNow >= 0.20 || bevBestFwdClearM <= 3.0 || uC < 0.70 || (egoInfo.hasEgoField && egoInfo.egoSpeed < 0.14))
        );
        const bevPreImpactBase = Boolean(
          inDrivingContext &&
          !allDrivingOff &&
          egoStuckRecoveryOn &&
          !k3EngineOff &&
          !bevWallPinFastTriggered &&
          !audioBurnoutTriggered &&
          !fastCrashTriggered &&
          !liveDestInH &&
          !(obs.route && obs.route.destInMinimap === true) &&
          sinceCloseBaySec > 25.0 &&
          Number(act.r2) >= 0.12 &&
          Number(act.l2) < 0.10 &&
          (bevNoEscapeArc15 || bevL5ClosingImp || bevParallaxClose18)
        );
        if (bevPreImpactBase) {
          bevPreImpactSec += dt;
        } else {
          bevPreImpactSec = 0;
        }
        const bevPreImpactTriggered = Boolean(bevPreImpactBase && (bevPreImpactSec + 1e-6) >= 0.05);

        // v217 (#2088 E277 c07..c09):
        // (1) Stage 1 -> Stage 2 Escalation (`bevPreImpactHoldSec >= 0.30s`): stops `bev_pre_impact_cutoff` from
        //     ping-ponging `r2=0 <-> r2=0.95` into the same wall/fence/trailer (`23/31` eps in E277!) AND catches
        //     `l5 && wp && egoSpeed < 0.08 && l2 < 0.35` dead-stops (`c07 f=2572..2692`) even when neural drops `r2=0`!
        // (2) Audio V3.4 `crashImpactPeak1s >= 0.38` + `wp` + `flow < 0.0055` (`0.30s`) immediate post-impact reverse (`c09` pole).
        // (3) Static-wall blocked low-flow pin (`wp && fs >= 0.45 && cmdArcBlocked && flow < 0.0050 && rfd < 3.5`, `0.45s`, `c08` trailer).
        // All 3 verified 0/3,908 frames on ALL 21/21 GOLD corridors & 0/25,466 on ALL 11/11 GOLD sells!
        const bevL5DeadStopBase = Boolean(
          inDrivingContext &&
          egoStuckRecoveryOn &&
          egoUnstuckCooldownSec <= 0 &&
          !k3EngineOff &&
          allowStuckReverseNow &&
          !liveDestInH &&
          !(obs.route && obs.route.destInMinimap === true) &&
          sinceCloseBaySec > 25.0 &&
          bevL5Flag &&
          bevWpFlag &&
          egoInfo.hasEgoField &&
          egoInfo.egoSpeed < 0.08 &&
          Number(act.l2) < 0.35 &&
          (bevFsMaxNow >= 0.50 || bevBestFwdClearM <= 1.50)
        );
        if (bevPreImpactTriggered || bevL5DeadStopBase) {
          bevPreImpactHoldSec += dt;
        } else {
          bevPreImpactHoldSec = Math.max(0, bevPreImpactHoldSec - dt * 1.5);
        }
        const bevPreImpactEscTriggered = Boolean(
          (bevPreImpactTriggered || bevL5DeadStopBase) &&
          egoStuckRecoveryOn &&
          egoUnstuckCooldownSec <= 0 &&
          allowStuckReverseNow &&
          !k3EngineOff &&
          !liveDestInH &&
          !(obs.route && obs.route.destInMinimap === true) &&
          sinceCloseBaySec > 25.0 &&
          (bevPreImpactHoldSec + 1e-6) >= 0.30
        );
        const rawAudPeak = (obs && obs.audio && typeof obs.audio === "object" && obs.audio.active === true) ? obs.audio : null;
        const audioCrashPeak1sNow = (
          rawAudPeak &&
          rawAudPeak.crashImpactPeak1s !== undefined &&
          rawAudPeak.crashImpactPeak1s !== null &&
          Number.isFinite(Number(rawAudPeak.crashImpactPeak1s))
        ) ? Number(rawAudPeak.crashImpactPeak1s) : 0.0;
        const audioCrashWallPinBase = Boolean(
          inDrivingContext &&
          egoStuckRecoveryOn &&
          egoUnstuckCooldownSec <= 0 &&
          !k3EngineOff &&
          allowStuckReverseNow &&
          !liveDestInH &&
          !(obs.route && obs.route.destInMinimap === true) &&
          sinceCloseBaySec > 25.0 &&
          audioCrashPeak1sNow >= 0.38 &&
          Number(act.r2) >= 0.15 &&
          Number(act.l2) < 0.15 &&
          bevWpFlag &&
          hasFlowTopNow &&
          flowTopNow < 0.0055
        );
        if (audioCrashWallPinBase) {
          audioCrashWallPinSec += dt;
        } else {
          audioCrashWallPinSec = 0;
        }
        const audioCrashWallPinTriggered = Boolean(audioCrashWallPinBase && (audioCrashWallPinSec + 1e-6) >= 0.30);
        const hasRfdBevPin = obs.rawFrameDiff !== undefined && obs.rawFrameDiff !== null && Number.isFinite(Number(obs.rawFrameDiff));
        const rfdBevPin = hasRfdBevPin ? Number(obs.rawFrameDiff) : 99.0;
        const bevStaticBlockedPinBase = Boolean(
          inDrivingContext &&
          egoStuckRecoveryOn &&
          egoUnstuckCooldownSec <= 0 &&
          !k3EngineOff &&
          allowStuckReverseNow &&
          !liveDestInH &&
          !(obs.route && obs.route.destInMinimap === true) &&
          sinceCloseBaySec > 25.0 &&
          Number(act.r2) >= 0.15 &&
          Number(act.l2) < 0.15 &&
          bevWpFlag &&
          bevFsMaxNow >= 0.45 &&
          bevWpNow &&
          bevWpNow.cmdArcBlocked === true &&
          hasFlowTopNow &&
          flowTopNow < 0.0050 &&
          hasRfdBevPin &&
          rfdBevPin < 3.5
        );
        if (bevStaticBlockedPinBase) {
          bevStaticBlockedPinSec += dt;
        } else {
          bevStaticBlockedPinSec = 0;
        }
        const bevStaticBlockedPinTriggered = Boolean(bevStaticBlockedPinBase && (bevStaticBlockedPinSec + 1e-6) >= 0.45);
        const bevCbfStallRevTriggered = Boolean(
          bevCbfStallRevArmed &&
          inDrivingContext &&
          egoStuckRecoveryOn &&
          egoUnstuckCooldownSec <= 0 &&
          allowStuckReverseNow &&
          !k3EngineOff &&
          !liveDestInH &&
          !(obs.route && obs.route.destInMinimap === true) &&
          sinceCloseBaySec > 25.0
        );
        const bevFastRevCombined = Boolean(
          bevWallPinFastTriggered ||
          bevPreImpactEscTriggered ||
          audioCrashWallPinTriggered ||
          bevStaticBlockedPinTriggered ||
          bevCbfStallRevTriggered
        );
        const physicalZeroDispPinBase = Boolean(
          inDrivingContext &&
          egoStuckRecoveryOn &&
          egoUnstuckCooldownSec <= 0 &&
          !k3EngineOff &&
          allowStuckReverseNow &&
          !openRoadRollingUphill &&
          sinceCloseBaySec > 25.0 &&
          Number(act.r2) >= 0.25 &&
          Number(act.l2) < 0.15 &&
          hasMmFastPin &&
          mmFastPin < 0.35 &&
          hasFlowTopNow &&
          flowTopNow < 0.008
        );
        if (physicalZeroDispPinBase) {
          physicalZeroDispPinSec += dt;
        } else {
          physicalZeroDispPinSec = 0;
        }
        const physicalZeroDispPinTriggered = Boolean(physicalZeroDispPinBase && (physicalZeroDispPinSec + 1e-6) >= 1.45);
        // v198 P0 (E229 c08..c09 `3 FULL MINUTES` grass/hedge wheelspin stuck at `0.27 mi` 3m from open parking lot!):
        // Spinning tires in grass against a tall green hedge hallucinate `egoSpeed=0.16..0.26` & `mm=1.4..7.2` while
        // `flowMagMean < 0.010 && roadFrac < 0.08 && maxRoad9 < 0.15` (0.08s max on SELL #5, 0.00s on SELL #6!).
        // After >= 3.5s sustained off-road grass/hedge wheelspin, fire escalating 2.8s hard opposite-lock reverse
        // (`|lx| >= 0.85`, short 0.35s straight phase) away from the hedge into the open parking lot!
        const hasRfGrass = obs.roadFrac !== undefined && obs.roadFrac !== null && Number.isFinite(Number(obs.roadFrac));
        const rfGrass = hasRfGrass ? Number(obs.roadFrac) : 1.0;
        let maxR9Grass = 0.0;
        if (Array.isArray(obs.corridorRoad9) && obs.corridorRoad9.length >= 9) {
          for (let gri = 0; gri < 9; gri++) {
            const grv = Number(obs.corridorRoad9[gri]) || 0.0;
            if (grv > maxR9Grass) maxR9Grass = grv;
          }
        }
        const grassHedgeWheelspinBase = Boolean(
          inDrivingContext &&
          egoStuckRecoveryOn &&
          egoUnstuckCooldownSec <= 0 &&
          !k3EngineOff &&
          allowStuckReverseNow &&
          !liveDestInH &&
          !(obs.route && obs.route.destInMinimap === true) &&
          sinceCloseBaySec > 25.0 &&
          Number(act.r2) >= 0.15 &&
          Number(act.l2) < 0.15 &&
          egoInfo.hasEgoField &&
          egoInfo.egoSpeed >= 0.08 &&
          hasFlowTopNow &&
          flowTopNow < 0.010 &&
          hasRfGrass &&
          rfGrass < 0.08 &&
          maxR9Grass < 0.15
        );
        if (grassHedgeWheelspinBase) {
          grassHedgeWheelspinSec += dt;
        } else if ((hasFlowTopNow && flowTopNow >= 0.022) || (hasRfGrass && rfGrass >= 0.20) || !inDrivingContext) {
          grassHedgeWheelspinSec = 0;
        } else {
          grassHedgeWheelspinSec = Math.max(0, grassHedgeWheelspinSec - dt * 1.5);
        }
        const grassHedgeWheelspinTriggered = Boolean(grassHedgeWheelspinBase && (grassHedgeWheelspinSec + 1e-6) >= 3.5);
        // Pit Stop 122 (#985 v115-pit122 Trigger 2 — Zero-OCR Passenger Seat Fast-Probe `pos:passenger_seat_switch_probe`):
        // When `!hasMovedSinceEntry` and pressing throttle/reverse (`r2 >= 0.20 || l2 >= 0.45`) with zero real car
        // displacement (`mmDiff < 1.2` or `flowMagMean < 0.015` immune to minimap flashes/blips like E122 c03!)
        // for `>= 2.2s` (or before first `ego_stuck_rev` when `!engineRunning`), immediately tap K6-clean
        // `dpad_right` (`0.18s`) + `1.1s` settle (max 2 probes, 6s cooldown) to slide to driver seat!
        // v159-pit186 (#1276 E186 c04..c07 7x nighttime highway `pos:passenger_seat_switch_probe` cure!):
        // Suppress zero-OCR passenger-seat probe once `globalThis.__FSM_VEHICLE_EVER_MOVED__ === true` (or moving
        // highway traffic `mm >= 5.5 && motion >= 1.8` where dark night asphalt yields `flow < 0.015`!).
        // Explicit OCR (`換座位`/`觀看`) at top of loop remains 100% intact.
        const zeroDispForPassengerProbe = (hasMmFastPin && mmFastPin < 1.2) ||
          (hasFlowRollTrack && flowRollTrack < 0.015 && (!hasMmFastPin || mmFastPin < 5.5 || motion < 1.8));
        const vehicleEverMovedPass = Boolean(
          hasMovedSinceEntry ||
          globalThis.__FSM_VEHICLE_EVER_MOVED__ === true ||
          (c.preserveHighCenteredState === true && c.vehicleConfirmedDriven === true)
        );
        const passengerStallCond = Boolean(
          inDrivingContext &&
          !vehicleEverMovedPass &&
          !isRealMenuNow &&
          obs.s1 !== "map" &&
          !k3EngineOff &&
          !audioCrashArmed &&
          !(obs.s1 === "on_foot" && !everSawLiveS1InVehAmbient && onFootAmbientRpmStallSec >= 1.5) &&
          !(sinceCloseBaySec <= 25.0 && !liveDestInH && !wantedRetryNow) &&
          passengerSeatProbeCooldownSec <= 0 &&
          passengerSeatProbesUsed < 2 &&
          zeroDispForPassengerProbe &&
          (act.r2 >= 0.20 || act.l2 >= 0.24)
        );
        if (passengerStallCond) {
          passengerProbeStallSec += dt;
        } else if (hasMovedSinceEntry || (!zeroDispForPassengerProbe && (!hasMmFastPin || mmFastPin >= 1.5))) {
          passengerProbeStallSec = 0;
        }
        const needPassengerProbeNow = Boolean(
          passengerStallCond && (
            (passengerProbeStallSec + 1e-6) >= 2.2 ||
            (!obs.engineRunning && fastCrashTriggered)
          )
        );
        if (needPassengerProbeNow) {
          passengerSeatProbesUsed++;
          passengerSeatProbeCooldownSec = 6.0;
          yield* executePassengerSlideToDriver("pos:passenger_seat_switch_probe");
          continue;
        }

        // P1 #4b (#2267) + FSM v225d (#2290 P0): Forward MPC driving feeds stuck watchdogs EXCEPT when
        // MPC is actively executing Phase B 3-point forward commitment with live forward progress!
        const mpcFwdCommitMakingProgress = Boolean(
          latticeMpcState &&
          latticeMpcState.fwdCommitSec > 0 &&
          ((egoInfo.hasEgoField && egoInfo.egoSpeed >= 0.08) || (hasFlowRollTrack && flowRollTrack >= 0.008))
        );
        if (!mpcActiveRevOrPeek && !mpcFwdCommitMakingProgress && (fastCrashTriggered || bevFastRevCombined || audioBurnoutTriggered || physicalZeroDispPinTriggered || grassHedgeWheelspinTriggered || (!openRoadRollingUphill && egoStuckCond && !(sinceCloseBaySec <= 25.0 && !liveDestInH && !wantedRetryNow)))) {
          if (egoStuckCond && !openRoadRollingUphill && !fastCrashTriggered && !bevFastRevCombined && !audioBurnoutTriggered && !physicalZeroDispPinTriggered && !grassHedgeWheelspinTriggered) egoStuckTimer += dt;
          if (fastCrashTriggered || bevFastRevCombined || audioBurnoutTriggered || physicalZeroDispPinTriggered || grassHedgeWheelspinTriggered || egoStuckTimer >= egoStuckSec) {
            if (egoStuckRecoveryOn) {
              // FSM v225d (#2290 P0): Check live BEV reverse budget (`<= 4.5s/15s`), off-asphalt veto (`roadFrac < 0.14`),
              // and `< 2.0m` rear clearance BEFORE launching another `ego_stuck_rev` burst!
              const preTrigBev = readObsBev(obs);
              const preTrigBevLive = Boolean(preTrigBev && preTrigBev.bev3dVoxelActive === true);
              const trigIndoors = Boolean(indoorGarageMpcNow || (latticeMpcState && latticeMpcState.indoorGarageActive === true));
              const hasRfTrig = obs.roadFrac !== undefined && obs.roadFrac !== null && Number.isFinite(Number(obs.roadFrac));
              const rfTrig = hasRfTrig ? Number(obs.roadFrac) : 0.35;
              const trigCmdC = (preTrigBev && preTrigBev.cmdArcClearM !== undefined && preTrigBev.cmdArcClearM !== null && Number.isFinite(Number(preTrigBev.cmdArcClearM))) ? Number(preTrigBev.cmdArcClearM) : 99.0;
              const trigBfc = (preTrigBev && preTrigBev.bestFwdClearM !== undefined && preTrigBev.bestFwdClearM !== null && Number.isFinite(Number(preTrigBev.bestFwdClearM))) ? Number(preTrigBev.bestFwdClearM) : 0.0;
              const trigOpenSign = trigIndoors ? 0 : detectBevOpenFlankExitSign(preTrigBev);
              const trigBestRevM = (preTrigBev && preTrigBev.bestRevClearM !== undefined && preTrigBev.bestRevClearM !== null && Number.isFinite(Number(preTrigBev.bestRevClearM))) ? Number(preTrigBev.bestRevClearM) : 99.0;
              const trigFrontHardBlkWithRearOpen = Boolean(
                preTrigBevLive &&
                preTrigBev.cmdArcBlocked === true &&
                trigBfc < 2.5 &&
                trigBestRevM >= 2.5
              );
              const trigOffAsphaltVeto = Boolean(
                preTrigBevLive &&
                !trigIndoors &&
                !trigFrontHardBlkWithRearOpen &&
                hasRfTrig &&
                rfTrig < 0.14 &&
                !grassHedgeWheelspinTriggered && (
                  (preTrigBev.cmdArcBlocked !== true && trigBfc >= 4.0) ||
                  trigCmdC >= 4.0
                )
              );
              const trigRevBudgetExhausted = Boolean(preTrigBevLive && ((egoRevWindowCumSec + 1e-6) >= 4.15 || (!trigIndoors && (unifiedRevBurstSec + 1e-6) >= 2.30)));
              if (trigOffAsphaltVeto || trigRevBudgetExhausted) {
                const fwdExitSign = trigOpenSign !== 0 ? trigOpenSign : (lastRevSteerUsed >= 0 ? -1 : 1);
                egoStuckTimer = 0;
                fastCrashStuckSec = 0;
                audioBurnoutStuckSec = 0;
                audioBurnoutFastSec = 0;
                physicalZeroDispPinSec = 0;
                bevWallPinFastSec = 0;
                bevPreImpactSec = 0;
                bevPreImpactHoldSec = 0;
                audioCrashWallPinSec = 0;
                bevStaticBlockedPinSec = 0;
                bevCbfStallRevArmed = false;
                bevCbfState.stallRevSec = 0.0;
                unstuckPulloutSteer = clamp(fwdExitSign * 0.95, -0.95, 0.95);
                unstuckPulloutR2 = 0.35;
                unstuckPulloutLeftSec = 2.5;
                act.lx = unstuckPulloutSteer;
                act.r2 = (preTrigBev && preTrigBev.cmdArcBlocked === true && trigCmdC < 2.25) ? 0.0 : 0.35;
                act.l2 = 0.0;
                activeTag = makeTag("ego_unstuck_pullout", toggles, true);
              } else {
              repeatStuckStreak = (sinceLastStuckSec <= 25.0) ? (repeatStuckStreak + 1) : 1;
              sinceLastStuckSec = 0;
              healthyDriveSec = 0;
              let revSteer = C.computeAwayFromCloserHoodSteer(
                uL, uR, obs.corridorDepth9, (unstuckCount % 2 === 0) ? -1 : 1
              );
              let revDur = (fastCrashTriggered || bevFastRevCombined || audioBurnoutTriggered)
                ? Math.max(audioBurnoutTriggered ? 1.50 : 1.35, sinceDestInMinimapSec <= 12.0 ? 1.35 : Math.min(egoUnstuckSec, 1.8))
                : (sinceDestInMinimapSec <= 12.0 ? 1.4 : egoUnstuckSec);
              egoThreePointOpenSign = trigOpenSign;
              // Pit Stop 39 (#635): Cycle Phase-2 steer polarity across consecutive retries (`away/left -> opposite -> straight`)
              // so a minor bumper rub against a box truck never repeats the same wedging angle!
              const polSlot = ((repeatStuckStreak - 1) % 3);
              let curbRevSelected1 = false;
              if (polSlot === 0) {
                const curbSteer1 = computeCurbStraddleOpenRoadRevSteer(obs, uC);
                if (curbSteer1 !== null) {
                  revSteer = curbSteer1;
                  revDur = Math.max(revDur, 2.4);
                  curbRevSelected1 = true;
                  guardrailActiveRevSteer = false;
                }
              }
              if (sinceDestInMinimapSec > 12.0 && polSlot === 1) {
                revDur = Math.max(egoUnstuckSec, 2.8);
                revSteer = everSawGps
                  ? (lastRevSteerUsed >= 0 ? -0.92 : 0.92)
                  : (revSteer >= 0 ? 0.95 : -0.95);
              } else if (sinceDestInMinimapSec > 12.0 && polSlot === 2) {
                revDur = Math.max(egoUnstuckSec, 3.0);
                revSteer = 0.0;
              }
              if (!curbRevSelected1) {
                const grAdj1 = armGuardrailReverseIfNeeded(obs, uL, uR, revSteer, revDur);
                revSteer = grAdj1.revSteer;
                revDur = grAdj1.revDur;
              }
              // v197 P1 (E228 c15 `181 ft` BRAWLS dead-end construction barricade 1m reverse oscillation cure!):
              // Persist consecutive low-displacement reverse streak across 12s slices (`barricadeRevState`):
              // on >=2nd consecutive trigger without 2s of clean street rolling (outside tight Pay 'n' Spray bay doorway),
              // escalate to 2.8s hard opposite-lock reverse (`|lx| >= 0.85`, short 0.35s straight phase) flipping opposite
              // of the previous reverse sign so the vehicle actually pivots out around dead-end barricades!
              barricadeRevState.streak = (Number(barricadeRevState.streak) || 0) + 1;
              barricadeRevState.movedSec = 0;
              const inTightBayForBarricade1 = Boolean(liveDestInH && liveDestDistH <= 0.30);
              barricadeEscActive = false;
              if (grassHedgeWheelspinTriggered) {
                // v198 P0: Off-road grass/hedge wheelspin -> immediate 2.8s hard opposite-lock reverse away from hedge!
                barricadeEscActive = true;
                revDur = Math.max(revDur, 2.8);
                const grassSign = (barricadeRevState.streak >= 2)
                  ? ((Number(barricadeRevState.lastSign) || 1) >= 0 ? -1.0 : 1.0)
                  : (revSteer >= 0 ? 1.0 : -1.0);
                revSteer = clamp(grassSign * Math.max(Math.abs(revSteer), 0.85), -0.95, 0.95);
              } else if (!guardrailActiveRevSteer && barricadeRevState.streak >= 2 && !inTightBayForBarricade1 && (repeatStuckStreak <= 1 || sinceDestInMinimapSec <= 12.0)) {
                barricadeEscActive = true;
                revDur = Math.max(revDur, 2.8);
                const oppBarSign1 = (Number(barricadeRevState.lastSign) || 1) >= 0 ? -1.0 : 1.0;
                const magBar1 = Math.max(Math.abs(revSteer), 0.85);
                revSteer = clamp(oppBarSign1 * magBar1, -0.95, 0.95);
              }
              // FSM v225d (#2290 P0): Under live 3D-voxel BEV, hard-cap single reverse burst to <= 2.5s
              // AND if a wide-open flank exit is detected (`trigOpenSign !== 0`), steer OPPOSITE (`-trigOpenSign * 0.95`)
              // so Phase A swings the nose directly toward the open lot exit!
              if (preTrigBevLive) {
                revDur = Math.min(revDur, 2.5);
                if (trigOpenSign !== 0) {
                  revSteer = -trigOpenSign * 0.95;
                  revDur = Math.min(revDur, 2.2);
                }
              }
              if (Math.abs(revSteer) >= 0.10) {
                barricadeRevState.lastSign = revSteer >= 0 ? 1 : -1;
              }
              unstuckCount++;
              stuckReversesInSlice++;
              lastRevSteerUsed = revSteer;
              egoStuckTimer = 0;
              fastCrashStuckSec = 0;
              audioBurnoutStuckSec = 0;
              audioBurnoutFastSec = 0;
              physicalZeroDispPinSec = 0;
              bevWallPinFastSec = 0;
              bevPreImpactSec = 0;
              bevPreImpactHoldSec = 0;
              audioCrashWallPinSec = 0;
              bevStaticBlockedPinSec = 0;
              bevCbfStallRevArmed = false;
              bevCbfState.stallRevSec = 0.0;
              grassHedgeWheelspinSec = 0;
              openRoadDeadStopSec = 0;
              wallWedgeTimer = 0;
              hoodBlockedPinSec = 0;
          trafficImmuneNosePinSec = 0;
              stuckThrottleSec = 0;
              // v218 (#2097): Before reversing blind outside Pay 'n' Spray bay, hold R3 for 0.45s to measure rear clearance!
              const shouldR3PeekNow = Boolean(
                !isRealMenuNow &&
                obs.s1 === "in_vehicle" &&
                canEmitR3RearPeek(c) &&
                !rearPeekActive &&
                rearPeekCooldownSec <= 0 &&
                !liveDestInH &&
                !(obs.route && obs.route.destInMinimap === true) &&
                sinceCloseBaySec > 25.0 &&
                (!egoInfo.hasEgoField || egoInfo.egoSpeed < 0.14)
              );
              if (shouldR3PeekNow) {
                const prePeekBev = readObsBev(obs);
                rearPeekActive = true;
                rearPeekElapsedSec = dt;
                rearPeekSettleLeftSec = 0;
                rearPeekPendingRevSteer = revSteer;
                rearPeekPendingRevDur = revDur;
                rearPeekMinClearM = 99.0;
                rearPeekMaxFs = 0.0;
                rearPeekLeftSum = 0.0;
                rearPeekRightSum = 0.0;
                rearPeekSampleCount = 0;
                rearPeekMeasuredClearM = null;
                rearPeekSavedFwdBfc = (prePeekBev && prePeekBev.bestFwdClearM !== undefined && prePeekBev.bestFwdClearM !== null && Number.isFinite(Number(prePeekBev.bestFwdClearM)))
                  ? Number(prePeekBev.bestFwdClearM) : 0.0;
                rearPeekSavedFwdSteer = (prePeekBev && prePeekBev.bestArcSteer !== undefined && prePeekBev.bestArcSteer !== null && Number.isFinite(Number(prePeekBev.bestArcSteer)))
                  ? Number(prePeekBev.bestArcSteer) : 0.0;
                act.lx = 0.0;
                act.r2 = 0.0;
                act.l2 = 0.0;
                act.buttons = ["r3"];
                activeTag = makeTag("rear_look_r3_peek", toggles, true);
                emergencyShieldActive = true;
              } else {
                egoUnstuckSteer = revSteer;
                egoUnstuckRevL2 = 0.44;
                egoRevRearStallSec = 0;
                egoRevStartCrashPeak1s = readAudioPeakVal(obs, "crashImpactPeak1s");
                egoRevStartScrapePeak1s = readAudioPeakVal(obs, "scrapePeak1s");
                egoUnstuckElapsedSec = dt;
                egoStartedRevOnAsphalt = Boolean(hasRfTrig && rfTrig >= 0.14);
                egoUnstuckLeftSec = Math.max(0, revDur - dt);
                if (egoUnstuckLeftSec <= 0) {
                  egoUnstuckCooldownSec = egoUnstuckCooldownCfg;
                  egoUnstuckElapsedSec = 0;
                }
                // Phase 1: pure straight reverse (lx=0.0, gentle controlled l2) before turning!
                act.l2 = computeControlledReverseL2(obs, readObsBev(obs), 0.44);
                act.r2 = 0;
                act.lx = guardrailActiveRevSteer ? revSteer : 0.0;
                activeTag = makeTag("ego_stuck_rev", toggles, true);
                emergencyShieldActive = true;
              }
              }
            } else if (!shadowTag) {
              shadowTag = makeTag("ego_stuck_rev", toggles, false);
            }
          }
        } else {
          // NOTE (v188): Only reset `egoStuckTimer` here! `fastCrashStuckSec`, `audioBurnoutStuckSec`,
          // and `openRoadDeadStopSec` manage their own `else` resets above so Hybrid `r2=0.20..0.49`
          // (`egoStuckCond=false`) NEVER wipes them to 0 before they reach their 0.65s/1.0s/1.6s thresholds!
          egoStuckTimer = 0;
          if (bevPreImpactTriggered) {
            // v213 Stage 1 (#2046 Pre-Impact Predictive Throttle Cut < 0.10s) + v217 open-arc steer preference:
            // Stop pressing gas (`r2 = 0`) BEFORE wall impact; apply mutually-exclusive brake only if rolling (`egoSpeed >= 0.14`)!
            act.r2 = 0.0;
            if (egoInfo.hasEgoField && egoInfo.egoSpeed >= 0.14 && fwdBrakeCooldownSec <= 0) {
              act.l2 = Number(clamp(0.45 + 0.35 * (1.0 - Math.min(bevCmdClearMVal, 1.50) / 1.50), 0.45, 0.80).toFixed(3));
            } else {
              act.l2 = 0.0;
            }
            const preImpArcSteer = (bevWpNow && bevWpNow.bestArcSteer !== undefined && bevWpNow.bestArcSteer !== null && Number.isFinite(Number(bevWpNow.bestArcSteer)))
              ? Number(bevWpNow.bestArcSteer) : 0.0;
            if (Math.abs(preImpArcSteer) >= 0.20 && bevBestFwdClearM >= 2.0) {
              act.lx = Number(clamp(preImpArcSteer * 0.78, -0.80, 0.80).toFixed(4));
            } else if (bevWpNow && bevWpNow.leftClearM !== undefined && bevWpNow.rightClearM !== undefined &&
                Number.isFinite(Number(bevWpNow.leftClearM)) && Number.isFinite(Number(bevWpNow.rightClearM)) &&
                Math.abs(Number(bevWpNow.rightClearM) - Number(bevWpNow.leftClearM)) >= 0.50) {
              act.lx = Number(bevWpNow.rightClearM) >= Number(bevWpNow.leftClearM) ? 0.65 : -0.65;
            }
            activeTag = makeTag("bev_pre_impact_cutoff", toggles, true);
            emergencyShieldActive = true;
          } else if (
            inDrivingContext &&
            !allDrivingOff &&
            !emergencyShieldActive &&
            egoStuckRecoveryOn &&
            !k3EngineOff &&
            !liveDestInH &&
            !(obs.route && obs.route.destInMinimap === true) &&
            sinceCloseBaySec > 25.0 &&
            Number(act.r2) >= 0.15 &&
            Number(act.l2) < 0.10 &&
            bevWpNow &&
            bevWpNow.cmdArcBlocked === true &&
            bevHasCmdClear &&
            bevCmdClearMVal <= 2.50 &&
            bevBestFwdClearM >= 3.50 &&
            bevFsMaxNow >= 0.40 &&
            uC < 0.80
          ) {
            // v217 (#2088 E277 c09 f=2946..2949 metal pole): Proactive close-range open-arc escape steer!
            // When steering INTO a blocked obstacle (`<= 2.5m, fs >= 0.40`) while an open `>= 3.5m` escape arc exists
            // on the opposite side (`bestArcSteer * act.lx <= 0`), steer onto `bestArcSteer` & cap throttle (`r2 <= 0.32`, `l2 = 0`)!
            const escArcSteer = (bevWpNow.bestArcSteer !== undefined && bevWpNow.bestArcSteer !== null && Number.isFinite(Number(bevWpNow.bestArcSteer)))
              ? Number(bevWpNow.bestArcSteer) : 0.0;
            if (Math.abs(escArcSteer) >= 0.25 && (escArcSteer * (Number(act.lx) || 0.0)) <= 0.0) {
              act.lx = Number(clamp(escArcSteer * 0.78, -0.80, 0.80).toFixed(4));
              // FSM v222..v225h (#2150/#2325): Hold Band A hard r2 === 0.0 coast at <= 2.25m while steering cleanly onto open escape arc!
              act.r2 = bevCmdClearMVal <= 2.25 ? 0.0 : Number(Math.min(Number(act.r2), 0.24).toFixed(4));
              act.l2 = 0.0;
              activeTag = makeTag("bev_arc_escape_steer", toggles, true);
              emergencyShieldActive = true;
            }
          }
        }

        // Rule G: bumperUnstuck (V3.0 fallback ONLY when V3.3 egoStuckRecovery is not active — prevents false reverse at motion 1.2..3.0!)
        const useLegacyBumperFallback = !(egoInfo.isV33Active && egoStuckRecoveryOn) && !mpcActiveRevOrPeek;
        const pinnedThrottle =
          useLegacyBumperFallback &&
          !egoStuckCond &&
          inDrivingContext &&
          unstuckCooldownSec <= 0 &&
          egoUnstuckCooldownSec <= 0 &&
          act.l2 < 0.2 &&
          act.r2 > 0.2 &&
          (Boolean(obs.engineRunning) || motion >= 0.20) &&
          motion < bumperStuckMotionThresh;
        if (pinnedThrottle) {
          stuckThrottleSec += dt;
          const needStuckSec = uC < 0.45 ? bumperStuckBlockedSec : bumperStuckSec;
          if (stuckThrottleSec >= needStuckSec) {
            if (toggles.bumperUnstuck) {
              if (Math.abs(uL - uR) >= 0.05) {
                unstuckSteer = uL < uR ? -0.75 : 0.75;
              } else {
                unstuckSteer = (unstuckCount % 2 === 0) ? -0.75 : 0.75;
              }
              unstuckCount++;
              stuckReversesInSlice++;
              bumperRevRearStallSec = 0;
              bumperRevStartCrashPeak1s = readAudioPeakVal(obs, "crashImpactPeak1s");
              bumperRevStartScrapePeak1s = readAudioPeakVal(obs, "scrapePeak1s");
              unstuckElapsedSec = dt;
              unstuckLeftSec = Math.max(0, bumperUnstuckSec - dt);
              stuckThrottleSec = 0;
              wallWedgeTimer = 0;
              hoodBlockedPinSec = 0;
          trafficImmuneNosePinSec = 0;
              // Phase 1 (first 0.85s): pure straight gentle reverse before turning!
              act.l2 = computeControlledReverseL2(obs, readObsBev(obs), 0.44);
              act.r2 = 0;
              act.lx = 0.0;
              activeTag = makeTag("bumper_unstuck", toggles, true);
              emergencyShieldActive = true;
            } else if (!shadowTag) {
              shadowTag = makeTag("bumper_unstuck", toggles, false);
            }
          }
        } else if (!useLegacyBumperFallback || motion >= bumperStuckMotionThresh || !inDrivingContext || act.l2 >= 0.2 || act.r2 <= 0.2) {
          stuckThrottleSec = 0;
        }
      } else {
        egoStuckTimer = 0;
        fastCrashStuckSec = 0;
        audioBurnoutStuckSec = 0;
        audioBurnoutFastSec = 0;
        physicalZeroDispPinSec = 0;
        bevWallPinFastSec = 0;
        bevPreImpactSec = 0;
        bevParallaxCloseDwellSec = 0;
        bevPreImpactHoldSec = 0;
        audioCrashWallPinSec = 0;
        bevStaticBlockedPinSec = 0;
        openRoadDeadStopSec = 0;
        if (motion >= bumperStuckMotionThresh || !inDrivingContext) {
          stuckThrottleSec = 0;
        }
      }

      // Pit Stop 37 (#621) + Epoch 38 Mid-Run Hotfix #1 (30fps-in-54Hz duplicate-frame immunity!):
      // At Zero-Leak 54Hz on a 30fps PS5 game, ~50% of frames are duplicate frames with `rawFrameDiff = 0.07..0.25`
      // while the alternate frames show real world motion (`rawFrameDiff = 5.5..8.5`, `motion = 4..18`).
      // Therefore: ANY single tick with `rawFrameDiff >= 3.2` OR `motion >= 5.5` grants a 0.65s movement grace window
      // and IMMEDIATELY resets `burnoutPinSec = 0`! Only when BOTH `rawFrameDiff < 2.2` AND `motion < 3.5` stay low
      // continuously for 4.0s (no real 30fps delta >= 3.2 in 4.0s, exact c08 palm-tree burnout pin signature!)
      // do we trigger 2-phase straight-back `L2 = 0.90` `pos:ego_stuck_rev`!
      const hasRawFrameDiffNow = obs.rawFrameDiff !== undefined && obs.rawFrameDiff !== null && Number.isFinite(Number(obs.rawFrameDiff));
      const rawFrameDiffNow = hasRawFrameDiffNow ? Number(obs.rawFrameDiff) : 99.0;
      const hoodBlockedBurnout = uC < 0.45 || Math.min(uL, uR) < 0.32;
      const allowBurnoutRevNow = Boolean(hoodBlockedBurnout || obs.engineRunning || recentHotwireGraceSec > 0 || vehicleConfirmedDriven || overheadCamGpsSec >= 1.0 || egoCarCrossModalLatch);
      if (hasRawFrameDiffNow && (rawFrameDiffNow >= 3.2 || motion >= 5.5)) {
        burnoutHighDiffGraceSec = 0.65;
        burnoutPinSec = 0;
      } else if (burnoutHighDiffGraceSec > 0) {
        burnoutHighDiffGraceSec = Math.max(0, burnoutHighDiffGraceSec - dt);
      }
      if (inDrivingContext && egoStuckRecoveryOn && !(sinceCloseBaySec <= 25.0 && !liveDestInH && !wantedRetryNow) && egoUnstuckLeftSec <= 0 && unstuckLeftSec <= 0 && egoUnstuckCooldownSec <= 0 && !k3EngineOff) {
        if (openRoadRollingProven) {
          burnoutPinSec = 0;
        } else if (burnoutHighDiffGraceSec <= 0 && act.r2 >= 0.25 && act.l2 < 0.20 && hasRawFrameDiffNow && rawFrameDiffNow < 2.2 && motion < 3.5 && allowBurnoutRevNow) {
          burnoutPinSec += dt;
          if (burnoutPinSec >= 4.0) {
            repeatStuckStreak = (sinceLastStuckSec <= 25.0) ? (repeatStuckStreak + 1) : 1;
            sinceLastStuckSec = 0;
            healthyDriveSec = 0;
            let revSteerB = C.computeAwayFromCloserHoodSteer(
              uL, uR, obs.corridorDepth9, (unstuckCount % 2 === 0) ? -1 : 1
            );
            let revDurB = Math.max(egoUnstuckSec, 2.6);
            // Pit Stop 39 (#635): Cycle Phase-2 polarity (`away/left -> opposite -> straight`) on burnout-pin retries too!
            const polSlotB = ((repeatStuckStreak - 1) % 3);
            let curbRevSelectedB = false;
            if (polSlotB === 0) {
              const curbSteerB = computeCurbStraddleOpenRoadRevSteer(obs, uC);
              if (curbSteerB !== null) {
                revSteerB = curbSteerB;
                curbRevSelectedB = true;
                guardrailActiveRevSteer = false;
              }
            }
            if (polSlotB === 1) {
              revDurB = Math.max(revDurB, 2.8);
              revSteerB = lastRevSteerUsed >= 0 ? -0.92 : 0.92;
            } else if (polSlotB === 2) {
              revDurB = Math.max(revDurB, 3.0);
              revSteerB = 0.0;
            }
            if (!curbRevSelectedB) {
              const grAdjB = armGuardrailReverseIfNeeded(obs, uL, uR, revSteerB, revDurB);
              revSteerB = grAdjB.revSteer;
              revDurB = grAdjB.revDur;
            }
            // v197 P1: Mirror cross-slice escalating 2.8s hard opposite-lock barricade reverse on burnout-pin retries too!
            barricadeRevState.streak = (Number(barricadeRevState.streak) || 0) + 1;
            barricadeRevState.movedSec = 0;
            const inTightBayForBarricadeB = Boolean(liveDestInH && liveDestDistH <= 0.30);
            barricadeEscActive = false;
            if (!guardrailActiveRevSteer && barricadeRevState.streak >= 2 && !inTightBayForBarricadeB && (repeatStuckStreak <= 1 || sinceDestInMinimapSec <= 12.0)) {
              barricadeEscActive = true;
              revDurB = Math.max(revDurB, 2.8);
              const oppBarSignB = (Number(barricadeRevState.lastSign) || 1) >= 0 ? -1.0 : 1.0;
              const magBarB = Math.max(Math.abs(revSteerB), 0.85);
              revSteerB = clamp(oppBarSignB * magBarB, -0.95, 0.95);
            }
            if (Math.abs(revSteerB) >= 0.10) {
              barricadeRevState.lastSign = revSteerB >= 0 ? 1 : -1;
            }
            unstuckCount++;
            stuckReversesInSlice++;
            lastRevSteerUsed = revSteerB;
            egoUnstuckSteer = revSteerB;
            egoUnstuckRevL2 = 0.44;
            egoRevRearStallSec = 0;
            egoRevStartCrashPeak1s = readAudioPeakVal(obs, "crashImpactPeak1s");
            egoRevStartScrapePeak1s = readAudioPeakVal(obs, "scrapePeak1s");
            egoUnstuckElapsedSec = dt;
            egoUnstuckLeftSec = Math.max(0, revDurB - dt);
            if (egoUnstuckLeftSec <= 0) {
              egoUnstuckCooldownSec = egoUnstuckCooldownCfg;
              egoUnstuckElapsedSec = 0;
            }
            gpsUturnLeftSec = 0;
            gpsUturnRevLeftSec = 0;
            burnoutPinSec = 0;
            burnoutHighDiffGraceSec = 0;
            egoStuckTimer = 0;
            wallWedgeTimer = 0;
            hoodBlockedPinSec = 0;
          trafficImmuneNosePinSec = 0;
            stuckThrottleSec = 0;
            // Phase 1 (first 0.85s): pure straight-back gentle controlled reverse, then Phase 2 full steer!
            act.l2 = computeControlledReverseL2(obs, readObsBev(obs), 0.44);
            act.r2 = 0;
            act.lx = 0.0;
            activeTag = makeTag("ego_stuck_rev", toggles, true);
            emergencyShieldActive = true;
          }
        }
      } else if (egoUnstuckLeftSec > 0 || unstuckLeftSec > 0) {
        burnoutPinSec = 0;
      }

      // On-Foot Impostor Guard (#435 Fix b + Pit Stop 6 Sky/Hoodie Punch Fix):
      // Case A (glass bridge / patio): `lowerCenterVehFrac < 0.08 && vehFrac < 0.08 && motion < 0.60` for >= 4.0s.
      // Case B (Epoch 6 c03/c04 sky/hoodie R2-punching trap): `lowerCenterVehFrac < 0.05 && vehFrac < 0.05 && max(corridorRoad9) < 0.05 && !gpsDetected`
      //   for >= 5.0s REGARDLESS of `motion` (on-foot R2 punching creates motion=1.5..7.5 while ZERO car & ZERO road exist on screen!).
      const hasVehSemSeg = obs.vehFrac !== undefined && Number(obs.vehFrac) >= 0 &&
        obs.lowerCenterVehFrac !== undefined && Number(obs.lowerCenterVehFrac) >= 0;
      const hasRoadSemSeg = Array.isArray(obs.corridorRoad9) && obs.corridorRoad9.length === 9;
      let maxRoad9 = 0.0;
      if (hasRoadSemSeg) {
        for (let ri = 0; ri < 9; ri++) {
          const rv = Number(obs.corridorRoad9[ri]);
          if (Number.isFinite(rv) && rv > maxRoad9) maxRoad9 = rv;
        }
      }
      // Pit Stop 38 (#628 Fix B — c07 40ft sailboat hijack guard):
      // Sailing a boat/yacht on Biscayne Bay reads `s1 === "on_foot"` + `minimapGpsConf >= 0.35` (or active driving)
      // with ZERO road pixels (`maxRoad9 < 0.02`)! After >= 15.0s on open water, steer briefly toward shallowest
      // shoreline bin and tap K6-clean `triangle` (`pos:abandon_boat_for_land`) instead of trying to sail to Pay 'n' Spray!
      // (Note: Anti-Theft Self-Driving EV instant breakout now runs at top of loop before `evade_police_sf` and `s1 === "menu"` exit!)

      // Pit Stop 90 (#865/#867/#868) + Pit Stop 96 (#890 E96 c03/c06 Blue Ocelot & Dark Sedan False-Bailout Fix!):
      // Gate the `personalCarVisible` `true -> false` drop bailout so it ONLY fires when:
      //  (a) `egoRedFrac >= 0.12 || egoOwnRedSuvRisk === true` (actually a red vehicle — NEVER eject a blue/black/silver/white sedan!), AND
      //  (b) `personalCarNearOnFootSec` was armed during a genuine sustained `on_foot` period (`>= 2.0s` `on_foot`, NOT a `0.5s` `s1` flicker mid-drive!).
      // Immediately clear stale `__PERSONAL_CAR_NEAR_TICKS__` once seated in a confirmed non-red sedan!
      const pcDriveNow = (C && typeof C.readPersonalCarMinimap === "function") ? C.readPersonalCarMinimap(obs) : null;
      const egoClsNow = (C && typeof C.inspectEgoVehicleClass === "function") ? C.inspectEgoVehicleClass(obs) : null;
      if (obs.s1 === "on_foot") {
        sustainedOnFootSec += dt;
        if (sustainedOnFootSec >= 2.0) {
          confirmedLowSedanSec = 0;
          boardedNonRedVehicleSec = 0;
          confirmedStolenSedanInSeat = false;
          globalThis.__CONFIRMED_LOW_SEDAN_SLICE_SEC__ = 0;
          globalThis.__BOARDED_NON_RED_CAR_SEC__ = 0;
          globalThis.__CONFIRMED_STOLEN_SEDAN_IN_SEAT__ = false;
          resetRevAndFenceDetourState();
        }
        if (sustainedOnFootSec >= 2.0 && pcDriveNow && pcDriveNow.visible && pcDriveNow.distNorm < 0.35) {
          personalCarNearOnFootSec = 3.0;
        } else if (personalCarNearOnFootSec > 0) {
          personalCarNearOnFootSec = Math.max(0, personalCarNearOnFootSec - dt);
        }
        personalCarVanishedOnBoard = false;
      } else if (obs.s1 === "in_vehicle") {
        sustainedOnFootSec = 0;
        const evNonRedNow = (obs.traffic && obs.traffic.egoVehicle && typeof obs.traffic.egoVehicle === "object") ? obs.traffic.egoVehicle : null;
        const hasRedFracNonRed = Boolean(evNonRedNow && evNonRedNow.egoRedFrac !== undefined && evNonRedNow.egoRedFrac !== null && Number.isFinite(Number(evNonRedNow.egoRedFrac)));
        const covNonRedNow = (obs.traffic && Number.isFinite(Number(obs.traffic.egoCarCoverage))) ? Number(obs.traffic.egoCarCoverage) : 0.0;
        if (
          obs.traffic && obs.traffic.egoCarVisible === true &&
          covNonRedNow >= 0.35 &&
          hasRedFracNonRed && Number(evNonRedNow.egoRedFrac) < 0.06 &&
          evNonRedNow.egoOwnRedSuvRisk !== true
        ) {
          boardedNonRedVehicleSec = Math.min(60.0, boardedNonRedVehicleSec + dt);
          globalThis.__BOARDED_NON_RED_CAR_SEC__ = boardedNonRedVehicleSec;
        }
        if (egoClsNow && egoClsNow.isConfirmedNonRedSedan) {
          confirmedLowSedanSec = Math.min(60.0, confirmedLowSedanSec + dt);
          globalThis.__CONFIRMED_LOW_SEDAN_SLICE_SEC__ = confirmedLowSedanSec;
          whiteBoxWallDriveSec = 0;
          personalCarNearOnFootSec = 0;
          personalCarVanishedOnBoard = false;
          globalThis.__PERSONAL_CAR_NEAR_TICKS__ = 0;
        } else if (personalCarNearOnFootSec > 0 && pcDriveNow && pcDriveNow.hasField) {
          if (!pcDriveNow.visible && egoClsNow && egoClsNow.redEvidenceForPersonalCar) {
            personalCarVanishedOnBoard = true;
          } else {
            personalCarNearOnFootSec = 0;
            personalCarVanishedOnBoard = false;
          }
        }
      } else {
        sustainedOnFootSec = 0;
      }
      // v134-pit159 (#1116 E159 c01 f=1253..1273) + v154-pit181 (#1234/#1235 E181 c06->c07 f=6 `$1,530` green sedan cure!):
      // Once Pay 'n' Spray Map Card confirmed this vehicle is a stolen sellable sedan (`confirmedStolenSedanInSeat`:
      // `出售價值` + `註冊費`, ZERO `已登記`/`沒有興趣`/`MAPCARD_HEAVY_RE`) OR we continuously drove a confirmed low
      // non-red sedan (`confirmedLowSedanSec >= 1.5s`), suppress geometry-only `egoTallBoxy` / `egoTopY` bailout spikes
      // caused by parked cars / passing vans overlapping our hood! Explicit work/trailer/own-banner OCR & Red SUV still bail.
      const commercialIsGeometryOnly = Boolean(
        egoClsNow &&
        egoClsNow.unsellableCommercial &&
        !egoClsNow.heavyWorkPrompt &&
        !egoClsNow.trailerDetachPrompt &&
        !egoClsNow.ownRedSuv
      );
      const sedanImmuneToPassingBoxyOverlap = Boolean(
        commercialIsGeometryOnly &&
        (confirmedStolenSedanInSeat || confirmedLowSedanSec >= 1.5)
      );
      // v138-pit163 (#1129 E163 c07 f=3633 `$9,000` blue `冒險家 野牛` taillight false bailout cure):
      // Once Pay 'n' Spray Map Card confirmed this vehicle is a stolen sellable car (`confirmedStolenSedanInSeat`,
      // `出售價值` + `註冊費`, ZERO `已登記`) OR we drove a confirmed non-red sedan with active Pay 'n' Spray GPS for
      // `>= 15.0s`, suppress visual-only nighttime red brake-light/taillight `egoOwnRedSuvRisk` bailouts!
      const immuneToNightTaillightRedSuv = Boolean(
        confirmedStolenSedanInSeat ||
        (confirmedLowSedanSec >= 15.0 && everSawGps)
      );
      // v144-pit170 (#1173 E170 c02/c03 Giant White Box-Truck Rear-Wall Bailout — Iron Law #1!):
      // When driving a towering solid-white cargo box truck, SemSeg misclassifies the flat white rear cargo door
      // filling center-screen as road (`avgR9 >= 0.80`) with `vehFrac <= 0.06`, `egoCarCoverage <= 0.08`, and
      // `uC <= 0.36` WHILE moving at road speed (`minimapDiff >= 1.5`) — 0 frames on real sedans (`E170 c02` black
      // sedan = 0f vs `c02` box truck = 146f, `c03` box truck = 319f!). Strictly gated by `!confirmedStolenSedanInSeat
      // && confirmedLowSedanSec < 1.5` so real sedans NEVER false-trigger!
      const hasExpVfWb = obs.vehFrac !== undefined && obs.vehFrac !== null && Number.isFinite(Number(obs.vehFrac));
      const hasMmWb = obs.minimapDiff !== undefined && obs.minimapDiff !== null && Number.isFinite(Number(obs.minimapDiff));
      const r9Wb = Array.isArray(obs.corridorRoad9) && obs.corridorRoad9.length >= 9 ? obs.corridorRoad9 : null;
      let avgR9Wb = 0;
      if (r9Wb) {
        for (let wi = 0; wi < 9; wi++) avgR9Wb += (Number(r9Wb[wi]) || 0);
        avgR9Wb /= 9.0;
      }
      const hoodWb = Array.isArray(obs.upperHoodLCR) && obs.upperHoodLCR.length >= 3 ? obs.upperHoodLCR : [0.85, 0.85, 0.85];
      const covWb = (obs.traffic && Number.isFinite(Number(obs.traffic.egoCarCoverage))) ? Number(obs.traffic.egoCarCoverage) : 0.0;
      const whiteBoxWallNow = Boolean(
        !allDrivingOff &&
        (obs.s1 === "in_vehicle" || (causalVehicleLatched && obs.s1 === "on_foot" && (Number(obs.minimapGpsConf) || 0) >= 0.45)) &&
        !confirmedStolenSedanInSeat &&
        confirmedLowSedanSec < 1.5 &&
        hasExpVfWb && Number(obs.vehFrac) <= 0.06 &&
        covWb <= 0.08 &&
        Number(hoodWb[1]) <= 0.36 &&
        r9Wb && avgR9Wb >= 0.80 &&
        hasMmWb && Number(obs.minimapDiff) >= 1.5
      );
      if (whiteBoxWallNow) {
        whiteBoxWallDriveSec += dt;
      } else {
        whiteBoxWallDriveSec = Math.max(0, whiteBoxWallDriveSec - dt * 0.25);
      }
      const whiteBoxTruckBailoutNow = whiteBoxWallDriveSec >= 2.0;
      const evBleedChk = (obs.traffic && obs.traffic.egoVehicle && typeof obs.traffic.egoVehicle === "object") ? obs.traffic.egoVehicle : null;
      const curRedFracBail = (evBleedChk && evBleedChk.egoRedFrac !== undefined && evBleedChk.egoRedFrac !== null && Number.isFinite(Number(evBleedChk.egoRedFrac)))
        ? Number(evBleedChk.egoRedFrac)
        : 1.0;
      const visualOnlyOwnRedTrigger = Boolean(
        !whiteBoxTruckBailoutNow &&
        !personalCarVanishedOnBoard &&
        egoClsNow &&
        egoClsNow.ownRedSuv &&
        !egoClsNow.heavyWorkPrompt &&
        !egoClsNow.unsellableCommercial
      );
      // FSM v225f (#2304 P0 #2 — E290 c02/c03 silver 卡林奧蘭德 SUV neighbor Red SUV bleed cure):
      // Once seated inside a confirmed non-red vehicle (`boardedNonRedVehicleSec >= 0.8s` at `redF < 0.06`),
      // a passing/parked neighbor Red SUV bleeding `redF = 0.29..0.32` for 0.5s MUST NOT eject us!
      // Require BOTH `egoRedFrac >= 0.38` AND `>= 1.50s` continuous visual confirmation on boarded non-red cars
      // (while freshly boarded Red SUVs with `boardedNonRedVehicleSec < 0.8s` STILL bail instantly in `0.50s`!).
      const nonRedNeighborBleedSuppressed = Boolean(
        visualOnlyOwnRedTrigger &&
        boardedNonRedVehicleSec >= 0.8 &&
        curRedFracBail < 0.38
      );
      const ownOrNonSedanNow = Boolean(
        !allDrivingOff &&
        !nonRedNeighborBleedSuppressed && (
          whiteBoxTruckBailoutNow || (
            obs.s1 === "in_vehicle" && (
              (personalCarVanishedOnBoard && !immuneToNightTaillightRedSuv) ||
              (egoClsNow && (
                (egoClsNow.ownRedSuv && !immuneToNightTaillightRedSuv) ||
                (egoClsNow.unsellableCommercial && !sedanImmuneToPassingBoxyOverlap)
              ))
            )
          )
        )
      );
      const ownOrNonSedanNeedSec = (visualOnlyOwnRedTrigger && boardedNonRedVehicleSec >= 0.8) ? 1.50 : 0.50;
      if (ownOrNonSedanNow) {
        // Pit Stop 94 (#883) + v144-pit170: Instant bailout on explicit forklift/bulldozer OCR OR sustained white box-truck rear-wall!
        ownOrNonSedanEgoSec += ((egoClsNow && egoClsNow.heavyWorkPrompt) || whiteBoxTruckBailoutNow) ? Math.max(dt, 0.50) : dt;
        if ((ownOrNonSedanEgoSec + 1e-6) >= ownOrNonSedanNeedSec) {
          ownOrNonSedanEgoSec = 0;
          whiteBoxWallDriveSec = 0;
          confirmedLowSedanSec = 0;
          boardedNonRedVehicleSec = 0;
          globalThis.__CONFIRMED_LOW_SEDAN_SLICE_SEC__ = 0;
          globalThis.__BOARDED_NON_RED_CAR_SEC__ = 0;
          resetRevAndFenceDetourState();
          personalCarNearOnFootSec = 0;
          globalThis.__PERSONAL_CAR_NEAR_TICKS__ = 0;
          const isOwnProtect = Boolean(!whiteBoxTruckBailoutNow && (personalCarVanishedOnBoard || (egoClsNow && egoClsNow.ownRedSuv)));
          causalVehicleLatched = false;
          vehicleConfirmedDriven = false;
          return {
            ok: true,
            reason: "own_car_or_nonsedan_bailout",
            ownCarProtected: isOwnProtect,
            unsellableCommercial: Boolean(whiteBoxTruckBailoutNow || (egoClsNow && egoClsNow.unsellableCommercial)),
            s1: obs.s1,
            needsHotwire: false,
            causalVehicleLatched: false,
            vehicleConfirmedDriven: false,
            interventions: interventions + 1,
            elapsed: elapsed,
          };
        }
      } else {
        ownOrNonSedanEgoSec = 0;
      }

      // v135-pit160 (#1119 E160 c06/c07 LOMBIKE Rental Bicycle Dismount Bailout — User Iron Law #1!)
      // + v149-pit176 (#1202 E176 c03 f=0..325): Suppress roadside `LOMBIKE` rental-rack billboard OCR when seated
      // inside a confirmed car body (`confirmedStolenSedanInSeat` or `egoVisBike && egoCovBike >= 0.25 && vf >= 0.14`)
      // so driving a real sellable sedan past a LOMBIKE stand NEVER triggers a false `bicycle_dismount_bailout`!
      const rawBikeOcrNow = Boolean(C && typeof C.detectBicycleOcr === "function" && C.detectBicycleOcr(obs));
      const hasMmBike = obs.minimapDiff !== undefined && obs.minimapDiff !== null && Number.isFinite(Number(obs.minimapDiff));
      const mmBike = hasMmBike ? Number(obs.minimapDiff) : 0.0;
      const egoCovBike = (obs.traffic && Number.isFinite(Number(obs.traffic.egoCarCoverage))) ? Number(obs.traffic.egoCarCoverage) : 0.0;
      const egoVisBike = Boolean(obs.traffic && obs.traffic.egoCarVisible === true);
      const hasLiveVehFracBike = obs.vehFrac !== undefined && obs.vehFrac !== null && Number.isFinite(Number(obs.vehFrac));
      const insideRealCarBodyForBike = Boolean(
        confirmedStolenSedanInSeat ||
        (egoVisBike && egoCovBike >= 0.25 && (!hasLiveVehFracBike || Number(obs.vehFrac) >= 0.14))
      );
      const bikeOcrNow = Boolean(rawBikeOcrNow && !insideRealCarBodyForBike);
      const lowLowerCenterBikeOk = (obs.lowerCenterVehFrac === undefined || obs.lowerCenterVehFrac === null || !Number.isFinite(Number(obs.lowerCenterVehFrac)))
        ? true
        : (Number(obs.lowerCenterVehFrac) <= 0.05);
      const zeroCarBodyOnRoadMove = Boolean(
        hasLiveVehFracBike &&
        Number(obs.vehFrac) <= 0.08 &&
        lowLowerCenterBikeOk &&
        !egoVisBike &&
        egoCovBike < 0.22 &&
        (Number(obs.minimapGpsConf) || 0) < 0.35 &&
        (egoInfo.egoSpeed >= 0.14 || (hasMmBike && mmBike >= 1.8) || (act.r2 >= 0.20 && motion >= 1.5)) &&
        (!hasRoadSemSeg || maxRoad9 >= 0.15)
      );
      if (!allDrivingOff && inDrivingContext && (bikeOcrNow || zeroCarBodyOnRoadMove)) {
        bicycleRiderSec += bikeOcrNow ? Math.max(dt, 0.40) : dt;
        const bikeTriggerNow = bikeOcrNow ? ((bicycleRiderSec + 1e-6) >= 0.35) : ((bicycleRiderSec + 1e-6) >= 2.0);
        if (bikeTriggerNow) {
          bicycleRiderSec = 0;
          confirmedLowSedanSec = 0;
          globalThis.__CONFIRMED_LOW_SEDAN_SLICE_SEC__ = 0;
          let bDis = 0;
          while (bDis < 0.35 && elapsed < durationSec && ctx.obs && ctx.obs.s1 !== "menu" && ctx.obs.s1 !== "map") {
            yield { lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0, buttons: ["triangle"], stage: "door_prompt_triangle", tag: "pos:bicycle_dismount_bailout" };
            const bdt = stepDt(ctx.obs);
            bDis += bdt;
            elapsed += bdt;
          }
          causalVehicleLatched = false;
          vehicleConfirmedDriven = false;
          return {
            ok: true,
            reason: "bicycle_dismount_bailout",
            unsellableBicycle: true,
            s1: (ctx.obs && ctx.obs.s1) || "on_foot",
            needsHotwire: false,
            causalVehicleLatched: false,
            vehicleConfirmedDriven: false,
            interventions: interventions + 1,
            elapsed: elapsed,
          };
        }
      } else if (egoVisBike || (hasVehSemSeg && (Number(obs.vehFrac) >= 0.14 || Number(obs.lowerCenterVehFrac) >= 0.18))) {
        bicycleRiderSec = 0;
      } else if (bicycleRiderSec > 0) {
        bicycleRiderSec = Math.max(0, bicycleRiderSec - dt * 0.5);
      }

      // Pit Stop 85 (#842) + Pit Stop 101 (#906 E101 c07/c08 High-Speed Open-Ocean Yacht `何蘭達 托藍` Cure!):
      // When surrounded by water with no road ahead (`(wA+wL+wR) >= 1.35 && roadAhead <= 0.12`), fire K6-clean `△`
      // (`pos:boat_minimap_abandon`) + inland steer at `>= 2.0s` (docked `mm < 6.0`) OR `>= 2.5s` sustained EVEN AT
      // HIGH SPEED (`mm >= 6.0` cruising open ocean!) and EVEN if open-ocean `landConf` drops low (with `!wantedRetryNow`
      // guard against police flash)!
      const mgBoat = (obs.minimapGeo && typeof obs.minimapGeo === "object") ? obs.minimapGeo : null;
      const mgBoatConf = mgBoat ? Number(mgBoat.landConf) : 0;
      const mgBoatWA = mgBoat ? (Number(mgBoat.waterAhead) || 0) : 0;
      const mgBoatWL = mgBoat ? (Number(mgBoat.waterLeft) || 0) : 0;
      const mgBoatWR = mgBoat ? (Number(mgBoat.waterRight) || 0) : 0;
      const mgBoatWaterSum = mgBoatWA + mgBoatWL + mgBoatWR;
      const mgBoatRoadAhead = mgBoat ? (Number(mgBoat.roadAhead) || 0) : 1.0;
      // v156-pit183 (#1250 E183 c06 f=1150..1403 1★ Blue Police-Siren Flash Boat-Bailout Cure!):
      // During 1★ red/blue siren minimap flashes, `landConf` alternates `0.00` (red) <-> `0.30..0.88` with saturated
      // `wA=1.00, wL=1.00, wR=1.00` (blue) while driving a dry downtown sedan (`gps=1.0, rf=0.22, maxRoad9=0.65`)!
      // Suppress `boat_minimap_abandon` on `wantedRetryNow`, `landConf<=0.01` within `4.0s`, land-driving proof
      // (`gps>=0.45 && (rf>=0.14 || maxRoad9>=0.35)`), or saturated blue flash on dry asphalt!
      if (mgBoat && Number.isFinite(mgBoatConf) && mgBoatConf <= 0.01) {
        boatZeroLandConfRecentSec = 4.0;
      } else if (boatZeroLandConfRecentSec > 0) {
        boatZeroLandConfRecentSec = Math.max(0, boatZeroLandConfRecentSec - dt);
      }
      const hasRfBoat = obs.roadFrac !== undefined && obs.roadFrac !== null && Number.isFinite(Number(obs.roadFrac));
      const rfBoat = hasRfBoat ? Number(obs.roadFrac) : 0.0;
      const landDrivingProofBoat = Boolean(
        (Number(obs.minimapGpsConf) || 0) >= 0.45 &&
        ((hasRfBoat && rfBoat >= 0.14) || maxRoad9 >= 0.35)
      );
      const blueSirenSaturatedBoat = Boolean(mgBoatWA >= 0.95 && mgBoatWL >= 0.95 && mgBoatWR >= 0.90);
      const sirenFlashSpoofBoat = Boolean(
        wantedRetryNow ||
        boatZeroLandConfRecentSec > 0 ||
        landDrivingProofBoat ||
        (blueSirenSaturatedBoat && ((hasRfBoat && rfBoat >= 0.10) || maxRoad9 >= 0.25))
      );
      const hasMmBoat = obs.minimapDiff !== undefined && obs.minimapDiff !== null && Number.isFinite(Number(obs.minimapDiff));
      const mmBoat = hasMmBoat ? Number(obs.minimapDiff) : 0.0;
      const openOceanWaterValid = Boolean(
        !sirenFlashSpoofBoat && (
          (Number.isFinite(mgBoatConf) && mgBoatConf >= 0.25) ||
          (mgBoatWaterSum >= 2.10 && mgBoatRoadAhead <= 0.05)
        )
      );
      const inBoatMinimapNow = Boolean(
        (obs.s1 === "in_vehicle" || (inDrivingContext && (Number(obs.minimapGpsConf) || 0) >= 0.20)) &&
        openOceanWaterValid &&
        mgBoatWaterSum >= 1.35 &&
        mgBoatRoadAhead <= 0.12
      );
      if (inBoatMinimapNow) {
        boatMinimapGeoSec += dt;
        const triggerBoatAbandon =
          ((boatMinimapGeoSec + 1e-6) >= 2.0 && (!hasMmBoat || mmBoat < 6.0)) ||
          (boatMinimapGeoSec + 1e-6) >= 2.5;
        if (triggerBoatAbandon) {
          boatMinimapGeoSec = 0;
          const landB = Number.isFinite(Number(mgBoat.landBearing)) ? Number(mgBoat.landBearing) : 0.0;
          const landSignB = Math.abs(landB) >= 0.15 ? (landB >= 0 ? 1.0 : -1.0) : ((Number(mgBoat.waterRight) || 0) >= (Number(mgBoat.waterLeft) || 0) ? -1.0 : 1.0);
          let btri = 0;
          while (btri < 0.35 && elapsed < durationSec && ctx.obs && ctx.obs.s1 !== "menu" && ctx.obs.s1 !== "map") {
            yield {
              lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0,
              buttons: ["triangle"],
              stage: "door_prompt_triangle",
              tag: "pos:boat_minimap_abandon",
            };
            const bdt = stepDt(ctx.obs);
            btri += bdt;
            elapsed += bdt;
          }
          let binl = 0;
          while (binl < 1.2 && elapsed < durationSec && ctx.obs && ctx.obs.s1 !== "menu" && ctx.obs.s1 !== "map") {
            yield {
              lx: landSignB * 0.85, ly: -0.65, rx: landSignB * 0.42, ry: 0, r2: 0, l2: 0,
              buttons: [],
              stage: "on_foot",
              tag: "pos:boat_minimap_inland",
            };
            const idtB = stepDt(ctx.obs);
            binl += idtB;
            elapsed += idtB;
          }
          causalVehicleLatched = false;
          vehicleConfirmedDriven = false;
          return {
            ok: true,
            reason: "boat_minimap_abandoned",
            s1: (ctx.obs && ctx.obs.s1) || "on_foot",
            needsHotwire: false,
            causalVehicleLatched: false,
            vehicleConfirmedDriven: false,
            interventions: interventions + 1,
            elapsed: elapsed,
          };
        }
      } else {
        boatMinimapGeoSec = 0;
      }

      const onWaterCraftNow = Boolean(
        inDrivingContext &&
        obs.s1 === "on_foot" &&
        hasRoadSemSeg &&
        maxRoad9 < 0.02 &&
        (gpsActiveNow || (Number(obs.minimapGpsConf) || 0) >= 0.35 || (Number(obs.vehFrac) || 0) >= 0.08)
      );
      if (onWaterCraftNow) {
        boatOnWaterSec += dt;
        if (boatOnWaterSec >= boatAbandonSec) {
          boatOnWaterSec = 0;
          // Brief 1.2s beach steer toward shallowest shore bin (K6-clean driving)
          let bt = 0;
          while (bt < 1.2 && elapsed < durationSec && ctx.obs && ctx.obs.s1 !== "menu" && ctx.obs.s1 !== "map") {
            const d9b = Array.isArray(ctx.obs.corridorDepth9) && ctx.obs.corridorDepth9.length === 9
              ? ctx.obs.corridorDepth9 : [0.8, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8];
            let shIdx = 4;
            let shDepth = 2.0;
            for (let bi = 0; bi < 9; bi++) {
              const dv = Number(d9b[bi]);
              if (Number.isFinite(dv) && dv > 0.12 && dv < shDepth) { shDepth = dv; shIdx = bi; }
            }
            const shoreLx = Math.max(-0.85, Math.min(0.85, (shIdx - 4) * 0.22));
            yield { lx: Number(shoreLx.toFixed(3)), ly: 0, rx: 0, ry: 0, r2: 0.45, l2: 0, buttons: [], stage: "driving", tag: makeTag("beach_boat_toward_shore", toggles, true) };
            const bdt = stepDt(ctx.obs);
            bt += bdt;
            elapsed += bdt;
          }
          // K6-clean triangle exit off watercraft (`door_prompt_triangle`)
          let tt = 0;
          while (tt < 0.30 && elapsed < durationSec && ctx.obs && ctx.obs.s1 !== "menu" && ctx.obs.s1 !== "map") {
            yield { lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0, buttons: ["triangle"], stage: "door_prompt_triangle", tag: makeTag("abandon_boat_for_land", toggles, true) };
            const tdt = stepDt(ctx.obs);
            tt += tdt;
            elapsed += tdt;
          }
          let sw = 0;
          while (sw < 0.45 && elapsed < durationSec && ctx.obs && ctx.obs.s1 !== "menu" && ctx.obs.s1 !== "map") {
            yield { lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0, buttons: [], stage: "on_foot", tag: makeTag("abandon_boat_wait", toggles, true) };
            const wdt = stepDt(ctx.obs);
            sw += wdt;
            elapsed += wdt;
          }
          causalVehicleLatched = false;
          vehicleConfirmedDriven = false;
          return {
            ok: true,
            reason: "abandoned_watercraft",
            s1: (ctx.obs && ctx.obs.s1) || "on_foot",
            needsHotwire: false,
            causalVehicleLatched: false,
            interventions: interventions + 1,
            elapsed: elapsed,
          };
        }
      } else if (obs.s1 === "in_vehicle" || maxRoad9 >= 0.10) {
        boatOnWaterSec = 0;
      }
      const noCarOnScreen = hasVehSemSeg &&
        inDrivingContext &&
        !vehicleConfirmedDriven &&
        (act.r2 >= 0.30 || act.l2 >= 0.24) &&
        Number(obs.lowerCenterVehFrac) < 0.08 &&
        Number(obs.vehFrac) < 0.08;
      const lowMotionImpostor = Boolean(noCarOnScreen && motion < 0.60);
      const skyPunchImpostor = Boolean(
        noCarOnScreen &&
        hasRoadSemSeg &&
        Number(obs.lowerCenterVehFrac) < 0.05 &&
        Number(obs.vehFrac) < 0.05 &&
        maxRoad9 < 0.05 &&
        !obs.gpsDetected
      );
      if (lowMotionImpostor || skyPunchImpostor) {
        falseInVehImpostorSec += dt;
        const impostorNeedSec = lowMotionImpostor ? 4.0 : 5.0;
        if ((falseInVehImpostorSec + 1e-6) >= impostorNeedSec) {
          causalVehicleLatched = false;
          return {
            ok: true,
            reason: "false_in_vehicle_on_foot",
            s1: "on_foot",
            needsHotwire: false,
            causalVehicleLatched: false,
            vehicleConfirmedDriven: false,
            skyPunchImpostor: skyPunchImpostor,
            interventions: interventions,
            elapsed: elapsed,
          };
        }
      } else {
        falseInVehImpostorSec = 0;
      }

      // Pit Stop 29 (#580 ep29 c06/c07 192s punch-motion impostor / passing-traffic dead-engine guard):
      // Even when air-punching on foot or passing traffic inflates `motion` to 1.6..6.4, if `!engineRunning && !vehicleConfirmedDriven
      // && !gpsActiveNow && egoSpeed < 0.12 && act.r2 >= 0.40` leaves `upperHoodLCR` frozen (< 0.06 drift) for >= 10.0s,
      // bail out (`false_in_vehicle_on_foot` if `s1==="on_foot"`, else `k3_needs_hotwire` to ignite/abandon)!
      const punchOrDeadFrozenNow = Boolean(
        inDrivingContext &&
        !obs.engineRunning &&
        !vehicleConfirmedDriven &&
        !gpsActiveNow &&
        recentHotwireGraceSec <= 0 &&
        egoInfo.hasEgoField &&
        egoInfo.egoSpeed < 0.12 &&
        act.r2 >= 0.25 &&
        act.l2 < 0.10
      );
      if (punchOrDeadFrozenNow) {
        if (!frozenPunchAnchor) {
          frozenPunchAnchor = [uL, uC, uR];
          frozenPunchImpostorSec = 0;
        } else {
          const pDrift = (Math.abs(uL - frozenPunchAnchor[0]) + Math.abs(uC - frozenPunchAnchor[1]) + Math.abs(uR - frozenPunchAnchor[2])) / 3.0;
          if (pDrift >= 0.06) {
            frozenPunchAnchor = [uL, uC, uR];
            frozenPunchImpostorSec = 0;
          } else {
            frozenPunchImpostorSec += dt;
            if ((frozenPunchImpostorSec + 1e-6) >= 10.0) {
              frozenPunchAnchor = null;
              frozenPunchImpostorSec = 0;
              if (obs.s1 === "on_foot") {
                causalVehicleLatched = false;
                vehicleConfirmedDriven = false;
                return {
                  ok: true,
                  reason: "false_in_vehicle_on_foot",
                  s1: "on_foot",
                  needsHotwire: sawK3,
                  causalVehicleLatched: false,
                  vehicleConfirmedDriven: false,
                  interventions: interventions,
                  elapsed: elapsed,
                };
              }
              sawK3 = true;
              if (exitOnK3) {
                return {
                  ok: true,
                  reason: "k3_needs_hotwire",
                  needsHotwire: true,
                  openHoodDeadEngine: true,
                  frozenSceneDeadEngine: true,
                  causalVehicleLatched: causalVehicleLatched,
                  interventions: interventions,
                  elapsed: elapsed,
                };
              }
            }
          }
        }
      } else {
        frozenPunchAnchor = null;
        frozenPunchImpostorSec = 0;
      }

      // First-Principles Open-Hood Dead-Engine Detection (#422 1a):
      // If pressing forward throttle (`act.r2 >= 0.18 && act.l2 < 0.20`) yields zero motion (`motion < 0.25`)
      // for >= 2.0s while the road ahead is WIDE OPEN (`uC >= 0.45 && Math.min(uL, uR) >= 0.32`) AND `!obs.engineRunning`,
      // the car is UN-IGNITED (NOT wall-wedged!). Trigger `k3_needs_hotwire` immediately instead of reversing!
      const hoodBlockedByObstacle = uC < 0.45 || Math.min(uL, uR) < 0.32;
      const openHoodDeadEngineNow = Boolean(
        inDrivingContext &&
        obs.s1 === "in_vehicle" &&
        !hoodBlockedByObstacle &&
        !obs.engineRunning &&
        globalThis.__FSM_VEHICLE_EVER_MOVED__ !== true &&
        !midDriveNearPayNSprayHudOpt &&
        recentHotwireGraceSec <= 0 &&
        act.r2 >= 0.18 &&
        act.l2 < 0.20 &&
        motion < 0.25
      );
      if (openHoodDeadEngineNow) {
        openHoodDeadEngineSec += dt;
        if ((openHoodDeadEngineSec + 1e-6) >= 2.0) {
          openHoodDeadEngineSec = 0;
          wallWedgeTimer = 0;
          egoStuckTimer = 0;
          sawK3 = true;
          if (exitOnK3) {
            return {
              ok: true,
              reason: "k3_needs_hotwire",
              needsHotwire: true,
              openHoodDeadEngine: true,
              causalVehicleLatched: causalVehicleLatched,
              interventions: interventions,
              elapsed: elapsed,
            };
          }
          // Standalone opt_a_toggle_shield (exitOnK3=false): solve (R) ignition directly with 20.0 chase-cam spin guard!
          const ignRes = yield* ctx.call("qte_lockpick", {
            isIgnitionAttempt: true,
            exitOnInVehicle: false,
            allowBlindIgnitionSweep: true,
            falseRingMotionThresh: 20.0,
            falseRingAbortSec: 0.45,
            waitRingTimeoutSec: 0.4,
            timeoutSec: 12.0,
          });
          resetHcAfterIgnition();
          recentHotwireGraceSec = 20.0;
          elapsed += (ignRes && Number(ignRes.elapsed)) ? Number(ignRes.elapsed) : dt;
          continue;
        }
      } else {
        openHoodDeadEngineSec = 0;
      }

      // v145-pit172 (#1181 E172 c02/c04 50s Un-Ignited `$9,590` `亞班尼 騎兵 XL` & `OTH` Van Zero-Flow Dead-Engine Cure!):
      // Immune to 1★ siren-spoofed `minimapDiff=5..22`, spoofed `egoSpeed=0.45`, `bSteer l2=0.35..0.73` braking,
      // passing traffic `motion=2..5`, AND stale `obs.engineRunning=true`!
      // Whenever `flowMagMean < 0.018` AND `upperHoodLCR` stays frozen (`drift < 0.085`) while NOT nose-buried in a
      // `<0.30` wall (`uC >= 0.30 && max(uL,uR) >= 0.35`) and pedals are commanded (OR explicit `®` ring OCR appears!)
      // for `>= 2.8s` (or `1.4s` with explicit `®` OCR!) before `vehicleConfirmedDriven`, trigger `k3_needs_hotwire`
      // (`(R)` sweep -> `○` mash fallback) immediately instead of sitting motionless for 50s!
      // v152-pit179 (#1222 E179 c06): Exclude swim prompt OCR (`潛水 ®` / `浮上水面`).
      // v181-no-false-lockpick-in-running-car (#1532 E211 c15 `對絕品瑞巴拉 GTS 有興趣`, `0.25 mi`):
      // 1) Exclude Map/Pause legend OCR (`重新置®` = Vision OCR misread of `重新置中 (R3)` lingering 1.5s after closing Map!)
      //    and require standalone isolated `®` token (preserving `Pit Stop 172` `["®", "亞班尼", "騎兵 XL"]`!).
      // 2) Never accumulate `zeroFlowDeadEngineSec` (without standalone `®`) when the car is visually moving under dark
      //    overpass shadows (`motion >= 3.8` OR `rawFrameDiff >= 1.5 && motion >= 2.0`, preserving `Pit Stop 172` `mot=2.8, rfd=0.12`!).
      const SWIM_RING_EXCL_RE = /潛水|浮上|上浮|游泳/;
      const MAP_CARD_RING_EXCL_RE = /重新置|給點顏色噴漆店|出售價值|註冊費|對[\s\S]{0,16}有興趣|服務時間|新增標記|設定目的地|移除目的地|關閉選單|改裝商店|加油站|洗車中心/;
      const STANDALONE_R_RING_RE = /(?:^|[\s(（\[])®(?:$|[\s)）\]])/;
      const ocrRingSamples = Array.isArray(obs.v3LiveOCRSample) ? obs.v3LiveOCRSample : [];
      const hasSwimOcrForRingExcl = Boolean(
        ocrRingSamples.some((s) => SWIM_RING_EXCL_RE.test(String(s || ""))) ||
        (typeof obs.ocrText === "string" && SWIM_RING_EXCL_RE.test(obs.ocrText)) ||
        (typeof obs.hudText === "string" && SWIM_RING_EXCL_RE.test(obs.hudText))
      );
      const hasMapOcrForRingExcl = Boolean(
        (C && typeof C.detectPauseOrMapMenuOcr === "function" && C.detectPauseOrMapMenuOcr(obs)) ||
        ocrRingSamples.some((s) => MAP_CARD_RING_EXCL_RE.test(String(s || ""))) ||
        (typeof obs.ocrText === "string" && MAP_CARD_RING_EXCL_RE.test(obs.ocrText)) ||
        (typeof obs.hudText === "string" && MAP_CARD_RING_EXCL_RE.test(obs.hudText))
      );
      const hasRingOcrNow = Boolean(
        !hasSwimOcrForRingExcl && !hasMapOcrForRingExcl && (
          ocrRingSamples.some((s) => STANDALONE_R_RING_RE.test(String(s || ""))) ||
          (typeof obs.ocrText === "string" && STANDALONE_R_RING_RE.test(obs.ocrText)) ||
          (typeof obs.hudText === "string" && STANDALONE_R_RING_RE.test(obs.hudText))
        )
      );
      const visuallyMovingUnderShadowNow = Boolean(
        !hasRingOcrNow && (
          motion >= 3.8 ||
          (hasRawFrameDiffNow && rawFrameDiffNow >= 1.5 && motion >= 2.0)
        )
      );
      if ((hasFlowTopNow && flowTopNow >= 0.025) || visuallyMovingUnderShadowNow) {
        zeroFlowDeadEngineSec = 0;
        zeroFlowDeadEngineAnchor = null;
      } else if (
        inDrivingContext &&
        !allDrivingOff &&
        (exitOnK3 || !obs.engineRunning || hasRingOcrNow) &&
        recentHotwireGraceSec <= 0 &&
        obs.s1 !== "menu" &&
        obs.s1 !== "map" &&
        hasFlowTopNow &&
        flowTopNow < 0.018 &&
        ((!vehicleConfirmedDriven && !hasMovedSinceEntry && globalThis.__FSM_VEHICLE_EVER_MOVED__ !== true && !midDriveNearPayNSprayHudOpt) || (hasRingOcrNow && flowTopNow < 0.016)) &&
        uC >= 0.30 &&
        Math.max(uL, uR) >= 0.35 &&
        (act.r2 >= 0.12 || act.l2 >= 0.22 || (egoInfo.egoSpeed >= 0.15 && flowTopNow < 0.016) || hasRingOcrNow)
      ) {
        if (!zeroFlowDeadEngineAnchor) {
          zeroFlowDeadEngineAnchor = [uL, uC, uR];
          zeroFlowDeadEngineSec = 0;
        } else {
          const zfDrift = (Math.abs(uL - zeroFlowDeadEngineAnchor[0]) + Math.abs(uC - zeroFlowDeadEngineAnchor[1]) + Math.abs(uR - zeroFlowDeadEngineAnchor[2])) / 3.0;
          if (zfDrift >= 0.085) {
            zeroFlowDeadEngineAnchor = [uL, uC, uR];
            zeroFlowDeadEngineSec = 0;
          } else {
            zeroFlowDeadEngineSec += hasRingOcrNow ? (dt * 2.0) : dt;
            if ((zeroFlowDeadEngineSec + 1e-6) >= 2.8) {
              zeroFlowDeadEngineSec = 0;
              zeroFlowDeadEngineAnchor = null;
              openHoodDeadEngineSec = 0;
              wallWedgeTimer = 0;
              egoStuckTimer = 0;
              sawK3 = true;
              if (exitOnK3) {
                return {
                  ok: true,
                  reason: "k3_needs_hotwire",
                  needsHotwire: true,
                  openHoodDeadEngine: true,
                  zeroFlowDeadEngine: true,
                  causalVehicleLatched: causalVehicleLatched,
                  interventions: interventions,
                  elapsed: elapsed,
                };
              }
              const zfIgnRes = yield* ctx.call("qte_lockpick", {
                isIgnitionAttempt: true,
                exitOnInVehicle: false,
                allowBlindIgnitionSweep: true,
                falseRingMotionThresh: 20.0,
                falseRingAbortSec: 0.45,
                waitRingTimeoutSec: 0.4,
                timeoutSec: 12.0,
              });
              resetHcAfterIgnition();
              recentHotwireGraceSec = 20.0;
              elapsed += (zfIgnRes && Number(zfIgnRes.elapsed)) ? Number(zfIgnRes.elapsed) : dt;
              continue;
            }
          }
        }
      } else {
        zeroFlowDeadEngineSec = Math.max(0, zeroFlowDeadEngineSec - dt * 0.5);
      }

      // Layer 2 — First-Principles Universal Frozen-Scene Dead-Engine Backstop (Epoch 3 open-road + Epoch 7 nose-in parked SUV fix!):
      // Immune to moving tree shadows, car roof colors, night lighting, passing traffic spikes, AND stale `obs.engineRunning === true`!
      // - Open road (`!hoodBlockedByObstacle`): pressing R2 >= 0.35 with frozen hood & motion < 1.2 for >= 5.0s -> `(R)` ignition!
      // - Nose-in parked stall (`0.32 <= uC < 0.45 && min(uL,uR) >= 0.28`, e.g. Epoch 7 Maroon SUV uC=0.40 facing parking curb):
      //   if BOTH forward (R2) AND reverse (L2) leave `upperHoodLCR` frozen (`meanAbsDiff < 0.085`) with `motion < 1.2` for >= 4.5s
      //   AND >= 1 unstuck reverse failed (`unstuckCount >= 1`), engine is DEAD -> `(R)` ignition immediately!
      //   (Deep pillar wedges `uC < 0.32` still keep full 3-stage escalating reverse!)
      const d4Frozen = (Array.isArray(obs.corridorDepth9) && obs.corridorDepth9.length === 9 && Number.isFinite(Number(obs.corridorDepth9[4])))
        ? Number(obs.corridorDepth9[4])
        : uC;
      const stallFacingCurb = hoodBlockedByObstacle && uC >= 0.35 && Math.min(uL, uR) >= 0.35 && d4Frozen >= 0.30;
      // Pit Stop 10 Fix (Epoch 10 c06 Orange Ryder Pickup root cause!):
      // When `exitOnK3 && obs.s1 === "in_vehicle" && motion < 0.28`, NEVER drop `frozenEligible` during
      // `pos:ego_stuck_rev` (`l2=0.85`) or `pos:ego_unstuck_pullout` (`r2=0.55`) on an open hood (`!hoodBlockedByObstacle`)
      // or parking stall (`stallFacingCurb`)! Otherwise Rule G0/G1 firing every 1.5s wipes `frozenLowMotionSec` back to 0
      // forever when `obs.engineRunning` is stale `true`. On a genuinely running car, reverse moves the car & resets via
      // hoodDrift/motion; on a dead engine, BOTH forward & reverse stay frozen -> triggers `(R)` hotwire cleanly at ~5s!
      const allowRevFrozen = Boolean(
        exitOnK3 &&
        inDrivingContext &&
        motion < 0.28 &&
        (act.r2 >= 0.30 || act.l2 >= 0.24)
      );
      const overheadCamGpsNow = overheadCamGpsSec >= 1.0;
      const frozenEligible = Boolean(
        inDrivingContext &&
        !overheadCamGpsNow &&
        !vehicleConfirmedDriven &&
        !hasMovedSinceEntry &&
        globalThis.__FSM_VEHICLE_EVER_MOVED__ !== true &&
        !midDriveNearPayNSprayHudOpt &&
        recentHotwireGraceSec <= 0 &&
        (
          (!hoodBlockedByObstacle && egoUnstuckLeftSec <= 0 && unstuckLeftSec <= 0 && act.r2 >= 0.25 && act.l2 < 0.10) ||
          ((!hoodBlockedByObstacle || stallFacingCurb) && allowRevFrozen)
        )
      );
      if (frozenEligible) {
        if (!frozenSceneAnchor) {
          frozenSceneAnchor = [uL, uC, uR];
          frozenLowMotionSec = 0;
          sustainedHighMotionSec = 0;
        } else {
          const hoodDrift = (Math.abs(uL - frozenSceneAnchor[0]) + Math.abs(uC - frozenSceneAnchor[1]) + Math.abs(uR - frozenSceneAnchor[2])) / 3.0;
          if (hoodDrift >= 0.085) {
            frozenSceneAnchor = [uL, uC, uR];
            frozenLowMotionSec = 0;
            sustainedHighMotionSec = 0;
          } else if (motion >= 2.2) {
            sustainedHighMotionSec += dt;
            if (sustainedHighMotionSec >= 2.5) {
              frozenSceneAnchor = [uL, uC, uR];
              frozenLowMotionSec = 0;
              sustainedHighMotionSec = 0;
            }
          } else if (motion < 1.2) {
            sustainedHighMotionSec = 0;
            frozenLowMotionSec += dt;
            const needFrozenSec = hoodBlockedByObstacle ? 4.5 : 5.0;
            if ((frozenLowMotionSec + 1e-6) >= needFrozenSec && (!hoodBlockedByObstacle || unstuckCount >= 1)) {
              frozenSceneAnchor = null;
              frozenLowMotionSec = 0;
              sustainedHighMotionSec = 0;
              egoStuckTimer = 0;
              fastCrashStuckSec = 0;
              openRoadDeadStopSec = 0;
              wallWedgeTimer = 0;
              sawK3 = true;
              if (exitOnK3) {
                return {
                  ok: true,
                  reason: "k3_needs_hotwire",
                  needsHotwire: true,
                  openHoodDeadEngine: true,
                  frozenSceneDeadEngine: true,
                  causalVehicleLatched: causalVehicleLatched,
                  interventions: interventions,
                  elapsed: elapsed,
                };
              }
              const fIgnRes = yield* ctx.call("qte_lockpick", {
                isIgnitionAttempt: true,
                exitOnInVehicle: false,
                allowBlindIgnitionSweep: true,
                falseRingMotionThresh: 20.0,
                falseRingAbortSec: 0.45,
                waitRingTimeoutSec: 0.3,
                timeoutSec: 12.0,
              });
              resetHcAfterIgnition();
              recentHotwireGraceSec = 18.0;
              elapsed += (fIgnRes && Number(fIgnRes.elapsed)) ? Number(fIgnRes.elapsed) : dt;
              continue;
            }
          }
        }
      } else {
        frozenSceneAnchor = null;
        frozenLowMotionSec = 0;
        sustainedHighMotionSec = 0;
      }

      // Rule G1: Zero-Motion Wall-Wedge Reverse (triggers even if passing traffic inflates egoSpeed > 0.05,
      // even if close pillar lowers corridor cmdR2 below 0.50, and even if stationary upper_hood_pullout is pushing into a pillar!)
      // Gated (#422 1a): when engineRunning !== true and no recent hotwire ran, ONLY accumulate wall-wedge when
      // an actual obstacle blocks the hood (`uC < 0.45 || Math.min(uL, uR) < 0.32`) so un-ignited cars never reverse-loop!
      // Suppressed briefly during confirmed Pay 'n' Spray indoor bay pull-in right after arrival GPS clears.
      const stage5DestGarageClose = Boolean(
        obs.route && typeof obs.route === "object" &&
        obs.route.destInMinimap === true &&
        Number.isFinite(Number(obs.route.destDistNorm)) &&
        Number(obs.route.destDistNorm) < 0.22 &&
        (obs.s1 === "indoors" || uC >= 0.26)
      );
      const suppressGarageBayReverse = Boolean((inGarageBayTransition && everSawGps && gpsClearedSec <= 4.0) || stage5DestGarageClose);
      const allowWallWedgeOnHood = Boolean(hoodBlockedByObstacle || obs.engineRunning || recentHotwireGraceSec > 0 || vehicleConfirmedDriven || overheadCamGpsNow || egoCarCrossModalLatch);
      const isActiveReverseNow = activeTag === "pos:ego_stuck_rev" || activeTag === "pos:bumper_unstuck";
      // Tree-Canopy / Sidewalk Trunk Pin (Epoch 4 c04_35s fix!): rustling leaves give motion 1.2..2.5 while
      // egoSpeed < 0.08 and nose is buried (uC < 0.35) -> escalate to 3-point turn reverse after 2.5s!
      const treeCanopyPinCond = Boolean(
        !isActiveReverseNow &&
        !suppressGarageBayReverse &&
        inDrivingContext &&
        egoInfo.isV33Active &&
        Math.max(egoUnstuckCooldownSec, unstuckCooldownSec) <= 0 &&
        act.r2 >= 0.25 &&
        act.l2 < 0.15 &&
        uC < 0.35 &&
        egoInfo.egoSpeed < 0.08 &&
        motion < 2.8
      );
      if (treeCanopyPinCond) {
        treeCanopyPinSec += dt;
      } else {
        treeCanopyPinSec = 0;
      }
      // User Feedback #508 Fix 3: Sustained Hood-Blocked Reverse Trigger (High-Motion Wall-Pin Blindspot!)
      // Fires even when wheelspin/traffic/bushes give motion=2.5..15.0 OR upper_hood_brake/proactive_depth_avoid oscillates:
      // uC < 0.28 && egoSpeed < 0.14 persisting >= 1.5s while seated & running -> full 2.5s 2-phase straight-back-first reverse!
      const sustainedHoodPinCond = Boolean(
        !isActiveReverseNow &&
        !suppressGarageBayReverse &&
        inDrivingContext &&
        (obs.engineRunning || recentHotwireGraceSec > 0 || vehicleConfirmedDriven || egoCarCrossModalLatch) &&
        Math.max(egoUnstuckCooldownSec, unstuckCooldownSec) <= 0 &&
        uC < 0.28 &&
        egoInfo.egoSpeed < 0.14
      );
      if (sustainedHoodPinCond) {
        hoodBlockedPinSec += dt;
      } else {
        hoodBlockedPinSec = 0;
      }
      // Pit Stop 41 (#644 Fix A — c05 68s..76s median palm-trunk nose-pin with passing downtown taxis):
      // Passing taxis spoof `motion >= 5.5` & jitter `upperHoodLCR`, defeating burnoutPinSec & sideFencePin!
      // When pressing forward (`act.r2 >= 0.35 && act.l2 < 0.20`) with `egoSpeed < 0.16` AND
      // (`uC >= 0.70 || Math.max(uL, uC, uR) >= 0.78 || uC < 0.35`) continuously for >= 2.2s
      // (100% immune to background traffic `motion`!), immediately fire 2-phase `pos:ego_stuck_rev` (L2 = 0.90)!
      const r4Now = (Array.isArray(obs.corridorRoad9) && obs.corridorRoad9.length === 9 && Number.isFinite(Number(obs.corridorRoad9[4])))
        ? Number(obs.corridorRoad9[4])
        : 0.50;
      const offRoadOrTrafficMotion = (r4Now < 0.25 || uC < 0.35 || motion >= 4.0);
      const trafficImmuneNosePinCond = Boolean(
        !isActiveReverseNow &&
        !suppressGarageBayReverse &&
        !inFinalGarageHoming &&
        !openRoadRollingProven &&
        inDrivingContext &&
        !k3EngineOff &&
        egoInfo.isV33Active &&
        (obs.engineRunning || recentHotwireGraceSec > 0 || vehicleConfirmedDriven || egoCarCrossModalLatch) &&
        Math.max(egoUnstuckCooldownSec, unstuckCooldownSec) <= 0 &&
        act.r2 >= 0.25 &&
        act.l2 < 0.20 &&
        egoInfo.egoSpeed < 0.16 &&
        offRoadOrTrafficMotion &&
        (uC >= 0.70 || Math.max(uL, uC, uR) >= 0.78 || uC < 0.35)
      );
      if (trafficImmuneNosePinCond) {
        trafficImmuneNosePinSec += dt;
      } else {
        trafficImmuneNosePinSec = 0;
      }
      const triggeredTrafficImmuneNosePin = (trafficImmuneNosePinSec + 1e-6) >= 2.2;
      // Epoch 17 Mid-Run Hotfix #1: Pre-K2 Zero-Motion Trapped-Vehicle Bailout (12.0s < 30.0s K2_ZERO_MOTION_STOP!)
      // When pressing gas/reverse yields zero motion (<0.25) for >=12.0s (e.g., high-centered shuttle bus under
      // overhead top-down camera reading s1="on_foot" with minimapGpsConf=1.0), exit opt_a_toggle_shield EARLY so
      // steal_and_sell_car immediately runs 3x triangle abandon + sprint BEFORE K2 can permanently kill the FSM!
      if (
        exitOnTrapped &&
        inDrivingContext &&
        (act.r2 >= 0.30 || act.l2 >= 0.24) &&
        motion < 0.25 &&
        obs.s1 !== "cutscene" &&
        obs.s1 !== "loading"
      ) {
        zeroMotionTrappedSec += dt;
        const zeroMotionBailSec = (overheadCamGpsNow || Number(c.failedIgnitionAttempts) >= 1) ? 10.0 : 12.0;
        if ((zeroMotionTrappedSec + 1e-6) >= zeroMotionBailSec) {
          return {
            ok: true,
            reason: "vehicle_trapped_zero_motion",
            vehicleTrapped: true,
            causalVehicleLatched: causalVehicleLatched,
            vehicleConfirmedDriven: vehicleConfirmedDriven,
            sliceMovedPhysically: sliceMovedPhysically,
            sliceLowMotionSec: sliceLowMotionSec,
            sliceSustainedDriveSec: sliceSustainedDriveSec,
            stuckReversesInSlice: stuckReversesInSlice,
            sliceGpsSec: sliceGpsSec,
            interventions: interventions,
            elapsed: elapsed,
          };
        }
      } else if (motion >= 0.80) {
        zeroMotionTrappedSec = 0;
      }

      const wallWedgeCond = !isActiveReverseNow && !suppressGarageBayReverse && !openRoadRollingProven && allowWallWedgeOnHood && C.isWallWedgeFrame({
        inDriving: inDrivingContext,
        cooldownSec: Math.max(egoUnstuckCooldownSec, unstuckCooldownSec),
        k3EngineOff: k3EngineOff,
        engineRunning: Boolean(obs.engineRunning),
        egoSpeed: egoInfo.egoSpeed,
        cmdR2: act.r2,
        cmdL2: act.l2,
        r2Thresh: wallWedgeR2Thresh,
        motion: motion,
        motionMax: wallWedgeMotionMax,
      });
      const triggeredSustainedHoodPin = hoodBlockedPinSec >= 1.5;
      // Epoch 18 Mid-Run Hotfix #1 (live_t6m40.jpg) + Pit Stop 19 (#531 e19_c08_gps.jpg):
      // Passing-Traffic-Immune Frozen-Hood Reverse:
      // 1) Side-fence/curb pin (`min(uL,uR)<0.45 || uC<0.45`): drift < 0.065 for >= 3.5s -> 2-phase reverse!
      // 2) Universal Driven-Car thin-sapling/bollard pin (`vehicleConfirmedDriven === true`, even with high uL/uC/uR >= 0.45!):
      //    drift < 0.055 for >= 4.0s while pressing `r2 >= 0.45 && l2 < 0.15 && egoSpeed < 0.16` -> 2-phase reverse!
      const closeHoodForSidePin = Math.min(uL, uR) < 0.45 || uC < 0.45;
      // Pit Stop 20 (DISTRIBU corner) + Epoch 21 Mid-Run Hotfix #1 (live_t2m.jpg 362ft from Pay 'n' Spray!):
      // 1) Passing-traffic / swaying-palm pin (motion >= 1.2): requires egoSpeed < 0.24.
      // 2) Tire-burnout / FlowWarp-jitter low-motion pin (motion < 1.2 while pressing r2 >= 0.35):
      //    IGNORE noisy egoSpeed completely (burnout smoke inflated egoSpeed=0.276 while motion=0.25 & hood frozen 55s!)
      //    and fire 2-phase straight-back reverse at 3.0s! (Safe vs open-road dead-engine hotwire because it requires
      //    closeHoodForSidePin || vehicleConfirmedDriven!)
      const lowMotionBurnoutPin = motion < 1.2 && act.r2 >= 0.25;
      const sideFencePinCond = Boolean(
        !isActiveReverseNow &&
        !suppressGarageBayReverse &&
        !inFinalGarageHoming &&
        !openRoadRollingProven &&
        inDrivingContext &&
        Math.max(egoUnstuckCooldownSec, unstuckCooldownSec) <= 0 &&
        act.l2 < 0.15 &&
        (lowMotionBurnoutPin || (act.r2 >= 0.28 && egoInfo.egoSpeed < 0.24)) &&
        (closeHoodForSidePin || vehicleConfirmedDriven)
      );
      const sidePinDriftThresh = closeHoodForSidePin ? 0.065 : 0.055;
      const sidePinNeedSec = lowMotionBurnoutPin ? 3.0 : (closeHoodForSidePin ? 3.5 : 4.0);
      if (sideFencePinCond) {
        if (!sidePinAnchor) {
          sidePinAnchor = [uL, uC, uR];
          sidePinFrozenSec = dt;
        } else {
          const spDrift = (Math.abs(uL - sidePinAnchor[0]) + Math.abs(uC - sidePinAnchor[1]) + Math.abs(uR - sidePinAnchor[2])) / 3.0;
          if (spDrift >= sidePinDriftThresh) {
            sidePinAnchor = [uL, uC, uR];
            sidePinFrozenSec = 0;
          } else {
            sidePinFrozenSec += dt;
          }
        }
      } else {
        sidePinAnchor = null;
        sidePinFrozenSec = 0;
      }
      const triggeredSideFencePin = (sidePinFrozenSec + 1e-6) >= sidePinNeedSec;
      // Pit Stop 51 (#690 Epoch 51 c05/c06 40s unignited 0.25mi white sedan with bright daytime `(R)` ring):
      // When real visual motion is dead (`motion < 0.9 && rawFrameDiff < 1.2 && minimapDiff < 1.5`) for >= 3.0s
      // while commanding driving throttle (`r2 >= 0.25 || l2 >= 0.25`) — REGARDLESS of `qteCls` and REGARDLESS
      // of hallucinated `egoSpeed` (`0.22..0.25`) — execute a bounded 3.0s K6-clean clockwise `(R)` ignition sweep
      // (`pos:blind_hotwire_probe`, `stage: "qte_lockpick"`, cooldown 15s, max 2 attempts/car, with 0.35s chase-cam spin abort)!
      if (blindHotwireCooldownSec > 0) {
        blindHotwireCooldownSec = Math.max(0, blindHotwireCooldownSec - dt);
      }
      const hasRawDiffBlind = obs.rawFrameDiff !== undefined && obs.rawFrameDiff !== null && Number.isFinite(Number(obs.rawFrameDiff));
      const rawDiffBlind = hasRawDiffBlind ? Number(obs.rawFrameDiff) : 99.0;
      const hasMmDiffBlind = obs.minimapDiff !== undefined && obs.minimapDiff !== null && Number.isFinite(Number(obs.minimapDiff));
      const mmDiffBlind = hasMmDiffBlind ? Number(obs.minimapDiff) : 0.0;
      const blindMovingNow = (motion >= 1.5) || (hasRawDiffBlind && rawDiffBlind >= 2.2) || (hasMmDiffBlind && mmDiffBlind >= 2.0);
      if (blindMovingNow) {
        blindHotwireDeadSec = 0;
      }
      // v157-pit184 (#1258/#1259 E184 c04/c05 53.6s destroyed-engine `引擎已被摧毀` delay cure!):
      // NEVER fire `pos:blind_hotwire_probe` once the car has ALREADY moved in this slice (`everDisplacedInSlice`)
      // OR already failed a zero-displacement unstuck (`zeroDispUnstuckFails >= 1`) — its engine is broken, not
      // waiting for ignition! Preserves un-ignited Pit Stop 51 / E180 c07 probes while stopping broken-engine resets!
      const blindDeadFrame = Boolean(
        inDrivingContext &&
        !suppressGarageBayReverse &&
        !everDisplacedInSlice &&
        zeroDispUnstuckFails === 0 &&
        obs.s1 === "in_vehicle" &&
        blindHotwireCooldownSec <= 0 &&
        blindHotwireAttempts < 2 &&
        (act.r2 >= 0.25 || act.l2 >= 0.22) &&
        motion < 0.9 &&
        hasRawDiffBlind && rawDiffBlind < 1.2 &&
        mmDiffBlind < 1.5
      );
      if (blindDeadFrame) {
        blindHotwireDeadSec += dt;
        if ((blindHotwireDeadSec + 1e-6) >= 3.0) {
          blindHotwireDeadSec = 0;
          blindHotwireAttempts++;
          blindHotwireCooldownSec = 15.0;
          egoStuckTimer = 0;
          fastCrashStuckSec = 0;
          openRoadDeadStopSec = 0;
          wallWedgeTimer = 0;
          burnoutPinSec = 0;
          sidePinFrozenSec = 0;
          trafficImmuneNosePinSec = 0;
          hoodBlockedPinSec = 0;
          let probeElapsed = 0;
          let probeSpinSec = 0;
          let probeHoldLeft = 0;
          let probeHoldAngle = 0;
          const probeMaxSec = 3.0;
          while (probeElapsed < probeMaxSec && elapsed < durationSec) {
            const pObs = ctx.obs || {};
            if (pObs.s1 === "menu" || pObs.s1 === "map") break;
            const pMot = Number(pObs.motion) || 0;
            // If touching (R) spins the 3D chase cam (engine IS already running on a real wall pin!), abort in 0.35s!
            if (pMot >= 18.0) {
              probeSpinSec += stepDt(pObs);
              if (probeSpinSec >= 0.35) break;
            } else {
              probeSpinSec = 0;
            }
            // Check red sweet spot if CV matcher is available
            let redHit = false;
            if (probeHoldLeft <= 0 && ctx && ctx.cv && typeof ctx.cv.match === "function" && typeof globalThis.HOTWIRE_TIGHT_RED_SIG === "object") {
              try {
                const rSigP = globalThis.HOTWIRE_TIGHT_RED_SIG;
                const rScP = Number(ctx.cv.match(rSigP.roi || rSigP.defaultRoi, rSigP)) || 0.0;
                if (rScP >= 0.65) redHit = true;
              } catch (err) {
                if (typeof globalThis.__FSM_IS_FATAL_WATCHDOG_ERROR__ === "function" ? globalThis.__FSM_IS_FATAL_WATCHDOG_ERROR__(err) : (err && /K7_NATIVE_MATCH_BUDGET_EXCEEDED|FSM_ZERO_YIELD_WATCHDOG/.test(String(err.message || err)))) throw err;
              }
            }
            let ang;
            if (probeHoldLeft > 0) {
              ang = probeHoldAngle;
            } else {
              ang = (probeElapsed / 2.4) * 2.0 * Math.PI;
              if (redHit) {
                probeHoldAngle = ang;
                probeHoldLeft = 1.2;
              }
            }
            yield {
              lx: 0,
              ly: 0,
              rx: Number(Math.cos(ang).toFixed(4)),
              ry: Number(Math.sin(ang).toFixed(4)),
              r2: 0,
              l2: 0,
              buttons: [],
              stage: "qte_lockpick",
              tag: "pos:blind_hotwire_probe",
            };
            const pdt = stepDt(ctx.obs);
            probeElapsed += pdt;
            elapsed += pdt;
            if (probeHoldLeft > 0) probeHoldLeft = Math.max(0, probeHoldLeft - pdt);
          }
          // v153-pit180 (#1227/#1228 E180 c07 f=271->401) + v157-pit184 (#1259): Only wipe pre-ignition `hcOpt`
          // when `pos:blind_hotwire_probe` did NOT abort on 3D chase-cam spin (`probeSpinSec < 0.35`) and engine started!
          if (probeSpinSec < 0.35 && (probeHoldLeft > 0 || (ctx.obs && ctx.obs.engineRunning === true))) {
            resetHcAfterIgnition();
          }
          recentHotwireGraceSec = 10.0;
          continue;
        }
      } else if (!(act.r2 >= 0.25 || act.l2 >= 0.22) && activeTag !== "pos:rear_look_r3_peek" && activeTag !== "pos:rear_look_r3_settle") {
        blindHotwireDeadSec = 0;
      }

      // Pit Stop 53 (#698 Epoch 53 c07/c08 70s sideways-wedged box truck on bridge pier)
      // + Pit Stop 68 (#783 Epoch 68 c05/c06/c07 3.5m planter-wedged van with 1★ flashing minimap spoofing mmDiff=2.1..5.3):
      // Water shimmer + passing bridge traffic fooled `motion` & `egoSpeed`, while 1★ blue/red police minimap flashes
      // made `obs.minimapDiff` oscillate `2.1..5.3` while stationary (`flowMagMean=0.0026..0.0129`, `minimapGeo.landConf=0`).
      // Detect true zero-displacement wedged vehicles at `act.r2 >= 0.10`:
      //   - Native Stage-3 Swift `obs.minimapDiff` (`< 1.2` for >= 6.0s), OR
      //   - Police-flash-immune (`minimapGeo.landConf === 0 || isWanted`): `flowMagMean < 0.016 && (minimapDiff < 6.0 || rawFrameDiff < 2.2)` for >= 6.0s, OR
      //   - Pre-Stage-3 optical flow + stuckProb + frozen arrow heading (`flowMagMean < 0.015 && stuckProb >= 0.40 && hdgDelta < 4°` for >= 7.0s).
      // Triggers `ego_stuck_rev` (L2=0.85), and if >= 2 consecutive unstuck attempts still show zero progress,
      // executes K6-clean △ exit (`pos:abandon_stubborn_car_exit`) so Jason leaves a tipped/wedged vehicle cleanly!
      const hasMmDiffWedged = obs.minimapDiff !== undefined && obs.minimapDiff !== null && Number.isFinite(Number(obs.minimapDiff));
      const mmDiffWedged = hasMmDiffWedged ? Number(obs.minimapDiff) : 99.0;
      const hasFlowWedged = obs.flowMagMean !== undefined && obs.flowMagMean !== null && Number.isFinite(Number(obs.flowMagMean));
      const flowMagWedged = hasFlowWedged ? Number(obs.flowMagMean) : 99.0;
      const stuckProbWedged = Math.max(Number(obs.stuckProb) || 0, Number(obs.visionStuckProb) || 0);
      const hasMinimapGeoField = Boolean(
        obs.minimapGeo && typeof obs.minimapGeo === "object" &&
        obs.minimapGeo.landConf !== undefined && obs.minimapGeo.landConf !== null &&
        Number.isFinite(Number(obs.minimapGeo.landConf))
      );
      const minimapGeoFlashing = hasMinimapGeoField && Number(obs.minimapGeo.landConf) === 0;
      const isWantedWedgedNow = Boolean(
        (Number(obs.wantedLevel) || 0) > 0 ||
        (Array.isArray(obs.s1ActiveStates) && obs.s1ActiveStates.some(st => String(st || "").toLowerCase() === "is_wanted")) ||
        sinceWantedSec <= 4.0 ||
        (S_wantedCheck && typeof S_wantedCheck.isWantedNow === "function" && S_wantedCheck.isWantedNow(obs, ctx))
      );
      const policeFlashActive = minimapGeoFlashing || isWantedWedgedNow;
      // v194 + v197 P0 + v197b (#1682): Idempotent-per-step sync of cross-slice police-flash latches
      // (already decayed if top-of-loop ran on this stepCount; decays cleanly here when `disableSurvivalReflex: true`!).
      const polLatchSyncOpt = syncInVehPoliceFlashLatches(obs, dt, isWantedWedgedNow);
      const sirenBailOpt = polLatchSyncOpt.siren;
      const crimeOcrBailOpt = polLatchSyncOpt.crimeOcr;
      const solidBlueInVehFlashNow = polLatchSyncOpt.solidBlueNow;
      const wantedForMapGuardOpt = polLatchSyncOpt.wantedMapGuard;
      const inVehPoliceBlueFlashVetoActive = (Number(globalThis.__INVEH_POLICE_BLUE_FLASH_SEC__) || 0) > 0;
      const inVehPoliceFlashVetoActive = (Number(globalThis.__INVEH_POLICE_FLASH_VETO_SEC__) || 0) > 0;
      const isPoliceActiveForBailoutOpt = Boolean(
        isWantedWedgedNow ||
        wantedForMapGuardOpt ||
        inVehPoliceFlashVetoActive ||
        solidBlueInVehFlashNow ||
        sirenBailOpt >= 0.35 ||
        (minimapGeoFlashing && (gpsActiveNow || obs.s1 === "in_vehicle")) ||
        crimeOcrBailOpt
      );
      // v197 P1 + v198 P0: Reset barricade reverse streak once genuine clean street rolling persists >= 2.0s
      // (requiring flow >= 0.012 when flow is present so grass/hedge tire-spin `egoSpeed=0.22, flow=0.004` NEVER resets streak!)
      if (
        inDrivingContext &&
        !isActiveReverseNow &&
        (
          openRoadRollingProven ||
          (egoInfo.hasEgoField && egoInfo.egoSpeed >= 0.14 && (!hasMmDiffWedged || mmDiffWedged >= 4.0) && (!hasFlowWedged || flowMagWedged >= 0.012)) ||
          (hasMmDiffWedged && mmDiffWedged >= 6.0 && (!hasFlowWedged || flowMagWedged >= 0.022))
        )
      ) {
        barricadeRevState.movedSec = (Number(barricadeRevState.movedSec) || 0) + dt;
        if (barricadeRevState.movedSec >= 2.0) {
          barricadeRevState.streak = 0;
          barricadeRevState.movedSec = 0;
        }
      } else if (isActiveReverseNow) {
        barricadeRevState.movedSec = 0;
      } else {
        barricadeRevState.movedSec = Math.max(0, (Number(barricadeRevState.movedSec) || 0) - dt * 0.5);
      }
      const rawHeadingWedged = (obs.minimapNav && obs.minimapNav.arrowHeadingDeg !== undefined && Number.isFinite(Number(obs.minimapNav.arrowHeadingDeg)))
        ? Number(obs.minimapNav.arrowHeadingDeg)
        : ((obs.arrowHeadingDeg !== undefined && obs.arrowHeadingDeg !== null && Number.isFinite(Number(obs.arrowHeadingDeg)))
          ? Number(obs.arrowHeadingDeg)
          : null);
      let hdgDeltaWedged = 0.0;
      if (rawHeadingWedged !== null) {
        if (wedgedHeadingAnchor === null) {
          wedgedHeadingAnchor = rawHeadingWedged;
        } else {
          let diffDeg = Math.abs(rawHeadingWedged - wedgedHeadingAnchor) % 360.0;
          if (diffDeg > 180.0) diffDeg = 360.0 - diffDeg;
          hdgDeltaWedged = diffDeg;
        }
      }
      const genuineDispMoved = policeFlashActive
        ? Boolean(
            (hasFlowWedged && flowMagWedged >= 0.025) ||
            (hasMmDiffWedged && mmDiffWedged >= 6.5 && (!hasFlowWedged || flowMagWedged >= 0.016))
          )
        : Boolean(
            (hasMmDiffWedged && mmDiffWedged >= 2.2 && (!hasFlowWedged || flowMagWedged >= 0.022)) ||
            (!hasMmDiffWedged && hasFlowWedged && flowMagWedged >= 0.035 && stuckProbWedged < 0.30)
          );
      if (genuineDispMoved) {
        everDisplacedInSlice = true;
        globalThis.__FSM_VEHICLE_EVER_MOVED__ = true;
        zeroDispWedgedSec = 0;
        wedgedHeadingAnchor = rawHeadingWedged;
        zeroDispMoveConfirmSec += dt;
        if (zeroDispMoveConfirmSec >= 2.0) {
          zeroDispUnstuckFails = 0;
        }
      } else {
        zeroDispMoveConfirmSec = 0;
      }
      const cmdForwardLowGate = (act.r2 >= 0.10 && act.l2 < 0.20);
      const isActiveRollRockNow = Boolean(
        activeTag === "pos:flipped_car_roll_rock" ||
        flippedRollPhase1LeftSec > 0 ||
        flippedRollPhase2LeftSec > 0 ||
        flippedRollPostCheckSec > 0
      );
      const mmWedgedCond = Boolean(
        hasMmDiffWedged && mmDiffWedged < 1.2 &&
        inDrivingContext && !suppressGarageBayReverse && !k3EngineOff && !isActiveRollRockNow &&
        (cmdForwardLowGate || isActiveReverseNow)
      );
      const policeFlashWedgedCond = Boolean(
        policeFlashActive &&
        !openRoadRollingProven &&
        hasFlowWedged &&
        flowMagWedged < (isWantedWedgedNow ? 0.016 : 0.012) &&
        ((hasMmDiffWedged && mmDiffWedged < 6.0) || (hasRawFrameDiffNow && rawFrameDiffNow < 2.2)) &&
        inDrivingContext && !suppressGarageBayReverse && !k3EngineOff &&
        (cmdForwardLowGate || isActiveReverseNow)
      );
      const severeZeroFlowPin = (flowMagWedged < 0.012 && (!egoInfo.hasEgoField || egoInfo.egoSpeed < 0.12));
      const flowWedgedCond = Boolean(
        !hasMmDiffWedged && hasFlowWedged &&
        ((flowMagWedged < 0.015 && stuckProbWedged >= 0.40) || severeZeroFlowPin) &&
        (rawHeadingWedged === null || hdgDeltaWedged < 4.0) &&
        inDrivingContext && !suppressGarageBayReverse && !k3EngineOff &&
        (cmdForwardLowGate || isActiveReverseNow)
      );
      // v180-no-suicide-bailout-and-curb-rev-cure (#1515 E210 c07 119ft & c16 0.35mi):
      // 1) Track genuine physical displacement during `ego_stuck_rev` (`egoSpeed >= 0.22 && rfd >= 1.0 && motion >= 1.5`,
      //    OR `mm >= 6.0 && motion >= 4.5 && flow >= 0.018` — immune to E173 c09 gunfire `flow=0.005..0.011` & Pit Stop 68!).
      //    Once >= 0.10s accumulates during reverse, grant `2.0s` `postRevBreakoutGraceSec` (WITHOUT wiping `hcOpt.zeroFlowSec`!)
      //    so `ego_unstuck_pullout` gets a clean `2.0s` drive-away window (`c07 f=4351`) while truly high-centered cars
      //    (`E173 c09`) still abandon cleanly if pullout stalls!
      // 2) Protect confirmed sellable / Pay 'n' Spray / near-bay cars from premature 2-cycle `triangle` suicide into `1★` cops!
      if (isActiveReverseNow) {
        if (!prevWasActiveRev) revMovedThisBurstSec = 0;
        const revPhysMovedNow = Boolean(
          (egoInfo.hasEgoField && egoInfo.egoSpeed >= 0.20 && hasRawFrameDiffNow && rawFrameDiffNow >= 1.0 && motion >= 1.5) ||
          (hasMmDiffWedged && mmDiffWedged >= 6.0 && motion >= 4.5 && (!hasFlowWedged || flowMagWedged >= 0.018))
        );
        if (revPhysMovedNow) {
          revMovedThisBurstSec += dt;
          if ((revMovedThisBurstSec + 1e-6) >= 0.08) {
            postRevBreakoutGraceSec = Math.max(postRevBreakoutGraceSec, 2.0);
          }
        }
      } else if (postRevBreakoutGraceSec > 0) {
        postRevBreakoutGraceSec = Math.max(0, postRevBreakoutGraceSec - dt);
      }
      prevWasActiveRev = isActiveReverseNow;
      const zeroDispBreakingFreeNow = Boolean(
        (hasMmDiffWedged && mmDiffWedged >= 6.0 && motion >= 4.5 && (!hasFlowWedged || flowMagWedged >= 0.016)) ||
        hcFastRollOptSec >= 0.20
      );
      const activelyBreakingFreeNow = Boolean(
        zeroDispBreakingFreeNow ||
        postRevBreakoutGraceSec > 0
      );
      const isProtectedSellRouteCar = Boolean(
        Boolean(globalThis.__CONFIRMED_STOLEN_SEDAN_IN_SEAT__) ||
        Boolean(c.confirmedStolenSedan) ||
        Boolean(c.payNSprayMarked) ||
        sinceDestInMinimapSec <= 25.0
      );

      let triggeredZeroDispWedged = false;
      if (mmWedgedCond || flowWedgedCond || policeFlashWedgedCond) {
        zeroDispWedgedSec += dt;
        const needWedgedSec = (mmWedgedCond || policeFlashWedgedCond) ? 6.0 : 7.0;
        if ((zeroDispWedgedSec + 1e-6) >= needWedgedSec && !isActiveReverseNow) {
          zeroDispWedgedSec = 0;
          wedgedHeadingAnchor = rawHeadingWedged;
          if (zeroDispUnstuckFails === 0 && !everDisplacedInSlice && obs.s1 === "in_vehicle") {
            // Epoch 54 Mid-Run Hotfix #1 (live_t2m.jpg passenger seat `換座位 ⇨` behind palm fronds):
            // Before reversing/abandoning a never-displaced vehicle, tap K6-clean dpad_right + dpad_left (`stage: "switch_seat"`)
            // so a protagonist seated in the passenger seat immediately hops into the driver's seat!
            for (const seatBtn of ["dpad_right", "dpad_left"]) {
              let st = 0;
              while (st < 0.14 && elapsed < durationSec) {
                const sObs = ctx.obs || {};
                if (sObs.s1 === "menu" || sObs.s1 === "map") break;
                yield {
                  lx: 0,
                  ly: 0,
                  rx: 0,
                  ry: 0,
                  r2: 0,
                  l2: 0,
                  buttons: [seatBtn],
                  stage: "switch_seat",
                  tag: "pos:blind_switch_seat_probe",
                };
                const sdt = stepDt(ctx.obs);
                st += sdt;
                elapsed += sdt;
              }
            }
          }
          // v157-pit184 (#1258/#1259 E184 c04/c05) + v180 (#1515) + v194 (E225 c14[1831] `0.15 mi` healthy car cure):
          // Require dead-stop motion (`!activelyBreakingFreeNow`), NO active police pursuit (`!isPoliceActiveForBailoutOpt`),
          // AND either `!obs.engineRunning`, explicit `引擎已損壞` OCR, non-sell-route car, or `>= 3` failed unstucks
          // so a healthy running sellable car briefly bumper-blocked in traffic at `0.15 mi` NEVER bails on try #1!
          const openRoadDestroyedEngineBail = Boolean(
            !isPoliceActiveForBailoutOpt &&
            !activelyBreakingFreeNow &&
            (vehicleConfirmedDriven || everDisplacedInSlice) &&
            zeroDispUnstuckFails >= 1 &&
            (!obs.engineRunning || damagedEngineTopNow || !isProtectedSellRouteCar || zeroDispUnstuckFails >= 3) &&
            uC >= 0.55 &&
            motion < 1.2 &&
            (!hasRawFrameDiffNow || rawFrameDiffNow < 0.45) &&
            hasMmDiffWedged && mmDiffWedged < 1.2 &&
            (!hasFlowWedged || flowMagWedged < 0.016)
          );
          const needZeroDispFailsToBail = isProtectedSellRouteCar ? 5 : 2;
          const suppressZeroDispBailPolice = Boolean(
            isWantedWedgedNow ||
            inVehPoliceFlashVetoActive ||
            solidBlueInVehFlashNow ||
            sirenBailOpt >= 0.35 ||
            crimeOcrBailOpt ||
            (isProtectedSellRouteCar && isPoliceActiveForBailoutOpt)
          );
          if (!suppressZeroDispBailPolice && !zeroDispBreakingFreeNow && (zeroDispUnstuckFails >= needZeroDispFailsToBail || openRoadDestroyedEngineBail)) {
            // 2 consecutive unstuck attempts failed (or 1 failed on wide-open already-driven destroyed engine!) -> K6-clean △ abandon!
            resetHcAfterIgnition();
            globalThis.__FSM_VEHICLE_EVER_MOVED__ = false;
            globalThis.__FSM_HUD_DIST_STATE__ = null;
            let abt = 0;
            while (abt < 0.35 && elapsed < durationSec) {
              const aObs = ctx.obs || {};
              if (aObs.s1 === "menu" || aObs.s1 === "map") break;
              yield {
                lx: 0,
                ly: 0,
                rx: 0,
                ry: 0,
                r2: 0,
                l2: 0,
                buttons: ["triangle"],
                stage: "door_prompt_triangle",
                tag: "pos:abandon_stubborn_car_exit",
              };
              const adt = stepDt(ctx.obs);
              abt += adt;
              elapsed += adt;
            }
            return {
              ok: true,
              reason: "vehicle_wedged_abandoned",
              vehicleTrapped: true,
              abandonedWedgedCar: true,
              destroyedEngineAbandoned: openRoadDestroyedEngineBail,
              causalVehicleLatched: false,
              vehicleConfirmedDriven: false,
              stuckReversesInSlice: stuckReversesInSlice,
              interventions: interventions,
              elapsed: elapsed,
            };
          }
          zeroDispUnstuckFails++;
          triggeredZeroDispWedged = true;
        }
      } else if (rawHeadingWedged !== null && hdgDeltaWedged >= 4.0) {
        wedgedHeadingAnchor = rawHeadingWedged;
        zeroDispWedgedSec = 0;
      } else if (!cmdForwardLowGate && !isActiveReverseNow) {
        zeroDispWedgedSec = 0;
      }

      // v146-pit173 (#1187 E173 c08->c09 41s High-Centered Planter Curb Trap -> 死亡):
      // Track optical-flow zero-displacement persistence across BOTH `opt_a_toggle_shield` & `evade_police_sf`
      // on the SAME vehicle (`hcOpt`). Strictly gated on active forward throttle (`act.r2 >= 0.12`) OR active
      // unstuck reverse (`isActiveReverseNow`) so normal traffic/red-light stops NEVER accumulate!
      const inNearPayNSprayBayCanopy = Boolean(
        liveDestInH ||
        (obs.route && obs.route.destInMinimap === true) ||
        (activeHudDistMilesOpt !== null && activeHudDistMilesOpt <= 0.08) ||
        sinceCloseBaySec <= 25.0
      );
      if (stuckReversesInSlice > prevStuckRevCountHc) {
        const revDeltaHc = stuckReversesInSlice - prevStuckRevCountHc;
        hcOpt.failedUnstucks += revDeltaHc;
        if (!isPoliceActiveForBailoutOpt && !inNearPayNSprayBayCanopy) {
          canopyOpt.trapCycles = (Number(canopyOpt.trapCycles) || 0) + revDeltaHc;
        }
        prevStuckRevCountHc = stuckReversesInSlice;
      }
      if (
        inDrivingContext &&
        !allDrivingOff &&
        !isRealMenuNow &&
        obs.s1 !== "map" &&
        obs.s1 !== "loading" &&
        obs.s1 !== "cutscene" &&
        !suppressGarageBayReverse &&
        !k3EngineOff &&
        !isActiveRollRockNow
      ) {
        // v153-pit180 (#1227/#1228 E180 c07 f=511..1120 nighttime rolling green `冒險家 野牛` false abandon cure!):
        // 1) When NOT wanted (`!isWantedWedgedNow`, zero police minimap flash!), `minimapDiff >= 3.5` proves real
        //    physical street displacement even when pitch-black night asphalt optical flow hovers at `0.015..0.025`!
        //    Similarly `minimapDiff >= 10.0` (high-speed escape) always counts as moving even if wanted!
        // 2) Decay `hcOpt.moveResetSec` smoothly instead of hard-zeroing on a single dark-asphalt flow dip.
        // 3) NEVER accumulate `hcOpt.zeroFlowSec` OR fire `highCenteredAbandoned` on a non-wanted vehicle whose live
        //    `minimapDiff >= 2.5` (actively rolling at `mmd=3.0..5.9`!). Preserves 100% of 1★ wanted curb traps (`E173 c08`)!
        // v153-pit180b (#1231 E173 c09 siren-flash fix): 1★ police red/blue minimap flashes spoof `minimapDiff>=10`
        // while stationary on a planter curb (`flow=0.004..0.012`), so ALWAYS gate `hcHighSpeedMm` on `flow >= 0.018`!
        // v160-pit187 (#1284 E187 c08->c09): Mirror `hcFastMotionRoll` (`>= 0.55s`) into `hcOpt` so free rolling SUVs
        // (`fl>=0.026` or `mm>=8 & motion>=10 & fl>=0.015`) clear stale failed-unstuck counts cleanly!
        // v164-pit192 (#1315 E192 c03/c04 storefront tire-smoke wedge): Spinning rear tires against a wall blow smoke
        // producing `flow >= 0.026` (221f in c04!) while `mm = 0.0` (629/650f) and `motion = 0.1..0.3` (0/221 vs 28/28
        // on rolling `E187 c08->c09`!). Gate `flow >= 0.026` on `(!hasMm || mm >= 2.5) && motion >= 2.0` AND count
        // frozen wheelspin (`hasMm && mm < 0.8 && motion < 1.5 && (r2 >= 0.18 || l2 >= 0.45 || rev)`) as wedged!
        // v180-no-suicide-bailout-and-curb-rev-cure (#1515 E210 c16 f=2838..2876): Recognize highway breakout
        // acceleration (`mm >= 10.0 && motion >= 5.0 && flow >= 0.018`, 0f on E173 c09 [0..760], max 4f=0.08s across
        // all E173 c09 vs 28 consecutive frames=0.56s on E210 c16!) and reset `hcOpt` + `zeroDispUnstuckFails` at >= 0.40s!
        const hcFastMotionRoll = Boolean(
          (hasFlowWedged && flowMagWedged >= 0.026 && (!hasMmDiffWedged || mmDiffWedged >= 2.5) && motion >= 2.0) ||
          (hasMmDiffWedged && mmDiffWedged >= 8.0 && motion >= 10.0 && (!hasFlowWedged || flowMagWedged >= 0.015)) ||
          (hasMmDiffWedged && mmDiffWedged >= 10.0 && motion >= 5.0 && hasFlowWedged && flowMagWedged >= 0.018)
        );
        const hcFrozenWheelspin = Boolean(
          hasFlowWedged &&
          flowMagWedged >= 0.018 &&
          (flowMagWedged >= 0.022 || hcOpt.failedUnstucks >= 1) &&
          hasMmDiffWedged &&
          mmDiffWedged < 0.8 &&
          motion < 1.5 &&
          ((act.r2 >= 0.18 && act.l2 < 0.20) || act.l2 >= 0.24 || isActiveReverseNow)
        );
        if (hcFastMotionRoll) {
          hcFastRollOptSec += dt;
        } else {
          hcFastRollOptSec = Math.max(0, hcFastRollOptSec - dt * 0.5);
        }
        const canopySpinInPlaceMmSpoof = Boolean(
          hasFlowWedged &&
          flowMagWedged < 0.012 &&
          egoInfo.hasEgoField &&
          egoInfo.egoSpeed < 0.05 &&
          (gpsUturnRevLeftSec > 0 || gpsUturnLeftSec > 0 || egoUnstuckLeftSec > 0)
        );
        const hcRollingNonWanted = Boolean(!isWantedWedgedNow && !canopySpinInPlaceMmSpoof && hasMmDiffWedged && mmDiffWedged >= 3.5);
        const hcHighSpeedMm = Boolean(hasMmDiffWedged && mmDiffWedged >= 10.0 && (!hasFlowWedged || flowMagWedged >= 0.018));
        const hcNonWantedMovingNow = Boolean(!isWantedWedgedNow && !canopySpinInPlaceMmSpoof && hasMmDiffWedged && mmDiffWedged >= 2.5);
        if (hcFastMotionRoll || hcRollingNonWanted || hcHighSpeedMm || (hcOpt.failedUnstucks === 0 && openRoadRollingProven)) {
          hcOpt.moveResetSec += dt;
          if (hcOpt.moveResetSec >= 1.2 || hcFastRollOptSec >= 0.40) {
            if (hcFastRollOptSec >= 0.40) {
              zeroDispUnstuckFails = 0;
            }
            hcOpt.zeroFlowSec = 0;
            hcOpt.failedUnstucks = 0;
            hcOpt.moveResetSec = 0;
            hcFastRollOptSec = 0;
            hcOpt.evadeInterrupted = false;
          }
        } else if (
          !hcNonWantedMovingNow &&
          (
            (hasFlowWedged && flowMagWedged < 0.018 && ((act.r2 >= 0.12 && act.l2 < 0.20) || isActiveReverseNow)) ||
            hcFrozenWheelspin
          )
        ) {
          hcOpt.moveResetSec = Math.max(0, hcOpt.moveResetSec - dt * 0.5);
          hcOpt.zeroFlowSec += dt;
          const hcNeedFails = isProtectedSellRouteCar ? 5 : 2;
          const hcNeedSec = isProtectedSellRouteCar ? 35.0 : 13.5;
          const hcWouldAbandonNow = Boolean(
            !isActiveReverseNow &&
            !activelyBreakingFreeNow &&
            (isWantedWedgedNow || inVehPoliceFlashVetoActive || !hasMmDiffWedged || mmDiffWedged < 2.0) &&
            ((hcOpt.failedUnstucks >= hcNeedFails && (hcOpt.zeroFlowSec + 1e-6) >= hcNeedSec) ||
              (!isProtectedSellRouteCar && hcOpt.evadeInterrupted && hcOpt.failedUnstucks >= 1 && (hcOpt.zeroFlowSec + 1e-6) >= 13.5))
          );
          // v197 P0 (E228 c15@4345 Cop `219` solid-blue `w111` 1★ bailout -> `投降`/`落網` cure!):
          // NEVER press `triangle` (`pos:abandon_stubborn_car_exit`) into a cop cruiser's headlights while
          // solid-blue `w111` flash is latched OR before `evade_police_sf` has even attempted a breakout!
          // Route wedged cop-box-in straight into `evade_police_sf` (`pos:evade_police_drive`) — strictly
          // preserving Pit Stop 180/180b `E173 c08->c09` high-centered curb abandon (where `evadeInterrupted=true` & no `w111`)!
          const hcPoliceBailoutVetoedNow = Boolean(
            hcWouldAbandonNow && (
              inVehPoliceBlueFlashVetoActive ||
              solidBlueInVehFlashNow ||
              (isProtectedSellRouteCar && inVehPoliceFlashVetoActive && !hcOpt.evadeInterrupted)
            )
          );
          if (hcPoliceBailoutVetoedNow) {
            hcOpt.zeroFlowSec = Math.min(hcOpt.zeroFlowSec, 6.0);
            hcOpt.evadeInterrupted = true;
            if (!c.disableSurvivalReflex && typeof ctx.call === "function") {
              survivalInterrupts++;
              egoStuckTimer = 0;
              fastCrashStuckSec = 0;
              openRoadDeadStopSec = 0;
              wallWedgeTimer = 0;
              egoUnstuckLeftSec = 0;
              stuckThrottleSec = 0;
              unstuckLeftSec = 0;
              const evWedgedRes = yield* ctx.call("evade_police_sf", Object.assign({
                maxDurationSec: 18.0,
                causalVehicleLatch: true,
                preserveHighCenteredState: true,
              }, c.evadePolice || {}));
              sinceWantedSec = 0;
              elapsed += (evWedgedRes && Number(evWedgedRes.elapsed)) ? Number(evWedgedRes.elapsed) : dt;
              continue;
            } else {
              // Standalone shield (disableSurvivalReflex=true): break out via 2.8s hard opposite-lock reverse instead of stepping out!
              const oppPolSign = (Number(barricadeRevState.lastSign) || 1) >= 0 ? -1.0 : 1.0;
              barricadeRevState.lastSign = oppPolSign;
              barricadeEscActive = true;
              egoUnstuckSteer = oppPolSign * 0.85;
              egoUnstuckRevL2 = 0.44;
              egoRevRearStallSec = 0;
              egoRevStartCrashPeak1s = readAudioPeakVal(obs, "crashImpactPeak1s");
              egoRevStartScrapePeak1s = readAudioPeakVal(obs, "scrapePeak1s");
              egoUnstuckElapsedSec = dt;
              egoUnstuckLeftSec = Math.max(0, 2.8 - dt);
              act.l2 = computeControlledReverseL2(obs, readObsBev(obs), 0.44);
              act.r2 = 0;
              act.lx = egoUnstuckSteer;
              activeTag = makeTag("ego_stuck_rev", toggles, true);
              emergencyShieldActive = true;
            }
          } else if (hcWouldAbandonNow) {
            hcOpt.zeroFlowSec = 0;
            hcOpt.failedUnstucks = 0;
            hcOpt.moveResetSec = 0;
            hcFastRollOptSec = 0;
            hcOpt.evadeInterrupted = false;
            canopyOpt.stuckSec = 0;
            canopyOpt.trapCycles = 0;
            canopyOpt.progressSec = 0;
            canopyOpt.anchorHudMiles = null;
            globalThis.__FSM_VEHICLE_EVER_MOVED__ = false;
            globalThis.__FSM_HUD_DIST_STATE__ = null;
            let abtHc = 0;
            while (abtHc < 0.35 && elapsed < durationSec) {
              const aObsHc = ctx.obs || {};
              if (aObsHc.s1 === "menu" || aObsHc.s1 === "map") break;
              yield {
                lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0,
                buttons: ["triangle"],
                stage: "door_prompt_triangle",
                tag: "pos:abandon_stubborn_car_exit",
              };
              const adtHc = stepDt(ctx.obs);
              abtHc += adtHc;
              elapsed += adtHc;
            }
            return {
              ok: true,
              reason: "vehicle_wedged_abandoned",
              vehicleTrapped: true,
              abandonedWedgedCar: true,
              highCenteredAbandoned: true,
              causalVehicleLatched: false,
              vehicleConfirmedDriven: false,
              stuckReversesInSlice: stuckReversesInSlice,
              interventions: interventions,
              elapsed: elapsed,
            };
          }
        } else if (!hasFlowWedged && hasMmDiffWedged && mmDiffWedged >= 2.5) {
          hcOpt.moveResetSec += dt;
          if (hcOpt.moveResetSec >= 1.2) {
            hcOpt.zeroFlowSec = 0;
            hcOpt.failedUnstucks = 0;
            hcOpt.evadeInterrupted = false;
          }
        } else {
          hcOpt.moveResetSec = Math.max(0, hcOpt.moveResetSec - dt * 0.25);
        }

        // v194 (E225 c09..c12 4-Minute Palm-Tree Canopy Zero-Displacement Bailout Cap + #1662 SELL #5/#6 Guard):
        // Under palm fronds (`c09..c12`, `0.13 英里` unchanged 240s, `flow<0.012`, `egoSpeed=0.00`),
        // `camera_align_to_car_nose` + `gps_uturn_rev` + `ego_stuck_rev` rotate the minimap (`mm=3..10`) without
        // moving the car, continuously resetting `hcOpt`!
        // Hard invariants (#1662):
        //  1) NEVER accumulate or bail near open Pay 'n' Spray bay (`destInMinimap === true` OR `activeHudDistMilesOpt <= 0.08`
        //     OR `sinceCloseBaySec <= 25s`), and clear canopy accumulators immediately upon reaching `destInMinimap`!
        //  2) NEVER accumulate during normal `s1 === "in_vehicle"` forward rolling (`mm >= 3.0` or `egoSpeed >= 0.06`) —
        //     accumulate ONLY in active trap states (`camera_align`, `gps_uturn_rev/turn`, `isActiveReverseNow`),
        //     canopy-spoofed `s1 === "on_foot"` (`flow < 0.012 && egoSpeed < 0.06`), or dead-stopped `in_vehicle` (`mm < 3.0`)!
        //  3) Reset cleanly on real `in_vehicle` driving (`egoSpeed >= 0.08 && mm >= 3.0`, or `mm >= 6.0 && egoSpeed >= 0.05`
        //     WITHOUT demanding `flow >= 0.012` so shaded downtown SELL #5 & night SELL #6 ALWAYS reset in <= 1.2s!).
        if (liveDestInH || (obs.route && obs.route.destInMinimap === true)) {
          canopyOpt.stuckSec = 0;
          canopyOpt.trapCycles = 0;
          canopyOpt.progressSec = 0;
          canopyOpt.anchorHudMiles = (ocrDistMilesNow !== null && !isRealMenuNow && obs.s1 !== "map") ? ocrDistMilesNow : null;
        } else if (!isPoliceActiveForBailoutOpt && !inNearPayNSprayBayCanopy) {
          if (ocrDistMilesNow !== null && !isRealMenuNow && obs.s1 !== "map") {
            if (canopyOpt.anchorHudMiles === null || !Number.isFinite(Number(canopyOpt.anchorHudMiles))) {
              canopyOpt.anchorHudMiles = ocrDistMilesNow;
            } else if ((Number(canopyOpt.anchorHudMiles) - ocrDistMilesNow) >= 0.03) {
              canopyOpt.stuckSec = 0;
              canopyOpt.trapCycles = 0;
              canopyOpt.progressSec = 0;
              canopyOpt.anchorHudMiles = ocrDistMilesNow;
            }
          }
          const canopyRealProgressNow = Boolean(
            !camAlignActive &&
            gpsUturnRevLeftSec <= 0 &&
            egoUnstuckLeftSec <= 0 &&
            !isActiveReverseNow &&
            (
              (hasFlowWedged && flowMagWedged >= 0.022 && (!hasMmDiffWedged || mmDiffWedged >= 2.5) && motion >= 2.0) ||
              (obs.s1 === "in_vehicle" && egoInfo.hasEgoField && egoInfo.egoSpeed >= 0.08 && hasMmDiffWedged && mmDiffWedged >= 3.0) ||
              (obs.s1 === "in_vehicle" && hasMmDiffWedged && mmDiffWedged >= 6.0 && (!egoInfo.hasEgoField || egoInfo.egoSpeed >= 0.05)) ||
              (!hasFlowWedged && !egoInfo.hasEgoField && hasMmDiffWedged && mmDiffWedged >= 3.5)
            )
          );
          if (canopyRealProgressNow) {
            canopyOpt.progressSec = (Number(canopyOpt.progressSec) || 0) + dt;
            if (canopyOpt.progressSec >= 1.2) {
              canopyOpt.stuckSec = 0;
              canopyOpt.trapCycles = 0;
              canopyOpt.progressSec = 0;
              canopyOpt.anchorHudMiles = (ocrDistMilesNow !== null && !isRealMenuNow && obs.s1 !== "map") ? ocrDistMilesNow : null;
            }
          } else {
            const canopyDeadLowSpeed = Boolean(
              hasFlowWedged &&
              flowMagWedged < 0.012 &&
              (!egoInfo.hasEgoField || egoInfo.egoSpeed < 0.06)
            );
            const canopyZeroDispTick = Boolean(
              isActiveReverseNow ||
              gpsUturnRevLeftSec > 0 ||
              gpsUturnLeftSec > 0 ||
              (obs.s1 === "on_foot" && canopyDeadLowSpeed) ||
              (
                obs.s1 === "in_vehicle" &&
                canopyDeadLowSpeed &&
                (!hasMmDiffWedged || mmDiffWedged < 3.0) &&
                (
                  (act.r2 >= 0.10 && act.l2 < 0.20) ||
                  act.l2 >= 0.24 ||
                  (activeTag && activeTag.indexOf("proactive_depth_avoid") >= 0)
                )
              )
            );
            if (canopyZeroDispTick) {
              canopyOpt.progressSec = Math.max(0, (Number(canopyOpt.progressSec) || 0) - dt * 0.5);
              canopyOpt.stuckSec = (Number(canopyOpt.stuckSec) || 0) + dt;
            }
          }
          if (
            !isActiveReverseNow &&
            !activelyBreakingFreeNow &&
            (Number(canopyOpt.trapCycles) || 0) >= 3 &&
            ((Number(canopyOpt.stuckSec) || 0) + 1e-6) >= 45.0
          ) {
            resetHcAfterIgnition();
            globalThis.__FSM_VEHICLE_EVER_MOVED__ = false;
            globalThis.__FSM_HUD_DIST_STATE__ = null;
            let abtCan = 0;
            while (abtCan < 0.35 && elapsed < durationSec) {
              const aObsCan = ctx.obs || {};
              if (aObsCan.s1 === "menu" || aObsCan.s1 === "map") break;
              yield {
                lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0,
                buttons: ["triangle"],
                stage: "door_prompt_triangle",
                tag: "pos:abandon_stubborn_car_exit",
              };
              const adtCan = stepDt(ctx.obs);
              abtCan += adtCan;
              elapsed += adtCan;
            }
            return {
              ok: true,
              reason: "vehicle_wedged_abandoned",
              vehicleTrapped: true,
              abandonedWedgedCar: true,
              canopyTrappedAbandoned: true,
              causalVehicleLatched: false,
              vehicleConfirmedDriven: false,
              stuckReversesInSlice: stuckReversesInSlice,
              interventions: interventions,
              elapsed: elapsed,
            };
          }
        }
      }

      // Pit Stop 57 (#717 Epoch 57 c04 0.12mi `Clinkers` dead-end alley ramming `rsk=0.67..0.71, mmDiff=0.15..2.8`):
      // Even when tight alley walls cause `s1 === "on_foot"` (with `minimapGpsConf >= 0.45`) and burnout smoke
      // spoofs `egoSpeed = 0.46` / `uC = 0.75`, if `rawNeuralRiskProb >= 0.62 && minimapDiff < 3.0` persists while
      // commanding forward throttle (`r2 >= 0.15`), immediately damp forward ramming (`r2 <= 0.22`) and at `>= 2.0s`
      // cut `r2 = 0` and trigger 2-phase `pos:ego_stuck_rev` to back cleanly out of the dead-end alley!
      const drivingOrGpsContext = Boolean(inDrivingContext || isEffectivelyInVehicle || (Number(obs.minimapGpsConf) || 0) >= 0.45);
      const highRiskAlleyPinCond = Boolean(
        drivingOrGpsContext &&
        !isActiveReverseNow &&
        !suppressGarageBayReverse &&
        !k3EngineOff &&
        act.r2 >= 0.15 &&
        act.l2 < 0.20 &&
        riskProb >= 0.62 &&
        hasMmDiffWedged &&
        mmDiffWedged < 3.0
      );
      let triggeredHighRiskAlleyPin = false;
      if (highRiskAlleyPinCond) {
        highRiskAlleyPinSec += dt;
        // Immediate continuous high-risk throttle damping so we stop ramming alley walls while timer arms
        act.r2 = Math.min(act.r2, 0.22);
        if ((highRiskAlleyPinSec + 1e-6) >= 2.0) {
          highRiskAlleyPinSec = 0;
          act.r2 = 0;
          triggeredHighRiskAlleyPin = true;
        }
      } else if (riskProb < 0.55 || (hasMmDiffWedged && mmDiffWedged >= 3.5) || isActiveReverseNow || !drivingOrGpsContext) {
        highRiskAlleyPinSec = 0;
      }

      // Pit Stop 59 (#724 Fix #3 — Zero-Throttle Dead-Stop Unstuck with Stage-3 `minimapDiff`):
      // Even when `r2 === 0` due to pole/risk/upper-hood clamp, if seated (`s1 === "in_vehicle" || minimapGpsConf >= 0.45`)
      // and Stage-3 `obs.minimapDiff < 1.2` continuously for `>= 4.5s` (not paused/loading/map/cutscene),
      // trigger clean 2.2s `pos:ego_stuck_rev` (`l2=0.85, r2=0.0`, steering away from poles / opposite nearSteer)
      // followed by `ego_unstuck_pullout` (`r2 >= 0.45, l2 = 0`)!
      // Pit Stop 59 (#724 Fix #3) + v140-pit165 (#1138 E165 c06 f=82..364 & f=1347..1687):
      // Trigger clean 2.2s `pos:ego_stuck_rev` at 4.5s when Stage-3 `minimapDiff < 1.2`, OR when `minimapDiff < 1.8`
      // combined with zero optical flow (`flowMagMean < 0.010`) or frozen frames (`rawFrameDiff < 0.35 && motion < 0.80`)!
      const zeroPedalOffRoadStall = Boolean(
        act.r2 < 0.05 && act.l2 < 0.05 &&
        grTickState.isOffRoad &&
        sinceDestInMinimapSec > 12.0 &&
        ((hasFlowWedged && flowMagWedged < 0.016) || (egoInfo.hasEgoField && egoInfo.egoSpeed < 0.10))
      );
      const mmDeadStopStalledNow = Boolean(
        zeroPedalOffRoadStall || (
          hasMmDiffWedged && (
            mmDiffWedged < 1.2 ||
            (mmDiffWedged < 1.8 && hasFlowWedged && flowMagWedged < 0.010) ||
            (mmDiffWedged < 1.8 && hasRawFrameDiffNow && rawFrameDiffNow < 0.35 && (Number(obs.motion) || 0) < 0.80)
          )
        )
      );
      const mmDeadStopCond = Boolean(
        drivingOrGpsContext &&
        !isActiveReverseNow &&
        !isActiveRollRockNow &&
        !suppressGarageBayReverse &&
        !k3EngineOff &&
        obs.s1 !== "menu" && obs.s1 !== "map" && obs.s1 !== "loading" && obs.s1 !== "cutscene" &&
        mmDeadStopStalledNow
      );
      let triggeredMmDeadStop = false;
      if (mmDeadStopCond) {
        mmDeadStopSec += dt;
        const mmDeadStopNeedSec = zeroPedalOffRoadStall ? 3.0 : 4.5;
        if ((mmDeadStopSec + 1e-6) >= mmDeadStopNeedSec) {
          mmDeadStopSec = 0;
          triggeredMmDeadStop = true;
        }
      } else if ((!zeroPedalOffRoadStall && hasMmDiffWedged && mmDiffWedged >= 2.0) || isActiveReverseNow || !drivingOrGpsContext) {
        mmDeadStopSec = 0;
      }

      // v201 P2a (E234 c08 45s yellow ped-sign `pProx >= 0.70` zero-pedal `corridor_sf_drive` freeze!):
      // When zero-pedal (`r2 < 0.10 && l2 < 0.10`) is physically dead-stopped (`flow < 0.012 && egoSpeed < 0.10`)
      // in front of a pole/sign/close obstruction (`pillarCenterProx >= 0.70 || poleProx9[4] >= 0.70 || (uC < 0.30
      // && d4 < 0.30 && !wideLeadCar)`) outside Pay 'n' Spray for `>= 3.0s`, fire crisp `1.8s` `pos:ego_stuck_rev`!
      // NOT gated on `!leadCar.present` because narrow yellow ped signs spoof `leadCar.width=0.055`, while normal
      // wide red-light cars have `pillarCenterProx < 0.55` and `leadCar.width >= 0.14`!
      const pilCenterFreeze = vfdNow ? vfdNow.pillarCenterProx : (Number(obs.pillarCenterProx) || 0);
      const pole4Freeze = (Array.isArray(obs.poleProx9) && obs.poleProx9.length === 9) ? (Number(obs.poleProx9[4]) || 0) : 0;
      const wideLeadCarAheadFreeze = Boolean(
        obs.traffic && obs.traffic.leadCar && obs.traffic.leadCar.present === true &&
        Number(obs.traffic.leadCar.width) >= 0.14
      );
      const blockedSignOrPillarAhead = Boolean(
        pilCenterFreeze >= 0.70 ||
        pole4Freeze >= 0.70 ||
        (uC < 0.30 && d4FrontH < 0.30 && !wideLeadCarAheadFreeze)
      );
      const zeroPedalPillarFreezeCond = Boolean(
        drivingOrGpsContext &&
        !isActiveReverseNow &&
        !isActiveRollRockNow &&
        !suppressGarageBayReverse &&
        !k3EngineOff &&
        obs.s1 !== "menu" && obs.s1 !== "map" && obs.s1 !== "loading" && obs.s1 !== "cutscene" &&
        sinceDestInMinimapSec > 12.0 &&
        sinceCloseBaySec > 25.0 &&
        act.r2 < 0.10 && act.l2 < 0.10 &&
        blockedSignOrPillarAhead &&
        hasFlowWedged && flowMagWedged < 0.012 &&
        (!egoInfo.hasEgoField || egoInfo.egoSpeed < 0.10)
      );
      let triggeredZeroPedalPillarFreeze = false;
      if (zeroPedalPillarFreezeCond) {
        zeroPedalPillarFreezeSec += dt;
        if ((zeroPedalPillarFreezeSec + 1e-6) >= 3.0) {
          zeroPedalPillarFreezeSec = 0;
          triggeredZeroPedalPillarFreeze = true;
        }
      } else if (!zeroPedalPillarFreezeCond || (hasFlowWedged && flowMagWedged >= 0.020)) {
        zeroPedalPillarFreezeSec = 0;
      }

      // v161-pit188 (#1294 E188 c03/c04 154s parallel-parked brake-creep resonant oscillator cure!):
      // When wedged parallel-parked between a parking meter & parked coupe, repeated `L2 >= 0.25` brake pulses
      // alternate with `r2 = 0.22` creep (227× in 88s!) spoofing `mm=10..13, egoSpeed=0.41..0.52` so normal
      // dead-stop detectors never fire. Track rising edges of `act.l2 >= 0.25` (gap >= 0.45s, flow < 0.030)
      // outside Pay 'n' Spray (`!liveDestInH && sinceDestInMinimapSec > 12.0`), decaying `-0.25/s`, resetting
      // on `1.2s` of healthy cruise (`r2 >= 0.38 && l2 < 0.05 && flow >= 0.020`) or `ego_stuck_rev`.
      // 12-clip calibrated (`thresh = 8.5`): fires ~14s on E188 c03/c04 vs 0 FP on ALL healthy/near-sell clips!
      brakeCreepRockSinceEdgeSec += dt;
      let triggeredBrakeCreepRock = false;
      const brakeCreepRockEligible = Boolean(
        drivingOrGpsContext &&
        !isActiveReverseNow &&
        !isActiveRollRockNow &&
        !suppressGarageBayReverse &&
        !k3EngineOff &&
        !liveDestInH &&
        sinceDestInMinimapSec > 12.0 &&
        obs.s1 !== "menu" && obs.s1 !== "map" && obs.s1 !== "loading" && obs.s1 !== "cutscene"
      );
      if (brakeCreepRockEligible) {
        const healthyCruiseBcr = Boolean(
          act.r2 >= 0.38 &&
          act.l2 < 0.05 &&
          (!hasFlowWedged || flowMagWedged >= 0.020)
        );
        if (healthyCruiseBcr) {
          brakeCreepRockHealthySec += dt;
          if ((brakeCreepRockHealthySec + 1e-6) >= 1.2) {
            brakeCreepRockScore = 0;
            brakeCreepRockHealthySec = 0;
          }
        } else {
          brakeCreepRockHealthySec = 0;
        }
        const l2HighNow = act.l2 >= 0.25;
        const lowFlowBcr = !hasFlowWedged || flowMagWedged < 0.030;
        if (lowFlowBcr && ((l2HighNow && !brakeCreepRockPrevL2High) || brakeCreepCooldownPulsePending) && brakeCreepRockSinceEdgeSec >= 0.45) {
          brakeCreepRockScore += 1.0;
          brakeCreepRockSinceEdgeSec = 0;
        }
        brakeCreepCooldownPulsePending = false;
        brakeCreepRockPrevL2High = l2HighNow;
        brakeCreepRockScore = Math.max(0, brakeCreepRockScore - 0.25 * dt);
        if ((brakeCreepRockScore + 1e-6) >= 8.5) {
          triggeredBrakeCreepRock = true;
          brakeCreepRockScore = 0;
          brakeCreepRockHealthySec = 0;
          brakeCreepRockPrevL2High = false;
        }
      } else {
        brakeCreepCooldownPulsePending = false;
        brakeCreepRockPrevL2High = false;
        brakeCreepRockHealthySec = 0;
        if (isActiveReverseNow || liveDestInH || sinceDestInMinimapSec <= 12.0) {
          brakeCreepRockScore = 0;
        }
      }

      const mpcActiveReverseNow = Boolean(
        activeTag && (
          activeTag.indexOf("mpc_gentle_reverse") >= 0 ||
          activeTag.indexOf("mpc_garage_rev_escape") >= 0 ||
          activeTag.indexOf("mpc_rear_peek") >= 0
        )
      );
      if (!mpcActiveReverseNow && !(sinceCloseBaySec <= 25.0 && !liveDestInH && !wantedRetryNow) && (wallWedgeCond || treeCanopyPinSec >= 2.5 || triggeredSustainedHoodPin || triggeredTrafficImmuneNosePin || triggeredSideFencePin || triggeredZeroDispWedged || triggeredHighRiskAlleyPin || triggeredMmDeadStop || triggeredZeroPedalPillarFreeze || triggeredBrakeCreepRock)) {
        if (wallWedgeCond) wallWedgeTimer += dt;
        if (wallWedgeTimer >= wallWedgeSec || treeCanopyPinSec >= 2.5 || triggeredSustainedHoodPin || triggeredTrafficImmuneNosePin || triggeredSideFencePin || triggeredZeroDispWedged || triggeredHighRiskAlleyPin || triggeredMmDeadStop || triggeredZeroPedalPillarFreeze || triggeredBrakeCreepRock) {
          treeCanopyPinSec = 0;
          hoodBlockedPinSec = 0;
          trafficImmuneNosePinSec = 0;
          highRiskAlleyPinSec = 0;
          mmDeadStopSec = 0;
          zeroPedalPillarFreezeSec = 0;
          brakeCreepRockScore = 0;
          brakeCreepRockHealthySec = 0;
          brakeCreepRockPrevL2High = false;
          sidePinAnchor = null;
          sidePinFrozenSec = 0;
          if (egoStuckRecoveryOn || toggles.bumperUnstuck) {
            repeatStuckStreak = (sinceLastStuckSec <= 25.0) ? (repeatStuckStreak + 1) : 1;
            sinceLastStuckSec = 0;
            healthyDriveSec = 0;
            let awaySteer = C.computeAwayFromCloserHoodSteer(
              uL, uR, obs.corridorDepth9, (unstuckCount % 2 === 0) ? -1 : 1
            );
            let bcrSelectedSteer = false;
            if (triggeredBrakeCreepRock) {
              // Parallel-parked brake-creep breakout: steer reverse OPPOSITE open street / GPS so nose swings cleanly
              // out into the open travel lane before `ego_unstuck_pullout` pulls forward into the street!
              let bcrRoadPick = 0;
              if (Array.isArray(obs.corridorRoad9) && obs.corridorRoad9.length === 9) {
                const lRoadB = (Number(obs.corridorRoad9[0]) || 0) + (Number(obs.corridorRoad9[1]) || 0) + (Number(obs.corridorRoad9[2]) || 0);
                const rRoadB = (Number(obs.corridorRoad9[6]) || 0) + (Number(obs.corridorRoad9[7]) || 0) + (Number(obs.corridorRoad9[8]) || 0);
                if (lRoadB > rRoadB + 0.35) bcrRoadPick = 0.85;       // open street LEFT -> back rear RIGHT, swing nose LEFT!
                else if (rRoadB > lRoadB + 0.35) bcrRoadPick = -0.85; // open street RIGHT -> back rear LEFT, swing nose RIGHT!
              }
              if (bcrRoadPick !== 0) {
                awaySteer = bcrRoadPick;
                bcrSelectedSteer = true;
              } else if (Number.isFinite(Number(obs.minimapNavSteer)) && Math.abs(Number(obs.minimapNavSteer)) >= 0.30) {
                awaySteer = Number(obs.minimapNavSteer) < 0 ? 0.85 : -0.85;
                bcrSelectedSteer = true;
              }
            } else if (triggeredMmDeadStop || triggeredZeroPedalPillarFreeze) {
              if (Array.isArray(obs.poleProx9) && obs.poleProx9.length === 9) {
                const lPole = Math.max(Number(obs.poleProx9[0]) || 0, Number(obs.poleProx9[1]) || 0, Number(obs.poleProx9[2]) || 0);
                const rPole = Math.max(Number(obs.poleProx9[6]) || 0, Number(obs.poleProx9[7]) || 0, Number(obs.poleProx9[8]) || 0);
                if (Math.abs(lPole - rPole) >= 0.15) {
                  awaySteer = lPole > rPole ? -0.78 : 0.78;
                } else if (Number.isFinite(Number(obs.minimapNearSteer)) && Math.abs(Number(obs.minimapNearSteer)) >= 0.30) {
                  awaySteer = Number(obs.minimapNearSteer) > 0 ? -0.78 : 0.78;
                }
              } else if (Number.isFinite(Number(obs.minimapNearSteer)) && Math.abs(Number(obs.minimapNearSteer)) >= 0.30) {
                awaySteer = Number(obs.minimapNearSteer) > 0 ? -0.78 : 0.78;
              }
            }
            let revDur = sinceDestInMinimapSec <= 12.0
              ? 1.4
              : (triggeredBrakeCreepRock ? Math.max(egoUnstuckSec, 2.3) : (triggeredMmDeadStop ? Math.max(egoUnstuckSec, 2.2) : (triggeredZeroPedalPillarFreeze ? Math.max(Math.min(egoUnstuckSec, 2.0), 1.8) : (triggeredSustainedHoodPin ? Math.max(egoUnstuckSec, 2.5) : egoUnstuckSec))));
            let curbRevSelectedW = false;
            if (!bcrSelectedSteer && repeatStuckStreak === 1) {
              const curbSteerW = computeCurbStraddleOpenRoadRevSteer(obs, uC);
              if (curbSteerW !== null) {
                awaySteer = curbSteerW;
                revDur = Math.max(revDur, 2.4);
                curbRevSelectedW = true;
                guardrailActiveRevSteer = false;
              }
            }
            if (sinceDestInMinimapSec > 12.0 && repeatStuckStreak === 2) {
              revDur = Math.max(revDur, 2.8);
              awaySteer = awaySteer >= 0 ? 0.95 : -0.95;
            } else if (sinceDestInMinimapSec > 12.0 && repeatStuckStreak >= 3) {
              revDur = Math.max(revDur, 3.0);
              awaySteer = lastRevSteerUsed >= 0 ? -0.95 : 0.95;
            }
            // v162-pit189 (#1297/#1299 polish) + v180 (#1515 curb-straddle): Preserve explicit open-street / curb-away
            // reverse direction so `armGuardrailReverseIfNeeded` does not flip it back into the curb!
            if (!bcrSelectedSteer && !curbRevSelectedW) {
              const grAdjW = armGuardrailReverseIfNeeded(obs, uL, uR, awaySteer, revDur);
              awaySteer = grAdjW.revSteer;
              revDur = grAdjW.revDur;
            }
            // v197 P1 (E228 c15 `181 ft` BRAWLS dead-end construction barricade 1m reverse oscillation cure!):
            // Mirror cross-slice escalating 2.8s hard opposite-lock reverse (`|lx| >= 0.85`, short 0.35s straight phase,
            // alternating L/R opposite of `barricadeRevState.lastSign`) on wallWedge / zeroDispWedged / hoodPin triggers too!
            barricadeRevState.streak = (Number(barricadeRevState.streak) || 0) + 1;
            barricadeRevState.movedSec = 0;
            const inTightBayForBarricadeW = Boolean(liveDestInH && liveDestDistH <= 0.30);
            barricadeEscActive = false;
            if (!guardrailActiveRevSteer && barricadeRevState.streak >= 2 && !inTightBayForBarricadeW && (repeatStuckStreak <= 1 || sinceDestInMinimapSec <= 12.0)) {
              barricadeEscActive = true;
              revDur = Math.max(revDur, 2.8);
              const oppBarSignW = (Number(barricadeRevState.lastSign) || 1) >= 0 ? -1.0 : 1.0;
              const magBarW = Math.max(Math.abs(awaySteer), 0.85);
              awaySteer = clamp(oppBarSignW * magBarW, -0.95, 0.95);
            }
            if (Math.abs(awaySteer) >= 0.10) {
              barricadeRevState.lastSign = awaySteer >= 0 ? 1 : -1;
            }
            unstuckCount++;
            stuckReversesInSlice++;
            lastRevSteerUsed = awaySteer;
            wallWedgeTimer = 0;
            egoStuckTimer = 0;
            stuckThrottleSec = 0;
            if (egoInfo.isV33Active && egoStuckRecoveryOn) {
              egoUnstuckSteer = awaySteer;
              egoUnstuckRevL2 = 0.44;
              egoRevRearStallSec = 0;
              egoRevStartCrashPeak1s = readAudioPeakVal(obs, "crashImpactPeak1s");
              egoRevStartScrapePeak1s = readAudioPeakVal(obs, "scrapePeak1s");
              egoUnstuckElapsedSec = dt;
              egoUnstuckLeftSec = Math.max(0, revDur - dt);
              if (egoUnstuckLeftSec <= 0) {
                egoUnstuckCooldownSec = egoUnstuckCooldownCfg;
                egoUnstuckElapsedSec = 0;
              }
              activeTag = makeTag("ego_stuck_rev", toggles, true);
            } else {
              unstuckSteer = awaySteer;
              bumperRevRearStallSec = 0;
              bumperRevStartCrashPeak1s = readAudioPeakVal(obs, "crashImpactPeak1s");
              bumperRevStartScrapePeak1s = readAudioPeakVal(obs, "scrapePeak1s");
              unstuckElapsedSec = dt;
              unstuckLeftSec = Math.max(0, Math.max(bumperUnstuckSec, revDur) - dt);
              if (unstuckLeftSec <= 0) {
                unstuckCooldownSec = bumperUnstuckCooldownSec;
                unstuckElapsedSec = 0;
              }
              activeTag = makeTag("bumper_unstuck", toggles, true);
            }
            // Phase 1 (first 0.85s): pure straight gentle reverse before turning!
            act.l2 = computeControlledReverseL2(obs, readObsBev(obs), 0.44);
            act.r2 = 0;
            act.lx = 0.0;
            emergencyShieldActive = true;
          } else if (!shadowTag) {
            shadowTag = makeTag(egoInfo.isV33Active ? "ego_stuck_rev" : "bumper_unstuck", toggles, false);
          }
        }
      } else {
        wallWedgeTimer = 0;
      }

      // v205 Phase-2 BEV V3.3 (16m) + v219 (#2114) Stage 0 Wide-Range `32m × ±12m` Early-Horizon Smooth Avoidance
      // + Real `BEV V3.5` Parallax Hazard Integration:
      // - Preserves 100% bit-exact no-op when `bev16mSmoothAssist` is false on legacy V3.3 (`16m`) telemetry!
      // - Auto-activates on `BEV V3.5` (`bevSubVersion: "3.5-*"` or `bevRangeM > 18m` or `dwaHorizonM > 16.5m`)
      //   unless explicitly disabled (`bev16mSmoothAssist: false`), AND supports `3.3` / `3.4` / `3.5` when enabled!
      const liveNodeOvBev = (C && typeof C.getLiveNodeParams === "function")
        ? C.getLiveNodeParams("opt_a_toggle_shield")
        : null;
      const bevAssistExplicitOff = Boolean(
        nestedToggles.bev16mSmoothAssist === false ||
        c.bev16mSmoothAssist === false
      );
      const bev16mSmoothAssistOn = allDrivingOff
        ? false
        : (nestedToggles.bev16mSmoothAssist !== undefined
          ? Boolean(nestedToggles.bev16mSmoothAssist)
          : (c.bev16mSmoothAssist !== undefined
            ? Boolean(c.bev16mSmoothAssist)
            : (liveNodeOvBev && liveNodeOvBev.bev16mSmoothAssist !== undefined
              ? Boolean(liveNodeOvBev.bev16mSmoothAssist)
              : false)));
      const bevNowAssist = readObsBev(obs);
      const bevSubVerAssist = String((bevNowAssist && bevNowAssist.bevSubVersion) || "");
      const bevIsV35Auto = Boolean(
        !allDrivingOff &&
        !bevAssistExplicitOff &&
        bevNowAssist &&
        bevNowAssist.bev3dVoxelActive === true && (
          bevSubVerAssist.indexOf("3.5") === 0 ||
          (bevNowAssist.bevRangeM !== undefined && bevNowAssist.bevRangeM !== null && Number.isFinite(Number(bevNowAssist.bevRangeM)) && Number(bevNowAssist.bevRangeM) > 18.0) ||
          (bevNowAssist.dwaHorizonM !== undefined && bevNowAssist.dwaHorizonM !== null && Number.isFinite(Number(bevNowAssist.dwaHorizonM)) && Number(bevNowAssist.dwaHorizonM) > 16.5)
        )
      );
      const stage0BevAssistOn = Boolean(bev16mSmoothAssistOn || bevIsV35Auto);
      if (!stage0BevAssistOn) {
        resetBevSmoothState();
      } else {
        const curAssistTag = String(activeTag || "");
        const bevBlockedByTag = Boolean(
          emergencyShieldActive ||
          curAssistTag.indexOf("final_garage_homing") >= 0 ||
          curAssistTag.indexOf("courtyard_bay") >= 0 ||
          curAssistTag.indexOf("close_bay") >= 0 ||
          curAssistTag.indexOf("sell") >= 0 ||
          curAssistTag.indexOf("rev") >= 0 ||
          curAssistTag.indexOf("unstuck") >= 0 ||
          curAssistTag.indexOf("roll_rock") >= 0 ||
          curAssistTag.indexOf("water_cliff") >= 0 ||
          curAssistTag.indexOf("upper_hood") >= 0 ||
          curAssistTag.indexOf("crash_cut") >= 0 ||
          curAssistTag.indexOf("proactive_depth_avoid") >= 0 ||
          curAssistTag.indexOf("camera_align") >= 0 ||
          curAssistTag.indexOf("evade") >= 0 ||
          curAssistTag.indexOf("rear_look_r3") >= 0 ||
          curAssistTag.indexOf("mpc_") >= 0
        );
        const bevBlockedByPayNSprayOrWanted = Boolean(
          wantedActiveThisTick ||
          sinceCloseBaySec <= 25.0 ||
          (activeHudDistMilesOpt !== null && activeHudDistMilesOpt <= 0.025) ||
          (
            obs.route && typeof obs.route === "object" &&
            obs.route.destInMinimap === true &&
            !personalCarSpoofingDestNow &&
            Number.isFinite(Number(obs.route.destDistNorm)) &&
            Number(obs.route.destDistNorm) <= 0.45
          )
        );
        const bevSubVerSupported = Boolean(
          bevSubVerAssist.indexOf("3.3") === 0 ||
          bevSubVerAssist.indexOf("3.4") === 0 ||
          bevSubVerAssist.indexOf("3.5") === 0 ||
          bevSubVerAssist.indexOf("3.6") === 0 ||
          bevSubVerAssist.indexOf("3.7") === 0
        );
        const bevV33ValidNow = Boolean(
          bevNowAssist &&
          bevNowAssist.bev3dVoxelActive === true &&
          bevSubVerSupported &&
          Number.isFinite(Number(bevNowAssist.cmdArcClearM)) &&
          Number.isFinite(Number(bevNowAssist.dwaHorizonM)) &&
          Number(bevNowAssist.dwaHorizonM) >= 9.0 &&
          (Number(bevNowAssist.waterCells) || 0) === 0
        );
        const bevHasParallaxCue = Boolean(
          bevNowAssist &&
          Number.isFinite(Number(bevNowAssist.parallaxCells)) &&
          Number(bevNowAssist.parallaxCells) >= 6 &&
          bevNowAssist.parallaxFrontMinM !== undefined &&
          bevNowAssist.parallaxFrontMinM !== null &&
          Number.isFinite(Number(bevNowAssist.parallaxFrontMinM)) &&
          Number(bevNowAssist.parallaxFrontMinM) > 0.10 &&
          Number(bevNowAssist.parallaxFrontMinM) < 14.0
        );
        const bevMinSpeedReq = bevHasParallaxCue ? 0.22 : 0.24;
        const movingForBevSmooth = Boolean(
          motion >= 3.5 ||
          (hasMmTopNow && mmTopNow >= 5.0 && (!hasFlowTopNow || flowTopNow >= 0.015))
        );
        const bevEligibleNow = Boolean(
          inDrivingContext &&
          !isRealMenuNow &&
          obs.s1 === "in_vehicle" &&
          !k3EngineOff &&
          !bevBlockedByTag &&
          !bevBlockedByPayNSprayOrWanted &&
          bevV33ValidNow &&
          Number(act.l2) <= 0.05 &&
          Number(act.r2) > 0.15 &&
          egoInfo.hasEgoField &&
          egoInfo.egoSpeed >= bevMinSpeedReq &&
          movingForBevSmooth
        );
        if (!bevEligibleNow) {
          if (
            !inDrivingContext ||
            obs.s1 !== "in_vehicle" ||
            bevBlockedByPayNSprayOrWanted ||
            bevBlockedByTag
          ) {
            resetBevSmoothState();
          } else {
            // Gentle decay back to neutral while waiting for cruise speed / sensor readiness
            bevSmoothState.nearDwellSec = Math.max(0, bevSmoothState.nearDwellSec - dt * 2.0);
            bevSmoothState.biasDwellSec = Math.max(0, bevSmoothState.biasDwellSec - dt * 2.5);
            bevSmoothState.pinchBrakeDwellSec = Math.max(0, (Number(bevSmoothState.pinchBrakeDwellSec) || 0) - dt * 3.0);
            bevSmoothState.parallaxHazardDwellSec = Math.max(0, (Number(bevSmoothState.parallaxHazardDwellSec) || 0) - dt * 3.0);
            const effDtDecay = clamp(dt, 0.005, 0.050);
            const stepDecay = 0.90 * effDtDecay;
            bevSmoothState.biasLx = clamp(
              bevSmoothState.biasLx + clamp(0.0 - bevSmoothState.biasLx, -stepDecay, stepDecay),
              -0.34,
              0.34
            );
          }
        } else {
          const fallbackLxBev = unifiedSlew.initialized
            ? clamp(Number(unifiedSlew.lx) || 0, -1.0, 1.0)
            : clamp(Number(act.lx) || 0, -1.0, 1.0);
          const stage0CanBrakeFwd = Boolean(
            (!hasMmTopNow || mmTopNow >= 3.0) &&
            (!hasFlowTopNow || flowTopNow >= 0.012)
          );
          const stage0Out = computeStage0HorizonAvoidance({
            bev: bevNowAssist,
            egoSpeed: egoInfo.egoSpeed,
            actR2: Number(act.r2) || 0.0,
            actLx: Number(act.lx) || 0.0,
            fallbackLx: fallbackLxBev,
            dt: dt,
            state: bevSmoothState,
            gpsConf: Number(obs.minimapGpsConf) || 0.0,
            navSteer: Number(obs.minimapNavSteer) || 0.0,
            canBrakeFwd: stage0CanBrakeFwd,
            fwdBrakeCooldownSec: fwdBrakeCooldownSec,
            motion: motion,
            movingForBrake: movingForBevSmooth,
          });
          act.lx = stage0Out.lx;
          if (stage0Out.l2 > 0.05) {
            act.r2 = 0.0;
            act.l2 = stage0Out.l2;
            if (stage0Out.tag) {
              activeTag = makeTag(stage0Out.tag, toggles, true);
            }
          } else {
            act.r2 = stage0Out.r2;
            act.l2 = 0.0;
          }
        }
      }

      // Rule H (V3.3): high-speed steering clamp (relaxed to >=0.72..0.85 during urgent / FOV-blind 90-deg Mint-Cyan GPS intersection turns!)
      if (!emergencyShieldActive && inDrivingContext && egoInfo.hasEgoField && egoInfo.egoSpeed > liveCfg.egoHighSpeedThresh) {
        const urgentNavSteerH = (obs.minimapNavSteer !== undefined && obs.minimapNavSteer !== null && Number.isFinite(Number(obs.minimapNavSteer)))
          ? Math.abs(Number(obs.minimapNavSteer))
          : 0.0;
        const farSteerH = (obs.minimapFarSteer !== undefined && obs.minimapFarSteer !== null && Number.isFinite(Number(obs.minimapFarSteer)))
          ? Math.abs(Number(obs.minimapFarSteer))
          : 0.0;
        const turnAheadH = (obs.minimapTurnAhead !== undefined && obs.minimapTurnAhead !== null && Number.isFinite(Number(obs.minimapTurnAhead)))
          ? Number(obs.minimapTurnAhead)
          : 0.0;
        const fovBlind90H = (Number(obs.minimapGpsConf) || 0) >= 0.55 && turnAheadH >= 0.65 && (urgentNavSteerH >= 0.50 || farSteerH >= 0.55) && egoInfo.egoSpeed < 0.48 && uC >= 0.30;
        const urgent90TurnH = (Number(obs.minimapGpsConf) || 0) >= 0.45 && urgentNavSteerH >= 0.60 && egoInfo.egoSpeed < 0.48 && uC >= 0.32;
        // v159-pit186 (#1276 E186 c07 f=3388..3418 505ft `左轉 0 英尺`): At night when RoadSemSeg is blind
        // (`maxRoad9 < 0.08`) and neural `egoSpeed` inflates to `0.48..0.55` during a crawl-speed corner,
        // do NOT re-clamp `nightBlindCornerCommit` (`-0.58..-0.72`) back down to `-0.36`!
        let maxRoad9H = 1.0;
        if (Array.isArray(obs.corridorRoad9) && obs.corridorRoad9.length === 9) {
          maxRoad9H = 0.0;
          for (let hri = 0; hri < 9; hri++) {
            const hrv = Number(obs.corridorRoad9[hri]) || 0.0;
            if (hrv > maxRoad9H) maxRoad9H = hrv;
          }
        }
        const nearSteerH = (obs.minimapNearSteer !== undefined && obs.minimapNearSteer !== null && Number.isFinite(Number(obs.minimapNearSteer)))
          ? Math.abs(Number(obs.minimapNearSteer))
          : 0.0;
        const nightBlindCornerH = Boolean(
          maxRoad9H < 0.08 &&
          (Number(obs.minimapGpsConf) || 0) >= 0.70 &&
          uC >= 0.45 &&
          egoInfo.egoSpeed < 0.62 &&
          (
            (turnAheadH >= 0.45 && nearSteerH >= 0.40) ||
            (Math.abs(act.lx) >= 0.48 && nearSteerH >= 0.90 && turnAheadH <= 0.05)
          )
        );
        const stage5GarageTurnH = Boolean(
          obs.route && typeof obs.route === "object" &&
          obs.route.destInMinimap === true &&
          (
            (Number.isFinite(Number(obs.route.destDistNorm)) && Number(obs.route.destDistNorm) < 0.35) ||
            turnAheadH >= 0.45 ||
            farSteerH >= 0.55
          )
        );
        // Pit Stop 146 (#1052 v126-pit146 E145 c06 yellow-curb sidewalk drift):
        // Do NOT re-crush authoritative curb-return steering (`-0.58`) back down to `-0.41` when center road is gone
        // (`R[4]<0.10`, `centerRoadAvg<0.18`) and strong asphalt sits cleanly on one side!
        let curbReturnRelaxH = false;
        if (Array.isArray(obs.corridorRoad9) && obs.corridorRoad9.length === 9 && (egoInfo.egoSpeed < 0.55 || (hasMmTopNow && mmTopNow < 8.0))) {
          const rH = obs.corridorRoad9;
          const cRoadH = ((Number(rH[3]) || 0) + (Number(rH[4]) || 0) + (Number(rH[5]) || 0)) / 3.0;
          const lRoadH = Math.max(Number(rH[0]) || 0, Number(rH[1]) || 0, Number(rH[2]) || 0);
          const rtRoadH = Math.max(Number(rH[6]) || 0, Number(rH[7]) || 0, Number(rH[8]) || 0);
          if ((Number(rH[4]) || 0) < 0.10 && cRoadH < 0.18 && Math.max(lRoadH, rtRoadH) >= 0.45 && Math.abs(lRoadH - rtRoadH) >= 0.30) {
            const curbDirH = lRoadH > rtRoadH ? -1.0 : 1.0;
            if ((act.lx * curbDirH) > 0.25) curbReturnRelaxH = true;
          }
        }
        const rawLxCap = capHighSpeedLx(egoInfo.egoSpeed, liveCfg.egoHighSpeedThresh);
        const lxCap = (fovBlind90H || stage5GarageTurnH)
          ? Math.max(rawLxCap, 0.85)
          : ((urgent90TurnH || nightBlindCornerH) ? Math.max(rawLxCap, 0.72) : (curbReturnRelaxH ? Math.max(rawLxCap, 0.60) : rawLxCap));
        if (Math.abs(act.lx) > lxCap) {
          if (highSpeedSteerClampOn) {
            act.lx = clamp(act.lx, -lxCap, lxCap);
            if (!activeTag) {
              activeTag = makeTag("highspeed_steer", toggles, true);
            }
          } else if (!shadowTag) {
            shadowTag = makeTag("highspeed_steer", toggles, false);
          }
        }
      }

      // Pit Stop 120 (#978 v113-pit120 E120 c04 Anti-Carjack Urgent Getaway):
      // Within 35s of car steal, if angry owner yells (`obs.audio.npcYell >= 0.45`) while car is slow (`egoSpeed < 0.25`),
      // gun urgent getaway throttle (`r2 >= 0.65` when forward open / `l2 >= 0.85` when pinned) so owner can't rip door open!
      if (
        inDrivingContext &&
        !k3EngineOff &&
        !isActiveRollRockNow &&
        obs.s1 !== "menu" &&
        obs.s1 !== "map" &&
        postStealGuardLeftSec > 0 &&
        (!egoInfo.hasEgoField || egoInfo.egoSpeed < 0.25)
      ) {
        const audioCarjack = (C && typeof C.readAudioEvents === "function") ? C.readAudioEvents(obs) : null;
        if (audioCarjack && audioCarjack.npcYell >= 0.45) {
          const leadCj = (obs.traffic && obs.traffic.leadCar && typeof obs.traffic.leadCar === "object") ? obs.traffic.leadCar : null;
          const pinnedForCarjack = Boolean(
            uC < 0.34 ||
            (leadCj && leadCj.present === true && Math.abs(Number(leadCj.cx) || 0.0) <= 0.52 && Number(leadCj.dist !== undefined ? leadCj.dist : 1.0) < 0.22)
          );
          if (pinnedForCarjack) {
            act.l2 = Math.max(Number(act.l2) || 0, 0.85);
            act.r2 = 0.0;
            act.lx = C.computeAwayFromCloserHoodSteer(uL, uR, obs.corridorDepth9, (unstuckCount % 2 === 0) ? -1 : 1);
            activeTag = makeTag("anti_carjack_rev", toggles, true);
            emergencyShieldActive = true;
          } else {
            act.r2 = Math.max(Number(act.r2) || 0, 0.65);
            act.l2 = 0.0;
            // FSM v225i (#2347 P1 #3 — E293 c08 f=315 sole blk55 leak!):
            // ALWAYS overwrite `activeTag` to `anti_carjack_getaway` so it NEVER inherits an exempt tag
            // like `pos:mpc_rear_peek` and bypasses final-stage BEV CBF!
            activeTag = makeTag("anti_carjack_getaway", toggles, true);
          }
        }
      }

      // FSM v225i (#2347 P0 #1 — E293 c06 t=6.4..11.0s Post-Map-Close Anti-Pullout Driveaway):
      // For `4.0s` right after Pause Map closes while slow (`egoSpeed < 0.22`) on an open street (`bfc >= 3.5m`),
      // override stationary `mpc_traffic_yield` / `mpc_clearance_hold` / `mpc_coast` / `mpc_rear_peek` /
      // `camera_align_to_car_nose` / low-speed `mpc_emergency_brake` so an angry carjack owner cannot yank Jason out!
      // Flows straight into the un-bypassable final-stage BEV CBF below (`0` blk225 / `0` blk55 / `0%` r2+l2)!
      if (
        inDrivingContext &&
        !allDrivingOff &&
        !k3EngineOff &&
        !isActiveRollRockNow &&
        !isRealMenuNow &&
        obs.s1 !== "map" &&
        postMapCloseDriveawaySec > 0 &&
        (!egoInfo.hasEgoField || egoInfo.egoSpeed < 0.22)
      ) {
        const bevPm = readObsBev(obs);
        const pmBfc = (bevPm && Number.isFinite(Number(bevPm.bestFwdClearM))) ? Number(bevPm.bestFwdClearM) : 0.0;
        const pmCmdC = (bevPm && Number.isFinite(Number(bevPm.cmdArcClearM))) ? Number(bevPm.cmdArcClearM) : 0.0;
        const pmLead = (obs.traffic && obs.traffic.leadCar && typeof obs.traffic.leadCar === "object") ? obs.traffic.leadCar : null;
        const pmCloseLead = Boolean(
          pmLead && pmLead.present === true &&
          Math.abs(Number(pmLead.cx) || 0.0) <= 0.45 &&
          Number.isFinite(Number(pmLead.dist)) && Number(pmLead.dist) < 0.22
        );
        const pmTagNow = String(activeTag || "");
        const pmStationaryFreezeTag = Boolean(
          pmTagNow.indexOf("mpc_traffic_yield") >= 0 ||
          pmTagNow.indexOf("mpc_coast") >= 0 ||
          pmTagNow.indexOf("mpc_clearance_hold") >= 0 ||
          pmTagNow.indexOf("mpc_rear_peek") >= 0 ||
          pmTagNow.indexOf("camera_align") >= 0 ||
          (pmTagNow.indexOf("mpc_emergency_brake") >= 0 && (!egoInfo.hasEgoField || egoInfo.egoSpeed < 0.14))
        );
        const pmOpenRoad = Boolean(
          bevPm &&
          !pmCloseLead &&
          pmBfc >= 3.5 &&
          !(bevPm.cmdArcBlocked === true && pmCmdC <= 2.25) &&
          (pmCmdC > 2.25 || pmBfc >= 4.0)
        );
        if (pmStationaryFreezeTag && pmOpenRoad) {
          if (pmCmdC <= 2.5 && pmBfc >= 4.0 && Number.isFinite(Number(bevPm.bestArcSteer))) {
            act.lx = clamp(Number(bevPm.bestArcSteer), -0.85, 0.85);
          }
          act.rx = 0.0;
          act.ry = 0.0;
          act.l2 = 0.0;
          act.r2 = Math.max(Number(act.r2) || 0, pmBfc >= 5.5 ? 0.40 : 0.32);
          activeTag = makeTag("anti_carjack_post_map_getaway", toggles, true);
        }
      }

      // FSM v221 (#2144 — Pillars 1 & 2: Un-Bypassable Final-Stage BEV-First Hard Safety Envelope / CBF):
      // Executes right AFTER Rule H (`highspeed_steer`) and BEFORE Rule F (`fwdBrakeCooldownSec` / `r2 vs l2` mutex)
      // & unified `7.5/s` emergency slew across ALL forward driving paths (`neural_passthrough`, `pos:highspeed_steer`,
      // `pos:cruise_floor`, `pos:corridor_sf_drive`, `pos:guardrail_escape_detour`, `pos:ego_unstuck_pullout`,
      // `pos:gps_uturn_turn`, `pos:proactive_depth_avoid`).
      let cbfHardR2Cap = 1.0;
      if (inDrivingContext && !allDrivingOff) {
        const tagPreCbf = String(activeTag || "");
        const rawBevPreCbf = readObsBev(obs);
        const payNSprayBayExemptCbf = Boolean(
          sinceCloseBaySec <= 25.0 ||
          (activeHudDistMilesOpt !== null && activeHudDistMilesOpt <= 0.025) ||
          (
            obs.route && typeof obs.route === "object" &&
            obs.route.destInMinimap === true &&
            !personalCarSpoofingDestNow &&
            Number.isFinite(Number(obs.route.destDistNorm)) &&
            Number(obs.route.destDistNorm) <= 0.45
          )
        );
        const isSafeArcEscCbf = Boolean(
          tagPreCbf.indexOf("bev_arc_escape_steer") >= 0 &&
          rawBevPreCbf &&
          rawBevPreCbf.cmdArcClearM !== undefined &&
          rawBevPreCbf.cmdArcClearM !== null &&
          Number.isFinite(Number(rawBevPreCbf.cmdArcClearM)) &&
          Number(rawBevPreCbf.cmdArcClearM) >= 1.25
        );
        // FSM v225f..v225h (#2304/#2325 P0 #3 Hole B — E292 c03 warehouse dock `alignedIntoPayNSprayBayCbf` cure):
        // NEVER blanket-exempt `pos:cruise_floor`, `pos:corridor_sf_drive`, or `neural_passthrough` when `destInMinimap`
        // is FALSE (`sinceCloseBaySec <= 25s` coasting behind a warehouse wall with `arcs=[1.5×7]`!), and require open
        // bay approach (`bestFwdClearM >= 4.0m && roadFrac >= 0.18` when coasting, OR live `destInMinimap === true` with
        // `bestFwdClearM >= 2.0m && roadFrac >= 0.18` and non-walled arcs!).
        const dryLandWaterCbfVeto = Boolean(
          obs.s1 === "in_water" &&
          obs.waterFrac !== undefined && obs.waterFrac !== null && Number.isFinite(Number(obs.waterFrac)) &&
          Number(obs.waterFrac) < 0.02 &&
          obs.minimapGeo && typeof obs.minimapGeo === "object" &&
          Number(obs.minimapGeo.landConf) >= 0.35 &&
          ((Number(obs.minimapGeo.waterAhead) || 0) + (Number(obs.minimapGeo.waterLeft) || 0) + (Number(obs.minimapGeo.waterRight) || 0)) < 0.08
        );
        const liveDestRouteCbf = Boolean(
          obs.route && typeof obs.route === "object" &&
          obs.route.destInMinimap === true &&
          !personalCarSpoofingDestNow &&
          Number.isFinite(Number(obs.route.destDistNorm)) &&
          Number(obs.route.destDistNorm) <= 0.45
        );
        const hasRoadFracCbf = obs.roadFrac !== undefined && obs.roadFrac !== null && Number.isFinite(Number(obs.roadFrac));
        const roadFracOpenBayCbf = !hasRoadFracCbf || Number(obs.roadFrac) >= 0.18;
        const bfcBayCbf = (rawBevPreCbf && Number.isFinite(Number(rawBevPreCbf.bestFwdClearM))) ? Number(rawBevPreCbf.bestFwdClearM) : 99.0;
        const all7WalledCbf = Boolean(
          rawBevPreCbf && Array.isArray(rawBevPreCbf.fwdArcClearM) && rawBevPreCbf.fwdArcClearM.length >= 7 &&
          Math.max(...rawBevPreCbf.fwdArcClearM.map(v => Number.isFinite(Number(v)) ? Number(v) : 99.0)) <= 1.5
        );
        const destBearCbf = (
          obs.route && typeof obs.route === "object" &&
          obs.route.destBearing !== undefined && obs.route.destBearing !== null &&
          Number.isFinite(Number(obs.route.destBearing))
        ) ? Math.abs(Number(obs.route.destBearing)) : 0.0;
        const alignedIntoPayNSprayBayCbf = Boolean(
          liveDestRouteCbf &&
          destBearCbf <= 0.45 &&
          roadFracOpenBayCbf &&
          !all7WalledCbf &&
          bfcBayCbf >= 2.0 &&
          (!rawBevPreCbf || !Number.isFinite(Number(rawBevPreCbf.cmdArcClearM)) || Number(rawBevPreCbf.cmdArcClearM) >= 0.75)
        );
        const cmdClearBayCbf = (rawBevPreCbf && Number.isFinite(Number(rawBevPreCbf.cmdArcClearM))) ? Number(rawBevPreCbf.cmdArcClearM) : 99.0;
        const bayHomingCoastOpenOk = Boolean(
          liveDestRouteCbf
            ? (!all7WalledCbf && bfcBayCbf >= 2.0 && roadFracOpenBayCbf)
            : (bfcBayCbf >= 4.0 && cmdClearBayCbf > 2.25 && roadFracOpenBayCbf)
        );
        const isActualBayHomingTagCbf = Boolean(
          alignedIntoPayNSprayBayCbf ||
          (bayHomingCoastOpenOk && (
            tagPreCbf.indexOf("courtyard_bay") >= 0 ||
            tagPreCbf.indexOf("close_bay") >= 0 ||
            tagPreCbf.indexOf("final_garage_homing") >= 0
          ))
        );
        // FSM v225i (#2347 P1 #3): Non-forward reverse/peek/stop/align tags are ONLY exempt from forward BEV CBF
        // when `Number(act.r2) <= 0.05` — makes any future tag-inheritance forward `r2` CBF bypass structurally impossible!
        const nonFwdRevOrPeekTagCbf = Boolean(
          Number(act.r2) <= 0.05 && (
            tagPreCbf.indexOf("ego_stuck_rev") >= 0 ||
            tagPreCbf.indexOf("anti_carjack_rev") >= 0 ||
            tagPreCbf.indexOf("bumper_unstuck") >= 0 ||
            tagPreCbf.indexOf("upper_hood_reverse") >= 0 ||
            tagPreCbf.indexOf("upper_hood_brake") >= 0 ||
            tagPreCbf.indexOf("crash_cut_brake") >= 0 ||
            tagPreCbf.indexOf("gps_uturn_rev") >= 0 ||
            tagPreCbf.indexOf("quay_water_cliff_brake_rev") >= 0 ||
            tagPreCbf.indexOf("cutscene_wake_pulse") >= 0 ||
            tagPreCbf.indexOf("rear_look_r3_") >= 0 ||
            tagPreCbf.indexOf("rev_rear_impact_cut") >= 0 ||
            tagPreCbf.indexOf("mpc_gentle_reverse") >= 0 ||
            tagPreCbf.indexOf("mpc_garage_rev_escape") >= 0 ||
            tagPreCbf.indexOf("mpc_rear_peek") >= 0 ||
            tagPreCbf.indexOf("mpc_rev_stop") >= 0 ||
            tagPreCbf.indexOf("mpc_rev_brake") >= 0 ||
            tagPreCbf.indexOf("camera_align") >= 0
          )
        );
        const isExemptTagCbf = Boolean(
          k3EngineOff ||
          isActiveRollRockNow ||
          isRealMenuNow ||
          obs.s1 === "map" ||
          obs.s1 === "loading" ||
          obs.s1 === "cutscene" ||
          (obs.s1 === "in_water" && !dryLandWaterCbfVeto) ||
          isActualBayHomingTagCbf ||
          isSafeArcEscCbf ||
          nonFwdRevOrPeekTagCbf ||
          tagPreCbf.indexOf("flipped_car_roll_rock") >= 0 ||
          tagPreCbf.indexOf("sell") >= 0
        );
        const canBrakeFwdCbf = Boolean(
          (!hasMmTopNow || mmTopNow >= 3.0) &&
          motion >= 2.5 &&
          (
            (!hasFlowTopNow || flowTopNow >= 0.012) ||
            (hasMmTopNow && mmTopNow >= 5.0 && egoInfo.egoSpeed >= 0.14 && flowTopNow >= 0.006)
          )
        );
        const cbfOut = computeFinalBevSafetyCBF({
          bev: rawBevPreCbf,
          state: bevCbfState,
          dt: dt,
          hasEgoField: egoInfo.hasEgoField,
          egoSpeed: egoInfo.egoSpeed,
          actLx: act.lx,
          actR2: act.r2,
          actL2: act.l2,
          canBrakeFwd: canBrakeFwdCbf,
          fwdBrakeCooldownSec: fwdBrakeCooldownSec,
          isExempt: isExemptTagCbf,
          allowForwardExempt: isActualBayHomingTagCbf,
          hardResetState: Boolean(isActualBayHomingTagCbf || (obs.s1 === "in_water" && !dryLandWaterCbfVeto) || obs.s1 === "loading" || obs.s1 === "cutscene" || obs.s1 === "menu" || obs.s1 === "map"),
        });
        cbfHardR2Cap = cbfOut.r2Cap;
        bevCbfStallRevArmed = Boolean(cbfOut.escalateRev);
        if (cbfOut.applied) {
          act.lx = cbfOut.lx;
          act.r2 = cbfOut.r2;
          act.l2 = cbfOut.l2;
          const keepExistingStage01Tag = Boolean(
            tagPreCbf.indexOf("bev_horizon_pre_brake") >= 0 ||
            tagPreCbf.indexOf("bev_parallax_pre_brake") >= 0 ||
            tagPreCbf.indexOf("bev_pre_impact_cutoff") >= 0
          );
          if (cbfOut.tag && !keepExistingStage01Tag) {
            if (cbfOut.braked || cbfOut.r2Cut || cbfOut.steerOverridden || !activeTag) {
              activeTag = makeTag(cbfOut.tag, toggles, true);
            }
          }
          if (cbfOut.braked || cbfOut.band === "A_critical") {
            emergencyShieldActive = true;
          }
        }
        // FSM v225d..v225h (#2290/#2315/#2325 P0 #3 Hole A — Unconditional `<= 2.25m` r2=0 & `< 5.5m` r2<=0.35 CBF clamp):
        // NEVER gate `<= 2.25m` or `< 5.5m` clamp solely on `cmdArcBlocked === true` or `r2 >= 0.45`!
        // Unconditionally enforce `min(cCPre, outArcClearM, centerArcClearM) <= 2.25 -> r2 = 0` AND `< 5.5 -> r2 <= 0.35`!
        if (!isExemptTagCbf && rawBevPreCbf) {
          const stCPre = Number(rawBevPreCbf.staticCells) || 0;
          const dyCPre = Number(rawBevPreCbf.dynCells) || 0;
          const faCPre = Number(rawBevPreCbf.farCells) || 0;
          const fsCPre = Number(rawBevPreCbf.frontStaticMax) || 0;
          const cCPre = Number.isFinite(Number(rawBevPreCbf.cmdArcClearM)) ? Number(rawBevPreCbf.cmdArcClearM) : 99.0;
          const bfcPre = Number.isFinite(Number(rawBevPreCbf.bestFwdClearM)) ? Number(rawBevPreCbf.bestFwdClearM) : 99.0;
          const zeroGridPre = Boolean(cCPre <= 0.01 && bfcPre <= 0.01 && stCPre < 4 && dyCPre < 2 && faCPre < 4 && fsCPre < 0.20 && rawBevPreCbf.l5ContactLocked !== true && rawBevPreCbf.wallPinZeroMotion !== true);
          const hasExplicitCmdArcBlk = rawBevPreCbf.cmdArcBlocked === true || rawBevPreCbf.cmdArcBlocked === false;
          const bevCorroboratedHazard = Boolean(
            rawBevPreCbf.cmdArcBlocked === true ||
            (hasExplicitCmdArcBlk && (stCPre >= 60 || dyCPre >= 40 || fsCPre >= 0.30 || rawBevPreCbf.l5ContactLocked === true || rawBevPreCbf.wallPinZeroMotion === true))
          );
          if (!zeroGridPre && bevCorroboratedHazard) {
            const hasFwd7Cbf = Array.isArray(rawBevPreCbf.fwdArcClearM) && rawBevPreCbf.fwdArcClearM.length >= 7;
            const actLxIdxCbf = clamp(Math.round(((Number(act.lx) || 0.0) + 1.0) * 3.0), 0, 6);
            const arcClrCbf = hasFwd7Cbf && Number.isFinite(Number(rawBevPreCbf.fwdArcClearM[actLxIdxCbf])) ? Number(rawBevPreCbf.fwdArcClearM[actLxIdxCbf]) : 99.0;
            const ctrClrCbf = hasFwd7Cbf && Number.isFinite(Number(rawBevPreCbf.fwdArcClearM[3])) ? Number(rawBevPreCbf.fwdArcClearM[3]) : 99.0;
            const minEffClrCbf = Math.min(cCPre, arcClrCbf, Math.abs(Number(act.lx) || 0.0) <= 0.22 ? ctrClrCbf : 99.0);
            if (minEffClrCbf <= 2.25 || (rawBevPreCbf.cmdArcBlocked === true && cCPre <= 2.40)) {
              cbfHardR2Cap = 0.0;
              if (Number(act.r2) > 0.0) {
                act.r2 = 0.0;
                if (!activeTag || activeTag.indexOf("mpc_") >= 0 || activeTag.indexOf("ego_unstuck_pullout") >= 0 || activeTag.indexOf("gps_uturn_turn") >= 0 || activeTag.indexOf("corridor_sf_drive") >= 0 || activeTag.indexOf("cruise_floor") >= 0 || activeTag.indexOf("final_garage_homing") >= 0) {
                  activeTag = makeTag("bev_cbf_r2_cut", toggles, true);
                }
              }
            } else if ((minEffClrCbf < 5.5 || (rawBevPreCbf.cmdArcBlocked === true && cCPre < 5.5)) && Number(act.r2) > 0.35) {
              cbfHardR2Cap = Math.min(cbfHardR2Cap, 0.35);
              act.r2 = Math.min(Number(act.r2), cbfHardR2Cap);
            }
          }
        }
      } else {
        bevCbfStallRevArmed = false;
      }

      // Rule F: blockVehicleBailout & strict driving action-space lock
      // Pit Stop 59 (#724 Fix #2): Enforce strict `r2` vs `l2` mutual exclusion in driving SF so we NEVER
      // lock the vehicle dead by pressing gas (`r2=0.28`) and brake (`l2=0.25`) simultaneously!
      let allowUnmaskedBailoutAblation = false;
      if (inDrivingContext) {
        act.stage = "driving";
        act.rx = 0;
        act.ry = 0;
        act.ly = 0;
        // v219b (#2117 P1 #2): ALWAYS count down `fwdBrakeCooldownSec` and decay `fwdBrakePulseSec` in driving
        // (even on `neural_passthrough` when `activeTag === null`) so cooldown NEVER freezes at 1.20s!
        if (fwdBrakeCooldownSec > 0) {
          fwdBrakeCooldownSec = Math.max(0, fwdBrakeCooldownSec - dt);
        }
        if (!activeTag && Number(act.l2) <= 0.05) {
          fwdBrakePulseSec = Math.max(0, fwdBrakePulseSec - dt * 2.0);
        }
        if (activeTag) {
          // Pit Stop 107 (#926) + Pit Stop 114 (#961 v110-pit114): Keep steering dynamics state continuous across
          // `corridor_sf_drive`, `final_garage_homing`, `proactive_depth_avoid`, and `gps_uturn_turn` — reset ONLY on reverses/other modes!
          if (
            straightBoostState &&
            typeof C.resetStraightSpeedBoostState === "function" &&
            activeTag.indexOf("corridor_sf_drive") < 0
          ) {
            C.resetStraightSpeedBoostState(straightBoostState);
          }
          if (
            steerDynState &&
            typeof C.resetSteeringDynamics === "function" &&
            activeTag.indexOf("corridor_sf_drive") < 0 &&
            activeTag.indexOf("final_garage_homing") < 0 &&
            activeTag.indexOf("proactive_depth_avoid") < 0 &&
            activeTag.indexOf("gps_uturn_turn") < 0 &&
            activeTag.indexOf("guardrail_escape_detour") < 0 &&
            activeTag.indexOf("anti_carjack_getaway") < 0 &&
            activeTag.indexOf("cruise_floor") < 0 &&
            activeTag.indexOf("drop_phantom_l2") < 0 &&
            activeTag.indexOf("crash_cut_brake") < 0 &&
            activeTag.indexOf("bev_horizon_pre_brake") < 0 &&
            activeTag.indexOf("bev_parallax_pre_brake") < 0 &&
            activeTag.indexOf("bev_cbf_") < 0 &&
            activeTag.indexOf("mpc_") < 0
          ) {
            C.resetSteeringDynamics(steerDynState);
          }
          // Pit Stop 77 (#815) + FSM v221 (#2144): Hard `maxBrakePulseSec = 0.65s` + `1.20s` cooldown on ALL non-unstuck
          // forward braking so `L2` NEVER engages Reverse Gear — AND `fwdBrakeCooldownSec > 0` MUST respect `cbfHardR2Cap`
          // (never re-injecting `r2 = 0.22` into a `<2.25m` wall when `cbfHardR2Cap === 0.0`!).
          const isIntentionalReverseTag = Boolean(
            activeTag.indexOf("ego_stuck_rev") >= 0 ||
            activeTag.indexOf("anti_carjack_rev") >= 0 ||
            activeTag.indexOf("courtyard_bay_realign") >= 0 ||
            activeTag.indexOf("courtyard_bay_offset_realign") >= 0 ||
            activeTag.indexOf("bumper_unstuck") >= 0 ||
            activeTag.indexOf("upper_hood_reverse") >= 0 ||
            activeTag.indexOf("gps_uturn_rev") >= 0 ||
            activeTag.indexOf("quay_water_cliff_brake_rev") >= 0 ||
            activeTag.indexOf("cutscene_wake_pulse") >= 0 ||
            activeTag.indexOf("crash_cut_brake") >= 0 ||
            activeTag.indexOf("mpc_gentle_reverse") >= 0 ||
            activeTag.indexOf("mpc_garage_rev_escape") >= 0 ||
            activeTag.indexOf("mpc_rear_peek") >= 0
          );
          const bevBlocked225RuleF = Boolean(
            rawBevMpcNow &&
            rawBevMpcNow.cmdArcBlocked === true &&
            Number.isFinite(Number(rawBevMpcNow.cmdArcClearM)) &&
            Number(rawBevMpcNow.cmdArcClearM) <= 2.35
          );
          // FSM v225d (#2290 P1 `c06 t=59.46 / t=72.21` cure): NEVER re-inject forward gas `r2 = 0.22`
          // during `fwdBrakeCooldownSec > 0` on MPC/CBF emergency-brake or yield tags — coast cleanly (`r2=0, l2=0`)!
          const isSafetyBrakeNoGasTag = Boolean(
            activeTag.indexOf("mpc_emergency_brake") >= 0 ||
            activeTag.indexOf("mpc_traffic_yield") >= 0 ||
            activeTag.indexOf("mpc_clearance_hold") >= 0 ||
            activeTag.indexOf("mpc_speed_brake") >= 0 ||
            activeTag.indexOf("bev_cbf_") >= 0 ||
            activeTag.indexOf("bev_pre_impact") >= 0 ||
            activeTag.indexOf("bev_horizon_pre_brake") >= 0 ||
            activeTag.indexOf("bev_parallax_pre_brake") >= 0
          );
          if (!isIntentionalReverseTag && Number(act.l2) > 0.05) {
            if (fwdBrakeCooldownSec > 0) {
              act.l2 = 0.0;
              if (Number(act.r2) < 0.05 && uC >= 0.35 && cbfHardR2Cap > 0.05 && !bevBlocked225RuleF && !isSafetyBrakeNoGasTag) {
                act.r2 = Number(Math.min(0.22, cbfHardR2Cap).toFixed(4));
              }
            } else {
              fwdBrakePulseSec += dt;
              if ((fwdBrakePulseSec + 1e-6) >= 0.65) {
                fwdBrakePulseSec = 0;
                fwdBrakeCooldownSec = 1.20;
                brakeCreepCooldownPulsePending = true;
                act.l2 = 0.0;
              }
            }
          } else if (!isIntentionalReverseTag) {
            fwdBrakePulseSec = Math.max(0, fwdBrakePulseSec - dt * 2.0);
          }
          if (!isIntentionalReverseTag && cbfHardR2Cap < 1.0 && Number(act.r2) > cbfHardR2Cap) {
            act.r2 = cbfHardR2Cap;
          }
          if (Number(act.l2) > 0.05) {
            act.r2 = 0;
          } else if (Number(act.r2) > 0.05) {
            act.l2 = 0;
          } else if (Number(act.r2) > 0 && Number(act.l2) > 0) {
            if (Number(act.r2) >= Number(act.l2)) act.l2 = 0;
            else act.r2 = 0;
          }
        } else if (!allDrivingOff && toggles.phantomL2Filter && Number(act.r2) > 0 && Number(act.l2) > 0) {
          // v188 + v190 (#1620/#1621 Fix 2 — Strict 0.0000% r2>0 && l2>0 Mutual Exclusion):
          // Eliminate BOTH large (>0.05) AND sub-deadzone (0<min<=0.047) neural_passthrough r2+l2 bleed (1,305 -> 0)!
          const hadSubstantialL2 = Number(act.l2) > 0.05;
          const openRoadFinalMutex = uC >= 0.45 && uL >= 0.32 && uR >= 0.32 && rawDiff <= 15.0;
          if (Number(act.r2) >= Number(act.l2) || openRoadFinalMutex) {
            act.l2 = 0;
            if (hadSubstantialL2 && openRoadFinalMutex && toggles.throttleFloor && uC >= 0.40 && Number(act.r2) < 0.32 && cbfHardR2Cap > 0.05) {
              act.r2 = Number(Math.min(0.36, cbfHardR2Cap).toFixed(4));
            }
          } else {
            act.r2 = 0;
          }
          if (cbfHardR2Cap < 1.0 && Number(act.r2) > cbfHardR2Cap) {
            act.r2 = cbfHardR2Cap;
          }
        }
        // FSM v225d/v225e (#2290/#2297 P0): Track unified reverse burst duration AND exact 15.0s sliding-window
        // reverse usage across ALL reverse tags (`ego_stuck_rev`, `mpc_gentle_reverse`, `mpc_garage_rev_escape`,
        // `upper_hood_reverse`, `bumper_unstuck`) so reverse NEVER exceeds `<= 2.5s` burst or `<= 4.5s/15s`!
        const tagBurstChk = String(activeTag || "");
        const isAnyRevTickNow = Boolean(
          Number(act.l2) > 0.05 && (
            tagBurstChk.indexOf("ego_stuck_rev") >= 0 ||
            tagBurstChk.indexOf("mpc_gentle_reverse") >= 0 ||
            tagBurstChk.indexOf("mpc_garage_rev_escape") >= 0 ||
            tagBurstChk.indexOf("upper_hood_reverse") >= 0 ||
            tagBurstChk.indexOf("bumper_unstuck") >= 0
          )
        );
        const isRevBurstTickNow = Boolean(
          isAnyRevTickNow &&
          tagBurstChk.indexOf("mpc_garage_rev_escape") < 0
        );
        if (isAnyRevTickNow) {
          advanceEgoRevWindow(0, dt);
        }
        if (isRevBurstTickNow) {
          unifiedRevBurstSec += dt;
        } else {
          unifiedRevBurstSec = 0;
        }
        // FSM v225g (#2315 P0 #1a — E291 c08 see-through perimeter-fence lot loop detector & 6.0s aisle detour):
        fenceDetourSt.clockSec += dt;
        if (isAnyRevTickNow) {
          fenceDetourSt.activeRevDurSec += dt;
        } else {
          if (fenceDetourSt.activeRevDurSec >= 0.25 && (fenceDetourSt.clockSec - fenceDetourSt.lastBurstClockSec) >= 1.0) {
            fenceDetourSt.revBursts.push({ t: fenceDetourSt.clockSec });
            fenceDetourSt.lastBurstClockSec = fenceDetourSt.clockSec;
          }
          fenceDetourSt.activeRevDurSec = 0;
        }
        while (fenceDetourSt.revBursts.length > 0 && fenceDetourSt.revBursts[0].t < fenceDetourSt.clockSec - 18.0) {
          fenceDetourSt.revBursts.shift();
        }
        const mmRoadAheadDet = (obs.minimapGeo && Number.isFinite(Number(obs.minimapGeo.roadAhead)))
          ? Number(obs.minimapGeo.roadAhead) : 0.0;
        const bfcDet = rawBevMpcNow ? (Number(rawBevMpcNow.bestFwdClearM) || 0) : 0;
        const cCDet = rawBevMpcNow ? (Number(rawBevMpcNow.cmdArcClearM) || 0) : 0;
        const rfDet = Number(obs.roadFrac) || 0;
        // FSM v225j (#2359 P0 #1 — E294 c07/c08/c09 boulevard fence-detour breakout):
        // Swift dwaHorizonM caps bfc at 7.5..10.5m at slow speed (old bfc >= 14.0m was mathematically unreachable!).
        // Cancel detour after >= 1.5s at `bfc >= 7.0m && roadFrac >= 0.20 && egoSpeed >= 0.14`, OR fast breakout
        // when cruising on an open boulevard (`minimapGeo.roadAhead >= 0.45 && roadFrac >= 0.20 && bfc >= 5.5m && !blk`),
        // NEVER arm fenceDetour while already on an open street, and restore `detourLeftSec = 5.5s`!
        const openStreetMinimapDet = Boolean(
          !indoorGarageMpcNow &&
          rawBevMpcNow &&
          rawBevMpcNow.cmdArcBlocked !== true &&
          bfcDet >= 5.5 &&
          cCDet >= 5.5 &&
          mmRoadAheadDet >= 0.45 &&
          rfDet >= 0.20 &&
          (!egoInfo.hasEgoField || egoInfo.egoSpeed >= 0.09)
        );
        const openStreetBreakoutNow = Boolean(
          !indoorGarageMpcNow &&
          rawBevMpcNow &&
          rawBevMpcNow.cmdArcBlocked !== true &&
          bfcDet >= 7.0 &&
          egoInfo.hasEgoField && egoInfo.egoSpeed >= 0.14 &&
          rfDet >= 0.20
        );
        if (openStreetBreakoutNow || openStreetMinimapDet) {
          fenceDetourSt.cleanStreetSec += dt;
          const fastMinimapBreak = Boolean(
            openStreetMinimapDet &&
            fenceDetourSt.detourLeftSec > 0 &&
            fenceDetourSt.cleanStreetSec >= 0.85
          );
          if (fastMinimapBreak || fenceDetourSt.cleanStreetSec >= 1.5) {
            fenceDetourSt.revBursts.length = 0;
            fenceDetourSt.detourLeftSec = 0;
            if (fastMinimapBreak) fenceDetourSt.cleanStreetSec = 0;
          }
        } else if (isAnyRevTickNow || !rawBevMpcNow || rawBevMpcNow.cmdArcBlocked === true || bfcDet < 4.5) {
          fenceDetourSt.cleanStreetSec = 0;
        } else {
          fenceDetourSt.cleanStreetSec = Math.max(0, fenceDetourSt.cleanStreetSec - dt * 0.75);
        }
        if (fenceDetourSt.detourLeftSec > 0) {
          const detourAgeSec = fenceDetourSt.clockSec - (Number(fenceDetourSt.detourArmedClockSec) || 0);
          // Count down `detourLeftSec` ONLY during actual forward aisle driving (`r2 > 0.05`) so reversing/peeking/braking
          // never burns away the 5.5s aisle cruise before the car starts rolling (20s age failsafe cap)!
          if (Number(act.r2) > 0.05) {
            fenceDetourSt.detourLeftSec = Math.max(0, fenceDetourSt.detourLeftSec - dt);
          }
          if (fenceDetourSt.detourLeftSec <= 0 || detourAgeSec >= 20.0) {
            fenceDetourSt.detourLeftSec = 0;
            fenceDetourSt.lastDetourEndClockSec = fenceDetourSt.clockSec;
          }
        }
        const suppressArmOnOpenStreet = Boolean(
          rawBevMpcNow &&
          rawBevMpcNow.cmdArcBlocked !== true &&
          bfcDet >= 5.5 &&
          cCDet >= 5.5 &&
          mmRoadAheadDet >= 0.45 &&
          rfDet >= 0.22 &&
          (!egoInfo.hasEgoField || egoInfo.egoSpeed >= 0.14)
        );
        if (fenceDetourSt.revBursts.length >= 2 && fenceDetourSt.detourLeftSec <= 0 && !indoorGarageMpcNow && !payNSprayCloseMpcExempt && !suppressArmOnOpenStreet) {
          const lMDet = rawBevMpcNow ? (Number(rawBevMpcNow.leftClearM) || 0) : 0;
          const rMDet = rawBevMpcNow ? (Number(rawBevMpcNow.rightClearM) || 0) : 0;
          const bArcDet = rawBevMpcNow ? (Number(rawBevMpcNow.bestArcSteer) || 0) : 0;
          const navDet = Number(obs.minimapNavSteer) || 0;
          let chosenSign = 1;
          if (Math.max(lMDet, rMDet) >= 5.5 && Math.abs(rMDet - lMDet) >= 1.5) {
            chosenSign = rMDet > lMDet ? 1 : -1;
          } else if ((fenceDetourSt.clockSec - fenceDetourSt.lastDetourEndClockSec) <= 35.0) {
            chosenSign = -(Number(fenceDetourSt.detourSign) || 1);
          } else if (Math.abs(rMDet - lMDet) >= 1.0) {
            chosenSign = rMDet > lMDet ? 1 : -1;
          } else if (Math.abs(bArcDet) >= 0.20) {
            chosenSign = bArcDet >= 0 ? 1 : -1;
          } else {
            chosenSign = navDet >= 0 ? -1 : 1;
          }
          fenceDetourSt.detourSign = chosenSign;
          fenceDetourSt.detourLeftSec = 5.5;
          fenceDetourSt.detourArmedClockSec = fenceDetourSt.clockSec;
          fenceDetourSt.revBursts.length = 0;
          fenceDetourSt.cleanStreetSec = 0;
        }
        prevTickZeroPedalOrCbfCut = Boolean(
          tagBurstChk.indexOf("bev_cbf_r2_cut") >= 0 ||
          tagBurstChk.indexOf("bev_pre_impact_cutoff") >= 0 ||
          tagBurstChk.indexOf("rev_rear_impact_cut") >= 0 ||
          (Number(act.r2) <= 0.01 && Number(act.l2) <= 0.01)
        );
        const hasTri = Array.isArray(act.buttons) && act.buttons.indexOf("triangle") >= 0;
        if (hasTri) {
          if (toggles.blockVehicleBailout) {
            if (!activeTag) {
              activeTag = makeTag("block_bailout", toggles, true);
            }
            act.buttons = [];
          } else {
            allowUnmaskedBailoutAblation = true;
            if (!shadowTag) {
              shadowTag = makeTag("block_bailout", toggles, false);
            }
          }
        } else if (toggles.blockVehicleBailout) {
          if (
            (activeTag === "pos:rear_look_r3_peek" || activeTag === "pos:mpc_rear_peek") &&
            Array.isArray(act.buttons) &&
            act.buttons.indexOf("r3") >= 0
          ) {
            act.buttons = ["r3"];
          } else {
            act.buttons = [];
          }
        }
        // v108-user-driving-polish (#941 Item 4 — Blocking NPC Car Horn `l3` Pulse):
        // Crisp 0.25s `buttons: ["l3"]` (3.0s cooldown, K6 driving-mask clean -> 0 masked inputs!) when closing on
        // a slow/stopped NPC car ahead (`leadCar.present && |cx| <= 0.52 && dist < 0.42 && (closingRate > 0.02 || egoSpeed < 0.18)`).
        if (hornCooldownSec > 0) {
          hornCooldownSec = Math.max(0, hornCooldownSec - dt);
        }
        if (hornPulseLeftSec > 0) {
          hornPulseLeftSec = Math.max(0, hornPulseLeftSec - dt);
          if (hornPulseLeftSec <= 0) {
            hornCooldownSec = 3.0;
          }
        }
        if (!allowUnmaskedBailoutAblation && activeTag && !emergencyShieldActive && !k3EngineOff && !isRealMenuNow && obs.s1 !== "map") {
          const leadHorn = (obs.traffic && obs.traffic.leadCar && typeof obs.traffic.leadCar === "object") ? obs.traffic.leadCar : null;
          const leadHornCx = (leadHorn && leadHorn.cx !== undefined && leadHorn.cx !== null && Number.isFinite(Number(leadHorn.cx)))
            ? Number(leadHorn.cx)
            : 0.0;
          const leadHornDist = (leadHorn && Number.isFinite(Number(leadHorn.dist))) ? Number(leadHorn.dist) : 1.0;
          const leadHornClosing = (leadHorn && Number.isFinite(Number(leadHorn.closingRate))) ? Number(leadHorn.closingRate) : 0.0;
          const blockingNpcForHorn = Boolean(
            leadHorn &&
            leadHorn.present === true &&
            Math.abs(leadHornCx) <= 0.52 &&
            leadHornDist < 0.42 &&
            (leadHornClosing > 0.02 || egoInfo.egoSpeed < 0.18)
          );
          if (hornPulseLeftSec <= 0 && hornCooldownSec <= 0 && blockingNpcForHorn) {
            hornPulseLeftSec = 0.25;
          }
          if (hornPulseLeftSec > 0) {
            act.buttons = ["l3"];
          }
        }
      } else {
        hornPulseLeftSec = 0;
        act.stage = obs.s1 === "menu" ? "sell_car_menu" : "on_foot";
        // v190 (#1620/#1621 Fix 2) + v225c (#2276 K6 menu hygiene):
        // Zero sub-deadzone V4.0 neural_passthrough r2/l2 bleed while non-driving, AND on `sell_car_menu`
        // strictly clear analog axes & non-menu buttons (e.g. R3) so K6 NEVER leaks when `exitOnStateChange:false`!
        if (!allDrivingOff) {
          act.r2 = 0;
          act.l2 = 0;
          act.ry = 0;
          if (act.stage === "sell_car_menu") {
            act.lx = 0;
            act.ly = 0;
            act.rx = 0;
            act.ry = 0;
            if (Array.isArray(act.buttons) && act.buttons.length > 0) {
              act.buttons = act.buttons.filter((b) => b === "cross" || b === "circle" || b === "dpad_up" || b === "dpad_down" || b === "dpad_left" || b === "dpad_right");
            }
          }
        }
      }

      // v213 Stage 4 (#2046 Driving Low-Speed / Stuck / Idle ±5° Micro-Parallax Hook):
      // Trigger STRICTLY when stopped/idle (`r2 < 0.05 && l2 < 0.05 && egoSpeed < 0.10`), NEVER at high speed,
      // NEVER interrupting pre-impact/fast wall-pin reverse, and NEVER during Pay 'n' Spray bay approach,
      // using K6-clean `stage: "qte_lockpick"` (`0` K6 masks, `0%` r2+l2)!
      const ovRootPar = globalThis.__FSM_OVERRIDES__;
      const liveNodeOvPar = (ovRootPar && typeof ovRootPar === "object" && ovRootPar.nodeParams && typeof ovRootPar.nodeParams === "object")
        ? ovRootPar.nodeParams.opt_a_toggle_shield
        : null;
      const drivingParallaxEnabled = Boolean(
        c.enableDrivingMicroParallax === true ||
        (liveNodeOvPar && liveNodeOvPar.enableDrivingMicroParallax === true)
      );
      if (drivingParallaxCooldownSec > 0) {
        drivingParallaxCooldownSec = Math.max(0, drivingParallaxCooldownSec - dt);
      }
      const bevParObs = readObsBev(obs);
      const parCmdClearM = (bevParObs && bevParObs.cmdArcClearM !== undefined && bevParObs.cmdArcClearM !== null && Number.isFinite(Number(bevParObs.cmdArcClearM)))
        ? Number(bevParObs.cmdArcClearM) : 99.0;
      const parFrontMin6 = (bevParObs && bevParObs.parallaxFrontMinM !== undefined && bevParObs.parallaxFrontMinM !== null && Number.isFinite(Number(bevParObs.parallaxFrontMinM)))
        ? Number(bevParObs.parallaxFrontMinM) : 99.0;
      const parFs6 = (bevParObs && bevParObs.frontStaticMax !== undefined && bevParObs.frontStaticMax !== null && Number.isFinite(Number(bevParObs.frontStaticMax)))
        ? Number(bevParObs.frontStaticMax) : 0.0;
      const unclearNearObstacle6m = Boolean(
        Number(act.r2) <= 0.50 &&
        motion < 2.2 && (
          (bevParObs && bevParObs.cmdArcBlocked === true && parCmdClearM < 6.0) ||
          (parCmdClearM > 0.10 && parCmdClearM < 6.0 && parFs6 < 0.55) ||
          (parFrontMin6 > 0.10 && parFrontMin6 < 6.0) ||
          (uC < 0.42 && parFs6 < 0.50)
        )
      );
      const drivingSlowOrStoppedNow = Boolean(
        inDrivingContext &&
        !allDrivingOff &&
        !k3EngineOff &&
        obs.s1 === "in_vehicle" &&
        !liveDestInH &&
        !(obs.route && obs.route.destInMinimap === true) &&
        egoInfo.hasEgoField &&
        egoInfo.egoSpeed < 0.10 &&
        (!hasFlowTopNow || flowTopNow < 0.015) &&
        (Number(act.r2) < 0.05 || unclearNearObstacle6m) &&
        Number(act.l2) < 0.05 &&
        !emergencyShieldActive &&
        egoUnstuckLeftSec <= 0 &&
        unstuckLeftSec <= 0 &&
        unstuckPulloutLeftSec <= 0 &&
        guardrailEscapeLeftSec <= 0 &&
        gpsUturnLeftSec <= 0 &&
        gpsUturnRevLeftSec <= 0 &&
        courtyardBayRealignLeftSec <= 0 &&
        courtyardBayPullInLeftSec <= 0 &&
        closeBayOffsetPhase1LeftSec <= 0 &&
        closeBayOffsetPhase2LeftSec <= 0 &&
        bevWallPinFastSec <= 0 &&
        bevPreImpactSec <= 0 &&
        !rearPeekActive &&
        !rearPeekFinishedThisTick &&
        (!activeTag || activeTag.indexOf("corridor_sf_drive") >= 0 || activeTag.indexOf("cruise_floor") >= 0) &&
        activeTag !== "pos:rear_look_r3_peek" &&
        activeTag !== "pos:rear_look_r3_settle" &&
        activeTag !== "pos:rev_rear_impact_cut"
      );
      if (!drivingSlowOrStoppedNow) {
        drivingParallaxLeftSec = 0;
      } else if (drivingParallaxLeftSec <= 0 && drivingParallaxCooldownSec <= 0 && drivingParallaxEnabled) {
        drivingParallaxTotalDur = 0.80;
        drivingParallaxLeftSec = drivingParallaxTotalDur;
      }
      if (drivingParallaxLeftSec > 0 && drivingSlowOrStoppedNow) {
        const halfPar = drivingParallaxTotalDur * 0.5;
        const rxPar = drivingParallaxLeftSec > halfPar ? 0.18 : -0.18;
        drivingParallaxLeftSec = Math.max(0, drivingParallaxLeftSec - dt);
        if (drivingParallaxLeftSec <= 0) {
          drivingParallaxCooldownSec = 6.0;
        }
        yield {
          lx: 0,
          ly: 0,
          rx: rxPar,
          ry: 0,
          r2: 0,
          l2: 0,
          buttons: [],
          stage: "qte_lockpick",
          tag: "pos:driving_parallax_scan",
        };
        elapsed += dt;
        continue;
      }

      if (allowUnmaskedBailoutAblation) {
        act.allowUnmaskedNegSample = true;
      }

      if (activeTag) {
        interventions++;
        act.tag = activeTag;
      } else if (shadowTag) {
        act.tag = shadowTag;
      } else {
        act.tag = makeTag("neural_passthrough", toggles, false);
      }

      // v204 Cure #2 (#1891 SELL #7 steering-wobble cure):
      // Unified dt-scaled forward-driving steering slew-rate limiter across ALL forward driving modes
      // (`neural_passthrough`, `corridor_sf_drive`, `cruise_floor`, `drop_phantom_l2`, `final_garage_homing`,
      // `proactive_depth_avoid`, `crash_cut_brake`, `ego_unstuck_pullout`, `gps_uturn_turn`), eliminating
      // single-frame mode-handoff snaps (`|Δlx| >= 0.45`) and corridor/neural micro-flip chatter!
      // Preserves exact verbatim `mlAct` on `allDrivingOff` / shadow ablation AND exact lock on stationary reverses/roll-rock!
      if (inDrivingContext && !allDrivingOff && act.stage === "driving") {
        const curTagSlew = String(act.tag || "");
        const isReverseOrRollExactTag = Boolean(
          curTagSlew.indexOf("ego_stuck_rev") >= 0 ||
          curTagSlew.indexOf("ego_unstuck_pullout") >= 0 ||
          curTagSlew.indexOf("guardrail_escape_detour") >= 0 ||
          curTagSlew.indexOf("bumper_unstuck") >= 0 ||
          curTagSlew.indexOf("courtyard_bay_realign") >= 0 ||
          curTagSlew.indexOf("courtyard_bay_offset_realign") >= 0 ||
          curTagSlew.indexOf("flipped_car_roll_rock") >= 0 ||
          curTagSlew.indexOf("gps_uturn_rev") >= 0 ||
          curTagSlew.indexOf("upper_hood_pullout") >= 0 ||
          curTagSlew.indexOf("upper_hood_reverse") >= 0 ||
          curTagSlew.indexOf("highspeed_steer") >= 0 ||
          curTagSlew.indexOf("quay_water_cliff_brake_rev") >= 0 ||
          curTagSlew.indexOf("anti_carjack_rev") >= 0 ||
          curTagSlew.indexOf("rear_look_r3_") >= 0 ||
          curTagSlew.indexOf("rev_rear_impact_cut") >= 0 ||
          curTagSlew.indexOf("mpc_gentle_reverse") >= 0 ||
          curTagSlew.indexOf("mpc_garage_rev_escape") >= 0 ||
          curTagSlew.indexOf("mpc_rear_peek") >= 0 ||
          curTagSlew.indexOf("mpc_rev_stop") >= 0 ||
          curTagSlew.indexOf("mpc_rev_brake") >= 0 ||
          (curTagSlew.indexOf("upper_hood_brake") >= 0 && Math.abs(uR - uL) >= 0.45) ||
          (curTagSlew.indexOf("crash_cut_brake") >= 0 && Math.abs(uR - uL) >= 0.35) ||
          (forceCorridorSF && curTagSlew.indexOf("corridor_sf_drive") >= 0 && !prevWasCorridorSlew)
        );
        const isMpcForwardSlewTag = Boolean(curTagSlew.indexOf("pos:mpc_") === 0 && !isReverseOrRollExactTag);
        const isMpcEmergencySlewTag = Boolean(
          curTagSlew.indexOf("mpc_emergency_brake") >= 0 ||
          curTagSlew.indexOf("mpc_traffic_yield") >= 0 ||
          curTagSlew.indexOf("mpc_clearance_hold") >= 0
        );
        const isBevCbfSlewTag = curTagSlew.indexOf("bev_cbf_") >= 0;
        const isEmergencyForwardSlewTag = Boolean(
          emergencyShieldActive ||
          isBevCbfSlewTag ||
          isMpcEmergencySlewTag ||
          curTagSlew.indexOf("upper_hood_brake") >= 0 ||
          curTagSlew.indexOf("crash_cut_brake") >= 0 ||
          curTagSlew.indexOf("proactive_depth_avoid") >= 0 ||
          curTagSlew.indexOf("gps_uturn_turn") >= 0
        );
        const targetLxSlew = clamp(Number(act.lx) || 0, -1.0, 1.0);
        if (!unifiedSlew.initialized || isReverseOrRollExactTag) {
          unifiedSlew.initialized = true;
          unifiedSlew.lx = targetLxSlew;
          const initSgn = targetLxSlew >= 0.06 ? 1 : (targetLxSlew <= -0.06 ? -1 : 0);
          if (initSgn !== 0) {
            unifiedSlew.holdSign = initSgn;
            unifiedSlew.holdSec = 0.25;
          }
          if (steerDynState && curTagSlew.indexOf("ego_unstuck_pullout") >= 0) {
            steerDynState.initialized = true;
            steerDynState.prevOutLx = targetLxSlew;
            steerDynState.prevTargetLx = targetLxSlew;
            steerDynState.lpTarget = targetLxSlew;
          }
        } else {
          let desiredLxSlew = targetLxSlew;
          // Gentle anti-chatter sign-flip deadband on non-emergency, non-homing, non-sharp-corner cruise:
          // ignore tiny opposite-sign jitter (`|target| < 0.28`) while recent direction hold (`0.45s` / `0.55s` straight cruise) is active!
          const sharpCornerNowSlew = Boolean(
            (Number(obs.minimapGpsConf) || 0) >= 0.55 &&
            ((Number(obs.minimapTurnAhead) || 0) >= 0.65 || Math.abs(Number(obs.minimapNearSteer) || 0) >= 0.45)
          );
          const isGentleCruiseTag = Boolean(
            !isEmergencyForwardSlewTag &&
            curTagSlew.indexOf("final_garage_homing") < 0
          );
          const straightOpenCruiseSlew = Boolean(
            isGentleCruiseTag &&
            !sharpCornerNowSlew &&
            egoInfo.hasEgoField &&
            egoInfo.egoSpeed >= 0.22
          );
          if (unifiedSlew.holdSec > 0) {
            unifiedSlew.holdSec = Math.max(0, Number(unifiedSlew.holdSec) - dt);
          }
          if (
            isGentleCruiseTag &&
            !isMpcForwardSlewTag &&
            unifiedSlew.holdSign !== 0 &&
            unifiedSlew.holdSec > 0 &&
            (desiredLxSlew * unifiedSlew.holdSign) < 0 &&
            Math.abs(desiredLxSlew) < 0.28
          ) {
            desiredLxSlew = 0.0;
          }
          const isHomingSlewTag = curTagSlew.indexOf("final_garage_homing") >= 0;
          // v205 Win #1 (#1907/#1908 E251 periodic ~100ms tick-gap slew-spike cure!):
          // Cap `effDtSlew <= 0.050s` so 95-184ms live OCR/capture hiccups NEVER jump >=0.45 in one tick!
          const effDtSlew = clamp(dt, 0.005, 0.050);
          const maxRateSlew = isBevCbfSlewTag
            ? 7.5
            : (isEmergencyForwardSlewTag ? 5.5 : ((isHomingSlewTag || sharpCornerNowSlew) ? 4.5 : 3.2));
          const maxStepSlew = (isMpcForwardSlewTag && !isEmergencyForwardSlewTag)
            ? Math.min(0.14, maxRateSlew * effDtSlew)
            : (maxRateSlew * effDtSlew);
          const prevLxSlew = Number(unifiedSlew.lx) || 0.0;
          // Always allow high-speed safety cap (`egoSpeed > 0.35`) to reduce `|lx|` immediately toward 0!
          const highSpeedSafetyClampDown = Boolean(
            egoInfo.hasEgoField &&
            egoInfo.egoSpeed > 0.35 &&
            (desiredLxSlew * prevLxSlew) >= 0 &&
            Math.abs(desiredLxSlew) < Math.abs(prevLxSlew)
          );
          const nextLxSlew = highSpeedSafetyClampDown
            ? Number(desiredLxSlew.toFixed(4))
            : Number(clamp(prevLxSlew + clamp(desiredLxSlew - prevLxSlew, -maxStepSlew, maxStepSlew), -1.0, 1.0).toFixed(4));
          act.lx = nextLxSlew;
          unifiedSlew.lx = nextLxSlew;
          if (latticeMpcState && isMpcForwardSlewTag) {
            latticeMpcState.prevLx = nextLxSlew;
          }
          // v205 Win #4 (#1907/#1908): Lower latch threshold `0.12 -> 0.06` (`0.55s` hold on straight open cruise `egoSpeed>=0.22`)
          // to kill ±0.08..±0.11 highway weaving without dulling real corners!
          const outSgn = nextLxSlew >= 0.06 ? 1 : (nextLxSlew <= -0.06 ? -1 : 0);
          if (outSgn !== 0) {
            unifiedSlew.holdSign = outSgn;
            unifiedSlew.holdSec = straightOpenCruiseSlew ? 0.55 : 0.45;
          }
          // Keep `steerDynState.prevOutLx` synchronized across `neural_passthrough` / `cruise_floor` / `crash_cut_brake` / `upper_hood_brake`
          // so handing back to `corridor_sf_drive` NEVER starts from a stale or zeroed damper!
          if (steerDynState && curTagSlew.indexOf("corridor_sf_drive") < 0 && curTagSlew.indexOf("final_garage_homing") < 0) {
            steerDynState.initialized = true;
            steerDynState.prevOutLx = nextLxSlew;
            steerDynState.prevTargetLx = nextLxSlew;
            steerDynState.lpTarget = nextLxSlew;
          }
        }
        prevWasCorridorSlew = curTagSlew.indexOf("corridor_sf_drive") >= 0;
      } else if (!inDrivingContext) {
        prevWasCorridorSlew = false;
        unifiedSlew.initialized = false;
        unifiedSlew.lx = 0.0;
        unifiedSlew.holdSign = 0;
        unifiedSlew.holdSec = 0.0;
        unifiedSlew.upperHoodLockSec = 0.0;
        unifiedSlew.upperHoodLockedSign = 0;
        resetBevSmoothState();
        resetLatticeMpcState();
      }

      if (activeTag && activeTag.indexOf("ego_unstuck_pullout") >= 0 && Math.abs(Number(act.lx)) >= 0.25) {
        lastPulloutSteerUsed = Number(act.lx);
      }
      prevCmdDrivingActuation = Boolean(
        act.stage === "driving" &&
        (Number(act.r2) >= 0.25 || Number(act.l2) >= 0.24)
      );
      prevCmdMoveThrottle = Boolean(
        act.stage === "driving" &&
        Number(act.r2) >= 0.20
      );
      prevCmdR2Flip = act.stage === "driving" ? (Number(act.r2) || 0) : 0;
      prevCmdL2Flip = act.stage === "driving" ? (Number(act.l2) || 0) : 0;
      yield act;
      elapsed += dt;
    }

    return {
      ok: true,
      reason: "slice_complete",
      needsHotwire: sawK3 || Boolean(ctx.flags && ctx.flags.k3NeedsHotwire),
      causalVehicleLatched: causalVehicleLatched,
      vehicleConfirmedDriven: vehicleConfirmedDriven,
      nonVehicleSec: nonVehicleSec,
      cleanDriveNoGpsSec: cleanDriveNoGpsSec,
      sinceDestInMinimapSec: sinceDestInMinimapSec,
      lastDestDistNorm: lastDestDistNorm,
      sinceCloseBaySec: sinceCloseBaySec,
      closeBayOffsetAttempts: closeBayOffsetAttempts,
      sliceMovedPhysically: sliceMovedPhysically,
      sliceMaxHoodDrift: sliceMaxHoodDrift,
      sliceLowMotionSec: sliceLowMotionSec,
      sliceSustainedDriveSec: sliceSustainedDriveSec,
      stuckReversesInSlice: stuckReversesInSlice,
      sliceGpsSec: sliceGpsSec,
      sliceGpsRatio: elapsed > 0 ? (sliceGpsSec / elapsed) : 0,
      survivalInterrupts: survivalInterrupts,
      interventions: interventions,
      elapsed: elapsed,
    };
  }

  /**
   * FSM v225f (#2304 P1 #3): Single-source-of-truth BEV CBF clamp for standalone forward micro-skills
   * (`pos:relay_hud_wake`, `pos:post_steal_seat_settle`, etc.) so `DRV blk225` is strictly `0` everywhere!
   */
  function clampRelayForwardActionByBev(obs, rawAct) {
    if (globalThis.__FSM_BEV_CBF__ && typeof globalThis.__FSM_BEV_CBF__.clampRelayForwardActionByBev === "function") {
      return globalThis.__FSM_BEV_CBF__.clampRelayForwardActionByBev(obs, rawAct);
    }
    const out = Object.assign({ lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0, buttons: [], stage: "driving" }, rawAct || {});
    const bev = (obs && typeof obs === "object")
      ? ((obs.bev && typeof obs.bev === "object") ? obs.bev : ((obs.bev25cm && typeof obs.bev25cm === "object") ? obs.bev25cm : null))
      : null;
    if (!bev || bev.bev3dVoxelActive !== true) return out;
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
    if (bev.cmdArcBlocked === true) {
      const stC = Number(bev.staticCells) || 0;
      const dyC = Number(bev.dynCells) || 0;
      const faC = Number(bev.farCells) || 0;
      const fsC = Number(bev.frontStaticMax) || 0;
      const cC = Number.isFinite(Number(bev.cmdArcClearM)) ? Number(bev.cmdArcClearM) : 99.0;
      const bfc = Number.isFinite(Number(bev.bestFwdClearM)) ? Number(bev.bestFwdClearM) : 99.0;
      const zeroGrid = Boolean(cC <= 0.01 && bfc <= 0.01 && stC < 4 && dyC < 2 && faC < 4 && fsC < 0.20 && bev.l5ContactLocked !== true && bev.wallPinZeroMotion !== true);
      if (!zeroGrid) {
        if (cC <= 2.30) out.r2 = 0.0;
        else if (cC < 5.5 && Number(out.r2) >= 0.45) out.r2 = 0.35;
      }
    }
    if (Number(out.l2) > 0.01) out.r2 = 0.0;
    if (Number(out.r2) > 0.01) out.l2 = 0.0;
    return out;
  }

  globalThis.PHONE_BACK_CIRCLE_SIG = PHONE_BACK_CIRCLE_SIG;
  globalThis.matchPhoneBackCircle = matchPhoneBackCircle;
  globalThis.__FSM_OPT_A_HELPERS__ = {
    computeControlledReverseL2: computeControlledReverseL2,
    checkRearImpactReverseCut: checkRearImpactReverseCut,
    planReverseFromRearPeek: planReverseFromRearPeek,
    canEmitR3RearPeek: canEmitR3RearPeek,
    computeStage0HorizonAvoidance: computeStage0HorizonAvoidance,
    computeFinalBevSafetyCBF: computeFinalBevSafetyCBF,
    clampRelayForwardActionByBev: clampRelayForwardActionByBev,
  };
  globalThis.__FSM_OPT_A_LEGACY__ = {
    opt_a_toggle_shield: opt_a_toggle_shield,
    PHONE_BACK_CIRCLE_SIG: PHONE_BACK_CIRCLE_SIG,
    matchPhoneBackCircle: matchPhoneBackCircle,
    helpers: globalThis.__FSM_OPT_A_HELPERS__,
  };
})();
