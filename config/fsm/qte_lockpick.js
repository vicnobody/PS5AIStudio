// qte_lockpick.js — 極簡勾車鎖 6 步動態迴圈（可單獨執行，也可被主流程 call/return）
// 實測基準（Blocker #4 暗車庫 (R) 圓環，由 extract_feature_sig.py 實測產出）：POS=1.000 vs NEG=0.450 / 0.060

(function () {
  const LOCKPICK_RING_SIG = {
    id: "lockpick_r_ring_v1",
    roi: [0.35, 0.35, 0.65, 0.65],
    brightCoreThreshold: 0.72,
    brightCoreTarget: 0.50,
    chromaTint: {
      minLuma: 0.30,
      minRG: 9.0,
      minBG: -4.0,
      hotRedMinLuma: 0.25,
      hotRedMinR: 135.0,
      hotRedMinRG: 24.0,
      targetRatio: 0.20,
    },
    radialContrast: {
      rCoreFracH: 0.02,
      rMidFracH: 0.05,
      rOuterFracH: 0.08,
      outerWeight: 0.60,
      midWeight: 0.40,
      targetContrast: 0.42,
    },
    patchSize: 12,
    patchLuma: [
      -0.9478, -0.9154, -0.8995, -0.9438, -0.9661, -0.7877, -0.6815, -0.8483, -0.9241, -0.7875, -0.6814, -0.6056,
       1.3207, -0.5364, -0.8203, -0.8914, -0.5754, -0.5754, -0.2874, -0.4238, -0.6967, -0.8633, -0.9088, -0.8784,
       0.8335,  0.6943, -0.9659, -0.6669, -0.4898, -0.8192, -0.9084, -0.3166, -0.2876, -0.8239, -0.8178, -0.7877,
       1.7884,  1.3872,  1.5329, -0.2465, -0.8953, -0.9136, -0.7585, -0.8374, -0.4464, -0.2933, -0.5904, -0.9089,
       0.2447,  1.2089,  1.3887,  1.1619, -0.8444, -0.0496,  0.5638, -0.8305, -0.9434, -0.4584, -0.9750, -0.9241,
       1.2980,  1.1039,  1.9738,  0.9219, -0.2532,  2.8547,  2.1938, -0.1066, -0.8545,  2.0008, -0.7117, -0.8331,
       0.9856,  0.9782,  0.9232,  2.1532,  1.6968,  2.2128,  2.7429, -0.5179,  1.2595,  0.7123, -0.9705, -0.8180,
       0.8648,  0.8011,  0.7097,  1.1500,  2.3921,  1.0756,  0.7211,  1.6164,  1.2724, -0.8528, -0.8950, -0.8647,
       0.8193,  0.7121,  0.7368,  0.8473,  0.6314,  0.8012,  1.0555, -0.1797, -0.3804, -0.5159, -0.6828, -0.8344,
       0.7890,  0.6383,  0.8941,  0.9102,  0.8188,  0.0141, -0.8481, -0.9772, -0.8362, -0.9708, -0.9977, -0.9253,
       0.7284,  0.7238,  0.4660,  0.8190,  0.7073,  0.5284, -0.9795, -0.9100, -0.9557, -0.9708, -0.9708, -0.9708,
       0.7132,  0.8011, -0.7910, -0.2750,  0.0272, -0.6107, -0.8608, -0.9154, -0.9038, -0.9154, -0.9102, -0.9102
    ],
    weights: { brightCore: 0.20, chromaTint: 0.25, radialContrast: 0.25, patchNCC: 0.30 },
    gateBase: 0.35,
    weakScore: 0.66,
    fineScore: 0.74,
    lockScore: 0.80,
  };

  // Dedicated pure-red/pink signature on the exact same ring ROI (100% chromaTint)
  // Detects the hot pink/red sweet-spot glow even in bright daylight so qte_lockpick
  // slows down early (redFineScore) and freezes/holds the exact (rx, ry) angle (redHoldScore).
  const LOCKPICK_HOT_RED_SIG = {
    id: "lockpick_hot_red_v1",
    roi: [0.35, 0.35, 0.65, 0.65],
    brightCoreThreshold: 0.72,
    brightCoreTarget: 0.50,
    chromaTint: {
      minLuma: 0.32,
      minRG: 36.0,
      minBG: 8.0,
      hotRedMinLuma: 0.28,
      hotRedMinR: 155.0,
      hotRedMinRG: 35.0,
      targetRatio: 0.14,
    },
    radialContrast: {
      rCoreFracH: 0.02,
      rMidFracH: 0.05,
      rOuterFracH: 0.08,
      outerWeight: 0.60,
      midWeight: 0.40,
      targetContrast: 0.42,
    },
    weights: { brightCore: 0.0, chromaTint: 1.0, radialContrast: 0.0, patchNCC: 0.0 },
    gateBase: 0.40,
    redFineScore: 0.30,
    redHoldScore: 0.55,
  };

  function getLiveLockpickParams(o) {
    const ovRoot = globalThis.__FSM_OVERRIDES__;
    const ov = (ovRoot && typeof ovRoot === "object" && ovRoot.nodeParams && typeof ovRoot.nodeParams === "object" && ovRoot.nodeParams.qte_lockpick && typeof ovRoot.nodeParams.qte_lockpick === "object")
      ? ovRoot.nodeParams.qte_lockpick
      : null;
    function pick(key, fallback, aliasKey) {
      if (ov && ov[key] !== undefined && ov[key] !== null && Number.isFinite(Number(ov[key]))) {
        return Number(ov[key]);
      }
      if (aliasKey && ov && ov[aliasKey] !== undefined && ov[aliasKey] !== null && Number.isFinite(Number(ov[aliasKey]))) {
        return Number(ov[aliasKey]);
      }
      return fallback;
    }
    return {
      weakScore: pick("weakScore", o.weakScore),
      redHoldScore: pick("hotRedScore", o.redHoldScore, "redHoldScore"),
      holdSec: Math.max(0.05, pick("holdSec", o.holdSec)),
      spinGuardMotion: pick("spinGuardMotion", Number(o.falseRingMotionThresh), "falseRingMotionThresh"),
    };
  }

  function safeDt(obs) {
    const dt = obs && Number(obs.dt);
    return (dt > 0 && dt <= 0.5) ? dt : 1 / 60;
  }

  function* qte_lockpick(ctx, cfg) {
    const o = Object.assign({
      maxRounds: 3,
      timeoutSec: 12.0,
      waitRingTimeoutSec: null,
      inVehicleWaitRingSec: 0.6, // #246: bright-sunlight white-roof fallback wait before sweeping in-vehicle (R) ignition
      exitOnInVehicle: undefined, // auto-disabled when started already s1 === "in_vehicle" (Trial #10a in-car ignition ring!)
      coarseDegPerSec: 100,
      fineDegPerSec: 19,
      holdSec: 1.35,
      minIgnitionHoldSec: 0.85,
      maxHotHoldSec: 3.5,
      confirmFrames: 2,
      falseRingMotionThresh: 6.5,
      falseRingAbortSec: 0.45,
      weakScore: LOCKPICK_RING_SIG.weakScore,
      fineScore: LOCKPICK_RING_SIG.fineScore,
      lockScore: LOCKPICK_RING_SIG.lockScore,
      redFineScore: LOCKPICK_HOT_RED_SIG.redFineScore,
      redHoldScore: LOCKPICK_HOT_RED_SIG.redHoldScore,
    }, cfg || {});

    const startedInVehicle = Boolean(ctx.obs && ctx.obs.s1 === "in_vehicle");
    let sawEngineFalse = Boolean(ctx.obs && !ctx.obs.engineRunning);
    const exitOnInVehicle = o.exitOnInVehicle !== undefined
      ? Boolean(o.exitOnInVehicle)
      : !startedInVehicle;
    const minIgnHold = Math.min(Math.max(Number(o.minIgnitionHoldSec) || 0.85, 0), o.holdSec);
    const needConfirm = Math.max(1, Number(o.confirmFrames) || 2);
    const initialWaitCap =
      o.waitRingTimeoutSec !== null && o.waitRingTimeoutSec !== undefined
        ? Math.min(Math.max(Number(o.waitRingTimeoutSec), 0.2), o.timeoutSec)
        : o.timeoutSec;
    const inVehWaitCap = Math.min(
      initialWaitCap,
      Math.max(0.1, Number(o.inVehicleWaitRingSec) || 0.6)
    );
    const effectiveWaitCap = !exitOnInVehicle ? inVehWaitCap : initialWaitCap;
    let elapsed = 0;
    let angle = 0;
    let heldPeakOnce = false;

    // 0) 先等待畫面中央連續 confirmFrames 幀確認出現鎖環（防日光柏油/井蓋單幀反光誤觸，且不消耗 maxRounds！）
    // #246: 車內點火 (!exitOnInVehicle) 遇強光銀白車頂時 LOCKPICK_RING_SIG 可能為 0.00，等待 inVehicleWaitRingSec (0.6s) 後直進 lockpick_sweep，搭配 #107 鏡頭狂轉防呆 + LOCKPICK_HOT_RED_SIG 紅峰解鎖。
    let confirmStreak = 0;
    let sawRing = false;
    let inVehFallbackSweep = false;
    while (elapsed < effectiveWaitCap) {
      if (ctx.obs && ctx.obs.s1 === "menu") return { ok: false, reason: "aborted_in_menu", elapsed };
      const lp = getLiveLockpickParams(o);
      if (ctx.obs && !ctx.obs.engineRunning) sawEngineFalse = true;
      if (exitOnInVehicle && ctx.obs.s1 === "in_vehicle") return { ok: true, reason: "already_in_vehicle" };
      const initScore = ctx.cv.match(LOCKPICK_RING_SIG.roi, LOCKPICK_RING_SIG);
      if (initScore >= lp.weakScore) {
        confirmStreak++;
        if (confirmStreak >= needConfirm) {
          sawRing = true;
          break;
        }
      } else {
        confirmStreak = 0;
      }
      yield { stage: "qte_lockpick", tag: "lockpick_wait_ring" };
      elapsed += safeDt(ctx.obs);
    }

    if (!sawRing) {
      if (!exitOnInVehicle) {
        inVehFallbackSweep = true;
      } else {
        return { ok: false, reason: "timeout_no_ring", elapsed };
      }
    }

    for (let round = 1; round <= o.maxRounds && elapsed < o.timeoutSec; round++) {
      // 1) & 2) 截圖特徵比對：確認畫面中央鎖環仍在（遺失後需連續 confirmFrames 幀重新確認）
      let lpRound = getLiveLockpickParams(o);
      let score = ctx.cv.match(LOCKPICK_RING_SIG.roi, LOCKPICK_RING_SIG);
      if (score < lpRound.weakScore && !(!exitOnInVehicle && inVehFallbackSweep)) {
        let waitSec = 0;
        let streak = 0;
        while (waitSec < 1.5 && elapsed < o.timeoutSec) {
          if (ctx.obs && ctx.obs.s1 === "menu") return { ok: false, reason: "aborted_in_menu", elapsed };
          lpRound = getLiveLockpickParams(o);
          score = ctx.cv.match(LOCKPICK_RING_SIG.roi, LOCKPICK_RING_SIG);
          if (score >= lpRound.weakScore) {
            streak++;
            if (streak >= needConfirm) break;
          } else {
            streak = 0;
          }
          yield { stage: "qte_lockpick", tag: "lockpick_wait_ring" };
          const wdt = safeDt(ctx.obs);
          waitSec += wdt;
          elapsed += wdt;
          if (ctx.obs && !ctx.obs.engineRunning) sawEngineFalse = true;
          if (exitOnInVehicle && ctx.obs.s1 === "in_vehicle") return { ok: true, reason: "already_in_vehicle" };
          if (!exitOnInVehicle && heldPeakOnce && sawEngineFalse && ctx.obs.engineRunning) {
            return { ok: true, reason: "ignition_started", round, heldPeakOnce: true, angleDeg: (angle * 180 / Math.PI) % 360 };
          }
        }
        if (streak < needConfirm) {
          if (!exitOnInVehicle && heldPeakOnce) {
            return { ok: true, reason: "ignition_ring_cleared", round, angleDeg: (angle * 180 / Math.PI) % 360 };
          }
          continue;
        }
      }

      // 3) 進入轉圈迴圈（粗轉 → 變亮/泛紅減速微調 → 紅峰立刻鎖定角度按住）
      // 物理防呆：真正的 (R) 勾鎖畫面鏡頭鎖死（obs.motion 低）；若無鎖環卻誤觸，推 rx/ry 會讓 3D 鏡頭狂轉（motion >= 6.5），0.45s 立刻熔斷！
      let camSpinSec = 0;
      const spinAbortSec = Number(o.falseRingAbortSec);
      while (elapsed < o.timeoutSec) {
        if (ctx.obs && ctx.obs.s1 === "menu") return { ok: false, reason: "aborted_in_menu", elapsed };
        const lp = getLiveLockpickParams(o);
        const spinMotionTh = lp.spinGuardMotion;
        score = ctx.cv.match(LOCKPICK_RING_SIG.roi, LOCKPICK_RING_SIG);
        const redScore = ctx.cv.match(LOCKPICK_HOT_RED_SIG.roi, LOCKPICK_HOT_RED_SIG);

        // 4) 偵測紅圈/亮峰 → 停住不動並保持同一 (rx, ry) 角度
        // 步行 (exitOnInVehicle=true) 維持 score >= weakScore 防日光灌木誤觸；
        // 車內點火 (!exitOnInVehicle) 允許純紅峰 redScore >= redHoldScore 直接鎖定（強光銀白車頂 ringScore=0.00 仍可成功點火）。
        const redPeakConfirmed = (!exitOnInVehicle || score >= lp.weakScore) && redScore >= lp.redHoldScore;
        if (redPeakConfirmed || score >= o.lockScore) {
          camSpinSec = 0;
          heldPeakOnce = true;
          const ringPresentAtHoldStart = score >= lp.weakScore;
          const holdAngle = angle;
          const holdRx = Math.cos(holdAngle);
          const holdRy = Math.sin(holdAngle);
          let hold = 0;
          let ringGoneSec = 0;
          let coolOffSec = 0;
          let redClearedSec = 0;
          while (elapsed < o.timeoutSec) {
            if (ctx.obs && ctx.obs.s1 === "menu") return { ok: false, reason: "aborted_in_menu", elapsed };
            const lpHold = getLiveLockpickParams(o);
            const liveHoldSec = lpHold.holdSec;
            const liveMinIgnHold = Math.min(minIgnHold, liveHoldSec);
            const maxHold = Math.max(liveHoldSec, Number(o.maxHotHoldSec) || 3.5);
            if (ctx.obs && !ctx.obs.engineRunning) sawEngineFalse = true;
            yield { rx: holdRx, ry: holdRy, stage: "qte_lockpick", tag: "lockpick_hold_peak" };
            const hdt = safeDt(ctx.obs);
            hold += hdt;
            elapsed += hdt;
            // 5) 確認解鎖了嗎？
            if (exitOnInVehicle && ctx.obs.s1 === "in_vehicle") {
              return { ok: true, reason: "unlocked", round, heldPeakOnce: true, angleDeg: (holdAngle * 180 / Math.PI) % 360 };
            }
            if (!exitOnInVehicle) {
              // #235 fix: ignore stale engineRunning=true latched before qte_lockpick started!
              // Only exit on genuine false->true engineRunning edge AFTER minIgnitionHoldSec,
              // or when the (R) ring itself clearly vanishes for >=0.45s.
              if (sawEngineFalse && ctx.obs.engineRunning && hold >= liveMinIgnHold) {
                return { ok: true, reason: "ignition_started", round, heldPeakOnce: true, angleDeg: (holdAngle * 180 / Math.PI) % 360 };
              }
              if (ringPresentAtHoldStart && hold >= 0.35) {
                const curRing = ctx.cv.match(LOCKPICK_RING_SIG.roi, LOCKPICK_RING_SIG);
                ringGoneSec = curRing < lpHold.weakScore ? (ringGoneSec + hdt) : 0;
                if (ringGoneSec >= 0.45) {
                  return { ok: true, reason: "ignition_ring_cleared", round, heldPeakOnce: true, angleDeg: (holdAngle * 180 / Math.PI) % 360 };
                }
              }
            }
            if (hold >= liveHoldSec) {
              const curRed = ctx.cv.match(LOCKPICK_HOT_RED_SIG.roi, LOCKPICK_HOT_RED_SIG);
              if (!exitOnInVehicle && !ringPresentAtHoldStart) {
                // #246 white-roof sunlight ignition: exit cleanly once redScore drops below redFineScore for 0.45s after >= holdSec
                redClearedSec = curRed < o.redFineScore ? (redClearedSec + hdt) : 0;
                if (redClearedSec >= 0.45) {
                  return { ok: true, reason: "ignition_ring_cleared", round, heldPeakOnce: true, angleDeg: (holdAngle * 180 / Math.PI) % 360 };
                }
                if (hold >= maxHold) {
                  break;
                }
              } else {
                coolOffSec = curRed < o.redFineScore ? (coolOffSec + hdt) : 0;
                if (coolOffSec >= 0.25 || hold >= maxHold) {
                  break;
                }
              }
            }
          }
          // 6) 還沒解鎖 → 跳回步驟 2 重新比對並微調
          angle += 0.15;
          break;
        }

        // 3b) 鏡頭狂轉防呆：無泛紅且連續 >= falseRingAbortSec 畫面高速旋轉 → 判定誤觸假鎖環立即中止
        const sdt = safeDt(ctx.obs);
        if (
          spinMotionTh > 0 &&
          spinAbortSec > 0 &&
          redScore < o.redFineScore &&
          (Number(ctx.obs.motion) || 0) >= spinMotionTh
        ) {
          camSpinSec += sdt;
          if (camSpinSec >= spinAbortSec) {
            return { ok: false, reason: "false_ring_camera_spun", elapsed };
          }
        } else {
          camSpinSec = 0;
        }

        const isFine = redScore >= o.redFineScore || score >= o.fineScore;
        const degPerSec = isFine ? o.fineDegPerSec : o.coarseDegPerSec;
        angle += (degPerSec * Math.PI / 180) * sdt;
        yield { rx: Math.cos(angle), ry: Math.sin(angle), stage: "qte_lockpick", tag: isFine ? "lockpick_fine" : "lockpick_sweep" };
        elapsed += sdt;

        if (exitOnInVehicle && ctx.obs.s1 === "in_vehicle") {
          return { ok: true, reason: "unlocked", round, heldPeakOnce: heldPeakOnce, angleDeg: (angle * 180 / Math.PI) % 360 };
        }
      }
    }

    return { ok: false, reason: "lockpick_timeout", heldPeakOnce: heldPeakOnce, elapsed };
  }

  globalThis.LOCKPICK_RING_SIG = LOCKPICK_RING_SIG;
  globalThis.LOCKPICK_HOT_RED_SIG = LOCKPICK_HOT_RED_SIG;
  if (typeof registerSkill === "function") registerSkill("qte_lockpick", qte_lockpick);
})();
