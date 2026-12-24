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
    weakScore: 0.58,
    fineScore: 0.68,
    lockScore: 0.80,
  };

  function* qte_lockpick(ctx, cfg) {
    const o = Object.assign({
      maxRounds: 3,
      timeoutSec: 12.0,
      coarseDegPerSec: 100,
      fineDegPerSec: 19,
      holdSec: 0.90,
      weakScore: LOCKPICK_RING_SIG.weakScore,
      fineScore: LOCKPICK_RING_SIG.fineScore,
      lockScore: LOCKPICK_RING_SIG.lockScore,
    }, cfg || {});

    let elapsed = 0;
    let angle = 0;

    // 0) 先等待畫面中央出現鎖環（不消耗 maxRounds！）
    while (elapsed < o.timeoutSec) {
      if (ctx.obs.s1 === "in_vehicle") return { ok: true, reason: "already_in_vehicle" };
      const initScore = ctx.cv.match(LOCKPICK_RING_SIG.roi, LOCKPICK_RING_SIG);
      if (initScore >= o.weakScore) break;
      yield { tag: "lockpick_wait_ring" };
      elapsed += ctx.obs.dt;
    }

    for (let round = 1; round <= o.maxRounds && elapsed < o.timeoutSec; round++) {
      // 1) & 2) 截圖特徵比對：確認畫面中央鎖環仍在
      let score = ctx.cv.match(LOCKPICK_RING_SIG.roi, LOCKPICK_RING_SIG);
      if (score < o.weakScore) {
        let waitSec = 0;
        while (waitSec < 1.5 && elapsed < o.timeoutSec) {
          score = ctx.cv.match(LOCKPICK_RING_SIG.roi, LOCKPICK_RING_SIG);
          if (score >= o.weakScore) break;
          yield { tag: "lockpick_wait_ring" };
          waitSec += ctx.obs.dt;
          elapsed += ctx.obs.dt;
          if (ctx.obs.s1 === "in_vehicle") return { ok: true, reason: "already_in_vehicle" };
        }
        if (score < o.weakScore) continue;
      }

      // 3) 進入轉圈迴圈（粗轉 → 變亮減速微調）
      while (elapsed < o.timeoutSec) {
        score = ctx.cv.match(LOCKPICK_RING_SIG.roi, LOCKPICK_RING_SIG);

        // 4) 偵測紅圈/亮峰 → 停住不動
        if (score >= o.lockScore) {
          let hold = 0;
          while (hold < o.holdSec && elapsed < o.timeoutSec) {
            yield { rx: Math.cos(angle), ry: Math.sin(angle), tag: "lockpick_hold_peak" };
            hold += ctx.obs.dt;
            elapsed += ctx.obs.dt;
            // 5) 確認解鎖了嗎？
            if (ctx.obs.s1 === "in_vehicle") {
              return { ok: true, reason: "unlocked", round, angleDeg: (angle * 180 / Math.PI) % 360 };
            }
          }
          // 6) 還沒解鎖 → 跳回步驟 2 重新比對並微調
          angle += 0.15;
          break;
        }

        const degPerSec = score >= o.fineScore ? o.fineDegPerSec : o.coarseDegPerSec;
        angle += (degPerSec * Math.PI / 180) * ctx.obs.dt;
        yield { rx: Math.cos(angle), ry: Math.sin(angle), tag: score >= o.fineScore ? "lockpick_fine" : "lockpick_sweep" };
        elapsed += ctx.obs.dt;

        if (ctx.obs.s1 === "in_vehicle") {
          return { ok: true, reason: "unlocked", round, angleDeg: (angle * 180 / Math.PI) % 360 };
        }
      }
    }

    return { ok: false, reason: "lockpick_timeout", elapsed };
  }

  globalThis.LOCKPICK_RING_SIG = LOCKPICK_RING_SIG;
  if (typeof registerSkill === "function") registerSkill("qte_lockpick", qte_lockpick);
})();
