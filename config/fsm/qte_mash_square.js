// qte_mash_square.js — 極簡「畫面出現方塊 □ 趕快按」QTE 動態腳本
// 拿到 1 張實機 □ 截圖後，用 extract_feature_sig.py 填進 SQUARE_ICON_SIG 即可直接熱載入！

(function () {
  const SQUARE_ICON_SIG = {
    id: "qte_square_prompt_v1",
    roi: [0.35, 0.50, 0.65, 0.88], // 下中常見 QTE 區域（可視實機截圖微調）
    matchScore: 0.70,
    // 待實機截圖填入 chromaTint / radialContrast / patchLuma
  };

  function* qte_mash_square(ctx, cfg) {
    const o = Object.assign({
      timeoutSec: 8.0,
      clearHoldSec: 0.60, // □ 連續消失多久算完成
      pressFrames: 2,     // 按住幾幀
      releaseFrames: 2,   // 放開幾幀（60Hz 下約 15 次/秒）
    }, cfg || {});

    let elapsed = 0;
    let goneSec = 0;
    let frame = 0;
    let sawPrompt = false;
    const cycle = o.pressFrames + o.releaseFrames;

    while (elapsed < o.timeoutSec) {
      if (ctx.obs && ctx.obs.s1 === "menu") {
        return { ok: false, reason: "aborted_in_menu", elapsed };
      }
      const dt = (ctx.obs && Number(ctx.obs.dt) > 0 && Number(ctx.obs.dt) <= 0.5) ? Number(ctx.obs.dt) : 1 / 60;
      const score = ctx.cv.match(SQUARE_ICON_SIG.roi, SQUARE_ICON_SIG);

      if (score >= SQUARE_ICON_SIG.matchScore) {
        sawPrompt = true;
        goneSec = 0;
        const press = (frame % cycle) < o.pressFrames;
        yield { buttons: press ? ["square"] : [], stage: "qte_mash_square", tag: "qte_mash_square" };
      } else {
        yield { buttons: [], stage: "qte_mash_square", tag: "qte_mash_square_check" };
        if (sawPrompt) {
          goneSec += dt;
          if (goneSec >= o.clearHoldSec) {
            return { ok: true, reason: "square_qte_cleared", elapsed };
          }
        }
      }

      elapsed += dt;
      frame++;
    }

    return { ok: false, reason: sawPrompt ? "square_qte_timeout" : "square_prompt_never_seen", elapsed };
  }

  globalThis.SQUARE_ICON_SIG = SQUARE_ICON_SIG;
  if (typeof registerSkill === "function") registerSkill("qte_mash_square", qte_mash_square);
})();
