// qte_mash_square.js — FSM v230k (Gate #54): On-Foot / Combat Grapple Escape Mash-Square (`連按 □ 掙脫`)
// + Backwards-Compatible CV-Signature Mash-Square QTE Skill.
// Strictly K6 `stage: "qte_mash_square"` (0 K6 masks, 0% r2+l2, 0 NaN), `dt`-paced press/release pulsing
// (`0.06s ON / 0.05s OFF` ≈ `8–9 Hz` over 55–60Hz Chiaki UDP — NEVER solid-hold!).

(function () {
  const SQUARE_ICON_SIG = {
    id: "qte_square_prompt_v1",
    roi: [0.35, 0.50, 0.65, 0.88],
    matchScore: 0.70,
  };

  function safeDt(obs) {
    const dt = obs && Number(obs.dt);
    return (dt > 0 && dt <= 0.5) ? dt : (1 / 60);
  }

  /**
   * Detects GTA VI on-foot / combat grapple mash-square prompts (`連按 □ 掙脫`, `反覆按 □ 掙開`,
   * `struggle`, `break free`, `resist`, `mash square`) while strictly excluding menus, maps,
   * Pay 'n' Spray shops, vehicle break-window (`破窗`/`擊破窗戶`), trunk pry (`撬開`), and knockdown (`起身`).
   */
  function detectGrappleMashSquareOcr(obs) {
    if (!obs || typeof obs !== "object") return false;
    const s1 = String(obs.s1 || obs.s1State || "");
    if (
      s1 === "menu" ||
      s1 === "map" ||
      s1 === "loading" ||
      s1 === "cutscene" ||
      s1 === "in_water" ||
      s1 === "in_vehicle"
    ) {
      return false;
    }

    const C = globalThis.__FSM_DRIVING_CORE__;
    if (C && typeof C.detectPayNSprayShopOcr === "function") {
      const shop = C.detectPayNSprayShopOcr(obs);
      if (shop && (shop.shopOpen || shop.strongShopMenu || shop.pauseOrSettingsUi || shop.sellConfirmModal)) {
        return false;
      }
    }
    if (C && typeof C.detectKnockdownStandUpOcr === "function" && C.detectKnockdownStandUpOcr(obs)) {
      return false;
    }

    const fields = [obs.v3LiveOCRSample, obs.ocrText, obs.hudText];
    const parts = [];
    for (let i = 0; i < fields.length; i++) {
      const v = fields[i];
      if (!v) continue;
      parts.push(Array.isArray(v) ? v.join(" ") : String(v));
    }
    const raw = parts.join(" ");
    const compact = raw.replace(/\s+/g, "");

    // Hard-exclude Pause / Map / Shop / Door / Break-Window / Trunk prompts!
    if (
      compact.indexOf("儲存遊戲") >= 0 ||
      compact.indexOf("載入遊戲") >= 0 ||
      compact.indexOf("繼續遊戲") >= 0 ||
      compact.indexOf("控制模式") >= 0 ||
      compact.indexOf("攝影工坊") >= 0 ||
      compact.indexOf("設定目的地") >= 0 ||
      compact.indexOf("新增標記") >= 0 ||
      compact.indexOf("移除標記") >= 0 ||
      compact.indexOf("關閉選單") >= 0 ||
      compact.indexOf("出售載具") >= 0 ||
      compact.indexOf("出售價值") >= 0 ||
      compact.indexOf("註冊費") >= 0 ||
      compact.indexOf("給點顏色噴漆店") >= 0 ||
      compact.indexOf("確認出售") >= 0 ||
      compact.indexOf("L1服務") >= 0 ||
      compact.indexOf("破窗") >= 0 ||
      compact.indexOf("擊破窗戶") >= 0 ||
      compact.indexOf("打破窗戶") >= 0 ||
      compact.indexOf("砸窗") >= 0 ||
      compact.indexOf("撬開") >= 0 ||
      compact.indexOf("複製鑰匙") >= 0 ||
      compact.indexOf("鑰匙複製器") >= 0 ||
      compact.indexOf("勾門鎖") >= 0 ||
      compact.indexOf("打開") >= 0
    ) {
      return false;
    }

    // Future-proof Swift `activeQTEType === "mash_square"` hook (once `BEV V3.8g` wires it into MinimalObs)
    if (String(obs.activeQTEType || "") === "mash_square") {
      return true;
    }
    if (!compact) return false;

    // 1) Explicit grapple struggle verbs (unambiguous on-foot/combat escape)
    if (
      compact.indexOf("掙脫") >= 0 ||
      compact.indexOf("掙開") >= 0 ||
      compact.indexOf("掙扎") >= 0 ||
      compact.indexOf("拉扯") >= 0
    ) {
      return true;
    }
    if (/\b(struggle|break\s*free|resist|shove\s*off|mash\s+(square|□)|tap\s+(square|□))\b/i.test(raw)) {
      return true;
    }

    // 2) Generic mash verbs (`連按` / `反覆按` / `快速按`): strictly require a Square button cue (`□`/`口`/`方塊`/`square`)
    //    AND zero conflicting non-square button or action words (`✕`/`X`/`○`/`O`/`△`/`奔跑`/`衝刺`/`啟動`/`引擎`/`游泳`)!
    const hasGenericMashVerb = Boolean(
      compact.indexOf("反覆按") >= 0 ||
      compact.indexOf("快速按") >= 0 ||
      compact.indexOf("連按") >= 0
    );
    if (hasGenericMashVerb) {
      const hasSquareCue = Boolean(
        compact.indexOf("□") >= 0 ||
        compact.indexOf("口") >= 0 ||
        compact.indexOf("方塊") >= 0 ||
        compact.indexOf("正方形") >= 0 ||
        /\bsquare\b/i.test(raw)
      );
      const hasConflictingNonSquare = Boolean(
        compact.indexOf("✕") >= 0 ||
        compact.indexOf("×") >= 0 ||
        compact.indexOf("○") >= 0 ||
        compact.indexOf("◎") >= 0 ||
        compact.indexOf("△") >= 0 ||
        compact.indexOf("L1") >= 0 ||
        compact.indexOf("R1") >= 0 ||
        compact.indexOf("L2") >= 0 ||
        compact.indexOf("R2") >= 0 ||
        compact.indexOf("L3") >= 0 ||
        compact.indexOf("R3") >= 0 ||
        compact.indexOf("奔跑") >= 0 ||
        compact.indexOf("衝刺") >= 0 ||
        compact.indexOf("跑步") >= 0 ||
        compact.indexOf("游泳") >= 0 ||
        compact.indexOf("潛水") >= 0 ||
        compact.indexOf("啟動") >= 0 ||
        compact.indexOf("引擎") >= 0 ||
        compact.indexOf("點火") >= 0 ||
        compact.indexOf("接電") >= 0 ||
        compact.indexOf("換座位") >= 0 ||
        compact.indexOf("起身") >= 0 ||
        compact.indexOf("警方") >= 0 ||
        compact.indexOf("警察") >= 0 ||
        compact.indexOf("通緝") >= 0 ||
        compact.indexOf("追捕") >= 0 ||
        compact.indexOf("追擊") >= 0 ||
        /\b[xXoO]\b/.test(raw)
      );
      if (hasSquareCue && !hasConflictingNonSquare) {
        return true;
      }
    }
    return false;
  }

  function* qte_mash_square(ctx, cfg) {
    const c = cfg && typeof cfg === "object" ? cfg : {};
    const o = Object.assign({
      timeoutSec: 6.0,
      clearHoldSec: 0.45,
      pressSec: 0.06,
      releaseSec: 0.05,
      blindMode: false,
      blindBurstSec: 1.6,
      grappleMode: false,
      tag: "pos:grapple_mash_square",
    }, c);

    // K5-safe hard timeout cap (<= 6.5s max in a single grapple mash call)
    const rawTimeoutSec = (c.timeoutSec !== undefined && c.timeoutSec !== null)
      ? Number(c.timeoutSec)
      : ((c.maxDurationSec !== undefined && c.maxDurationSec !== null) ? Number(c.maxDurationSec) : Number(o.timeoutSec));
    const hardTimeoutSec = Math.min(Math.max(rawTimeoutSec || 6.0, 0.30), 6.5);
    const pressSec = Math.min(Math.max(Number(o.pressSec) || 0.06, 0.02), 0.16);
    const releaseSec = Math.min(Math.max(Number(o.releaseSec) || 0.05, 0.02), 0.16);
    const clearHoldSec = Math.min(Math.max(Number(o.clearHoldSec) || 0.45, 0.10), 1.5);
    const blindBurstSec = Math.min(Math.max(Number(o.blindBurstSec) || 1.6, 0.40), 3.0);

    const isOcrGrappleStart = detectGrappleMashSquareOcr(ctx.obs);
    const useGrapplePath = Boolean(o.grappleMode || o.blindMode || isOcrGrappleStart);

    if (useGrapplePath) {
      let elapsed = 0.0;
      let goneSec = 0.0;
      let phaseSec = 0.0;
      let pressing = true;
      let pulses = 0;
      let inOcrMode = Boolean(isOcrGrappleStart || !o.blindMode);
      let sawOcrPrompt = Boolean(isOcrGrappleStart);

      while (elapsed < hardTimeoutSec) {
        const obs = ctx.obs || {};
        const s1 = String(obs.s1 || obs.s1State || "");
        if (
          s1 === "menu" ||
          s1 === "map" ||
          s1 === "loading" ||
          s1 === "cutscene" ||
          s1 === "in_water" ||
          s1 === "in_vehicle"
        ) {
          return { ok: false, reason: "aborted_state:" + s1, elapsed: elapsed, pulses: pulses };
        }
        const C_kd = globalThis.__FSM_DRIVING_CORE__;
        if (C_kd && typeof C_kd.detectKnockdownStandUpOcr === "function" && C_kd.detectKnockdownStandUpOcr(obs)) {
          return { ok: false, reason: "aborted_knockdown", elapsed: elapsed, pulses: pulses };
        }

        const ocrActiveNow = detectGrappleMashSquareOcr(obs);
        if (ocrActiveNow) {
          sawOcrPrompt = true;
          inOcrMode = true;
          goneSec = 0.0;
        }

        const hasMm = obs.minimapDiff !== undefined && obs.minimapDiff !== null && Number.isFinite(Number(obs.minimapDiff));
        const mm = hasMm ? Number(obs.minimapDiff) : 0.0;
        const hasFlow = obs.flowMagMean !== undefined && obs.flowMagMean !== null && Number.isFinite(Number(obs.flowMagMean));
        const flow = hasFlow ? Number(obs.flowMagMean) : 0.0;
        const movingFreely = Boolean(
          (hasMm && mm >= 1.8 && (!hasFlow || flow >= 0.022)) ||
          (!hasMm && hasFlow && flow >= 0.032)
        );

        if (!inOcrMode) {
          // Blind grapple-pinned burst mode (`~1.6s`, exits early once Jason breaks free & translates!)
          if (elapsed >= 0.45 && movingFreely) {
            return { ok: true, reason: "grapple_blind_freed", elapsed: elapsed, pulses: pulses };
          }
          if (elapsed >= blindBurstSec) {
            return { ok: true, reason: "grapple_blind_burst_done", elapsed: elapsed, pulses: pulses };
          }
        } else if (!ocrActiveNow) {
          if (sawOcrPrompt && (goneSec >= clearHoldSec || (elapsed >= 0.35 && movingFreely))) {
            return { ok: true, reason: "grapple_mash_cleared", elapsed: elapsed, pulses: pulses };
          }
          if (!sawOcrPrompt && elapsed >= clearHoldSec) {
            return { ok: false, reason: "grapple_prompt_never_seen", elapsed: elapsed, pulses: pulses };
          }
        }

        // Explicit toggle-accumulator pulse cadence (`0.06s ON / 0.05s OFF` ≈ `8–9 Hz`, NEVER solid-hold!)
        const pressNow = pressing;
        if (pressNow && phaseSec === 0.0) pulses++;
        const mashAct = {
          lx: 0,
          ly: 0,
          rx: 0,
          ry: 0,
          r2: 0,
          l2: 0,
          buttons: pressNow ? ["square"] : [],
          stage: "qte_mash_square",
          tag: o.tag || "pos:grapple_mash_square",
        };
        if (globalThis.__FSM_HFSM__ && typeof globalThis.__FSM_HFSM__.stamp === "function") {
          globalThis.__FSM_HFSM__.stamp(mashAct, o.hfsmCode || "INT-3");
        }
        yield mashAct;
        const dt = safeDt(ctx.obs);
        elapsed += dt;
        phaseSec += dt;
        if (pressing && phaseSec + 1e-6 >= pressSec) {
          pressing = false;
          phaseSec = 0.0;
        } else if (!pressing && phaseSec + 1e-6 >= releaseSec) {
          pressing = true;
          phaseSec = 0.0;
        }
        if (inOcrMode && !ocrActiveNow) {
          goneSec += dt;
        }
      }

      return {
        ok: false,
        reason: sawOcrPrompt ? "grapple_mash_timeout" : "grapple_blind_timeout",
        elapsed: elapsed,
        pulses: pulses,
      };
    }

    // Legacy CV-signature path (preserved 100% for backwards compatibility with CV-mock callers)
    let elapsed = 0.0;
    let goneSec = 0.0;
    let phaseSec = 0.0;
    let pressing = true;
    let sawPrompt = false;

    while (elapsed < hardTimeoutSec) {
      if (ctx.obs && (ctx.obs.s1 === "menu" || ctx.obs.s1 === "map")) {
        return { ok: false, reason: "aborted_in_menu", elapsed: elapsed };
      }
      const dt = safeDt(ctx.obs);
      const score = (ctx.cv && typeof ctx.cv.match === "function")
        ? Number(ctx.cv.match(SQUARE_ICON_SIG.roi, SQUARE_ICON_SIG)) || 0
        : 0;

      if (score >= SQUARE_ICON_SIG.matchScore) {
        sawPrompt = true;
        goneSec = 0.0;
        yield {
          lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0,
          buttons: pressing ? ["square"] : [],
          stage: "qte_mash_square",
          tag: "qte_mash_square",
        };
        phaseSec += dt;
        if (pressing && phaseSec + 1e-6 >= pressSec) {
          pressing = false;
          phaseSec = 0.0;
        } else if (!pressing && phaseSec + 1e-6 >= releaseSec) {
          pressing = true;
          phaseSec = 0.0;
        }
      } else {
        yield {
          lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0,
          buttons: [],
          stage: "qte_mash_square",
          tag: "qte_mash_square_check",
        };
        if (sawPrompt) {
          goneSec += dt;
          if (goneSec >= clearHoldSec) {
            return { ok: true, reason: "square_qte_cleared", elapsed: elapsed };
          }
        }
      }
      elapsed += dt;
    }

    return { ok: false, reason: sawPrompt ? "square_qte_timeout" : "square_prompt_never_seen", elapsed: elapsed };
  }

  globalThis.SQUARE_ICON_SIG = SQUARE_ICON_SIG;
  globalThis.__FSM_GRAPPLE_MASH__ = {
    detectGrappleMashSquareOcr: detectGrappleMashSquareOcr,
  };
  if (typeof registerSkill === "function") registerSkill("qte_mash_square", qte_mash_square);
})();
