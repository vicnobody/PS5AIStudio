// qte_prompt_guard.js — Toggleable QTE & interactive button prompt detector
// Consumes live CV signatures extracted via POST /api/v3/fsm/extract.
// When cfg.enabled === false, still runs ctx.cv.match and yields obs.mlAct with tag "neg_prompt_bypass:<id>".

(function () {
  function safeDt(obs) {
    const dt = obs && Number(obs.dt);
    return dt > 0 ? dt : 1 / 60;
  }

  function copyMlAct(mlAct, tag) {
    if (typeof globalThis.cloneMlAct === "function") {
      return globalThis.cloneMlAct(mlAct, { tag: tag });
    }
    const ml = mlAct && typeof mlAct === "object" ? mlAct : {};
    return {
      lx: Number(ml.lx) || 0,
      ly: Number(ml.ly) || 0,
      rx: Number(ml.rx) || 0,
      ry: Number(ml.ry) || 0,
      r2: Number(ml.r2) || 0,
      l2: Number(ml.l2) || 0,
      buttons: Array.isArray(ml.buttons) ? ml.buttons.slice() : [],
      tag: tag,
    };
  }

  function* qte_prompt_guard(ctx, cfg) {
    const c = cfg && typeof cfg === "object" ? cfg : {};
    const sig = c.sig && typeof c.sig === "object" ? c.sig : null;
    if (!sig) {
      return { ok: false, reason: "missing_sig" };
    }

    const id = String(c.id || sig.id || c.button || "prompt");
    const roi = Array.isArray(c.roi)
      ? c.roi
      : Array.isArray(sig.roi)
        ? sig.roi
        : [0.35, 0.50, 0.65, 0.88];
    const button = String(c.button || "square").toLowerCase();
    const promptStage =
      c.stage ||
      (button === "triangle"
        ? "door_prompt_triangle"
        : button === "square"
          ? "qte_mash_square"
          : button === "circle"
            ? "qte_mash_circle"
            : (button === "cross" || button === "dpad_down" || button === "dpad_up")
              ? "sell_car_menu"
              : undefined);
    const mode = c.mode === "hold" ? "hold" : "mash";
    const matchThreshold =
      c.matchThreshold !== undefined
        ? Number(c.matchThreshold)
        : sig.matchThreshold !== undefined
          ? Number(sig.matchThreshold)
          : sig.matchScore !== undefined
            ? Number(sig.matchScore)
            : sig.weakScore !== undefined
              ? Number(sig.weakScore)
              : 0.70;

    // Keep single-state timeout safely under static_guards K5 30s hard cap
    const timeoutSec = Math.min(Math.max(Number(c.timeoutSec) || 10.0, 0.1), 25.0);
    const holdSec = c.holdSec !== undefined ? Number(c.holdSec) : 1.2;
    const clearHoldSec = c.clearHoldSec !== undefined ? Number(c.clearHoldSec) : 0.45;
    const pressFrames = Math.max(1, Number(c.pressFrames) || 2);
    const releaseFrames = Math.max(1, Number(c.releaseFrames) || 2);
    const globalShadow =
      typeof globalThis.isGlobalShadowMode === "function"
        ? globalThis.isGlobalShadowMode(c)
        : !!(c.allOff === true || c.dryRun === true || c.mode === "shadow" || c.mode === "off");
    const enabled = c.enabled === undefined ? !globalShadow : Boolean(c.enabled) && !globalShadow;

    let elapsed = 0;
    let goneSec = 0;
    let heldSec = 0;
    let reEdgeReleaseLeft = 0;
    let frame = 0;
    let sawPrompt = false;
    let maxScore = 0;
    const cycle = pressFrames + releaseFrames;
    const bypassTag = "neg_prompt_bypass:" + id;
    const activeTag =
      typeof globalThis.tagWithSampleMode === "function"
        ? globalThis.tagWithSampleMode("qte_" + mode + "_" + id, { doorLockpickQTE: true }, true)
        : "pos:qte_" + mode + "_" + id;

    while (elapsed < timeoutSec) {
      const dt = safeDt(ctx.obs);
      const score = Number(ctx.cv.match(roi, sig)) || 0;
      if (score > maxScore) maxScore = score;
      const matched = score >= matchThreshold;

      if (!enabled) {
        if (matched) {
          sawPrompt = true;
          goneSec = 0;
        } else if (sawPrompt) {
          goneSec += dt;
        }

        yield Object.assign(copyMlAct(ctx.obs.mlAct, bypassTag), { allowUnmaskedNegSample: true });
        elapsed += dt;
        frame++;

        if (sawPrompt && goneSec >= clearHoldSec) {
          return {
            ok: true,
            reason: "shadow_prompt_cleared",
            bypassed: true,
            id: id,
            mode: mode,
            sawPrompt: true,
            maxScore: maxScore,
            elapsed: elapsed,
          };
        }
        continue;
      }

      if (matched) {
        sawPrompt = true;
        goneSec = 0;

        if (mode === "hold") {
          let press = true;
          if (reEdgeReleaseLeft > 0) {
            press = false;
            reEdgeReleaseLeft--;
            if (reEdgeReleaseLeft === 0) heldSec = 0;
          } else {
            heldSec += dt;
            if (holdSec > 0 && heldSec >= holdSec) {
              reEdgeReleaseLeft = releaseFrames;
            }
          }
          yield { buttons: press ? [button] : [], stage: promptStage, tag: activeTag };
        } else {
          const press = (frame % cycle) < pressFrames;
          yield { buttons: press ? [button] : [], stage: promptStage, tag: activeTag };
        }
      } else {
        heldSec = 0;
        reEdgeReleaseLeft = 0;
        if (sawPrompt) {
          goneSec += dt;
          if (goneSec >= clearHoldSec) {
            return {
              ok: true,
              reason: "prompt_cleared",
              bypassed: false,
              id: id,
              mode: mode,
              sawPrompt: true,
              maxScore: maxScore,
              elapsed: elapsed,
            };
          }
        }
        const watchStage =
          ctx.obs && Number(ctx.obs.qteCls) === 1 && ctx.obs.s1 !== "in_vehicle"
            ? "door_prompt_triangle"
            : ctx.obs && ctx.obs.s1 === "in_vehicle"
              ? "driving"
              : ctx.obs && ctx.obs.s1 === "menu"
                ? "sell_car_menu"
                : "on_foot";
        yield Object.assign(copyMlAct(ctx.obs.mlAct, "qte_prompt_watch:" + id), { stage: watchStage });
      }

      elapsed += dt;
      frame++;
    }

    return {
      ok: false,
      reason: !enabled
        ? (sawPrompt ? "shadow_timeout" : "shadow_prompt_never_seen")
        : (sawPrompt ? "prompt_timeout" : "prompt_never_seen"),
      bypassed: !enabled,
      id: id,
      mode: mode,
      sawPrompt: sawPrompt,
      maxScore: maxScore,
      elapsed: elapsed,
    };
  }

  if (typeof registerSkill === "function") registerSkill("qte_prompt_guard", qte_prompt_guard);
})();
