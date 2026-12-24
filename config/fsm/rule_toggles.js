// rule_toggles.js — Central toggle & Positive/Negative sample tagging helper for Minimal Core v0.1
// Compatible with macOS JavaScriptCore & V3MinimalFSMHost.swift

(function () {
  const RULE_TOGGLE_DEFAULTS = {
    upperHoodShield: true,
    crashCutBrake: true,
    phantomL2Filter: true,
    oodCaution: true,
    throttleFloor: true,
    blockVehicleBailout: true,
    bumperUnstuck: true,
    doorLockpickQTE: true,
    breakWindowFallback: true,
    hotwireK3: true,
    sellCarMenu: true,
  };

  const RULE_KEYS = Object.keys(RULE_TOGGLE_DEFAULTS);

  function isGlobalShadowMode(cfg) {
    if (!cfg || typeof cfg !== "object") return false;
    return (
      cfg.allOff === true ||
      cfg.dryRun === true ||
      cfg.mode === "shadow" ||
      cfg.mode === "off"
    );
  }

  /**
   * Resolves all 8 rule toggle booleans from cfg (supports cfg.toggles, top-level flags,
   * and global shadow/off switches: allOff, dryRun, mode: "shadow" | "off").
   */
  function resolveToggles(cfg) {
    const c = cfg && typeof cfg === "object" ? cfg : {};
    const forceOff = isGlobalShadowMode(c);
    const nested = c.toggles && typeof c.toggles === "object" ? c.toggles : null;
    const out = {};

    for (let i = 0; i < RULE_KEYS.length; i++) {
      const k = RULE_KEYS[i];
      if (forceOff) {
        out[k] = false;
      } else if (nested && nested[k] !== undefined) {
        out[k] = Boolean(nested[k]);
      } else if (c[k] !== undefined) {
        out[k] = Boolean(c[k]);
      } else if (k === "blockVehicleBailout" && nested && nested.blockExitTriangle !== undefined) {
        out[k] = Boolean(nested.blockExitTriangle);
      } else if (k === "blockVehicleBailout" && c.blockExitTriangle !== undefined) {
        out[k] = Boolean(c.blockExitTriangle);
      } else {
        out[k] = RULE_TOGGLE_DEFAULTS[k];
      }
    }
    return out;
  }

  function hasAnyToggleEnabled(toggles, keys) {
    if (!toggles || typeof toggles !== "object") return false;
    const list = Array.isArray(keys) && keys.length > 0 ? keys : RULE_KEYS;
    for (let i = 0; i < list.length; i++) {
      if (toggles[list[i]] === true) return true;
    }
    return false;
  }

  /**
   * Formats action tags cleanly for Positive (rule-active intervention) vs Negative (shadow/bypass)
   * dataset mining:
   *  - intervened === true  -> "pos:<tag>"
   *  - intervened === false -> "neg:neural_passthrough" (all toggles off) | "neural_passthrough" (active mode, no intervention) | "neg:<tag>" (specific rule bypassed)
   */
  function tagWithSampleMode(baseTag, toggles, intervened) {
    const raw = baseTag ? String(baseTag) : "neural_passthrough";
    const clean = raw.replace(/^(pos|neg):/, "");

    if (intervened) {
      return "pos:" + clean;
    }

    const anyOn = hasAnyToggleEnabled(toggles);
    if (clean === "neural_passthrough") {
      return anyOn ? "neural_passthrough" : "neg:neural_passthrough";
    }
    return "neg:" + clean;
  }

  function cloneMlAct(mlAct, overrides) {
    const ml = mlAct && typeof mlAct === "object" ? mlAct : {};
    const base = {
      lx: Number(ml.lx) || 0,
      ly: Number(ml.ly) || 0,
      rx: Number(ml.rx) || 0,
      ry: Number(ml.ry) || 0,
      r2: Number(ml.r2) || 0,
      l2: Number(ml.l2) || 0,
      buttons: Array.isArray(ml.buttons) ? ml.buttons.slice() : [],
      tag: ml.tag ? String(ml.tag) : "neural_passthrough",
    };
    return overrides ? Object.assign(base, overrides) : base;
  }

  globalThis.RULE_TOGGLE_DEFAULTS = RULE_TOGGLE_DEFAULTS;
  globalThis.isGlobalShadowMode = isGlobalShadowMode;
  globalThis.resolveToggles = resolveToggles;
  globalThis.hasAnyToggleEnabled = hasAnyToggleEnabled;
  globalThis.tagWithSampleMode = tagWithSampleMode;
  globalThis.cloneMlAct = cloneMlAct;
})();
