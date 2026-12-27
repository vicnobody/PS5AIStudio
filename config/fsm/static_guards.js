// static_guards.js — 啟動時靜態載入，熱載入 API 不可改寫（人機共議定版）
// 規則原則：沒有任何非移動狀態/動作該超過 30 秒；走路/開車/游泳只要有真實移動則豁免。
// K6 規則原則：所有 DualSense 輸出每幀（60Hz）必經 Per-Stage Hard Action Mask 白名單過濾。

(function () {
  const CFG = {
    k2ZeroMotionStopSec: 30.0,     // 連續零位移急停門檻
    k3HotwireSec: 8.0,             // 車內踩油門卻零速 → 標記需要點火
    k4WaterStuckSec: 30.0,         // 水中無位移急停門檻（有持續游動不誤殺）
    k5MaxSingleStateSec: 30.0,     // 任何單一狀態/tag 超過 30s 且無有效移動 → 必須切分狀態或急停
    moveMotionThresh: 0.35,        // 判定「有在動」的 motion 門檻
    minMovedRatioToExempt: 0.08,   // 30s 內至少 8% 幀有真實移動才視為移動型狀態（走路/游泳/開車）
    movingStates: { on_foot: true, in_vehicle: true, in_water: true },
  };

  const ALL_AXES = ["lx", "ly", "rx", "ry", "l2", "r2"];

  // K6: Per-Stage Strict Action Mask table (allow-list only; all other axes zeroed, all other buttons stripped)
  const STAGE_ACTION_MASKS = {
    door_prompt_triangle: {
      allowAxes: [],
      allowButtons: ["triangle"],
      axisLimits: {},
    },
    qte_lockpick: {
      allowAxes: ["rx", "ry"],
      allowButtons: [],
      axisLimits: {},
    },
    qte_mash_circle: {
      allowAxes: [],
      allowButtons: ["circle"],
      axisLimits: {},
    },
    qte_mash_square: {
      allowAxes: [],
      allowButtons: ["square"],
      axisLimits: {},
    },
    switch_seat: {
      allowAxes: [],
      allowButtons: ["dpad_left", "dpad_right"],
      axisLimits: {},
    },
    driving: {
      allowAxes: ["lx", "r2", "l2"],
      allowButtons: ["l3"],
      axisLimits: {},
    },
    map_waypoint: {
      allowAxes: [],
      allowButtons: [
        "touchpad",
        "options",
        "dpad_down",
        "dpad_up",
        "dpad_left",
        "dpad_right",
        "cross",
        "circle",
      ],
      axisLimits: {},
    },
    sell_car_menu: {
      allowAxes: [],
      allowButtons: ["dpad_down", "dpad_up", "cross", "circle"],
      axisLimits: {},
    },
    dismiss_phone: {
      allowAxes: [],
      allowButtons: ["circle"],
      axisLimits: {},
    },
    on_foot: {
      allowAxes: ["lx", "ly", "rx"],
      allowButtons: ["cross"],
      axisLimits: { rx: [-0.45, 0.45] },
    },
  };

  const st = {
    k2Sec: 0,
    k3Sec: 0,
    k4StuckSec: 0,
    currentTag: "",
    tagDwellSec: 0,
    tagMovedSec: 0,
    k6BlockedCount: 0,
    k6BlockedTicks: 0,
    k6LastStage: "none",
    k6LastMasked: [],
    waterCliffSec: 0,
    waterCliffStartWA: 0,
    waterCliffFlipSign: 0,
    waterCliffFlipHoldSec: 0,
    waterCliffLatchSec: 0,
    waterCliffLastSign: 0,
  };

  function resetStaticGuards() {
    st.k2Sec = 0;
    st.k3Sec = 0;
    st.k4StuckSec = 0;
    st.currentTag = "";
    st.tagDwellSec = 0;
    st.tagMovedSec = 0;
    st.k6BlockedCount = 0;
    st.k6BlockedTicks = 0;
    st.k6LastStage = "none";
    st.k6LastMasked = [];
    st.waterCliffSec = 0;
    st.waterCliffStartWA = 0;
    st.waterCliffFlipSign = 0;
    st.waterCliffFlipHoldSec = 0;
    st.waterCliffLatchSec = 0;
    globalThis.__FSM_SEATED_FROZEN_WALK_SEC__ = 0;
    st.waterCliffLastSign = 0;
  }

  function clamp(v, lo, hi) {
    return v < lo ? lo : (v > hi ? hi : v);
  }

  function getOverridesRoot() {
    const ov = globalThis.__FSM_OVERRIDES__;
    return ov && typeof ov === "object" ? ov : null;
  }

  function getStageMaskSpec(stage) {
    if (!stage) return null;
    const ov = getOverridesRoot();
    const ovMasks = ov && ov.stageMasks && typeof ov.stageMasks === "object" ? ov.stageMasks : null;
    const base = STAGE_ACTION_MASKS[stage] || null;
    const dyn = ovMasks && ovMasks[stage] && typeof ovMasks[stage] === "object" ? ovMasks[stage] : null;
    if (!dyn) return base;
    return {
      allowAxes: Array.isArray(dyn.allowAxes) ? dyn.allowAxes : (base ? base.allowAxes : []),
      allowButtons: Array.isArray(dyn.allowButtons) ? dyn.allowButtons : (base ? base.allowButtons : []),
      axisLimits: (dyn.axisLimits && typeof dyn.axisLimits === "object") ? dyn.axisLimits : (base ? base.axisLimits : {}),
    };
  }

  function resolveActionStage(obs, action) {
    const safeObs = obs && typeof obs === "object" ? obs : {};
    const safeAct = action && typeof action === "object" ? action : {};

    // 1) Explicit stage set by SF takes highest priority (supports both built-in and live override stages)
    if (typeof safeAct.stage === "string" && getStageMaskSpec(safeAct.stage)) {
      return safeAct.stage;
    }

    const rawTag = safeAct.tag ? String(safeAct.tag) : "";
    // Preserve synthetic V3/V4/V5 diagnostic telemetry probes (e.g. "V3.3-FlowWarp-PhysRisk|6|...", "V4.0-...|6|...")
    if (rawTag.indexOf("|") >= 0 && (rawTag.indexOf("V3.") === 0 || rawTag.indexOf("V4.") === 0 || rawTag.indexOf("V5.") === 0)) {
      return null;
    }

    const cleanTag = rawTag.replace(/^(pos|neg):/, "").toLowerCase();
    const s1 = String(safeObs.s1 || safeObs.s1State || "unknown");
    const qteCls = Number(safeObs.qteCls) || 0;

    // 2) Tag-based inference
    if (cleanTag) {
      if (
        cleanTag.indexOf("k3_hotwire") >= 0 ||
        cleanTag.indexOf("hotwire") >= 0 ||
        cleanTag.indexOf("mash_circle") >= 0 ||
        cleanTag.indexOf("qte_mash_circle") >= 0 ||
        cleanTag.indexOf("steal_cancel_lockpick") === 0
      ) {
        return "qte_mash_circle";
      }
      if (
        cleanTag.indexOf("lockpick_") === 0 ||
        cleanTag.indexOf("qte_lockpick") >= 0 ||
        cleanTag === "relevel_nadir_camera_up"
      ) {
        return "qte_lockpick";
      }
      if (
        cleanTag.indexOf("mash_square") >= 0 ||
        cleanTag.indexOf("qte_mash_square") >= 0 ||
        cleanTag.indexOf("steal_break_window") === 0 ||
        cleanTag.indexOf("qte_hold_square") >= 0 ||
        cleanTag === "smash_locked_window_exit"
      ) {
        return "qte_mash_square";
      }
      if (
        cleanTag.indexOf("steal_hold_tri") === 0 ||
        cleanTag.indexOf("steal_wake_cam") === 0 ||
        cleanTag.indexOf("door_prompt") >= 0 ||
        cleanTag.indexOf("qte_hold_tri") >= 0 ||
        cleanTag.indexOf("qte_mash_tri") >= 0 ||
        cleanTag === "foliage_car_exit" ||
        cleanTag === "boat_minimap_abandon" ||
        cleanTag === "own_car_or_nonsedan_bailout"
      ) {
        return "door_prompt_triangle";
      }
      if (
        cleanTag.indexOf("switch_seat") >= 0
      ) {
        return "switch_seat";
      }
      if (
        cleanTag.indexOf("paynspray") >= 0 ||
        cleanTag.indexOf("map_waypoint") >= 0 ||
        cleanTag.indexOf("set_waypoint") >= 0 ||
        cleanTag === "mapcard_unsellable_or_own_car_abort" ||
        cleanTag === "menu_atlas_mapcard_ocr_read"
      ) {
        return "map_waypoint";
      }
      if (
        cleanTag.indexOf("sell_car") >= 0 ||
        cleanTag.indexOf("sell_menu") >= 0 ||
        cleanTag === "opt_a_pass_menu"
      ) {
        return "sell_car_menu";
      }
      if (
        cleanTag === "opt_a_pass_on_foot" ||
        cleanTag === "opt_a_pass_unknown" ||
        cleanTag === "opt_a_pass_in_water" ||
        cleanTag === "marina_pier_escape" ||
        cleanTag === "swim_to_shore_under_bridge" ||
        cleanTag === "swim_to_shore_seawall_detour" ||
        cleanTag.indexOf("scan_") >= 0 ||
        cleanTag.indexOf("move_to_car") >= 0 ||
        cleanTag.indexOf("steal_wait_seated") === 0
      ) {
        if ((s1 === "on_foot" || s1 === "unknown") && qteCls === 1) {
          return "door_prompt_triangle";
        }
        return "on_foot";
      }
      if (cleanTag.indexOf("steal_post_lockpick_board") === 0) {
        return "qte_mash_circle";
      }
      if (
        cleanTag.indexOf("opt_a_") === 0 ||
        cleanTag.indexOf("steal_getaway") >= 0 ||
        cleanTag === "crash_cut_brake" ||
        cleanTag === "upper_hood_brake" ||
        cleanTag === "upper_hood_reverse" ||
        cleanTag === "upper_hood_pullout" ||
        cleanTag === "proactive_depth_avoid" ||
        cleanTag === "gps_uturn_turn" ||
        cleanTag === "gps_uturn_rev" ||
        cleanTag === "paynspray_bay_settle" ||
        cleanTag === "final_garage_homing" ||
        cleanTag === "courtyard_bay_realign" ||
        cleanTag === "courtyard_bay_offset_realign" ||
        cleanTag === "foliage_car_escape" ||
        cleanTag === "evade_police_drive" ||
        cleanTag === "evade_police_drive_b" ||
        cleanTag === "evade_police_swerve" ||
        cleanTag === "evade_police_rev" ||
        cleanTag === "drop_phantom_l2" ||
        cleanTag === "ood_caution" ||
        cleanTag === "cruise_floor" ||
        cleanTag === "ego_stuck_rev" ||
        cleanTag === "ego_unstuck_pullout" ||
        cleanTag === "bumper_unstuck" ||
        cleanTag === "highspeed_steer" ||
        cleanTag === "block_bailout" ||
        cleanTag === "corridor_sf_drive" ||
        cleanTag.indexOf("corridor_sf") >= 0 ||
        cleanTag === "drive"
      ) {
        return "driving";
      }
    }

    // 3) Fallback from obs.s1 / obs.s1State and obs.qteCls
    if (s1 === "menu") return "sell_car_menu";
    if ((s1 === "on_foot" || s1 === "unknown") && qteCls === 1) return "door_prompt_triangle";
    if (s1 === "in_vehicle") return "driving";
    if (s1 === "on_foot" || s1 === "in_water") return "on_foot";
    return null;
  }

  function applyStageActionMask(obs, action) {
    const stage = resolveActionStage(obs, action);
    if (!action || typeof action !== "object") {
      return { stage: stage || "none", masked: [], bypassed: false };
    }

    // Explicit negative-sample A/B ablation opt-out (default is ALWAYS strictly masked)
    if (action.allowUnmaskedNegSample === true) {
      st.k6LastStage = stage || "unmasked_neg_sample";
      st.k6LastMasked = [];
      return { stage: st.k6LastStage, masked: [], bypassed: true };
    }

    const spec = stage ? getStageMaskSpec(stage) : null;
    if (!stage || !spec) {
      st.k6LastStage = "none";
      st.k6LastMasked = [];
      return { stage: "none", masked: [], bypassed: false };
    }
    const allowAxes = {};
    for (let i = 0; i < spec.allowAxes.length; i++) {
      allowAxes[String(spec.allowAxes[i])] = true;
    }
    const allowButtons = {};
    for (let i = 0; i < spec.allowButtons.length; i++) {
      allowButtons[String(spec.allowButtons[i] || "").toLowerCase()] = true;
    }
    const limits = spec.axisLimits || {};
    const masked = [];

    // Sanitize all 6 continuous axes in-place
    for (let i = 0; i < ALL_AXES.length; i++) {
      const axis = ALL_AXES[i];
      const raw = Number(action[axis]);
      const finiteVal = Number.isFinite(raw) ? raw : 0;
      if (!Number.isFinite(raw) && action[axis] !== undefined) {
        action[axis] = 0;
        masked.push("axis:" + axis);
        continue;
      }
      if (!allowAxes[axis]) {
        if (Math.abs(finiteVal) > 1e-6) {
          masked.push("axis:" + axis);
        }
        action[axis] = 0;
      } else {
        const lim = limits[axis];
        if (Array.isArray(lim) && lim.length === 2) {
          const lo = Number(lim[0]);
          const hi = Number(lim[1]);
          if (Number.isFinite(lo) && Number.isFinite(hi)) {
            if (finiteVal < lo) {
              action[axis] = lo;
              masked.push("axis:" + axis);
            } else if (finiteVal > hi) {
              action[axis] = hi;
              masked.push("axis:" + axis);
            } else {
              action[axis] = finiteVal;
            }
          } else {
            action[axis] = finiteVal;
          }
        } else if (typeof lim === "number" && Number.isFinite(lim) && lim >= 0) {
          const mag = Math.abs(lim);
          if (finiteVal < -mag) {
            action[axis] = -mag;
            masked.push("axis:" + axis);
          } else if (finiteVal > mag) {
            action[axis] = mag;
            masked.push("axis:" + axis);
          } else {
            action[axis] = finiteVal;
          }
        } else {
          action[axis] = finiteVal;
        }
      }
    }

    // Sanitize buttons allow-list in-place
    if (Array.isArray(action.buttons)) {
      const kept = [];
      for (let i = 0; i < action.buttons.length; i++) {
        const rawBtn = action.buttons[i];
        const key = String(rawBtn || "").toLowerCase();
        if (key && allowButtons[key]) {
          kept.push(key);
        } else if (key) {
          masked.push("btn:" + key);
        }
      }
      action.buttons = kept;
    } else {
      action.buttons = [];
    }

    if (masked.length > 0) {
      st.k6BlockedCount += masked.length;
      st.k6BlockedTicks += 1;
    }
    st.k6LastStage = stage;
    st.k6LastMasked = masked;
    return { stage: stage, masked: masked, bypassed: false };
  }

  function readCustomConditionField(obs, field) {
    switch (field) {
      case "egoSpeed":
        return Number(obs.egoSpeed) || 0;
      case "rawNeuralRiskProb":
        return Number(obs.rawNeuralRiskProb) || 0;
      case "actConf":
        return (obs.actConf === undefined || obs.actConf === null) ? 1.0 : Number(obs.actConf);
      case "oodConf":
        return (obs.oodConf === undefined || obs.oodConf === null) ? 1.0 : Number(obs.oodConf);
      case "roadFrac":
        return Number(obs.roadFrac) || 0;
      case "roadCenterX":
        return Number(obs.roadCenterX) || 0;
      case "gpsDetected":
        return obs.gpsDetected ? 1 : 0;
      case "motion":
        return Number(obs.motion) || 0;
      case "rawFrameDiff":
        return Number(obs.rawFrameDiff) || 0;
      case "qteCls":
        return Number(obs.qteCls) || 0;
      case "upperHoodC":
        return (Array.isArray(obs.upperHoodLCR) && obs.upperHoodLCR.length >= 2)
          ? Number(obs.upperHoodLCR[1])
          : 0.85;
      case "minimapGpsConf":
        return Number(obs.minimapGpsConf) || 0;
      default:
        return NaN;
    }
  }

  function toComparableNumber(val) {
    if (typeof val === "boolean") return val ? 1 : 0;
    if (typeof val === "string") {
      const low = val.trim().toLowerCase();
      if (low === "true") return 1;
      if (low === "false") return 0;
      return Number(low);
    }
    return Number(val);
  }

  function evalOp(lhs, op, rhs) {
    if (!Number.isFinite(lhs) || !Number.isFinite(rhs)) return false;
    switch (op) {
      case "<": return lhs < rhs;
      case "<=": return lhs <= rhs;
      case ">": return lhs > rhs;
      case ">=": return lhs >= rhs;
      case "==": return Math.abs(lhs - rhs) < 1e-9;
      case "!=": return Math.abs(lhs - rhs) >= 1e-9;
      default: return false;
    }
  }

  function evaluateCustomConditions(obs, action, stage, preMaskButtons) {
    const res = {
      triggered: [],
      k3Hotwire: false,
      forceCorridorSF: false,
      emergencyStopReason: null,
    };
    const ov = getOverridesRoot();
    if (!ov || !Array.isArray(ov.customConditions) || ov.customConditions.length === 0) {
      return res;
    }
    const activeStage = stage || "none";
    for (let i = 0; i < ov.customConditions.length; i++) {
      const cond = ov.customConditions[i];
      if (!cond || typeof cond !== "object" || cond.enabled !== true) continue;
      const condStage = cond.stage !== undefined && cond.stage !== null ? String(cond.stage).trim() : "*";
      const stageMatch =
        condStage === "*" ||
        condStage.toLowerCase() === "all" ||
        condStage === activeStage;
      if (!stageMatch) continue;

      const lhs = readCustomConditionField(obs, String(cond.field || ""));
      const rhs = toComparableNumber(cond.value);
      if (!evalOp(lhs, String(cond.op || ""), rhs)) continue;

      const condId = cond.id ? String(cond.id) : ("custom_" + i);
      res.triggered.push(condId);

      const actionType = String(cond.actionType || "");
      const params = (cond.actionParams && typeof cond.actionParams === "object") ? cond.actionParams : {};
      if (action && typeof action === "object" && action.allowUnmaskedNegSample !== true) {
        if (actionType === "force_brake") {
          const l2Val = params.l2 !== undefined && Number.isFinite(Number(params.l2))
            ? clamp(Number(params.l2), 0.0, 1.0)
            : 0.80;
          action.r2 = 0;
          action.l2 = Math.max(Number(action.l2) || 0, l2Val);
        } else if (actionType === "cap_throttle") {
          const maxR2 = params.maxR2 !== undefined && Number.isFinite(Number(params.maxR2))
            ? clamp(Number(params.maxR2), 0.0, 1.0)
            : 0.35;
          if ((Number(action.r2) || 0) > maxR2) {
            action.r2 = maxR2;
          }
        } else if (actionType === "allow_only_button") {
          const btn = String(params.button || "").toLowerCase();
          for (let a = 0; a < ALL_AXES.length; a++) {
            action[ALL_AXES[a]] = 0;
          }
          const srcBtns = Array.isArray(preMaskButtons) ? preMaskButtons : (Array.isArray(action.buttons) ? action.buttons : []);
          const kept = [];
          if (btn) {
            for (let b = 0; b < srcBtns.length; b++) {
              if (String(srcBtns[b] || "").toLowerCase() === btn) {
                kept.push(btn);
                break;
              }
            }
          }
          action.buttons = kept;
        }
      }

      if (actionType === "trigger_k3_hotwire") {
        res.k3Hotwire = true;
      } else if (actionType === "force_corridor_sf") {
        res.forceCorridorSF = true;
      } else if (actionType === "emergency_stop") {
        if (!res.emergencyStopReason) {
          res.emergencyStopReason = params.reason ? String(params.reason) : ("CUSTOM_STOP:" + condId);
        }
      }
    }
    return res;
  }

  // Pit Stop 72 (#798 Epoch 72 c03) + Pit Stop 123 (#989 v116-pit123 E123 c01 t=13.5..19.5s seawall plunge!):
  // UNIVERSAL Single-Point On-Foot Water-Cliff Interceptor running inside checkStaticGuards on EVERY on_foot tick!
  // Protects ALL skills (lock_and_approach, steal_and_sell_car, evade_police_sprint, relevel_horizon_jog,
  // phantom_steal_road_escape, etc.), strictly preserving K6 on_foot limits (lx in [-0.85,0.85], ly in [0,+0.50],
  // rx in [-0.42,0.42], buttons=[]).
  // Pit Stop 123 First-Principles Upgrades:
  //   1) Camera-Space `corridorRoad9` Cross-Modal Sign Veto: Swift `minimapGeo` scans relative to body chevron
  //      `refArrowAll`, which rotates -90°..-120° on foot and can invert `wL/wR/landBearing` vs camera-relative
  //      `(lx, ly)`. When camera-space `corridorRoad9` clearly shows dry asphalt on one side (`diff >= 0.25 && >= 0.30`),
  //      ALWAYS steer toward the dry camera-space road side instead of marching sideways into the canal!
  //   2) Closed-Loop Water-Cliff Divergence Flip: even on grass/brick seawalls with zero road pixels, if holding
  //      `safeSign` for `>= 0.8..1.0s` fails to drop `waterAhead` (`wA >= startWA - 0.05 && wA >= 0.40`, or `wA >= 0.65`),
  //      automatically flip `safeSign = -safeSign` for `2.2s`!
  //   3) `0.45s` Water-Cliff Hysteresis Latch: prevents 1-frame `wA` dropout glitches (like E123 c01 t=15.39s) from
  //      slipping a forward jog (`ly < 0`) or sprint (`cross`) off a waterfront promenade!
  function applyUniversalOnFootWaterCliffGuard(obs, action, stage) {
    const dt = (obs && Number(obs.dt) > 0) ? Number(obs.dt) : (1 / 60);
    if (stage !== "on_foot" || !action || typeof action !== "object" || action.allowUnmaskedNegSample === true) {
      st.waterCliffSec = 0;
      st.waterCliffFlipHoldSec = 0;
      st.waterCliffLatchSec = 0;
      return;
    }
    const s1 = String((obs && (obs.s1 || obs.s1State)) || "unknown");
    if (s1 === "in_water" || s1 === "menu" || s1 === "map") {
      st.waterCliffSec = 0;
      st.waterCliffFlipHoldSec = 0;
      st.waterCliffLatchSec = 0;
      return;
    }
    const rawTag = action.tag ? String(action.tag).toLowerCase() : "";
    if (rawTag.indexOf("swim_to_shore") >= 0 || rawTag.indexOf("seawall_ladder_climb") >= 0) return;
    const g = obs && obs.minimapGeo && typeof obs.minimapGeo === "object" ? obs.minimapGeo : null;
    if (!g) return;
    const landConf = Number(g.landConf);
    if (!Number.isFinite(landConf) || landConf < 0.30) return;
    const wA = Number(g.waterAhead) || 0.0;
    const wL = Number(g.waterLeft) || 0.0;
    const wR = Number(g.waterRight) || 0.0;
    const rA = Number(g.roadAhead) || 0.0;
    const lB = Number.isFinite(Number(g.landBearing)) ? Number(g.landBearing) : 0.0;
    const rawSafeSign = Math.abs(lB) >= 0.15 ? (lB >= 0 ? 1.0 : -1.0) : (wR >= wL ? -1.0 : 1.0);

    // Camera-Space `corridorRoad9` Cross-Modal Sign Veto (immune to body-arrow rotation / ±120° chevron alias)
    let roadDrySign = 0;
    const r9g = Array.isArray(obs && obs.corridorRoad9) && obs.corridorRoad9.length >= 9 ? obs.corridorRoad9 : null;
    if (r9g) {
      const rLeftAvg = ((Number(r9g[0]) || 0) + (Number(r9g[1]) || 0) + (Number(r9g[2]) || 0) + (Number(r9g[3]) || 0)) * 0.25;
      const rRightAvg = ((Number(r9g[5]) || 0) + (Number(r9g[6]) || 0) + (Number(r9g[7]) || 0) + (Number(r9g[8]) || 0)) * 0.25;
      if ((rRightAvg - rLeftAvg) >= 0.25 && rRightAvg >= 0.30) roadDrySign = 1.0;
      else if ((rLeftAvg - rRightAvg) >= 0.25 && rLeftAvg >= 0.30) roadDrySign = -1.0;
    }
    let safeSign = roadDrySign !== 0 ? roadDrySign : rawSafeSign;

    // 1) Forward Water Cliff (`waterAhead >= 0.32` — strictly covering `landConf >= 0.70 && waterAhead >= 0.35`)
    //    OR Curved Bayfront Seawall (`max(wL,wR) >= 0.70 && wA >= 0.18`):
    //    NEVER emit `ly < 0` and ALWAYS strip `buttons` (including `cross`)!
    //    `waterAhead >= 0.50` -> actively step BACKWARD (`ly = +0.50`) + pivot along `safeSign`!
    //    `0.32 <= wA < 0.50` or curved seawall -> pivot strictly IN PLACE (`ly = 0.0`) along `safeSign`!
    const onWaterfrontPromenade = Math.max(wL, wR) >= 0.70;
    if (wA >= 0.32 || (onWaterfrontPromenade && wA >= 0.18)) {
      if (roadDrySign !== 0) {
        st.waterCliffFlipHoldSec = 0;
        st.waterCliffSec = 0;
      } else if (st.waterCliffFlipHoldSec > 0) {
        st.waterCliffFlipHoldSec = Math.max(0, st.waterCliffFlipHoldSec - dt);
        if (st.waterCliffFlipSign !== 0) safeSign = st.waterCliffFlipSign;
      } else if (wA >= 0.35) {
        if (st.waterCliffSec <= 0) st.waterCliffStartWA = wA;
        st.waterCliffSec += dt;
        const divergingCloser = (st.waterCliffSec + 1e-6 >= 0.8 && wA >= st.waterCliffStartWA + 0.06 && wA >= 0.45);
        const stalledOnCliff = (st.waterCliffSec + 1e-6 >= 3.0 && wA >= st.waterCliffStartWA - 0.03 && wA >= 0.55);
        if (divergingCloser || stalledOnCliff) {
          st.waterCliffFlipSign = -safeSign;
          st.waterCliffFlipHoldSec = 2.2;
          st.waterCliffSec = 0;
          st.waterCliffStartWA = wA;
          safeSign = st.waterCliffFlipSign;
        }
      }
      st.waterCliffLatchSec = 0.45;
      st.waterCliffLastSign = safeSign;
      action.lx = safeSign * 0.85;
      action.ly = wA >= 0.50 ? 0.50 : Math.max(0.0, Number(action.ly) || 0.0);
      action.rx = safeSign * 0.42;
      action.buttons = [];
      return;
    }

    if (wA < 0.20) {
      st.waterCliffSec = 0;
      if (wA < 0.15) st.waterCliffFlipHoldSec = 0;
    }
    if (st.waterCliffLatchSec > 0) {
      st.waterCliffLatchSec = Math.max(0, st.waterCliffLatchSec - dt);
      // Only hold across transient low-confidence minimapGeo dropouts (like E123 c01 t=15.39s: wA=0.00, wR=0.80, lC=0.46);
      // clear immediately on clean high-confidence promenade readings (`landConf >= 0.65`) so normal Branch 3 runs cleanly!
      if (landConf >= 0.65) {
        st.waterCliffLatchSec = 0;
      } else if (onWaterfrontPromenade || wA >= 0.10) {
        const holdSign = roadDrySign !== 0 ? roadDrySign : (st.waterCliffLastSign !== 0 ? st.waterCliffLastSign : safeSign);
        action.lx = holdSign * 0.85;
        action.ly = Math.max(0.0, Number(action.ly) || 0.0);
        action.rx = holdSign * 0.42;
        action.buttons = [];
        return;
      }
    }

    // 2) Pit Stop 79 (#821 Epoch 79 c03 `pos:steal_fail_backout` backward pier walk-off `ly=+1.00, wL=0.97`):
    //    Universal Waterfront Back-Step Ban: whenever near water (`wA>=0.30 || wL>=0.35 || wR>=0.35`),
    //    NEVER allow blind full-backward `ly >= 0.55` off a pier behind the player! Pivot along `safeSign` instead!
    // Pit Stop 125 (#996 + #997) + Pit Stop 127 (#1004): Never deflect straight-up vertical seawall ladder climbs sideways!
    const curLx = Number(action.lx) || 0.0;
    const curLy = Number(action.ly) || 0.0;
    const hoodSG = Array.isArray(obs && obs.upperHoodLCR) && obs.upperHoodLCR.length >= 3 ? obs.upperHoodLCR : [0.85, 0.85, 0.85];
    const uCSG = Number(hoodSG[1]);
    const noBtnsSG = !Array.isArray(action.buttons) || action.buttons.length === 0;
    const headOnLadderSG = (wA <= 0.05 && wL >= 0.45 && wR >= 0.45 && landConf >= 0.80 && Math.abs(lB) <= 0.35 && Math.abs(curLx) <= 0.15 && curLy <= -0.50);
    const angledLadderSG = (wA <= 0.15 && Math.max(wL, wR) >= 0.45 && landConf >= 0.30 && Number.isFinite(uCSG) && uCSG < 0.45 && noBtnsSG && Math.abs(curLx) <= 0.05 && curLy <= -0.90);
    if (headOnLadderSG || angledLadderSG) {
      return;
    }
    if (curLy >= 0.55 && (wA >= 0.30 || wL >= 0.35 || wR >= 0.35)) {
      action.lx = safeSign * 0.85;
      action.ly = 0.0;
      action.rx = safeSign * 0.42;
      action.buttons = [];
      return;
    }

    // 3) Side Water Bank Guard (`waterRight >= 0.40 && lx > 0.15` OR `waterLeft >= 0.40 && lx < -0.15`)
    //    + Pit Stop 80 Promenade Inland Deflection + Pit Stop 105 (#918 E105 c05 seawall escape-sprint plunge!):
    //    Whenever `wA >= 0.15` OR `(wL + wR) >= 0.70`, steer strictly toward `safeSign` and drop sprint `cross`
    //    instead of blindly sprinting over a waterfront seawall (`phantom_steal_road_escape`, `steal_fail_walkaway`, `courtyard_exit_sprint`, etc.)!
    const nearSeawallEdge = Boolean(wA >= 0.15 || (wL + wR) >= 0.70);
    if (roadDrySign !== 0 && (onWaterfrontPromenade || nearSeawallEdge) && curLy < -0.25 && (curLx * roadDrySign) < 0.45) {
      action.lx = roadDrySign * 0.72;
      action.ly = wA >= 0.15 ? 0.0 : Math.max(-0.45, curLy);
      action.rx = roadDrySign * 0.32;
      action.buttons = [];
    } else if (wR >= 0.40 && curLx > 0.15 && roadDrySign !== 1.0) {
      action.lx = -0.65;
      action.ly = wR >= 0.65 ? Math.max(0.0, curLy) : Math.max(-0.25, curLy);
      action.rx = -0.35;
      action.buttons = [];
    } else if (wL >= 0.40 && curLx < -0.15 && roadDrySign !== -1.0) {
      action.lx = 0.65;
      action.ly = wL >= 0.65 ? Math.max(0.0, curLy) : Math.max(-0.25, curLy);
      action.rx = 0.35;
      action.buttons = [];
    } else if ((onWaterfrontPromenade || nearSeawallEdge) && curLy < -0.25 && (curLx * safeSign) < 0.45) {
      action.lx = safeSign * 0.72;
      action.ly = wA >= 0.15 ? 0.0 : Math.max(-0.45, curLy);
      action.rx = safeSign * 0.32;
      action.buttons = [];
    }
  }

  function checkStaticGuards(obs, action) {
    const safeObs = obs && typeof obs === "object" ? obs : {};
    const dt = Number(safeObs.dt) > 0 ? Number(safeObs.dt) : 1 / 60;
    const motion = Number(safeObs.motion) || 0;
    const zDelta = safeObs.zDelta === undefined ? 1.0 : Number(safeObs.zDelta);
    const s1 = String(safeObs.s1 || safeObs.s1State || "unknown");
    const isMoving = motion >= CFG.moveMotionThresh;
    const tag = (action && action.tag) ? String(action.tag) : "neutral";
    const preMaskButtons = (action && Array.isArray(action.buttons)) ? action.buttons.slice() : [];

    // K6: Per-Stage Hard Action Mask（60Hz 每幀在 DualSense 輸出前強制套用；支援即時 Web UI stageMasks 覆寫）
    const maskRes = applyStageActionMask(safeObs, action);

    // Universal Single-Point On-Foot Water-Cliff Interceptor (Pit Stop 72)
    applyUniversalOnFootWaterCliffGuard(safeObs, action, maskRes.stage);

    // Live Web-Editable Custom Conditions（60Hz 每幀依 stage 評估）
    const customRes = evaluateCustomConditions(safeObs, action, maskRes.stage, preMaskButtons);
    const r2 = (action && Number(action.r2)) || 0;

    function buildFlags(k3Hotwire) {
      const f = {
        k3NeedsHotwire: Boolean(k3Hotwire || customRes.k3Hotwire),
        forceCorridorSF: Boolean(customRes.forceCorridorSF),
        triggeredCustomConditions: customRes.triggered,
        actionMaskStage: maskRes.stage,
        lastMaskedInputs: maskRes.masked,
        actionMaskBlockedCount: st.k6BlockedCount,
        actionMaskBlockedTicks: st.k6BlockedTicks,
      };
      if (maskRes.bypassed) f.actionMaskBypassed = true;
      return f;
    }

    if (customRes.emergencyStopReason) {
      return { stop: true, reason: customRes.emergencyStopReason, flags: buildFlags(false), action: action };
    }

    // K2: 連續零位移急停
    st.k2Sec = (!isMoving && zDelta < 0.015) ? (st.k2Sec + dt) : 0;
    if (st.k2Sec >= CFG.k2ZeroMotionStopSec) {
      return { stop: true, reason: "K2_ZERO_MOTION_STOP", flags: buildFlags(false), action: action };
    }

    // K3: 車內全油門零速滿 8s → 設旗標提醒動態腳本需要點火
    const revvingZero = s1 === "in_vehicle" && r2 > 0.5 && !isMoving && !safeObs.engineRunning;
    st.k3Sec = revvingZero ? (st.k3Sec + dt) : 0;
    const flags = buildFlags(st.k3Sec >= CFG.k3HotwireSec);

    // K4: 水中無有效游動滿 30s → 急停（真正在水中游動推進時不會誤殺）
    const stuckInWater = s1 === "in_water" && !isMoving;
    st.k4StuckSec = stuckInWater ? (st.k4StuckSec + dt) : 0;
    if (st.k4StuckSec >= CFG.k4WaterStuckSec) {
      return { stop: true, reason: "K4_WATER_STUCK_30S", flags: flags, action: action };
    }

    // K5: 單一狀態/動作 30s 硬上限（有持續移動的走路/開車/游泳豁免；其餘超過 30s 必須切分狀態）
    if (tag !== st.currentTag) {
      st.currentTag = tag;
      st.tagDwellSec = 0;
      st.tagMovedSec = 0;
    }
    st.tagDwellSec += dt;
    if (isMoving) st.tagMovedSec += dt;

    if (st.tagDwellSec >= CFG.k5MaxSingleStateSec) {
      const movedRatio = st.tagMovedSec / Math.max(st.tagDwellSec, 1e-6);
      const exemptByMovement = !!CFG.movingStates[s1] && movedRatio >= CFG.minMovedRatioToExempt;
      if (!exemptByMovement) {
        return {
          stop: true,
          reason: "K5_STATE_OVER_30S:" + tag,
          flags: flags,
          action: action,
        };
      }
    }

    return { stop: false, reason: null, flags: flags, action: action };
  }

  globalThis.STAGE_ACTION_MASKS = STAGE_ACTION_MASKS;
  globalThis.resolveActionStage = resolveActionStage;
  globalThis.applyStageActionMask = applyStageActionMask;
  globalThis.checkStaticGuards = checkStaticGuards;
  globalThis.resetStaticGuards = resetStaticGuards;
})();
