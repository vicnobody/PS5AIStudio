// opt_a_driving_shield.js — 方案 A 熱插拔駕駛護盾 + 3-in-1 走廊駕駛 SF（Minimal Core v0.1 Slot 2, 60Hz, 0% Metal GPU）
// 實作三組經離線 7 支影片 + 84K 公開測試集驗證的純感測防護策略 + 確定性三合一走廊駕駛 SF：
//   1. Upper-Hood 3-Sector 防撞護盾（y∈[30%..55%] p85 + 逼近速度 + OOD + rawFrameDiff>35 撞擊切鏡鎖存）
//   2. 空路假煞車 L2=93% 攔截（空曠直路 uC>=0.55 & optARisk<0.30 時歸零中毒 L2 並恢復巡航 R2）
//   3. 3-in-1 走廊駕駛 SF（Navigation + 9-bin Depth 硬安全門 + 9-bin Road SemSeg + Center-Nose 偏好）取代低信心降速，支援 100% SF 接管與即時熱更新參數

(function () {
  const CORRIDOR_X = [-0.88, -0.66, -0.44, -0.22, 0.0, 0.22, 0.44, 0.66, 0.88];

  function clamp(v, lo, hi) {
    return v < lo ? lo : (v > hi ? hi : v);
  }

  function getLiveNodeParams(skillName) {
    const ov = globalThis.__FSM_OVERRIDES__;
    if (ov && typeof ov === "object" && ov.nodeParams && typeof ov.nodeParams === "object") {
      const p = ov.nodeParams[skillName];
      if (p && typeof p === "object") return p;
    }
    return null;
  }

  function liveNum(ov, key, fallback) {
    if (ov && ov[key] !== undefined && ov[key] !== null) {
      const n = Number(ov[key]);
      if (Number.isFinite(n)) return n;
    }
    return fallback;
  }

  function computeCorridorDriveAction(obs, uL, uC, uR, params, egoSpeed, hasEgoField, highSpeedCapFn) {
    const minBinClearance = clamp(params.minBinClearance, 0.0, 0.95);
    const wRoad = Math.max(0.0, params.wRoad);
    const wNav = Math.max(0.0, params.wNav);
    const wCenter = Math.max(0.0, params.wCenter);
    const wRoadNoNav = Math.max(0.0, params.wRoadNoNav);
    const wCenterNoNav = Math.max(0.0, params.wCenterNoNav);
    const corridorCruiseR2 = clamp(params.corridorCruiseR2, 0.15, 1.0);
    const corridorSteerGain = clamp(params.corridorSteerGain, 0.1, 2.0);
    const maxSteer = clamp(params.maxSteer, 0.2, 1.0);
    const hoodNearThresh = clamp(params.hoodNearThresh, 0.15, 0.95);
    const egoHighSpeedThresh = clamp(params.egoHighSpeedThresh, 0.05, 1.0);

    // 1. Navigation target x_nav
    const minimapConf = Number(obs.minimapGpsConf) || 0.0;
    let xNav = null;
    if (minimapConf >= 0.35 && obs.minimapNavSteer !== undefined && obs.minimapNavSteer !== null && Number.isFinite(Number(obs.minimapNavSteer))) {
      xNav = clamp(Number(obs.minimapNavSteer), -1.0, 1.0);
    } else if (Boolean(obs.gpsDetected) && obs.navSteerAux !== undefined && obs.navSteerAux !== null && Number.isFinite(Number(obs.navSteerAux))) {
      xNav = clamp(Number(obs.navSteerAux), -1.0, 1.0);
    }

    // 2. Depth 9 bins (graceful fallback from upperHoodLCR [uL, uC, uR])
    const D = new Array(9);
    const hasDepth9 = Array.isArray(obs.corridorDepth9) && obs.corridorDepth9.length === 9;
    for (let i = 0; i < 9; i++) {
      if (hasDepth9 && Number.isFinite(Number(obs.corridorDepth9[i]))) {
        D[i] = clamp(Number(obs.corridorDepth9[i]), 0.0, 1.0);
      } else {
        const xi = CORRIDOR_X[i];
        if (xi <= 0.0) {
          const t = (xi + 0.88) / 0.88;
          D[i] = clamp(uL * (1.0 - t) + uC * t, 0.0, 1.0);
        } else {
          const t = xi / 0.88;
          D[i] = clamp(uC * (1.0 - t) + uR * t, 0.0, 1.0);
        }
      }
    }

    // 3. Road segmentation 9 bins (graceful fallback from roadCenterX + roadFrac)
    const R = new Array(9);
    const hasRoad9 = Array.isArray(obs.corridorRoad9) && obs.corridorRoad9.length === 9;
    const roadCx = Number.isFinite(Number(obs.roadCenterX)) ? clamp(Number(obs.roadCenterX), -1.0, 1.0) : 0.0;
    const roadFracVal = Number(obs.roadFrac);
    const roadScale = (Number.isFinite(roadFracVal) && roadFracVal > 0.0)
      ? clamp(roadFracVal * 2.0, 0.35, 1.0)
      : 0.65;
    for (let i = 0; i < 9; i++) {
      if (hasRoad9 && Number.isFinite(Number(obs.corridorRoad9[i]))) {
        R[i] = clamp(Number(obs.corridorRoad9[i]), 0.0, 1.0);
      } else {
        const dx = CORRIDOR_X[i] - roadCx;
        R[i] = roadScale * Math.exp(-(dx * dx) / (2.0 * 0.45 * 0.45));
      }
    }

    // 4. Score all 9 bins with hard depth safety gate D(i) < minBinClearance => D_eff(i) = 0
    const scores = new Array(9);
    let bestIdx = 4;
    let bestScore = -1.0;
    let maxRawDepthIdx = 4;
    let maxRawDepth = -1.0;

    for (let i = 0; i < 9; i++) {
      if (D[i] > maxRawDepth) {
        maxRawDepth = D[i];
        maxRawDepthIdx = i;
      }
      const dEff = D[i] < minBinClearance ? 0.0 : D[i];
      const xi = CORRIDOR_X[i];
      let sc = 0.0;
      if (dEff > 0.0) {
        if (xNav !== null) {
          const ci = Math.max(0.0, 1.0 - 0.35 * Math.abs(xi));
          const dn = xi - xNav;
          const ni = Math.exp(-(dn * dn) / (2.0 * 0.35 * 0.35));
          sc = dEff * (wRoad * R[i] + wNav * ni + wCenter * ci);
        } else {
          const xCenter = 0.08;
          const ci = Math.max(0.0, 1.0 - 0.35 * Math.abs(xi - xCenter));
          sc = dEff * (wRoadNoNav * R[i] + wCenterNoNav * ci);
        }
      }
      scores[i] = sc;
      if (sc > bestScore) {
        bestScore = sc;
        bestIdx = i;
      }
    }

    // Smooth neighbor-weighted interpolation around bestIdx (strictly excluding 0-score obstacle bins)
    let xStar;
    if (bestScore > 0.0) {
      let wSum = scores[bestIdx];
      let xSum = CORRIDOR_X[bestIdx] * scores[bestIdx];
      if (bestIdx > 0 && scores[bestIdx - 1] > 0.0) {
        const wL = scores[bestIdx - 1] * 0.5;
        wSum += wL;
        xSum += CORRIDOR_X[bestIdx - 1] * wL;
      }
      if (bestIdx < 8 && scores[bestIdx + 1] > 0.0) {
        const wR = scores[bestIdx + 1] * 0.5;
        wSum += wR;
        xSum += CORRIDOR_X[bestIdx + 1] * wR;
      }
      xStar = wSum > 1e-6 ? (xSum / wSum) : CORRIDOR_X[bestIdx];
    } else {
      bestIdx = maxRawDepthIdx;
      xStar = CORRIDOR_X[bestIdx];
    }

    let lx = clamp(xStar * corridorSteerGain, -maxSteer, maxSteer);
    if (hasEgoField && egoSpeed > egoHighSpeedThresh) {
      const cap = highSpeedCapFn(egoSpeed, egoHighSpeedThresh);
      lx = clamp(lx, -cap, cap);
    }

    const dChosen = D[bestIdx];
    let depthSpeedFactor = 1.0;
    if (bestScore <= 0.0) {
      depthSpeedFactor = 0.30;
    } else if (dChosen < hoodNearThresh) {
      depthSpeedFactor = clamp(0.45 + 0.55 * (dChosen / Math.max(hoodNearThresh, 0.1)), 0.35, 1.0);
    }
    const turnFactor = 1.0 - 0.15 * Math.min(Math.abs(xStar), 1.0);
    const r2 = clamp(corridorCruiseR2 * depthSpeedFactor * turnFactor, 0.20, 1.0);

    return {
      lx: lx,
      ly: 0,
      rx: 0,
      ry: 0,
      r2: r2,
      l2: 0,
      buttons: [],
      stage: "driving",
      tag: "corridor_sf_drive",
    };
  }

  function copyML(ml, overrides) {
    const src = (ml && typeof ml === "object") ? ml : {};
    const out = {
      lx: Number(src.lx) || 0,
      ly: Number(src.ly) || 0,
      rx: Number(src.rx) || 0,
      ry: Number(src.ry) || 0,
      r2: Number(src.r2) || 0,
      l2: Number(src.l2) || 0,
      buttons: Array.isArray(src.buttons) ? src.buttons.slice() : [],
      tag: src.tag ? String(src.tag) : "neural",
    };
    return Object.assign(out, overrides || {});
  }

  function* opt_a_driving_shield(ctx, cfg) {
    const o = Object.assign({
      // 1. Upper-Hood 3-Sector Collision Shield
      crashGraceSec: 3.5,         // 離車/撞擊翻鏡後維持駕駛閘門秒數
      crashDiffThresh: 35.0,      // 64x36 rawFrameDiff 1-frame 撞擊切鏡門檻
      crashCutLatchSec: 0.65,     // 撞擊切鏡煞停鎖存秒數
      riskTrigger: 0.52,          // Concept A 綜合風險觸發門檻
      closeCenterUC: 0.30,        // 觸發煞車所需中央上引擎蓋淨空門檻
      hardCenterUC: 0.16,         // 無條件急停中央極近距離門檻
      closeSideU: 0.20,           // 左右側貼障淨空門檻
      sideKeepoutU: 0.32,         // 側邊預警推離門檻（避免貼近路標/護欄/停放車）
      pulloutMotionMax: 2.6,      // 低速出庫改用緩行繞障而非死鎖煞停
      pulloutR2Min: 0.34,
      pulloutR2Max: 0.42,
      brakeL2Min: 0.85,

      // 2. Open-Highway Phantom L2=93% Interceptor
      openRoadUC: 0.55,           // 空曠前方淨空門檻
      openRoadSideU: 0.40,        // 兩側也夠寬才攔截假煞車（避免貼近公車/貨車時誤放煞車）
      openRoadMaxRisk: 0.28,      // 空路攔截最大允許 optARisk
      straightSteerMax: 0.35,     // 非急轉彎才攔截假煞車
      phantomL2Min: 0.05,         // 判定為 V3 假煞車的最小 mlAct.l2
      cruiseRestoreR2: 0.65,      // 攔截後最低巡航油門

      // 3. 3-in-1 Corridor Driving SF (replaces LOW_CONF_CAUTION slowdown; live-tunable via __FSM_OVERRIDES__)
      takeoverActConf: 0.80,
      takeoverOodConf: 0.78,
      wRoad: 0.40,
      wNav: 0.40,
      wCenter: 0.20,
      wRoadNoNav: 0.60,
      wCenterNoNav: 0.40,
      corridorCruiseR2: 0.65,
      corridorSteerGain: 0.85,
      maxSteer: 0.85,
      minBinClearance: 0.35,
      hoodNearThresh: 0.56,
      egoHighSpeedThresh: 0.35,
      oodCautionThresh: 0.55,
      actConfCautionThresh: 0.45,
      oodThrottleScale: 0.65,

      // 4. V3.3 egoSpeed High-Speed Steering Clamp & Stuck Recovery + Zero TriLeak
      highSpeedSteerClamp: true,
      highSpeedSteerThresh: 0.35,   // egoSpeed > 0.35 triggers smooth |lx| clamp
      highSpeedSteerTightenAt: 0.65,// egoSpeed >= 0.65 tightens clamp down to highSpeedMinLx
      highSpeedMaxLx: 0.45,         // max |lx| at highSpeedSteerThresh
      highSpeedMinLx: 0.30,         // max |lx| at/above highSpeedSteerTightenAt
      egoStuckRecovery: true,
      egoStuckSpeedThresh: 0.05,    // strict zero-speed V3.3 threshold (independent of motion)
      egoStuckSpeedMax: 0.24,       // #249 calibrated V3.3 stationary egoSpeed floor (~0.14-0.21)
      egoStuckMotionMax: 1.8,       // paired low motionEma guard for stationary floor band [0.05..0.24)
      egoStuckR2Thresh: 0.5,
      egoStuckSec: 2.0,             // continuous stuck duration before reverse+steer
      egoUnstuckSec: 1.6,           // reverse+steer maneuver duration
      egoUnstuckCooldownSec: 1.2,   // cooldown after unstuck completes
      blockExitTriangle: true,      // strip "triangle" whenever driveGate > 0 (0.000% TriLeak)
    }, cfg || {});

    function computeHighSpeedLxCap(spd, thresh) {
      const th = thresh !== undefined ? thresh : o.highSpeedSteerThresh;
      const span = Math.max(0.05, o.highSpeedSteerTightenAt - th);
      const t = clamp((spd - th) / span, 0.0, 1.0);
      return o.highSpeedMaxLx - t * (o.highSpeedMaxLx - o.highSpeedMinLx);
    }

    let everInVeh = false;
    let lastInVehSec = 999.0;
    let crashLatchSec = 0.0;

    let everPositiveEgoSpeed = false;
    let egoStuckTimer = 0.0;
    let egoUnstuckLeftSec = 0.0;
    let egoUnstuckCooldownSec = 0.0;
    let egoUnstuckSteer = 0.45;
    let switchSeatProbeCooldownSec = 0.0;

    let prevU = null;
    let accumDt = 0.0;
    let vEma = [0.0, 0.0, 0.0];

    while (true) {
      const obs = ctx.obs || {};
      const ml = obs.mlAct || {};
      const liveOv = getLiveNodeParams("opt_a_driving_shield");
      const liveTakeoverActConf = liveNum(liveOv, "takeoverActConf", o.takeoverActConf);
      const liveTakeoverOodConf = liveNum(liveOv, "takeoverOodConf", o.takeoverOodConf);
      const liveEgoHighSpeedThresh = liveNum(
        liveOv,
        "egoHighSpeedThresh",
        cfg && cfg.egoHighSpeedThresh !== undefined ? Number(cfg.egoHighSpeedThresh) : o.highSpeedSteerThresh
      );
      const liveCorridorParams = {
        wRoad: liveNum(liveOv, "wRoad", o.wRoad),
        wNav: liveNum(liveOv, "wNav", o.wNav),
        wCenter: liveNum(liveOv, "wCenter", o.wCenter),
        wRoadNoNav: liveNum(liveOv, "wRoadNoNav", o.wRoadNoNav),
        wCenterNoNav: liveNum(liveOv, "wCenterNoNav", o.wCenterNoNav),
        corridorCruiseR2: liveNum(liveOv, "corridorCruiseR2", o.corridorCruiseR2),
        corridorSteerGain: liveNum(liveOv, "corridorSteerGain", o.corridorSteerGain),
        maxSteer: liveNum(liveOv, "maxSteer", o.maxSteer),
        minBinClearance: liveNum(liveOv, "minBinClearance", o.minBinClearance),
        hoodNearThresh: liveNum(liveOv, "hoodNearThresh", o.hoodNearThresh),
        egoHighSpeedThresh: liveEgoHighSpeedThresh,
      };

      const s1 = String(obs.s1 || "unknown");
      const dt = (Number(obs.dt) > 0 && Number(obs.dt) <= 0.5) ? Number(obs.dt) : (1.0 / 60.0);
      const motion = Number(obs.motion) || 0.0;
      const fdiff = Number(obs.rawFrameDiff) || 0.0;
      const ood = (obs.oodConf === undefined || obs.oodConf === null) ? 1.0 : Number(obs.oodConf);
      const actConf = (obs.actConf === undefined || obs.actConf === null) ? 1.0 : Number(obs.actConf);

      const hasEgoField = obs.egoSpeed !== undefined && obs.egoSpeed !== null && Number.isFinite(Number(obs.egoSpeed));
      const egoSpeed = hasEgoField ? Number(obs.egoSpeed) : 0.0;
      const isV33Model = String(obs.modelVersion || "").indexOf("V3.3") >= 0;
      if (hasEgoField && egoSpeed > 0.0) {
        everPositiveEgoSpeed = true;
      }
      const isV33Active = hasEgoField && (isV33Model || everPositiveEgoSpeed);

      const rawU = Array.isArray(obs.upperHoodLCR) && obs.upperHoodLCR.length >= 3
        ? obs.upperHoodLCR
        : [0.85, 0.85, 0.85];
      const uL = clamp(Number(rawU[0]), 0.0, 1.0);
      const uC = clamp(Number(rawU[1]), 0.0, 1.0);
      const uR = clamp(Number(rawU[2]), 0.0, 1.0);

      // 更新車內狀態與 3.5s 翻鏡寬限期
      if (s1 === "in_vehicle") {
        everInVeh = true;
        lastInVehSec = 0.0;
      } else if (everInVeh) {
        lastInVehSec += dt;
      }
      const inCrashGrace = everInVeh && lastInVehSec <= o.crashGraceSec;
      const driveGate = (s1 === "in_vehicle" || inCrashGrace) ? 1.0 : 0.0;

      if (egoUnstuckCooldownSec > 0.0) {
        egoUnstuckCooldownSec = Math.max(0.0, egoUnstuckCooldownSec - dt);
      }
      if (switchSeatProbeCooldownSec > 0.0) {
        switchSeatProbeCooldownSec = Math.max(0.0, switchSeatProbeCooldownSec - dt);
      }
      if (
        driveGate > 0.0 &&
        motion < 2.2 &&
        switchSeatProbeCooldownSec <= 0.0 &&
        typeof detectSwitchSeatPrompt === "function"
      ) {
        switchSeatProbeCooldownSec = 0.45;
        if (detectSwitchSeatPrompt(ctx, obs)) {
          yield* ctx.call("switch_seat", { skipInitialCheck: true });
          egoStuckTimer = 0.0;
          egoUnstuckLeftSec = 0.0;
          switchSeatProbeCooldownSec = 1.5;
          continue;
        }
      }

      // 依真實影格更新計算逼近速度（避免 60Hz tick 重複讀同一張 VisionV3 深度幀時速度歸零震盪）
      accumDt += dt;
      if (prevU === null) {
        prevU = [uL, uC, uR];
        accumDt = 0.0;
      } else {
        const uChanged = (Math.abs(uL - prevU[0]) + Math.abs(uC - prevU[1]) + Math.abs(uR - prevU[2])) > 1e-5;
        if (uChanged) {
          const dtEff = clamp(accumDt, 1.0 / 60.0, 0.5);
          const vL = Math.max(0.0, (prevU[0] - uL) / dtEff);
          const vC = Math.max(0.0, (prevU[1] - uC) / dtEff);
          const vR = Math.max(0.0, (prevU[2] - uR) / dtEff);
          vEma[0] = 0.55 * vL + 0.45 * vEma[0];
          vEma[1] = 0.55 * vC + 0.45 * vEma[1];
          vEma[2] = 0.55 * vR + 0.45 * vEma[2];
          prevU = [uL, uC, uR];
          accumDt = 0.0;
        } else if (accumDt > 0.25) {
          // 畫面長時間未變動（靜止或掉幀）時溫和衰減逼近速度
          vEma[0] *= 0.85;
          vEma[1] *= 0.85;
          vEma[2] *= 0.85;
        }
      }

      // 1-frame 撞擊切鏡鎖存
      if (driveGate > 0.0 && fdiff > o.crashDiffThresh) {
        crashLatchSec = o.crashCutLatchSec;
      } else if (crashLatchSec > 0.0) {
        crashLatchSec = Math.max(0.0, crashLatchSec - dt);
      }

      // Branch 1: 非駕駛（且不在 3.5s 翻鏡寬限期）→ 步行偵測到 △ 門提示直接鎖定 door_prompt_triangle，其餘嚴格依階段過濾
      if (driveGate <= 0.0) {
        crashLatchSec = 0.0;
        egoStuckTimer = 0.0;
        egoUnstuckLeftSec = 0.0;
        if ((s1 === "on_foot" || s1 === "unknown") && Number(obs.qteCls) === 1) {
          yield {
            lx: 0,
            ly: 0,
            rx: 0,
            ry: 0,
            r2: 0,
            l2: 0,
            buttons: ["triangle"],
            stage: "door_prompt_triangle",
            tag: "opt_a_door_prompt_triangle",
          };
          continue;
        }
        const passStage = s1 === "menu" ? "sell_car_menu" : "on_foot";
        yield copyML(ml, { stage: passStage, tag: "opt_a_pass_" + s1 });
        continue;
      }

      function finalizeDriveAction(act, isEmergency) {
        act.stage = "driving";
        // Strict driving action space lock: preserve ONLY lx, r2, l2 (zero rx, ry, ly)
        act.rx = 0;
        act.ry = 0;
        act.ly = 0;
        if (o.blockExitTriangle) {
          if (Array.isArray(act.buttons) && act.buttons.indexOf("triangle") >= 0) {
            if (act.tag === "opt_a_drive_pass") {
              act.tag = "opt_a_block_bailout";
            }
          }
          act.buttons = [];
        } else {
          // Explicit ablation flag (blockExitTriangle: false) -> opt out of K6 mask for A/B testing
          act.allowUnmaskedNegSample = true;
        }
        if (!isEmergency && o.highSpeedSteerClamp && hasEgoField && egoSpeed > liveEgoHighSpeedThresh) {
          const lxCap = computeHighSpeedLxCap(egoSpeed, liveEgoHighSpeedThresh);
          if (Math.abs(act.lx) > lxCap) {
            act.lx = clamp(act.lx, -lxCap, lxCap);
            if (act.tag === "opt_a_drive_pass" || act.tag === "opt_a_block_bailout") {
              act.tag = "opt_a_highspeed_steer";
            }
          }
        }
        return act;
      }

      // 計算 Concept A 綜合風險（與離線 PoC 2 完全同式）
      const proxC = clamp((0.34 - uC) / 0.24, 0.0, 1.0);
      const proxSide = clamp((0.24 - Math.min(uL, uR)) / 0.18, 0.0, 1.0);
      const closeC = clamp(vEma[1] / 0.55, 0.0, 1.0);
      const closeSide = clamp(Math.max(vEma[0], vEma[2]) / 0.65, 0.0, 1.0);
      const oodS = clamp((0.55 - ood) / 0.35, 0.0, 1.0);
      const crashCutS = crashLatchSec > 0.0 ? 0.65 : 0.0;
      const optARisk = driveGate * clamp(
        0.85 * proxC + 0.50 * proxSide + 0.38 * closeC + 0.25 * closeSide + 0.45 * oodS + crashCutS,
        0.0,
        1.0
      );

      // 往較空曠一側微調轉向
      const lrDiff = uR - uL;
      const steerOpen = Math.abs(lrDiff) >= 0.04
        ? clamp(lrDiff * 1.8, -0.85, 0.85)
        : clamp(Number(ml.lx) || (uR >= uL ? 0.45 : -0.45), -0.85, 0.85);

      const shieldHit =
        (optARisk >= o.riskTrigger && (uC < o.closeCenterUC || Math.min(uL, uR) < o.closeSideU || crashLatchSec > 0.0)) ||
        uC < o.hardCenterUC;

      // Branch 2: Upper-Hood 防撞護盾 / 撞擊切鏡急停
      if (shieldHit) {
        egoStuckTimer = 0.0;
        if (motion < o.pulloutMotionMax && crashLatchSec <= 0.0 && uC >= 0.12) {
          yield finalizeDriveAction(copyML(ml, {
            lx: steerOpen,
            r2: clamp(Math.max(Number(ml.r2) || 0.0, o.pulloutR2Min), o.pulloutR2Min, o.pulloutR2Max),
            l2: 0.0,
            tag: "opt_a_pullout_creep",
          }), true);
        } else {
          yield finalizeDriveAction(copyML(ml, {
            lx: steerOpen,
            r2: 0.0,
            l2: Math.max(Number(ml.l2) || 0.0, o.brakeL2Min),
            tag: crashLatchSec > 0.0 ? "opt_a_crash_cut_brake" : "opt_a_upper_hood_brake",
          }), true);
        }
        continue;
      }

      // 若 Slot 1 K3 標記引擎未發動（原地空催 8s），不強加巡航油門或倒車脫困
      if (ctx.flags && ctx.flags.k3NeedsHotwire && !obs.engineRunning) {
        egoStuckTimer = 0.0;
        egoUnstuckLeftSec = 0.0;
        yield finalizeDriveAction(copyML(ml, { tag: "opt_a_k3_engine_off" }), false);
        continue;
      }

      // Branch 2.2: V3.3 egoSpeed 持續倒車脫困執行中（1.6s reverse+steer, 1.2s cooldown）
      if (egoUnstuckLeftSec > 0.0) {
        if (s1 !== "in_vehicle") {
          egoUnstuckLeftSec = 0.0;
          egoStuckTimer = 0.0;
        } else {
          egoUnstuckLeftSec -= dt;
          if (egoUnstuckLeftSec <= 0.0) {
            egoUnstuckLeftSec = 0.0;
            egoUnstuckCooldownSec = o.egoUnstuckCooldownSec;
          }
          yield finalizeDriveAction(copyML(ml, {
            lx: egoUnstuckSteer,
            r2: 0.0,
            l2: 0.85,
            tag: "opt_a_ego_stuck_rev",
          }), true);
          continue;
        }
      }

      // Branch 2.3: V3.3 egoSpeed 精準卡死偵測（R2 > 0.5 && (egoSpeed < 0.05 || (egoSpeed < 0.24 && motion < 1.8)) 持續 >= 2.0s）
      const mlR2 = Number(ml.r2) || 0.0;
      const mlL2 = Number(ml.l2) || 0.0;
      const mlLX = Number(ml.lx) || 0.0;
      const forceCorridorSF = Boolean(ctx.flags && ctx.flags.forceCorridorSF);
      const fullCorridorSF = liveTakeoverActConf >= 1.01;
      const corridorTakeoverDisabled = liveTakeoverActConf <= 0.0 && liveTakeoverOodConf <= 0.0;
      const lowConfCorridorSF =
        !corridorTakeoverDisabled &&
        (actConf < liveTakeoverActConf || ood < liveTakeoverOodConf);
      const willCorridorTakeover = forceCorridorSF || fullCorridorSF || lowConfCorridorSF;
      const effR2ForStuck = willCorridorTakeover ? Math.max(mlR2, liveCorridorParams.corridorCruiseR2) : mlR2;
      const isEgoSpeedStalled =
        egoSpeed < o.egoStuckSpeedThresh ||
        (egoSpeed < o.egoStuckSpeedMax && motion < o.egoStuckMotionMax);
      if (
        o.egoStuckRecovery &&
        s1 === "in_vehicle" &&
        isV33Active &&
        egoUnstuckCooldownSec <= 0.0 &&
        effR2ForStuck > o.egoStuckR2Thresh &&
        mlL2 < 0.2 &&
        isEgoSpeedStalled
      ) {
        egoStuckTimer += dt;
        if (egoStuckTimer >= o.egoStuckSec) {
          egoStuckTimer = 0.0;
          egoUnstuckSteer = steerOpen;
          egoUnstuckLeftSec = Math.max(0.0, o.egoUnstuckSec - dt);
          if (egoUnstuckLeftSec <= 0.0) {
            egoUnstuckCooldownSec = o.egoUnstuckCooldownSec;
          }
          yield finalizeDriveAction(copyML(ml, {
            lx: egoUnstuckSteer,
            r2: 0.0,
            l2: 0.85,
            tag: "opt_a_ego_stuck_rev",
          }), true);
          continue;
        }
      } else {
        egoStuckTimer = 0.0;
      }

      // Branch 2.4: 3-in-1 Corridor Driving SF（低信心 / 100% SF 接管 / 自訂條件強制接管；保留上方緊急防撞與卡死倒車）
      if (willCorridorTakeover) {
        const corridorAct = computeCorridorDriveAction(
          obs,
          uL,
          uC,
          uR,
          liveCorridorParams,
          egoSpeed,
          hasEgoField,
          computeHighSpeedLxCap
        );
        yield finalizeDriveAction(corridorAct, false);
        continue;
      }

      // Branch 2.5: 側邊預警推離（還沒撞到前，單側 < 0.32 且對側空曠 >= 0.55 → 溫和拉離護欄/路標並控速）
      if (
        s1 === "in_vehicle" &&
        uC >= 0.34 &&
        ((uL < o.sideKeepoutU && uR >= 0.55) || (uR < o.sideKeepoutU && uL >= 0.55))
      ) {
        const pushDir = (uL < uR) ? 1.0 : -1.0;
        const nudgedLX = clamp(mlLX * 0.4 + pushDir * 0.55, -0.80, 0.80);
        yield finalizeDriveAction(copyML(ml, {
          lx: nudgedLX,
          r2: Math.min(mlR2, 0.52),
          tag: "opt_a_side_keepout",
        }), false);
        continue;
      }

      // Branch 2.8: 空曠路段低速誤觸 CORRIDOR_CRASH_REVERSE → 攔截原地來回倒車，改為平順前進
      const mlTag = String(ml.tag || "");
      if (
        s1 === "in_vehicle" &&
        mlTag === "CORRIDOR_CRASH_REVERSE" &&
        Math.min(uL, uC, uR) >= 0.68 &&
        optARisk < 0.25 &&
        motion < 4.0
      ) {
        yield finalizeDriveAction(copyML(ml, {
          lx: clamp(lrDiff * 1.2, -0.35, 0.35),
          r2: 0.55,
          l2: 0.0,
          tag: "opt_a_drop_false_reverse",
        }), false);
        continue;
      }

      // Branch 3: 空路假煞車 L2=93% 攔截（僅在車內、直路與兩側皆空曠、低風險時介入）
      if (
        s1 === "in_vehicle" &&
        uC >= o.openRoadUC &&
        Math.min(uL, uR) >= o.openRoadSideU &&
        optARisk < o.openRoadMaxRisk &&
        Math.abs(mlLX) < o.straightSteerMax &&
        mlL2 > o.phantomL2Min
      ) {
        yield finalizeDriveAction(copyML(ml, {
          l2: 0.0,
          r2: Math.max(mlR2, o.cruiseRestoreR2),
          tag: "opt_a_drop_phantom_l2",
        }), false);
        continue;
      }

      // Branch 4: 正常行駛原樣透傳（低信心接管已由上方 Branch 2.4 3-in-1 Corridor SF 處理；若 takeover<=0 則純神經網路+護盾）
      yield finalizeDriveAction(copyML(ml, { tag: "opt_a_drive_pass" }), false);
    }
  }

  if (typeof registerSkill === "function") {
    registerSkill("opt_a_driving_shield", opt_a_driving_shield);
  }
})();
