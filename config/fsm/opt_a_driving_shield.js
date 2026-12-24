// opt_a_driving_shield.js — 方案 A 熱插拔駕駛護盾（Minimal Core v0.1 Slot 2, 60Hz, 0% Metal GPU）
// 實作三組經離線 7 支影片 + 84K 公開測試集驗證的純感測防護策略：
//   1. Upper-Hood 3-Sector 防撞護盾（y∈[30%..55%] p85 + 逼近速度 + OOD + rawFrameDiff>35 撞擊切鏡鎖存）
//   2. 空路假煞車 L2=93% 攔截（空曠直路 uC>=0.55 & optARisk<0.30 時歸零中毒 L2 並恢復巡航 R2）
//   3. 校準信心度 / OOD 謹慎降速（採用 Concept C T_var=12.478 校準後 actConf 與 oodConf，忽略雜訊 neural risk）
//
// 設計紀律：
//   - 嚴格遵守 Slot 1 static_guards.js（固定離散 tag，不塞浮點數規避 K5 30s 守護）。
//   - 透傳時完整複製 obs.mlAct，不丟失任何類比軸或按鍵。
//   - 對 VisionV3 30Hz / 掉幀 2fps 採「真實影格更新累積 dt」計算逼近速度，避免 60Hz 重複幀差分震盪。

(function () {
  function clamp(v, lo, hi) {
    return v < lo ? lo : (v > hi ? hi : v);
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

      // 3. Calibrated Confidence / OOD Caution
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

    function computeHighSpeedLxCap(spd) {
      const span = Math.max(0.05, o.highSpeedSteerTightenAt - o.highSpeedSteerThresh);
      const t = clamp((spd - o.highSpeedSteerThresh) / span, 0.0, 1.0);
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

    let prevU = null;
    let accumDt = 0.0;
    let vEma = [0.0, 0.0, 0.0];

    while (true) {
      const obs = ctx.obs || {};
      const ml = obs.mlAct || {};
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

      // Branch 1: 非駕駛（且不在 3.5s 翻鏡寬限期）→ 原樣透傳
      if (driveGate <= 0.0) {
        crashLatchSec = 0.0;
        egoStuckTimer = 0.0;
        egoUnstuckLeftSec = 0.0;
        yield copyML(ml, { tag: "opt_a_pass_" + s1 });
        continue;
      }

      function finalizeDriveAction(act, isEmergency) {
        if (o.blockExitTriangle && Array.isArray(act.buttons) && act.buttons.indexOf("triangle") >= 0) {
          act.buttons = act.buttons.filter(function (b) { return b !== "triangle"; });
          if (act.tag === "opt_a_drive_pass") {
            act.tag = "opt_a_block_bailout";
          }
        }
        if (!isEmergency && o.highSpeedSteerClamp && hasEgoField && egoSpeed > o.highSpeedSteerThresh) {
          const lxCap = computeHighSpeedLxCap(egoSpeed);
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
      const isEgoSpeedStalled =
        egoSpeed < o.egoStuckSpeedThresh ||
        (egoSpeed < o.egoStuckSpeedMax && motion < o.egoStuckMotionMax);
      if (
        o.egoStuckRecovery &&
        s1 === "in_vehicle" &&
        isV33Active &&
        egoUnstuckCooldownSec <= 0.0 &&
        mlR2 > o.egoStuckR2Thresh &&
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

      // Branch 4: OOD / 校準信心度偏低 → 溫和降速（不誤煞停）
      if (ood < o.oodCautionThresh || (actConf < o.actConfCautionThresh && ood < 0.72)) {
        yield finalizeDriveAction(copyML(ml, {
          r2: mlR2 * o.oodThrottleScale,
          l2: uC >= o.openRoadUC ? Math.min(mlL2, 0.25) : mlL2,
          tag: "opt_a_ood_caution",
        }), false);
        continue;
      }

      // Branch 5: 正常行駛原樣透傳（自動經 finalizeDriveAction 處理高速轉向限幅與零 TriLeak）
      yield finalizeDriveAction(copyML(ml, { tag: "opt_a_drive_pass" }), false);
    }
  }

  if (typeof registerSkill === "function") {
    registerSkill("opt_a_driving_shield", opt_a_driving_shield);
  }
})();
