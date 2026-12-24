// static_guards.js — 啟動時靜態載入，熱載入 API 不可改寫（人機共議定版）
// 規則原則：沒有任何非移動狀態/動作該超過 30 秒；走路/開車/游泳只要有真實移動則豁免。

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

  const st = {
    k2Sec: 0,
    k3Sec: 0,
    k4StuckSec: 0,
    currentTag: "",
    tagDwellSec: 0,
    tagMovedSec: 0,
  };

  function resetStaticGuards() {
    st.k2Sec = 0;
    st.k3Sec = 0;
    st.k4StuckSec = 0;
    st.currentTag = "";
    st.tagDwellSec = 0;
    st.tagMovedSec = 0;
  }

  function checkStaticGuards(obs, action) {
    const dt = Number(obs.dt) > 0 ? Number(obs.dt) : 1 / 60;
    const motion = Number(obs.motion) || 0;
    const zDelta = obs.zDelta === undefined ? 1.0 : Number(obs.zDelta);
    const isMoving = motion >= CFG.moveMotionThresh;
    const tag = (action && action.tag) ? String(action.tag) : "neutral";
    const r2 = (action && Number(action.r2)) || 0;

    // K2: 連續零位移急停
    st.k2Sec = (!isMoving && zDelta < 0.015) ? (st.k2Sec + dt) : 0;
    if (st.k2Sec >= CFG.k2ZeroMotionStopSec) {
      return { stop: true, reason: "K2_ZERO_MOTION_STOP", flags: {} };
    }

    // K3: 車內全油門零速滿 8s → 設旗標提醒動態腳本需要點火
    const revvingZero = obs.s1 === "in_vehicle" && r2 > 0.5 && !isMoving && !obs.engineRunning;
    st.k3Sec = revvingZero ? (st.k3Sec + dt) : 0;
    const flags = { k3NeedsHotwire: st.k3Sec >= CFG.k3HotwireSec };

    // K4: 水中無有效游動滿 30s → 急停（真正在水中游動推進時不會誤殺）
    const stuckInWater = obs.s1 === "in_water" && !isMoving;
    st.k4StuckSec = stuckInWater ? (st.k4StuckSec + dt) : 0;
    if (st.k4StuckSec >= CFG.k4WaterStuckSec) {
      return { stop: true, reason: "K4_WATER_STUCK_30S", flags };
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
      const exemptByMovement = !!CFG.movingStates[obs.s1] && movedRatio >= CFG.minMovedRatioToExempt;
      if (!exemptByMovement) {
        return {
          stop: true,
          reason: "K5_STATE_OVER_30S:" + tag,
          flags,
        };
      }
    }

    return { stop: false, reason: null, flags };
  }

  globalThis.checkStaticGuards = checkStaticGuards;
  globalThis.resetStaticGuards = resetStaticGuards;
})();
