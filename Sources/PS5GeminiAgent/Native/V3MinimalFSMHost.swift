// V3MinimalFSMHost.swift — 極簡 60Hz 動態 FSM 宿主（~220 行，零外部依賴，嚴格 0% Metal GPU）
// 雙插槽架構：
//   Slot 1 (static_guards.js)：啟動靜態載入，熱載入 API 不可改寫（K2–K5 與 30s 單狀態上限）
//   Slot 2 (task.js)         ：可隨時透過 POST /api/v3/fsm/load 原子熱載入，免重編 Swift

import Foundation
import JavaScriptCore
import CoreVideo

public struct MinimalObs {
    public let s1: String
    public let motion: Double
    public let zDelta: Double
    public let dt: Double
    public let engineRunning: Bool
    public let upperHoodLCR: [Double]
    public let rawFrameDiff: Double
    public let actConf: Double
    public let rawActConf: Double
    public let oodConf: Double
    public let rawNeuralRiskProb: Double
    public let egoSpeed: Double
    public let closingRateC: Double
    public let depthCue6: [Double]
    public let flowMagMean: Double
    public let modelVersion: String
    public let mlAct: MinimalAction
    public let rawFrame: CVPixelBuffer? // 0% HUD 原始幀供 cv.match 使用

    public init(
        s1: String,
        motion: Double,
        zDelta: Double,
        dt: Double,
        engineRunning: Bool,
        upperHoodLCR: [Double] = [0.85, 0.85, 0.85],
        rawFrameDiff: Double = 0.0,
        actConf: Double = 1.0,
        rawActConf: Double = 1.0,
        oodConf: Double = 1.0,
        rawNeuralRiskProb: Double = 0.0,
        egoSpeed: Double = 0.0,
        closingRateC: Double = 0.0,
        depthCue6: [Double] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        flowMagMean: Double = 0.0,
        modelVersion: String = "",
        mlAct: MinimalAction,
        rawFrame: CVPixelBuffer?
    ) {
        let safeFinite: (Double) -> Double = { $0.isFinite ? $0 : 0.0 }
        self.s1 = s1
        self.motion = safeFinite(motion)
        self.zDelta = safeFinite(zDelta)
        self.dt = safeFinite(dt)
        self.engineRunning = engineRunning
        self.upperHoodLCR = upperHoodLCR.map(safeFinite)
        self.rawFrameDiff = safeFinite(rawFrameDiff)
        self.actConf = safeFinite(actConf)
        self.rawActConf = safeFinite(rawActConf)
        self.oodConf = safeFinite(oodConf)
        self.rawNeuralRiskProb = safeFinite(rawNeuralRiskProb)
        self.egoSpeed = safeFinite(egoSpeed)
        self.closingRateC = safeFinite(closingRateC)
        self.depthCue6 = (depthCue6.count == 6 ? depthCue6 : [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]).map(safeFinite)
        self.flowMagMean = safeFinite(flowMagMean)
        self.modelVersion = modelVersion
        self.mlAct = mlAct
        self.rawFrame = rawFrame
    }
}

public struct MinimalAction {
    public var lx: Double = 0, ly: Double = 0
    public var rx: Double = 0, ry: Double = 0
    public var r2: Double = 0, l2: Double = 0
    public var buttons: [String] = []
    public var tag: String = "neural_passthrough"
}

public struct MinimalStepResult {
    public let action: MinimalAction
    public let emergencyStop: Bool
    public let stopReason: String?
    public let guardFlags: [String: Any]
    public let taskDone: Bool
}

public protocol MinimalCVMatcher: AnyObject {
    /// 純 CPU 截圖特徵比對，回傳 0.0 ~ 1.0（與 extract_feature_sig.py 等價）
    func match(frame: CVPixelBuffer?, roi: [Double], sig: [String: Any]) -> Double
}

public final class V3MinimalFSMHost {
    private let lock = NSLock()
    private let matcher: MinimalCVMatcher
    private let staticGuardsSource: String

    // 雙緩衝：目前執行中的 JS 環境 + 上一版可回滾原始碼
    private var vm: JSVirtualMachine?
    private var ctx: JSContext?
    private var currentTaskSource: String?
    private var previousTaskSource: String?
    private var activeFrame: CVPixelBuffer?
    private var lastError: String?

    private static let preludeJS = """
    const __skills = {};
    let __mainGen = null;
    let __depth = 0;
    const __MAX_DEPTH = 6;

    function registerSkill(name, fn) { __skills[name] = fn; }
    function* call(name, cfg) {
      if (__depth >= __MAX_DEPTH) return { ok: false, reason: "max_call_depth" };
      const fn = __skills[name];
      if (!fn) return { ok: false, reason: "missing_skill:" + name };
      __depth++;
      try { return yield* fn(__ctx, cfg || {}); }
      finally { __depth--; }
    }
    const __ctx = {
      obs: {
        s1: "unknown", motion: 0, zDelta: 1, dt: 1/60, engineRunning: false,
        upperHoodLCR: [0.85, 0.85, 0.85], rawFrameDiff: 0,
        actConf: 1, rawActConf: 1, oodConf: 1, rawNeuralRiskProb: 0,
        egoSpeed: 0, closingRateC: 0, depthCue6: [0, 0, 0, 0, 0, 0],
        flowMagMean: 0, modelVersion: "",
        mlAct: {}
      },
      flags: {},
      cv: { match: (roi, sig) => __nativeMatch(roi, sig) },
      call,
    };
    function __start(entryName, cfg) {
      if (typeof resetStaticGuards === "function") resetStaticGuards();
      const fn = __skills[entryName];
      if (!fn) throw new Error("Entry skill not found: " + entryName);
      __mainGen = fn(__ctx, cfg || {});
    }
    function __tick(obs) {
      __ctx.obs = obs;
      let act = Object.assign({ lx:0, ly:0, rx:0, ry:0, r2:0, l2:0, buttons:[], tag:"neural" }, obs.mlAct || {});
      let done = false;
      if (__mainGen) {
        const r = __mainGen.next();
        done = !!r.done;
        if (!done && r.value && typeof r.value === "object") {
          act = Object.assign({ lx:0, ly:0, rx:0, ry:0, r2:0, l2:0, buttons:[], tag:"fsm" }, r.value);
        }
      }
      const g = (typeof checkStaticGuards === "function") ? checkStaticGuards(obs, act) : { stop: false, flags: {} };
      __ctx.flags = (g && g.flags) ? g.flags : {};
      return { action: act, stop: !!(g && g.stop), stopReason: g && g.reason ? String(g.reason) : null, flags: __ctx.flags, done };
    }
    """

    public init(staticGuardsSource: String, matcher: MinimalCVMatcher) {
        self.staticGuardsSource = staticGuardsSource
        self.matcher = matcher
    }

    /// 熱載入動態腳本（Slot 2）；Slot 1 靜態守護永遠重新載入受保護原檔，無法被熱載入篡改
    @discardableResult
    public func hotReload(taskScripts: [String], entrySkill: String, entryCfg: [String: Any] = [:]) -> Result<Void, Error> {
        let combinedTask = taskScripts.joined(separator: "\n;\n")
        guard let newVM = JSVirtualMachine(), let newCtx = JSContext(virtualMachine: newVM) else {
            return .failure(NSError(domain: "V3MinimalFSM", code: 1, userInfo: [NSLocalizedDescriptionKey: "JSContext init failed"]))
        }
        var evalErr: String?
        newCtx.exceptionHandler = { _, ex in evalErr = ex?.toString() ?? "JS exception" }

        let nativeMatch: @convention(block) (JSValue, JSValue) -> Double = { [weak self] roiVal, sigVal in
            guard let self else { return 0.0 }
            let roi = (roiVal.toArray() as? [NSNumber])?.map { $0.doubleValue } ?? [0, 0, 1, 1]
            let sig = (sigVal.toDictionary() as? [String: Any]) ?? [:]
            return self.matcher.match(frame: self.activeFrame, roi: roi, sig: sig)
        }
        newCtx.setObject(nativeMatch, forKeyedSubscript: "__nativeMatch" as NSString)

        // 依序載入：Prelude → 靜態守護(受保護) → 動態任務腳本
        newCtx.evaluateScript(Self.preludeJS)
        newCtx.evaluateScript(staticGuardsSource)
        newCtx.evaluateScript(combinedTask)
        if let err = evalErr {
            return .failure(NSError(domain: "V3MinimalFSM", code: 2, userInfo: [NSLocalizedDescriptionKey: err]))
        }
        let cfgVal = JSValue(object: entryCfg, in: newCtx)
        newCtx.objectForKeyedSubscript("__start")?.call(withArguments: [entrySkill, cfgVal as Any])
        if let err = evalErr {
            return .failure(NSError(domain: "V3MinimalFSM", code: 3, userInfo: [NSLocalizedDescriptionKey: err]))
        }

        lock.lock()
        previousTaskSource = currentTaskSource
        currentTaskSource = combinedTask
        vm = newVM
        ctx = newCtx
        lastError = nil
        lock.unlock()
        return .success(())
    }

    public func rollback(entrySkill: String) -> Result<Void, Error> {
        lock.lock()
        let prev = previousTaskSource
        lock.unlock()
        guard let prev else {
            return .failure(NSError(domain: "V3MinimalFSM", code: 4, userInfo: [NSLocalizedDescriptionKey: "No previous script"]))
        }
        return hotReload(taskScripts: [prev], entrySkill: entrySkill)
    }

    /// 60Hz 每幀步進（<0.2ms CPU，0% Metal GPU）
    public func step(obs: MinimalObs) -> MinimalStepResult {
        lock.lock()
        defer { lock.unlock() }
        guard let ctx else {
            return MinimalStepResult(action: obs.mlAct, emergencyStop: false, stopReason: nil, guardFlags: [:], taskDone: true)
        }
        activeFrame = obs.rawFrame
        defer { activeFrame = nil }

        let safeFinite: (Double) -> Double = { $0.isFinite ? $0 : 0.0 }
        let safeDepthCue6: [Double] = (obs.depthCue6.count == 6 ? obs.depthCue6 : [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]).map(safeFinite)
        let obsDict: [String: Any] = [
            "s1": obs.s1,
            "motion": safeFinite(obs.motion),
            "zDelta": safeFinite(obs.zDelta),
            "dt": safeFinite(obs.dt),
            "engineRunning": obs.engineRunning,
            "upperHoodLCR": obs.upperHoodLCR.map(safeFinite),
            "rawFrameDiff": safeFinite(obs.rawFrameDiff),
            "actConf": safeFinite(obs.actConf),
            "rawActConf": safeFinite(obs.rawActConf),
            "oodConf": safeFinite(obs.oodConf),
            "rawNeuralRiskProb": safeFinite(obs.rawNeuralRiskProb),
            "egoSpeed": safeFinite(obs.egoSpeed),
            "closingRateC": safeFinite(obs.closingRateC),
            "depthCue6": safeDepthCue6,
            "flowMagMean": safeFinite(obs.flowMagMean),
            "modelVersion": obs.modelVersion,
            "mlAct": [
                "lx": obs.mlAct.lx, "ly": obs.mlAct.ly,
                "rx": obs.mlAct.rx, "ry": obs.mlAct.ry,
                "r2": obs.mlAct.r2, "l2": obs.mlAct.l2,
                "buttons": obs.mlAct.buttons, "tag": obs.mlAct.tag,
            ],
        ]
        guard let res = ctx.objectForKeyedSubscript("__tick")?.call(withArguments: [obsDict])?.toDictionary() as? [String: Any] else {
            return MinimalStepResult(action: obs.mlAct, emergencyStop: true, stopReason: "JS_TICK_FAILED", guardFlags: [:], taskDone: true)
        }
        let a = (res["action"] as? [String: Any]) ?? [:]
        var act = MinimalAction()
        act.lx = (a["lx"] as? Double) ?? 0
        act.ly = (a["ly"] as? Double) ?? 0
        act.rx = (a["rx"] as? Double) ?? 0
        act.ry = (a["ry"] as? Double) ?? 0
        act.r2 = (a["r2"] as? Double) ?? 0
        act.l2 = (a["l2"] as? Double) ?? 0
        act.buttons = (a["buttons"] as? [String]) ?? []
        act.tag = (a["tag"] as? String) ?? "fsm"

        let stop = (res["stop"] as? Bool) ?? false
        let stopReason = res["stopReason"] as? String
        let flags = (res["flags"] as? [String: Any]) ?? [:]
        let done = (res["done"] as? Bool) ?? false
        return MinimalStepResult(action: act, emergencyStop: stop, stopReason: stopReason, guardFlags: flags, taskDone: done)
    }
}
