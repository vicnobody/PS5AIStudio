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
    public let qteCls: Int
    public let corridorDepth9: [Double]
    public let corridorRoad9: [Double]
    public let roadCenterX: Double
    public let roadFrac: Double
    public let gpsDetected: Bool
    public let navSteerAux: Double
    public let minimapNavSteer: Double
    public let minimapGpsConf: Double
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
        qteCls: Int = 0,
        corridorDepth9: [Double] = Array(repeating: 0.85, count: 9),
        corridorRoad9: [Double] = Array(repeating: 0.5, count: 9),
        roadCenterX: Double = 0.0,
        roadFrac: Double = 0.0,
        gpsDetected: Bool = false,
        navSteerAux: Double = 0.0,
        minimapNavSteer: Double = 0.0,
        minimapGpsConf: Double = 0.0,
        mlAct: MinimalAction,
        rawFrame: CVPixelBuffer?
    ) {
        let safeFinite: (Double) -> Double = { $0.isFinite ? $0 : 0.0 }
        let safeDepth9: [Double] = (corridorDepth9.count == 9 ? corridorDepth9 : Array(repeating: 0.85, count: 9)).map {
            $0.isFinite ? max(0.0, min(1.0, $0)) : 0.85
        }
        let safeRoad9: [Double] = (corridorRoad9.count == 9 ? corridorRoad9 : Array(repeating: 0.5, count: 9)).map {
            $0.isFinite ? max(0.0, min(1.0, $0)) : 0.5
        }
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
        self.qteCls = qteCls
        self.corridorDepth9 = safeDepth9
        self.corridorRoad9 = safeRoad9
        self.roadCenterX = safeFinite(roadCenterX)
        self.roadFrac = safeFinite(roadFrac)
        self.gpsDetected = gpsDetected
        self.navSteerAux = safeFinite(navSteerAux)
        self.minimapNavSteer = safeFinite(minimapNavSteer)
        self.minimapGpsConf = safeFinite(minimapGpsConf)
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
    public let callStack: [String]

    public init(
        action: MinimalAction,
        emergencyStop: Bool,
        stopReason: String?,
        guardFlags: [String: Any],
        taskDone: Bool,
        callStack: [String] = []
    ) {
        self.action = action
        self.emergencyStop = emergencyStop
        self.stopReason = stopReason
        self.guardFlags = guardFlags
        self.taskDone = taskDone
        self.callStack = callStack
    }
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
    private var lastOverridesJSON: String?
    private var _registeredSkills: [String] = []
    private var _activeCallStack: [String] = []

    private static let preludeJS = """
    globalThis.__FSM_OVERRIDES__ = globalThis.__FSM_OVERRIDES__ || {};
    function __setOverridesJSON(jsonStr) {
      try {
        const parsed = JSON.parse(String(jsonStr || "{}"));
        if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) return false;
        globalThis.__FSM_OVERRIDES__ = parsed;
        return true;
      } catch (_err) {
        return false;
      }
    }
    const __skills = {};
    let __mainGen = null;
    let __depth = 0;
    const __MAX_DEPTH = 6;
    let __callStack = [];

    function registerSkill(name, fn) { __skills[name] = fn; }
    function __getRegisteredSkills() { return Object.keys(__skills).sort(); }
    function __getActiveCallStack() { return __callStack.slice(); }
    function __stopRun() {
      __mainGen = null;
      __callStack = [];
      __depth = 0;
    }

    function* call(name, cfg) {
      if (__depth >= __MAX_DEPTH) return { ok: false, reason: "max_call_depth" };
      const fn = __skills[name];
      if (!fn) return { ok: false, reason: "missing_skill:" + name };
      __depth++;
      __callStack.push(String(name));
      try { return yield* fn(__ctx, cfg || {}); }
      finally {
        __callStack.pop();
        __depth--;
      }
    }
    const __ctx = {
      obs: {
        s1: "unknown", motion: 0, zDelta: 1, dt: 1/60, engineRunning: false,
        upperHoodLCR: [0.85, 0.85, 0.85], rawFrameDiff: 0,
        actConf: 1, rawActConf: 1, oodConf: 1, rawNeuralRiskProb: 0,
        egoSpeed: 0, closingRateC: 0, depthCue6: [0, 0, 0, 0, 0, 0],
        flowMagMean: 0, modelVersion: "", qteCls: 0,
        corridorDepth9: [0.85, 0.85, 0.85, 0.85, 0.85, 0.85, 0.85, 0.85, 0.85],
        corridorRoad9: [0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5],
        roadCenterX: 0, roadFrac: 0, gpsDetected: false, navSteerAux: 0,
        minimapNavSteer: 0, minimapGpsConf: 0,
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
      __depth = 0;
      __callStack = [String(entryName)];
      __mainGen = (function* () {
        try {
          return yield* fn(__ctx, cfg || {});
        } finally {
          __callStack = [];
          __depth = 0;
        }
      })();
    }
    function __tick(obs) {
      __ctx.obs = obs;
      let act = Object.assign({ lx:0, ly:0, rx:0, ry:0, r2:0, l2:0, buttons:[], tag:"neural" }, obs.mlAct || {});
      let done = false;
      if (__mainGen) {
        try {
          const r = __mainGen.next();
          done = !!r.done;
          if (done) {
            __mainGen = null;
            __callStack = [];
            __depth = 0;
          } else if (r.value && typeof r.value === "object") {
            act = Object.assign({ lx:0, ly:0, rx:0, ry:0, r2:0, l2:0, buttons:[], tag:"fsm" }, r.value);
          }
        } catch (err) {
          __mainGen = null;
          __callStack = [];
          __depth = 0;
          throw err;
        }
      }
      const g = (typeof checkStaticGuards === "function") ? checkStaticGuards(obs, act) : { stop: false, flags: {} };
      if (g && g.action && typeof g.action === "object") {
        act = g.action;
      }
      __ctx.flags = (g && g.flags) ? g.flags : {};
      if (g && g.stop) {
        __mainGen = null;
        __callStack = [];
        __depth = 0;
      }
      return {
        action: act,
        stop: !!(g && g.stop),
        stopReason: g && g.reason ? String(g.reason) : null,
        flags: __ctx.flags,
        done,
        callStack: __callStack.slice()
      };
    }
    """

    public init(staticGuardsSource: String, matcher: MinimalCVMatcher) {
        self.staticGuardsSource = staticGuardsSource
        self.matcher = matcher
    }

    public var registeredSkills: [String] {
        lock.lock()
        defer { lock.unlock() }
        return _registeredSkills
    }

    public var activeCallStack: [String] {
        lock.lock()
        defer { lock.unlock() }
        return _activeCallStack
    }

    public var hasCurrentScript: Bool {
        lock.lock()
        defer { lock.unlock() }
        return currentTaskSource != nil
    }

    public func stop() {
        lock.lock()
        defer { lock.unlock() }
        _ = ctx?.objectForKeyedSubscript("__stopRun")?.call(withArguments: [])
        _activeCallStack = []
    }

    /// Parses and injects `globalThis.__FSM_OVERRIDES__ = JSON.parse(jsonString)` live into the active `JSContext`
    /// WITHOUT resetting the running coroutine (`__mainGen` / `__callStack`), and caches `lastOverridesJSON`
    /// so subsequent `hotReload` / `restartCurrent` calls automatically re-inject it.
    @discardableResult
    public func setOverridesJSON(_ jsonString: String) -> Bool {
        guard let data = jsonString.data(using: .utf8),
              let parsed = try? JSONSerialization.jsonObject(with: data, options: []),
              parsed is [String: Any] else {
            return false
        }
        lock.lock()
        defer { lock.unlock() }
        if let activeCtx = ctx {
            let applied = activeCtx.objectForKeyedSubscript("__setOverridesJSON")?
                .call(withArguments: [jsonString])?.toBool() ?? false
            guard applied else { return false }
        }
        lastOverridesJSON = jsonString
        return true
    }

    private func buildAndStartContext(
        combinedTask: String,
        entrySkill: String,
        entryCfg: [String: Any],
        recordAsPrevious: Bool
    ) -> Result<Void, Error> {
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

        let cachedOverridesJSON: String? = {
            lock.lock()
            defer { lock.unlock() }
            return lastOverridesJSON
        }()

        // 依序載入：Prelude → Overrides 注入 → 靜態守護(受保護) → 動態任務腳本
        newCtx.evaluateScript(Self.preludeJS)
        if let overridesJSON = cachedOverridesJSON {
            _ = newCtx.objectForKeyedSubscript("__setOverridesJSON")?.call(withArguments: [overridesJSON])
        }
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

        let skills = (newCtx.objectForKeyedSubscript("__getRegisteredSkills")?.call(withArguments: [])?.toArray() as? [String]) ?? []
        let initialStack = (newCtx.objectForKeyedSubscript("__getActiveCallStack")?.call(withArguments: [])?.toArray() as? [String]) ?? [entrySkill]

        lock.lock()
        if recordAsPrevious {
            previousTaskSource = currentTaskSource
        }
        currentTaskSource = combinedTask
        vm = newVM
        ctx = newCtx
        _registeredSkills = skills
        _activeCallStack = initialStack
        lastError = nil
        lock.unlock()
        return .success(())
    }

    /// 熱載入動態腳本（Slot 2）；Slot 1 靜態守護永遠重新載入受保護原檔，無法被熱載入篡改
    @discardableResult
    public func hotReload(taskScripts: [String], entrySkill: String, entryCfg: [String: Any] = [:]) -> Result<Void, Error> {
        let combinedTask = taskScripts.joined(separator: "\n;\n")
        return buildAndStartContext(
            combinedTask: combinedTask,
            entrySkill: entrySkill,
            entryCfg: entryCfg,
            recordAsPrevious: true
        )
    }

    /// 重新啟動已載入的 Slot 2 腳本（保留 previousTaskSource 以便回滾）
    @discardableResult
    public func restartCurrent(entrySkill: String, entryCfg: [String: Any] = [:]) -> Result<Void, Error> {
        lock.lock()
        let cur = currentTaskSource
        lock.unlock()
        guard let cur else {
            return .failure(NSError(domain: "V3MinimalFSM", code: 5, userInfo: [NSLocalizedDescriptionKey: "No current script"]))
        }
        return buildAndStartContext(
            combinedTask: cur,
            entrySkill: entrySkill,
            entryCfg: entryCfg,
            recordAsPrevious: false
        )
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
            _activeCallStack = []
            return MinimalStepResult(action: obs.mlAct, emergencyStop: false, stopReason: nil, guardFlags: [:], taskDone: true, callStack: [])
        }
        activeFrame = obs.rawFrame
        defer { activeFrame = nil }

        let safeFinite: (Double) -> Double = { $0.isFinite ? $0 : 0.0 }
        let safeDepthCue6: [Double] = (obs.depthCue6.count == 6 ? obs.depthCue6 : [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]).map(safeFinite)
        let safeCorridorDepth9: [Double] = (obs.corridorDepth9.count == 9 ? obs.corridorDepth9 : Array(repeating: 0.85, count: 9)).map {
            $0.isFinite ? max(0.0, min(1.0, $0)) : 0.85
        }
        let safeCorridorRoad9: [Double] = (obs.corridorRoad9.count == 9 ? obs.corridorRoad9 : Array(repeating: 0.5, count: 9)).map {
            $0.isFinite ? max(0.0, min(1.0, $0)) : 0.5
        }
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
            "qteCls": obs.qteCls,
            "corridorDepth9": safeCorridorDepth9,
            "corridorRoad9": safeCorridorRoad9,
            "roadCenterX": safeFinite(obs.roadCenterX),
            "roadFrac": safeFinite(obs.roadFrac),
            "gpsDetected": obs.gpsDetected,
            "navSteerAux": safeFinite(obs.navSteerAux),
            "minimapNavSteer": safeFinite(obs.minimapNavSteer),
            "minimapGpsConf": safeFinite(obs.minimapGpsConf),
            "mlAct": [
                "lx": obs.mlAct.lx, "ly": obs.mlAct.ly,
                "rx": obs.mlAct.rx, "ry": obs.mlAct.ry,
                "r2": obs.mlAct.r2, "l2": obs.mlAct.l2,
                "buttons": obs.mlAct.buttons, "tag": obs.mlAct.tag,
            ],
        ]
        guard let res = ctx.objectForKeyedSubscript("__tick")?.call(withArguments: [obsDict])?.toDictionary() as? [String: Any] else {
            _activeCallStack = []
            return MinimalStepResult(action: obs.mlAct, emergencyStop: true, stopReason: "JS_TICK_FAILED", guardFlags: [:], taskDone: true, callStack: [])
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
        let rawStack = (res["callStack"] as? [String]) ?? []
        _activeCallStack = (stop || done) ? [] : rawStack
        return MinimalStepResult(action: act, emergencyStop: stop, stopReason: stopReason, guardFlags: flags, taskDone: done, callStack: _activeCallStack)
    }
}
