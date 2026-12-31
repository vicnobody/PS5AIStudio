// V3MinimalFSMController.swift — Thread-safe Minimal Core v0.1 runtime controller
// (Dual-Slot Static Guards + Hot-Reloadable SF Bundle + Live Call-Graph Telemetry)

import Foundation
import CoreVideo

public final class V3MinimalFSMController {
    private let lock = NSLock()
    public let matcher = V3MinimalCPUFeatureMatcher()

    private var host: V3MinimalFSMHost?
    private var staticGuardsPath: String = ""
    private var staticGuardsLoadedFromDisk: Bool = false
    private var _isActive: Bool = false
    private var _isDryRun: Bool = false
    private var _entrySkill: String = ""
    private var _entryCfg: [String: Any] = [:]
    private var _previousEntrySkill: String? = nil
    private var _previousEntryCfg: [String: Any] = [:]
    private var _hasPreviousScript: Bool = false
    private var _hasCurrentScript: Bool = false
    private var _loadedFromDefaultBundle: Bool = false
    private var _loadedFromManifest: Bool = false
    private var _loadedBundleFiles: [String] = []
    private var _stepCount: Int = 0
    private var _lastResult: MinimalStepResult? = nil
    private var _latestHFSM: V3HFSMState? = nil
    private var _lastError: String? = nil
    private var _lastLoadedAt: Double = 0
    private var _lastStepMs: Double = 0
    private var _lastStepAt: Double = 0
    private var _overridesDict: [String: Any] = [:]
    private var _overridesLoaded: Bool = false
    private var _overridesPath: String = ""
    private var _lastOverridesUpdatedAt: Double = 0

    /// Fallback dependency-ordered Slot 2 Skill FSM bundle in `<projectDir>/config/fsm/`
    /// when `fsm_bundle_manifest.json` is absent or invalid. Missing optional files are skipped gracefully.
    public static let defaultBundleFiles: [String] = [
        "rule_toggles.js",
        "bev_topo_planner.js",
        "bev_safety_cbf.js",
        "qte_lockpick.js",
        "qte_mash_square.js",
        "qte_prompt_guard.js",
        "qte_switch_seat.js",
        "menu_visual_atlas.js",
        "mouse_maze_escape.js",
        "skill_lock_and_approach.js",
        "skill_survival_sf.js",
        "steal_car.js",
        "unified_lattice_mpc.js",
        "v230_driving_supervisor.js",
        "opt_a_legacy_fallback.js",
        "opt_a_toggle_shield.js",
        "steal_and_sell_car.js",
        "active_spatial_explore.js"
    ]

    /// Resolves the ordered JS script filenames to load from `<projectDir>/config/fsm/fsm_bundle_manifest.json`
    /// (`scriptPaths` or `scripts`, or `hotReloadRequestBody.scriptPaths`), falling back to `defaultBundleFiles`
    /// if the manifest is missing, malformed, or empty. Rejects path-traversal entries (`..` or absolute paths).
    public static func resolveBundleScriptFiles(projectDir: URL) -> (files: [String], loadedFromManifest: Bool) {
        let manifestURL = projectDir
            .appendingPathComponent("config/fsm", isDirectory: true)
            .appendingPathComponent("fsm_bundle_manifest.json")
        guard FileManager.default.fileExists(atPath: manifestURL.path),
              let data = try? Data(contentsOf: manifestURL),
              let obj = try? JSONSerialization.jsonObject(with: data, options: []) as? [String: Any] else {
            return (Self.defaultBundleFiles, false)
        }
        let rawList: [Any]? = (obj["scriptPaths"] as? [Any])
            ?? (obj["scripts"] as? [Any])
            ?? ((obj["hotReloadRequestBody"] as? [String: Any])?["scriptPaths"] as? [Any])
            ?? ((obj["hotReloadRequestBody"] as? [String: Any])?["scripts"] as? [Any])
        guard let rawList else {
            return (Self.defaultBundleFiles, false)
        }
        var seen = Set<String>()
        var sanitized: [String] = []
        for item in rawList {
            guard let rawStr = item as? String else { continue }
            let trimmed = rawStr.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !trimmed.isEmpty,
                  !trimmed.hasPrefix("/"),
                  !trimmed.hasPrefix("~"),
                  !trimmed.contains("..") else {
                continue
            }
            if seen.insert(trimmed).inserted {
                sanitized.append(trimmed)
            }
        }
        if sanitized.isEmpty {
            return (Self.defaultBundleFiles, false)
        }
        return (sanitized, true)
    }

    /// Embedded read-only fallback copy of `config/fsm/static_guards.js` (K2–K5 + 30s single-state hard cap).
    private static let fallbackStaticGuardsJS = """
    (function () {
      const CFG = {
        k2ZeroMotionStopSec: 30.0,
        k3HotwireSec: 8.0,
        k4WaterStuckSec: 30.0,
        k5MaxSingleStateSec: 30.0,
        moveMotionThresh: 0.35,
        minMovedRatioToExempt: 0.08,
        movingStates: { on_foot: true, in_vehicle: true, in_water: true },
      };
      const st = { k2Sec: 0, k3Sec: 0, k4StuckSec: 0, currentTag: "", tagDwellSec: 0, tagMovedSec: 0 };
      function resetStaticGuards() {
        st.k2Sec = 0; st.k3Sec = 0; st.k4StuckSec = 0;
        st.currentTag = ""; st.tagDwellSec = 0; st.tagMovedSec = 0;
      }
      function checkStaticGuards(obs, action) {
        const dt = Number(obs.dt) > 0 ? Number(obs.dt) : 1 / 60;
        const motion = Number(obs.motion) || 0;
        const zDelta = obs.zDelta === undefined ? 1.0 : Number(obs.zDelta);
        const isMoving = motion >= CFG.moveMotionThresh;
        const tag = (action && action.tag) ? String(action.tag) : "neutral";
        const r2 = (action && Number(action.r2)) || 0;
        st.k2Sec = (!isMoving && zDelta < 0.015) ? (st.k2Sec + dt) : 0;
        if (st.k2Sec >= CFG.k2ZeroMotionStopSec) return { stop: true, reason: "K2_ZERO_MOTION_STOP", flags: {} };
        const revvingZero = obs.s1 === "in_vehicle" && r2 > 0.5 && !isMoving && !obs.engineRunning;
        st.k3Sec = revvingZero ? (st.k3Sec + dt) : 0;
        const flags = { k3NeedsHotwire: st.k3Sec >= CFG.k3HotwireSec };
        const stuckInWater = obs.s1 === "in_water" && !isMoving;
        st.k4StuckSec = stuckInWater ? (st.k4StuckSec + dt) : 0;
        if (st.k4StuckSec >= CFG.k4WaterStuckSec) return { stop: true, reason: "K4_WATER_STUCK_30S", flags };
        if (tag !== st.currentTag) { st.currentTag = tag; st.tagDwellSec = 0; st.tagMovedSec = 0; }
        st.tagDwellSec += dt;
        if (isMoving) st.tagMovedSec += dt;
        if (st.tagDwellSec >= CFG.k5MaxSingleStateSec) {
          const movedRatio = st.tagMovedSec / Math.max(st.tagDwellSec, 1e-6);
          const exemptByMovement = !!CFG.movingStates[obs.s1] && movedRatio >= CFG.minMovedRatioToExempt;
          if (!exemptByMovement) return { stop: true, reason: "K5_STATE_OVER_30S:" + tag, flags };
        }
        return { stop: false, reason: null, flags };
      }
      globalThis.checkStaticGuards = checkStaticGuards;
      globalThis.resetStaticGuards = resetStaticGuards;
    })();
    """

    public init() {}

    /// Initializes Slot 1 (`static_guards.js`) once at startup (immutable via hot-reload API)
    /// and auto-loads `config/fsm/fsm_node_overrides.json` if present on disk.
    public func ensureInitialized(projectDir: String) {
        let didInit: Bool = {
            lock.lock()
            defer { lock.unlock() }
            guard host == nil else { return false }

            let guardsURL = URL(fileURLWithPath: projectDir)
                .appendingPathComponent("config/fsm/static_guards.js")
            if let diskSource = try? String(contentsOf: guardsURL, encoding: .utf8), !diskSource.isEmpty {
                staticGuardsPath = guardsURL.path
                staticGuardsLoadedFromDisk = true
                host = V3MinimalFSMHost(staticGuardsSource: diskSource, matcher: matcher)
            } else {
                staticGuardsPath = "embedded_fallback"
                staticGuardsLoadedFromDisk = false
                host = V3MinimalFSMHost(staticGuardsSource: Self.fallbackStaticGuardsJS, matcher: matcher)
            }
            return true
        }()
        if didInit {
            autoLoadOverridesIfPresent(projectDir: URL(fileURLWithPath: projectDir), onlyIfNotLoaded: true)
        }
    }

    private static func overridesFileURL(projectDir: URL) -> URL {
        projectDir
            .appendingPathComponent("config/fsm", isDirectory: true)
            .appendingPathComponent("fsm_node_overrides.json")
    }

    /// Recursively checks that a JSON candidate contains only finite numbers and JSON-serializable containers.
    private static func containsNonFiniteNumber(_ value: Any) -> Bool {
        if let d = value as? Double { return !d.isFinite }
        if let f = value as? Float { return !f.isFinite }
        if let n = value as? NSNumber {
            if CFGetTypeID(n) == CFBooleanGetTypeID() { return false }
            return !n.doubleValue.isFinite
        }
        if let dict = value as? [String: Any] {
            for (_, v) in dict {
                if containsNonFiniteNumber(v) { return true }
            }
            return false
        }
        if let arr = value as? [Any] {
            for v in arr {
                if containsNonFiniteNumber(v) { return true }
            }
            return false
        }
        return false
    }

    /// Loads `<projectDir>/config/fsm/fsm_node_overrides.json` into memory & `host.setOverridesJSON(...)` when present.
    private func autoLoadOverridesIfPresent(projectDir: URL, onlyIfNotLoaded: Bool) {
        let fileURL = Self.overridesFileURL(projectDir: projectDir)
        let shouldRead: Bool = {
            lock.lock()
            defer { lock.unlock() }
            if onlyIfNotLoaded && _overridesLoaded {
                return false
            }
            if _overridesLoaded && !_overridesPath.isEmpty && _overridesPath != fileURL.path {
                return false
            }
            return true
        }()
        guard shouldRead,
              FileManager.default.fileExists(atPath: fileURL.path),
              let data = try? Data(contentsOf: fileURL),
              let parsed = try? JSONSerialization.jsonObject(with: data, options: []) as? [String: Any],
              let jsonStr = String(data: data, encoding: .utf8) else {
            return
        }
        let h: V3MinimalFSMHost? = {
            lock.lock()
            defer { lock.unlock() }
            _overridesDict = parsed
            _overridesLoaded = true
            _overridesPath = fileURL.path
            return host
        }()
        _ = h?.setOverridesJSON(jsonStr)
    }

    /// Returns the current overrides dictionary, loading `<projectDir>/config/fsm/fsm_node_overrides.json`
    /// from disk if not yet loaded.
    public func currentOverridesDictionary(projectDir: URL) -> [String: Any] {
        ensureInitialized(projectDir: projectDir.path)
        autoLoadOverridesIfPresent(projectDir: projectDir, onlyIfNotLoaded: true)
        lock.lock()
        defer { lock.unlock() }
        return _overridesDict
    }

    /// Convenience String-path overload for `currentOverridesDictionary(projectDir:)`.
    public func currentOverridesDictionary(projectDir: String) -> [String: Any] {
        currentOverridesDictionary(projectDir: URL(fileURLWithPath: projectDir))
    }

    /// Validates, persists pretty-printed JSON to `<projectDir>/config/fsm/fsm_node_overrides.json`,
    /// and immediately injects `globalThis.__FSM_OVERRIDES__` into the live `JSContext` without resetting the running skill.
    @discardableResult
    public func applyOverrides(
        _ overrides: [String: Any],
        projectDir: URL
    ) -> (ok: Bool, error: String?, overrides: [String: Any]) {
        guard !Self.containsNonFiniteNumber(overrides),
              JSONSerialization.isValidJSONObject(overrides) else {
            return (false, "Overrides dictionary is not valid JSON (contains non-serializable or non-finite values)", [:])
        }
        let jsonData: Data
        do {
            jsonData = try JSONSerialization.data(withJSONObject: overrides, options: [.prettyPrinted, .sortedKeys])
        } catch {
            return (false, "Failed to serialize overrides JSON: \(error.localizedDescription)", [:])
        }
        guard let jsonString = String(data: jsonData, encoding: .utf8) else {
            return (false, "Failed to UTF-8 encode overrides JSON", [:])
        }

        ensureInitialized(projectDir: projectDir.path)

        let fileURL = Self.overridesFileURL(projectDir: projectDir)
        let dirURL = fileURL.deletingLastPathComponent()
        do {
            try FileManager.default.createDirectory(at: dirURL, withIntermediateDirectories: true)
            try jsonData.write(to: fileURL, options: .atomic)
        } catch {
            return (false, "Failed to persist overrides to \(fileURL.path): \(error.localizedDescription)", [:])
        }

        let h: V3MinimalFSMHost? = {
            lock.lock()
            defer { lock.unlock() }
            return host
        }()
        if let h, !h.setOverridesJSON(jsonString) {
            return (false, "Failed to inject overrides into active JSContext", [:])
        }

        lock.lock()
        _overridesDict = overrides
        _overridesLoaded = true
        _overridesPath = fileURL.path
        _lastOverridesUpdatedAt = Date().timeIntervalSince1970
        lock.unlock()
        return (true, nil, overrides)
    }

    /// Convenience String-path overload for `applyOverrides(_:projectDir:)`.
    @discardableResult
    public func applyOverrides(
        _ overrides: [String: Any],
        projectDir: String
    ) -> (ok: Bool, error: String?, overrides: [String: Any]) {
        applyOverrides(overrides, projectDir: URL(fileURLWithPath: projectDir))
    }

    private static func isFullSFTakeoverFromOverrides(_ overrides: [String: Any]) -> Bool {
        guard let nodeParams = overrides["nodeParams"] as? [String: Any] else {
            // Default in JS driving shields is 100% SF (takeoverActConf=1.01, takeoverOodConf=1.01)
            return true
        }
        let drv = (nodeParams["opt_a_toggle_shield"] as? [String: Any])
            ?? (nodeParams["opt_a_driving_shield"] as? [String: Any])
        guard let drv else { return true }
        let actTh = (drv["takeoverActConf"] as? NSNumber)?.doubleValue ?? 1.01
        let oodTh = (drv["takeoverOodConf"] as? NSNumber)?.doubleValue ?? 1.01
        return actTh >= 1.005 || oodTh >= 1.005
    }

    /// True when current `fsm_node_overrides.json` (or default JS config) configures 100% SF takeover (`>= 1.01`).
    public var isFullSFTakeoverConfigured: Bool {
        lock.lock()
        defer { lock.unlock() }
        return Self.isFullSFTakeoverFromOverrides(_overridesDict)
    }

    /// True when MinimalFSM is actively executing live actions (not dryRun) in 100% SF takeover mode.
    public var isActiveFullSFTakeover: Bool {
        lock.lock()
        defer { lock.unlock() }
        return _isActive && !_isDryRun && Self.isFullSFTakeoverFromOverrides(_overridesDict)
    }

    public var isActive: Bool {
        lock.lock()
        defer { lock.unlock() }
        return _isActive
    }

    public var isDryRun: Bool {
        lock.lock()
        defer { lock.unlock() }
        return _isDryRun
    }

    public var currentEntrySkill: String {
        lock.lock()
        defer { lock.unlock() }
        return _entrySkill
    }

    public var hasCurrentScript: Bool {
        lock.lock()
        defer { lock.unlock() }
        return _hasCurrentScript
    }

    public var isDefaultBundleLoaded: Bool {
        lock.lock()
        defer { lock.unlock() }
        return _loadedFromDefaultBundle
    }

    public var isLoadedFromManifest: Bool {
        lock.lock()
        defer { lock.unlock() }
        return _loadedFromManifest
    }

    public var loadedBundleFiles: [String] {
        lock.lock()
        defer { lock.unlock() }
        return _loadedBundleFiles
    }

    public var registeredSkills: [String] {
        lock.lock()
        let h = host
        lock.unlock()
        return h?.registeredSkills ?? []
    }

    public var activeCallStack: [String] {
        lock.lock()
        let active = _isActive
        let h = host
        lock.unlock()
        return active ? (h?.activeCallStack ?? []) : []
    }

    public var callCounts: [String: Int] {
        lock.lock()
        let h = host
        lock.unlock()
        return h?.callCounts ?? [:]
    }

    public var recentTransitions: [[String: Any]] {
        lock.lock()
        let h = host
        lock.unlock()
        return h?.recentTransitions ?? []
    }

    public var latestHFSM: V3HFSMState? {
        lock.lock()
        defer { lock.unlock() }
        return _latestHFSM
    }

    public var hfsmPhase: Int? { latestHFSM?.phase }
    public var hfsmCode: String? { latestHFSM?.code }
    public var hfsmLabel: String? { latestHFSM?.label }

    public var hfsmHistory: [V3HFSMTransitionEntry] {
        lock.lock()
        let h = host
        lock.unlock()
        return h?.hfsmHistory ?? []
    }

    public var hfsmCompletedCodes: [String] {
        lock.lock()
        let h = host
        lock.unlock()
        return h?.hfsmCompletedCodes ?? []
    }

    public var hfsmHotspots: V3HFSMHotspotsSnapshot? {
        lock.lock()
        let h = host
        lock.unlock()
        return h?.hfsmHotspots
    }

    public var watchdogTriggerCount: Int {
        lock.lock()
        let h = host
        lock.unlock()
        return h?.watchdogTriggerCount ?? 0
    }

    public var lastWatchdogReason: String {
        lock.lock()
        let h = host
        lock.unlock()
        return h?.lastWatchdogReason ?? ""
    }

    /// Loads and activates the dependency-ordered JS Skill FSM bundle from `<projectDir>/config/fsm/`,
    /// reading `fsm_bundle_manifest.json` dynamically (falling back to `Self.defaultBundleFiles` if missing/invalid).
    /// Missing optional files are skipped gracefully; fails only if `entrySkill` is not registered or JS evaluation fails.
    @discardableResult
    public func loadDefaultBundle(
        projectDir: URL,
        entrySkill: String = "main_loop",
        dryRun: Bool = false
    ) -> (ok: Bool, error: String?) {
        ensureInitialized(projectDir: projectDir.path)
        autoLoadOverridesIfPresent(projectDir: projectDir, onlyIfNotLoaded: false)
        let fsmDir = projectDir.appendingPathComponent("config/fsm", isDirectory: true)
        let resolved = Self.resolveBundleScriptFiles(projectDir: projectDir)
        var scripts: [String] = []
        var loadedFiles: [String] = []
        for filename in resolved.files {
            let fileURL = fsmDir.appendingPathComponent(filename)
            guard FileManager.default.fileExists(atPath: fileURL.path) else { continue }
            if let src = try? String(contentsOf: fileURL, encoding: .utf8), !src.isEmpty {
                scripts.append("// --- \(filename) ---\n" + src)
                loadedFiles.append(filename)
            }
        }
        if scripts.isEmpty {
            let msg = "No default FSM scripts found in \(fsmDir.path); entry skill '\(entrySkill)' not registered"
            lock.lock()
            _lastError = msg
            lock.unlock()
            return (false, msg)
        }
        let primaryResult = hotReload(
            projectDir: projectDir.path,
            taskScripts: scripts,
            entrySkill: entrySkill,
            entryCfg: [:],
            activate: true,
            dryRun: dryRun
        )
        let result: Result<Void, Error>
        if case .failure(let err) = primaryResult,
           entrySkill == "main_loop",
           err.localizedDescription.contains("Entry skill not found") {
            result = hotReload(
                projectDir: projectDir.path,
                taskScripts: scripts,
                entrySkill: "steal_and_sell_car",
                entryCfg: [:],
                activate: true,
                dryRun: dryRun
            )
        } else {
            result = primaryResult
        }
        switch result {
        case .success:
            lock.lock()
            _loadedFromDefaultBundle = true
            _loadedFromManifest = resolved.loadedFromManifest
            _loadedBundleFiles = loadedFiles
            lock.unlock()
            return (true, nil)
        case .failure(let err):
            return (false, err.localizedDescription)
        }
    }

    /// Convenience String-path overload for `loadDefaultBundle(projectDir:entrySkill:dryRun:)`.
    @discardableResult
    public func loadDefaultBundle(
        projectDir: String,
        entrySkill: String = "main_loop",
        dryRun: Bool = false
    ) -> (ok: Bool, error: String?) {
        loadDefaultBundle(projectDir: URL(fileURLWithPath: projectDir), entrySkill: entrySkill, dryRun: dryRun)
    }

    /// Re-initializes and activates the currently loaded Slot 2 script (e.g., custom script loaded via `/api/v3/fsm/load` or after `stop()`).
    /// When `entryCfg` is `nil`, preserves the previously loaded `_entryCfg` so mid-epoch auto-restart never wipes custom round configs!
    @discardableResult
    public func activateCurrentScript(
        entrySkill: String? = nil,
        entryCfg: [String: Any]? = nil,
        dryRun: Bool? = nil
    ) -> (ok: Bool, error: String?) {
        lock.lock()
        guard let h = host, _hasCurrentScript else {
            lock.unlock()
            return (false, "No current script loaded")
        }
        let targetSkill = (entrySkill?.isEmpty == false) ? entrySkill! : _entrySkill
        let targetCfg = entryCfg ?? _entryCfg
        let nextDryRun = dryRun ?? _isDryRun
        lock.unlock()

        let result = h.restartCurrent(entrySkill: targetSkill, entryCfg: targetCfg)
        lock.lock()
        defer { lock.unlock() }
        switch result {
        case .success:
            _entrySkill = targetSkill
            _entryCfg = targetCfg
            _isActive = true
            _isDryRun = nextDryRun
            _stepCount = 0
            _lastResult = nil
            _latestHFSM = nil
            _lastError = nil
            _lastLoadedAt = Date().timeIntervalSince1970
            return (true, nil)
        case .failure(let err):
            _lastError = err.localizedDescription
            return (false, err.localizedDescription)
        }
    }

    public func hotReload(
        projectDir: String,
        taskScripts: [String],
        entrySkill: String,
        entryCfg: [String: Any] = [:],
        activate: Bool = true,
        dryRun: Bool = false
    ) -> Result<Void, Error> {
        ensureInitialized(projectDir: projectDir)
        autoLoadOverridesIfPresent(projectDir: URL(fileURLWithPath: projectDir), onlyIfNotLoaded: false)
        lock.lock()
        guard let h = host else {
            lock.unlock()
            return .failure(NSError(domain: "V3MinimalFSM", code: 10, userInfo: [NSLocalizedDescriptionKey: "Host not initialized"]))
        }
        lock.unlock()

        let result = h.hotReload(taskScripts: taskScripts, entrySkill: entrySkill, entryCfg: entryCfg)
        if case .success = result, !activate {
            h.stop()
        }
        lock.lock()
        defer { lock.unlock() }
        switch result {
        case .success:
            if _hasCurrentScript {
                _previousEntrySkill = _entrySkill
                _previousEntryCfg = _entryCfg
                _hasPreviousScript = true
            }
            _hasCurrentScript = true
            _loadedFromDefaultBundle = false
            _loadedFromManifest = false
            _loadedBundleFiles = []
            _entrySkill = entrySkill
            _entryCfg = entryCfg
            _isActive = activate
            _isDryRun = dryRun
            _stepCount = 0
            _lastResult = nil
            _latestHFSM = nil
            _lastError = nil
            _lastLoadedAt = Date().timeIntervalSince1970
        case .failure(let err):
            _lastError = err.localizedDescription
        }
        return result
    }

    public func rollback(projectDir: String, entrySkill: String? = nil, activate: Bool = true) -> Result<Void, Error> {
        ensureInitialized(projectDir: projectDir)
        lock.lock()
        guard let h = host else {
            lock.unlock()
            return .failure(NSError(domain: "V3MinimalFSM", code: 10, userInfo: [NSLocalizedDescriptionKey: "Host not initialized"]))
        }
        let targetSkill = (entrySkill?.isEmpty == false) ? entrySkill! : (_previousEntrySkill ?? _entrySkill)
        let targetCfg = _previousEntryCfg
        lock.unlock()

        let result = h.rollback(entrySkill: targetSkill, entryCfg: targetCfg)
        if case .success = result, !activate {
            h.stop()
        }
        lock.lock()
        defer { lock.unlock() }
        switch result {
        case .success:
            _entrySkill = targetSkill
            _entryCfg = _previousEntryCfg
            _loadedFromDefaultBundle = false
            _loadedFromManifest = false
            _loadedBundleFiles = []
            _isActive = activate
            _stepCount = 0
            _lastResult = nil
            _latestHFSM = nil
            _lastError = nil
            _lastLoadedAt = Date().timeIntervalSince1970
        case .failure(let err):
            _lastError = err.localizedDescription
        }
        return result
    }

    /// Stops active FSM execution (`active: false`) while preserving `_latestHFSM` & host hotspots/history/completedCodes
    /// for post-epoch inspection on `/hfsm` and native App UI (cleanly wiped on next `activateCurrentScript` / `hotReload` / `rollback`).
    public func stop() {
        lock.lock()
        let h = host
        _isActive = false
        _isDryRun = false
        lock.unlock()
        h?.stop()
    }

    public func step(obs: MinimalObs) -> MinimalStepResult? {
        lock.lock()
        guard _isActive, let h = host else {
            lock.unlock()
            return nil
        }
        lock.unlock()

        let t0 = CFAbsoluteTimeGetCurrent()
        let res = h.step(obs: obs)
        let stepMs = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0

        lock.lock()
        _stepCount += 1
        _lastResult = res
        _latestHFSM = res.action.hfsm
        _lastStepMs = stepMs
        _lastStepAt = Date().timeIntervalSince1970
        if res.emergencyStop || res.taskDone {
            _isActive = false
        }
        lock.unlock()
        return res
    }

    public func probeMatch(frame: CVPixelBuffer?, roi: [Double], sig: [String: Any]) -> V3MinimalMatchDetail {
        matcher.matchDetailed(frame: frame, roi: roi, sig: sig)
    }

    public func statusDictionary() -> [String: Any] {
        lock.lock()
        let h = host
        let activeSnapshot = _isActive
        let fullSFConfigured = Self.isFullSFTakeoverFromOverrides(_overridesDict)
        let fullSFActive = activeSnapshot && !_isDryRun && fullSFConfigured
        let matchDiag = matcher.lastDetail
        var dict: [String: Any] = [
            "initialized": h != nil,
            "active": activeSnapshot,
            "dryRun": _isDryRun,
            "fullSFTakeoverConfigured": fullSFConfigured,
            "fullSFTakeover": fullSFActive,
            "entrySkill": _entrySkill,
            "entryCfg": _entryCfg,
            "hasCurrentScript": _hasCurrentScript,
            "hasPreviousScript": _hasPreviousScript,
            "loadedFromManifest": _loadedFromManifest,
            "loadedBundleFiles": _loadedBundleFiles,
            "staticGuardsPath": staticGuardsPath,
            "staticGuardsLoadedFromDisk": staticGuardsLoadedFromDisk,
            "stepCount": _stepCount,
            "lastStepMs": (_lastStepMs * 1000).rounded() / 1000,
            "lastLoadedAt": _lastLoadedAt,
            "lastStepAt": _lastStepAt,
            "overridesLoaded": _overridesLoaded,
            "overridesUpdatedAt": _lastOverridesUpdatedAt,
            "overridesNodeCount": (_overridesDict["nodeParams"] as? [String: Any])?.count ?? 0,
            "overridesCustomConditionCount": (_overridesDict["customConditions"] as? [Any])?.count ?? 0,
            "lastMatch": matchDiag.toDictionary()
        ]
        if let err = _lastError {
            dict["lastError"] = err
        }
        if let res = _lastResult {
            dict["lastTag"] = res.action.tag
            dict["emergencyStop"] = res.emergencyStop
            dict["stopReason"] = res.stopReason ?? ""
            dict["taskDone"] = res.taskDone
            dict["guardFlags"] = res.guardFlags
            var lastActDict: [String: Any] = [
                "lx": (res.action.lx * 1000).rounded() / 1000,
                "ly": (res.action.ly * 1000).rounded() / 1000,
                "rx": (res.action.rx * 1000).rounded() / 1000,
                "ry": (res.action.ry * 1000).rounded() / 1000,
                "r2": (res.action.r2 * 1000).rounded() / 1000,
                "l2": (res.action.l2 * 1000).rounded() / 1000,
                "buttons": res.action.buttons,
                "tag": res.action.tag
            ]
            if let actHfsm = res.action.hfsm {
                lastActDict["hfsm"] = actHfsm.toDictionary()
            }
            dict["lastAction"] = lastActDict
        } else {
            dict["lastTag"] = ""
            dict["emergencyStop"] = false
            dict["stopReason"] = ""
            dict["taskDone"] = false
            dict["guardFlags"] = [:]
        }
        let hfsmSnapshot = _latestHFSM
        lock.unlock()

        dict["registeredSkills"] = h?.registeredSkills ?? []
        dict["activeCallStack"] = activeSnapshot ? (h?.activeCallStack ?? []) : []
        dict["callCounts"] = h?.callCounts ?? [:]
        dict["recentTransitions"] = h?.recentTransitions ?? []
        dict["watchdogTriggerCount"] = h?.watchdogTriggerCount ?? 0
        dict["consecutiveWatchdogTrips"] = h?.consecutiveWatchdogTrips ?? 0
        dict["tickTimeoutMs"] = h?.tickTimeoutMs ?? Int((V3MinimalFSMHost.defaultTickTimeoutSec * 1000.0).rounded())
        dict["lastWatchdogReason"] = h?.lastWatchdogReason ?? ""
        dict["lastWatchdogAt"] = h?.lastWatchdogAt ?? 0
        let hfsmHist = h?.hfsmHistory ?? []
        let hfsmComp = h?.hfsmCompletedCodes ?? []
        let hfsmHotspotsSnap = h?.hfsmHotspots
        if let hfsm = hfsmSnapshot {
            var hDict = hfsm.toDictionary()
            hDict["completedCodes"] = hfsmComp
            hDict["history"] = hfsmHist.map { $0.toDictionary() }
            if let hs = hfsmHotspotsSnap {
                hDict["hotspots"] = hs.toDictionary()
            }
            dict["hfsm"] = hDict
            dict["hfsmPhase"] = hfsm.phase
            dict["hfsmCode"] = hfsm.code
            dict["hfsmLabel"] = hfsm.label
            if let r = hfsm.retreatTo { dict["hfsmRetreatTo"] = r }
            if let a = hfsm.advanceTo { dict["hfsmAdvanceTo"] = a }
            if let t = hfsm.transition { dict["hfsmTransition"] = t }
            if let rs = hfsm.reason { dict["hfsmReason"] = rs }
            if !hfsm.callStack.isEmpty {
                dict["hfsmCallStack"] = hfsm.callStack
                dict["hfsmDepth"] = hfsm.depth
            }
            if let rt = hfsm.returnTo { dict["hfsmReturnTo"] = rt }
            if !hfsm.triedPlaybooks.isEmpty { dict["hfsmTriedPlaybooks"] = hfsm.triedPlaybooks }
            if let la = hfsm.loopAlert { dict["hfsmLoopAlert"] = la.toDictionary() }
        }
        if !hfsmComp.isEmpty {
            dict["hfsmCompletedCodes"] = hfsmComp
        }
        if !hfsmHist.isEmpty {
            dict["hfsmHistory"] = hfsmHist.map { $0.toDictionary() }
        }
        if let hs = hfsmHotspotsSnap {
            dict["hfsmHotspots"] = hs.toDictionary()
        }
        if let sm = h?.spatialMemoryStats, !sm.isEmpty {
            dict["spatialMemory"] = sm
        }
        return dict
    }
}
