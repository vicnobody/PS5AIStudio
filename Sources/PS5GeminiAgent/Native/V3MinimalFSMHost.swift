// V3MinimalFSMHost.swift — 極簡 60Hz 動態 FSM 宿主（零外部依賴，嚴格 0% Metal GPU）
// 雙插槽架構：
//   Slot 1 (static_guards.js)：啟動靜態載入，熱載入 API 不可改寫（K2–K6 與 30s 單狀態上限）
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
    public let minimapDiff: Double
    public let actConf: Double
    public let rawActConf: Double
    public let oodConf: Double
    public let rawNeuralRiskProb: Double
    public let egoSpeed: Double
    public let closingRateC: Double
    public let depthCue6: [Double]
    public let flowMagMean: Double
    public let flowYawRate: Double
    public let flowFoeX: Double
    public let flowDiv: Double
    public let neuralFlowYawRate: Double
    public let wmSurprise: Double
    public let zSurprise: Double
    public let highSurpriseOOD: Bool
    public let stageDoneProb: Double
    public let actChunk: [[Double]]
    public let skillProbs: [Double]
    public let skillRouterTop: String
    public let skillRouterTopProb: Double
    public let modelVersion: String
    public let caps: V3EngineCapabilities
    public let qteCls: Int
    /// BEV V3.8g (#2565/#2575): Active OCR/CV QTE type (`""`, `"mash_square"`, `"lockpick_r"`, `"lockpick_l"`, `"key_cloner"`).
    public let activeQTEType: String
    public let corridorDepth9: [Double]
    public let lowerWingDepthLR: [Double]
    public let corridorRoad9: [Double]
    public let poleProx9: [Double]
    public let pillarCenterProx: Double
    public let roadCenterX: Double
    public let roadFrac: Double
    public let waterFrac: Double
    public let gpsDetected: Bool
    public let navSteerAux: Double
    public let minimapNavSteer: Double
    public let minimapNearSteer: Double
    public let minimapFarSteer: Double
    public let minimapTurnAhead: Double
    public let minimapGpsConf: Double
    public let gpsBehindVehicle: Bool
    public let gpsUturnNeeded: Bool
    public let nearestVeh: [Double]
    public let vehFrac: Double
    public let lowerCenterVehFrac: Double
    public let liveScore: Double
    public let liveScoreSlope10s: Double
    public let scoreDropAlert: Bool
    public let survivalRecommended: Bool
    public let lane: V3LaneSnapshot
    public let traffic: V3TrafficSnapshot
    public let route: V3RouteSnapshot
    public let minimapGeo: V3MinimapGeoSnapshot
    public let bev25cm: V3BEV25cmSnapshot
    /// BEV V3.8k (`GPU > ML`): Authoritative Tier-2 GPU Dynamic Physical Truth (`nil` in legacy tests -> preserves legacy FSM mode).
    public let dynamicTruth: V3DynamicTruth?
    public let vehicleFrameDepth: V3VehicleFrameDepthSnapshot
    public let audio: V3AudioSnapshot
    public let gpuFeatures: [String: Double]
    public let v3LiveOCRSample: [String]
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
        minimapDiff: Double = 0.0,
        actConf: Double = 1.0,
        rawActConf: Double = 1.0,
        oodConf: Double = 1.0,
        rawNeuralRiskProb: Double = 0.0,
        egoSpeed: Double = 0.0,
        closingRateC: Double = 0.0,
        depthCue6: [Double] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        flowMagMean: Double = 0.0,
        flowYawRate: Double = 0.0,
        flowFoeX: Double = 0.0,
        flowDiv: Double = 0.0,
        neuralFlowYawRate: Double = 0.0,
        wmSurprise: Double = 0.0,
        zSurprise: Double = 0.0,
        highSurpriseOOD: Bool = false,
        stageDoneProb: Double = 0.0,
        actChunk: [[Double]] = [],
        skillProbs: [Double] = [],
        skillRouterTop: String = "",
        skillRouterTopProb: Double = 0.0,
        modelVersion: String = "",
        caps: V3EngineCapabilities = .empty,
        qteCls: Int = 0,
        activeQTEType: String = "",
        corridorDepth9: [Double] = Array(repeating: 0.85, count: 9),
        lowerWingDepthLR: [Double] = [0.85, 0.85],
        corridorRoad9: [Double] = Array(repeating: 0.5, count: 9),
        poleProx9: [Double] = Array(repeating: 0.0, count: 9),
        pillarCenterProx: Double = 0.0,
        roadCenterX: Double = 0.0,
        roadFrac: Double = 0.0,
        waterFrac: Double = 0.0,
        gpsDetected: Bool = false,
        navSteerAux: Double = 0.0,
        minimapNavSteer: Double = 0.0,
        minimapNearSteer: Double = 0.0,
        minimapFarSteer: Double = 0.0,
        minimapTurnAhead: Double = 0.0,
        minimapGpsConf: Double = 0.0,
        gpsBehindVehicle: Bool = false,
        gpsUturnNeeded: Bool = false,
        nearestVeh: [Double] = [],
        vehFrac: Double = -1.0,
        lowerCenterVehFrac: Double = -1.0,
        liveScore: Double = 50.0,
        liveScoreSlope10s: Double = 0.0,
        scoreDropAlert: Bool = false,
        survivalRecommended: Bool = false,
        lane: V3LaneSnapshot = .empty,
        traffic: V3TrafficSnapshot = .empty,
        route: V3RouteSnapshot = .empty,
        minimapGeo: V3MinimapGeoSnapshot = .empty,
        bev25cm: V3BEV25cmSnapshot = .empty,
        dynamicTruth: V3DynamicTruth? = nil,
        vehicleFrameDepth: V3VehicleFrameDepthSnapshot = .empty,
        audio: V3AudioSnapshot = .empty,
        gpuFeatures: [String: Double] = [:],
        v3LiveOCRSample: [String] = [],
        mlAct: MinimalAction,
        rawFrame: CVPixelBuffer?
    ) {
        let safeFinite: (Double) -> Double = { $0.isFinite ? $0 : 0.0 }
        let safeDepth9: [Double] = (corridorDepth9.count == 9 ? corridorDepth9 : Array(repeating: 0.85, count: 9)).map {
            $0.isFinite ? max(0.0, min(1.0, $0)) : 0.85
        }
        let safeLowerWingLR: [Double] = (lowerWingDepthLR.count == 2 ? lowerWingDepthLR : [0.85, 0.85]).map {
            $0.isFinite ? max(0.0, min(1.0, $0)) : 0.85
        }
        let safeRoad9: [Double] = (corridorRoad9.count == 9 ? corridorRoad9 : Array(repeating: 0.5, count: 9)).map {
            $0.isFinite ? max(0.0, min(1.0, $0)) : 0.5
        }
        let safePoleProx9: [Double] = (poleProx9.count == 9 ? poleProx9 : Array(repeating: 0.0, count: 9)).map {
            $0.isFinite ? max(0.0, min(1.0, $0)) : 0.0
        }
        let safeNearestVeh: [Double] = (nearestVeh.count >= 4 ? Array(nearestVeh.prefix(5)) : []).map {
            $0.isFinite ? max(0.0, min(1.0, $0)) : 0.0
        }
        self.s1 = s1
        self.motion = safeFinite(motion)
        self.zDelta = safeFinite(zDelta)
        self.dt = safeFinite(dt)
        self.engineRunning = engineRunning
        self.upperHoodLCR = upperHoodLCR.map(safeFinite)
        self.rawFrameDiff = safeFinite(rawFrameDiff)
        self.minimapDiff = minimapDiff.isFinite ? max(0.0, min(100.0, minimapDiff)) : 0.0
        self.actConf = safeFinite(actConf)
        self.rawActConf = safeFinite(rawActConf)
        self.oodConf = safeFinite(oodConf)
        self.rawNeuralRiskProb = safeFinite(rawNeuralRiskProb)
        self.egoSpeed = safeFinite(egoSpeed)
        self.closingRateC = safeFinite(closingRateC)
        self.depthCue6 = (depthCue6.count == 6 ? depthCue6 : [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]).map(safeFinite)
        self.flowMagMean = safeFinite(flowMagMean)
        self.flowYawRate = flowYawRate.isFinite ? max(-1.0, min(1.0, flowYawRate)) : 0.0
        self.flowFoeX = flowFoeX.isFinite ? max(-1.0, min(1.0, flowFoeX)) : 0.0
        self.flowDiv = flowDiv.isFinite ? max(-1.0, min(1.0, flowDiv)) : 0.0
        self.neuralFlowYawRate = neuralFlowYawRate.isFinite ? max(-2.0, min(2.0, neuralFlowYawRate)) : 0.0
        self.wmSurprise = wmSurprise.isFinite ? max(0.0, wmSurprise) : 0.0
        self.zSurprise = zSurprise.isFinite ? max(0.0, zSurprise) : 0.0
        self.highSurpriseOOD = highSurpriseOOD
        self.stageDoneProb = stageDoneProb.isFinite ? max(0.0, min(1.0, stageDoneProb)) : 0.0
        self.actChunk = actChunk.prefix(4).map { step in
            var row = [Double](repeating: 0.0, count: 6)
            for i in 0..<min(6, step.count) {
                let v = step[i]
                if v.isFinite {
                    row[i] = i < 4 ? max(-1.0, min(1.0, v)) : max(0.0, min(1.0, v))
                }
            }
            return row
        }
        self.skillProbs = skillProbs.prefix(12).map { $0.isFinite ? max(0.0, min(1.0, $0)) : 0.0 }
        self.skillRouterTop = skillRouterTop
        self.skillRouterTopProb = skillRouterTopProb.isFinite ? max(0.0, min(1.0, skillRouterTopProb)) : 0.0
        self.modelVersion = modelVersion
        self.caps = caps
        self.qteCls = qteCls
        let cleanQte = activeQTEType.trimmingCharacters(in: .whitespacesAndNewlines)
        self.activeQTEType = (cleanQte == "none") ? "" : cleanQte
        self.corridorDepth9 = safeDepth9
        self.lowerWingDepthLR = safeLowerWingLR
        self.corridorRoad9 = safeRoad9
        self.poleProx9 = safePoleProx9
        self.pillarCenterProx = pillarCenterProx.isFinite ? max(0.0, min(1.0, pillarCenterProx)) : 0.0
        self.roadCenterX = safeFinite(roadCenterX)
        self.roadFrac = safeFinite(roadFrac)
        self.waterFrac = waterFrac.isFinite ? max(0.0, min(1.0, waterFrac)) : 0.0
        self.gpsDetected = gpsDetected
        self.navSteerAux = safeFinite(navSteerAux)
        self.minimapNavSteer = safeFinite(minimapNavSteer)
        self.minimapNearSteer = minimapNearSteer.isFinite ? max(-1.0, min(1.0, minimapNearSteer)) : 0.0
        self.minimapFarSteer = minimapFarSteer.isFinite ? max(-1.0, min(1.0, minimapFarSteer)) : 0.0
        self.minimapTurnAhead = minimapTurnAhead.isFinite ? max(0.0, min(1.0, minimapTurnAhead)) : 0.0
        self.minimapGpsConf = safeFinite(minimapGpsConf)
        self.gpsBehindVehicle = gpsBehindVehicle
        self.gpsUturnNeeded = gpsUturnNeeded
        self.nearestVeh = safeNearestVeh
        self.vehFrac = vehFrac.isFinite ? vehFrac : -1.0
        self.lowerCenterVehFrac = lowerCenterVehFrac.isFinite ? lowerCenterVehFrac : -1.0
        self.liveScore = liveScore.isFinite ? max(0.0, min(100.0, liveScore)) : 50.0
        self.liveScoreSlope10s = safeFinite(liveScoreSlope10s)
        self.scoreDropAlert = scoreDropAlert
        self.survivalRecommended = survivalRecommended
        self.lane = lane
        self.traffic = traffic
        self.route = route
        self.minimapGeo = minimapGeo
        self.bev25cm = bev25cm
        self.dynamicTruth = dynamicTruth
        self.vehicleFrameDepth = vehicleFrameDepth
        self.audio = audio
        var cleanGpuFeats: [String: Double] = [:]
        for (k, v) in gpuFeatures where !k.isEmpty {
            cleanGpuFeats[k] = v.isFinite ? max(0.0, min(1.0, v)) : 0.0
        }
        self.gpuFeatures = cleanGpuFeats
        self.v3LiveOCRSample = v3LiveOCRSample
        self.mlAct = mlAct
        self.rawFrame = rawFrame
    }
}

/// BEV V3.8n (#2845): Live 2/3-cycle loop alert emitted by FSM v232b (`act.hfsm.loopAlert`).
public struct V3HFSMLoopAlert: Codable, Equatable, Sendable {
    public let active: Bool
    public let pattern: String
    public let count: Int
    public let windowSec: Double

    public init(active: Bool, pattern: String, count: Int, windowSec: Double) {
        self.active = active
        self.pattern = pattern.trimmingCharacters(in: .whitespacesAndNewlines)
        self.count = max(0, count)
        self.windowSec = windowSec.isFinite ? max(0.0, windowSec) : 0.0
    }

    public func toDictionary() -> [String: Any] {
        [
            "active": active,
            "pattern": pattern,
            "count": count,
            "windowSec": (windowSec * 100.0).rounded() / 100.0
        ]
    }

    public static func parse(from rawAny: Any?) -> V3HFSMLoopAlert? {
        guard let raw = rawAny as? [AnyHashable: Any] else { return nil }
        let active: Bool = {
            if let b = raw["active"] as? Bool { return b }
            if let n = raw["active"] as? NSNumber { return n.boolValue }
            return false
        }()
        let pattern = ((raw["pattern"] as? String) ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
        guard active || !pattern.isEmpty else { return nil }
        let count: Int = {
            if let n = raw["count"] as? NSNumber, CFGetTypeID(n) != CFBooleanGetTypeID(), n.doubleValue.isFinite {
                return n.intValue
            }
            if let i = raw["count"] as? Int { return i }
            return 0
        }()
        let windowSec: Double = {
            if let n = raw["windowSec"] as? NSNumber, CFGetTypeID(n) != CFBooleanGetTypeID(), n.doubleValue.isFinite {
                return n.doubleValue
            }
            if let d = raw["windowSec"] as? Double, d.isFinite { return d }
            return 0.0
        }()
        return V3HFSMLoopAlert(active: active, pattern: pattern, count: count, windowSec: windowSec)
    }
}

/// BEV V3.8n (#2845): Top state hotspot row from `globalThis.__FSM_HFSM_HOTSPOTS__`.
public struct V3HFSMHotspotState: Codable, Equatable, Sendable, Identifiable {
    public let code: String
    public let label: String
    public let pct: Double
    public let hits: Int
    public let retreats: Int
    public var id: String { code }

    public init(code: String, label: String, pct: Double, hits: Int, retreats: Int) {
        self.code = V3HFSMState.normalizeCode(code)
        self.label = label.trimmingCharacters(in: .whitespacesAndNewlines)
        self.pct = pct.isFinite ? max(0.0, min(100.0, pct)) : 0.0
        self.hits = max(0, hits)
        self.retreats = max(0, retreats)
    }

    public func toDictionary() -> [String: Any] {
        [
            "code": code,
            "label": label,
            "pct": (pct * 10.0).rounded() / 10.0,
            "hits": hits,
            "retreats": retreats
        ]
    }
}

/// BEV V3.8n (#2845): Top edge transition hotspot row from `globalThis.__FSM_HFSM_HOTSPOTS__`.
public struct V3HFSMHotspotEdge: Codable, Equatable, Sendable, Identifiable {
    public let from: String
    public let to: String
    public let count: Int
    public let isLoop: Bool
    public var id: String { "\(from)->\(to)" }

    public init(from: String, to: String, count: Int, isLoop: Bool) {
        self.from = V3HFSMState.normalizeCode(from)
        self.to = V3HFSMState.normalizeCode(to)
        self.count = max(0, count)
        self.isLoop = isLoop
    }

    public func toDictionary() -> [String: Any] {
        [
            "from": from,
            "to": to,
            "count": count,
            "isLoop": isLoop
        ]
    }
}

/// BEV V3.8n (#2845): Compact O(1) hotspot profiler snapshot exposed in `/api/v3/fsm/status` & `/api/v3/status` (NEVER bloated into 60Hz JSONL!).
public struct V3HFSMHotspotsSnapshot: Codable, Equatable, Sendable {
    public let totalTicks: Int
    public let topStates: [V3HFSMHotspotState]
    public let topEdges: [V3HFSMHotspotEdge]

    public init(totalTicks: Int, topStates: [V3HFSMHotspotState], topEdges: [V3HFSMHotspotEdge]) {
        self.totalTicks = max(0, totalTicks)
        self.topStates = Array(topStates.prefix(12))
        self.topEdges = Array(topEdges.prefix(12))
    }

    public func toDictionary() -> [String: Any] {
        [
            "totalTicks": totalTicks,
            "topStates": topStates.map { $0.toDictionary() },
            "topEdges": topEdges.map { $0.toDictionary() }
        ]
    }

    public static func parse(from rawAny: Any?) -> V3HFSMHotspotsSnapshot? {
        guard let raw = rawAny as? [AnyHashable: Any] else { return nil }
        let readInt: (Any?) -> Int = { v in
            if let n = v as? NSNumber, CFGetTypeID(n) != CFBooleanGetTypeID(), n.doubleValue.isFinite { return n.intValue }
            if let i = v as? Int { return i }
            return 0
        }
        let readDbl: (Any?) -> Double = { v in
            if let n = v as? NSNumber, CFGetTypeID(n) != CFBooleanGetTypeID(), n.doubleValue.isFinite { return n.doubleValue }
            if let d = v as? Double, d.isFinite { return d }
            return 0.0
        }
        let totalTicks = readInt(raw["totalTicks"])
        var states: [V3HFSMHotspotState] = []
        if let arr = raw["topStates"] as? [Any] {
            for item in arr.prefix(12) {
                guard let d = item as? [AnyHashable: Any] else { continue }
                let code = V3HFSMState.normalizeCode((d["code"] as? String) ?? "")
                guard !code.isEmpty else { continue }
                let label = (d["label"] as? String) ?? ""
                states.append(V3HFSMHotspotState(
                    code: code,
                    label: label,
                    pct: readDbl(d["pct"]),
                    hits: readInt(d["hits"]),
                    retreats: readInt(d["retreats"])
                ))
            }
        }
        var edges: [V3HFSMHotspotEdge] = []
        if let arr = raw["topEdges"] as? [Any] {
            for item in arr.prefix(12) {
                guard let d = item as? [AnyHashable: Any] else { continue }
                let from = V3HFSMState.normalizeCode((d["from"] as? String) ?? "")
                let to = V3HFSMState.normalizeCode((d["to"] as? String) ?? "")
                guard !to.isEmpty else { continue }
                let isLoop: Bool = {
                    if let b = d["isLoop"] as? Bool { return b }
                    if let n = d["isLoop"] as? NSNumber { return n.boolValue }
                    return false
                }()
                edges.append(V3HFSMHotspotEdge(from: from, to: to, count: readInt(d["count"]), isLoop: isLoop))
            }
        }
        guard totalTicks > 0 || !states.isEmpty || !edges.isEmpty else { return nil }
        return V3HFSMHotspotsSnapshot(totalTicks: totalTicks, topStates: states, topEdges: edges)
    }
}

/// BEV V3.8m/V3.8n (#2825/#2826/#2828/#2845): Canonical 35-node deep HFSM telemetry emitted by FSM v232b (`act.hfsm` / `globalThis.__FSM_HFSM_STATE__`).
/// `phase`: `1...6` for main 6 mission stages, `0` for global interrupts (`INT-1`..`INT-4`).
/// Optional fields (`retreatTo`, `advanceTo`, `transition`, `reason`, `callStack`, `returnTo`, `depth`, `triedPlaybooks`, `loopAlert`) pass through cleanly when present.
public struct V3HFSMState: Codable, Equatable, Sendable {
    public let phase: Int
    public let code: String
    public let label: String
    public let retreatTo: String?
    public let advanceTo: String?
    public let transition: String?
    public let reason: String?
    public let callStack: [String]
    public let returnTo: String?
    public let depth: Int
    public let triedPlaybooks: [String]
    public let loopAlert: V3HFSMLoopAlert?

    /// Defensive normalization: maps legacy `"5c"` -> `"5c-0"` cleanly for 35-node parity.
    public static func normalizeCode(_ raw: String) -> String {
        let t = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        if t.lowercased() == "5c" { return "5c-0" }
        return t
    }

    public init(
        phase: Int,
        code: String,
        label: String,
        retreatTo: String? = nil,
        advanceTo: String? = nil,
        transition: String? = nil,
        reason: String? = nil,
        callStack: [String] = [],
        returnTo: String? = nil,
        depth: Int? = nil,
        triedPlaybooks: [String] = [],
        loopAlert: V3HFSMLoopAlert? = nil
    ) {
        self.phase = max(0, min(6, phase))
        self.code = Self.normalizeCode(code)
        self.label = label.trimmingCharacters(in: .whitespacesAndNewlines)
        let r = retreatTo.map(Self.normalizeCode)
        let a = advanceTo.map(Self.normalizeCode)
        let t = transition?.trimmingCharacters(in: .whitespacesAndNewlines)
        let rs = reason?.trimmingCharacters(in: .whitespacesAndNewlines)
        let rt = returnTo.map(Self.normalizeCode)
        self.retreatTo = (r?.isEmpty == false) ? r : nil
        self.advanceTo = (a?.isEmpty == false) ? a : nil
        self.transition = (t?.isEmpty == false) ? t : nil
        self.reason = (rs?.isEmpty == false) ? rs : nil
        let cleanStack = callStack.prefix(12).map(Self.normalizeCode).filter { !$0.isEmpty }
        self.callStack = cleanStack
        self.returnTo = (rt?.isEmpty == false) ? rt : nil
        let resolvedDepth = depth ?? max(0, cleanStack.count - 1)
        self.depth = max(0, min(12, resolvedDepth))
        var seenPb = Set<String>()
        self.triedPlaybooks = triedPlaybooks.prefix(12).map(Self.normalizeCode).filter { !$0.isEmpty && seenPb.insert($0).inserted }
        self.loopAlert = loopAlert
    }

    public var isInterrupt: Bool {
        phase == 0 || code.uppercased().hasPrefix("INT-")
    }

    public var displayBadgeText: String {
        if label.isEmpty { return code }
        if code.isEmpty { return label }
        return "\(code) \(label)"
    }

    public func toDictionary() -> [String: Any] {
        var dict: [String: Any] = [
            "phase": phase,
            "code": code,
            "label": label
        ]
        if let retreatTo, !retreatTo.isEmpty { dict["retreatTo"] = retreatTo }
        if let advanceTo, !advanceTo.isEmpty { dict["advanceTo"] = advanceTo }
        if let transition, !transition.isEmpty { dict["transition"] = transition }
        if let reason, !reason.isEmpty { dict["reason"] = reason }
        if !callStack.isEmpty {
            dict["callStack"] = callStack
            dict["depth"] = depth
        } else if depth > 0 {
            dict["depth"] = depth
        }
        if let returnTo, !returnTo.isEmpty { dict["returnTo"] = returnTo }
        if !triedPlaybooks.isEmpty { dict["triedPlaybooks"] = triedPlaybooks }
        if let loopAlert { dict["loopAlert"] = loopAlert.toDictionary() }
        return dict
    }

    /// Parses an optional JS `hfsm` dictionary (`{ phase, code, label, retreatTo?, advanceTo?, transition?, reason?, callStack?, returnTo?, depth?, triedPlaybooks?, loopAlert? }`).
    public static func parse(from rawAny: Any?) -> V3HFSMState? {
        guard let rawAny, !(rawAny is NSNull) else { return nil }
        guard let raw = rawAny as? [AnyHashable: Any] else { return nil }
        let rawCode = Self.normalizeCode((raw["code"] as? String) ?? "")
        let rawLabel = (raw["label"] as? String)?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        guard !rawCode.isEmpty || !rawLabel.isEmpty else { return nil }
        let rawRetreatTo = (raw["retreatTo"] as? String).map(Self.normalizeCode)
        let rawAdvanceTo = (raw["advanceTo"] as? String).map(Self.normalizeCode)
        let rawTransition = (raw["transition"] as? String)?.trimmingCharacters(in: .whitespacesAndNewlines)
        let rawReason = (raw["reason"] as? String)?.trimmingCharacters(in: .whitespacesAndNewlines)
        let rawReturnTo = (raw["returnTo"] as? String).map(Self.normalizeCode)

        let rawStack: [String] = (raw["callStack"] as? [Any])?.compactMap { ($0 as? String).map(Self.normalizeCode) }.filter { !$0.isEmpty } ?? []
        let rawTried: [String] = (raw["triedPlaybooks"] as? [Any])?.compactMap { ($0 as? String).map(Self.normalizeCode) }.filter { !$0.isEmpty } ?? []
        let rawDepth: Int? = {
            let v = raw["depth"]
            if let n = v as? NSNumber, CFGetTypeID(n) != CFBooleanGetTypeID(), n.doubleValue.isFinite {
                return Int(n.doubleValue.rounded())
            }
            if let i = v as? Int { return i }
            return nil
        }()
        let rawLoopAlert = V3HFSMLoopAlert.parse(from: raw["loopAlert"])

        let parsedPhase: Int? = {
            let v = raw["phase"]
            if let n = v as? NSNumber {
                if CFGetTypeID(n) == CFBooleanGetTypeID() { return nil }
                let d = n.doubleValue
                return d.isFinite ? Int(d.rounded()) : nil
            }
            if let i = v as? Int { return i }
            if let d = v as? Double, d.isFinite { return Int(d.rounded()) }
            if let s = v as? String, let i = Int(s.trimmingCharacters(in: .whitespacesAndNewlines)) {
                return i
            }
            return nil
        }()

        let resolvedPhase: Int = {
            if let p = parsedPhase {
                return max(0, min(6, p))
            }
            let upper = rawCode.uppercased()
            if upper.hasPrefix("INT") { return 0 }
            if let first = upper.first, let d = Int(String(first)), d >= 1, d <= 6 {
                return d
            }
            return 0
        }()

        return V3HFSMState(
            phase: resolvedPhase,
            code: rawCode,
            label: rawLabel,
            retreatTo: rawRetreatTo,
            advanceTo: rawAdvanceTo,
            transition: rawTransition,
            reason: rawReason,
            callStack: rawStack,
            returnTo: rawReturnTo,
            depth: rawDepth,
            triedPlaybooks: rawTried,
            loopAlert: rawLoopAlert
        )
    }
}

/// Edge-triggered HFSM sub-state transition entry (bounded 64-entry ring buffer for live flow-graph progress).
public struct V3HFSMTransitionEntry: Codable, Equatable, Sendable {
    public let from: String
    public let to: String
    public let transition: String
    public let reason: String
    public let step: Int

    public init(from: String, to: String, transition: String, reason: String, step: Int) {
        self.from = V3HFSMState.normalizeCode(from)
        self.to = V3HFSMState.normalizeCode(to)
        self.transition = transition
        self.reason = reason
        self.step = step
    }

    public func toDictionary() -> [String: Any] {
        [
            "from": from,
            "to": to,
            "transition": transition,
            "reason": reason,
            "step": step
        ]
    }
}

public struct MinimalAction {
    public var lx: Double = 0, ly: Double = 0
    public var rx: Double = 0, ry: Double = 0
    public var r2: Double = 0, l2: Double = 0
    public var buttons: [String] = []
    public var tag: String = "neural_passthrough"
    /// BEV V3.8e (#2521): Optional locked 3D BEV target beacon emitted by FSM (`{ fwdM, latM, kind, label }`).
    public var bevTarget: V3BEVLockedTarget? = nil
    /// BEV V3.8g (#2575): Optional ego-frame planned path emitted by FSM (`[[fwdM, latM], ...]`, max 16 pts).
    public var bevPath: V3BEVPlannedPath? = nil
    /// BEV V3.8m (#2825): Optional live 23-sub-state HFSM telemetry (`{ phase, code, label }`, nil for legacy scripts).
    public var hfsm: V3HFSMState? = nil

    public var hfsmPhase: Int? { hfsm?.phase }
    public var hfsmCode: String? { hfsm?.code }
    public var hfsmLabel: String? { hfsm?.label }

    public init(
        lx: Double = 0,
        ly: Double = 0,
        rx: Double = 0,
        ry: Double = 0,
        r2: Double = 0,
        l2: Double = 0,
        buttons: [String] = [],
        tag: String = "neural_passthrough",
        bevTarget: V3BEVLockedTarget? = nil,
        bevPath: V3BEVPlannedPath? = nil,
        hfsm: V3HFSMState? = nil
    ) {
        self.lx = lx
        self.ly = ly
        self.rx = rx
        self.ry = ry
        self.r2 = r2
        self.l2 = l2
        self.buttons = buttons
        self.tag = tag
        self.bevTarget = bevTarget
        self.bevPath = bevPath
        self.hfsm = hfsm
    }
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
    /// BEV V3.8g/V3.8h (#2590/#2609): Belt-and-suspenders per-tick `__nativeMatch` budget to prevent any zero-yield JS loop from wedging `@MainActor`.
    /// Raised `64 -> 2048` in V3.8h because `menu_visual_atlas.js` legitimately executes up to `944` `cv.match` calls on Pause Menu open ticks!
    public static let maxNativeMatchCallsPerTick: Int = 2048
    /// BEV V3.8p (#2877): Hard per-tick JS execution wall-clock timeout (150ms) on single-owner serial JSC queue.
    public static let defaultTickTimeoutSec: Double = 0.150
    /// BEV V3.8v (#2978/#2980): Cold-compile grace timeout (700ms) for the first `defaultColdCompileGraceTicks` (6)
    /// completed ticks of a fresh `JSRunnerSlot`. JavaScriptCore lazily compiles the 10k-line generator state-machine
    /// bytecode (`steal_and_sell_car`, `lock_and_approach_target`, `steal_car`, `v230_driving_supervisor`) on first `.next()`
    /// (`106ms` idle -> `>150ms` under live 56 FPS Chiaki+Metal+Vision load!). Steady-state ticks (`>= 6`) remain strictly
    /// bounded at `defaultTickTimeoutSec` (150ms), and even a Tick-1 infinite loop is still caught within `<= 700ms`.
    public static let defaultColdCompileTickTimeoutSec: Double = 0.700
    public static let defaultColdCompileGraceTicks: Int = 6
    /// BEV V3.8p (#2877): Consecutive watchdog trips without a healthy tick before circuit-breaking to `emergencyStop = true`.
    public static let maxConsecutiveWatchdogRecoveries: Int = 3
    public let nativeMatchBudgetPerTick: Int
    public let tickTimeoutSec: Double
    public let coldCompileTickTimeoutSec: Double
    public let coldCompileGraceTicks: Int

    private final class TickMatchBudget {
        var calls: Int = 0
        var exceeded: Bool = false
    }

    private final class ActiveFrameBox: @unchecked Sendable {
        private let frameLock = NSLock()
        private var _frame: CVPixelBuffer?

        func set(_ frame: CVPixelBuffer?) {
            frameLock.lock()
            _frame = frame
            frameLock.unlock()
        }

        func get() -> CVPixelBuffer? {
            frameLock.lock()
            defer { frameLock.unlock() }
            return _frame
        }

        func clear() {
            frameLock.lock()
            _frame = nil
            frameLock.unlock()
        }
    }

    /// Single-owner serial JavaScriptCore execution slot (`BEV V3.8p`, #2877).
    /// Invariant: `vm` and `ctx` are created, evaluated, stepped, and stopped EXCLUSIVELY on `queue`.
    /// On a wall-clock timeout (`> tickTimeoutSec`), the host detaches & quarantines this slot without ever
    /// touching `ctx` from another thread — ZERO data races, ZERO main-thread / `:8766` deadlocks!
    private final class JSRunnerSlot: @unchecked Sendable {
        let genId: UInt64
        let queue: DispatchQueue
        let frameBox = ActiveFrameBox()
        let tickBudget = TickMatchBudget()
        var vm: JSVirtualMachine?
        var ctx: JSContext?
        /// Number of healthy ticks completed on this `JSRunnerSlot` (guarded exclusively by `V3MinimalFSMHost.lock`).
        var completedTicks: Int = 0

        private let qLock = NSLock()
        private var _quarantined: Bool = false

        init(genId: UInt64) {
            self.genId = genId
            self.queue = DispatchQueue(
                label: "com.ps5aistudio.minimalfsm.js.\(genId)",
                qos: .userInteractive
            )
        }

        var isQuarantined: Bool {
            qLock.lock()
            defer { qLock.unlock() }
            return _quarantined
        }

        func markQuarantined() {
            qLock.lock()
            _quarantined = true
            qLock.unlock()
        }
    }

    private final class Box<T>: @unchecked Sendable {
        var value: T
        init(_ value: T) { self.value = value }
    }

    private let lock = NSLock()
    private let matcher: MinimalCVMatcher
    private let staticGuardsSource: String

    // 雙緩衝：目前執行中的單一執行緒 JS 環境 + 上一版可回滾原始碼
    private var nextSlotGenId: UInt64 = 1
    private var activeSlot: JSRunnerSlot?
    private var currentTaskSource: String?
    private var previousTaskSource: String?
    private var lastError: String?
    private var lastOverridesJSON: String?
    private var _watchdogTriggerCount: Int = 0
    private var _consecutiveWatchdogTrips: Int = 0
    private var _lastWatchdogReason: String = ""
    private var _lastWatchdogAt: Double = 0
    private var _registeredSkills: [String] = []
    private var _activeCallStack: [String] = []
    private var _callCounts: [String: Int] = [:]
    public static let maxHFSMHistoryEntries: Int = 64

    private var _recentTransitions: [[String: Any]] = []
    private var _spatialMemoryStats: [String: Any] = [:]
    private var _latestHFSM: V3HFSMState? = nil
    private var _hfsmHistory: [V3HFSMTransitionEntry] = []
    private var _hfsmCompletedCodes: [String] = []
    private var _hfsmHotspots: V3HFSMHotspotsSnapshot? = nil
    private var _hfsmTickCounter: Int = 0
    private var _hfsmPrevCode: String = ""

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
    const __MAX_HARD_DEPTH = 16;
    const __MAX_CALLS_PER_TICK = 64;
    const __MAX_RECENT_TRANSITIONS = 12;
    let __tickCallCount = 0;
    let __watchdogTripped = false;
    let __watchdogReason = "";
    let __callStack = [];
    let __frameStack = [];
    let __callCounts = {};
    let __recentTransitions = [];
    let __stepCount = 0;
    let __stoppingRun = false;
    let __lastLoopTag = "";

    function __incCallCount(name) {
      const k = String(name || "");
      if (!k) return 0;
      __callCounts[k] = (__callCounts[k] || 0) + 1;
      return __callCounts[k];
    }

    function __pushTransition(type, from, to, caller, callee, reason) {
      __recentTransitions.push({
        type: String(type || "call"),
        from: String(from || ""),
        to: String(to || ""),
        caller: String(caller || ""),
        callee: String(callee || ""),
        reason: String(reason || ""),
        step: __stepCount
      });
      if (__recentTransitions.length > __MAX_RECENT_TRANSITIONS) {
        __recentTransitions.splice(0, __recentTransitions.length - __MAX_RECENT_TRANSITIONS);
      }
    }

    function __summarizeReturn(retVal, threwErr) {
      if (threwErr) {
        return "throw:" + String(threwErr && threwErr.message ? threwErr.message : threwErr);
      }
      if (retVal && typeof retVal === "object") {
        if (retVal.reason) return String(retVal.reason);
        if (retVal.outcome) return String(retVal.outcome);
        if (typeof retVal.ok === "boolean") return retVal.ok ? "ok" : "failed";
      }
      if (typeof retVal === "string" && retVal.length > 0) return retVal;
      return "done";
    }

    function registerSkill(name, fn) { __skills[name] = fn; }
    function __getRegisteredSkills() { return Object.keys(__skills).sort(); }
    function __getActiveCallStack() { return __callStack.slice(); }
    function __getCallCounts() { return Object.assign({}, __callCounts); }
    function __getRecentTransitions() { return __recentTransitions.slice(); }
    function __stopRun() {
      __stoppingRun = true;
      __mainGen = null;
      __callStack = [];
      __frameStack = [];
      __depth = 0;
      __tickCallCount = 0;
      __watchdogTripped = false;
      __watchdogReason = "";
      globalThis.__FSM_HFSM_STATE__ = null;
      globalThis.__FSM_HFSM_HISTORY__ = [];
      globalThis.__FSM_HFSM_COMPLETED__ = [];
      globalThis.__FSM_HFSM_COMPLETED_CODES__ = [];
      globalThis.__FSM_HFSM_HOTSPOTS__ = null;
      __stoppingRun = false;
    }

    function* call(name, cfg) {
      const callee = String(name || "");
      const parentFrame = __frameStack.length > 0 ? __frameStack[__frameStack.length - 1] : null;
      const caller = parentFrame ? parentFrame.name : (__callStack.length > 0 ? __callStack[__callStack.length - 1] : "");
      __tickCallCount++;
      if (__watchdogTripped || __tickCallCount > __MAX_CALLS_PER_TICK || __depth >= __MAX_HARD_DEPTH) {
        __watchdogTripped = true;
        __watchdogReason = __depth >= __MAX_HARD_DEPTH
          ? ("FSM_ZERO_YIELD_WATCHDOG: hard recursion depth " + __depth + " >= " + __MAX_HARD_DEPTH + " (callee=" + callee + ")")
          : ("FSM_ZERO_YIELD_WATCHDOG: exceeded " + __MAX_CALLS_PER_TICK + " zero-yield ctx.call invocations in 1 tick (callee=" + callee + ")");
        const wdErr = new Error(__watchdogReason);
        wdErr.code = "FSM_ZERO_YIELD_WATCHDOG";
        throw wdErr;
      }
      if (__depth >= __MAX_DEPTH) {
        __pushTransition("return", callee, caller, caller, callee, "max_call_depth");
        return { ok: false, reason: "max_call_depth" };
      }
      const fn = __skills[callee];
      if (!fn) {
        __pushTransition("return", callee, caller, caller, callee, "missing_skill:" + callee);
        return { ok: false, reason: "missing_skill:" + callee };
      }
      if (parentFrame) {
        parentFrame.childCalls[callee] = (parentFrame.childCalls[callee] || 0) + 1;
        if (parentFrame.childCalls[callee] >= 2) {
          if (parentFrame.pendingLoopRecorded) {
            parentFrame.pendingLoopRecorded = false;
          } else {
            const parentCycle = __incCallCount(caller);
            __pushTransition("loop", caller, caller, caller, callee, "cycle#" + parentCycle);
          }
        }
      }
      const cnt = __incCallCount(callee);
      __pushTransition("call", caller, callee, caller, callee, "call#" + cnt);
      __depth++;
      __callStack.push(callee);
      __frameStack.push({ name: callee, childCalls: {}, pendingLoopRecorded: false });
      let __retVal = undefined;
      let __threw = null;
      try {
        __retVal = yield* fn(__ctx, cfg || {});
        return __retVal;
      } catch (err) {
        __threw = err;
        throw err;
      } finally {
        __callStack.pop();
        __frameStack.pop();
        __depth--;
        if (!__stoppingRun) {
          __pushTransition("return", callee, caller, caller, callee, __summarizeReturn(__retVal, __threw));
        }
      }
    }

    function __recordLoop(reason) {
      const topFrame = __frameStack.length > 0 ? __frameStack[__frameStack.length - 1] : null;
      if (!topFrame) return;
      topFrame.pendingLoopRecorded = true;
      const cyc = __incCallCount(topFrame.name);
      __pushTransition("loop", topFrame.name, topFrame.name, topFrame.name, topFrame.name, String(reason || ("cycle#" + cyc)));
    }

    const __ctx = {
      obs: {
        s1: "unknown", motion: 0, zDelta: 1, dt: 1/60, engineRunning: false,
        upperHoodLCR: [0.85, 0.85, 0.85], rawFrameDiff: 0, minimapDiff: 0,
        actConf: 1, rawActConf: 1, oodConf: 1, rawNeuralRiskProb: 0,
        egoSpeed: 0, closingRateC: 0, depthCue6: [0, 0, 0, 0, 0, 0],
        flowMagMean: 0, modelVersion: "", qteCls: 0,
        corridorDepth9: [0.85, 0.85, 0.85, 0.85, 0.85, 0.85, 0.85, 0.85, 0.85],
        corridorRoad9: [0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5],
        poleProx9: [0, 0, 0, 0, 0, 0, 0, 0, 0],
        pillarCenterProx: 0,
        roadCenterX: 0, roadFrac: 0, gpsDetected: false, navSteerAux: 0,
        minimapNavSteer: 0, minimapNearSteer: 0, minimapFarSteer: 0, minimapTurnAhead: 0,
        minimapGpsConf: 0, gpsBehindVehicle: false, gpsUturnNeeded: false,
        liveScore: 50, liveScoreSlope10s: 0, scoreDropAlert: false, survivalRecommended: false,
        gpuFeatures: {},
        mlAct: {}
      },
      flags: {},
      cv: { match: (roi, sig) => __nativeMatch(roi, sig) },
      gpu: {
        score: (id) => {
          const m = __ctx.obs && __ctx.obs.gpuFeatures;
          if (!m || typeof m !== "object") return 0.0;
          const v = Number(m[String(id || "")]);
          return Number.isFinite(v) ? v : 0.0;
        },
        matched: (id, threshold) => {
          const thr = Number.isFinite(Number(threshold)) ? Number(threshold) : 0.68;
          return __ctx.gpu.score(id) >= thr;
        },
        all: () => (__ctx.obs && __ctx.obs.gpuFeatures && typeof __ctx.obs.gpuFeatures === "object")
          ? Object.assign({}, __ctx.obs.gpuFeatures)
          : {},
      },
      call,
      recordLoop: __recordLoop,
    };
    function __start(entryName, cfg) {
      if (typeof resetStaticGuards === "function") resetStaticGuards();
      const fn = __skills[entryName];
      if (!fn) throw new Error("Entry skill not found: " + entryName);
      const entry = String(entryName);
      __depth = 0;
      __stepCount = 0;
      __tickCallCount = 0;
      __watchdogTripped = false;
      __watchdogReason = "";
      __callCounts = {};
      __recentTransitions = [];
      __lastLoopTag = "";
      __callStack = [entry];
      __frameStack = [{ name: entry, childCalls: {}, pendingLoopRecorded: false }];
      __incCallCount(entry);
      __pushTransition("call", "__entry__", entry, "__entry__", entry, "start");
      __mainGen = (function* () {
        let __entryRet = undefined;
        let __entryErr = null;
        try {
          __entryRet = yield* fn(__ctx, cfg || {});
          return __entryRet;
        } catch (err) {
          __entryErr = err;
          throw err;
        } finally {
          if (!__stoppingRun) {
            __pushTransition("return", entry, "__entry__", "__entry__", entry, __summarizeReturn(__entryRet, __entryErr));
          }
          __callStack = [];
          __frameStack = [];
          __depth = 0;
        }
      })();
    }
    function __tick(obs) {
      __stepCount++;
      __tickCallCount = 0;
      __watchdogTripped = false;
      __watchdogReason = "";
      __ctx.obs = obs;
      let act = Object.assign({ lx:0, ly:0, rx:0, ry:0, r2:0, l2:0, buttons:[], tag:"neural" }, obs.mlAct || {});
      let done = false;
      if (__mainGen) {
        try {
          const r = __mainGen.next();
          if (__watchdogTripped) {
            __mainGen = null;
            __callStack = [];
            __frameStack = [];
            __depth = 0;
            return {
              action: { lx:0, ly:0, rx:0, ry:0, r2:0, l2:0, buttons:[], tag:"fsm_watchdog_neutral" },
              stop: false,
              stopReason: __watchdogReason || "FSM_ZERO_YIELD_WATCHDOG",
              watchdogTriggered: true,
              watchdogReason: __watchdogReason || "FSM_ZERO_YIELD_WATCHDOG",
              flags: { fsmWatchdogTriggered: true, fsmZeroYieldCalls: __tickCallCount },
              done: true,
              callStack: [],
              callCounts: Object.assign({}, __callCounts),
              recentTransitions: __recentTransitions.slice()
            };
          }
          done = !!r.done;
          if (done) {
            __mainGen = null;
            __callStack = [];
            __frameStack = [];
            __depth = 0;
          } else if (r.value && typeof r.value === "object") {
            act = Object.assign({ lx:0, ly:0, rx:0, ry:0, r2:0, l2:0, buttons:[], tag:"fsm" }, r.value);
            const tagStr = act.tag ? String(act.tag) : "";
            const topFrame = __frameStack.length > 0 ? __frameStack[__frameStack.length - 1] : null;
            if (topFrame && (tagStr === "main_loop_next_round" || tagStr === "mission_continuous_idle")) {
              if (__lastLoopTag !== tagStr && !topFrame.pendingLoopRecorded) {
                topFrame.pendingLoopRecorded = true;
                const cyc = __incCallCount(topFrame.name);
                __pushTransition("loop", topFrame.name, topFrame.name, topFrame.name, topFrame.name, tagStr + "#" + cyc);
              }
            }
            __lastLoopTag = tagStr;
          }
        } catch (err) {
          __mainGen = null;
          __callStack = [];
          __frameStack = [];
          __depth = 0;
          const errMsg = String(err && err.message ? err.message : err);
          if (__watchdogTripped || (err && err.code === "FSM_ZERO_YIELD_WATCHDOG") || errMsg.indexOf("FSM_ZERO_YIELD_WATCHDOG") >= 0) {
            const wdReason = __watchdogReason || errMsg || "FSM_ZERO_YIELD_WATCHDOG";
            return {
              action: { lx:0, ly:0, rx:0, ry:0, r2:0, l2:0, buttons:[], tag:"fsm_watchdog_neutral" },
              stop: false,
              stopReason: wdReason,
              watchdogTriggered: true,
              watchdogReason: wdReason,
              flags: { fsmWatchdogTriggered: true, fsmZeroYieldCalls: __tickCallCount },
              done: true,
              callStack: [],
              callCounts: Object.assign({}, __callCounts),
              recentTransitions: __recentTransitions.slice()
            };
          }
          throw err;
        }
      }
      const g = (typeof checkStaticGuards === "function") ? checkStaticGuards(obs, act) : { stop: false, flags: {} };
      if (g && g.action && typeof g.action === "object") {
        if (act && act.hfsm !== undefined && g.action.hfsm === undefined) {
          g.action.hfsm = act.hfsm;
        }
        act = g.action;
      }
      __ctx.flags = (g && g.flags) ? g.flags : {};
      if (g && g.stop) {
        __stoppingRun = true;
        __mainGen = null;
        __callStack = [];
        __frameStack = [];
        __depth = 0;
        __stoppingRun = false;
      }
      return {
        action: act,
        stop: !!(g && g.stop),
        stopReason: g && g.reason ? String(g.reason) : null,
        flags: __ctx.flags,
        done,
        callStack: __callStack.slice(),
        callCounts: Object.assign({}, __callCounts),
        recentTransitions: __recentTransitions.slice()
      };
    }
    """

    public init(
        staticGuardsSource: String,
        matcher: MinimalCVMatcher,
        maxNativeMatchCallsPerTick: Int = V3MinimalFSMHost.maxNativeMatchCallsPerTick,
        tickTimeoutSec: Double = V3MinimalFSMHost.defaultTickTimeoutSec,
        coldCompileTickTimeoutSec: Double? = nil,
        coldCompileGraceTicks: Int = V3MinimalFSMHost.defaultColdCompileGraceTicks
    ) {
        self.staticGuardsSource = staticGuardsSource
        self.matcher = matcher
        self.nativeMatchBudgetPerTick = max(16, maxNativeMatchCallsPerTick)
        let steady = tickTimeoutSec.isFinite ? max(0.020, min(5.0, tickTimeoutSec)) : V3MinimalFSMHost.defaultTickTimeoutSec
        self.tickTimeoutSec = steady
        let defaultCold = (steady >= 0.10) ? max(steady * 4.5, Self.defaultColdCompileTickTimeoutSec) : max(steady * 4.5, steady)
        let rawCold = coldCompileTickTimeoutSec ?? defaultCold
        self.coldCompileTickTimeoutSec = rawCold.isFinite ? max(steady, min(5.0, rawCold)) : defaultCold
        self.coldCompileGraceTicks = max(0, min(32, coldCompileGraceTicks))
    }

    public var watchdogTriggerCount: Int {
        lock.lock()
        defer { lock.unlock() }
        return _watchdogTriggerCount
    }

    public var consecutiveWatchdogTrips: Int {
        lock.lock()
        defer { lock.unlock() }
        return _consecutiveWatchdogTrips
    }

    public var tickTimeoutMs: Int {
        Int((tickTimeoutSec * 1000.0).rounded())
    }

    public var lastWatchdogReason: String {
        lock.lock()
        defer { lock.unlock() }
        return _lastWatchdogReason
    }

    public var lastWatchdogAt: Double {
        lock.lock()
        defer { lock.unlock() }
        return _lastWatchdogAt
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

    public var callCounts: [String: Int] {
        lock.lock()
        defer { lock.unlock() }
        return _callCounts
    }

    public var recentTransitions: [[String: Any]] {
        lock.lock()
        defer { lock.unlock() }
        return _recentTransitions
    }

    public var spatialMemoryStats: [String: Any] {
        lock.lock()
        defer { lock.unlock() }
        return _spatialMemoryStats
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
        defer { lock.unlock() }
        return _hfsmHistory
    }

    public var hfsmCompletedCodes: [String] {
        lock.lock()
        defer { lock.unlock() }
        return _hfsmCompletedCodes
    }

    public var hfsmHotspots: V3HFSMHotspotsSnapshot? {
        lock.lock()
        defer { lock.unlock() }
        return _hfsmHotspots
    }

    private static func sanitizeHFSMHistory(_ raw: Any?) -> [V3HFSMTransitionEntry]? {
        guard let arr = raw as? [Any] else { return nil }
        var out: [V3HFSMTransitionEntry] = []
        out.reserveCapacity(min(maxHFSMHistoryEntries, arr.count))
        for item in arr.suffix(maxHFSMHistoryEntries) {
            guard let d = item as? [AnyHashable: Any] else { continue }
            let from = V3HFSMState.normalizeCode((d["from"] as? String) ?? "")
            let to = V3HFSMState.normalizeCode((d["to"] as? String) ?? "")
            guard !to.isEmpty else { continue }
            let tr = ((d["transition"] as? String) ?? "advance").trimmingCharacters(in: .whitespacesAndNewlines)
            let reason = ((d["reason"] as? String) ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
            let step: Int = {
                if let n = d["step"] as? NSNumber, CFGetTypeID(n) != CFBooleanGetTypeID(), n.doubleValue.isFinite {
                    return n.intValue
                }
                if let i = d["step"] as? Int { return i }
                return 0
            }()
            out.append(V3HFSMTransitionEntry(from: from, to: to, transition: tr.isEmpty ? "advance" : tr, reason: reason, step: step))
        }
        return out
    }

    private static func sanitizeCompletedCodes(_ raw: Any?) -> [String]? {
        guard let arr = raw as? [Any] else { return nil }
        var seen = Set<String>()
        var out: [String] = []
        for item in arr {
            guard let s = item as? String else { continue }
            let t = V3HFSMState.normalizeCode(s)
            guard !t.isEmpty else { continue }
            if seen.insert(t).inserted {
                out.append(t)
            }
            if out.count >= 40 { break }
        }
        return out
    }

    private static func sanitizeSpatialStats(_ raw: [AnyHashable: Any]) -> [String: Any] {
        var out: [String: Any] = [:]
        out.reserveCapacity(raw.count)
        for (k, v) in raw {
            guard let key = k as? String, !key.isEmpty else { continue }
            // Check NSNumber BEFORE Bool because ObjC/JSC NSNumber(0)/NSNumber(1) bridges `as? Bool` to false/true!
            if let n = v as? NSNumber {
                if CFGetTypeID(n) == CFBooleanGetTypeID() {
                    out[key] = n.boolValue
                } else {
                    let d = n.doubleValue
                    if d.isFinite {
                        let isFloatField = key.lowercased().contains("pct") || key.lowercased().contains("deg") || key.lowercased().contains("sign")
                        out[key] = (d == d.rounded() && abs(d) < 1e9 && !isFloatField) ? Int(d) : (d * 1000.0).rounded() / 1000.0
                    }
                }
            } else if let s = v as? String {
                out[key] = s
            }
        }
        return out
    }

    public var hasCurrentScript: Bool {
        lock.lock()
        defer { lock.unlock() }
        return currentTaskSource != nil
    }

    /// Halts the active coroutine (`__stopRun`) on its owning serial JSC queue and clears `_activeCallStack`,
    /// while intentionally preserving the last post-epoch HFSM telemetry (`_latestHFSM`, `_hfsmHistory`,
    /// `_hfsmCompletedCodes`, `_hfsmHotspots`) so operators can inspect post-epoch Hotspot Profiler &
    /// transition traces until the next `hotReload` / `restartCurrent`!
    public func stop() {
        lock.lock()
        let slot = activeSlot
        _activeCallStack = []
        lock.unlock()
        if let slot, !slot.isQuarantined {
            slot.queue.async {
                _ = slot.ctx?.objectForKeyedSubscript("__stopRun")?.call(withArguments: [])
            }
        }
    }

    private static func normalizeCallCounts(_ raw: Any?) -> [String: Int] {
        guard let dict = raw as? [AnyHashable: Any] else { return [:] }
        var out: [String: Int] = [:]
        out.reserveCapacity(dict.count)
        for (k, v) in dict {
            guard let key = k as? String, !key.isEmpty else { continue }
            if let i = v as? Int {
                out[key] = i
            } else if let n = v as? NSNumber {
                out[key] = n.intValue
            }
        }
        return out
    }

    private static func normalizeTransitions(_ raw: Any?) -> [[String: Any]] {
        guard let arr = raw as? [Any] else { return [] }
        var out: [[String: Any]] = []
        out.reserveCapacity(min(12, arr.count))
        for item in arr.suffix(12) {
            guard let d = item as? [AnyHashable: Any] else { continue }
            let type = (d["type"] as? String) ?? "call"
            let from = (d["from"] as? String) ?? ""
            let to = (d["to"] as? String) ?? ""
            let caller = (d["caller"] as? String) ?? from
            let callee = (d["callee"] as? String) ?? to
            let reason = (d["reason"] as? String) ?? ""
            let step: Int = {
                if let i = d["step"] as? Int { return i }
                if let n = d["step"] as? NSNumber { return n.intValue }
                return 0
            }()
            out.append([
                "type": type,
                "from": from,
                "to": to,
                "caller": caller,
                "callee": callee,
                "reason": reason,
                "step": step
            ])
        }
        return out
    }

    /// Parses and injects `globalThis.__FSM_OVERRIDES__ = JSON.parse(jsonString)` live into the active `JSContext`
    /// on its single-owner serial queue WITHOUT resetting the running coroutine (`__mainGen` / `__callStack`),
    /// and caches `lastOverridesJSON` so subsequent `hotReload` / `restartCurrent` calls automatically re-inject it.
    @discardableResult
    public func setOverridesJSON(_ jsonString: String) -> Bool {
        guard let data = jsonString.data(using: .utf8),
              let parsed = try? JSONSerialization.jsonObject(with: data, options: []),
              parsed is [String: Any] else {
            return false
        }
        lock.lock()
        let slot = activeSlot
        let timeoutSec = tickTimeoutSec
        lock.unlock()

        if let slot, !slot.isQuarantined {
            let sema = DispatchSemaphore(value: 0)
            let appliedBox = Box<Bool>(false)
            slot.queue.async {
                appliedBox.value = slot.ctx?.objectForKeyedSubscript("__setOverridesJSON")?
                    .call(withArguments: [jsonString])?.toBool() ?? false
                sema.signal()
            }
            if sema.wait(timeout: .now() + timeoutSec) != .success || !appliedBox.value {
                return false
            }
        }
        lock.lock()
        lastOverridesJSON = jsonString
        lock.unlock()
        return true
    }

    private func buildAndStartContext(
        combinedTask: String,
        entrySkill: String,
        entryCfg: [String: Any],
        recordAsPrevious: Bool,
        resetConsecutiveWatchdog: Bool
    ) -> Result<Void, Error> {
        let (genId, cachedOverridesJSON, loadTimeoutSec): (UInt64, String?, Double) = lock.withLock {
            let gid = nextSlotGenId
            nextSlotGenId &+= 1
            return (gid, lastOverridesJSON, max(2.0, tickTimeoutSec * 10.0))
        }
        let newSlot = JSRunnerSlot(genId: genId)
        let maxCalls = self.nativeMatchBudgetPerTick
        let guardsSource = self.staticGuardsSource
        let matcherRef = self.matcher

        struct LoadOutcome {
            var error: NSError?
            var skills: [String] = []
            var initialStack: [String] = []
            var initialCounts: [String: Int] = [:]
            var initialTransitions: [[String: Any]] = []
        }
        let outcomeBox = Box<LoadOutcome>(LoadOutcome())
        let sema = DispatchSemaphore(value: 0)

        newSlot.queue.async {
            guard let newVM = JSVirtualMachine(), let newCtx = JSContext(virtualMachine: newVM) else {
                outcomeBox.value.error = NSError(domain: "V3MinimalFSM", code: 1, userInfo: [NSLocalizedDescriptionKey: "JSContext init failed"])
                sema.signal()
                return
            }
            var evalErr: String?
            newCtx.exceptionHandler = { _, ex in evalErr = ex?.toString() ?? "JS exception" }

            let tickBudget = newSlot.tickBudget
            let frameBox = newSlot.frameBox
            let nativeMatch: @convention(block) (JSValue, JSValue) -> Double = { roiVal, sigVal in
                tickBudget.calls += 1
                if tickBudget.calls > maxCalls {
                    if !tickBudget.exceeded {
                        tickBudget.exceeded = true
                        print("[V3MinimalFSMHost] WARNING K7_NATIVE_MATCH_BUDGET_EXCEEDED: >\(maxCalls) __nativeMatch calls in a single tick — aborting tick to protect @MainActor")
                    }
                    if let curCtx = JSContext.current() {
                        curCtx.exception = JSValue(newErrorFromMessage: "K7_NATIVE_MATCH_BUDGET_EXCEEDED", in: curCtx)
                    }
                    return 0.0
                }
                let roi = (roiVal.toArray() as? [NSNumber])?.map { $0.doubleValue } ?? [0, 0, 1, 1]
                let sig = (sigVal.toDictionary() as? [String: Any]) ?? [:]
                return matcherRef.match(frame: frameBox.get(), roi: roi, sig: sig)
            }
            newCtx.setObject(nativeMatch, forKeyedSubscript: "__nativeMatch" as NSString)

            // 依序載入：Prelude → Overrides 注入 → 靜態守護(受保護) → 動態任務腳本
            newCtx.evaluateScript(Self.preludeJS)
            if let overridesJSON = cachedOverridesJSON {
                _ = newCtx.objectForKeyedSubscript("__setOverridesJSON")?.call(withArguments: [overridesJSON])
            }
            newCtx.evaluateScript(guardsSource)
            newCtx.evaluateScript(combinedTask)
            if let err = evalErr {
                outcomeBox.value.error = NSError(domain: "V3MinimalFSM", code: 2, userInfo: [NSLocalizedDescriptionKey: err])
                sema.signal()
                return
            }
            let cfgVal = JSValue(object: entryCfg, in: newCtx)
            newCtx.objectForKeyedSubscript("__start")?.call(withArguments: [entrySkill, cfgVal as Any])
            if let err = evalErr {
                outcomeBox.value.error = NSError(domain: "V3MinimalFSM", code: 3, userInfo: [NSLocalizedDescriptionKey: err])
                sema.signal()
                return
            }

            newSlot.vm = newVM
            newSlot.ctx = newCtx
            outcomeBox.value.skills = (newCtx.objectForKeyedSubscript("__getRegisteredSkills")?.call(withArguments: [])?.toArray() as? [String]) ?? []
            outcomeBox.value.initialStack = (newCtx.objectForKeyedSubscript("__getActiveCallStack")?.call(withArguments: [])?.toArray() as? [String]) ?? [entrySkill]
            outcomeBox.value.initialCounts = Self.normalizeCallCounts(
                newCtx.objectForKeyedSubscript("__getCallCounts")?.call(withArguments: [])?.toDictionary()
            )
            outcomeBox.value.initialTransitions = Self.normalizeTransitions(
                newCtx.objectForKeyedSubscript("__getRecentTransitions")?.call(withArguments: [])?.toArray()
            )
            sema.signal()
        }

        if sema.wait(timeout: .now() + loadTimeoutSec) != .success {
            newSlot.markQuarantined()
            let reason = "FSM_LOAD_TIMEOUT"
            lock.lock()
            _watchdogTriggerCount += 1
            _lastWatchdogReason = reason
            _lastWatchdogAt = Date().timeIntervalSince1970
            lastError = reason
            lock.unlock()
            print("[FSM_WATCHDOG] 🚨 Script load exceeded \(Int((loadTimeoutSec * 1000).rounded()))ms — quarantined hung JS slot!")
            return .failure(NSError(domain: "V3MinimalFSM", code: 6, userInfo: [NSLocalizedDescriptionKey: reason]))
        }

        let outcome = outcomeBox.value
        if let err = outcome.error {
            return .failure(err)
        }

        let oldSlot: JSRunnerSlot? = lock.withLock {
            if recordAsPrevious {
                previousTaskSource = currentTaskSource
            }
            currentTaskSource = combinedTask
            let prev = activeSlot
            activeSlot = newSlot
            _registeredSkills = outcome.skills
            _activeCallStack = outcome.initialStack
            _callCounts = outcome.initialCounts
            _recentTransitions = outcome.initialTransitions
            _spatialMemoryStats = [:]
            _latestHFSM = nil
            _hfsmHistory = []
            _hfsmCompletedCodes = []
            _hfsmHotspots = nil
            _hfsmTickCounter = 0
            _hfsmPrevCode = ""
            lastError = nil
            if resetConsecutiveWatchdog {
                _consecutiveWatchdogTrips = 0
            }
            return prev
        }
        if let oldSlot, !oldSlot.isQuarantined {
            oldSlot.queue.async {
                _ = oldSlot.ctx?.objectForKeyedSubscript("__stopRun")?.call(withArguments: [])
                oldSlot.ctx = nil
                oldSlot.vm = nil
            }
        }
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
            recordAsPrevious: true,
            resetConsecutiveWatchdog: true
        )
    }

    /// 重新啟動已載入的 Slot 2 腳本（保留 previousTaskSource 以便回滾；保留 `_consecutiveWatchdogTrips` 以防無限重啟迴圈！）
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
            recordAsPrevious: false,
            resetConsecutiveWatchdog: false
        )
    }

    public func rollback(entrySkill: String, entryCfg: [String: Any] = [:]) -> Result<Void, Error> {
        lock.lock()
        let prev = previousTaskSource
        lock.unlock()
        guard let prev else {
            return .failure(NSError(domain: "V3MinimalFSM", code: 4, userInfo: [NSLocalizedDescriptionKey: "No previous script"]))
        }
        return hotReload(taskScripts: [prev], entrySkill: entrySkill, entryCfg: entryCfg)
    }

    /// Read-only status snapshot exposing `registeredSkills`, `activeCallStack`, `callCounts`, `recentTransitions`,
    /// deep HFSM telemetry, and JS execution watchdog counters (NEVER blocks on JS execution!).
    public func statusDictionary() -> [String: Any] {
        lock.lock()
        defer { lock.unlock() }
        var dict: [String: Any] = [
            "initialized": activeSlot != nil || currentTaskSource != nil,
            "hasCurrentScript": currentTaskSource != nil,
            "hasPreviousScript": previousTaskSource != nil,
            "registeredSkills": _registeredSkills,
            "activeCallStack": _activeCallStack,
            "callCounts": _callCounts,
            "recentTransitions": _recentTransitions,
            "watchdogTriggerCount": _watchdogTriggerCount,
            "consecutiveWatchdogTrips": _consecutiveWatchdogTrips,
            "tickTimeoutMs": Int((tickTimeoutSec * 1000.0).rounded()),
            "coldCompileTickTimeoutMs": Int((coldCompileTickTimeoutSec * 1000.0).rounded()),
            "coldCompileGraceTicks": coldCompileGraceTicks,
            "lastWatchdogReason": _lastWatchdogReason,
            "lastWatchdogAt": _lastWatchdogAt
        ]
        if let err = lastError {
            dict["lastError"] = err
        }
        if let hfsm = _latestHFSM {
            var hDict = hfsm.toDictionary()
            hDict["completedCodes"] = _hfsmCompletedCodes
            hDict["history"] = _hfsmHistory.map { $0.toDictionary() }
            if let hs = _hfsmHotspots {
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
        if !_hfsmCompletedCodes.isEmpty {
            dict["hfsmCompletedCodes"] = _hfsmCompletedCodes
        }
        if !_hfsmHistory.isEmpty {
            dict["hfsmHistory"] = _hfsmHistory.map { $0.toDictionary() }
        }
        if let hs = _hfsmHotspots {
            dict["hfsmHotspots"] = hs.toDictionary()
        }
        return dict
    }

    /// 60Hz 每幀步進（<0.3ms CPU，0% Metal GPU；BEV V3.8p/V3.8v 單一執行緒串列 JSC 佇列 + 冷編譯首 6 幀 700ms 寬限 + 穩態 150ms 硬逾時！）
    public func step(obs: MinimalObs) -> MinimalStepResult {
        let (slot, timeoutSec): (JSRunnerSlot?, Double) = lock.withLock {
            guard let s = activeSlot, !s.isQuarantined else {
                _activeCallStack = []
                return (nil, tickTimeoutSec)
            }
            let effTimeout = (s.completedTicks < coldCompileGraceTicks) ? coldCompileTickTimeoutSec : tickTimeoutSec
            return (s, effTimeout)
        }
        guard let slot else {
            return MinimalStepResult(action: obs.mlAct, emergencyStop: false, stopReason: nil, guardFlags: [:], taskDone: true, callStack: [])
        }

        let safeFinite: (Double) -> Double = { $0.isFinite ? $0 : 0.0 }
        let safeDepthCue6: [Double] = (obs.depthCue6.count == 6 ? obs.depthCue6 : [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]).map(safeFinite)
        let safeCorridorDepth9: [Double] = (obs.corridorDepth9.count == 9 ? obs.corridorDepth9 : Array(repeating: 0.85, count: 9)).map {
            $0.isFinite ? max(0.0, min(1.0, $0)) : 0.85
        }
        let safeLowerWingLR: [Double] = (obs.lowerWingDepthLR.count == 2 ? obs.lowerWingDepthLR : [0.85, 0.85]).map {
            $0.isFinite ? max(0.0, min(1.0, $0)) : 0.85
        }
        let safeCorridorRoad9: [Double] = (obs.corridorRoad9.count == 9 ? obs.corridorRoad9 : Array(repeating: 0.5, count: 9)).map {
            $0.isFinite ? max(0.0, min(1.0, $0)) : 0.5
        }
        let safePoleProx9: [Double] = (obs.poleProx9.count == 9 ? obs.poleProx9 : Array(repeating: 0.0, count: 9)).map {
            $0.isFinite ? max(0.0, min(1.0, $0)) : 0.0
        }
        let safeNearestVeh: [Double] = (obs.nearestVeh.count >= 4 ? Array(obs.nearestVeh.prefix(5)) : []).map {
            $0.isFinite ? max(0.0, min(1.0, $0)) : 0.0
        }
        var obsDict: [String: Any] = [
            "s1": obs.s1,
            "motion": safeFinite(obs.motion),
            "zDelta": safeFinite(obs.zDelta),
            "dt": safeFinite(obs.dt),
            "engineRunning": obs.engineRunning,
            "upperHoodLCR": obs.upperHoodLCR.map(safeFinite),
            "rawFrameDiff": safeFinite(obs.rawFrameDiff),
            "minimapDiff": max(0.0, min(100.0, safeFinite(obs.minimapDiff))),
            "actConf": safeFinite(obs.actConf),
            "rawActConf": safeFinite(obs.rawActConf),
            "oodConf": safeFinite(obs.oodConf),
            "rawNeuralRiskProb": safeFinite(obs.rawNeuralRiskProb),
            "egoSpeed": safeFinite(obs.egoSpeed),
            "closingRateC": safeFinite(obs.closingRateC),
            "depthCue6": safeDepthCue6,
            "flowMagMean": safeFinite(obs.flowMagMean),
            "flowYawRate": max(-1.0, min(1.0, safeFinite(obs.flowYawRate))),
            "flowFoeX": max(-1.0, min(1.0, safeFinite(obs.flowFoeX))),
            "flowDiv": max(-1.0, min(1.0, safeFinite(obs.flowDiv))),
            "neuralFlowYawRate": max(-2.0, min(2.0, safeFinite(obs.neuralFlowYawRate))),
            "wmSurprise": max(0.0, safeFinite(obs.wmSurprise)),
            "zSurprise": max(0.0, safeFinite(obs.zSurprise)),
            "highSurpriseOOD": obs.highSurpriseOOD,
            "stageDoneProb": max(0.0, min(1.0, safeFinite(obs.stageDoneProb))),
            "actChunk": obs.actChunk.map { row in row.map(safeFinite) },
            "skillProbs": obs.skillProbs.map { max(0.0, min(1.0, safeFinite($0))) },
            "skillRouterTop": obs.skillRouterTop,
            "skillRouterTopProb": max(0.0, min(1.0, safeFinite(obs.skillRouterTopProb))),
            "modelVersion": obs.modelVersion,
            "caps": obs.caps.toDictionary(),
            "qteCls": obs.qteCls,
            "activeQTEType": obs.activeQTEType,
            "corridorDepth9": safeCorridorDepth9,
            "lowerWingDepthLR": safeLowerWingLR,
            "corridorRoad9": safeCorridorRoad9,
            "poleProx9": safePoleProx9,
            "pillarCenterProx": max(0.0, min(1.0, safeFinite(obs.pillarCenterProx))),
            "roadCenterX": safeFinite(obs.roadCenterX),
            "roadFrac": safeFinite(obs.roadFrac),
            "waterFrac": max(0.0, min(1.0, safeFinite(obs.waterFrac))),
            "gpsDetected": obs.gpsDetected,
            "navSteerAux": safeFinite(obs.navSteerAux),
            "minimapNavSteer": safeFinite(obs.minimapNavSteer),
            "minimapNearSteer": max(-1.0, min(1.0, safeFinite(obs.minimapNearSteer))),
            "minimapFarSteer": max(-1.0, min(1.0, safeFinite(obs.minimapFarSteer))),
            "minimapTurnAhead": max(0.0, min(1.0, safeFinite(obs.minimapTurnAhead))),
            "minimapGpsConf": safeFinite(obs.minimapGpsConf),
            "gpsBehindVehicle": obs.gpsBehindVehicle,
            "gpsUturnNeeded": obs.gpsUturnNeeded,
            "nearestVeh": safeNearestVeh,
            "liveScore": max(0.0, min(100.0, safeFinite(obs.liveScore))),
            "liveScoreSlope10s": safeFinite(obs.liveScoreSlope10s),
            "scoreDropAlert": obs.scoreDropAlert,
            "survivalRecommended": obs.survivalRecommended,
            "lane": obs.lane.toDictionary(),
            "traffic": obs.traffic.toDictionary(),
            "route": obs.route.toDictionary(),
            "minimapGeo": obs.minimapGeo.toDictionary(),
            "bev": obs.bev25cm.toDictionary(includeGridBase64: true),
            "arrowDetected": obs.vehicleFrameDepth.arrowDetected,
            "arrowHeadingDeg": safeFinite(obs.vehicleFrameDepth.arrowHeadingDeg),
            "arrowConfidence": max(0.0, min(1.0, safeFinite(obs.vehicleFrameDepth.arrowConfidence))),
            "arrowFacingCamera": obs.vehicleFrameDepth.arrowFacingCamera,
            "cameraFriendlyForward": obs.vehicleFrameDepth.cameraFriendlyForward,
            "carHeadingDepthValid": obs.vehicleFrameDepth.carHeadingDepthValid,
            "carHeadingDepthTrust": max(0.0, min(1.0, safeFinite(obs.vehicleFrameDepth.carHeadingDepthTrust))),
            "carNoseNormX": safeFinite(obs.vehicleFrameDepth.carNoseNormX),
            "carDepth9": obs.vehicleFrameDepth.carDepth9.map { max(0.0, min(1.0, safeFinite($0))) },
            "carRoad9": obs.vehicleFrameDepth.carRoad9.map { max(0.0, min(1.0, safeFinite($0))) },
            "carPoleProx9": obs.vehicleFrameDepth.carPoleProx9.map { max(0.0, min(1.0, safeFinite($0))) },
            "carBinVisible9": obs.vehicleFrameDepth.carBinVisible9,
            "carClearanceLCR": obs.vehicleFrameDepth.carClearanceLCR.map { max(0.0, min(1.0, safeFinite($0))) },
            "carUpperClearC": max(0.0, min(1.0, safeFinite(obs.vehicleFrameDepth.carUpperClearC))),
            "carPillarCenterProx": max(0.0, min(1.0, safeFinite(obs.vehicleFrameDepth.carPillarCenterProx))),
            "audio": obs.audio.toDictionary(),
            "gpuFeatures": obs.gpuFeatures,
            "v3LiveOCRSample": obs.v3LiveOCRSample,
            "mlAct": [
                "lx": obs.mlAct.lx, "ly": obs.mlAct.ly,
                "rx": obs.mlAct.rx, "ry": obs.mlAct.ry,
                "r2": obs.mlAct.r2, "l2": obs.mlAct.l2,
                "buttons": obs.mlAct.buttons, "tag": obs.mlAct.tag,
            ],
        ]
        if obs.vehFrac.isFinite && obs.vehFrac >= 0.0 {
            obsDict["vehFrac"] = max(0.0, min(1.0, obs.vehFrac))
        }
        if let dynTruth = obs.dynamicTruth {
            obsDict["dynamicTruth"] = dynTruth.toDictionary()
        }
        if obs.lowerCenterVehFrac.isFinite && obs.lowerCenterVehFrac >= 0.0 {
            obsDict["lowerCenterVehFrac"] = max(0.0, min(1.0, obs.lowerCenterVehFrac))
        }

        struct TickOutcome {
            var noContext: Bool = false
            var k7Exceeded: Bool = false
            var k7Calls: Int = 0
            var tickFailed: Bool = false
            var watchdogTriggered: Bool = false
            var watchdogReason: String? = nil
            var action: MinimalAction = MinimalAction()
            var jsHistory: [V3HFSMTransitionEntry]? = nil
            var jsCompleted: [String]? = nil
            var jsHotspots: V3HFSMHotspotsSnapshot? = nil
            var hasJsHotspots: Bool = false
            var stop: Bool = false
            var stopReason: String? = nil
            var flags: [String: Any] = [:]
            var done: Bool = false
            var callStack: [String] = []
            var callCounts: [String: Int] = [:]
            var recentTransitions: [[String: Any]] = []
            var spatialStats: [String: Any]? = nil
        }

        slot.frameBox.set(obs.rawFrame)
        defer { slot.frameBox.clear() }

        let obsPayload = obsDict
        let outcomeBox = Box<TickOutcome>(TickOutcome())
        let sema = DispatchSemaphore(value: 0)

        slot.queue.async {
            defer { sema.signal() }
            guard let ctx = slot.ctx else {
                outcomeBox.value.noContext = true
                return
            }
            slot.tickBudget.calls = 0
            slot.tickBudget.exceeded = false

            let tickRetVal = ctx.objectForKeyedSubscript("__tick")?.call(withArguments: [obsPayload])
            if slot.tickBudget.exceeded {
                ctx.exception = nil
                _ = ctx.objectForKeyedSubscript("__stopRun")?.call(withArguments: [])
                outcomeBox.value.k7Exceeded = true
                outcomeBox.value.k7Calls = slot.tickBudget.calls
                return
            }
            guard let res = tickRetVal?.toDictionary() as? [String: Any] else {
                outcomeBox.value.tickFailed = true
                return
            }

            if (res["watchdogTriggered"] as? Bool) == true {
                outcomeBox.value.watchdogTriggered = true
                outcomeBox.value.watchdogReason = (res["watchdogReason"] as? String) ?? (res["stopReason"] as? String) ?? "FSM_ZERO_YIELD_WATCHDOG"
                outcomeBox.value.flags = (res["flags"] as? [String: Any]) ?? [:]
                outcomeBox.value.callCounts = Self.normalizeCallCounts(res["callCounts"])
                outcomeBox.value.recentTransitions = Self.normalizeTransitions(res["recentTransitions"])
                return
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

            let parseBevTarget: (Any?) -> V3BEVLockedTarget? = { rawAny in
                guard let rawAny else { return nil }
                if rawAny is NSNull { return .empty }
                guard let raw = rawAny as? [String: Any] else { return nil }
                let activeFlag = (raw["active"] as? Bool) ?? true
                if !activeFlag { return .empty }
                guard let fwd = (raw["fwdM"] as? NSNumber)?.doubleValue,
                      let lat = (raw["latM"] as? NSNumber)?.doubleValue,
                      fwd.isFinite, lat.isFinite else {
                    return nil
                }
                let kind = (raw["kind"] as? String) ?? "waypoint"
                let label = (raw["label"] as? String) ?? ""
                return V3BEVLockedTarget(active: true, fwdM: fwd, latM: lat, kind: kind, label: label)
            }
            if a.keys.contains("bevTarget") {
                act.bevTarget = parseBevTarget(a["bevTarget"])
            } else if let globalTargetVal = ctx.objectForKeyedSubscript("__FSM_BEV_TARGET__"),
                      !globalTargetVal.isUndefined, !globalTargetVal.isNull {
                act.bevTarget = parseBevTarget(globalTargetVal.toDictionary())
            }

            let parseBevPath: (Any?) -> V3BEVPlannedPath? = { rawAny in
                guard let rawAny else { return nil }
                var rawArray: [Any]? = rawAny as? [Any]
                var src = "fsm"
                if rawArray == nil, let dict = rawAny as? [String: Any] {
                    if let activeFlag = dict["active"] as? Bool, !activeFlag {
                        return .empty
                    }
                    rawArray = dict["points"] as? [Any]
                    if let s = dict["source"] as? String, !s.isEmpty { src = s }
                }
                guard let arr = rawArray else { return nil }
                if arr.isEmpty { return .empty }
                var pts: [[Double]] = []
                pts.reserveCapacity(min(V3BEVPlannedPath.maxWaypoints, arr.count))
                for item in arr {
                    if let pair = item as? [Any], pair.count >= 2,
                       let f = (pair[0] as? NSNumber)?.doubleValue,
                       let l = (pair[1] as? NSNumber)?.doubleValue,
                       f.isFinite, l.isFinite {
                        pts.append([f, l])
                    } else if let ptDict = item as? [String: Any],
                              let f = (ptDict["fwdM"] as? NSNumber)?.doubleValue,
                              let l = (ptDict["latM"] as? NSNumber)?.doubleValue,
                              f.isFinite, l.isFinite {
                        pts.append([f, l])
                    }
                    if pts.count >= V3BEVPlannedPath.maxWaypoints { break }
                }
                return V3BEVPlannedPath(source: src, points: pts)
            }
            if let parsedActionPath = parseBevPath(a["bevPath"]) {
                act.bevPath = parsedActionPath
            } else if let globalPathVal = ctx.objectForKeyedSubscript("__FSM_BEV_PATH__"),
                      !globalPathVal.isUndefined, !globalPathVal.isNull {
                act.bevPath = parseBevPath(globalPathVal.toObject())
            }

            var rawHfsmDictForExtras: [AnyHashable: Any]? = nil
            if a.keys.contains("hfsm") {
                act.hfsm = V3HFSMState.parse(from: a["hfsm"])
                rawHfsmDictForExtras = a["hfsm"] as? [AnyHashable: Any]
            } else if let globalHFSMVal = ctx.objectForKeyedSubscript("__FSM_HFSM_STATE__"),
                      !globalHFSMVal.isUndefined, !globalHFSMVal.isNull {
                let d = globalHFSMVal.toDictionary()
                act.hfsm = V3HFSMState.parse(from: d)
                rawHfsmDictForExtras = d
            }

            if let histVal = ctx.objectForKeyedSubscript("__FSM_HFSM_HISTORY__"),
               !histVal.isUndefined, !histVal.isNull,
               let parsedHist = Self.sanitizeHFSMHistory(histVal.toArray()),
               !parsedHist.isEmpty {
                outcomeBox.value.jsHistory = parsedHist
            }
            if let completedFromAction = Self.sanitizeCompletedCodes(rawHfsmDictForExtras?["completedCodes"]) {
                outcomeBox.value.jsCompleted = completedFromAction
            } else if let compVal = ctx.objectForKeyedSubscript("__FSM_HFSM_COMPLETED__"),
                      !compVal.isUndefined, !compVal.isNull,
                      let parsedComp = Self.sanitizeCompletedCodes(compVal.toArray()) {
                outcomeBox.value.jsCompleted = parsedComp
            } else if let compCodesVal = ctx.objectForKeyedSubscript("__FSM_HFSM_COMPLETED_CODES__"),
                      !compCodesVal.isUndefined, !compCodesVal.isNull,
                      let parsedComp = Self.sanitizeCompletedCodes(compCodesVal.toArray()) {
                outcomeBox.value.jsCompleted = parsedComp
            }
            if let hsFromAction = V3HFSMHotspotsSnapshot.parse(from: rawHfsmDictForExtras?["hotspots"]) {
                outcomeBox.value.jsHotspots = hsFromAction
                outcomeBox.value.hasJsHotspots = true
            } else if let hsVal = ctx.objectForKeyedSubscript("__FSM_HFSM_HOTSPOTS__"),
                      !hsVal.isUndefined, !hsVal.isNull {
                outcomeBox.value.jsHotspots = V3HFSMHotspotsSnapshot.parse(from: hsVal.toDictionary())
                outcomeBox.value.hasJsHotspots = true
            }

            outcomeBox.value.action = act
            outcomeBox.value.stop = (res["stop"] as? Bool) ?? false
            outcomeBox.value.stopReason = res["stopReason"] as? String
            outcomeBox.value.flags = (res["flags"] as? [String: Any]) ?? [:]
            outcomeBox.value.done = (res["done"] as? Bool) ?? false
            outcomeBox.value.callStack = (res["callStack"] as? [String]) ?? []
            outcomeBox.value.callCounts = Self.normalizeCallCounts(res["callCounts"])
            outcomeBox.value.recentTransitions = Self.normalizeTransitions(res["recentTransitions"])
            if let smVal = ctx.objectForKeyedSubscript("__FSM_SPATIAL_MEMORY_STATS__"),
               !smVal.isUndefined, !smVal.isNull,
               let smRaw = smVal.toDictionary() {
                outcomeBox.value.spatialStats = Self.sanitizeSpatialStats(smRaw)
            }
        }

        // Layer 2 Hard Wall-Clock Watchdog (`tickTimeoutSec`, default 150ms): NEVER hang main thread or `:8766`!
        if sema.wait(timeout: .now() + timeoutSec) != .success {
            slot.markQuarantined()
            let timeoutMs = Int((timeoutSec * 1000.0).rounded())
            let (count, consec, trippedBreaker, reason): (Int, Int, Bool, String) = lock.withLock {
                if activeSlot === slot {
                    activeSlot = nil
                }
                _watchdogTriggerCount += 1
                _consecutiveWatchdogTrips += 1
                let breaker = _consecutiveWatchdogTrips > Self.maxConsecutiveWatchdogRecoveries
                let rsn = breaker ? "FSM_WATCHDOG_CIRCUIT_BREAKER" : "FSM_TICK_TIMEOUT_\(timeoutMs)MS"
                _lastWatchdogReason = rsn
                _lastWatchdogAt = Date().timeIntervalSince1970
                lastError = rsn
                _activeCallStack = []
                return (_watchdogTriggerCount, _consecutiveWatchdogTrips, breaker, rsn)
            }
            print("[FSM_WATCHDOG] 🚨 Triggered #\(count) (consecutive=\(consec)): \(reason) — quarantined hung JS slot & emitted neutral safe sticks!")
            let neutralAct = MinimalAction(lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0, buttons: [], tag: "fsm_watchdog_neutral")
            return MinimalStepResult(
                action: neutralAct,
                emergencyStop: trippedBreaker,
                stopReason: reason,
                guardFlags: [
                    "fsmWatchdogTriggered": true,
                    "fsmWatchdogTimeout": true,
                    "fsmWatchdogCount": count,
                    "fsmWatchdogConsecutive": consec,
                    "fsmWatchdogReason": reason
                ],
                taskDone: true,
                callStack: []
            )
        }

        let outcome = outcomeBox.value
        if outcome.noContext {
            lock.withLock { _activeCallStack = [] }
            return MinimalStepResult(action: obs.mlAct, emergencyStop: false, stopReason: nil, guardFlags: [:], taskDone: true, callStack: [])
        }
        if outcome.k7Exceeded {
            lock.withLock {
                _activeCallStack = []
                lastError = "K7_NATIVE_MATCH_BUDGET_EXCEEDED"
            }
            return MinimalStepResult(
                action: obs.mlAct,
                emergencyStop: true,
                stopReason: "K7_NATIVE_MATCH_BUDGET_EXCEEDED",
                guardFlags: [
                    "k7NativeMatchBudgetExceeded": true,
                    "nativeMatchCalls": outcome.k7Calls
                ],
                taskDone: true,
                callStack: []
            )
        }
        if outcome.tickFailed {
            lock.withLock {
                _activeCallStack = []
                _latestHFSM = nil
            }
            return MinimalStepResult(action: obs.mlAct, emergencyStop: true, stopReason: "JS_TICK_FAILED", guardFlags: [:], taskDone: true, callStack: [])
        }
        if outcome.watchdogTriggered {
            let rawReason = outcome.watchdogReason ?? "FSM_ZERO_YIELD_WATCHDOG"
            let (count, consec, trippedBreaker, reason): (Int, Int, Bool, String) = lock.withLock {
                _watchdogTriggerCount += 1
                _consecutiveWatchdogTrips += 1
                let breaker = _consecutiveWatchdogTrips > Self.maxConsecutiveWatchdogRecoveries
                let rsn = breaker ? "FSM_WATCHDOG_CIRCUIT_BREAKER" : rawReason
                _lastWatchdogReason = rsn
                _lastWatchdogAt = Date().timeIntervalSince1970
                lastError = rsn
                _activeCallStack = []
                _callCounts = outcome.callCounts
                _recentTransitions = outcome.recentTransitions
                return (_watchdogTriggerCount, _consecutiveWatchdogTrips, breaker, rsn)
            }
            print("[FSM_WATCHDOG] 🚨 Triggered #\(count) (consecutive=\(consec)): \(reason) — emitted neutral safe sticks!")
            var wdFlags = outcome.flags
            wdFlags["fsmWatchdogTriggered"] = true
            wdFlags["fsmWatchdogCount"] = count
            wdFlags["fsmWatchdogConsecutive"] = consec
            wdFlags["fsmWatchdogReason"] = reason
            let neutralAct = MinimalAction(lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0, buttons: [], tag: "fsm_watchdog_neutral")
            return MinimalStepResult(
                action: neutralAct,
                emergencyStop: trippedBreaker,
                stopReason: reason,
                guardFlags: wdFlags,
                taskDone: true,
                callStack: []
            )
        }

        // Healthy tick: commit Swift snapshots cleanly under short lock & reset consecutive watchdog counter!
        let act = outcome.action
        let activeStackSnapshot: [String] = lock.withLock {
            slot.completedTicks += 1
            _consecutiveWatchdogTrips = 0
            _hfsmTickCounter += 1
            _latestHFSM = act.hfsm

            let usedJSHistory = (outcome.jsHistory != nil)
            if let jsH = outcome.jsHistory {
                _hfsmHistory = jsH
            }
            let usedJSCompleted = (outcome.jsCompleted != nil)
            if let jsC = outcome.jsCompleted {
                _hfsmCompletedCodes = jsC
            }
            if outcome.hasJsHotspots {
                _hfsmHotspots = outcome.jsHotspots
            } else if act.hfsm == nil {
                _hfsmHotspots = nil
            }

            if let curH = act.hfsm, !curH.code.isEmpty {
                let curCode = curH.code
                if curCode != _hfsmPrevCode {
                    let prevCode = _hfsmPrevCode
                    if !usedJSCompleted {
                        if prevCode == "6c" && (curCode == "1b" || curCode == "1a") {
                            _hfsmCompletedCodes = []
                        } else if !prevCode.isEmpty && !prevCode.uppercased().hasPrefix("INT-") {
                            let trNorm = (curH.transition ?? "").lowercased()
                            if trNorm != "retreat" && trNorm != "interrupt" && !_hfsmCompletedCodes.contains(prevCode) {
                                _hfsmCompletedCodes.append(prevCode)
                            }
                        }
                    }
                    if !usedJSHistory {
                        let trStr: String = {
                            if let t = curH.transition, !t.isEmpty, t != "stay" { return t }
                            if prevCode.isEmpty { return "start" }
                            if curH.isInterrupt { return "interrupt" }
                            return "advance"
                        }()
                        let rsnStr = curH.reason ?? curH.label
                        _hfsmHistory.append(V3HFSMTransitionEntry(
                            from: prevCode,
                            to: curCode,
                            transition: trStr,
                            reason: rsnStr,
                            step: _hfsmTickCounter
                        ))
                        if _hfsmHistory.count > Self.maxHFSMHistoryEntries {
                            _hfsmHistory.removeFirst(_hfsmHistory.count - Self.maxHFSMHistoryEntries)
                        }
                    }
                    _hfsmPrevCode = curCode
                }
            } else if act.hfsm == nil {
                _hfsmPrevCode = ""
            }

            _activeCallStack = (outcome.stop || outcome.done) ? [] : outcome.callStack
            _callCounts = outcome.callCounts
            _recentTransitions = outcome.recentTransitions
            if let sm = outcome.spatialStats {
                _spatialMemoryStats = sm
            }
            return _activeCallStack
        }
        return MinimalStepResult(
            action: act,
            emergencyStop: outcome.stop,
            stopReason: outcome.stopReason,
            guardFlags: outcome.flags,
            taskDone: outcome.done,
            callStack: activeStackSnapshot
        )
    }
}
