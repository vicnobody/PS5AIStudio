// V3LiveClipRecorder.swift — Pure Native AVFoundation (H.264) + CoreVideo Live Clip Recorder
// Captures 0%-HUD, 0%-Metal-GPU CVPixelBuffer frames directly from H264HardwareDecoder
// alongside per-frame V3/MinimalFSM telemetry (`telemetry.jsonl`) and summary (`meta.json`).

import AVFoundation
import CoreMedia
import CoreVideo
import Foundation

/// Compact DualSense action snapshot stored in `telemetry.jsonl` (`mlAct`, `fsmAction`, `appliedAction`).
public struct V3ClipActionSnapshot: Codable, Sendable, Equatable {
    public let lx: Double
    public let ly: Double
    public let rx: Double
    public let ry: Double
    public let r2: Double
    public let l2: Double
    public let buttons: [String]
    public let tag: String

    public init(
        lx: Double = 0,
        ly: Double = 0,
        rx: Double = 0,
        ry: Double = 0,
        r2: Double = 0,
        l2: Double = 0,
        buttons: [String] = [],
        tag: String = ""
    ) {
        self.lx = lx
        self.ly = ly
        self.rx = rx
        self.ry = ry
        self.r2 = r2
        self.l2 = l2
        self.buttons = buttons
        self.tag = tag
    }

    public func toDictionary() -> [String: Any] {
        [
            "lx": V3LiveClipRecorder.safeRound(lx, decimals: 4),
            "ly": V3LiveClipRecorder.safeRound(ly, decimals: 4),
            "rx": V3LiveClipRecorder.safeRound(rx, decimals: 4),
            "ry": V3LiveClipRecorder.safeRound(ry, decimals: 4),
            "r2": V3LiveClipRecorder.safeRound(r2, decimals: 4),
            "l2": V3LiveClipRecorder.safeRound(l2, decimals: 4),
            "buttons": buttons,
            "tag": tag
        ]
    }

    /// Returns true when two actions diverge meaningfully in buttons or analog axes/triggers.
    public static func diverges(_ a: V3ClipActionSnapshot, _ b: V3ClipActionSnapshot, threshold: Double = 0.15) -> Bool {
        if Set(a.buttons) != Set(b.buttons) { return true }
        if abs(a.lx - b.lx) > threshold { return true }
        if abs(a.ly - b.ly) > threshold { return true }
        if abs(a.rx - b.rx) > threshold { return true }
        if abs(a.ry - b.ry) > threshold { return true }
        if abs(a.r2 - b.r2) > threshold { return true }
        if abs(a.l2 - b.l2) > threshold { return true }
        return false
    }
}

/// Per-frame telemetry snapshot fed from the 60Hz control loop (only evaluated when a frame is due).
public struct V3ClipFrameTelemetry: Sendable {
    public let s1State: String
    public let motionEma: Double
    public let upperHoodLCR: [Double]
    public let rawFrameDiff: Double
    public let actConf: Double
    public let rawActConf: Double
    public let oodConf: Double
    public let rawNeuralRiskProb: Double
    public let fsmActive: Bool
    public let fsmDryRun: Bool
    public let fsmTag: String
    /// BEV V3.8m (#2825/#2826): Optional live 23-sub-state HFSM telemetry (`phase`: 0..6, `code`, `label`, plus optional `retreatTo`/`advanceTo`/`transition`).
    public let hfsmPhase: Int?
    public let hfsmCode: String?
    public let hfsmLabel: String?
    public let hfsmRetreatTo: String?
    public let hfsmAdvanceTo: String?
    public let hfsmTransition: String?
    public let hfsmReason: String?
    /// BEV V3.8n (#2845): Lightweight 60Hz deep HFSM fields (do NOT bloat 60Hz JSONL with full hotspot tables!).
    public let hfsmCallStack: [String]
    public let hfsmReturnTo: String?
    public let hfsmLoopPattern: String?
    public let fsmAction: V3ClipActionSnapshot?
    public let mlAct: V3ClipActionSnapshot
    public let appliedAction: V3ClipActionSnapshot
    public let divergenceDetected: Bool
    // Stage-4 Full V3.3 + Stage-2 + Stage-3 Per-Frame Model Telemetry (for offline HD HUD diagnostics)
    public let egoSpeed: Double
    public let closingRateC: Double
    public let depthCue6: [Double]
    public let corridorDepth9: [Double]
    public let lowerWingDepthLR: [Double]
    public let roadSeg9: [Double]
    public let poleProx9: [Double]
    public let pillarCenterProx: Double
    public let minimapGpsConf: Double
    public let minimapNavSteer: Double
    public let minimapNearSteer: Double
    public let minimapFarSteer: Double
    public let minimapTurnAhead: Double
    public let minimapDiff: Double
    public let stuckProb: Double
    public let visionStuckProb: Double
    public let flowMagMean: Double
    public let flowYawRate: Double
    public let flowFoeX: Double
    public let flowDiv: Double
    public let qteCls: Int
    public let qteProb: Double
    public let roadFrac: Double
    public let vehFrac: Double
    public let waterFrac: Double
    // Stage-5 Metal GPU 720p Lane/Curb + SemSeg Traffic + 4-Point Minimap Route + Stage-5.2 Minimap Water/Road Radar
    public let lane: V3LaneSnapshot
    public let traffic: V3TrafficSnapshot
    public let route: V3RouteSnapshot
    public let minimapGeo: V3MinimapGeoSnapshot
    // Step-2 Apple M4 Metal GPU 25cm Dual-Layer BEV Occupancy shadow telemetry (`bev25cm`)
    public let bev25cm: V3BEV25cmSnapshot
    // BEV V3.8k (`GPU > ML`): Canonical Tier-2 GPU Dynamic Physical Truth (`dynamicTruth`)
    public let dynamicTruth: V3DynamicTruth
    // Stage-5.6.5: Real-time acoustic event snapshot (`obs.audio`) logged into telemetry.jsonl
    public let audio: V3AudioSnapshot
    // Stage-5.6.1: Event-gated ROI-only CPU Vision OCR lines logged into telemetry.jsonl for live auditability
    public let v3LiveOCRSample: [String]
    // V4.0 CausalFlow + ActionChunk + 12-SF Skill Router + Live Surprise telemetry (100% V3 backward-compatible defaults)
    public let modelVersion: String
    public let wmSurprise: Double
    public let zSurprise: Double
    public let stageDoneProb: Double
    public let neuralFlowYawRate: Double
    public let topSkillName: String
    public let topSkillProb: Double
    public let actChunk: [[Double]]
    public let skillProbs: [Double]

    public static let empty = V3ClipFrameTelemetry(
        s1State: "unknown",
        motionEma: 0,
        upperHoodLCR: [0.85, 0.85, 0.85],
        rawFrameDiff: 0,
        actConf: 0,
        rawActConf: 0,
        oodConf: 0,
        rawNeuralRiskProb: 0,
        fsmActive: false,
        fsmDryRun: false,
        fsmTag: "",
        fsmAction: nil,
        mlAct: V3ClipActionSnapshot(),
        appliedAction: V3ClipActionSnapshot(),
        divergenceDetected: false
    )

    public init(
        s1State: String,
        motionEma: Double,
        upperHoodLCR: [Double],
        rawFrameDiff: Double,
        actConf: Double,
        rawActConf: Double,
        oodConf: Double,
        rawNeuralRiskProb: Double,
        fsmActive: Bool,
        fsmDryRun: Bool,
        fsmTag: String,
        hfsmPhase: Int? = nil,
        hfsmCode: String? = nil,
        hfsmLabel: String? = nil,
        hfsmRetreatTo: String? = nil,
        hfsmAdvanceTo: String? = nil,
        hfsmTransition: String? = nil,
        hfsmReason: String? = nil,
        hfsmCallStack: [String] = [],
        hfsmReturnTo: String? = nil,
        hfsmLoopPattern: String? = nil,
        fsmAction: V3ClipActionSnapshot?,
        mlAct: V3ClipActionSnapshot,
        appliedAction: V3ClipActionSnapshot,
        divergenceDetected: Bool,
        egoSpeed: Double = 0.0,
        closingRateC: Double = 0.0,
        depthCue6: [Double] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        corridorDepth9: [Double] = Array(repeating: 0.85, count: 9),
        lowerWingDepthLR: [Double] = [0.85, 0.85],
        roadSeg9: [Double] = Array(repeating: 0.5, count: 9),
        poleProx9: [Double] = Array(repeating: 0.0, count: 9),
        pillarCenterProx: Double = 0.0,
        minimapGpsConf: Double = 0.0,
        minimapNavSteer: Double = 0.0,
        minimapNearSteer: Double = 0.0,
        minimapFarSteer: Double = 0.0,
        minimapTurnAhead: Double = 0.0,
        minimapDiff: Double = 0.0,
        stuckProb: Double = 0.0,
        visionStuckProb: Double = 0.0,
        flowMagMean: Double = 0.0,
        flowYawRate: Double = 0.0,
        flowFoeX: Double = 0.0,
        flowDiv: Double = 0.0,
        qteCls: Int = 0,
        qteProb: Double = 0.0,
        roadFrac: Double = 0.0,
        vehFrac: Double = 0.0,
        waterFrac: Double = 0.0,
        lane: V3LaneSnapshot = .empty,
        traffic: V3TrafficSnapshot = .empty,
        route: V3RouteSnapshot = .empty,
        minimapGeo: V3MinimapGeoSnapshot = .empty,
        bev25cm: V3BEV25cmSnapshot = .empty,
        dynamicTruth: V3DynamicTruth = .empty,
        audio: V3AudioSnapshot = .empty,
        v3LiveOCRSample: [String] = [],
        modelVersion: String = "",
        wmSurprise: Double = 0.0,
        zSurprise: Double = 0.0,
        stageDoneProb: Double = 0.0,
        neuralFlowYawRate: Double = 0.0,
        topSkillName: String = "",
        topSkillProb: Double = 0.0,
        actChunk: [[Double]] = [],
        skillProbs: [Double] = []
    ) {
        self.s1State = s1State
        self.motionEma = motionEma
        self.upperHoodLCR = upperHoodLCR
        self.rawFrameDiff = rawFrameDiff
        self.actConf = actConf
        self.rawActConf = rawActConf
        self.oodConf = oodConf
        self.rawNeuralRiskProb = rawNeuralRiskProb
        self.fsmActive = fsmActive
        self.fsmDryRun = fsmDryRun
        self.fsmTag = fsmTag
        self.hfsmPhase = hfsmPhase
        self.hfsmCode = hfsmCode
        self.hfsmLabel = hfsmLabel
        self.hfsmRetreatTo = hfsmRetreatTo
        self.hfsmAdvanceTo = hfsmAdvanceTo
        self.hfsmTransition = hfsmTransition
        self.hfsmReason = hfsmReason
        self.hfsmCallStack = hfsmCallStack
        self.hfsmReturnTo = hfsmReturnTo
        self.hfsmLoopPattern = hfsmLoopPattern
        self.fsmAction = fsmAction
        self.mlAct = mlAct
        self.appliedAction = appliedAction
        self.divergenceDetected = divergenceDetected
        self.egoSpeed = egoSpeed
        self.closingRateC = closingRateC
        self.depthCue6 = depthCue6.count == 6 ? depthCue6 : [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        self.corridorDepth9 = corridorDepth9.count == 9 ? corridorDepth9 : Array(repeating: 0.85, count: 9)
        self.lowerWingDepthLR = (lowerWingDepthLR.count == 2 ? lowerWingDepthLR : [0.85, 0.85]).map {
            $0.isFinite ? max(0.0, min(1.0, $0)) : 0.85
        }
        self.roadSeg9 = roadSeg9.count == 9 ? roadSeg9 : Array(repeating: 0.5, count: 9)
        self.poleProx9 = poleProx9.count == 9 ? poleProx9 : Array(repeating: 0.0, count: 9)
        self.pillarCenterProx = pillarCenterProx
        self.minimapGpsConf = minimapGpsConf
        self.minimapNavSteer = minimapNavSteer
        self.minimapNearSteer = minimapNearSteer
        self.minimapFarSteer = minimapFarSteer
        self.minimapTurnAhead = minimapTurnAhead
        self.minimapDiff = minimapDiff
        self.stuckProb = stuckProb
        self.visionStuckProb = visionStuckProb
        self.flowMagMean = flowMagMean
        self.flowYawRate = flowYawRate.isFinite ? max(-1.0, min(1.0, flowYawRate)) : 0.0
        self.flowFoeX = flowFoeX.isFinite ? max(-1.0, min(1.0, flowFoeX)) : 0.0
        self.flowDiv = flowDiv.isFinite ? max(-1.0, min(1.0, flowDiv)) : 0.0
        self.qteCls = qteCls
        self.qteProb = qteProb
        self.roadFrac = roadFrac
        self.vehFrac = vehFrac
        self.waterFrac = waterFrac
        self.lane = lane
        self.traffic = traffic
        self.route = route
        self.minimapGeo = minimapGeo
        self.bev25cm = bev25cm
        self.dynamicTruth = dynamicTruth
        self.audio = audio
        self.v3LiveOCRSample = Array(v3LiveOCRSample.prefix(20))
        self.modelVersion = modelVersion
        self.wmSurprise = wmSurprise.isFinite ? max(0.0, wmSurprise) : 0.0
        self.zSurprise = zSurprise.isFinite ? max(0.0, zSurprise) : 0.0
        self.stageDoneProb = stageDoneProb.isFinite ? max(0.0, min(1.0, stageDoneProb)) : 0.0
        self.neuralFlowYawRate = neuralFlowYawRate.isFinite ? max(-2.0, min(2.0, neuralFlowYawRate)) : 0.0
        self.topSkillName = topSkillName
        self.topSkillProb = topSkillProb.isFinite ? max(0.0, min(1.0, topSkillProb)) : 0.0
        self.actChunk = actChunk.prefix(4).map { row in
            row.prefix(6).map { $0.isFinite ? $0 : 0.0 }
        }
        self.skillProbs = skillProbs.prefix(12).map { $0.isFinite ? max(0.0, min(1.0, $0)) : 0.0 }
    }

    public func toDictionary() -> [String: Any] {
        let lcr = upperHoodLCR.prefix(3).map { V3LiveClipRecorder.safeRound($0, decimals: 4) }
        let dCue6 = depthCue6.prefix(6).map { V3LiveClipRecorder.safeRound($0, decimals: 4) }
        let cDepth9 = corridorDepth9.prefix(9).map { V3LiveClipRecorder.safeRound($0, decimals: 4) }
        let lWingLR = lowerWingDepthLR.prefix(2).map { V3LiveClipRecorder.safeRound($0, decimals: 4) }
        let rSeg9 = roadSeg9.prefix(9).map { V3LiveClipRecorder.safeRound($0, decimals: 4) }
        let pProx9 = poleProx9.prefix(9).map { V3LiveClipRecorder.safeRound($0, decimals: 4) }
        var dict: [String: Any] = [
            "s1State": s1State,
            "motionEma": V3LiveClipRecorder.safeRound(motionEma, decimals: 4),
            "upperHoodLCR": lcr,
            "rawFrameDiff": V3LiveClipRecorder.safeRound(rawFrameDiff, decimals: 4),
            "actConf": V3LiveClipRecorder.safeRound(actConf, decimals: 4),
            "rawActConf": V3LiveClipRecorder.safeRound(rawActConf, decimals: 4),
            "oodConf": V3LiveClipRecorder.safeRound(oodConf, decimals: 4),
            "rawNeuralRiskProb": V3LiveClipRecorder.safeRound(rawNeuralRiskProb, decimals: 4),
            "egoSpeed": V3LiveClipRecorder.safeRound(egoSpeed, decimals: 4),
            "closingRateC": V3LiveClipRecorder.safeRound(closingRateC, decimals: 4),
            "depthCue6": dCue6,
            "corridorDepth9": cDepth9,
            "lowerWingDepthLR": lWingLR,
            "roadSeg9": rSeg9,
            "corridorRoad9": rSeg9,
            "poleProx9": pProx9,
            "pillarCenterProx": V3LiveClipRecorder.safeRound(pillarCenterProx, decimals: 4),
            "minimapGpsConf": V3LiveClipRecorder.safeRound(minimapGpsConf, decimals: 4),
            "minimapNavSteer": V3LiveClipRecorder.safeRound(minimapNavSteer, decimals: 4),
            "minimapNearSteer": V3LiveClipRecorder.safeRound(minimapNearSteer, decimals: 4),
            "minimapFarSteer": V3LiveClipRecorder.safeRound(minimapFarSteer, decimals: 4),
            "minimapTurnAhead": V3LiveClipRecorder.safeRound(minimapTurnAhead, decimals: 4),
            "minimapDiff": V3LiveClipRecorder.safeRound(minimapDiff, decimals: 4),
            "stuckProb": V3LiveClipRecorder.safeRound(stuckProb, decimals: 4),
            "visionStuckProb": V3LiveClipRecorder.safeRound(visionStuckProb, decimals: 4),
            "flowMagMean": V3LiveClipRecorder.safeRound(flowMagMean, decimals: 4),
            "flowYawRate": V3LiveClipRecorder.safeRound(flowYawRate, decimals: 4),
            "flowFoeX": V3LiveClipRecorder.safeRound(flowFoeX, decimals: 4),
            "flowDiv": V3LiveClipRecorder.safeRound(flowDiv, decimals: 4),
            "qteCls": qteCls,
            "qteProb": V3LiveClipRecorder.safeRound(qteProb, decimals: 4),
            "roadFrac": V3LiveClipRecorder.safeRound(roadFrac, decimals: 4),
            "vehFrac": V3LiveClipRecorder.safeRound(vehFrac, decimals: 4),
            "waterFrac": V3LiveClipRecorder.safeRound(waterFrac, decimals: 4),
            "lane": lane.toDictionary(),
            "traffic": traffic.toDictionary(),
            "route": route.toDictionary(),
            "minimapGeo": minimapGeo.toDictionary(),
            "bev25cm": bev25cm.toDictionary(),
            "dynamicTruth": dynamicTruth.toDictionary(),
            "audio": audio.toDictionary(),
            "v3LiveOCRSample": Array(v3LiveOCRSample.prefix(20)),
            "modelVersion": modelVersion,
            "wmSurprise": V3LiveClipRecorder.safeRound(wmSurprise, decimals: 4),
            "zSurprise": V3LiveClipRecorder.safeRound(zSurprise, decimals: 4),
            "stageDoneProb": V3LiveClipRecorder.safeRound(stageDoneProb, decimals: 4),
            "neuralFlowYawRate": V3LiveClipRecorder.safeRound(neuralFlowYawRate, decimals: 4),
            "topSkillName": topSkillName,
            "topSkillProb": V3LiveClipRecorder.safeRound(topSkillProb, decimals: 4),
            "actChunk": actChunk.map { row in row.map { V3LiveClipRecorder.safeRound($0, decimals: 4) } },
            "skillProbs": skillProbs.map { V3LiveClipRecorder.safeRound($0, decimals: 4) },
            "fsmActive": fsmActive,
            "fsmDryRun": fsmDryRun,
            "fsmTag": fsmTag,
            "fsmAction": fsmAction?.toDictionary() ?? NSNull(),
            "mlAct": mlAct.toDictionary(),
            "appliedAction": appliedAction.toDictionary(),
            "divergenceDetected": divergenceDetected
        ]
        if let phase = hfsmPhase, (hfsmCode?.isEmpty == false || hfsmLabel?.isEmpty == false) {
            let code = hfsmCode ?? ""
            let label = hfsmLabel ?? ""
            var hfsmDict: [String: Any] = [
                "phase": phase,
                "code": code,
                "label": label
            ]
            if let r = hfsmRetreatTo, !r.isEmpty { hfsmDict["retreatTo"] = r }
            if let a = hfsmAdvanceTo, !a.isEmpty { hfsmDict["advanceTo"] = a }
            if let t = hfsmTransition, !t.isEmpty {
                hfsmDict["transition"] = t
                dict["hfsmTransition"] = t
            }
            if let rs = hfsmReason, !rs.isEmpty { hfsmDict["reason"] = rs }
            if !hfsmCallStack.isEmpty {
                hfsmDict["callStack"] = hfsmCallStack
                dict["hfsmCallStack"] = hfsmCallStack
            }
            if let rt = hfsmReturnTo, !rt.isEmpty {
                hfsmDict["returnTo"] = rt
                dict["hfsmReturnTo"] = rt
            }
            if let lp = hfsmLoopPattern, !lp.isEmpty {
                dict["hfsmLoopPattern"] = lp
            }
            dict["hfsmPhase"] = phase
            dict["hfsmCode"] = code
            dict["hfsmLabel"] = label
            dict["hfsm"] = hfsmDict
        }
        return dict
    }
}

/// Configuration for a timed native live clip recording.
public struct V3LiveClipConfig: Sendable {
    public let durationSec: Double
    public let fps: Int
    public let label: String
    public let sampleMode: String
    public let stepMode: Bool

    public static let validSampleModes: Set<String> = ["positive", "negative", "audit"]

    public init(
        durationSec: Double = 10.0,
        fps: Int = 60,
        label: String = "clip",
        sampleMode: String = "audit",
        stepMode: Bool = false
    ) {
        let clampedDur = durationSec.isFinite ? max(1.0, min(120.0, durationSec)) : 10.0
        let clampedFPS = max(2, min(60, fps))
        let trimmedLabel = label.trimmingCharacters(in: .whitespacesAndNewlines)
        let normMode = sampleMode.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()

        self.durationSec = clampedDur
        self.fps = clampedFPS
        self.label = trimmedLabel.isEmpty ? "clip" : trimmedLabel
        self.sampleMode = Self.validSampleModes.contains(normMode) ? normMode : "audit"
        self.stepMode = stepMode
    }

    public var sanitizedFolderLabel: String {
        let allowed = CharacterSet.alphanumerics.union(CharacterSet(charactersIn: "_-"))
        let mapped = label.unicodeScalars.map { allowed.contains($0) ? Character($0) : "_" }
        let collapsed = String(mapped).trimmingCharacters(in: CharacterSet(charactersIn: "_"))
        let clipped = String(collapsed.prefix(48))
        return clipped.isEmpty ? "clip" : clipped
    }
}

/// Returned immediately upon starting a recording.
public struct V3LiveClipStartResult: Sendable {
    public let clipDir: String
    public let clipPath: String
    public let telemetryPath: String
    public let metaPath: String
    public let config: V3LiveClipConfig
}

/// Finalized clip summary persisted as `meta.json` and exposed via HTTP status/stop endpoints.
public struct V3LiveClipMeta: Sendable {
    public let ok: Bool
    public let clipPath: String
    public let telemetryPath: String
    public let metaPath: String
    public let folderPath: String
    public let frameCount: Int
    public let durationSec: Double
    public let targetDurationSec: Double
    public let fps: Int
    public let width: Int
    public let height: Int
    public let label: String
    public let sampleMode: String
    public let stepMode: Bool
    public let divergenceFrames: Int
    public let stateCounts: [String: Int]
    public let stopReason: String
    public let createdAtISO: String
    public let hasAudio: Bool
    public let error: String?

    public init(
        ok: Bool,
        clipPath: String,
        telemetryPath: String,
        metaPath: String,
        folderPath: String,
        frameCount: Int,
        durationSec: Double,
        targetDurationSec: Double,
        fps: Int,
        width: Int,
        height: Int,
        label: String,
        sampleMode: String,
        stepMode: Bool,
        divergenceFrames: Int,
        stateCounts: [String: Int],
        stopReason: String,
        createdAtISO: String,
        hasAudio: Bool = false,
        error: String?
    ) {
        self.ok = ok
        self.clipPath = clipPath
        self.telemetryPath = telemetryPath
        self.metaPath = metaPath
        self.folderPath = folderPath
        self.frameCount = frameCount
        self.durationSec = durationSec
        self.targetDurationSec = targetDurationSec
        self.fps = fps
        self.width = width
        self.height = height
        self.label = label
        self.sampleMode = sampleMode
        self.stepMode = stepMode
        self.divergenceFrames = divergenceFrames
        self.stateCounts = stateCounts
        self.stopReason = stopReason
        self.createdAtISO = createdAtISO
        self.hasAudio = hasAudio
        self.error = error
    }

    public func toDictionary() -> [String: Any] {
        var dict: [String: Any] = [
            "ok": ok,
            "clipPath": clipPath,
            "telemetryPath": telemetryPath,
            "metaPath": metaPath,
            "folderPath": folderPath,
            "frameCount": frameCount,
            "durationSec": V3LiveClipRecorder.safeRound(durationSec, decimals: 3),
            "targetDurationSec": V3LiveClipRecorder.safeRound(targetDurationSec, decimals: 3),
            "fps": fps,
            "width": width,
            "height": height,
            "label": label,
            "sampleMode": sampleMode,
            "stepMode": stepMode,
            "divergenceFrames": divergenceFrames,
            "stateCounts": stateCounts,
            "stopReason": stopReason,
            "createdAtISO": createdAtISO,
            "hasAudio": hasAudio
        ]
        if let err = error, !err.isEmpty {
            dict["error"] = err
        }
        return dict
    }
}

public enum V3LiveClipRecorderError: LocalizedError {
    case alreadyRecording(label: String)
    case directoryCreationFailed(String)

    public var errorDescription: String? {
        switch self {
        case .alreadyRecording(let label):
            return "Clip recording already in progress (\(label))"
        case .directoryCreationFailed(let detail):
            return "Failed to initialize clip output directory: \(detail)"
        }
    }
}

/// Thread-safe, 0%-HUD, 0%-Metal-GPU native H.264 clip recorder driven by a dedicated serial utility queue.
public final class V3LiveClipRecorder: @unchecked Sendable {
    private enum RecorderState {
        case idle
        case recording
        case finalizing
    }

    private let queue = DispatchQueue(label: "ps5.v3.clip.recorder", qos: .userInitiated)
    private let stateLock = NSLock()

    // Shared lock-protected state (fast non-blocking reads from 60Hz loop & HTTP status)
    private var state: RecorderState = .idle
    private var sessionToken: UInt64 = 0
    private var activeConfig: V3LiveClipConfig = V3LiveClipConfig()
    private var activeClipDir: URL?
    private var activeClipURL: URL?
    private var activeTelemetryURL: URL?
    private var activeMetaURL: URL?
    private var activeStartTs: TimeInterval = 0
    private var activeNextDueTs: TimeInterval = 0
    private var activeHasScheduledFrame: Bool = false
    private var pendingFramesInFlight: Int = 0
    private var pendingAudioPacketsInFlight: Int = 0
    private var atomicFrameCount: Int = 0
    private var atomicDivergenceFrames: Int = 0
    private var timeoutWorkItem: DispatchWorkItem?
    private var onDurationExpired: (@Sendable (_ wasStepMode: Bool, _ label: String) -> Void)?
    private var onFinished: (@Sendable (_ meta: V3LiveClipMeta) -> Void)?
    private var finishWaiters: [CheckedContinuation<V3LiveClipMeta, Never>] = []
    private var lastClipPath: String = ""
    private var lastMeta: V3LiveClipMeta?

    // Serial queue-only AVFoundation & file writer state (accessed exclusively on `queue`)
    private var assetWriter: AVAssetWriter?
    private var videoInput: AVAssetWriterInput?
    private var audioInput: AVAssetWriterInput?
    private var audioFormatDescription: CMAudioFormatDescription?
    private var audioStartOffsetPTS: CMTime = .zero
    private var audioSampleIndex: Int64 = 0
    private var audioPacketCount: Int = 0
    private var lastAudioPTS: CMTime = .invalid
    private var pixelBufferAdaptor: AVAssetWriterInputPixelBufferAdaptor?
    private var telemetryHandle: FileHandle?
    private var encodedWidth: Int = 0
    private var encodedHeight: Int = 0
    private var encodedFrameCount: Int = 0
    private var firstFrameTs: TimeInterval = 0
    private var lastFrameTs: TimeInterval = 0
    private var lastPTS: CMTime = .invalid
    private var divergenceFrames: Int = 0
    private var stateCounts: [String: Int] = [:]
    private var writerInitError: String?

    private static let folderDateFormatter: DateFormatter = {
        let f = DateFormatter()
        f.locale = Locale(identifier: "en_US_POSIX")
        f.dateFormat = "yyyyMMdd_HHmmss"
        return f
    }()

    public init() {}

    public static func safeRound(_ value: Double, decimals: Int = 4) -> Double {
        guard value.isFinite else { return 0.0 }
        let factor = pow(10.0, Double(decimals))
        return (value * factor).rounded() / factor
    }

    public var isRecording: Bool {
        stateLock.withLock { state == .recording }
    }

    public var isBusy: Bool {
        stateLock.withLock { state != .idle }
    }

    public var currentStepMode: Bool {
        stateLock.withLock { state != .idle && activeConfig.stepMode }
    }

    /// Starts a timed 0%-HUD H.264 clip recording under `<projectDir>/world_model/v3_live_audit/clips_native/<timestamp>_<label>/`.
    public func start(
        projectDir: String,
        config: V3LiveClipConfig,
        onDurationExpired: (@Sendable (_ wasStepMode: Bool, _ label: String) -> Void)? = nil,
        onFinished: (@Sendable (_ meta: V3LiveClipMeta) -> Void)? = nil
    ) throws -> V3LiveClipStartResult {
        let timestamp = Self.folderDateFormatter.string(from: Date())
        let folderName = "\(timestamp)_\(config.sanitizedFolderLabel)"
        let clipsBase = URL(fileURLWithPath: projectDir)
            .appendingPathComponent("world_model", isDirectory: true)
            .appendingPathComponent("v3_live_audit", isDirectory: true)
            .appendingPathComponent("clips_native", isDirectory: true)
        var clipDir = clipsBase.appendingPathComponent(folderName, isDirectory: true)

        let fm = FileManager.default
        if fm.fileExists(atPath: clipDir.path) {
            let suffix = UUID().uuidString.prefix(4).lowercased()
            clipDir = clipsBase.appendingPathComponent("\(folderName)_\(suffix)", isDirectory: true)
        }

        do {
            try fm.createDirectory(at: clipDir, withIntermediateDirectories: true)
        } catch {
            throw V3LiveClipRecorderError.directoryCreationFailed(error.localizedDescription)
        }

        let clipURL = clipDir.appendingPathComponent("clip.mp4")
        let telemetryURL = clipDir.appendingPathComponent("telemetry.jsonl")
        let metaURL = clipDir.appendingPathComponent("meta.json")
        fm.createFile(atPath: telemetryURL.path, contents: nil)
        let fh: FileHandle
        do {
            fh = try FileHandle(forWritingTo: telemetryURL)
        } catch {
            throw V3LiveClipRecorderError.directoryCreationFailed(error.localizedDescription)
        }

        let nowTs = Date().timeIntervalSinceReferenceDate
        let token: UInt64
        do {
            token = try stateLock.withLock {
                guard state == .idle else {
                    try? fh.close()
                    throw V3LiveClipRecorderError.alreadyRecording(label: activeConfig.label)
                }
                sessionToken &+= 1
                state = .recording
                activeConfig = config
                activeClipDir = clipDir
                activeClipURL = clipURL
                activeTelemetryURL = telemetryURL
                activeMetaURL = metaURL
                activeStartTs = nowTs
                activeNextDueTs = nowTs
                activeHasScheduledFrame = false
                pendingFramesInFlight = 0
                pendingAudioPacketsInFlight = 0
                atomicFrameCount = 0
                atomicDivergenceFrames = 0
                self.onDurationExpired = onDurationExpired
                self.onFinished = onFinished
                return sessionToken
            }
        } catch {
            throw error
        }

        // Prepare serial queue writer state asynchronously without blocking caller
        queue.async { [weak self] in
            guard let self else {
                try? fh.close()
                return
            }
            self.assetWriter = nil
            self.videoInput = nil
            self.audioInput = nil
            self.audioFormatDescription = nil
            self.audioStartOffsetPTS = .zero
            self.audioSampleIndex = 0
            self.audioPacketCount = 0
            self.lastAudioPTS = .invalid
            self.pixelBufferAdaptor = nil
            self.telemetryHandle = fh
            self.encodedWidth = 0
            self.encodedHeight = 0
            self.encodedFrameCount = 0
            self.firstFrameTs = 0
            self.lastFrameTs = 0
            self.lastPTS = .invalid
            self.divergenceFrames = 0
            self.stateCounts = [:]
            self.writerInitError = nil
        }

        // Fallback wall-clock timer ensures auto-finish (and stepMode stopAI/FSM) fires even if frames stall
        let timeoutItem = DispatchWorkItem { [weak self] in
            self?.triggerDurationExpiredIfStillActive(expectedToken: token)
        }
        stateLock.withLock {
            if self.sessionToken == token && self.state == .recording {
                self.timeoutWorkItem = timeoutItem
            }
        }
        queue.asyncAfter(deadline: .now() + config.durationSec + 0.05, execute: timeoutItem)

        return V3LiveClipStartResult(
            clipDir: clipDir.path,
            clipPath: clipURL.path,
            telemetryPath: telemetryURL.path,
            metaPath: metaURL.path,
            config: config
        )
    }

    /// Non-blocking 60Hz hook: checks duration expiry & timestamp pacing under a fast lock,
    /// and only evaluates `telemetry` + dispatches encoding on `ps5.v3.clip.recorder` when a frame is due.
    public func appendFrameIfDue(
        pixelBuffer: CVPixelBuffer?,
        nowTs: TimeInterval,
        telemetry: @autoclosure () -> V3ClipFrameTelemetry
    ) {
        enum TickDecision {
            case ignore
            case expired(token: UInt64, wasStepMode: Bool, label: String, onExp: (@Sendable (Bool, String) -> Void)?)
            case encode(token: UInt64, pb: CVPixelBuffer)
        }

        let decision: TickDecision = stateLock.withLock {
            guard state == .recording else { return .ignore }
            let elapsed = nowTs - activeStartTs
            if elapsed >= activeConfig.durationSec {
                let tok = sessionToken
                let wasStep = activeConfig.stepMode
                let lbl = activeConfig.label
                let cb = onDurationExpired
                state = .finalizing
                timeoutWorkItem?.cancel()
                timeoutWorkItem = nil
                return .expired(token: tok, wasStepMode: wasStep, label: lbl, onExp: cb)
            }
            guard let pb = pixelBuffer else { return .ignore }
            let interval = 1.0 / Double(activeConfig.fps)
            let jitterTol = min(0.0075, interval * 0.45)
            if activeHasScheduledFrame && nowTs < (activeNextDueTs - jitterTol) {
                return .ignore
            }
            // Backpressure guard so stalled I/O never accumulates CVPixelBuffers in RAM
            if pendingFramesInFlight >= 20 {
                return .ignore
            }
            activeHasScheduledFrame = true
            if activeNextDueTs <= 0 || nowTs > (activeNextDueTs + interval) {
                activeNextDueTs = nowTs + interval
            } else {
                activeNextDueTs += interval
            }
            pendingFramesInFlight += 1
            return .encode(token: sessionToken, pb: pb)
        }

        switch decision {
        case .ignore:
            return
        case .expired(let token, let wasStepMode, let label, let onExp):
            onExp?(wasStepMode, label)
            queue.async { [weak self] in
                self?.finalizeOnQueue(expectedToken: token, stopReason: "duration_reached")
            }
        case .encode(let token, let pb):
            let snap = telemetry()
            queue.async { [weak self] in
                self?.encodeFrameOnQueue(expectedToken: token, pixelBuffer: pb, nowTs: nowTs, telemetry: snap)
            }
        }
    }

    /// Stage-5.6.5 non-blocking stereo PCM audio hook fed from `chiaki_bridge_set_audio_cb`.
    /// Safely drops packets arriving before first video frame or after stop; never blocks or fails video recording.
    public func appendAudioPCM(
        pcm: UnsafePointer<Int16>,
        samplesPerChannel: Int,
        channels: UInt32,
        sampleRate: UInt32,
        nowTs: TimeInterval = Date().timeIntervalSinceReferenceDate
    ) {
        guard samplesPerChannel > 0, channels > 0, sampleRate > 0 else { return }
        let tokenOpt: UInt64? = stateLock.withLock {
            guard state == .recording, pendingAudioPacketsInFlight < 48 else { return nil }
            pendingAudioPacketsInFlight += 1
            return sessionToken
        }
        guard let token = tokenOpt else { return }

        let byteCount = samplesPerChannel * Int(channels) * MemoryLayout<Int16>.size
        let pcmCopy = Data(bytes: pcm, count: byteCount)

        queue.async { [weak self] in
            guard let self else { return }
            defer {
                self.stateLock.withLock {
                    if self.pendingAudioPacketsInFlight > 0 { self.pendingAudioPacketsInFlight -= 1 }
                }
            }
            let stillActive: Bool = self.stateLock.withLock {
                self.sessionToken == token && self.state == .recording
            }
            // Drop pre-video / post-stop audio safely so video AVAssetWriter session is NEVER disturbed!
            guard stillActive,
                  let writer = self.assetWriter,
                  let aInput = self.audioInput,
                  self.encodedFrameCount > 0,
                  self.firstFrameTs > 0,
                  writer.status == .writing,
                  aInput.isReadyForMoreMediaData else {
                return
            }

            if self.audioFormatDescription == nil {
                var asbd = AudioStreamBasicDescription(
                    mSampleRate: Float64(sampleRate),
                    mFormatID: kAudioFormatLinearPCM,
                    mFormatFlags: kLinearPCMFormatFlagIsSignedInteger | kLinearPCMFormatFlagIsPacked,
                    mBytesPerPacket: channels * 2,
                    mFramesPerPacket: 1,
                    mBytesPerFrame: channels * 2,
                    mChannelsPerFrame: channels,
                    mBitsPerChannel: 16,
                    mReserved: 0
                )
                var fmt: CMAudioFormatDescription?
                if CMAudioFormatDescriptionCreate(
                    allocator: kCFAllocatorDefault,
                    asbd: &asbd,
                    layoutSize: 0,
                    layout: nil,
                    magicCookieSize: 0,
                    magicCookie: nil,
                    extensions: nil,
                    formatDescriptionOut: &fmt
                ) == noErr {
                    self.audioFormatDescription = fmt
                }
            }
            guard let fmtDesc = self.audioFormatDescription else { return }

            var blockBuffer: CMBlockBuffer?
            let st1 = CMBlockBufferCreateWithMemoryBlock(
                allocator: kCFAllocatorDefault,
                memoryBlock: nil,
                blockLength: byteCount,
                blockAllocator: kCFAllocatorDefault,
                customBlockSource: nil,
                offsetToData: 0,
                dataLength: byteCount,
                flags: 0,
                blockBufferOut: &blockBuffer
            )
            guard st1 == kCMBlockBufferNoErr, let bb = blockBuffer else { return }

            let st2 = pcmCopy.withUnsafeBytes { raw in
                guard let base = raw.baseAddress else { return OSStatus(-1) }
                return CMBlockBufferReplaceDataBytes(
                    with: base,
                    blockBuffer: bb,
                    offsetIntoDestination: 0,
                    dataLength: byteCount
                )
            }
            guard st2 == kCMBlockBufferNoErr else { return }

            let srScale = CMTimeScale(sampleRate)
            let wallSec = max(0.0, nowTs - self.firstFrameTs)
            if self.audioPacketCount == 0 {
                self.audioStartOffsetPTS = CMTime(seconds: wallSec, preferredTimescale: srScale)
                self.audioSampleIndex = 0
            }
            var pts = CMTimeAdd(self.audioStartOffsetPTS, CMTime(value: self.audioSampleIndex, timescale: srScale))
            // Keep monotonic and gently resync if wall-clock jumps forward > 0.25s (e.g. packet pause)
            if wallSec > pts.seconds + 0.25 {
                let resynced = CMTime(seconds: wallSec, preferredTimescale: srScale)
                if !self.lastAudioPTS.isValid || CMTimeCompare(resynced, self.lastAudioPTS) > 0 {
                    self.audioStartOffsetPTS = resynced
                    self.audioSampleIndex = 0
                    pts = resynced
                }
            }
            if self.lastAudioPTS.isValid && CMTimeCompare(pts, self.lastAudioPTS) <= 0 {
                pts = CMTimeAdd(self.lastAudioPTS, CMTime(value: 1, timescale: srScale))
            }

            var timing = CMSampleTimingInfo(
                duration: CMTime(value: 1, timescale: srScale),
                presentationTimeStamp: pts,
                decodeTimeStamp: .invalid
            )
            var sampleBuffer: CMSampleBuffer?
            let st3 = CMSampleBufferCreate(
                allocator: kCFAllocatorDefault,
                dataBuffer: bb,
                dataReady: true,
                makeDataReadyCallback: nil,
                refcon: nil,
                formatDescription: fmtDesc,
                sampleCount: samplesPerChannel,
                sampleTimingEntryCount: 1,
                sampleTimingArray: &timing,
                sampleSizeEntryCount: 0,
                sampleSizeArray: nil,
                sampleBufferOut: &sampleBuffer
            )
            guard st3 == noErr, let sb = sampleBuffer else { return }

            if aInput.append(sb) {
                self.audioSampleIndex += Int64(samplesPerChannel)
                self.audioPacketCount += 1
                self.lastAudioPTS = CMTimeAdd(pts, CMTime(value: Int64(samplesPerChannel), timescale: srScale))
            }
        }
    }

    /// Immediately stops an active clip recording and awaits finalized `clip.mp4` + `meta.json`.
    public func stop(stopReason: String = "manual_stop") async -> (meta: V3LiveClipMeta?, wasRecording: Bool, wasStepMode: Bool) {
        enum StopAction {
            case alreadyIdle(V3LiveClipMeta?)
            case waitForFinalizing(wasStepMode: Bool)
            case beginFinalize(token: UInt64, wasStepMode: Bool)
        }

        let action: StopAction = stateLock.withLock {
            switch state {
            case .idle:
                return .alreadyIdle(lastMeta)
            case .finalizing:
                return .waitForFinalizing(wasStepMode: activeConfig.stepMode)
            case .recording:
                state = .finalizing
                timeoutWorkItem?.cancel()
                timeoutWorkItem = nil
                return .beginFinalize(token: sessionToken, wasStepMode: activeConfig.stepMode)
            }
        }

        switch action {
        case .alreadyIdle(let prev):
            return (prev, false, false)
        case .waitForFinalizing(let wasStep):
            let meta = await withCheckedContinuation { (cont: CheckedContinuation<V3LiveClipMeta, Never>) in
                let immediate: V3LiveClipMeta? = stateLock.withLock {
                    if state == .idle, let m = lastMeta {
                        return m
                    }
                    finishWaiters.append(cont)
                    return nil
                }
                if let m = immediate {
                    cont.resume(returning: m)
                }
            }
            return (meta, true, wasStep)
        case .beginFinalize(let token, let wasStep):
            let meta = await withCheckedContinuation { (cont: CheckedContinuation<V3LiveClipMeta, Never>) in
                stateLock.withLock {
                    finishWaiters.append(cont)
                }
                queue.async { [weak self] in
                    self?.finalizeOnQueue(expectedToken: token, stopReason: stopReason)
                }
            }
            return (meta, true, wasStep)
        }
    }

    /// Snapshot dictionary served by `GET /api/v3/clip/status`.
    public func statusDictionary() -> [String: Any] {
        stateLock.withLock {
            let nowTs = Date().timeIntervalSinceReferenceDate
            let isRec = (state == .recording)
            let isFin = (state == .finalizing)
            let elapsed: Double = (isRec || isFin) ? max(0.0, nowTs - activeStartTs) : 0.0
            var dict: [String: Any] = [
                "ok": true,
                "recording": isRec,
                "finalizing": isFin,
                "elapsedSec": Self.safeRound(elapsed, decimals: 3),
                "targetDurationSec": Self.safeRound(activeConfig.durationSec, decimals: 3),
                "fps": activeConfig.fps,
                "frameCount": atomicFrameCount,
                "divergenceFrames": atomicDivergenceFrames,
                "label": (isRec || isFin) ? activeConfig.label : (lastMeta?.label ?? ""),
                "sampleMode": (isRec || isFin) ? activeConfig.sampleMode : (lastMeta?.sampleMode ?? "audit"),
                "stepMode": (isRec || isFin) ? activeConfig.stepMode : (lastMeta?.stepMode ?? false),
                "lastClipPath": lastClipPath,
                "lastMeta": lastMeta?.toDictionary() ?? NSNull()
            ]
            if isRec || isFin, let clipURL = activeClipURL {
                dict["clipPath"] = clipURL.path
            }
            return dict
        }
    }

    // MARK: - Private Serial Queue Implementation

    private func triggerDurationExpiredIfStillActive(expectedToken: UInt64) {
        let expired: (Bool, Bool, String, (@Sendable (Bool, String) -> Void)?) = stateLock.withLock {
            guard state == .recording, sessionToken == expectedToken else {
                return (false, false, "", nil)
            }
            state = .finalizing
            timeoutWorkItem = nil
            return (true, activeConfig.stepMode, activeConfig.label, onDurationExpired)
        }
        guard expired.0 else { return }
        expired.3?(expired.1, expired.2)
        finalizeOnQueue(expectedToken: expectedToken, stopReason: "duration_reached")
    }

    private func ensureWriterInitializedOnQueue(pixelBuffer: CVPixelBuffer, clipURL: URL, config: V3LiveClipConfig) -> Bool {
        if assetWriter != nil { return true }
        if writerInitError != nil { return false }

        let w = CVPixelBufferGetWidth(pixelBuffer)
        let h = CVPixelBufferGetHeight(pixelBuffer)
        let pixFmt = CVPixelBufferGetPixelFormatType(pixelBuffer)
        guard w >= 16, h >= 16 else {
            writerInitError = "Invalid CVPixelBuffer dimensions \(w)x\(h)"
            return false
        }

        do {
            let writer = try AVAssetWriter(outputURL: clipURL, fileType: .mp4)
            let bitrate = max(500_000, min(10_000_000, Int(Double(w * h) * Double(config.fps) * 0.16)))
            let videoSettings: [String: Any] = [
                AVVideoCodecKey: AVVideoCodecType.h264,
                AVVideoWidthKey: w,
                AVVideoHeightKey: h,
                AVVideoCompressionPropertiesKey: [
                    AVVideoAverageBitRateKey: bitrate,
                    AVVideoExpectedSourceFrameRateKey: config.fps,
                    AVVideoMaxKeyFrameIntervalKey: max(1, config.fps),
                    AVVideoProfileLevelKey: AVVideoProfileLevelH264MainAutoLevel
                ]
            ]
            let input = AVAssetWriterInput(mediaType: .video, outputSettings: videoSettings)
            input.expectsMediaDataInRealTime = true

            let sourceAttrs: [String: Any] = [
                kCVPixelBufferPixelFormatTypeKey as String: pixFmt,
                kCVPixelBufferWidthKey as String: w,
                kCVPixelBufferHeightKey as String: h
            ]
            let adaptor = AVAssetWriterInputPixelBufferAdaptor(
                assetWriterInput: input,
                sourcePixelBufferAttributes: sourceAttrs
            )

            guard writer.canAdd(input) else {
                writerInitError = "AVAssetWriter cannot add H.264 video input"
                return false
            }
            writer.add(input)

            // Stage-5.6.5: Stereo AAC 48kHz 128kbps audio track (non-fatal if audio input cannot be added)
            let audioSettings: [String: Any] = [
                AVFormatIDKey: kAudioFormatMPEG4AAC,
                AVSampleRateKey: 48_000,
                AVNumberOfChannelsKey: 2,
                AVEncoderBitRateKey: 128_000
            ]
            let aInput = AVAssetWriterInput(mediaType: .audio, outputSettings: audioSettings)
            aInput.expectsMediaDataInRealTime = true
            if writer.canAdd(aInput) {
                writer.add(aInput)
                self.audioInput = aInput
            } else {
                self.audioInput = nil
            }
            self.audioFormatDescription = nil
            self.audioStartOffsetPTS = .zero
            self.audioSampleIndex = 0
            self.audioPacketCount = 0
            self.lastAudioPTS = .invalid

            guard writer.startWriting() else {
                writerInitError = writer.error?.localizedDescription ?? "AVAssetWriter startWriting failed"
                return false
            }
            writer.startSession(atSourceTime: .zero)

            self.assetWriter = writer
            self.videoInput = input
            self.pixelBufferAdaptor = adaptor
            self.encodedWidth = w
            self.encodedHeight = h
            return true
        } catch {
            writerInitError = error.localizedDescription
            return false
        }
    }

    private func encodeFrameOnQueue(
        expectedToken: UInt64,
        pixelBuffer: CVPixelBuffer,
        nowTs: TimeInterval,
        telemetry: V3ClipFrameTelemetry
    ) {
        defer {
            stateLock.withLock {
                if pendingFramesInFlight > 0 { pendingFramesInFlight -= 1 }
            }
        }

        let (validSession, clipURLOpt, config): (Bool, URL?, V3LiveClipConfig) = stateLock.withLock {
            guard sessionToken == expectedToken, state != .idle else {
                return (false, nil, activeConfig)
            }
            return (true, activeClipURL, activeConfig)
        }
        guard validSession, let clipURL = clipURLOpt else { return }

        guard ensureWriterInitializedOnQueue(pixelBuffer: pixelBuffer, clipURL: clipURL, config: config),
              let writer = assetWriter,
              let input = videoInput,
              let adaptor = pixelBufferAdaptor,
              writer.status == .writing,
              input.isReadyForMoreMediaData else {
            return
        }

        // Skip if stream resolution changed mid-clip
        if CVPixelBufferGetWidth(pixelBuffer) != encodedWidth || CVPixelBufferGetHeight(pixelBuffer) != encodedHeight {
            return
        }

        let frameIdx = encodedFrameCount
        let tSec: Double
        var pts: CMTime
        if frameIdx == 0 {
            firstFrameTs = nowTs
            tSec = 0.0
            pts = .zero
        } else {
            tSec = max(0.001, nowTs - firstFrameTs)
            pts = CMTime(seconds: tSec, preferredTimescale: 6000)
            if lastPTS.isValid && CMTimeCompare(pts, lastPTS) <= 0 {
                pts = CMTimeAdd(lastPTS, CMTime(value: 1, timescale: 6000))
            }
        }

        guard adaptor.append(pixelBuffer, withPresentationTime: pts) else {
            if let err = writer.error {
                writerInitError = err.localizedDescription
            }
            return
        }

        encodedFrameCount += 1
        lastFrameTs = nowTs
        lastPTS = pts
        if telemetry.divergenceDetected {
            divergenceFrames += 1
        }
        stateCounts[telemetry.s1State, default: 0] += 1

        // Append 1 JSON line to telemetry.jsonl (includes full Stage-4 V3.3 + Stage-2 + Stage-3 model outputs!)
        var record = telemetry.toDictionary()
        record["frameIdx"] = frameIdx
        record["tSec"] = Self.safeRound(tSec, decimals: 4)
        if let fh = telemetryHandle,
           let jsonData = try? JSONSerialization.data(withJSONObject: record, options: [.sortedKeys]) {
            var line = jsonData
            line.append(0x0A) // '\n'
            try? fh.write(contentsOf: line)
        }

        let newCount = encodedFrameCount
        let newDiv = divergenceFrames
        stateLock.withLock {
            if sessionToken == expectedToken {
                atomicFrameCount = newCount
                atomicDivergenceFrames = newDiv
            }
        }
    }

    private func finalizeOnQueue(expectedToken: UInt64, stopReason: String) {
        let context: (valid: Bool, config: V3LiveClipConfig, clipDir: URL?, clipURL: URL?, telemetryURL: URL?, metaURL: URL?, startTs: TimeInterval) = stateLock.withLock {
            guard sessionToken == expectedToken, state == .finalizing else {
                return (false, activeConfig, nil, nil, nil, nil, 0)
            }
            return (true, activeConfig, activeClipDir, activeClipURL, activeTelemetryURL, activeMetaURL, activeStartTs)
        }
        guard context.valid else { return }

        if let fh = telemetryHandle {
            try? fh.synchronize()
            try? fh.close()
            telemetryHandle = nil
        }

        let frameCount = encodedFrameCount
        let actualDur: Double = {
            if frameCount >= 2 && lastFrameTs > firstFrameTs {
                return lastFrameTs - firstFrameTs
            } else if frameCount == 1 {
                return 1.0 / Double(context.config.fps)
            } else {
                return max(0.0, Date().timeIntervalSinceReferenceDate - context.startTs)
            }
        }()

        let writer = assetWriter
        let input = videoInput
        let aInput = audioInput
        let hadAudioPackets = (audioPacketCount > 0)
        assetWriter = nil
        videoInput = nil
        audioInput = nil
        audioFormatDescription = nil
        pixelBufferAdaptor = nil

        if let writer, writer.status == .writing, frameCount > 0 {
            input?.markAsFinished()
            aInput?.markAsFinished()
            let tailPad = 1.0 / Double(context.config.fps)
            let lastSec = lastPTS.isValid ? lastPTS.seconds : actualDur
            let endPTS = CMTime(seconds: max(actualDur, lastSec + tailPad), preferredTimescale: 6000)
            writer.endSession(atSourceTime: endPTS)
            writer.finishWriting { [weak self] in
                guard let self else { return }
                let finishErr = (writer.status == .completed)
                    ? nil
                    : (writer.error?.localizedDescription ?? "AVAssetWriter status=\(writer.status.rawValue)")
                self.queue.async {
                    self.completeFinalizationOnQueue(
                        expectedToken: expectedToken,
                        config: context.config,
                        clipDir: context.clipDir,
                        clipURL: context.clipURL,
                        telemetryURL: context.telemetryURL,
                        metaURL: context.metaURL,
                        frameCount: frameCount,
                        durationSec: actualDur,
                        stopReason: stopReason,
                        hasAudio: hadAudioPackets,
                        error: finishErr
                    )
                }
            }
        } else {
            writer?.cancelWriting()
            let errText = writerInitError ?? (frameCount == 0 ? "No video frames received during recording window" : "AVAssetWriter not in writing state")
            completeFinalizationOnQueue(
                expectedToken: expectedToken,
                config: context.config,
                clipDir: context.clipDir,
                clipURL: context.clipURL,
                telemetryURL: context.telemetryURL,
                metaURL: context.metaURL,
                frameCount: frameCount,
                durationSec: actualDur,
                stopReason: stopReason,
                hasAudio: false,
                error: errText
            )
        }
    }

    private func completeFinalizationOnQueue(
        expectedToken: UInt64,
        config: V3LiveClipConfig,
        clipDir: URL?,
        clipURL: URL?,
        telemetryURL: URL?,
        metaURL: URL?,
        frameCount: Int,
        durationSec: Double,
        stopReason: String,
        hasAudio: Bool,
        error: String?
    ) {
        let clipPath = clipURL?.path ?? ""
        let telemetryPath = telemetryURL?.path ?? ""
        let metaPath = metaURL?.path ?? ""
        let folderPath = clipDir?.path ?? ""
        let ok = (error == nil) && frameCount > 0 && FileManager.default.fileExists(atPath: clipPath)

        let meta = V3LiveClipMeta(
            ok: ok,
            clipPath: clipPath,
            telemetryPath: telemetryPath,
            metaPath: metaPath,
            folderPath: folderPath,
            frameCount: frameCount,
            durationSec: durationSec,
            targetDurationSec: config.durationSec,
            fps: config.fps,
            width: encodedWidth,
            height: encodedHeight,
            label: config.label,
            sampleMode: config.sampleMode,
            stepMode: config.stepMode,
            divergenceFrames: divergenceFrames,
            stateCounts: stateCounts,
            stopReason: stopReason,
            createdAtISO: ISO8601DateFormatter().string(from: Date()),
            hasAudio: hasAudio,
            error: error
        )

        if let metaURL,
           let metaData = try? JSONSerialization.data(withJSONObject: meta.toDictionary(), options: [.prettyPrinted, .sortedKeys]) {
            try? metaData.write(to: metaURL, options: .atomic)
        }

        let (waiters, onFin): ([CheckedContinuation<V3LiveClipMeta, Never>], (@Sendable (V3LiveClipMeta) -> Void)?) = stateLock.withLock {
            guard sessionToken == expectedToken else { return ([], nil) }
            lastMeta = meta
            if meta.ok {
                lastClipPath = meta.clipPath
            }
            atomicFrameCount = frameCount
            atomicDivergenceFrames = divergenceFrames
            state = .idle
            activeClipDir = nil
            activeClipURL = nil
            activeTelemetryURL = nil
            activeMetaURL = nil
            timeoutWorkItem?.cancel()
            timeoutWorkItem = nil
            let w = finishWaiters
            finishWaiters.removeAll()
            let cb = onFinished
            onFinished = nil
            onDurationExpired = nil
            return (w, cb)
        }

        for waiter in waiters {
            waiter.resume(returning: meta)
        }
        onFin?(meta)
    }
}
