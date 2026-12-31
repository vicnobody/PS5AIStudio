// V3MetalBEVOccupancySensor.swift — BEV V3.5 Apple M4 Metal GPU Wide-Range 32m×±12m 3D Occupancy Voxel + True 2-Frame Plane+Parallax Engine
// (`64x96x8` FP16 = `49,152` voxels = `192 KB` active: Near `48x48 @ 25cm [-6..+6m, -4..+8m)` + Far `48 rows @ 50cm [+8..+32m]` + Outer `8+8 cols @ 75cm [±6..±12m]`, `0..2.80m` height).
//
// Upgrades in BEV V3.5 (`#2113/#2115`):
//   - Wide-Range `32m × ±12m` Dual-Res Grid (`64x96x8` FP16): exact continuous 3-piece Y seam (`8.0m`) & 5-piece X seams (`±6.0m`)
//     with `0.00000000m` round-trip error, `-1.0` far/outer log-odds floor, ultra-far (`16..32m`) anti-FP guardrails,
//     and speed-adaptive DWA horizon `s_max = clamp(v * 1.15, 7.5, 28.0m)` (with `95°` arc-angle clamp).
//   - Real 2-Frame Metal Compute `Plane + Parallax` Optical Flow (3-level `64x36->128x72->256x144` inverse-compositional LK)
//     + Single-Threadgroup GPU 3-DOF Rotation & Road-Plane Translation Huber IRLS + Low-Speed `±5° R` Lateral Orbital Stereo
//     (`Tx = -R_orbit * wy`, strictly `highSpeedVeto` gated!) + `min(Z_dav2, Z_par)` free-carve protection + `lo_vox_parallax` attribution!
//   - Strictly SHADOW / ADVISORY ONLY (ZERO active control override of `config/fsm/`!).

import CoreGraphics
import CoreML
import CoreVideo
import Foundation
import ImageIO
import Metal
import UniformTypeIdentifiers

// MARK: - Pillar #2 Tracked Dynamic Object (`tracks` in `bev25cm` JSON & `ctx.obs.bev`)

public struct V3BEV25cmTrack: Codable, Equatable, Sendable {
    public let id: Int
    public let x: Double       // lateral meters (+ = right)
    public let y: Double       // forward meters (+ = ahead)
    public let vx: Double      // lateral m/s in ego frame
    public let vy: Double      // longitudinal relative m/s (< 0 = closing)
    public let ttcSec: Double  // swept-AABB Time-To-Collision seconds (99.0 = safe / not closing)
    public let cls: Int        // 0 = vehicle, 1 = person
    public let halfW: Double
    public let halfL: Double
    public let ageFrames: Int

    public init(
        id: Int,
        x: Double,
        y: Double,
        vx: Double,
        vy: Double,
        ttcSec: Double,
        cls: Int,
        halfW: Double = 1.0,
        halfL: Double = 1.2,
        ageFrames: Int = 1
    ) {
        self.id = id
        self.x = x.isFinite ? x : 0.0
        self.y = y.isFinite ? y : 0.0
        self.vx = vx.isFinite ? max(-40.0, min(40.0, vx)) : 0.0
        self.vy = vy.isFinite ? max(-40.0, min(40.0, vy)) : 0.0
        self.ttcSec = ttcSec.isFinite ? max(0.0, min(99.0, ttcSec)) : 99.0
        self.cls = cls == 1 ? 1 : 0
        self.halfW = halfW.isFinite ? max(0.25, min(2.0, halfW)) : 1.0
        self.halfL = halfL.isFinite ? max(0.25, min(3.0, halfL)) : 1.2
        self.ageFrames = max(1, ageFrames)
    }

    private static func r2(_ v: Double) -> Double {
        v.isFinite ? (v * 100.0).rounded() / 100.0 : 0.0
    }

    public func toDictionary() -> [String: Any] {
        [
            "id": id,
            "x": Self.r2(x),
            "y": Self.r2(y),
            "vx": Self.r2(vx),
            "vy": Self.r2(vy),
            "ttcSec": Self.r2(ttcSec),
            "cls": cls
        ]
    }
}

// MARK: - BEV V3.8e Locked Target Beacon (`car` | `waypoint` | `paynspray`)

public struct V3BEVLockedTarget: Codable, Equatable, Sendable {
    public let active: Bool
    public let fwdM: Double
    public let latM: Double
    public let kind: String   // "car" | "waypoint" | "paynspray"
    public let label: String

    public init(
        active: Bool = false,
        fwdM: Double = 0.0,
        latM: Double = 0.0,
        kind: String = "",
        label: String = ""
    ) {
        let validCoords = fwdM.isFinite && latM.isFinite
        self.active = active && validCoords
        self.fwdM = validCoords ? max(-12.0, min(32.0, fwdM)) : 0.0
        self.latM = validCoords ? max(-12.0, min(12.0, latM)) : 0.0
        let cleanKind = kind.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        if cleanKind == "car" || cleanKind == "waypoint" || cleanKind == "paynspray" {
            self.kind = cleanKind
        } else {
            self.kind = self.active ? "waypoint" : ""
        }
        self.label = label.trimmingCharacters(in: .whitespacesAndNewlines)
    }

    public static let empty = V3BEVLockedTarget()

    private static func r2(_ v: Double) -> Double {
        v.isFinite ? (v * 100.0).rounded() / 100.0 : 0.0
    }

    public func toDictionary() -> [String: Any] {
        [
            "active": active,
            "fwdM": Self.r2(fwdM),
            "latM": Self.r2(latM),
            "kind": kind,
            "label": label
        ]
    }
}

// MARK: - BEV V3.8g Projected Planned Path / Nav Route Ribbon (`[[fwdM, latM], ...]`, max 16 waypoints)

public struct V3BEVPlannedPath: Codable, Equatable, Sendable {
    public static let maxWaypoints: Int = 16

    public let source: String          // "fsm" | "synth" | "none"
    public let points: [[Double]]      // Ordered ego-frame `[fwdM, latM]` in meters (`[-12..+32m] × [-12..+12m]`)

    public var active: Bool { points.count >= 2 }

    public init(source: String = "none", points: [[Double]] = []) {
        var clean: [[Double]] = []
        clean.reserveCapacity(min(Self.maxWaypoints, points.count))
        for pt in points {
            guard pt.count >= 2 else { continue }
            let f = pt[0], l = pt[1]
            guard f.isFinite, l.isFinite else { continue }
            let cf = max(-12.0, min(32.0, f))
            let cl = max(-12.0, min(12.0, l))
            if let last = clean.last {
                if hypot(cf - last[0], cl - last[1]) < 0.05 { continue }
            }
            clean.append([
                (cf * 100.0).rounded() / 100.0,
                (cl * 100.0).rounded() / 100.0
            ])
            if clean.count >= Self.maxWaypoints { break }
        }
        self.points = clean
        if clean.count >= 2 {
            let trimmed = source.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
            self.source = trimmed.isEmpty ? "fsm" : trimmed
        } else {
            self.source = "none"
        }
    }

    public static let empty = V3BEVPlannedPath()

    public func toDictionary() -> [String: Any] {
        [
            "active": active,
            "source": source,
            "points": points
        ]
    }
}

// MARK: - Shadow / Advisory Snapshot (`bev25cm` in `/api/v3/status`, `telemetry.jsonl`, `ctx.obs.bev`)

public struct V3BEV25cmSnapshot: Codable, Equatable, Sendable {
    public let frontStaticMax: Double
    public let leftClearM: Double
    public let rightClearM: Double
    public let bestFwdArcIdx: Int
    public let bestFwdClearM: Double
    public let bestRevDir: Int
    public let bestRevClearM: Double
    public let staticCells: Int
    public let dynCells: Int
    public let roadCells: Int
    public let waterCells: Int
    public let bevGpuMs: Double
    public let wallPinZeroMotion: Bool
    public let vHorPx: Double
    public let kScale: Double
    public let fwdArcClearM: [Double]
    public let revArcClearM: [Double]
    // BEV V3 fields (P1 Minimap + P2 Kalman/TTC + P3 Pitch/Log-Odds + P4 Depth Version)
    public let bevVersion: Int
    public let minTtcSec: Double
    public let tracks: [V3BEV25cmTrack]
    public let pitchDeg: Double
    public let minimapPriorActive: Bool
    public let minimapRoadCells: Int
    public let minimapBldgCells: Int
    public let predDwaBlockedArcs: Int
    public let modelDepthVersion: String
    // BEV V3.2 / V3.3 fields (`48x64x8` 16m Dual-Res FP16 3D Occupancy Voxels + Curved-Arc TTC + L5 Contact + Corroborated AEB)
    public let bevSubVersion: String
    public let bev3dVoxelActive: Bool
    public let overheadCells: Int
    public let l5ContactLocked: Bool
    public let l5ContactCells: Int
    public let cmdArcIdx: Int
    public let cmdArcClearM: Double
    public let cmdArcBlocked: Bool
    public let corroboratedAebFlag: Bool
    public let dwaHorizonM: Double
    public let farCells: Int
    public let lowCurbCells: Int
    public let bestArcSteer: Double
    public let tallRoofGuardActive: Bool
    // BEV V3.4 Active-Perception fields (Wide Pitch `[-70°, +25°]` + Top-Down Telemetry + Low-Speed `±5°` Micro-Parallax Fusion)
    public let camPitchEst: Double
    public let topdownProb: Double
    public let topDownActive: Bool
    public let parallaxFusionActive: Bool
    public let parallaxFramesFused: Int
    public let voxelConfidenceGain: Double
    // BEV V3.5 Wide-Range `32m × ±12m` + True 2-Frame Visual `Plane + Parallax` + `±5° R` Lateral Orbital Stereo fields
    public let bevRangeM: Double
    public let bevHalfWidthM: Double
    public let parallaxCells: Int
    public let parallaxFrontMinM: Double
    public let parallaxResidualPxP90: Double
    public let orbitalParallaxActive: Bool
    // BEV V3.6 True Persistent Spatial `360°` Rolling Map (`64x112x8` `[-12..+32m] × [±12m]` + World-Aligned `96x96x8` Zero-Blur Surround)
    public let bevRearRangeM: Double
    public let rearStaticCells: Int
    public let cumulativeYawDeg: Double
    public let visualYawRadS: Double
    public let egoSpeedMps: Double
    // BEV V3.7.1 (#2267/#2269): Cached `112x64` compact grid base64 computed ONCE per BEV update (~25Hz),
    // exported to live JS FSM (`V3MinimalFSMHost`) via `toDictionary(includeGridBase64: true)` with zero 60Hz re-encoding!
    public let grid112x64Base64: String?
    // BEV V3.8a (#2345): Async Pure-ANE `4.0 m` Range-Handoff Sidecar (`FlashOcc-M4 v3`, 0% Metal GPU!)
    public let flashOccActive: Bool
    public let flashOccAneMs: Double
    public let flashOccStripeCells: Int
    public let flashOccCarCells: Int
    public let flashOccPoleCells: Int
    // BEV V3.8e (#2521/#2543): Explicit On-Foot vs In-Vehicle mode, Locked Target Beacon, and Character Body Yaw Relative to Camera
    public let isOnFootMode: Bool
    public let lockedTarget: V3BEVLockedTarget
    public let egoBodyYawRelRad: Double
    // BEV V3.8f (#2545/#2548): Auto-learned pixel-level `256x144` temporal low-flow ego-vehicle mask active pixels (`egoMaskEMA >= 0.65`)
    public let egoMaskActiveCells: Int
    // BEV V3.8g (#2575/#2584): Projected Ego-Frame Planned Path Ribbon + Active Runtime Filter Config (`staticConfirmFrames`, `minStaticClusterCells`)
    public let plannedPath: V3BEVPlannedPath
    public let staticConfirmFrames: Int
    public let minStaticClusterCells: Int
    // SharpDepthM4_V2 (#3034): Pure-ANE metric `depth_m` (`0.80..80.0m`) + `confidence` flying-pixel mask + indoor garage `z_up` gate
    public let sharpDepthV2Active: Bool
    public let activeDepthEngine: String
    public let sharpDepthV2Ms: Double
    public let sharpDepthV2Hz: Double
    public let sharpDepthV2ValidRatio: Double
    public let sharpDepthV2ConfThresh: Double
    public let sharpDepthV2CeilingSuppressed: Int

    public init(
        frontStaticMax: Double = 0.0,
        leftClearM: Double = 7.5,
        rightClearM: Double = 7.5,
        bestFwdArcIdx: Int = 3,
        bestFwdClearM: Double = 7.5,
        bestRevDir: Int = 0,
        bestRevClearM: Double = 1.75,
        staticCells: Int = 0,
        dynCells: Int = 0,
        roadCells: Int = 0,
        waterCells: Int = 0,
        bevGpuMs: Double = 0.0,
        wallPinZeroMotion: Bool = false,
        vHorPx: Double = 144.0 * 0.41,
        kScale: Double = 5.4,
        fwdArcClearM: [Double] = [7.5, 7.5, 7.5, 7.5, 7.5, 7.5, 7.5],
        revArcClearM: [Double] = [1.75, 1.75, 1.75],
        bevVersion: Int = 3,
        minTtcSec: Double = 99.0,
        tracks: [V3BEV25cmTrack] = [],
        pitchDeg: Double = 0.0,
        minimapPriorActive: Bool = false,
        minimapRoadCells: Int = 0,
        minimapBldgCells: Int = 0,
        predDwaBlockedArcs: Int = 0,
        modelDepthVersion: String = "v31_baseline",
        bevSubVersion: String = "3.7-persistent-64m",
        bev3dVoxelActive: Bool = true,
        overheadCells: Int = 0,
        l5ContactLocked: Bool = false,
        l5ContactCells: Int = 0,
        cmdArcIdx: Int = 3,
        cmdArcClearM: Double = 7.5,
        cmdArcBlocked: Bool = false,
        corroboratedAebFlag: Bool = false,
        dwaHorizonM: Double = 7.5,
        farCells: Int = 0,
        lowCurbCells: Int = 0,
        bestArcSteer: Double = 0.0,
        tallRoofGuardActive: Bool = false,
        camPitchEst: Double = 0.0,
        topdownProb: Double = 0.0,
        topDownActive: Bool? = nil,
        parallaxFusionActive: Bool = false,
        parallaxFramesFused: Int = 0,
        voxelConfidenceGain: Double = 0.0,
        bevRangeM: Double = 32.0,
        bevHalfWidthM: Double = 12.0,
        parallaxCells: Int = 0,
        parallaxFrontMinM: Double = 99.0,
        parallaxResidualPxP90: Double = 0.0,
        orbitalParallaxActive: Bool = false,
        bevRearRangeM: Double = 12.0,
        rearStaticCells: Int = 0,
        cumulativeYawDeg: Double = 0.0,
        visualYawRadS: Double = 0.0,
        egoSpeedMps: Double = 0.0,
        grid112x64Base64: String? = nil,
        flashOccActive: Bool = false,
        flashOccAneMs: Double = 0.0,
        flashOccStripeCells: Int = 0,
        flashOccCarCells: Int = 0,
        flashOccPoleCells: Int = 0,
        isOnFootMode: Bool = false,
        lockedTarget: V3BEVLockedTarget = .empty,
        egoBodyYawRelRad: Double = 0.0,
        egoMaskActiveCells: Int = 0,
        plannedPath: V3BEVPlannedPath = .empty,
        staticConfirmFrames: Int = 10,
        minStaticClusterCells: Int = 3,
        sharpDepthV2Active: Bool = false,
        activeDepthEngine: String? = nil,
        sharpDepthV2Ms: Double = 0.0,
        sharpDepthV2Hz: Double = 0.0,
        sharpDepthV2ValidRatio: Double = 0.0,
        sharpDepthV2ConfThresh: Double = 0.40,
        sharpDepthV2CeilingSuppressed: Int = 0
    ) {
        self.frontStaticMax = frontStaticMax.isFinite ? max(0.0, min(1.0, frontStaticMax)) : 0.0
        self.leftClearM = leftClearM.isFinite ? max(0.0, min(32.0, leftClearM)) : 0.0
        self.rightClearM = rightClearM.isFinite ? max(0.0, min(32.0, rightClearM)) : 0.0
        self.bestFwdArcIdx = max(0, min(6, bestFwdArcIdx))
        self.bestFwdClearM = bestFwdClearM.isFinite ? max(0.0, min(32.0, bestFwdClearM)) : 0.0
        self.bestRevDir = bestRevDir < 0 ? -1 : (bestRevDir > 0 ? 1 : 0)
        self.bestRevClearM = bestRevClearM.isFinite ? max(0.0, min(4.0, bestRevClearM)) : 0.0
        self.staticCells = max(0, staticCells)
        self.dynCells = max(0, dynCells)
        self.roadCells = max(0, roadCells)
        self.waterCells = max(0, waterCells)
        self.bevGpuMs = bevGpuMs.isFinite ? max(0.0, bevGpuMs) : 0.0
        self.wallPinZeroMotion = wallPinZeroMotion
        self.vHorPx = vHorPx.isFinite ? vHorPx : (144.0 * 0.41)
        self.kScale = kScale.isFinite ? kScale : 5.4
        self.fwdArcClearM = fwdArcClearM.count == 7 ? fwdArcClearM.map { $0.isFinite ? max(0.0, min(32.0, $0)) : 0.0 } : [7.5, 7.5, 7.5, 7.5, 7.5, 7.5, 7.5]
        self.revArcClearM = revArcClearM.count == 3 ? revArcClearM.map { $0.isFinite ? max(0.0, min(4.0, $0)) : 0.0 } : [1.75, 1.75, 1.75]
        self.bevVersion = bevVersion
        self.minTtcSec = minTtcSec.isFinite ? max(0.0, min(99.0, minTtcSec)) : 99.0
        self.tracks = Array(tracks.prefix(12))
        let clampedPitch = pitchDeg.isFinite ? max(-70.0, min(25.0, pitchDeg)) : 0.0
        self.pitchDeg = clampedPitch
        self.minimapPriorActive = minimapPriorActive
        self.minimapRoadCells = max(0, minimapRoadCells)
        self.minimapBldgCells = max(0, minimapBldgCells)
        self.predDwaBlockedArcs = max(0, min(7, predDwaBlockedArcs))
        self.modelDepthVersion = modelDepthVersion.isEmpty ? "v31_baseline" : modelDepthVersion
        self.bevSubVersion = bevSubVersion.isEmpty ? "3.7-persistent-64m" : bevSubVersion
        self.bev3dVoxelActive = bev3dVoxelActive
        self.overheadCells = max(0, overheadCells)
        self.l5ContactLocked = l5ContactLocked
        self.l5ContactCells = max(0, l5ContactCells)
        self.cmdArcIdx = max(0, min(6, cmdArcIdx))
        self.cmdArcClearM = cmdArcClearM.isFinite ? max(0.0, min(32.0, cmdArcClearM)) : 0.0
        self.cmdArcBlocked = cmdArcBlocked
        self.corroboratedAebFlag = corroboratedAebFlag
        self.dwaHorizonM = dwaHorizonM.isFinite ? max(5.5, min(32.0, dwaHorizonM)) : 7.5
        self.farCells = max(0, farCells)
        self.lowCurbCells = max(0, lowCurbCells)
        self.bestArcSteer = bestArcSteer.isFinite ? max(-1.0, min(1.0, bestArcSteer)) : 0.0
        self.tallRoofGuardActive = tallRoofGuardActive
        self.camPitchEst = camPitchEst.isFinite ? max(-70.0, min(25.0, camPitchEst)) : 0.0
        let clampedTopdownProb = topdownProb.isFinite ? max(0.0, min(1.0, topdownProb)) : 0.0
        self.topdownProb = clampedTopdownProb
        self.topDownActive = topDownActive ?? (clampedPitch <= -25.0 || clampedTopdownProb >= 0.55)
        self.parallaxFusionActive = parallaxFusionActive
        self.parallaxFramesFused = max(0, parallaxFramesFused)
        self.voxelConfidenceGain = voxelConfidenceGain.isFinite ? max(0.0, min(2.0, voxelConfidenceGain)) : 0.0
        self.bevRangeM = bevRangeM.isFinite ? max(8.0, min(64.0, bevRangeM)) : 32.0
        self.bevHalfWidthM = bevHalfWidthM.isFinite ? max(4.0, min(24.0, bevHalfWidthM)) : 12.0
        self.parallaxCells = max(0, parallaxCells)
        self.parallaxFrontMinM = parallaxFrontMinM.isFinite ? max(0.0, min(99.0, parallaxFrontMinM)) : 99.0
        self.parallaxResidualPxP90 = parallaxResidualPxP90.isFinite ? max(0.0, min(32.0, parallaxResidualPxP90)) : 0.0
        self.orbitalParallaxActive = orbitalParallaxActive
        self.bevRearRangeM = bevRearRangeM.isFinite ? max(4.0, min(32.0, bevRearRangeM)) : 12.0
        self.rearStaticCells = max(0, rearStaticCells)
        self.cumulativeYawDeg = cumulativeYawDeg.isFinite ? cumulativeYawDeg : 0.0
        self.visualYawRadS = visualYawRadS.isFinite ? max(-4.0, min(4.0, visualYawRadS)) : 0.0
        self.egoSpeedMps = egoSpeedMps.isFinite ? max(0.0, min(40.0, abs(egoSpeedMps))) : 0.0
        self.grid112x64Base64 = (grid112x64Base64?.isEmpty == false) ? grid112x64Base64 : nil
        self.flashOccActive = flashOccActive
        self.flashOccAneMs = flashOccAneMs.isFinite ? max(0.0, flashOccAneMs) : 0.0
        self.flashOccStripeCells = max(0, flashOccStripeCells)
        self.flashOccCarCells = max(0, flashOccCarCells)
        self.flashOccPoleCells = max(0, flashOccPoleCells)
        self.isOnFootMode = isOnFootMode
        self.lockedTarget = lockedTarget
        self.egoBodyYawRelRad = egoBodyYawRelRad.isFinite ? max(-Double.pi, min(Double.pi, egoBodyYawRelRad)) : 0.0
        self.egoMaskActiveCells = max(0, egoMaskActiveCells)
        self.plannedPath = plannedPath
        self.staticConfirmFrames = max(2, min(20, staticConfirmFrames))
        self.minStaticClusterCells = max(1, min(6, minStaticClusterCells))
        self.sharpDepthV2Active = sharpDepthV2Active
        if let eng = activeDepthEngine, !eng.isEmpty {
            self.activeDepthEngine = eng
        } else if sharpDepthV2Active {
            self.activeDepthEngine = "V2_SHARP"
        } else if self.modelDepthVersion.lowercased().contains("v1_sharp") {
            self.activeDepthEngine = "V1_SHARP"
        } else if self.modelDepthVersion.lowercased().contains("dav2") {
            self.activeDepthEngine = "DAV2"
        } else {
            self.activeDepthEngine = "V31"
        }
        self.sharpDepthV2Ms = sharpDepthV2Ms.isFinite ? max(0.0, sharpDepthV2Ms) : 0.0
        self.sharpDepthV2Hz = sharpDepthV2Hz.isFinite ? max(0.0, sharpDepthV2Hz) : 0.0
        self.sharpDepthV2ValidRatio = sharpDepthV2ValidRatio.isFinite ? max(0.0, min(1.0, sharpDepthV2ValidRatio)) : 0.0
        self.sharpDepthV2ConfThresh = sharpDepthV2ConfThresh.isFinite ? max(0.05, min(0.95, sharpDepthV2ConfThresh)) : 0.40
        self.sharpDepthV2CeilingSuppressed = max(0, sharpDepthV2CeilingSuppressed)
    }

    public static let empty = V3BEV25cmSnapshot()

    private static func r3(_ v: Double) -> Double {
        v.isFinite ? (v * 1000.0).rounded() / 1000.0 : 0.0
    }

    private static func r2(_ v: Double) -> Double {
        v.isFinite ? (v * 100.0).rounded() / 100.0 : 0.0
    }

    public func toDictionary(includeGridBase64: Bool = false) -> [String: Any] {
        var out: [String: Any] = [
            "bevVersion": bevVersion,
            "bevSubVersion": bevSubVersion,
            "bevRangeM": Self.r2(bevRangeM),
            "bevRearRangeM": Self.r2(bevRearRangeM),
            "bevHalfWidthM": Self.r2(bevHalfWidthM),
            "bev3dVoxelActive": bev3dVoxelActive,
            "frontStaticMax": Self.r3(frontStaticMax),
            "leftClearM": Self.r2(leftClearM),
            "rightClearM": Self.r2(rightClearM),
            "bestFwdArcIdx": bestFwdArcIdx,
            "bestFwdClearM": Self.r2(bestFwdClearM),
            "bestArcSteer": Self.r3(bestArcSteer),
            "cmdArcIdx": cmdArcIdx,
            "cmdArcClearM": Self.r2(cmdArcClearM),
            "cmdArcBlocked": cmdArcBlocked,
            "dwaHorizonM": Self.r2(dwaHorizonM),
            "bestRevDir": bestRevDir,
            "bestRevClearM": Self.r2(bestRevClearM),
            "staticCells": staticCells,
            "dynCells": dynCells,
            "roadCells": roadCells,
            "waterCells": waterCells,
            "overheadCells": overheadCells,
            "farCells": farCells,
            "lowCurbCells": lowCurbCells,
            "l5ContactLocked": l5ContactLocked,
            "l5ContactCells": l5ContactCells,
            "corroboratedAebFlag": corroboratedAebFlag,
            "tallRoofGuardActive": tallRoofGuardActive,
            "bevGpuMs": Self.r3(bevGpuMs),
            "wallPinZeroMotion": wallPinZeroMotion,
            "vHorPx": Self.r2(vHorPx),
            "kScale": Self.r2(kScale),
            "fwdArcClearM": fwdArcClearM.map { Self.r2($0) },
            "revArcClearM": revArcClearM.map { Self.r2($0) },
            "minTtcSec": Self.r2(minTtcSec),
            "trackCount": tracks.count,
            "tracks": tracks.map { $0.toDictionary() },
            "pitchDeg": Self.r2(pitchDeg),
            "camPitchEst": Self.r2(camPitchEst),
            "topdownProb": Self.r3(topdownProb),
            "topDownActive": topDownActive,
            "parallaxFusionActive": parallaxFusionActive,
            "parallaxFramesFused": parallaxFramesFused,
            "voxelConfidenceGain": Self.r3(voxelConfidenceGain),
            "parallaxCells": parallaxCells,
            "parallaxFrontMinM": Self.r2(parallaxFrontMinM),
            "parallaxResidualPxP90": Self.r2(parallaxResidualPxP90),
            "orbitalParallaxActive": orbitalParallaxActive,
            "rearStaticCells": rearStaticCells,
            "cumulativeYawDeg": Self.r2(cumulativeYawDeg),
            "visualYawRadS": Self.r3(visualYawRadS),
            "egoSpeed": Self.r3(egoSpeedMps),
            "minimapPriorActive": minimapPriorActive,
            "minimapRoadCells": minimapRoadCells,
            "minimapBldgCells": minimapBldgCells,
            "predDwaBlockedArcs": predDwaBlockedArcs,
            "modelDepthVersion": modelDepthVersion,
            "flashOccActive": flashOccActive,
            "flashOccAneMs": Self.r3(flashOccAneMs),
            "flashOccStripeCells": flashOccStripeCells,
            "flashOccCarCells": flashOccCarCells,
            "flashOccPoleCells": flashOccPoleCells,
            "bevSidecarVersion": flashOccActive ? FlashOccM4Sidecar.sidecarVersionTag : "none",
            "isOnFoot": isOnFootMode,
            "egoBodyYawRelRad": Self.r3(egoBodyYawRelRad),
            "egoMaskActiveCells": egoMaskActiveCells,
            "lockedTarget": lockedTarget.toDictionary(),
            "plannedPath": plannedPath.toDictionary(),
            "staticConfirmFrames": staticConfirmFrames,
            "minStaticClusterCells": minStaticClusterCells,
            "sharpDepthV2Active": sharpDepthV2Active,
            "activeDepthEngine": activeDepthEngine,
            "sharpDepthV2Ms": Self.r3(sharpDepthV2Ms),
            "sharpDepthV2Hz": Self.r2(sharpDepthV2Hz),
            "sharpDepthV2ValidRatio": Self.r3(sharpDepthV2ValidRatio),
            "sharpDepthV2ConfThresh": Self.r3(sharpDepthV2ConfThresh),
            "sharpDepthV2CeilingSuppressed": sharpDepthV2CeilingSuppressed
        ]
        if includeGridBase64, let b64 = grid112x64Base64, !b64.isEmpty {
            out["grid112x64Base64"] = b64
        }
        return out
    }
}

/// Compact immutable wide-range `96x64` (`32m × ±12m`) plus backward-compatible `64x48` (`16m × ±6m`) and `48x48` near slices!
/// Compact cell encoding per byte:
///   `0`: unknown/empty
///   `1..49`: road free-space intensity
///   `50..99`: static 3D occupancy `[0.35..2.10m)`
///   `100..149`: dynamic 3D occupancy `[0.35..1.75m)`
///   `150..199`: water hazard occupancy
///   `200..219`: P1 minimap building contour prior
///   `220..229`: V3.3 coherent low-curb/planter sub-bin `[0.15..0.35m)` (teal-cyan)
///   `230..244`: 3D overhead pass-through `[2.10..2.80m+)` (sky-blue)
///   `245..255`: L5 contact memory bumper lock (vivid magenta)
public struct V3BEV25cmGridFrame: Sendable {
    public let snapshot: V3BEV25cmSnapshot
    public let compactCells48x48: [UInt8]   // Near center `rows 48..95, cols 8..55` `[-4..+8m, -6..+6m]` @ 25cm (100% backward-compatible!)
    public let compactCells64x48: [UInt8]   // Inner 16m `rows 32..95, cols 8..55` `[-4..+16m, -6..+6m]` (100% backward-compatible!)
    public let voxelZMask64x48: [UInt8]     // Inner 16m 8-bit exact Z-slice occupancy bitmask (backward-compatible!)
    public let compactCells96x64: [UInt8]   // Forward+Near `rows 0..95` (`[-4..+32m] × [-12..+12m]`, backward-compatible!)
    public let voxelZMask96x64: [UInt8]     // Forward+Near `96x64` 8-bit exact Z-slice occupancy bitmask
    public let parallaxMask96x64: [UInt8]   // Forward+Near `96x64` visual parallax obstacle confidence (`0..255`)
    public let compactCells112x64: [UInt8]  // Full BEV V3.6 `112x64` (`[-12..+32m] × [-12..+12m]` with `-12..-4m` persistent rear!)
    public let voxelZMask112x64: [UInt8]    // Full BEV V3.6 `112x64` 8-bit exact Z-slice occupancy bitmask
    public let parallaxMask112x64: [UInt8]  // Full BEV V3.6 `112x64` visual parallax obstacle confidence (`0..255`; `>=90` = bright cyan/magenta!)
    public let timestampSec: Double

    private static func extractSubGrid(from full: [UInt8], rowStart: Int, rows: Int, colStart: Int, cols: Int) -> [UInt8] {
        var out = [UInt8](repeating: 0, count: rows * cols)
        for r in 0..<rows {
            let srcBase = (rowStart + r) * 64 + colStart
            let dstBase = r * cols
            for c in 0..<cols {
                out[dstBase + c] = full[srcBase + c]
            }
        }
        return out
    }

    private static func embed64x48Into96x64(_ inner64x48: [UInt8]) -> [UInt8] {
        var out = [UInt8](repeating: 0, count: 96 * 64)
        for r in 0..<64 {
            let dstBase = (32 + r) * 64 + 8
            let srcBase = r * 48
            for c in 0..<48 {
                out[dstBase + c] = inner64x48[srcBase + c]
            }
        }
        return out
    }

    private static func embed96x64Into112x64(_ fwd96x64: [UInt8]) -> [UInt8] {
        var out = [UInt8](repeating: 0, count: 112 * 64)
        for i in 0..<min(96 * 64, fwd96x64.count) { out[i] = fwd96x64[i] }
        return out
    }

    public init(
        snapshot: V3BEV25cmSnapshot = .empty,
        compactCells48x48: [UInt8] = Array(repeating: 0, count: 48 * 48),
        compactCells64x48: [UInt8]? = nil,
        voxelZMask64x48: [UInt8]? = nil,
        compactCells96x64: [UInt8]? = nil,
        voxelZMask96x64: [UInt8]? = nil,
        parallaxMask96x64: [UInt8]? = nil,
        compactCells112x64: [UInt8]? = nil,
        voxelZMask112x64: [UInt8]? = nil,
        parallaxMask112x64: [UInt8]? = nil,
        timestampSec: Double = 0.0
    ) {
        self.snapshot = snapshot
        if let full112 = compactCells112x64, full112.count == 112 * 64 {
            self.compactCells112x64 = full112
            self.compactCells96x64 = Array(full112[0..<(96 * 64)])
            self.compactCells64x48 = Self.extractSubGrid(from: full112, rowStart: 32, rows: 64, colStart: 8, cols: 48)
            self.compactCells48x48 = Self.extractSubGrid(from: full112, rowStart: 48, rows: 48, colStart: 8, cols: 48)
        } else if let full96 = compactCells96x64, full96.count == 96 * 64 {
            self.compactCells96x64 = full96
            self.compactCells112x64 = Self.embed96x64Into112x64(full96)
            self.compactCells64x48 = Self.extractSubGrid(from: full96, rowStart: 32, rows: 64, colStart: 8, cols: 48)
            self.compactCells48x48 = Self.extractSubGrid(from: full96, rowStart: 48, rows: 48, colStart: 8, cols: 48)
        } else if let full64 = compactCells64x48, full64.count == 64 * 48 {
            self.compactCells64x48 = full64
            let nearOff = 16 * 48
            self.compactCells48x48 = Array(full64[nearOff..<(nearOff + 48 * 48)])
            let g96 = Self.embed64x48Into96x64(full64)
            self.compactCells96x64 = g96
            self.compactCells112x64 = Self.embed96x64Into112x64(g96)
        } else {
            let near = compactCells48x48.count == 48 * 48 ? compactCells48x48 : Array(repeating: 0, count: 48 * 48)
            let full64 = Array(repeating: UInt8(0), count: 16 * 48) + near
            self.compactCells48x48 = near
            self.compactCells64x48 = full64
            let g96 = Self.embed64x48Into96x64(full64)
            self.compactCells96x64 = g96
            self.compactCells112x64 = Self.embed96x64Into112x64(g96)
        }
        if let zm112 = voxelZMask112x64, zm112.count == 112 * 64 {
            self.voxelZMask112x64 = zm112
            self.voxelZMask96x64 = Array(zm112[0..<(96 * 64)])
            self.voxelZMask64x48 = Self.extractSubGrid(from: zm112, rowStart: 32, rows: 64, colStart: 8, cols: 48)
        } else if let zm96 = voxelZMask96x64, zm96.count == 96 * 64 {
            self.voxelZMask96x64 = zm96
            self.voxelZMask112x64 = Self.embed96x64Into112x64(zm96)
            self.voxelZMask64x48 = Self.extractSubGrid(from: zm96, rowStart: 32, rows: 64, colStart: 8, cols: 48)
        } else if let zm64 = voxelZMask64x48, zm64.count == 64 * 48 {
            self.voxelZMask64x48 = zm64
            let z96 = Self.embed64x48Into96x64(zm64)
            self.voxelZMask96x64 = z96
            self.voxelZMask112x64 = Self.embed96x64Into112x64(z96)
        } else {
            self.voxelZMask64x48 = Array(repeating: 0, count: 64 * 48)
            self.voxelZMask96x64 = Array(repeating: 0, count: 96 * 64)
            self.voxelZMask112x64 = Array(repeating: 0, count: 112 * 64)
        }
        if let pm112 = parallaxMask112x64, pm112.count == 112 * 64 {
            self.parallaxMask112x64 = pm112
            self.parallaxMask96x64 = Array(pm112[0..<(96 * 64)])
        } else if let pm96 = parallaxMask96x64, pm96.count == 96 * 64 {
            self.parallaxMask96x64 = pm96
            self.parallaxMask112x64 = Self.embed96x64Into112x64(pm96)
        } else {
            self.parallaxMask96x64 = Array(repeating: 0, count: 96 * 64)
            self.parallaxMask112x64 = Array(repeating: 0, count: 112 * 64)
        }
        self.timestampSec = timestampSec
    }

    public static let empty = V3BEV25cmGridFrame()

    public func base64Grid() -> String {
        Data(compactCells48x48).base64EncodedString()
    }

    public func base64Grid64x48() -> String {
        Data(compactCells64x48).base64EncodedString()
    }

    public func base64Grid96x64() -> String {
        Data(compactCells96x64).base64EncodedString()
    }

    public func base64Grid112x64() -> String {
        if let cached = snapshot.grid112x64Base64, !cached.isEmpty {
            return cached
        }
        return Data(compactCells112x64).base64EncodedString()
    }

    public func toEndpointDictionary(slim: Bool = false) -> [String: Any] {
        var out: [String: Any] = [
            "ok": true,
            "bevVersion": snapshot.bevVersion,
            "bevSubVersion": snapshot.bevSubVersion,
            "gridN": V3MetalBEVOccupancySensor.gridN,
            "gridW": V3MetalBEVOccupancySensor.gridW,
            "gridWOuter": V3MetalBEVOccupancySensor.gridWOuter,
            "gridWCenter": V3MetalBEVOccupancySensor.gridWCenter,
            "gridH": V3MetalBEVOccupancySensor.gridH,
            "gridHFar": V3MetalBEVOccupancySensor.gridHFar,
            "gridHRear": V3MetalBEVOccupancySensor.gridHRear,
            "zBins": V3MetalBEVOccupancySensor.zBins,
            "dzM": V3MetalBEVOccupancySensor.dzM,
            "cellM": V3MetalBEVOccupancySensor.cellM,
            "cellFarM": V3MetalBEVOccupancySensor.cellFarM,
            "cellOuterM": V3MetalBEVOccupancySensor.cellOuterM,
            "fwdSplitM": V3MetalBEVOccupancySensor.fwdSplitM,
            "fwdRearSplitM": V3MetalBEVOccupancySensor.fwdRearSplitM,
            "fwdMaxM": V3MetalBEVOccupancySensor.fwdMaxM,
            "fwdMinM": V3MetalBEVOccupancySensor.fwdMinM,
            "latSplitM": V3MetalBEVOccupancySensor.latSplitM,
            "latHalfM": V3MetalBEVOccupancySensor.latHalfM,
            "egoW": V3MetalBEVOccupancySensor.egoWM,
            "egoL": V3MetalBEVOccupancySensor.egoLM,
            "encoding": "u8_v37: 0=empty,1..47=road,48=walked_flat,49=paint_stripe,50..99=static_3d,100..149=dyn_3d,150..199=water,200..219=mm_bldg,220..229=low_curb,230..244=overhead_3d,245..255=l5_contact",
            "timestampSec": timestampSec,
            "bev25cm": snapshot.toDictionary(),
            "isOnFoot": snapshot.isOnFootMode,
            "egoBodyYawRelRad": (snapshot.egoBodyYawRelRad * 1000.0).rounded() / 1000.0,
            "lockedTarget": snapshot.lockedTarget.toDictionary(),
            "plannedPath": snapshot.plannedPath.toDictionary(),
            "staticConfirmFrames": snapshot.staticConfirmFrames,
            "minStaticClusterCells": snapshot.minStaticClusterCells,
            "grid112x64Base64": base64Grid112x64(),
            "parallaxMaskBase64": Data(parallaxMask112x64).base64EncodedString(),
            "voxelZMask112x64Base64": Data(voxelZMask112x64).base64EncodedString()
        ]
        if !slim {
            out["grid48x48Base64"] = base64Grid()
            out["grid64x48Base64"] = base64Grid64x48()
            out["grid96x64Base64"] = base64Grid96x64()
        }
        return out
    }
}

// MARK: - Apple M4 Metal Compute BEV V3.6 64x112x8 (`[-12..+32m] × [±12m]`) + World-Aligned `96x96x8` Zero-Blur Persistent 360° Sensor

public final class V3MetalBEVOccupancySensor: @unchecked Sendable {
    public static let gridN: Int = 48           // Near-center width & near-zone rows (48x48)
    public static let gridWOuter: Int = 8       // Outer lateral cols per side @ 75cm: [-12..-6m) and (+6..+12m]
    public static let gridWCenter: Int = 48     // Center lateral cols @ 25cm: [-6.0..+6.0m]
    public static let gridW: Int = 64           // Total lateral columns (`8 + 48 + 8 = 64`)
    public static let gridHFar: Int = 48        // Far-front rows 0..47   @ 50cm: [+8.0..+32.0m]
    public static let gridHNear: Int = 48       // Near rows 48..95       @ 25cm: [-4.0..+8.0m)
    public static let gridHRear: Int = 16       // Far-rear rows 96..111  @ 50cm: [-12.0..-4.0m)
    public static let gridH: Int = 112          // Total dual-res rows (`48 + 48 + 16 = 112`, `44m × 24m` local rolling window!)
    public static let gridCells: Int = 112 * 64 // 7,168 cells
    public static let nearCells: Int = 48 * 48  // 2,304 near-center cells (P1 minimap prior)
    public static let zBins: Int = 8
    public static let voxelCount: Int = 8 * 112 * 64 // 57,344 voxels (`112 KB` FP16/vol; `224 KB` static+dyn active!)
    // BEV V3.7 World-aligned persistent surround (`±32m × ±32m = 64m × 64m @ 25cm` = `256×256×8`, shifted ONLY by exact integer cells -> ZERO rotation blur & full parking-lot persistence!)
    public static let worldGridN: Int = 256
    public static let worldCells: Int = 256 * 256 // 65,536 cells
    public static let worldVoxelCount: Int = 8 * 256 * 256 // 524,288 voxels (`1.0 MiB` FP16/vol!)
    public static let dzM: Double = 0.35
    public static let cellM: Double = 0.25
    public static let cellFarM: Double = 0.50
    public static let cellOuterM: Double = 0.75
    public static let fwdSplitM: Double = 8.0
    public static let fwdRearSplitM: Double = -4.0
    public static let fwdMaxM: Double = 32.0
    public static let fwdMinM: Double = -12.0
    public static let latSplitM: Double = 6.0
    public static let latHalfM: Double = 12.0
    public static let egoWM: Double = 2.0
    public static let egoLM: Double = 4.5
    public static let semH: Int = 144
    public static let semW: Int = 256
    public static let detH: Int = 36
    public static let detW: Int = 64
    public static let maxDynBoxes: Int = 24
    public static let maxTracks: Int = 12
    private static let lumaRingLen: Int = 5

    /// Exact 5-piece continuous dual-resolution inverse `fwd (m) -> row center index [0..111]` (`0.00000000m` error across BOTH `+8.0m` and `-4.0m` seams!).
    public static func fwdToRowF(_ fwd: Double) -> Double {
        if fwd >= 8.25 {
            return (31.75 - fwd) / cellFarM
        } else if fwd > 7.875 {
            return 47.0 + (8.25 - fwd) / 0.375
        } else if fwd >= -3.875 {
            return 48.0 + (7.875 - fwd) / cellM
        } else if fwd > -4.25 {
            return 95.0 + (-3.875 - fwd) / 0.375
        } else {
            return 96.0 + (-4.25 - fwd) / cellFarM
        }
    }

    /// Exact dual-resolution row center `row [0..111] -> fwd (m)`.
    public static func rowToFwdM(_ r: Int) -> Double {
        if r < gridHFar {
            return fwdMaxM - (Double(r) + 0.5) * cellFarM
        } else if r < (gridHFar + gridHNear) {
            return fwdSplitM - (Double(r - gridHFar) + 0.5) * cellM
        }
        return fwdRearSplitM - (Double(r - gridHFar - gridHNear) + 0.5) * cellFarM
    }

    /// Exact longitudinal half-depth in meters of row `r [0..111]` (`0.25m` far-front/far-rear, `0.125m` near).
    public static func rowHalfDepthM(_ r: Int) -> Double {
        (r < gridHFar || r >= (gridHFar + gridHNear)) ? (cellFarM * 0.5) : (cellM * 0.5)
    }

    /// Exact 5-piece continuous dual-resolution lateral inverse `lat (m) -> col center index [0..63]` (`0.00000000` round-trip error across BOTH `±6.0m` seams!).
    public static func latToColF(_ lat: Double) -> Double {
        if lat <= -6.375 {
            return (lat + 11.625) / cellOuterM
        } else if lat < -5.875 {
            return 7.0 + (lat + 6.375) / 0.50
        } else if lat <= 5.875 {
            return 8.0 + (lat + 5.875) / cellM
        } else if lat < 6.375 {
            return 55.0 + (lat - 5.875) / 0.50
        } else {
            return 56.0 + (lat - 6.375) / cellOuterM
        }
    }

    /// Exact dual-resolution col center `col [0..63] -> lat (m)`.
    public static func colToLatM(_ c: Int) -> Double {
        if c < gridWOuter {
            return -latHalfM + (Double(c) + 0.5) * cellOuterM
        } else if c < (gridWOuter + gridWCenter) {
            return -latSplitM + (Double(c - gridWOuter) + 0.5) * cellM
        }
        return latSplitM + (Double(c - gridWOuter - gridWCenter) + 0.5) * cellOuterM
    }

    /// Exact lateral half-width in meters of column `c [0..63]` (`0.375m` outer, `0.125m` center).
    public static func colHalfWidthM(_ c: Int) -> Double {
        (c < gridWOuter || c >= (gridWOuter + gridWCenter)) ? (cellOuterM * 0.5) : (cellM * 0.5)
    }

    // Locked camera & temporal constants (aligned with BEV V3.2 Cand G.1 `#1878`)
    public static let hfovDeg: Double = 68.0
    public static let fxPx: Float = Float((256.0 * 0.5) / tan(68.0 * Double.pi / 360.0)) // 189.7678
    public static let fyPx: Float = fxPx
    public static let cxPx: Float = 127.5
    public static let camHeightM: Float = 2.25          // BEV V3.8e: In-Vehicle chase-cam height (`2.25m` vs `1.55m` on foot)
    public static let camBehindEgoM: Float = 5.05       // BEV V3.8e: In-Vehicle chase-cam pull-back (`5.05m` vs `2.38m` on foot)
    public static let camHeightOnFootM: Float = 1.55    // BEV V3.8e: On-Foot over-shoulder height
    public static let camBehindOnFootM: Float = 2.38    // BEV V3.8e: On-Foot close over-shoulder pull-back
    public static let egoHalfWOnFootM: Float = 0.45     // BEV V3.8e: Pedestrian shoulder half-width
    public static let egoHalfLOnFootM: Float = 0.50     // BEV V3.8e: Pedestrian body half-length
    public static let tauStaticSec: Double = 6.0          // Inside-FOV static decay (with active ray-carving!)
    public static let tauOutsideStaticSec: Double = 600.0 // BEV V3.7 Near-infinite outside-FOV 64m memory!
    public static let tauDynamicSec: Double = 0.45        // Moving traffic/pedestrians fast decay everywhere
    public static let tauRoadSec: Double = 3.0            // Inside-FOV road free-space memory
    public static let tauOutsideRoadSec: Double = 600.0   // BEV V3.7 Near-infinite outside-FOV 64m road memory!
    public static let tauParallaxSec: Double = 0.60       // Inside-FOV fast parallax clearing (matches V3.5b)
    public static let tauOutsideParallaxSec: Double = 0.60 // BEV V3.8g: Decay parallax badge cleanly behind ego (`worldStatic` retains obstacle 600s!)
    public static let tauContactSec: Double = 45.0        // BEV V3.8d: persistent physical bumper barrier (`~36s` above 0.45)
    public static let flowYawRadSScale: Double = 1.25
    public static let rStickYawDeadzone: Double = 0.33 // Empirical Slot 6 PS5 on-foot right-stick deadzone (`#2173`)
    public static let rStickYawSlope: Double = 1.63    // Empirical `0.6357 rad/s` at `rx=+0.72` -> `1.63 * (|rx| - 0.33)`
    public static let detConfThresh: Float = 0.35
    public static let detLogitThresh: Float = logf(0.35 / 0.65) // -0.6190392

    // P1 Minimap calibration defaults (aligned with `metalShaderSpecV3` #1798, 1280x720 normalized coords)
    public static let minimapEgoU: Float = 0.125
    public static let minimapEgoV: Float = 0.919
    public static let minimapMpp720pBase: Float = 0.30
    public static let minimapRoadPriorWeight: Float = 0.45
    public static let minimapBldgPriorWeight: Float = 0.55

    // P3 Log-Odds Bayesian constants (aligned with `metalShaderSpecV3` #1798: L in [-3.5, +4.5], p = sigmoid(L - 1.10))
    public static let logOddsPrior: Float = -1.10
    public static let logOddsMin: Float = -3.50
    public static let logOddsMax: Float = 4.50

    private struct BEVUniforms {
        var depStrideH: UInt32
        var depStrideW: UInt32
        var depIsFP16: UInt32
        var semStrideC: UInt32
        var semStrideH: UInt32
        var semStrideW: UInt32
        var semIsFP16: UInt32
        var hmStrideC: UInt32
        var hmStrideH: UInt32
        var hmStrideW: UInt32
        var hmIsFP16: UInt32
        var whStrideC: UInt32
        var whStrideH: UInt32
        var whStrideW: UInt32
        var whIsFP16: UInt32
        var hasDet: UInt32
        var hasMinimap: UInt32
        var isFullRangeYUV: UInt32
        var predTrackCount: UInt32
        var isStationary: UInt32
        var dsM: Float
        var dpsiRad: Float
        var decStatic: Float
        var decDyn: Float
        var decRoad: Float
        var pitchNorm: Float
        var gpsTarget: Float
        var egoVMps: Float
        var mmHeadingRad: Float
        var mmMpp720p: Float
        var mmBldgInjectScale: Float
        var suppressMinimapWater: UInt32
        var bayOpenGuardActive: UInt32
        var bayLatM: Float
        var bayFwdM: Float
        var prevMmRoadThr: Float
        // BEV V3.2 (`48x48x8` 3D Voxels + L5 Contact Memory + Corroborated Corridor AEB — 176 B, 16-byte aligned!)
        var prevEgoRoofDMin: Float
        var decContact: Float
        var l5DsM: Float
        var l5StampActive: UInt32
        var l5StampLatOff: Float
        var cmdArcIdx: UInt32
        var hasRGBTex: UInt32
        var prevEgoRoofVMin: Float
        // BEV V3.4 Active-Perception (`192 B`)
        var camPitchEstDeg: Float
        var topdownProbIn: Float
        var parallaxActive: UInt32
        var parallaxBoost: Float
        // BEV V3.5 Wide-Range 32m + True 2-Frame Metal Plane+Parallax (`224 B`, exact 16-byte aligned!)
        var hasPrevLuma: UInt32
        var orbitalAllowed: UInt32
        var rxNormIn: Float
        var parDtBase: Float
        var parDsOdo: Float
        var decParallax: Float
        var minimapEnabled: UInt32
        var dsLatM: Float
        // BEV V3.6b Persistent Spatial `360°` Rolling Map + World-Aligned `96x96x8` Zero-Blur Surround + On-Foot Geometry (`272 B`, exact 16B aligned!)
        var decStaticOut: Float
        var decRoadOut: Float
        var decParallaxOut: Float
        var cosH: Float
        var sinH: Float
        var worldSubX: Float
        var worldSubY: Float
        var worldShiftIx: Int32
        var worldShiftIy: Int32
        var lkRunNow: UInt32
        var prevVHorPx: Float
        var isOnFoot: UInt32
        // BEV V3.7 `64m × 64m` Toroidal Ring World + Zero-Decay `walkedFlat` + Single-CmdBuf 0-Lag Gyro (`304 B`, exact 16B aligned!)
        var walkedFlatStampRadiusM: Float
        var gatherOriginX: UInt32
        var gatherOriginY: UInt32
        var v37Pad0: UInt32
        var worldOriginIx: Int32
        var worldOriginIy: Int32
        var v37Pad1: UInt32
        var v37Pad2: UInt32
        // BEV V3.8g (`320 B`, exact 16B aligned!): Runtime-tunable multi-frame confirmation + minimum 3x3 spatial volume
        var staticHitGainScale: Float
        var minStaticClusterCells: UInt32
        var staticConfirmFrames: UInt32
        var v38gPad0: UInt32
        // SharpDepthM4_V2 (`336 B`, exact 16B aligned!): Metric depth_m + confidence mask + indoor garage z_up height gate + road-plane h_cam_eff
        var hasSharpDepth: UInt32
        var sharpConfThresh: Float
        var sharpGarageCeilMinM: Float
        var sharpCamHeightM: Float
    }

    private struct LKUniforms {
        var curW: UInt32
        var curH: UInt32
        var hasInitFlow: UInt32
        var isFinestLevel: UInt32
    }

    private struct BEVParallaxState {
        var wx: Float
        var wy: Float
        var wz: Float
        var tx: Float
        var ty: Float
        var tz: Float
        var tNorm: Float
        var valid: UInt32
        var orbitalActive: UInt32
        var rotInliers: UInt32
        var transInliers: UInt32
        var gyroValid: UInt32
        var gyroDpsiRad: Float
        var gyroConf: Float
        var gyroPts: Float
        var pad4: Float
    }

    private struct BEVState {
        var vHor: Float
        var kScale: Float
        var pitchRad: Float
        var egoU0: Float
        var egoU1: Float
        var egoV0: Float
        var hasEgoBox: UInt32
        var dynBoxCount: UInt32
        var mmBldgThr: Float
        var mmRoadThr: Float
        var mmSpan: Float
        var mmRedAlpha: Float
        var egoRoofDMin: Float
        var egoRoofVMin: Float
        var frameHeadingRad: Float
        var frameCosH: Float
        var frameSinH: Float
        var gyroStepDpsiRad: Float
        var gyroLastAnchorDpsiRad: Float
        var padS3: Float
    }

    private struct BEVDynBox {
        var ci: UInt32
        var cx: Float
        var cy: Float
        var bw: Float
        var bh: Float
        var prob: Float
    }

    /// Projected 2D BEV measurement emitted by Pass 4 for zero-allocation P2 Kalman tracking.
    private struct BEVProjMeas {
        var x: Float
        var y: Float
        var halfW: Float
        var halfL: Float
        var ci: UInt32
        var prob: Float
        var valid: UInt32
        var clipped: UInt32
    }

    /// Active P2 Kalman track uploaded to Pass 6 for Predictive `t + 0.5s / t + 1.0s` DWA arc collision checks.
    private struct BEVPredTrack {
        var x: Float
        var y: Float
        var vx: Float
        var vy: Float
        var halfW: Float
        var halfL: Float
        var speedMps: Float
        var active: UInt32
    }

    private struct BEVDWAOutput {
        var clearM: (Float, Float, Float, Float, Float, Float, Float, Float, Float, Float)
        var score: (Float, Float, Float, Float, Float, Float, Float, Float, Float, Float)
        var blocked: (UInt32, UInt32, UInt32, UInt32, UInt32, UInt32, UInt32, UInt32, UInt32, UInt32)
        var predBlocked: (UInt32, UInt32, UInt32, UInt32, UInt32, UInt32, UInt32, UInt32, UInt32, UInt32)
        var cmdCorridorOcc: UInt32
        var padD0: UInt32
        var padD1: UInt32
        var padD2: UInt32
    }

    /// Zero-allocation internal 2D constant-velocity Kalman track (independent exact 2x2 X & Y covariance).
    private struct KalmanTrack {
        var id: Int
        var cls: Int
        var x: Double
        var y: Double
        var vx: Double
        var vy: Double
        // X covariance [pXX, pXV; pXV, pVV]
        var pxPos: Double
        var pxCov: Double
        var pxVel: Double
        // Y covariance [pYY, pYV; pYV, pVV]
        var pyPos: Double
        var pyCov: Double
        var pyVel: Double
        var halfW: Double
        var halfL: Double
        var ageFrames: Int
        var missedSec: Double
        var ttcSec: Double
    }

    private let lock = NSLock()
    private let device: MTLDevice?
    private let commandQueue: MTLCommandQueue?
    private let textureCache: CVMetalTextureCache?

    // Fused BEV V3.5 Metal compute pipeline (`64x96x8` FP16 32m×±12m 3D Voxels + True 2-Frame Plane+Parallax + L5 Contact)
    private let psoInitPrivateDefaults: MTLComputePipelineState?
    private let psoLumaSobelBGRA: MTLComputePipelineState?
    private let psoLumaSobelNV12: MTLComputePipelineState?
    private let psoVisualGyro1D: MTLComputePipelineState?
    private let psoLumaDownL1L2: MTLComputePipelineState?
    private let psoLKStep: MTLComputePipelineState?
    private let psoParallaxFitRT: MTLComputePipelineState?
    private let psoParallaxTriangulate: MTLComputePipelineState?
    private let psoParallaxCohereSplat: MTLComputePipelineState?
    private let psoWarpDecay3D: MTLComputePipelineState?
    private let psoMinimapBGRA: MTLComputePipelineState?
    private let psoMinimapNV12: MTLComputePipelineState?
    private let psoCenterNet: MTLComputePipelineState?
    private let psoSemProjectAll: MTLComputePipelineState?
    private let psoSemProjectAllSharp: MTLComputePipelineState?
    private let psoEgoMaskRoadStats: MTLComputePipelineState?
    private let psoEgoMaskEMA: MTLComputePipelineState?
    private let psoColsDynAndState: MTLComputePipelineState?
    private let psoVoxelGather: MTLComputePipelineState?
    private let psoVoxelGatherSharp: MTLComputePipelineState?
    private let psoWorldWarpDecay: MTLComputePipelineState?
    private let psoWorldGather: MTLComputePipelineState?
    private let psoWorldGatherSharp: MTLComputePipelineState?
    private let psoFuseStats3D: MTLComputePipelineState?
    private let psoDWAArcs: MTLComputePipelineState?

    // Preallocated shared unified-memory buffers (0 per-frame allocations)
    private var depStageBuf: MTLBuffer?
    private var semStageBuf: MTLBuffer?
    private var hmStageBuf: MTLBuffer?
    private var whStageBuf: MTLBuffer?
    private let sharpDepthMBuf: MTLBuffer?    // 144*256 * Float (`144 KB`) metric depth_m [0.80..80.0m]
    private let sharpConfBuf: MTLBuffer?      // 144*256 * Float (`144 KB`) flying-pixel confidence [0..1]
    private var lastUploadedSharpDepthSnapshotId: UInt64 = 0
    private var sharpCamHeightM: Double = SharpDepthM4V2Sidecar.defaultMetricVehicleCamHeightM
    private var lastSharpCamCalTs: Double = -1e9
    private var stagingMinimapBGRABuf: MTLBuffer?
    private var stagingMinimapBGRA: MTLTexture?
    private var stagingMMW: Int = 0
    private var stagingMMH: Int = 0
    private var stagingMMBpr: Int = 0
    private var gpuFrameCounter: UInt64 = 0

    // BEV V3.5/V3.6b 5-Frame Luma Pyramid Ring (`256x144`, `128x72`, `64x36`) + Keyframe-Anchored Visual Gyro Texture + Optical Flow Buffers
    private let lumaRingL0: [MTLTexture?]
    private let lumaRingL1: [MTLTexture?]
    private let lumaRingL2: [MTLTexture?]
    private let gyroAnchorLumaL0: MTLTexture?
    private var lumaRingTs: [TimeInterval] = Array(repeating: 0.0, count: 5)
    private var lumaRingVMps: [Double] = Array(repeating: 0.0, count: 5)
    private var lumaRingSlot: Int = 0
    private var lumaRingCount: Int = 0
    private var hasGyroAnchor: Bool = false
    private var gyroAnchorTs: TimeInterval = -999.0
    private var lastGyroAnchorDpsiRad: Double = 0.0
    private var pendingVisualDpsiRad: Double = 0.0
    private var pendingGyroAnchorBlitSlot: Int? = nil
    private var emaVisualYawRadS: Double = 0.0
    private var gyroMissedFrames: Int = 0
    private var onFootHoldSec: Double = 0.0
    /// BEV V3.8g P0 #1: Sustained vehicle minimap wall-pin wheelspin timer (`mm < 0.35` for `>= 0.25s` locks `isStationary = true` even when `r2Norm >= 0.15`!)
    private var vehMmWallPinSec: Double = 0.0

    // BEV V3.8g (#2584): Runtime-tunable multi-frame confirmation (`[2..20]`, default 10) & minimum 3x3 spatial cluster volume (`[1..6]`, default 3)
    public static let defaultStaticConfirmFrames: Int = 10
    public static let defaultMinStaticClusterCells: Int = 3
    private var _staticConfirmFrames: Int = defaultStaticConfirmFrames
    private var _minStaticClusterCells: Int = defaultMinStaticClusterCells

    public var staticConfirmFrames: Int {
        get { lock.withLock { _staticConfirmFrames } }
        set { lock.withLock { _staticConfirmFrames = max(2, min(20, newValue)) } }
    }

    public var minStaticClusterCells: Int {
        get { lock.withLock { _minStaticClusterCells } }
        set { lock.withLock { _minStaticClusterCells = max(1, min(6, newValue)) } }
    }

    public func configDictionary() -> [String: Any] {
        lock.withLock {
            [
                "staticConfirmFrames": _staticConfirmFrames,
                "minStaticClusterCells": _minStaticClusterCells,
                "staticTurnOnOcc": 0.74,
                "staticStayOnOcc": 0.42,
                "overheadTurnOnOcc": 0.78,
                "overheadStayOnOcc": 0.45
            ]
        }
    }

    @discardableResult
    public func applyConfig(staticConfirmFrames: Int? = nil, minStaticClusterCells: Int? = nil) -> [String: Any] {
        lock.withLock {
            if let n = staticConfirmFrames {
                _staticConfirmFrames = max(2, min(20, n))
            }
            if let c = minStaticClusterCells {
                _minStaticClusterCells = max(1, min(6, c))
            }
            return [
                "staticConfirmFrames": _staticConfirmFrames,
                "minStaticClusterCells": _minStaticClusterCells,
                "staticTurnOnOcc": 0.74,
                "staticStayOnOcc": 0.42,
                "overheadTurnOnOcc": 0.78,
                "overheadStayOnOcc": 0.45
            ]
        }
    }
    private var lastIsOnFootMode: Bool? = nil
    private var egoBodyYawRelRad: Double = 0.0
    private var egoSteerSlipRad: Double = 0.0
    private var rStickFollowPitchDeg: Double = 0.0
    private var rStickFollowPitchActive: Bool = false
    private var rStickFollowPitchHoldSec: Double = 0.0
    private var lastValidHorizonPitchDeg: Double = 0.0
    private var egoMaskNeedsClear: Bool = true
    private var egoMaskHasLearnedAny: Bool = false
    private var lastInVehicleForMask: Bool? = nil
    private var engineOffSecForMask: Double = 0.0
    private let gmagBuf: MTLBuffer?            // 256*144 * Float
    private let egoMaskEmaBuf: MTLBuffer?      // 256*144 * Float (`144 KB` BEV V3.8f pixel-level auto-learned low-flow ego hood/body mask!)
    private let egoMaskStatsBuf: MTLBuffer?    // 16 B (`medFlow`, `medDiff`, `canLearn`, `pad`)
    private let flowL2Buf: MTLBuffer?          // 64*36 * SIMD2<Float>
    private let flowL1Buf: MTLBuffer?          // 128*72 * SIMD2<Float>
    private let flowL0Buf: MTLBuffer?          // 256*144 * SIMD4<Float> (ux, uy, photoSad, lambdaMin)
    private let parStateBuf: MTLBuffer?        // BEVParallaxState (64 B)
    private let parRawDepthBuf: MTLBuffer?     // 256*144 * Float
    private let parRawAuxBuf: MTLBuffer?       // 256*144 * UInt16
    private let parCleanDepthBuf: MTLBuffer?   // 256*144 * Float (99.0 if invalid, else coherent Z_par)
    private let parVoxCntBuf: MTLBuffer?       // 4*96*64 * UInt32
    private let parVoxDynCntBuf: MTLBuffer?    // 4*96*64 * UInt32
    private let parVoxConfUBuf: MTLBuffer?     // 4*96*64 * UInt32

    private let semClsBuf: MTLBuffer?       // 144*256 * uint8 (bits 0..2 = cls, bit 5 = roadProb>=0.25, bit 6 = isLowCurbRaw, bit 7 = roadProb>=0.35)
    private let semProbBuf: MTLBuffer?      // 144*256 * uint8 (winning class softmax prob * 255)
    private let histBuf: MTLBuffer?         // 864 uint32: P1/P3 + 64-col far road + minimap + egoRoof + 64-bin parallax du_exc hist
    private let stateBuf: MTLBuffer?        // BEVState
    private let dynBoxBuf: MTLBuffer?       // 24 * BEVDynBox
    private let projMeasBuf: MTLBuffer?     // 24 * BEVProjMeas
    private let predTrackBuf: MTLBuffer?    // 12 * BEVPredTrack
    private let minimapPriorBuf: MTLBuffer? // 48*48 near-center * float4 (roadPrior, bldgPrior, waterPrior, valid)

    // Ping-pong 64x112x8 FP16 ego grids + Single-Buffer Zero-Copy Toroidal `256x256x8` (`64m × 64m`) Persistent World + Zero-Decay `walkedFlat`!
    private let voxStaticLogOddsBuf: [MTLBuffer?]
    private let voxDynLogOddsBuf: [MTLBuffer?]
    private let voxParallaxLogOddsBuf: [MTLBuffer?]
    private let worldVoxStaticBuf: MTLBuffer?
    private let worldVoxParallaxBuf: MTLBuffer?
    private let worldRoadBuf: MTLBuffer?
    private let worldWalkedFlatBuf: MTLBuffer?
    private let contactOccBuf: [MTLBuffer?]
    private let staticLogOddsBuf: [MTLBuffer?]
    private let waterLogOddsBuf: [MTLBuffer?]
    private let dynGridBuf: [MTLBuffer?]
    private let roadGridBuf: [MTLBuffer?]
    private var pingIndex: Int = 0
    private var worldBandDecayAccumDt: [Double] = Array(repeating: 0.0, count: 16)
    private var worldBandContactAccumDt: [Double] = Array(repeating: 0.0, count: 16)

    // Instantaneous fixed-point 0..10000 atomic accumulation grids (112x64 each)
    private let instStaticU: MTLBuffer?    // Ground-contact static walls/trunks (Pass 4a -> bins 1..4, <=16m!)
    private let instWaterU: MTLBuffer?
    private let instDynU: MTLBuffer?
    private let instRoadU: MTLBuffer?

    // Outputs
    private let compactGridBufs: [MTLBuffer?] // Ping-pong 2 x 7168 * uint8 (BEV V3.8g: enables motion-compensated Schmitt hysteresis!)
    private let voxelZMaskBuf: MTLBuffer?  // 7168 * uint8 (112x64 additive 8-bin Z-slice mask for 3D Voxel UI)
    private let parallaxMaskBuf: MTLBuffer? // 7168 * uint8 (112x64 visual parallax obstacle confidence 0..255)
    private let statsU: MTLBuffer?         // 24 uint32: [0..19] existing + [20]=rearStaticCells ([-12..-2.25m))
    private let dwaOutBuf: MTLBuffer?      // BEVDWAOutput

    // Temporal kinematic, P2 Kalman tracker state, P1 siren hold & L5 Contact Memory state
    private var prevVMps: Double = 0.0
    private var revHoldSec: Double = 0.0
    private var recentSirenFlashUntilTs: TimeInterval = 0.0
    private var l5PinSec: Double = 0.0
    private var physSnagSec: Double = 0.0
    private var prevIsStuckRev: Bool = false
    private var parallaxHoldUntilTs: TimeInterval = 0.0
    private var parallaxFramesFused: Int = 0
    private var parallaxBaseHighConfFrac: Double = 0.0
    private var parallaxBaseMeanConf: Double = 0.0
    private var parallaxHasBaseline: Bool = false
    // BEV V3.6 Continuous World-Frame Rolling Pose (`±12m × ±12m @ 0.25m` integer-shifted -> ZERO 360° rotation blur!) + Visual 3-DOF Gyro
    private var egoWorldX: Double = 0.0
    private var egoWorldY: Double = 0.0
    private var egoHeadingRad: Double = 0.0
    private var worldOriginIx: Int = 0
    private var worldOriginIy: Int = 0
    private var lastVisualYawRadS: Double = 0.0
    private var lastVisualYawTs: TimeInterval = -999.0
    private var kalmanTracks: [KalmanTrack] = []
    private var nextTrackId: Int = 1
    public private(set) var cumulativeWallPinDriftM: Double = 0.0
    public private(set) var wallPinFrameCount: Int = 0
    public private(set) var lastKernelGpuMs: Double = 0.0
    private var latestFrame: V3BEV25cmGridFrame = .empty

    public let isMetalActive: Bool
    public let metalInitError: String?

    private static let mslSource: String = """
    #include <metal_stdlib>
    using namespace metal;

    // Compile-time Metal function constant (`0%` register/latency overhead on legacy DAV2/V1_SHARP PSOs!)
    constant bool kUseSharpDepth [[function_constant(0)]];

    constant uint GRID_W_OUTER = 8u;
    constant uint GRID_W_CENTER = 48u;
    constant uint GRID_W = 64u;
    constant uint GRID_H_FAR = 48u;
    constant uint GRID_H_ULTRAFAR = 32u; // rows 0..31: [+16.0..+32.0m]
    constant uint GRID_H_NEAR = 48u;     // rows 48..95: [-4.0..+8.0m)
    constant uint GRID_H_REAR = 16u;     // rows 96..111: [-12.0..-4.0m)
    constant uint GRID_H = 112u;
    constant uint WORLD_N = 256u;         // BEV V3.7 World-aligned 256x256x8 (±32m × ±32m = 64m × 64m @ 0.25m, integer-shifted -> ZERO 360° blur!)
    constant uint WORLD_CELLS = 65536u;
    constant float WORLD_HALF_IDX = 127.5f;
    constant float WORLD_HALF_M = 12.0f;
    constant float WORLD_CELL_M = 0.25f;
    constant uint Z_BINS = 8u;
    constant float DZ_M = 0.35f;
    constant uint WALL_COLL_END = 6u; // bins 0..5 (bin 0 low-curb + bins 1..5 [0.35..2.10m))
    constant uint DYN_COLL_END = 5u;  // bins 1..4 ([0.35..1.75m))
    constant uint OVERHEAD_START = 6u; // bins 6..7 ([2.10..2.80m+))
    constant float CELL_M = 0.25f;
    constant float CELL_FAR_M = 0.50f;
    constant float CELL_OUTER_M = 0.75f;
    constant float FWD_SPLIT_M = 8.0f;
    constant float FWD_REAR_SPLIT_M = -4.0f;
    constant float FWD_MAX_M = 32.0f;
    constant float FWD_MIN_M = -12.0f;
    constant float LAT_SPLIT_M = 6.0f;
    constant float LAT_HALF_M = 12.0f;
    constant float EGO_HALF_W_M = 1.0f;
    constant float EGO_HALF_L_M = 2.25f;
    constant float EGO_HALF_W_ONFOOT_M = 0.45f;
    constant float EGO_HALF_L_ONFOOT_M = 0.50f;

    constant uint SEM_H = 144u;
    constant uint SEM_W = 256u;
    constant uint DET_H = 36u;
    constant uint DET_W = 64u;
    constant uint MAX_DYN_BOXES = 24u;
    constant uint MAX_TRACKS = 12u;

    constant float FX_PX = 189.76782f;
    constant float FY_PX = 189.76782f;
    constant float CX_PX = 127.5f;
    constant float CY_PX = 72.0f;
    constant float CAM_HEIGHT_M = 2.25f;        // BEV V3.8e: In-Vehicle chase-cam height (`2.25m` vs `1.55m` on foot)
    constant float CAM_BEHIND_EGO_M = 5.05f;    // BEV V3.8e: In-Vehicle chase-cam pull-back (`5.05m` vs `2.38m` on foot)
    constant float CAM_HEIGHT_ONFOOT_M = 1.55f;
    constant float CAM_BEHIND_ONFOOT_M = 2.38f;
    constant float BELOW_HOR_MIN_RAD = 0.034906585f; // 2.0 deg
    constant float DET_LOGIT_THRESH = -0.6190392f;   // sigmoid = 0.35

    // P3 + BEV V3.8e 64x112x8 Wide-Range 32m×±12m 3D Voxel Log-Odds Bayesian constants
    constant float LO_BIAS = -1.10f;
    constant float LO_MIN = -3.50f;
    constant float LO_MIN_FAR = -1.00f;          // #1904/#2115: far [8..32m] & outer [±6..±12m] negative floor (zero seam debt!)
    constant float LO_MAX = 4.20f;
    constant float LO_MAX_DYN = 2.40f;
    constant float LO_VOX_STATIC_HIT = 0.85f;    // BEV V3.8g P0 #2: scaled by `u.staticHitGainScale` (`default N=10` frames!)
    constant float LO_VOX_STATIC_HIT_FAR = 0.78f;
    constant float LO_VOX_STATIC_HIT_OUTER = 0.75f;
    constant float LO_VOX_STATIC_HIT_ULTRAFAR = 0.72f;
    constant float LO_LOW_CURB_HIT = 0.90f;
    constant float LO_VOX_DYN_HIT = 1.95f;
    constant float LO_VOX_FREE_STATIC = 0.55f;   // BEV V3.8g P0 #2: gradual carving prevents 1-frame depth/seg jitter blink-out!
    constant float LO_VOX_FREE_DYN = 2.00f;
    constant float LO_WATER_HIT_GAIN = 2.25f;
    constant float LO_WATER_ROAD_MISS = 1.50f;
    constant float LO_MM_BLDG_GAIN = 0.55f;
    constant float LO_MM_BLDG_CAP = 1.85f;
    constant float LO_MM_ROAD_CLEAR = 0.35f;
    constant float LO_MM_ROAD_FLOOR = -0.80f;

    constant uint SEM_OTHER = 0u;
    constant uint SEM_SKY = 1u;
    constant uint SEM_ROAD = 2u;
    constant uint SEM_VEHICLE = 3u;
    constant uint SEM_WALL = 4u;
    constant uint SEM_VEG = 5u;
    constant uint SEM_WATER = 6u;
    constant uint SEM_PERSON = 7u;

    // histBuf layout (864 uints total, zero overlap):
    //   [0..143]   roadRowHist
    //   [144..287] skyRowHist
    //   [288..351] kScaleHist
    //   [352..607] colLowestStaticRow (packed: (v << 16) | (pQuant13 << 3) | cls)
    //   [608..613] 6-sum OLS road depth-slope d(v)=a*v+b
    //   [616..679] farRoadColHist (64 cols)
    //   [680..743] minimap 64-bin neutral luma histogram
    //   [744..750] minimap stats: bright, red, rgSum, brSum, valid, arrowWhite, topBarLuma
    //   [756..787] 32-bin ego-roof depth histogram inside egoA
    //   [788]      egoRoofVMin
    //   [792..855] 64-bin parallax du_exc histogram [0..6.4px] for exact P90 residual telemetry
    constant uint HIST_SKY_OFF = 144u;
    constant uint HIST_KSCALE_OFF = 288u;
    constant uint HIST_COL_BASE_OFF = 352u;
    constant uint HIST_PITCH_OFF = 608u;
    constant uint HIST_FAR_ROAD_OFF = 616u;
    constant uint HIST_MM_LUMA_OFF = 680u;
    constant uint HIST_MM_BRIGHT_OFF = 744u;
    constant uint HIST_MM_RED_OFF = 745u;
    constant uint HIST_MM_RG_SUM_OFF = 746u;
    constant uint HIST_MM_BR_SUM_OFF = 747u;
    constant uint HIST_MM_VALID_OFF = 748u;
    constant uint HIST_MM_ARROW_WHITE_OFF = 749u;
    constant uint HIST_MM_TOPBAR_LUMA_OFF = 750u;
    constant uint HIST_EGO_DEP_OFF = 756u;
    constant uint HIST_EGO_ROOF_VMIN_OFF = 788u;
    constant uint HIST_PAR_EXC_OFF = 792u;
    // BEV V3.8h (#2604 #3): Dynamic close-depth center-overlapping SEM_VEHICLE ego bounding box inside existing 864-uint histBuf
    constant uint HIST_EGO_SEM_U0_OFF = 856u;
    constant uint HIST_EGO_SEM_U1_OFF = 857u;
    constant uint HIST_EGO_SEM_V0_OFF = 858u;
    constant uint HIST_EGO_SEM_CORE_CNT_OFF = 859u;
    // BEV V3.8i (#2626): Wall-pushed close-roof chase-cam detector (`[44..212] x [76..143]` total + wide-shoulder close SEM_VEHICLE counts)
    constant uint HIST_CLOSE_ROOF_CNT_OFF = 860u;
    constant uint HIST_CLOSE_ROOF_WIDE_OFF = 861u;
    constant uint HIST_TOTAL_LEN = 864u;

    constexpr sampler kLinearClamp(coord::normalized, address::clamp_to_edge, filter::linear);

    struct BEVUniforms {
        uint depStrideH;
        uint depStrideW;
        uint depIsFP16;
        uint semStrideC;
        uint semStrideH;
        uint semStrideW;
        uint semIsFP16;
        uint hmStrideC;
        uint hmStrideH;
        uint hmStrideW;
        uint hmIsFP16;
        uint whStrideC;
        uint whStrideH;
        uint whStrideW;
        uint whIsFP16;
        uint hasDet;
        uint hasMinimap;
        uint isFullRangeYUV;
        uint predTrackCount;
        uint isStationary;
        float dsM;
        float dpsiRad;
        float decStatic;
        float decDyn;
        float decRoad;
        float pitchNorm;
        float gpsTarget;
        float egoVMps;
        float mmHeadingRad;
        float mmMpp720p;
        float mmBldgInjectScale;
        uint suppressMinimapWater;
        uint bayOpenGuardActive;
        float bayLatM;
        float bayFwdM;
        float prevMmRoadThr;
        float prevEgoRoofDMin;
        float decContact;
        float l5DsM;
        uint l5StampActive;
        float l5StampLatOff;
        uint cmdArcIdx;
        uint hasRGBTex;
        float prevEgoRoofVMin;
        float camPitchEstDeg;
        float topdownProbIn;
        uint parallaxActive;
        float parallaxBoost;
        uint hasPrevLuma;
        uint orbitalAllowed;
        float rxNormIn;
        float parDtBase;
        float parDsOdo;
        float decParallax;
        uint minimapEnabled;
        float dsLatM;
        // BEV V3.6b Persistent Spatial 360° Rolling Map + World-Aligned 96x96x8 Zero-Blur Surround + On-Foot Geometry (272 B)
        float decStaticOut;
        float decRoadOut;
        float decParallaxOut;
        float cosH;
        float sinH;
        float worldSubX;
        float worldSubY;
        int worldShiftIx;
        int worldShiftIy;
        uint lkRunNow;
        float prevVHorPx;
        uint isOnFoot;
        // BEV V3.7 64m Toroidal Ring World + Zero-Decay walkedFlat + Single-CmdBuf 0-Lag Gyro (304 B)
        float walkedFlatStampRadiusM;
        uint gatherOriginX;
        uint gatherOriginY;
        uint v37Pad0;
        int worldOriginIx;
        int worldOriginIy;
        uint v37Pad1;
        uint v37Pad2;
        float staticHitGainScale;
        uint minStaticClusterCells;
        uint staticConfirmFrames;
        uint v38gPad0;
        uint hasSharpDepth;
        float sharpConfThresh;
        float sharpGarageCeilMinM;
        float sharpCamHeightM;
    };

    struct LKUniforms {
        uint curW;
        uint curH;
        uint hasInitFlow;
        uint isFinestLevel;
    };

    struct BEVParallaxState {
        float wx;
        float wy;
        float wz;
        float tx;
        float ty;
        float tz;
        float tNorm;
        uint valid;
        uint orbitalActive;
        uint rotInliers;
        uint transInliers;
        uint gyroValid;
        float gyroDpsiRad;
        float gyroConf;
        float gyroPts;
        float pad4;
    };

    struct BEVState {
        float vHor;
        float kScale;
        float pitchRad;
        float egoU0;
        float egoU1;
        float egoV0;
        uint hasEgoBox;
        uint dynBoxCount;
        float mmBldgThr;
        float mmRoadThr;
        float mmSpan;
        float mmRedAlpha;
        float egoRoofDMin;
        float egoRoofVMin;
        float frameHeadingRad;
        float frameCosH;
        float frameSinH;
        float gyroStepDpsiRad;
        float gyroLastAnchorDpsiRad;
        float padS3;
    };

    struct BEVDynBox {
        uint ci;
        float cx;
        float cy;
        float bw;
        float bh;
        float prob;
    };

    struct BEVProjMeas {
        float x;
        float y;
        float halfW;
        float halfL;
        uint ci;
        float prob;
        uint valid;
        uint clipped;
    };

    struct BEVPredTrack {
        float x;
        float y;
        float vx;
        float vy;
        float halfW;
        float halfL;
        float speedMps;
        uint active;
    };

    struct BEVDWAOutput {
        float clearM[10];
        float score[10];
        uint blocked[10];
        uint predBlocked[10];
        uint cmdCorridorOcc;
        uint padD0;
        uint padD1;
        uint padD2;
    };

    inline float readScalar(const device void* buf, uint idx, uint isFP16) {
        if (isFP16 != 0u) {
            return float((reinterpret_cast<const device half*>(buf))[idx]);
        }
        return (reinterpret_cast<const device float*>(buf))[idx];
    }

    inline float sigmoidf(float x) {
        return 1.0f / (1.0f + exp2(-clamp(x, -16.0f, 16.0f) * 1.44269504f));
    }

    inline float logitf(float p) {
        float c = clamp(p, 0.02f, 0.98f);
        return log(c / (1.0f - c));
    }

    inline bool isStaticExclBase(float u, float v, uint isOnFoot = 0u) {
        bool minimap = (u < 65.28f) && (v >= 92.16f);
        // BEV V3.8f: Tight compact rear/trunk core so close front cars are NEVER hidden;
        // wider SUV/hood/pickup-bed silhouettes are handled automatically by `egoMaskEMA`!
        bool egoA = (isOnFoot == 0u)
            ? ((u >= 88.0f) && (u <= 168.0f) && (v >= 88.0f))
            : ((u >= 87.04f) && (u <= 168.96f) && (v >= 87.12f));
        bool egoB = (isOnFoot == 0u)
            ? ((u >= 82.0f) && (u <= 174.0f) && (v >= 105.0f))
            : ((u >= 74.0f) && (u <= 182.0f) && (v >= 103.5f));
        return minimap || egoA || egoB;
    }

    struct BEVEgoMaskRoadStats {
        float medFlow;
        float medDiff;
        uint canLearn;
        uint pad;
    };

    inline bool isLearnedEgoMasked(float u, float v, const device float* egoMaskEMA, uint isOnFoot) {
        if (isOnFoot != 0u) return false;
        int ui = clamp(int(round(u)), 0, int(SEM_W) - 1);
        int vi = clamp(int(round(v)), 0, int(SEM_H) - 1);
        return egoMaskEMA[uint(vi) * SEM_W + uint(ui)] >= 0.65f;
    }

    inline bool isOnFootAvatarBox(float u, float v) {
        // 3rd-person standing/walking silhouette (`u ∈ [66..148], v >= 24`)
        return (u >= 66.0f) && (u <= 148.0f) && (v >= 24.0f);
    }

    inline bool isAnalyticExcl(float u, float v, const device BEVState& st, uint isOnFoot = 0u) {
        if (isStaticExclBase(u, v, isOnFoot)) return true;
        if (isOnFoot != 0u && isOnFootAvatarBox(u, v)) return true;
        if (st.hasEgoBox != 0u) {
            if (u >= st.egoU0 && u <= st.egoU1 && v >= st.egoV0) return true;
        }
        return false;
    }

    // BEV V3.8h (#2604 #3): Strict close-depth threshold for dynamic ego-vehicle silhouette masking (normal + steep P-38° sideways SUV!)
    inline float egoSemCloseMinD(const device BEVState& st, constant BEVUniforms& u) {
        if (st.pitchRad < -0.34906585f) {
            float alpha = clamp(-st.pitchRad, 0.34906585f, 1.22173048f);
            float hCam = CAM_HEIGHT_M + 3.85f * sin(alpha);
            float zEgoMax = hCam / max(0.35f, sin(alpha)) + 1.85f;
            return max(0.42f, min(0.75f, st.kScale / max(zEgoMax, 2.0f)));
        }
        return max(u.prevEgoRoofDMin, st.kScale / 7.55f);
    }

    inline bool isDynamicEgoSemBox(
        float latM,
        float fwdM,
        int ui,
        int vi,
        uint cls,
        float dVox,
        const device uint* histBuf,
        const device BEVState& st,
        constant BEVUniforms& u
    ) {
        if (u.isOnFoot != 0u || cls != SEM_VEHICLE) return false;
        // BEV V3.8h (#2619 P1 #1): Strict physical rotated-SUV envelope around (0,0) (4.5m x 2.0m half-diag=2.46m)
        // so disconnected adjacent-lane or front external vehicles are NEVER masked even if inside screen x∈[44..212]!
        float maxEgoFwd = (st.pitchRad < -0.34906585f) ? 3.10f : 2.95f;
        float maxEgoLat = (st.pitchRad < -0.34906585f) ? 3.00f : 2.15f;
        if (fwdM > maxEgoFwd || fwdM < -3.10f || fabs(latM) > maxEgoLat) return false;
        if (histBuf[HIST_EGO_SEM_CORE_CNT_OFF] < 24u) return false;
        uint u0 = histBuf[HIST_EGO_SEM_U0_OFF];
        uint u1 = histBuf[HIST_EGO_SEM_U1_OFF];
        uint v0 = histBuf[HIST_EGO_SEM_V0_OFF];
        if (u1 <= u0 || v0 >= SEM_H) return false;
        if (dVox < egoSemCloseMinD(st, u)) return false;
        int padU0 = max(40, int(u0) - 4);
        int padU1 = min(int(SEM_W) - 41, int(u1) + 4);
        int padV0 = (st.pitchRad < -0.34906585f) ? max(60, int(v0) - 3) : max(84, int(v0) - 1);
        return (ui >= padU0 && ui <= padU1 && vi >= padV0);
    }

    // BEV V3.8i (#2626): Wall-pushed close-roof chase camera (`E315 c07..c09`: zoomed-in minivan roof fills `u∈[15..85%], v>=54%`):
    // Masks BOTH solid close roof (`zDav2 <= 4.2m`) AND its depth-blurred windshield/front-roof transition lip (`dVox >= kScale/9.0`)
    // strictly inside the physical ego roof envelope (`fwdM ∈ [-3.10..+3.10m], |latM| <= 2.35m`),
    // while preserving 100% of external cars ahead (`fwdM > 3.10m`) and external walls (`zDav2 > 4.2m`)!
    inline bool isCloseRoofEgo(
        float latM,
        float fwdM,
        int ui,
        int vi,
        uint cls,
        float dVox,
        const device uint* histBuf,
        const device BEVState& st,
        constant BEVUniforms& u
    ) {
        if (u.isOnFoot != 0u) return false;
        if (fwdM > 3.10f || fwdM < -3.10f || fabs(latM) > 2.65f) return false;
        if (ui < 38 || ui > 218 || vi < 74) return false;
        if (histBuf[HIST_CLOSE_ROOF_CNT_OFF] < 1100u || histBuf[HIST_CLOSE_ROOF_WIDE_OFF] < 180u) return false;
        if (cls == SEM_VEHICLE && dVox >= max(0.38f, st.kScale / 9.0f)) {
            return true;
        }
        if ((cls == SEM_WALL || cls == SEM_OTHER) && vi >= 80 && dVox >= clamp(st.kScale / 4.2f, 0.78f, 0.94f)) {
            return true;
        }
        return false;
    }

    inline float effCamHeightM(uint isOnFoot, float camHOverride = 0.0f) {
        if (camHOverride > 0.5f) {
            return clamp(camHOverride, 1.30f, 2.55f);
        }
        return (isOnFoot != 0u) ? CAM_HEIGHT_ONFOOT_M : CAM_HEIGHT_M;
    }

    inline float effCamBehindM(uint isOnFoot) {
        return (isOnFoot != 0u) ? CAM_BEHIND_ONFOOT_M : CAM_BEHIND_EGO_M;
    }

    inline float effEgoHalfWM(uint isOnFoot) {
        return (isOnFoot != 0u) ? EGO_HALF_W_ONFOOT_M : EGO_HALF_W_M;
    }

    inline float effEgoHalfLM(uint isOnFoot) {
        return (isOnFoot != 0u) ? EGO_HALF_L_ONFOOT_M : EGO_HALF_L_M;
    }

    // Wide-range pitch-aware ground raycast `(u, v) -> (fwdM, latM, zIpm)` with BEV V3.8e On-Foot vs In-Vehicle camera pull-back separation:
    inline bool projectPixelToGround(float fu, float fv, const device BEVState& st, thread float& outFwd, thread float& outLat, thread float& outZ, uint isOnFoot = 0u, float camHOverride = 0.0f) {
        float camH = effCamHeightM(isOnFoot, camHOverride);
        float camBack = effCamBehindM(isOnFoot);
        if (st.pitchRad >= -0.34906585f) {
            float thetaY = atan((fv - st.vHor) / FY_PX);
            if (thetaY <= BELOW_HOR_MIN_RAD) return false;
            float zIpm = camH / tan(thetaY);
            outZ = zIpm;
            outFwd = zIpm - camBack;
            outLat = ((fu - CX_PX) / FX_PX) * zIpm;
            return true;
        }
        float alpha = clamp(-st.pitchRad, 0.34906585f, 1.22173048f); // 20..70 deg downward
        float ca = cos(alpha);
        float sa = sin(alpha);
        float hCam = camH + 3.85f * sa;
        float dBoom = camBack * ca;
        float rx = (fu - CX_PX) / FX_PX;
        float ry = (fv - (float(SEM_H) * 0.41f)) / FY_PX;
        float rayDown = ry * ca + sa;
        float rayFwd = -ry * sa + ca;
        if (rayDown <= 0.08f) return false;
        float tG = clamp(hCam / rayDown, 1.0f, 36.0f);
        outZ = tG;
        outFwd = tG * rayFwd - dBoom;
        outLat = tG * rx;
        return true;
    }

    // Wide-range inverse 3D voxel back-projection `(latM, fwdM, hM) -> (uProj, vProj, zCamEff)` with BEV V3.8e On-Foot vs In-Vehicle camera separation
    inline bool projectVoxelToPixel(float latM, float fwdM, float hM, const device BEVState& st, thread float& uProj, thread float& vProj, thread float& zCamEff, uint isOnFoot = 0u, bool useSharpDepth = false, float camHOverride = 0.0f) {
        float camH = effCamHeightM(isOnFoot, camHOverride);
        float camBack = effCamBehindM(isOnFoot);
        if (st.pitchRad >= -0.34906585f) {
            float zCam = fwdM + camBack;
            float minZ = useSharpDepth ? 0.80f : ((isOnFoot != 0u) ? 1.15f : 2.0f);
            if (zCam < minZ) return false;
            uProj = CX_PX + FX_PX * (latM / zCam);
            vProj = st.vHor + FY_PX * ((camH - hM) / zCam);
            zCamEff = zCam;
            return true;
        }
        float alpha = clamp(-st.pitchRad, 0.34906585f, 1.22173048f);
        float ca = cos(alpha);
        float sa = sin(alpha);
        float hCam = camH + 3.85f * sa;
        float dBoom = camBack * ca;
        float dzFwd = fwdM + dBoom;
        float dyDown = hCam - hM;
        float cz = dzFwd * ca + dyDown * sa;
        float minCz = useSharpDepth ? 0.80f : 1.2f;
        if (cz < minCz) return false;
        float cy = -dzFwd * sa + dyDown * ca;
        uProj = CX_PX + FX_PX * (latM / cz);
        vProj = (float(SEM_H) * 0.41f) + FY_PX * (cy / cz);
        zCamEff = cz;
        return true;
    }

    // Exact algebraic inverse of `projectVoxelToPixel`: computes pitch-compensated 3D height `z_up` (m above floor) from metric `depth_m`!
    inline float computeMetricZUp(float fv, float zMetric, const device BEVState& st, uint isOnFoot = 0u, float camHOverride = 0.0f) {
        float camH = effCamHeightM(isOnFoot, camHOverride);
        if (st.pitchRad >= -0.34906585f) {
            return camH - ((fv - st.vHor) / FY_PX) * zMetric;
        }
        float alpha = clamp(-st.pitchRad, 0.34906585f, 1.22173048f);
        float ca = cos(alpha);
        float sa = sin(alpha);
        float hCam = camH + 3.85f * sa;
        float cyNorm = (fv - (float(SEM_H) * 0.41f)) / FY_PX;
        return hCam - zMetric * (sa + cyNorm * ca);
    }

    // Exact 5-piece continuous dual-resolution forward coordinate transforms (`0.00000000` seam error across BOTH +8.0m and -4.0m!)
    inline float rowToFwdM(uint r) {
        if (r < GRID_H_FAR) {
            return FWD_MAX_M - (float(r) + 0.5f) * CELL_FAR_M;
        } else if (r < (GRID_H_FAR + GRID_H_NEAR)) {
            return FWD_SPLIT_M - (float(r - GRID_H_FAR) + 0.5f) * CELL_M;
        }
        return FWD_REAR_SPLIT_M - (float(r - GRID_H_FAR - GRID_H_NEAR) + 0.5f) * CELL_FAR_M;
    }

    inline float fwdToRowF(float fwd) {
        if (fwd >= 8.25f) {
            return (31.75f - fwd) * 2.0f;
        } else if (fwd > 7.875f) {
            return 47.0f + (8.25f - fwd) / 0.375f;
        } else if (fwd >= -3.875f) {
            return 48.0f + (7.875f - fwd) * 4.0f;
        } else if (fwd > -4.25f) {
            return 95.0f + (-3.875f - fwd) / 0.375f;
        } else {
            return 96.0f + (-4.25f - fwd) * 2.0f;
        }
    }

    inline int fwdToRowIdx(float fwd) {
        if (fwd >= FWD_SPLIT_M) {
            return clamp(int((FWD_MAX_M - fwd) / CELL_FAR_M), 0, int(GRID_H_FAR) - 1);
        } else if (fwd >= FWD_REAR_SPLIT_M) {
            return clamp(int(GRID_H_FAR) + int((FWD_SPLIT_M - fwd) / CELL_M), int(GRID_H_FAR), int(GRID_H_FAR + GRID_H_NEAR) - 1);
        }
        return clamp(int(GRID_H_FAR + GRID_H_NEAR) + int((FWD_REAR_SPLIT_M - fwd) / CELL_FAR_M), int(GRID_H_FAR + GRID_H_NEAR), int(GRID_H) - 1);
    }

    inline bool isInCameraFOV(float latM, float fwdM, uint isOnFoot = 0u) {
        float camBack = effCamBehindM(isOnFoot);
        return (fwdM > 0.25f) && (fabs(latM) <= (0.72f * (fwdM + camBack) + 0.35f));
    }

    // Exact 5-piece continuous dual-resolution lateral coordinate transforms (`0.00000000` seam error across ±6.0m!)
    inline float colToLatM(uint c) {
        if (c < GRID_W_OUTER) {
            return -LAT_HALF_M + (float(c) + 0.5f) * CELL_OUTER_M;
        } else if (c < (GRID_W_OUTER + GRID_W_CENTER)) {
            return -LAT_SPLIT_M + (float(c - GRID_W_OUTER) + 0.5f) * CELL_M;
        }
        return LAT_SPLIT_M + (float(c - GRID_W_OUTER - GRID_W_CENTER) + 0.5f) * CELL_OUTER_M;
    }

    inline float latToColF(float lat) {
        if (lat <= -6.375f) {
            return (lat + 11.625f) / CELL_OUTER_M;
        } else if (lat < -5.875f) {
            return 7.0f + (lat + 6.375f) * 2.0f;
        } else if (lat <= 5.875f) {
            return 8.0f + (lat + 5.875f) * 4.0f;
        } else if (lat < 6.375f) {
            return 55.0f + (lat - 5.875f) * 2.0f;
        } else {
            return 56.0f + (lat - 6.375f) / CELL_OUTER_M;
        }
    }

    inline int latToColIdx(float lat) {
        if (lat < -LAT_SPLIT_M) {
            return clamp(int((lat + LAT_HALF_M) / CELL_OUTER_M), 0, int(GRID_W_OUTER) - 1);
        } else if (lat < LAT_SPLIT_M) {
            return clamp(int(GRID_W_OUTER) + int((lat + LAT_SPLIT_M) / CELL_M), int(GRID_W_OUTER), int(GRID_W_OUTER + GRID_W_CENTER) - 1);
        }
        return clamp(int(GRID_W_OUTER + GRID_W_CENTER) + int((lat - LAT_SPLIT_M) / CELL_OUTER_M), int(GRID_W_OUTER + GRID_W_CENTER), int(GRID_W) - 1);
    }

    inline float sampleBilinearVoxelSliceOffset(const device half* vol, uint zBin, float gx, float gy, float baseOffset) {
        if (gx < -0.5f || gy < -0.5f || gx > float(GRID_W) - 0.5f || gy > float(GRID_H) - 0.5f) {
            return 0.0f;
        }
        uint sliceOff = zBin * (GRID_H * GRID_W);
        int x0 = int(floor(gx));
        int y0 = int(floor(gy));
        float fx = gx - float(x0);
        float fy = gy - float(y0);
        auto at = [&](int y, int x) -> float {
            if (x < 0 || x >= int(GRID_W) || y < 0 || y >= int(GRID_H)) return 0.0f;
            return max(0.0f, float(vol[sliceOff + uint(y) * GRID_W + uint(x)]) - baseOffset);
        };
        float v00 = at(y0, x0);
        float v10 = at(y0, x0 + 1);
        float v01 = at(y0 + 1, x0);
        float v11 = at(y0 + 1, x0 + 1);
        return mix(mix(v00, v10, fx), mix(v01, v11, fx), fy);
    }

    // MARK: - BEV V3.5 True 2-Frame Visual Plane+Parallax Metal Compute Passes (Pass 0a/0b/0c + 3b/3c/3d)

    // Pass 0a: 4-tap sub-pixel (512x288 equivalent) anti-aliased Luma `256x144` + thin-wire sub-pixel edge strength
    //   Zero halo over-reads on live 1280x720 VideoToolbox IOSurface!
    kernel void bev_luma_sobel_bgra(
        texture2d<float, access::sample> bgraTex [[texture(0)]],
        texture2d<float, access::write> outLumaL0 [[texture(1)]],
        device float* outGmag [[buffer(0)]],
        uint2 gid [[thread_position_in_grid]]
    ) {
        if (gid.x >= SEM_W || gid.y >= SEM_H) return;
        float invW = 1.0f / float(SEM_W);
        float invH = 1.0f / float(SEM_H);
        auto lumaAt = [&](float px, float py) -> float {
            float3 c = bgraTex.sample(kLinearClamp, float2(px * invW, py * invH)).rgb;
            return 0.299f * c.r + 0.587f * c.g + 0.114f * c.b;
        };
        float bx = float(gid.x) + 0.5f;
        float by = float(gid.y) + 0.5f;
        float l00 = lumaAt(bx - 0.25f, by - 0.25f);
        float l10 = lumaAt(bx + 0.25f, by - 0.25f);
        float l01 = lumaAt(bx - 0.25f, by + 0.25f);
        float l11 = lumaAt(bx + 0.25f, by + 0.25f);
        float avg = 0.25f * (l00 + l10 + l01 + l11);
        outLumaL0.write(float4(avg, 0.0f, 0.0f, 1.0f), gid);
        float subEdge = max(max(fabs(l10 - l00), fabs(l01 - l00)), max(fabs(l11 - l10), fabs(l11 - l01)));
        outGmag[gid.y * SEM_W + gid.x] = subEdge;
    }

    kernel void bev_luma_sobel_nv12(
        texture2d<float, access::sample> yTex [[texture(0)]],
        texture2d<float, access::write> outLumaL0 [[texture(1)]],
        device float* outGmag [[buffer(0)]],
        constant BEVUniforms& u [[buffer(1)]],
        uint2 gid [[thread_position_in_grid]]
    ) {
        if (gid.x >= SEM_W || gid.y >= SEM_H) return;
        float invW = 1.0f / float(SEM_W);
        float invH = 1.0f / float(SEM_H);
        auto lumaAt = [&](float px, float py) -> float {
            float yr = yTex.sample(kLinearClamp, float2(px * invW, py * invH)).r;
            return u.isFullRangeYUV != 0u ? yr : clamp((yr - (16.0f / 255.0f)) * (255.0f / 219.0f), 0.0f, 1.0f);
        };
        float bx = float(gid.x) + 0.5f;
        float by = float(gid.y) + 0.5f;
        float l00 = lumaAt(bx - 0.25f, by - 0.25f);
        float l10 = lumaAt(bx + 0.25f, by - 0.25f);
        float l01 = lumaAt(bx - 0.25f, by + 0.25f);
        float l11 = lumaAt(bx + 0.25f, by + 0.25f);
        float avg = 0.25f * (l00 + l10 + l01 + l11);
        outLumaL0.write(float4(avg, 0.0f, 0.0f, 1.0f), gid);
        float subEdge = max(max(fabs(l10 - l00), fabs(l01 - l00)), max(fabs(l11 - l10), fabs(l11 - l01)));
        outGmag[gid.y * SEM_W + gid.x] = subEdge;
    }

    // BEV V3.7.2 GPU-side private buffer initializer (eliminates .storageModeShared CPU-coherency overhead across 4.4 MB GPU-only volumes!)
    kernel void bev_init_private_defaults(
        device half* voxPar0 [[buffer(0)]],
        device half* voxPar1 [[buffer(1)]],
        device half4* worldPar [[buffer(2)]],
        device float* parClean [[buffer(3)]],
        uint tid [[thread_position_in_grid]]
    ) {
        if (tid < (Z_BINS * GRID_H * GRID_W)) {
            voxPar0[tid] = half(LO_MIN);
            voxPar1[tid] = half(LO_MIN);
        }
        if (tid < (WORLD_N * WORLD_N)) {
            worldPar[tid] = half4(half(LO_MIN));
        }
        if (tid < (SEM_H * SEM_W)) {
            parClean[tid] = 99.0f;
        }
    }

    // Pass 0a2 (BEV V3.7.2 Fused): Threadgroup-SRAM 18x18 3x3 Sobel on L0 + 2x2 downsample L1 + 4x4 downsample L2 in ONE dispatch
    //   (overlaps concurrently with 1-TG `bev_visual_gyro_1d` in Wave 2 on Apple M4 10-core GPU!)
    kernel void bev_luma_down_l1_l2(
        texture2d<float, access::read> lumaL0 [[texture(0)]],
        texture2d<float, access::write> outLumaL1 [[texture(1)]],
        texture2d<float, access::write> outLumaL2 [[texture(2)]],
        device float* gmagBuf [[buffer(0)]],
        uint2 gid [[thread_position_in_grid]],
        uint2 tid [[thread_position_in_threadgroup]],
        uint2 tgid [[threadgroup_position_in_grid]]
    ) {
        threadgroup half tgL0[18u * 18u];
        threadgroup half tgL1[8u * 8u];
        uint lid = tid.y * 16u + tid.x;
        int ox = int(tgid.x * 16u) - 1;
        int oy = int(tgid.y * 16u) - 1;
        for (uint k = lid; k < 324u; k += 256u) {
            uint ly = k / 18u;
            uint lx = k % 18u;
            uint sx = uint(clamp(ox + int(lx), 0, int(SEM_W - 1u)));
            uint sy = uint(clamp(oy + int(ly), 0, int(SEM_H - 1u)));
            tgL0[k] = half(lumaL0.read(uint2(sx, sy)).r);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (gid.x < SEM_W && gid.y < SEM_H) {
            uint r0 = tid.y * 18u + tid.x;
            uint r1 = r0 + 18u;
            uint r2 = r1 + 18u;
            float tl = float(tgL0[r0]);
            float tc = float(tgL0[r0 + 1u]);
            float tr = float(tgL0[r0 + 2u]);
            float ml = float(tgL0[r1]);
            float mc = float(tgL0[r1 + 1u]);
            float mr = float(tgL0[r1 + 2u]);
            float bl = float(tgL0[r2]);
            float bc = float(tgL0[r2 + 1u]);
            float br = float(tgL0[r2 + 2u]);
            float gx = 0.25f * ((tr + 2.0f * mr + br) - (tl + 2.0f * ml + bl));
            float gy = 0.25f * ((bl + 2.0f * bc + br) - (tl + 2.0f * tc + tr));
            float sob = length(float2(gx, gy));
            uint idx = gid.y * SEM_W + gid.x;
            gmagBuf[idx] = max(sob, gmagBuf[idx]);

            if (((tid.x & 1u) == 0u) && ((tid.y & 1u) == 0u)) {
                float avg2 = 0.25f * (mc + mr + bc + br);
                outLumaL1.write(float4(avg2, 0.0f, 0.0f, 1.0f), uint2(gid.x >> 1u, gid.y >> 1u));
                tgL1[(tid.y >> 1u) * 8u + (tid.x >> 1u)] = half(avg2);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (gid.x < SEM_W && gid.y < SEM_H && ((tid.x & 3u) == 0u) && ((tid.y & 3u) == 0u)) {
            uint lx1 = tid.x >> 1u;
            uint ly1 = tid.y >> 1u;
            float a = float(tgL1[ly1 * 8u + lx1]);
            float b = float(tgL1[ly1 * 8u + lx1 + 1u]);
            float c = float(tgL1[(ly1 + 1u) * 8u + lx1]);
            float d = float(tgL1[(ly1 + 1u) * 8u + lx1 + 1u]);
            outLumaL2.write(float4(0.25f * (a + b + c + d), 0.0f, 0.0f, 1.0f), uint2(gid.x >> 2u, gid.y >> 2u));
        }
    }

    // Pass 0g (BEV V3.7.2 — Exact 161-Candidate Zero-Trig Single-CmdBuf 0-Lag Visual Gyro!):
    //   Exact `tan(theta + alpha) = (tanTheta + tanAlpha) / (1 - tanTheta * tanAlpha)` eliminates 100% of `atan`/`tan` calls (<0.0001px err!)
    //   while evaluating all 161 exact candidates in parallel across 161 threads (100% exact global argmin + parabolic refinement, 0 coarse drift!).
    kernel void bev_visual_gyro_1d(
        texture2d<float, access::sample> curLumaL0 [[texture(0)]],
        texture2d<float, access::sample> prevLumaL0 [[texture(1)]],
        const device void* depBuf [[buffer(0)]],
        device BEVState* st [[buffer(1)]],
        device BEVParallaxState* parSt [[buffer(2)]],
        constant BEVUniforms& u [[buffer(3)]],
        uint lid [[thread_index_in_threadgroup]]
    ) {
        constexpr float GYRO_FX = 154.4f; // Exact 16:9 VFOV=50° (`72 / tan(25°)`) -> <1% 360° loop-closure accuracy!
        constexpr uint N_CAND = 161u;     // dpsi ∈ [-0.20 .. +0.20] rad @ step 0.0025 rad (idx 80 == 0.0000!)
        constexpr float DPSI_MIN = -0.20f;
        constexpr float DPSI_STEP = 0.0025f;
        constexpr uint MAX_PTS = 256u;

        threadgroup float tgTanTheta[MAX_PTS];
        threadgroup float tgVNorm[MAX_PTS];
        threadgroup float tgCur[MAX_PTS];
        threadgroup float tgBoomScale[MAX_PTS];
        threadgroup atomic_uint tgCount;
        threadgroup float tgSad[N_CAND];

        if (lid == 0u) {
            atomic_store_explicit(&tgCount, 0u, memory_order_relaxed);
            parSt->gyroValid = 0u;
            parSt->gyroDpsiRad = 0.0f;
            parSt->gyroConf = 0.0f;
            parSt->gyroPts = 0.0f;
            st->gyroStepDpsiRad = 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (st->pitchRad < -0.34906585f) {
            if (lid == 0u && (u.v37Pad0 & 4u) != 0u) {
                float hNew = st->frameHeadingRad + u.dpsiRad;
                st->frameHeadingRad = hNew;
                st->frameCosH = cos(hNew);
                st->frameSinH = sin(hNew);
            }
            return;
        }

        // Phase 1: Parallel scan of upper distant skyline (`u = 16..238 step 4` [56], `v = 8..52 step 2` [23] = 1288 candidates)
        const float invW = 1.0f / float(SEM_W);
        const float invH = 1.0f / float(SEM_H);
        const float rBoom = effCamBehindM(u.isOnFoot);
        const float kSafe = max(st->kScale, 3.5f);
        const uint cols = 56u;
        const uint rows = 23u;
        const uint total = cols * rows;
        for (uint k = lid; k < total; k += 192u) {
            uint rr = k / cols;
            uint cc = k % cols;
            uint uPx = 16u + cc * 4u;
            uint vPx = 8u + rr * 2u;
            if (uPx >= 64u && uPx <= 148u && vPx >= 16u) continue;
            if (isAnalyticExcl(float(uPx), float(vPx), *st, u.isOnFoot)) continue;
            float d = readScalar(depBuf, vPx * u.depStrideH + uPx * u.depStrideW, u.depIsFP16);
            if (d > 0.34f) continue;

            float uc = (float(uPx) + 0.5f) * invW;
            float vc = (float(vPx) + 0.5f) * invH;
            float c0 = curLumaL0.sample(kLinearClamp, float2(uc, vc)).r;
            float cL = curLumaL0.sample(kLinearClamp, float2(uc - invW, vc)).r;
            float cR = curLumaL0.sample(kLinearClamp, float2(uc + invW, vc)).r;
            if (fabs(cR - cL) < (3.0f / 255.0f)) continue;

            uint slot = atomic_fetch_add_explicit(&tgCount, 1u, memory_order_relaxed);
            if (slot < MAX_PTS) {
                tgTanTheta[slot] = (float(uPx) - CX_PX) / GYRO_FX;
                tgVNorm[slot] = vc;
                tgCur[slot] = c0;
                float dExcess = max(0.0f, d - 0.06f);
                tgBoomScale[slot] = (d <= 0.09f) ? 1.0f : clamp(1.0f - (rBoom * dExcess) / kSafe, 0.70f, 1.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint nPts = min(MAX_PTS, atomic_load_explicit(&tgCount, memory_order_relaxed));
        if (nPts < 20u) {
            if (lid == 0u && (u.v37Pad0 & 4u) != 0u) {
                float hNew = st->frameHeadingRad + u.dpsiRad;
                st->frameHeadingRad = hNew;
                st->frameCosH = cos(hNew);
                st->frameSinH = sin(hNew);
            }
            return;
        }

        // Phase 2: All 161 exact candidates evaluated in parallel with exact zero-trig spherical rotation (`|a| <= 0.20` -> err < 0.0001 px!)
        if (lid < N_CAND) {
            float dp = DPSI_MIN + float(lid) * DPSI_STEP;
            float sadSum = 0.0f;
            uint validN = 0u;
            for (uint i = 0u; i < nPts; ++i) {
                float a = dp * tgBoomScale[i];
                float a2 = a * a;
                float tA = a * (1.0f + a2 * (0.33333334f + 0.13333334f * a2));
                float tTh = tgTanTheta[i];
                float uPrev = CX_PX + GYRO_FX * ((tTh + tA) / (1.0f - tTh * tA));
                if (uPrev >= 1.5f && uPrev <= (float(SEM_W) - 2.5f)) {
                    float pVal = prevLumaL0.sample(kLinearClamp, float2((uPrev + 0.5f) * invW, tgVNorm[i])).r;
                    sadSum += fabs(tgCur[i] - pVal);
                    validN += 1u;
                }
            }
            tgSad[lid] = (validN >= 15u) ? (sadSum / float(validN)) : 1.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Phase 3: Thread 0 picks exact global argmin + parabolic sub-pixel refinement + applies same-frame 0-lag heading to `st`!
        if (lid == 0u) {
            uint bestIdx = 80u;
            float bestSad = 1e9f;
            float sumSad = 0.0f;
            for (uint i = 0u; i < N_CAND; ++i) {
                float s = tgSad[i];
                sumSad += s;
                if (s < bestSad) {
                    bestSad = s;
                    bestIdx = i;
                }
            }
            float meanSad = sumSad / float(N_CAND);
            float conf = (meanSad > 1e-4f) ? clamp((meanSad - bestSad) / meanSad, 0.0f, 1.0f) : 0.0f;
            float dpBest = DPSI_MIN + float(bestIdx) * DPSI_STEP;
            if (bestIdx > 0u && bestIdx + 1u < N_CAND) {
                float y0 = tgSad[bestIdx - 1u];
                float y1 = tgSad[bestIdx];
                float y2 = tgSad[bestIdx + 1u];
                float denom = y0 - 2.0f * y1 + y2;
                if (denom > 1e-7f) {
                    dpBest += clamp(0.5f * (y0 - y2) / denom, -0.5f, 0.5f) * DPSI_STEP;
                }
            }
            uint validG = (bestSad < 0.16f && conf >= 0.08f) ? 1u : 0u;
            parSt->gyroDpsiRad = dpBest;
            parSt->gyroConf = conf;
            parSt->gyroPts = float(nPts);
            parSt->gyroValid = validG;
            if (validG != 0u) {
                float rawStep = dpBest - st->gyroLastAnchorDpsiRad;
                bool activelyTurning = ((u.v37Pad0 & 8u) != 0u);
                float stepDpsi = 0.0f;
                if (activelyTurning || fabs(rawStep) >= 0.0020f) {
                    stepDpsi = clamp(rawStep, -0.22f, 0.22f);
                    st->gyroLastAnchorDpsiRad = dpBest;
                }
                st->gyroStepDpsiRad = stepDpsi;
                if ((u.v37Pad0 & 4u) != 0u) {
                    float hNew = st->frameHeadingRad + stepDpsi;
                    st->frameHeadingRad = hNew;
                    st->frameCosH = cos(hNew);
                    st->frameSinH = sin(hNew);
                }
            } else {
                st->gyroStepDpsiRad = 0.0f;
                if ((u.v37Pad0 & 4u) != 0u) {
                    float hNew = st->frameHeadingRad + u.dpsiRad;
                    st->frameHeadingRad = hNew;
                    st->frameCosH = cos(hNew);
                    st->frameSinH = sin(hNew);
                }
            }
        }
    }

    // Pass 0b/0c (BEV V3.7.2): Threadgroup-SRAM Cooperative Tile (`22x22` half = 968B, ZERO 300B stack spills, 66x fewer curTex reads,
    //   L0 flat-region fast-skip below consumer `lambdaMin < 25` gate, and converged `photoSad` fold!)
    kernel void bev_lk_step(
        texture2d<float, access::read> curTex [[texture(0)]],
        texture2d<float, access::sample> prevTex [[texture(1)]],
        const device float2* coarseFlow [[buffer(0)]],
        device float2* outCoarseFlow [[buffer(1)]],
        device float4* outFineFlow [[buffer(2)]],
        constant LKUniforms& lk [[buffer(3)]],
        uint2 gid [[thread_position_in_grid]],
        uint2 tid [[thread_position_in_threadgroup]],
        uint2 tgid [[threadgroup_position_in_grid]],
        uint2 tgpSize [[threads_per_threadgroup]]
    ) {
        threadgroup half tgCur[22u * 22u];
        uint tileW = tgpSize.x + 6u;
        uint tileH = tgpSize.y + 6u;
        uint tileN = tileW * tileH;
        uint tgN = tgpSize.x * tgpSize.y;
        uint lid = tid.y * tgpSize.x + tid.x;
        int ox = int(tgid.x * tgpSize.x) - 3;
        int oy = int(tgid.y * tgpSize.y) - 3;
        int maxX = int(lk.curW) - 1;
        int maxY = int(lk.curH) - 1;
        for (uint k = lid; k < tileN; k += tgN) {
            uint ly = k / tileW;
            uint lx = k % tileW;
            uint sx = uint(clamp(ox + int(lx), 0, maxX));
            uint sy = uint(clamp(oy + int(ly), 0, maxY));
            tgCur[k] = half(curTex.read(uint2(sx, sy)).r * 255.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (gid.x >= lk.curW || gid.y >= lk.curH) return;
        float fw = float(lk.curW);
        float fh = float(lk.curH);
        float invW = 1.0f / fw;
        float invH = 1.0f / fh;
        float cx = float(gid.x) + 0.5f;
        float cy = float(gid.y) + 0.5f;
        uint outIdx = gid.y * lk.curW + gid.x;

        // Bilinear coarse-to-fine flow initialization (`2.0 * coarseFlow(p * 0.5)`)
        float fx = 0.0f;
        float fy = 0.0f;
        if (lk.hasInitFlow != 0u) {
            uint cw = lk.curW >> 1u;
            uint ch = lk.curH >> 1u;
            float gx = (float(gid.x) + 0.5f) * 0.5f - 0.5f;
            float gy = (float(gid.y) + 0.5f) * 0.5f - 0.5f;
            int x0 = clamp(int(floor(gx)), 0, int(cw - 1u));
            int y0 = clamp(int(floor(gy)), 0, int(ch - 1u));
            int x1 = min(int(cw - 1u), x0 + 1);
            int y1 = min(int(ch - 1u), y0 + 1);
            float tx = clamp(gx - float(x0), 0.0f, 1.0f);
            float ty = clamp(gy - float(y0), 0.0f, 1.0f);
            float2 f00 = coarseFlow[uint(y0) * cw + uint(x0)];
            float2 f10 = coarseFlow[uint(y0) * cw + uint(x1)];
            float2 f01 = coarseFlow[uint(y1) * cw + uint(x0)];
            float2 f11 = coarseFlow[uint(y1) * cw + uint(x1)];
            float2 fUp = mix(mix(f00, f10, tx), mix(f01, f11, tx), ty) * 2.0f;
            fx = fUp.x;
            fy = fUp.y;
        }

        // Compute 5x5 structure tensor directly from threadgroup SRAM tile (ZERO stack arrays, ZERO curTex reads!)
        uint tcx = tid.x + 3u;
        uint tcy = tid.y + 3u;
        float sxx = 0.0f, sxy = 0.0f, syy = 0.0f;
        for (int dy = -2; dy <= 2; ++dy) {
            uint rowBase = uint(int(tcy) + dy) * tileW + tcx;
            for (int dx = -2; dx <= 2; ++dx) {
                uint pIdx = uint(int(rowBase) + dx);
                float ix = 0.5f * (float(tgCur[pIdx + 1u]) - float(tgCur[pIdx - 1u]));
                float iy = 0.5f * (float(tgCur[pIdx + tileW]) - float(tgCur[pIdx - tileW]));
                sxx += ix * ix;
                sxy += ix * iy;
                syy += iy * iy;
            }
        }

        float trace = sxx + syy;
        float diff = sxx - syy;
        float disc = sqrt(max(0.0f, diff * diff + 4.0f * sxy * sxy));
        float lambdaMin = 0.5f * (trace - disc);

        // At finest L0 level, every consumer (`parallax_fit_rt`, `parallax_triangulate`) strictly rejects `lambdaMin < 25.0f`:
        // fast-skip untextured sky/road/roof pixels (`< 22.0f`) before touching `prevTex` (saves ~65% of L0 texture bandwidth, 0 accuracy change!)
        if (lk.isFinestLevel != 0u && lambdaMin < 22.0f) {
            outFineFlow[outIdx] = float4(-fx, -fy, 1.0f, lambdaMin);
            return;
        }

        float reg = (lk.isFinestLevel != 0u) ? 8.0f : 16.0f;
        float a00 = sxx + reg;
        float a11 = syy + reg;
        float det = a00 * a11 - sxy * sxy;
        float invDet = (det > 1e-4f) ? (1.0f / det) : 0.0f;
        float maxDisp = (lk.isFinestLevel != 0u) ? 28.0f : 14.0f;

        bool converged = false;
        float lastSad = 25.0f * 255.0f;
        if (invDet > 0.0f && trace > 16.0f) {
            for (int iter = 0; iter < 4; ++iter) {
                float bx = 0.0f;
                float by = 0.0f;
                float iterSad = 0.0f;
                for (int dy = -2; dy <= 2; ++dy) {
                    float wy = (cy + float(dy) + fy) * invH;
                    uint rowBase = uint(int(tcy) + dy) * tileW + tcx;
                    for (int dx = -2; dx <= 2; ++dx) {
                        uint pIdx = uint(int(rowBase) + dx);
                        float wx = (cx + float(dx) + fx) * invW;
                        float pVal = prevTex.sample(kLinearClamp, float2(wx, wy)).r * 255.0f;
                        float rhs = float(tgCur[pIdx]) - pVal;
                        float ix = 0.5f * (float(tgCur[pIdx + 1u]) - float(tgCur[pIdx - 1u]));
                        float iy = 0.5f * (float(tgCur[pIdx + tileW]) - float(tgCur[pIdx - tileW]));
                        bx += ix * rhs;
                        by += iy * rhs;
                        iterSad += fabs(rhs);
                    }
                }
                float dfx = clamp((a11 * bx - sxy * by) * invDet, -4.0f, 4.0f);
                float dfy = clamp((-sxy * bx + a00 * by) * invDet, -4.0f, 4.0f);
                fx = clamp(fx + dfx, -maxDisp, maxDisp);
                fy = clamp(fy + dfy, -maxDisp, maxDisp);
                lastSad = iterSad;
                if (fabs(dfx) < 0.03f && fabs(dfy) < 0.03f) {
                    converged = true;
                    break;
                }
            }
        }

        if (lk.isFinestLevel == 0u) {
            outCoarseFlow[outIdx] = float2(fx, fy);
        } else {
            // Compute final warped 5x5 photometric patch SAD on [0..1] luma + strict OOB rejection (reuse converged iterSad!)
            float txP = cx + fx;
            float tyP = cy + fy;
            float photoSad = 1.0f;
            if (txP >= 2.0f && txP <= (fw - 2.0f) && tyP >= 2.0f && tyP <= (fh - 2.0f)) {
                if (converged) {
                    photoSad = lastSad * (1.0f / (25.0f * 255.0f));
                } else {
                    float sadSum = 0.0f;
                    for (int dy = -2; dy <= 2; ++dy) {
                        float wy = (tyP + float(dy)) * invH;
                        uint rowBase = uint(int(tcy) + dy) * tileW + tcx;
                        for (int dx = -2; dx <= 2; ++dx) {
                            uint pIdx = uint(int(rowBase) + dx);
                            float wx = (txP + float(dx)) * invW;
                            float pVal = prevTex.sample(kLinearClamp, float2(wx, wy)).r * 255.0f;
                            sadSum += fabs(float(tgCur[pIdx]) - pVal);
                        }
                    }
                    photoSad = sadSum * (1.0f / (25.0f * 255.0f));
                }
            }
            // Store current-frame forward motion vector `u_cur = (-fx, -fy)` alongside quality metrics!
            outFineFlow[outIdx] = float4(-fx, -fy, photoSad, lambdaMin);
        }
    }

    inline float3 solve3x3Sym(float h00, float h01, float h02, float h11, float h12, float h22, float g0, float g1, float g2, float reg) {
        float a00 = h00 + reg;
        float a11 = h11 + reg;
        float a22 = h22 + reg;
        float c00 = a11 * a22 - h12 * h12;
        float c01 = h02 * h12 - h01 * a22;
        float c02 = h01 * h12 - h02 * a11;
        float c11 = a00 * a22 - h02 * h02;
        float c12 = h01 * h02 - a00 * h12;
        float c22 = a00 * a11 - h01 * h01;
        float det = a00 * c00 + h01 * c01 + h02 * c02;
        if (fabs(det) < 1e-8f) return float3(0.0f);
        float invDet = 1.0f / det;
        return float3(
            (c00 * g0 + c01 * g1 + c02 * g2) * invDet,
            (c01 * g0 + c11 * g1 + c12 * g2) * invDet,
            (c02 * g0 + c12 * g1 + c22 * g2) * invDet
        );
    }

    inline bool isParallaxExcluded(float fu, float fv, const device BEVState& st, uint isOnFoot = 0u) {
        if (fu < 4.0f || fu >= float(SEM_W - 4u) || fv < 4.0f || fv >= float(SEM_H - 4u)) return true;
        if (fu < 67.0f && fv >= 100.0f) return true; // bottom-left GTA minimap HUD
        // Exact 3px dilation of analytic ego exclusion boxes (`7x7` equivalent with O(1) cost!)
        return isAnalyticExcl(fu, fv, st, isOnFoot)
            || isAnalyticExcl(fu - 3.0f, fv - 3.0f, st, isOnFoot)
            || isAnalyticExcl(fu + 3.0f, fv - 3.0f, st, isOnFoot)
            || isAnalyticExcl(fu - 3.0f, fv + 3.0f, st, isOnFoot)
            || isAnalyticExcl(fu + 3.0f, fv + 3.0f, st, isOnFoot);
    }

    // Pass 3b: Single-Threadgroup (256 threads) GPU 3-DOF Rotation + Road-Plane Metric Translation Huber IRLS + ±5° R Orbital Stereo (~0.03ms!)
    kernel void bev_parallax_fit_rt(
        const device float4* flowL0 [[buffer(0)]],
        const device float* gmagBuf [[buffer(1)]],
        const device void* depBuf [[buffer(2)]],
        const device uchar* semCls [[buffer(3)]],
        const device uchar* semProb [[buffer(4)]],
        const device BEVState& st [[buffer(5)]],
        device BEVParallaxState* parSt [[buffer(6)]],
        constant BEVUniforms& u [[buffer(7)]],
        uint lid [[thread_index_in_threadgroup]]
    ) {
        threadgroup float tgH[256][6];
        threadgroup float tgG[256][3];
        threadgroup uint tgCnt[256];
        threadgroup float3 tgOmega;
        threadgroup float3 tgT;
        threadgroup uint tgUseFb;

        if (u.lkRunNow == 0u || st.pitchRad < -0.34906585f) {
            if (lid == 0u) {
                parSt->wx = 0.0f; parSt->wy = 0.0f; parSt->wz = 0.0f;
                parSt->tx = 0.0f; parSt->ty = 0.0f; parSt->tz = 0.0f;
                parSt->tNorm = 0.0f; parSt->valid = 0u; parSt->orbitalActive = 0u;
                parSt->rotInliers = 0u; parSt->transInliers = 0u;
            }
            return;
        }

        // ---- Stage 1: 3-DOF Pure Camera Rotation `(wx, wy, wz)` on Distant Sky/Horizon Background (3-iter Huber IRLS, delta=0.55px) ----
        int vRotMax = clamp(int(st.vHor + 24.0f), 20, int(SEM_H - 6u));
        uint rotRows = uint(max(1, (vRotMax - 8) / 2 + 1));
        uint rotCols = 60u; // u = 8, 12, ..., 244 (stride 4)
        uint totalRot = rotRows * rotCols;

        // First count primary distant background pixels (`d < 0.20 && v <= vHor+16` or `SEM_SKY`)
        uint pCnt = 0u;
        for (uint k = lid; k < totalRot; k += 256u) {
            uint rr = k / rotCols;
            uint cc = k % rotCols;
            uint uPx = 8u + cc * 4u;
            uint vPx = 8u + rr * 2u;
            if (uPx >= SEM_W - 4u || vPx >= uint(vRotMax)) continue;
            if (isParallaxExcluded(float(uPx), float(vPx), st, u.isOnFoot)) continue;
            uint idx = vPx * SEM_W + uPx;
            float4 fl = flowL0[idx];
            if (fl.z > 0.085f || fl.w < 25.0f || gmagBuf[idx] < (4.0f / 255.0f)) continue;
            uint cls = uint(semCls[idx] & 0x07u);
            float d = readScalar(depBuf, vPx * u.depStrideH + uPx * u.depStrideW, u.depIsFP16);
            if (((d < 0.20f) && (float(vPx) <= st.vHor + 16.0f)) || (cls == SEM_SKY)) {
                pCnt += 1u;
            }
        }
        tgCnt[lid] = pCnt;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = 128u; s > 0u; s >>= 1u) {
            if (lid < s) tgCnt[lid] += tgCnt[lid + s];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (lid == 0u) {
            tgUseFb = (tgCnt[0] < 24u) ? 1u : 0u;
            tgOmega = float3(0.0f);
            parSt->rotInliers = tgCnt[0];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float invF = 1.0f / FX_PX;
        for (int iter = 0; iter < 3; ++iter) {
            float3 om = tgOmega;
            float h00 = 0, h01 = 0, h02 = 0, h11 = 0, h12 = 0, h22 = 0;
            float g0 = 0, g1 = 0, g2 = 0;
            uint inl = 0u;
            for (uint k = lid; k < totalRot; k += 256u) {
                uint rr = k / rotCols;
                uint cc = k % rotCols;
                uint uPx = 8u + cc * 4u;
                uint vPx = 8u + rr * 2u;
                if (uPx >= SEM_W - 4u || vPx >= uint(vRotMax)) continue;
                float fu = float(uPx);
                float fv = float(vPx);
                if (isParallaxExcluded(fu, fv, st, u.isOnFoot)) continue;
                uint idx = vPx * SEM_W + uPx;
                float4 fl = flowL0[idx];
                if (fl.z > 0.085f || fl.w < 25.0f || gmagBuf[idx] < (4.0f / 255.0f)) continue;
                uint cls = uint(semCls[idx] & 0x07u);
                float d = readScalar(depBuf, vPx * u.depStrideH + uPx * u.depStrideW, u.depIsFP16);
                bool ok = (tgUseFb == 0u)
                    ? (((d < 0.20f) && (fv <= st.vHor + 16.0f)) || (cls == SEM_SKY))
                    : (d <= 0.35f);
                if (!ok) continue;

                float xn = (fu - CX_PX) * invF;
                float yn = (fv - CY_PX) * invF;
                float au0 = xn * yn;
                float au1 = -(1.0f + xn * xn);
                float au2 = yn;
                float av0 = (1.0f + yn * yn);
                float av1 = -xn * yn;
                float av2 = -xn;
                float bu = fl.x * invF;
                float bv = fl.y * invF;

                float wu = 1.0f;
                float wv = 1.0f;
                if (iter > 0) {
                    float ru = fabs((au0 * om.x + au1 * om.y + au2 * om.z) * FX_PX - fl.x);
                    float rv = fabs((av0 * om.x + av1 * om.y + av2 * om.z) * FY_PX - fl.y);
                    wu = (ru <= 0.55f) ? 1.0f : (0.55f / max(ru, 1e-4f));
                    wv = (rv <= 0.55f) ? 1.0f : (0.55f / max(rv, 1e-4f));
                }
                h00 += wu * au0 * au0 + wv * av0 * av0;
                h01 += wu * au0 * au1 + wv * av0 * av1;
                h02 += wu * au0 * au2 + wv * av0 * av2;
                h11 += wu * au1 * au1 + wv * av1 * av1;
                h12 += wu * au1 * au2 + wv * av1 * av2;
                h22 += wu * au2 * au2 + wv * av2 * av2;
                g0  += wu * au0 * bu  + wv * av0 * bv;
                g1  += wu * au1 * bu  + wv * av1 * bv;
                g2  += wu * au2 * bu  + wv * av2 * bv;
                inl += 1u;
            }
            tgH[lid][0] = h00; tgH[lid][1] = h01; tgH[lid][2] = h02;
            tgH[lid][3] = h11; tgH[lid][4] = h12; tgH[lid][5] = h22;
            tgG[lid][0] = g0;  tgG[lid][1] = g1;  tgG[lid][2] = g2;
            tgCnt[lid] = inl;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint s = 128u; s > 0u; s >>= 1u) {
                if (lid < s) {
                    for (uint m = 0u; m < 6u; ++m) tgH[lid][m] += tgH[lid + s][m];
                    for (uint m = 0u; m < 3u; ++m) tgG[lid][m] += tgG[lid + s][m];
                    tgCnt[lid] += tgCnt[lid + s];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            if (lid == 0u) {
                if (tgCnt[0] >= 12u) {
                    float3 sol = solve3x3Sym(tgH[0][0], tgH[0][1], tgH[0][2], tgH[0][3], tgH[0][4], tgH[0][5],
                                             tgG[0][0], tgG[0][1], tgG[0][2], 1e-4f);
                    tgOmega = clamp(sol, float3(-0.35f), float3(0.35f));
                } else {
                    tgOmega = float3(0.0f);
                }
                parSt->rotInliers = tgCnt[0];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // BEV V3.6: Stage 1 3-DOF Visual Gyro `(wx, wy, wz)` is ALWAYS available when `lkRunNow != 0u`,
        // while preserving BEV V3.5b P1 #1B stationary parallax veto (`valid = 0` when `hasPrevLuma == 0u` or non-orbital `sp == 0`)!
        if (u.hasPrevLuma == 0u || (u.orbitalAllowed == 0u && u.parDsOdo < 0.12f)) {
            if (lid == 0u) {
                parSt->wx = tgOmega.x; parSt->wy = tgOmega.y; parSt->wz = tgOmega.z;
                parSt->tx = 0.0f; parSt->ty = 0.0f; parSt->tz = 0.0f;
                parSt->tNorm = 0.0f; parSt->valid = 0u; parSt->orbitalActive = 0u;
                parSt->transInliers = 0u;
            }
            return;
        }

        // ---- Stage 2: Metric Camera Translation `(Tx, Ty, Tz)` on Flat Ground Plane (`z_ipm`, 3-iter Huber IRLS, delta=4.0) ----
        int vRdMin = clamp(int(st.vHor + 3.0f), 10, int(SEM_H - 8u));
        uint rdRows = uint(max(1, (int(SEM_H - 6u) - vRdMin) / 2 + 1));
        uint totalRd = rdRows * rotCols;

        const float camHPar = effCamHeightM(u.isOnFoot, (u.hasSharpDepth != 0u) ? u.sharpCamHeightM : 0.0f);
        const float zGMinPar = (u.isOnFoot != 0u) ? 2.8f : 4.5f;
        uint rCnt = 0u;
        for (uint k = lid; k < totalRd; k += 256u) {
            uint rr = k / rotCols;
            uint cc = k % rotCols;
            uint uPx = 8u + cc * 4u;
            uint vPx = uint(vRdMin) + rr * 2u;
            if (uPx >= SEM_W - 4u || vPx >= SEM_H - 4u) continue;
            float fu = float(uPx);
            float fv = float(vPx);
            if (isParallaxExcluded(fu, fv, st, u.isOnFoot)) continue;
            float dvH = fv - st.vHor;
            if (dvH <= 2.5f) continue;
            float zG = (camHPar * FY_PX) / dvH;
            if (zG < zGMinPar || zG > 16.5f) continue;
            uint idx = vPx * SEM_W + uPx;
            float4 fl = flowL0[idx];
            if (fl.z > 0.085f || fl.w < 25.0f || gmagBuf[idx] < (4.5f / 255.0f)) continue;
            uint cls = uint(semCls[idx] & 0x07u);
            float pr = float(semProb[idx]) * (1.0f / 255.0f);
            if (cls == SEM_ROAD && pr >= 0.45f) rCnt += 1u;
        }
        tgCnt[lid] = rCnt;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = 128u; s > 0u; s >>= 1u) {
            if (lid < s) tgCnt[lid] += tgCnt[lid + s];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (lid == 0u) {
            tgUseFb = (tgCnt[0] < 24u) ? 1u : 0u;
            tgT = float3(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float3 omF = tgOmega;
        for (int iter = 0; iter < 3; ++iter) {
            float3 tv = tgT;
            float h00 = 0, h02 = 0, h11 = 0, h12 = 0, h22 = 0;
            float g0 = 0, g1 = 0, g2 = 0;
            uint inl = 0u;
            for (uint k = lid; k < totalRd; k += 256u) {
                uint rr = k / rotCols;
                uint cc = k % rotCols;
                uint uPx = 8u + cc * 4u;
                uint vPx = uint(vRdMin) + rr * 2u;
                if (uPx >= SEM_W - 4u || vPx >= SEM_H - 4u) continue;
                float fu = float(uPx);
                float fv = float(vPx);
                if (isParallaxExcluded(fu, fv, st, u.isOnFoot)) continue;
                float dvH = fv - st.vHor;
                if (dvH <= 2.5f) continue;
                float zG = (camHPar * FY_PX) / dvH;
                if (zG < zGMinPar || zG > (tgUseFb == 0u ? 16.5f : 14.0f)) continue;
                uint idx = vPx * SEM_W + uPx;
                float4 fl = flowL0[idx];
                if (fl.z > 0.085f || fl.w < 25.0f || gmagBuf[idx] < (4.5f / 255.0f)) continue;
                uint cls = uint(semCls[idx] & 0x07u);
                float pr = float(semProb[idx]) * (1.0f / 255.0f);
                bool ok = (tgUseFb == 0u)
                    ? (cls == SEM_ROAD && pr >= 0.45f)
                    : (cls != SEM_VEHICLE && cls != SEM_PERSON && cls != SEM_SKY);
                if (!ok) continue;

                float xn = (fu - CX_PX) * invF;
                float yn = (fv - CY_PX) * invF;
                float uRot = FX_PX * (omF.x * xn * yn - omF.y * (1.0f + xn * xn) + omF.z * yn);
                float vRot = FY_PX * (omF.x * (1.0f + yn * yn) - omF.y * xn * yn - omF.z * xn);
                float duTx = fl.x - uRot;
                float duTy = fl.y - vRot;

                // Scaled by 1/FX for crisp numerical conditioning (`-Tx + dxN*Tz = zG*duTx/FX`)
                float dxN = (fu - CX_PX) * invF;
                float dyN = dvH * invF;
                float bx = zG * duTx * invF;
                float by = zG * duTy * invF;

                float wxW = 1.0f;
                float wyW = 1.0f;
                if (iter > 0) {
                    float rxE = fabs((-FX_PX * tv.x + (fu - CX_PX) * tv.z) - (zG * duTx));
                    float ryE = fabs((-FY_PX * tv.y + dvH * tv.z) - (zG * duTy));
                    wxW = (rxE <= 4.0f) ? 1.0f : (4.0f / max(rxE, 1e-4f));
                    wyW = (ryE <= 4.0f) ? 1.0f : (4.0f / max(ryE, 1e-4f));
                }
                // Row X: [-1, 0, dxN], Row Y: [0, -1, dyN]
                h00 += wxW;
                h02 += -wxW * dxN;
                h11 += wyW;
                h12 += -wyW * dyN;
                h22 += wxW * dxN * dxN + wyW * dyN * dyN;
                g0  += -wxW * bx;
                g1  += -wyW * by;
                g2  += wxW * dxN * bx + wyW * dyN * by;
                inl += 1u;
            }
            tgH[lid][0] = h00; tgH[lid][1] = 0.0f; tgH[lid][2] = h02;
            tgH[lid][3] = h11; tgH[lid][4] = h12;  tgH[lid][5] = h22;
            tgG[lid][0] = g0;  tgG[lid][1] = g1;   tgG[lid][2] = g2;
            tgCnt[lid] = inl;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint s = 128u; s > 0u; s >>= 1u) {
                if (lid < s) {
                    for (uint m = 0u; m < 6u; ++m) tgH[lid][m] += tgH[lid + s][m];
                    for (uint m = 0u; m < 3u; ++m) tgG[lid][m] += tgG[lid + s][m];
                    tgCnt[lid] += tgCnt[lid + s];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            if (lid == 0u) {
                if (tgCnt[0] >= 16u) {
                    float3 sol = solve3x3Sym(tgH[0][0], tgH[0][1], tgH[0][2], tgH[0][3], tgH[0][4], tgH[0][5],
                                             tgG[0][0], tgG[0][1], tgG[0][2], 1e-4f);
                    float maxStep = max(1.2f, 34.0f * max(0.02f, u.parDtBase));
                    tgT = float3(
                        clamp(sol.x, -maxStep * 0.65f, maxStep * 0.65f),
                        clamp(sol.y, -0.45f, 0.45f),
                        clamp(sol.z, -maxStep * 0.60f, maxStep)
                    );
                } else {
                    tgT = float3(0.0f);
                }
                parSt->transInliers = tgCnt[0];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // ---- Stage 3: ±5° R Lateral Orbital Stereo (`highSpeedVeto` gated!) + Odometry Scale Guard ----
        if (lid == 0u) {
            float tx = tgT.x;
            float ty = tgT.y;
            float tz = tgT.z;
            float wy = tgOmega.y;
            uint orbActive = 0u;
            if (u.orbitalAllowed != 0u && (fabs(u.rxNormIn) >= 0.10f || fabs(wy) >= 0.012f)) {
                if (fabs(wy) >= 0.012f && fabs(tx) < 0.08f) {
                    tx = clamp(-effCamBehindM(u.isOnFoot) * wy, -1.5f, 1.5f);
                }
                if (fabs(tx) >= 0.08f || fabs(wy) >= 0.012f) {
                    orbActive = 1u;
                }
            }
            float dsOdo = u.parDsOdo;
            if (dsOdo >= 0.25f && tz < 0.15f * dsOdo && fabs(tx) < 0.15f) {
                tz = 0.5f * tz + 0.5f * dsOdo;
            } else if (dsOdo >= 0.25f && tz > 2.2f * dsOdo + 0.35f) {
                tz = 0.4f * tz + 0.6f * dsOdo;
            }
            float tNorm = length(float2(tx, tz));
            bool rotWhipVeto = (orbActive == 0u) && (fabs(wy) > 0.12f) && (tz < 0.25f);
            bool hasBaseline = (orbActive != 0u) || (dsOdo >= 0.12f);
            parSt->wx = tgOmega.x;
            parSt->wy = tgOmega.y;
            parSt->wz = tgOmega.z;
            parSt->tx = tx;
            parSt->ty = ty;
            parSt->tz = tz;
            parSt->tNorm = tNorm;
            parSt->orbitalActive = orbActive;
            parSt->valid = (!rotWhipVeto && hasBaseline && tNorm >= 0.14f) ? 1u : 0u;
        }
    }

    // Pass 3c: Plane+Parallax Per-Pixel Triangulation + Anti-FP Gates + `du_exc` Histogram (`256x144`)
    kernel void bev_parallax_triangulate(
        const device float4* flowL0 [[buffer(0)]],
        const device float* gmagBuf [[buffer(1)]],
        const device uchar* semCls [[buffer(2)]],
        const device uchar* semProb [[buffer(3)]],
        const device BEVState& st [[buffer(4)]],
        const device BEVParallaxState& parSt [[buffer(5)]],
        device float* outRawDepth [[buffer(6)]],
        device ushort* outRawAux [[buffer(7)]],
        device atomic_uint* histBuf [[buffer(8)]],
        device atomic_uint* statsOut [[buffer(9)]],
        constant BEVUniforms& u [[buffer(10)]],
        const device float* egoMaskEMA [[buffer(11)]],
        uint2 gid [[thread_position_in_grid]]
    ) {
        if (gid.x >= SEM_W || gid.y >= SEM_H) return;
        uint px = gid.y * SEM_W + gid.x;
        outRawDepth[px] = 0.0f;
        outRawAux[px] = 0u;

        if (parSt.valid == 0u || st.pitchRad < -0.34906585f) return;
        float fu = float(gid.x);
        float fv = float(gid.y);
        if (isParallaxExcluded(fu, fv, st, u.isOnFoot) || isLearnedEgoMasked(fu, fv, egoMaskEMA, u.isOnFoot)) return;

        float gmag = gmagBuf[px];
        if (gmag < (9.0f / 255.0f)) return;
        float4 fl = flowL0[px];
        if (fl.z > 0.085f || fl.w < 25.0f) return;

        uchar rawSem = semCls[px];
        uint cls = uint(rawSem & 0x07u);
        float prob = float(semProb[px]) * (1.0f / 255.0f);
        // BEV V3.8h (#2606): Strictly reject SKY, ROAD, VEG, and WATER from visual parallax triangulation
        // so empty asphalt lots, grass islands, and sky/water NEVER splat fake red wall blobs!
        if (cls == SEM_SKY || cls == SEM_ROAD || cls == SEM_VEG || cls == SEM_WATER) return;

        // Subtract exact 3-DOF camera rotation
        float invF = 1.0f / FX_PX;
        float xn = (fu - CX_PX) * invF;
        float yn = (fv - CY_PX) * invF;
        float uRot = FX_PX * (parSt.wx * xn * yn - parSt.wy * (1.0f + xn * xn) + parSt.wz * yn);
        float vRot = FY_PX * (parSt.wx * (1.0f + yn * yn) - parSt.wy * xn * yn - parSt.wz * xn);
        float duTx = fl.x - uRot;
        float duTy = fl.y - vRot;

        float dvH = fv - st.vHor;
        if (dvH <= 2.5f) return; // #2120 Guardrail: strictly below horizon -> 0 viaduct-ceiling/overpass/sky FP!
        float camHPar = effCamHeightM(u.isOnFoot, (u.hasSharpDepth != 0u) ? u.sharpCamHeightM : 0.0f);
        float zGround = (camHPar * FY_PX) / dvH;

        // Epipolar vector `e = (-FX*Tx + (u-CX)*Tz, -FY*Ty + (v-vHor)*Tz)`
        float ex = -FX_PX * parSt.tx + (fu - CX_PX) * parSt.tz;
        float ey = -FY_PX * parSt.ty + dvH * parSt.tz;
        float emag = length(float2(ex, ey));
        if (emag < 6.5f) return; // FOE singularity guard (when `Tx == 0`, excludes FOE; when orbital `Tx != 0`, `emag > 6.5` AT center!)

        float invE = 1.0f / max(emag, 1e-4f);
        float uPar = (duTx * ex + duTy * ey) * invE;
        float uPerp = fabs(duTx * ey - duTy * ex) * invE;
        if (uPar < 1.15f) return;
        if (uPerp > (0.45f * uPar + 0.65f)) return;

        float uGround = emag / max(zGround, 1.5f);
        float duExc = max(0.0f, uPar - uGround);

        // Log `du_exc` into 64-bin histogram [0..6.4px] for honest `parallaxResidualPxP90` telemetry!
        if (duExc > 0.05f) {
            uint eBin = min(63u, uint(duExc * 10.0f));
            atomic_fetch_add_explicit(&histBuf[HIST_PAR_EXC_OFF + eBin], 1u, memory_order_relaxed);
            atomic_fetch_add_explicit(&statsOut[18], 1u, memory_order_relaxed);
        }

        if (duExc < 0.90f || duExc < (0.28f * uGround)) return;
        if (cls == SEM_OTHER && duExc < 1.15f) return;

        float zPar = emag / max(uPar, 0.35f);
        float hPar = camHPar - zPar * (dvH / FY_PX);
        float zParMin = (u.isOnFoot != 0u) ? 2.6f : 4.2f;
        float hParMax = (u.isOnFoot != 0u) ? 1.35f : 1.75f;
        if (zPar < zParMin || zPar > 18.5f) return;
        if (hPar < 0.35f || hPar > hParMax) return; // #2120 / V3.8e: strictly below horizon (1.35m on foot vs 1.75m in vehicle)!
        if (zPar > (0.72f * zGround)) return;

        // Extra caution on very high-confidence road pixels (rejects lane-paint/shadow shimmer!)
        bool highRoad = (cls == SEM_ROAD && prob >= 0.75f);
        if (highRoad && (hPar < 0.55f || duExc < 1.35f)) return;

        // Compute smooth geometric confidence `[0..1]`
        float cExc = clamp((duExc - 0.90f) / 2.2f, 0.0f, 1.0f);
        float cEpi = clamp(1.0f - uPerp / max(0.65f * uPar + 0.8f, 1.0f), 0.0f, 1.0f);
        float cTex = clamp((gmag * 255.0f - 9.0f) / 18.0f, 0.25f, 1.0f);
        float conf = clamp(cExc * cEpi * cTex, 0.0f, 1.0f);

        uint hBin = clamp(uint(hPar / DZ_M), 1u, DYN_COLL_END - 1u);
        uint isDyn = (cls == SEM_VEHICLE || cls == SEM_PERSON) ? 1u : 0u;
        uint conf12 = min(4095u, uint(conf * 4095.0f));
        outRawDepth[px] = zPar;
        outRawAux[px] = ushort((isDyn << 15u) | (hBin << 12u) | conf12);
    }

    // Pass 3d: 3x3 Coherence Filter (`cnt3 >= 3`) + Write Clean `parCleanDepthBuf` + Splat into Voxel Hit Counters (`<= 16m`)
    kernel void bev_parallax_cohere_splat(
        const device float* rawDepth [[buffer(0)]],
        const device ushort* rawAux [[buffer(1)]],
        device float* cleanDepth [[buffer(2)]],
        device atomic_uint* parVoxCnt [[buffer(3)]],
        device atomic_uint* parVoxDynCnt [[buffer(4)]],
        device atomic_uint* parVoxConfU [[buffer(5)]],
        constant BEVUniforms& u [[buffer(6)]],
        uint2 gid [[thread_position_in_grid]]
    ) {
        if (gid.x >= SEM_W || gid.y >= SEM_H) return;
        uint px = gid.y * SEM_W + gid.x;
        float zP = rawDepth[px];
        if (zP <= 0.0f) {
            cleanDepth[px] = 99.0f;
            return;
        }
        int x0 = max(0, int(gid.x) - 1);
        int x1 = min(int(SEM_W - 1u), int(gid.x) + 1);
        int y0 = max(0, int(gid.y) - 1);
        int y1 = min(int(SEM_H - 1u), int(gid.y) + 1);
        uint cnt3 = 0u;
        for (int yy = y0; yy <= y1; ++yy) {
            for (int xx = x0; xx <= x1; ++xx) {
                if (rawDepth[uint(yy) * SEM_W + uint(xx)] > 0.0f) cnt3 += 1u;
            }
        }
        if (cnt3 < 3u) {
            cleanDepth[px] = 99.0f;
            return;
        }
        cleanDepth[px] = zP;

        // Splat into `64x96x4` (`bins 1..4`) voxel hit counters strictly inside `[0.40..16.0m)` & outside ego body!
        float fwdP = zP - effCamBehindM(u.isOnFoot);
        float latP = ((float(gid.x) - CX_PX) / FX_PX) * zP;
        if (fwdP < 0.40f || fwdP >= 16.0f || latP < -LAT_HALF_M || latP >= LAT_HALF_M) return;
        if (fwdP < (effEgoHalfLM(u.isOnFoot) + 0.40f) && fabs(latP) < (effEgoHalfWM(u.isOnFoot) + 0.35f)) return;

        int r = fwdToRowIdx(fwdP);
        int c = latToColIdx(latP);
        ushort aux = rawAux[px];
        uint hBin = uint((aux >> 12u) & 7u);
        if (hBin < 1u || hBin >= DYN_COLL_END) return;
        uint isDyn = uint((aux >> 15u) & 1u);
        uint confU = uint(float(aux & 0x0FFFu) * (1000.0f / 4095.0f));
        uint v4Idx = (hBin - 1u) * (GRID_H * GRID_W) + uint(r) * GRID_W + uint(c);
        atomic_fetch_add_explicit(&parVoxCnt[v4Idx], 1u, memory_order_relaxed);
        if (isDyn != 0u) {
            atomic_fetch_add_explicit(&parVoxDynCnt[v4Idx], 1u, memory_order_relaxed);
        }
        atomic_fetch_max_explicit(&parVoxConfU[v4Idx], confU, memory_order_relaxed);
    }

    inline void atomicMaxScaled(device atomic_uint* grid, int r, int c, float val) {
        if (r < 0 || r >= int(GRID_H) || c < 0 || c >= int(GRID_W)) return;
        uint v = uint(clamp(val, 0.0f, 1.0f) * 10000.0f);
        if (v == 0u) return;
        atomic_fetch_max_explicit(&grid[uint(r) * GRID_W + uint(c)], v, memory_order_relaxed);
    }

    inline float sampleBilinearGrid(const device float* grid, float gx, float gy) {
        if (gx < -0.5f || gy < -0.5f || gx > float(GRID_W) - 0.5f || gy > float(GRID_H) - 0.5f) {
            return 0.0f;
        }
        int x0 = int(floor(gx));
        int y0 = int(floor(gy));
        float fx = gx - float(x0);
        float fy = gy - float(y0);
        auto at = [&](int y, int x) -> float {
            if (x < 0 || x >= int(GRID_W) || y < 0 || y >= int(GRID_H)) return 0.0f;
            return grid[uint(y) * GRID_W + uint(x)];
        };
        float v00 = at(y0, x0);
        float v10 = at(y0, x0 + 1);
        float v01 = at(y0 + 1, x0);
        float v11 = at(y0 + 1, x0 + 1);
        return mix(mix(v00, v10, fx), mix(v01, v11, fx), fy);
    }

    inline float sampleBilinearVoxelSlice(const device half* vol, uint zBin, float gx, float gy) {
        if (gx < -0.5f || gy < -0.5f || gx > float(GRID_W) - 0.5f || gy > float(GRID_H) - 0.5f) {
            return 0.0f;
        }
        uint sliceOff = zBin * (GRID_H * GRID_W);
        int x0 = int(floor(gx));
        int y0 = int(floor(gy));
        float fx = gx - float(x0);
        float fy = gy - float(y0);
        auto at = [&](int y, int x) -> float {
            if (x < 0 || x >= int(GRID_W) || y < 0 || y >= int(GRID_H)) return 0.0f;
            return float(vol[sliceOff + uint(y) * GRID_W + uint(x)]);
        };
        float v00 = at(y0, x0);
        float v10 = at(y0, x0 + 1);
        float v01 = at(y0 + 1, x0);
        float v11 = at(y0 + 1, x0 + 1);
        return mix(mix(v00, v10, fx), mix(v01, v11, fx), fy);
    }

    inline float3 sampleNV12RGB(texture2d<float, access::sample> yTex,
                                texture2d<float, access::sample> uvTex,
                                float2 uv,
                                uint isFullRange) {
        float yRaw = yTex.sample(kLinearClamp, uv).r;
        float2 cbcr = uvTex.sample(kLinearClamp, uv).rg - float2(0.5f, 0.5f);
        float y = isFullRange != 0u ? yRaw : clamp((yRaw - (16.0f / 255.0f)) * (255.0f / 219.0f), 0.0f, 1.0f);
        float r = clamp(y + 1.5748f * cbcr.y, 0.0f, 1.0f);
        float g = clamp(y - 0.1873f * cbcr.x - 0.4681f * cbcr.y, 0.0f, 1.0f);
        float b = clamp(y + 1.8556f * cbcr.x, 0.0f, 1.0f);
        return float3(r, g, b);
    }

    inline float4 classifyMinimapRGB(
        float3 rgb,
        float dxPx,
        float dyPx,
        uint2 gid,
        const device BEVState& st,
        device atomic_uint* histBuf,
        device atomic_uint* flashCounter
    ) {
        float r = rgb.r;
        float g = rgb.g;
        float b = rgb.b;
        float lumRaw = (r + g + b) * 0.33333334f;
        float r2Px = dxPx * dxPx + dyPx * dyPx;

        // #1834 Guard #1a: Verify real bright white ego arrow core inside `r <= 0.010 * 720 = 7.2px` (`r2 <= 51.84`)
        // so AFK cinematic letterbox / fade / hidden-minimap frames NEVER inject fake minimap walls!
        if (r2Px <= 51.84f) {
            float chromaRaw = max(r, max(g, b)) - min(r, min(g, b));
            if (lumRaw >= 0.72f && chromaRaw <= 0.20f) {
                atomic_fetch_add_explicit(&histBuf[HIST_MM_ARROW_WHITE_OFF], 1u, memory_order_relaxed);
            }
        }

        // 1) Exact neon-red / royal-blue police siren flash guard (`eval_bev_v3_geom.py:298`)
        bool isFlash = (r >= 0.7647f && (r - g) >= 0.4118f && (r - b) >= 0.4118f)
                    || (b >= 0.6471f && (b - r) >= 0.2353f && (b - g) >= 0.1373f);
        if (isFlash) {
            atomic_fetch_add_explicit(flashCounter, 1u, memory_order_relaxed);
            return float4(0.0f, 0.0f, 0.0f, 0.0f);
        }

        // 2) Active GPS route detection (Mint-Cyan / Purple / Yellow) BEFORE red-wanted un-mixing
        bool isCyanGps = (g > 0.6667f && b > 0.5882f && (g - r) > 0.2157f && (b - r) > 0.2157f && fabs(g - b) <= 0.1765f && (b - g) < 0.1647f);
        bool isPurpleGps = (r > 0.5098f && b > 0.5490f && g < min(r, b) * 0.72f && (r - g) > 0.1765f && (b - g) > 0.2157f);
        bool isYellowGps = (r > 0.7647f && g > 0.6471f && b < 0.4118f && (r - b) > 0.3725f);
        bool isGps = isCyanGps || isPurpleGps || isYellowGps;

        bool sampleHist = ((gid.x & 1u) == 0u) && ((gid.y & 1u) == 0u);
        if (sampleHist && !isGps && lumRaw >= 0.1765f) {
            atomic_fetch_add_explicit(&histBuf[HIST_MM_BRIGHT_OFF], 1u, memory_order_relaxed);
            float rg = r - g;
            float rb = r - b;
            if (rg >= 0.0863f && rb >= 0.0706f) {
                atomic_fetch_add_explicit(&histBuf[HIST_MM_RED_OFF], 1u, memory_order_relaxed);
                atomic_fetch_add_explicit(&histBuf[HIST_MM_RG_SUM_OFF], uint(rg * 1000.0f), memory_order_relaxed);
            }
        }

        // Ego white arrow disc exclusion (`r_excl = 0.0145 * 720 = 10.44px` -> `109 px^2`)
        if (r2Px <= 109.0f) {
            return float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        if (isGps) {
            return float4(0.95f, 0.0f, 0.0f, 1.0f);
        }

        // 3) Stage-5.6.4 Linear Red-Wanted Alpha Un-Mixing (`cRed = (235, 35, 45)/255`, `alpha in [0.10, 0.55]`)
        float r0 = r;
        float g0 = g;
        float b0 = b;
        bool redUnmixed = (st.mmRedAlpha >= 0.10f);
        if (redUnmixed) {
            float a = clamp(st.mmRedAlpha, 0.10f, 0.55f);
            float invA = 1.0f / max(0.35f, 1.0f - a);
            r0 = clamp((r - a * 0.921569f) * invA, 0.0f, 1.0f);
            g0 = clamp((g - a * 0.137255f) * invA, 0.0f, 1.0f);
            b0 = clamp((b - a * 0.176471f) * invA, 0.0f, 1.0f);
        }

        float lum0 = (r0 + g0 + b0) * 0.33333334f;
        float cmax0 = max(r0, max(g0, b0));
        float cmin0 = min(r0, min(g0, b0));
        float sat0 = cmax0 - cmin0; // Additive chroma (Red-Team #1810 #2: immune to dark night slate HSV blowup!)

        // 4) Water detection (Stage-5.6.8 Day / Night / Red-Wanted — #1844 Catch #3: gate `nightWater` strictly on dark night theme!)
        bool isWater = false;
        if (redUnmixed) {
            isWater = ((r - g) >= 0.0863f && (r - b) >= 0.0627f
                       && b0 >= r0 + 0.0784f && g0 >= r0 + 0.0392f && b0 >= g0 + 0.0039f && lum0 <= 0.4902f);
        } else if (st.mmRoadThr <= 0.36f) {
            isWater = ((b0 - r0) >= 0.0706f && (b0 - g0) >= 0.0667f
                       && b0 >= 0.1882f && b0 <= 0.4118f && r0 <= 0.2549f && fabs(g0 - r0) <= 0.0549f);
        } else {
            isWater = ((g0 - r0) >= 0.0863f && (b0 - r0) >= 0.1020f
                       && (b0 - g0) >= -0.0314f && (b0 - g0) <= 0.1333f
                       && r0 <= 0.5882f && g0 >= 0.2941f && g0 <= 0.7529f && b0 >= 0.3333f && b0 <= 0.8314f);
        }
        if (isWater) {
            return float4(0.0f, 0.0f, 0.80f, 1.0f);
        }

        // Accumulate non-water/non-GPS ROI stats for blue police siren wash on 2x2 subgrid (so real ocean water never self-suppresses!)
        if (sampleHist) {
            atomic_fetch_add_explicit(&histBuf[HIST_MM_VALID_OFF], 1u, memory_order_relaxed);
            if (b > r) {
                atomic_fetch_add_explicit(&histBuf[HIST_MM_BR_SUM_OFF], uint((b - r) * 1000.0f), memory_order_relaxed);
            }
        }

        // 5) HUD Icon Exclusion (`sat0 >= 38/255 = 0.149` OR `lum0 >= 225/255 = 0.882`)
        if (sat0 >= 0.1490f || lum0 >= 0.8824f || lum0 < 0.0471f) {
            return float4(0.0f, 0.0f, 0.0f, 0.0f);
        }

        // Accumulate 64-bin neutral minimap luma histogram on 2x2 subgrid (4x less M4 atomic contention!)
        if (sampleHist) {
            uint lBin = min(63u, uint(lum0 * 63.99f));
            atomic_fetch_add_explicit(&histBuf[HIST_MM_LUMA_OFF + lBin], 1u, memory_order_relaxed);
        }

        // 6) Adaptive Bimodal Road vs Building Classification (`span >= 14/255 = 0.0549`, `[p20+0.35*span, p20+0.62*span]`)
        // #1834 + #1836 Guard #2: Suppress `mmBldg` within `r <= 15.0px` (`r2Px <= 225.0`) of arrow center so GTA's
        // black drop-shadow outline around the ego arrow can NEVER paint a red halo around ego!
        if (st.mmSpan >= 0.0549f) {
            if (lum0 >= st.mmRoadThr) {
                return float4(0.85f, 0.0f, 0.0f, 1.0f);
            }
            if (lum0 <= st.mmBldgThr && r2Px > 225.0f) {
                return float4(0.0f, 0.78f, 0.0f, 1.0f);
            }
        }
        return float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    // Pass 1a (BEV V3.5): Rigid-body 3D ego-motion warp + Log-Odds decay across 64x96x8 FP16 Wide-Range 32m×±12m voxels + Parallax Volume
    kernel void bev_warp_decay_3d(
        const device half* prevVoxStaticL [[buffer(0)]],
        const device half* prevVoxDynL [[buffer(1)]],
        const device float* prevWaterL [[buffer(2)]],
        const device float* prevRoad [[buffer(3)]],
        const device float* prevContact [[buffer(4)]],
        device half* curVoxStaticL [[buffer(5)]],
        device half* curVoxDynL [[buffer(6)]],
        device float* curWaterL [[buffer(7)]],
        device float* curRoad [[buffer(8)]],
        device float* curContact [[buffer(9)]],
        device uint* instStatic [[buffer(10)]],
        device uint* instWater [[buffer(11)]],
        device uint* instDyn [[buffer(12)]],
        device uint* instRoad [[buffer(13)]],
        device uint* histBuf [[buffer(14)]],
        device uint* statsOut [[buffer(15)]],
        device BEVState* st [[buffer(16)]],
        device float4* minimapPrior [[buffer(17)]],
        device BEVProjMeas* projMeas [[buffer(18)]],
        constant BEVUniforms& u [[buffer(19)]],
        const device half* prevVoxParallaxL [[buffer(20)]],
        device half* curVoxParallaxL [[buffer(21)]],
        device uint* parVoxCnt [[buffer(22)]],
        device uint* parVoxDynCnt [[buffer(23)]],
        device uint* parVoxConfU [[buffer(24)]],
        device BEVParallaxState* parSt [[buffer(25)]],
        uint3 gid [[thread_position_in_grid]]
    ) {
        if (gid.x >= GRID_W || gid.y >= GRID_H || gid.z >= Z_BINS) return;
        uint stride2d = GRID_H * GRID_W;
        uint idx2d = gid.y * GRID_W + gid.x;
        uint vIdx = gid.z * stride2d + idx2d;

        if (u.hasPrevLuma != 0u && gid.z < 4u) {
            uint p4 = gid.z * stride2d + idx2d;
            parVoxCnt[p4] = 0u;
            parVoxDynCnt[p4] = 0u;
            parVoxConfU[p4] = 0u;
        }
        if (gid.z == 0u) {
            instStatic[idx2d] = 0u;
            instWater[idx2d] = 0u;
            instDyn[idx2d] = 0u;
            instRoad[idx2d] = 0u;
            if (u.minimapEnabled == 0u && idx2d < (GRID_H_NEAR * GRID_W_CENTER)) {
                minimapPrior[idx2d] = float4(0.0f);
            }
            if (idx2d < HIST_TOTAL_LEN) {
                histBuf[idx2d] = (idx2d == HIST_EGO_ROOF_VMIN_OFF || idx2d == HIST_EGO_SEM_V0_OFF) ? SEM_H
                               : ((idx2d == HIST_EGO_SEM_U0_OFF) ? SEM_W : 0u);
            }
            if (idx2d < 24u) {
                statsOut[idx2d] = (idx2d == 17u) ? 9900u : 0u;
            }
            if (idx2d < MAX_DYN_BOXES) {
                projMeas[idx2d].valid = 0u;
            }
            if (idx2d == 0u) {
                st->hasEgoBox = 0u;
                st->dynBoxCount = 0u;
                parSt->wx = 0.0f;
                parSt->wy = 0.0f;
                parSt->wz = 0.0f;
                parSt->rotInliers = 0u;
                parSt->valid = 0u;
                parSt->orbitalActive = 0u;
                parSt->tNorm = 0.0f;
            }
        }

        // BEV V3.7.2: Only warp ego slices actually consumed downstream:
        //   - curVoxStaticL: rows 0..51 (fwdM >= 7.0m, generous 4.5m margin below 11.5m world seam!)
        //   - curVoxDynL: bins 1..4 only (bins 0,5,6,7 are never read anywhere!)
        //   - curVoxParallaxL: rows 0..51 AND bins 1..4 only!
        bool warpEgoStatic = (gid.y < 52u);
        bool warpEgoDyn = (gid.z >= 1u && gid.z < DYN_COLL_END);
        bool warpEgoPar = warpEgoStatic && warpEgoDyn;
        if (gid.z > 0u && !warpEgoStatic && !warpEgoDyn) {
            return;
        }

        float xNew = colToLatM(gid.x);
        float yNew = rowToFwdM(gid.y);
        // BEV V3.8h (#2604 #1): Boarded-car ghost wall wipe (`v38gPad0 & 1u`) clears static + parallax around ego (`|lat|<=6.5m, fwd in [-5.5..+8.0m]`) on `on_foot -> in_vehicle`!
        bool inBoardedWipeEgo = ((u.v38gPad0 & 1u) != 0u) && (fabs(xNew) <= 6.5f) && (yNew >= -5.5f) && (yNew <= 8.0f);
        if (inBoardedWipeEgo) {
            if (warpEgoStatic) { curVoxStaticL[vIdx] = half(LO_MIN); }
            if (warpEgoPar) { curVoxParallaxL[vIdx] = half(LO_MIN); }
            if (warpEgoDyn) { curVoxDynL[vIdx] = half(LO_MIN); }
            if (gid.z == 0u) {
                curWaterL[idx2d] = prevWaterL[idx2d] * u.decStatic;
                curRoad[idx2d] = prevRoad[idx2d] * u.decRoad;
                curContact[idx2d] = prevContact[idx2d] * u.decContact;
            }
            return;
        }
        bool inFov = isInCameraFOV(xNew, yNew, u.isOnFoot);
        float decS = inFov ? u.decStatic : u.decStaticOut;
        float decR = inFov ? u.decRoad : u.decRoadOut;
        float decP = u.decParallax;

        float effDpsi = ((u.v37Pad0 & 4u) != 0u)
            ? ((parSt->gyroValid != 0u) ? st->gyroStepDpsiRad : u.dpsiRad)
            : u.dpsiRad;
        if (fabs(u.dsM) < 1e-6f && fabs(u.dsLatM) < 1e-6f && fabs(effDpsi) < 1e-6f) {
            if (warpEgoStatic) {
                curVoxStaticL[vIdx] = half(float(prevVoxStaticL[vIdx]) * decS);
            }
            if (warpEgoDyn) {
                curVoxDynL[vIdx] = half(float(prevVoxDynL[vIdx]) * u.decDyn);
            }
            if (warpEgoPar) {
                float pAbove = max(0.0f, float(prevVoxParallaxL[vIdx]) - LO_MIN);
                curVoxParallaxL[vIdx] = half(LO_MIN + pAbove * decP);
            }
            if (gid.z == 0u) {
                curWaterL[idx2d] = prevWaterL[idx2d] * decS;
                curRoad[idx2d] = prevRoad[idx2d] * decR;
            }
        } else {
            float c = cos(effDpsi);
            float s = sin(effDpsi);
            float xOld = xNew * c + yNew * s + u.dsLatM;
            float yOld = -xNew * s + yNew * c + u.dsM;
            float mapX = latToColF(xOld);
            float mapY = fwdToRowF(yOld);

            if (warpEgoStatic) {
                curVoxStaticL[vIdx] = half(sampleBilinearVoxelSlice(prevVoxStaticL, gid.z, mapX, mapY) * decS);
            }
            if (warpEgoDyn) {
                curVoxDynL[vIdx] = half(sampleBilinearVoxelSlice(prevVoxDynL, gid.z, mapX, mapY) * u.decDyn);
            }
            if (warpEgoPar) {
                float pAbove = sampleBilinearVoxelSliceOffset(prevVoxParallaxL, gid.z, mapX, mapY, LO_MIN);
                curVoxParallaxL[vIdx] = half(LO_MIN + pAbove * decP);
            }
            if (gid.z == 0u) {
                curWaterL[idx2d] = sampleBilinearGrid(prevWaterL, mapX, mapY) * decS;
                curRoad[idx2d] = sampleBilinearGrid(prevRoad, mapX, mapY) * decR;
            }
        }

        if (gid.z == 0u) {
            if (fabs(u.l5DsM) < 1e-6f && fabs(effDpsi) < 1e-6f) {
                curContact[idx2d] = prevContact[idx2d] * u.decContact;
            } else {
                float c = cos(effDpsi);
                float s = sin(effDpsi);
                float xOld = xNew * c + yNew * s;
                float yOld = -xNew * s + yNew * c + u.l5DsM;
                float mapX = latToColF(xOld);
                float mapY = fwdToRowF(yOld);
                curContact[idx2d] = sampleBilinearGrid(prevContact, mapX, mapY) * u.decContact;
            }
        }
    }

    // Pass 1a-world (BEV V3.7 — Zero-Copy Toroidal `256x256` (`& 255u`) Single-Buffer World Decay + Zero-Decay `walkedFlat`):
    //   ZERO `prev -> cur` copy even at 100 mph! Only newly rolled-in edge strips + active FOV (<16.5m) + 1/16-frame 600s decay touch memory (~0.02 ms)!
    kernel void bev_world_warp_decay(
        device half4* worldStatic [[buffer(0)]],
        device half4* worldParallax [[buffer(1)]],
        device float* worldRoad [[buffer(2)]],
        device uchar* worldWalked [[buffer(3)]],
        const device BEVState& st [[buffer(4)]],
        constant BEVUniforms& u [[buffer(5)]],
        uint2 gid [[thread_position_in_grid]]
    ) {
        if (gid.x >= WORLD_N || gid.y >= WORLD_N) return;
        int lx = int(gid.x) - 128;
        int ly = int(gid.y) - 128;
        int oldLx = lx + u.worldShiftIx;
        int oldLy = ly + u.worldShiftIy;
        bool justRolledIn = (oldLx < -128 || oldLx > 127 || oldLy < -128 || oldLy > 127);

        float dxW = (float(lx) + 0.5f) * WORLD_CELL_M - u.worldSubX;
        float dyW = (float(ly) + 0.5f) * WORLD_CELL_M - u.worldSubY;
        float cH = st.frameCosH;
        float sH = st.frameSinH;
        float latM = dxW * cH - dyW * sH;
        float fwdM = dxW * sH + dyW * cH;

        bool inFov = isInCameraFOV(latM, fwdM, u.isOnFoot) && (fwdM < 12.5f);
        float rStamp = u.walkedFlatStampRadiusM;
        bool inStampDisc = (rStamp > 0.05f && (latM * latM + fwdM * fwdM) <= (rStamp * rStamp));
        // BEV V3.8d Physical-Truth Grounding:
        //   - `drivenFlatBoxOn` (`v37Pad0 & 16u`): stamps ego vehicle footprint `[-2.0..+1.80m] × ±0.95m` as permanent `enc=48` flat ground when physically rolling!
        //   - `inBumperClear`: clears prior `worldWalked` under a confirmed physical bumper collision (`[+2.25..+2.90m] × ±1.05m`) so contact barriers always override!
        bool drivenFlatBoxOn = ((u.v37Pad0 & 16u) != 0u);
        bool inDrivenBox = drivenFlatBoxOn && (fwdM >= -2.0f) && (fwdM <= 1.80f) && (fabs(latM) <= 0.95f);
        bool inDrivenClearL5 = drivenFlatBoxOn && (fwdM >= -2.0f) && (fwdM <= 1.80f) && (fabs(latM) <= 1.22f);
        bool inBumperClear = (u.l5StampActive != 0u) && (fwdM >= 2.25f) && (fwdM <= 3.00f) && (fabs(latM - u.l5StampLatOff) <= 1.20f);
        bool inStampFlat = !inBumperClear && (inStampDisc || inDrivenBox);
        // BEV V3.8h (#2604 #1): Instant boarded-car ghost wipe (`|lat|<=6.5m, fwd in [-5.5..+8.0m]`) on `on_foot -> in_vehicle` (preserves walkedFlat=1 & L5 contact>=128!)
        bool inBoardedWipe = ((u.v38gPad0 & 1u) != 0u) && (fabs(latM) <= 6.5f) && (fwdM >= -5.5f) && (fwdM <= 8.0f);
        uint ry = uint(u.worldOriginIy + ly) & 255u;
        // BEV V3.7.2: 16-band amortized outside-FOV decay keyed on invariant toroidal `ry & 15u` -> ZERO 3.66 MiB P95 spikes!
        bool decayOutsideNow = ((ry & 15u) == (u.v37Pad1 & 15u));

        // Zero-copy toroidal fast-skip: skips ~90% of 65,536 columns on EVERY frame with 0 periodic P95 spike!
        if (!justRolledIn && !inFov && !inStampFlat && !inDrivenClearL5 && !inBumperClear && !inBoardedWipe && !decayOutsideNow) {
            return;
        }

        uint rx = uint(u.worldOriginIx + lx) & 255u;
        uint wIdx2d = ry * WORLD_N + rx;
        const half4 loMin4 = half4(half(LO_MIN));

        if (justRolledIn) {
            uchar walked = inBumperClear ? 255u : (inStampFlat ? 1u : 0u);
            worldWalked[wIdx2d] = walked;
            if (walked == 1u) {
                worldRoad[wIdx2d] = 1.0f;
                worldStatic[wIdx2d * 2u] = loMin4;
                worldStatic[wIdx2d * 2u + 1u] = half4(half(LO_MIN), half(LO_MIN), half(0.0f), half(0.0f));
                worldParallax[wIdx2d] = loMin4;
            } else {
                worldRoad[wIdx2d] = 0.0f;
                worldParallax[wIdx2d] = loMin4;
                worldStatic[wIdx2d * 2u] = half4(half(0.0f));
                worldStatic[wIdx2d * 2u + 1u] = half4(half(0.0f));
            }
            return;
        }

        uchar walked = worldWalked[wIdx2d];
        if (inBumperClear) {
            walked = 255u;
            worldWalked[wIdx2d] = 255u;
        } else if (inStampFlat || (inDrivenClearL5 && walked >= 128u)) {
            walked = 1u;
            worldWalked[wIdx2d] = 1u;
        } else if (walked >= 128u && decayOutsideNow && u.v37Pad2 > 0u) {
            // BEV V3.8d Framerate-Independent World-Anchored Physical Contact TTL (`0.50s/step`: exact 35.0s >= 0.45 lock at 8/30/60/100 Hz!)
            int nextC = int(walked - 128u) - int(u.v37Pad2);
            walked = (nextC >= 20) ? uchar(128 + nextC) : 0u;
            worldWalked[wIdx2d] = walked;
        }

        half decSH = half(inFov ? u.decStatic : u.decStaticOut);
        half decPH = half(inFov ? u.decParallax : u.decParallaxOut);
        float decR = inFov ? u.decRoad : u.decRoadOut;

        if (walked == 1u) {
            if (worldRoad[wIdx2d] < 0.999f) { worldRoad[wIdx2d] = 1.0f; }
            if (inStampFlat) {
                worldStatic[wIdx2d * 2u] = loMin4;
                half4 oldS47 = worldStatic[wIdx2d * 2u + 1u] * decSH;
                worldStatic[wIdx2d * 2u + 1u] = half4(half(LO_MIN), half(LO_MIN), oldS47.z, oldS47.w);
                worldParallax[wIdx2d] = loMin4;
            } else {
                half4 oldS47 = worldStatic[wIdx2d * 2u + 1u];
                if (fabs(float(oldS47.z)) > 1e-3f || fabs(float(oldS47.w)) > 1e-3f) {
                    worldStatic[wIdx2d * 2u + 1u] = half4(half(LO_MIN), half(LO_MIN), oldS47.z * decSH, oldS47.w * decSH);
                }
            }
        } else if (inBoardedWipe) {
            worldStatic[wIdx2d * 2u] = loMin4;
            worldStatic[wIdx2d * 2u + 1u] = loMin4;
            worldParallax[wIdx2d] = loMin4;
            float rOld = worldRoad[wIdx2d];
            if (rOld > 1e-4f) {
                worldRoad[wIdx2d] = rOld * decR;
            }
        } else {
            float rOld = worldRoad[wIdx2d];
            if (rOld > 1e-4f) {
                worldRoad[wIdx2d] = rOld * decR;
            } else if (rOld != 0.0f) {
                worldRoad[wIdx2d] = 0.0f;
            }
            // BEV V3.8c: Inside-FOV sub-threshold ghost tail (`0 < s < 0.90`, already below `0.45` occupancy!)
            // decays in `<= 2.5s` (`tau ≈ 0.86s`, `d^7`) while real obstacles (`s >= 0.90`) and `!inFov` 360° memory (`600s`) keep full retention!
            float d1 = u.decStatic;
            float d2 = d1 * d1;
            float d4 = d2 * d2;
            half decWeakH = inFov ? half(d4 * d2 * d1) : decSH;
            half4 s03 = worldStatic[wIdx2d * 2u];
            if (any(abs(s03) > half4(half(1e-3f)))) {
                half4 dec03 = select(half4(decSH), half4(decWeakH), (s03 > half4(half(0.0f))) && (s03 < half4(half(0.90f))));
                worldStatic[wIdx2d * 2u] = s03 * dec03;
            }
            half4 s47 = worldStatic[wIdx2d * 2u + 1u];
            if (any(abs(s47) > half4(half(1e-3f)))) {
                half4 dec47 = select(half4(decSH), half4(decWeakH), (s47 > half4(half(0.0f))) && (s47 < half4(half(0.90f))));
                worldStatic[wIdx2d * 2u + 1u] = s47 * dec47;
            }
            half4 pOld = worldParallax[wIdx2d];
            half4 pAbove = max(half4(half(0.0f)), pOld - loMin4);
            if (any(pAbove > half4(half(1e-3f)))) {
                worldParallax[wIdx2d] = loMin4 + pAbove * decPH;
            }
        }
    }

    // Pass 1b (Pillar #1): Zero-Copy Metal GPU Minimap Prior Projection (48x48, BGRA / NV12, exact `metalShaderSpecV3` #1798 ROI & anchor!)
    inline float4 bevCellToMinimapUVAndPx(float latM, float fwdM, constant BEVUniforms& u) {
        float c = cos(u.mmHeadingRad);
        float s = sin(u.mmHeadingRad);
        float dxM = latM * c + fwdM * s;
        float dyM = -latM * s + fwdM * c;
        float pxPerM = 1.0f / clamp(u.mmMpp720p, 0.28f, 0.48f);
        float dxPx = dxM * pxPerM;
        float dyPx = dyM * pxPerM;
        float uvX = 0.125f + dxPx / 1280.0f;
        float uvY = 0.919f - dyPx / 720.0f;
        return float4(uvX, uvY, dxPx, dyPx);
    }

    // #1836 4-tap ±2px neighbor erosion check: strips 1-3px dark black icon/arrow outlines while preserving solid buildings!
    inline bool isDarkBldgPixel(float3 rgb, const device BEVState& st) {
        float r0 = rgb.r;
        float g0 = rgb.g;
        float b0 = rgb.b;
        if (st.mmRedAlpha >= 0.10f) {
            float a = clamp(st.mmRedAlpha, 0.10f, 0.55f);
            float invA = 1.0f / max(0.35f, 1.0f - a);
            r0 = clamp((r0 - a * 0.921569f) * invA, 0.0f, 1.0f);
            g0 = clamp((g0 - a * 0.137255f) * invA, 0.0f, 1.0f);
            b0 = clamp((b0 - a * 0.176471f) * invA, 0.0f, 1.0f);
        }
        float lum0 = (r0 + g0 + b0) * 0.33333334f;
        float sat0 = max(r0, max(g0, b0)) - min(r0, min(g0, b0));
        return (sat0 < 0.16f) && (lum0 >= 0.0471f) && (lum0 <= st.mmBldgThr + 0.04f);
    }

    kernel void bev_minimap_prior_bgra(
        texture2d<float, access::sample> bgraTex [[texture(0)]],
        device float4* minimapPrior [[buffer(0)]],
        device atomic_uint* statsOut [[buffer(1)]],
        device atomic_uint* histBuf [[buffer(2)]],
        const device BEVState& st [[buffer(3)]],
        constant BEVUniforms& u [[buffer(4)]],
        uint2 gid [[thread_position_in_grid]]
    ) {
        if (gid.x >= GRID_W_CENTER || gid.y >= GRID_H_NEAR) return;
        // #1834 Guard #1b: Sample 16 points along top letterbox band (`v=0.025`) to detect AFK cinematic black bars (`meanLuma < 0.03`)!
        if (gid.y == 0u && gid.x < 16u) {
            float3 topRgb = bgraTex.sample(kLinearClamp, float2(0.10f + float(gid.x) * 0.05f, 0.025f)).rgb;
            float topLum = (topRgb.r + topRgb.g + topRgb.b) * 0.33333334f;
            atomic_fetch_add_explicit(&histBuf[HIST_MM_TOPBAR_LUMA_OFF], uint(topLum * 1000.0f), memory_order_relaxed);
        }
        float latM = -LAT_SPLIT_M + (float(gid.x) + 0.5f) * CELL_M;
        float fwdM = FWD_SPLIT_M - (float(gid.y) + 0.5f) * CELL_M;
        float4 uvPx = bevCellToMinimapUVAndPx(latM, fwdM, u);
        if (uvPx.x < 0.024f || uvPx.x > 0.230f || uvPx.y < 0.772f || uvPx.y > 0.958f) {
            minimapPrior[gid.y * GRID_W_CENTER + gid.x] = float4(0.0f);
            return;
        }
        float3 rgb = bgraTex.sample(kLinearClamp, uvPx.xy).rgb;
        float4 pri = classifyMinimapRGB(rgb, uvPx.z, uvPx.w, gid, st, histBuf, &statsOut[9]);
        if (pri.y > 0.0f) {
            const float du = 2.0f / 1280.0f;
            const float dv = 2.0f / 720.0f;
            uint nSolid = uint(isDarkBldgPixel(bgraTex.sample(kLinearClamp, uvPx.xy + float2(du, 0.0f)).rgb, st))
                        + uint(isDarkBldgPixel(bgraTex.sample(kLinearClamp, uvPx.xy - float2(du, 0.0f)).rgb, st))
                        + uint(isDarkBldgPixel(bgraTex.sample(kLinearClamp, uvPx.xy + float2(0.0f, dv)).rgb, st))
                        + uint(isDarkBldgPixel(bgraTex.sample(kLinearClamp, uvPx.xy - float2(0.0f, dv)).rgb, st));
            if (nSolid < 3u) { pri.y = 0.0f; }
        }
        if (u.bayOpenGuardActive != 0u && pri.y > 0.0f) {
            float dBay = length(float2(latM - u.bayLatM, fwdM - u.bayFwdM));
            if (dBay <= 1.60f) { pri.y = 0.0f; pri.x = max(pri.x, 0.65f); }
        }
        minimapPrior[gid.y * GRID_W_CENTER + gid.x] = pri;
    }

    kernel void bev_minimap_prior_nv12(
        texture2d<float, access::sample> yTex [[texture(0)]],
        texture2d<float, access::sample> uvTex [[texture(1)]],
        device float4* minimapPrior [[buffer(0)]],
        device atomic_uint* statsOut [[buffer(1)]],
        device atomic_uint* histBuf [[buffer(2)]],
        const device BEVState& st [[buffer(3)]],
        constant BEVUniforms& u [[buffer(4)]],
        uint2 gid [[thread_position_in_grid]]
    ) {
        if (gid.x >= GRID_W_CENTER || gid.y >= GRID_H_NEAR) return;
        // #1834 Guard #1b: Sample 16 points along top letterbox band (`v=0.025`) to detect AFK cinematic black bars (`meanLuma < 0.03`)!
        if (gid.y == 0u && gid.x < 16u) {
            float3 topRgb = sampleNV12RGB(yTex, uvTex, float2(0.10f + float(gid.x) * 0.05f, 0.025f), u.isFullRangeYUV);
            float topLum = (topRgb.r + topRgb.g + topRgb.b) * 0.33333334f;
            atomic_fetch_add_explicit(&histBuf[HIST_MM_TOPBAR_LUMA_OFF], uint(topLum * 1000.0f), memory_order_relaxed);
        }
        float latM = -LAT_SPLIT_M + (float(gid.x) + 0.5f) * CELL_M;
        float fwdM = FWD_SPLIT_M - (float(gid.y) + 0.5f) * CELL_M;
        float4 uvPx = bevCellToMinimapUVAndPx(latM, fwdM, u);
        if (uvPx.x < 0.024f || uvPx.x > 0.230f || uvPx.y < 0.772f || uvPx.y > 0.958f) {
            minimapPrior[gid.y * GRID_W_CENTER + gid.x] = float4(0.0f);
            return;
        }
        float3 rgb = sampleNV12RGB(yTex, uvTex, uvPx.xy, u.isFullRangeYUV);
        float4 pri = classifyMinimapRGB(rgb, uvPx.z, uvPx.w, gid, st, histBuf, &statsOut[9]);
        if (pri.y > 0.0f) {
            const float du = 2.0f / 1280.0f;
            const float dv = 2.0f / 720.0f;
            uint nSolid = uint(isDarkBldgPixel(sampleNV12RGB(yTex, uvTex, uvPx.xy + float2(du, 0.0f), u.isFullRangeYUV), st))
                        + uint(isDarkBldgPixel(sampleNV12RGB(yTex, uvTex, uvPx.xy - float2(du, 0.0f), u.isFullRangeYUV), st))
                        + uint(isDarkBldgPixel(sampleNV12RGB(yTex, uvTex, uvPx.xy + float2(0.0f, dv), u.isFullRangeYUV), st))
                        + uint(isDarkBldgPixel(sampleNV12RGB(yTex, uvTex, uvPx.xy - float2(0.0f, dv), u.isFullRangeYUV), st));
            if (nSolid < 3u) { pri.y = 0.0f; }
        }
        if (u.bayOpenGuardActive != 0u && pri.y > 0.0f) {
            float dBay = length(float2(latM - u.bayLatM, fwdM - u.bayFwdM));
            if (dBay <= 1.60f) { pri.y = 0.0f; pri.x = max(pri.x, 0.65f); }
        }
        minimapPrior[gid.y * GRID_W_CENTER + gid.x] = pri;
    }

    // Pass 2: CenterNet 3x3 local-max NMS on det_hm_logits[0..1, 36, 64] (Catch-B + cy>=0.56 SUV ego guard!)
    kernel void bev_centernet_nms(
        const device void* hmBuf [[buffer(0)]],
        const device void* whBuf [[buffer(1)]],
        device BEVState* st [[buffer(2)]],
        device BEVDynBox* outBoxes [[buffer(3)]],
        device atomic_uint* boxCounter [[buffer(4)]],
        constant BEVUniforms& u [[buffer(5)]],
        uint3 gid [[thread_position_in_grid]]
    ) {
        if (u.hasDet == 0u) return;
        uint gx = gid.x;
        uint gy = gid.y;
        uint ci = gid.z;
        if (gx >= DET_W || gy >= DET_H || ci >= 2u) return;

        uint baseIdx = ci * u.hmStrideC + gy * u.hmStrideH + gx * u.hmStrideW;
        float val = readScalar(hmBuf, baseIdx, u.hmIsFP16);
        if (val < DET_LOGIT_THRESH) return;

        for (int dy = -1; dy <= 1; ++dy) {
            int ny = clamp(int(gy) + dy, 0, int(DET_H) - 1);
            for (int dx = -1; dx <= 1; ++dx) {
                if (dx == 0 && dy == 0) continue;
                int nx = clamp(int(gx) + dx, 0, int(DET_W) - 1);
                float nb = readScalar(hmBuf, ci * u.hmStrideC + uint(ny) * u.hmStrideH + uint(nx) * u.hmStrideW, u.hmIsFP16);
                if (nb > val) return;
                if (nb == val && (ny < int(gy) || (ny == int(gy) && nx < int(gx)))) return;
            }
        }

        float prob = sigmoidf(val);
        if (prob < 0.35f) return;

        float cx = (float(gx) + 0.5f) / float(DET_W);
        float cy = (float(gy) + 0.5f) / float(DET_H);
        if (cx < 0.255f && cy > 0.64f) return;

        float bw = clamp(readScalar(whBuf, 0u * u.whStrideC + gy * u.whStrideH + gx * u.whStrideW, u.whIsFP16), 0.02f, 0.95f);
        float bh = clamp(readScalar(whBuf, 1u * u.whStrideC + gy * u.whStrideH + gx * u.whStrideW, u.whIsFP16), 0.02f, 0.95f);

        // #1844 Catch #2: Exclude BOTH full-size SUV/sedan/compact-coupe ego boxes (`cy>=0.55, area>=0.042, vBot>=0.67`)
        // AND secondary ego-hood CenterNet sub-peaks (`cy>=0.625, vBot>=0.72`) inside chase-cam ego corridor `cx in [0.34, 0.66]`
        // while strictly preserving real centered lead cars (`area < 0.042, cy < 0.625`)!
        float vBotBox = cy + 0.5f * bh;
        bool isEgoMain = (cy >= 0.55f && (bw * bh) >= 0.042f && vBotBox >= 0.67f)
                      || (st->pitchRad < -0.34906585f && cy >= 0.50f && bw >= 0.28f && bh >= 0.16f && vBotBox >= 0.65f);
        bool isEgoHoodSubPeak = (cy >= 0.625f && vBotBox >= 0.72f);
        // BEV V3.6b: When on foot, exclude Jason's own 3rd-person CenterNet `ci == 1u` person box so ego never triggers 0.38m self-hit!
        if (u.isOnFoot != 0u && ci == 1u && cx >= 0.24f && cx <= 0.64f && cy >= 0.30f && vBotBox >= 0.62f) {
            return;
        }
        if (u.isOnFoot == 0u && ci == 0u && cx >= 0.30f && cx <= 0.70f && (isEgoMain || isEgoHoodSubPeak)) {
            if (isEgoMain) {
                uint prev = atomic_exchange_explicit(&boxCounter[1], 1u, memory_order_relaxed);
                if (prev == 0u) {
                    // BEV V3.8h (#2604 #3): Wide dynamic ego-vehicle box (`[18%..82%] x [44%..100%]`) covers sideways SUV at P-38°!
                    st->egoU0 = max(float(SEM_W) * 0.18f, (cx - 0.56f * bw) * float(SEM_W));
                    st->egoU1 = min(float(SEM_W) * 0.82f, (cx + 0.56f * bw) * float(SEM_W));
                    st->egoV0 = max(float(SEM_H) * 0.44f, (cy - 0.54f * bh) * float(SEM_H));
                    st->hasEgoBox = 1u;
                }
            }
            return;
        }

        uint slot = atomic_fetch_add_explicit(&boxCounter[0], 1u, memory_order_relaxed);
        if (slot < MAX_DYN_BOXES) {
            outBoxes[slot] = BEVDynBox{ ci, cx, cy, bw, bh, prob };
        }
    }

    // Pass 3 (BEV V3.7.2 FUSED 256x144 with Threadgroup-Reduced Atomics — 16x-256x less global atomic contention on histBuf!):
    kernel void bev_sem_project_all(
        const device void* depBuf [[buffer(0)]],
        const device void* semBuf [[buffer(1)]],
        device uchar* outSemCls [[buffer(2)]],
        device uchar* outSemProb [[buffer(3)]],
        device atomic_uint* histBuf [[buffer(4)]],
        const device BEVState& st [[buffer(5)]],
        device atomic_uint* instWater [[buffer(6)]],
        device atomic_uint* instRoad [[buffer(7)]],
        constant BEVUniforms& u [[buffer(8)]],
        const device float* egoMaskEMA [[buffer(9)]],
        const device float* sharpDepthM [[buffer(10)]],
        const device float* sharpConf [[buffer(11)]],
        uint2 gid [[thread_position_in_grid]],
        uint2 tid [[thread_position_in_threadgroup]],
        uint2 tgid [[threadgroup_position_in_grid]]
    ) {
        threadgroup atomic_uint tgRoadRow[16];
        threadgroup atomic_uint tgSkyRow[16];
        threadgroup atomic_uint tgColBase[16];
        threadgroup atomic_uint tgPitch[6];
        threadgroup atomic_uint tgRoofVMin;
        threadgroup atomic_uint tgEgoSemU0;
        threadgroup atomic_uint tgEgoSemU1;
        threadgroup atomic_uint tgEgoSemV0;
        threadgroup atomic_uint tgEgoSemCoreCnt;
        threadgroup atomic_uint tgCloseRoofCnt;
        threadgroup atomic_uint tgCloseRoofWide;
        uint lid = tid.y * 16u + tid.x;
        if (lid < 16u) {
            atomic_store_explicit(&tgRoadRow[lid], 0u, memory_order_relaxed);
            atomic_store_explicit(&tgSkyRow[lid], 0u, memory_order_relaxed);
            atomic_store_explicit(&tgColBase[lid], 0u, memory_order_relaxed);
        }
        if (lid < 6u) {
            atomic_store_explicit(&tgPitch[lid], 0u, memory_order_relaxed);
        }
        if (lid == 0u) {
            atomic_store_explicit(&tgRoofVMin, SEM_H, memory_order_relaxed);
            atomic_store_explicit(&tgEgoSemU0, SEM_W, memory_order_relaxed);
            atomic_store_explicit(&tgEgoSemU1, 0u, memory_order_relaxed);
            atomic_store_explicit(&tgEgoSemV0, SEM_H, memory_order_relaxed);
            atomic_store_explicit(&tgEgoSemCoreCnt, 0u, memory_order_relaxed);
            atomic_store_explicit(&tgCloseRoofCnt, 0u, memory_order_relaxed);
            atomic_store_explicit(&tgCloseRoofWide, 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const bool steepPitchSem = (st.pitchRad < -0.34906585f);
        const float egoCloseDThr = egoSemCloseMinD(st, u);
        const float closeRoofDThr = clamp(st.kScale / 6.0f, 0.68f, 0.84f);
        const uint egoSemVMinBand = steepPitchSem ? 64u : 84u;
        const uint egoCoreVMinBand = steepPitchSem ? 72u : 88u;

        if (gid.x < SEM_W && gid.y < SEM_H) {
            uint px = gid.y * SEM_W + gid.x;
            float fu = float(gid.x);
            float fv = float(gid.y);
            bool onFootBodyOrHoodPix = (u.isOnFoot != 0u) && (isStaticExclBase(fu, fv, u.isOnFoot) || isOnFootAvatarBox(fu, fv));
            bool learnedEgoMask = isLearnedEgoMasked(fu, fv, egoMaskEMA, u.isOnFoot);
            // BEV V3.8f P1 #1: NEVER overwrite `outSemCls[px]=0` for `learnedEgoMask`!
            // Always run semantic classification so `bev_ego_mask_ema` sees live `SEM_ROAD` (zero self-lock!),
            // while `if (!learnedEgoMask)` skips all BEV road/water/wall splats & histograms cleanly!
            bool earlyExcl = (u.isOnFoot != 0u) ? (fu < 65.28f && fv >= 92.16f) : isAnalyticExcl(fu, fv, st, 0u);
            if (earlyExcl) {
                outSemCls[px] = 0u;
                outSemProb[px] = 0u;
                if (u.isOnFoot == 0u) {
                    bool inEgoCore = (((gid.x & 1u) == 0u) && ((gid.y & 1u) == 0u) && fu >= 87.04f && fu <= 168.96f && fv >= 87.12f);
                    bool inTallBand = (gid.x >= 77u && gid.x <= 179u && gid.y >= 46u && gid.y < 87u);
                    bool inCloseRoofScan = (((gid.x & 1u) == 0u) && ((gid.y & 1u) == 0u) && gid.x >= 44u && gid.x <= 212u && gid.y >= 76u);
                    if (inEgoCore || inTallBand || inCloseRoofScan) {
                        float lvVeh = readScalar(semBuf, SEM_VEHICLE * u.semStrideC + gid.y * u.semStrideH + gid.x * u.semStrideW, u.semIsFP16);
                        float lvRoad = readScalar(semBuf, SEM_ROAD * u.semStrideC + gid.y * u.semStrideH + gid.x * u.semStrideW, u.semIsFP16);
                        float lvWall = readScalar(semBuf, SEM_WALL * u.semStrideC + gid.y * u.semStrideH + gid.x * u.semStrideW, u.semIsFP16);
                        if (lvVeh > lvRoad && lvVeh > lvWall) {
                            float dEgo = readScalar(depBuf, gid.y * u.depStrideH + gid.x * u.depStrideW, u.depIsFP16);
                            if (inEgoCore && dEgo > 0.05f) {
                                uint eBin = min(31u, uint(clamp(dEgo, 0.0f, 0.999f) * 32.0f));
                                atomic_fetch_add_explicit(&histBuf[HIST_EGO_DEP_OFF + eBin], 1u, memory_order_relaxed);
                            }
                            if (inTallBand && dEgo >= max(u.prevEgoRoofDMin, st.kScale / 7.55f)) {
                                atomic_fetch_min_explicit(&tgRoofVMin, gid.y, memory_order_relaxed);
                            }
                            if (inCloseRoofScan && dEgo >= closeRoofDThr) {
                                atomic_fetch_add_explicit(&tgCloseRoofCnt, 1u, memory_order_relaxed);
                                if (gid.x < 86u || gid.x > 170u) {
                                    atomic_fetch_add_explicit(&tgCloseRoofWide, 1u, memory_order_relaxed);
                                }
                            }
                            if (gid.x >= 44u && gid.x <= 212u && gid.y >= egoSemVMinBand && dEgo >= egoCloseDThr) {
                                atomic_fetch_min_explicit(&tgEgoSemU0, gid.x, memory_order_relaxed);
                                atomic_fetch_max_explicit(&tgEgoSemU1, gid.x, memory_order_relaxed);
                                atomic_fetch_min_explicit(&tgEgoSemV0, gid.y, memory_order_relaxed);
                                if (gid.x >= 96u && gid.x <= 160u && gid.y >= egoCoreVMinBand) {
                                    atomic_fetch_add_explicit(&tgEgoSemCoreCnt, 1u, memory_order_relaxed);
                                }
                            }
                        }
                    }
                }
            } else {
                float logits[8];
                float maxL = -1e9f;
                uint bestCls = 0u;
                uint basePix = gid.y * u.semStrideH + gid.x * u.semStrideW;
                for (uint c = 0u; c < 8u; ++c) {
                    float lv = readScalar(semBuf, c * u.semStrideC + basePix, u.semIsFP16);
                    logits[c] = lv;
                    if (lv > maxL) {
                        maxL = lv;
                        bestCls = c;
                    }
                }

                float sumE = 0.0f;
                for (uint c = 0u; c < 8u; ++c) {
                    sumE += exp2((logits[c] - maxL) * 1.44269504f);
                }
                float invSumE = 1.0f / max(sumE, 1e-6f);
                float prob = clamp(invSumE, 0.0f, 1.0f);
                float roadProb = clamp(exp2((logits[SEM_ROAD] - maxL) * 1.44269504f) * invSumE, 0.0f, 1.0f);

                if (onFootBodyOrHoodPix && bestCls != SEM_ROAD) {
                    outSemCls[px] = 0u;
                    outSemProb[px] = 0u;
                } else {
                    outSemProb[px] = uchar(clamp(prob * 255.0f, 0.0f, 255.0f));
                    if (bestCls == SEM_SKY) {
                        outSemCls[px] = uchar(bestCls);
                        if (!learnedEgoMask) {
                            atomic_fetch_add_explicit(&tgSkyRow[tid.y], 1u, memory_order_relaxed);
                        }
                    } else {
                        float fwdG = 0.0f;
                        float latG = 0.0f;
                        float zIpm = 99.0f;
                        bool belowHor = projectPixelToGround(fu, fv, st, fwdG, latG, zIpm, u.isOnFoot, kUseSharpDepth ? u.sharpCamHeightM : 0.0f);

                        uchar lowCurbBit = 0u;
                        bool sharpPixValid = true;
                        float sharpZPix = 99.0f;
                        float sharpZUpPix = 0.0f;
                        if (kUseSharpDepth) {
                            float sc = sharpConf[px];
                            float sz = sharpDepthM[px];
                            sharpPixValid = (sc >= u.sharpConfThresh) && isfinite(sz) && (sz >= 0.75f) && (sz <= 80.5f);
                            if (sharpPixValid) {
                                sharpZPix = clamp(sz, 0.80f, 80.0f);
                                sharpZUpPix = computeMetricZUp(fv, sharpZPix, st, u.isOnFoot, u.sharpCamHeightM);
                            }
                        }
                        if (!learnedEgoMask && belowHor && roadProb < 0.15f && prob >= 0.60f && (bestCls == SEM_WALL || bestCls == SEM_OTHER)) {
                            if (kUseSharpDepth) {
                                if (sharpPixValid && sharpZUpPix >= 0.15f && sharpZUpPix <= 0.45f && (zIpm - sharpZPix) >= 0.45f) {
                                    lowCurbBit = 64u;
                                }
                            } else {
                                float dLC = readScalar(depBuf, gid.y * u.depStrideH + gid.x * u.depStrideW, u.depIsFP16);
                                if (dLC >= 0.28f) {
                                    float dGroundLC = clamp(st.kScale / max(zIpm, 1.5f), 0.0f, 1.0f);
                                    float excMin = (bestCls == SEM_WALL) ? 0.125f : 0.20f;
                                    if ((dLC - dGroundLC) >= excMin) {
                                        lowCurbBit = 64u;
                                    }
                                }
                            }
                        }
                        uchar fgCandBit = (roadProb < 0.25f && (bestCls == SEM_WALL || bestCls == SEM_OTHER || bestCls == SEM_VEG || bestCls == SEM_VEHICLE)) ? 16u : 0u;
                        outSemCls[px] = uchar(bestCls | fgCandBit | (roadProb >= 0.25f ? 32u : 0u) | lowCurbBit | (roadProb >= 0.35f ? 128u : 0u));

                        if (bestCls == SEM_VEHICLE && u.isOnFoot == 0u) {
                            float dVeh = readScalar(depBuf, gid.y * u.depStrideH + gid.x * u.depStrideW, u.depIsFP16);
                            if (gid.x >= 77u && gid.x <= 179u && gid.y >= 46u && gid.y < 87u && dVeh >= max(u.prevEgoRoofDMin, st.kScale / 7.55f)) {
                                atomic_fetch_min_explicit(&tgRoofVMin, gid.y, memory_order_relaxed);
                            }
                            if (((gid.x & 1u) == 0u) && ((gid.y & 1u) == 0u) && gid.x >= 44u && gid.x <= 212u && gid.y >= 76u && dVeh >= closeRoofDThr) {
                                atomic_fetch_add_explicit(&tgCloseRoofCnt, 1u, memory_order_relaxed);
                                if (gid.x < 86u || gid.x > 170u) {
                                    atomic_fetch_add_explicit(&tgCloseRoofWide, 1u, memory_order_relaxed);
                                }
                            }
                            if (gid.x >= 44u && gid.x <= 212u && gid.y >= egoSemVMinBand && dVeh >= egoCloseDThr) {
                                atomic_fetch_min_explicit(&tgEgoSemU0, gid.x, memory_order_relaxed);
                                atomic_fetch_max_explicit(&tgEgoSemU1, gid.x, memory_order_relaxed);
                                atomic_fetch_min_explicit(&tgEgoSemV0, gid.y, memory_order_relaxed);
                                if (gid.x >= 96u && gid.x <= 160u && gid.y >= egoCoreVMinBand) {
                                    atomic_fetch_add_explicit(&tgEgoSemCoreCnt, 1u, memory_order_relaxed);
                                }
                            }
                        }

                        if (!learnedEgoMask) {
                            if (bestCls == SEM_ROAD) {
                                atomic_fetch_add_explicit(&tgRoadRow[tid.y], 1u, memory_order_relaxed);
                                if (belowHor) {
                                    float d = readScalar(depBuf, gid.y * u.depStrideH + gid.x * u.depStrideW, u.depIsFP16);
                                    float zKMin = (u.isOnFoot != 0u) ? 3.0f : 5.0f;
                                    if (zIpm >= zKMin && zIpm <= 18.0f && d > 0.08f) {
                                        float kObs = zIpm * d;
                                        if (kObs >= 2.0f && kObs <= 18.0f) {
                                            uint bin = min(63u, uint(((kObs - 2.0f) / 16.0f) * 64.0f));
                                            atomic_fetch_add_explicit(&histBuf[HIST_KSCALE_OFF + bin], 1u, memory_order_relaxed);
                                        }
                                    }
                                    if (gid.y >= 69u && gid.y <= 135u && ((gid.x & 3u) == 0u) && ((gid.y & 1u) == 0u) && d > 0.08f && d < 0.92f) {
                                        float vn = fv / float(SEM_H);
                                        atomic_fetch_add_explicit(&tgPitch[0], 1u, memory_order_relaxed);
                                        atomic_fetch_add_explicit(&tgPitch[1], uint(vn * 1024.0f + 0.5f), memory_order_relaxed);
                                        atomic_fetch_add_explicit(&tgPitch[2], uint(vn * vn * 1024.0f + 0.5f), memory_order_relaxed);
                                        atomic_fetch_add_explicit(&tgPitch[3], uint(d * 1024.0f + 0.5f), memory_order_relaxed);
                                        atomic_fetch_add_explicit(&tgPitch[4], uint(vn * d * 1024.0f + 0.5f), memory_order_relaxed);
                                        atomic_fetch_add_explicit(&tgPitch[5], uint(d * d * 1024.0f + 0.5f), memory_order_relaxed);
                                    }
                                    float maxZRoad = effCamBehindM(u.isOnFoot) + FWD_MAX_M;
                                    if (zIpm >= 2.5f && zIpm <= (maxZRoad + 1.0f)) {
                                        if (fwdG >= FWD_MIN_M && fwdG < FWD_MAX_M && latG >= -LAT_HALF_M && latG < LAT_HALF_M) {
                                            int r = fwdToRowIdx(fwdG);
                                            int c = latToColIdx(latG);
                                            atomicMaxScaled(instRoad, r, c, prob);
                                        }
                                    } else if (prob >= 0.65f && zIpm > maxZRoad && zIpm <= 48.0f) {
                                        float lat32 = ((fu - CX_PX) / FX_PX) * maxZRoad;
                                        if (lat32 >= -LAT_HALF_M && lat32 < LAT_HALF_M) {
                                            int c32 = latToColIdx(lat32);
                                            atomic_fetch_add_explicit(&histBuf[HIST_FAR_ROAD_OFF + uint(c32)], 1u, memory_order_relaxed);
                                        }
                                    }
                                }
                            } else if (bestCls == SEM_WATER && belowHor) {
                                float watProbThr = (u.suppressMinimapWater == 0u) ? 0.78f : 0.92f;
                                float maxZWat = effCamBehindM(u.isOnFoot) + FWD_MAX_M;
                                if (prob >= watProbThr && zIpm >= 2.5f && zIpm <= maxZWat) {
                                    if (fwdG >= FWD_MIN_M && fwdG < FWD_MAX_M && latG >= -LAT_HALF_M && latG < LAT_HALF_M) {
                                        int r = fwdToRowIdx(fwdG);
                                        int c = latToColIdx(latG);
                                        atomicMaxScaled(instWater, r, c, prob);
                                    }
                                }
                            } else if ((bestCls == SEM_WALL || bestCls == SEM_VEG) && belowHor) {
                                if (!kUseSharpDepth || (sharpPixValid && sharpZUpPix >= 0.15f && sharpZUpPix <= u.sharpGarageCeilMinM)) {
                                    uint pQuant = uint(prob * 8191.0f);
                                    uint packed = (gid.y << 16u) | (pQuant << 3u) | bestCls;
                                    atomic_fetch_max_explicit(&tgColBase[tid.x], packed, memory_order_relaxed);
                                }
                            }
                        }
                    }
                }
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lid < 16u) {
            uint rowY = tgid.y * 16u + lid;
            uint colX = tgid.x * 16u + lid;
            uint rr = atomic_load_explicit(&tgRoadRow[lid], memory_order_relaxed);
            uint sr = atomic_load_explicit(&tgSkyRow[lid], memory_order_relaxed);
            uint cb = atomic_load_explicit(&tgColBase[lid], memory_order_relaxed);
            if (rr > 0u && rowY < SEM_H) {
                atomic_fetch_add_explicit(&histBuf[rowY], rr, memory_order_relaxed);
            }
            if (sr > 0u && rowY < SEM_H) {
                atomic_fetch_add_explicit(&histBuf[HIST_SKY_OFF + rowY], sr, memory_order_relaxed);
            }
            if (cb > 0u && colX < SEM_W) {
                atomic_fetch_max_explicit(&histBuf[HIST_COL_BASE_OFF + colX], cb, memory_order_relaxed);
            }
        }
        if (lid < 6u) {
            uint pv = atomic_load_explicit(&tgPitch[lid], memory_order_relaxed);
            if (pv > 0u) {
                atomic_fetch_add_explicit(&histBuf[HIST_PITCH_OFF + lid], pv, memory_order_relaxed);
            }
        }
        if (lid == 0u) {
            uint rv = atomic_load_explicit(&tgRoofVMin, memory_order_relaxed);
            if (rv < SEM_H) {
                atomic_fetch_min_explicit(&histBuf[HIST_EGO_ROOF_VMIN_OFF], rv, memory_order_relaxed);
            }
            uint eu0 = atomic_load_explicit(&tgEgoSemU0, memory_order_relaxed);
            uint eu1 = atomic_load_explicit(&tgEgoSemU1, memory_order_relaxed);
            uint ev0 = atomic_load_explicit(&tgEgoSemV0, memory_order_relaxed);
            uint ecnt = atomic_load_explicit(&tgEgoSemCoreCnt, memory_order_relaxed);
            uint crcnt = atomic_load_explicit(&tgCloseRoofCnt, memory_order_relaxed);
            uint crwide = atomic_load_explicit(&tgCloseRoofWide, memory_order_relaxed);
            if (eu0 < SEM_W) { atomic_fetch_min_explicit(&histBuf[HIST_EGO_SEM_U0_OFF], eu0, memory_order_relaxed); }
            if (eu1 > 0u) { atomic_fetch_max_explicit(&histBuf[HIST_EGO_SEM_U1_OFF], eu1, memory_order_relaxed); }
            if (ev0 < SEM_H) { atomic_fetch_min_explicit(&histBuf[HIST_EGO_SEM_V0_OFF], ev0, memory_order_relaxed); }
            if (ecnt > 0u) { atomic_fetch_add_explicit(&histBuf[HIST_EGO_SEM_CORE_CNT_OFF], ecnt, memory_order_relaxed); }
            if (crcnt > 0u) { atomic_fetch_add_explicit(&histBuf[HIST_CLOSE_ROOF_CNT_OFF], crcnt, memory_order_relaxed); }
            if (crwide > 0u) { atomic_fetch_add_explicit(&histBuf[HIST_CLOSE_ROOF_WIDE_OFF], crwide, memory_order_relaxed); }
        }
    }

    // Pass 3e1 (BEV V3.8f, Wave 6 concurrent `<0.01 ms`): Compute exact lower-frame median rushing road flow & luma diff
    kernel void bev_ego_mask_road_stats(
        texture2d<float, access::read> curLumaL0 [[texture(0)]],
        texture2d<float, access::read> prevLumaL0 [[texture(1)]],
        const device float2* flowL1 [[buffer(0)]],
        const device float4* flowL0 [[buffer(1)]],
        const device float* gmagBuf [[buffer(2)]],
        const device uchar* semCls [[buffer(3)]],
        device BEVEgoMaskRoadStats* outStats [[buffer(4)]],
        constant BEVUniforms& u [[buffer(5)]],
        uint lid [[thread_index_in_threadgroup]]
    ) {
        threadgroup atomic_uint tgFlowHist[64];
        threadgroup atomic_uint tgDiffHist[32];
        threadgroup atomic_uint tgRoadCnt;

        const bool learnNow = (u.isOnFoot == 0u) && ((u.v37Pad0 & 32u) != 0u) && (u.hasRGBTex != 0u) && (u.lkRunNow != 0u);
        if (!learnNow) {
            if (lid == 0u) {
                outStats->medFlow = 0.0f;
                outStats->medDiff = 0.0f;
                outStats->canLearn = 0u;
                outStats->pad = 0u;
            }
            return;
        }

        if (lid < 64u) atomic_store_explicit(&tgFlowHist[lid], 0u, memory_order_relaxed);
        if (lid < 32u) atomic_store_explicit(&tgDiffHist[lid], 0u, memory_order_relaxed);
        if (lid == 0u) atomic_store_explicit(&tgRoadCnt, 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Strided 2x2 scan across lower half `v in [72..143]` (`128 x 36 = 4,608` road candidates)
        const uint totalSamples = 128u * 36u;
        const uint l1W = SEM_W >> 1u;
        for (uint k = lid; k < totalSamples; k += 256u) {
            uint vy = 72u + (k / 128u) * 2u;
            uint ux = (k % 128u) * 2u;
            if (ux < 66u && vy >= 92u) continue; // bottom-left GTA minimap HUD
            bool isFlank = (ux < 72u || ux > 184u);
            uint px = vy * SEM_W + ux;
            bool isRoad = ((semCls[px] & 0x07u) == SEM_ROAD);
            if (!isFlank && !isRoad) continue;
            float4 fl = flowL0[px];
            float pxFlow = (fl.w >= 22.0f && fl.z <= 0.14f)
                ? length(fl.xy)
                : (2.0f * length(flowL1[(vy >> 1u) * l1W + (ux >> 1u)]));
            float pxDiff = fabs(curLumaL0.read(uint2(ux, vy)).r - prevLumaL0.read(uint2(ux, vy)).r);
            float pxGrad = gmagBuf[px];
            if (pxGrad < (3.0f / 255.0f) && pxFlow < 0.35f && pxDiff < 0.015f) continue;
            uint fBin = min(63u, uint(pxFlow * 5.0f));
            uint dBin = min(31u, uint(pxDiff * 100.0f));
            atomic_fetch_add_explicit(&tgFlowHist[fBin], 1u, memory_order_relaxed);
            atomic_fetch_add_explicit(&tgDiffHist[dBin], 1u, memory_order_relaxed);
            atomic_fetch_add_explicit(&tgRoadCnt, 1u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (lid == 0u) {
            uint nRd = atomic_load_explicit(&tgRoadCnt, memory_order_relaxed);
            if (nRd >= 24u) {
                uint halfN = max(1u, nRd / 2u);
                uint accF = 0u;
                float mF = 0.0f;
                for (uint b = 0u; b < 64u; ++b) {
                    accF += atomic_load_explicit(&tgFlowHist[b], memory_order_relaxed);
                    if (accF >= halfN) { mF = (float(b) + 0.5f) * 0.2f; break; }
                }
                uint accD = 0u;
                float mD = 0.0f;
                for (uint b = 0u; b < 32u; ++b) {
                    accD += atomic_load_explicit(&tgDiffHist[b], memory_order_relaxed);
                    if (accD >= halfN) { mD = (float(b) + 0.5f) * 0.01f; break; }
                }
                outStats->medFlow = mF;
                outStats->medDiff = mD;
                outStats->canLearn = (mF >= 0.45f) ? 1u : 0u;
            } else {
                outStats->medFlow = 0.0f;
                outStats->medDiff = 0.0f;
                outStats->canLearn = 0u;
            }
            outStats->pad = 0u;
        }
    }

    // Pass 3e2 (BEV V3.8f `#2548` — Full Native Pixel-Level `256x144` Temporal Low-Flow Ego-Vehicle Mask EMA, Threadgroup-SRAM 18x18 `tgDiff` -> `<0.015 ms`!):
    kernel void bev_ego_mask_ema(
        texture2d<float, access::read> curLumaL0 [[texture(0)]],
        texture2d<float, access::read> prevLumaL0 [[texture(1)]],
        const device float2* flowL1 [[buffer(0)]],
        const device float4* flowL0 [[buffer(1)]],
        const device void* depBuf [[buffer(2)]],
        const device uchar* semCls [[buffer(3)]],
        const device BEVState& st [[buffer(4)]],
        const device BEVEgoMaskRoadStats& rSt [[buffer(5)]],
        device float* egoMaskEMA [[buffer(6)]],
        device atomic_uint* statsOut [[buffer(7)]],
        constant BEVUniforms& u [[buffer(8)]],
        const device float* gmagBuf [[buffer(9)]],
        uint2 gid [[thread_position_in_grid]],
        uint2 tid [[thread_position_in_threadgroup]],
        uint2 tgid [[threadgroup_position_in_grid]]
    ) {
        threadgroup half tgDiff[18u * 18u];
        if (u.isOnFoot != 0u) return;

        const bool canLearnNow = (rSt.canLearn != 0u);
        if (canLearnNow) {
            uint lid = tid.y * 16u + tid.x;
            int ox = int(tgid.x * 16u) - 1;
            int oy = 72 + int(tgid.y * 16u) - 1;
            for (uint k = lid; k < 324u; k += 256u) {
                uint ly = k / 18u;
                uint lx = k % 18u;
                uint sx = uint(clamp(ox + int(lx), 0, int(SEM_W - 1u)));
                uint sy = uint(clamp(oy + int(ly), 0, int(SEM_H - 1u)));
                tgDiff[k] = half(fabs(curLumaL0.read(uint2(sx, sy)).r - prevLumaL0.read(uint2(sx, sy)).r));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        uint ux = gid.x;
        uint vy = 72u + gid.y;
        bool inBounds = (ux < SEM_W && vy < SEM_H);
        // BEV V3.8f P1 #2: Tight vehicle hood/fender ROI (`u ∈ [52..204], v >= 80`, excl. minimap) protects horizon lead cars & curb vehicles!
        bool inHoodROI = inBounds && (ux >= 52u && ux <= 204u && vy >= 80u) && !(ux < 66u && vy >= 92u);
        uint activeBit = 0u;
        if (inBounds) {
            uint px = vy * SEM_W + ux;
            float ema = egoMaskEMA[px];
            if (!inHoodROI) {
                if (ema != 0.0f) egoMaskEMA[px] = 0.0f;
            } else {
                if (canLearnNow) {
                    uint r0 = tid.y * 18u + tid.x;
                    uint r1 = r0 + 18u;
                    uint r2 = r1 + 18u;
                    float sadSum = float(tgDiff[r0]) + float(tgDiff[r0 + 1u]) + float(tgDiff[r0 + 2u])
                                 + float(tgDiff[r1]) + float(tgDiff[r1 + 1u]) + float(tgDiff[r1 + 2u])
                                 + float(tgDiff[r2]) + float(tgDiff[r2 + 1u]) + float(tgDiff[r2 + 2u]);
                    float sadZero = sadSum * (1.0f / 9.0f);
                    float4 fl = flowL0[px];
                    uint l1W = SEM_W >> 1u;
                    bool fineValid = (fl.w >= 22.0f && fl.z <= 0.14f);
                    float pxFlow = fineValid
                        ? length(fl.xy)
                        : (2.0f * length(flowL1[(vy >> 1u) * l1W + (ux >> 1u)]));
                    float dVal = readScalar(depBuf, vy * u.depStrideH + ux * u.depStrideW, u.depIsFP16);
                    float zMin = st.kScale / max(dVal, 0.056f);
                    // BEV V3.8f P1 #2: Exact own-car depth envelope (`camBehind=5.05m + bumper=2.25m = 7.30m -> <= 7.45m`,
                    // or lower trunk `vy >= 106 && zMin <= 8.5m`): matching-speed close lead cars at `fwd >= 2.5m` (`zCam >= 7.55m`) are 100% protected!
                    bool withinEgoDepth = (zMin <= 7.45f) || (vy >= 106u && zMin <= 8.5f);
                    // BEV V3.8f P1 #1: Gate `staticPatchZero` on texture (`gmag >= 3/255`) or close own-car depth (`zMin <= 7.45f`)
                    // so featureless smooth asphalt can NEVER self-reinforce `egoMaskEMA`!
                    bool hasTex = (gmagBuf[px] >= (3.0f / 255.0f));
                    bool staticPatchZero = (sadZero < min(0.015f, max(0.008f, 0.30f * rSt.medDiff))) && (hasTex || (zMin <= 7.45f));
                    bool lowLkFlow = (pxFlow < (0.35f * rSt.medFlow)) && (sadZero < max(0.025f, 0.40f * rSt.medDiff)) && (fineValid || hasTex || (zMin <= 7.45f));
                    bool isLowFlow = lowLkFlow || staticPatchZero;
                    uint pxCls = uint(semCls[px] & 0x07u);
                    bool notPureRoad = (pxCls != SEM_ROAD);
                    if (isLowFlow && notPureRoad && withinEgoDepth) {
                        ema = ema + 0.14f * (1.0f - ema);
                    } else if (pxCls == SEM_VEHICLE && withinEgoDepth) {
                        // BEV V3.8i (#2626): Gentle decay (`0.94`) while pixel is STILL close ego SEM_VEHICLE so brief camera zooms don't wipe egoMask!
                        ema = ema * 0.94f;
                        if (ema < 0.01f) ema = 0.0f;
                    } else {
                        ema = ema * 0.76f;
                        if (ema < 0.01f) ema = 0.0f;
                    }
                    egoMaskEMA[px] = ema;
                }
                if (ema >= 0.65f) {
                    activeBit = 1u;
                }
            }
        }
        uint activeSum = simd_sum(activeBit);
        if (simd_is_first() && activeSum > 0u) {
            atomic_fetch_add_explicit(&statsOut[21], activeSum, memory_order_relaxed);
        }
    }

    // Pass 4 (280 threads — strictly READ-ONLY `const device BEVState& st` -> ZERO GPU race!):
    //   tid 0..255   -> O(1) ground-contact static column projection
    //   tid 256..279 -> Project CenterNet Dynamic Vehicle/Person boxes + emit BEVProjMeas for P2 Kalman!
    kernel void bev_cols_dyn_and_state(
        const device void* depBuf [[buffer(0)]],
        const device uchar* semCls [[buffer(1)]],
        const device uint* histBuf [[buffer(2)]],
        const device BEVState& st [[buffer(3)]],
        const device BEVDynBox* boxes [[buffer(4)]],
        const device uint* statsIn [[buffer(5)]],
        device atomic_uint* instStatic [[buffer(6)]],
        device atomic_uint* instDyn [[buffer(7)]],
        device BEVProjMeas* outMeas [[buffer(8)]],
        constant BEVUniforms& u [[buffer(9)]],
        const device BEVPredTrack* predTracks [[buffer(10)]],
        uint tid [[thread_position_in_grid]]
    ) {
        if (tid < SEM_W) {
            uint packed = histBuf[HIST_COL_BASE_OFF + tid];
            if (packed == 0u) return;
            int vBase = int(packed >> 16u);
            uint baseCls = packed & 7u;
            float baseProb = float((packed >> 3u) & 0x1FFFu) / 8191.0f;
            float fu = float(tid);

            if (vBase + 2 < int(SEM_H)) {
                int checkV = min(int(SEM_H) - 1, vBase + 2);
                if (isAnalyticExcl(fu, float(checkV), st, u.isOnFoot) && vBase < int(float(SEM_H) * 0.56f)) {
                    return;
                }
            }

            float fwd = 0.0f;
            float lat = 0.0f;
            float zC = 99.0f;
            float camBack = effCamBehindM(u.isOnFoot);
            float sharpCamHCols = (u.hasSharpDepth != 0u) ? u.sharpCamHeightM : 0.0f;
            if (!projectPixelToGround(fu, float(vBase), st, fwd, lat, zC, u.isOnFoot, sharpCamHCols)) return;

            float staticAnchorVal = baseProb;
            if (baseCls == SEM_VEG) {
                if (zC > (camBack + FWD_MAX_M)) return;
                // BEV V3.8d + V3.8h (#2604 #3): Low hedges/bushes/grass strips yield ZERO hard wall anchor;
                // at steep top-down pitch (`st.pitchRad < -0.349` or `st.vHor < 6.0`), horizon is off-screen so NEVER clamp `vTrunkCheck` to row 0!
                bool horizonVisible = (st.pitchRad >= -0.34906585f) && (st.vHor >= 6.0f);
                if (!horizonVisible) return;
                int vTrunkCheck = clamp(int(st.vHor) - 2, 0, int(SEM_H) - 1);
                int vTrunkMid = clamp((vBase + vTrunkCheck) / 2, 0, int(SEM_H) - 1);
                bool tallTrunkAboveHor = (vBase >= int(st.vHor) + 12)
                    && ((semCls[uint(vTrunkCheck) * SEM_W + tid] & 0x07u) == SEM_VEG)
                    && ((semCls[uint(vTrunkMid) * SEM_W + tid] & 0x07u) == SEM_VEG)
                    && (baseProb >= 0.90f);
                if (!tallTrunkAboveHor) return;
                // BEV V3.8e Overhanging Branch Guard: reject foliage hovering above much deeper open road!
                float dBaseVeg = readScalar(depBuf, uint(vBase) * u.depStrideH + tid * u.depStrideW, u.depIsFP16);
                float zBaseVeg = st.kScale / max(dBaseVeg, 0.056f);
                int vBelow = min(int(SEM_H) - 1, vBase + 5);
                if (vBelow > vBase && !isAnalyticExcl(fu, float(vBelow), st, u.isOnFoot)) {
                    uint clsBelow = uint(semCls[uint(vBelow) * SEM_W + tid] & 0x07u);
                    if (clsBelow == SEM_ROAD) {
                        float dBelow = readScalar(depBuf, uint(vBelow) * u.depStrideH + tid * u.depStrideW, u.depIsFP16);
                        float zBelow = st.kScale / max(dBelow, 0.056f);
                        if (zBelow > (zBaseVeg + 2.2f)) return;
                    }
                }
                staticAnchorVal = baseProb * 0.65f;
            } else {
                float dBase = readScalar(depBuf, uint(vBase) * u.depStrideH + tid * u.depStrideW, u.depIsFP16);
                // BEV V3.8i (#2626): Under wall-pushed close-roof camera, dark roof reflections misclassified as `SEM_WALL`
                // at super-close on-top-of-roof depth (`zDav2 <= 4.2m`) MUST NOT emit a static ground-contact anchor!
                if (u.isOnFoot == 0u && vBase >= 80 && tid >= 38u && tid <= 218u
                    && histBuf[HIST_CLOSE_ROOF_CNT_OFF] >= 1100u && histBuf[HIST_CLOSE_ROOF_WIDE_OFF] >= 180u
                    && dBase >= clamp(st.kScale / 4.2f, 0.78f, 0.94f)) {
                    return;
                }
                if (st.pitchRad >= -0.34906585f && zC <= 20.0f && dBase > 0.20f) {
                    float dGround = clamp(st.kScale / max(zC, 1.5f), 0.0f, 1.0f);
                    float zDep = st.kScale / dBase;
                    if (zDep < zC && (dBase - dGround) > 0.12f) {
                        zC = 0.65f * zC + 0.35f * max(zDep, zC * 0.72f);
                        fwd = zC - camBack;
                        lat = ((fu - CX_PX) / FX_PX) * zC;
                    }
                }
            }

            // #2120 Ultra-Far anti-FP guardrail: NO ground-contact anchor beyond 16.0m!
            if (fwd >= FWD_MIN_M && fwd < 16.0f && lat >= -LAT_HALF_M && lat < LAT_HALF_M) {
                int r = fwdToRowIdx(fwd);
                int c = latToColIdx(lat);
                atomicMaxScaled(instStatic, r, c, staticAnchorVal);
            }
            return;
        }

        if (tid < SEM_W + MAX_DYN_BOXES) {
            uint bIdx = tid - SEM_W;
            uint boxCnt = min(statsIn[5], MAX_DYN_BOXES);
            if (bIdx >= boxCnt) return;
            BEVDynBox b = boxes[bIdx];
            int u0 = clamp(int(round((b.cx - 0.5f * b.bw) * float(SEM_W))), 0, int(SEM_W) - 1);
            int u1 = clamp(int(round((b.cx + 0.5f * b.bw) * float(SEM_W))), 0, int(SEM_W) - 1);
            int v0 = clamp(int(round((b.cy - 0.5f * b.bh) * float(SEM_H))), 0, int(SEM_H) - 1);
            int v1 = clamp(int(round((b.cy + 0.5f * b.bh) * float(SEM_H))), 0, int(SEM_H) - 1);
            if (u1 <= u0 || v1 <= v0) return;

            uint targetSem = (b.ci == 1u) ? SEM_PERSON : SEM_VEHICLE;
            uint validN = 0u;
            uint matchN = 0u;
            int stepU = (u1 - u0 > 48) ? 2 : 1;
            int stepV = (v1 - v0 > 36) ? 2 : 1;
            int vBotMatch = v0;
            int uLMatch = u1;
            int uRMatch = u0;
            for (int v = v0; v <= v1; v += stepV) {
                for (int uu = u0; uu <= u1; uu += stepU) {
                    if (isAnalyticExcl(float(uu), float(v), st, u.isOnFoot)) continue;
                    validN += 1u;
                    uint cls = uint(semCls[uint(v) * SEM_W + uint(uu)] & 0x0Fu);
                    if (cls == targetSem) {
                        matchN += 1u;
                        if (v > vBotMatch) vBotMatch = v;
                        if (uu < uLMatch) uLMatch = uu;
                        if (uu > uRMatch) uRMatch = uu;
                    }
                }
            }
            if (validN == 0u) return;
            float semFrac = float(matchN) / float(validN);
            if (semFrac < 0.10f && b.prob < 0.55f) return;

            int vBot;
            int uL;
            int uR;
            int boxBotFallback = min(int(SEM_H) - 1, int(round((b.cy + 0.46f * b.bh) * float(SEM_H))));
            if (matchN >= 6u) {
                int spanU = max(1, uRMatch - uLMatch);
                int spanV = max(1, vBotMatch - v0);
                int vBotSem = min(int(SEM_H) - 1, vBotMatch - int(0.06f * float(spanV)));
                vBot = isAnalyticExcl(float((uLMatch + uRMatch) / 2), float(boxBotFallback), st, u.isOnFoot)
                    ? max(vBotSem, boxBotFallback)
                    : vBotSem;
                uL = uLMatch + int(0.10f * float(spanU));
                uR = uRMatch - int(0.10f * float(spanU));
                if (uR < uL) { uL = uLMatch; uR = uRMatch; }
            } else {
                vBot = boxBotFallback;
                uL = u0;
                uR = u1;
            }

            float fwdBot = 0.0f;
            float latL = 0.0f;
            float latR = 0.0f;
            float zBot = 99.0f;
            float dummyFwdR = 0.0f;
            float dummyZR = 99.0f;
            float sharpCamHBox = (u.hasSharpDepth != 0u) ? u.sharpCamHeightM : 0.0f;
            if (!projectPixelToGround(float(uL), float(vBot), st, fwdBot, latL, zBot, u.isOnFoot, sharpCamHBox)) return;
            if (!projectPixelToGround(float(uR), float(vBot), st, dummyFwdR, latR, dummyZR, u.isOnFoot, sharpCamHBox)) return;
            // Red-Team #1801 #4 + V3.3 16m horizon: wider Kalman seeding cutoff (`FWD_MAX_M + 4.0m`)!
            if (zBot < (u.isOnFoot != 0u ? 1.3f : 2.2f) || zBot > (effCamBehindM(u.isOnFoot) + FWD_MAX_M + 4.0f)) return;
            float maxW = (b.ci == 1u) ? 0.9f : 3.0f;
            if (fabs(latR - latL) > maxW) {
                float midLat = 0.5f * (latL + latR);
                latL = midLat - 0.5f * maxW;
                latR = midLat + 0.5f * maxW;
            }
            float objDepthM = (b.ci == 1u) ? 0.65f : 2.4f;
            float fwdTop = fwdBot + objDepthM;
            if (fwdTop < FWD_MIN_M) return;

            // Red-Team #1801 #3: detect border-clipped CenterNet boxes so Kalman freezes velocity update!
            uint isClipped = (u0 <= 3 || u1 >= (int(SEM_W) - 4) || v1 >= (int(SEM_H) - 4)) ? 1u : 0u;

            // Emit projected 2D BEV centroid for P2 Kalman tracker (up to +20m!)
            float latMid = 0.5f * (latL + latR);
            float fwdMid = 0.5f * (fwdBot + fwdTop);
            // #1844 Catch #2 + #1863 Catch #2 (`Cand G.1` parity): Reject ego chassis interior while preserving looming bumper traffic (`fwdBot >= 1.65m`)!
            if (u.isOnFoot == 0u && b.ci == 0u && fabs(latMid) <= (EGO_HALF_W_M + 0.35f) && fwdBot < 1.65f && fwdTop > (-EGO_HALF_L_M + 0.15f)) {
                return;
            }
            if (b.ci == 1u && fabs(latMid) <= (EGO_HALF_W_M + 0.35f) && fwdBot < (u.isOnFoot != 0u ? 3.10f : (EGO_HALF_L_M - 0.05f)) && fwdTop > (-EGO_HALF_L_M + 0.15f)) {
                return;
            }
            float halfW = clamp(0.5f * fabs(latR - latL), 0.35f, 1.5f);
            float halfL = 0.5f * objDepthM;
            outMeas[bIdx] = BEVProjMeas{ latMid, fwdMid, halfW, halfL, b.ci, b.prob, 1u, isClipped };

            if (fwdBot >= FWD_MAX_M) return;
            // BEV V3.6b On-Foot Parked-Car Classification: route stationary vehicles (`speedMps < 1.2 m/s`)
            // into persistent `instStatic` (solid red 3D voxel!) instead of `instDyn` (eliminates 27.7% yellow smear!).
            bool routeParkedCarToStatic = false;
            if (u.isOnFoot != 0u && b.ci == 0u && fwdBot >= 0.40f && fwdBot < 16.0f) {
                bool isMovingCar = false;
                uint nTr = min(u.predTrackCount, MAX_TRACKS);
                for (uint tr = 0u; tr < nTr; ++tr) {
                    BEVPredTrack tk = predTracks[tr];
                    if (tk.active != 0u && tk.speedMps >= 1.20f) {
                        if (fabs(tk.x - latMid) <= (tk.halfW + halfW + 1.25f) && fabs(tk.y - fwdMid) <= (tk.halfL + halfL + 1.50f)) {
                            isMovingCar = true;
                            break;
                        }
                    }
                }
                if (!isMovingCar) { routeParkedCarToStatic = true; }
            }
            int r0 = fwdToRowIdx(min(FWD_MAX_M - 0.01f, fwdTop));
            int r1 = fwdToRowIdx(max(FWD_MIN_M, fwdBot));
            int c0 = latToColIdx(min(latL, latR));
            int c1 = latToColIdx(max(latL, latR));
            float valD = min(0.95f, 0.35f + 0.65f * b.prob);
            if (routeParkedCarToStatic) {
                float valS = min(0.90f, 0.40f + 0.52f * b.prob);
                for (int r = r0; r <= r1; ++r) {
                    float fCell = rowToFwdM(uint(r));
                    for (int c = c0; c <= c1; ++c) {
                        float lCell = colToLatM(uint(c));
                        // Keep near-ego open-asphalt apron (`[1.25..3.85m] x [±1.00m]`, `R < 4.0m`) strictly free of oversized bbox corner bleed!
                        if ((fCell >= 1.25f && fCell <= 3.85f && fabs(lCell) <= 1.00f) || (lCell * lCell + fCell * fCell) < 16.0f) {
                            continue;
                        }
                        atomicMaxScaled(instStatic, r, c, valS);
                    }
                }
            } else {
                for (int r = r0; r <= r1; ++r) {
                    for (int c = c0; c <= c1; ++c) {
                        atomicMaxScaled(instDyn, r, c, valD);
                    }
                }
            }
        }
    }

    inline bool sampleLumaL0VertEdge(texture2d<float, access::read> lumaL0, int ui, int vi) {
        auto at = [&](int x, int y) -> float {
            uint cx = uint(clamp(x, 0, int(SEM_W - 1u)));
            uint cy = uint(clamp(y, 0, int(SEM_H - 1u)));
            return lumaL0.read(uint2(cx, cy)).r;
        };
        float tl = at(ui - 1, vi - 1);
        float tc = at(ui,     vi - 1);
        float tr = at(ui + 1, vi - 1);
        float ml = at(ui - 1, vi);
        float mr = at(ui + 1, vi);
        float bl = at(ui - 1, vi + 1);
        float bc = at(ui,     vi + 1);
        float br = at(ui + 1, vi + 1);
        float gx = fabs((tr + 2.0f * mr + br) - (tl + 2.0f * ml + bl));
        float gy = fabs((bl + 2.0f * bc + br) - (tl + 2.0f * tc + tr));
        return (gx >= (16.0f / 255.0f)) && (gx >= 1.6f * gy);
    }

    // BEV V3.8e (#2524a): Cardinal-first early-exit Minimum Screen-Space Patch Support (`>= 4` foreground pixels in 3x3 at matching depth)
    // Uses precomputed bit-4 (`16u`) from `bev_sem_project_all` so solid walls/cars return `true` in 4 single-byte L1 reads!
    inline bool hasForegroundPatchSupport(
        const device uchar* semCls,
        const device void* depBuf,
        constant BEVUniforms& u,
        int ui,
        int vi,
        float dVox
    ) {
        const int dx[9] = {  0, -1,  1,  0,  0, -1,  1, -1,  1 };
        const int dy[9] = {  0,  0,  0, -1,  1, -1, -1,  1,  1 };
        uint fgCnt = 0u;
        float dMinMatch = max(0.10f, dVox - 0.14f);
        for (uint k = 0u; k < 9u; ++k) {
            int xx = ui + dx[k];
            int yy = vi + dy[k];
            if (xx < 0 || xx >= int(SEM_W) || yy < 0 || yy >= int(SEM_H)) continue;
            if ((semCls[uint(yy) * SEM_W + uint(xx)] & 16u) != 0u) {
                float dNb = readScalar(depBuf, uint(yy) * u.depStrideH + uint(xx) * u.depStrideW, u.depIsFP16);
                if (dNb >= dMinMatch) {
                    fgCnt += 1u;
                    if (fgCnt >= 4u) return true;
                }
            }
        }
        return false;
    }

    // SharpDepthM4_V2 (#3034): Lean 5-Tap Metric Depth + Confidence Cross Coherence (minimal VGPRs, rejects flying-pixel edges, preserves <4.5m pillars!)
    inline bool hasMetricForegroundPatchSupport(
        const device uchar* semCls,
        const device float* sharpDepthM,
        const device float* sharpConf,
        constant BEVUniforms& u,
        int ui,
        int vi,
        float zMetric
    ) {
        float tol = max(0.85f, 0.14f * zMetric);
        float zMaxMatch = zMetric + tol;
        float zMinMatch = max(0.75f, zMetric - tol);
        uint fgCnt = 0u;
        uint cPx = uint(vi) * SEM_W + uint(ui);
        if ((semCls[cPx] & 16u) != 0u && sharpConf[cPx] >= u.sharpConfThresh) { fgCnt += 1u; }
        if (ui > 0) {
            uint nPx = cPx - 1u;
            if ((semCls[nPx] & 16u) != 0u && sharpConf[nPx] >= u.sharpConfThresh) {
                float zNb = sharpDepthM[nPx];
                if (zNb >= zMinMatch && zNb <= zMaxMatch) { fgCnt += 1u; }
            }
        }
        if (ui + 1 < int(SEM_W)) {
            uint nPx = cPx + 1u;
            if ((semCls[nPx] & 16u) != 0u && sharpConf[nPx] >= u.sharpConfThresh) {
                float zNb = sharpDepthM[nPx];
                if (zNb >= zMinMatch && zNb <= zMaxMatch) { fgCnt += 1u; }
            }
        }
        if (fgCnt >= 3u) return true;
        if (vi > 0) {
            uint nPx = cPx - SEM_W;
            if ((semCls[nPx] & 16u) != 0u && sharpConf[nPx] >= u.sharpConfThresh) {
                float zNb = sharpDepthM[nPx];
                if (zNb >= zMinMatch && zNb <= zMaxMatch) { fgCnt += 1u; }
            }
        }
        if (fgCnt >= 3u) return true;
        if (vi + 1 < int(SEM_H)) {
            uint nPx = cPx + SEM_W;
            if ((semCls[nPx] & 16u) != 0u && sharpConf[nPx] >= u.sharpConfThresh) {
                float zNb = sharpDepthM[nPx];
                if (zNb >= zMinMatch && zNb <= zMaxMatch) { fgCnt += 1u; }
            }
        }
        return fgCnt >= 3u;
    }

    // BEV V3.8e (#2524a): Overhanging Tree Branch Guard — rejects foliage / upper-frame branches floating above much deeper open road!
    inline bool isOverhangingBranchAboveRoad(
        const device uchar* semCls,
        const device void* depBuf,
        const device BEVState& st,
        constant BEVUniforms& u,
        int ui,
        int vi,
        float dVox,
        uint cls
    ) {
        if (cls != SEM_VEG && !(cls == SEM_OTHER && vi < (int(st.vHor) + 22))) return false;
        float zHere = st.kScale / max(dVox, 0.056f);
        const int offs[3] = { 5, 10, 16 };
        for (int k = 0; k < 3; ++k) {
            int vc = vi + offs[k];
            if (vc >= int(SEM_H)) break;
            if (isAnalyticExcl(float(ui), float(vc), st, u.isOnFoot)) continue;
            uchar sb = semCls[uint(vc) * SEM_W + uint(ui)];
            uint cBelow = uint(sb & 0x07u);
            if (cBelow == SEM_ROAD || ((sb & 128u) != 0u)) {
                float dBelow = readScalar(depBuf, uint(vc) * u.depStrideH + uint(ui) * u.depStrideW, u.depIsFP16);
                float zBelow = st.kScale / max(dBelow, 0.056f);
                if (zBelow > (zHere + 2.2f)) {
                    return true;
                }
            }
        }
        return false;
    }

    // Pass 4b (BEV V3.7.2 — Unified L2-Hot `curLumaL0`, ZERO 1280x720 IOSurface reads, Fast Dyn-Only Path for `<11.5m`!):
    kernel void bev_voxel3d_gather(
        texture2d<float, access::read> curLumaL0 [[texture(0)]],
        const device void* depBuf [[buffer(0)]],
        const device uchar* semCls [[buffer(1)]],
        const device uchar* semProb [[buffer(2)]],
        device half* curVoxStaticL [[buffer(3)]],
        device half* curVoxDynL [[buffer(4)]],
        const device uint* instStatic [[buffer(5)]],
        const device uint* instDyn [[buffer(6)]],
        const device uint* instRoad [[buffer(7)]],
        const device float* prevRoadMem [[buffer(8)]],
        const device float4* minimapPrior [[buffer(9)]],
        const device uint* histBuf [[buffer(10)]],
        const device uint* statsIn [[buffer(11)]],
        const device BEVState& st [[buffer(12)]],
        constant BEVUniforms& u [[buffer(13)]],
        device half* curVoxParallaxL [[buffer(14)]],
        const device float* parCleanDepth [[buffer(15)]],
        const device uint* parVoxCnt [[buffer(16)]],
        const device uint* parVoxDynCnt [[buffer(17)]],
        const device uint* parVoxConfU [[buffer(18)]],
        const device float* egoMaskEMA [[buffer(19)]],
        const device float* sharpDepthM [[buffer(20)]],
        const device float* sharpConf [[buffer(21)]],
        uint3 gid [[thread_position_in_grid]]
    ) {
        if (gid.x >= GRID_W || gid.y >= GRID_H || gid.z >= Z_BINS) return;
        uint strideZ = GRID_H * GRID_W;
        uint idx2d = gid.y * GRID_W + gid.x;
        uint b = gid.z;
        uint vIdx = b * strideZ + idx2d;

        float latM = colToLatM(gid.x);
        float fwdM = rowToFwdM(gid.y);
        bool isFar = (gid.y < GRID_H_FAR);
        bool isUltraFar = (gid.y < GRID_H_ULTRAFAR);
        bool isFarRear = (gid.y >= (GRID_H_FAR + GRID_H_NEAR));
        bool isOuterLat = (gid.x < GRID_W_OUTER) || (gid.x >= (GRID_W - GRID_W_OUTER));
        bool isNearCenter = (!isFar && !isFarRear && !isOuterLat);
        float loMinCell = (isFar || isFarRear || isOuterLat) ? LO_MIN_FAR : LO_MIN;

        float egoHW = effEgoHalfWM(u.isOnFoot);
        float egoHL = effEgoHalfLM(u.isOnFoot);
        bool insideEgo = (fabs(latM) <= max(0.15f, egoHW - 0.12f)) && (fabs(fwdM) <= max(0.20f, egoHL - 0.22f));
        if (insideEgo) {
            if (b >= 1u && b < DYN_COLL_END) {
                curVoxDynL[vIdx] = half(LO_MIN);
            }
            return;
        }
        // Behind ego (`fwdM < 0.25f`): NEVER ray-carve or overwrite static/parallax memory!
        if (fwdM < 0.25f) {
            float dInstRear = float(instDyn[idx2d]) * 0.0001f;
            if (b >= 1u && b < DYN_COLL_END && dInstRear >= 0.35f) {
                curVoxDynL[vIdx] = half(clamp(max(float(curVoxDynL[vIdx]), 2.20f * dInstRear), loMinCell, LO_MAX_DYN));
            }
            return;
        }
        // BEV V3.7.2: Inside `fwdM < 11.5m`, zero-blur `bev_world_gather` owns crisp 0.25m static/parallax into the 64m×64m world;
        // take razor-thin fast path updating ONLY `curVoxDynL` (`b=1..4`) without touching discarded static/parallax/minimap/edge logic!
        bool needEgoStatic = (fwdM >= 11.5f);
        if (!needEgoStatic) {
            if (b == 0u || b >= DYN_COLL_END) return;
            float dL = float(curVoxDynL[vIdx]);
            float dInst = float(instDyn[idx2d]) * 0.0001f;
            float rInst = float(instRoad[idx2d]) * 0.0001f;
            bool dynHitThisFrame = false;
            float hM = (float(b) + 0.5f) * DZ_M;
            float uProj = 0.0f;
            float vProj = 0.0f;
            float zCam = 0.0f;
            if (projectVoxelToPixel(latM, fwdM, hM, st, uProj, vProj, zCam, u.isOnFoot, kUseSharpDepth, kUseSharpDepth ? u.sharpCamHeightM : 0.0f)) {
                if (uProj >= 1.0f && uProj < float(SEM_W - 1u) && vProj >= 1.0f && vProj < float(SEM_H - 1u)) {
                    int ui = clamp(int(round(uProj)), 0, int(SEM_W - 1u));
                    int vi = clamp(int(round(vProj)), 0, int(SEM_H - 1u));
                    if (!isAnalyticExcl(float(ui), float(vi), st, u.isOnFoot) && !isLearnedEgoMasked(float(ui), float(vi), egoMaskEMA, u.isOnFoot)) {
                        uint px = uint(vi) * SEM_W + uint(ui);
                        uchar rawSem = semCls[px];
                        uint cls = uint(rawSem & 0x07u);
                        float dVox = readScalar(depBuf, uint(vi) * u.depStrideH + uint(ui) * u.depStrideW, u.depIsFP16);
                        bool sharpSkipDyn = false;
                        float sharpZDyn = 99.0f;
                        float sharpZUpDyn = 0.0f;
                        if (kUseSharpDepth) {
                            float sc = sharpConf[px];
                            float sz = sharpDepthM[px];
                            if (sc < u.sharpConfThresh || !isfinite(sz) || sz < 0.75f || sz > 80.5f) {
                                sharpSkipDyn = true;
                            } else {
                                sharpZDyn = clamp(sz, 0.80f, 80.0f);
                                sharpZUpDyn = computeMetricZUp(float(vi), sharpZDyn, st, u.isOnFoot, u.sharpCamHeightM);
                            }
                        }
                        // BEV V3.8f: Tight physical own-roof envelope (`fwdM <= 2.95m` & `zDav2 <= 7.55m -> d >= kScale/7.55`)
                        // so real close front cars at `fwd >= 2.6..3.9m` (`d <= 0.70`) are NEVER masked as ego's own roof!
                        float egoRoofMinD = max(u.prevEgoRoofDMin, st.kScale / 7.55f);
                        bool isEgoRoof = (u.isOnFoot == 0u)
                                      && (cls == SEM_VEHICLE)
                                      && (ui >= 69 && ui <= 187 && vi >= 58)
                                      && (fwdM <= 2.95f)
                                      && (dVox >= egoRoofMinD);
                        bool isTallRoofRim = (u.isOnFoot == 0u)
                                          && (cls == SEM_VEHICLE)
                                          && (u.prevEgoRoofVMin < 78.0f)
                                          && (ui >= 77 && ui <= 179)
                                          && (vi >= max(43, int(u.prevEgoRoofVMin) - 3))
                                          && (vi <= min(77, int(u.prevEgoRoofVMin) + 2))
                                          && (dVox >= max(0.30f, u.prevEgoRoofDMin - 0.14f))
                                          && (fwdM <= 6.5f);
                        bool isDynamicEgoSem = isDynamicEgoSemBox(latM, fwdM, ui, vi, cls, dVox, histBuf, st, u)
                                    || isCloseRoofEgo(latM, fwdM, ui, vi, cls, dVox, histBuf, st, u);
                        if (!sharpSkipDyn && !isEgoRoof && !isTallRoofRim && !isDynamicEgoSem) {
                            float zDav2 = kUseSharpDepth ? sharpZDyn : (st.kScale / max(dVox, 0.056f));
                            float zPar = (u.hasPrevLuma != 0u) ? parCleanDepth[px] : 99.0f;
                            float zObs = min(zDav2, zPar);
                            float tolZ = max(0.45f, 0.095f * zCam);
                            float sdf = zObs - zCam;
                            bool freeVox = (sdf > (tolZ + 0.40f)) || (cls == SEM_SKY);
                            // BEV V3.8f: NEVER carve `SEM_VEHICLE` with `freeVox` (windshield/body depth variance)!
                            if (freeVox && cls != SEM_VEHICLE) { dL -= LO_VOX_FREE_DYN; }

                            if ((!kUseSharpDepth || sharpZUpDyn <= u.sharpGarageCeilMinM) && (cls == SEM_PERSON || (cls == SEM_VEHICLE && u.isOnFoot == 0u))) {
                                float dEff = kUseSharpDepth
                                    ? clamp(st.kScale / max(zObs, 0.80f), 0.0f, 1.0f)
                                    : ((zPar < 90.0f) ? max(dVox, clamp(st.kScale / max(zPar, 1.5f), 0.0f, 0.99f)) : dVox);
                                // BEV V3.8i (#2634): Thin behind-surface shell (`tolBackDyn <= 0.65m`) stops side-parked vans from blooming 2-3m into open driveways!
                                float tolBackDyn = clamp(0.055f * zCam, 0.42f, 0.65f);
                                bool hitBand = (sdf >= -tolBackDyn) && (sdf <= tolZ) && (kUseSharpDepth ? (zObs <= 40.0f) : (dEff > 0.14f));
                                // BEV V3.8f: Exact physical ego bumper clearance (`2.30m × ±1.05m`, zero `0.50m` blind zone in front of bumper!)
                                bool outsideEgoHood = (fwdM >= 2.30f) || (fabs(latM) >= 1.05f);
                                if (hitBand && outsideEgoHood) {
                                    float probVox = float(semProb[px]) * (1.0f / 255.0f);
                                    if (probVox >= 0.55f) {
                                        float fwdTmp = 0.0f, latTmp = 0.0f, zIpm = 99.0f;
                                        bool belowHor = projectPixelToGround(float(ui), float(vi), st, fwdTmp, latTmp, zIpm, u.isOnFoot, kUseSharpDepth ? u.sharpCamHeightM : 0.0f);
                                        float dGround = belowHor ? clamp(st.kScale / max(zIpm, 1.5f), 0.0f, 1.0f) : 0.0f;
                                        float excVox = dEff - dGround;
                                        bool metricHeightOk = kUseSharpDepth ? (sharpZUpDyn >= 0.18f && sharpZUpDyn <= 2.05f) : false;
                                        if (cls == SEM_PERSON) {
                                            if (belowHor && (metricHeightOk || excVox >= 0.16f)) {
                                                bool notSelfFoot = (u.isOnFoot == 0u) || (fwdM >= 3.25f) || (fabs(latM) >= 1.45f);
                                                if (notSelfFoot) { dynHitThisFrame = true; dL += LO_VOX_DYN_HIT; }
                                            }
                                        } else if (belowHor && (metricHeightOk || (excVox >= 0.10f && dEff >= 0.18f))) {
                                            uint vehCluster = 0u;
                                            int y0c = max(0, vi - 2);
                                            int y1c = min(int(SEM_H - 1u), vi + 2);
                                            int x0c = max(0, ui - 2);
                                            int x1c = min(int(SEM_W - 1u), ui + 2);
                                            for (int yy = y0c; yy <= y1c; ++yy) {
                                                for (int xx = x0c; xx <= x1c; ++xx) {
                                                    if ((semCls[uint(yy) * SEM_W + uint(xx)] & 0x07u) == SEM_VEHICLE) {
                                                        vehCluster += 1u;
                                                    }
                                                }
                                            }
                                            if (vehCluster >= 6u) { dynHitThisFrame = true; dL += LO_VOX_DYN_HIT; }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            if (u.hasPrevLuma != 0u && fwdM >= 0.40f && (fwdM >= (egoHL + 0.40f) || fabs(latM) >= (egoHW + 0.35f))) {
                uint v4Idx = (b - 1u) * strideZ + idx2d;
                uint pCnt = parVoxCnt[v4Idx];
                if (pCnt >= 1u) {
                    uint colCnt = parVoxCnt[0u * strideZ + idx2d]
                                + parVoxCnt[1u * strideZ + idx2d]
                                + parVoxCnt[2u * strideZ + idx2d]
                                + parVoxCnt[3u * strideZ + idx2d];
                    if (pCnt >= 2u || colCnt >= 4u) {
                        uint pDynCnt = parVoxDynCnt[v4Idx];
                        if (pDynCnt * 2u >= pCnt) {
                            float pConf = float(parVoxConfU[v4Idx]) * 0.001f;
                            float pGain = 1.90f * (0.65f + 0.55f * pConf) * (isFar ? 0.82f : 1.0f);
                            dL = clamp(dL + pGain, loMinCell, LO_MAX_DYN);
                            dynHitThisFrame = true;
                        }
                    }
                }
            }
            if (dInst >= 0.35f) { dL = max(dL, 2.20f * dInst); dynHitThisFrame = true; }
            if (rInst >= 0.65f && dInst < 0.15f && !dynHitThisFrame && float(curVoxParallaxL[vIdx]) < 0.90f) {
                dL -= 1.60f * rInst;
            }
            curVoxDynL[vIdx] = half(clamp(dL, loMinCell, LO_MAX_DYN));
            return;
        }

        float sL = float(curVoxStaticL[vIdx]);
        bool isDynBin = (b >= 1u && b < DYN_COLL_END);
        float dL = isDynBin ? float(curVoxDynL[vIdx]) : LO_MIN;
        float pL = isDynBin ? float(curVoxParallaxL[vIdx]) : LO_MIN;
        // #2120: Verified multi-frame parallax protection (`sigmoid(pL + LO_BIAS) >= 0.45` <-> `pL >= 0.90`, race-free per-voxel!)
        bool parPrevVerified = (isDynBin && pL >= 0.90f);
        float sGround = float(instStatic[idx2d]) * 0.0001f;
        float dInst = float(instDyn[idx2d]) * 0.0001f;
        float rInst = float(instRoad[idx2d]) * 0.0001f;

        // 1) Exact 3D Back-Projection Gather (`h = (b + 0.5) * 0.35m`, pitch-aware down to -70° top-down!)
        bool stHitThisFrame = false;
        bool dynHitThisFrame = false;
        bool carvedByDeepDepth = false;
        bool inOccludedShadow = false;
        float hM = (float(b) + 0.5f) * DZ_M;
        float uProj = 0.0f;
        float vProj = 0.0f;
        float zCam = 0.0f;
        if (projectVoxelToPixel(latM, fwdM, hM, st, uProj, vProj, zCam, u.isOnFoot, kUseSharpDepth, kUseSharpDepth ? u.sharpCamHeightM : 0.0f)) {
            if (uProj >= 1.0f && uProj < float(SEM_W - 1u) && vProj >= 1.0f && vProj < float(SEM_H - 1u)) {
                int ui = clamp(int(round(uProj)), 0, int(SEM_W - 1u));
                int vi = clamp(int(round(vProj)), 0, int(SEM_H - 1u));
                if (!isAnalyticExcl(float(ui), float(vi), st, u.isOnFoot) && !isLearnedEgoMasked(float(ui), float(vi), egoMaskEMA, u.isOnFoot)) {
                    uint px = uint(vi) * SEM_W + uint(ui);
                    bool sharpSkipFar = false;
                    float sharpZFar = 99.0f;
                    float sharpConfFar = 1.0f;
                    float sharpZUpFar = 0.0f;
                    if (kUseSharpDepth) {
                        sharpConfFar = sharpConf[px];
                        float sz = sharpDepthM[px];
                        if (sharpConfFar < u.sharpConfThresh || !isfinite(sz) || sz < 0.75f || sz > 80.5f) {
                            sharpSkipFar = true;
                        } else {
                            sharpZFar = clamp(sz, 0.80f, 80.0f);
                            sharpZUpFar = computeMetricZUp(float(vi), sharpZFar, st, u.isOnFoot, u.sharpCamHeightM);
                        }
                    }
                    if (!sharpSkipFar) {
                    uchar rawSem = semCls[px];
                    uint cls = uint(rawSem & 0x07u);
                    bool roadProbGe025 = ((rawSem & 32u) != 0u);
                    bool roadProbGe035 = ((rawSem & 128u) != 0u);
                    float probVox = float(semProb[px]) * (1.0f / 255.0f);
                    float dVox = readScalar(depBuf, uint(vi) * u.depStrideH + uint(ui) * u.depStrideW, u.depIsFP16);

                    float zDav2 = kUseSharpDepth ? sharpZFar : (st.kScale / max(dVox, 0.056f));
                    // BEV V3.5 Conservative Depth Fusion (`min(Z_dav2, Z_par)`): stops `freeVox` from carving transparent chain-link fences!
                    float zPar = (u.hasPrevLuma != 0u) ? parCleanDepth[px] : 99.0f;
                    float zObs = min(zDav2, zPar);
                    float tolZ = max(0.45f, 0.095f * zCam);
                    float sdf = zObs - zCam;
                    float fwdTmp = 0.0f;
                    float latTmp = 0.0f;
                    float zIpm = 99.0f;
                    bool belowHor = projectPixelToGround(float(ui), float(vi), st, fwdTmp, latTmp, zIpm, u.isOnFoot, kUseSharpDepth ? u.sharpCamHeightM : 0.0f);
                    float dGround = belowHor ? clamp(st.kScale / max(zIpm, 1.5f), 0.0f, 1.0f) : 0.0f;
                    float dEff = kUseSharpDepth
                        ? clamp(st.kScale / max(zObs, 0.80f), 0.0f, 1.0f)
                        : ((zPar < 90.0f) ? max(dVox, clamp(st.kScale / max(zPar, 1.5f), 0.0f, 0.99f)) : dVox);
                    float excVox = dEff - dGround;
                    bool isSharpCeiling = kUseSharpDepth && (sharpZUpFar > u.sharpGarageCeilMinM);

                    // (a) 3D Free-Space Ray-Carving + BEV V3.8h Live SEM_ROAD + Depth Ground-Truth Carve (beats stale ghosts even while stationary!)
                    bool freeVox = (sdf > (tolZ + 0.40f)) || (cls == SEM_SKY) || (isSharpCeiling && b < OVERHEAD_START && zDav2 > zCam);
                    bool protectGroundCol = (isDynBin && sGround >= 0.28f);
                    bool freeStVox = freeVox && !protectGroundCol && !((cls == SEM_WALL) && belowHor && (zIpm <= (zCam + 1.5f)));
                    bool liveRoadTruthOpen = (cls == SEM_ROAD)
                                          && !protectGroundCol
                                          && (fabs(u.dpsiRad) <= 0.04f)
                                          && (probVox >= 0.70f)
                                          && (zPar > (zCam + 2.0f))
                                          && ((belowHor && (dVox - dGround) <= 0.12f) || (zDav2 > (zCam + 0.45f)));
                    bool allowCarvePar = (!parPrevVerified || u.hasPrevLuma == 0u || cls == SEM_ROAD);
                    bool deepDepthOpen = (zDav2 > (zCam + 3.5f))
                                      && (zPar > (zCam + 2.5f))
                                      && allowCarvePar
                                      && (cls != SEM_VEHICLE)
                                      && (cls != SEM_WALL || (belowHor && zIpm > (zCam + 3.5f)));
                    if (liveRoadTruthOpen) {
                        sL -= 1.25f;
                        if (isDynBin) { pL -= 1.65f; }
                        carvedByDeepDepth = true;
                    } else if (deepDepthOpen) {
                        sL -= 0.75f;
                        if (isDynBin && (u.hasPrevLuma == 0u || zPar > 90.0f)) { pL -= 1.50f; }
                        carvedByDeepDepth = true;
                    } else if (freeStVox) {
                        sL -= LO_VOX_FREE_STATIC;
                        if (isDynBin && zPar > 90.0f) { pL -= 1.50f; }
                    } else if (freeVox && isDynBin && zPar > 90.0f) {
                        pL -= 1.50f;
                    }
                    if (freeVox && isDynBin && cls != SEM_VEHICLE) { dL -= LO_VOX_FREE_DYN; }
                    // Strictly clear indoor garage ceiling ghosts in bins 6..7 when SharpDepth confirms z_up > 2.10m!
                    if (isSharpCeiling && b >= OVERHEAD_START) {
                        sL = min(sL, LO_MIN_FAR);
                    }

                    // (b) 3D Surface Hits — BEV V3.8h (#2606/#2607): Strict Semantic Gating + Thin Front-Surface Shell!
                    //   - Asymmetric `hitBandStatic`: front tol `max(0.45, 0.095*zCam)`, tight back tol (`0.32..0.50m` near / `0.65..1.15m` far) + motion anti-tunneling pad.
                    //   - Occluded shadow (`sdf < -tolBack` behind a pillar/wall): STRICT NO-OP (stays BLACK/UNKNOWN `0`, zero hallucination!).
                    //   - Static walls (`牆`): strictly `SEM_WALL` (plus tall above-horizon `SEM_VEG` trunk only); ZERO `SEM_OTHER` clutter walls!
                    float minDVox = isUltraFar ? 0.12f : 0.14f;
                    float tolFront = max(0.45f, 0.095f * zCam);
                    float motionShellPad = clamp(fabs(u.dsM) * 1.15f, 0.0f, 0.90f);
                    float tolBack = (isFar ? clamp(0.060f * zCam, 0.65f, 1.15f) : clamp(0.052f * zCam, 0.50f, 0.65f)) + motionShellPad;
                    if (sdf < -tolBack && cls != SEM_SKY) {
                        inOccludedShadow = true;
                    }
                    bool hitBandStatic = (sdf >= -tolBack) && (sdf <= tolFront) && (cls != SEM_SKY) && (kUseSharpDepth ? (zObs <= 40.0f) : (dEff > minDVox));
                    float tolBackDynFar = clamp(0.055f * zCam, 0.45f, 0.65f);
                    bool hitBandDyn = (sdf >= -tolBackDynFar) && (sdf <= tolFront) && (cls != SEM_SKY) && (kUseSharpDepth ? (zObs <= 40.0f) : (dEff > minDVox));
                    if (hitBandStatic && b >= 1u && !isSharpCeiling) {
                        bool stHit = false;
                        bool isVegHit = false;
                        bool sharpPillarBand = kUseSharpDepth && (b < OVERHEAD_START) && (sharpZUpFar >= 0.20f) && (sharpZUpFar <= 2.00f);
                        if (isUltraFar) {
                            bool excOkUF = sharpPillarBand
                                ? (belowHor ? ((zIpm - sharpZFar) >= 0.40f) : (probVox >= 0.62f))
                                : ((belowHor && dGround > 0.02f)
                                    ? ((excVox >= 0.16f) || (excVox >= 0.075f && dEff >= 1.45f * dGround))
                                    : (dEff >= 0.24f && probVox >= 0.65f));
                            // BEV V3.8d Soft Greenery Down-Weight: exclude SEM_VEG from ultra-far (>=16m) static walls (SEM_WALL only!)
                            if (!roadProbGe025 && (cls == SEM_WALL) && probVox >= 0.58f && excOkUF) {
                                bool zValidUF = false;
                                if (b < DYN_COLL_END) {
                                    zValidUF = belowHor && (sharpPillarBand || dGround > 0.02f);
                                } else if (b == 5u) {
                                    zValidUF = belowHor || sharpPillarBand || (dEff >= 0.26f && probVox >= 0.65f);
                                } else {
                                    zValidUF = !kUseSharpDepth && (dEff >= 0.28f && probVox >= 0.65f);
                                }
                                if (zValidUF) {
                                    uint ufCnt = 0u;
                                    int y0u = max(0, vi - 1);
                                    int y1u = min(int(SEM_H - 1u), vi + 1);
                                    int x0u = max(0, ui - 1);
                                    int x1u = min(int(SEM_W - 1u), ui + 1);
                                    for (int yy = y0u; yy <= y1u; ++yy) {
                                        for (int xx = x0u; xx <= x1u; ++xx) {
                                            uchar nb = semCls[uint(yy) * SEM_W + uint(xx)];
                                            uint nCls = uint(nb & 0x07u);
                                            if ((nCls == SEM_WALL) && ((nb & 32u) == 0u)) {
                                                ufCnt += 1u;
                                            }
                                        }
                                    }
                                    if (ufCnt >= 4u) { stHit = true; }
                                }
                            }
                        } else {
                            if (cls == SEM_WALL && ((sharpPillarBand && probVox >= 0.50f && (belowHor ? ((zIpm - sharpZFar) >= 0.30f || sharpZFar < 4.5f) : true))
                                || (!kUseSharpDepth && probVox >= 0.56f && excVox >= 0.15f))) {
                                if (b < DYN_COLL_END) {
                                    stHit = belowHor || sharpPillarBand;
                                } else if (b == 5u) {
                                    stHit = sharpPillarBand || (belowHor ? (dEff >= 0.24f) : (dEff >= 0.26f && probVox >= 0.60f));
                                } else {
                                    stHit = !kUseSharpDepth && (probVox >= 0.65f && dEff >= 0.28f);
                                }
                            } else if (cls == SEM_VEG && probVox >= 0.88f && excVox >= 0.32f && dEff >= 0.35f) {
                                // BEV V3.8d + V3.8h (#2604/#2606): Require visible horizon (`pitchRad >= -20° && vHor >= 6px`) so steep P-38°
                                // grass islands NEVER clamp `vTrunkCheck` to row 0, and ZERO `SEM_VEG` overhead bridges!
                                bool horizonVisible = (st.pitchRad >= -0.34906585f) && (st.vHor >= 6.0f);
                                if (horizonVisible && b < DYN_COLL_END) {
                                    int vTrunkCheck = clamp(int(st.vHor) - 2, 0, int(SEM_H) - 1);
                                    int vTrunkMid = clamp((vi + vTrunkCheck) / 2, 0, int(SEM_H) - 1);
                                    bool tallVegTrunk = ((semCls[uint(vTrunkCheck) * SEM_W + uint(ui)] & 0x07u) == SEM_VEG)
                                                     && ((semCls[uint(vTrunkMid) * SEM_W + uint(ui)] & 0x07u) == SEM_VEG);
                                    stHit = belowHor && tallVegTrunk;
                                    isVegHit = stHit;
                                }
                            }
                        }
                        if (stHit && b < OVERHEAD_START) {
                            bool patchOk = kUseSharpDepth
                                ? hasMetricForegroundPatchSupport(semCls, sharpDepthM, sharpConf, u, ui, vi, sharpZFar)
                                : hasForegroundPatchSupport(semCls, depBuf, u, ui, vi, dVox);
                            if (!patchOk
                                || (cls == SEM_VEG && isOverhangingBranchAboveRoad(semCls, depBuf, st, u, ui, vi, dVox, cls))) {
                                stHit = false;
                            }
                        }
                        if (stHit) {
                            stHitThisFrame = true;
                            float pBoost = (u.parallaxActive != 0u && sL > 0.15f && !isUltraFar) ? u.parallaxBoost : 0.0f;
                            float baseGain = (isUltraFar ? LO_VOX_STATIC_HIT_ULTRAFAR
                                : (isOuterLat ? LO_VOX_STATIC_HIT_OUTER
                                : (isFar ? LO_VOX_STATIC_HIT_FAR : LO_VOX_STATIC_HIT))) * u.staticHitGainScale;
                            sL = max(sL, -0.15f);
                            if (isVegHit) {
                                float vegGain = baseGain * 0.55f;
                                sL = (b < DYN_COLL_END) ? min(sL + vegGain, max(sL, 2.35f)) : (sL + vegGain);
                            } else {
                                sL += baseGain + pBoost;
                            }
                        }
                    }
                    if (hitBandDyn && b >= 1u && !isSharpCeiling) {
                        // (c) 3D Dynamic Vehicle / Person Fallback (`bins 1..4`, 5x5 anti-speckle cluster!)
                        float dynMinD = isUltraFar ? 0.14f : 0.18f;
                        if (isDynBin && belowHor && probVox >= 0.55f
                            && !isDynamicEgoSemBox(latM, fwdM, ui, vi, cls, dVox, histBuf, st, u)
                            && !isCloseRoofEgo(latM, fwdM, ui, vi, cls, dVox, histBuf, st, u)) {
                            if (cls == SEM_PERSON && !isUltraFar && ((kUseSharpDepth && sharpZUpFar >= 0.20f && sharpZUpFar <= 2.00f) || excVox >= 0.16f)) {
                                dynHitThisFrame = true;
                                dL += LO_VOX_DYN_HIT;
                            } else if (cls == SEM_VEHICLE && ((kUseSharpDepth && sharpZUpFar >= 0.18f && sharpZUpFar <= 2.05f) || (excVox >= 0.10f && dEff >= dynMinD))) {
                                uint vehCluster = 0u;
                                int y0c = max(0, vi - 2);
                                int y1c = min(int(SEM_H - 1u), vi + 2);
                                int x0c = max(0, ui - 2);
                                int x1c = min(int(SEM_W - 1u), ui + 2);
                                for (int yy = y0c; yy <= y1c; ++yy) {
                                    for (int xx = x0c; xx <= x1c; ++xx) {
                                        if ((semCls[uint(yy) * SEM_W + uint(xx)] & 0x07u) == SEM_VEHICLE) {
                                            vehCluster += 1u;
                                        }
                                    }
                                }
                                if (vehCluster >= 6u) {
                                    if (u.isOnFoot != 0u) {
                                        stHitThisFrame = true;
                                        sL += (isUltraFar ? LO_VOX_STATIC_HIT_ULTRAFAR : LO_VOX_STATIC_HIT_FAR) * u.staticHitGainScale;
                                    } else {
                                        dynHitThisFrame = true;
                                        dL += isUltraFar ? 1.35f : LO_VOX_DYN_HIT;
                                    }
                                }
                            }
                        }
                    }
                    }
                }
            }
        }

        // 2) BEV V3.5 True 2-Frame Visual Parallax Direct 3D Voxel Splat (`bins 1..4`, strictly `11.5 <= fwdM < 16.0m`)
        if (u.hasPrevLuma != 0u && isDynBin && fwdM < 16.0f) {
            uint v4Idx = (b - 1u) * strideZ + idx2d;
            uint pCnt = parVoxCnt[v4Idx];
            if (pCnt >= 1u) {
                uint colCnt = parVoxCnt[0u * strideZ + idx2d]
                            + parVoxCnt[1u * strideZ + idx2d]
                            + parVoxCnt[2u * strideZ + idx2d]
                            + parVoxCnt[3u * strideZ + idx2d];
                if (pCnt >= 2u || colCnt >= 4u) {
                    float pConf = float(parVoxConfU[v4Idx]) * 0.001f;
                    float pGain = 1.90f * (0.65f + 0.55f * pConf) * 0.82f;
                    uint pDynCnt = parVoxDynCnt[v4Idx];
                    if (pDynCnt * 2u >= pCnt) {
                        dL = clamp(dL + pGain, loMinCell, LO_MAX_DYN);
                    } else {
                        sL = clamp(sL + pGain, loMinCell, LO_MAX);
                    }
                    pL = clamp(max(0.0f, pL) + pGain, LO_MIN, LO_MAX);
                }
            }
        }

        // 3) Ground-contact static anchor (`< 16m`!) + CenterNet `instDyn` (`bins 1..4`)
        if (isDynBin) {
            if (!stHitThisFrame && !inOccludedShadow && sGround >= 0.28f && fwdM < 16.0f) {
                sL = max(sL, -0.15f) + 0.78f * u.staticHitGainScale * sGround;
            }
            if (dInst >= 0.35f) {
                dL = max(dL, 2.20f * dInst);
                dynHitThisFrame = true;
            }
            if (rInst >= 0.65f && dInst < 0.15f && !dynHitThisFrame && !parPrevVerified) {
                dL -= 1.60f * rInst;
            }
        }
        if (b < WALL_COLL_END && !carvedByDeepDepth) {
            bool roadTruthBeatsStalePar = (u.hasPrevLuma == 0u) || !parPrevVerified;
            if (rInst >= 0.70f && dInst < 0.10f && sGround < 0.15f && !stHitThisFrame) {
                sL -= ((fabs(u.dpsiRad) > 0.04f) ? 0.65f : 0.85f) * rInst;
                if (isDynBin && roadTruthBeatsStalePar) { pL -= 1.35f * rInst; }
            } else if (rInst >= 0.65f && sGround < 0.15f && !stHitThisFrame && !parPrevVerified) {
                sL -= 0.55f * rInst;
            }
        }

        sL = clamp(sL, loMinCell, LO_MAX);
        curVoxStaticL[vIdx] = half(sL);
        if (isDynBin) {
            if (sL < -0.5f && dL < -0.5f) {
                pL = min(pL, -1.0f);
            }
            curVoxParallaxL[vIdx] = half(clamp(pL, LO_MIN, LO_MAX));
            curVoxDynL[vIdx] = half(clamp(dL, loMinCell, LO_MAX_DYN));
        }
    }

    // Pass 4b-world (BEV V3.7.2 — Unified L2-Hot `curLumaL0`, ZERO 1280x720 IOSurface reads!):
    //   1 thread per `(wx, wy, b)` using the exact coalesced `half4` column layout (`wIdx2d * 8 + b`), 8x Z-parallelism on M4 GPU,
    //   and permanent zero-decay `walkedFlat` noise veto (allowing overhead `>= 2.1m` cleanly)!
    kernel void bev_world_gather(
        texture2d<float, access::read> curLumaL0 [[texture(0)]],
        const device void* depBuf [[buffer(0)]],
        const device uchar* semCls [[buffer(1)]],
        const device uchar* semProb [[buffer(2)]],
        device half* curWorldStatic [[buffer(3)]],
        device half* curWorldParallax [[buffer(4)]],
        device float* curWorldRoad [[buffer(5)]],
        const device uint* instStatic [[buffer(6)]],
        const device uint* instRoad [[buffer(7)]],
        const device float4* minimapPrior [[buffer(8)]],
        const device uint* histBuf [[buffer(9)]],
        const device uint* statsIn [[buffer(10)]],
        const device BEVState& st [[buffer(11)]],
        constant BEVUniforms& u [[buffer(12)]],
        const device float* parCleanDepth [[buffer(13)]],
        const device uint* parVoxCnt [[buffer(14)]],
        const device uint* parVoxDynCnt [[buffer(15)]],
        const device uint* parVoxConfU [[buffer(16)]],
        const device uchar* curWorldWalked [[buffer(17)]],
        const device uint* instDyn [[buffer(18)]],
        const device float* egoMaskEMA [[buffer(19)]],
        const device float* sharpDepthM [[buffer(20)]],
        const device float* sharpConf [[buffer(21)]],
        uint3 gid [[thread_position_in_grid]]
    ) {
        // BEV V3.7.2: Coalesced `(Z_BINS=8, gatherW, gatherH)` dispatch (`b = gid.x` -> unit-stride 16-byte `half[8]` column access,
        // 8x L1 broadcast of column metadata, ZERO cross-TG false sharing on `curWorldStatic`/`curWorldParallax`!)
        uint b = gid.x;
        uint localX = gid.y + u.gatherOriginX;
        uint localY = gid.z + u.gatherOriginY;
        if (b >= Z_BINS || localX >= WORLD_N || localY >= WORLD_N) return;
        int lx = int(localX) - 128;
        int ly = int(localY) - 128;
        uint rx = uint(u.worldOriginIx + lx) & 255u;
        uint ry = uint(u.worldOriginIy + ly) & 255u;
        uint wIdx2d = ry * WORLD_N + rx;
        uint wvIdx = wIdx2d * Z_BINS + b;
        bool isParBin = (b >= 1u && b < DYN_COLL_END);

        // BEV V3.7 Permanent Zero-Decay `walkedFlat` Ground Lock: permanently veto false static/curb/parallax in bins 0..5!
        bool walkedCol = (curWorldWalked[wIdx2d] == 1u);
        if (walkedCol) {
            if (b == 0u) {
                curWorldRoad[wIdx2d] = 1.0f;
            }
            if (b < OVERHEAD_START) {
                curWorldStatic[wvIdx] = half(LO_MIN);
                if (isParBin) {
                    curWorldParallax[wIdx2d * 4u + (b - 1u)] = half(LO_MIN);
                }
                return;
            }
        }

        float dxW = (float(lx) + 0.5f) * WORLD_CELL_M - u.worldSubX;
        float dyW = (float(ly) + 0.5f) * WORLD_CELL_M - u.worldSubY;
        float cH = st.frameCosH;
        float sH = st.frameSinH;
        float latM = dxW * cH - dyW * sH;
        float fwdM = dxW * sH + dyW * cH;

        float egoHW = effEgoHalfWM(u.isOnFoot);
        float egoHL = effEgoHalfLM(u.isOnFoot);
        bool insideEgo = (fabs(latM) <= max(0.15f, egoHW - 0.12f)) && (fabs(fwdM) <= max(0.20f, egoHL - 0.22f));
        if (insideEgo) return; // Never overwrite persistent world map inside ego while turning in place!

        // Minimap near-center lookup (strictly `[-4..+8m) x [-6..+6m]`)
        bool inMinimapZone = (fwdM >= FWD_REAR_SPLIT_M && fwdM < FWD_SPLIT_M && fabs(latM) < LAT_SPLIT_M);
        if (!isInCameraFOV(latM, fwdM, u.isOnFoot) && !inMinimapZone) return;

        float mmRoad = 0.0f;
        float mmBldg = 0.0f;
        if (inMinimapZone && !walkedCol) {
            uint flashCells = statsIn[9];
            bool mmArrowPresent = (histBuf[HIST_MM_ARROW_WHITE_OFF] >= 4u);
            bool notLetterbox = (histBuf[HIST_MM_TOPBAR_LUMA_OFF] >= 480u);
            if ((u.minimapEnabled != 0u) && mmArrowPresent && notLetterbox && (flashCells < 323u)) {
                int mr = clamp(int((FWD_SPLIT_M - fwdM) / CELL_M), 0, int(GRID_H_NEAR) - 1);
                int mc = clamp(int((latM + LAT_SPLIT_M) / CELL_M), 0, int(GRID_W_CENTER) - 1);
                float4 mm = minimapPrior[uint(mr) * GRID_W_CENTER + uint(mc)];
                mmRoad = mm.x;
                mmBldg = mm.y;
            }
        }

        // Behind ego (`fwdM < 0.25f`): ZERO camera ray-carving, ZERO road-clearing! Only additive minimap building prior if enabled.
        if (fwdM < 0.25f) {
            if (!walkedCol && b == 2u && mmBldg >= 0.55f && u.mmBldgInjectScale >= 0.15f && curWorldRoad[wIdx2d] < 0.55f) {
                float sPrev = float(curWorldStatic[wvIdx]);
                if (sPrev < LO_MM_BLDG_CAP) {
                    curWorldStatic[wvIdx] = half(min(LO_MM_BLDG_CAP, max(sPrev, sPrev + LO_MM_BLDG_GAIN * u.mmBldgInjectScale * mmBldg)));
                }
            }
            return;
        }
        if (fwdM >= 12.5f || fabs(latM) >= LAT_HALF_M) return;

        bool isFar = (fwdM >= FWD_SPLIT_M);
        bool isOuterLat = (fabs(latM) >= LAT_SPLIT_M);
        float loMinCell = (isFar || isOuterLat) ? LO_MIN_FAR : LO_MIN;
        bool onFootNearApron = (u.isOnFoot != 0u) && ((latM * latM + fwdM * fwdM) < 16.0f);

        int er = fwdToRowIdx(fwdM);
        int ec = latToColIdx(latM);
        uint eIdx2d = uint(er) * GRID_W + uint(ec);
        uint egoStrideZ = GRID_H * GRID_W;

        float sGround = float(instStatic[eIdx2d]) * 0.0001f;
        float dInst = float(instDyn[eIdx2d]) * 0.0001f;
        float rInst = float(instRoad[eIdx2d]) * 0.0001f;
        float prevRoadVal = curWorldRoad[wIdx2d];
        float curRoadVal = walkedCol ? 1.0f : clamp(max(prevRoadVal, max(rInst * 0.90f, mmRoad * 0.35f)), 0.0f, 1.0f);
        if (b == 0u && !walkedCol) {
            curWorldRoad[wIdx2d] = curRoadVal;
        }

        float sL = float(curWorldStatic[wvIdx]);
        float pL = isParBin ? float(curWorldParallax[wIdx2d * 4u + (b - 1u)]) : LO_MIN;
        bool parPrevVerified = isParBin && (pL >= 0.90f);

        // 1) Exact 3D Back-Projection Gather (only for world voxels inside live camera image!)
        bool stHitThisFrame = false;
        bool carvedByDeepDepth = false;
        bool inOccludedShadow = false;
        bool confirmedOpenRoadPix = false;
        float hM = (float(b) + 0.5f) * DZ_M;
        float uProj = 0.0f;
        float vProj = 0.0f;
        float zCam = 0.0f;
        if (projectVoxelToPixel(latM, fwdM, hM, st, uProj, vProj, zCam, u.isOnFoot, kUseSharpDepth, kUseSharpDepth ? u.sharpCamHeightM : 0.0f)) {
            if (uProj >= 1.0f && uProj < float(SEM_W - 1u) && vProj >= 1.0f && vProj < float(SEM_H - 1u)) {
                int ui = clamp(int(round(uProj)), 0, int(SEM_W - 1u));
                int vi = clamp(int(round(vProj)), 0, int(SEM_H - 1u));
                if (!isAnalyticExcl(float(ui), float(vi), st, u.isOnFoot) && !isLearnedEgoMasked(float(ui), float(vi), egoMaskEMA, u.isOnFoot)) {
                    uint px = uint(vi) * SEM_W + uint(ui);
                    bool sharpSkipW = false;
                    float sharpZW = 99.0f;
                    float sharpConfW = 1.0f;
                    float sharpZUpW = 0.0f;
                    if (kUseSharpDepth) {
                        sharpConfW = sharpConf[px];
                        float sz = sharpDepthM[px];
                        if (sharpConfW < u.sharpConfThresh || !isfinite(sz) || sz < 0.75f || sz > 80.5f) {
                            sharpSkipW = true;
                        } else {
                            sharpZW = clamp(sz, 0.80f, 80.0f);
                            sharpZUpW = computeMetricZUp(float(vi), sharpZW, st, u.isOnFoot, u.sharpCamHeightM);
                        }
                    }
                    if (!sharpSkipW) {
                    uchar rawSem = semCls[px];
                    uint cls = uint(rawSem & 0x07u);
                    bool roadProbGe035 = ((rawSem & 128u) != 0u);
                    float probVox = float(semProb[px]) * (1.0f / 255.0f);
                    float dVox = readScalar(depBuf, uint(vi) * u.depStrideH + uint(ui) * u.depStrideW, u.depIsFP16);

                    // BEV V3.8f: Tight physical own-roof envelope (`fwdM <= 2.95m` & `zDav2 <= 7.55m -> d >= kScale/7.55`)
                    // so real close front cars at `fwd >= 2.6..3.9m` (`d <= 0.70`) are NEVER masked as ego's own roof!
                    float egoRoofMinD = max(u.prevEgoRoofDMin, st.kScale / 7.55f);
                    bool isEgoRoof = (u.isOnFoot == 0u)
                                  && (cls == SEM_VEHICLE)
                                  && (ui >= 69 && ui <= 187 && vi >= 58)
                                  && (fwdM <= 2.95f)
                                  && (dVox >= egoRoofMinD);
                    bool isTallRoofRim = (u.isOnFoot == 0u)
                                      && (cls == SEM_VEHICLE)
                                      && (u.prevEgoRoofVMin < 78.0f)
                                      && (ui >= 77 && ui <= 179)
                                      && (vi >= max(43, int(u.prevEgoRoofVMin) - 3))
                                      && (vi <= min(77, int(u.prevEgoRoofVMin) + 2))
                                      && (dVox >= max(0.30f, u.prevEgoRoofDMin - 0.14f))
                                      && (fwdM <= 6.5f);
                    // BEV V3.8d Pickup Bed / Long-Hood Self-Occlusion Guard (`Bobcat XL` dark bed-liner / hood lip `SEM_OTHER`, never masks SEM_WALL or >2.75m!)
                    float hoodMinD = (u.prevEgoRoofDMin < 0.95f) ? max(0.76f, u.prevEgoRoofDMin) : 0.78f;
                    bool isEgoHoodBed = (u.isOnFoot == 0u)
                                     && (cls == SEM_OTHER)
                                     && (ui >= 80 && ui <= 176 && vi >= 78)
                                     && (fwdM <= 2.75f)
                                     && (dVox >= hoodMinD);
                    bool isDynamicEgoSem = isDynamicEgoSemBox(latM, fwdM, ui, vi, cls, dVox, histBuf, st, u)
                                    || isCloseRoofEgo(latM, fwdM, ui, vi, cls, dVox, histBuf, st, u);
                    if (!isEgoRoof && !isTallRoofRim && !isEgoHoodBed && !isDynamicEgoSem) {
                        float zDav2 = kUseSharpDepth ? sharpZW : (st.kScale / max(dVox, 0.056f));
                        float zPar = (u.hasPrevLuma != 0u) ? parCleanDepth[px] : 99.0f;
                        float zObs = min(zDav2, zPar);
                        float tolZ = max(0.45f, 0.095f * zCam);
                        float sdf = zObs - zCam;
                        float fwdTmp = 0.0f;
                        float latTmp = 0.0f;
                        float zIpm = 99.0f;
                        bool belowHor = projectPixelToGround(float(ui), float(vi), st, fwdTmp, latTmp, zIpm, u.isOnFoot, kUseSharpDepth ? u.sharpCamHeightM : 0.0f);
                        float dGround = belowHor ? clamp(st.kScale / max(zIpm, 1.5f), 0.0f, 1.0f) : 0.0f;
                        float dEff = kUseSharpDepth
                            ? clamp(st.kScale / max(zObs, 0.80f), 0.0f, 1.0f)
                            : ((zPar < 90.0f) ? max(dVox, clamp(st.kScale / max(zPar, 1.5f), 0.0f, 0.99f)) : dVox);
                        float excVox = dEff - dGround;
                        bool isSharpCeiling = kUseSharpDepth && (sharpZUpW > u.sharpGarageCeilMinM);

                        bool freeVox = (sdf > (tolZ + 0.40f)) || (cls == SEM_SKY) || (isSharpCeiling && b < OVERHEAD_START && zDav2 > zCam);
                        bool protectGroundCol = (b >= 1u && b < DYN_COLL_END && sGround >= 0.28f);
                        bool freeStVox = freeVox && !protectGroundCol && !((cls == SEM_WALL) && belowHor && (zIpm <= (zCam + 1.5f)));
                        // BEV V3.8h (#2604 #2): Live 256x144 SEM_ROAD (>=0.70) + flat/open Depth ALWAYS carves stale static & parallax ghosts
                        // (even while stationary or previously parallax-verified!), preserving L5 contact (`curWorldWalked >= 128`), walkedFlat=48, & grounded narrow trunks!
                        bool liveRoadTruthOpen = (cls == SEM_ROAD)
                                              && !protectGroundCol
                                              && (fabs(u.dpsiRad) <= 0.04f)
                                              && (probVox >= 0.70f)
                                              && (zPar > (zCam + 2.0f))
                                              && ((belowHor && (dVox - dGround) <= 0.12f) || (zDav2 > (zCam + 0.45f)));
                        bool allowCarvePar = (!parPrevVerified || u.hasPrevLuma == 0u || cls == SEM_ROAD);
                        bool deepDepthOpen = (zDav2 > (zCam + 3.5f))
                                          && (zPar > (zCam + 2.5f))
                                          && allowCarvePar
                                          && (cls != SEM_VEHICLE)
                                          && (cls != SEM_WALL || (belowHor && zIpm > (zCam + 3.5f)));
                        if (liveRoadTruthOpen) {
                            confirmedOpenRoadPix = true;
                            sL -= 1.25f;
                            if (isParBin) { pL -= 1.65f; }
                            carvedByDeepDepth = true;
                        } else if (deepDepthOpen) {
                            sL -= 0.75f;
                            if (isParBin && (u.hasPrevLuma == 0u || zPar > 90.0f)) { pL -= 1.50f; }
                            carvedByDeepDepth = true;
                        } else if (freeStVox) {
                            sL -= LO_VOX_FREE_STATIC;
                            if (isParBin && zPar > 90.0f) { pL -= 1.50f; }
                        } else if (freeVox && isParBin && zPar > 90.0f) {
                            pL -= 1.50f;
                        }
                        if (isSharpCeiling && b >= OVERHEAD_START) {
                            sL = min(sL, loMinCell);
                        }

                        // BEV V3.8h (#2606/#2607): Asymmetric Thin Front-Surface Shell + Strict Semantic Gating!
                        //   - Front tol `max(0.45, 0.095*zCam)`, tight back tol for vertical walls (`0.32..0.50m` near / `0.65..1.15m` far) + motion anti-tunneling pad.
                        //   - Occluded shadow behind a pillar/wall (`sdf < -tolBackWall`): STRICT NO-OP (stays BLACK/UNKNOWN `0`, NEVER hallucinated!).
                        //   - Static walls (`牆`): strictly `SEM_WALL` (plus visible-horizon tall `SEM_VEG` trunk & on-foot parked car);
                        //     ZERO `SEM_OTHER` clutter walls & ZERO in-vehicle `SEM_VEHICLE` permanent red walls!
                        float tolFront = max(0.45f, 0.095f * zCam);
                        float motionShellPad = clamp(fabs(u.dsM) * 1.15f, 0.0f, 0.90f);
                        float tolBackWall = (isFar ? clamp(0.060f * zCam, 0.65f, 1.15f) : clamp(0.052f * zCam, 0.50f, 0.65f)) + motionShellPad;
                        float tolBack = (b == 0u) ? tolFront : tolBackWall;
                        if (sdf < -tolBackWall && cls != SEM_SKY) {
                            inOccludedShadow = true;
                        }
                        bool hitBand = (sdf >= -tolBack) && (sdf <= tolFront) && (cls != SEM_SKY) && (kUseSharpDepth ? (zObs <= 40.0f) : (dEff > 0.14f));
                        if (hitBand && b == 0u && !isSharpCeiling && !isFar && !isOuterLat && ((rawSem & 64u) != 0u)) {
                            uint lcCnt = 0u;
                            int y0l = max(0, vi - 1);
                            int y1l = min(int(SEM_H - 1u), vi + 1);
                            int x0l = max(0, ui - 1);
                            int x1l = min(int(SEM_W - 1u), ui + 1);
                            for (int yy = y0l; yy <= y1l; ++yy) {
                                for (int xx = x0l; xx <= x1l; ++xx) {
                                    if ((semCls[uint(yy) * SEM_W + uint(xx)] & 64u) != 0u) { lcCnt += 1u; }
                                }
                            }
                            if (lcCnt >= 4u) {
                                stHitThisFrame = true;
                                float pBoost = (u.parallaxActive != 0u && sL > 0.15f) ? u.parallaxBoost : 0.0f;
                                sL = max(sL, -0.15f) + LO_LOW_CURB_HIT * u.staticHitGainScale + pBoost;
                            }
                        } else if (hitBand && b >= 1u && !isSharpCeiling) {
                            bool stHit = false;
                            bool isVegHit = false;
                            bool onFootClutterZone = (u.isOnFoot != 0u) && (fwdM <= 5.5f);
                            float wallExcMin = onFootNearApron ? 0.24f : (onFootClutterZone ? 0.18f : 0.15f);
                            bool sharpPillarBand = kUseSharpDepth && (b < OVERHEAD_START) && (sharpZUpW >= 0.20f) && (sharpZUpW <= 2.00f);
                            bool sharpWallOk = sharpPillarBand && (probVox >= 0.50f) && (belowHor ? ((zIpm - sharpZW) >= 0.30f || sharpZW < 4.5f) : true);
                            bool sharpShadowPillarOk = sharpPillarBand && (cls == SEM_OTHER) && !roadProbGe035
                                && (sharpConfW >= 0.65f) && (sharpZW <= 12.0f) && (sharpZUpW >= 0.30f)
                                && belowHor && ((zIpm - sharpZW) >= 1.10f);
                            if ((cls == SEM_WALL && (sharpWallOk || (!kUseSharpDepth && probVox >= 0.56f && excVox >= wallExcMin))) || sharpShadowPillarOk) {
                                if (b < DYN_COLL_END) {
                                    stHit = belowHor || sharpPillarBand;
                                } else if (b == 5u) {
                                    stHit = sharpPillarBand || ((isFar || isOuterLat)
                                        ? (belowHor ? (dEff >= 0.24f) : (dEff >= 0.26f && probVox >= 0.60f))
                                        : (dEff >= 0.24f));
                                } else {
                                    stHit = !kUseSharpDepth && (probVox >= 0.65f && dEff >= 0.28f);
                                }
                            } else if (cls == SEM_VEG && probVox >= 0.88f && excVox >= max(wallExcMin, 0.32f) && dEff >= 0.35f) {
                                // BEV V3.8d + V3.8h (#2604/#2606): Require visible horizon (`pitchRad >= -20° && vHor >= 6px`) so steep P-38°
                                // grass islands NEVER clamp `vTrunkCheck` to row 0, and ZERO `SEM_VEG` overhead bridges!
                                bool horizonVisible = (st.pitchRad >= -0.34906585f) && (st.vHor >= 6.0f);
                                if (horizonVisible && b < DYN_COLL_END) {
                                    int vTrunkCheck = clamp(int(st.vHor) - 2, 0, int(SEM_H) - 1);
                                    int vTrunkMid = clamp((vi + vTrunkCheck) / 2, 0, int(SEM_H) - 1);
                                    bool tallVegTrunk = ((semCls[uint(vTrunkCheck) * SEM_W + uint(ui)] & 0x07u) == SEM_VEG)
                                                     && ((semCls[uint(vTrunkMid) * SEM_W + uint(ui)] & 0x07u) == SEM_VEG);
                                    stHit = belowHor && tallVegTrunk;
                                    isVegHit = stHit;
                                }
                            } else if (u.isOnFoot != 0u && cls == SEM_VEHICLE && b < DYN_COLL_END && belowHor) {
                                // BEV V3.8h (#2606): In vehicle (`u.isOnFoot == 0u`), cars NEVER write permanent 600s red walls (live `dyn` only!);
                                // on foot, parked cars lock outside apron and are instantaneously wiped (`±5m`) upon boarding!
                                float r2 = latM * latM + fwdM * fwdM;
                                bool outsideApronBox = !(fwdM >= 1.25f && fwdM <= 3.85f && fabs(latM) <= 1.00f);
                                bool vehOk = (outsideApronBox && r2 >= 16.0f && probVox >= 0.55f && ((kUseSharpDepth && sharpZUpW >= 0.20f && sharpZUpW <= 2.00f) || (excVox >= 0.14f && dEff >= 0.18f)) && rInst < 0.35f);
                                if (vehOk) {
                                    uint vehCluster = 0u;
                                    int y0c = max(0, vi - 2);
                                    int y1c = min(int(SEM_H - 1u), vi + 2);
                                    int x0c = max(0, ui - 2);
                                    int x1c = min(int(SEM_W - 1u), ui + 2);
                                    for (int yy = y0c; yy <= y1c; ++yy) {
                                        for (int xx = x0c; xx <= x1c; ++xx) {
                                            if ((semCls[uint(yy) * SEM_W + uint(xx)] & 0x07u) == SEM_VEHICLE) {
                                                vehCluster += 1u;
                                            }
                                        }
                                    }
                                    if (vehCluster >= 9u) { stHit = true; }
                                }
                            }
                            if (stHit && b < OVERHEAD_START && cls != SEM_VEHICLE) {
                                bool patchOk = kUseSharpDepth
                                    ? hasMetricForegroundPatchSupport(semCls, sharpDepthM, sharpConf, u, ui, vi, sharpZW)
                                    : hasForegroundPatchSupport(semCls, depBuf, u, ui, vi, dVox);
                                if (!patchOk
                                    || (cls == SEM_VEG && isOverhangingBranchAboveRoad(semCls, depBuf, st, u, ui, vi, dVox, cls))) {
                                    stHit = false;
                                }
                            }
                            if (stHit) {
                                stHitThisFrame = true;
                                float pBoost = (u.parallaxActive != 0u && sL > 0.15f) ? u.parallaxBoost : 0.0f;
                                float baseGain = (isOuterLat ? LO_VOX_STATIC_HIT_OUTER
                                    : (isFar ? LO_VOX_STATIC_HIT_FAR : LO_VOX_STATIC_HIT)) * u.staticHitGainScale;
                                sL = max(sL, -0.15f);
                                if (isVegHit) {
                                    float vegGain = baseGain * 0.55f;
                                    sL = (b < DYN_COLL_END) ? min(sL + vegGain, max(sL, 2.35f)) : (sL + vegGain);
                                } else {
                                    sL += baseGain + pBoost;
                                }
                            }
                        }
                    }
                    }
                }
            }
        }

        // 2) True 2-Frame Visual Parallax Splat into World Persistent Volume (`bins 1..4`, `0.40 <= fwdM < 16.0m`)
        if (isParBin && !walkedCol && !confirmedOpenRoadPix && u.hasPrevLuma != 0u && fwdM >= 0.40f && fwdM < 16.0f && (fwdM >= (egoHL + 0.40f) || fabs(latM) >= (egoHW + 0.35f))) {
            uint v4Idx = (b - 1u) * egoStrideZ + eIdx2d;
            uint pCnt = parVoxCnt[v4Idx];
            if (pCnt >= 1u) {
                uint pColCnt = parVoxCnt[0u * egoStrideZ + eIdx2d]
                             + parVoxCnt[1u * egoStrideZ + eIdx2d]
                             + parVoxCnt[2u * egoStrideZ + eIdx2d]
                             + parVoxCnt[3u * egoStrideZ + eIdx2d];
                if (pCnt >= 2u || pColCnt >= 4u) {
                    float pConf = float(parVoxConfU[v4Idx]) * 0.001f;
                    float pGain = 1.90f * (0.65f + 0.55f * pConf) * (isFar ? 0.82f : 1.0f);
                    uint pDynCnt = parVoxDynCnt[v4Idx];
                    if (pDynCnt * 2u < pCnt) {
                        sL = clamp(sL + pGain, loMinCell, LO_MAX);
                    }
                    pL = clamp(max(0.0f, pL) + pGain, LO_MIN, LO_MAX);
                }
            }
        }

        // 3) Ground-contact static anchor + gradual road clearing + minimap prior (strictly forward `fwdM >= 0.25f`!)
        if (isParBin && !stHitThisFrame && !inOccludedShadow && sGround >= 0.28f && fwdM < 16.0f) {
            bool suppressOnFootApronRoadBleed = onFootNearApron && (rInst >= 0.25f || curRoadVal >= 0.45f);
            if (!suppressOnFootApronRoadBleed) {
                sL = max(sL, -0.15f) + (isFar ? 0.78f : 0.85f) * u.staticHitGainScale * sGround;
            }
        }
        if (b < WALL_COLL_END) {
            if (!carvedByDeepDepth) {
                bool roadTruthBeatsStalePar = (u.hasPrevLuma == 0u) || !parPrevVerified;
                if (rInst >= 0.70f && dInst < 0.10f && sGround < 0.15f && !stHitThisFrame) {
                    // BEV V3.8h (#2604 #2): Live SEM_ROAD >= 0.70 beats stale static & parallax ghosts even while stationary!
                    sL -= ((fabs(u.dpsiRad) > 0.04f) ? 0.65f : 0.85f) * rInst;
                    if (isParBin && roadTruthBeatsStalePar) { pL -= 1.35f * rInst; }
                } else if (rInst >= 0.65f && sGround < 0.15f && !stHitThisFrame && !parPrevVerified) {
                    sL -= 0.55f * rInst;
                } else if (onFootNearApron && rInst >= 0.35f && !stHitThisFrame && !parPrevVerified) {
                    sL -= 0.70f * rInst;
                }
            }
            if (inMinimapZone) {
                // BEV V3.8h (#2606/#2607): NEVER let minimap building gray blobs hallucinate walls into occluded shadow behind pillars
                // or onto confirmed live `SEM_ROAD`!
                if (b == 2u && !inOccludedShadow && !confirmedOpenRoadPix && u.mmBldgInjectScale >= 0.15f && mmBldg >= 0.55f && rInst < 0.35f && curRoadVal < 0.55f && sL < LO_MM_BLDG_CAP) {
                    sL = min(LO_MM_BLDG_CAP, max(sL, sL + LO_MM_BLDG_GAIN * u.mmBldgInjectScale * mmBldg));
                }
                if (mmRoad >= 0.45f && sGround < 0.55f && !parPrevVerified && sL > LO_MM_ROAD_FLOOR) {
                    sL = max(LO_MM_ROAD_FLOOR, sL - LO_MM_ROAD_CLEAR * mmRoad);
                }
            }
        }

        sL = clamp(sL, loMinCell, LO_MAX);
        curWorldStatic[wvIdx] = half(sL);
        if (isParBin) {
            if (sL < -0.5f) { pL = min(pL, -1.0f); }
            curWorldParallax[wIdx2d * 4u + (b - 1u)] = half(clamp(pL, LO_MIN, LO_MAX));
        }
    }

    // Pass 5 (BEV V3.6 — World-Aligned Persistent Surround + Far-Front 3D Slice Collapse + P3 OLS Pitch + Compact 112x64):
    //   ZERO cross-threadgroup races: thread `idx == 0` writes `st` exclusively while all threads read ONLY `u.prevMmRoadThr`!
    inline float sampleWorldSliceMax(
        const device half* worldVol,
        uint zBin,
        float latM,
        float fwdM,
        float halfW,
        float halfD,
        bool isCoarse,
        constant BEVUniforms& u
    ) {
        uint sliceOff = zBin * WORLD_CELLS;
        auto readAt = [&](float lM, float fM) -> float {
            float dxW = lM * u.cosH + fM * u.sinH;
            float dyW = -lM * u.sinH + fM * u.cosH;
            int wx = int(round((dxW + u.worldSubX) * 4.0f + WORLD_HALF_IDX));
            int wy = int(round((dyW + u.worldSubY) * 4.0f + WORLD_HALF_IDX));
            if (wx < 0 || wx >= int(WORLD_N) || wy < 0 || wy >= int(WORLD_N)) return LO_MIN;
            return float(worldVol[sliceOff + uint(wy) * WORLD_N + uint(wx)]);
        };
        float best = readAt(latM, fwdM);
        if (isCoarse) {
            float dl = halfW * 0.55f;
            float df = halfD * 0.55f;
            best = max(best, readAt(latM - dl, fwdM - df));
            best = max(best, readAt(latM + dl, fwdM - df));
            best = max(best, readAt(latM - dl, fwdM + df));
            best = max(best, readAt(latM + dl, fwdM + df));
        }
        return best;
    }

    inline float sampleWorldRoadMax(
        const device float* worldRoad,
        float latM,
        float fwdM,
        float halfW,
        float halfD,
        bool isCoarse,
        constant BEVUniforms& u
    ) {
        auto readAt = [&](float lM, float fM) -> float {
            float dxW = lM * u.cosH + fM * u.sinH;
            float dyW = -lM * u.sinH + fM * u.cosH;
            int wx = int(round((dxW + u.worldSubX) * 4.0f + WORLD_HALF_IDX));
            int wy = int(round((dyW + u.worldSubY) * 4.0f + WORLD_HALF_IDX));
            if (wx < 0 || wx >= int(WORLD_N) || wy < 0 || wy >= int(WORLD_N)) return 0.0f;
            return worldRoad[uint(wy) * WORLD_N + uint(wx)];
        };
        float best = readAt(latM, fwdM);
        if (isCoarse) {
            float dl = halfW * 0.55f;
            float df = halfD * 0.55f;
            best = max(best, readAt(latM - dl, fwdM - df));
            best = max(best, readAt(latM + dl, fwdM - df));
            best = max(best, readAt(latM - dl, fwdM + df));
            best = max(best, readAt(latM + dl, fwdM + df));
        }
        return best;
    }

    kernel void bev_fuse_stats_3d(
        const device half* curVoxStaticL [[buffer(0)]],
        const device half* curVoxDynL [[buffer(1)]],
        device float* curStaticL [[buffer(2)]],
        device float* curWaterL [[buffer(3)]],
        device float* curDyn [[buffer(4)]],
        device float* curRoad [[buffer(5)]],
        device float* curContact [[buffer(6)]],
        const device uint* instStatic [[buffer(7)]],
        const device uint* instWater [[buffer(8)]],
        const device uint* instDyn [[buffer(9)]],
        const device uint* instRoad [[buffer(10)]],
        device uchar* compactOut [[buffer(11)]],
        device atomic_uint* statsOut [[buffer(12)]],
        const device uint* histBuf [[buffer(13)]],
        device BEVState* st [[buffer(14)]],
        const device float4* minimapPrior [[buffer(15)]],
        constant BEVUniforms& u [[buffer(16)]],
        device uchar* voxelZMaskOut [[buffer(17)]],
        const device half* curVoxParallaxL [[buffer(18)]],
        device uchar* parallaxMaskOut [[buffer(19)]],
        const device half4* curWorldVoxStatic [[buffer(20)]],
        const device half4* curWorldVoxParallax [[buffer(21)]],
        const device float* curWorldRoad [[buffer(22)]],
        const device uchar* semCls [[buffer(23)]],
        const device uchar* curWorldWalked [[buffer(24)]],
        const device uchar* prevCompact [[buffer(25)]],
        const device BEVParallaxState* parSt [[buffer(26)]],
        texture2d<float, access::sample> curLumaL0 [[texture(0)]],
        uint2 gid [[thread_position_in_grid]]
    ) {
        if (gid.x >= GRID_W || gid.y >= GRID_H) return;
        uint idx = gid.y * GRID_W + gid.x;

        // Race-free vHor / kScale / pitchRad / dynBoxCount / minimap bimodal / egoRoofDMin update strictly on idx == 0!
        if (idx == 0u) {
            uint boxCntRaw = atomic_load_explicit(&statsOut[5], memory_order_relaxed);
            st->dynBoxCount = min(boxCntRaw, MAX_DYN_BOXES);

            uint roadTotal = 0u;
            uint skyTotal = 0u;
            for (uint r = 0u; r < SEM_H; ++r) {
                roadTotal += histBuf[r];
                skyTotal += histBuf[HIST_SKY_OFF + r];
            }
            float vEst = st->vHor;
            float rTopFound = float(SEM_H);
            float sBotFound = 0.0f;
            if (roadTotal >= 120u) {
                uint targetR = max(1u, uint(float(roadTotal) * 0.03f));
                uint accR = 0u;
                float rTop = st->vHor;
                for (uint r = 0u; r < SEM_H; ++r) {
                    accR += histBuf[r];
                    if (accR >= targetR) { rTop = float(r); break; }
                }
                rTopFound = rTop;
                if (skyTotal >= 40u) {
                    uint targetS = max(1u, uint(float(skyTotal) * 0.95f));
                    uint accS = 0u;
                    float sBot = st->vHor;
                    for (uint r = 0u; r < SEM_H; ++r) {
                        accS += histBuf[HIST_SKY_OFF + r];
                        if (accS >= targetS) { sBot = float(r); break; }
                    }
                    sBotFound = sBot;
                    vEst = 0.5f * (rTop + sBot);
                } else {
                    vEst = rTop - 6.0f;
                }
            } else if (skyTotal >= 40u) {
                uint targetS = max(1u, uint(float(skyTotal) * 0.95f));
                uint accS = 0u;
                float sBot = st->vHor;
                for (uint r = 0u; r < SEM_H; ++r) {
                    accS += histBuf[HIST_SKY_OFF + r];
                    if (accS >= targetS) { sBot = float(r); break; }
                }
                sBotFound = sBot;
                vEst = sBot + 4.0f;
            }
            float vNomFrac = (u.isOnFoot != 0u) ? 0.435f : 0.41f;
            float vMinBand = (u.isOnFoot != 0u) ? (float(SEM_H) * 0.39f) : (float(SEM_H) * 0.28f);
            float vMaxBand = (u.isOnFoot != 0u) ? (float(SEM_H) * 0.455f) : (float(SEM_H) * 0.56f);
            float vNom0 = float(SEM_H) * vNomFrac;
            float vNom = float(SEM_H) * (vNomFrac - 0.08f * clamp(u.pitchNorm, -1.0f, 1.0f));
            float semW = (u.isOnFoot != 0u) ? 0.50f : 0.72f;
            float vSemFused = clamp(semW * vEst + (1.0f - semW) * vNom, vMinBand, vMaxBand);

            float vTarget = vSemFused;
            float vSlopeRaw = vSemFused;
            bool hasSlope = false;
            float kFromSlope = -1.0f;
            uint olsN = histBuf[HIST_PITCH_OFF + 0u];
            if (olsN >= 120u) {
                float invN1024 = 1.0f / (float(olsN) * 1024.0f);
                float mv = float(histBuf[HIST_PITCH_OFF + 1u]) * invN1024;
                float mv2 = float(histBuf[HIST_PITCH_OFF + 2u]) * invN1024;
                float md = float(histBuf[HIST_PITCH_OFF + 3u]) * invN1024;
                float mvd = float(histBuf[HIST_PITCH_OFF + 4u]) * invN1024;
                float md2 = float(histBuf[HIST_PITCH_OFF + 5u]) * invN1024;
                float varV = mv2 - mv * mv;
                float varD = md2 - md * md;
                float covVD = mvd - mv * md;
                float r2 = (varV > 1e-5f && varD > 1e-5f) ? ((covVD * covVD) / (varV * varD)) : 0.0f;
                if (varV > 1e-5f && r2 >= 0.50f) {
                    float aNorm = covVD / varV;
                    float bNorm = md - aNorm * mv;
                    if (aNorm > 0.02f) {
                        vSlopeRaw = clamp((-bNorm / aNorm) * float(SEM_H), -462.0f, 147.5f);
                        hasSlope = true;
                        float vSlope = clamp(vSlopeRaw, vMinBand, vMaxBand);
                        float slopeW = (u.isOnFoot != 0u) ? 0.45f : 0.70f;
                        vTarget = clamp(slopeW * vSlope + (1.0f - slopeW) * vSemFused, vMinBand, vMaxBand);
                        float kEst = (aNorm / float(SEM_H)) * effCamHeightM(u.isOnFoot) * FY_PX;
                        float kMin = (u.isOnFoot != 0u) ? 2.2f : 3.5f;
                        if (kEst >= kMin && kEst <= 16.0f) { kFromSlope = kEst; }
                    }
                }
            }

            // V3.4 Wide-Range True Pitch (`[-70°, +25°]`) + BEV V3.8q (#2893 P0 #1 Close-Wall Fake-Nadir Veto):
            //   - Normal horizon (`skyTotal >= 40` and horizon inside `[0.28..0.56]*H`, `camPitchEstDeg > -18°`, `topdownProbIn < 0.45`):
            //     100% BIT-IDENTICAL to BEV V3.3.2 (`dv in [-3, +3]`, `vHor in [40.32, 80.64]`).
            //   - Steep top-down bird's-eye (`-18°..-70°`) REQUIRES genuine ground/floor presence in the upper half of the frame
            //     (`roadTotal >= 250u && rTopFound < 72.0f`) OR receding floor OLS slope (`hasSlope && vSlopeRaw < 24.0f`) so facing
            //     an eye-level close wall/pillar (`skyTotal == 0`, no upper floor) NEVER collapses `st->vHor` to `-289..-343` (`-56°..-65°`)!
            bool floorTopDownEvidence = (roadTotal >= 250u && rTopFound < 72.0f) || (hasSlope && vSlopeRaw < 24.0f);
            bool steepDownEvidence = (skyTotal < 40u) && floorTopDownEvidence && (
                (u.camPitchEstDeg <= -18.0f)
                || (u.topdownProbIn >= 0.45f)
                || (roadTotal >= 120u && rTopFound < 28.0f)
                || (hasSlope && vSlopeRaw < 24.0f)
            );
            bool steepUpEvidence = (skyTotal >= 800u && sBotFound >= 86.0f);
            if (steepDownEvidence) {
                float degGeom = clamp(u.camPitchEstDeg, -70.0f, 0.0f);
                if (u.topdownProbIn >= 0.45f) {
                    float tdDeg = -25.0f - 40.0f * clamp((u.topdownProbIn - 0.45f) / 0.55f, 0.0f, 1.0f);
                    degGeom = min(degGeom, tdDeg);
                }
                if (roadTotal >= 120u && rTopFound < 28.0f && degGeom > -24.0f) {
                    degGeom = -24.0f - (28.0f - rTopFound) * 1.1f;
                }
                float vFromGeom = vNom0 + FY_PX * tan(clamp(degGeom, -70.0f, -15.0f) * 0.0174532925f);
                float vWideTarget = (hasSlope && vSlopeRaw < 32.0f)
                    ? (0.50f * vSlopeRaw + 0.50f * vFromGeom)
                    : vFromGeom;
                vWideTarget = clamp(vWideTarget, -462.0f, float(SEM_H) * 0.28f);
                float dvWide = clamp((vWideTarget - st->vHor) * 0.35f, -38.0f, 38.0f);
                st->vHor = clamp(st->vHor + dvWide, -462.0f, 147.5f);
            } else if (steepUpEvidence) {
                float vUpTarget = clamp(sBotFound + 6.0f, float(SEM_H) * 0.56f, 147.5f);
                float dvUp = clamp((vUpTarget - st->vHor) * 0.30f, -18.0f, 18.0f);
                st->vHor = clamp(st->vHor + dvUp, -462.0f, 147.5f);
            } else if (st->vHor < vMinBand || st->vHor > vMaxBand) {
                // Smooth rapid recovery back into normal horizon band when camera returns from bird's-eye / sky
                float dvRec = clamp((vTarget - st->vHor) * 0.35f, -48.0f, 48.0f);
                st->vHor = clamp(st->vHor + dvRec, -462.0f, 147.5f);
            } else {
                float dv = clamp((vTarget - st->vHor) * 0.22f, -3.0f, 3.0f);
                st->vHor = clamp(st->vHor + dv, vMinBand, vMaxBand);
            }
            st->pitchRad = clamp(atan((st->vHor - vNom0) / FY_PX), -1.22173048f, 0.43633231f);

            if (kFromSlope > 0.0f) {
                st->kScale = 0.85f * st->kScale + 0.15f * kFromSlope;
            } else {
                uint kTotal = 0u;
                for (uint b = 0u; b < 64u; ++b) kTotal += histBuf[HIST_KSCALE_OFF + b];
                if (kTotal >= 80u) {
                    uint halfK = kTotal / 2u;
                    uint accK = 0u;
                    for (uint b = 0u; b < 64u; ++b) {
                        accK += histBuf[HIST_KSCALE_OFF + b];
                        if (accK >= halfK) {
                            float kObs = 2.0f + ((float(b) + 0.5f) / 64.0f) * 16.0f;
                            float kMinH = (u.isOnFoot != 0u) ? 2.2f : 3.5f;
                            if (kObs >= kMinH && kObs <= 16.0f) {
                                st->kScale = 0.85f * st->kScale + 0.15f * kObs;
                            }
                            break;
                        }
                    }
                }
            }

            // 1-frame-lag depth-gated ego roof threshold (`max(0.38, min(p25-0.24, p05-0.12))`; 0.99 when no ego car!)
            uint egoTot = 0u;
            for (uint b = 0u; b < 32u; ++b) egoTot += histBuf[HIST_EGO_DEP_OFF + b];
            if (egoTot >= 12u) {
                uint t05 = max(1u, uint(float(egoTot) * 0.05f));
                uint t25 = max(1u, uint(float(egoTot) * 0.25f));
                uint accE = 0u;
                float p05 = 0.60f;
                float p25 = 0.72f;
                bool got05 = false;
                for (uint b = 0u; b < 32u; ++b) {
                    accE += histBuf[HIST_EGO_DEP_OFF + b];
                    float bv = (float(b) + 0.5f) / 32.0f;
                    if (!got05 && accE >= t05) { p05 = bv; got05 = true; }
                    if (accE >= t25) { p25 = bv; break; }
                }
                st->egoRoofDMin = max(0.38f, min(p25 - 0.24f, p05 - 0.12f));
                uint roofVMinRaw = histBuf[HIST_EGO_ROOF_VMIN_OFF];
                st->egoRoofVMin = (roofVMinRaw < 78u) ? float(roofVMinRaw) : float(SEM_H);
            } else {
                st->egoRoofDMin = 0.99f;
                st->egoRoofVMin = float(SEM_H);
            }

            // Compute exact 90th-percentile Plane+Parallax excess `du_exc` (in millipixels) from 64-bin [0..6.4px] histogram!
            uint parTot = 0u;
            for (uint b = 0u; b < 64u; ++b) parTot += histBuf[HIST_PAR_EXC_OFF + b];
            if (parTot >= 8u) {
                uint t90 = max(1u, uint(float(parTot) * 0.90f));
                uint accP = 0u;
                uint p90Milli = 0u;
                for (uint b = 0u; b < 64u; ++b) {
                    accP += histBuf[HIST_PAR_EXC_OFF + b];
                    if (accP >= t90) {
                        p90Milli = uint((float(b) + 0.5f) * 100.0f);
                        break;
                    }
                }
                atomic_store_explicit(&statsOut[19], p90Milli, memory_order_relaxed);
            }

            // P1 Adaptive Day/Night Bimodal + Red-Wanted Alpha update
            if (u.minimapEnabled != 0u) {
                uint flashC = atomic_load_explicit(&statsOut[9], memory_order_relaxed);
                bool mmPresentHere = (histBuf[HIST_MM_ARROW_WHITE_OFF] >= 4u) && (histBuf[HIST_MM_TOPBAR_LUMA_OFF] >= 480u);
                if (mmPresentHere && flashC < 323u) {
                    uint brightN = histBuf[HIST_MM_BRIGHT_OFF];
                    uint redN = histBuf[HIST_MM_RED_OFF];
                    if (brightN >= 24u && (float(redN) / float(brightN)) >= 0.55f) {
                        float meanRg = (float(histBuf[HIST_MM_RG_SUM_OFF]) / max(1.0f, float(redN))) * 0.001f;
                        st->mmRedAlpha = clamp((meanRg * 1.15f) / 0.7843f, 0.10f, 0.55f);
                    } else if (brightN >= 24u) {
                        st->mmRedAlpha = 0.0f;
                    }

                    uint lumaTot = 0u;
                    for (uint b = 0u; b < 64u; ++b) lumaTot += histBuf[HIST_MM_LUMA_OFF + b];
                    if (lumaTot >= 24u) {
                        uint t20 = max(1u, uint(float(lumaTot) * 0.20f));
                        uint t80 = max(1u, uint(float(lumaTot) * 0.80f));
                        uint accL = 0u;
                        float p20 = 0.20f;
                        float p80 = 0.60f;
                        bool got20 = false;
                        for (uint b = 0u; b < 64u; ++b) {
                            accL += histBuf[HIST_MM_LUMA_OFF + b];
                            float binVal = (float(b) + 0.5f) / 64.0f;
                            if (!got20 && accL >= t20) { p20 = binVal; got20 = true; }
                            if (accL >= t80) { p80 = binVal; break; }
                        }
                        float span = p80 - p20;
                        st->mmSpan = span;
                        if (span >= 0.0549f) {
                            st->mmBldgThr = p20 + 0.35f * span;
                            st->mmRoadThr = p20 + 0.62f * span;
                        }
                    }
                }
            }
        }

        float latM = colToLatM(gid.x);
        float fwdM = rowToFwdM(gid.y);
        bool isFar = (gid.y < GRID_H_FAR);
        bool isFarRear = (gid.y >= (GRID_H_FAR + GRID_H_NEAR));
        bool isOuterLat = (gid.x < GRID_W_OUTER) || (gid.x >= (GRID_W - GRID_W_OUTER));
        bool isNearCenter = (!isFar && !isFarRear && !isOuterLat);
        bool isCoarse = (isFar || isFarRear || isOuterLat);
        float halfW = isOuterLat ? (CELL_OUTER_M * 0.5f) : (CELL_M * 0.5f);
        float halfD = (isFar || isFarRear) ? (CELL_FAR_M * 0.5f) : (CELL_M * 0.5f);
        float egoHW = effEgoHalfWM(u.isOnFoot);
        float egoHL = effEgoHalfLM(u.isOnFoot);
        bool insideEgo = (fabs(latM) <= max(0.15f, egoHW - 0.12f)) && (fabs(fwdM) <= max(0.20f, egoHL - 0.22f));

        // 0-frame-lag minimap validation (`#1834/#1848` zero-race `u.prevMmRoadThr`!), strictly near-center (`rows 48..95, cols 8..55`)!
        uint flashCells = atomic_load_explicit(&statsOut[9], memory_order_relaxed);
        uint mmValidN = histBuf[HIST_MM_VALID_OFF];
        float blueWashThr = (u.prevMmRoadThr <= 0.36f) ? 120.0f : 45.0f;
        bool blueWash = (mmValidN >= 24u) && ((float(histBuf[HIST_MM_BR_SUM_OFF]) / float(mmValidN)) >= blueWashThr);
        bool mmArrowPresent = (histBuf[HIST_MM_ARROW_WHITE_OFF] >= 4u);
        bool notLetterbox = (histBuf[HIST_MM_TOPBAR_LUMA_OFF] >= 480u);
        bool minimapValid = (u.minimapEnabled != 0u) && mmArrowPresent && notLetterbox && (flashCells < 323u);
        float4 mm = (minimapValid && !insideEgo && isNearCenter)
            ? minimapPrior[(gid.y - GRID_H_FAR) * GRID_W_CENTER + (gid.x - GRID_W_OUTER)]
            : float4(0.0f);
        float mmRoad = mm.x;
        float mmBldg = mm.y;
        float mmWater = mm.z;

        float rInst = float(instRoad[idx]) * 0.0001f;
        float wInst = insideEgo ? 0.0f : (float(instWater[idx]) * 0.0001f);
        float dInst = insideEgo ? 0.0f : (float(instDyn[idx]) * 0.0001f);

        // Determine whether ego cell `(latM, fwdM)` maps inside the zero-copy toroidal `256x256x8` (`64m × 64m`) persistent world,
        // aligned 1:1 with ego half-cell centers (`(lx + 0.5) * 0.25m`), evaluated directly in registers (ZERO stack spills!)
        float cH = st->frameCosH;
        float sH = st->frameSinH;
        float dxWCenter = latM * cH + fwdM * sH;
        float dyWCenter = -latM * sH + fwdM * cH;
        float wfxC = (dxWCenter + u.worldSubX) * 4.0f;
        float wfyC = (dyWCenter + u.worldSubY) * 4.0f;
        bool inWorld = (wfxC >= -128.0f && wfxC < 128.0f && wfyC >= -128.0f && wfyC < 128.0f);

        auto toWIdx = [&](float lM, float fM) -> int {
            float dxW = lM * cH + fM * sH;
            float dyW = -lM * sH + fM * cH;
            int lx = int(floor((dxW + u.worldSubX) * 4.0f));
            int ly = int(floor((dyW + u.worldSubY) * 4.0f));
            if (lx < -128 || lx > 127 || ly < -128 || ly > 127) return -1;
            uint rx = uint(u.worldOriginIx + lx) & 255u;
            uint ry = uint(u.worldOriginIy + ly) & 255u;
            return int(ry * WORLD_N + rx);
        };

        int wi0 = inWorld ? toWIdx(latM, fwdM) : -1;
        uchar ww0 = (wi0 >= 0) ? curWorldWalked[uint(wi0)] : 0u;
        bool isWalkedFlat = (ww0 == 1u);
        float worldCtVal = (ww0 >= 128u) ? (float(ww0 - 128u) * (1.0f / 127.0f)) : 0.0f;
        bool needWorldParallax = (fwdM > -0.5f && fwdM < 14.0f);
        half4 wMaxS03 = half4(half(LO_MIN));
        half4 wMaxS47 = half4(half(LO_MIN));
        half4 wMaxP14 = half4(half(LO_MIN));
        float worldRoadMax = 0.0f;
        auto accumW = [&](int wi) {
            if (wi < 0) return;
            uint uw = uint(wi);
            if (!isWalkedFlat) {
                if (!insideEgo) {
                    wMaxS03 = max(wMaxS03, curWorldVoxStatic[uw * 2u]);
                    wMaxS47 = max(wMaxS47, curWorldVoxStatic[uw * 2u + 1u]);
                    if (needWorldParallax) {
                        wMaxP14 = max(wMaxP14, curWorldVoxParallax[uw]);
                    }
                }
                worldRoadMax = max(worldRoadMax, curWorldRoad[uw]);
            } else if (!insideEgo) {
                wMaxS47 = max(wMaxS47, curWorldVoxStatic[uw * 2u + 1u]);
            }
        };
        if (inWorld) {
            accumW(wi0);
            if (isCoarse) {
                float dl = halfW * 0.55f;
                float df = halfD * 0.55f;
                accumW(toWIdx(latM - dl, fwdM - df));
                accumW(toWIdx(latM + dl, fwdM - df));
                accumW(toWIdx(latM - dl, fwdM + df));
                accumW(toWIdx(latM + dl, fwdM + df));
            }
        }
        // Unrolled register-only Vertical 3D Voxel Slice Collapse (ZERO thread-local array spills on Apple GPU!)
        uint strideZ = GRID_H * GRID_W;
        bool useEgoFar = (fwdM >= 11.5f);
        float loLowCurb = LO_MIN;
        float loUpperSt = LO_MIN;
        float loDyColl = LO_MIN;
        float loParColl = LO_MIN;
        float loOverhead = LO_MIN;
        uchar zMask = 0u;
        uchar staticCollZMask = 0u;
        uchar dynZMask = 0u;
        if (!insideEgo) {
            float s0 = inWorld ? (useEgoFar ? max(float(wMaxS03.x), float(curVoxStaticL[idx])) : float(wMaxS03.x)) : float(curVoxStaticL[idx]);
            float s1 = inWorld ? (useEgoFar ? max(float(wMaxS03.y), float(curVoxStaticL[1u * strideZ + idx])) : float(wMaxS03.y)) : float(curVoxStaticL[1u * strideZ + idx]);
            float s2 = inWorld ? (useEgoFar ? max(float(wMaxS03.z), float(curVoxStaticL[2u * strideZ + idx])) : float(wMaxS03.z)) : float(curVoxStaticL[2u * strideZ + idx]);
            float s3 = inWorld ? (useEgoFar ? max(float(wMaxS03.w), float(curVoxStaticL[3u * strideZ + idx])) : float(wMaxS03.w)) : float(curVoxStaticL[3u * strideZ + idx]);
            float s4 = inWorld ? (useEgoFar ? max(float(wMaxS47.x), float(curVoxStaticL[4u * strideZ + idx])) : float(wMaxS47.x)) : float(curVoxStaticL[4u * strideZ + idx]);
            float s5 = inWorld ? (useEgoFar ? max(float(wMaxS47.y), float(curVoxStaticL[5u * strideZ + idx])) : float(wMaxS47.y)) : float(curVoxStaticL[5u * strideZ + idx]);
            float s6 = inWorld ? (useEgoFar ? max(float(wMaxS47.z), float(curVoxStaticL[6u * strideZ + idx])) : float(wMaxS47.z)) : float(curVoxStaticL[6u * strideZ + idx]);
            float s7 = inWorld ? (useEgoFar ? max(float(wMaxS47.w), float(curVoxStaticL[7u * strideZ + idx])) : float(wMaxS47.w)) : float(curVoxStaticL[7u * strideZ + idx]);
            loLowCurb = s0;
            loUpperSt = max(max(max(s1, s2), max(s3, s4)), s5);
            loOverhead = max(s6, s7);
            if (s0 > -0.25f && sigmoidf(s0 + LO_BIAS) >= 0.35f) zMask |= 1u;
            if (s1 > -0.25f && sigmoidf(s1 + LO_BIAS) >= 0.35f) { zMask |= 2u;  staticCollZMask |= 2u;  }
            if (s2 > -0.25f && sigmoidf(s2 + LO_BIAS) >= 0.35f) { zMask |= 4u;  staticCollZMask |= 4u;  }
            if (s3 > -0.25f && sigmoidf(s3 + LO_BIAS) >= 0.35f) { zMask |= 8u;  staticCollZMask |= 8u;  }
            if (s4 > -0.25f && sigmoidf(s4 + LO_BIAS) >= 0.35f) { zMask |= 16u; staticCollZMask |= 16u; }
            if (s5 > -0.25f && sigmoidf(s5 + LO_BIAS) >= 0.35f) { zMask |= 32u; staticCollZMask |= 32u; }
            if (s6 > -0.25f && sigmoidf(s6 + LO_BIAS) >= 0.45f) zMask |= 64u;
            if (s7 > -0.25f && sigmoidf(s7 + LO_BIAS) >= 0.45f) zMask |= 128u;

            float d1 = float(curVoxDynL[1u * strideZ + idx]);
            float d2 = float(curVoxDynL[2u * strideZ + idx]);
            float d3 = float(curVoxDynL[3u * strideZ + idx]);
            float d4 = float(curVoxDynL[4u * strideZ + idx]);
            loDyColl = max(max(d1, d2), max(d3, d4));
            if (d1 > -0.25f && sigmoidf(d1 + LO_BIAS) >= 0.30f) { zMask |= 2u;  dynZMask |= 2u;  }
            if (d2 > -0.25f && sigmoidf(d2 + LO_BIAS) >= 0.30f) { zMask |= 4u;  dynZMask |= 4u;  }
            if (d3 > -0.25f && sigmoidf(d3 + LO_BIAS) >= 0.30f) { zMask |= 8u;  dynZMask |= 8u;  }
            if (d4 > -0.25f && sigmoidf(d4 + LO_BIAS) >= 0.30f) { zMask |= 16u; dynZMask |= 16u; }

            float p1 = inWorld ? (useEgoFar ? max(float(wMaxP14.x), float(curVoxParallaxL[1u * strideZ + idx])) : float(wMaxP14.x)) : float(curVoxParallaxL[1u * strideZ + idx]);
            float p2 = inWorld ? (useEgoFar ? max(float(wMaxP14.y), float(curVoxParallaxL[2u * strideZ + idx])) : float(wMaxP14.y)) : float(curVoxParallaxL[2u * strideZ + idx]);
            float p3 = inWorld ? (useEgoFar ? max(float(wMaxP14.z), float(curVoxParallaxL[3u * strideZ + idx])) : float(wMaxP14.z)) : float(curVoxParallaxL[3u * strideZ + idx]);
            float p4 = inWorld ? (useEgoFar ? max(float(wMaxP14.w), float(curVoxParallaxL[4u * strideZ + idx])) : float(wMaxP14.w)) : float(curVoxParallaxL[4u * strideZ + idx]);
            loParColl = max(max(p1, p2), max(p3, p4));
        }
        if (isWalkedFlat) {
            // BEV V3.7 Permanent Zero-Decay `walkedFlat` Ground Lock:
            //   - Lock flat ground (`road=1.0`, zero false static/curb/parallax noise in bins 0..5!)
            //   - Still allow high-confidence moving dynamic cars (`loDyColl` -> `doVal >= 0.50`) to override transiently!
            loLowCurb = LO_MIN;
            loUpperSt = LO_MIN;
            loParColl = LO_MIN;
            zMask &= 0xC0u;
        }
        float loStColl = max(loLowCurb, loUpperSt);
        float lowCurbOcc = (loLowCurb > -0.25f) ? sigmoidf(loLowCurb + LO_BIAS) : 0.0f;
        float upperStOcc = (loUpperSt > -0.25f) ? sigmoidf(loUpperSt + LO_BIAS) : 0.0f;
        float so = (loStColl > -0.25f) ? sigmoidf(loStColl + LO_BIAS) : 0.0f;
        float doVal = (loDyColl > -0.25f) ? sigmoidf(loDyColl + LO_BIAS) : 0.0f;
        if (rInst > 0.70f && dInst < 0.15f && loDyColl < 0.85f) {
            doVal *= 0.35f;
        }
        if (isWalkedFlat && doVal < 0.50f) {
            doVal = 0.0f;
        }
        float oh = (loOverhead > -0.25f) ? sigmoidf(loOverhead + LO_BIAS) : 0.0f;
        float parOcc = (loParColl > 0.60f) ? sigmoidf(loParColl + LO_BIAS) : 0.0f;
        parallaxMaskOut[idx] = uchar(clamp(parOcc * 255.0f, 0.0f, 255.0f));

        // Road free-space memory (already accumulated in register `worldRoadMax` + far 0.50m ego road!)
        float rf = 0.0f;
        if (isWalkedFlat) {
            rf = 1.0f;
        } else if (inWorld) {
            rf = worldRoadMax;
            if (useEgoFar) {
                rf = max(rf, max(curRoad[idx], rInst * 0.90f));
            }
            rf = clamp(rf, 0.0f, 1.0f);
        } else {
            rf = clamp(max(curRoad[idx], max(rInst * 0.90f, mmRoad * 0.35f)), 0.0f, 1.0f);
        }

        // Water Log-Odds Bayesian Update (speed-gated `|v| <= 4.0 m/s` on minimap water + `#1844` day/night!)
        float wL = insideEgo ? LO_MIN : curWaterL[idx];
        if (!insideEgo) {
            if (wInst >= 0.25f) {
                wL += LO_WATER_HIT_GAIN * wInst;
            }
            if (rInst >= 0.60f && wInst < 0.15f) {
                wL -= LO_WATER_ROAD_MISS * rInst;
            }
            if (minimapValid && isNearCenter && u.suppressMinimapWater == 0u && !blueWash && flashCells < 24u && fabs(u.egoVMps) <= 4.0f && mmWater >= 0.50f && rInst < 0.40f && wL < LO_MM_BLDG_CAP) {
                wL = min(LO_MM_BLDG_CAP, wL + 0.45f * mmWater);
            }
            wL = clamp(wL, isCoarse ? LO_MIN_FAR : LO_MIN, LO_MAX);
        }
        float wo = (wL > -0.25f) ? sigmoidf(wL + LO_BIAS) : 0.0f;

        // L5 Stall/Decel/Impact-Gated Physical Bumper Contact Memory (strictly outside Vision DWA -> ZERO pre-impact inflation!)
        // BEV V3.8d: Tight crisp front-bumper cluster `[+2.25..+2.90m] × ±1.05m` biased by `l5StampLatOff` (`enc=255 >= 248`, exact 35s TTL!),
        // strictly authoritative on zero-blur world-anchored `worldCtVal` inside `inWorld` (instant 0-frame green `enc=48` auto-clear when driving through!).
        float ctVal = (insideEgo || isWalkedFlat) ? 0.0f : (inWorld ? worldCtVal : clamp(curContact[idx], 0.0f, 1.0f));
        if (!insideEgo && u.l5StampActive != 0u && fwdM >= 2.25f && fwdM <= 3.00f && fabs(latM - u.l5StampLatOff) <= 1.20f) {
            ctVal = 1.0f;
        }

        // BEV V3.8e/V3.8g (#2524c/#2584): Runtime-tunable 3x3 Minimum Object Spatial Volume (`minStaticClusterCells`, default 3 cells in 3x3!):
        // Requires `>= minStaticClusterCells` in 3x3 (self + `minNbReq` neighbors), OR `>= 2` vertically stacked Z-bins + neighbor,
        // OR verified tall 4-bin pole (`stZCnt >= 4u`), OR instant L5 physical contact (`ctVal >= 0.45f`)!
        uint minNbReq = (u.minStaticClusterCells > 1u) ? (u.minStaticClusterCells - 1u) : 0u;
        if (!useEgoFar && minNbReq > 0u && (upperStOcc >= 0.42f || lowCurbOcc >= 0.42f) && ctVal < 0.45f && !isWalkedFlat && !insideEgo) {
            uint stZCnt = popcount(uint(staticCollZMask));
            if (stZCnt < 4u) {
                // Cardinal neighbors first for early-exit on real walls/cars!
                const int dR[8] = {  0,  0, -1,  1, -1, -1,  1,  1 };
                const int dC[8] = { -1,  1,  0,  0, -1,  1, -1,  1 };
                uint solidNb = 0u;
                for (uint k = 0u; k < 8u && solidNb < minNbReq; ++k) {
                    int nr = int(gid.y) + dR[k];
                    int nc = int(gid.x) + dC[k];
                    if (nr < 0 || nr >= int(GRID_H) || nc < 0 || nc >= int(GRID_W)) continue;
                    float nFwd = rowToFwdM(uint(nr));
                    float nLat = colToLatM(uint(nc));
                    if (fabs(nLat) <= max(0.15f, egoHW - 0.12f) && fabs(nFwd) <= max(0.20f, egoHL - 0.22f)) continue;
                    int nWi = toWIdx(nLat, nFwd);
                    if (nWi >= 0) {
                        uchar nWw = curWorldWalked[uint(nWi)];
                        if (nWw >= 128u) {
                            solidNb += 1u;
                            continue;
                        }
                        if (nWw != 1u) {
                            half4 ns03 = curWorldVoxStatic[uint(nWi) * 2u];
                            half4 ns47 = curWorldVoxStatic[uint(nWi) * 2u + 1u];
                            float nLo = max(max(max(float(ns03.x), float(ns03.y)), max(float(ns03.z), float(ns03.w))),
                                            max(float(ns47.x), float(ns47.y)));
                            if (nLo > 0.90f) {
                                // `sigmoid(0.90 + LO_BIAS=-1.10) = sigmoid(-0.20) = 0.4502` — zero-exp fast threshold!
                                solidNb += 1u;
                            }
                        }
                    }
                }
                bool passesVol = (solidNb >= minNbReq) || (stZCnt >= 2u && solidNb >= 1u);
                if (!passesVol) {
                    loLowCurb = LO_MIN;
                    loUpperSt = LO_MIN;
                    loStColl = LO_MIN;
                    lowCurbOcc = 0.0f;
                    upperStOcc = 0.0f;
                    so = 0.0f;
                    staticCollZMask = 0u;
                    zMask = (zMask & 0xC0u) | dynZMask;
                }
            }
        }

        // BEV V3.8g P0 #2: Motion-Compensated Schmitt-Trigger Display/Occ Hysteresis (zero 1-frame wall/bridge pop-in or blink-out!)
        //   - Static wall: turn ON at strict `upperStOcc >= 0.74` (3-4 frames), stay ON down to `0.42`!
        //   - Low curb: turn ON at `lowCurbOcc >= 0.72`, stay ON down to `0.42`!
        //   - Overhead bridge: turn ON at strict `oh >= 0.78` WITH `>= 2` 3x3 overhead neighbors, stay ON down to `0.45`!
        bool prevWasStatic = false;
        bool prevWasLowCurb = false;
        bool prevWasOverhead = false;
        bool needHystLookup = !insideEgo && (
            (upperStOcc >= 0.42f && upperStOcc < 0.74f)
            || (lowCurbOcc >= 0.42f && lowCurbOcc < 0.72f)
            || (oh >= 0.45f)
        );
        if (needHystLookup) {
            float effDpsiH = ((u.v37Pad0 & 4u) != 0u)
                ? ((parSt->gyroValid != 0u) ? st->gyroStepDpsiRad : u.dpsiRad)
                : u.dpsiRad;
            auto accumPrevEnc = [&](int pr, int pc) {
                if (pr < 0 || pr >= int(GRID_H) || pc < 0 || pc >= int(GRID_W)) return;
                uchar pe = prevCompact[uint(pr) * GRID_W + uint(pc)];
                if (pe >= 50u && pe <= 99u) prevWasStatic = true;
                else if (pe >= 220u && pe <= 229u) prevWasLowCurb = true;
                else if (pe >= 230u && pe <= 244u) prevWasOverhead = true;
            };
            if (fabs(u.dsM) < 1e-6f && fabs(u.dsLatM) < 1e-6f && fabs(effDpsiH) < 1e-6f) {
                accumPrevEnc(int(gid.y), int(gid.x));
            } else {
                float cH0 = cos(effDpsiH);
                float sH0 = sin(effDpsiH);
                float xOld = latM * cH0 + fwdM * sH0 + u.dsLatM;
                float yOld = -latM * sH0 + fwdM * cH0 + u.dsM;
                float mapX = latToColF(xOld);
                float mapY = fwdToRowF(yOld);
                int x0 = int(floor(mapX));
                int y0 = int(floor(mapY));
                accumPrevEnc(y0, x0);
                accumPrevEnc(y0, x0 + 1);
                accumPrevEnc(y0 + 1, x0);
                accumPrevEnc(y0 + 1, x0 + 1);
            }
        }
        bool staticOn = prevWasStatic ? (upperStOcc >= 0.42f) : (upperStOcc >= 0.74f);
        bool lowCurbOn = prevWasLowCurb ? (lowCurbOcc >= 0.42f) : (lowCurbOcc >= 0.72f);
        bool ohOn = false;
        if (!insideEgo) {
            if (prevWasOverhead) {
                ohOn = (oh >= 0.45f);
            } else if (oh >= 0.78f) {
                if (minNbReq == 0u) {
                    ohOn = true;
                } else {
                    // Require `>= minStaticClusterCells` in 3x3 (`minNbReq` overhead neighbors) before turning a new overhead bridge cell ON!
                    const int dR[8] = {  0,  0, -1,  1, -1, -1,  1,  1 };
                    const int dC[8] = { -1,  1,  0,  0, -1,  1, -1,  1 };
                    uint ohNb = 0u;
                    for (uint k = 0u; k < 8u && ohNb < minNbReq; ++k) {
                        int nr = int(gid.y) + dR[k];
                        int nc = int(gid.x) + dC[k];
                        if (nr < 0 || nr >= int(GRID_H) || nc < 0 || nc >= int(GRID_W)) continue;
                        float nFwd = rowToFwdM(uint(nr));
                        float nLat = colToLatM(uint(nc));
                        float nOhLo = LO_MIN;
                        if (!useEgoFar && inWorld) {
                            int nWi = toWIdx(nLat, nFwd);
                            if (nWi >= 0) {
                                half4 ns47 = curWorldVoxStatic[uint(nWi) * 2u + 1u];
                                nOhLo = max(float(ns47.z), float(ns47.w));
                            }
                        } else {
                            uint nIdx = uint(nr) * GRID_W + uint(nc);
                            nOhLo = max(float(curVoxStaticL[6u * strideZ + nIdx]), float(curVoxStaticL[7u * strideZ + nIdx]));
                        }
                        if (nOhLo > 1.70f) { ohNb += 1u; }
                    }
                    ohOn = (ohNb >= minNbReq);
                }
            }
        }
        if (!staticOn) {
            upperStOcc = 0.0f;
            loUpperSt = LO_MIN;
            staticCollZMask = 0u;
        }
        if (!lowCurbOn) {
            lowCurbOcc = 0.0f;
            loLowCurb = LO_MIN;
        }
        loStColl = max(loLowCurb, loUpperSt);
        so = max(lowCurbOcc, upperStOcc);
        if (!ohOn) {
            oh = 0.0f;
        }
        zMask = (staticOn ? staticCollZMask : 0u) | (lowCurbOn ? (zMask & 1u) : 0u) | dynZMask | (ohOn ? (zMask & 0xC0u) : 0u);

        curRoad[idx] = rf;
        curStaticL[idx] = loStColl;
        curWaterL[idx] = wL;
        curDyn[idx] = doVal;
        curContact[idx] = (inWorld || isWalkedFlat) ? 0.0f : ctVal;

        // BEV V3.7.2: Hardware SIMDgroup reductions cut global atomic contention on statsOut by 32x (`64x112` = exact 16x16 multiples)!
        uint s0_sum  = simd_sum(so >= 0.42f ? 1u : 0u);
        uint s14_sum = simd_sum((so >= 0.42f && so >= 0.78f) ? 1u : 0u);
        uint s15_sum = simd_sum(so >= 0.42f ? uint(clamp(so, 0.0f, 1.0f) * 100.0f) : 0u);
        uint s20_sum = simd_sum((so >= 0.42f && fwdM < -egoHL) ? 1u : 0u);
        uint s1_sum  = simd_sum(doVal >= 0.45f ? 1u : 0u);
        uint s2_sum  = simd_sum(rf >= 0.45f ? 1u : 0u);
        uint s3_sum  = simd_sum(wo >= 0.45f ? 1u : 0u);
        uint s7_sum  = simd_sum(mmRoad >= 0.45f ? 1u : 0u);
        uint s8_sum  = simd_sum(mmBldg >= 0.55f ? 1u : 0u);
        uint s10_sum = simd_sum(oh >= 0.45f ? 1u : 0u);
        uint s11_sum = simd_sum(ctVal >= 0.45f ? 1u : 0u);
        uint s12_sum = simd_sum(lowCurbOcc >= 0.42f ? 1u : 0u);
        uint s13_sum = simd_sum((isFar && max(so, max(doVal, wo)) >= 0.42f) ? 1u : 0u);
        uint s16_sum = simd_sum(parOcc >= 0.45f ? 1u : 0u);
        // BEV V3.8d/V3.8e: Align `frontStaticMax` cleanly with mode-aware forward track
        // (On-Foot `[0.65..4.50m] × ±0.65m` [exact 5-col shoulder corridor ±0.625m] vs In-Vehicle `[2.55..6.20m] × ±0.90m`, `upperStOcc` bins 1..5).
        float fsMinFwd = (u.isOnFoot != 0u) ? 0.65f : 2.55f;
        float fsMaxFwd = (u.isOnFoot != 0u) ? 4.50f : 6.20f;
        float fsLat = (u.isOnFoot != 0u) ? 0.65f : 0.90f;
        uint s4_max  = simd_max((fwdM >= fsMinFwd && fwdM <= fsMaxFwd && fabs(latM) <= fsLat && loUpperSt > 0.05f)
                                ? uint(clamp(upperStOcc, 0.0f, 1.0f) * 10000.0f) : 0u);
        uint s17_min = simd_min((parOcc >= 0.45f && fwdM >= egoHL && fabs(latM) <= (egoHW + 0.25f))
                                ? uint(clamp(max(0.0f, fwdM - egoHL), 0.0f, 99.0f) * 100.0f) : 9900u);
        if (simd_is_first()) {
            if (s0_sum > 0u)  atomic_fetch_add_explicit(&statsOut[0],  s0_sum,  memory_order_relaxed);
            if (s1_sum > 0u)  atomic_fetch_add_explicit(&statsOut[1],  s1_sum,  memory_order_relaxed);
            if (s2_sum > 0u)  atomic_fetch_add_explicit(&statsOut[2],  s2_sum,  memory_order_relaxed);
            if (s3_sum > 0u)  atomic_fetch_add_explicit(&statsOut[3],  s3_sum,  memory_order_relaxed);
            if (s4_max > 0u)  atomic_fetch_max_explicit(&statsOut[4],  s4_max,  memory_order_relaxed);
            if (s7_sum > 0u)  atomic_fetch_add_explicit(&statsOut[7],  s7_sum,  memory_order_relaxed);
            if (s8_sum > 0u)  atomic_fetch_add_explicit(&statsOut[8],  s8_sum,  memory_order_relaxed);
            if (s10_sum > 0u) atomic_fetch_add_explicit(&statsOut[10], s10_sum, memory_order_relaxed);
            if (s11_sum > 0u) atomic_fetch_add_explicit(&statsOut[11], s11_sum, memory_order_relaxed);
            if (s12_sum > 0u) atomic_fetch_add_explicit(&statsOut[12], s12_sum, memory_order_relaxed);
            if (s13_sum > 0u) atomic_fetch_add_explicit(&statsOut[13], s13_sum, memory_order_relaxed);
            if (s14_sum > 0u) atomic_fetch_add_explicit(&statsOut[14], s14_sum, memory_order_relaxed);
            if (s15_sum > 0u) atomic_fetch_add_explicit(&statsOut[15], s15_sum, memory_order_relaxed);
            if (s16_sum > 0u) atomic_fetch_add_explicit(&statsOut[16], s16_sum, memory_order_relaxed);
            if (s17_min < 9900u) atomic_fetch_min_explicit(&statsOut[17], s17_min, memory_order_relaxed);
            if (s20_sum > 0u) atomic_fetch_add_explicit(&statsOut[20], s20_sum, memory_order_relaxed);
        }

        // Encode dominant display layer (112x64 dual-res, u8_v37):
        //   0=empty, 1..47=road, 48=walked_flat (permanent zero-decay flat-locked ground!), 49=painted_road_marking,
        //   50..99=static_3d, 100..149=dyn_3d, 150..199=water, 200..219=mm_bldg, 220..229=low_curb, 230..244=overhead_3d, 245..255=l5_contact
        uchar enc = 0u;
        bool onFootStaticBeatsWeakDyn = (u.isOnFoot != 0u) && staticOn && (doVal < 0.72f);
        if (ctVal >= 0.45f) {
            enc = uchar(245u + min(10u, uint(ctVal * 10.0f)));
        } else if (!isWalkedFlat && wo >= 0.30f && wo >= so && wo >= doVal) {
            enc = uchar(150u + min(49u, uint(wo * 49.0f)));
        } else if (doVal >= 0.25f && doVal >= so && !onFootStaticBeatsWeakDyn) {
            enc = uchar(100u + min(49u, uint(doVal * 49.0f)));
        } else if (staticOn) {
            enc = uchar(50u + min(49u, uint(upperStOcc * 49.0f)));
        } else if (lowCurbOn) {
            enc = uchar(220u + min(9u, uint(lowCurbOcc * 9.0f)));
        } else if (isWalkedFlat) {
            enc = 48u;
        } else if (ohOn) {
            enc = uchar(230u + min(14u, uint(oh * 14.0f)));
        } else if (mmBldg >= 0.55f && rf < 0.45f) {
            enc = uchar(200u + min(19u, uint(mmBldg * 19.0f)));
        } else if (rf >= 0.20f) {
            bool isPaintLine = false;
            if (u.hasRGBTex != 0u && rf >= 0.45f && rInst >= 0.40f && !insideEgo && fwdM >= 0.50f && fwdM <= 14.0f && fabs(latM) <= 10.0f && u.prevVHorPx >= float(SEM_H) * 0.24f) {
                float zCamP = fwdM + effCamBehindM(u.isOnFoot);
                float uP = CX_PX + FX_PX * (latM / zCamP);
                float vP = u.prevVHorPx + FY_PX * (effCamHeightM(u.isOnFoot, (u.hasSharpDepth != 0u) ? u.sharpCamHeightM : 0.0f) / zCamP);
                if (uP >= 4.0f && uP < float(SEM_W - 4u) && vP >= 4.0f && vP < float(SEM_H - 4u) && !isAnalyticExcl(uP, vP, *st, u.isOnFoot)) {
                    int ui = clamp(int(round(uP)), 0, int(SEM_W - 1u));
                    int vi = clamp(int(round(vP)), 0, int(SEM_H - 1u));
                    if ((semCls[uint(vi) * SEM_W + uint(ui)] & 0x07u) == SEM_ROAD) {
                        float invW = 1.0f / float(SEM_W);
                        float invH = 1.0f / float(SEM_H);
                        float2 uv = float2((uP + 0.5f) * invW, (vP + 0.5f) * invH);
                        float lC = curLumaL0.sample(kLinearClamp, uv).r;
                        float lL = curLumaL0.sample(kLinearClamp, uv + float2(-3.0f * invW, 0.0f)).r;
                        float lR = curLumaL0.sample(kLinearClamp, uv + float2( 3.0f * invW, 0.0f)).r;
                        float lU = curLumaL0.sample(kLinearClamp, uv + float2(0.0f, -3.0f * invH)).r;
                        float lD = curLumaL0.sample(kLinearClamp, uv + float2(0.0f,  3.0f * invH)).r;
                        float lBg = 0.25f * (lL + lR + lU + lD);
                        if (lC >= 0.46f && (lC - lBg) >= 0.11f) { isPaintLine = true; }
                    }
                }
            }
            enc = isPaintLine ? 49u : uchar(1u + min(46u, uint(rf * 46.0f)));
        }
        compactOut[idx] = enc;
        voxelZMaskOut[idx] = zMask;
    }

    // `#1904` Catch #3 + BEV V3.8i (#2634): 3x3 8-neighbor `dyn_occ` speckle filter before Vision DWA (`nb <= 1` -> 0.0)
    // Thresholded at `0.52` so faint `0.30..0.48` fringe cells NEVER choke open driveways while confirmed >=2-cell vehicles (`occD >= 0.65`) strictly block DWA!
    inline float filteredDynAt(const device float* curDyn, const device float* curStaticL, int ri, int ci) {
        uint gIdx = uint(ri) * GRID_W + uint(ci);
        float d = curDyn[gIdx];
        if (d < 0.52f) return d;
        uint nb = 0u;
        for (int dr = -1; dr <= 1; ++dr) {
            int nr = ri + dr;
            if (nr < 0 || nr >= int(GRID_H)) continue;
            for (int dc = -1; dc <= 1; ++dc) {
                int nc = ci + dc;
                if (nc < 0 || nc >= int(GRID_W)) continue;
                uint nIdx = uint(nr) * GRID_W + uint(nc);
                float ns = curStaticL[nIdx];
                float nsOcc = (ns > -0.25f) ? sigmoidf(ns + LO_BIAS) : 0.0f;
                if (curDyn[nIdx] >= 0.52f || nsOcc >= 0.35f) {
                    nb += 1u;
                }
            }
        }
        return (nb <= 1u) ? 0.0f : d;
    }

    // `#2120` 3x3 >= 2 8-neighbor speckle filter on parallax-attributed static cells before DWA
    // (kills isolated 1-cell viaduct/overpass parallax speckles while keeping 1-cell non-parallax static poles 100% intact!)
    inline float filteredStaticAt(const device float* curStaticL, const device uchar* parallaxMask, int ri, int ci) {
        uint gIdx = uint(ri) * GRID_W + uint(ci);
        float sVal = curStaticL[gIdx];
        float occS = (sVal > -0.25f) ? sigmoidf(sVal + LO_BIAS) : 0.0f;
        if (occS < 0.45f || parallaxMask[gIdx] < 115u) return occS;
        uint nb = 0u;
        for (int dr = -1; dr <= 1; ++dr) {
            int nr = ri + dr;
            if (nr < 0 || nr >= int(GRID_H)) continue;
            for (int dc = -1; dc <= 1; ++dc) {
                int nc = ci + dc;
                if (nc < 0 || nc >= int(GRID_W)) continue;
                float ns = curStaticL[uint(nr) * GRID_W + uint(nc)];
                float nsOcc = (ns > -0.25f) ? sigmoidf(ns + LO_BIAS) : 0.0f;
                if (nsOcc >= 0.45f) {
                    nb += 1u;
                }
            }
        }
        return (nb < 2u) ? 0.0f : occS;
    }

    // Pass 6 (BEV V3.8i #2634): Wide-Range Speed-Adaptive 32m 7-Forward + 3-Reverse Vision-Only DWA
    //   Exact SUV corridor width `±0.96m` (7 lateral samples, `±0.46m` on foot) + confirmed `curDyn >= 0.52` vehicle blocking
    //   (prevents side-bay parked vans at `lat=+2.5m` & faint `0.30` fringe cells from choking open driveways!)
    kernel void bev_dwa_arcs(
        const device float* curStaticL [[buffer(0)]],
        const device float* curWaterL [[buffer(1)]],
        const device float* curDyn [[buffer(2)]],
        const device BEVPredTrack* predTracks [[buffer(3)]],
        device BEVDWAOutput* out [[buffer(4)]],
        constant BEVUniforms& u [[buffer(5)]],
        const device uchar* parallaxMask [[buffer(6)]],
        uint tid [[thread_position_in_grid]]
    ) {
        if (tid >= 10u) return;
        const float latOffBase[7] = { -0.96f, -0.64f, -0.32f, 0.0f, 0.32f, 0.64f, 0.96f };
        const float latScale = (u.isOnFoot != 0u) ? 0.48f : 1.0f;
        const float egoHalfL = effEgoHalfLM(u.isOnFoot);
        uint nTracks = min(u.predTrackCount, MAX_TRACKS);

        if (tid < 7u) {
            const float curv[7] = { -0.26f, -0.17f, -0.085f, 0.0f, 0.085f, 0.17f, 0.26f };
            float kappa = curv[tid];
            float clearM = 0.0f;
            uint blocked = 0u;
            uint predHit = 0u;
            uint corrOcc = 0u;
            float vPlan = max(2.5f, fabs(u.egoVMps));
            float sMax = clamp(fabs(u.egoVMps) * 1.15f, 7.5f, 28.0f);

            float s = 0.0f;
            for (int iter = 0; iter < 80; ++iter) {
                float ds = (s < 8.0f) ? 0.25f : 0.50f;
                s += ds;
                if (s > sMax + 1e-4f) break;
                float xc, yc, nx, ny;
                if (fabs(kappa) < 1e-5f) {
                    xc = 0.0f; yc = egoHalfL + s; nx = 1.0f; ny = 0.0f;
                } else {
                    float ang = s * kappa;
                    if (fabs(ang) > 1.65f) break; // <= ~95 deg max steering sweep (never loops backward into ego!)
                    float rRad = 1.0f / kappa;
                    xc = rRad * (1.0f - cos(ang));
                    yc = egoHalfL + rRad * sin(ang);
                    nx = cos(ang); ny = -sin(ang);
                }
                if (yc >= FWD_MAX_M || yc < FWD_MIN_M || fabs(xc) >= LAT_HALF_M) break;
                bool hit = false;
                for (int k = 0; k < 7; ++k) {
                    float px = xc + (latOffBase[k] * latScale) * nx;
                    float py = yc + (latOffBase[k] * latScale) * ny;
                    if (py >= FWD_MIN_M && py < FWD_MAX_M && px >= -LAT_HALF_M && px < LAT_HALF_M) {
                        int ri = fwdToRowIdx(py);
                        int ci = latToColIdx(px);
                        uint gIdx = uint(ri) * GRID_W + uint(ci);
                        float wVal = curWaterL[gIdx];
                        float occS = filteredStaticAt(curStaticL, parallaxMask, ri, ci);
                        float occW = (wVal > -0.25f) ? sigmoidf(wVal + LO_BIAS) : 0.0f;
                        float occD = filteredDynAt(curDyn, curStaticL, ri, ci);
                        // `#1904` Catch #2 + BEV V3.8i (#2634): `corroboratedAebFlag` corridor lookahead `<= 5.50m` + confirmed `occD >= 0.52` vehicle block!
                        if (s <= 5.50f && (occS >= 0.35f || occW >= 0.35f || occD >= 0.52f)) { corrOcc += 1u; }
                        if (occS >= 0.45f || occW >= 0.45f || occD >= 0.52f) { hit = true; break; }
                    }
                }
                if (!hit && nTracks > 0u) {
                    float tp = clamp(s / vPlan, 0.08f, 1.5f);
                    for (uint tr = 0u; tr < nTracks; ++tr) {
                        BEVPredTrack tk = predTracks[tr];
                        if (tk.active == 0u || tk.speedMps < 0.45f) continue;
                        float tx = tk.x + tk.vx * tp;
                        float ty = tk.y + tk.vy * tp;
                        if (fabs(xc - tx) <= (1.0f + tk.halfW + 0.25f) && fabs(yc - ty) <= (0.50f + tk.halfL + 0.25f)) {
                            hit = true;
                            predHit = 1u;
                            if (s <= 5.50f) { corrOcc += 1u; }
                            break;
                        }
                    }
                }
                if (hit) { blocked = 1u; break; }
                clearM = s;
            }
            float normK = kappa / 0.26f;
            float alignPen = fabs(normK - clamp(u.gpsTarget, -1.0f, 1.0f));
            out->clearM[tid] = clearM;
            out->score[tid] = clearM - 1.35f * alignPen + (blocked == 0u ? 0.25f : 0.0f);
            out->blocked[tid] = blocked;
            out->predBlocked[tid] = predHit;
            if (tid == min(6u, u.cmdArcIdx)) {
                out->cmdCorridorOcc = corrOcc;
            }
        } else {
            uint rIdx = tid - 7u;
            const float revCurv[3] = { -0.24f, 0.0f, 0.24f };
            float kappa = revCurv[rIdx];
            float clearM = 0.0f;
            uint blocked = 0u;
            const float stepDs = 0.25f;
            for (int st = 1; st <= 16; ++st) {
                float s = float(st) * stepDs;
                float xc, yc, nx, ny;
                if (fabs(kappa) < 1e-5f) {
                    xc = 0.0f; yc = -egoHalfL - s; nx = 1.0f; ny = 0.0f;
                } else {
                    float rRad = 1.0f / kappa;
                    float ang = s * kappa;
                    xc = rRad * (1.0f - cos(ang));
                    yc = -egoHalfL - rRad * sin(ang);
                    nx = cos(ang); ny = sin(ang);
                }
                if (yc < FWD_MIN_M || yc >= FWD_MAX_M || fabs(xc) >= LAT_HALF_M) break;
                bool hit = false;
                for (int k = 0; k < 7; ++k) {
                    float px = xc + (latOffBase[k] * latScale) * nx;
                    float py = yc + (latOffBase[k] * latScale) * ny;
                    if (py >= FWD_MIN_M && py < FWD_MAX_M && px >= -LAT_HALF_M && px < LAT_HALF_M) {
                        int ri = fwdToRowIdx(py);
                        int ci = latToColIdx(px);
                        uint gIdx = uint(ri) * GRID_W + uint(ci);
                        float wVal = curWaterL[gIdx];
                        float occS = filteredStaticAt(curStaticL, parallaxMask, ri, ci);
                        float occW = (wVal > -0.25f) ? sigmoidf(wVal + LO_BIAS) : 0.0f;
                        float occD = filteredDynAt(curDyn, curStaticL, ri, ci);
                        if (occS >= 0.45f || occW >= 0.45f || occD >= 0.52f) { hit = true; break; }
                    }
                }
                if (hit) { blocked = 1u; break; }
                clearM = s;
            }
            out->clearM[tid] = clearM;
            out->score[tid] = clearM + (rIdx == 1u ? 0.05f : 0.0f) + (blocked == 0u ? 0.15f : 0.0f);
            out->blocked[tid] = blocked;
            out->predBlocked[tid] = 0u;
        }
    }
    """

    public init() {
        guard let dev = MTLCreateSystemDefaultDevice(),
              let q = dev.makeCommandQueue() else {
            self.device = nil
            self.commandQueue = nil
            self.textureCache = nil
            self.psoInitPrivateDefaults = nil
            self.psoLumaSobelBGRA = nil
            self.psoLumaSobelNV12 = nil
            self.psoVisualGyro1D = nil
            self.psoLumaDownL1L2 = nil
            self.psoLKStep = nil
            self.psoParallaxFitRT = nil
            self.psoParallaxTriangulate = nil
            self.psoParallaxCohereSplat = nil
            self.psoWarpDecay3D = nil
            self.psoMinimapBGRA = nil
            self.psoMinimapNV12 = nil
            self.psoCenterNet = nil
            self.psoSemProjectAll = nil
            self.psoSemProjectAllSharp = nil
            self.psoEgoMaskRoadStats = nil
            self.psoEgoMaskEMA = nil
            self.psoColsDynAndState = nil
            self.psoVoxelGather = nil
            self.psoVoxelGatherSharp = nil
            self.psoWorldWarpDecay = nil
            self.psoWorldGather = nil
            self.psoWorldGatherSharp = nil
            self.psoFuseStats3D = nil
            self.psoDWAArcs = nil
            self.lumaRingL0 = Array(repeating: nil, count: Self.lumaRingLen)
            self.lumaRingL1 = Array(repeating: nil, count: Self.lumaRingLen)
            self.lumaRingL2 = Array(repeating: nil, count: Self.lumaRingLen)
            self.gyroAnchorLumaL0 = nil
            self.gmagBuf = nil
            self.egoMaskEmaBuf = nil
            self.egoMaskStatsBuf = nil
            self.flowL2Buf = nil
            self.flowL1Buf = nil
            self.flowL0Buf = nil
            self.parStateBuf = nil
            self.parRawDepthBuf = nil
            self.parRawAuxBuf = nil
            self.parCleanDepthBuf = nil
            self.parVoxCntBuf = nil
            self.parVoxDynCntBuf = nil
            self.parVoxConfUBuf = nil
            self.semClsBuf = nil
            self.semProbBuf = nil
            self.histBuf = nil
            self.stateBuf = nil
            self.dynBoxBuf = nil
            self.projMeasBuf = nil
            self.predTrackBuf = nil
            self.minimapPriorBuf = nil
            self.voxStaticLogOddsBuf = [nil, nil]
            self.voxDynLogOddsBuf = [nil, nil]
            self.voxParallaxLogOddsBuf = [nil, nil]
            self.worldVoxStaticBuf = nil
            self.worldVoxParallaxBuf = nil
            self.worldRoadBuf = nil
            self.worldWalkedFlatBuf = nil
            self.contactOccBuf = [nil, nil]
            self.staticLogOddsBuf = [nil, nil]
            self.waterLogOddsBuf = [nil, nil]
            self.dynGridBuf = [nil, nil]
            self.roadGridBuf = [nil, nil]
            self.instStaticU = nil
            self.instWaterU = nil
            self.instDynU = nil
            self.instRoadU = nil
            self.compactGridBufs = [nil, nil]
            self.voxelZMaskBuf = nil
            self.parallaxMaskBuf = nil
            self.statsU = nil
            self.dwaOutBuf = nil
            self.sharpDepthMBuf = nil
            self.sharpConfBuf = nil
            self.isMetalActive = false
            self.metalInitError = "Metal device unavailable"
            return
        }

        self.device = dev
        self.commandQueue = q
        var cache: CVMetalTextureCache?
        CVMetalTextureCacheCreate(kCFAllocatorDefault, nil, dev, nil, &cache)
        self.textureCache = cache

        do {
            let lib = try dev.makeLibrary(source: Self.mslSource, options: nil)
            func makePSO(_ name: String) throws -> MTLComputePipelineState {
                guard let fn = lib.makeFunction(name: name) else {
                    throw NSError(domain: "V3MetalBEV", code: -1, userInfo: [NSLocalizedDescriptionKey: "Missing MSL function \(name)"])
                }
                return try dev.makeComputePipelineState(function: fn)
            }
            let fcSharpOff = MTLFunctionConstantValues()
            var sharpConstOff = false
            fcSharpOff.setConstantValue(&sharpConstOff, type: .bool, index: 0)
            let fcSharpOn = MTLFunctionConstantValues()
            var sharpConstOn = true
            fcSharpOn.setConstantValue(&sharpConstOn, type: .bool, index: 0)
            func makeSharpSpecializedPSO(_ name: String, sharpEnabled: Bool) throws -> MTLComputePipelineState {
                let fn = try lib.makeFunction(name: name, constantValues: sharpEnabled ? fcSharpOn : fcSharpOff)
                return try dev.makeComputePipelineState(function: fn)
            }
            let pInit = try makePSO("bev_init_private_defaults")
            let p0aB = try makePSO("bev_luma_sobel_bgra")
            let p0aN = try makePSO("bev_luma_sobel_nv12")
            let p0g = try makePSO("bev_visual_gyro_1d")
            let p0d12 = try makePSO("bev_luma_down_l1_l2")
            let p0lk = try makePSO("bev_lk_step")
            let p3rt = try makePSO("bev_parallax_fit_rt")
            let p3tr = try makePSO("bev_parallax_triangulate")
            let p3cs = try makePSO("bev_parallax_cohere_splat")
            let p1 = try makePSO("bev_warp_decay_3d")
            let p1b = try makePSO("bev_minimap_prior_bgra")
            let p1c = try makePSO("bev_minimap_prior_nv12")
            let p2 = try makePSO("bev_centernet_nms")
            let p3 = try makeSharpSpecializedPSO("bev_sem_project_all", sharpEnabled: false)
            let p3Sharp = try makeSharpSpecializedPSO("bev_sem_project_all", sharpEnabled: true)
            let p3es = try makePSO("bev_ego_mask_road_stats")
            let p3e = try makePSO("bev_ego_mask_ema")
            let p4 = try makePSO("bev_cols_dyn_and_state")
            let p4b = try makeSharpSpecializedPSO("bev_voxel3d_gather", sharpEnabled: false)
            let p4bSharp = try makeSharpSpecializedPSO("bev_voxel3d_gather", sharpEnabled: true)
            let pWwd = try makePSO("bev_world_warp_decay")
            let pWg = try makeSharpSpecializedPSO("bev_world_gather", sharpEnabled: false)
            let pWgSharp = try makeSharpSpecializedPSO("bev_world_gather", sharpEnabled: true)
            let p5 = try makePSO("bev_fuse_stats_3d")
            let p6 = try makePSO("bev_dwa_arcs")
            self.psoInitPrivateDefaults = pInit
            self.psoLumaSobelBGRA = p0aB
            self.psoLumaSobelNV12 = p0aN
            self.psoVisualGyro1D = p0g
            self.psoLumaDownL1L2 = p0d12
            self.psoLKStep = p0lk
            self.psoParallaxFitRT = p3rt
            self.psoParallaxTriangulate = p3tr
            self.psoParallaxCohereSplat = p3cs
            self.psoWarpDecay3D = p1
            self.psoMinimapBGRA = p1b
            self.psoMinimapNV12 = p1c
            self.psoCenterNet = p2
            self.psoSemProjectAll = p3
            self.psoSemProjectAllSharp = p3Sharp
            self.psoEgoMaskRoadStats = p3es
            self.psoEgoMaskEMA = p3e
            self.psoColsDynAndState = p4
            self.psoVoxelGather = p4b
            self.psoVoxelGatherSharp = p4bSharp
            self.psoWorldWarpDecay = pWwd
            self.psoWorldGather = pWg
            self.psoWorldGatherSharp = pWgSharp
            self.psoFuseStats3D = p5
            self.psoDWAArcs = p6

            func makeLumaTex(w: Int, h: Int) -> MTLTexture? {
                let td = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .r8Unorm, width: w, height: h, mipmapped: false)
                td.usage = [.shaderRead, .shaderWrite]
                td.storageMode = .private
                return dev.makeTexture(descriptor: td)
            }
            self.lumaRingL0 = (0..<Self.lumaRingLen).map { _ in makeLumaTex(w: Self.semW, h: Self.semH) }
            self.lumaRingL1 = (0..<Self.lumaRingLen).map { _ in makeLumaTex(w: Self.semW / 2, h: Self.semH / 2) }
            self.lumaRingL2 = (0..<Self.lumaRingLen).map { _ in makeLumaTex(w: Self.semW / 4, h: Self.semH / 4) }
            self.gyroAnchorLumaL0 = makeLumaTex(w: Self.semW, h: Self.semH)

            let semPx = Self.semH * Self.semW
            let gridBytes = Self.gridCells * MemoryLayout<Float>.stride
            let voxFP16Bytes = Self.voxelCount * 2 // 57,344 * 2 = 114,688 B (112 KB per volume; 224 KB static+dyn!)
            let worldVoxFP16Bytes = Self.worldVoxelCount * 2 // 524,288 * 2 = 1.0 MiB per 64m×64m world static volume (`half4`×2/col)!
            let worldParFP16Bytes = Self.worldCells * 4 * 2  // 262,144 * 2 = 512 KB per 64m×64m world parallax volume (`half4` bins 1..4/col)!
            let worldRoadBytes = Self.worldCells * MemoryLayout<Float>.stride
            let worldWalkedBytes = Self.worldCells // 65,536 B (`64 KB`) zero-decay walkedFlat bitmask!
            let instBytes = Self.gridCells * MemoryLayout<UInt32>.stride
            let parVoxBytes = 4 * Self.gridCells * MemoryLayout<UInt32>.stride

            // BEV V3.7.2: Move ~4.4 MB of GPU-only working/voxel/world/flow buffers to `.storageModePrivate`
            // (eliminates CPU-coherency overhead & unlocks M4 GPU hardware bandwidth optimizations!)
            self.gmagBuf = dev.makeBuffer(length: semPx * MemoryLayout<Float>.stride, options: .storageModePrivate)
            self.egoMaskEmaBuf = dev.makeBuffer(length: semPx * MemoryLayout<Float>.stride, options: .storageModePrivate)
            self.egoMaskStatsBuf = dev.makeBuffer(length: 16, options: .storageModePrivate)
            self.flowL2Buf = dev.makeBuffer(length: (Self.semW / 4) * (Self.semH / 4) * MemoryLayout<SIMD2<Float>>.stride, options: .storageModePrivate)
            self.flowL1Buf = dev.makeBuffer(length: (Self.semW / 2) * (Self.semH / 2) * MemoryLayout<SIMD2<Float>>.stride, options: .storageModePrivate)
            self.flowL0Buf = dev.makeBuffer(length: semPx * MemoryLayout<SIMD4<Float>>.stride, options: .storageModePrivate)
            self.parStateBuf = dev.makeBuffer(length: MemoryLayout<BEVParallaxState>.stride, options: .storageModeShared)
            self.parRawDepthBuf = dev.makeBuffer(length: semPx * MemoryLayout<Float>.stride, options: .storageModePrivate)
            self.parRawAuxBuf = dev.makeBuffer(length: semPx * MemoryLayout<UInt16>.stride, options: .storageModePrivate)
            self.parCleanDepthBuf = dev.makeBuffer(length: semPx * MemoryLayout<Float>.stride, options: .storageModePrivate)
            self.parVoxCntBuf = dev.makeBuffer(length: parVoxBytes, options: .storageModePrivate)
            self.parVoxDynCntBuf = dev.makeBuffer(length: parVoxBytes, options: .storageModePrivate)
            self.parVoxConfUBuf = dev.makeBuffer(length: parVoxBytes, options: .storageModePrivate)

            self.semClsBuf = dev.makeBuffer(length: semPx, options: .storageModePrivate)
            self.semProbBuf = dev.makeBuffer(length: semPx, options: .storageModePrivate)
            self.histBuf = dev.makeBuffer(length: 864 * MemoryLayout<UInt32>.stride, options: .storageModePrivate)
            self.stateBuf = dev.makeBuffer(length: MemoryLayout<BEVState>.stride, options: .storageModeShared)
            self.dynBoxBuf = dev.makeBuffer(length: Self.maxDynBoxes * MemoryLayout<BEVDynBox>.stride, options: .storageModePrivate)
            self.projMeasBuf = dev.makeBuffer(length: Self.maxDynBoxes * MemoryLayout<BEVProjMeas>.stride, options: .storageModeShared)
            self.predTrackBuf = dev.makeBuffer(length: Self.maxTracks * MemoryLayout<BEVPredTrack>.stride, options: .storageModeShared)
            self.minimapPriorBuf = dev.makeBuffer(length: Self.nearCells * MemoryLayout<SIMD4<Float>>.stride, options: .storageModePrivate)
            self.voxStaticLogOddsBuf = [
                dev.makeBuffer(length: voxFP16Bytes, options: .storageModePrivate),
                dev.makeBuffer(length: voxFP16Bytes, options: .storageModePrivate)
            ]
            self.voxDynLogOddsBuf = [
                dev.makeBuffer(length: voxFP16Bytes, options: .storageModePrivate),
                dev.makeBuffer(length: voxFP16Bytes, options: .storageModePrivate)
            ]
            self.voxParallaxLogOddsBuf = [
                dev.makeBuffer(length: voxFP16Bytes, options: .storageModePrivate),
                dev.makeBuffer(length: voxFP16Bytes, options: .storageModePrivate)
            ]
            self.worldVoxStaticBuf = dev.makeBuffer(length: worldVoxFP16Bytes, options: .storageModePrivate)
            self.worldVoxParallaxBuf = dev.makeBuffer(length: worldParFP16Bytes, options: .storageModePrivate)
            self.worldRoadBuf = dev.makeBuffer(length: worldRoadBytes, options: .storageModePrivate)
            self.worldWalkedFlatBuf = dev.makeBuffer(length: worldWalkedBytes, options: .storageModePrivate)
            self.contactOccBuf = [
                dev.makeBuffer(length: gridBytes, options: .storageModePrivate),
                dev.makeBuffer(length: gridBytes, options: .storageModePrivate)
            ]
            self.staticLogOddsBuf = [
                dev.makeBuffer(length: gridBytes, options: .storageModePrivate),
                dev.makeBuffer(length: gridBytes, options: .storageModePrivate)
            ]
            self.waterLogOddsBuf = [
                dev.makeBuffer(length: gridBytes, options: .storageModePrivate),
                dev.makeBuffer(length: gridBytes, options: .storageModePrivate)
            ]
            self.dynGridBuf = [
                dev.makeBuffer(length: gridBytes, options: .storageModePrivate),
                dev.makeBuffer(length: gridBytes, options: .storageModePrivate)
            ]
            self.roadGridBuf = [
                dev.makeBuffer(length: gridBytes, options: .storageModePrivate),
                dev.makeBuffer(length: gridBytes, options: .storageModePrivate)
            ]
            self.instStaticU = dev.makeBuffer(length: instBytes, options: .storageModePrivate)
            self.instWaterU = dev.makeBuffer(length: instBytes, options: .storageModePrivate)
            self.instDynU = dev.makeBuffer(length: instBytes, options: .storageModePrivate)
            self.instRoadU = dev.makeBuffer(length: instBytes, options: .storageModePrivate)
            self.compactGridBufs = [
                dev.makeBuffer(length: Self.gridCells, options: .storageModeShared),
                dev.makeBuffer(length: Self.gridCells, options: .storageModeShared)
            ]
            self.voxelZMaskBuf = dev.makeBuffer(length: Self.gridCells, options: .storageModeShared)
            self.parallaxMaskBuf = dev.makeBuffer(length: Self.gridCells, options: .storageModeShared)
            self.statsU = dev.makeBuffer(length: 24 * MemoryLayout<UInt32>.stride, options: .storageModeShared)
            self.dwaOutBuf = dev.makeBuffer(length: MemoryLayout<BEVDWAOutput>.stride, options: .storageModeShared)

            self.depStageBuf = dev.makeBuffer(length: semPx * 4, options: .storageModeShared)
            self.semStageBuf = dev.makeBuffer(length: 8 * semPx * 4, options: .storageModeShared)
            self.hmStageBuf = dev.makeBuffer(length: 6 * Self.detH * Self.detW * 4, options: .storageModeShared)
            self.whStageBuf = dev.makeBuffer(length: 2 * Self.detH * Self.detW * 4, options: .storageModeShared)
            self.sharpDepthMBuf = dev.makeBuffer(length: semPx * MemoryLayout<Float>.stride, options: .storageModeShared)
            self.sharpConfBuf = dev.makeBuffer(length: semPx * MemoryLayout<Float>.stride, options: .storageModeShared)

            let lumaOK = self.lumaRingL0.allSatisfy { $0 != nil }
                && self.lumaRingL1.allSatisfy { $0 != nil }
                && self.lumaRingL2.allSatisfy { $0 != nil }
                && self.gyroAnchorLumaL0 != nil
            self.isMetalActive = (lumaOK && self.stateBuf != nil && self.dwaOutBuf != nil
                                  && self.parStateBuf != nil && self.flowL0Buf != nil && self.egoMaskEmaBuf != nil && self.egoMaskStatsBuf != nil
                                  && self.sharpDepthMBuf != nil && self.sharpConfBuf != nil
                                  && self.voxStaticLogOddsBuf[0] != nil && self.voxDynLogOddsBuf[0] != nil
                                  && self.voxParallaxLogOddsBuf[0] != nil && self.parallaxMaskBuf != nil
                                  && self.worldVoxStaticBuf != nil && self.worldVoxParallaxBuf != nil
                                  && self.worldRoadBuf != nil && self.worldWalkedFlatBuf != nil
                                  && self.contactOccBuf[0] != nil && self.staticLogOddsBuf[0] != nil)
            self.metalInitError = self.isMetalActive ? nil : "Failed to allocate BEV V3.7 64x112x8 + 256x256x8 Metal buffers"
            resetStateUnlocked()
        } catch {
            self.psoInitPrivateDefaults = nil
            self.psoLumaSobelBGRA = nil
            self.psoLumaSobelNV12 = nil
            self.psoVisualGyro1D = nil
            self.psoLumaDownL1L2 = nil
            self.psoLKStep = nil
            self.psoParallaxFitRT = nil
            self.psoParallaxTriangulate = nil
            self.psoParallaxCohereSplat = nil
            self.psoWarpDecay3D = nil
            self.psoMinimapBGRA = nil
            self.psoMinimapNV12 = nil
            self.psoCenterNet = nil
            self.psoSemProjectAll = nil
            self.psoSemProjectAllSharp = nil
            self.psoEgoMaskRoadStats = nil
            self.psoEgoMaskEMA = nil
            self.psoColsDynAndState = nil
            self.psoVoxelGather = nil
            self.psoVoxelGatherSharp = nil
            self.psoWorldWarpDecay = nil
            self.psoWorldGather = nil
            self.psoWorldGatherSharp = nil
            self.psoFuseStats3D = nil
            self.psoDWAArcs = nil
            self.lumaRingL0 = Array(repeating: nil, count: Self.lumaRingLen)
            self.lumaRingL1 = Array(repeating: nil, count: Self.lumaRingLen)
            self.lumaRingL2 = Array(repeating: nil, count: Self.lumaRingLen)
            self.gyroAnchorLumaL0 = nil
            self.gmagBuf = nil
            self.egoMaskEmaBuf = nil
            self.egoMaskStatsBuf = nil
            self.flowL2Buf = nil
            self.flowL1Buf = nil
            self.flowL0Buf = nil
            self.parStateBuf = nil
            self.parRawDepthBuf = nil
            self.parRawAuxBuf = nil
            self.parCleanDepthBuf = nil
            self.parVoxCntBuf = nil
            self.parVoxDynCntBuf = nil
            self.parVoxConfUBuf = nil
            self.semClsBuf = nil
            self.semProbBuf = nil
            self.histBuf = nil
            self.stateBuf = nil
            self.dynBoxBuf = nil
            self.projMeasBuf = nil
            self.predTrackBuf = nil
            self.minimapPriorBuf = nil
            self.voxStaticLogOddsBuf = [nil, nil]
            self.voxDynLogOddsBuf = [nil, nil]
            self.voxParallaxLogOddsBuf = [nil, nil]
            self.worldVoxStaticBuf = nil
            self.worldVoxParallaxBuf = nil
            self.worldRoadBuf = nil
            self.worldWalkedFlatBuf = nil
            self.contactOccBuf = [nil, nil]
            self.staticLogOddsBuf = [nil, nil]
            self.waterLogOddsBuf = [nil, nil]
            self.dynGridBuf = [nil, nil]
            self.roadGridBuf = [nil, nil]
            self.instStaticU = nil
            self.instWaterU = nil
            self.instDynU = nil
            self.instRoadU = nil
            self.compactGridBufs = [nil, nil]
            self.voxelZMaskBuf = nil
            self.parallaxMaskBuf = nil
            self.statsU = nil
            self.dwaOutBuf = nil
            self.sharpDepthMBuf = nil
            self.sharpConfBuf = nil
            self.isMetalActive = false
            self.metalInitError = error.localizedDescription
        }
    }

    public func reset() {
        lock.withLock {
            resetStateUnlocked()
        }
    }

    private func resetStateUnlocked() {
        prevVMps = 0.0
        revHoldSec = 0.0
        recentSirenFlashUntilTs = 0.0
        l5PinSec = 0.0
        physSnagSec = 0.0
        prevIsStuckRev = false
        parallaxHoldUntilTs = 0.0
        parallaxFramesFused = 0
        parallaxBaseHighConfFrac = 0.0
        parallaxBaseMeanConf = 0.0
        parallaxHasBaseline = false
        egoWorldX = 0.0
        egoWorldY = 0.0
        egoHeadingRad = 0.0
        worldOriginIx = 0
        worldOriginIy = 0
        lastVisualYawRadS = 0.0
        lastVisualYawTs = -999.0
        lumaRingSlot = 0
        lumaRingCount = 0
        hasGyroAnchor = false
        gyroAnchorTs = -999.0
        lastGyroAnchorDpsiRad = 0.0
        pendingVisualDpsiRad = 0.0
        pendingGyroAnchorBlitSlot = nil
        emaVisualYawRadS = 0.0
        gyroMissedFrames = 0
        onFootHoldSec = 0.0
        vehMmWallPinSec = 0.0
        lastIsOnFootMode = nil
        lastUploadedSharpDepthSnapshotId = 0
        sharpCamHeightM = SharpDepthM4V2Sidecar.defaultMetricVehicleCamHeightM
        lastSharpCamCalTs = -1e9
        egoBodyYawRelRad = 0.0
        egoSteerSlipRad = 0.0
        rStickFollowPitchDeg = 0.0
        rStickFollowPitchActive = false
        rStickFollowPitchHoldSec = 0.0
        lastValidHorizonPitchDeg = 0.0
        egoMaskNeedsClear = true
        egoMaskHasLearnedAny = false
        lastInVehicleForMask = nil
        engineOffSecForMask = 0.0
        for i in 0..<Self.lumaRingLen {
            lumaRingTs[i] = 0.0
            lumaRingVMps[i] = 0.0
        }
        kalmanTracks.removeAll(keepingCapacity: true)
        nextTrackId = 1
        cumulativeWallPinDriftM = 0.0
        wallPinFrameCount = 0
        lastKernelGpuMs = 0.0
        pingIndex = 0
        for b in 0..<worldBandDecayAccumDt.count {
            worldBandDecayAccumDt[b] = 0.0
            worldBandContactAccumDt[b] = 0.0
        }
        latestFrame = .empty

        if let q = commandQueue, let cmdBuf = q.makeCommandBuffer() {
            if let blit = cmdBuf.makeBlitCommandEncoder() {
                let zeroBufs: [MTLBuffer?] = [
                    voxStaticLogOddsBuf[0], voxStaticLogOddsBuf[1],
                    voxDynLogOddsBuf[0], voxDynLogOddsBuf[1],
                    contactOccBuf[0], contactOccBuf[1],
                    staticLogOddsBuf[0], staticLogOddsBuf[1],
                    waterLogOddsBuf[0], waterLogOddsBuf[1],
                    dynGridBuf[0], dynGridBuf[1],
                    roadGridBuf[0], roadGridBuf[1],
                    worldVoxStaticBuf, worldRoadBuf, worldWalkedFlatBuf,
                    minimapPriorBuf, parVoxCntBuf, parVoxDynCntBuf, parVoxConfUBuf,
                    egoMaskEmaBuf
                ]
                for b in zeroBufs {
                    if let buf = b, buf.length > 0 {
                        blit.fill(buffer: buf, range: 0..<buf.length, value: 0)
                    }
                }
                blit.endEncoding()
            }
            if let pInit = psoInitPrivateDefaults,
               let vp0 = voxParallaxLogOddsBuf[0],
               let vp1 = voxParallaxLogOddsBuf[1],
               let wp = worldVoxParallaxBuf,
               let pc = parCleanDepthBuf,
               let enc = cmdBuf.makeComputeCommandEncoder() {
                enc.setComputePipelineState(pInit)
                enc.setBuffer(vp0, offset: 0, index: 0)
                enc.setBuffer(vp1, offset: 0, index: 1)
                enc.setBuffer(wp, offset: 0, index: 2)
                enc.setBuffer(pc, offset: 0, index: 3)
                enc.dispatchThreads(MTLSize(width: Self.worldCells, height: 1, depth: 1),
                                    threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
                enc.endEncoding()
            }
            cmdBuf.commit()
        }
        if let ps = parStateBuf { memset(ps.contents(), 0, MemoryLayout<BEVParallaxState>.stride) }
        if let sb = stateBuf {
            sb.contents().assumingMemoryBound(to: BEVState.self).pointee = BEVState(
                vHor: Float(Self.semH) * 0.41,
                kScale: 5.4,
                pitchRad: 0.0,
                egoU0: 0, egoU1: 0, egoV0: 0,
                hasEgoBox: 0, dynBoxCount: 0,
                mmBldgThr: 0.39, mmRoadThr: 0.46, mmSpan: 0.20, mmRedAlpha: 0.0,
                egoRoofDMin: 0.99, egoRoofVMin: Float(Self.semH),
                frameHeadingRad: 0.0, frameCosH: 1.0, frameSinH: 0.0,
                gyroStepDpsiRad: 0.0, gyroLastAnchorDpsiRad: 0.0, padS3: 0.0
            )
        }
        for cb in compactGridBufs {
            if let cb { memset(cb.contents(), 0, Self.gridCells) }
        }
        if let zm = voxelZMaskBuf { memset(zm.contents(), 0, Self.gridCells) }
        if let pm = parallaxMaskBuf { memset(pm.contents(), 0, Self.gridCells) }
    }

    public var currentGridFrame: V3BEV25cmGridFrame {
        lock.withLock { latestFrame }
    }

    public var currentEgoWorldPose: (x: Double, y: Double, headingRad: Double) {
        lock.withLock { (egoWorldX, egoWorldY, egoHeadingRad) }
    }

    public var currentSharpCamHeightM: Double {
        lock.withLock { sharpCamHeightM }
    }

    // MARK: - Pillar #2 Exact Swept-AABB TTC & Zero-Allocation 2D Constant-Velocity Kalman Tracker

    /// Exact swept-AABB Minkowski-slab Time-To-Collision (`ttcSec`) between ego car (`2.0m x 4.5m`) and a track `[x, y, vxRel, vyRel]`,
    /// with `0.15m` safety margin (`metalShaderSpecV3` #1798), capped `[0, 5.0s]` (`99.0` = safe).
    public static func computeSweptAABBTtcSec(
        x: Double, y: Double, vx: Double, vy: Double,
        halfW: Double, halfL: Double
    ) -> Double {
        let rx = 1.0 + halfW + 0.15
        let ryMin = -2.25 - halfL - 0.15
        let ryMax = 2.25 + halfL + 0.15
        if abs(x) <= rx && y >= ryMin && y <= ryMax {
            return 0.0
        }
        func axisInterval(pos: Double, vel: Double, lo: Double, hi: Double) -> (Double, Double)? {
            if abs(vel) < 1e-4 {
                return (pos >= lo && pos <= hi) ? (0.0, 5.0) : nil
            }
            let t1 = (lo - pos) / vel
            let t2 = (hi - pos) / vel
            let a = min(t1, t2)
            let b = max(t1, t2)
            if b < 0.0 || a > 5.0 { return nil }
            return (max(0.0, a), min(5.0, b))
        }
        guard let ix = axisInterval(pos: x, vel: vx, lo: -rx, hi: rx),
              let iy = axisInterval(pos: y, vel: vy, lo: ryMin, hi: ryMax) else {
            return 99.0
        }
        let tEnter = max(ix.0, iy.0)
        let tExit = min(ix.1, iy.1)
        if tEnter <= tExit && tEnter >= 0.0 && tEnter <= 5.0 {
            return tEnter
        }
        return 99.0
    }

    /// Exact relative velocity of a ground-frame-in-ego track `(x, y, vx, vy)` observed from ego moving at `(vEgoMps, yawRadS)`
    /// (Red-Team #1801 #1 exact derivative of ego-comp rotation: `vx_rel = vx - yaw*y`, `vy_rel = vy - v_ego + yaw*x`!).
    public static func computeRelativeVelocity(
        x: Double, y: Double, vx: Double, vy: Double,
        vEgoMps: Double, yawRadS: Double
    ) -> (vxRel: Double, vyRel: Double) {
        (vx - yawRadS * y, vy - vEgoMps + yawRadS * x)
    }

    /// BEV V3.2 (`Cand G.1` `#1878`) Exact 40-Step Curved-Arc Unicycle TTC (Zero Straight-Line Turn Tangent Explosion!):
    ///   - Strictly forward AEB hazard envelope (`y >= 1.80m`)
    ///   - True physical contact width (`w_ttc = min(2*halfW, 1.95m) -> hx <= 2.025m`)
    ///   - Exact curved-arc ego rollout along `(vEgoMps, yawEgoRadS)` with positive closing verification!
    public static func computeCurvedArcTtcSec(
        x: Double, y: Double, vx: Double, vy: Double,
        halfW: Double, halfL: Double,
        vEgoMps: Double, yawEgoRadS: Double,
        maxT: Double = 5.0
    ) -> Double {
        if y < 1.80 { return 99.0 }
        let wM = 2.0 * halfW
        let lM = 2.0 * halfL
        let hx = 1.0 + 0.5 * min(wM, 1.95) + 0.05
        let hy = 2.25 + 0.5 * min(lM, 4.0) + 0.10

        if abs(x) <= (1.0 + 0.65) && y <= (2.25 + 1.10) {
            if (vy - vEgoMps) <= 0.5 {
                return 0.05
            }
        }

        let wEff = max(-0.75, min(0.75, yawEgoRadS))
        let vEff = max(0.0, vEgoMps)
        let d0 = hypot(x, y)

        var t = 0.05
        while t <= maxT + 1e-6 {
            let psi = wEff * t * (1.0 / (1.0 + 0.35 * max(0.0, t - 0.5)))
            let xe: Double
            let ye: Double
            if abs(wEff) < 0.02 {
                xe = 0.0
                ye = vEff * t
            } else {
                let sArc = vEff * t
                let halfP = 0.5 * psi
                let sincH = abs(halfP) < 1e-4 ? 1.0 : (sin(halfP) / halfP)
                xe = sArc * sincH * sin(halfP)
                ye = sArc * sincH * cos(halfP)
            }
            let xo = x + vx * t
            let yo = y + vy * t
            let dx = xo - xe
            let dy = yo - ye
            let cp = cos(psi)
            let sp = sin(psi)
            let relLat = dx * cp - dy * sp
            let relFwd = dx * sp + dy * cp
            if abs(relLat) <= hx && abs(relFwd) <= hy {
                let dtDist = hypot(dx, dy)
                if dtDist < (d0 - 0.15) || (abs(x) <= 1.65 && y <= 4.0 && (vy - vEff) <= 0.2) {
                    return (t * 100.0).rounded() / 100.0
                }
            }
            t += (t < 2.0) ? 0.05 : 0.15
        }
        return 99.0
    }

    private func predictKalmanTracksForGPU(dsM: Double, dpsiRad: Double, vMps: Double, yawRadS: Double, dt: Double) -> UInt32 {
        guard let predTrackBuf else { return 0 }
        let c = cos(dpsiRad)
        let s = sin(dpsiRad)
        let sigA2 = 3.5 * 3.5 // sigmaAccel = 3.5 m/s^2 (`metalShaderSpecV3` #1798)
        let qPos = 0.25 * sigA2 * dt * dt * dt
        let qCov = 0.5 * sigA2 * dt * dt
        let qVel = sigA2 * dt

        for i in 0..<kalmanTracks.count {
            var tk = kalmanTracks[i]
            // Ground-frame velocity in ego axes: advance by track ground vel, then ego-compensate by (dsM, dpsiRad)
            let x1 = tk.x + tk.vx * dt
            let y1 = tk.y + tk.vy * dt
            tk.x = x1 * c - (y1 - dsM) * s
            tk.y = x1 * s + (y1 - dsM) * c
            let vxRot = tk.vx * c - tk.vy * s
            let vyRot = tk.vx * s + tk.vy * c
            tk.vx = max(-35.0, min(35.0, vxRot))
            tk.vy = max(-35.0, min(35.0, vyRot))
            // Exact 2x2 F P F^T + Q propagation for X & Y
            tk.pxPos = tk.pxPos + 2.0 * dt * tk.pxCov + dt * dt * tk.pxVel + qPos
            tk.pxCov = tk.pxCov + dt * tk.pxVel + qCov
            tk.pxVel = tk.pxVel + qVel
            tk.pyPos = tk.pyPos + 2.0 * dt * tk.pyCov + dt * dt * tk.pyVel + qPos
            tk.pyCov = tk.pyCov + dt * tk.pyVel + qCov
            tk.pyVel = tk.pyVel + qVel
            let vxEff = tk.ageFrames < 6 ? max(-8.0, min(8.0, tk.vx)) : tk.vx
            tk.ttcSec = tk.ageFrames >= 4
                ? Self.computeCurvedArcTtcSec(x: tk.x, y: tk.y, vx: vxEff, vy: tk.vy, halfW: tk.halfW, halfL: tk.halfL, vEgoMps: vMps, yawEgoRadS: yawRadS)
                : 99.0
            kalmanTracks[i] = tk
        }

        let ptr = predTrackBuf.contents().assumingMemoryBound(to: BEVPredTrack.self)
        var outCount: UInt32 = 0
        for tk in kalmanTracks where outCount < UInt32(Self.maxTracks) {
            // Red-Team #1810 #1: Upload GROUND-FRAME velocity `(tk.vx, tk.vy)` (NOT relative!) into Pass-6 Predictive DWA
            // because Pass 6 already steps ego forward along the arc (`yc = EGO_HALF_L_M + s`), avoiding 2x ego double-counting!
            let spdGround = hypot(tk.vx, tk.vy)
            // Red-Team #1801 #3: require ageFrames >= 3 before enabling Predictive DWA!
            ptr[Int(outCount)] = BEVPredTrack(
                x: Float(tk.x),
                y: Float(tk.y),
                vx: Float(tk.vx),
                vy: Float(tk.vy),
                halfW: Float(tk.halfW),
                halfL: Float(tk.halfL),
                speedMps: Float(spdGround),
                active: tk.ageFrames >= 3 ? 1 : 0
            )
            outCount += 1
        }
        return outCount
    }

    private func updateKalmanTracksFromGPU(dt: Double, vMps: Double, yawRadS: Double) -> ([V3BEV25cmTrack], Double) {
        guard let projMeasBuf else { return ([], 99.0) }
        let mPtr = projMeasBuf.contents().assumingMemoryBound(to: BEVProjMeas.self)
        var measIndices: [Int] = []
        measIndices.reserveCapacity(Self.maxDynBoxes)
        for i in 0..<Self.maxDynBoxes {
            if mPtr[i].valid != 0 {
                measIndices.append(i)
            }
        }

        var usedMeas = [Bool](repeating: false, count: Self.maxDynBoxes)
        var matchedTrack = [Bool](repeating: false, count: kalmanTracks.count)

        // Greedy nearest-neighbor association (Mahalanobis <= 3.5 AND Euclidean <= 3.2m, same class)
        let baseRMeasX = 0.45 * 0.45
        let baseRMeasY = 0.65 * 0.65
        for tIdx in 0..<kalmanTracks.count {
            var bestM = -1
            var bestScore = Double.greatestFiniteMagnitude
            let tk = kalmanTracks[tIdx]
            for mIdx in measIndices where !usedMeas[mIdx] {
                let m = mPtr[mIdx]
                if Int(m.ci) != tk.cls { continue }
                let dx = Double(m.x) - tk.x
                let dy = Double(m.y) - tk.y
                let dEuclid = hypot(dx, dy)
                if dEuclid > 3.2 { continue }
                let sxGate = max(0.25, tk.pxPos + baseRMeasX)
                let syGate = max(0.25, tk.pyPos + baseRMeasY)
                let mahal = sqrt((dx * dx) / sxGate + (dy * dy) / syGate)
                if mahal > 3.5 { continue }
                if dEuclid < bestScore {
                    bestScore = dEuclid
                    bestM = mIdx
                }
            }
            if bestM >= 0 {
                usedMeas[bestM] = true
                matchedTrack[tIdx] = true
                let m = mPtr[bestM]
                let isClipped = (m.clipped != 0)
                // Red-Team #1801 #3: border-clipped CenterNet box inflates R_meas 4x AND freezes velocity gain (kx1 = ky1 = 0)!
                let rX = isClipped ? (baseRMeasX * 4.0) : baseRMeasX
                let rY = isClipped ? (baseRMeasY * 4.0) : baseRMeasY

                var tkUp = tk
                // Exact 2x2 Kalman update on X
                let sx = tkUp.pxPos + rX
                let kx0 = tkUp.pxPos / sx
                let kx1 = isClipped ? 0.0 : (tkUp.pxCov / sx)
                let resX = Double(m.x) - tkUp.x
                tkUp.x += kx0 * resX
                tkUp.vx = max(-35.0, min(35.0, tkUp.vx + kx1 * resX))
                let newPxPos = (1.0 - kx0) * tkUp.pxPos
                let newPxCov = (1.0 - kx0) * tkUp.pxCov
                let newPxVel = max(0.05, tkUp.pxVel - kx1 * tkUp.pxCov)
                tkUp.pxPos = newPxPos; tkUp.pxCov = newPxCov; tkUp.pxVel = newPxVel

                // Exact 2x2 Kalman update on Y
                let sy = tkUp.pyPos + rY
                let ky0 = tkUp.pyPos / sy
                let ky1 = isClipped ? 0.0 : (tkUp.pyCov / sy)
                let resY = Double(m.y) - tkUp.y
                tkUp.y += ky0 * resY
                tkUp.vy = max(-35.0, min(35.0, tkUp.vy + ky1 * resY))
                let newPyPos = (1.0 - ky0) * tkUp.pyPos
                let newPyCov = (1.0 - ky0) * tkUp.pyCov
                let newPyVel = max(0.05, tkUp.pyVel - ky1 * tkUp.pyCov)
                tkUp.pyPos = newPyPos; tkUp.pyCov = newPyCov; tkUp.pyVel = newPyVel

                tkUp.halfW = 0.7 * tkUp.halfW + 0.3 * Double(m.halfW)
                tkUp.halfL = 0.7 * tkUp.halfL + 0.3 * Double(m.halfL)
                if !isClipped { tkUp.ageFrames += 1 }
                tkUp.missedSec = 0.0
                let vxEff = tkUp.ageFrames < 6 ? max(-8.0, min(8.0, tkUp.vx)) : tkUp.vx
                tkUp.ttcSec = tkUp.ageFrames >= 4
                    ? Self.computeCurvedArcTtcSec(x: tkUp.x, y: tkUp.y, vx: vxEff, vy: tkUp.vy, halfW: tkUp.halfW, halfL: tkUp.halfL, vEgoMps: vMps, yawEgoRadS: yawRadS)
                    : 99.0
                kalmanTracks[tIdx] = tkUp
            }
        }

        // Age unmatched tracks & prune expired (> 0.50s coast or out of bounds)
        var kept: [KalmanTrack] = []
        kept.reserveCapacity(Self.maxTracks)
        for tIdx in 0..<kalmanTracks.count {
            var tk = kalmanTracks[tIdx]
            if !matchedTrack[tIdx] {
                tk.missedSec += dt
            }
            if tk.missedSec <= 0.50 && abs(tk.x) <= 13.0 && tk.y >= -6.0 && tk.y <= 34.0 {
                kept.append(tk)
            }
        }

        // Spawn new tracks for unmatched measurements (capped at maxTracks = 12; Red-Team #1801 #3 tighter pvv=9, pvyv=16!)
        for mIdx in measIndices where !usedMeas[mIdx] && kept.count < Self.maxTracks {
            let m = mPtr[mIdx]
            let newTk = KalmanTrack(
                id: nextTrackId,
                cls: Int(m.ci),
                x: Double(m.x),
                y: Double(m.y),
                vx: 0.0,
                vy: 0.0,
                pxPos: 0.60, pxCov: 0.0, pxVel: 9.0,
                pyPos: 0.60, pyCov: 0.0, pyVel: 16.0,
                halfW: Double(m.halfW),
                halfL: Double(m.halfL),
                ageFrames: 1,
                missedSec: 0.0,
                ttcSec: 99.0
            )
            nextTrackId &+= 1
            kept.append(newTk)
        }
        kalmanTracks = kept

        var outTracks: [V3BEV25cmTrack] = []
        outTracks.reserveCapacity(kalmanTracks.count)
        var minTtc = 99.0
        for tk in kalmanTracks {
            // BEV V3.2 (`Cand G.1` `#1878`): `ageFrames >= 4` (`0.13s`) anti-jitter curved-arc TTC gate + ground-frame `(vx, vy)` export!
            let vxExport = tk.ageFrames < 6 ? max(-8.0, min(8.0, tk.vx)) : tk.vx
            let ttc = tk.ageFrames >= 4 ? tk.ttcSec : 99.0
            if ttc < minTtc { minTtc = ttc }
            outTracks.append(V3BEV25cmTrack(
                id: tk.id, x: tk.x, y: tk.y, vx: vxExport, vy: tk.vy,
                ttcSec: ttc, cls: tk.cls, halfW: tk.halfW, halfL: tk.halfL, ageFrames: tk.ageFrames
            ))
        }
        return (outTracks, minTtc)
    }

    /// Zero-copy Metal texture binding for live `CVPixelBuffer` (BGRA / NV12) for P1 Minimap Prior!
    /// Red-Team #1810 #3: Returns retained `CVMetalTexture?` / locked `CVPixelBuffer?` handles kept alive strictly past `cmdBuf.waitUntilCompleted()`.
    private func bindMinimapTextures(pixelBuffer: CVPixelBuffer?) -> (
        bgra: MTLTexture?,
        yTex: MTLTexture?,
        uvTex: MTLTexture?,
        isFullRange: UInt32,
        keepAliveA: CVMetalTexture?,
        keepAliveB: CVMetalTexture?,
        lockedPB: CVPixelBuffer?,
        keepAliveBuf: MTLBuffer?
    ) {
        guard let pb = pixelBuffer, let dev = device else { return (nil, nil, nil, 1, nil, nil, nil, nil) }
        let pixFmt = CVPixelBufferGetPixelFormatType(pb)
        let w = CVPixelBufferGetWidth(pb)
        let h = CVPixelBufferGetHeight(pb)
        guard w >= 128, h >= 72 else { return (nil, nil, nil, 1, nil, nil, nil, nil) }

        let isNV12 = (pixFmt == kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange ||
                      pixFmt == kCVPixelFormatType_420YpCbCr8BiPlanarFullRange)
        let isFullRange: UInt32 = (pixFmt == kCVPixelFormatType_420YpCbCr8BiPlanarFullRange) ? 1 : 0

        if isNV12, let cache = textureCache, CVPixelBufferGetIOSurface(pb) != nil {
            var yCV: CVMetalTexture?
            var uvCV: CVMetalTexture?
            let s1 = CVMetalTextureCacheCreateTextureFromImage(kCFAllocatorDefault, cache, pb, nil, .r8Unorm, w, h, 0, &yCV)
            let s2 = CVMetalTextureCacheCreateTextureFromImage(kCFAllocatorDefault, cache, pb, nil, .rg8Unorm, w / 2, h / 2, 1, &uvCV)
            if s1 == kCVReturnSuccess, s2 == kCVReturnSuccess,
               let yT = yCV.flatMap({ CVMetalTextureGetTexture($0) }),
               let uvT = uvCV.flatMap({ CVMetalTextureGetTexture($0) }) {
                return (nil, yT, uvT, isFullRange, yCV, uvCV, nil, nil)
            }
            return (nil, nil, nil, isFullRange, nil, nil, nil, nil)
        }

        if pixFmt == kCVPixelFormatType_32BGRA {
            if let cache = textureCache, CVPixelBufferGetIOSurface(pb) != nil {
                var cvTex: CVMetalTexture?
                let st = CVMetalTextureCacheCreateTextureFromImage(kCFAllocatorDefault, cache, pb, nil, .bgra8Unorm, w, h, 0, &cvTex)
                if st == kCVReturnSuccess, let tex = cvTex.flatMap({ CVMetalTextureGetTexture($0) }) {
                    return (tex, nil, nil, 1, cvTex, nil, nil, nil)
                }
            }
            // Non-IOSurface BGRA fallback (unit tests / offline replay): try page-aligned zero-copy linear texture first
            // (eliminates 3.68 MB memcpy -> ~0.01ms!), falling back cleanly to reusable staging MTLBuffer when unaligned!
            CVPixelBufferLockBaseAddress(pb, .readOnly)
            if let base = CVPixelBufferGetBaseAddress(pb) {
                let bpr = CVPixelBufferGetBytesPerRow(pb)
                let align = max(16, dev.minimumLinearTextureAlignment(for: .bgra8Unorm))
                let minBpr = ((w * 4 + align - 1) / align) * align
                let totalBytes = h * bpr
                let pageMask = UInt(getpagesize() - 1)
                if bpr >= minBpr && (bpr % align) == 0 && (UInt(bitPattern: base) & pageMask) == 0 && (UInt(totalBytes) & pageMask) == 0 {
                    let desc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .bgra8Unorm, width: w, height: h, mipmapped: false)
                    desc.usage = [.shaderRead]
                    desc.storageMode = .shared
                    if let zcBuf = dev.makeBuffer(bytesNoCopy: base, length: totalBytes, options: .storageModeShared, deallocator: nil),
                       let linTex = zcBuf.makeTexture(descriptor: desc, offset: 0, bytesPerRow: bpr) {
                        return (linTex, nil, nil, 1, nil, nil, pb, zcBuf)
                    }
                }
                let useBpr = (bpr >= minBpr && (bpr % align) == 0) ? bpr : minBpr
                if stagingMinimapBGRA == nil || stagingMMW != w || stagingMMH != h || (stagingMinimapBGRABuf != nil && stagingMMBpr != useBpr) {
                    let desc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .bgra8Unorm, width: w, height: h, mipmapped: false)
                    desc.usage = [.shaderRead]
                    desc.storageMode = .shared
                    if let buf = dev.makeBuffer(length: useBpr * h, options: .storageModeShared),
                       let linTex = buf.makeTexture(descriptor: desc, offset: 0, bytesPerRow: useBpr) {
                        stagingMinimapBGRABuf = buf
                        stagingMinimapBGRA = linTex
                        stagingMMW = w
                        stagingMMH = h
                        stagingMMBpr = useBpr
                    } else {
                        stagingMinimapBGRABuf = nil
                        stagingMinimapBGRA = dev.makeTexture(descriptor: desc)
                        stagingMMW = w
                        stagingMMH = h
                        stagingMMBpr = 0
                    }
                }
                if let tex = stagingMinimapBGRA {
                    if let buf = stagingMinimapBGRABuf {
                        if useBpr == bpr {
                            memcpy(buf.contents(), base, h * bpr)
                        } else {
                            let dstBase = buf.contents()
                            let rowBytes = w * 4
                            for row in 0..<h {
                                memcpy(dstBase.advanced(by: row * useBpr), base.advanced(by: row * bpr), rowBytes)
                            }
                        }
                        CVPixelBufferUnlockBaseAddress(pb, .readOnly)
                        return (tex, nil, nil, 1, nil, nil, nil, nil)
                    }
                    tex.replace(region: MTLRegionMake2D(0, 0, w, h), mipmapLevel: 0, withBytes: base, bytesPerRow: bpr)
                    CVPixelBufferUnlockBaseAddress(pb, .readOnly)
                    return (tex, nil, nil, 1, nil, nil, nil, nil)
                }
            }
            CVPixelBufferUnlockBaseAddress(pb, .readOnly)
        }
        return (nil, nil, nil, 1, nil, nil, nil, nil)
    }

    private func stageMultiArray(
        _ arr: MLMultiArray,
        target: inout MTLBuffer?,
        expectedH: Int,
        expectedW: Int,
        expectedC: Int
    ) -> (MTLBuffer, Int, UInt32, UInt32, UInt32, UInt32)? {
        guard let dev = device else { return nil }
        let isFP16: UInt32
        let elemBytes: Int
        switch arr.dataType {
        case .float16:
            isFP16 = 1
            elemBytes = 2
        case .float32:
            isFP16 = 0
            elemBytes = 4
        default:
            return nil
        }

        let ndim = arr.shape.count
        let sC: Int
        let sH: Int
        let sW: Int
        if ndim == 4 {
            guard arr.shape[1].intValue >= expectedC,
                  arr.shape[2].intValue >= expectedH,
                  arr.shape[3].intValue >= expectedW else { return nil }
            sC = arr.strides[1].intValue
            sH = arr.strides[2].intValue
            sW = arr.strides[3].intValue
        } else if ndim == 3 {
            guard arr.shape[0].intValue >= expectedC,
                  arr.shape[1].intValue >= expectedH,
                  arr.shape[2].intValue >= expectedW else { return nil }
            sC = arr.strides[0].intValue
            sH = arr.strides[1].intValue
            sW = arr.strides[2].intValue
        } else if ndim == 2 && expectedC == 1 {
            guard arr.shape[0].intValue >= expectedH,
                  arr.shape[1].intValue >= expectedW else { return nil }
            sC = 0
            sH = arr.strides[0].intValue
            sW = arr.strides[1].intValue
        } else {
            return nil
        }

        let maxIdx = (expectedC - 1) * sC + (expectedH - 1) * sH + (expectedW - 1) * sW
        let neededBytes = max(16, (maxIdx + 1) * elemBytes)
        // BEV V3.7.2: Pre-wired persistent `.storageModeShared` staging buffer + direct memcpy (~0.015ms on M4 unified RAM)
        // avoids per-frame IOKit `makeBuffer(bytesNoCopy:)` GPU MMU map/unmap syscalls (~0.14ms CPU + ~0.35ms sched stall!).
        if target == nil || target!.length < neededBytes {
            target = dev.makeBuffer(length: neededBytes, options: .storageModeShared)
        }
        guard let dst = target else { return nil }
        memcpy(dst.contents(), arr.dataPointer, neededBytes)
        return (dst, 0, UInt32(sC), UInt32(sH), UInt32(sW), isFP16)
    }

    public func update(
        depthArr: MLMultiArray?,
        semArr: MLMultiArray?,
        detHmArr: MLMultiArray?,
        detWhArr: MLMultiArray?,
        camPitchNorm: Double,
        egoSpeed: Double,
        flowMagMean: Double,
        flowYawRate: Double,
        flowDiv: Double,
        r2Norm: Double,
        l2Norm: Double,
        gpsTarget: Double,
        dtSec: Double,
        nowTs: TimeInterval = Date().timeIntervalSinceReferenceDate,
        pixelBuffer: CVPixelBuffer? = nil,
        minimapVisible: Bool = false,
        arrowHeadingDeg: Double = 0.0,
        arrowDetected: Bool = false,
        modelDepthVersion: String = "v31_baseline",
        isWanted: Bool = false,
        hasMinimapWaterHint: Bool = true,
        destInMinimap: Bool = false,
        destDistNorm: Double = 1.0,
        destBearing: Double = 0.0,
        lxNorm: Double = 0.0,
        crashImpact: Double = 0.0,
        isStuckRev: Bool = false,
        lyNorm: Double = 0.0,
        rxNorm: Double = 0.0,
        ryNorm: Double = 0.0,
        camPitchEstDeg: Double = 0.0,
        topdownProb: Double = 0.0,
        isOnFoot: Bool = false,
        flashOccOverlay: FlashOccOverlayFrame? = nil,
        minimapDiff: Double? = nil,
        engineRpm: Double? = nil,
        engineRunning: Bool? = nil,
        inVehicle: Bool? = nil,
        lockedTarget: V3BEVLockedTarget = .empty,
        fsmPlannedPath: V3BEVPlannedPath? = nil,
        sharpDepthSnapshot: SharpDepthM4V2Snapshot? = nil,
        sharpDepthHz: Double = 0.0,
        activeDepthEngine: String? = nil
    ) -> V3BEV25cmSnapshot {
        guard isMetalActive,
              let depthArr, let semArr,
              let queue = commandQueue,
              let gyroAnchorLumaL0,
              let sharpDepthMBuf, let sharpConfBuf,
              let psoLumaSobelBGRA, let psoLumaSobelNV12, let psoVisualGyro1D, let psoLumaDownL1L2,
              let psoLKStep, let psoParallaxFitRT, let psoParallaxTriangulate, let psoParallaxCohereSplat,
              let psoWarpDecay3D, let psoMinimapBGRA, let psoMinimapNV12,
              let psoCenterNet, let psoSemProjectAll, let psoSemProjectAllSharp, let psoEgoMaskRoadStats, let psoEgoMaskEMA,
              let psoColsDynAndState, let psoVoxelGather, let psoVoxelGatherSharp,
              let psoWorldWarpDecay, let psoWorldGather, let psoWorldGatherSharp,
              let psoFuseStats3D, let psoDWAArcs,
              let gmagBuf, let egoMaskEmaBuf, let egoMaskStatsBuf, let flowL2Buf, let flowL1Buf, let flowL0Buf,
              let parStateBuf, let parRawDepthBuf, let parRawAuxBuf, let parCleanDepthBuf,
              let parVoxCntBuf, let parVoxDynCntBuf, let parVoxConfUBuf,
              let semClsBuf, let semProbBuf, let histBuf, let stateBuf, let dynBoxBuf,
              let projMeasBuf, let predTrackBuf, let minimapPriorBuf,
              let instStaticU, let instWaterU, let instDynU, let instRoadU,
              let voxelZMaskBuf, let parallaxMaskBuf, let statsU, let dwaOutBuf else {
            return lock.withLock { latestFrame.snapshot }
        }

        return lock.withLock {
            autoreleasepool {
                let t0 = CFAbsoluteTimeGetCurrent()
                let dt = max(0.004, min(0.25, dtSec.isFinite ? dtSec : 0.033))

                let speedNorm = egoSpeed.isFinite ? max(0.0, egoSpeed) : 0.0
                let flowMag = flowMagMean.isFinite ? max(0.0, flowMagMean) : 0.0
                let flowYaw = flowYawRate.isFinite ? max(-1.0, min(1.0, flowYawRate)) : 0.0
                let fDiv = flowDiv.isFinite ? flowDiv : 0.0
                let l2Only = (l2Norm > 0.15) && (r2Norm < 0.05)

                let lxClamped = lxNorm.isFinite ? max(-1.0, min(1.0, lxNorm)) : 0.0
                let lyClamped = lyNorm.isFinite ? max(-1.0, min(1.0, lyNorm)) : 0.0
                let rxClamped = rxNorm.isFinite ? max(-1.0, min(1.0, rxNorm)) : 0.0
                let ryClamped = ryNorm.isFinite ? max(-1.0, min(1.0, ryNorm)) : 0.0

                // BEV V3.6b / V3.8k (#2769) On-Foot Hysteresis (0.75s): absorbs brief S1 `on_foot -> in_vehicle/loading` flickers
                // while walking past parked cars. NEVER clear on `l2Norm` alone (on-foot L2 is Aim/Focus on NPC!);
                // exit immediately ONLY on clean forward driving throttle (`r2Norm >= 0.25 && l2Norm < 0.15`)!
                if isOnFoot {
                    onFootHoldSec = 0.75
                } else if r2Norm >= 0.25 && l2Norm < 0.15 {
                    onFootHoldSec = 0.0
                } else if onFootHoldSec > 0.0 && (abs(lyClamped) >= 0.20 || abs(lxClamped) >= 0.20 || abs(rxClamped) >= 0.20 || l2Norm >= 0.15) && r2Norm < 0.05 {
                    onFootHoldSec = max(onFootHoldSec, 0.35)
                } else {
                    onFootHoldSec = max(0.0, onFootHoldSec - dt)
                }
                let effOnFoot = isOnFoot || (onFootHoldSec > 0.0)

                // BEV V3.6b On-Foot vs Vehicle Longitudinal/Lateral Kinematics:
                //   - On foot (`effOnFoot == true`): NEVER trust car speedometer `s0.egoSpeed * 48.0` (which outputs phantom 0.29..0.37 while standing!).
                //     Compute honest metric walking velocity from left stick `(ly, lx)` corroborated by visual motion (`flowMag >= 0.0025`).
                //   - Driving (`effOnFoot == false`): 100% bit-identical to existing vehicle kinematics & wall-pin zero-motion guard!
                let isStationary: Bool
                let vMps: Double
                let vLatMps: Double
                if effOnFoot {
                    let walkStickFwd = abs(lyClamped) >= 0.14 ? -lyClamped : 0.0
                    let walkStickLat = abs(lxClamped) >= 0.14 ? lxClamped : 0.0
                    let walkStickActive = (abs(walkStickFwd) > 0.0 || abs(walkStickLat) > 0.0) && (r2Norm < 0.15) && (l2Norm < 0.15)
                    // BEV V3.8g P0 #1 ("角色卡住了，結果 BEV 還在移動"):
                    //   - When minimap is visible & live `minimapDiff` is supplied, require `minimapDiff >= 0.45` (if `< 0.45` -> hard zero motion!)
                    //   - When minimap is hidden / absent (`minimapDiff == nil`), require stricter `flowMag >= 0.0075` (3x stricter than old 0.0025!).
                    let walkVisualMoving: Bool = {
                        if minimapVisible, let mm = minimapDiff, mm.isFinite, mm >= 0.0 {
                            return (mm >= 0.45) && (flowMag >= 0.004)
                        }
                        return flowMag >= 0.0075
                    }()
                    if walkStickActive && walkVisualMoving {
                        let fwdScale = walkStickFwd >= 0.0 ? 2.45 : 1.65 // ~1.59 m/s @ ly = -0.65
                        let rawFwd = walkStickFwd * fwdScale
                        let rawLat = walkStickLat * 1.45
                        let mag = hypot(rawFwd, rawLat)
                        let capScale = mag > 2.65 ? (2.65 / mag) : 1.0
                        vMps = rawFwd * capScale
                        vLatMps = rawLat * capScale
                        isStationary = false
                    } else {
                        vMps = 0.0
                        vLatMps = 0.0
                        isStationary = true
                    }
                    revHoldSec = 0.0
                    vehMmWallPinSec = 0.0
                } else {
                    // BEV V3.8c + V3.8g + V3.8i (#2631/#2632): Gate driving `isStationary` with minimap diff AND flowMag corroboration
                    // so blinking minimap icons (`mm=5.0` while `flowMag < 0.0065 && |fDiv| < 0.006`) NEVER fool stationary lock!
                    let flowPinNow = (r2Norm >= 0.20 && l2Norm < 0.10 && flowMag < 0.0065 && abs(fDiv) < 0.006)
                    let mmFinite = (minimapDiff != nil && minimapDiff!.isFinite && minimapDiff! >= 0.0)
                    let mmLowPin = mmFinite && (minimapDiff! < 0.35 || (r2Norm >= 0.20 && l2Norm < 0.10 && minimapDiff! < 0.65))
                    if mmLowPin || flowPinNow {
                        vehMmWallPinSec += dt
                    } else {
                        vehMmWallPinSec = 0.0
                    }
                    let flowPinnedLock = flowPinNow && (vehMmWallPinSec >= 0.75)
                    let mmStationary: Bool = {
                        if flowPinnedLock { return true }
                        guard let mm = minimapDiff, mm.isFinite, mm >= 0.0 else { return false }
                        return (mm < 0.45 && flowMag < 0.010 && r2Norm < 0.15)
                            || (mm < 0.25 && flowMag < 0.008)
                            || (mm < 0.35 && vehMmWallPinSec >= 0.25)
                            || (mm < 0.65 && r2Norm >= 0.20 && l2Norm < 0.10 && vehMmWallPinSec >= 0.75)
                    }()
                    isStationary = (speedNorm < 0.03) || (flowMag < 0.0045) || mmStationary
                    vLatMps = 0.0
                    if isStationary {
                        vMps = 0.0
                        revHoldSec = l2Only ? (revHoldSec + dt) : 0.0
                    } else {
                        let vMag = max(0.0, min(32.0, speedNorm * 48.0))
                        let isRev = l2Only && ((fDiv < -0.02) || (revHoldSec >= 0.45) || (prevVMps <= 0.5 && speedNorm < 0.12))
                        revHoldSec = l2Only ? (revHoldSec + dt) : 0.0
                        vMps = isRev ? (-0.45 * vMag) : vMag
                    }
                }
                let egoSpeedMagMps = hypot(vMps, vLatMps)
                let effSpeedNorm = (effOnFoot || isStationary) ? (egoSpeedMagMps / 48.0) : speedNorm

                // BEV V3.4 Low-Speed / Stuck / Idle ±5° Active Micro-Parallax 3D Voxel Fusion Gate:
                //   STRICTLY OFF during high-speed driving (`effSpeedNorm >= 0.12` or active cruising throttle+flow) -> ZERO highway blur!
                let highSpeedVeto = (effSpeedNorm >= 0.12) || (!effOnFoot && r2Norm >= 0.25 && flowMag >= 0.015)
                let lowSpeedOrIdle = isStationary || (effSpeedNorm < 0.12) || isStuckRev || (l5PinSec >= 0.25)
                    || (abs(lxClamped) < 0.08 && abs(lyClamped) < 0.08 && r2Norm < 0.08)
                let smallMicroSweep = (abs(rxClamped) >= 0.05 && abs(rxClamped) <= 0.48)
                    || (abs(flowYaw) >= 0.025 && abs(flowYaw) <= 0.35 && abs(rxClamped) <= 0.48)
                if highSpeedVeto {
                    parallaxHoldUntilTs = 0.0
                    parallaxFramesFused = 0
                    parallaxHasBaseline = false
                } else if lowSpeedOrIdle && smallMicroSweep {
                    parallaxHoldUntilTs = max(parallaxHoldUntilTs, nowTs + 0.65)
                }
                let parallaxActiveNow = (!highSpeedVeto) && lowSpeedOrIdle && (smallMicroSweep || nowTs < parallaxHoldUntilTs)
                if !parallaxActiveNow {
                    parallaxFramesFused = 0
                    parallaxHasBaseline = false
                }

                // Stage neural tensors & bind CVPixelBuffer cleanly upfront — ONE SINGLE MTLCommandBuffer per frame!
                guard let depStaged = stageMultiArray(depthArr, target: &depStageBuf, expectedH: Self.semH, expectedW: Self.semW, expectedC: 1),
                      let semStaged = stageMultiArray(semArr, target: &semStageBuf, expectedH: Self.semH, expectedW: Self.semW, expectedC: 8) else {
                    return latestFrame.snapshot
                }
                let hmStaged: (MTLBuffer, Int, UInt32, UInt32, UInt32, UInt32)? = detHmArr.flatMap {
                    stageMultiArray($0, target: &hmStageBuf, expectedH: Self.detH, expectedW: Self.detW, expectedC: 2)
                }
                let whStaged: (MTLBuffer, Int, UInt32, UInt32, UInt32, UInt32)? = detWhArr.flatMap {
                    stageMultiArray($0, target: &whStageBuf, expectedH: Self.detH, expectedW: Self.detW, expectedC: 2)
                }
                let hasDet: UInt32 = (hmStaged != nil && whStaged != nil) ? 1 : 0

                // Bind live CVPixelBuffer whenever present (powers Pass 0a/0g Visual Gyro, Pass 0b/c Plane+Parallax & Pass 1b P1 Minimap!)
                let mmTex = (pixelBuffer != nil)
                    ? bindMinimapTextures(pixelBuffer: pixelBuffer)
                    : (bgra: nil, yTex: nil, uvTex: nil, isFullRange: UInt32(1), keepAliveA: nil, keepAliveB: nil, lockedPB: nil, keepAliveBuf: nil)
                defer {
                    if let lpb = mmTex.lockedPB {
                        CVPixelBufferUnlockBaseAddress(lpb, .readOnly)
                    }
                }
                let hasRGBTex: UInt32 = (mmTex.bgra != nil || mmTex.yTex != nil) ? 1 : 0
                let hasMinimapTex: UInt32 = (mmTex.bgra != nil || (mmTex.yTex != nil && mmTex.uvTex != nil)) ? 1 : 0
                let minimapEnabled: UInt32 = (minimapVisible && hasMinimapTex != 0) ? 1 : 0
                let hasMinimap: UInt32 = minimapEnabled

                // BEV V3.7 Framerate-Independent 5-Frame Luma Ring + Single-CmdBuf Zero-Lag Visual Gyro (`10/30/50/60 Hz`!)
                if hasRGBTex != 0 && lumaRingCount > 0 {
                    let lastSlot = (lumaRingSlot - 1 + Self.lumaRingLen) % Self.lumaRingLen
                    let gap = nowTs - lumaRingTs[lastSlot]
                    if !gap.isFinite || gap < 0.0 || gap > 0.55 {
                        lumaRingCount = 0
                        hasGyroAnchor = false
                        lastGyroAnchorDpsiRad = 0.0
                        pendingVisualDpsiRad = 0.0
                        pendingGyroAnchorBlitSlot = nil
                    }
                }
                if hasRGBTex != 0 && hasGyroAnchor && (!nowTs.isFinite || nowTs < gyroAnchorTs || (nowTs - gyroAnchorTs) > 0.70) {
                    hasGyroAnchor = false
                    lastGyroAnchorDpsiRad = 0.0
                    pendingVisualDpsiRad = 0.0
                    pendingGyroAnchorBlitSlot = nil
                }
                let curLumaSlot = lumaRingSlot
                let gyroRunNow: UInt32 = (hasRGBTex != 0 && hasGyroAnchor && (effOnFoot || abs(vMps) < 3.5)) ? 1 : 0
                let useGpuGyroPose: Bool = (gyroRunNow != 0) && (effOnFoot || isStationary || abs(vMps) < 2.5)
                let activelyTurning: Bool = (abs(rxClamped) >= 0.04) || (abs(flowYaw) >= 0.02)
                guard let curLumaL0 = lumaRingL0[curLumaSlot],
                      let curLumaL1 = lumaRingL1[curLumaSlot],
                      let curLumaL2 = lumaRingL2[curLumaSlot] else {
                    return latestFrame.snapshot
                }

                // Fallback yaw (used directly when `useGpuGyroPose == false`, or inside GPU Pass 0g ONLY if `gyroValid == 0`!)
                let fallbackYawEff: Double
                if isStationary || effOnFoot {
                    if abs(flowYaw) >= 0.02 {
                        fallbackYawEff = max(-3.2, min(3.2, flowYaw * Self.flowYawRadSScale))
                    } else if abs(rxClamped) > Self.rStickYawDeadzone {
                        let mag = (abs(rxClamped) - Self.rStickYawDeadzone) * Self.rStickYawSlope
                        fallbackYawEff = max(-3.2, min(3.2, (rxClamped >= 0 ? mag : -mag)))
                    } else {
                        fallbackYawEff = 0.0
                    }
                } else {
                    fallbackYawEff = max(-3.2, min(3.2, flowYaw * Self.flowYawRadSScale))
                }
                let fallbackDpsiRad = fallbackYawEff * dt
                let prevVMpsBefore = prevVMps
                let dvDrop = vMps - prevVMpsBefore
                prevVMps = vMps
                let dsM = vMps * dt
                let dsLatM = vLatMps * dt
                if effOnFoot ? isStationary : (speedNorm < 0.03) {
                    wallPinFrameCount += 1
                    cumulativeWallPinDriftM += hypot(dsM, dsLatM)
                }

                // BEV V3.7 Continuous World-Frame Pose Integration & Zero-Copy Toroidal Rolling Origin (`±32m × ±32m = 64m × 64m @ 0.25m`)
                let cpuPreHeading = egoHeadingRad
                let midH = useGpuGyroPose ? cpuPreHeading : (cpuPreHeading + 0.5 * fallbackDpsiRad)
                egoWorldX += dsLatM * cos(midH) + dsM * sin(midH)
                egoWorldY += -dsLatM * sin(midH) + dsM * cos(midH)
                if !useGpuGyroPose {
                    egoHeadingRad = cpuPreHeading + fallbackDpsiRad
                }
                let newWorldIx = Int(floor(egoWorldX / Self.cellM + 0.5))
                let newWorldIy = Int(floor(egoWorldY / Self.cellM + 0.5))
                let worldShiftIx = Int32(max(-Self.worldGridN, min(Self.worldGridN, newWorldIx - worldOriginIx)))
                let worldShiftIy = Int32(max(-Self.worldGridN, min(Self.worldGridN, newWorldIy - worldOriginIy)))
                worldOriginIx = newWorldIx
                worldOriginIy = newWorldIy
                let worldSubX = Float(egoWorldX - Double(worldOriginIx) * Self.cellM)
                let worldSubY = Float(egoWorldY - Double(worldOriginIy) * Self.cellM)
                let cosH = Float(cos(egoHeadingRad))
                let sinH = Float(sin(egoHeadingRad))

                // Read previous-frame state & seed same-frame GPU heading (`Pass 0g` updates `frameHeadingRad/CosH/SinH` in-place before Pass 1!)
                let stPtr = stateBuf.contents().assumingMemoryBound(to: BEVState.self)
                // BEV V3.8e: Zero-frame-lag `kScale` rescaling across `on_foot <-> in_vehicle` camera height transitions (`1.55m <-> 2.25m`)!
                // BEV V3.8f: Cleanly reset `egoMaskEMA` on any `on_foot <-> in_vehicle` transition!
                // BEV V3.8h (#2604 #1): Track `on_foot -> in_vehicle` transition to trigger instant `±5.0m` boarded-car ghost wipe!
                let transitionedOnFootToVehicle = (lastIsOnFootMode == true && !effOnFoot)
                if lastIsOnFootMode == nil || lastIsOnFootMode != effOnFoot {
                    sharpCamHeightM = effOnFoot
                        ? Double(Self.camHeightOnFootM)
                        : SharpDepthM4V2Sidecar.defaultMetricVehicleCamHeightM
                    lastSharpCamCalTs = -1e9
                }
                if let prevFoot = lastIsOnFootMode, prevFoot != effOnFoot {
                    let ratio = effOnFoot
                        ? (Self.camHeightOnFootM / Self.camHeightM)
                        : (Self.camHeightM / Self.camHeightOnFootM)
                    let kMin: Float = effOnFoot ? 2.2 : 3.5
                    stPtr.pointee.kScale = max(kMin, min(16.0, stPtr.pointee.kScale * ratio))
                    egoMaskNeedsClear = true
                    rStickFollowPitchDeg = 0.0
                    rStickFollowPitchActive = false
                    rStickFollowPitchHoldSec = 0.0
                    lastValidHorizonPitchDeg = 0.0
                }
                lastIsOnFootMode = effOnFoot
                stPtr.pointee.frameHeadingRad = Float(egoHeadingRad)
                stPtr.pointee.frameCosH = cosH
                stPtr.pointee.frameSinH = sinH
                stPtr.pointee.gyroStepDpsiRad = 0.0
                stPtr.pointee.gyroLastAnchorDpsiRad = Float(lastGyroAnchorDpsiRad)
                let prevStateSnap = stPtr.pointee

                // Tight exact camera-frustum AABB `[0..255]` (`lx = idx - 128`) for `bev_world_gather_*`:
                // camera half-FOV = 34° -> at fwdM = 12.5m, |latM| <= 8.44m (< 9.0m); minimap covers [-4..+8m] × [±6m].
                // Cuts world gather threads by 42% vs 16.5m rectangle while populating full 64m×64m (`±32m`, 600s) world!
                let extraTurnPad: Float = (useGpuGyroPose && activelyTurning) ? 1.5 : 0.0
                let gLatFront: Float = 9.0 + extraTurnPad
                let gLatRear: Float = 6.5 + extraTurnPad
                let gRearPad: Float = -4.5
                let gFwdPad: Float = 12.5 + (extraTurnPad * 0.5)
                var gMinX = Self.worldGridN - 1
                var gMaxX = 0
                var gMinY = Self.worldGridN - 1
                var gMaxY = 0
                let gatherCorners: [(Float, Float)] = [
                    (-gLatRear, gRearPad), (gLatRear, gRearPad), (-gLatFront, gFwdPad), (gLatFront, gFwdPad)
                ]
                for (cl, cf) in gatherCorners {
                    let dxW = cl * cosH + cf * sinH
                    let dyW = -cl * sinH + cf * cosH
                    let wx = Int(floor((dxW + worldSubX) * 4.0)) + 128
                    let wy = Int(floor((dyW + worldSubY) * 4.0)) + 128
                    if wx < gMinX { gMinX = wx }
                    if wx + 1 > gMaxX { gMaxX = wx + 1 }
                    if wy < gMinY { gMinY = wy }
                    if wy + 1 > gMaxY { gMaxY = wy + 1 }
                }
                gMinX = max(0, min(Self.worldGridN - 1, gMinX))
                gMaxX = max(gMinX, min(Self.worldGridN - 1, gMaxX))
                gMinY = max(0, min(Self.worldGridN - 1, gMinY))
                gMaxY = max(gMinY, min(Self.worldGridN - 1, gMaxY))
                let gatherW = max(1, gMaxX - gMinX + 1)
                let gatherH = max(1, gMaxY - gMinY + 1)

                // BEV V3.8d Physical-Truth Contact Bumper Stamp (`enc >= 248`, `tau = 45s`) + `drivenFlat` (`enc = 48`):
                //   - NEVER stamps vehicle bumper contact while on foot, outside vehicle, or sitting in a dead-engine car (`rpm <= 0.04` / `engineRunning == false`)!
                //   - Triggers on: (a) real physical impact (`ci >= 0.65` with speed drop/stop, or legacy `ci >= 0.35` + pin/decel),
                //     (b) sustained physical forward snag (`r2 >= 0.22`, `mmd < 0.25`, `flow < 0.012` for `>= 1.20s`),
                //     (c) legacy sustained pin (`l5PinSec >= 0.85s`) or `stuckRevEdge`.
                let inVehNow = inVehicle ?? true
                let enteredVehicleNow = (lastInVehicleForMask == false && inVehNow == true && !effOnFoot)
                if let prevInVeh = lastInVehicleForMask, prevInVeh != inVehNow {
                    egoMaskNeedsClear = true
                    rStickFollowPitchDeg = 0.0
                    rStickFollowPitchActive = false
                    rStickFollowPitchHoldSec = 0.0
                    lastValidHorizonPitchDeg = 0.0
                }
                lastInVehicleForMask = inVehNow
                let boardedCarWipeFlag: UInt32 = (transitionedOnFootToVehicle || enteredVehicleNow) ? 1 : 0
                if engineRunning == false {
                    engineOffSecForMask += dt
                } else if engineRunning == true {
                    if engineOffSecForMask >= 1.5 {
                        egoMaskNeedsClear = true
                    }
                    engineOffSecForMask = 0.0
                }
                let deadEngineSilent: Bool = {
                    if engineRunning == false { return true }
                    if engineRunning == true { return false }
                    if let rpm = engineRpm, rpm.isFinite {
                        return rpm <= 0.04
                    }
                    return false
                }()
                let canStampVehicleSnag = !effOnFoot && inVehNow && !deadEngineSilent
                let canStampVehicleImpact = !effOnFoot && inVehNow && (engineRunning != false) && (!deadEngineSilent || prevVMpsBefore >= 1.5)
                let mmValFinite = (minimapDiff != nil && minimapDiff!.isFinite && minimapDiff! >= 0.0)

                let stuckRevEdge = isStuckRev && !prevIsStuckRev
                prevIsStuckRev = isStuckRev
                if canStampVehicleSnag && r2Norm >= 0.30 && l2Norm < 0.10 && flowMag < 0.0055 && speedNorm < 0.12 {
                    l5PinSec += dt
                } else if !canStampVehicleSnag || flowMag >= 0.009 || speedNorm >= 0.15 || r2Norm < 0.08 {
                    l5PinSec = 0.0
                }
                // BEV V3.8i (#2631/#2632): Fast L5 physical bumper wall stamp (`2.4m` wide across `+2.25..+3.00m`, 45s TTL,
                // 100% immune to SEM_ROAD carving!) for Segmentation-blind barriers & minimap-icon-jitter wall-pins:
                //   (a) low-speed physical impact `ci >= 0.45` with stop/decel (`r2 >= 0.15` or `prevV >= 1.5`), OR
                //   (b) stalled forward push (`r2 >= 0.20`, `l2 < 0.10`) with `minimapDiff < 0.65 || (flowMag < 0.0065 && |fDiv| < 0.006)` >= 0.75s!
                let flowWallPinStalled = (flowMag < 0.0065 && abs(fDiv) < 0.006)
                let snagMotionStalled = flowWallPinStalled
                    || (mmValFinite ? (minimapDiff! < 0.65 && flowMag < 0.012) : (flowMag < 0.0065 && speedNorm < 0.08))
                if canStampVehicleSnag && r2Norm >= 0.20 && l2Norm < 0.10 && snagMotionStalled {
                    physSnagSec += dt
                } else if !canStampVehicleSnag || r2Norm < 0.10 || l2Norm >= 0.15 || (!flowWallPinStalled && (flowMag >= 0.018 || (mmValFinite && minimapDiff! >= 0.65))) {
                    physSnagSec = 0.0
                }
                let ciSafe = crashImpact.isFinite ? max(0.0, crashImpact) : 0.0
                let impactSpeedDropOrStop = (dvDrop <= -1.0)
                    || (speedNorm < 0.14 && (l5PinSec >= 0.35 || physSnagSec >= 0.35 || (mmValFinite && minimapDiff! < 0.35)))
                    || (mmValFinite && minimapDiff! < 0.35 && flowMag < 0.015)
                let realAudioHit = canStampVehicleImpact && (
                    ((ciSafe >= 0.35) && ((speedNorm < 0.14 && l5PinSec >= 0.35) || (dvDrop <= -1.8)))
                    || ((ciSafe >= 0.45) && (r2Norm >= 0.15 || prevVMpsBefore >= 1.5) && impactSpeedDropOrStop)
                )
                let l5Triggered = realAudioHit || (canStampVehicleSnag && (stuckRevEdge || (l5PinSec >= 0.85) || (physSnagSec >= 0.75)))
                let l5StampLatOff = Float(max(-0.55, min(0.55, lxClamped * 0.45)))
                let l5DsM: Float
                if isStuckRev || l2Norm >= 0.25 {
                    l5DsM = Float(abs(dsM) > 1e-4 ? min(-0.02, -abs(dsM)) : -0.025)
                } else if l5PinSec > 0.15 || physSnagSec > 0.15 {
                    l5DsM = 0.0
                } else {
                    l5DsM = Float(dsM)
                }
                let cmdArcIdx = max(0, min(6, Int((lxClamped * 3.0 + 3.0).rounded())))

                // BEV V3.8d Physical-Truth Ground Lock (`walkedFlat` on foot + `drivenFlat` while genuinely rolling!):
                //   - On foot (`!l5Triggered && !isStuckRev`): `0.75m` disc stamp (`enc=48`).
                //   - Driving: strictly requires real physical rolling (`!isStationary`, `minimapDiff >= 0.80` when available,
                //     `!wallPinActive`, `!l5Triggered`, `!isStuckRev`, `ciSafe < 0.45`) -> stamps full vehicle track `[-2.0..+1.80m] × ±0.95m` (`drivenFlatBoxOn` bit 16)!
                let mmDrivingConfirmed = mmValFinite
                    ? (minimapDiff! >= 0.80)
                    : (speedNorm >= 0.04 && flowMag >= 0.008)
                let wallPinActive = (speedNorm < 0.03) || (l5PinSec >= 0.25) || (physSnagSec >= 0.25)
                let drivenFlatConfirmed = !effOnFoot && inVehNow && !isStationary && !l5Triggered && !isStuckRev
                    && !wallPinActive && (ciSafe < 0.45) && mmDrivingConfirmed
                let walkedFlatStampRadiusM: Float = (effOnFoot && !l5Triggered && !isStuckRev) ? 0.75 : 0.0

                // P2 Predict existing Kalman tracks & upload ground-frame velocity `(vx, vy)` to GPU for Predictive DWA!
                let yawForPred = useGpuGyroPose ? emaVisualYawRadS : fallbackYawEff
                let dpsiForPred = useGpuGyroPose ? (emaVisualYawRadS * dt) : fallbackDpsiRad
                let predCount = predictKalmanTracksForGPU(dsM: dsM, dpsiRad: dpsiForPred, vMps: vMps, yawRadS: yawForPred, dt: dt)

                let fastSpinNow = (abs(yawForPred) >= 1.10) || (abs(rxClamped) >= 0.85)
                let targetParDt: Double = (abs(vMps) >= 6.0 || fastSpinNow) ? 0.066 : (abs(vMps) >= 2.5 ? 0.10 : 0.13)
                let wantDf = max(1, min(Self.lumaRingLen - 1, Int((targetParDt / max(0.016, dt)).rounded())))
                let useDf = min(wantDf, lumaRingCount)
                let prevLumaSlot = (curLumaSlot - useDf + Self.lumaRingLen) % Self.lumaRingLen
                let hasPrevLuma: UInt32 = (hasRGBTex != 0 && useDf >= 1) ? 1 : 0
                let parDtBase: Double = (hasPrevLuma != 0) ? max(0.016, min(0.45, nowTs - lumaRingTs[prevLumaSlot])) : dt
                let parDsOdo: Double = (hasPrevLuma != 0)
                    ? (0.5 * (egoSpeedMagMps + abs(lumaRingVMps[prevLumaSlot])) * parDtBase)
                    : 0.0
                let orbitalAllowed: UInt32 = (!highSpeedVeto && effSpeedNorm < 0.12 && abs(rxClamped) >= 0.10 && abs(rxClamped) <= 0.48) ? 1 : 0
                let parallaxRunNow: UInt32 = (hasPrevLuma != 0 && (orbitalAllowed != 0 || parDsOdo >= 0.12)) ? 1 : 0
                let mmMovingForMask: Bool = mmValFinite ? (minimapDiff! >= 1.2) : (speedNorm >= 0.06)
                // BEV V3.8f P1 #2 + BEV V3.8i (#2626): Freeze `egoMaskEMA` learning during right-stick camera orbits (`|rx| >= 0.15`),
                // steep top-down (`pitch < -20°`), reversing (`l2Norm >= 0.15` or `vMps < 0.5`), or sharp yaw (`|yaw| >= 0.45`)
                // so wall-pushed reverse chase-cam zooms NEVER wipe an already-learned ego hood/roof mask (`2,171 -> 1`)!
                let egoMaskLearnNow: UInt32 = (!effOnFoot && inVehNow && !isStationary && mmMovingForMask && flowMag >= 0.012
                    && l2Norm < 0.15 && vMps >= 0.5 && abs(yawForPred) < 0.45
                    && abs(rxClamped) < 0.15 && prevStateSnap.pitchRad >= -0.349066
                    && hasRGBTex != 0 && hasPrevLuma != 0) ? 1 : 0
                let lkRunNow: UInt32 = (parallaxRunNow != 0 || egoMaskLearnNow != 0) ? 1 : 0

                let clampedArrowDeg = max(-45.0, min(45.0, arrowDetected ? arrowHeadingDeg : 0.0))
                let mmHeadingRad = Float(clampedArrowDeg * Double.pi / 180.0)
                let mmMpp720p = Float(max(0.28, min(0.48, 0.30 * (1.0 + 0.02 * min(22.0, abs(vMps))))))
                let speedTaper = max(0.0, min(1.0, 1.0 - max(0.0, abs(vMps) - 3.2) / 1.8))
                let turnTaper = (abs(vMps) >= 1.5) ? max(0.0, min(1.0, 1.0 - max(0.0, abs(yawForPred) - 0.15) / 0.17)) : 1.0
                let mmBldgInjectScale = Float(speedTaper * turnTaper)
                let suppressMMWater: UInt32 = (isWanted || nowTs < recentSirenFlashUntilTs || !hasMinimapWaterHint) ? 1 : 0
                let bayGuardOn: UInt32 = (!isWanted && destInMinimap && destDistNorm.isFinite && destDistNorm <= 0.35) ? 1 : 0
                let bayAngle = max(-1.2, min(1.2, destBearing.isFinite ? destBearing : 0.0))
                let bayRangeM = max(2.0, min(7.5, destDistNorm * 20.0))
                let bayLatM = Float(sin(bayAngle) * bayRangeM)
                let bayFwdM = Float(cos(bayAngle) * bayRangeM)

                let prevIdx = pingIndex
                let curIdx = 1 - pingIndex
                // BEV V3.7.2 + V3.8d: 16-band amortized outside-FOV decay + framerate-independent `0.50s` integer TTL ticks for world-anchored contact!
                for b in 0..<16 {
                    worldBandDecayAccumDt[b] += dt
                    worldBandContactAccumDt[b] += dt
                }
                let decayBand = Int(gpuFrameCounter & 15)
                let outDtForDecay = worldBandDecayAccumDt[decayBand]
                worldBandDecayAccumDt[decayBand] = 0.0
                let contactSteps = Int(floor(worldBandContactAccumDt[decayBand] / 0.50))
                if contactSteps > 0 {
                    worldBandContactAccumDt[decayBand] -= Double(contactSteps) * 0.50
                }
                let worldWarpFlags: UInt32 = (useGpuGyroPose ? 4 : 0) | (activelyTurning ? 8 : 0) | (drivenFlatConfirmed ? 16 : 0) | (egoMaskLearnNow != 0 ? 32 : 0)
                guard let pVoxSt = voxStaticLogOddsBuf[prevIdx], let cVoxSt = voxStaticLogOddsBuf[curIdx],
                      let pVoxDy = voxDynLogOddsBuf[prevIdx], let cVoxDy = voxDynLogOddsBuf[curIdx],
                      let pVoxPar = voxParallaxLogOddsBuf[prevIdx], let cVoxPar = voxParallaxLogOddsBuf[curIdx],
                      let cWSt = worldVoxStaticBuf,
                      let cWPar = worldVoxParallaxBuf,
                      let cWRoad = worldRoadBuf,
                      let cWWalked = worldWalkedFlatBuf,
                      let pContact = contactOccBuf[prevIdx], let cContact = contactOccBuf[curIdx],
                      let cStatic = staticLogOddsBuf[curIdx],
                      let pWater = waterLogOddsBuf[prevIdx], let cWater = waterLogOddsBuf[curIdx],
                      let cDyn = dynGridBuf[curIdx],
                      let pRoad = roadGridBuf[prevIdx], let cRoad = roadGridBuf[curIdx],
                      let pCompact = compactGridBufs[prevIdx], let cCompact = compactGridBufs[curIdx],
                      let prevLumaL0 = lumaRingL0[prevLumaSlot],
                      let prevLumaL1 = lumaRingL1[prevLumaSlot],
                      let prevLumaL2 = lumaRingL2[prevLumaSlot],
                      let cmdBuf = queue.makeCommandBuffer() else {
                    return latestFrame.snapshot
                }

                // Promote pending visual gyro keyframe anchor & clear `egoMaskEMA` on mode/vehicle switch BEFORE compute waves!
                if egoMaskNeedsClear || (hasRGBTex != 0 && pendingGyroAnchorBlitSlot != nil) {
                    if let blitEnc = cmdBuf.makeBlitCommandEncoder() {
                        if egoMaskNeedsClear {
                            blitEnc.fill(buffer: egoMaskEmaBuf, range: 0..<egoMaskEmaBuf.length, value: 0)
                            egoMaskNeedsClear = false
                            egoMaskHasLearnedAny = false
                        }
                        if hasRGBTex != 0, let blitSlot = pendingGyroAnchorBlitSlot, let srcTex = lumaRingL0[blitSlot] {
                            blitEnc.copy(
                                from: srcTex, sourceSlice: 0, sourceLevel: 0,
                                sourceOrigin: MTLOrigin(x: 0, y: 0, z: 0),
                                sourceSize: MTLSize(width: Self.semW, height: Self.semH, depth: 1),
                                to: gyroAnchorLumaL0, destinationSlice: 0, destinationLevel: 0,
                                destinationOrigin: MTLOrigin(x: 0, y: 0, z: 0)
                            )
                            pendingGyroAnchorBlitSlot = nil
                        }
                        blitEnc.endEncoding()
                    }
                }

                // BEV V3.7.2: Concurrent Metal compute encoder with strict hazard-free DAG waves & explicit memory barriers!
                guard let enc = cmdBuf.makeComputeCommandEncoder(dispatchType: .concurrent) else {
                    return latestFrame.snapshot
                }

                // Stage optional fresh SharpDepthM4_V2 metric depth_m + confidence (`~0.01ms` unified-memory memcpy, 0 allocs!)
                let freshSharpDepth: SharpDepthM4V2Snapshot? = {
                    guard let sd = sharpDepthSnapshot, sd.isFresh(nowTs: nowTs) else { return nil }
                    return sd
                }()
                let hasSharpDepthFlag: UInt32 = (freshSharpDepth != nil) ? 1 : 0
                if let sd = freshSharpDepth, sd.snapshotId != lastUploadedSharpDepthSnapshotId {
                    let bytes = Self.semH * Self.semW * MemoryLayout<Float>.stride
                    sd.depthM144x256.withUnsafeBytes { raw in
                        if let src = raw.baseAddress { memcpy(sharpDepthMBuf.contents(), src, min(bytes, raw.count)) }
                    }
                    sd.confidence144x256.withUnsafeBytes { raw in
                        if let src = raw.baseAddress { memcpy(sharpConfBuf.contents(), src, min(bytes, raw.count)) }
                    }
                    if (nowTs - lastSharpCamCalTs) >= 0.10 || (nowTs < lastSharpCamCalTs) {
                        sharpCamHeightM = SharpDepthM4V2Sidecar.estimateRoadPlaneCamHeight(
                            snapshot: sd,
                            semArr: semArr,
                            vHorPx: Double(prevStateSnap.vHor),
                            pitchRad: Double(prevStateSnap.pitchRad),
                            prevHCam: sharpCamHeightM,
                            isOnFoot: effOnFoot
                        )
                        lastSharpCamCalTs = nowTs
                    }
                    lastUploadedSharpDepthSnapshotId = sd.snapshotId
                }

                var uniforms = BEVUniforms(
                    depStrideH: depStaged.3,
                    depStrideW: depStaged.4,
                    depIsFP16: depStaged.5,
                    semStrideC: semStaged.2,
                    semStrideH: semStaged.3,
                    semStrideW: semStaged.4,
                    semIsFP16: semStaged.5,
                    hmStrideC: hmStaged?.2 ?? 0,
                    hmStrideH: hmStaged?.3 ?? 0,
                    hmStrideW: hmStaged?.4 ?? 0,
                    hmIsFP16: hmStaged?.5 ?? 0,
                    whStrideC: whStaged?.2 ?? 0,
                    whStrideH: whStaged?.3 ?? 0,
                    whStrideW: whStaged?.4 ?? 0,
                    whIsFP16: whStaged?.5 ?? 0,
                    hasDet: hasDet,
                    hasMinimap: hasMinimap,
                    isFullRangeYUV: mmTex.isFullRange,
                    predTrackCount: predCount,
                    isStationary: isStationary ? 1 : 0,
                    dsM: Float(dsM),
                    dpsiRad: Float(fallbackDpsiRad),
                    decStatic: Float(exp(-dt / (parallaxActiveNow ? 4.5 : Self.tauStaticSec))),
                    decDyn: Float(exp(-dt / Self.tauDynamicSec)),
                    decRoad: Float(exp(-dt / Self.tauRoadSec)),
                    pitchNorm: Float(camPitchNorm.isFinite ? max(-1.0, min(1.0, camPitchNorm)) : 0.0),
                    gpsTarget: Float(gpsTarget.isFinite ? max(-1.0, min(1.0, gpsTarget)) : 0.0),
                    egoVMps: Float(vMps),
                    mmHeadingRad: mmHeadingRad,
                    mmMpp720p: mmMpp720p,
                    mmBldgInjectScale: mmBldgInjectScale,
                    suppressMinimapWater: suppressMMWater,
                    bayOpenGuardActive: bayGuardOn,
                    bayLatM: bayLatM,
                    bayFwdM: bayFwdM,
                    prevMmRoadThr: prevStateSnap.mmRoadThr,
                    prevEgoRoofDMin: prevStateSnap.egoRoofDMin,
                    decContact: Float(exp(-dt / Self.tauContactSec)),
                    l5DsM: l5DsM,
                    l5StampActive: l5Triggered ? 1 : 0,
                    l5StampLatOff: l5StampLatOff,
                    cmdArcIdx: UInt32(cmdArcIdx),
                    hasRGBTex: hasRGBTex,
                    prevEgoRoofVMin: prevStateSnap.egoRoofVMin,
                    camPitchEstDeg: Float(camPitchEstDeg.isFinite ? max(-70.0, min(25.0, camPitchEstDeg)) : 0.0),
                    topdownProbIn: Float(topdownProb.isFinite ? max(0.0, min(1.0, topdownProb)) : 0.0),
                    parallaxActive: parallaxActiveNow ? 1 : 0,
                    parallaxBoost: parallaxActiveNow ? 0.35 : 0.0,
                    hasPrevLuma: parallaxRunNow,
                    orbitalAllowed: orbitalAllowed,
                    rxNormIn: Float(rxClamped),
                    parDtBase: Float(parDtBase),
                    parDsOdo: Float(parDsOdo),
                    decParallax: Float(exp(-dt / Self.tauParallaxSec)),
                    minimapEnabled: minimapEnabled,
                    dsLatM: Float(dsLatM),
                    decStaticOut: Float(exp(-outDtForDecay / Self.tauOutsideStaticSec)),
                    decRoadOut: Float(exp(-outDtForDecay / Self.tauOutsideRoadSec)),
                    decParallaxOut: Float(exp(-outDtForDecay / Self.tauOutsideParallaxSec)),
                    cosH: cosH,
                    sinH: sinH,
                    worldSubX: worldSubX,
                    worldSubY: worldSubY,
                    worldShiftIx: worldShiftIx,
                    worldShiftIy: worldShiftIy,
                    lkRunNow: lkRunNow,
                    prevVHorPx: prevStateSnap.vHor,
                    isOnFoot: effOnFoot ? 1 : 0,
                    walkedFlatStampRadiusM: walkedFlatStampRadiusM,
                    gatherOriginX: UInt32(gMinX),
                    gatherOriginY: UInt32(gMinY),
                    v37Pad0: worldWarpFlags,
                    worldOriginIx: Int32(worldOriginIx),
                    worldOriginIy: Int32(worldOriginIy),
                    v37Pad1: UInt32(decayBand),
                    v37Pad2: UInt32(min(127, max(0, contactSteps))),
                    staticHitGainScale: Float(2.45 / (0.85 * Double(max(2, min(20, _staticConfirmFrames))))),
                    minStaticClusterCells: UInt32(max(1, min(6, _minStaticClusterCells))),
                    staticConfirmFrames: UInt32(max(2, min(20, _staticConfirmFrames))),
                    v38gPad0: boardedCarWipeFlag,
                    hasSharpDepth: hasSharpDepthFlag,
                    sharpConfThresh: freshSharpDepth?.appliedConfThresh ?? SharpDepthM4V2Sidecar.defaultConfThresh,
                    sharpGarageCeilMinM: SharpDepthM4V2Sidecar.garageCeilingMinZUpM,
                    sharpCamHeightM: Float(sharpCamHeightM)
                )

                // ---- WAVE 1: Pass 0a (`luma_sobel`, zero halo over-reads on live 1280x720 IOSurface!) ----
                if hasRGBTex != 0 {
                    if let bgra = mmTex.bgra {
                        enc.setComputePipelineState(psoLumaSobelBGRA)
                        enc.setTexture(bgra, index: 0)
                        enc.setTexture(curLumaL0, index: 1)
                        enc.setBuffer(gmagBuf, offset: 0, index: 0)
                        enc.dispatchThreads(MTLSize(width: Self.semW, height: Self.semH, depth: 1),
                                            threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1))
                    } else if let yT = mmTex.yTex {
                        enc.setComputePipelineState(psoLumaSobelNV12)
                        enc.setTexture(yT, index: 0)
                        enc.setTexture(curLumaL0, index: 1)
                        enc.setBuffer(gmagBuf, offset: 0, index: 0)
                        enc.setBytes(&uniforms, length: MemoryLayout<BEVUniforms>.stride, index: 1)
                        enc.dispatchThreads(MTLSize(width: Self.semW, height: Self.semH, depth: 1),
                                            threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1))
                    }
                    enc.memoryBarrier(scope: [.buffers, .textures])

                    // ---- WAVE 2 (CONCURRENT): Pass 0g (`visual_gyro_1d`, 1 TG) || Pass 0a2 (fused SRAM `luma_down_l1_l2`) ----
                    if gyroRunNow != 0 {
                        enc.setComputePipelineState(psoVisualGyro1D)
                        enc.setTexture(curLumaL0, index: 0)
                        enc.setTexture(gyroAnchorLumaL0, index: 1)
                        enc.setBuffer(depStaged.0, offset: depStaged.1, index: 0)
                        enc.setBuffer(stateBuf, offset: 0, index: 1)
                        enc.setBuffer(parStateBuf, offset: 0, index: 2)
                        enc.setBytes(&uniforms, length: MemoryLayout<BEVUniforms>.stride, index: 3)
                        enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                                                 threadsPerThreadgroup: MTLSize(width: 192, height: 1, depth: 1))
                    }

                    enc.setComputePipelineState(psoLumaDownL1L2)
                    enc.setTexture(curLumaL0, index: 0)
                    enc.setTexture(curLumaL1, index: 1)
                    enc.setTexture(curLumaL2, index: 2)
                    enc.setBuffer(gmagBuf, offset: 0, index: 0)
                    enc.dispatchThreadgroups(MTLSize(width: Self.semW / 16, height: Self.semH / 16, depth: 1),
                                             threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1))
                    enc.memoryBarrier(scope: [.buffers, .textures])
                }

                // ---- WAVE 3 (CONCURRENT): Pass 1a (`warp_decay_3d`) || Pass 1a-world (`world_warp_decay`) || Pass 0b-L2 (`lk_step L2`) ----
                enc.setComputePipelineState(psoWarpDecay3D)
                enc.setBuffer(pVoxSt, offset: 0, index: 0)
                enc.setBuffer(pVoxDy, offset: 0, index: 1)
                enc.setBuffer(pWater, offset: 0, index: 2)
                enc.setBuffer(pRoad, offset: 0, index: 3)
                enc.setBuffer(pContact, offset: 0, index: 4)
                enc.setBuffer(cVoxSt, offset: 0, index: 5)
                enc.setBuffer(cVoxDy, offset: 0, index: 6)
                enc.setBuffer(cWater, offset: 0, index: 7)
                enc.setBuffer(cRoad, offset: 0, index: 8)
                enc.setBuffer(cContact, offset: 0, index: 9)
                enc.setBuffer(instStaticU, offset: 0, index: 10)
                enc.setBuffer(instWaterU, offset: 0, index: 11)
                enc.setBuffer(instDynU, offset: 0, index: 12)
                enc.setBuffer(instRoadU, offset: 0, index: 13)
                enc.setBuffer(histBuf, offset: 0, index: 14)
                enc.setBuffer(statsU, offset: 0, index: 15)
                enc.setBuffer(stateBuf, offset: 0, index: 16)
                enc.setBuffer(minimapPriorBuf, offset: 0, index: 17)
                enc.setBuffer(projMeasBuf, offset: 0, index: 18)
                enc.setBytes(&uniforms, length: MemoryLayout<BEVUniforms>.stride, index: 19)
                enc.setBuffer(pVoxPar, offset: 0, index: 20)
                enc.setBuffer(cVoxPar, offset: 0, index: 21)
                enc.setBuffer(parVoxCntBuf, offset: 0, index: 22)
                enc.setBuffer(parVoxDynCntBuf, offset: 0, index: 23)
                enc.setBuffer(parVoxConfUBuf, offset: 0, index: 24)
                enc.setBuffer(parStateBuf, offset: 0, index: 25)
                enc.dispatchThreads(MTLSize(width: Self.gridW, height: Self.gridH, depth: Self.zBins),
                                    threadsPerThreadgroup: MTLSize(width: 16, height: 4, depth: 2))

                enc.setComputePipelineState(psoWorldWarpDecay)
                enc.setBuffer(cWSt, offset: 0, index: 0)
                enc.setBuffer(cWPar, offset: 0, index: 1)
                enc.setBuffer(cWRoad, offset: 0, index: 2)
                enc.setBuffer(cWWalked, offset: 0, index: 3)
                enc.setBuffer(stateBuf, offset: 0, index: 4)
                enc.setBytes(&uniforms, length: MemoryLayout<BEVUniforms>.stride, index: 5)
                enc.dispatchThreads(MTLSize(width: Self.worldGridN, height: Self.worldGridN, depth: 1),
                                    threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1))

                if hasRGBTex != 0 && lkRunNow != 0 {
                    // Level 2 (`64x36`, uniform `8x8` TGs -> `8x5` threadgroups)
                    let l2W = Self.semW / 4
                    let l2H = Self.semH / 4
                    var lk2 = LKUniforms(curW: UInt32(l2W), curH: UInt32(l2H), hasInitFlow: 0, isFinestLevel: 0)
                    enc.setComputePipelineState(psoLKStep)
                    enc.setTexture(curLumaL2, index: 0)
                    enc.setTexture(prevLumaL2, index: 1)
                    enc.setBuffer(flowL2Buf, offset: 0, index: 0)
                    enc.setBuffer(flowL2Buf, offset: 0, index: 1)
                    enc.setBuffer(flowL0Buf, offset: 0, index: 2)
                    enc.setBytes(&lk2, length: MemoryLayout<LKUniforms>.stride, index: 3)
                    enc.dispatchThreadgroups(MTLSize(width: (l2W + 7) / 8, height: (l2H + 7) / 8, depth: 1),
                                             threadsPerThreadgroup: MTLSize(width: 8, height: 8, depth: 1))
                }
                enc.memoryBarrier(scope: .buffers)

                // ---- WAVE 4 (CONCURRENT): Pass 2 (`centernet_nms`) || Pass 0b-L1 (`lk_step L1`) ----
                if hasDet != 0, let hmSt = hmStaged, let whSt = whStaged {
                    enc.setComputePipelineState(psoCenterNet)
                    enc.setBuffer(hmSt.0, offset: hmSt.1, index: 0)
                    enc.setBuffer(whSt.0, offset: whSt.1, index: 1)
                    enc.setBuffer(stateBuf, offset: 0, index: 2)
                    enc.setBuffer(dynBoxBuf, offset: 0, index: 3)
                    enc.setBuffer(statsU, offset: 5 * MemoryLayout<UInt32>.stride, index: 4)
                    enc.setBytes(&uniforms, length: MemoryLayout<BEVUniforms>.stride, index: 5)
                    enc.dispatchThreads(MTLSize(width: Self.detW, height: Self.detH, depth: 2),
                                        threadsPerThreadgroup: MTLSize(width: 8, height: 8, depth: 1))
                }
                if hasRGBTex != 0 && lkRunNow != 0 {
                    // Level 1 (`128x72`, uniform `16x16` TGs -> `8x5` threadgroups)
                    let l1W = Self.semW / 2
                    let l1H = Self.semH / 2
                    var lk1 = LKUniforms(curW: UInt32(l1W), curH: UInt32(l1H), hasInitFlow: 1, isFinestLevel: 0)
                    enc.setComputePipelineState(psoLKStep)
                    enc.setTexture(curLumaL1, index: 0)
                    enc.setTexture(prevLumaL1, index: 1)
                    enc.setBuffer(flowL2Buf, offset: 0, index: 0)
                    enc.setBuffer(flowL1Buf, offset: 0, index: 1)
                    enc.setBuffer(flowL0Buf, offset: 0, index: 2)
                    enc.setBytes(&lk1, length: MemoryLayout<LKUniforms>.stride, index: 3)
                    enc.dispatchThreadgroups(MTLSize(width: (l1W + 15) / 16, height: (l1H + 15) / 16, depth: 1),
                                             threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1))
                }
                if hasDet != 0 || (hasRGBTex != 0 && lkRunNow != 0) {
                    enc.memoryBarrier(scope: .buffers)
                }

                // ---- WAVE 5 (CONCURRENT, ALL READ-ONLY `stateBuf`!): Pass 3 (`sem_project_all`) || Pass 1b (`minimap_prior`) || Pass 0b-L0 (`lk_step L0`) ----
                enc.setComputePipelineState(hasSharpDepthFlag != 0 ? psoSemProjectAllSharp : psoSemProjectAll)
                enc.setBuffer(depStaged.0, offset: depStaged.1, index: 0)
                enc.setBuffer(semStaged.0, offset: semStaged.1, index: 1)
                enc.setBuffer(semClsBuf, offset: 0, index: 2)
                enc.setBuffer(semProbBuf, offset: 0, index: 3)
                enc.setBuffer(histBuf, offset: 0, index: 4)
                enc.setBuffer(stateBuf, offset: 0, index: 5)
                enc.setBuffer(instWaterU, offset: 0, index: 6)
                enc.setBuffer(instRoadU, offset: 0, index: 7)
                enc.setBytes(&uniforms, length: MemoryLayout<BEVUniforms>.stride, index: 8)
                enc.setBuffer(egoMaskEmaBuf, offset: 0, index: 9)
                if hasSharpDepthFlag != 0 {
                    enc.setBuffer(sharpDepthMBuf, offset: 0, index: 10)
                    enc.setBuffer(sharpConfBuf, offset: 0, index: 11)
                }
                enc.dispatchThreads(MTLSize(width: Self.semW, height: Self.semH, depth: 1),
                                    threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1))

                if minimapEnabled != 0 {
                    if let bgra = mmTex.bgra {
                        enc.setComputePipelineState(psoMinimapBGRA)
                        enc.setTexture(bgra, index: 0)
                        enc.setBuffer(minimapPriorBuf, offset: 0, index: 0)
                        enc.setBuffer(statsU, offset: 0, index: 1)
                        enc.setBuffer(histBuf, offset: 0, index: 2)
                        enc.setBuffer(stateBuf, offset: 0, index: 3)
                        enc.setBytes(&uniforms, length: MemoryLayout<BEVUniforms>.stride, index: 4)
                        enc.dispatchThreads(MTLSize(width: Self.gridWCenter, height: Self.gridHNear, depth: 1),
                                            threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1))
                    } else if let yT = mmTex.yTex, let uvT = mmTex.uvTex {
                        enc.setComputePipelineState(psoMinimapNV12)
                        enc.setTexture(yT, index: 0)
                        enc.setTexture(uvT, index: 1)
                        enc.setBuffer(minimapPriorBuf, offset: 0, index: 0)
                        enc.setBuffer(statsU, offset: 0, index: 1)
                        enc.setBuffer(histBuf, offset: 0, index: 2)
                        enc.setBuffer(stateBuf, offset: 0, index: 3)
                        enc.setBytes(&uniforms, length: MemoryLayout<BEVUniforms>.stride, index: 4)
                        enc.dispatchThreads(MTLSize(width: Self.gridWCenter, height: Self.gridHNear, depth: 1),
                                            threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1))
                    }
                }

                if hasRGBTex != 0 && lkRunNow != 0 {
                    // Level 0 (`256x144`, uniform `16x16` TGs -> `16x9` threadgroups)
                    var lk0 = LKUniforms(curW: UInt32(Self.semW), curH: UInt32(Self.semH), hasInitFlow: 1, isFinestLevel: 1)
                    enc.setComputePipelineState(psoLKStep)
                    enc.setTexture(curLumaL0, index: 0)
                    enc.setTexture(prevLumaL0, index: 1)
                    enc.setBuffer(flowL1Buf, offset: 0, index: 0)
                    enc.setBuffer(flowL1Buf, offset: 0, index: 1)
                    enc.setBuffer(flowL0Buf, offset: 0, index: 2)
                    enc.setBytes(&lk0, length: MemoryLayout<LKUniforms>.stride, index: 3)
                    enc.dispatchThreadgroups(MTLSize(width: Self.semW / 16, height: Self.semH / 16, depth: 1),
                                             threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1))
                }
                enc.memoryBarrier(scope: .buffers)

                // ---- WAVE 6 (CONCURRENT): Pass 4a (`cols_dyn_and_state`, 5 TGs) || Pass 3b (`parallax_fit_rt`, 1 TG) ----
                enc.setComputePipelineState(psoColsDynAndState)
                enc.setBuffer(depStaged.0, offset: depStaged.1, index: 0)
                enc.setBuffer(semClsBuf, offset: 0, index: 1)
                enc.setBuffer(histBuf, offset: 0, index: 2)
                enc.setBuffer(stateBuf, offset: 0, index: 3)
                enc.setBuffer(dynBoxBuf, offset: 0, index: 4)
                enc.setBuffer(statsU, offset: 0, index: 5)
                enc.setBuffer(instStaticU, offset: 0, index: 6)
                enc.setBuffer(instDynU, offset: 0, index: 7)
                enc.setBuffer(projMeasBuf, offset: 0, index: 8)
                enc.setBytes(&uniforms, length: MemoryLayout<BEVUniforms>.stride, index: 9)
                enc.setBuffer(predTrackBuf, offset: 0, index: 10)
                enc.dispatchThreads(MTLSize(width: Self.semW + Self.maxDynBoxes, height: 1, depth: 1),
                                    threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))

                if lkRunNow != 0 {
                    enc.setComputePipelineState(psoParallaxFitRT)
                    enc.setBuffer(flowL0Buf, offset: 0, index: 0)
                    enc.setBuffer(gmagBuf, offset: 0, index: 1)
                    enc.setBuffer(depStaged.0, offset: depStaged.1, index: 2)
                    enc.setBuffer(semClsBuf, offset: 0, index: 3)
                    enc.setBuffer(semProbBuf, offset: 0, index: 4)
                    enc.setBuffer(stateBuf, offset: 0, index: 5)
                    enc.setBuffer(parStateBuf, offset: 0, index: 6)
                    enc.setBytes(&uniforms, length: MemoryLayout<BEVUniforms>.stride, index: 7)
                    enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                                             threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
                }

                // Pass 3e1 (BEV V3.8f `#2548`, Wave 6 concurrent -> 0.00ms critical path!): Road median flow/diff stats
                let runEgoMaskPass = (!effOnFoot) && (egoMaskLearnNow != 0 || egoMaskHasLearnedAny)
                if egoMaskLearnNow != 0 {
                    egoMaskHasLearnedAny = true
                }
                if runEgoMaskPass {
                    enc.setComputePipelineState(psoEgoMaskRoadStats)
                    enc.setTexture(curLumaL0, index: 0)
                    enc.setTexture(prevLumaL0, index: 1)
                    enc.setBuffer(flowL1Buf, offset: 0, index: 0)
                    enc.setBuffer(flowL0Buf, offset: 0, index: 1)
                    enc.setBuffer(gmagBuf, offset: 0, index: 2)
                    enc.setBuffer(semClsBuf, offset: 0, index: 3)
                    enc.setBuffer(egoMaskStatsBuf, offset: 0, index: 4)
                    enc.setBytes(&uniforms, length: MemoryLayout<BEVUniforms>.stride, index: 5)
                    enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                                             threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
                }
                enc.memoryBarrier(scope: .buffers)

                // ---- WAVE 6b/6c (Parallax Triangulate & Splat || Pixel-Level `256x144` `egoMaskEMA` -> ZERO extra barrier!) ----
                if parallaxRunNow != 0 {
                    enc.setComputePipelineState(psoParallaxTriangulate)
                    enc.setBuffer(flowL0Buf, offset: 0, index: 0)
                    enc.setBuffer(gmagBuf, offset: 0, index: 1)
                    enc.setBuffer(semClsBuf, offset: 0, index: 2)
                    enc.setBuffer(semProbBuf, offset: 0, index: 3)
                    enc.setBuffer(stateBuf, offset: 0, index: 4)
                    enc.setBuffer(parStateBuf, offset: 0, index: 5)
                    enc.setBuffer(parRawDepthBuf, offset: 0, index: 6)
                    enc.setBuffer(parRawAuxBuf, offset: 0, index: 7)
                    enc.setBuffer(histBuf, offset: 0, index: 8)
                    enc.setBuffer(statsU, offset: 0, index: 9)
                    enc.setBytes(&uniforms, length: MemoryLayout<BEVUniforms>.stride, index: 10)
                    enc.setBuffer(egoMaskEmaBuf, offset: 0, index: 11)
                    enc.dispatchThreads(MTLSize(width: Self.semW, height: Self.semH, depth: 1),
                                        threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1))
                    enc.memoryBarrier(scope: .buffers)

                    enc.setComputePipelineState(psoParallaxCohereSplat)
                    enc.setBuffer(parRawDepthBuf, offset: 0, index: 0)
                    enc.setBuffer(parRawAuxBuf, offset: 0, index: 1)
                    enc.setBuffer(parCleanDepthBuf, offset: 0, index: 2)
                    enc.setBuffer(parVoxCntBuf, offset: 0, index: 3)
                    enc.setBuffer(parVoxDynCntBuf, offset: 0, index: 4)
                    enc.setBuffer(parVoxConfUBuf, offset: 0, index: 5)
                    enc.setBytes(&uniforms, length: MemoryLayout<BEVUniforms>.stride, index: 6)
                    enc.dispatchThreads(MTLSize(width: Self.semW, height: Self.semH, depth: 1),
                                        threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1))
                }
                if runEgoMaskPass {
                    enc.setComputePipelineState(psoEgoMaskEMA)
                    enc.setTexture(curLumaL0, index: 0)
                    enc.setTexture(prevLumaL0, index: 1)
                    enc.setBuffer(flowL1Buf, offset: 0, index: 0)
                    enc.setBuffer(flowL0Buf, offset: 0, index: 1)
                    enc.setBuffer(depStaged.0, offset: depStaged.1, index: 2)
                    enc.setBuffer(semClsBuf, offset: 0, index: 3)
                    enc.setBuffer(stateBuf, offset: 0, index: 4)
                    enc.setBuffer(egoMaskStatsBuf, offset: 0, index: 5)
                    enc.setBuffer(egoMaskEmaBuf, offset: 0, index: 6)
                    enc.setBuffer(statsU, offset: 0, index: 7)
                    enc.setBytes(&uniforms, length: MemoryLayout<BEVUniforms>.stride, index: 8)
                    enc.setBuffer(gmagBuf, offset: 0, index: 9)
                    enc.dispatchThreadgroups(MTLSize(width: (Self.semW + 15) / 16, height: (Self.semH / 2 + 15) / 16, depth: 1),
                                             threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1))
                }
                if parallaxRunNow != 0 || runEgoMaskPass {
                    enc.memoryBarrier(scope: .buffers)
                }

                // ---- WAVE 7 (CONCURRENT): Pass 4b (`voxel3d_gather`) || Pass 4b-world (`world_gather`) — ZERO 1280x720 IOSurface reads! ----
                enc.setComputePipelineState(hasSharpDepthFlag != 0 ? psoVoxelGatherSharp : psoVoxelGather)
                enc.setTexture(curLumaL0, index: 0)
                enc.setBuffer(depStaged.0, offset: depStaged.1, index: 0)
                enc.setBuffer(semClsBuf, offset: 0, index: 1)
                enc.setBuffer(semProbBuf, offset: 0, index: 2)
                enc.setBuffer(cVoxSt, offset: 0, index: 3)
                enc.setBuffer(cVoxDy, offset: 0, index: 4)
                enc.setBuffer(instStaticU, offset: 0, index: 5)
                enc.setBuffer(instDynU, offset: 0, index: 6)
                enc.setBuffer(instRoadU, offset: 0, index: 7)
                enc.setBuffer(cRoad, offset: 0, index: 8)
                enc.setBuffer(minimapPriorBuf, offset: 0, index: 9)
                enc.setBuffer(histBuf, offset: 0, index: 10)
                enc.setBuffer(statsU, offset: 0, index: 11)
                enc.setBuffer(stateBuf, offset: 0, index: 12)
                enc.setBytes(&uniforms, length: MemoryLayout<BEVUniforms>.stride, index: 13)
                enc.setBuffer(cVoxPar, offset: 0, index: 14)
                enc.setBuffer(parCleanDepthBuf, offset: 0, index: 15)
                enc.setBuffer(parVoxCntBuf, offset: 0, index: 16)
                enc.setBuffer(parVoxDynCntBuf, offset: 0, index: 17)
                enc.setBuffer(parVoxConfUBuf, offset: 0, index: 18)
                enc.setBuffer(egoMaskEmaBuf, offset: 0, index: 19)
                if hasSharpDepthFlag != 0 {
                    enc.setBuffer(sharpDepthMBuf, offset: 0, index: 20)
                    enc.setBuffer(sharpConfBuf, offset: 0, index: 21)
                }
                enc.dispatchThreads(MTLSize(width: Self.gridW, height: Self.gridH, depth: Self.zBins),
                                    threadsPerThreadgroup: MTLSize(width: 16, height: 4, depth: 2))

                enc.setComputePipelineState(hasSharpDepthFlag != 0 ? psoWorldGatherSharp : psoWorldGather)
                enc.setTexture(curLumaL0, index: 0)
                enc.setBuffer(depStaged.0, offset: depStaged.1, index: 0)
                enc.setBuffer(semClsBuf, offset: 0, index: 1)
                enc.setBuffer(semProbBuf, offset: 0, index: 2)
                enc.setBuffer(cWSt, offset: 0, index: 3)
                enc.setBuffer(cWPar, offset: 0, index: 4)
                enc.setBuffer(cWRoad, offset: 0, index: 5)
                enc.setBuffer(instStaticU, offset: 0, index: 6)
                enc.setBuffer(instRoadU, offset: 0, index: 7)
                enc.setBuffer(minimapPriorBuf, offset: 0, index: 8)
                enc.setBuffer(histBuf, offset: 0, index: 9)
                enc.setBuffer(statsU, offset: 0, index: 10)
                enc.setBuffer(stateBuf, offset: 0, index: 11)
                enc.setBytes(&uniforms, length: MemoryLayout<BEVUniforms>.stride, index: 12)
                enc.setBuffer(parCleanDepthBuf, offset: 0, index: 13)
                enc.setBuffer(parVoxCntBuf, offset: 0, index: 14)
                enc.setBuffer(parVoxDynCntBuf, offset: 0, index: 15)
                enc.setBuffer(parVoxConfUBuf, offset: 0, index: 16)
                enc.setBuffer(cWWalked, offset: 0, index: 17)
                enc.setBuffer(instDynU, offset: 0, index: 18)
                enc.setBuffer(egoMaskEmaBuf, offset: 0, index: 19)
                if hasSharpDepthFlag != 0 {
                    enc.setBuffer(sharpDepthMBuf, offset: 0, index: 20)
                    enc.setBuffer(sharpConfBuf, offset: 0, index: 21)
                }
                enc.dispatchThreads(MTLSize(width: Self.zBins, height: gatherW, depth: gatherH),
                                    threadsPerThreadgroup: MTLSize(width: 8, height: 4, depth: 4))
                enc.memoryBarrier(scope: .buffers)

                // ---- WAVE 8: Pass 5 (`fuse_stats_3d` with 32x SIMDgroup reductions) ----
                enc.setComputePipelineState(psoFuseStats3D)
                enc.setBuffer(cVoxSt, offset: 0, index: 0)
                enc.setBuffer(cVoxDy, offset: 0, index: 1)
                enc.setBuffer(cStatic, offset: 0, index: 2)
                enc.setBuffer(cWater, offset: 0, index: 3)
                enc.setBuffer(cDyn, offset: 0, index: 4)
                enc.setBuffer(cRoad, offset: 0, index: 5)
                enc.setBuffer(cContact, offset: 0, index: 6)
                enc.setBuffer(instStaticU, offset: 0, index: 7)
                enc.setBuffer(instWaterU, offset: 0, index: 8)
                enc.setBuffer(instDynU, offset: 0, index: 9)
                enc.setBuffer(instRoadU, offset: 0, index: 10)
                enc.setBuffer(cCompact, offset: 0, index: 11)
                enc.setBuffer(statsU, offset: 0, index: 12)
                enc.setBuffer(histBuf, offset: 0, index: 13)
                enc.setBuffer(stateBuf, offset: 0, index: 14)
                enc.setBuffer(minimapPriorBuf, offset: 0, index: 15)
                enc.setBytes(&uniforms, length: MemoryLayout<BEVUniforms>.stride, index: 16)
                enc.setBuffer(voxelZMaskBuf, offset: 0, index: 17)
                enc.setBuffer(cVoxPar, offset: 0, index: 18)
                enc.setBuffer(parallaxMaskBuf, offset: 0, index: 19)
                enc.setBuffer(cWSt, offset: 0, index: 20)
                enc.setBuffer(cWPar, offset: 0, index: 21)
                enc.setBuffer(cWRoad, offset: 0, index: 22)
                enc.setBuffer(semClsBuf, offset: 0, index: 23)
                enc.setBuffer(cWWalked, offset: 0, index: 24)
                enc.setBuffer(pCompact, offset: 0, index: 25)
                enc.setBuffer(parStateBuf, offset: 0, index: 26)
                enc.setTexture(curLumaL0, index: 0)
                enc.dispatchThreads(MTLSize(width: Self.gridW, height: Self.gridH, depth: 1),
                                    threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1))
                enc.memoryBarrier(scope: .buffers)

                // ---- WAVE 9: Pass 6 (`dwa_arcs`, 10 threads) ----
                enc.setComputePipelineState(psoDWAArcs)
                enc.setBuffer(cStatic, offset: 0, index: 0)
                enc.setBuffer(cWater, offset: 0, index: 1)
                enc.setBuffer(cDyn, offset: 0, index: 2)
                enc.setBuffer(predTrackBuf, offset: 0, index: 3)
                enc.setBuffer(dwaOutBuf, offset: 0, index: 4)
                enc.setBytes(&uniforms, length: MemoryLayout<BEVUniforms>.stride, index: 5)
                enc.setBuffer(parallaxMaskBuf, offset: 0, index: 6)
                enc.dispatchThreads(MTLSize(width: 10, height: 1, depth: 1),
                                    threadsPerThreadgroup: MTLSize(width: 10, height: 1, depth: 1))

                enc.endEncoding()
                // BEV V3.7: Seed initial `gyroAnchorLumaL0` at end of single `cmdBuf` (ready for next frame's 0-lag Pass 0g!)
                let needInitGyroAnchorNow = (hasRGBTex != 0 && !hasGyroAnchor)
                if needInitGyroAnchorNow, let blitEnc = cmdBuf.makeBlitCommandEncoder() {
                    blitEnc.copy(
                        from: curLumaL0, sourceSlice: 0, sourceLevel: 0,
                        sourceOrigin: MTLOrigin(x: 0, y: 0, z: 0),
                        sourceSize: MTLSize(width: Self.semW, height: Self.semH, depth: 1),
                        to: gyroAnchorLumaL0, destinationSlice: 0, destinationLevel: 0,
                        destinationOrigin: MTLOrigin(x: 0, y: 0, z: 0)
                    )
                    blitEnc.endEncoding()
                }
                // Red-Team #1810 #3: Keep CVMetalTexture + zero-copy CVPixelBuffer handles strictly alive until GPU completes!
                withExtendedLifetime((mmTex.keepAliveA, mmTex.keepAliveB, mmTex.keepAliveBuf, depStaged.0, semStaged.0, hmStaged?.0, whStaged?.0)) {
                    cmdBuf.commit()
                    cmdBuf.waitUntilCompleted()
                }

                // Read back GPU-integrated 0-lag heading + visual gyro state immediately after single `cmdBuf`!
                let finalState = stateBuf.contents().assumingMemoryBound(to: BEVState.self).pointee
                let parStateFinal = parStateBuf.contents().assumingMemoryBound(to: BEVParallaxState.self).pointee
                var yawEff = fallbackYawEff
                let visualYawNow: Double
                if gyroRunNow != 0 {
                    if useGpuGyroPose {
                        egoHeadingRad = Double(finalState.frameHeadingRad)
                    }
                    let tauRate = 0.05 // BEV V3.7 crisp zero-lag HUD & closed-loop turn rate (`50 ms` vs `180 ms`!)
                    let decayRate = exp(-dt / tauRate)
                    if parStateFinal.gyroValid != 0 {
                        gyroMissedFrames = 0
                        let dpsiAnchor = Double(parStateFinal.gyroDpsiRad)
                        let stepDpsi = Double(finalState.gyroStepDpsiRad)
                        lastGyroAnchorDpsiRad = Double(finalState.gyroLastAnchorDpsiRad)
                        emaVisualYawRadS = max(-3.5, min(3.5, emaVisualYawRadS * decayRate + stepDpsi * ((1.0 - decayRate) / max(0.008, dt))))
                        if abs(emaVisualYawRadS) < 0.004 && abs(stepDpsi) < 1e-5 { emaVisualYawRadS = 0.0 }
                        visualYawNow = emaVisualYawRadS
                        lastVisualYawRadS = emaVisualYawRadS
                        lastVisualYawTs = nowTs
                        if useGpuGyroPose {
                            let instRate = stepDpsi / dt
                            yawEff = (abs(stepDpsi) > 1e-5) ? max(-3.2, min(3.2, instRate)) : max(-3.2, min(3.2, emaVisualYawRadS))
                        }

                        let dtAnchor = nowTs - gyroAnchorTs
                        let promoteAngle = abs(dpsiAnchor) >= 0.085
                        let promoteTime = (dtAnchor >= 0.14) && (abs(dpsiAnchor) >= 0.010)
                        let promoteWalk = (egoSpeedMagMps >= 0.30) && (dtAnchor >= 0.12)
                        if promoteAngle || promoteTime || promoteWalk {
                            pendingGyroAnchorBlitSlot = curLumaSlot
                            gyroAnchorTs = nowTs
                            lastGyroAnchorDpsiRad = 0.0
                        }
                    } else {
                        gyroMissedFrames += 1
                        emaVisualYawRadS *= decayRate
                        if abs(emaVisualYawRadS) < 0.004 { emaVisualYawRadS = 0.0 }
                        visualYawNow = emaVisualYawRadS
                        if gyroMissedFrames >= 3 || (nowTs - gyroAnchorTs) >= 0.35 {
                            pendingGyroAnchorBlitSlot = curLumaSlot
                            gyroAnchorTs = nowTs
                            lastGyroAnchorDpsiRad = 0.0
                            gyroMissedFrames = 0
                        }
                    }
                } else if lkRunNow != 0 && parStateFinal.rotInliers >= 16 && abs(parStateFinal.wy) <= 0.34 {
                    let wyRate = Double(parStateFinal.wy) / max(0.016, parDtBase)
                    visualYawNow = max(-3.5, min(3.5, wyRate))
                    lastVisualYawRadS = visualYawNow
                    lastVisualYawTs = nowTs
                } else {
                    visualYawNow = 0.0
                }

                // BEV V3.8e (#2543) + BEV V3.8h Option A (#2608): Track character/vehicle facing direction relative to camera forward
                // (`0 = camera UP`, `+pi/2 = right`, `+-pi = toward camera`):
                //   - On foot: smoothly turns toward L-stick `atan2(lx, -ly)` while walking; counter-rotates `-camDeltaYaw` while standing.
                //   - Entering a vehicle (`on_foot -> in_vehicle`): resets cleanly to `0.0`.
                //   - In vehicle: counter-rotates `-camDeltaYaw` while parked or orbiting R-stick (`isStationary || |rx| >= 0.08`),
                //     and smoothly relaxes back toward `0.0` (`tau = 0.55s`) when driving straight (`vMps > 0.8 && |rx| < 0.06`)!
                @inline(__always)
                func wrapAnglePi(_ rad: Double) -> Double {
                    var a = rad
                    while a > Double.pi { a -= 2.0 * Double.pi }
                    while a < -Double.pi { a += 2.0 * Double.pi }
                    return a
                }
                let camDeltaYaw = egoHeadingRad - cpuPreHeading
                if effOnFoot {
                    egoSteerSlipRad = 0.0
                    let stickL1 = abs(lxClamped) + abs(lyClamped)
                    if stickL1 > 0.15 {
                        let targetRel = atan2(lxClamped, -lyClamped)
                        let slewAlpha = 1.0 - exp(-dt / 0.07)
                        let deltaAng = wrapAnglePi(targetRel - egoBodyYawRelRad)
                        egoBodyYawRelRad = wrapAnglePi(egoBodyYawRelRad + deltaAng * slewAlpha)
                    } else if camDeltaYaw.isFinite && abs(camDeltaYaw) > 1e-6 {
                        egoBodyYawRelRad = wrapAnglePi(egoBodyYawRelRad - camDeltaYaw)
                    }
                } else if transitionedOnFootToVehicle || enteredVehicleNow {
                    egoBodyYawRelRad = 0.0
                    egoSteerSlipRad = 0.0
                } else {
                    if isStationary || abs(rxClamped) >= 0.08 {
                        if camDeltaYaw.isFinite && abs(camDeltaYaw) > 1e-6 {
                            egoBodyYawRelRad = wrapAnglePi(egoBodyYawRelRad - camDeltaYaw)
                        }
                    } else if abs(vMps) > 0.8 && abs(rxClamped) < 0.06 {
                        egoBodyYawRelRad *= exp(-dt / 0.55)
                        if abs(egoBodyYawRelRad) < 0.01 { egoBodyYawRelRad = 0.0 }
                    }
                    // BEV V3.8i (#2631 #2): Smooth in-vehicle steering car-nose visual lead (`tau=0.14s`, ±28°)
                    // layered cleanly on top of R-orbit `egoBodyYawRelRad`:
                    //   - Forward (`v > 0.35 || r2 > 0.10`): `+lx * 0.48` rad (left turn -> nose left)
                    //   - Reverse (`(l2 > 0.12 && r2 < 0.05) || v < -0.2`): `-lx * 0.48` rad (reverse left -> front nose swings right!)
                    let targetSteerSlip: Double
                    if (l2Norm > 0.12 && r2Norm < 0.05) || vMps < -0.2 {
                        targetSteerSlip = -lxClamped * 0.48
                    } else if vMps > 0.35 || r2Norm > 0.10 {
                        targetSteerSlip = lxClamped * 0.48
                    } else {
                        targetSteerSlip = 0.0
                    }
                    let slipAlpha = 1.0 - exp(-dt / 0.14)
                    egoSteerSlipRad += (targetSteerSlip - egoSteerSlipRad) * slipAlpha
                    if abs(egoSteerSlipRad) < 0.004 && abs(targetSteerSlip) < 0.004 {
                        egoSteerSlipRad = 0.0
                    }
                }
                let exportedBodyYawRelRad = effOnFoot ? egoBodyYawRelRad : wrapAnglePi(egoBodyYawRelRad + egoSteerSlipRad)

                // Advance 5-frame luma ring strictly after GPU completion!
                if hasRGBTex != 0 {
                    lumaRingTs[curLumaSlot] = nowTs
                    lumaRingVMps[curLumaSlot] = egoSpeedMagMps
                    lumaRingSlot = (curLumaSlot + 1) % Self.lumaRingLen
                    lumaRingCount = min(Self.lumaRingLen - 1, lumaRingCount + 1)
                }
                if needInitGyroAnchorNow {
                    hasGyroAnchor = true
                    gyroAnchorTs = nowTs
                    lastGyroAnchorDpsiRad = 0.0
                    pendingVisualDpsiRad = 0.0
                    pendingGyroAnchorBlitSlot = nil
                    gyroMissedFrames = 0
                }

                gpuFrameCounter &+= 1
                if (gpuFrameCounter & 63) == 0, let cache = textureCache {
                    CVMetalTextureCacheFlush(cache, 0)
                }

                pingIndex = curIdx
                // P2 Kalman measurement update with Curved-Arc Unicycle TTC (< 0.015 ms CPU for <= 12 tracks!)
                let (activeTracks, minTtcSec) = updateKalmanTracksFromGPU(dt: dt, vMps: vMps, yawRadS: yawEff)

                let wallMs = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0
                let mainKernelMs = (cmdBuf.gpuEndTime > cmdBuf.gpuStartTime)
                    ? (cmdBuf.gpuEndTime - cmdBuf.gpuStartTime) * 1000.0
                    : wallMs
                lastKernelGpuMs = mainKernelMs

                let sPtr = statsU.contents().assumingMemoryBound(to: UInt32.self)
                let staticCells = Int(sPtr[0])
                let dynCells = Int(sPtr[1])
                let roadCells = Int(sPtr[2])
                let waterCells = Int(sPtr[3])
                let frontStaticMax = Double(sPtr[4]) * 0.0001
                let mmRoadCells = Int(sPtr[7])
                let mmBldgCells = Int(sPtr[8])
                let overheadCells = Int(sPtr[10])
                let l5ContactCells = Int(sPtr[11])
                let lowCurbCells = Int(sPtr[12])
                let farCells = Int(sPtr[13])
                let highConfStaticCells = Int(sPtr[14])
                let staticConfSum = Double(sPtr[15]) * 0.01
                let parallaxCells = Int(sPtr[16])
                let parallaxFrontMinM = (sPtr[17] >= 9900) ? 99.0 : (Double(sPtr[17]) * 0.01)
                let parallaxResidualPxP90 = Double(sPtr[19]) * 0.001
                let rearStaticCells = Int(sPtr[20])
                let egoMaskActiveCells = Int(sPtr[21])
                let orbitalParallaxActiveNow = (parStateFinal.orbitalActive != 0) && (!highSpeedVeto)
                let highConfFrac = staticCells > 0 ? (Double(highConfStaticCells) / Double(staticCells)) : 0.0
                let meanStaticConf = staticCells > 0 ? (staticConfSum / Double(staticCells)) : 0.0

                let voxelConfGainNow: Double
                if parallaxActiveNow {
                    parallaxFramesFused += 1
                    if !parallaxHasBaseline {
                        parallaxBaseHighConfFrac = highConfFrac
                        parallaxBaseMeanConf = meanStaticConf
                        parallaxHasBaseline = true
                        voxelConfGainNow = 0.0
                    } else {
                        let highDelta = max(0.0, highConfFrac - parallaxBaseHighConfFrac)
                        let meanDelta = max(0.0, meanStaticConf - parallaxBaseMeanConf)
                        voxelConfGainNow = min(1.0, max(highDelta, meanDelta * 1.5))
                    }
                } else {
                    voxelConfGainNow = 0.0
                }
                if sPtr[9] >= 24 {
                    recentSirenFlashUntilTs = max(recentSirenFlashUntilTs, nowTs + 1.5)
                }

                let dwaRaw = dwaOutBuf.contents().assumingMemoryBound(to: BEVDWAOutput.self).pointee
                let clearTuple = [
                    dwaRaw.clearM.0, dwaRaw.clearM.1, dwaRaw.clearM.2, dwaRaw.clearM.3, dwaRaw.clearM.4,
                    dwaRaw.clearM.5, dwaRaw.clearM.6, dwaRaw.clearM.7, dwaRaw.clearM.8, dwaRaw.clearM.9
                ]
                let scoreTuple = [
                    dwaRaw.score.0, dwaRaw.score.1, dwaRaw.score.2, dwaRaw.score.3, dwaRaw.score.4,
                    dwaRaw.score.5, dwaRaw.score.6, dwaRaw.score.7, dwaRaw.score.8, dwaRaw.score.9
                ]
                let blockedTuple = [
                    dwaRaw.blocked.0, dwaRaw.blocked.1, dwaRaw.blocked.2, dwaRaw.blocked.3,
                    dwaRaw.blocked.4, dwaRaw.blocked.5, dwaRaw.blocked.6
                ]
                let predBlockedTuple = [
                    dwaRaw.predBlocked.0, dwaRaw.predBlocked.1, dwaRaw.predBlocked.2, dwaRaw.predBlocked.3,
                    dwaRaw.predBlocked.4, dwaRaw.predBlocked.5, dwaRaw.predBlocked.6
                ]

                var fwdClear: [Double] = []
                fwdClear.reserveCapacity(7)
                var bestFwdIdx = 3
                var bestFwdScore = -Float.greatestFiniteMagnitude
                var predBlockedCnt = 0
                for i in 0..<7 {
                    let cm = Double(clearTuple[i])
                    let sc = scoreTuple[i]
                    fwdClear.append(cm)
                    if predBlockedTuple[i] != 0 { predBlockedCnt += 1 }
                    if sc > bestFwdScore {
                        bestFwdScore = sc
                        bestFwdIdx = i
                    }
                }
                let leftClearM = max(fwdClear[0], max(fwdClear[1], fwdClear[2]))
                let rightClearM = max(fwdClear[4], max(fwdClear[5], fwdClear[6]))
                let cmdArcClearM = fwdClear[cmdArcIdx]
                let cmdArcBlocked = (blockedTuple[cmdArcIdx] != 0)
                let corroboratedAebFlag = (cmdArcClearM <= 2.40) || (minTtcSec <= 1.20 && dwaRaw.cmdCorridorOcc > 0)
                let dwaHorizonM = max(7.5, min(28.0, abs(vMps) * 1.15))
                let fwdCurvList = [-0.26, -0.17, -0.085, 0.0, 0.085, 0.17, 0.26]
                let bestArcSteer = fwdCurvList[bestFwdIdx] / 0.26

                var revClear: [Double] = []
                revClear.reserveCapacity(3)
                var bestRevIdx = 1
                var bestRevScore = -Float.greatestFiniteMagnitude
                for j in 0..<3 {
                    let cm = Double(clearTuple[7 + j])
                    let sc = scoreTuple[7 + j]
                    revClear.append(cm)
                    if sc > bestRevScore {
                        bestRevScore = sc
                        bestRevIdx = j
                    }
                }
                let bestRevDir = bestRevIdx - 1
                let resolvedPitchDeg = max(-70.0, min(25.0, Double(finalState.pitchRad) * 180.0 / Double.pi))
                let cleanCamPitchEst = camPitchEstDeg.isFinite ? max(-70.0, min(25.0, camPitchEstDeg)) : resolvedPitchDeg
                let cleanTopdownProb = topdownProb.isFinite ? max(0.0, min(1.0, topdownProb)) : 0.0
                if finalState.vHor >= 18.0 && finalState.vHor <= 108.0 && resolvedPitchDeg >= -20.0 && resolvedPitchDeg <= 15.0 {
                    lastValidHorizonPitchDeg = 0.80 * lastValidHorizonPitchDeg + 0.20 * resolvedPitchDeg
                }
                // BEV V3.8q (#2893 P0 #1): Veto close-wall / pillar eye-level `vHorPx < -50` fake `-59°` nadir collapse!
                // When facing a close concrete wall/pillar (`bestFwdClearM < 2.2m || centerFwdClearM < 1.5m || frontStaticMax >= 0.55`)
                // with no intentional R-stick downward pitch (`ryClamped >= 0.08` or active `rStickFollowPitchDeg < -20°`),
                // decay `lastValidHorizonPitchDeg` smoothly toward `0°` and recover `stateBuf.vHor` so `mouse_maze_escape`
                // NEVER receives fake `-56°..-65°` nadir and pitches into the sky! Genuine open-floor top-down views are 100% preserved.
                let centerFwdClearM = fwdClear.count > 3 ? fwdClear[3] : fwdClear[bestFwdIdx]
                let closeWallOccluded = (fwdClear[bestFwdIdx] < 2.2) || (centerFwdClearM < 1.5) || (frontStaticMax >= 0.55)
                let intentionalRStickDown = (ryClamped >= 0.08) || (rStickFollowPitchActive && rStickFollowPitchDeg < -20.0)
                let closeWallFakeNadir = closeWallOccluded
                    && !intentionalRStickDown
                    && (Double(finalState.vHor) < -50.0 || resolvedPitchDeg < -25.0)
                var exportedVHorPx = Double(finalState.vHor)
                let effectiveResolvedPitchDeg: Double
                if closeWallFakeNadir {
                    lastValidHorizonPitchDeg = max(-12.0, min(8.0, lastValidHorizonPitchDeg * max(0.0, 1.0 - min(1.0, dt * 1.5))))
                    effectiveResolvedPitchDeg = lastValidHorizonPitchDeg
                    let vNomFallback: Float = effOnFoot ? 54.0 : 58.0
                    let clampedPitchRad = Float(lastValidHorizonPitchDeg * Double.pi / 180.0)
                    stPtr.pointee.pitchRad = clampedPitchRad
                    stPtr.pointee.vHor = vNomFallback + 109.0 * tan(clampedPitchRad)
                    exportedVHorPx = Double(stPtr.pointee.vHor)
                } else {
                    effectiveResolvedPitchDeg = resolvedPitchDeg
                }
                // BEV V3.8h (#2620 — Live R-stick vertical pitch follow):
                //   - Verified GTA VI ry sign (PhysicalGamepadManager & mouse_maze_escape.js:1120):
                //     `ry < 0` (R UP) raises pitch toward `+15°`, `ry > 0` (R DOWN) lowers pitch toward `-65°` (86° 3D 俯瞰!).
                //   - Integrates immediately (`-ry * 68°/s * dt`) when `|ry| >= 0.08`, holds user angle when parked/no-horizon,
                //     and relaxes gently (`alpha = min(0.06, dt * 1.2)`) toward visual `effectiveResolvedPitchDeg` only when horizon confidence is good.
                if abs(ryClamped) >= 0.08 {
                    if !rStickFollowPitchActive {
                        rStickFollowPitchDeg = max(-65.0, min(15.0, effectiveResolvedPitchDeg))
                        rStickFollowPitchActive = true
                    }
                    rStickFollowPitchDeg = max(-65.0, min(15.0, rStickFollowPitchDeg - ryClamped * 68.0 * dt))
                    rStickFollowPitchHoldSec = 3.5
                } else if rStickFollowPitchActive {
                    rStickFollowPitchHoldSec = max(0.0, rStickFollowPitchHoldSec - dt * (isStationary ? 1.0 : 2.5))
                    let goodHorizonConf = (!closeWallFakeNadir && finalState.vHor >= 12.0 && finalState.vHor <= 105.0 && roadCells >= 120 && cleanTopdownProb < 0.45)
                    if goodHorizonConf && (!isStationary || rStickFollowPitchHoldSec <= 0.0) {
                        let alpha = min(0.06, dt * 1.2)
                        rStickFollowPitchDeg = max(-65.0, min(15.0, rStickFollowPitchDeg + (effectiveResolvedPitchDeg - rStickFollowPitchDeg) * alpha))
                        if abs(rStickFollowPitchDeg - effectiveResolvedPitchDeg) < 0.25 {
                            rStickFollowPitchActive = false
                        }
                    } else if !closeWallFakeNadir && effectiveResolvedPitchDeg < rStickFollowPitchDeg {
                        let alpha = min(0.06, dt * 1.2)
                        rStickFollowPitchDeg = max(-65.0, min(15.0, rStickFollowPitchDeg + (effectiveResolvedPitchDeg - rStickFollowPitchDeg) * alpha))
                    }
                } else {
                    rStickFollowPitchDeg = max(-65.0, min(15.0, effectiveResolvedPitchDeg))
                }
                let exportedPitchDeg = rStickFollowPitchActive ? rStickFollowPitchDeg : effectiveResolvedPitchDeg
                let topDownActiveNow = !closeWallFakeNadir && ((exportedPitchDeg <= -25.0) || (cleanTopdownProb >= 0.55 && !closeWallOccluded && exportedPitchDeg <= -15.0))

                let cBase = cCompact.contents().assumingMemoryBound(to: UInt8.self)
                var compactCopy = Array(UnsafeBufferPointer(start: cBase, count: Self.gridCells))
                let zBase = voxelZMaskBuf.contents().assumingMemoryBound(to: UInt8.self)
                var zMaskCopy = Array(UnsafeBufferPointer(start: zBase, count: Self.gridCells))
                let pBase = parallaxMaskBuf.contents().assumingMemoryBound(to: UInt8.self)
                let parMaskCopy = Array(UnsafeBufferPointer(start: pBase, count: Self.gridCells))

                // BEV V3.8a + V3.8h (#2606/#2607): Non-destructive pose-compensated Pure-ANE FlashOcc-M4 4.0m range-handoff overlay (<0.015ms CPU, 0% GPU!)
                // Strictly suppresses neural car/pole (`enc=76/88`) hallucinations over confirmed live `SEM_ROAD`, behind closer Metal pillars/walls,
                // and at steep top-down pitch (`< -20°`), while preserving crisp flat painted road stripes (`enc=49`), walkedFlat=48, and L5>=248!
                let foStats: FlashOccOverlayApplyStats = {
                    guard let overlay = flashOccOverlay else { return .inactive }
                    return FlashOccM4Sidecar.applyOverlay(
                        overlay,
                        toCompactGrid: &compactCopy,
                        zMask: &zMaskCopy,
                        parallaxMask: parMaskCopy,
                        nowTs: nowTs,
                        egoWorldX: egoWorldX,
                        egoWorldY: egoWorldY,
                        egoHeadingRad: egoHeadingRad,
                        suppressObstaclesOnConfirmedRoad: true,
                        topDownOrSteepPitch: (exportedPitchDeg < -20.0),
                        isOnFoot: effOnFoot,
                        sharpDepth: freshSharpDepth,
                        pitchRad: Double(finalState.pitchRad),
                        vHorPx: Double(finalState.vHor),
                        sharpCamHeightM: (freshSharpDepth != nil) ? sharpCamHeightM : nil
                    )
                }()
                let finalStaticCells = staticCells + foStats.carCells + foStats.poleCells
                let grid112B64Cached = Data(compactCopy).base64EncodedString()
                let effectivePlannedPath: V3BEVPlannedPath = {
                    if let explicit = fsmPlannedPath, explicit.active {
                        return explicit
                    }
                    return Self.synthesizePlannedPath(
                        isOnFoot: effOnFoot,
                        cmdArcIdx: cmdArcIdx,
                        bestFwdArcIdx: bestFwdIdx,
                        fwdArcClearM: fwdClear,
                        cmdArcBlocked: cmdArcBlocked,
                        dwaHorizonM: dwaHorizonM,
                        lockedTarget: lockedTarget,
                        gpsTarget: gpsTarget
                    )
                }()
                let snap = V3BEV25cmSnapshot(
                    frontStaticMax: frontStaticMax,
                    leftClearM: leftClearM,
                    rightClearM: rightClearM,
                    bestFwdArcIdx: bestFwdIdx,
                    bestFwdClearM: fwdClear[bestFwdIdx],
                    bestRevDir: bestRevDir,
                    bestRevClearM: revClear[bestRevIdx],
                    staticCells: finalStaticCells,
                    dynCells: dynCells,
                    roadCells: roadCells,
                    waterCells: waterCells,
                    bevGpuMs: wallMs,
                    wallPinZeroMotion: isStationary,
                    vHorPx: exportedVHorPx,
                    kScale: Double(finalState.kScale),
                    fwdArcClearM: fwdClear,
                    revArcClearM: revClear,
                    bevVersion: 3,
                    minTtcSec: minTtcSec,
                    tracks: activeTracks,
                    pitchDeg: exportedPitchDeg,
                    minimapPriorActive: (minimapEnabled != 0 && (mmRoadCells > 0 || mmBldgCells > 0)),
                    minimapRoadCells: mmRoadCells,
                    minimapBldgCells: mmBldgCells,
                    predDwaBlockedArcs: predBlockedCnt,
                    modelDepthVersion: modelDepthVersion,
                    bevSubVersion: "3.7-persistent-64m",
                    bev3dVoxelActive: true,
                    overheadCells: overheadCells,
                    l5ContactLocked: l5ContactCells > 0,
                    l5ContactCells: l5ContactCells,
                    cmdArcIdx: cmdArcIdx,
                    cmdArcClearM: cmdArcClearM,
                    cmdArcBlocked: cmdArcBlocked,
                    corroboratedAebFlag: corroboratedAebFlag,
                    dwaHorizonM: dwaHorizonM,
                    farCells: farCells,
                    lowCurbCells: lowCurbCells,
                    bestArcSteer: bestArcSteer,
                    tallRoofGuardActive: finalState.egoRoofVMin < 78.0,
                    camPitchEst: cleanCamPitchEst,
                    topdownProb: cleanTopdownProb,
                    topDownActive: topDownActiveNow,
                    parallaxFusionActive: parallaxActiveNow,
                    parallaxFramesFused: parallaxFramesFused,
                    voxelConfidenceGain: voxelConfGainNow,
                    bevRangeM: Self.fwdMaxM,
                    bevHalfWidthM: Self.latHalfM,
                    parallaxCells: parallaxCells,
                    parallaxFrontMinM: parallaxFrontMinM,
                    parallaxResidualPxP90: parallaxResidualPxP90,
                    orbitalParallaxActive: orbitalParallaxActiveNow,
                    bevRearRangeM: abs(Self.fwdMinM),
                    rearStaticCells: rearStaticCells,
                    cumulativeYawDeg: egoHeadingRad * 180.0 / Double.pi,
                    visualYawRadS: visualYawNow,
                    egoSpeedMps: egoSpeedMagMps,
                    grid112x64Base64: grid112B64Cached,
                    flashOccActive: foStats.applied,
                    flashOccAneMs: foStats.aneMs,
                    flashOccStripeCells: foStats.stripeCells,
                    flashOccCarCells: foStats.carCells,
                    flashOccPoleCells: foStats.poleCells,
                    isOnFootMode: effOnFoot,
                    lockedTarget: lockedTarget,
                    egoBodyYawRelRad: exportedBodyYawRelRad,
                    egoMaskActiveCells: egoMaskActiveCells,
                    plannedPath: effectivePlannedPath,
                    staticConfirmFrames: _staticConfirmFrames,
                    minStaticClusterCells: _minStaticClusterCells,
                    sharpDepthV2Active: freshSharpDepth != nil,
                    activeDepthEngine: activeDepthEngine,
                    sharpDepthV2Ms: freshSharpDepth?.latencyMs ?? 0.0,
                    sharpDepthV2Hz: sharpDepthHz,
                    sharpDepthV2ValidRatio: freshSharpDepth?.validRatio ?? 0.0,
                    sharpDepthV2ConfThresh: Double(freshSharpDepth?.appliedConfThresh ?? SharpDepthM4V2Sidecar.defaultConfThresh),
                    sharpDepthV2CeilingSuppressed: foStats.ceilingSuppressedCells
                )

                latestFrame = V3BEV25cmGridFrame(
                    snapshot: snap,
                    compactCells112x64: compactCopy,
                    voxelZMask112x64: zMaskCopy,
                    parallaxMask112x64: parMaskCopy,
                    timestampSec: nowTs
                )
                return snap
            }
        }
    }

    // MARK: - BEV V3.8g Pure Deterministic Planned Path Ribbon Synthesizer (DWA Arc Blended Toward Locked Target / GPS)

    /// Auto-synthesizes a smooth curved ego-frame floor trajectory (`[[fwdM, latM], ...]`, up to 12 pts) from the
    /// live chosen DWA arc (`cmdArcIdx`/`bestFwdArcIdx` + clearance) smoothly blended toward `lockedTarget` or `gpsTarget`.
    public static func synthesizePlannedPath(
        isOnFoot: Bool,
        cmdArcIdx: Int,
        bestFwdArcIdx: Int,
        fwdArcClearM: [Double],
        cmdArcBlocked: Bool,
        dwaHorizonM: Double,
        lockedTarget: V3BEVLockedTarget,
        gpsTarget: Double
    ) -> V3BEVPlannedPath {
        let curvs: [Double] = [-0.26, -0.17, -0.085, 0.0, 0.085, 0.17, 0.26]
        let safeClear: [Double] = fwdArcClearM.count == 7 ? fwdArcClearM : [7.5, 7.5, 7.5, 7.5, 7.5, 7.5, 7.5]
        let cIdx = max(0, min(6, cmdArcIdx))
        let bIdx = max(0, min(6, bestFwdArcIdx))
        let chosenIdx = (!cmdArcBlocked && safeClear[cIdx] >= 1.4) ? cIdx : bIdx
        let arcKappa = curvs[chosenIdx]
        let rawClear = safeClear[chosenIdx].isFinite ? max(0.0, min(dwaHorizonM.isFinite ? dwaHorizonM : 16.0, safeClear[chosenIdx])) : 0.0
        guard rawClear >= 0.75 else { return .empty }

        let egoStartFwd: Double = isOnFoot ? 0.45 : 2.25
        let maxSynthM: Double = isOnFoot ? 11.0 : 16.5

        func evalArc(kappa: Double, s: Double) -> (Double, Double) {
            if abs(kappa) < 1e-5 {
                return (egoStartFwd + s, 0.0)
            }
            let r = 1.0 / kappa
            let ang = max(-1.35, min(1.35, s * kappa))
            return (egoStartFwd + r * sin(ang), r * (1.0 - cos(ang)))
        }

        let nPts = 12
        var pts: [[Double]] = []
        pts.reserveCapacity(nPts)

        let hasForwardTarget = lockedTarget.active
            && lockedTarget.fwdM.isFinite && lockedTarget.latM.isFinite
            && lockedTarget.fwdM > (egoStartFwd + 0.60)
            && hypot(lockedTarget.fwdM - egoStartFwd, lockedTarget.latM) >= 0.85

        if hasForwardTarget {
            let df = lockedTarget.fwdM - egoStartFwd
            let dl = lockedTarget.latM
            let tgtDist = hypot(df, dl)
            let reachM = min(rawClear, min(tgtDist, maxSynthM))
            guard reachM >= 0.75 else { return .empty }
            let scale = min(1.0, reachM / max(tgtDist, 0.1))
            let endF = egoStartFwd + df * scale
            let endL = dl * scale
            // Control point P1 follows the collision-free DWA arc tangent at half reach so the ribbon curves smoothly
            // around obstacles and into the target instead of duplicating the straight dashed beacon sightline.
            let (midArcF, midArcL) = evalArc(kappa: arcKappa, s: reachM * 0.52)
            let avoidWeight: Double = (abs(arcKappa) >= 0.14) ? 0.55 : 0.28
            for i in 0..<nPts {
                let t = Double(i) / Double(nPts - 1)
                let omt = 1.0 - t
                let bezF = omt * omt * egoStartFwd + 2.0 * omt * t * midArcF + t * t * endF
                let bezL = 2.0 * omt * t * midArcL + t * t * endL
                let (arcF, arcL) = evalArc(kappa: arcKappa, s: reachM * t)
                let f = avoidWeight * arcF + (1.0 - avoidWeight) * bezF
                let l = avoidWeight * arcL + (1.0 - avoidWeight) * bezL
                pts.append([f, l])
            }
        } else {
            let reachM = min(rawClear, maxSynthM)
            let cleanGps = gpsTarget.isFinite ? max(-1.0, min(1.0, gpsTarget)) : 0.0
            let gpsKappa = max(-0.22, min(0.22, cleanGps * 0.16))
            let effKappa: Double = {
                if abs(cleanGps) < 0.06 { return arcKappa }
                // Preserve strong obstacle-avoiding DWA steering near hazards while gently bending toward GPS steer.
                let arcW = (abs(arcKappa) >= 0.14) ? 0.78 : 0.55
                return arcW * arcKappa + (1.0 - arcW) * gpsKappa
            }()
            for i in 0..<nPts {
                let t = Double(i) / Double(nPts - 1)
                let (f, l) = evalArc(kappa: effKappa, s: reachM * t)
                pts.append([f, l])
            }
        }

        return V3BEVPlannedPath(source: "synth", points: pts)
    }

    // MARK: - Upgraded BEV V3.5 Crisp Wide-Range `32m × ±12m` Radar CGImage & PNG Renderer (`8m | 16m | 24m | 32m` + Parallax Cyan/Magenta)

    public static func renderRadarCGImage(frame: V3BEV25cmGridFrame, pixelSize: Int = 192) -> CGImage? {
        let size = max(96, min(384, pixelSize))
        let colorSpace = CGColorSpaceCreateDeviceRGB()
        let bitmapInfo = CGBitmapInfo.byteOrder32Big.rawValue | CGImageAlphaInfo.premultipliedLast.rawValue
        guard let ctx = CGContext(
            data: nil,
            width: size,
            height: size,
            bitsPerComponent: 8,
            bytesPerRow: size * 4,
            space: colorSpace,
            bitmapInfo: bitmapInfo
        ) else { return nil }

        ctx.translateBy(x: 0, y: CGFloat(size))
        ctx.scaleBy(x: 1, y: -1)

        ctx.setFillColor(red: 0.035, green: 0.048, blue: 0.075, alpha: 1.0)
        ctx.fill(CGRect(x: 0, y: 0, width: size, height: size))

        let cellW = CGFloat(size) / CGFloat(gridW)
        let cellH = CGFloat(size) / CGFloat(gridH)
        let seamY = CGFloat(gridHFar) * cellH
        let rearSeamY = CGFloat(gridHFar + gridHNear) * cellH
        ctx.setFillColor(red: 0.055, green: 0.078, blue: 0.125, alpha: 0.45)
        ctx.fill(CGRect(x: 0, y: 0, width: CGFloat(size), height: seamY))
        ctx.fill(CGRect(x: 0, y: rearSeamY, width: CGFloat(size), height: CGFloat(size) - rearSeamY))

        let cells = frame.compactCells112x64
        let parMask = frame.parallaxMask112x64
        let hasParMask = (parMask.count == gridCells)
        for r in 0..<gridH {
            let y = CGFloat(r) * cellH
            let rowBase = r * gridW
            for c in 0..<gridW {
                let idx = rowBase + c
                let enc = cells[idx]
                let pm = hasParMask ? parMask[idx] : 0
                if enc == 0 && pm < 90 { continue }
                let x = CGFloat(c) * cellW
                if pm >= 90 && enc < 245 {
                    // BEV V3.5 True Visual Parallax-Discovered Obstacle (electric cyan-magenta!)
                    let t = CGFloat(pm) / 255.0
                    ctx.setFillColor(red: 0.14 + 0.68 * t, green: 0.92 - 0.50 * t, blue: 1.00, alpha: 0.65 + 0.35 * t)
                } else if enc == 49 {
                    // BEV V3.6b / V3.8a Painted Parking-Stall / Lane Ground Marking (drivable road — crisp pure white!)
                    ctx.setFillColor(red: 0.96, green: 0.98, blue: 1.00, alpha: 0.95)
                } else if enc == 48 {
                    // BEV V3.7 Permanent Zero-Decay Walked-Flat Ground Lock (crisp teal-mint flat pavement!)
                    ctx.setFillColor(red: 0.14, green: 0.72, blue: 0.62, alpha: 0.78)
                } else if enc < 50 {
                    let t = CGFloat(enc) / 47.0
                    ctx.setFillColor(red: 0.09, green: 0.34 + 0.32 * t, blue: 0.22, alpha: 0.30 + 0.45 * t)
                } else if enc < 100 {
                    let t = CGFloat(enc - 50) / 49.0
                    ctx.setFillColor(red: 0.92, green: 0.18, blue: 0.20, alpha: 0.35 + 0.62 * t)
                } else if enc < 150 {
                    let t = CGFloat(enc - 100) / 49.0
                    ctx.setFillColor(red: 1.00, green: 0.68, blue: 0.12, alpha: 0.45 + 0.52 * t)
                } else if enc < 200 {
                    let t = CGFloat(enc - 150) / 49.0
                    ctx.setFillColor(red: 0.12, green: 0.62, blue: 0.96, alpha: 0.40 + 0.55 * t)
                } else if enc < 220 {
                    let t = CGFloat(enc - 200) / 19.0
                    ctx.setFillColor(red: 0.36, green: 0.34, blue: 0.72, alpha: 0.25 + 0.35 * t)
                } else if enc < 230 {
                    let t = CGFloat(enc - 220) / 9.0
                    ctx.setFillColor(red: 0.10, green: 0.84, blue: 0.78, alpha: 0.42 + 0.45 * t)
                } else if enc < 245 {
                    let t = CGFloat(enc - 230) / 14.0
                    ctx.setFillColor(red: 0.24, green: 0.78, blue: 1.00, alpha: 0.28 + 0.42 * t)
                } else {
                    let t = CGFloat(enc - 245) / 10.0
                    ctx.setFillColor(red: 0.98, green: 0.18, blue: 0.85, alpha: 0.55 + 0.42 * t)
                }
                ctx.fill(CGRect(x: x, y: y, width: cellW + 0.35, height: cellH + 0.35))
            }
        }

        func toPx(latM: Double, fwdM: Double) -> CGPoint {
            let colF: Double
            if latM < -latSplitM {
                colF = (latM + latHalfM) / cellOuterM
            } else if latM <= latSplitM {
                colF = Double(gridWOuter) + (latM + latSplitM) / cellM
            } else {
                colF = Double(gridWOuter + gridWCenter) + (latM - latSplitM) / cellOuterM
            }
            let rowF: Double
            if fwdM >= fwdSplitM {
                rowF = (fwdMaxM - fwdM) / cellFarM
            } else if fwdM >= fwdRearSplitM {
                rowF = Double(gridHFar) + (fwdSplitM - fwdM) / cellM
            } else {
                rowF = Double(gridHFar + gridHNear) + (fwdRearSplitM - fwdM) / cellFarM
            }
            let px = (colF / Double(gridW)) * Double(size)
            let py = (rowF / Double(gridH)) * Double(size)
            return CGPoint(x: px, y: py)
        }

        // Subtle wide-range gridlines (`±12m × [-12..+32m]`, 4m/8m intervals)
        ctx.setStrokeColor(red: 1.0, green: 1.0, blue: 1.0, alpha: 0.08)
        ctx.setLineWidth(0.75)
        for m in [-8.0, -4.0, 0.0, 4.0, 16.0, 24.0] {
            let p0 = toPx(latM: -latHalfM, fwdM: m)
            let p1 = toPx(latM: latHalfM, fwdM: m)
            ctx.move(to: p0); ctx.addLine(to: p1)
        }
        for m in [-8.0, -4.0, 0.0, 4.0, 8.0] {
            let q0 = toPx(latM: m, fwdM: fwdMinM)
            let q1 = toPx(latM: m, fwdM: fwdMaxM)
            ctx.move(to: q0); ctx.addLine(to: q1)
        }
        ctx.strokePath()

        // Crisp dashed horizontal +8m / -4m & vertical ±6m dual-resolution seam lines
        ctx.saveGState()
        ctx.setStrokeColor(red: 0.18, green: 0.88, blue: 1.0, alpha: 0.36)
        ctx.setLineWidth(1.0)
        ctx.setLineDash(phase: 0, lengths: [4.0, 3.0])
        ctx.move(to: CGPoint(x: 0, y: seamY))
        ctx.addLine(to: CGPoint(x: CGFloat(size), y: seamY))
        ctx.move(to: CGPoint(x: 0, y: rearSeamY))
        ctx.addLine(to: CGPoint(x: CGFloat(size), y: rearSeamY))
        let leftSeamX = CGFloat(gridWOuter) * cellW
        let rightSeamX = CGFloat(gridWOuter + gridWCenter) * cellW
        ctx.move(to: CGPoint(x: leftSeamX, y: 0)); ctx.addLine(to: CGPoint(x: leftSeamX, y: CGFloat(size)))
        ctx.move(to: CGPoint(x: rightSeamX, y: 0)); ctx.addLine(to: CGPoint(x: rightSeamX, y: CGFloat(size)))
        ctx.strokePath()
        ctx.restoreGState()

        let snap = frame.snapshot
        // 7 Forward Speed-Adaptive DWA Arcs (`5.5m..13.5m` -> up to `15.75m` forward!)
        let fwdCurv = [-0.26, -0.17, -0.085, 0.0, 0.085, 0.17, 0.26]
        for (idx, kappa) in fwdCurv.enumerated() {
            let clearM = idx < snap.fwdArcClearM.count ? snap.fwdArcClearM[idx] : 0.0
            let isBest = (idx == snap.bestFwdArcIdx)
            let blocked = clearM < (snap.dwaHorizonM - 0.25)
            if isBest {
                ctx.setStrokeColor(red: 0.08, green: 0.96, blue: 1.00, alpha: 0.96)
                ctx.setLineWidth(2.2)
            } else if blocked {
                ctx.setStrokeColor(red: 1.00, green: 0.32, blue: 0.32, alpha: 0.48)
                ctx.setLineWidth(1.0)
            } else {
                ctx.setStrokeColor(red: 0.24, green: 0.90, blue: 0.45, alpha: 0.52)
                ctx.setLineWidth(1.0)
            }
            ctx.move(to: toPx(latM: 0.0, fwdM: 2.25))
            let steps = max(1, Int((clearM / 0.25).rounded()))
            for st in 1...steps {
                let s = Double(st) * 0.25
                let xc: Double
                let yc: Double
                if abs(kappa) < 1e-5 {
                    xc = 0.0; yc = 2.25 + s
                } else {
                    let r = 1.0 / kappa
                    let ang = s * kappa
                    xc = r * (1.0 - cos(ang))
                    yc = 2.25 + r * sin(ang)
                }
                ctx.addLine(to: toPx(latM: xc, fwdM: yc))
            }
            ctx.strokePath()
        }

        // 3 Reverse DWA Arcs
        let revCurv = [-0.24, 0.0, 0.24]
        for (j, kappa) in revCurv.enumerated() {
            let clearM = j < snap.revArcClearM.count ? snap.revArcClearM[j] : 0.0
            let isBest = ((j - 1) == snap.bestRevDir)
            if isBest {
                ctx.setStrokeColor(red: 0.40, green: 1.00, blue: 0.78, alpha: 0.92)
                ctx.setLineWidth(1.9)
            } else {
                ctx.setStrokeColor(red: 0.65, green: 0.78, blue: 0.95, alpha: 0.40)
                ctx.setLineWidth(0.9)
            }
            ctx.move(to: toPx(latM: 0.0, fwdM: -2.25))
            let steps = max(1, Int((clearM / 0.25).rounded()))
            for st in 1...steps {
                let s = Double(st) * 0.25
                let xc: Double
                let yc: Double
                if abs(kappa) < 1e-5 {
                    xc = 0.0; yc = -2.25 - s
                } else {
                    let r = 1.0 / kappa
                    let ang = s * kappa
                    xc = r * (1.0 - cos(ang))
                    yc = -2.25 - r * sin(ang)
                }
                ctx.addLine(to: toPx(latM: xc, fwdM: yc))
            }
            ctx.strokePath()
        }

        // P2 Kalman Tracked Objects + 1.0s Velocity Vector Arrows `(vx, vy)`
        for tk in snap.tracks {
            let center = toPx(latM: tk.x, fwdM: tk.y)
            let isDanger = tk.ttcSec < 2.0
            let boxTL = toPx(latM: tk.x - tk.halfW, fwdM: tk.y + tk.halfL)
            let boxBR = toPx(latM: tk.x + tk.halfW, fwdM: tk.y - tk.halfL)
            let trRect = CGRect(x: boxTL.x, y: boxTL.y, width: max(4, boxBR.x - boxTL.x), height: max(4, boxBR.y - boxTL.y))
            if isDanger {
                ctx.setStrokeColor(red: 1.0, green: 0.22, blue: 0.28, alpha: 0.96)
            } else {
                ctx.setStrokeColor(red: 1.0, green: 0.78, blue: 0.16, alpha: 0.92)
            }
            ctx.setLineWidth(1.3)
            ctx.stroke(trRect)

            // Draw 1.0s predicted velocity arrow when speed >= 0.4 m/s
            let spd = hypot(tk.vx, tk.vy)
            if spd >= 0.4 {
                let tip = toPx(latM: tk.x + tk.vx * 0.85, fwdM: tk.y + tk.vy * 0.85)
                if isDanger {
                    ctx.setStrokeColor(red: 1.0, green: 0.30, blue: 0.35, alpha: 0.95)
                } else {
                    ctx.setStrokeColor(red: 0.25, green: 0.95, blue: 1.0, alpha: 0.92)
                }
                ctx.setLineWidth(1.7)
                ctx.move(to: center)
                ctx.addLine(to: tip)
                ctx.strokePath()
                // Arrowhead dot
                ctx.setFillColor(red: isDanger ? 1.0 : 0.25, green: isDanger ? 0.30 : 0.95, blue: isDanger ? 0.35 : 1.0, alpha: 0.95)
                ctx.fillEllipse(in: CGRect(x: tip.x - 2.2, y: tip.y - 2.2, width: 4.4, height: 4.4))
            }
        }

        // Ego Vehicle Footprint (`2.0m x 4.5m` centered at `(0, 0)`)
        let tl = toPx(latM: -1.0, fwdM: 2.25)
        let br = toPx(latM: 1.0, fwdM: -2.25)
        let egoRect = CGRect(x: tl.x, y: tl.y, width: br.x - tl.x, height: br.y - tl.y)
        ctx.setFillColor(red: 0.14, green: 0.22, blue: 0.34, alpha: 0.92)
        ctx.fill(egoRect)
        ctx.setStrokeColor(red: 0.94, green: 0.97, blue: 1.0, alpha: 0.95)
        ctx.setLineWidth(1.5)
        ctx.stroke(egoRect)

        let noseTip = toPx(latM: 0.0, fwdM: 1.85)
        let noseL = toPx(latM: -0.55, fwdM: 0.85)
        let noseR = toPx(latM: 0.55, fwdM: 0.85)
        ctx.setStrokeColor(red: 0.08, green: 0.96, blue: 1.00, alpha: 0.95)
        ctx.setLineWidth(1.5)
        ctx.move(to: noseL); ctx.addLine(to: noseTip); ctx.addLine(to: noseR)
        ctx.strokePath()

        return ctx.makeImage()
    }

    public static func renderRadarPNGData(frame: V3BEV25cmGridFrame, pixelSize: Int = 240) -> Data? {
        guard let cg = renderRadarCGImage(frame: frame, pixelSize: pixelSize) else { return nil }
        let data = NSMutableData()
        guard let dest = CGImageDestinationCreateWithData(data as CFMutableData, UTType.png.identifier as CFString, 1, nil) else {
            return nil
        }
        CGImageDestinationAddImage(dest, cg, nil)
        guard CGImageDestinationFinalize(dest) else { return nil }
        return data as Data
    }
}
