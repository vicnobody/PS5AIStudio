// V3MetalBEVOccupancySensor.swift — BEV V3.3 Apple M4 Metal GPU Dual-Resolution 16m Local 3D Occupancy Voxel Engine
// (`48x64x8` FP16 = `24,576` voxels = `96 KB` active: Near `48x48 @ 25cm [-4..+8m)` + Far `16x48 @ 50cm [+8..+16m]`, `0..2.80m` height).
//
// Upgrades over BEV V3.2 (`379ca35`, audited 92-clip / 81-unseen `V3.3` `#1903/#1904` + all 4 Red-Team catches):
//   - Upgrade #1 (Dual-Resolution `16m` Horizon): `48x64x8` FP16 (`96 KB` active, ZERO atomics), exact 3-piece continuous
//     seam warp (`0.0000m` error), `#1904` Catch #1 `-1.0` far-zone negative log-odds floor (zero seam debt!), and
//     speed-adaptive DWA rollout (`s_max = clamp(v * 0.85, 5.5, 13.5m)` -> up to `15.75m` forward!) + `bestArcSteer`.
//   - Upgrade #2 (`#1904` Catch #4 Tall-Vehicle Roof Guard): 1-frame-lag race-free `egoRoofVMin` (`< 0.54*H`) + `+3px` upward
//     rim exclusion strictly for `SEM_VEHICLE` dynamic voxels (never touches `SEM_WALL` shutters or `v >= 0.54*H`).
//   - Upgrade #3 (Coherent Low-Curb / Planter Sub-Bin `bin 0 [0.15..0.35m)`): Near-field `<= 8m` `3x3 >= 4px` coherent
//     `SEM_WALL` (`p>=0.60, exc>=0.14`) / `SEM_OTHER` (`p>=0.60, exc>=0.20`) with `p_road < 0.15`.
//   - `#1904` Catch #3 (`3x3` 8-Neighbor `dyn_occ` Speckle Filter before Vision DWA — cures live E250/E251 `dynCells=1` AEB!)
//     + `#1904` Catch #2 (`corroboratedAebFlag` strictly `<= 5.50m` on post-speckle-filter `occ_vision`!).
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

    public init(
        frontStaticMax: Double = 0.0,
        leftClearM: Double = 5.5,
        rightClearM: Double = 5.5,
        bestFwdArcIdx: Int = 3,
        bestFwdClearM: Double = 5.5,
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
        fwdArcClearM: [Double] = [5.5, 5.5, 5.5, 5.5, 5.5, 5.5, 5.5],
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
        bevSubVersion: String = "3.3-3dvoxel-16m",
        bev3dVoxelActive: Bool = true,
        overheadCells: Int = 0,
        l5ContactLocked: Bool = false,
        l5ContactCells: Int = 0,
        cmdArcIdx: Int = 3,
        cmdArcClearM: Double = 5.5,
        cmdArcBlocked: Bool = false,
        corroboratedAebFlag: Bool = false,
        dwaHorizonM: Double = 5.5,
        farCells: Int = 0,
        lowCurbCells: Int = 0,
        bestArcSteer: Double = 0.0,
        tallRoofGuardActive: Bool = false,
        camPitchEst: Double = 0.0,
        topdownProb: Double = 0.0,
        topDownActive: Bool? = nil,
        parallaxFusionActive: Bool = false,
        parallaxFramesFused: Int = 0,
        voxelConfidenceGain: Double = 0.0
    ) {
        self.frontStaticMax = frontStaticMax.isFinite ? max(0.0, min(1.0, frontStaticMax)) : 0.0
        self.leftClearM = leftClearM.isFinite ? max(0.0, min(16.0, leftClearM)) : 0.0
        self.rightClearM = rightClearM.isFinite ? max(0.0, min(16.0, rightClearM)) : 0.0
        self.bestFwdArcIdx = max(0, min(6, bestFwdArcIdx))
        self.bestFwdClearM = bestFwdClearM.isFinite ? max(0.0, min(16.0, bestFwdClearM)) : 0.0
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
        self.fwdArcClearM = fwdArcClearM.count == 7 ? fwdArcClearM.map { $0.isFinite ? max(0.0, min(16.0, $0)) : 0.0 } : [5.5, 5.5, 5.5, 5.5, 5.5, 5.5, 5.5]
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
        self.bevSubVersion = bevSubVersion.isEmpty ? "3.3-3dvoxel-16m" : bevSubVersion
        self.bev3dVoxelActive = bev3dVoxelActive
        self.overheadCells = max(0, overheadCells)
        self.l5ContactLocked = l5ContactLocked
        self.l5ContactCells = max(0, l5ContactCells)
        self.cmdArcIdx = max(0, min(6, cmdArcIdx))
        self.cmdArcClearM = cmdArcClearM.isFinite ? max(0.0, min(16.0, cmdArcClearM)) : 0.0
        self.cmdArcBlocked = cmdArcBlocked
        self.corroboratedAebFlag = corroboratedAebFlag
        self.dwaHorizonM = dwaHorizonM.isFinite ? max(5.5, min(16.0, dwaHorizonM)) : 5.5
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
    }

    public static let empty = V3BEV25cmSnapshot()

    private static func r3(_ v: Double) -> Double {
        v.isFinite ? (v * 1000.0).rounded() / 1000.0 : 0.0
    }

    private static func r2(_ v: Double) -> Double {
        v.isFinite ? (v * 100.0).rounded() / 100.0 : 0.0
    }

    public func toDictionary() -> [String: Any] {
        [
            "bevVersion": bevVersion,
            "bevSubVersion": bevSubVersion,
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
            "minimapPriorActive": minimapPriorActive,
            "minimapRoadCells": minimapRoadCells,
            "minimapBldgCells": minimapBldgCells,
            "predDwaBlockedArcs": predDwaBlockedArcs,
            "modelDepthVersion": modelDepthVersion
        ]
    }
}

/// Compact immutable dual-resolution `64x48` (plus backward-compatible `48x48` near slice) grid + snapshot for `/api/v3/bev25cm`, `/api/v3/bev25cm.png`, and Dashboard Mini-Radar.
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
    public let compactCells48x48: [UInt8] // Near zone `rows 16..63` `[-4..+8m)` @ 25cm (100% backward-compatible!)
    public let compactCells64x48: [UInt8] // Full dual-res `64x48` (`rows 0..15` far 50cm + `rows 16..63` near 25cm)
    public let voxelZMask64x48: [UInt8]   // Additive 8-bit exact Z-slice occupancy bitmask (`bit 0` low-curb, `bits 1..5` walls/dyn, `bits 6..7` overhead)
    public let timestampSec: Double

    public init(
        snapshot: V3BEV25cmSnapshot = .empty,
        compactCells48x48: [UInt8] = Array(repeating: 0, count: 48 * 48),
        compactCells64x48: [UInt8]? = nil,
        voxelZMask64x48: [UInt8]? = nil,
        timestampSec: Double = 0.0
    ) {
        self.snapshot = snapshot
        if let full = compactCells64x48, full.count == 64 * 48 {
            self.compactCells64x48 = full
            let nearOff = 16 * 48
            self.compactCells48x48 = Array(full[nearOff..<(nearOff + 48 * 48)])
        } else {
            let near = compactCells48x48.count == 48 * 48 ? compactCells48x48 : Array(repeating: 0, count: 48 * 48)
            self.compactCells48x48 = near
            self.compactCells64x48 = Array(repeating: 0, count: 16 * 48) + near
        }
        if let zm = voxelZMask64x48, zm.count == 64 * 48 {
            self.voxelZMask64x48 = zm
        } else {
            self.voxelZMask64x48 = Array(repeating: 0, count: 64 * 48)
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

    public func toEndpointDictionary() -> [String: Any] {
        [
            "ok": true,
            "bevVersion": snapshot.bevVersion,
            "bevSubVersion": snapshot.bevSubVersion,
            "gridN": V3MetalBEVOccupancySensor.gridN,
            "gridW": V3MetalBEVOccupancySensor.gridW,
            "gridH": V3MetalBEVOccupancySensor.gridH,
            "gridHFar": V3MetalBEVOccupancySensor.gridHFar,
            "zBins": V3MetalBEVOccupancySensor.zBins,
            "dzM": V3MetalBEVOccupancySensor.dzM,
            "cellM": V3MetalBEVOccupancySensor.cellM,
            "cellFarM": V3MetalBEVOccupancySensor.cellFarM,
            "fwdSplitM": V3MetalBEVOccupancySensor.fwdSplitM,
            "fwdMaxM": V3MetalBEVOccupancySensor.fwdMaxM,
            "fwdMinM": V3MetalBEVOccupancySensor.fwdMinM,
            "latHalfM": V3MetalBEVOccupancySensor.latHalfM,
            "egoW": V3MetalBEVOccupancySensor.egoWM,
            "egoL": V3MetalBEVOccupancySensor.egoLM,
            "encoding": "u8_v33: 0=empty,1..49=road,50..99=static_3d,100..149=dyn_3d,150..199=water,200..219=mm_bldg,220..229=low_curb,230..244=overhead_3d,245..255=l5_contact",
            "timestampSec": timestampSec,
            "bev25cm": snapshot.toDictionary(),
            "grid48x48Base64": base64Grid(),
            "grid64x48Base64": base64Grid64x48()
        ]
    }
}

// MARK: - Apple M4 Metal Compute BEV V3.3 48x64x8 Dual-Resolution 16m Local 3D Occupancy Voxel Sensor

public final class V3MetalBEVOccupancySensor: @unchecked Sendable {
    public static let gridN: Int = 48         // Near-zone width & near-zone rows (48x48)
    public static let gridW: Int = 48         // Lateral columns @ 25cm: [-6.0..+6.0m)
    public static let gridHFar: Int = 16      // Far rows 0..15  @ 50cm: [+8.0..+16.0m]
    public static let gridHNear: Int = 48     // Near rows 16..63 @ 25cm: [-4.0..+8.0m)
    public static let gridH: Int = 64         // Total dual-res rows (`16 + 48 = 64`)
    public static let gridCells: Int = 64 * 48 // 3,072 cells
    public static let nearCells: Int = 48 * 48 // 2,304 near cells (P1 minimap prior)
    public static let zBins: Int = 8
    public static let voxelCount: Int = 8 * 64 * 48 // 24,576 voxels (`48 KB` FP16 per volume; `96 KB` total active!)
    public static let dzM: Double = 0.35
    public static let cellM: Double = 0.25
    public static let cellFarM: Double = 0.50
    public static let fwdSplitM: Double = 8.0
    public static let fwdMaxM: Double = 16.0
    public static let fwdMinM: Double = -4.0
    public static let latHalfM: Double = 6.0
    public static let egoWM: Double = 2.0
    public static let egoLM: Double = 4.5
    public static let semH: Int = 144
    public static let semW: Int = 256
    public static let detH: Int = 36
    public static let detW: Int = 64
    public static let maxDynBoxes: Int = 24
    public static let maxTracks: Int = 12

    /// Exact 3-piece continuous dual-resolution inverse `fwd (m) -> row center index [0..63]` (`0.00000000` round-trip error!).
    public static func fwdToRowF(_ fwd: Double) -> Double {
        if fwd >= 8.25 {
            return (15.75 - fwd) / cellFarM
        } else if fwd >= 7.875 {
            return 15.0 + (8.25 - fwd) / 0.375
        } else {
            return 16.0 + (7.875 - fwd) / cellM
        }
    }

    /// Exact dual-resolution row center `row [0..63] -> fwd (m)`.
    public static func rowToFwdM(_ r: Int) -> Double {
        if r < gridHFar {
            return fwdMaxM - (Double(r) + 0.5) * cellFarM
        }
        return fwdSplitM - (Double(r - gridHFar) + 0.5) * cellM
    }

    // Locked camera & temporal constants (aligned with BEV V3.2 Cand G.1 `#1878`)
    public static let hfovDeg: Double = 68.0
    public static let fxPx: Float = Float((256.0 * 0.5) / tan(68.0 * Double.pi / 360.0)) // 189.7678
    public static let fyPx: Float = fxPx
    public static let cxPx: Float = 127.5
    public static let camHeightM: Float = 2.15
    public static let camBehindEgoM: Float = 4.50
    public static let tauStaticSec: Double = 3.0
    public static let tauDynamicSec: Double = 0.45
    public static let tauRoadSec: Double = 1.5
    public static let tauContactSec: Double = 6.0
    public static let flowYawRadSScale: Double = 1.25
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
        // BEV V3.4 Active-Perception (`192 B`, exact 16-byte aligned: wide pitch + low-speed ±5° micro-parallax)
        var camPitchEstDeg: Float
        var topdownProbIn: Float
        var parallaxActive: UInt32
        var parallaxBoost: Float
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
        var padS1: Float
        var padS2: Float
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

    // Fused BEV V3.2 Metal compute pipeline (`48x48x8` FP16 Local 3D Occupancy Voxels + L5 Contact)
    private let psoWarpDecay3D: MTLComputePipelineState?
    private let psoMinimapBGRA: MTLComputePipelineState?
    private let psoMinimapNV12: MTLComputePipelineState?
    private let psoCenterNet: MTLComputePipelineState?
    private let psoSemProjectAll: MTLComputePipelineState?
    private let psoColsDynAndState: MTLComputePipelineState?
    private let psoVoxelGatherNoTex: MTLComputePipelineState?
    private let psoVoxelGatherBGRA: MTLComputePipelineState?
    private let psoVoxelGatherNV12: MTLComputePipelineState?
    private let psoFuseStats3D: MTLComputePipelineState?
    private let psoDWAArcs: MTLComputePipelineState?

    // Preallocated shared unified-memory buffers (0 per-frame allocations)
    private var depStageBuf: MTLBuffer?
    private var semStageBuf: MTLBuffer?
    private var hmStageBuf: MTLBuffer?
    private var whStageBuf: MTLBuffer?
    private var stagingMinimapBGRA: MTLTexture?
    private var stagingMMW: Int = 0
    private var stagingMMH: Int = 0
    private var gpuFrameCounter: UInt64 = 0

    private let semClsBuf: MTLBuffer?       // 144*256 * uint8 (bits 0..2 = cls, bit 6 = isLowCurbRaw, bit 7 = roadProb>=0.35)
    private let semProbBuf: MTLBuffer?      // 144*256 * uint8 (winning class softmax prob * 255)
    private let histBuf: MTLBuffer?         // 776 uint32: [0..739] P1/P3 + [740..771] 32-bin ego roof depth + [772] egoRoofVMin
    private let stateBuf: MTLBuffer?        // BEVState
    private let dynBoxBuf: MTLBuffer?       // 24 * BEVDynBox
    private let projMeasBuf: MTLBuffer?     // 24 * BEVProjMeas
    private let predTrackBuf: MTLBuffer?    // 12 * BEVPredTrack
    private let minimapPriorBuf: MTLBuffer? // 48*48 near-zone * float4 (roadPrior, bldgPrior, waterPrior, valid)

    // Ping-pong 48x64x8 FP16 Dual-Res 3D Occupancy Voxel Grids (`48 KB` per volume, `96 KB` active) + collapsed 2D / L5 Contact grids
    private let voxStaticLogOddsBuf: [MTLBuffer?]
    private let voxDynLogOddsBuf: [MTLBuffer?]
    private let contactOccBuf: [MTLBuffer?]
    private let staticLogOddsBuf: [MTLBuffer?]
    private let waterLogOddsBuf: [MTLBuffer?]
    private let dynGridBuf: [MTLBuffer?]
    private let roadGridBuf: [MTLBuffer?]
    private var pingIndex: Int = 0

    // Instantaneous fixed-point 0..10000 atomic accumulation grids (64x48 each)
    private let instStaticU: MTLBuffer?    // Ground-contact static walls/trunks (Pass 4a -> bins 1..4!)
    private let instWaterU: MTLBuffer?
    private let instDynU: MTLBuffer?
    private let instRoadU: MTLBuffer?

    // Outputs
    private let compactGridBuf: MTLBuffer? // 3072 * uint8 (64x48 dual-res)
    private let voxelZMaskBuf: MTLBuffer?  // 3072 * uint8 (64x48 additive 8-bin Z-slice mask for 3D Voxel UI)
    private let statsU: MTLBuffer?         // [0..8] counts + [9]=sirenFlash + [10]=overhead + [11]=l5Contact + [12]=lowCurb + [13]=farCells
    private let dwaOutBuf: MTLBuffer?      // BEVDWAOutput

    // Temporal kinematic, P2 Kalman tracker state, P1 siren hold & L5 Contact Memory state
    private var prevVMps: Double = 0.0
    private var revHoldSec: Double = 0.0
    private var recentSirenFlashUntilTs: TimeInterval = 0.0
    private var l5PinSec: Double = 0.0
    private var prevIsStuckRev: Bool = false
    private var parallaxHoldUntilTs: TimeInterval = 0.0
    private var parallaxFramesFused: Int = 0
    private var parallaxBaseHighConfFrac: Double = 0.0
    private var parallaxBaseMeanConf: Double = 0.0
    private var parallaxHasBaseline: Bool = false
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

    constant uint GRID_W = 48u;
    constant uint GRID_H_FAR = 16u;
    constant uint GRID_H_NEAR = 48u;
    constant uint GRID_H = 64u;
    constant uint Z_BINS = 8u;
    constant float DZ_M = 0.35f;
    constant uint WALL_COLL_END = 6u; // bins 0..5 (bin 0 low-curb + bins 1..5 [0.35..2.10m))
    constant uint DYN_COLL_END = 5u;  // bins 1..4 ([0.35..1.75m))
    constant uint OVERHEAD_START = 6u; // bins 6..7 ([2.10..2.80m+))
    constant float CELL_M = 0.25f;
    constant float CELL_FAR_M = 0.50f;
    constant float FWD_SPLIT_M = 8.0f;
    constant float FWD_MAX_M = 16.0f;
    constant float FWD_MIN_M = -4.0f;
    constant float LAT_HALF_M = 6.0f;
    constant float EGO_HALF_W_M = 1.0f;
    constant float EGO_HALF_L_M = 2.25f;

    constant uint SEM_H = 144u;
    constant uint SEM_W = 256u;
    constant uint DET_H = 36u;
    constant uint DET_W = 64u;
    constant uint MAX_DYN_BOXES = 24u;
    constant uint MAX_TRACKS = 12u;

    constant float FX_PX = 189.76782f;
    constant float FY_PX = 189.76782f;
    constant float CX_PX = 127.5f;
    constant float CAM_HEIGHT_M = 2.15f;
    constant float CAM_BEHIND_EGO_M = 4.50f;
    constant float BELOW_HOR_MIN_RAD = 0.034906585f; // 2.0 deg
    constant float DET_LOGIT_THRESH = -0.6190392f;   // sigmoid = 0.35

    // P3 + BEV V3.3 48x64x8 Dual-Res 3D Voxel Log-Odds Bayesian constants (L in [-3.5/-1.0 far, +4.2/+2.4], p = sigmoid(L - 1.10))
    constant float LO_BIAS = -1.10f;
    constant float LO_MIN = -3.50f;
    constant float LO_MIN_FAR = -1.00f;          // #1904 Catch #1: far-zone negative floor prevents -3.5 seam debt!
    constant float LO_MAX = 4.20f;
    constant float LO_MAX_DYN = 2.40f;
    constant float LO_VOX_STATIC_HIT = 1.95f;
    constant float LO_VOX_STATIC_HIT_FAR = 1.50f;
    constant float LO_LOW_CURB_HIT = 1.80f;
    constant float LO_VOX_DYN_HIT = 1.95f;
    constant float LO_VOX_FREE_STATIC = 1.50f;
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

    // histBuf layout (776 uints total):
    //   [0..143]   roadRowHist
    //   [144..287] skyRowHist
    //   [288..351] kScaleHist
    //   [352..607] colLowestStaticRow (packed: (v << 16) | (pQuant13 << 3) | cls)
    //   [608..613] 6-sum OLS road depth-slope d(v)=a*v+b: [608]=N, [609]=sum(vn*1024), [610]=sum(vn^2*1024), [611]=sum(d*1024), [612]=sum(vn*d*1024), [613]=sum(d^2*1024)
    //   [616..663] farRoadColHist (48 cols at fwd=+16m)
    //   [664..727] minimap 64-bin neutral luma histogram (adaptive Day/Night bimodal [p20+0.35*span, p20+0.62*span])
    //   [728..734] minimap stats: [728]=brightCnt, [729]=redVoteCnt, [730]=redRgSum*1000, [731]=bMinusRSum*1000, [732]=validCnt, [733]=arrowWhiteCnt, [734]=topBarLumaSum*1000
    //   [740..771] 32-bin ego-roof depth histogram inside egoA (for race-free 1-frame-lag egoRoofDMin!)
    //   [772]      egoRoofVMin (atomic_min of ego vehicle top v inside [0.30..0.70]*W, [0.32..0.60]*H -> #1904 Catch #4!)
    constant uint HIST_SKY_OFF = 144u;
    constant uint HIST_KSCALE_OFF = 288u;
    constant uint HIST_COL_BASE_OFF = 352u;
    constant uint HIST_PITCH_OFF = 608u;
    constant uint HIST_FAR_ROAD_OFF = 616u;
    constant uint HIST_MM_LUMA_OFF = 664u;
    constant uint HIST_MM_BRIGHT_OFF = 728u;
    constant uint HIST_MM_RED_OFF = 729u;
    constant uint HIST_MM_RG_SUM_OFF = 730u;
    constant uint HIST_MM_BR_SUM_OFF = 731u;
    constant uint HIST_MM_VALID_OFF = 732u;
    constant uint HIST_MM_ARROW_WHITE_OFF = 733u;
    constant uint HIST_MM_TOPBAR_LUMA_OFF = 734u;
    constant uint HIST_EGO_DEP_OFF = 740u;
    constant uint HIST_EGO_ROOF_VMIN_OFF = 772u;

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
        float padS1;
        float padS2;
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

    inline bool isStaticExclBase(float u, float v) {
        bool minimap = (u < 65.28f) && (v >= 92.16f);
        bool egoA = (u >= 87.04f) && (u <= 168.96f) && (v >= 87.12f);
        bool egoB = (u >= 76.80f) && (u <= 179.20f) && (v >= 104.40f);
        return minimap || egoA || egoB;
    }

    inline bool isAnalyticExcl(float u, float v, const device BEVState& st) {
        if (isStaticExclBase(u, v)) return true;
        if (st.hasEgoBox != 0u) {
            if (u >= st.egoU0 && u <= st.egoU1 && v >= st.egoV0) return true;
        }
        return false;
    }

    // Wide-range pitch-aware ground raycast `(u, v) -> (fwdM, latM, zIpm)`:
    //   - Normal driving (`pitchRad >= -0.349066f`, i.e. `pitchDeg >= -20°`): 100.0% BIT-IDENTICAL flat-horizon pinhole math!
    //   - Steep top-down bird's-eye (`pitchDeg in [-70°, -20°)`): exact 3D spherical-boom orbital camera rotation (ZERO tan() blowup!).
    inline bool projectPixelToGround(float fu, float fv, const device BEVState& st, thread float& outFwd, thread float& outLat, thread float& outZ) {
        if (st.pitchRad >= -0.34906585f) {
            float thetaY = atan((fv - st.vHor) / FY_PX);
            if (thetaY <= BELOW_HOR_MIN_RAD) return false;
            float zIpm = CAM_HEIGHT_M / tan(thetaY);
            outZ = zIpm;
            outFwd = zIpm - CAM_BEHIND_EGO_M;
            outLat = ((fu - CX_PX) / FX_PX) * zIpm;
            return true;
        }
        float alpha = clamp(-st.pitchRad, 0.34906585f, 1.22173048f); // 20..70 deg downward
        float ca = cos(alpha);
        float sa = sin(alpha);
        float hCam = CAM_HEIGHT_M + 3.85f * sa;
        float dBoom = CAM_BEHIND_EGO_M * ca;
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

    // Wide-range inverse 3D voxel back-projection `(latM, fwdM, hM) -> (uProj, vProj, zCamEff)`
    inline bool projectVoxelToPixel(float latM, float fwdM, float hM, const device BEVState& st, thread float& uProj, thread float& vProj, thread float& zCamEff) {
        if (st.pitchRad >= -0.34906585f) {
            float zCam = fwdM + CAM_BEHIND_EGO_M;
            if (zCam < 2.0f) return false;
            uProj = CX_PX + FX_PX * (latM / zCam);
            vProj = st.vHor + FY_PX * ((CAM_HEIGHT_M - hM) / zCam);
            zCamEff = zCam;
            return true;
        }
        float alpha = clamp(-st.pitchRad, 0.34906585f, 1.22173048f);
        float ca = cos(alpha);
        float sa = sin(alpha);
        float hCam = CAM_HEIGHT_M + 3.85f * sa;
        float dBoom = CAM_BEHIND_EGO_M * ca;
        float dzFwd = fwdM + dBoom;
        float dyDown = hCam - hM;
        float cz = dzFwd * ca + dyDown * sa;
        if (cz < 1.2f) return false;
        float cy = -dzFwd * sa + dyDown * ca;
        uProj = CX_PX + FX_PX * (latM / cz);
        vProj = (float(SEM_H) * 0.41f) + FY_PX * (cy / cz);
        zCamEff = cz;
        return true;
    }

    // Exact 3-piece continuous dual-resolution coordinate transforms (`0.00000000` seam error across 8.0m!)
    inline float rowToFwdM(uint r) {
        if (r < GRID_H_FAR) {
            return FWD_MAX_M - (float(r) + 0.5f) * CELL_FAR_M;
        }
        return FWD_SPLIT_M - (float(r - GRID_H_FAR) + 0.5f) * CELL_M;
    }

    inline float fwdToRowF(float fwd) {
        if (fwd >= 8.25f) {
            return (15.75f - fwd) * 2.0f;
        } else if (fwd >= 7.875f) {
            return 15.0f + (8.25f - fwd) / 0.375f;
        } else {
            return 16.0f + (7.875f - fwd) * 4.0f;
        }
    }

    inline int fwdToRowIdx(float fwd) {
        if (fwd >= FWD_SPLIT_M) {
            return clamp(int((FWD_MAX_M - fwd) / CELL_FAR_M), 0, int(GRID_H_FAR) - 1);
        }
        return clamp(int(GRID_H_FAR) + int((FWD_SPLIT_M - fwd) / CELL_M), int(GRID_H_FAR), int(GRID_H) - 1);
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

    // Pass 1a (BEV V3.3): Rigid-body 3D ego-motion warp + Log-Odds decay across 48x64x8 FP16 Dual-Res voxels (ZERO atomics!)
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
        uint3 gid [[thread_position_in_grid]]
    ) {
        if (gid.x >= GRID_W || gid.y >= GRID_H || gid.z >= Z_BINS) return;
        uint idx2d = gid.y * GRID_W + gid.x;
        uint vIdx = gid.z * (GRID_H * GRID_W) + idx2d;

        if (gid.z == 0u) {
            instStatic[idx2d] = 0u;
            instWater[idx2d] = 0u;
            instDyn[idx2d] = 0u;
            instRoad[idx2d] = 0u;
            if (u.hasMinimap == 0u && idx2d < (GRID_H_NEAR * GRID_W)) {
                minimapPrior[idx2d] = float4(0.0f);
            }
            if (idx2d < 776u) {
                histBuf[idx2d] = (idx2d == HIST_EGO_ROOF_VMIN_OFF) ? SEM_H : 0u;
            }
            if (idx2d < 16u) statsOut[idx2d] = 0u;
            if (idx2d < MAX_DYN_BOXES) {
                projMeas[idx2d].valid = 0u;
            }
            if (idx2d == 0u) {
                st->hasEgoBox = 0u;
                st->dynBoxCount = 0u;
            }
        }

        if (fabs(u.dsM) < 1e-6f && fabs(u.dpsiRad) < 1e-6f) {
            curVoxStaticL[vIdx] = half(float(prevVoxStaticL[vIdx]) * u.decStatic);
            curVoxDynL[vIdx] = half(float(prevVoxDynL[vIdx]) * u.decDyn);
            if (gid.z == 0u) {
                curWaterL[idx2d] = prevWaterL[idx2d] * u.decStatic;
                curRoad[idx2d] = prevRoad[idx2d] * u.decRoad;
            }
        } else {
            float xNew = -LAT_HALF_M + (float(gid.x) + 0.5f) * CELL_M;
            float yNew = rowToFwdM(gid.y);
            float c = cos(u.dpsiRad);
            float s = sin(u.dpsiRad);
            float xOld = xNew * c + yNew * s;
            float yOld = -xNew * s + yNew * c + u.dsM;
            float mapX = (xOld + LAT_HALF_M) / CELL_M - 0.5f;
            float mapY = fwdToRowF(yOld);

            curVoxStaticL[vIdx] = half(sampleBilinearVoxelSlice(prevVoxStaticL, gid.z, mapX, mapY) * u.decStatic);
            curVoxDynL[vIdx] = half(sampleBilinearVoxelSlice(prevVoxDynL, gid.z, mapX, mapY) * u.decDyn);
            if (gid.z == 0u) {
                curWaterL[idx2d] = sampleBilinearGrid(prevWaterL, mapX, mapY) * u.decStatic;
                curRoad[idx2d] = sampleBilinearGrid(prevRoad, mapX, mapY) * u.decRoad;
            }
        }

        if (gid.z == 0u) {
            if (fabs(u.l5DsM) < 1e-6f && fabs(u.dpsiRad) < 1e-6f) {
                curContact[idx2d] = prevContact[idx2d] * u.decContact;
            } else {
                float xNew = -LAT_HALF_M + (float(gid.x) + 0.5f) * CELL_M;
                float yNew = rowToFwdM(gid.y);
                float c = cos(u.dpsiRad);
                float s = sin(u.dpsiRad);
                float xOld = xNew * c + yNew * s;
                float yOld = -xNew * s + yNew * c + u.l5DsM;
                float mapX = (xOld + LAT_HALF_M) / CELL_M - 0.5f;
                float mapY = fwdToRowF(yOld);
                curContact[idx2d] = sampleBilinearGrid(prevContact, mapX, mapY) * u.decContact;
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
        if (gid.x >= GRID_W || gid.y >= GRID_H_NEAR) return;
        // #1834 Guard #1b: Sample 16 points along top letterbox band (`v=0.025`) to detect AFK cinematic black bars (`meanLuma < 0.03`)!
        if (gid.y == 0u && gid.x < 16u) {
            float3 topRgb = bgraTex.sample(kLinearClamp, float2(0.10f + float(gid.x) * 0.05f, 0.025f)).rgb;
            float topLum = (topRgb.r + topRgb.g + topRgb.b) * 0.33333334f;
            atomic_fetch_add_explicit(&histBuf[HIST_MM_TOPBAR_LUMA_OFF], uint(topLum * 1000.0f), memory_order_relaxed);
        }
        float latM = -LAT_HALF_M + (float(gid.x) + 0.5f) * CELL_M;
        float fwdM = FWD_SPLIT_M - (float(gid.y) + 0.5f) * CELL_M;
        float4 uvPx = bevCellToMinimapUVAndPx(latM, fwdM, u);
        if (uvPx.x < 0.024f || uvPx.x > 0.230f || uvPx.y < 0.772f || uvPx.y > 0.958f) {
            minimapPrior[gid.y * GRID_W + gid.x] = float4(0.0f);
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
        minimapPrior[gid.y * GRID_W + gid.x] = pri;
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
        if (gid.x >= GRID_W || gid.y >= GRID_H_NEAR) return;
        // #1834 Guard #1b: Sample 16 points along top letterbox band (`v=0.025`) to detect AFK cinematic black bars (`meanLuma < 0.03`)!
        if (gid.y == 0u && gid.x < 16u) {
            float3 topRgb = sampleNV12RGB(yTex, uvTex, float2(0.10f + float(gid.x) * 0.05f, 0.025f), u.isFullRangeYUV);
            float topLum = (topRgb.r + topRgb.g + topRgb.b) * 0.33333334f;
            atomic_fetch_add_explicit(&histBuf[HIST_MM_TOPBAR_LUMA_OFF], uint(topLum * 1000.0f), memory_order_relaxed);
        }
        float latM = -LAT_HALF_M + (float(gid.x) + 0.5f) * CELL_M;
        float fwdM = FWD_SPLIT_M - (float(gid.y) + 0.5f) * CELL_M;
        float4 uvPx = bevCellToMinimapUVAndPx(latM, fwdM, u);
        if (uvPx.x < 0.024f || uvPx.x > 0.230f || uvPx.y < 0.772f || uvPx.y > 0.958f) {
            minimapPrior[gid.y * GRID_W + gid.x] = float4(0.0f);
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
        minimapPrior[gid.y * GRID_W + gid.x] = pri;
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
        bool isEgoMain = (cy >= 0.55f && (bw * bh) >= 0.042f && vBotBox >= 0.67f);
        bool isEgoHoodSubPeak = (cy >= 0.625f && vBotBox >= 0.72f);
        if (ci == 0u && cx >= 0.34f && cx <= 0.66f && (isEgoMain || isEgoHoodSubPeak)) {
            if (isEgoMain) {
                uint prev = atomic_exchange_explicit(&boxCounter[1], 1u, memory_order_relaxed);
                if (prev == 0u) {
                    st->egoU0 = max(float(SEM_W) * 0.30f, (cx - 0.52f * bw) * float(SEM_W));
                    st->egoU1 = min(float(SEM_W) * 0.70f, (cx + 0.52f * bw) * float(SEM_W));
                    st->egoV0 = max(float(SEM_H) * 0.54f, (cy - 0.52f * bh) * float(SEM_H));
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

    // Pass 3 (FUSED 256x144, READ-ONLY `const device BEVState& st`):
    //   Argmax sem_logits ONCE + write semCls|roadProbBit + semProb + horizon/kScale/6-sum OLS/egoRoofHist + Road/Water + O(1) colLowestStaticRow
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
        uint2 gid [[thread_position_in_grid]]
    ) {
        if (gid.x >= SEM_W || gid.y >= SEM_H) return;
        uint px = gid.y * SEM_W + gid.x;
        float fu = float(gid.x);
        float fv = float(gid.y);

        // Accumulate 32-bin ego-roof depth histogram inside egoA + tall-roof top vMin above egoA before early-out
        // so Pass 4b cleanly masks ego SUV/van/box-truck roofs without touching external traffic or shutters!
        if (isAnalyticExcl(fu, fv, st)) {
            outSemCls[px] = 0u;
            outSemProb[px] = 0u;
            bool inEgoCore = (((gid.x & 1u) == 0u) && ((gid.y & 1u) == 0u) && fu >= 87.04f && fu <= 168.96f && fv >= 87.12f);
            bool inTallBand = (gid.x >= 77u && gid.x <= 179u && gid.y >= 46u && gid.y < 87u);
            if (inEgoCore || inTallBand) {
                float lvVeh = readScalar(semBuf, SEM_VEHICLE * u.semStrideC + gid.y * u.semStrideH + gid.x * u.semStrideW, u.semIsFP16);
                float lvRoad = readScalar(semBuf, SEM_ROAD * u.semStrideC + gid.y * u.semStrideH + gid.x * u.semStrideW, u.semIsFP16);
                float lvWall = readScalar(semBuf, SEM_WALL * u.semStrideC + gid.y * u.semStrideH + gid.x * u.semStrideW, u.semIsFP16);
                if (lvVeh > lvRoad && lvVeh > lvWall) {
                    float dEgo = readScalar(depBuf, gid.y * u.depStrideH + gid.x * u.depStrideW, u.depIsFP16);
                    if (inEgoCore && dEgo > 0.05f) {
                        uint eBin = min(31u, uint(clamp(dEgo, 0.0f, 0.999f) * 32.0f));
                        atomic_fetch_add_explicit(&histBuf[HIST_EGO_DEP_OFF + eBin], 1u, memory_order_relaxed);
                    }
                    if (inTallBand && dEgo >= u.prevEgoRoofDMin) {
                        atomic_fetch_min_explicit(&histBuf[HIST_EGO_ROOF_VMIN_OFF], gid.y, memory_order_relaxed);
                    }
                }
            }
            return;
        }

        float logits[8];
        float maxL = -1e9f;
        uint bestCls = 0u;
        for (uint c = 0u; c < 8u; ++c) {
            uint sIdx = c * u.semStrideC + gid.y * u.semStrideH + gid.x * u.semStrideW;
            float lv = readScalar(semBuf, sIdx, u.semIsFP16);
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
        outSemProb[px] = uchar(clamp(prob * 255.0f, 0.0f, 255.0f));

        if (bestCls == SEM_SKY) {
            outSemCls[px] = uchar(bestCls);
            atomic_fetch_add_explicit(&histBuf[HIST_SKY_OFF + gid.y], 1u, memory_order_relaxed);
            return;
        }

        // P3 + V3.4 Wide-Range Pitch Compensation (`[-70°, +25°]`; exact flat-horizon math for `|pitch| <= 20°`, stable 3D boom rotation for steep top-down!)
        float fwdG = 0.0f;
        float latG = 0.0f;
        float zIpm = 99.0f;
        bool belowHor = projectPixelToGround(fu, fv, st, fwdG, latG, zIpm);

        // Upgrade #3 (V3.3): Pack bit 6 (`64u`) = `isLowCurbRaw` for coherent 3x3>=4px low-curb/planter sub-bin (`bin 0`)!
        uchar lowCurbBit = 0u;
        if (belowHor && roadProb < 0.15f && prob >= 0.60f && (bestCls == SEM_WALL || bestCls == SEM_OTHER)) {
            float dLC = readScalar(depBuf, gid.y * u.depStrideH + gid.x * u.depStrideW, u.depIsFP16);
            if (dLC >= 0.28f) {
                float dGroundLC = clamp(st.kScale / max(zIpm, 1.5f), 0.0f, 1.0f);
                float excMin = (bestCls == SEM_WALL) ? 0.14f : 0.20f;
                if ((dLC - dGroundLC) >= excMin) {
                    lowCurbBit = 64u;
                }
            }
        }
        outSemCls[px] = uchar(bestCls | lowCurbBit | (roadProb >= 0.35f ? 128u : 0u));

        // #1904 Catch #4: Track tall SUV / box-truck roof top `vMin` above egoA (`[0.30..0.70]*W`, `[0.32..0.60]*H`)
        if (bestCls == SEM_VEHICLE && gid.x >= 77u && gid.x <= 179u && gid.y >= 46u && gid.y < 87u) {
            float dVeh = readScalar(depBuf, gid.y * u.depStrideH + gid.x * u.depStrideW, u.depIsFP16);
            if (dVeh >= u.prevEgoRoofDMin) {
                atomic_fetch_min_explicit(&histBuf[HIST_EGO_ROOF_VMIN_OFF], gid.y, memory_order_relaxed);
            }
        }

        if (bestCls == SEM_OTHER) return;
        if (bestCls == SEM_ROAD) {
            atomic_fetch_add_explicit(&histBuf[gid.y], 1u, memory_order_relaxed);
        }
        if (!belowHor) return;

        if (bestCls == SEM_ROAD) {
            float d = readScalar(depBuf, gid.y * u.depStrideH + gid.x * u.depStrideW, u.depIsFP16);
            if (zIpm >= 5.0f && zIpm <= 18.0f && d > 0.08f) {
                float kObs = zIpm * d;
                if (kObs >= 2.0f && kObs <= 18.0f) {
                    uint bin = min(63u, uint(((kObs - 2.0f) / 16.0f) * 64.0f));
                    atomic_fetch_add_explicit(&histBuf[HIST_KSCALE_OFF + bin], 1u, memory_order_relaxed);
                }
            }
            // P3 Closed-Form OLS Road Depth-Slope d(v)=a*v+b (4x2 strided subgrid -> 8x less M4 global atomic contention!)
            if (gid.y >= 69u && gid.y <= 135u && ((gid.x & 3u) == 0u) && ((gid.y & 1u) == 0u) && d > 0.08f && d < 0.92f) {
                float vn = fv / float(SEM_H);
                atomic_fetch_add_explicit(&histBuf[HIST_PITCH_OFF + 0u], 1u, memory_order_relaxed);
                atomic_fetch_add_explicit(&histBuf[HIST_PITCH_OFF + 1u], uint(vn * 1024.0f + 0.5f), memory_order_relaxed);
                atomic_fetch_add_explicit(&histBuf[HIST_PITCH_OFF + 2u], uint(vn * vn * 1024.0f + 0.5f), memory_order_relaxed);
                atomic_fetch_add_explicit(&histBuf[HIST_PITCH_OFF + 3u], uint(d * 1024.0f + 0.5f), memory_order_relaxed);
                atomic_fetch_add_explicit(&histBuf[HIST_PITCH_OFF + 4u], uint(vn * d * 1024.0f + 0.5f), memory_order_relaxed);
                atomic_fetch_add_explicit(&histBuf[HIST_PITCH_OFF + 5u], uint(d * d * 1024.0f + 0.5f), memory_order_relaxed);
            }
            if (zIpm >= 2.5f && zIpm <= (CAM_BEHIND_EGO_M + FWD_MAX_M + 1.0f)) {
                if (fwdG >= FWD_MIN_M && fwdG < FWD_MAX_M && latG >= -LAT_HALF_M && latG < LAT_HALF_M) {
                    int r = fwdToRowIdx(fwdG);
                    int c = clamp(int((latG + LAT_HALF_M) / CELL_M), 0, int(GRID_W) - 1);
                    atomicMaxScaled(instRoad, r, c, prob);
                }
            } else if (prob >= 0.65f && zIpm > (CAM_BEHIND_EGO_M + FWD_MAX_M) && zIpm <= 32.0f) {
                float lat16 = ((fu - CX_PX) / FX_PX) * (CAM_BEHIND_EGO_M + FWD_MAX_M);
                int c16 = int((lat16 + LAT_HALF_M) / CELL_M);
                if (c16 >= 0 && c16 < int(GRID_W)) {
                    atomic_fetch_add_explicit(&histBuf[HIST_FAR_ROAD_OFF + uint(c16)], 1u, memory_order_relaxed);
                }
            }
        } else if (bestCls == SEM_WATER) {
            // #1844 Catch #3 / Cand G.1 tightened monocular water prob threshold (0.78 with geo hint, 0.92 without)
            float watProbThr = (u.suppressMinimapWater == 0u) ? 0.78f : 0.92f;
            if (prob >= watProbThr && zIpm >= 2.5f && zIpm <= (CAM_BEHIND_EGO_M + FWD_MAX_M)) {
                if (fwdG >= FWD_MIN_M && fwdG < FWD_MAX_M && latG >= -LAT_HALF_M && latG < LAT_HALF_M) {
                    int r = fwdToRowIdx(fwdG);
                    int c = clamp(int((latG + LAT_HALF_M) / CELL_M), 0, int(GRID_W) - 1);
                    atomicMaxScaled(instWater, r, c, prob);
                }
            }
        } else if (bestCls == SEM_WALL || bestCls == SEM_VEG) {
            uint pQuant = uint(prob * 8191.0f);
            uint packed = (gid.y << 16u) | (pQuant << 3u) | bestCls;
            atomic_fetch_max_explicit(&histBuf[HIST_COL_BASE_OFF + gid.x], packed, memory_order_relaxed);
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
                if (isAnalyticExcl(fu, float(checkV), st) && vBase < int(float(SEM_H) * 0.56f)) {
                    return;
                }
            }

            float fwd = 0.0f;
            float lat = 0.0f;
            float zC = 99.0f;
            if (!projectPixelToGround(fu, float(vBase), st, fwd, lat, zC)) return;

            if (baseCls == SEM_VEG) {
                if (zC > (CAM_BEHIND_EGO_M + FWD_MAX_M)) return;
            } else {
                float dBase = readScalar(depBuf, uint(vBase) * u.depStrideH + tid * u.depStrideW, u.depIsFP16);
                if (st.pitchRad >= -0.34906585f && zC <= 20.0f && dBase > 0.20f) {
                    float dGround = clamp(st.kScale / max(zC, 1.5f), 0.0f, 1.0f);
                    float zDep = st.kScale / dBase;
                    if (zDep < zC && (dBase - dGround) > 0.12f) {
                        zC = 0.65f * zC + 0.35f * max(zDep, zC * 0.72f);
                        fwd = zC - CAM_BEHIND_EGO_M;
                        lat = ((fu - CX_PX) / FX_PX) * zC;
                    }
                }
            }

            if (fwd >= FWD_MIN_M && fwd < FWD_MAX_M && lat >= -LAT_HALF_M && lat < LAT_HALF_M) {
                int r = fwdToRowIdx(fwd);
                int c = clamp(int((lat + LAT_HALF_M) / CELL_M), 0, int(GRID_W) - 1);
                atomicMaxScaled(instStatic, r, c, baseProb);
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
                    if (isAnalyticExcl(float(uu), float(v), st)) continue;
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
                vBot = isAnalyticExcl(float((uLMatch + uRMatch) / 2), float(boxBotFallback), st)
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
            if (!projectPixelToGround(float(uL), float(vBot), st, fwdBot, latL, zBot)) return;
            if (!projectPixelToGround(float(uR), float(vBot), st, dummyFwdR, latR, dummyZR)) return;
            // Red-Team #1801 #4 + V3.3 16m horizon: wider Kalman seeding cutoff (`FWD_MAX_M + 4.0m`)!
            if (zBot < 2.2f || zBot > (CAM_BEHIND_EGO_M + FWD_MAX_M + 4.0f)) return;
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
            if (b.ci == 0u && fabs(latMid) <= (EGO_HALF_W_M + 0.35f) && fwdBot < 1.65f && fwdTop > (-EGO_HALF_L_M + 0.15f)) {
                return;
            }
            if (b.ci == 1u && fabs(latMid) <= (EGO_HALF_W_M + 0.25f) && fwdBot < (EGO_HALF_L_M - 0.05f) && fwdTop > (-EGO_HALF_L_M + 0.15f)) {
                return;
            }
            float halfW = clamp(0.5f * fabs(latR - latL), 0.35f, 1.5f);
            float halfL = 0.5f * objDepthM;
            outMeas[bIdx] = BEVProjMeas{ latMid, fwdMid, halfW, halfL, b.ci, b.prob, 1u, isClipped };

            if (fwdBot >= FWD_MAX_M) return;
            int r0 = fwdToRowIdx(min(FWD_MAX_M - 0.01f, fwdTop));
            int r1 = fwdToRowIdx(max(FWD_MIN_M, fwdBot));
            int c0 = clamp(int((min(latL, latR) + LAT_HALF_M) / CELL_M), 0, int(GRID_W) - 1);
            int c1 = clamp(int((max(latL, latR) + LAT_HALF_M) / CELL_M), 0, int(GRID_W) - 1);
            float valD = min(0.95f, 0.35f + 0.65f * b.prob);
            for (int r = r0; r <= r1; ++r) {
                for (int c = c0; c <= c1; ++c) {
                    atomicMaxScaled(instDyn, r, c, valD);
                }
            }
        }
    }

    // Pass 4b (BEV V3.3 — 48x64x8 = 24,576 threads, ZERO ATOMICS, READ-ONLY stateBuf!):
    //   Dual-Res 16m 3D Voxel Gather + `#1904` Catch #1 (`-1.0f` far floor) + Catch #4 (Tall-Roof Guard) + `bin 0` 3x3>=4px Low-Curb!
    inline void bevVoxel3DGatherCore(
        uint3 gid,
        bool hasTexVertEdge,
        const device void* depBuf,
        const device uchar* semCls,
        const device uchar* semProb,
        device half* curVoxStaticL,
        device half* curVoxDynL,
        const device uint* instStatic,
        const device uint* instDyn,
        const device uint* instRoad,
        const device float* prevRoadMem,
        const device float4* minimapPrior,
        const device uint* histBuf,
        const device uint* statsIn,
        const device BEVState& st,
        constant BEVUniforms& u
    ) {
        if (gid.x >= GRID_W || gid.y >= GRID_H || gid.z >= Z_BINS) return;
        uint idx2d = gid.y * GRID_W + gid.x;
        uint b = gid.z;
        uint strideZ = GRID_H * GRID_W;
        uint vIdx = b * strideZ + idx2d;

        float latM = -LAT_HALF_M + (float(gid.x) + 0.5f) * CELL_M;
        float fwdM = rowToFwdM(gid.y);
        bool isFar = (gid.y < GRID_H_FAR);
        float loMinCell = isFar ? LO_MIN_FAR : LO_MIN;

        bool insideEgo = (fabs(latM) <= (EGO_HALF_W_M - 0.15f)) && (fabs(fwdM) <= (EGO_HALF_L_M - 0.25f));
        if (insideEgo) {
            curVoxStaticL[vIdx] = half(LO_MIN);
            curVoxDynL[vIdx] = half(LO_MIN);
            return;
        }

        float sL = float(curVoxStaticL[vIdx]);
        float dL = float(curVoxDynL[vIdx]);
        float sGround = float(instStatic[idx2d]) * 0.0001f;
        float dInst = float(instDyn[idx2d]) * 0.0001f;
        float rInst = float(instRoad[idx2d]) * 0.0001f;

        // 1) Exact 3D Back-Projection Gather (`h = (b + 0.5) * 0.35m`, pitch-aware down to -70° top-down!)
        float hM = (float(b) + 0.5f) * DZ_M;
        float uProj = 0.0f;
        float vProj = 0.0f;
        float zCam = 0.0f;
        if (projectVoxelToPixel(latM, fwdM, hM, st, uProj, vProj, zCam)) {
            if (uProj >= 1.0f && uProj < float(SEM_W - 1u) && vProj >= 1.0f && vProj < float(SEM_H - 1u)) {
                int ui = clamp(int(round(uProj)), 0, int(SEM_W - 1u));
                int vi = clamp(int(round(vProj)), 0, int(SEM_H - 1u));
                if (!isAnalyticExcl(float(ui), float(vi), st)) {
                    uint px = uint(vi) * SEM_W + uint(ui);
                    uchar rawSem = semCls[px];
                    uint cls = uint(rawSem & 0x0Fu);
                    bool roadProbGe035 = ((rawSem & 128u) != 0u);
                    float probVox = float(semProb[px]) * (1.0f / 255.0f);
                    float dVox = readScalar(depBuf, uint(vi) * u.depStrideH + uint(ui) * u.depStrideW, u.depIsFP16);

                    // Depth-gated ego-roof exclusion + `#1904` Catch #4 & `#1914` Depth-Bounded Tall-Vehicle Roof Guard
                    // (`< 0.54*H`, `+3px` upward rim `vi in [prevEgoRoofVMin-3 .. prevEgoRoofVMin+2]`, `dVox >= max(0.30, prevEgoRoofDMin - 0.14)`,
                    // strictly `SEM_VEHICLE`-only, NEVER masks `SEM_WALL` shutters or external upper vehicle bodies behind ego!)
                    bool isEgoRoof = (cls == SEM_VEHICLE)
                                  && (ui >= 69 && ui <= 187 && vi >= 58)
                                  && (fwdM <= 4.0f)
                                  && (dVox >= u.prevEgoRoofDMin);
                    bool isTallRoofRim = (cls == SEM_VEHICLE)
                                      && (u.prevEgoRoofVMin < 78.0f)
                                      && (ui >= 77 && ui <= 179)
                                      && (vi >= max(43, int(u.prevEgoRoofVMin) - 3))
                                      && (vi <= min(77, int(u.prevEgoRoofVMin) + 2))
                                      && (dVox >= max(0.30f, u.prevEgoRoofDMin - 0.14f))
                                      && (fwdM <= 6.5f);
                    if (!isEgoRoof && !isTallRoofRim) {
                        float zObs = st.kScale / max(dVox, 0.056f);
                        float tolZ = max(0.45f, 0.095f * zCam);
                        float sdf = zObs - zCam;
                        float fwdTmp = 0.0f;
                        float latTmp = 0.0f;
                        float zIpm = 99.0f;
                        bool belowHor = projectPixelToGround(float(ui), float(vi), st, fwdTmp, latTmp, zIpm);
                        float dGround = belowHor ? clamp(st.kScale / max(zIpm, 1.5f), 0.0f, 1.0f) : 0.0f;
                        float excVox = dVox - dGround;

                        // (a) 3D Free-Space Ray-Carving + `#1878` Wall Free-Carve Law + Ground-Contact Trunk/Shutter Protection
                        bool freeVox = (sdf > (tolZ + 0.40f)) || (cls == SEM_SKY);
                        bool protectGroundCol = (b >= 1u && b < DYN_COLL_END && sGround >= 0.28f);
                        bool freeStVox = freeVox && !protectGroundCol && !((cls == SEM_WALL) && belowHor && (zIpm <= (zCam + 1.5f)));
                        if (freeStVox) { sL -= LO_VOX_FREE_STATIC; }
                        if (freeVox) { dL -= LO_VOX_FREE_DYN; }

                        // (b) 3D Surface Hits
                        bool hitBand = (fabs(sdf) <= tolZ) && (cls != SEM_SKY) && (dVox > 0.14f);
                        if (hitBand && b == 0u && !isFar && ((rawSem & 64u) != 0u)) {
                            // Upgrade #3 (V3.3): Coherent `3x3 >= 4px` low-curb / knee-high planter sub-bin (`bin 0 [0.15..0.35m)`)
                            uint lcCnt = 0u;
                            int y0l = max(0, vi - 1);
                            int y1l = min(int(SEM_H - 1u), vi + 1);
                            int x0l = max(0, ui - 1);
                            int x1l = min(int(SEM_W - 1u), ui + 1);
                            for (int yy = y0l; yy <= y1l; ++yy) {
                                for (int xx = x0l; xx <= x1l; ++xx) {
                                    if ((semCls[uint(yy) * SEM_W + uint(xx)] & 64u) != 0u) {
                                        lcCnt += 1u;
                                    }
                                }
                            }
                            if (lcCnt >= 4u) {
                                float pBoost = (u.parallaxActive != 0u && sL > 0.15f) ? u.parallaxBoost : 0.0f;
                                sL += LO_LOW_CURB_HIT + pBoost;
                            }
                        } else if (hitBand && b >= 1u) {
                            bool stHit = false;
                            if (cls == SEM_WALL && probVox >= 0.50f && excVox >= 0.12f) {
                                if (b < DYN_COLL_END) {
                                    stHit = belowHor;
                                } else if (b == 5u) {
                                    // `#1878` Fix #2: `bin 5` (`1.925m`) close-shutter foresight strictly below overhead `bins 6..7`!
                                    stHit = (dVox >= 0.24f);
                                } else {
                                    // Overhead pass-through `bins 6..7` (`>= 2.10m`: highway bridges, garage ceilings!)
                                    stHit = true;
                                }
                            } else if (cls == SEM_VEG && probVox >= 0.55f && excVox >= 0.12f) {
                                if (b < DYN_COLL_END) {
                                    stHit = belowHor;
                                } else if (b >= OVERHEAD_START) {
                                    // Overhead palm canopies stay cleanly in sky-blue `bins 6..7`!
                                    stHit = true;
                                }
                            } else if (cls == SEM_OTHER && b < DYN_COLL_END && belowHor && !roadProbGe035) {
                                // L3 Semantic-Agnostic Solid / Thin-Pole 3D Voxels
                                if (excVox >= 0.21f) {
                                    stHit = true;
                                } else if (excVox >= 0.14f) {
                                    bool vertEdge = hasTexVertEdge;
                                    if (!vertEdge && u.hasRGBTex == 0u && ui >= 1 && ui < int(SEM_W - 1u) && vi >= 1 && vi < int(SEM_H - 1u)) {
                                        float dLft = readScalar(depBuf, uint(vi) * u.depStrideH + uint(ui - 1) * u.depStrideW, u.depIsFP16);
                                        float dRgt = readScalar(depBuf, uint(vi) * u.depStrideH + uint(ui + 1) * u.depStrideW, u.depIsFP16);
                                        float dUp  = readScalar(depBuf, uint(vi - 1) * u.depStrideH + uint(ui) * u.depStrideW, u.depIsFP16);
                                        float dDn  = readScalar(depBuf, uint(vi + 1) * u.depStrideH + uint(ui) * u.depStrideW, u.depIsFP16);
                                        float gxD = fabs(dRgt - dLft);
                                        float gyD = fabs(dDn - dUp);
                                        vertEdge = (gxD >= 0.04f) && (gxD >= 1.6f * gyD);
                                    }
                                    if (vertEdge) { stHit = true; }
                                }
                            }
                            if (stHit) {
                                float pBoost = (u.parallaxActive != 0u && sL > 0.15f) ? u.parallaxBoost : 0.0f;
                                sL += (isFar ? LO_VOX_STATIC_HIT_FAR : LO_VOX_STATIC_HIT) + pBoost;
                            }

                            // (c) 3D Dynamic Vehicle / Person Fallback (`bins 1..4`, outside ego hood, 5x5 anti-speckle cluster!)
                            bool outsideEgoHood = (fwdM >= 2.75f) || (fabs(latM) >= 1.35f);
                            if (b < DYN_COLL_END && outsideEgoHood && belowHor && excVox >= 0.16f && probVox >= 0.55f) {
                                if (cls == SEM_PERSON) {
                                    dL += LO_VOX_DYN_HIT;
                                } else if (cls == SEM_VEHICLE && dVox >= 0.24f) {
                                    uint vehCluster = 0u;
                                    int y0c = max(0, vi - 2);
                                    int y1c = min(int(SEM_H - 1u), vi + 2);
                                    int x0c = max(0, ui - 2);
                                    int x1c = min(int(SEM_W - 1u), ui + 2);
                                    for (int yy = y0c; yy <= y1c; ++yy) {
                                        for (int xx = x0c; xx <= x1c; ++xx) {
                                            if ((semCls[uint(yy) * SEM_W + uint(xx)] & 0x0Fu) == SEM_VEHICLE) {
                                                vehCluster += 1u;
                                            }
                                        }
                                    }
                                    if (vehCluster >= 10u) {
                                        dL += LO_VOX_DYN_HIT;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // 2) Ground-contact static anchor (`#1879` Caveat #2 -> `bins 1..4`, gentler in far [8..16m]!) + CenterNet `instDyn` (`bins 1..4`)
        if (b >= 1u && b < DYN_COLL_END) {
            if (sGround >= 0.28f) {
                sL += (isFar ? 1.35f : 1.85f) * sGround;
            }
            if (dInst >= 0.35f) {
                dL = max(dL, 2.20f * dInst);
            }
            if (rInst >= 0.65f && dInst < 0.15f) {
                dL -= 1.60f * rInst;
            }
        }
        if (b < WALL_COLL_END) {
            if (rInst >= 0.65f && sGround < 0.15f) {
                sL -= 1.40f * rInst;
            }
            // P1 Minimap HD-Map Prior (near zone `rows 16..63` `[-4..+8m)` ONLY, 0-frame-lag arrow + non-letterbox + flash-abort verified!)
            if (!isFar) {
                uint flashCells = statsIn[9];
                bool mmArrowPresent = (histBuf[HIST_MM_ARROW_WHITE_OFF] >= 4u);
                bool notLetterbox = (histBuf[HIST_MM_TOPBAR_LUMA_OFF] >= 480u);
                bool minimapValid = (u.hasMinimap != 0u) && mmArrowPresent && notLetterbox && (flashCells < 323u);
                if (minimapValid) {
                    float4 mm = minimapPrior[(gid.y - GRID_H_FAR) * GRID_W + gid.x];
                    float mmRoad = mm.x;
                    float mmBldg = mm.y;
                    if (b == 2u && u.mmBldgInjectScale >= 0.15f && mmBldg >= 0.55f && rInst < 0.35f && prevRoadMem[idx2d] < 0.55f && sL < LO_MM_BLDG_CAP) {
                        sL = min(LO_MM_BLDG_CAP, max(sL, sL + LO_MM_BLDG_GAIN * u.mmBldgInjectScale * mmBldg));
                    }
                    if (mmRoad >= 0.45f && sGround < 0.55f && sL > LO_MM_ROAD_FLOOR) {
                        sL = max(LO_MM_ROAD_FLOOR, sL - LO_MM_ROAD_CLEAR * mmRoad);
                    }
                }
            }
        }

        curVoxStaticL[vIdx] = half(clamp(sL, loMinCell, LO_MAX));
        curVoxDynL[vIdx] = half(clamp(dL, loMinCell, LO_MAX_DYN));
    }

    kernel void bev_voxel3d_gather_notex(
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
        uint3 gid [[thread_position_in_grid]]
    ) {
        bevVoxel3DGatherCore(gid, false, depBuf, semCls, semProb, curVoxStaticL, curVoxDynL,
                             instStatic, instDyn, instRoad, prevRoadMem, minimapPrior, histBuf, statsIn, st, u);
    }

    inline bool sampleBGRAVertEdge(texture2d<float, access::sample> bgraTex, float uProj, float vProj) {
        const float du = 1.0f / float(SEM_W);
        const float dv = 1.0f / float(SEM_H);
        float2 uv = float2((uProj + 0.5f) * du, (vProj + 0.5f) * dv);
        auto lumaAt = [&](float2 p) -> float {
            float3 c = bgraTex.sample(kLinearClamp, p).rgb;
            return 0.299f * c.r + 0.587f * c.g + 0.114f * c.b;
        };
        float tl = lumaAt(uv + float2(-du, -dv));
        float tc = lumaAt(uv + float2(0.0f, -dv));
        float tr = lumaAt(uv + float2(du, -dv));
        float ml = lumaAt(uv + float2(-du, 0.0f));
        float mr = lumaAt(uv + float2(du, 0.0f));
        float bl = lumaAt(uv + float2(-du, dv));
        float bc = lumaAt(uv + float2(0.0f, dv));
        float br = lumaAt(uv + float2(du, dv));
        float gx = fabs((tr + 2.0f * mr + br) - (tl + 2.0f * ml + bl));
        float gy = fabs((bl + 2.0f * bc + br) - (tl + 2.0f * tc + tr));
        return (gx >= (16.0f / 255.0f)) && (gx >= 1.6f * gy);
    }

    kernel void bev_voxel3d_gather_bgra(
        texture2d<float, access::sample> bgraTex [[texture(0)]],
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
        uint3 gid [[thread_position_in_grid]]
    ) {
        if (gid.x >= GRID_W || gid.y >= GRID_H || gid.z >= Z_BINS) return;
        bool ve = false;
        if (gid.z >= 1u && gid.z < DYN_COLL_END) {
            float latM = -LAT_HALF_M + (float(gid.x) + 0.5f) * CELL_M;
            float fwdM = rowToFwdM(gid.y);
            float uProj = 0.0f;
            float vProj = 0.0f;
            float zCam = 0.0f;
            if (projectVoxelToPixel(latM, fwdM, (float(gid.z) + 0.5f) * DZ_M, st, uProj, vProj, zCam)) {
                if (uProj >= 1.0f && uProj < float(SEM_W - 1u) && vProj >= 1.0f && vProj < float(SEM_H - 1u)) {
                    int ui = clamp(int(round(uProj)), 0, int(SEM_W - 1u));
                    int vi = clamp(int(round(vProj)), 0, int(SEM_H - 1u));
                    if ((semCls[uint(vi) * SEM_W + uint(ui)] & 0x0Fu) == SEM_OTHER) {
                        ve = sampleBGRAVertEdge(bgraTex, uProj, vProj);
                    }
                }
            }
        }
        bevVoxel3DGatherCore(gid, ve, depBuf, semCls, semProb, curVoxStaticL, curVoxDynL,
                             instStatic, instDyn, instRoad, prevRoadMem, minimapPrior, histBuf, statsIn, st, u);
    }

    kernel void bev_voxel3d_gather_nv12(
        texture2d<float, access::sample> yTex [[texture(0)]],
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
        uint3 gid [[thread_position_in_grid]]
    ) {
        if (gid.x >= GRID_W || gid.y >= GRID_H || gid.z >= Z_BINS) return;
        bool ve = false;
        if (gid.z >= 1u && gid.z < DYN_COLL_END) {
            float latM = -LAT_HALF_M + (float(gid.x) + 0.5f) * CELL_M;
            float fwdM = rowToFwdM(gid.y);
            float uProj = 0.0f;
            float vProj = 0.0f;
            float zCam = 0.0f;
            if (projectVoxelToPixel(latM, fwdM, (float(gid.z) + 0.5f) * DZ_M, st, uProj, vProj, zCam)) {
                if (uProj >= 1.0f && uProj < float(SEM_W - 1u) && vProj >= 1.0f && vProj < float(SEM_H - 1u)) {
                    int ui = clamp(int(round(uProj)), 0, int(SEM_W - 1u));
                    int vi = clamp(int(round(vProj)), 0, int(SEM_H - 1u));
                    if ((semCls[uint(vi) * SEM_W + uint(ui)] & 0x0Fu) == SEM_OTHER) {
                        const float du = 1.0f / float(SEM_W);
                        const float dv = 1.0f / float(SEM_H);
                        float2 uv = float2((uProj + 0.5f) * du, (vProj + 0.5f) * dv);
                        float tl = yTex.sample(kLinearClamp, uv + float2(-du, -dv)).r;
                        float tc = yTex.sample(kLinearClamp, uv + float2(0.0f, -dv)).r;
                        float tr = yTex.sample(kLinearClamp, uv + float2(du, -dv)).r;
                        float ml = yTex.sample(kLinearClamp, uv + float2(-du, 0.0f)).r;
                        float mr = yTex.sample(kLinearClamp, uv + float2(du, 0.0f)).r;
                        float bl = yTex.sample(kLinearClamp, uv + float2(-du, dv)).r;
                        float bc = yTex.sample(kLinearClamp, uv + float2(0.0f, dv)).r;
                        float br = yTex.sample(kLinearClamp, uv + float2(du, dv)).r;
                        float gx = fabs((tr + 2.0f * mr + br) - (tl + 2.0f * ml + bl));
                        float gy = fabs((bl + 2.0f * bc + br) - (tl + 2.0f * tc + tr));
                        ve = (gx >= (16.0f / 255.0f)) && (gx >= 1.6f * gy);
                    }
                }
            }
        }
        bevVoxel3DGatherCore(gid, ve, depBuf, semCls, semProb, curVoxStaticL, curVoxDynL,
                             instStatic, instDyn, instRoad, prevRoadMem, minimapPrior, histBuf, statsIn, st, u);
    }

    // Pass 5 (BEV V3.3 — Vertical 3D Slice Collapse + P3 OLS Pitch + Tall-Roof vMin + Low-Curb + Far Stats + Compact 64x48):
    //   ZERO cross-threadgroup races: thread `idx == 0` writes `st` exclusively while all threads read ONLY `u.prevMmRoadThr`!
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
            float vNom0 = float(SEM_H) * 0.41f;
            float vNom = float(SEM_H) * (0.41f - 0.08f * clamp(u.pitchNorm, -1.0f, 1.0f));
            float vSemFused = clamp(0.72f * vEst + 0.28f * vNom, float(SEM_H) * 0.28f, float(SEM_H) * 0.56f);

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
                        float vSlope = clamp(vSlopeRaw, float(SEM_H) * 0.28f, float(SEM_H) * 0.56f);
                        vTarget = clamp(0.70f * vSlope + 0.30f * vSemFused, float(SEM_H) * 0.28f, float(SEM_H) * 0.56f);
                        float kEst = (aNorm / float(SEM_H)) * CAM_HEIGHT_M * FY_PX;
                        if (kEst >= 3.5f && kEst <= 16.0f) { kFromSlope = kEst; }
                    }
                }
            }

            // V3.4 Wide-Range True Pitch (`[-70°, +25°]`):
            //   - Normal horizon (`skyTotal >= 40` and horizon inside `[0.28..0.56]*H`, `camPitchEstDeg > -18°`, `topdownProbIn < 0.45`):
            //     100% BIT-IDENTICAL to BEV V3.3.2 (`dv in [-3, +3]`, `vHor in [40.32, 80.64]`).
            //   - Steep top-down bird's-eye (`-18°..-70°`) or steep sky-up (`+15°..+25°`): unlocks full `vHor in [-462.0, +147.5]`!
            bool steepDownEvidence = (skyTotal < 40u) && (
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
            } else if (st->vHor < float(SEM_H) * 0.28f || st->vHor > float(SEM_H) * 0.56f) {
                // Smooth rapid recovery back into normal horizon band when camera returns from bird's-eye / sky
                float dvRec = clamp((vTarget - st->vHor) * 0.35f, -48.0f, 48.0f);
                st->vHor = clamp(st->vHor + dvRec, -462.0f, 147.5f);
            } else {
                float dv = clamp((vTarget - st->vHor) * 0.22f, -3.0f, 3.0f);
                st->vHor = clamp(st->vHor + dv, float(SEM_H) * 0.28f, float(SEM_H) * 0.56f);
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
                            if (kObs >= 3.5f && kObs <= 16.0f) {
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

            // P1 Adaptive Day/Night Bimodal + Red-Wanted Alpha update
            if (u.hasMinimap != 0u) {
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

        float latM = -LAT_HALF_M + (float(gid.x) + 0.5f) * CELL_M;
        float fwdM = rowToFwdM(gid.y);
        bool isFar = (gid.y < GRID_H_FAR);
        bool insideEgo = (fabs(latM) <= (EGO_HALF_W_M - 0.15f)) && (fabs(fwdM) <= (EGO_HALF_L_M - 0.25f));

        // 0-frame-lag minimap validation (`#1834/#1848` zero-race `u.prevMmRoadThr`!), strictly near-zone (`!isFar`)!
        uint flashCells = atomic_load_explicit(&statsOut[9], memory_order_relaxed);
        uint mmValidN = histBuf[HIST_MM_VALID_OFF];
        float blueWashThr = (u.prevMmRoadThr <= 0.36f) ? 120.0f : 45.0f;
        bool blueWash = (mmValidN >= 24u) && ((float(histBuf[HIST_MM_BR_SUM_OFF]) / float(mmValidN)) >= blueWashThr);
        bool mmArrowPresent = (histBuf[HIST_MM_ARROW_WHITE_OFF] >= 4u);
        bool notLetterbox = (histBuf[HIST_MM_TOPBAR_LUMA_OFF] >= 480u);
        bool minimapValid = (u.hasMinimap != 0u) && mmArrowPresent && notLetterbox && (flashCells < 323u);
        float4 mm = (minimapValid && !insideEgo && !isFar) ? minimapPrior[(gid.y - GRID_H_FAR) * GRID_W + gid.x] : float4(0.0f);
        float mmRoad = mm.x;
        float mmBldg = mm.y;
        float mmWater = mm.z;
        if (mmRoad >= 0.45f) atomic_fetch_add_explicit(&statsOut[7], 1u, memory_order_relaxed);
        if (mmBldg >= 0.55f) atomic_fetch_add_explicit(&statsOut[8], 1u, memory_order_relaxed);

        float rInst = float(instRoad[idx]) * 0.0001f;
        float wInst = insideEgo ? 0.0f : (float(instWater[idx]) * 0.0001f);
        float dInst = insideEgo ? 0.0f : (float(instDyn[idx]) * 0.0001f);

        // Vertical 3D Voxel Slice Collapse (`bin 0` low-curb + `bins 1..5` static wall, `bins 1..4` dyn, `bins 6..7` overhead!)
        uint strideZ = GRID_H * GRID_W;
        float loLowCurb = LO_MIN;
        float loUpperSt = LO_MIN;
        float loDyColl = LO_MIN;
        float loOverhead = LO_MIN;
        uchar zMask = 0u;
        if (!insideEgo) {
            loLowCurb = float(curVoxStaticL[idx]);
            if (loLowCurb > -0.25f && sigmoidf(loLowCurb + LO_BIAS) >= 0.35f) {
                zMask |= 1u;
            }
            for (uint b = 1u; b < WALL_COLL_END; ++b) {
                float loS = float(curVoxStaticL[b * strideZ + idx]);
                loUpperSt = max(loUpperSt, loS);
                if (loS > -0.25f && sigmoidf(loS + LO_BIAS) >= 0.35f) {
                    zMask |= uchar(1u << b);
                }
            }
            for (uint b = 1u; b < DYN_COLL_END; ++b) {
                float loD = float(curVoxDynL[b * strideZ + idx]);
                loDyColl = max(loDyColl, loD);
                if (loD > -0.25f && sigmoidf(loD + LO_BIAS) >= 0.30f) {
                    zMask |= uchar(1u << b);
                }
            }
            for (uint b = OVERHEAD_START; b < Z_BINS; ++b) {
                float loO = float(curVoxStaticL[b * strideZ + idx]);
                loOverhead = max(loOverhead, loO);
                if (loO > -0.25f && sigmoidf(loO + LO_BIAS) >= 0.45f) {
                    zMask |= uchar(1u << b);
                }
            }
        }
        float loStColl = max(loLowCurb, loUpperSt);
        float lowCurbOcc = (loLowCurb > -0.25f) ? sigmoidf(loLowCurb + LO_BIAS) : 0.0f;
        float upperStOcc = (loUpperSt > -0.25f) ? sigmoidf(loUpperSt + LO_BIAS) : 0.0f;
        float so = (loStColl > -0.25f) ? sigmoidf(loStColl + LO_BIAS) : 0.0f;
        float doVal = (loDyColl > -0.25f) ? sigmoidf(loDyColl + LO_BIAS) : 0.0f;
        if (rInst > 0.70f && dInst < 0.15f && loDyColl < 1.35f) {
            doVal *= 0.35f;
        }
        float oh = (loOverhead > -0.25f) ? sigmoidf(loOverhead + LO_BIAS) : 0.0f;

        // Road free-space memory
        float rf = clamp(max(curRoad[idx], max(rInst * 0.90f, mmRoad * 0.35f)), 0.0f, 1.0f);

        // Water Log-Odds Bayesian Update (speed-gated `|v| <= 4.0 m/s` on minimap water + `#1844` day/night!)
        float wL = insideEgo ? LO_MIN : curWaterL[idx];
        if (!insideEgo) {
            if (wInst >= 0.25f) {
                wL += LO_WATER_HIT_GAIN * wInst;
            }
            if (rInst >= 0.60f && wInst < 0.15f) {
                wL -= LO_WATER_ROAD_MISS * rInst;
            }
            if (minimapValid && !isFar && u.suppressMinimapWater == 0u && !blueWash && flashCells < 24u && fabs(u.egoVMps) <= 4.0f && mmWater >= 0.50f && rInst < 0.40f && wL < LO_MM_BLDG_CAP) {
                wL = min(LO_MM_BLDG_CAP, wL + 0.45f * mmWater);
            }
            wL = clamp(wL, isFar ? LO_MIN_FAR : LO_MIN, LO_MAX);
        }
        float wo = (wL > -0.25f) ? sigmoidf(wL + LO_BIAS) : 0.0f;

        // L5 Stall/Decel-Gated Contact Memory (strictly outside Vision DWA -> ZERO pre-impact inflation!)
        float ctVal = insideEgo ? 0.0f : clamp(curContact[idx], 0.0f, 1.0f);
        if (!insideEgo && u.l5StampActive != 0u && fwdM >= 2.25f && fwdM <= 3.25f && fabs(latM - u.l5StampLatOff) <= 1.15f) {
            ctVal = 1.0f;
        }

        curRoad[idx] = rf;
        curStaticL[idx] = loStColl;
        curWaterL[idx] = wL;
        curDyn[idx] = doVal;
        curContact[idx] = ctVal;

        if (so >= 0.45f) {
            atomic_fetch_add_explicit(&statsOut[0], 1u, memory_order_relaxed);
            if (so >= 0.78f) atomic_fetch_add_explicit(&statsOut[14], 1u, memory_order_relaxed);
            atomic_fetch_add_explicit(&statsOut[15], uint(clamp(so, 0.0f, 1.0f) * 100.0f), memory_order_relaxed);
        }
        if (doVal >= 0.45f) atomic_fetch_add_explicit(&statsOut[1], 1u, memory_order_relaxed);
        if (rf >= 0.45f) atomic_fetch_add_explicit(&statsOut[2], 1u, memory_order_relaxed);
        if (wo >= 0.45f) atomic_fetch_add_explicit(&statsOut[3], 1u, memory_order_relaxed);
        if (oh >= 0.45f) atomic_fetch_add_explicit(&statsOut[10], 1u, memory_order_relaxed);
        if (ctVal >= 0.45f) atomic_fetch_add_explicit(&statsOut[11], 1u, memory_order_relaxed);
        if (lowCurbOcc >= 0.45f) atomic_fetch_add_explicit(&statsOut[12], 1u, memory_order_relaxed);
        if (isFar && max(so, max(doVal, wo)) >= 0.45f) atomic_fetch_add_explicit(&statsOut[13], 1u, memory_order_relaxed);

        // Positive static Log-Odds evidence inside forward `[2.4..6.2m]` corridor
        if (fwdM >= 2.4f && fwdM <= 6.2f && fabs(latM) <= 1.1f && loStColl > 0.05f) {
            uint fU = uint(clamp(so, 0.0f, 1.0f) * 10000.0f);
            atomic_fetch_max_explicit(&statsOut[4], fU, memory_order_relaxed);
        }

        // Encode dominant display layer (64x48 dual-res):
        //   0=empty, 1..49=road, 50..99=static_3d, 100..149=dyn_3d, 150..199=water,
        //   200..219=mm_bldg, 220..229=low_curb (teal-cyan bin 0), 230..244=overhead_3d (sky-blue >=2.1m), 245..255=l5_contact (magenta!)
        uchar enc = 0u;
        if (ctVal >= 0.45f) {
            enc = uchar(245u + min(10u, uint(ctVal * 10.0f)));
        } else if (wo >= 0.30f && wo >= so && wo >= doVal) {
            enc = uchar(150u + min(49u, uint(wo * 49.0f)));
        } else if (doVal >= 0.25f && doVal >= so) {
            enc = uchar(100u + min(49u, uint(doVal * 49.0f)));
        } else if (upperStOcc >= 0.35f) {
            enc = uchar(50u + min(49u, uint(upperStOcc * 49.0f)));
        } else if (lowCurbOcc >= 0.35f) {
            enc = uchar(220u + min(9u, uint(lowCurbOcc * 9.0f)));
        } else if (oh >= 0.45f) {
            enc = uchar(230u + min(14u, uint(oh * 14.0f)));
        } else if (mmBldg >= 0.55f && rf < 0.45f) {
            enc = uchar(200u + min(19u, uint(mmBldg * 19.0f)));
        } else if (rf >= 0.20f) {
            enc = uchar(1u + min(48u, uint(rf * 48.0f)));
        }
        compactOut[idx] = enc;
        voxelZMaskOut[idx] = zMask;
    }

    // `#1904` Catch #3: 3x3 8-neighbor `dyn_occ` speckle filter before Vision DWA (`nb <= 1` of `dyn>=0.35 || static>=0.35` -> 0.0)
    // Cures live isolated 1-cell `dynCells=1` AEB speckle while keeping 1-cell thin static poles & >=2-cell pedestrians 100% intact!
    inline float filteredDynAt(const device float* curDyn, const device float* curStaticL, int ri, int ci) {
        uint gIdx = uint(ri) * GRID_W + uint(ci);
        float d = curDyn[gIdx];
        if (d < 0.35f) return d;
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
                if (curDyn[nIdx] >= 0.35f || nsOcc >= 0.35f) {
                    nb += 1u;
                }
            }
        }
        return (nb <= 1u) ? 0.0f : d;
    }

    // Pass 6 (BEV V3.3): Speed-Adaptive 16m 7-Forward + 3-Reverse Vision-Only DWA + `#1904` Catch #2 (`<=5.50m` corrOcc) & Catch #3 (`filteredDynAt`)!
    kernel void bev_dwa_arcs(
        const device float* curStaticL [[buffer(0)]],
        const device float* curWaterL [[buffer(1)]],
        const device float* curDyn [[buffer(2)]],
        const device BEVPredTrack* predTracks [[buffer(3)]],
        device BEVDWAOutput* out [[buffer(4)]],
        constant BEVUniforms& u [[buffer(5)]],
        uint tid [[thread_position_in_grid]]
    ) {
        if (tid >= 10u) return;
        const float latOff[5] = { -0.85f, -0.45f, 0.0f, 0.45f, 0.85f };
        const float stepDs = 0.25f;
        uint nTracks = min(u.predTrackCount, MAX_TRACKS);

        if (tid < 7u) {
            const float curv[7] = { -0.26f, -0.17f, -0.085f, 0.0f, 0.085f, 0.17f, 0.26f };
            float kappa = curv[tid];
            float clearM = 0.0f;
            uint blocked = 0u;
            uint predHit = 0u;
            uint corrOcc = 0u;
            float vPlan = max(2.5f, fabs(u.egoVMps));
            float sMax = clamp(fabs(u.egoVMps) * 0.85f, 5.5f, 13.5f);
            int maxSteps = int(round(sMax / stepDs));

            for (int st = 1; st <= maxSteps; ++st) {
                float s = float(st) * stepDs;
                float xc, yc, nx, ny;
                if (fabs(kappa) < 1e-5f) {
                    xc = 0.0f; yc = EGO_HALF_L_M + s; nx = 1.0f; ny = 0.0f;
                } else {
                    float rRad = 1.0f / kappa;
                    float ang = s * kappa;
                    xc = rRad * (1.0f - cos(ang));
                    yc = EGO_HALF_L_M + rRad * sin(ang);
                    nx = cos(ang); ny = -sin(ang);
                }
                if (yc >= FWD_MAX_M || yc < FWD_MIN_M || fabs(xc) >= LAT_HALF_M) break;
                bool hit = false;
                for (int k = 0; k < 5; ++k) {
                    float px = xc + latOff[k] * nx;
                    float py = yc + latOff[k] * ny;
                    if (py >= FWD_MIN_M && py < FWD_MAX_M && px >= -LAT_HALF_M && px < LAT_HALF_M) {
                        int ri = fwdToRowIdx(py);
                        int ci = clamp(int((px + LAT_HALF_M) / CELL_M), 0, int(GRID_W) - 1);
                        uint gIdx = uint(ri) * GRID_W + uint(ci);
                        float sVal = curStaticL[gIdx];
                        float wVal = curWaterL[gIdx];
                        float occS = (sVal > -0.25f) ? sigmoidf(sVal + LO_BIAS) : 0.0f;
                        float occW = (wVal > -0.25f) ? sigmoidf(wVal + LO_BIAS) : 0.0f;
                        float occD = filteredDynAt(curDyn, curStaticL, ri, ci);
                        float occMax = max(occS, max(occD, occW));
                        // `#1904` Catch #2: `corroboratedAebFlag` corridor lookahead strictly `<= 5.50m` on post-speckle-filter `occ_vision`!
                        if (s <= 5.50f && occMax >= 0.35f) { corrOcc += 1u; }
                        if (occMax >= 0.45f) { hit = true; break; }
                    }
                }
                // `#1854` Catch #1 restored `hy = halfL + 0.50 + 0.25` (+0.75m) at exact arrival time `tp`!
                if (!hit && nTracks > 0u) {
                    float tp = clamp(s / vPlan, 0.08f, 1.0f);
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
            for (int st = 1; st <= 16; ++st) {
                float s = float(st) * stepDs;
                float xc, yc, nx, ny;
                if (fabs(kappa) < 1e-5f) {
                    xc = 0.0f; yc = -EGO_HALF_L_M - s; nx = 1.0f; ny = 0.0f;
                } else {
                    float rRad = 1.0f / kappa;
                    float ang = s * kappa;
                    xc = rRad * (1.0f - cos(ang));
                    yc = -EGO_HALF_L_M - rRad * sin(ang);
                    nx = cos(ang); ny = sin(ang);
                }
                if (yc < FWD_MIN_M || yc >= FWD_MAX_M || fabs(xc) >= LAT_HALF_M) break;
                bool hit = false;
                for (int k = 0; k < 5; ++k) {
                    float px = xc + latOff[k] * nx;
                    float py = yc + latOff[k] * ny;
                    if (py >= FWD_MIN_M && py < FWD_MAX_M && px >= -LAT_HALF_M && px < LAT_HALF_M) {
                        int ri = fwdToRowIdx(py);
                        int ci = clamp(int((px + LAT_HALF_M) / CELL_M), 0, int(GRID_W) - 1);
                        uint gIdx = uint(ri) * GRID_W + uint(ci);
                        float sVal = curStaticL[gIdx];
                        float wVal = curWaterL[gIdx];
                        float occS = (sVal > -0.25f) ? sigmoidf(sVal + LO_BIAS) : 0.0f;
                        float occW = (wVal > -0.25f) ? sigmoidf(wVal + LO_BIAS) : 0.0f;
                        float occD = filteredDynAt(curDyn, curStaticL, ri, ci);
                        if (max(occS, max(occD, occW)) >= 0.45f) { hit = true; break; }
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
            self.psoWarpDecay3D = nil
            self.psoMinimapBGRA = nil
            self.psoMinimapNV12 = nil
            self.psoCenterNet = nil
            self.psoSemProjectAll = nil
            self.psoColsDynAndState = nil
            self.psoVoxelGatherNoTex = nil
            self.psoVoxelGatherBGRA = nil
            self.psoVoxelGatherNV12 = nil
            self.psoFuseStats3D = nil
            self.psoDWAArcs = nil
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
            self.contactOccBuf = [nil, nil]
            self.staticLogOddsBuf = [nil, nil]
            self.waterLogOddsBuf = [nil, nil]
            self.dynGridBuf = [nil, nil]
            self.roadGridBuf = [nil, nil]
            self.instStaticU = nil
            self.instWaterU = nil
            self.instDynU = nil
            self.instRoadU = nil
            self.compactGridBuf = nil
            self.voxelZMaskBuf = nil
            self.statsU = nil
            self.dwaOutBuf = nil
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
            let p1 = try makePSO("bev_warp_decay_3d")
            let p1b = try makePSO("bev_minimap_prior_bgra")
            let p1c = try makePSO("bev_minimap_prior_nv12")
            let p2 = try makePSO("bev_centernet_nms")
            let p3 = try makePSO("bev_sem_project_all")
            let p4 = try makePSO("bev_cols_dyn_and_state")
            let p4bNoTex = try makePSO("bev_voxel3d_gather_notex")
            let p4bBGRA = try makePSO("bev_voxel3d_gather_bgra")
            let p4bNV12 = try makePSO("bev_voxel3d_gather_nv12")
            let p5 = try makePSO("bev_fuse_stats_3d")
            let p6 = try makePSO("bev_dwa_arcs")
            self.psoWarpDecay3D = p1
            self.psoMinimapBGRA = p1b
            self.psoMinimapNV12 = p1c
            self.psoCenterNet = p2
            self.psoSemProjectAll = p3
            self.psoColsDynAndState = p4
            self.psoVoxelGatherNoTex = p4bNoTex
            self.psoVoxelGatherBGRA = p4bBGRA
            self.psoVoxelGatherNV12 = p4bNV12
            self.psoFuseStats3D = p5
            self.psoDWAArcs = p6

            let gridBytes = Self.gridCells * MemoryLayout<Float>.stride
            let voxFP16Bytes = Self.voxelCount * 2 // 24,576 * 2 = 49,152 B (48 KB per volume; 96 KB active!)
            let instBytes = Self.gridCells * MemoryLayout<UInt32>.stride
            self.semClsBuf = dev.makeBuffer(length: Self.semH * Self.semW, options: .storageModeShared)
            self.semProbBuf = dev.makeBuffer(length: Self.semH * Self.semW, options: .storageModeShared)
            self.histBuf = dev.makeBuffer(length: 776 * MemoryLayout<UInt32>.stride, options: .storageModeShared)
            self.stateBuf = dev.makeBuffer(length: MemoryLayout<BEVState>.stride, options: .storageModeShared)
            self.dynBoxBuf = dev.makeBuffer(length: Self.maxDynBoxes * MemoryLayout<BEVDynBox>.stride, options: .storageModeShared)
            self.projMeasBuf = dev.makeBuffer(length: Self.maxDynBoxes * MemoryLayout<BEVProjMeas>.stride, options: .storageModeShared)
            self.predTrackBuf = dev.makeBuffer(length: Self.maxTracks * MemoryLayout<BEVPredTrack>.stride, options: .storageModeShared)
            self.minimapPriorBuf = dev.makeBuffer(length: Self.nearCells * MemoryLayout<SIMD4<Float>>.stride, options: .storageModeShared)
            self.voxStaticLogOddsBuf = [
                dev.makeBuffer(length: voxFP16Bytes, options: .storageModeShared),
                dev.makeBuffer(length: voxFP16Bytes, options: .storageModeShared)
            ]
            self.voxDynLogOddsBuf = [
                dev.makeBuffer(length: voxFP16Bytes, options: .storageModeShared),
                dev.makeBuffer(length: voxFP16Bytes, options: .storageModeShared)
            ]
            self.contactOccBuf = [
                dev.makeBuffer(length: gridBytes, options: .storageModeShared),
                dev.makeBuffer(length: gridBytes, options: .storageModeShared)
            ]
            self.staticLogOddsBuf = [
                dev.makeBuffer(length: gridBytes, options: .storageModeShared),
                dev.makeBuffer(length: gridBytes, options: .storageModeShared)
            ]
            self.waterLogOddsBuf = [
                dev.makeBuffer(length: gridBytes, options: .storageModeShared),
                dev.makeBuffer(length: gridBytes, options: .storageModeShared)
            ]
            self.dynGridBuf = [
                dev.makeBuffer(length: gridBytes, options: .storageModeShared),
                dev.makeBuffer(length: gridBytes, options: .storageModeShared)
            ]
            self.roadGridBuf = [
                dev.makeBuffer(length: gridBytes, options: .storageModeShared),
                dev.makeBuffer(length: gridBytes, options: .storageModeShared)
            ]
            self.instStaticU = dev.makeBuffer(length: instBytes, options: .storageModeShared)
            self.instWaterU = dev.makeBuffer(length: instBytes, options: .storageModeShared)
            self.instDynU = dev.makeBuffer(length: instBytes, options: .storageModeShared)
            self.instRoadU = dev.makeBuffer(length: instBytes, options: .storageModeShared)
            self.compactGridBuf = dev.makeBuffer(length: Self.gridCells, options: .storageModeShared)
            self.voxelZMaskBuf = dev.makeBuffer(length: Self.gridCells, options: .storageModeShared)
            self.statsU = dev.makeBuffer(length: 16 * MemoryLayout<UInt32>.stride, options: .storageModeShared)
            self.dwaOutBuf = dev.makeBuffer(length: MemoryLayout<BEVDWAOutput>.stride, options: .storageModeShared)

            self.depStageBuf = dev.makeBuffer(length: Self.semH * Self.semW * 4, options: .storageModeShared)
            self.semStageBuf = dev.makeBuffer(length: 8 * Self.semH * Self.semW * 4, options: .storageModeShared)
            self.hmStageBuf = dev.makeBuffer(length: 6 * Self.detH * Self.detW * 4, options: .storageModeShared)
            self.whStageBuf = dev.makeBuffer(length: 2 * Self.detH * Self.detW * 4, options: .storageModeShared)

            self.isMetalActive = (self.stateBuf != nil && self.dwaOutBuf != nil
                                  && self.voxStaticLogOddsBuf[0] != nil && self.voxDynLogOddsBuf[0] != nil
                                  && self.contactOccBuf[0] != nil && self.staticLogOddsBuf[0] != nil)
            self.metalInitError = self.isMetalActive ? nil : "Failed to allocate BEV V3.2 3D-Voxel Metal buffers"
            resetStateUnlocked()
        } catch {
            self.psoWarpDecay3D = nil
            self.psoMinimapBGRA = nil
            self.psoMinimapNV12 = nil
            self.psoCenterNet = nil
            self.psoSemProjectAll = nil
            self.psoColsDynAndState = nil
            self.psoVoxelGatherNoTex = nil
            self.psoVoxelGatherBGRA = nil
            self.psoVoxelGatherNV12 = nil
            self.psoFuseStats3D = nil
            self.psoDWAArcs = nil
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
            self.contactOccBuf = [nil, nil]
            self.staticLogOddsBuf = [nil, nil]
            self.waterLogOddsBuf = [nil, nil]
            self.dynGridBuf = [nil, nil]
            self.roadGridBuf = [nil, nil]
            self.instStaticU = nil
            self.instWaterU = nil
            self.instDynU = nil
            self.instRoadU = nil
            self.compactGridBuf = nil
            self.voxelZMaskBuf = nil
            self.statsU = nil
            self.dwaOutBuf = nil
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
        prevIsStuckRev = false
        parallaxHoldUntilTs = 0.0
        parallaxFramesFused = 0
        parallaxBaseHighConfFrac = 0.0
        parallaxBaseMeanConf = 0.0
        parallaxHasBaseline = false
        kalmanTracks.removeAll(keepingCapacity: true)
        nextTrackId = 1
        cumulativeWallPinDriftM = 0.0
        wallPinFrameCount = 0
        lastKernelGpuMs = 0.0
        pingIndex = 0
        latestFrame = .empty

        let gridBytes = Self.gridCells * MemoryLayout<Float>.stride
        let voxFP16Bytes = Self.voxelCount * 2
        for i in 0..<2 {
            if let b = voxStaticLogOddsBuf[i] { memset(b.contents(), 0, voxFP16Bytes) }
            if let b = voxDynLogOddsBuf[i] { memset(b.contents(), 0, voxFP16Bytes) }
            if let b = contactOccBuf[i] { memset(b.contents(), 0, gridBytes) }
            if let b = staticLogOddsBuf[i] { memset(b.contents(), 0, gridBytes) }
            if let b = waterLogOddsBuf[i] { memset(b.contents(), 0, gridBytes) }
            if let b = dynGridBuf[i] { memset(b.contents(), 0, gridBytes) }
            if let b = roadGridBuf[i] { memset(b.contents(), 0, gridBytes) }
        }
        if let mp = minimapPriorBuf { memset(mp.contents(), 0, Self.nearCells * MemoryLayout<SIMD4<Float>>.stride) }
        if let sb = stateBuf {
            sb.contents().assumingMemoryBound(to: BEVState.self).pointee = BEVState(
                vHor: Float(Self.semH) * 0.41,
                kScale: 5.4,
                pitchRad: 0.0,
                egoU0: 0, egoU1: 0, egoV0: 0,
                hasEgoBox: 0, dynBoxCount: 0,
                mmBldgThr: 0.39, mmRoadThr: 0.46, mmSpan: 0.20, mmRedAlpha: 0.0,
                egoRoofDMin: 0.99, egoRoofVMin: Float(Self.semH), padS1: 0, padS2: 0
            )
        }
        if let cb = compactGridBuf { memset(cb.contents(), 0, Self.gridCells) }
        if let zm = voxelZMaskBuf { memset(zm.contents(), 0, Self.gridCells) }
    }

    public var currentGridFrame: V3BEV25cmGridFrame {
        lock.withLock { latestFrame }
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
            if tk.missedSec <= 0.50 && abs(tk.x) <= 9.0 && tk.y >= -6.0 && tk.y <= 18.0 {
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
    /// Red-Team #1810 #3: Returns retained `CVMetalTexture?` wrapper handles so caller keeps them alive strictly past `cmdBuf.waitUntilCompleted()`.
    private func bindMinimapTextures(pixelBuffer: CVPixelBuffer?) -> (
        bgra: MTLTexture?,
        yTex: MTLTexture?,
        uvTex: MTLTexture?,
        isFullRange: UInt32,
        keepAliveA: CVMetalTexture?,
        keepAliveB: CVMetalTexture?
    ) {
        guard let pb = pixelBuffer, let dev = device else { return (nil, nil, nil, 1, nil, nil) }
        let pixFmt = CVPixelBufferGetPixelFormatType(pb)
        let w = CVPixelBufferGetWidth(pb)
        let h = CVPixelBufferGetHeight(pb)
        guard w >= 128, h >= 72 else { return (nil, nil, nil, 1, nil, nil) }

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
                return (nil, yT, uvT, isFullRange, yCV, uvCV)
            }
            return (nil, nil, nil, isFullRange, nil, nil)
        }

        if pixFmt == kCVPixelFormatType_32BGRA {
            if let cache = textureCache, CVPixelBufferGetIOSurface(pb) != nil {
                var cvTex: CVMetalTexture?
                let st = CVMetalTextureCacheCreateTextureFromImage(kCFAllocatorDefault, cache, pb, nil, .bgra8Unorm, w, h, 0, &cvTex)
                if st == kCVReturnSuccess, let tex = cvTex.flatMap({ CVMetalTextureGetTexture($0) }) {
                    return (tex, nil, nil, 1, cvTex, nil)
                }
            }
            // Non-IOSurface BGRA fallback (unit tests): reuse single staging MTLTexture (0 per-frame allocs!)
            if stagingMinimapBGRA == nil || stagingMMW != w || stagingMMH != h {
                let desc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .bgra8Unorm, width: w, height: h, mipmapped: false)
                desc.usage = [.shaderRead]
                desc.storageMode = .shared
                stagingMinimapBGRA = dev.makeTexture(descriptor: desc)
                stagingMMW = w
                stagingMMH = h
            }
            if let tex = stagingMinimapBGRA {
                CVPixelBufferLockBaseAddress(pb, .readOnly)
                defer { CVPixelBufferUnlockBaseAddress(pb, .readOnly) }
                if let base = CVPixelBufferGetBaseAddress(pb) {
                    let bpr = CVPixelBufferGetBytesPerRow(pb)
                    tex.replace(region: MTLRegionMake2D(0, 0, w, h), mipmapLevel: 0, withBytes: base, bytesPerRow: bpr)
                    return (tex, nil, nil, 1, nil, nil)
                }
            }
        }
        return (nil, nil, nil, 1, nil, nil)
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
        topdownProb: Double = 0.0
    ) -> V3BEV25cmSnapshot {
        guard isMetalActive,
              let depthArr, let semArr,
              let queue = commandQueue,
              let psoWarpDecay3D, let psoMinimapBGRA, let psoMinimapNV12,
              let psoCenterNet, let psoSemProjectAll,
              let psoColsDynAndState, let psoVoxelGatherNoTex, let psoVoxelGatherBGRA, let psoVoxelGatherNV12,
              let psoFuseStats3D, let psoDWAArcs,
              let semClsBuf, let semProbBuf, let histBuf, let stateBuf, let dynBoxBuf,
              let projMeasBuf, let predTrackBuf, let minimapPriorBuf,
              let instStaticU, let instWaterU, let instDynU, let instRoadU,
              let compactGridBuf, let voxelZMaskBuf, let statsU, let dwaOutBuf else {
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

                let isStationary = (speedNorm < 0.03) || (flowMag < 0.0045)
                let lxClamped = lxNorm.isFinite ? max(-1.0, min(1.0, lxNorm)) : 0.0
                let lyClamped = lyNorm.isFinite ? max(-1.0, min(1.0, lyNorm)) : 0.0
                let rxClamped = rxNorm.isFinite ? max(-1.0, min(1.0, rxNorm)) : 0.0
                let _ = ryNorm // reserved for vertical scan logging

                // BEV V3.4 Low-Speed / Stuck / Idle ±5° Active Micro-Parallax 3D Voxel Fusion Gate:
                //   STRICTLY OFF during high-speed driving (`speedNorm >= 0.12` or active cruising throttle+flow) -> ZERO highway blur!
                let highSpeedVeto = (speedNorm >= 0.12) || (r2Norm >= 0.25 && flowMag >= 0.015)
                let lowSpeedOrIdle = isStationary || (speedNorm < 0.12) || isStuckRev || (l5PinSec >= 0.25)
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

                let vMps: Double
                let yawEff: Double
                if isStationary {
                    vMps = 0.0
                    if parallaxActiveNow {
                        let rawParallaxYaw = abs(flowYaw) >= 0.015 ? (flowYaw * Self.flowYawRadSScale) : (rxClamped * 0.55)
                        yawEff = max(-0.45, min(0.45, rawParallaxYaw))
                    } else {
                        yawEff = abs(flowYaw) >= 0.08 ? (flowYaw * Self.flowYawRadSScale) : 0.0
                    }
                    revHoldSec = l2Only ? (revHoldSec + dt) : 0.0
                } else {
                    let vMag = max(0.0, min(32.0, speedNorm * 48.0))
                    let isRev = l2Only && ((fDiv < -0.02) || (revHoldSec >= 0.45) || (prevVMps <= 0.5 && speedNorm < 0.12))
                    revHoldSec = l2Only ? (revHoldSec + dt) : 0.0
                    vMps = isRev ? (-0.45 * vMag) : vMag
                    yawEff = flowYaw * Self.flowYawRadSScale
                }
                let dvDrop = vMps - prevVMps
                prevVMps = vMps
                let dsM = vMps * dt
                let dpsiRad = yawEff * dt
                if speedNorm < 0.03 {
                    wallPinFrameCount += 1
                    cumulativeWallPinDriftM += abs(dsM)
                }

                // BEV V3.2 (`Cand G.1` `#1863/#1878`) Stall/Decel-Gated L5 Contact Memory (0 FP on standing starts & drawbridges!)
                let stuckRevEdge = isStuckRev && !prevIsStuckRev
                prevIsStuckRev = isStuckRev
                if r2Norm >= 0.30 && l2Norm < 0.10 && flowMag < 0.0055 && speedNorm < 0.12 {
                    l5PinSec += dt
                } else if flowMag >= 0.009 || speedNorm >= 0.15 || r2Norm < 0.08 {
                    l5PinSec = 0.0
                }
                let ciSafe = crashImpact.isFinite ? max(0.0, crashImpact) : 0.0
                let realAudioHit = (ciSafe >= 0.35) && ((speedNorm < 0.14 && l5PinSec >= 0.35) || (dvDrop <= -1.8))
                let l5Triggered = realAudioHit || stuckRevEdge || (l5PinSec >= 0.85)
                let l5StampLatOff = Float(max(-0.55, min(0.55, lxClamped * 0.45)))
                let l5DsM: Float
                if isStuckRev || l2Norm >= 0.25 {
                    l5DsM = Float(abs(dsM) > 1e-4 ? min(-0.02, -abs(dsM)) : -0.025)
                } else if l5PinSec > 0.15 {
                    l5DsM = 0.0
                } else {
                    l5DsM = Float(dsM)
                }
                let cmdArcIdx = max(0, min(6, Int((lxClamped * 3.0 + 3.0).rounded())))

                // P2 Predict existing Kalman tracks & upload ground-frame velocity `(vx, vy)` to GPU for Predictive DWA!
                let predCount = predictKalmanTracksForGPU(dsM: dsM, dpsiRad: dpsiRad, vMps: vMps, yawRadS: yawEff, dt: dt)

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

                // P1 Zero-copy minimap texture bind + `#1810 #3` CVMetalTexture lifetime guard!
                let mmTex = minimapVisible
                    ? bindMinimapTextures(pixelBuffer: pixelBuffer)
                    : (bgra: nil, yTex: nil, uvTex: nil, isFullRange: UInt32(1), keepAliveA: nil, keepAliveB: nil)
                let hasMinimap: UInt32 = (mmTex.bgra != nil || (mmTex.yTex != nil && mmTex.uvTex != nil)) ? 1 : 0
                let hasRGBTex: UInt32 = (mmTex.bgra != nil || mmTex.yTex != nil) ? 1 : 0
                let clampedArrowDeg = max(-45.0, min(45.0, arrowDetected ? arrowHeadingDeg : 0.0))
                let mmHeadingRad = Float(clampedArrowDeg * Double.pi / 180.0)
                let mmMpp720p = Float(max(0.28, min(0.48, 0.30 * (1.0 + 0.02 * min(22.0, abs(vMps))))))
                // Cand G.1 close-quarters building taper (`[3.2, 5.0] m/s` & yaw `[0.15, 0.32] rad/s` when `|v|>=1.5`)
                let speedTaper = max(0.0, min(1.0, 1.0 - max(0.0, abs(vMps) - 3.2) / 1.8))
                let turnTaper = (abs(vMps) >= 1.5) ? max(0.0, min(1.0, 1.0 - max(0.0, abs(yawEff) - 0.15) / 0.17)) : 1.0
                let mmBldgInjectScale = Float(speedTaper * turnTaper)
                // Red-Team #1801 #2: suppress minimap water injection under police siren hold (`1.5s`), wanted state, or dry inland!
                let suppressMMWater: UInt32 = (isWanted || nowTs < recentSirenFlashUntilTs || !hasMinimapWaterHint) ? 1 : 0
                // P1 Open-Bay Cutout Guard: clear minimap roof building prior within 1.6m of 0-star Pay 'n' Spray bay mouth!
                let bayGuardOn: UInt32 = (!isWanted && destInMinimap && destDistNorm.isFinite && destDistNorm <= 0.35) ? 1 : 0
                let bayAngle = max(-1.2, min(1.2, destBearing.isFinite ? destBearing : 0.0))
                let bayRangeM = max(2.0, min(7.5, destDistNorm * 20.0))
                let bayLatM = Float(sin(bayAngle) * bayRangeM)
                let bayFwdM = Float(cos(bayAngle) * bayRangeM)

                let prevIdx = pingIndex
                let curIdx = 1 - pingIndex
                guard let pVoxSt = voxStaticLogOddsBuf[prevIdx], let cVoxSt = voxStaticLogOddsBuf[curIdx],
                      let pVoxDy = voxDynLogOddsBuf[prevIdx], let cVoxDy = voxDynLogOddsBuf[curIdx],
                      let pContact = contactOccBuf[prevIdx], let cContact = contactOccBuf[curIdx],
                      let cStatic = staticLogOddsBuf[curIdx],
                      let pWater = waterLogOddsBuf[prevIdx], let cWater = waterLogOddsBuf[curIdx],
                      let cDyn = dynGridBuf[curIdx],
                      let pRoad = roadGridBuf[prevIdx], let cRoad = roadGridBuf[curIdx],
                      let cmdBuf = queue.makeCommandBuffer(),
                      let enc = cmdBuf.makeComputeCommandEncoder() else {
                    return latestFrame.snapshot
                }

                // Read previous-frame state on CPU before encoding so ALL GPU passes stay 100% cross-threadgroup race-free (`#1848`)!
                let prevStateSnap = stateBuf.contents().assumingMemoryBound(to: BEVState.self).pointee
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
                    dpsiRad: Float(dpsiRad),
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
                    parallaxBoost: parallaxActiveNow ? 0.35 : 0.0
                )

                // Pass 1a (BEV V3.3): 3D Warp + Log-Odds decay across 48x64x8 FP16 Dual-Res voxels + 2D water/road/L5-contact + zero scratch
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
                enc.dispatchThreads(MTLSize(width: Self.gridW, height: Self.gridH, depth: Self.zBins),
                                    threadsPerThreadgroup: MTLSize(width: 8, height: 8, depth: 4))

                // Pass 1b (Pillar #1): Zero-Copy GPU Minimap HD-Map Prior (48x48 near zone [-4..+8m), adaptive Day/Night/Red-Wanted!)
                if let bgra = mmTex.bgra {
                    enc.setComputePipelineState(psoMinimapBGRA)
                    enc.setTexture(bgra, index: 0)
                    enc.setBuffer(minimapPriorBuf, offset: 0, index: 0)
                    enc.setBuffer(statsU, offset: 0, index: 1)
                    enc.setBuffer(histBuf, offset: 0, index: 2)
                    enc.setBuffer(stateBuf, offset: 0, index: 3)
                    enc.setBytes(&uniforms, length: MemoryLayout<BEVUniforms>.stride, index: 4)
                    enc.dispatchThreads(MTLSize(width: Self.gridW, height: Self.gridHNear, depth: 1),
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
                    enc.dispatchThreads(MTLSize(width: Self.gridW, height: Self.gridHNear, depth: 1),
                                        threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1))
                }

                // Pass 2: CenterNet 3x3 NMS (64x36x2)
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

                // Pass 3 (FUSED 256x144, READ-ONLY stateBuf): SemSeg + semProb + OLS pitch + egoRoofHist + Water/Road + colLowestStaticRow
                enc.setComputePipelineState(psoSemProjectAll)
                enc.setBuffer(depStaged.0, offset: depStaged.1, index: 0)
                enc.setBuffer(semStaged.0, offset: semStaged.1, index: 1)
                enc.setBuffer(semClsBuf, offset: 0, index: 2)
                enc.setBuffer(semProbBuf, offset: 0, index: 3)
                enc.setBuffer(histBuf, offset: 0, index: 4)
                enc.setBuffer(stateBuf, offset: 0, index: 5)
                enc.setBuffer(instWaterU, offset: 0, index: 6)
                enc.setBuffer(instRoadU, offset: 0, index: 7)
                enc.setBytes(&uniforms, length: MemoryLayout<BEVUniforms>.stride, index: 8)
                enc.dispatchThreads(MTLSize(width: Self.semW, height: Self.semH, depth: 1),
                                    threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1))

                // Pass 4a (280 threads, READ-ONLY stateBuf): O(1) col ground baselines + CenterNet dyn boxes + projMeas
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
                enc.dispatchThreads(MTLSize(width: Self.semW + Self.maxDynBoxes, height: 1, depth: 1),
                                    threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))

                // Pass 4b (BEV V3.2 — 48x48x8 = 18,432 threads, ZERO ATOMICS!): 3D Voxel Back-Projection Gather!
                if let bgra = mmTex.bgra {
                    enc.setComputePipelineState(psoVoxelGatherBGRA)
                    enc.setTexture(bgra, index: 0)
                } else if let yT = mmTex.yTex {
                    enc.setComputePipelineState(psoVoxelGatherNV12)
                    enc.setTexture(yT, index: 0)
                } else {
                    enc.setComputePipelineState(psoVoxelGatherNoTex)
                }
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
                enc.dispatchThreads(MTLSize(width: Self.gridW, height: Self.gridH, depth: Self.zBins),
                                    threadsPerThreadgroup: MTLSize(width: 8, height: 8, depth: 4))

                // Pass 5 (BEV V3.3): Vertical 3D Slice Collapse + P3 OLS Pitch + Tall-Roof vMin + Low-Curb + Far Stats + Compact 64x48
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
                enc.setBuffer(compactGridBuf, offset: 0, index: 11)
                enc.setBuffer(statsU, offset: 0, index: 12)
                enc.setBuffer(histBuf, offset: 0, index: 13)
                enc.setBuffer(stateBuf, offset: 0, index: 14)
                enc.setBuffer(minimapPriorBuf, offset: 0, index: 15)
                enc.setBytes(&uniforms, length: MemoryLayout<BEVUniforms>.stride, index: 16)
                enc.setBuffer(voxelZMaskBuf, offset: 0, index: 17)
                enc.dispatchThreads(MTLSize(width: Self.gridW, height: Self.gridH, depth: 1),
                                    threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1))

                // Pass 6: 7-Forward + 3-Reverse Vision-Only Predictive DWA Collision Clearance + Corridor Occ (10 threads)
                enc.setComputePipelineState(psoDWAArcs)
                enc.setBuffer(cStatic, offset: 0, index: 0)
                enc.setBuffer(cWater, offset: 0, index: 1)
                enc.setBuffer(cDyn, offset: 0, index: 2)
                enc.setBuffer(predTrackBuf, offset: 0, index: 3)
                enc.setBuffer(dwaOutBuf, offset: 0, index: 4)
                enc.setBytes(&uniforms, length: MemoryLayout<BEVUniforms>.stride, index: 5)
                enc.dispatchThreads(MTLSize(width: 10, height: 1, depth: 1),
                                    threadsPerThreadgroup: MTLSize(width: 10, height: 1, depth: 1))

                enc.endEncoding()
                // Red-Team #1810 #3: Keep CVMetalTexture handles strictly alive until GPU execution finishes!
                withExtendedLifetime((mmTex.keepAliveA, mmTex.keepAliveB)) {
                    cmdBuf.commit()
                    cmdBuf.waitUntilCompleted()
                }

                gpuFrameCounter &+= 1
                if (gpuFrameCounter & 63) == 0, let cache = textureCache {
                    CVMetalTextureCacheFlush(cache, 0)
                }

                pingIndex = curIdx
                // P2 Kalman measurement update with Curved-Arc Unicycle TTC (< 0.015 ms CPU for <= 12 tracks!)
                let (activeTracks, minTtcSec) = updateKalmanTracksFromGPU(dt: dt, vMps: vMps, yawRadS: yawEff)

                let wallMs = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0
                let kernelMs = (cmdBuf.gpuEndTime > cmdBuf.gpuStartTime)
                    ? (cmdBuf.gpuEndTime - cmdBuf.gpuStartTime) * 1000.0
                    : wallMs
                lastKernelGpuMs = kernelMs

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
                        // Reflect real multi-frame corroboration gain bounded in [0, 1]
                        voxelConfGainNow = min(1.0, max(highDelta, meanDelta * 1.5))
                    }
                } else {
                    voxelConfGainNow = 0.0
                }
                // Red-Team #1801 #2: hold siren-flash water suppression for 1.5s whenever >= 24 police flash cells appear!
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
                // Red-Team #1879 Caveat #1 + #1904 Catch #2/#3 Corroborated AEB Flag:
                //   post-speckle-filter cmd clearance <= 2.40m OR curved TTC <= 1.20s with <= 5.50m corridor occ!
                let corroboratedAebFlag = (cmdArcClearM <= 2.40) || (minTtcSec <= 1.20 && dwaRaw.cmdCorridorOcc > 0)
                let dwaHorizonM = max(5.5, min(13.5, abs(vMps) * 0.85))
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
                let finalState = stateBuf.contents().assumingMemoryBound(to: BEVState.self).pointee
                let resolvedPitchDeg = max(-70.0, min(25.0, Double(finalState.pitchRad) * 180.0 / Double.pi))
                let cleanCamPitchEst = camPitchEstDeg.isFinite ? max(-70.0, min(25.0, camPitchEstDeg)) : resolvedPitchDeg
                let cleanTopdownProb = topdownProb.isFinite ? max(0.0, min(1.0, topdownProb)) : 0.0
                let topDownActiveNow = (resolvedPitchDeg <= -25.0) || (cleanTopdownProb >= 0.55)

                let snap = V3BEV25cmSnapshot(
                    frontStaticMax: frontStaticMax,
                    leftClearM: leftClearM,
                    rightClearM: rightClearM,
                    bestFwdArcIdx: bestFwdIdx,
                    bestFwdClearM: fwdClear[bestFwdIdx],
                    bestRevDir: bestRevDir,
                    bestRevClearM: revClear[bestRevIdx],
                    staticCells: staticCells,
                    dynCells: dynCells,
                    roadCells: roadCells,
                    waterCells: waterCells,
                    bevGpuMs: wallMs,
                    wallPinZeroMotion: isStationary,
                    vHorPx: Double(finalState.vHor),
                    kScale: Double(finalState.kScale),
                    fwdArcClearM: fwdClear,
                    revArcClearM: revClear,
                    bevVersion: 3,
                    minTtcSec: minTtcSec,
                    tracks: activeTracks,
                    pitchDeg: resolvedPitchDeg,
                    minimapPriorActive: (hasMinimap != 0 && (mmRoadCells > 0 || mmBldgCells > 0)),
                    minimapRoadCells: mmRoadCells,
                    minimapBldgCells: mmBldgCells,
                    predDwaBlockedArcs: predBlockedCnt,
                    modelDepthVersion: modelDepthVersion,
                    bevSubVersion: "3.3-3dvoxel-16m",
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
                    voxelConfidenceGain: voxelConfGainNow
                )

                let cBase = compactGridBuf.contents().assumingMemoryBound(to: UInt8.self)
                let compactCopy = Array(UnsafeBufferPointer(start: cBase, count: Self.gridCells))
                let zBase = voxelZMaskBuf.contents().assumingMemoryBound(to: UInt8.self)
                let zMaskCopy = Array(UnsafeBufferPointer(start: zBase, count: Self.gridCells))
                latestFrame = V3BEV25cmGridFrame(
                    snapshot: snap,
                    compactCells64x48: compactCopy,
                    voxelZMask64x48: zMaskCopy,
                    timestampSec: nowTs
                )
                return snap
            }
        }
    }

    // MARK: - Upgraded BEV V3.3 Crisp Dual-Res 16m Radar CGImage & PNG Renderer (`8m | 16m` Seam + Low-Curb + Overhead + L5 + Tracks)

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

        // Subtle tint on Far [8..16m] zone (`rows 0..15`) to distinguish 50cm horizon from 25cm near zone
        let cellW = CGFloat(size) / CGFloat(gridW)
        let cellH = CGFloat(size) / CGFloat(gridH)
        let seamY = CGFloat(gridHFar) * cellH
        ctx.setFillColor(red: 0.055, green: 0.078, blue: 0.125, alpha: 0.45)
        ctx.fill(CGRect(x: 0, y: 0, width: CGFloat(size), height: seamY))

        let cells = frame.compactCells64x48
        for r in 0..<gridH {
            let y = CGFloat(r) * cellH
            let rowBase = r * gridW
            for c in 0..<gridW {
                let enc = cells[rowBase + c]
                if enc == 0 { continue }
                let x = CGFloat(c) * cellW
                if enc < 50 {
                    let t = CGFloat(enc) / 49.0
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
                    // P1 Minimap Building Footprint Prior (subtle indigo/slate HD-map contour)
                    let t = CGFloat(enc - 200) / 19.0
                    ctx.setFillColor(red: 0.36, green: 0.34, blue: 0.72, alpha: 0.25 + 0.35 * t)
                } else if enc < 230 {
                    // BEV V3.3 Coherent Low-Curb / Planter Sub-Bin (`bin 0 [0.15..0.35m)`: crisp teal-cyan!)
                    let t = CGFloat(enc - 220) / 9.0
                    ctx.setFillColor(red: 0.10, green: 0.84, blue: 0.78, alpha: 0.42 + 0.45 * t)
                } else if enc < 245 {
                    // BEV V3.2/V3.3 3D Overhead Pass-Through (`bins 6..7 >= 2.10m`: sky-blue bridges/garage ceilings/palms!)
                    let t = CGFloat(enc - 230) / 14.0
                    ctx.setFillColor(red: 0.24, green: 0.78, blue: 1.00, alpha: 0.28 + 0.42 * t)
                } else {
                    // BEV V3.2/V3.3 L5 Contact Memory Bumper Lock (vivid magenta, strictly outside Vision DWA!)
                    let t = CGFloat(enc - 245) / 10.0
                    ctx.setFillColor(red: 0.98, green: 0.18, blue: 0.85, alpha: 0.55 + 0.42 * t)
                }
                ctx.fill(CGRect(x: x, y: y, width: cellW + 0.35, height: cellH + 0.35))
            }
        }

        func toPx(latM: Double, fwdM: Double) -> CGPoint {
            let px = ((latM + latHalfM) / (2.0 * latHalfM)) * Double(size)
            let rowF: Double
            if fwdM >= fwdSplitM {
                rowF = (fwdMaxM - fwdM) / cellFarM
            } else {
                rowF = Double(gridHFar) + (fwdSplitM - fwdM) / cellM
            }
            let py = (rowF / Double(gridH)) * Double(size)
            return CGPoint(x: px, y: py)
        }

        // Subtle 2m near + 4m far gridlines
        ctx.setStrokeColor(red: 1.0, green: 1.0, blue: 1.0, alpha: 0.08)
        ctx.setLineWidth(0.75)
        for m in [-4.0, -2.0, 0.0, 2.0, 4.0, 6.0, 12.0] {
            let p0 = toPx(latM: -latHalfM, fwdM: m)
            let p1 = toPx(latM: latHalfM, fwdM: m)
            ctx.move(to: p0); ctx.addLine(to: p1)
        }
        for m in stride(from: -4.0, through: 4.0, by: 2.0) {
            let q0 = toPx(latM: m, fwdM: fwdMinM)
            let q1 = toPx(latM: m, fwdM: fwdMaxM)
            ctx.move(to: q0); ctx.addLine(to: q1)
        }
        ctx.strokePath()

        // Crisp dashed horizontal 8m dual-resolution seam line (`25cm near | 50cm far`)
        ctx.saveGState()
        ctx.setStrokeColor(red: 0.18, green: 0.88, blue: 1.0, alpha: 0.36)
        ctx.setLineWidth(1.0)
        ctx.setLineDash(phase: 0, lengths: [4.0, 3.0])
        ctx.move(to: CGPoint(x: 0, y: seamY))
        ctx.addLine(to: CGPoint(x: CGFloat(size), y: seamY))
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
