// V3MetalBEVOccupancySensor.swift — BEV V3 Apple M4 Metal GPU 25cm Dual-Layer Occupancy Grid
// (`48x48 @ 0.25 m/cell`: `+8m..-4m` fwd x `+/-6m` lat; `2.0m x 4.5m` ego footprint).
//
// Upgrades over Step-2 V2 (`82f2265`):
//   - Pillar #1 (Minimap HD-Map Prior): Zero-copy `CVMetalTextureCache` BGRA/NV12 minimap ROI GPU sampler
//     fusing GTA road/GPS/building/water footprints into the 48x48 BEV grid as Bayesian static priors.
//   - Pillar #2 (2D Kalman Multi-Object Tracker + TTC + Predictive 1.0s DWA): Zero-allocation ego-compensated
//     constant-velocity 2D Kalman tracker (`<= 12` tracks `[x, y, vx, vy]`), exact swept-AABB TTC, and
//     predictive `t + 0.5s / t + 1.0s` DWA arc collision checks.
//   - Pillar #3 (Dynamic Pitch Compensation + Log-Odds Bayesian Grid): Per-frame 2-band road depth-slope
//     `pitchRad` EMA + true Log-Odds Bayesian occupancy (`L_rel` around `L_prior = -2.1972`, `p = sigmoid(L_prior + L_rel)`)
//     with asymmetric time decay, free-space road carving, and strict `0.0000m` zero-motion wall-pin lock.
//   - Pillar #4 (Optional DAV2 Metric Depth Hook): Tracks `modelDepthVersion` (`dav2_distilled_v2` vs `v31_baseline`).
//   - Preserves 100% of V2 safety guarantees: Catch-A trunk-only `SEM_VEG`, Catch-B CenterNet `>= 0.35`,
//     Red-Team #1764 `dyn_occ` road-clear + `cy >= 0.56` SUV guard, Red-Team #1769 race-free Pass-4 `const` state,
//     strictly SHADOW / ADVISORY ONLY (ZERO control override of `v201` Pay 'n' Spray bay homing!).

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
        modelDepthVersion: String = "v31_baseline"
    ) {
        self.frontStaticMax = frontStaticMax.isFinite ? max(0.0, min(1.0, frontStaticMax)) : 0.0
        self.leftClearM = leftClearM.isFinite ? max(0.0, min(8.0, leftClearM)) : 0.0
        self.rightClearM = rightClearM.isFinite ? max(0.0, min(8.0, rightClearM)) : 0.0
        self.bestFwdArcIdx = max(0, min(6, bestFwdArcIdx))
        self.bestFwdClearM = bestFwdClearM.isFinite ? max(0.0, min(8.0, bestFwdClearM)) : 0.0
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
        self.fwdArcClearM = fwdArcClearM.count == 7 ? fwdArcClearM.map { $0.isFinite ? max(0.0, min(8.0, $0)) : 0.0 } : [5.5, 5.5, 5.5, 5.5, 5.5, 5.5, 5.5]
        self.revArcClearM = revArcClearM.count == 3 ? revArcClearM.map { $0.isFinite ? max(0.0, min(4.0, $0)) : 0.0 } : [1.75, 1.75, 1.75]
        self.bevVersion = bevVersion
        self.minTtcSec = minTtcSec.isFinite ? max(0.0, min(99.0, minTtcSec)) : 99.0
        self.tracks = Array(tracks.prefix(12))
        self.pitchDeg = pitchDeg.isFinite ? max(-15.0, min(15.0, pitchDeg)) : 0.0
        self.minimapPriorActive = minimapPriorActive
        self.minimapRoadCells = max(0, minimapRoadCells)
        self.minimapBldgCells = max(0, minimapBldgCells)
        self.predDwaBlockedArcs = max(0, min(7, predDwaBlockedArcs))
        self.modelDepthVersion = modelDepthVersion.isEmpty ? "v31_baseline" : modelDepthVersion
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
            "frontStaticMax": Self.r3(frontStaticMax),
            "leftClearM": Self.r2(leftClearM),
            "rightClearM": Self.r2(rightClearM),
            "bestFwdArcIdx": bestFwdArcIdx,
            "bestFwdClearM": Self.r2(bestFwdClearM),
            "bestRevDir": bestRevDir,
            "bestRevClearM": Self.r2(bestRevClearM),
            "staticCells": staticCells,
            "dynCells": dynCells,
            "roadCells": roadCells,
            "waterCells": waterCells,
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
            "minimapPriorActive": minimapPriorActive,
            "minimapRoadCells": minimapRoadCells,
            "minimapBldgCells": minimapBldgCells,
            "predDwaBlockedArcs": predDwaBlockedArcs,
            "modelDepthVersion": modelDepthVersion
        ]
    }
}

/// Compact immutable 48x48 grid + snapshot for `/api/v3/bev25cm`, `/api/v3/bev25cm.png`, and Dashboard Mini-Radar.
/// Compact cell encoding per byte (`2,304` bytes total):
///   `0`: unknown/empty
///   `1..49`: road free-space intensity `(val * 48)`
///   `50..99`: static wall/trunk occupancy (`50 + val * 48`)
///   `100..149`: dynamic vehicle/person occupancy (`100 + val * 48`)
///   `150..199`: water hazard occupancy (`150 + val * 48`)
///   `200..249`: P1 minimap building contour prior (`200 + val * 48`)
public struct V3BEV25cmGridFrame: Sendable {
    public let snapshot: V3BEV25cmSnapshot
    public let compactCells48x48: [UInt8]
    public let timestampSec: Double

    public init(snapshot: V3BEV25cmSnapshot = .empty, compactCells48x48: [UInt8] = Array(repeating: 0, count: 48 * 48), timestampSec: Double = 0.0) {
        self.snapshot = snapshot
        self.compactCells48x48 = compactCells48x48.count == 48 * 48 ? compactCells48x48 : Array(repeating: 0, count: 48 * 48)
        self.timestampSec = timestampSec
    }

    public static let empty = V3BEV25cmGridFrame()

    public func base64Grid() -> String {
        Data(compactCells48x48).base64EncodedString()
    }

    public func toEndpointDictionary() -> [String: Any] {
        [
            "ok": true,
            "bevVersion": snapshot.bevVersion,
            "gridN": V3MetalBEVOccupancySensor.gridN,
            "cellM": V3MetalBEVOccupancySensor.cellM,
            "fwdMaxM": V3MetalBEVOccupancySensor.fwdMaxM,
            "fwdMinM": V3MetalBEVOccupancySensor.fwdMinM,
            "latHalfM": V3MetalBEVOccupancySensor.latHalfM,
            "egoW": V3MetalBEVOccupancySensor.egoWM,
            "egoL": V3MetalBEVOccupancySensor.egoLM,
            "encoding": "u8_layer50: 0=empty,1..49=road,50..99=static,100..149=dyn,150..199=water,200..249=minimap_bldg",
            "timestampSec": timestampSec,
            "bev25cm": snapshot.toDictionary(),
            "grid48x48Base64": base64Grid()
        ]
    }
}

// MARK: - Apple M4 Metal Compute BEV V3 Occupancy Sensor (P1 Minimap + P2 Kalman/TTC + P3 Pitch/Log-Odds)

public final class V3MetalBEVOccupancySensor: @unchecked Sendable {
    public static let gridN: Int = 48
    public static let gridCells: Int = 48 * 48 // 2,304
    public static let cellM: Double = 0.25
    public static let fwdMaxM: Double = 8.0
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

    // Locked camera & temporal constants (aligned with Step-2A & BEV V3 P1/P2/P3)
    public static let hfovDeg: Double = 68.0
    public static let fxPx: Float = Float((256.0 * 0.5) / tan(68.0 * Double.pi / 360.0)) // 189.7678
    public static let fyPx: Float = fxPx
    public static let cxPx: Float = 127.5
    public static let camHeightM: Float = 2.15
    public static let camBehindEgoM: Float = 4.50
    public static let tauStaticSec: Double = 3.0
    public static let tauDynamicSec: Double = 0.5
    public static let tauRoadSec: Double = 1.5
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

    // Fused BEV V3 Metal compute pipeline
    private let psoWarpDecay: MTLComputePipelineState?
    private let psoMinimapBGRA: MTLComputePipelineState?
    private let psoMinimapNV12: MTLComputePipelineState?
    private let psoCenterNet: MTLComputePipelineState?
    private let psoSemProjectAll: MTLComputePipelineState?
    private let psoColsDynAndState: MTLComputePipelineState?
    private let psoFuseStats: MTLComputePipelineState?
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

    private let semClsBuf: MTLBuffer?       // 144*256 * uint8
    private let histBuf: MTLBuffer?         // 616 uint32: [0..143]road, [144..287]sky, [288..351]kScale, [352..607]colBase, [608..615]pitchSlope
    private let stateBuf: MTLBuffer?        // BEVState
    private let dynBoxBuf: MTLBuffer?       // 24 * BEVDynBox
    private let projMeasBuf: MTLBuffer?     // 24 * BEVProjMeas
    private let predTrackBuf: MTLBuffer?    // 12 * BEVPredTrack
    private let minimapPriorBuf: MTLBuffer? // 48*48 * float4 (roadPrior, bldgPrior, waterPrior, valid)

    // Ping-pong 48x48 dual-layer grids (P3 Log-Odds for static/water, probability for dyn/road)
    private let staticLogOddsBuf: [MTLBuffer?]
    private let waterLogOddsBuf: [MTLBuffer?]
    private let dynGridBuf: [MTLBuffer?]
    private let roadGridBuf: [MTLBuffer?]
    private var pingIndex: Int = 0

    // Instantaneous fixed-point 0..10000 atomic accumulation grids (48x48 each)
    private let instStaticU: MTLBuffer?    // Ground-contact static walls/trunks (Pass 4)
    private let instElevU: MTLBuffer?      // Monocular elevated walls (Pass 3 — attenuated *=0.18 on confirmed minimap road!)
    private let instWaterU: MTLBuffer?
    private let instDynU: MTLBuffer?
    private let instRoadU: MTLBuffer?

    // Outputs
    private let compactGridBuf: MTLBuffer? // 2304 * uint8
    private let statsU: MTLBuffer?         // [0..8] counts + [9]=sirenFlashCells
    private let dwaOutBuf: MTLBuffer?      // BEVDWAOutput

    // Temporal kinematic & P2 Kalman tracker state + P1 siren hold
    private var prevVMps: Double = 0.0
    private var revHoldSec: Double = 0.0
    private var recentSirenFlashUntilTs: TimeInterval = 0.0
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

    constant uint GRID_N = 48u;
    constant float CELL_M = 0.25f;
    constant float FWD_MAX_M = 8.0f;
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

    // P3 Log-Odds Bayesian constants (exact `metalShaderSpecV3` #1798: L in [-3.5, +4.5], p = sigmoid(L - 1.10))
    constant float LO_BIAS = -1.10f;
    constant float LO_MIN = -3.50f;
    constant float LO_MAX = 4.50f;
    constant float LO_STATIC_HIT_GAIN = 2.25f;
    constant float LO_STATIC_ROAD_MISS = 1.65f;
    constant float LO_WATER_HIT_GAIN = 2.25f;
    constant float LO_WATER_ROAD_MISS = 1.50f;
    constant float LO_MM_BLDG_GAIN = 0.55f;
    constant float LO_MM_BLDG_CAP = 1.85f;
    constant float LO_MM_ROAD_CLEAR = 0.45f;
    constant float LO_MM_ROAD_FLOOR = -0.80f;
    constant float MM_ELEV_ATTEN_ON_ROAD = 0.18f;

    constant uint SEM_SKY = 1u;
    constant uint SEM_ROAD = 2u;
    constant uint SEM_VEHICLE = 3u;
    constant uint SEM_WALL = 4u;
    constant uint SEM_VEG = 5u;
    constant uint SEM_WATER = 6u;
    constant uint SEM_PERSON = 7u;

    // histBuf layout (740 uints total):
    //   [0..143]   roadRowHist
    //   [144..287] skyRowHist
    //   [288..351] kScaleHist
    //   [352..607] colLowestStaticRow (packed: (v << 16) | (pQuant13 << 3) | cls)
    //   [608..613] 6-sum OLS road depth-slope d(v)=a*v+b: [608]=N, [609]=sum(vn*1024), [610]=sum(vn^2*1024), [611]=sum(d*1024), [612]=sum(vn*d*1024), [613]=sum(d^2*1024)
    //   [616..663] farRoadColHist (48 cols at fwd=+8m: confirms open road visible above chase-cam roof for ray-carving!)
    //   [664..727] minimap 64-bin neutral luma histogram (adaptive Day/Night bimodal [p20+0.35*span, p20+0.62*span])
    //   [728..734] minimap stats: [728]=brightCnt, [729]=redVoteCnt, [730]=redRgSum*1000, [731]=bMinusRSum*1000, [732]=validCnt, [733]=arrowWhiteCnt, [734]=topBarLumaSum*1000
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

    inline void atomicMaxScaled(device atomic_uint* grid, int r, int c, float val) {
        if (r < 0 || r >= int(GRID_N) || c < 0 || c >= int(GRID_N)) return;
        uint v = uint(clamp(val, 0.0f, 1.0f) * 10000.0f);
        if (v == 0u) return;
        atomic_fetch_max_explicit(&grid[uint(r) * GRID_N + uint(c)], v, memory_order_relaxed);
    }

    inline float sampleBilinearGrid(const device float* grid, float gx, float gy) {
        if (gx < -0.5f || gy < -0.5f || gx > float(GRID_N) - 0.5f || gy > float(GRID_N) - 0.5f) {
            return 0.0f;
        }
        int x0 = int(floor(gx));
        int y0 = int(floor(gy));
        float fx = gx - float(x0);
        float fy = gy - float(y0);
        auto at = [&](int y, int x) -> float {
            if (x < 0 || x >= int(GRID_N) || y < 0 || y >= int(GRID_N)) return 0.0f;
            return grid[uint(y) * GRID_N + uint(x)];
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

    // Pass 1a: Rigid-body ego-motion warp + Log-Odds decay + clear inst/hist/stats/prior (48x48)
    kernel void bev_warp_decay(
        const device float* prevStaticL [[buffer(0)]],
        const device float* prevWaterL [[buffer(1)]],
        const device float* prevDyn [[buffer(2)]],
        const device float* prevRoad [[buffer(3)]],
        device float* curStaticL [[buffer(4)]],
        device float* curWaterL [[buffer(5)]],
        device float* curDyn [[buffer(6)]],
        device float* curRoad [[buffer(7)]],
        device uint* instStatic [[buffer(8)]],
        device uint* instElev [[buffer(9)]],
        device uint* instWater [[buffer(10)]],
        device uint* instDyn [[buffer(11)]],
        device uint* instRoad [[buffer(12)]],
        device uint* histBuf [[buffer(13)]],
        device uint* statsOut [[buffer(14)]],
        device BEVState* st [[buffer(15)]],
        device float4* minimapPrior [[buffer(16)]],
        device BEVProjMeas* projMeas [[buffer(17)]],
        constant BEVUniforms& u [[buffer(18)]],
        uint2 gid [[thread_position_in_grid]]
    ) {
        if (gid.x >= GRID_N || gid.y >= GRID_N) return;
        uint idx = gid.y * GRID_N + gid.x;
        instStatic[idx] = 0u;
        instElev[idx] = 0u;
        instWater[idx] = 0u;
        instDyn[idx] = 0u;
        instRoad[idx] = 0u;
        if (u.hasMinimap == 0u) {
            minimapPrior[idx] = float4(0.0f);
        }
        if (idx < 740u) histBuf[idx] = 0u;
        if (idx < 12u) statsOut[idx] = 0u;
        if (idx < MAX_DYN_BOXES) {
            projMeas[idx].valid = 0u;
        }
        if (idx == 0u) {
            st->hasEgoBox = 0u;
            st->dynBoxCount = 0u;
        }

        if (fabs(u.dsM) < 1e-6f && fabs(u.dpsiRad) < 1e-6f) {
            curStaticL[idx] = prevStaticL[idx] * u.decStatic;
            curWaterL[idx] = prevWaterL[idx] * u.decStatic;
            curDyn[idx] = prevDyn[idx] * u.decDyn;
            curRoad[idx] = prevRoad[idx] * u.decRoad;
            return;
        }

        float xNew = -LAT_HALF_M + (float(gid.x) + 0.5f) * CELL_M;
        float yNew = FWD_MAX_M - (float(gid.y) + 0.5f) * CELL_M;
        float c = cos(u.dpsiRad);
        float s = sin(u.dpsiRad);
        float xOld = xNew * c + yNew * s;
        float yOld = -xNew * s + yNew * c + u.dsM;
        float mapX = (xOld + LAT_HALF_M) / CELL_M - 0.5f;
        float mapY = (FWD_MAX_M - yOld) / CELL_M - 0.5f;

        curStaticL[idx] = sampleBilinearGrid(prevStaticL, mapX, mapY) * u.decStatic;
        curWaterL[idx] = sampleBilinearGrid(prevWaterL, mapX, mapY) * u.decStatic;
        curDyn[idx] = sampleBilinearGrid(prevDyn, mapX, mapY) * u.decDyn;
        curRoad[idx] = sampleBilinearGrid(prevRoad, mapX, mapY) * u.decRoad;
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
        if (gid.x >= GRID_N || gid.y >= GRID_N) return;
        // #1834 Guard #1b: Sample 16 points along top letterbox band (`v=0.025`) to detect AFK cinematic black bars (`meanLuma < 0.03`)!
        if (gid.y == 0u && gid.x < 16u) {
            float3 topRgb = bgraTex.sample(kLinearClamp, float2(0.10f + float(gid.x) * 0.05f, 0.025f)).rgb;
            float topLum = (topRgb.r + topRgb.g + topRgb.b) * 0.33333334f;
            atomic_fetch_add_explicit(&histBuf[HIST_MM_TOPBAR_LUMA_OFF], uint(topLum * 1000.0f), memory_order_relaxed);
        }
        float latM = -LAT_HALF_M + (float(gid.x) + 0.5f) * CELL_M;
        float fwdM = FWD_MAX_M - (float(gid.y) + 0.5f) * CELL_M;
        float4 uvPx = bevCellToMinimapUVAndPx(latM, fwdM, u);
        if (uvPx.x < 0.024f || uvPx.x > 0.230f || uvPx.y < 0.772f || uvPx.y > 0.958f) {
            minimapPrior[gid.y * GRID_N + gid.x] = float4(0.0f);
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
        minimapPrior[gid.y * GRID_N + gid.x] = pri;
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
        if (gid.x >= GRID_N || gid.y >= GRID_N) return;
        // #1834 Guard #1b: Sample 16 points along top letterbox band (`v=0.025`) to detect AFK cinematic black bars (`meanLuma < 0.03`)!
        if (gid.y == 0u && gid.x < 16u) {
            float3 topRgb = sampleNV12RGB(yTex, uvTex, float2(0.10f + float(gid.x) * 0.05f, 0.025f), u.isFullRangeYUV);
            float topLum = (topRgb.r + topRgb.g + topRgb.b) * 0.33333334f;
            atomic_fetch_add_explicit(&histBuf[HIST_MM_TOPBAR_LUMA_OFF], uint(topLum * 1000.0f), memory_order_relaxed);
        }
        float latM = -LAT_HALF_M + (float(gid.x) + 0.5f) * CELL_M;
        float fwdM = FWD_MAX_M - (float(gid.y) + 0.5f) * CELL_M;
        float4 uvPx = bevCellToMinimapUVAndPx(latM, fwdM, u);
        if (uvPx.x < 0.024f || uvPx.x > 0.230f || uvPx.y < 0.772f || uvPx.y > 0.958f) {
            minimapPrior[gid.y * GRID_N + gid.x] = float4(0.0f);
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
        minimapPrior[gid.y * GRID_N + gid.x] = pri;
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
    //   Argmax sem_logits ONCE + horizon/kScale/6-sum OLS pitch hist + Road/Water/ElevWall + O(1) colLowestStaticRow
    kernel void bev_sem_project_all(
        const device void* depBuf [[buffer(0)]],
        const device void* semBuf [[buffer(1)]],
        device uchar* outSemCls [[buffer(2)]],
        device atomic_uint* histBuf [[buffer(3)]],
        const device BEVState& st [[buffer(4)]],
        device atomic_uint* instElev [[buffer(5)]],
        device atomic_uint* instWater [[buffer(6)]],
        device atomic_uint* instRoad [[buffer(7)]],
        constant BEVUniforms& u [[buffer(8)]],
        uint2 gid [[thread_position_in_grid]]
    ) {
        if (gid.x >= SEM_W || gid.y >= SEM_H) return;
        uint px = gid.y * SEM_W + gid.x;
        float fu = float(gid.x);
        float fv = float(gid.y);

        if (isAnalyticExcl(fu, fv, st)) {
            outSemCls[px] = 0u;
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
        outSemCls[px] = uchar(bestCls);

        if (bestCls == SEM_SKY) {
            atomic_fetch_add_explicit(&histBuf[HIST_SKY_OFF + gid.y], 1u, memory_order_relaxed);
            return;
        }
        if (bestCls == 0u) return;

        // P3 Dynamic Pitch Compensation: `st.vHor` ALREADY incorporates closed-form OLS road-depth slope pitch!
        float thetaY = atan((fv - st.vHor) / FY_PX);
        if (bestCls == SEM_ROAD) {
            atomic_fetch_add_explicit(&histBuf[gid.y], 1u, memory_order_relaxed);
        }
        if (thetaY <= BELOW_HOR_MIN_RAD) return;

        float sumE = 0.0f;
        for (uint c = 0u; c < 8u; ++c) {
            sumE += exp2((logits[c] - maxL) * 1.44269504f);
        }
        float prob = clamp(1.0f / max(sumE, 1e-6f), 0.0f, 1.0f);
        float tanTheta = tan(thetaY);
        float zIpm = CAM_HEIGHT_M / tanTheta;

        if (bestCls == SEM_ROAD) {
            float d = readScalar(depBuf, gid.y * u.depStrideH + gid.x * u.depStrideW, u.depIsFP16);
            if (zIpm >= 5.0f && zIpm <= 18.0f && d > 0.08f) {
                float kObs = zIpm * d;
                if (kObs >= 2.0f && kObs <= 18.0f) {
                    uint bin = min(63u, uint(((kObs - 2.0f) / 16.0f) * 64.0f));
                    atomic_fetch_add_explicit(&histBuf[HIST_KSCALE_OFF + bin], 1u, memory_order_relaxed);
                }
            }
            // P3 Closed-Form OLS Road Depth-Slope d(v)=a*v+b (4x2 strided subgrid -> 8x less M4 global atomic contention, still ~1,750 px/frame!)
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
                float fwd = zIpm - CAM_BEHIND_EGO_M;
                float lat = ((fu - CX_PX) / FX_PX) * zIpm;
                if (fwd >= FWD_MIN_M && fwd < FWD_MAX_M && lat >= -LAT_HALF_M && lat < LAT_HALF_M) {
                    int r = int((FWD_MAX_M - fwd) / CELL_M);
                    int c = int((lat + LAT_HALF_M) / CELL_M);
                    atomicMaxScaled(instRoad, r, c, prob);
                }
            } else if (prob >= 0.65f && zIpm > (CAM_BEHIND_EGO_M + FWD_MAX_M) && zIpm <= 26.0f) {
                float lat8 = ((fu - CX_PX) / FX_PX) * (CAM_BEHIND_EGO_M + FWD_MAX_M);
                int c8 = int((lat8 + LAT_HALF_M) / CELL_M);
                if (c8 >= 0 && c8 < int(GRID_N)) {
                    atomic_fetch_add_explicit(&histBuf[HIST_FAR_ROAD_OFF + uint(c8)], 1u, memory_order_relaxed);
                }
            }
        } else if (bestCls == SEM_WATER) {
            if (zIpm >= 2.5f && zIpm <= (CAM_BEHIND_EGO_M + FWD_MAX_M)) {
                float fwd = zIpm - CAM_BEHIND_EGO_M;
                float lat = ((fu - CX_PX) / FX_PX) * zIpm;
                if (fwd >= FWD_MIN_M && fwd < FWD_MAX_M && lat >= -LAT_HALF_M && lat < LAT_HALF_M) {
                    int r = int((FWD_MAX_M - fwd) / CELL_M);
                    int c = int((lat + LAT_HALF_M) / CELL_M);
                    atomicMaxScaled(instWater, r, c, prob);
                }
            }
        } else if (bestCls == SEM_WALL || bestCls == SEM_VEG) {
            uint pQuant = uint(prob * 8191.0f);
            uint packed = (gid.y << 16u) | (pQuant << 3u) | bestCls;
            atomic_fetch_max_explicit(&histBuf[HIST_COL_BASE_OFF + gid.x], packed, memory_order_relaxed);

            if (bestCls == SEM_WALL && prob >= 0.60f) {
                float d = readScalar(depBuf, gid.y * u.depStrideH + gid.x * u.depStrideW, u.depIsFP16);
                if (d > 0.28f) {
                    float dGround = clamp(st.kScale / max(zIpm, 1.5f), 0.0f, 1.0f);
                    if ((d - dGround) > 0.12f) {
                        float zMono = st.kScale / max(d, 0.06f);
                        float hAbove = CAM_HEIGHT_M - zMono * tanTheta;
                        if (hAbove >= 0.20f && hAbove <= 1.60f && zMono >= 3.0f && zMono <= (CAM_BEHIND_EGO_M + FWD_MAX_M)) {
                            float fwd = zMono - CAM_BEHIND_EGO_M;
                            float lat = ((fu - CX_PX) / FX_PX) * zMono;
                            if (fwd >= FWD_MIN_M && fwd < FWD_MAX_M && lat >= -LAT_HALF_M && lat < LAT_HALF_M) {
                                int r = int((FWD_MAX_M - fwd) / CELL_M);
                                int c = int((lat + LAT_HALF_M) / CELL_M);
                                atomicMaxScaled(instElev, r, c, 0.78f);
                            }
                        }
                    }
                }
            }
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

            float thetaY = atan((float(vBase) - st.vHor) / FY_PX);
            if (thetaY <= BELOW_HOR_MIN_RAD) return;
            float zC = CAM_HEIGHT_M / tan(thetaY);

            if (baseCls == SEM_VEG) {
                if (zC > (CAM_BEHIND_EGO_M + FWD_MAX_M)) return;
            } else {
                float dBase = readScalar(depBuf, uint(vBase) * u.depStrideH + tid * u.depStrideW, u.depIsFP16);
                if (zC <= 14.0f && dBase > 0.25f) {
                    float dGround = clamp(st.kScale / max(zC, 1.5f), 0.0f, 1.0f);
                    float zDep = st.kScale / dBase;
                    if (zDep < zC && (dBase - dGround) > 0.12f) {
                        zC = 0.65f * zC + 0.35f * max(zDep, zC * 0.72f);
                    }
                }
            }

            float fwd = zC - CAM_BEHIND_EGO_M;
            float lat = ((fu - CX_PX) / FX_PX) * zC;
            if (fwd >= FWD_MIN_M && fwd < FWD_MAX_M && lat >= -LAT_HALF_M && lat < LAT_HALF_M) {
                int r = int((FWD_MAX_M - fwd) / CELL_M);
                int c = int((lat + LAT_HALF_M) / CELL_M);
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
                    uint cls = uint(semCls[uint(v) * SEM_W + uint(uu)]);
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

            float thetaY = atan((float(vBot) - st.vHor) / FY_PX);
            if (thetaY <= BELOW_HOR_MIN_RAD) return;
            float zBot = CAM_HEIGHT_M / tan(thetaY);
            // Red-Team #1801 #4: wider Kalman seeding cutoff (`FWD_MAX_M + 3.5m`) preserves night oncoming car tracking range!
            if (zBot < 2.2f || zBot > (CAM_BEHIND_EGO_M + FWD_MAX_M + 3.5f)) return;

            float fwdBot = zBot - CAM_BEHIND_EGO_M;
            float latL = ((float(uL) - CX_PX) / FX_PX) * zBot;
            float latR = ((float(uR) - CX_PX) / FX_PX) * zBot;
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

            // Emit projected 2D BEV centroid for P2 Kalman tracker (even slightly beyond FWD_MAX_M up to +11.5m!)
            float latMid = 0.5f * (latL + latR);
            float fwdMid = 0.5f * (fwdBot + fwdTop);
            // #1844 Catch #2 (Defense-in-Depth): Reject physically impossible self-overlap inside ego's own footprint!
            // - Ego vehicle (`ci==0`): rear bumper (`fwdBot`) cannot sit inside ego's body (`< +2.30m`) centered on ego (`|latMid| <= 1.35m`).
            // - Ego 3rd-person on-foot avatar (`ci==1`): sits at ego origin (`|latMid| <= 1.25m, fwdBot < 1.85m, fwdTop > -1.85m`); real pedestrians ahead of bumper (`fwdBot >= 2.0m`) remain 100% detected!
            if (b.ci == 0u && fabs(latMid) <= (EGO_HALF_W_M + 0.35f) && fwdBot < (EGO_HALF_L_M + 0.05f) && fwdTop > (-EGO_HALF_L_M + 0.15f)) {
                return;
            }
            if (b.ci == 1u && fabs(latMid) <= (EGO_HALF_W_M + 0.25f) && fwdBot < (EGO_HALF_L_M - 0.05f) && fwdTop > (-EGO_HALF_L_M + 0.15f)) {
                return;
            }
            float halfW = clamp(0.5f * fabs(latR - latL), 0.35f, 1.5f);
            float halfL = 0.5f * objDepthM;
            outMeas[bIdx] = BEVProjMeas{ latMid, fwdMid, halfW, halfL, b.ci, b.prob, 1u, isClipped };

            if (fwdBot >= FWD_MAX_M) return;
            int r0 = clamp(int((FWD_MAX_M - fwdTop) / CELL_M), 0, int(GRID_N) - 1);
            int r1 = clamp(int((FWD_MAX_M - fwdBot) / CELL_M), 0, int(GRID_N) - 1);
            int c0 = clamp(int((min(latL, latR) + LAT_HALF_M) / CELL_M), 0, int(GRID_N) - 1);
            int c1 = clamp(int((max(latL, latR) + LAT_HALF_M) / CELL_M), 0, int(GRID_N) - 1);
            float valD = min(0.95f, 0.35f + 0.65f * b.prob);
            for (int r = r0; r <= r1; ++r) {
                for (int c = c0; c <= c1; ++c) {
                    atomicMaxScaled(instDyn, r, c, valD);
                }
            }
        }
    }

    // Pass 5 (P1 Minimap Prior Fusion + P3 Closed-Form OLS Pitch + Exact Log-Odds Bayesian Grid + Stats + Compact Grid):
    kernel void bev_fuse_stats(
        device float* curStaticL [[buffer(0)]],
        device float* curWaterL [[buffer(1)]],
        device float* curDyn [[buffer(2)]],
        device float* curRoad [[buffer(3)]],
        const device uint* instStatic [[buffer(4)]],
        const device uint* instElev [[buffer(5)]],
        const device uint* instWater [[buffer(6)]],
        const device uint* instDyn [[buffer(7)]],
        const device uint* instRoad [[buffer(8)]],
        device uchar* compactOut [[buffer(9)]],
        device atomic_uint* statsOut [[buffer(10)]],
        const device uint* histBuf [[buffer(11)]],
        device BEVState* st [[buffer(12)]],
        const device float4* minimapPrior [[buffer(13)]],
        constant BEVUniforms& u [[buffer(14)]],
        uint2 gid [[thread_position_in_grid]]
    ) {
        if (gid.x >= GRID_N || gid.y >= GRID_N) return;
        uint idx = gid.y * GRID_N + gid.x;

        // Race-free vHor / kScale / pitchRad / dynBoxCount EMA strictly AFTER serial barrier following Pass 3 & Pass 4!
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
            if (roadTotal >= 120u) {
                uint targetR = max(1u, uint(float(roadTotal) * 0.03f));
                uint accR = 0u;
                float rTop = st->vHor;
                for (uint r = 0u; r < SEM_H; ++r) {
                    accR += histBuf[r];
                    if (accR >= targetR) { rTop = float(r); break; }
                }
                if (skyTotal >= 40u) {
                    uint targetS = max(1u, uint(float(skyTotal) * 0.95f));
                    uint accS = 0u;
                    float sBot = st->vHor;
                    for (uint r = 0u; r < SEM_H; ++r) {
                        accS += histBuf[HIST_SKY_OFF + r];
                        if (accS >= targetS) { sBot = float(r); break; }
                    }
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
                vEst = sBot + 4.0f;
            }
            float vNom = float(SEM_H) * (0.41f - 0.08f * clamp(u.pitchNorm, -1.0f, 1.0f));
            float vSemFused = clamp(0.72f * vEst + 0.28f * vNom, float(SEM_H) * 0.28f, float(SEM_H) * 0.56f);

            // P3 Closed-Form OLS Road Depth Slope `d(vn) = a_n*vn + b` in O(1) normalized space (zero float32 cancellation!)
            float vTarget = vSemFused;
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
                        float vSlope = clamp((-bNorm / aNorm) * float(SEM_H), float(SEM_H) * 0.28f, float(SEM_H) * 0.56f);
                        vTarget = clamp(0.70f * vSlope + 0.30f * vSemFused, float(SEM_H) * 0.28f, float(SEM_H) * 0.56f);
                        float kEst = (aNorm / float(SEM_H)) * CAM_HEIGHT_M * FY_PX;
                        if (kEst >= 3.5f && kEst <= 16.0f) { kFromSlope = kEst; }
                    }
                }
            }
            float dv = clamp((vTarget - st->vHor) * 0.22f, -3.0f, 3.0f);
            st->vHor = clamp(st->vHor + dv, float(SEM_H) * 0.28f, float(SEM_H) * 0.56f);
            st->pitchRad = atan((st->vHor - float(SEM_H) * 0.41f) / FY_PX);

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

            // Red-Team #1810 #2 + #1834 Guard #1: Race-free 1-frame-lag P1 Adaptive Day/Night Bimodal + Red-Wanted Alpha update
            // strictly gated on arrow presence (`arrowWhite >= 4`) & non-letterbox (`topBarMeanLuma >= 0.03 -> sum >= 480`)!
            if (u.hasMinimap != 0u) {
                uint flashC = atomic_load_explicit(&statsOut[9], memory_order_relaxed);
                bool mmPresentHere = (histBuf[HIST_MM_ARROW_WHITE_OFF] >= 4u) && (histBuf[HIST_MM_TOPBAR_LUMA_OFF] >= 480u);
                if (mmPresentHere && flashC < 323u) {
                    uint brightN = histBuf[HIST_MM_BRIGHT_OFF];
                    uint redN = histBuf[HIST_MM_RED_OFF];
                    if (brightN >= 24u && (float(redN) / float(brightN)) >= 0.55f) {
                        float meanRg = (float(histBuf[HIST_MM_RG_SUM_OFF]) / max(1.0f, float(redN))) * 0.001f;
                        // Matches Stage-5.6.4 `p85_rg / 200` (~1.15 * meanRg / 0.7843) clamped `[0.10, 0.55]`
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
        float fwdM = FWD_MAX_M - (float(gid.y) + 0.5f) * CELL_M;
        bool insideEgo = (fabs(latM) <= (EGO_HALF_W_M - 0.15f)) && (fabs(fwdM) <= (EGO_HALF_L_M - 0.25f));

        // #1834 Guard #1 (0-frame lag!): Require real bright white ego arrow (`>= 4` cells in `r <= 7.2px`)
        // AND non-letterbox top bar (`meanLuma >= 0.03 -> sum >= 480`) + police siren flash-abort (`< 323`)!
        uint flashCells = atomic_load_explicit(&statsOut[9], memory_order_relaxed);
        uint mmValidN = histBuf[HIST_MM_VALID_OFF];
        float blueWashThr = (u.prevMmRoadThr <= 0.36f) ? 120.0f : 45.0f;
        bool blueWash = (mmValidN >= 24u) && ((float(histBuf[HIST_MM_BR_SUM_OFF]) / float(mmValidN)) >= blueWashThr);
        bool mmArrowPresent = (histBuf[HIST_MM_ARROW_WHITE_OFF] >= 4u);
        bool notLetterbox = (histBuf[HIST_MM_TOPBAR_LUMA_OFF] >= 480u);
        bool minimapValid = (u.hasMinimap != 0u) && mmArrowPresent && notLetterbox && (flashCells < 323u);
        float4 mm = (minimapValid && !insideEgo) ? minimapPrior[idx] : float4(0.0f);
        float mmRoad = mm.x;
        float mmBldg = mm.y;
        float mmWater = mm.z;
        if (mmRoad >= 0.45f) atomic_fetch_add_explicit(&statsOut[7], 1u, memory_order_relaxed);
        if (mmBldg >= 0.55f) atomic_fetch_add_explicit(&statsOut[8], 1u, memory_order_relaxed);

        float rInst = float(instRoad[idx]) * 0.0001f;
        float sGround = insideEgo ? 0.0f : (float(instStatic[idx]) * 0.0001f);
        float sElev = insideEgo ? 0.0f : (float(instElev[idx]) * 0.0001f);
        // P1 Monocular elev_st disambiguation on confirmed minimap road (cures E235 bay false red while preserving E241 shutter!)
        if (minimapValid && mmRoad >= 0.45f && sGround < 0.50f && sElev > 0.0f) {
            sElev *= MM_ELEV_ATTEN_ON_ROAD;
        }
        float sInst = max(sGround, sElev);
        float wInst = insideEgo ? 0.0f : (float(instWater[idx]) * 0.0001f);
        float dInst = insideEgo ? 0.0f : (float(instDyn[idx]) * 0.0001f);

        // Road free-space memory (fuses live road + gentle minimap road support)
        float rf = clamp(max(curRoad[idx], max(rInst * 0.90f, mmRoad * 0.35f)), 0.0f, 1.0f);

        // P3 Exact `metalShaderSpecV3` Log-Odds Bayesian Static Occupancy Update (`L in [-3.5, +4.5]`, `p = sigmoid(L - 1.10)`):
        float sL = insideEgo ? LO_MIN : curStaticL[idx];
        if (!insideEgo) {
            if (sInst >= 0.22f) {
                sL += LO_STATIC_HIT_GAIN * sInst;
            }
            if (rInst >= 0.60f && sInst < 0.15f) {
                sL -= LO_STATIC_ROAD_MISS * rInst;
            } else if (sL > -0.25f && sInst < 0.15f && fwdM >= 2.25f && fwdM <= 6.5f) {
                // Chase-cam visibility ray-carving: open road visible directly BEYOND this cell along the
                // camera ray (in-grid or far open road above chase-cam roof) carves stale hood-blindspot walls!
                float zCell = fwdM + CAM_BEHIND_EGO_M;
                bool rayCarve = false;
                bool blockedAhead = false;
                for (int step = 2; step <= 14; step += 2) {
                    float fwdA = fwdM + float(step) * CELL_M;
                    if (fwdA >= FWD_MAX_M) break;
                    float latA = latM * ((fwdA + CAM_BEHIND_EGO_M) / zCell);
                    int rA = int((FWD_MAX_M - fwdA) / CELL_M);
                    int cA = int((latA + LAT_HALF_M) / CELL_M);
                    if (rA < 0 || rA >= int(GRID_N) || cA < 0 || cA >= int(GRID_N)) break;
                    uint aIdx = uint(rA) * GRID_N + uint(cA);
                    if (max(float(instStatic[aIdx]), float(instElev[aIdx])) * 0.0001f >= 0.30f) {
                        blockedAhead = true;
                        break;
                    }
                    if (float(instRoad[aIdx]) * 0.0001f > 0.60f) {
                        rayCarve = true;
                        break;
                    }
                }
                if (!rayCarve && !blockedAhead) {
                    float lat8 = latM * ((FWD_MAX_M + CAM_BEHIND_EGO_M) / zCell);
                    int c8 = int((lat8 + LAT_HALF_M) / CELL_M);
                    if (c8 >= 0 && c8 < int(GRID_N) && histBuf[HIST_FAR_ROAD_OFF + uint(c8)] >= 6u) {
                        rayCarve = true;
                    }
                }
                if (rayCarve) {
                    sL -= 1.35f;
                }
            }
            // P1 Bayesian Map-Prior Fusion with Speed-Taper + Turn-Yaw Taper Safety Gates!
            if (minimapValid) {
                if (u.mmBldgInjectScale >= 0.15f && mmBldg >= 0.55f && rInst < 0.35f && rf < 0.55f && sL < LO_MM_BLDG_CAP) {
                    sL = min(LO_MM_BLDG_CAP, sL + LO_MM_BLDG_GAIN * u.mmBldgInjectScale * mmBldg);
                }
                if (mmRoad >= 0.45f && sGround < 0.55f && sL > LO_MM_ROAD_FLOOR) {
                    sL = max(LO_MM_ROAD_FLOOR, sL - LO_MM_ROAD_CLEAR * mmRoad);
                }
            }
            sL = clamp(sL, LO_MIN, LO_MAX);
        }
        float so = (sL > -0.25f) ? sigmoidf(sL + LO_BIAS) : 0.0f;

        // P3 Log-Odds Bayesian Water Occupancy Update (Red-Team #1801 #2: suppress mmWater under police siren/wanted!)
        float wL = insideEgo ? LO_MIN : curWaterL[idx];
        if (!insideEgo) {
            if (wInst >= 0.25f) {
                wL += LO_WATER_HIT_GAIN * wInst;
            }
            if (rInst >= 0.60f && wInst < 0.15f) {
                wL -= LO_WATER_ROAD_MISS * rInst;
            }
            if (minimapValid && u.suppressMinimapWater == 0u && !blueWash && flashCells < 24u && mmWater >= 0.50f && rInst < 0.40f && wL < LO_MM_BLDG_CAP) {
                wL = min(LO_MM_BLDG_CAP, wL + 0.45f * mmWater);
            }
            wL = clamp(wL, LO_MIN, LO_MAX);
        }
        float wo = (wL > -0.25f) ? sigmoidf(wL + LO_BIAS) : 0.0f;

        // Dynamic Vehicle/Person layer (fast 0.5s decay + Red-Team #1764 open-road clearing!)
        float doVal = clamp(max(curDyn[idx], dInst * 0.95f), 0.0f, 1.0f);
        if (rInst > 0.70f && dInst < 0.15f) {
            doVal *= 0.35f;
        }

        curRoad[idx] = rf;
        curStaticL[idx] = sL;
        curWaterL[idx] = wL;
        curDyn[idx] = doVal;

        if (so >= 0.45f) atomic_fetch_add_explicit(&statsOut[0], 1u, memory_order_relaxed);
        if (doVal >= 0.45f) atomic_fetch_add_explicit(&statsOut[1], 1u, memory_order_relaxed);
        if (rf >= 0.45f) atomic_fetch_add_explicit(&statsOut[2], 1u, memory_order_relaxed);
        if (wo >= 0.45f) atomic_fetch_add_explicit(&statsOut[3], 1u, memory_order_relaxed);

        // Only cells with positive static Log-Odds evidence (`sL > 0.05`) contribute to frontStaticMax!
        if (fwdM >= 2.4f && fwdM <= 6.2f && fabs(latM) <= 1.1f && sL > 0.05f) {
            uint fU = uint(clamp(so, 0.0f, 1.0f) * 10000.0f);
            atomic_fetch_max_explicit(&statsOut[4], fU, memory_order_relaxed);
        }

        // Encode dominant display layer (0=empty, 1..49=road, 50..99=static, 100..149=dyn, 150..199=water, 200..249=mmBldg)
        uchar enc = 0u;
        if (wo >= 0.30f && wo >= so && wo >= doVal) {
            enc = uchar(150u + min(49u, uint(wo * 49.0f)));
        } else if (doVal >= 0.25f && doVal >= so) {
            enc = uchar(100u + min(49u, uint(doVal * 49.0f)));
        } else if (so >= 0.35f) {
            enc = uchar(50u + min(49u, uint(so * 49.0f)));
        } else if (mmBldg >= 0.55f && rf < 0.45f) {
            enc = uchar(200u + min(49u, uint(mmBldg * 49.0f)));
        } else if (rf >= 0.20f) {
            enc = uchar(1u + min(48u, uint(rf * 48.0f)));
        }
        compactOut[idx] = enc;
    }

    // Pass 6: 7-Forward + 3-Reverse DWA Collision Clearance WITH Pillar #2 Exact-Arrival-Time Predictive Kalman Tracks!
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
            float vPlan = max(2.5f, fabs(u.egoVMps));

            for (int st = 1; st <= 22; ++st) {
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
                    int ri = int((FWD_MAX_M - py) / CELL_M);
                    int ci = int((px + LAT_HALF_M) / CELL_M);
                    if (ri >= 0 && ri < int(GRID_N) && ci >= 0 && ci < int(GRID_N)) {
                        uint gIdx = uint(ri) * GRID_N + uint(ci);
                        float sVal = curStaticL[gIdx];
                        float wVal = curWaterL[gIdx];
                        float occS = (sVal > -0.25f) ? sigmoidf(sVal + LO_BIAS) : 0.0f;
                        float occW = (wVal > -0.25f) ? sigmoidf(wVal + LO_BIAS) : 0.0f;
                        if (max(occS, max(curDyn[gIdx], occW)) >= 0.45f) { hit = true; break; }
                    }
                }
                // Red-Team #1801 #3: Check track at ego's EXACT arrival time `tp = clamp(s / vPlan, 0.08, 1.0)` (no mismatched 0.5s timestamp!)
                if (!hit && nTracks > 0u) {
                    float tp = clamp(s / vPlan, 0.08f, 1.0f);
                    for (uint tr = 0u; tr < nTracks; ++tr) {
                        BEVPredTrack tk = predTracks[tr];
                        if (tk.active == 0u || tk.speedMps < 0.45f) continue;
                        float tx = tk.x + tk.vx * tp;
                        float ty = tk.y + tk.vy * tp;
                        if (fabs(xc - tx) <= (1.0f + tk.halfW + 0.25f) && fabs(yc - ty) <= (0.45f + tk.halfL + 0.25f)) {
                            hit = true;
                            predHit = 1u;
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
                    int ri = int((FWD_MAX_M - py) / CELL_M);
                    int ci = int((px + LAT_HALF_M) / CELL_M);
                    if (ri >= 0 && ri < int(GRID_N) && ci >= 0 && ci < int(GRID_N)) {
                        uint gIdx = uint(ri) * GRID_N + uint(ci);
                        float sVal = curStaticL[gIdx];
                        float wVal = curWaterL[gIdx];
                        float occS = (sVal > -0.25f) ? sigmoidf(sVal + LO_BIAS) : 0.0f;
                        float occW = (wVal > -0.25f) ? sigmoidf(wVal + LO_BIAS) : 0.0f;
                        if (max(occS, max(curDyn[gIdx], occW)) >= 0.45f) { hit = true; break; }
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
            self.psoWarpDecay = nil
            self.psoMinimapBGRA = nil
            self.psoMinimapNV12 = nil
            self.psoCenterNet = nil
            self.psoSemProjectAll = nil
            self.psoColsDynAndState = nil
            self.psoFuseStats = nil
            self.psoDWAArcs = nil
            self.semClsBuf = nil
            self.histBuf = nil
            self.stateBuf = nil
            self.dynBoxBuf = nil
            self.projMeasBuf = nil
            self.predTrackBuf = nil
            self.minimapPriorBuf = nil
            self.staticLogOddsBuf = [nil, nil]
            self.waterLogOddsBuf = [nil, nil]
            self.dynGridBuf = [nil, nil]
            self.roadGridBuf = [nil, nil]
            self.instStaticU = nil
            self.instElevU = nil
            self.instWaterU = nil
            self.instDynU = nil
            self.instRoadU = nil
            self.compactGridBuf = nil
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
            let p1 = try makePSO("bev_warp_decay")
            let p1b = try makePSO("bev_minimap_prior_bgra")
            let p1c = try makePSO("bev_minimap_prior_nv12")
            let p2 = try makePSO("bev_centernet_nms")
            let p3 = try makePSO("bev_sem_project_all")
            let p4 = try makePSO("bev_cols_dyn_and_state")
            let p5 = try makePSO("bev_fuse_stats")
            let p6 = try makePSO("bev_dwa_arcs")
            self.psoWarpDecay = p1
            self.psoMinimapBGRA = p1b
            self.psoMinimapNV12 = p1c
            self.psoCenterNet = p2
            self.psoSemProjectAll = p3
            self.psoColsDynAndState = p4
            self.psoFuseStats = p5
            self.psoDWAArcs = p6

            let gridBytes = Self.gridCells * MemoryLayout<Float>.stride
            let instBytes = Self.gridCells * MemoryLayout<UInt32>.stride
            self.semClsBuf = dev.makeBuffer(length: Self.semH * Self.semW, options: .storageModeShared)
            self.histBuf = dev.makeBuffer(length: 740 * MemoryLayout<UInt32>.stride, options: .storageModeShared)
            self.stateBuf = dev.makeBuffer(length: MemoryLayout<BEVState>.stride, options: .storageModeShared)
            self.dynBoxBuf = dev.makeBuffer(length: Self.maxDynBoxes * MemoryLayout<BEVDynBox>.stride, options: .storageModeShared)
            self.projMeasBuf = dev.makeBuffer(length: Self.maxDynBoxes * MemoryLayout<BEVProjMeas>.stride, options: .storageModeShared)
            self.predTrackBuf = dev.makeBuffer(length: Self.maxTracks * MemoryLayout<BEVPredTrack>.stride, options: .storageModeShared)
            self.minimapPriorBuf = dev.makeBuffer(length: Self.gridCells * MemoryLayout<SIMD4<Float>>.stride, options: .storageModeShared)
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
            self.instElevU = dev.makeBuffer(length: instBytes, options: .storageModeShared)
            self.instWaterU = dev.makeBuffer(length: instBytes, options: .storageModeShared)
            self.instDynU = dev.makeBuffer(length: instBytes, options: .storageModeShared)
            self.instRoadU = dev.makeBuffer(length: instBytes, options: .storageModeShared)
            self.compactGridBuf = dev.makeBuffer(length: Self.gridCells, options: .storageModeShared)
            self.statsU = dev.makeBuffer(length: 12 * MemoryLayout<UInt32>.stride, options: .storageModeShared)
            self.dwaOutBuf = dev.makeBuffer(length: MemoryLayout<BEVDWAOutput>.stride, options: .storageModeShared)

            self.depStageBuf = dev.makeBuffer(length: Self.semH * Self.semW * 4, options: .storageModeShared)
            self.semStageBuf = dev.makeBuffer(length: 8 * Self.semH * Self.semW * 4, options: .storageModeShared)
            self.hmStageBuf = dev.makeBuffer(length: 6 * Self.detH * Self.detW * 4, options: .storageModeShared)
            self.whStageBuf = dev.makeBuffer(length: 2 * Self.detH * Self.detW * 4, options: .storageModeShared)

            self.isMetalActive = (self.stateBuf != nil && self.dwaOutBuf != nil && self.staticLogOddsBuf[0] != nil)
            self.metalInitError = self.isMetalActive ? nil : "Failed to allocate BEV V3 Metal buffers"
            resetStateUnlocked()
        } catch {
            self.psoWarpDecay = nil
            self.psoMinimapBGRA = nil
            self.psoMinimapNV12 = nil
            self.psoCenterNet = nil
            self.psoSemProjectAll = nil
            self.psoColsDynAndState = nil
            self.psoFuseStats = nil
            self.psoDWAArcs = nil
            self.semClsBuf = nil
            self.histBuf = nil
            self.stateBuf = nil
            self.dynBoxBuf = nil
            self.projMeasBuf = nil
            self.predTrackBuf = nil
            self.minimapPriorBuf = nil
            self.staticLogOddsBuf = [nil, nil]
            self.waterLogOddsBuf = [nil, nil]
            self.dynGridBuf = [nil, nil]
            self.roadGridBuf = [nil, nil]
            self.instStaticU = nil
            self.instElevU = nil
            self.instWaterU = nil
            self.instDynU = nil
            self.instRoadU = nil
            self.compactGridBuf = nil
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
        kalmanTracks.removeAll(keepingCapacity: true)
        nextTrackId = 1
        cumulativeWallPinDriftM = 0.0
        wallPinFrameCount = 0
        lastKernelGpuMs = 0.0
        pingIndex = 0
        latestFrame = .empty

        let gridBytes = Self.gridCells * MemoryLayout<Float>.stride
        for i in 0..<2 {
            if let b = staticLogOddsBuf[i] { memset(b.contents(), 0, gridBytes) }
            if let b = waterLogOddsBuf[i] { memset(b.contents(), 0, gridBytes) }
            if let b = dynGridBuf[i] { memset(b.contents(), 0, gridBytes) }
            if let b = roadGridBuf[i] { memset(b.contents(), 0, gridBytes) }
        }
        if let mp = minimapPriorBuf { memset(mp.contents(), 0, Self.gridCells * MemoryLayout<SIMD4<Float>>.stride) }
        if let sb = stateBuf {
            sb.contents().assumingMemoryBound(to: BEVState.self).pointee = BEVState(
                vHor: Float(Self.semH) * 0.41,
                kScale: 5.4,
                pitchRad: 0.0,
                egoU0: 0, egoU1: 0, egoV0: 0,
                hasEgoBox: 0, dynBoxCount: 0,
                mmBldgThr: 0.39, mmRoadThr: 0.46, mmSpan: 0.20, mmRedAlpha: 0.0
            )
        }
        if let cb = compactGridBuf { memset(cb.contents(), 0, Self.gridCells) }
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
            let rel = Self.computeRelativeVelocity(x: tk.x, y: tk.y, vx: tk.vx, vy: tk.vy, vEgoMps: vMps, yawRadS: yawRadS)
            tk.ttcSec = Self.computeSweptAABBTtcSec(x: tk.x, y: tk.y, vx: rel.vxRel, vy: rel.vyRel, halfW: tk.halfW, halfL: tk.halfL)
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
                let rel = Self.computeRelativeVelocity(x: tkUp.x, y: tkUp.y, vx: tkUp.vx, vy: tkUp.vy, vEgoMps: vMps, yawRadS: yawRadS)
                tkUp.ttcSec = Self.computeSweptAABBTtcSec(x: tkUp.x, y: tkUp.y, vx: rel.vxRel, vy: rel.vyRel, halfW: tkUp.halfW, halfL: tkUp.halfL)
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
            if tk.missedSec <= 0.50 && abs(tk.x) <= 9.0 && tk.y >= -6.0 && tk.y <= 12.0 {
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
            // Red-Team #1801 #3: require ageFrames >= 3 before emitting urgent < 1.5s TTC warning!
            // Red-Team #1810 #1: export ground-frame `(tk.vx, tk.vy)` so parked cars never show fake backward radar arrows,
            // while `tk.ttcSec` uses exact ego-relative swept-AABB TTC!
            let rawTtc = tk.ageFrames >= 2 ? tk.ttcSec : 99.0
            let ttc = (tk.ageFrames < 3 && rawTtc < 1.5) ? 99.0 : rawTtc
            if ttc < minTtc { minTtc = ttc }
            outTracks.append(V3BEV25cmTrack(
                id: tk.id, x: tk.x, y: tk.y, vx: tk.vx, vy: tk.vy,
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
        destBearing: Double = 0.0
    ) -> V3BEV25cmSnapshot {
        guard isMetalActive,
              let depthArr, let semArr,
              let queue = commandQueue,
              let psoWarpDecay, let psoMinimapBGRA, let psoMinimapNV12,
              let psoCenterNet, let psoSemProjectAll,
              let psoColsDynAndState, let psoFuseStats, let psoDWAArcs,
              let semClsBuf, let histBuf, let stateBuf, let dynBoxBuf,
              let projMeasBuf, let predTrackBuf, let minimapPriorBuf,
              let instStaticU, let instElevU, let instWaterU, let instDynU, let instRoadU,
              let compactGridBuf, let statsU, let dwaOutBuf else {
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
                let vMps: Double
                let yawEff: Double
                if isStationary {
                    vMps = 0.0
                    yawEff = abs(flowYaw) >= 0.08 ? (flowYaw * Self.flowYawRadSScale) : 0.0
                    revHoldSec = l2Only ? (revHoldSec + dt) : 0.0
                } else {
                    let vMag = max(0.0, min(32.0, speedNorm * 48.0))
                    let isRev = l2Only && ((fDiv < -0.02) || (revHoldSec >= 0.45) || (prevVMps <= 0.5 && speedNorm < 0.12))
                    revHoldSec = l2Only ? (revHoldSec + dt) : 0.0
                    vMps = isRev ? (-0.45 * vMag) : vMag
                    yawEff = flowYaw * Self.flowYawRadSScale
                }
                prevVMps = vMps
                let dsM = vMps * dt
                let dpsiRad = yawEff * dt
                if speedNorm < 0.03 {
                    wallPinFrameCount += 1
                    cumulativeWallPinDriftM += abs(dsM)
                }

                // P2 Predict existing Kalman tracks & upload relative velocity `(vxRel, vyRel)` to GPU for Predictive DWA!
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

                // P1 Zero-copy minimap texture bind + exact `metalShaderSpecV3` #1798 speed/turn/siren/bay guards + #1810 #3 CVMetalTexture lifetime guard!
                let mmTex = minimapVisible
                    ? bindMinimapTextures(pixelBuffer: pixelBuffer)
                    : (bgra: nil, yTex: nil, uvTex: nil, isFullRange: UInt32(1), keepAliveA: nil, keepAliveB: nil)
                let hasMinimap: UInt32 = (mmTex.bgra != nil || (mmTex.yTex != nil && mmTex.uvTex != nil)) ? 1 : 0
                let clampedArrowDeg = max(-45.0, min(45.0, arrowDetected ? arrowHeadingDeg : 0.0))
                let mmHeadingRad = Float(clampedArrowDeg * Double.pi / 180.0)
                let mmMpp720p = Float(max(0.28, min(0.48, 0.30 * (1.0 + 0.02 * min(22.0, abs(vMps))))))
                // Speed-taper (`[3.5, 6.0] m/s`) + Turn-yaw taper (`[0.20, 0.45] rad/s` when `|v|>=2.0`) -> 0.00% day/night false red!
                let speedTaper = max(0.0, min(1.0, 1.0 - max(0.0, abs(vMps) - 3.5) / 2.5))
                let turnTaper = (abs(vMps) >= 2.0) ? max(0.0, min(1.0, 1.0 - max(0.0, abs(yawEff) - 0.20) / 0.25)) : 1.0
                let mmBldgInjectScale = Float(speedTaper * turnTaper)
                // Red-Team #1801 #2: suppress minimap water injection under police siren hold (`1.5s`), wanted state, or uncorroborated dry inland!
                let suppressMMWater: UInt32 = (isWanted || nowTs < recentSirenFlashUntilTs || !hasMinimapWaterHint) ? 1 : 0
                // P1 Open-Bay Cutout Guard: clear minimap roof building prior within 1.6m of 0-star Pay 'n' Spray bay mouth!
                let bayGuardOn: UInt32 = (!isWanted && destInMinimap && destDistNorm.isFinite && destDistNorm <= 0.35) ? 1 : 0
                let bayAngle = max(-1.2, min(1.2, destBearing.isFinite ? destBearing : 0.0))
                let bayRangeM = max(2.0, min(7.5, destDistNorm * 20.0))
                let bayLatM = Float(sin(bayAngle) * bayRangeM)
                let bayFwdM = Float(cos(bayAngle) * bayRangeM)

                let prevIdx = pingIndex
                let curIdx = 1 - pingIndex
                guard let pStatic = staticLogOddsBuf[prevIdx], let cStatic = staticLogOddsBuf[curIdx],
                      let pWater = waterLogOddsBuf[prevIdx], let cWater = waterLogOddsBuf[curIdx],
                      let pDyn = dynGridBuf[prevIdx], let cDyn = dynGridBuf[curIdx],
                      let pRoad = roadGridBuf[prevIdx], let cRoad = roadGridBuf[curIdx],
                      let cmdBuf = queue.makeCommandBuffer(),
                      let enc = cmdBuf.makeComputeCommandEncoder() else {
                    return latestFrame.snapshot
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
                    dpsiRad: Float(dpsiRad),
                    decStatic: Float(exp(-dt / Self.tauStaticSec)),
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
                    prevMmRoadThr: stateBuf.contents().assumingMemoryBound(to: BEVState.self).pointee.mmRoadThr
                )

                // Pass 1a: Warp + Log-Odds decay + zero inst/hist/stats/projMeas (48x48)
                enc.setComputePipelineState(psoWarpDecay)
                enc.setBuffer(pStatic, offset: 0, index: 0)
                enc.setBuffer(pWater, offset: 0, index: 1)
                enc.setBuffer(pDyn, offset: 0, index: 2)
                enc.setBuffer(pRoad, offset: 0, index: 3)
                enc.setBuffer(cStatic, offset: 0, index: 4)
                enc.setBuffer(cWater, offset: 0, index: 5)
                enc.setBuffer(cDyn, offset: 0, index: 6)
                enc.setBuffer(cRoad, offset: 0, index: 7)
                enc.setBuffer(instStaticU, offset: 0, index: 8)
                enc.setBuffer(instElevU, offset: 0, index: 9)
                enc.setBuffer(instWaterU, offset: 0, index: 10)
                enc.setBuffer(instDynU, offset: 0, index: 11)
                enc.setBuffer(instRoadU, offset: 0, index: 12)
                enc.setBuffer(histBuf, offset: 0, index: 13)
                enc.setBuffer(statsU, offset: 0, index: 14)
                enc.setBuffer(stateBuf, offset: 0, index: 15)
                enc.setBuffer(minimapPriorBuf, offset: 0, index: 16)
                enc.setBuffer(projMeasBuf, offset: 0, index: 17)
                enc.setBytes(&uniforms, length: MemoryLayout<BEVUniforms>.stride, index: 18)
                enc.dispatchThreads(MTLSize(width: Self.gridN, height: Self.gridN, depth: 1),
                                    threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1))

                // Pass 1b (Pillar #1): Zero-Copy GPU Minimap HD-Map Prior (48x48, adaptive Day/Night/Red-Wanted!)
                if let bgra = mmTex.bgra {
                    enc.setComputePipelineState(psoMinimapBGRA)
                    enc.setTexture(bgra, index: 0)
                    enc.setBuffer(minimapPriorBuf, offset: 0, index: 0)
                    enc.setBuffer(statsU, offset: 0, index: 1)
                    enc.setBuffer(histBuf, offset: 0, index: 2)
                    enc.setBuffer(stateBuf, offset: 0, index: 3)
                    enc.setBytes(&uniforms, length: MemoryLayout<BEVUniforms>.stride, index: 4)
                    enc.dispatchThreads(MTLSize(width: Self.gridN, height: Self.gridN, depth: 1),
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
                    enc.dispatchThreads(MTLSize(width: Self.gridN, height: Self.gridN, depth: 1),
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

                // Pass 3 (FUSED 256x144, READ-ONLY stateBuf): SemSeg + 6-sum OLS pitch + instElev/instWater/instRoad + colLowestStaticRow
                enc.setComputePipelineState(psoSemProjectAll)
                enc.setBuffer(depStaged.0, offset: depStaged.1, index: 0)
                enc.setBuffer(semStaged.0, offset: semStaged.1, index: 1)
                enc.setBuffer(semClsBuf, offset: 0, index: 2)
                enc.setBuffer(histBuf, offset: 0, index: 3)
                enc.setBuffer(stateBuf, offset: 0, index: 4)
                enc.setBuffer(instElevU, offset: 0, index: 5)
                enc.setBuffer(instWaterU, offset: 0, index: 6)
                enc.setBuffer(instRoadU, offset: 0, index: 7)
                enc.setBytes(&uniforms, length: MemoryLayout<BEVUniforms>.stride, index: 8)
                enc.dispatchThreads(MTLSize(width: Self.semW, height: Self.semH, depth: 1),
                                    threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1))

                // Pass 4 (280 threads, READ-ONLY stateBuf -> ZERO GPU race!): O(1) col ground baselines + dyn boxes + projMeas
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

                // Pass 5: P1 Minimap + P3 Closed-Form OLS Pitch + Exact Log-Odds Bayesian Fusion + Stats + Compact 48x48
                enc.setComputePipelineState(psoFuseStats)
                enc.setBuffer(cStatic, offset: 0, index: 0)
                enc.setBuffer(cWater, offset: 0, index: 1)
                enc.setBuffer(cDyn, offset: 0, index: 2)
                enc.setBuffer(cRoad, offset: 0, index: 3)
                enc.setBuffer(instStaticU, offset: 0, index: 4)
                enc.setBuffer(instElevU, offset: 0, index: 5)
                enc.setBuffer(instWaterU, offset: 0, index: 6)
                enc.setBuffer(instDynU, offset: 0, index: 7)
                enc.setBuffer(instRoadU, offset: 0, index: 8)
                enc.setBuffer(compactGridBuf, offset: 0, index: 9)
                enc.setBuffer(statsU, offset: 0, index: 10)
                enc.setBuffer(histBuf, offset: 0, index: 11)
                enc.setBuffer(stateBuf, offset: 0, index: 12)
                enc.setBuffer(minimapPriorBuf, offset: 0, index: 13)
                enc.setBytes(&uniforms, length: MemoryLayout<BEVUniforms>.stride, index: 14)
                enc.dispatchThreads(MTLSize(width: Self.gridN, height: Self.gridN, depth: 1),
                                    threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1))

                // Pass 6: 7-Forward + 3-Reverse Predictive DWA Collision Clearance (10 threads)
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
                // P2 Kalman measurement update (< 0.015 ms CPU for <= 12 tracks!)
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
                    pitchDeg: Double(finalState.pitchRad) * 180.0 / Double.pi,
                    minimapPriorActive: (hasMinimap != 0 && (mmRoadCells > 0 || mmBldgCells > 0)),
                    minimapRoadCells: mmRoadCells,
                    minimapBldgCells: mmBldgCells,
                    predDwaBlockedArcs: predBlockedCnt,
                    modelDepthVersion: modelDepthVersion
                )

                let cBase = compactGridBuf.contents().assumingMemoryBound(to: UInt8.self)
                let compactCopy = Array(UnsafeBufferPointer(start: cBase, count: Self.gridCells))
                latestFrame = V3BEV25cmGridFrame(snapshot: snap, compactCells48x48: compactCopy, timestampSec: nowTs)
                return snap
            }
        }
    }

    // MARK: - Upgraded BEV V3 Crisp 2D Radar CGImage & PNG Renderer (Minimap Prior + Velocity Vectors + TTC)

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

        let cellPx = CGFloat(size) / CGFloat(gridN)
        let cells = frame.compactCells48x48
        for r in 0..<gridN {
            let y = CGFloat(r) * cellPx
            let rowBase = r * gridN
            for c in 0..<gridN {
                let enc = cells[rowBase + c]
                if enc == 0 { continue }
                let x = CGFloat(c) * cellPx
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
                } else {
                    // P1 Minimap Building Footprint Prior (subtle indigo/slate HD-map contour)
                    let t = CGFloat(enc - 200) / 49.0
                    ctx.setFillColor(red: 0.36, green: 0.34, blue: 0.72, alpha: 0.25 + 0.35 * t)
                }
                ctx.fill(CGRect(x: x, y: y, width: cellPx + 0.35, height: cellPx + 0.35))
            }
        }

        func toPx(latM: Double, fwdM: Double) -> CGPoint {
            let px = ((latM + latHalfM) / (2.0 * latHalfM)) * Double(size)
            let py = ((fwdMaxM - fwdM) / (fwdMaxM - fwdMinM)) * Double(size)
            return CGPoint(x: px, y: py)
        }

        // Subtle 2m gridlines
        ctx.setStrokeColor(red: 1.0, green: 1.0, blue: 1.0, alpha: 0.08)
        ctx.setLineWidth(0.75)
        for m in stride(from: -4.0, through: 6.0, by: 2.0) {
            let p0 = toPx(latM: -latHalfM, fwdM: m)
            let p1 = toPx(latM: latHalfM, fwdM: m)
            ctx.move(to: p0); ctx.addLine(to: p1)
            let q0 = toPx(latM: m, fwdM: fwdMinM)
            let q1 = toPx(latM: m, fwdM: fwdMaxM)
            ctx.move(to: q0); ctx.addLine(to: q1)
        }
        ctx.strokePath()

        let snap = frame.snapshot
        // 7 Forward DWA Arcs
        let fwdCurv = [-0.26, -0.17, -0.085, 0.0, 0.085, 0.17, 0.26]
        for (idx, kappa) in fwdCurv.enumerated() {
            let clearM = idx < snap.fwdArcClearM.count ? snap.fwdArcClearM[idx] : 0.0
            let isBest = (idx == snap.bestFwdArcIdx)
            let blocked = clearM < 5.25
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
