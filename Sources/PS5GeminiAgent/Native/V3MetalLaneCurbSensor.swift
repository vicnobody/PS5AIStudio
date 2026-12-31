// V3MetalLaneCurbSensor.swift — Stage-5 M4 Metal GPU 720p Lane & Curb Sensor (`obs.lane`),
// SemSeg Vehicle + Depth Traffic Sensor (`obs.traffic`), and 4-Point Minimap Route Types (`obs.route`).
// Runs strictly on the idle Apple M4 Metal GPU (< 0.35 ms) with zero per-frame Metal allocations,
// autoreleasepool hygiene, and automatic pure-CPU fallback when Metal is unavailable.
// CoreML models remain strictly `.cpuAndNeuralEngine` (0% Metal GPU).

import CoreML
import CoreVideo
import Foundation
import Metal

// MARK: - Stage-5 Observation Snapshots (`obs.lane`, `obs.traffic`, `obs.route`)

/// Stage-5 Metal GPU 720p Lane & Curb geometry (`ctx.obs.lane`).
public struct V3LaneSnapshot: Codable, Equatable, Sendable {
    /// Target right-hand lane center in signed screen coordinates `[-1, +1]` (`0 = centered`, `+ = right`, `- = left`).
    public let rightLaneX: Double
    /// Detected double-yellow centerline in signed screen coordinates `[-1, +1]` (`-1.0` when `yellowConf == 0`).
    public let yellowLineX: Double
    /// Double-yellow centerline confidence in `[0, 1]`.
    public let yellowConf: Double
    /// Normalized lane width as fraction of frame width in `[0, 1]`.
    public let laneWidth: Double
    /// Overall lane/curb geometry confidence in `[0, 1]`.
    public let laneConf: Double
    /// Bright-concrete sidewalk / curb intrusion risk in `[0, 1]` (`>= 0.55` triggers pull-back onto asphalt).
    public let onSidewalkRisk: Double
    /// Metal GPU kernel execution latency in milliseconds (`0.0` when skipped / CPU fallback).
    public let gpuMs: Double
    /// Stage-5.6.7: Adaptive Night-Only YCbCr Shadow-Lift blend in `[0, 1]` (`0.0` in daytime when `Y_road >= 0.22`; ramps smoothly to `1.0` for dark night `Y_road <= 0.10` strictly inside Metal/CPU lane extraction — raw clips & ANE untouched!).
    public let nightLiftBlend: Double

    public init(
        rightLaneX: Double = 0.0,
        yellowLineX: Double = -1.0,
        yellowConf: Double = 0.0,
        laneWidth: Double = 0.0,
        laneConf: Double = 0.0,
        onSidewalkRisk: Double = 0.0,
        gpuMs: Double = 0.0,
        nightLiftBlend: Double = 0.0
    ) {
        self.rightLaneX = rightLaneX.isFinite ? max(-1.0, min(1.0, rightLaneX)) : 0.0
        self.yellowLineX = yellowLineX.isFinite ? max(-1.0, min(1.0, yellowLineX)) : -1.0
        self.yellowConf = yellowConf.isFinite ? max(0.0, min(1.0, yellowConf)) : 0.0
        self.laneWidth = laneWidth.isFinite ? max(0.0, min(1.0, laneWidth)) : 0.0
        self.laneConf = laneConf.isFinite ? max(0.0, min(1.0, laneConf)) : 0.0
        self.onSidewalkRisk = onSidewalkRisk.isFinite ? max(0.0, min(1.0, onSidewalkRisk)) : 0.0
        self.gpuMs = gpuMs.isFinite ? max(0.0, gpuMs) : 0.0
        self.nightLiftBlend = nightLiftBlend.isFinite ? max(0.0, min(1.0, nightLiftBlend)) : 0.0
    }

    private enum CodingKeys: String, CodingKey {
        case rightLaneX, yellowLineX, yellowConf, laneWidth, laneConf, onSidewalkRisk, gpuMs, nightLiftBlend
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        self.init(
            rightLaneX: try c.decodeIfPresent(Double.self, forKey: .rightLaneX) ?? 0.0,
            yellowLineX: try c.decodeIfPresent(Double.self, forKey: .yellowLineX) ?? -1.0,
            yellowConf: try c.decodeIfPresent(Double.self, forKey: .yellowConf) ?? 0.0,
            laneWidth: try c.decodeIfPresent(Double.self, forKey: .laneWidth) ?? 0.0,
            laneConf: try c.decodeIfPresent(Double.self, forKey: .laneConf) ?? 0.0,
            onSidewalkRisk: try c.decodeIfPresent(Double.self, forKey: .onSidewalkRisk) ?? 0.0,
            gpuMs: try c.decodeIfPresent(Double.self, forKey: .gpuMs) ?? 0.0,
            nightLiftBlend: try c.decodeIfPresent(Double.self, forKey: .nightLiftBlend) ?? 0.0
        )
    }

    public static let empty = V3LaneSnapshot()

    public func toDictionary() -> [String: Any] {
        [
            "rightLaneX": (rightLaneX * 1000.0).rounded() / 1000.0,
            "yellowLineX": (yellowLineX * 1000.0).rounded() / 1000.0,
            "yellowConf": (yellowConf * 1000.0).rounded() / 1000.0,
            "laneWidth": (laneWidth * 1000.0).rounded() / 1000.0,
            "laneConf": (laneConf * 1000.0).rounded() / 1000.0,
            "onSidewalkRisk": (onSidewalkRisk * 1000.0).rounded() / 1000.0,
            "gpuMs": (gpuMs * 1000.0).rounded() / 1000.0,
            "nightLiftBlend": (nightLiftBlend * 1000.0).rounded() / 1000.0
        ]
    }
}

/// Stage-5 Lead Vehicle ACC tracking snapshot (`ctx.obs.traffic.leadCar`).
public struct V3LeadCarSnapshot: Codable, Equatable, Sendable {
    public let present: Bool
    /// Signed horizontal center in `[-1, +1]` (`0 = dead ahead`, `- = left`, `+ = right`).
    public let cx: Double
    /// Normalized horizontal width in `[0, 1]` (fraction of frame width).
    public let width: Double
    /// Forward clearance distance in `[0, 1]` (`0 = imminent collision`, `1 = far / none`; `1 - nearness`).
    public let dist: Double
    /// Causal temporal closing rate in `[-1, +1]` (`> 0` approaching, `< 0` receding, `0` on first frame / target switch).
    public let closingRate: Double

    public init(
        present: Bool = false,
        cx: Double = 0.0,
        width: Double = 0.0,
        dist: Double = 1.0,
        closingRate: Double = 0.0
    ) {
        self.present = present
        self.cx = cx.isFinite ? max(-1.0, min(1.0, cx)) : 0.0
        self.width = width.isFinite ? max(0.0, min(1.0, width)) : 0.0
        self.dist = dist.isFinite ? max(0.0, min(1.0, dist)) : 1.0
        self.closingRate = closingRate.isFinite ? max(-1.0, min(1.0, closingRate)) : 0.0
    }

    public static let empty = V3LeadCarSnapshot()

    public func toDictionary() -> [String: Any] {
        [
            "present": present,
            "cx": (cx * 1000.0).rounded() / 1000.0,
            "width": (width * 1000.0).rounded() / 1000.0,
            "dist": (dist * 1000.0).rounded() / 1000.0,
            "closingRate": (closingRate * 1000.0).rounded() / 1000.0
        ]
    }
}

/// Stage-5.3 Individual Non-Ego Vehicle Blob (`ctx.obs.traffic.cars[i]`).
public struct V3CarBlobSnapshot: Codable, Equatable, Sendable {
    /// Signed horizontal center in `[-1, +1]` (`0 = screen center`).
    public let cx: Double
    /// Normalized vertical center in `[0, 1]` (`0 = top, 1 = bottom`).
    public let cy: Double
    /// Normalized bounding box width in `[0, 1]`.
    public let w: Double
    /// Normalized bounding box height in `[0, 1]`.
    public let h: Double
    /// Clearance distance in `[0, 1]` (`1 - p85_nearness`: `0 = imminent, 1 = far`).
    public let dist: Double
    /// Fraction of `72x128` grid occupied by this vehicle blob in `[0, 1]`.
    public let area: Double
    /// Causal horizontal velocity `d(cx)/dt` in `[-2, +2]` via nearest prior blob (`0.0` on first appearance).
    public let relVx: Double
    /// True when `|relVx| < 0.18 && area >= 0.008` (stationary / parked vehicle).
    public let isParked: Bool
    /// Stage-5.6.1: Normalized bbox height (`= h`) in `[0, 1]`.
    public let heightFrac: Double
    /// Stage-5.6.1: Normalized top edge (`minY / gh`) in `[0, 1]` (smaller = taller roof reaching higher).
    public let topY: Double
    /// Stage-5.6.1: Pixel-corrected 16:9 aspect ratio `(w * 16) / (h * 9)`.
    public let aspectRatio: Double
    /// Stage-5.6.1: Fraction of this vehicle blob's `SemSeg Vehicle` pixels matching crimson/red body paint.
    public let redFrac: Double
    /// Stage-5.6.1: Fraction of this vehicle blob's `SemSeg Vehicle` pixels matching yellow heavy-equipment paint.
    public let yellowFrac: Double
    /// Stage-5.6.1 + BEV V3.8r (#2916 P0 #1): Perspective- & aspect-ratio-aware oversized commercial truck/semi flag
    /// (preserves close wide passenger SUVs/sedans while catching close towering/boxy trucks & far broadside semis).
    public let isOversizedCommercial: Bool
    /// Stage-5.6.1: True for yellow bulldozers, forklifts, yellow tour boats (`yellowFrac >= 0.18`).
    public let isYellowHeavyEquip: Bool
    /// Stage-5.6.1: True when crimson/red SUV profile threatens the user's own registered Red SUV (`redFrac >= 0.18 && (aspectRatio < 1.45 || heightFrac >= 0.20)`).
    public let isOwnRedSuvRisk: Bool
    /// Stage-5.6.1: True ONLY for stealable street sedan candidates (`!isOversizedCommercial && !isYellowHeavyEquip && !isOwnRedSuvRisk`).
    public let isSedanCandidate: Bool

    /// BEV V3.8r (#2916 P0 #1): Perspective- & aspect-ratio-aware commercial box-truck / semi classifier.
    /// - Close range (`dist < 0.35`): NEVER flags wide horizontal luxury SUVs / sedans (`aspectRatio >= 1.75 && topY > 0.16`,
    ///   e.g. `E336 c02` Escalade, `c03` Black SUV / G-Wagon); ONLY flags towering trucks touching the top edge
    ///   (`topY <= 0.14 && heightFrac >= 0.55`) or narrow tall boxy trucks (`aspectRatio < 1.35 && topY <= 0.30 && heightFrac >= 0.34`).
    /// - Medium/far range (`dist >= 0.35`): requires boxy commercial aspect (`aspectRatio < 1.75`) for standard height/topY
    ///   triggers so wide/merged sedans (`E336 c04`: `ar=1.81..3.00, topY=0.319`) are NEVER flagged, while still catching
    ///   towering broadside semis/box trucks at far distance (`dist >= 0.55 && topY <= 0.24 && heightFrac >= 0.26 && area >= 0.050`, `E334 c01`).
    public static func classifyOversizedCommercial(
        heightFrac: Double,
        topY: Double,
        dist: Double,
        area: Double,
        aspectRatio: Double,
        topDownActive: Bool = false,
        hasDoorUnlockOcr: Bool = false
    ) -> Bool {
        // BEV V3.8w (#2989 P0 #1): Live door-unlock OCR (`複製鑰匙`/`鑰匙複製`/`勾門鎖`/`撬鎖`/`破窗`)
        // proves the close vehicle beside Jason (`dist < 0.35`) is stealable (18-wheelers NEVER show `複製鑰匙`!),
        // AND steep top-down cameras (`topDownActive == true`) right above a close sedan/SUV roof (`dist < 0.35 && area >= 0.15`,
        // e.g. `E341 c05` Silver Porsche Macan `topY=0.0, h=0.681, area=0.169..0.370`) MUST NEVER trigger commercial reject,
        // while preserving 99.2% (`493/497`) of `E339 c06` 18-wheeler blobs (`doorUnlockOcr=false, max area under td=0.143`)!
        if hasDoorUnlockOcr && dist < 0.35 {
            return false
        }
        if topDownActive && dist < 0.35 && area >= 0.15 {
            return false
        }
        // BEV V3.8u (#2964 P1 #3): Never exempt a towering rig touching the very top edge of the 720p frame
        // (`topY <= 0.02 && heightFrac >= 0.40`, e.g. `E339 c06` 18-wheeler semi-trailer `topY=0.0, h=0.403..0.486,
        // ar=1.37..1.94`) regardless of wide aspect ratio or close range! Verified `0` FPs on `13/13` GOLD sells & `E336` SUVs.
        if topY <= 0.02 && heightFrac >= 0.40 {
            return true
        }
        if dist < 0.35 {
            return (topY <= 0.14 && heightFrac >= 0.55)
                || (aspectRatio < 1.35 && topY <= 0.30 && heightFrac >= 0.34)
        }
        let boxyTall = (aspectRatio < 1.75) && (
            (topY <= 0.34 && heightFrac >= 0.24 && area >= 0.040)
                || (heightFrac >= 0.32 && topY <= 0.38)
                || (area >= 0.08 && aspectRatio < 1.05)
        )
        let farBroadsideTruck = (dist >= 0.55 && topY <= 0.24 && heightFrac >= 0.26 && area >= 0.050)
        return boxyTall || farBroadsideTruck
    }

    public init(
        cx: Double = 0.0,
        cy: Double = 0.5,
        w: Double = 0.0,
        h: Double = 0.0,
        dist: Double = 1.0,
        area: Double = 0.0,
        relVx: Double = 0.0,
        isParked: Bool = false,
        heightFrac: Double? = nil,
        topY: Double? = nil,
        aspectRatio: Double? = nil,
        redFrac: Double = 0.0,
        yellowFrac: Double = 0.0,
        isOversizedCommercial: Bool? = nil,
        isYellowHeavyEquip: Bool? = nil,
        isOwnRedSuvRisk: Bool? = nil,
        isSedanCandidate: Bool? = nil,
        topDownActive: Bool = false,
        hasDoorUnlockOcr: Bool = false
    ) {
        self.cx = cx.isFinite ? max(-1.0, min(1.0, cx)) : 0.0
        self.cy = cy.isFinite ? max(0.0, min(1.0, cy)) : 0.5
        self.w = w.isFinite ? max(0.0, min(1.0, w)) : 0.0
        self.h = h.isFinite ? max(0.0, min(1.0, h)) : 0.0
        self.dist = dist.isFinite ? max(0.0, min(1.0, dist)) : 1.0
        self.area = area.isFinite ? max(0.0, min(1.0, area)) : 0.0
        self.relVx = relVx.isFinite ? max(-2.0, min(2.0, relVx)) : 0.0
        self.isParked = isParked
        let hf = (heightFrac ?? self.h)
        self.heightFrac = hf.isFinite ? max(0.0, min(1.0, hf)) : 0.0
        let ty = topY ?? max(0.0, min(1.0, self.cy - self.h * 0.5))
        self.topY = ty.isFinite ? max(0.0, min(1.0, ty)) : 1.0
        let ar = aspectRatio ?? (self.h > 1e-4 ? (self.w * 16.0) / (self.h * 9.0) : 1.5)
        self.aspectRatio = ar.isFinite ? max(0.0, min(10.0, ar)) : 1.5
        self.redFrac = redFrac.isFinite ? max(0.0, min(1.0, redFrac)) : 0.0
        self.yellowFrac = yellowFrac.isFinite ? max(0.0, min(1.0, yellowFrac)) : 0.0
        let oversized = isOversizedCommercial ?? Self.classifyOversizedCommercial(
            heightFrac: self.heightFrac,
            topY: self.topY,
            dist: self.dist,
            area: self.area,
            aspectRatio: self.aspectRatio,
            topDownActive: topDownActive,
            hasDoorUnlockOcr: hasDoorUnlockOcr
        )
        let yellowEq = isYellowHeavyEquip ?? (self.yellowFrac >= 0.18)
        let ownRed = isOwnRedSuvRisk ?? (self.redFrac >= 0.18 && (self.aspectRatio < 1.45 || self.heightFrac >= 0.20))
        self.isOversizedCommercial = oversized
        self.isYellowHeavyEquip = yellowEq
        self.isOwnRedSuvRisk = ownRed
        // BEV V3.8w (#2989 P0 #3): Reject tiny `area < 0.015` wall vents / electrical boxes from `isSedanCandidate`!
        self.isSedanCandidate = isSedanCandidate ?? (!oversized && !yellowEq && !ownRed && (self.area >= 0.015))
    }

    private enum CodingKeys: String, CodingKey {
        case cx, cy, w, h, dist, area, relVx, isParked
        case heightFrac, topY, aspectRatio, redFrac, yellowFrac
        case isOversizedCommercial, isYellowHeavyEquip, isOwnRedSuvRisk, isSedanCandidate
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let cx = try c.decodeIfPresent(Double.self, forKey: .cx) ?? 0.0
        let cy = try c.decodeIfPresent(Double.self, forKey: .cy) ?? 0.5
        let w = try c.decodeIfPresent(Double.self, forKey: .w) ?? 0.0
        let h = try c.decodeIfPresent(Double.self, forKey: .h) ?? 0.0
        let dist = try c.decodeIfPresent(Double.self, forKey: .dist) ?? 1.0
        let area = try c.decodeIfPresent(Double.self, forKey: .area) ?? 0.0
        let relVx = try c.decodeIfPresent(Double.self, forKey: .relVx) ?? 0.0
        let isParked = try c.decodeIfPresent(Bool.self, forKey: .isParked) ?? false
        let heightFrac = try c.decodeIfPresent(Double.self, forKey: .heightFrac)
        let topY = try c.decodeIfPresent(Double.self, forKey: .topY)
        let aspectRatio = try c.decodeIfPresent(Double.self, forKey: .aspectRatio)
        let redFrac = try c.decodeIfPresent(Double.self, forKey: .redFrac) ?? 0.0
        let yellowFrac = try c.decodeIfPresent(Double.self, forKey: .yellowFrac) ?? 0.0
        let oversized = try c.decodeIfPresent(Bool.self, forKey: .isOversizedCommercial)
        let yellowEq = try c.decodeIfPresent(Bool.self, forKey: .isYellowHeavyEquip)
        let ownRed = try c.decodeIfPresent(Bool.self, forKey: .isOwnRedSuvRisk)
        let sedan = try c.decodeIfPresent(Bool.self, forKey: .isSedanCandidate)
        self.init(
            cx: cx, cy: cy, w: w, h: h, dist: dist, area: area, relVx: relVx, isParked: isParked,
            heightFrac: heightFrac, topY: topY, aspectRatio: aspectRatio, redFrac: redFrac, yellowFrac: yellowFrac,
            isOversizedCommercial: oversized, isYellowHeavyEquip: yellowEq, isOwnRedSuvRisk: ownRed, isSedanCandidate: sedan
        )
    }

    public func toDictionary() -> [String: Any] {
        [
            "cx": (cx * 1000.0).rounded() / 1000.0,
            "cy": (cy * 1000.0).rounded() / 1000.0,
            "w": (w * 1000.0).rounded() / 1000.0,
            "h": (h * 1000.0).rounded() / 1000.0,
            "dist": (dist * 1000.0).rounded() / 1000.0,
            "area": (area * 10000.0).rounded() / 10000.0,
            "relVx": (relVx * 1000.0).rounded() / 1000.0,
            "isParked": isParked,
            "heightFrac": (heightFrac * 1000.0).rounded() / 1000.0,
            "topY": (topY * 1000.0).rounded() / 1000.0,
            "aspectRatio": (aspectRatio * 1000.0).rounded() / 1000.0,
            "redFrac": (redFrac * 1000.0).rounded() / 1000.0,
            "yellowFrac": (yellowFrac * 1000.0).rounded() / 1000.0,
            "isOversizedCommercial": isOversizedCommercial,
            "isYellowHeavyEquip": isYellowHeavyEquip,
            "isOwnRedSuvRisk": isOwnRedSuvRisk,
            "isSedanCandidate": isSedanCandidate
        ]
    }
}

/// Stage-5.6.1 Seated Chase-Cam Ego Vehicle Profile (`ctx.obs.traffic.egoVehicle`).
/// Enables instant (`< 0.5s`) bailout if the agent accidentally boards a box truck, bulldozer, or the user's registered Red SUV.
public struct V3EgoVehicleSnapshot: Codable, Equatable, Sendable {
    public let egoTallBoxy: Bool
    public let egoRedFrac: Double
    public let egoYellowFrac: Double
    public let egoYellowHeavy: Bool
    public let egoOwnRedSuvRisk: Bool
    public let egoHeightFrac: Double
    public let egoTopY: Double

    public init(
        egoTallBoxy: Bool = false,
        egoRedFrac: Double = 0.0,
        egoYellowFrac: Double = 0.0,
        egoYellowHeavy: Bool? = nil,
        egoOwnRedSuvRisk: Bool = false,
        egoHeightFrac: Double = 0.0,
        egoTopY: Double = 1.0
    ) {
        self.egoTallBoxy = egoTallBoxy
        self.egoRedFrac = egoRedFrac.isFinite ? max(0.0, min(1.0, egoRedFrac)) : 0.0
        self.egoYellowFrac = egoYellowFrac.isFinite ? max(0.0, min(1.0, egoYellowFrac)) : 0.0
        self.egoYellowHeavy = egoYellowHeavy ?? (self.egoYellowFrac >= 0.16)
        self.egoOwnRedSuvRisk = egoOwnRedSuvRisk
        self.egoHeightFrac = egoHeightFrac.isFinite ? max(0.0, min(1.0, egoHeightFrac)) : 0.0
        self.egoTopY = egoTopY.isFinite ? max(0.0, min(1.0, egoTopY)) : 1.0
    }

    public static let empty = V3EgoVehicleSnapshot()

    public func toDictionary() -> [String: Any] {
        [
            "egoTallBoxy": egoTallBoxy,
            "egoRedFrac": (egoRedFrac * 1000.0).rounded() / 1000.0,
            "egoYellowFrac": (egoYellowFrac * 1000.0).rounded() / 1000.0,
            "egoYellowHeavy": egoYellowHeavy,
            "egoOwnRedSuvRisk": egoOwnRedSuvRisk,
            "egoHeightFrac": (egoHeightFrac * 1000.0).rounded() / 1000.0,
            "egoTopY": (egoTopY * 1000.0).rounded() / 1000.0
        ]
    }
}

/// Stage-5.3 / 5.6.1 On-Foot Stealable Parked-Sedan Target (`ctx.obs.traffic.parkedCarTarget`).
public struct V3ParkedCarTargetSnapshot: Codable, Equatable, Sendable {
    public let present: Bool
    public let cx: Double
    public let dist: Double
    public let area: Double
    /// True when ONLY fast horizontal pass-by vehicles (`|relVx| >= 0.30`) are visible (avoid sprinting into traffic!).
    public let isMovingFast: Bool
    /// Stage-5.6.1 Sedan-only & own-Red-SUV protection metadata.
    public let isSedanCandidate: Bool
    public let isOversizedCommercial: Bool
    public let isYellowHeavyEquip: Bool
    public let isOwnRedSuvRisk: Bool
    public let redFrac: Double
    public let yellowFrac: Double

    public init(
        present: Bool = false,
        cx: Double = 0.0,
        dist: Double = 1.0,
        area: Double = 0.0,
        isMovingFast: Bool = false,
        isSedanCandidate: Bool = false,
        isOversizedCommercial: Bool = false,
        isYellowHeavyEquip: Bool = false,
        isOwnRedSuvRisk: Bool = false,
        redFrac: Double = 0.0,
        yellowFrac: Double = 0.0
    ) {
        self.present = present
        self.cx = cx.isFinite ? max(-1.0, min(1.0, cx)) : 0.0
        self.dist = dist.isFinite ? max(0.0, min(1.0, dist)) : 1.0
        self.area = area.isFinite ? max(0.0, min(1.0, area)) : 0.0
        self.isMovingFast = isMovingFast
        self.isSedanCandidate = isSedanCandidate
        self.isOversizedCommercial = isOversizedCommercial
        self.isYellowHeavyEquip = isYellowHeavyEquip
        self.isOwnRedSuvRisk = isOwnRedSuvRisk
        self.redFrac = redFrac.isFinite ? max(0.0, min(1.0, redFrac)) : 0.0
        self.yellowFrac = yellowFrac.isFinite ? max(0.0, min(1.0, yellowFrac)) : 0.0
    }

    private enum CodingKeys: String, CodingKey {
        case present, cx, dist, area, isMovingFast
        case isSedanCandidate, isOversizedCommercial, isYellowHeavyEquip, isOwnRedSuvRisk, redFrac, yellowFrac
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        self.init(
            present: try c.decodeIfPresent(Bool.self, forKey: .present) ?? false,
            cx: try c.decodeIfPresent(Double.self, forKey: .cx) ?? 0.0,
            dist: try c.decodeIfPresent(Double.self, forKey: .dist) ?? 1.0,
            area: try c.decodeIfPresent(Double.self, forKey: .area) ?? 0.0,
            isMovingFast: try c.decodeIfPresent(Bool.self, forKey: .isMovingFast) ?? false,
            isSedanCandidate: try c.decodeIfPresent(Bool.self, forKey: .isSedanCandidate) ?? false,
            isOversizedCommercial: try c.decodeIfPresent(Bool.self, forKey: .isOversizedCommercial) ?? false,
            isYellowHeavyEquip: try c.decodeIfPresent(Bool.self, forKey: .isYellowHeavyEquip) ?? false,
            isOwnRedSuvRisk: try c.decodeIfPresent(Bool.self, forKey: .isOwnRedSuvRisk) ?? false,
            redFrac: try c.decodeIfPresent(Double.self, forKey: .redFrac) ?? 0.0,
            yellowFrac: try c.decodeIfPresent(Double.self, forKey: .yellowFrac) ?? 0.0
        )
    }

    public static let empty = V3ParkedCarTargetSnapshot()

    public func toDictionary() -> [String: Any] {
        [
            "present": present,
            "cx": (cx * 1000.0).rounded() / 1000.0,
            "dist": (dist * 1000.0).rounded() / 1000.0,
            "area": (area * 10000.0).rounded() / 10000.0,
            "isMovingFast": isMovingFast,
            "isSedanCandidate": isSedanCandidate,
            "isOversizedCommercial": isOversizedCommercial,
            "isYellowHeavyEquip": isYellowHeavyEquip,
            "isOwnRedSuvRisk": isOwnRedSuvRisk,
            "redFrac": (redFrac * 1000.0).rounded() / 1000.0,
            "yellowFrac": (yellowFrac * 1000.0).rounded() / 1000.0
        ]
    }
}

/// Stage-5 + Stage-5.3 + Stage-5.6.1 SemSeg `Vehicle` + Depth Traffic & Sedan Classifier (`ctx.obs.traffic`).
public struct V3TrafficSnapshot: Codable, Equatable, Sendable {
    /// 9 horizontal windshield bins (`x in [10%..90%]`, `y in [28%..68%]`), p90 nearness of non-ego `Vehicle` pixels in `[0, 1]`.
    public let vehProx9: [Double]
    public let leadCar: V3LeadCarSnapshot
    /// `[leftFree, centerFree, rightFree]` fused from `vehProx9`, `poleProx9`, `corridorDepth9`, `corridorRoad9` + lower-band Road SemSeg.
    public let openLaneMask: [Bool]
    /// Stage-5.3/5.6.1: up to Top-6 non-ego `SemSeg Vehicle` connected-component blobs with causal `relVx`, `isParked` & sedan/own-SUV classification.
    public let cars: [V3CarBlobSnapshot]
    /// Stage-5.3: lower-left (`x:[0..24%], y:[54..94%]`, excl. minimap) blind-spot collision proximity in `[0, 1]`.
    public let blindSpotLeft: Double
    /// Stage-5.3: lower-right (`x:[76..100%], y:[54..94%]`) blind-spot collision proximity in `[0, 1]`.
    public let blindSpotRight: Double
    /// Stage-5.3/5.6.1: best slow/stationary stealable SEDAN target for `on_foot` approach (hard-skips box trucks, bulldozers & own Red SUV!).
    public let parkedCarTarget: V3ParkedCarTargetSnapshot
    /// Stage-5.3: true when `egoCarCoverage >= 0.25` (cross-modal seated-vehicle latch reinforcing `s1`).
    public let egoCarVisible: Bool
    /// Stage-5.3: `SemSeg Vehicle` fraction inside chase-cam ego box (`x:[34..66%], y:[58..92%]`) in `[0, 1]`.
    public let egoCarCoverage: Double
    /// Stage-5.6.1: Seated chase-cam ego vehicle classification (`egoTallBoxy`, `egoRedFrac`, `egoYellowFrac`, `egoYellowHeavy`, `egoOwnRedSuvRisk`).
    public let egoVehicle: V3EgoVehicleSnapshot

    public init(
        vehProx9: [Double] = Array(repeating: 0.0, count: 9),
        leadCar: V3LeadCarSnapshot = .empty,
        openLaneMask: [Bool] = [true, true, true],
        cars: [V3CarBlobSnapshot] = [],
        blindSpotLeft: Double = 0.0,
        blindSpotRight: Double = 0.0,
        parkedCarTarget: V3ParkedCarTargetSnapshot = .empty,
        egoCarVisible: Bool = false,
        egoCarCoverage: Double = 0.0,
        egoVehicle: V3EgoVehicleSnapshot = .empty
    ) {
        self.vehProx9 = (vehProx9.count == 9 ? vehProx9 : Array(repeating: 0.0, count: 9)).map {
            $0.isFinite ? max(0.0, min(1.0, $0)) : 0.0
        }
        self.leadCar = leadCar
        self.openLaneMask = openLaneMask.count == 3 ? openLaneMask : [true, true, true]
        self.cars = Array(cars.prefix(6))
        self.blindSpotLeft = blindSpotLeft.isFinite ? max(0.0, min(1.0, blindSpotLeft)) : 0.0
        self.blindSpotRight = blindSpotRight.isFinite ? max(0.0, min(1.0, blindSpotRight)) : 0.0
        self.parkedCarTarget = parkedCarTarget
        self.egoCarVisible = egoCarVisible
        self.egoCarCoverage = egoCarCoverage.isFinite ? max(0.0, min(1.0, egoCarCoverage)) : 0.0
        self.egoVehicle = egoVehicle
    }

    private enum CodingKeys: String, CodingKey {
        case vehProx9, leadCar, openLaneMask
        case cars, blindSpotLeft, blindSpotRight, parkedCarTarget, egoCarVisible, egoCarCoverage, egoVehicle
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let vp9 = try c.decodeIfPresent([Double].self, forKey: .vehProx9) ?? Array(repeating: 0.0, count: 9)
        let lc = try c.decodeIfPresent(V3LeadCarSnapshot.self, forKey: .leadCar) ?? .empty
        let olm = try c.decodeIfPresent([Bool].self, forKey: .openLaneMask) ?? [true, true, true]
        let cars = try c.decodeIfPresent([V3CarBlobSnapshot].self, forKey: .cars) ?? []
        let bsL = try c.decodeIfPresent(Double.self, forKey: .blindSpotLeft) ?? 0.0
        let bsR = try c.decodeIfPresent(Double.self, forKey: .blindSpotRight) ?? 0.0
        let pct = try c.decodeIfPresent(V3ParkedCarTargetSnapshot.self, forKey: .parkedCarTarget) ?? .empty
        let eVis = try c.decodeIfPresent(Bool.self, forKey: .egoCarVisible) ?? false
        let eCov = try c.decodeIfPresent(Double.self, forKey: .egoCarCoverage) ?? 0.0
        let eVeh = try c.decodeIfPresent(V3EgoVehicleSnapshot.self, forKey: .egoVehicle) ?? .empty
        self.init(
            vehProx9: vp9, leadCar: lc, openLaneMask: olm,
            cars: cars, blindSpotLeft: bsL, blindSpotRight: bsR,
            parkedCarTarget: pct, egoCarVisible: eVis, egoCarCoverage: eCov, egoVehicle: eVeh
        )
    }

    public static let empty = V3TrafficSnapshot()

    public func toDictionary() -> [String: Any] {
        [
            "vehProx9": vehProx9.map { ($0 * 1000.0).rounded() / 1000.0 },
            "leadCar": leadCar.toDictionary(),
            "openLaneMask": openLaneMask,
            "cars": cars.map { $0.toDictionary() },
            "blindSpotLeft": (blindSpotLeft * 1000.0).rounded() / 1000.0,
            "blindSpotRight": (blindSpotRight * 1000.0).rounded() / 1000.0,
            "parkedCarTarget": parkedCarTarget.toDictionary(),
            "egoCarVisible": egoCarVisible,
            "egoCarCoverage": (egoCarCoverage * 1000.0).rounded() / 1000.0,
            "egoVehicle": egoVehicle.toDictionary()
        ]
    }
}

/// Stage-5 / 5.6.1 Minimap 4-Point Lookahead + Destination Lock + Personal Vehicle Icon Radar (`ctx.obs.route`).
public struct V3RouteSnapshot: Codable, Equatable, Sendable {
    public let active: Bool
    /// 4 radial lookahead steers `[s10, s25, s50, s80]` in `[-1, +1]` at ~10%, 25%, 50%, 80% of forward minimap span.
    public let steer4: [Double]
    /// Signed upcoming bend angle in degrees `[-180, +180]` (`+ = right turn`, `- = left turn`, `0 = straight`).
    public let turnAheadDeg: Double
    /// True when the active GPS route terminus or Pay 'n' Spray destination icon lies inside the minimap interior.
    public let destInMinimap: Bool
    /// Heading-corrected normalized steering bearing toward destination in `[-1, +1]`.
    public let destBearing: Double
    /// Normalized distance from player arrow to destination in `[0, 1]` (`< 0.35` = garage entry zone; `1.0` when absent).
    public let destDistNorm: Double
    /// Stage-5.6.4b: True when the detected Pay 'n' Spray `[spray]` icon carries the white top-right cooldown clock badge (`🕒`, branch temporarily cannot buy cars).
    public let destOnCooldown: Bool
    /// Stage-5.6.1: True when the player's own registered personal vehicle icon (`🚗` / cyan-green car glyph) is visible on the minimap.
    public let personalCarVisible: Bool
    /// Stage-5.6.1: Normalized distance from player arrow to the personal vehicle icon in `[0, 1]` (`1.0` when absent).
    public let personalCarDistNorm: Double
    /// Stage-5.6.1: Heading-corrected normalized bearing `[-1, +1]` toward the personal vehicle icon (`0.0` when absent).
    public let personalCarBearing: Double

    public init(
        active: Bool = false,
        steer4: [Double] = [0.0, 0.0, 0.0, 0.0],
        turnAheadDeg: Double = 0.0,
        destInMinimap: Bool = false,
        destBearing: Double = 0.0,
        destDistNorm: Double = 1.0,
        destOnCooldown: Bool = false,
        personalCarVisible: Bool = false,
        personalCarDistNorm: Double = 1.0,
        personalCarBearing: Double = 0.0
    ) {
        self.active = active
        self.steer4 = (steer4.count == 4 ? steer4 : [0.0, 0.0, 0.0, 0.0]).map {
            $0.isFinite ? max(-1.0, min(1.0, $0)) : 0.0
        }
        self.turnAheadDeg = turnAheadDeg.isFinite ? max(-180.0, min(180.0, turnAheadDeg)) : 0.0
        self.destInMinimap = destInMinimap
        self.destBearing = destBearing.isFinite ? max(-1.0, min(1.0, destBearing)) : 0.0
        self.destDistNorm = destDistNorm.isFinite ? max(0.0, min(1.0, destDistNorm)) : 1.0
        self.destOnCooldown = destOnCooldown
        self.personalCarVisible = personalCarVisible
        self.personalCarDistNorm = personalCarDistNorm.isFinite ? max(0.0, min(1.0, personalCarDistNorm)) : 1.0
        self.personalCarBearing = personalCarBearing.isFinite ? max(-1.0, min(1.0, personalCarBearing)) : 0.0
    }

    private enum CodingKeys: String, CodingKey {
        case active, steer4, turnAheadDeg, destInMinimap, destBearing, destDistNorm, destOnCooldown
        case personalCarVisible, personalCarDistNorm, personalCarBearing
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        self.init(
            active: try c.decodeIfPresent(Bool.self, forKey: .active) ?? false,
            steer4: try c.decodeIfPresent([Double].self, forKey: .steer4) ?? [0.0, 0.0, 0.0, 0.0],
            turnAheadDeg: try c.decodeIfPresent(Double.self, forKey: .turnAheadDeg) ?? 0.0,
            destInMinimap: try c.decodeIfPresent(Bool.self, forKey: .destInMinimap) ?? false,
            destBearing: try c.decodeIfPresent(Double.self, forKey: .destBearing) ?? 0.0,
            destDistNorm: try c.decodeIfPresent(Double.self, forKey: .destDistNorm) ?? 1.0,
            destOnCooldown: try c.decodeIfPresent(Bool.self, forKey: .destOnCooldown) ?? false,
            personalCarVisible: try c.decodeIfPresent(Bool.self, forKey: .personalCarVisible) ?? false,
            personalCarDistNorm: try c.decodeIfPresent(Double.self, forKey: .personalCarDistNorm) ?? 1.0,
            personalCarBearing: try c.decodeIfPresent(Double.self, forKey: .personalCarBearing) ?? 0.0
        )
    }

    public static let empty = V3RouteSnapshot()

    public func toDictionary() -> [String: Any] {
        [
            "active": active,
            "steer4": steer4.map { ($0 * 1000.0).rounded() / 1000.0 },
            "turnAheadDeg": (turnAheadDeg * 10.0).rounded() / 10.0,
            "destInMinimap": destInMinimap,
            "destBearing": (destBearing * 1000.0).rounded() / 1000.0,
            "destDistNorm": (destDistNorm * 1000.0).rounded() / 1000.0,
            "destOnCooldown": destOnCooldown,
            "personalCarVisible": personalCarVisible,
            "personalCarDistNorm": (personalCarDistNorm * 1000.0).rounded() / 1000.0,
            "personalCarBearing": (personalCarBearing * 1000.0).rounded() / 1000.0
        ]
    }
}

/// Stage-5.2 Minimap Water & Road Radar (`ctx.obs.minimapGeo`, `< 0.03 ms` CPU):
/// Classifies cyan-blue river/ocean water vs neutral light-gray drivable roads/land around the player arrow,
/// suppressing `landConf` to `0.0` during red/blue police minimap flashes.
public struct V3MinimapGeoSnapshot: Codable, Equatable, Sendable {
    public let waterAhead: Double
    public let waterLeft: Double
    public let waterRight: Double
    public let roadAhead: Double
    /// Heading-corrected steer in `[-1, +1]` pointing toward nearest/strongest dry land & road away from water.
    public let landBearing: Double
    /// Overall minimap water/land radar confidence in `[0, 1]` (`0.0` during police red/blue flash or non-minimap screens).
    public let landConf: Double

    public init(
        waterAhead: Double = 0.0,
        waterLeft: Double = 0.0,
        waterRight: Double = 0.0,
        roadAhead: Double = 0.0,
        landBearing: Double = 0.0,
        landConf: Double = 0.0
    ) {
        self.waterAhead = waterAhead.isFinite ? max(0.0, min(1.0, waterAhead)) : 0.0
        self.waterLeft = waterLeft.isFinite ? max(0.0, min(1.0, waterLeft)) : 0.0
        self.waterRight = waterRight.isFinite ? max(0.0, min(1.0, waterRight)) : 0.0
        self.roadAhead = roadAhead.isFinite ? max(0.0, min(1.0, roadAhead)) : 0.0
        self.landBearing = landBearing.isFinite ? max(-1.0, min(1.0, landBearing)) : 0.0
        self.landConf = landConf.isFinite ? max(0.0, min(1.0, landConf)) : 0.0
    }

    public static let empty = V3MinimapGeoSnapshot()

    public func toDictionary() -> [String: Any] {
        [
            "waterAhead": (waterAhead * 1000.0).rounded() / 1000.0,
            "waterLeft": (waterLeft * 1000.0).rounded() / 1000.0,
            "waterRight": (waterRight * 1000.0).rounded() / 1000.0,
            "roadAhead": (roadAhead * 1000.0).rounded() / 1000.0,
            "landBearing": (landBearing * 1000.0).rounded() / 1000.0,
            "landConf": (landConf * 1000.0).rounded() / 1000.0
        ]
    }
}

// MARK: - Stateful Causal Traffic Tracker (< 0.04 ms CPU)

/// Stateful causal lead-vehicle tracker computing `V3TrafficSnapshot` from `VisionV31` `sem_logits` (`class 3 = Vehicle`),
/// `depth`, `poleProx9`, `corridorDepth9`, and `corridorRoad9` in `< 0.04 ms` CPU.
public struct V3TrafficTracker: Sendable {
    private struct PriorCarBlob: Sendable {
        let cx: Double
        let cy: Double
        let dist: Double
        let emaVx: Double
    }

    private static let blobGridW: Int = 128
    private static let blobGridH: Int = 72
    private static let blobGridCount: Int = 128 * 72

    private var hasPrevLead: Bool = false
    private var prevLeadDist: Double = 1.0
    private var prevLeadCx: Double = 0.0
    private var prevTs: TimeInterval = 0.0
    private var closingRateEma: Double = 0.0
    /// Stage-5.2: latest lower-band `[left, center, right]` raw SemSeg `Road` fractions for sunlit sidewalk fusion.
    public private(set) var lastSectorRoadFrac: [Double] = [0.0, 0.0, 0.0]
    /// Stage-5.3: preallocated `72x128` scratch buffers (zero per-frame heap allocation) & causal blob history.
    private var blobMask = [UInt8](repeating: 0, count: 128 * 72)
    private var blobDepth = [Float](repeating: 0.0, count: 128 * 72)
    private var bfsQueue = [Int32](repeating: 0, count: 128 * 72)
    private var priorBlobs: [PriorCarBlob] = []

    public init() {}

    public mutating func reset() {
        hasPrevLead = false
        prevLeadDist = 1.0
        prevLeadCx = 0.0
        prevTs = 0.0
        closingRateEma = 0.0
        lastSectorRoadFrac = [0.0, 0.0, 0.0]
        priorBlobs.removeAll(keepingCapacity: true)
    }

    /// Computes stateless `vehProx9`, lead car geometry (`cx`, `width`, `dist`), `openLaneMask`, and lower-band `sectorRoadFrac`.
    public static func computeTrafficFrame(
        depthArr: MLMultiArray?,
        semArr: MLMultiArray?,
        poleProx9: [Double],
        corridorDepth9: [Double],
        corridorRoad9: [Double],
        maskEgoVehicle: Bool = true
    ) -> (vehProx9: [Double], leadPresent: Bool, leadCx: Double, leadWidth: Double, leadDist: Double, openLaneMask: [Bool], sectorRoadFrac: [Double]) {
        let safePole = poleProx9.count == 9 ? poleProx9 : Array(repeating: 0.0, count: 9)
        let safeDepth = corridorDepth9.count == 9 ? corridorDepth9 : Array(repeating: 0.85, count: 9)
        let safeRoad = corridorRoad9.count == 9 ? corridorRoad9 : Array(repeating: 0.5, count: 9)

        func buildOpenMask(_ vp9: [Double], sectorRoadFrac: [Double]?) -> [Bool] {
            var mask = [true, true, true]
            for sec in 0..<3 {
                let b0 = sec * 3
                let b1 = b0 + 3
                var maxVeh = 0.0
                var maxPole = 0.0
                var minDepth = 1.0
                var roadSum = 0.0
                var maxRoad = 0.0
                for b in b0..<b1 {
                    if vp9[b] > maxVeh { maxVeh = vp9[b] }
                    if safePole[b] > maxPole { maxPole = safePole[b] }
                    if safeDepth[b] < minDepth { minDepth = safeDepth[b] }
                    roadSum += safeRoad[b]
                    if safeRoad[b] > maxRoad { maxRoad = safeRoad[b] }
                }
                let roadOk: Bool
                if let srf = sectorRoadFrac, srf.count == 3 {
                    // Stage-5.1: gate drivable road on raw lower-band Road class fraction (>= 0.16)
                    // so sky/buildings above horizon zeroing corridorRoad9 never false-block open streets!
                    roadOk = (srf[sec] >= 0.16) || (maxRoad >= 0.20)
                } else {
                    roadOk = (roadSum / 3.0) >= 0.22
                }
                mask[sec] = (maxVeh < 0.58) && (maxPole < 0.60) && (minDepth > 0.28) && roadOk
            }
            return mask
        }

        let emptyVeh9 = Array(repeating: 0.0, count: 9)
        let emptySecRoad = [0.0, 0.0, 0.0]
        guard let dArr = depthArr, let sArr = semArr else {
            return (emptyVeh9, false, 0.0, 0.0, 1.0, buildOpenMask(emptyVeh9, sectorRoadFrac: nil), emptySecRoad)
        }
        let dRank = dArr.shape.count
        let sRank = sArr.shape.count
        guard dRank >= 2, sRank >= 3 else {
            return (emptyVeh9, false, 0.0, 0.0, 1.0, buildOpenMask(emptyVeh9, sectorRoadFrac: nil), emptySecRoad)
        }
        let dH = dArr.shape[dRank - 2].intValue
        let dW = dArr.shape[dRank - 1].intValue
        let sC = sArr.shape[sRank - 3].intValue
        let sH = sArr.shape[sRank - 2].intValue
        let sW = sArr.shape[sRank - 1].intValue
        guard dH >= 8, dW >= 18, sC >= 4, sH >= 8, sW >= 18 else {
            return (emptyVeh9, false, 0.0, 0.0, 1.0, buildOpenMask(emptyVeh9, sectorRoadFrac: nil), emptySecRoad)
        }

        let numClasses = min(8, sC)
        let dSH = dArr.strides[dRank - 2].intValue
        let dSW = dArr.strides[dRank - 1].intValue
        let sSC = sArr.strides[sRank - 3].intValue
        let sSH = sArr.strides[sRank - 2].intValue
        let sSW = sArr.strides[sRank - 1].intValue
        let sameDims = (dH == sH && dW == sW)

        let readDepth: (Int) -> Double
        switch dArr.dataType {
        case .float16:
            let p = dArr.dataPointer.bindMemory(to: Float16.self, capacity: dArr.count)
            readDepth = { Double(p[$0]) }
        case .float32:
            let p = dArr.dataPointer.bindMemory(to: Float.self, capacity: dArr.count)
            readDepth = { Double(p[$0]) }
        case .double:
            let p = dArr.dataPointer.bindMemory(to: Double.self, capacity: dArr.count)
            readDepth = { p[$0] }
        default:
            return (emptyVeh9, false, 0.0, 0.0, 1.0, buildOpenMask(emptyVeh9, sectorRoadFrac: nil), emptySecRoad)
        }

        let readSemClass: (Int) -> Int
        switch sArr.dataType {
        case .float16:
            let p = sArr.dataPointer.bindMemory(to: Float16.self, capacity: sArr.count)
            readSemClass = { pxBase in
                var bestC = 0
                var bestV = p[pxBase]
                for c in 1..<numClasses {
                    let v = p[c * sSC + pxBase]
                    if v > bestV { bestV = v; bestC = c }
                }
                return bestC
            }
        case .float32:
            let p = sArr.dataPointer.bindMemory(to: Float.self, capacity: sArr.count)
            readSemClass = { pxBase in
                var bestC = 0
                var bestV = p[pxBase]
                for c in 1..<numClasses {
                    let v = p[c * sSC + pxBase]
                    if v > bestV { bestV = v; bestC = c }
                }
                return bestC
            }
        case .double:
            let p = sArr.dataPointer.bindMemory(to: Double.self, capacity: sArr.count)
            readSemClass = { pxBase in
                var bestC = 0
                var bestV = p[pxBase]
                for c in 1..<numClasses {
                    let v = p[c * sSC + pxBase]
                    if v > bestV { bestV = v; bestC = c }
                }
                return bestC
            }
        default:
            return (emptyVeh9, false, 0.0, 0.0, 1.0, buildOpenMask(emptyVeh9, sectorRoadFrac: nil), emptySecRoad)
        }

        let y0 = max(0, min(dH - 1, Int(Double(dH) * 0.28)))
        let y1 = max(y0 + 1, min(dH, Int(Double(dH) * 0.68)))
        let xMin = max(0, min(dW - 9, Int(Double(dW) * 0.10)))
        let xMax = max(xMin + 9, min(dW, Int(Double(dW) * 0.90)))
        let spanX = xMax - xMin
        let stepY = dH >= 64 ? 2 : 1
        let stepX = dW >= 128 ? 2 : 1
        let invDW = 1.0 / Double(dW)
        let invDH = 1.0 / Double(dH)
        let minBinHits = 4

        var vehProx9 = Array(repeating: 0.0, count: 9)
        var binVals: [Double] = []
        binVals.reserveCapacity(192)
        var binSumX = Array(repeating: 0.0, count: 9)
        var binMinX = Array(repeating: 1.0, count: 9)
        var binMaxX = Array(repeating: 0.0, count: 9)
        var binCount = Array(repeating: 0, count: 9)
        var sectorRoadHits = [0, 0, 0]
        var sectorRoadTotal = [0, 0, 0]

        for b in 0..<9 {
            let sec = b / 3
            let bx0 = xMin + (b * spanX) / 9
            let bx1 = max(bx0 + 1, xMin + ((b + 1) * spanX) / 9)
            binVals.removeAll(keepingCapacity: true)
            var y = y0
            while y < y1 {
                let yNorm = Double(y) * invDH
                let sy = sameDims ? y : min(sH - 1, (y * sH) / dH)
                let dRow = y * dSH
                let sRow = sy * sSH
                var x = bx0
                while x < bx1 {
                    let xNorm = Double(x) * invDW
                    var excluded = false
                    if xNorm < 0.24 && yNorm >= 0.68 {
                        excluded = true
                    } else if maskEgoVehicle && yNorm >= 0.52 {
                        // Trapezoidal chase-cam ego SUV rear/roof exclusion mask
                        let t = min(1.0, (yNorm - 0.52) / 0.16)
                        let halfW = 0.16 + 0.12 * t
                        if abs(xNorm - 0.50) <= halfW {
                            excluded = true
                        }
                    }
                    if !excluded {
                        let sx = sameDims ? x : min(sW - 1, (x * sW) / dW)
                        let cls = readSemClass(sRow + sx * sSW)
                        if yNorm >= 0.46 {
                            sectorRoadTotal[sec] += 1
                            if cls == 2 {
                                sectorRoadHits[sec] += 1
                            }
                        }
                        if cls == 3 {
                            let raw = readDepth(dRow + x * dSW)
                            let nearness = raw.isFinite ? max(0.0, min(1.0, raw)) : 0.0
                            binVals.append(nearness)
                            binSumX[b] += xNorm
                            if xNorm < binMinX[b] { binMinX[b] = xNorm }
                            if xNorm > binMaxX[b] { binMaxX[b] = xNorm }
                            binCount[b] += 1
                        }
                    }
                    x += stepX
                }
                y += stepY
            }
            if binVals.count >= minBinHits {
                binVals.sort()
                let p90Idx = min(binVals.count - 1, (binVals.count * 90) / 100)
                vehProx9[b] = binVals[p90Idx]
            }
        }

        let sectorRoadFrac: [Double] = (0..<3).map { s in
            sectorRoadTotal[s] > 0 ? (Double(sectorRoadHits[s]) / Double(sectorRoadTotal[s])) : 0.0
        }

        // Identify closest lead traffic vehicle in forward corridor bins 2...6 (xNorm in ~[0.28..0.72])
        var bestBin = -1
        var bestProx = 0.0
        for b in 2...6 {
            if vehProx9[b] >= 0.25 && vehProx9[b] > bestProx {
                bestProx = vehProx9[b]
                bestBin = b
            }
        }

        var leadPresent = false
        var leadCx = 0.0
        var leadWidth = 0.0
        var leadDist = 1.0

        if bestBin >= 0 {
            let minClusterProx = max(0.20, bestProx - 0.18)
            var bStart = bestBin
            while bStart > 0 && vehProx9[bStart - 1] >= minClusterProx {
                bStart -= 1
            }
            var bEnd = bestBin
            while bEnd < 8 && vehProx9[bEnd + 1] >= minClusterProx {
                bEnd += 1
            }
            var wSum = 0.0
            var wxSum = 0.0
            var minX = 1.0
            var maxX = 0.0
            for b in bStart...bEnd {
                let cnt = binCount[b]
                if cnt > 0 {
                    let meanX = binSumX[b] / Double(cnt)
                    let wt = max(0.05, vehProx9[b]) * Double(cnt)
                    wxSum += meanX * wt
                    wSum += wt
                    if binMinX[b] < minX { minX = binMinX[b] }
                    if binMaxX[b] > maxX { maxX = binMaxX[b] }
                }
            }
            let cxNorm = wSum > 1e-6 ? (wxSum / wSum) : (0.10 + (Double(bestBin) + 0.5) * (0.80 / 9.0))
            leadPresent = true
            leadCx = max(-1.0, min(1.0, (cxNorm - 0.5) * 2.0))
            let rawWidth = maxX > minX ? (maxX - minX) : (Double(bEnd - bStart + 1) * (0.80 / 9.0))
            leadWidth = max(0.05, min(0.85, rawWidth))
            leadDist = max(0.0, min(1.0, 1.0 - bestProx))
        }

        return (vehProx9, leadPresent, leadCx, leadWidth, leadDist, buildOpenMask(vehProx9, sectorRoadFrac: sectorRoadFrac), sectorRoadFrac)
    }

    /// Updates causal lead-vehicle closingRate and returns the complete `V3TrafficSnapshot`.
    public mutating func update(
        depthArr: MLMultiArray?,
        semArr: MLMultiArray?,
        poleProx9: [Double],
        corridorDepth9: [Double],
        corridorRoad9: [Double],
        nowTs: TimeInterval,
        maskEgoVehicle: Bool = true,
        pixelBuffer: CVPixelBuffer? = nil,
        minimapVisible: Bool = true,
        cvIsPausedMenu: Bool = false,
        topDownActive: Bool = false,
        hasDoorUnlockOcr: Bool = false
    ) -> V3TrafficSnapshot {
        let frame = Self.computeTrafficFrame(
            depthArr: depthArr,
            semArr: semArr,
            poleProx9: poleProx9,
            corridorDepth9: corridorDepth9,
            corridorRoad9: corridorRoad9,
            maskEgoVehicle: maskEgoVehicle
        )
        lastSectorRoadFrac = frame.sectorRoadFrac
        let ts = nowTs.isFinite ? nowTs : (prevTs + 0.0167)
        let dtRaw = prevTs > 0 ? (ts - prevTs) : 0.0
        var closingRate = 0.0

        if frame.leadPresent {
            let switchedTarget = !hasPrevLead || dtRaw <= 0.002 || dtRaw > 0.65 || abs(frame.leadCx - prevLeadCx) > 0.35
            if switchedTarget {
                closingRateEma = 0.0
                closingRate = 0.0
            } else {
                let dtClamped = max(0.015, min(0.35, dtRaw))
                let rawRate = (prevLeadDist - frame.leadDist) / dtClamped // > 0 when dist shrinking (approaching)
                let scaled = max(-1.0, min(1.0, rawRate / 1.5))
                closingRateEma = 0.65 * closingRateEma + 0.35 * scaled
                closingRate = max(-1.0, min(1.0, closingRateEma))
            }
            hasPrevLead = true
            prevLeadDist = frame.leadDist
            prevLeadCx = frame.leadCx
            prevTs = ts
        } else {
            hasPrevLead = false
            prevLeadDist = 1.0
            prevLeadCx = 0.0
            closingRateEma = 0.0
            prevTs = ts
        }

        let lead = V3LeadCarSnapshot(
            present: frame.leadPresent,
            cx: frame.leadCx,
            width: frame.leadWidth,
            dist: frame.leadDist,
            closingRate: closingRate
        )

        // Stage-5.3 + Stage-5.6.1: Zero-extra-model 72x128 SemSeg Vehicle multi-car blob tracker,
        // sedan-only & own-Red-SUV pixel classifier, blind-spot guard, parkedCarTarget & egoVehicle (< 0.06 ms CPU)
        let s53 = extractStage53BlobsAndBlindSpots(
            depthArr: depthArr,
            semArr: semArr,
            dtRaw: dtRaw,
            maskEgoVehicle: maskEgoVehicle,
            pixelBuffer: pixelBuffer,
            minimapVisible: minimapVisible,
            cvIsPausedMenu: cvIsPausedMenu,
            topDownActive: topDownActive,
            hasDoorUnlockOcr: hasDoorUnlockOcr
        )

        return V3TrafficSnapshot(
            vehProx9: frame.vehProx9,
            leadCar: lead,
            openLaneMask: frame.openLaneMask,
            cars: s53.cars,
            blindSpotLeft: s53.blindSpotLeft,
            blindSpotRight: s53.blindSpotRight,
            parkedCarTarget: s53.parkedCarTarget,
            egoCarVisible: s53.egoCarVisible,
            egoCarCoverage: s53.egoCarCoverage,
            egoVehicle: s53.egoVehicle
        )
    }

    private mutating func extractStage53BlobsAndBlindSpots(
        depthArr: MLMultiArray?,
        semArr: MLMultiArray?,
        dtRaw: TimeInterval,
        maskEgoVehicle: Bool,
        pixelBuffer: CVPixelBuffer? = nil,
        minimapVisible: Bool = true,
        cvIsPausedMenu: Bool = false,
        topDownActive: Bool = false,
        hasDoorUnlockOcr: Bool = false
    ) -> (
        cars: [V3CarBlobSnapshot],
        blindSpotLeft: Double,
        blindSpotRight: Double,
        parkedCarTarget: V3ParkedCarTargetSnapshot,
        egoCarVisible: Bool,
        egoCarCoverage: Double,
        egoVehicle: V3EgoVehicleSnapshot
    ) {
        guard let dArr = depthArr, let sArr = semArr else {
            priorBlobs.removeAll(keepingCapacity: true)
            return ([], 0.0, 0.0, .empty, false, 0.0, .empty)
        }
        let dRank = dArr.shape.count
        let sRank = sArr.shape.count
        guard dRank >= 2, sRank >= 3 else {
            priorBlobs.removeAll(keepingCapacity: true)
            return ([], 0.0, 0.0, .empty, false, 0.0, .empty)
        }
        let dH = dArr.shape[dRank - 2].intValue
        let dW = dArr.shape[dRank - 1].intValue
        let sC = sArr.shape[sRank - 3].intValue
        let sH = sArr.shape[sRank - 2].intValue
        let sW = sArr.shape[sRank - 1].intValue
        guard dH >= 8, dW >= 18, sC >= 4, sH >= 8, sW >= 18 else {
            priorBlobs.removeAll(keepingCapacity: true)
            return ([], 0.0, 0.0, .empty, false, 0.0, .empty)
        }

        let numClasses = min(8, sC)
        let dSH = dArr.strides[dRank - 2].intValue
        let dSW = dArr.strides[dRank - 1].intValue
        let sSC = sArr.strides[sRank - 3].intValue
        let sSH = sArr.strides[sRank - 2].intValue
        let sSW = sArr.strides[sRank - 1].intValue

        let readDepth: (Int) -> Float
        switch dArr.dataType {
        case .float16:
            let p = dArr.dataPointer.bindMemory(to: Float16.self, capacity: dArr.count)
            readDepth = { Float(p[$0]) }
        case .float32:
            let p = dArr.dataPointer.bindMemory(to: Float.self, capacity: dArr.count)
            readDepth = { p[$0] }
        case .double:
            let p = dArr.dataPointer.bindMemory(to: Double.self, capacity: dArr.count)
            readDepth = { Float(p[$0]) }
        default:
            priorBlobs.removeAll(keepingCapacity: true)
            return ([], 0.0, 0.0, .empty, false, 0.0, .empty)
        }

        let isVehClass: (Int) -> Bool
        switch sArr.dataType {
        case .float16:
            let p = sArr.dataPointer.bindMemory(to: Float16.self, capacity: sArr.count)
            isVehClass = { pxBase in
                let vehL = p[3 * sSC + pxBase]
                for c in 0..<numClasses where c != 3 {
                    if p[c * sSC + pxBase] >= vehL { return false }
                }
                return true
            }
        case .float32:
            let p = sArr.dataPointer.bindMemory(to: Float.self, capacity: sArr.count)
            isVehClass = { pxBase in
                let vehL = p[3 * sSC + pxBase]
                for c in 0..<numClasses where c != 3 {
                    if p[c * sSC + pxBase] >= vehL { return false }
                }
                return true
            }
        case .double:
            let p = sArr.dataPointer.bindMemory(to: Double.self, capacity: sArr.count)
            isVehClass = { pxBase in
                let vehL = p[3 * sSC + pxBase]
                for c in 0..<numClasses where c != 3 {
                    if p[c * sSC + pxBase] >= vehL { return false }
                }
                return true
            }
        default:
            priorBlobs.removeAll(keepingCapacity: true)
            return ([], 0.0, 0.0, .empty, false, 0.0, .empty)
        }

        // Stage-5.6.1: Optional zero-alloc NV12 / BGRA color sampler for Sedan-Only + Own-Red-SUV pixel classification (< 0.02 ms)
        var pbLocked = false
        var pbW = 0
        var pbH = 0
        var readRGBNorm: ((Double, Double) -> (Int, Int, Int))? = nil
        if let pb = pixelBuffer {
            CVPixelBufferLockBaseAddress(pb, .readOnly)
            pbLocked = true
            pbW = CVPixelBufferGetWidth(pb)
            pbH = CVPixelBufferGetHeight(pb)
            let fmt = CVPixelBufferGetPixelFormatType(pb)
            if pbW >= 16 && pbH >= 16 {
                switch fmt {
                case kCVPixelFormatType_32BGRA, kCVPixelFormatType_32RGBA, kCVPixelFormatType_32ARGB:
                    if let base = CVPixelBufferGetBaseAddress(pb) {
                        let bpr = CVPixelBufferGetBytesPerRow(pb)
                        let ptr = base.assumingMemoryBound(to: UInt8.self)
                        let wMax = pbW - 1
                        let hMax = pbH - 1
                        let f = fmt
                        readRGBNorm = { xn, yn in
                            let px = max(0, min(wMax, Int(xn * Double(wMax + 1))))
                            let py = max(0, min(hMax, Int(yn * Double(hMax + 1))))
                            let off = py * bpr + px * 4
                            if f == kCVPixelFormatType_32BGRA {
                                return (Int(ptr[off + 2]), Int(ptr[off + 1]), Int(ptr[off]))
                            } else if f == kCVPixelFormatType_32RGBA {
                                return (Int(ptr[off]), Int(ptr[off + 1]), Int(ptr[off + 2]))
                            } else {
                                return (Int(ptr[off + 1]), Int(ptr[off + 2]), Int(ptr[off + 3]))
                            }
                        }
                    }
                case kCVPixelFormatType_420YpCbCr8BiPlanarFullRange, kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange:
                    if CVPixelBufferGetPlaneCount(pb) >= 2,
                       let yBase = CVPixelBufferGetBaseAddressOfPlane(pb, 0),
                       let uvBase = CVPixelBufferGetBaseAddressOfPlane(pb, 1) {
                        let yBpr = CVPixelBufferGetBytesPerRowOfPlane(pb, 0)
                        let uvBpr = CVPixelBufferGetBytesPerRowOfPlane(pb, 1)
                        let yPtr = yBase.assumingMemoryBound(to: UInt8.self)
                        let uvPtr = uvBase.assumingMemoryBound(to: UInt8.self)
                        let wMax = pbW - 1
                        let hMax = pbH - 1
                        let isFull = (fmt == kCVPixelFormatType_420YpCbCr8BiPlanarFullRange)
                        readRGBNorm = { xn, yn in
                            let px = max(0, min(wMax, Int(xn * Double(wMax + 1))))
                            let py = max(0, min(hMax, Int(yn * Double(hMax + 1))))
                            let yRaw = Double(yPtr[py * yBpr + px])
                            let uvOff = (py >> 1) * uvBpr + ((px >> 1) << 1)
                            let cb = Double(uvPtr[uvOff]) - 128.0
                            let cr = Double(uvPtr[uvOff + 1]) - 128.0
                            let yVal = isFull ? yRaw : max(0.0, (yRaw - 16.0) * 1.164383)
                            let r = max(0, min(255, Int(yVal + 1.402 * cr)))
                            let g = max(0, min(255, Int(yVal - 0.344136 * cb - 0.714136 * cr)))
                            let b = max(0, min(255, Int(yVal + 1.772 * cb)))
                            return (r, g, b)
                        }
                    }
                default:
                    break
                }
            }
        }
        defer {
            if pbLocked, let pb = pixelBuffer {
                CVPixelBufferUnlockBaseAddress(pb, .readOnly)
            }
        }

        // Calibrated on real 720p GTA VI frames (`red_suv_e90.png` crimson median RGB=[82,17,21], `e90_c03_15s.png` vs dark SUV=0.000)
        @inline(__always)
        func isCrimsonRed(_ r: Int, _ g: Int, _ b: Int) -> Bool {
            return r >= 55 && (r - g) >= 24 && (r - b) >= 20 && Double(r) > Double(max(g, b)) * 1.40
        }
        @inline(__always)
        func isYellowEquip(_ r: Int, _ g: Int, _ b: Int) -> Bool {
            return r >= 130 && g >= 100 && (r - b) >= 55 && (g - b) >= 40 && abs(r - g) <= 55
        }

        let gw = Self.blobGridW // 128
        let gh = Self.blobGridH // 72
        let invGW = 1.0 / Double(gw)
        let invGH = 1.0 / Double(gh)

        var egoBoxTotal = 0
        var egoBoxVeh = 0
        var egoTrapVehTotal = 0
        var egoTrapRedHits = 0
        var egoTrapYellowHits = 0
        var egoMinY = gh
        var egoMaxY = -1
        var bsLeftTotal = 0
        var bsLeftVeh = 0
        var bsLeftNearSum = 0.0
        var bsRightTotal = 0
        var bsRightVeh = 0
        var bsRightNearSum = 0.0

        // Pass 1: single 72x128 scan filling blobMask, blobDepth, egoCarCoverage, egoVehicle & blindSpotLeft/Right
        for gy in 0..<gh {
            let yNorm = (Double(gy) + 0.5) * invGH
            let sy = min(sH - 1, (gy * sH) / gh)
            let dy = min(dH - 1, (gy * dH) / gh)
            let sRow = sy * sSH
            let dRow = dy * dSH
            let gRow = gy * gw

            let inEgoY = (yNorm >= 0.58 && yNorm <= 0.92)
            let inEgoProfileY = (yNorm >= 0.34 && yNorm <= 0.94)
            let inBlindY = (yNorm >= 0.54 && yNorm <= 0.94)
            let inEgoTrapY = (maskEgoVehicle && yNorm >= 0.52)
            let egoHalfW = inEgoTrapY ? (0.16 + 0.12 * min(1.0, (yNorm - 0.52) / 0.16)) : 0.0

            for gx in 0..<gw {
                let idx = gRow + gx
                let xNorm = (Double(gx) + 0.5) * invGW
                let inMinimap = (xNorm < 0.228 && yNorm >= 0.758)
                if inMinimap {
                    blobMask[idx] = 0
                    continue
                }
                let sx = min(sW - 1, (gx * sW) / gw)
                let veh = isVehClass(sRow + sx * sSW)

                if inEgoY && xNorm >= 0.34 && xNorm <= 0.66 {
                    egoBoxTotal &+= 1
                    if veh { egoBoxVeh &+= 1 }
                }

                // Stage-5.6.1 Ego Vehicle profile (height/tallBoxy + crimson Red SUV + yellow heavy equip)
                if veh && inEgoProfileY && xNorm >= 0.32 && xNorm <= 0.68 {
                    let dxEgo = min(dW - 1, (gx * dW) / gw)
                    let dEgo = readDepth(dRow + dxEgo * dSW)
                    if yNorm >= 0.54 || (dEgo.isFinite && dEgo >= 0.68) {
                        egoTrapVehTotal &+= 1
                        if gy < egoMinY { egoMinY = gy }
                        if gy > egoMaxY { egoMaxY = gy }
                        if let rgbFn = readRGBNorm {
                            let (r, g, b) = rgbFn(xNorm, yNorm)
                            if isCrimsonRed(r, g, b) { egoTrapRedHits &+= 1 }
                            if isYellowEquip(r, g, b) { egoTrapYellowHits &+= 1 }
                        }
                    }
                }

                let inEgoTrap = inEgoTrapY && (abs(xNorm - 0.50) <= egoHalfW)
                if inBlindY {
                    if xNorm < 0.24 {
                        bsLeftTotal &+= 1
                        if veh && !inEgoTrap {
                            let dx = min(dW - 1, (gx * dW) / gw)
                            let rawD = readDepth(dRow + dx * dSW)
                            let near = rawD.isFinite ? max(0.0, min(1.0, Double(rawD))) : 0.0
                            bsLeftVeh &+= 1
                            bsLeftNearSum += near
                        }
                    } else if xNorm >= 0.76 {
                        bsRightTotal &+= 1
                        if veh && !inEgoTrap {
                            let dx = min(dW - 1, (gx * dW) / gw)
                            let rawD = readDepth(dRow + dx * dSW)
                            let near = rawD.isFinite ? max(0.0, min(1.0, Double(rawD))) : 0.0
                            bsRightVeh &+= 1
                            bsRightNearSum += near
                        }
                    }
                }

                if veh && !inEgoTrap {
                    let dx = min(dW - 1, (gx * dW) / gw)
                    let rawD = readDepth(dRow + dx * dSW)
                    blobMask[idx] = 1
                    blobDepth[idx] = rawD.isFinite ? max(0.0, min(1.0, rawD)) : 0.0
                } else {
                    blobMask[idx] = 0
                }
            }
        }

        let egoCarCoverage = egoBoxTotal > 0 ? max(0.0, min(1.0, Double(egoBoxVeh) / Double(egoBoxTotal))) : 0.0
        let egoCarVisible = egoCarCoverage >= 0.25
        // BEV V3.8c: Mask egoVehicle / egoOwnRedSuvRisk when Pause/Map menu is visible or minimap is hidden
        // so GTA VI's crimson-tinted Pause Menu overlay never triggers false Red-SUV bails upstream!
        let allowEgoVehicleClass = minimapVisible && !cvIsPausedMenu
        let egoVehicleSnap: V3EgoVehicleSnapshot = {
            guard allowEgoVehicleClass, (egoCarVisible || egoTrapVehTotal >= 80) else { return .empty }
            let egoTopY = (egoMinY <= egoMaxY) ? (Double(egoMinY) * invGH) : 1.0
            let egoHeightFrac = (egoMinY <= egoMaxY) ? (Double(egoMaxY - egoMinY + 1) * invGH) : 0.0
            let egoRedFrac = egoTrapVehTotal > 0 ? (Double(egoTrapRedHits) / Double(egoTrapVehTotal)) : 0.0
            let egoYellowFrac = egoTrapVehTotal > 0 ? (Double(egoTrapYellowHits) / Double(egoTrapVehTotal)) : 0.0
            let egoTallBoxy = (egoCarCoverage >= 0.30) && (egoTopY <= 0.44 || egoHeightFrac >= 0.46)
            let egoYellowHeavy = (egoYellowFrac >= 0.16)
            let egoOwnRedSuvRisk = (egoRedFrac >= 0.18) && (egoCarCoverage >= 0.22 || egoHeightFrac >= 0.22)
            return V3EgoVehicleSnapshot(
                egoTallBoxy: egoTallBoxy,
                egoRedFrac: egoRedFrac,
                egoYellowFrac: egoYellowFrac,
                egoYellowHeavy: egoYellowHeavy,
                egoOwnRedSuvRisk: egoOwnRedSuvRisk,
                egoHeightFrac: egoHeightFrac,
                egoTopY: egoTopY
            )
        }()

        let bsLeftCov = bsLeftTotal > 0 ? Double(bsLeftVeh) / Double(bsLeftTotal) : 0.0
        let bsLeftMeanNear = bsLeftVeh > 0 ? (bsLeftNearSum / Double(bsLeftVeh)) : 0.0
        let blindSpotLeft = (bsLeftVeh >= 8) ? max(0.0, min(1.0, bsLeftMeanNear * min(1.0, bsLeftCov / 0.22))) : 0.0

        let bsRightCov = bsRightTotal > 0 ? Double(bsRightVeh) / Double(bsRightTotal) : 0.0
        let bsRightMeanNear = bsRightVeh > 0 ? (bsRightNearSum / Double(bsRightVeh)) : 0.0
        let blindSpotRight = (bsRightVeh >= 8) ? max(0.0, min(1.0, bsRightMeanNear * min(1.0, bsRightCov / 0.22))) : 0.0

        // Pass 2: 4-connected BFS flood-fill on non-ego Vehicle pixels in 72x128 grid (zero heap alloc!)
        struct RawBlob {
            let cx: Double
            let cy: Double
            let w: Double
            let h: Double
            let topY: Double
            let dist: Double
            let area: Double
            let redFrac: Double
            let yellowFrac: Double
        }
        var rawBlobs: [RawBlob] = []
        rawBlobs.reserveCapacity(12)
        var depthHist = [Int](repeating: 0, count: 16)

        for startIdx in 0..<Self.blobGridCount {
            if blobMask[startIdx] != 1 { continue }
            blobMask[startIdx] = 2
            var qHead = 0
            var qTail = 0
            bfsQueue[qTail] = Int32(startIdx)
            qTail &+= 1

            var minX = gw, maxX = 0, minY = gh, maxY = 0
            var sumX = 0, sumY = 0, count = 0
            var redHits = 0, yellowHits = 0
            for i in 0..<16 { depthHist[i] = 0 }

            while qHead < qTail {
                let cur = Int(bfsQueue[qHead])
                qHead &+= 1
                let cy = cur / gw
                let cx = cur - cy * gw
                if cx < minX { minX = cx }
                if cx > maxX { maxX = cx }
                if cy < minY { minY = cy }
                if cy > maxY { maxY = cy }
                sumX &+= cx
                sumY &+= cy
                count &+= 1
                let db = max(0, min(15, Int((blobDepth[cur] * 15.999))))
                depthHist[db] &+= 1
                if let rgbFn = readRGBNorm {
                    let (r, g, b) = rgbFn((Double(cx) + 0.5) * invGW, (Double(cy) + 0.5) * invGH)
                    if isCrimsonRed(r, g, b) { redHits &+= 1 }
                    if isYellowEquip(r, g, b) { yellowHits &+= 1 }
                }

                if cx > 0 && blobMask[cur - 1] == 1 {
                    blobMask[cur - 1] = 2
                    bfsQueue[qTail] = Int32(cur - 1)
                    qTail &+= 1
                }
                if cx + 1 < gw && blobMask[cur + 1] == 1 {
                    blobMask[cur + 1] = 2
                    bfsQueue[qTail] = Int32(cur + 1)
                    qTail &+= 1
                }
                if cy > 0 && blobMask[cur - gw] == 1 {
                    blobMask[cur - gw] = 2
                    bfsQueue[qTail] = Int32(cur - gw)
                    qTail &+= 1
                }
                if cy + 1 < gh && blobMask[cur + gw] == 1 {
                    blobMask[cur + gw] = 2
                    bfsQueue[qTail] = Int32(cur + gw)
                    qTail &+= 1
                }
            }

            if count < 10 { continue } // ignore tiny <0.11% noise specks
            // Fast O(16) p85 nearness from 16-bin histogram
            let target85 = max(1, (count * 85) / 100)
            var acc = 0
            var p85Near = 0.0
            for b in 0..<16 {
                acc &+= depthHist[b]
                if acc >= target85 {
                    p85Near = (Double(b) + 0.5) / 16.0
                    break
                }
            }
            let meanXNorm = (Double(sumX) / Double(count) + 0.5) * invGW
            let meanYNorm = (Double(sumY) / Double(count) + 0.5) * invGH
            let bW = max(0.0, min(1.0, Double(maxX - minX + 1) * invGW))
            let bH = max(0.0, min(1.0, Double(maxY - minY + 1) * invGH))
            let bTopY = max(0.0, min(1.0, Double(minY) * invGH))
            let bDist = max(0.0, min(1.0, 1.0 - p85Near))
            let bArea = max(0.0, min(1.0, Double(count) / Double(Self.blobGridCount)))
            let bAspect = bH > 1e-4 ? (bW * 16.0) / (bH * 9.0) : 1.5
            // BEV V3.8q (#2893 P0 #2): Reject phantom loading-dock horizontal corrugated strips (`aspectRatio > 3.0`),
            // narrow vertical door-jamb / wall slivers (`aspectRatio < 0.55 && area < 0.025`), and bottom-edge corner
            // slivers (`topY >= 0.72 && dist <= 0.10 && area < 0.025`) BEFORE top-6 selection & `parkedCarTarget`!
            if bAspect > 3.0 || (bAspect < 0.55 && bArea < 0.025) || (bTopY >= 0.72 && bDist <= 0.10 && bArea < 0.025) {
                continue
            }
            rawBlobs.append(RawBlob(
                cx: max(-1.0, min(1.0, (meanXNorm - 0.5) * 2.0)),
                cy: max(0.0, min(1.0, meanYNorm)),
                w: bW,
                h: bH,
                topY: bTopY,
                dist: bDist,
                area: bArea,
                redFrac: Double(redHits) / Double(count),
                yellowFrac: Double(yellowHits) / Double(count)
            ))
        }

        // Pass 3: Causal relVx matching against nearest prior blob + Top-6 selection + Sedan-Only parkedCarTarget
        let validDt = (dtRaw > 0.002 && dtRaw <= 0.65)
        let dtClamped = validDt ? max(0.015, min(0.35, dtRaw)) : 0.033
        var usedPrior = [Bool](repeating: false, count: priorBlobs.count)
        var tracked: [V3CarBlobSnapshot] = []
        tracked.reserveCapacity(rawBlobs.count)
        var nextPrior: [PriorCarBlob] = []
        nextPrior.reserveCapacity(min(8, rawBlobs.count))

        // Sort raw blobs by priority (largest / closest first) so dominant cars match first
        rawBlobs.sort { ($0.area / max(0.12, $0.dist)) > ($1.area / max(0.12, $1.dist)) }
        let capped = rawBlobs.prefix(6)
        for rb in capped {
            var relVx = 0.0
            if validDt && !priorBlobs.isEmpty {
                var bestIdx = -1
                var bestCost = Double.greatestFiniteMagnitude
                for (pi, pb) in priorBlobs.enumerated() where !usedPrior[pi] {
                    let dcx = abs(rb.cx - pb.cx)
                    let dcy = abs(rb.cy - pb.cy)
                    let dd = abs(rb.dist - pb.dist)
                    if dcx <= 0.28 && dcy <= 0.18 && dd <= 0.25 {
                        let cost = dcx + dcy * 1.2 + dd * 0.8
                        if cost < bestCost {
                            bestCost = cost
                            bestIdx = pi
                        }
                    }
                }
                if bestIdx >= 0 {
                    usedPrior[bestIdx] = true
                    let prev = priorBlobs[bestIdx]
                    let rawVx = max(-2.0, min(2.0, (rb.cx - prev.cx) / dtClamped))
                    relVx = max(-2.0, min(2.0, 0.45 * prev.emaVx + 0.55 * rawVx))
                }
            }
            let isParked = (abs(relVx) < 0.18 && rb.area >= 0.015)
            let aspectRatio = rb.h > 1e-4 ? (rb.w * 16.0) / (rb.h * 9.0) : 1.5
            let isOversizedCommercial = V3CarBlobSnapshot.classifyOversizedCommercial(
                heightFrac: rb.h,
                topY: rb.topY,
                dist: rb.dist,
                area: rb.area,
                aspectRatio: aspectRatio,
                topDownActive: topDownActive,
                hasDoorUnlockOcr: hasDoorUnlockOcr
            )
            let isYellowHeavyEquip = (rb.yellowFrac >= 0.18)
            let isOwnRedSuvRisk = (rb.redFrac >= 0.18 && (aspectRatio < 1.45 || rb.h >= 0.20))
            // BEV V3.8w (#2989 P0 #3): Require `rb.area >= 0.015` so tiny warehouse wall vents & electrical boxes
            // (`E341 c02`: `area=0.0015..0.0071`) NEVER promote to `isSedanCandidate` / `parkedCarTarget`!
            let isSedanCandidate = !isOversizedCommercial && !isYellowHeavyEquip && !isOwnRedSuvRisk && (rb.area >= 0.015)
            tracked.append(V3CarBlobSnapshot(
                cx: rb.cx, cy: rb.cy, w: rb.w, h: rb.h,
                dist: rb.dist, area: rb.area, relVx: relVx, isParked: isParked,
                heightFrac: rb.h, topY: rb.topY, aspectRatio: aspectRatio,
                redFrac: rb.redFrac, yellowFrac: rb.yellowFrac,
                isOversizedCommercial: isOversizedCommercial,
                isYellowHeavyEquip: isYellowHeavyEquip,
                isOwnRedSuvRisk: isOwnRedSuvRisk,
                isSedanCandidate: isSedanCandidate
            ))
            nextPrior.append(PriorCarBlob(cx: rb.cx, cy: rb.cy, dist: rb.dist, emaVx: relVx))
        }
        priorBlobs = nextPrior

        // Stage-5.6.1 + BEV V3.8w (#2989 P0 #3) Sedan-Only Parked-Car Target:
        // STRONGLY prefer `isSedanCandidate == true && area >= 0.015` & HARD-SKIP tiny wall vents, commercial trucks, yellow heavy equipment, and own Red SUV!
        var parkedTarget = V3ParkedCarTargetSnapshot.empty
        if let slowBest = tracked.first(where: { $0.isSedanCandidate && abs($0.relVx) < 0.30 && $0.area >= 0.015 && $0.dist <= 0.85 }) {
            parkedTarget = V3ParkedCarTargetSnapshot(
                present: true,
                cx: slowBest.cx,
                dist: slowBest.dist,
                area: slowBest.area,
                isMovingFast: false,
                isSedanCandidate: true,
                isOversizedCommercial: false,
                isYellowHeavyEquip: false,
                isOwnRedSuvRisk: false,
                redFrac: slowBest.redFrac,
                yellowFrac: slowBest.yellowFrac
            )
        } else if let fastCar = tracked.first(where: { $0.isSedanCandidate && abs($0.relVx) >= 0.30 && $0.area >= 0.015 }) {
            parkedTarget = V3ParkedCarTargetSnapshot(
                present: false,
                cx: fastCar.cx,
                dist: fastCar.dist,
                area: fastCar.area,
                isMovingFast: true,
                isSedanCandidate: true,
                isOversizedCommercial: false,
                isYellowHeavyEquip: false,
                isOwnRedSuvRisk: false,
                redFrac: fastCar.redFrac,
                yellowFrac: fastCar.yellowFrac
            )
        }

        return (tracked, blindSpotLeft, blindSpotRight, parkedTarget, egoCarVisible, egoCarCoverage, egoVehicleSnap)
    }
}

// MARK: - Stage-5 Metal GPU 720p Lane & Curb Compute Shader (`obs.lane`)

/// Zero-leak Apple M4 Metal GPU 720p Lane & Curb Compute Sensor (`< 0.35 ms` GPU, automatic CPU fallback).
/// Detects HSV double-yellow centerline, white lane markings, and bright-concrete sidewalk vs dark asphalt curb boundary,
/// then fuses with `VisionV31` `corridorRoad9` + `roadCenterX`.
public final class V3MetalLaneCurbSensor: @unchecked Sendable {
    public static let numBins: Int = 64
    public static let metricsPerBin: Int = 6 // 0:yellow, 1:white, 2:asphalt, 3:sidewalk, 4:nearAsphalt, 5:nearSidewalk
    private static let totalCounters: Int = 64 * 6 // 384 uint32 = 1,536 bytes

    private struct LaneScanUniforms {
        var width: UInt32
        var height: UInt32
        var x0: UInt32
        var y0: UInt32
        var strideX: UInt32
        var strideY: UInt32
        var gridW: UInt32
        var gridH: UInt32
        var flankOffPx: Int32
        var isFullRangeYUV: UInt32
        var maskEgoCar: UInt32
        var nightLiftBlend: Float
    }

    private let lock = NSLock()
    private let device: MTLDevice?
    private let commandQueue: MTLCommandQueue?
    private let bgraPipeline: MTLComputePipelineState?
    private let nv12Pipeline: MTLComputePipelineState?
    private let binBuffer: MTLBuffer?
    private var textureCache: CVMetalTextureCache?
    private var stagingBGRA: MTLTexture?
    private var stagingW: Int = 0
    private var stagingH: Int = 0
    private var gpuFrameCounter: UInt64 = 0

    /// True when Metal device + compiled compute shaders + preallocated shared buffer are active.
    public let isMetalActive: Bool
    /// Diagnostic error string if Metal pipeline initialization fell back to CPU.
    public let metalInitError: String?

    private static let mslSource: String = """
    #include <metal_stdlib>
    using namespace metal;

    struct LaneScanUniforms {
        uint width;
        uint height;
        uint x0;
        uint y0;
        uint strideX;
        uint strideY;
        uint gridW;
        uint gridH;
        int  flankOffPx;
        uint isFullRangeYUV;
        uint maskEgoCar;
        float nightLiftBlend;
    };

    // Stage-5.6.7: Highlight-preserving Adaptive Night-Only BT.709 YCbCr Shadow-Lift (`0%` change when `blend == 0`!).
    // Preserves Cb/Cr chroma and clamps highlights via `(1 - Y^2)` shoulder so headlights never blow out.
    inline float3 applyNightShadowLift(float3 rgb, float blend) {
        if (blend <= 0.001f) return rgb;
        float y = clamp(0.2126f * rgb.r + 0.7152f * rgb.g + 0.0722f * rgb.b, 0.0f, 1.0f);
        float cb = (rgb.b - y) * 0.53890925f;
        float cr = (rgb.r - y) * 0.63500127f;
        float yLift = pow(max(y, 1e-6f), 0.55f);
        float yOut = clamp(y + blend * (yLift - y) * (1.0f - y * y), 0.0f, 1.0f);
        return clamp(float3(
            yOut + 1.5748f * cr,
            yOut - 0.1873f * cb - 0.4681f * cr,
            yOut + 1.8556f * cb
        ), 0.0f, 1.0f);
    }

    inline float3 rgbToHsv(float3 c) {
        float cmax = max(c.r, max(c.g, c.b));
        float cmin = min(c.r, min(c.g, c.b));
        float delta = cmax - cmin;
        float h = 0.0f;
        if (delta > 1e-4f) {
            if (cmax == c.r) {
                h = 60.0f * fmod(((c.g - c.b) / delta) + 6.0f, 6.0f);
            } else if (cmax == c.g) {
                h = 60.0f * (((c.b - c.r) / delta) + 2.0f);
            } else {
                h = 60.0f * (((c.r - c.g) / delta) + 4.0f);
            }
        }
        float s = (cmax > 1e-4f) ? (delta / cmax) : 0.0f;
        return float3(h, s, cmax);
    }

    inline float3 sampleNV12RGB(texture2d<float, access::read> yTex,
                                texture2d<float, access::read> uvTex,
                                int px, int py, uint w, uint h, uint isFullRange) {
        uint cx = uint(clamp(px, 0, int(w) - 1));
        uint cy = uint(clamp(py, 0, int(h) - 1));
        float yRaw = yTex.read(uint2(cx, cy)).r;
        float2 uv = uvTex.read(uint2(cx >> 1, cy >> 1)).rg;
        float cb = uv.x - 0.5f;
        float cr = uv.y - 0.5f;
        if (isFullRange != 0u) {
            float r = clamp(yRaw + 1.402f * cr, 0.0f, 1.0f);
            float g = clamp(yRaw - 0.344136f * cb - 0.714136f * cr, 0.0f, 1.0f);
            float b = clamp(yRaw + 1.772f * cb, 0.0f, 1.0f);
            return float3(r, g, b);
        } else {
            float y = clamp((yRaw - (16.0f / 255.0f)) * (255.0f / 219.0f), 0.0f, 1.0f);
            float r = clamp(y + 1.5748f * cr, 0.0f, 1.0f);
            float g = clamp(y - 0.1873f * cb - 0.4681f * cr, 0.0f, 1.0f);
            float b = clamp(y + 1.8556f * cb, 0.0f, 1.0f);
            return float3(r, g, b);
        }
    }

    inline void classifyAndAccumulate(
        float3 c, float3 cL, float3 cR,
        float xNorm, float yNorm,
        threadgroup atomic_uint* tgBins
    ) {
        int b = int(((xNorm - 0.04f) / 0.92f) * 64.0f);
        b = clamp(b, 0, 63);
        uint base = uint(b) * 6u;

        float3 hsv = rgbToHsv(c);
        float3 hsvL = rgbToHsv(cL);
        float3 hsvR = rgbToHsv(cR);

        bool isYellowColor = (hsv.x >= 30.0f && hsv.x <= 66.0f && hsv.y >= 0.30f && hsv.z >= 0.36f
                              && (c.r - c.b) >= 0.22f && c.g >= 0.26f);
        // Stage-5.2: allow bright noon-sunlit asphalt flanks (V < 0.78) while keeping dual-flank low-sat rejection of canal water & warm stucco walls
        bool leftNeutral = (hsvL.y < 0.26f && hsvL.z >= 0.08f && hsvL.z < 0.78f);
        bool rightNeutral = (hsvR.y < 0.26f && hsvR.z >= 0.08f && hsvR.z < 0.78f);
        bool isYellowLine = isYellowColor && leftNeutral && rightNeutral;

        float minFlankV = min(hsvL.z, hsvR.z);
        bool isWhiteLine = (!isYellowLine) && (hsv.z >= 0.78f && hsv.y <= 0.16f)
                           && ((hsv.z - minFlankV) >= 0.14f) && (minFlankV <= 0.72f);

        // Stage-5.2: sunlit Miami noon asphalt spans V in [0.10..0.73] (S <= 0.25); bright concrete sidewalk starts at V >= 0.74
        bool isAsphalt = (!isYellowLine && !isWhiteLine) && (hsv.y <= 0.25f && hsv.z >= 0.10f && hsv.z <= 0.73f);
        bool isSidewalk = (!isYellowLine && !isWhiteLine) && (hsv.y <= 0.20f && hsv.z >= 0.74f
                          && hsvL.z >= 0.64f && hsvR.z >= 0.64f);

        if (isYellowLine) {
            atomic_fetch_add_explicit(&tgBins[base + 0u], 1u, memory_order_relaxed);
        } else if (isWhiteLine) {
            atomic_fetch_add_explicit(&tgBins[base + 1u], 1u, memory_order_relaxed);
        } else if (isAsphalt) {
            atomic_fetch_add_explicit(&tgBins[base + 2u], 1u, memory_order_relaxed);
            if (yNorm >= 0.56f) {
                atomic_fetch_add_explicit(&tgBins[base + 4u], 1u, memory_order_relaxed);
            }
        } else if (isSidewalk) {
            atomic_fetch_add_explicit(&tgBins[base + 3u], 1u, memory_order_relaxed);
            if (yNorm >= 0.56f) {
                atomic_fetch_add_explicit(&tgBins[base + 5u], 1u, memory_order_relaxed);
            }
        }
    }

    kernel void lane_curb_scan_bgra(
        texture2d<float, access::read> inTex [[texture(0)]],
        device atomic_uint* outBins [[buffer(0)]],
        constant LaneScanUniforms& u [[buffer(1)]],
        uint2 gid [[thread_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        uint2 tgDim [[threads_per_threadgroup]]
    ) {
        uint tgSize = tgDim.x * tgDim.y;
        threadgroup atomic_uint tgBins[384];
        for (uint i = tid; i < 384u; i += tgSize) {
            atomic_store_explicit(&tgBins[i], 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (gid.x < u.gridW && gid.y < u.gridH) {
            int px = int(u.x0 + gid.x * u.strideX);
            int py = int(u.y0 + gid.y * u.strideY);
            if (px < int(u.width) && py < int(u.height)) {
                float xNorm = float(px) / float(u.width);
                float yNorm = float(py) / float(u.height);
                bool skip = (xNorm < 0.24f && yNorm >= 0.68f);
                if (!skip && u.maskEgoCar != 0u && yNorm >= 0.55f) {
                    float t = clamp((yNorm - 0.55f) / 0.29f, 0.0f, 1.0f);
                    float halfW = 0.14f + 0.08f * t;
                    if (fabs(xNorm - 0.50f) <= halfW) skip = true;
                }
                if (!skip) {
                    uint cx = uint(px);
                    uint cy = uint(py);
                    uint lx = uint(clamp(px - u.flankOffPx, 0, int(u.width) - 1));
                    uint rx = uint(clamp(px + u.flankOffPx, 0, int(u.width) - 1));
                    float3 c = applyNightShadowLift(inTex.read(uint2(cx, cy)).rgb, u.nightLiftBlend);
                    float3 cL = applyNightShadowLift(inTex.read(uint2(lx, cy)).rgb, u.nightLiftBlend);
                    float3 cR = applyNightShadowLift(inTex.read(uint2(rx, cy)).rgb, u.nightLiftBlend);
                    classifyAndAccumulate(c, cL, cR, xNorm, yNorm, tgBins);
                }
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < 384u; i += tgSize) {
            uint v = atomic_load_explicit(&tgBins[i], memory_order_relaxed);
            if (v > 0u) {
                atomic_fetch_add_explicit(&outBins[i], v, memory_order_relaxed);
            }
        }
    }

    kernel void lane_curb_scan_nv12(
        texture2d<float, access::read> yTex [[texture(0)]],
        texture2d<float, access::read> uvTex [[texture(1)]],
        device atomic_uint* outBins [[buffer(0)]],
        constant LaneScanUniforms& u [[buffer(1)]],
        uint2 gid [[thread_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        uint2 tgDim [[threads_per_threadgroup]]
    ) {
        uint tgSize = tgDim.x * tgDim.y;
        threadgroup atomic_uint tgBins[384];
        for (uint i = tid; i < 384u; i += tgSize) {
            atomic_store_explicit(&tgBins[i], 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (gid.x < u.gridW && gid.y < u.gridH) {
            int px = int(u.x0 + gid.x * u.strideX);
            int py = int(u.y0 + gid.y * u.strideY);
            if (px < int(u.width) && py < int(u.height)) {
                float xNorm = float(px) / float(u.width);
                float yNorm = float(py) / float(u.height);
                bool skip = (xNorm < 0.24f && yNorm >= 0.68f);
                if (!skip && u.maskEgoCar != 0u && yNorm >= 0.55f) {
                    float t = clamp((yNorm - 0.55f) / 0.29f, 0.0f, 1.0f);
                    float halfW = 0.14f + 0.08f * t;
                    if (fabs(xNorm - 0.50f) <= halfW) skip = true;
                }
                if (!skip) {
                    float3 c = applyNightShadowLift(sampleNV12RGB(yTex, uvTex, px, py, u.width, u.height, u.isFullRangeYUV), u.nightLiftBlend);
                    float3 cL = applyNightShadowLift(sampleNV12RGB(yTex, uvTex, px - u.flankOffPx, py, u.width, u.height, u.isFullRangeYUV), u.nightLiftBlend);
                    float3 cR = applyNightShadowLift(sampleNV12RGB(yTex, uvTex, px + u.flankOffPx, py, u.width, u.height, u.isFullRangeYUV), u.nightLiftBlend);
                    classifyAndAccumulate(c, cL, cR, xNorm, yNorm, tgBins);
                }
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < 384u; i += tgSize) {
            uint v = atomic_load_explicit(&tgBins[i], memory_order_relaxed);
            if (v > 0u) {
                atomic_fetch_add_explicit(&outBins[i], v, memory_order_relaxed);
            }
        }
    }
    """

    public init(preferMetal: Bool = true) {
        var initErr: String? = nil
        if preferMetal {
            if let dev = MTLCreateSystemDefaultDevice(),
               let queue = dev.makeCommandQueue() {
                do {
                    let lib = try dev.makeLibrary(source: Self.mslSource, options: nil)
                    if let fBGRA = lib.makeFunction(name: "lane_curb_scan_bgra"),
                       let fNV12 = lib.makeFunction(name: "lane_curb_scan_nv12"),
                       let buf = dev.makeBuffer(length: Self.totalCounters * MemoryLayout<UInt32>.stride, options: .storageModeShared) {
                        let pBGRA = try dev.makeComputePipelineState(function: fBGRA)
                        let pNV12 = try dev.makeComputePipelineState(function: fNV12)
                        var cache: CVMetalTextureCache?
                        let status = CVMetalTextureCacheCreate(kCFAllocatorDefault, nil, dev, nil, &cache)
                        self.device = dev
                        self.commandQueue = queue
                        self.bgraPipeline = pBGRA
                        self.nv12Pipeline = pNV12
                        self.binBuffer = buf
                        self.textureCache = (status == kCVReturnSuccess) ? cache : nil
                        self.isMetalActive = true
                        self.metalInitError = nil
                        return
                    } else {
                        initErr = "Metal functions or buffer creation failed"
                    }
                } catch {
                    initErr = "Metal shader compile error: \(error.localizedDescription)"
                }
            } else {
                initErr = "MTLCreateSystemDefaultDevice() returned nil"
            }
        }
        self.device = nil
        self.commandQueue = nil
        self.bgraPipeline = nil
        self.nv12Pipeline = nil
        self.binBuffer = nil
        self.textureCache = nil
        self.isMetalActive = false
        self.metalInitError = initErr
    }

    public func resetCache() {
        lock.withLock {
            if let cache = textureCache {
                CVMetalTextureCacheFlush(cache, 0)
            }
            gpuFrameCounter = 0
        }
    }

    /// Stage-5.6.7: Ultra-fast 48-pixel (`12×4`, `< 0.002 ms` read-only) road-region BT.709 luma probe
    /// (`y in [0.50..0.85], x in [0.24..0.95]`, strictly excluding minimap). Returns `nightLiftBlend == 0.0`
    /// whenever `roadLuma >= 0.22` (NEVER brightens daytime!), ramping smoothly to `1.0` for dark night `<= 0.10`.
    public static func computeRoadLumaAndNightLiftBlend(_ pb: CVPixelBuffer) -> (roadLuma: Double, nightLiftBlend: Double) {
        let w = CVPixelBufferGetWidth(pb)
        let h = CVPixelBufferGetHeight(pb)
        guard w >= 32, h >= 32 else { return (0.5, 0.0) }
        CVPixelBufferLockBaseAddress(pb, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pb, .readOnly) }

        let fmt = CVPixelBufferGetPixelFormatType(pb)
        let rx0 = Double(w) * 0.24
        let rx1 = Double(w) * 0.95
        let ry0 = Double(h) * 0.50
        let ry1 = Double(h) * 0.85
        let cols = 12
        let rows = 4
        var lumaSum = 0.0
        var count = 0

        switch fmt {
        case kCVPixelFormatType_32BGRA, kCVPixelFormatType_32ARGB, kCVPixelFormatType_32RGBA:
            guard let base = CVPixelBufferGetBaseAddress(pb) else { return (0.5, 0.0) }
            let bpr = CVPixelBufferGetBytesPerRow(pb)
            let ptr = base.assumingMemoryBound(to: UInt8.self)
            let rOff = (fmt == kCVPixelFormatType_32BGRA) ? 2 : ((fmt == kCVPixelFormatType_32ARGB) ? 1 : 0)
            let gOff = (fmt == kCVPixelFormatType_32BGRA) ? 1 : ((fmt == kCVPixelFormatType_32ARGB) ? 2 : 1)
            let bOff = (fmt == kCVPixelFormatType_32BGRA) ? 0 : ((fmt == kCVPixelFormatType_32ARGB) ? 3 : 2)
            for ry in 0..<rows {
                let py = max(0, min(h - 1, Int(ry0 + (Double(ry) + 0.5) / Double(rows) * (ry1 - ry0))))
                let rowOff = py * bpr
                for rx in 0..<cols {
                    let px = max(0, min(w - 1, Int(rx0 + (Double(rx) + 0.5) / Double(cols) * (rx1 - rx0))))
                    let off = rowOff + px * 4
                    let r = Double(ptr[off + rOff]) / 255.0
                    let g = Double(ptr[off + gOff]) / 255.0
                    let b = Double(ptr[off + bOff]) / 255.0
                    lumaSum += 0.2126 * r + 0.7152 * g + 0.0722 * b
                    count += 1
                }
            }
        case kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange, kCVPixelFormatType_420YpCbCr8BiPlanarFullRange:
            guard CVPixelBufferGetPlaneCount(pb) >= 1,
                  let yBase = CVPixelBufferGetBaseAddressOfPlane(pb, 0) else { return (0.5, 0.0) }
            let bprY = CVPixelBufferGetBytesPerRowOfPlane(pb, 0)
            let yPtr = yBase.assumingMemoryBound(to: UInt8.self)
            let fullRange = (fmt == kCVPixelFormatType_420YpCbCr8BiPlanarFullRange)
            for ry in 0..<rows {
                let py = max(0, min(h - 1, Int(ry0 + (Double(ry) + 0.5) / Double(rows) * (ry1 - ry0))))
                let rowOff = py * bprY
                for rx in 0..<cols {
                    let px = max(0, min(w - 1, Int(rx0 + (Double(rx) + 0.5) / Double(cols) * (rx1 - rx0))))
                    let yRaw = Double(yPtr[rowOff + px]) / 255.0
                    let y = fullRange ? yRaw : max(0.0, min(1.0, (yRaw - 16.0 / 255.0) * (255.0 / 219.0)))
                    lumaSum += y
                    count += 1
                }
            }
        default:
            return (0.5, 0.0)
        }

        guard count > 0 else { return (0.5, 0.0) }
        let roadLuma = lumaSum / Double(count)
        let blend = roadLuma >= 0.22 ? 0.0 : max(0.0, min(1.0, (0.22 - roadLuma) / 0.12))
        return (roadLuma, blend)
    }

    @inline(__always)
    private static func applyNightShadowLiftCPU(_ rgb: (Double, Double, Double), blend: Double) -> (Double, Double, Double) {
        if blend <= 0.001 { return rgb }
        let y = max(0.0, min(1.0, 0.2126 * rgb.0 + 0.7152 * rgb.1 + 0.0722 * rgb.2))
        let cb = (rgb.2 - y) / 1.8556
        let cr = (rgb.0 - y) / 1.5748
        let yLift = pow(max(y, 1e-6), 0.55)
        let yOut = max(0.0, min(1.0, y + blend * (yLift - y) * (1.0 - y * y)))
        return (
            max(0.0, min(1.0, yOut + 1.5748 * cr)),
            max(0.0, min(1.0, yOut - 0.1873 * cb - 0.4681 * cr)),
            max(0.0, min(1.0, yOut + 1.8556 * cb))
        )
    }

    /// Analyze a live `CVPixelBuffer` (720p NV12 or 32BGRA) on M4 Metal GPU (`< 0.35 ms`) with automatic CPU fallback,
    /// fused with `VisionV31` `corridorRoad9`, `roadCenterX`, and `roadFrac`.
    public func analyze(
        pixelBuffer: CVPixelBuffer?,
        corridorRoad9: [Double],
        roadCenterX: Double,
        roadFrac: Double,
        maskEgoCar: Bool = true,
        sectorRoadFrac: [Double] = []
    ) -> V3LaneSnapshot {
        guard let pb = pixelBuffer else { return .empty }
        let w = CVPixelBufferGetWidth(pb)
        let h = CVPixelBufferGetHeight(pb)
        guard w >= 64, h >= 64 else { return .empty }

        let (_, nightLiftBlend) = Self.computeRoadLumaAndNightLiftBlend(pb)

        let x0 = max(0, min(w - 1, Int(Double(w) * 0.04)))
        let x1 = max(x0 + 1, min(w, Int(Double(w) * 0.96)))
        let y0 = max(0, min(h - 1, Int(Double(h) * 0.44)))
        let y1 = max(y0 + 1, min(h, Int(Double(h) * 0.84)))
        let strideX = w >= 960 ? 2 : 1
        let strideY = h >= 540 ? 2 : 1
        let gridW = max(1, (x1 - x0 + strideX - 1) / strideX)
        let gridH = max(1, (y1 - y0 + strideY - 1) / strideY)
        let flankOffPx = max(6, min(30, Int((Double(w) * 0.019).rounded())))

        let fmt = CVPixelBufferGetPixelFormatType(pb)
        let isNV12 = (fmt == kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange
                      || fmt == kCVPixelFormatType_420YpCbCr8BiPlanarFullRange)
        let isFullRangeYUV: UInt32 = (fmt == kCVPixelFormatType_420YpCbCr8BiPlanarFullRange) ? 1 : 0
        let isBGRA = (fmt == kCVPixelFormatType_32BGRA)

        var bins = [UInt32](repeating: 0, count: Self.totalCounters)
        var gpuMs = 0.0
        var ranMetal = false

        if isMetalActive && (isNV12 || isBGRA) {
            ranMetal = lock.withLock {
                autoreleasepool {
                    guard let dev = device,
                          let queue = commandQueue,
                          let outBuf = binBuffer else { return false }

                    let t0 = CFAbsoluteTimeGetCurrent()
                    var uniforms = LaneScanUniforms(
                        width: UInt32(w),
                        height: UInt32(h),
                        x0: UInt32(x0),
                        y0: UInt32(y0),
                        strideX: UInt32(strideX),
                        strideY: UInt32(strideY),
                        gridW: UInt32(gridW),
                        gridH: UInt32(gridH),
                        flankOffPx: Int32(flankOffPx),
                        isFullRangeYUV: isFullRangeYUV,
                        maskEgoCar: maskEgoCar ? 1 : 0,
                        nightLiftBlend: Float(nightLiftBlend)
                    )

                    let hasIOSurface = (CVPixelBufferGetIOSurface(pb) != nil)
                    var cvTex0: CVMetalTexture?
                    var cvTex1: CVMetalTexture?
                    var mtlTex0: MTLTexture?
                    var mtlTex1: MTLTexture?

                    if isNV12 {
                        guard hasIOSurface, let cache = textureCache,
                              CVPixelBufferGetPlaneCount(pb) >= 2 else { return false }
                        let yW = CVPixelBufferGetWidthOfPlane(pb, 0)
                        let yH = CVPixelBufferGetHeightOfPlane(pb, 0)
                        let uvW = CVPixelBufferGetWidthOfPlane(pb, 1)
                        let uvH = CVPixelBufferGetHeightOfPlane(pb, 1)
                        guard CVMetalTextureCacheCreateTextureFromImage(
                            kCFAllocatorDefault, cache, pb, nil, .r8Unorm, yW, yH, 0, &cvTex0
                        ) == kCVReturnSuccess,
                              CVMetalTextureCacheCreateTextureFromImage(
                            kCFAllocatorDefault, cache, pb, nil, .rg8Unorm, uvW, uvH, 1, &cvTex1
                        ) == kCVReturnSuccess,
                              let ct0 = cvTex0, let ct1 = cvTex1,
                              let tY = CVMetalTextureGetTexture(ct0),
                              let tUV = CVMetalTextureGetTexture(ct1) else {
                            return false
                        }
                        mtlTex0 = tY
                        mtlTex1 = tUV
                    } else if isBGRA {
                        if hasIOSurface, let cache = textureCache,
                           CVMetalTextureCacheCreateTextureFromImage(
                            kCFAllocatorDefault, cache, pb, nil, .bgra8Unorm, w, h, 0, &cvTex0
                           ) == kCVReturnSuccess,
                           let ct0 = cvTex0,
                           let tex = CVMetalTextureGetTexture(ct0) {
                            mtlTex0 = tex
                        } else {
                            // Single reused staging texture for non-IOSurface BGRA buffers
                            if stagingBGRA == nil || stagingW != w || stagingH != h {
                                let desc = MTLTextureDescriptor.texture2DDescriptor(
                                    pixelFormat: .bgra8Unorm, width: w, height: h, mipmapped: false
                                )
                                desc.usage = [.shaderRead]
                                desc.storageMode = .shared
                                stagingBGRA = dev.makeTexture(descriptor: desc)
                                stagingW = w
                                stagingH = h
                            }
                            guard let stex = stagingBGRA else { return false }
                            CVPixelBufferLockBaseAddress(pb, .readOnly)
                            if let base = CVPixelBufferGetBaseAddress(pb) {
                                stex.replace(
                                    region: MTLRegionMake2D(0, 0, w, h),
                                    mipmapLevel: 0,
                                    withBytes: base,
                                    bytesPerRow: CVPixelBufferGetBytesPerRow(pb)
                                )
                            }
                            CVPixelBufferUnlockBaseAddress(pb, .readOnly)
                            mtlTex0 = stex
                        }
                    }

                    guard let pipeline = isNV12 ? nv12Pipeline : bgraPipeline,
                          let tex0 = mtlTex0,
                          let cmdBuf = queue.makeCommandBuffer(),
                          let enc = cmdBuf.makeComputeCommandEncoder() else {
                        return false
                    }

                    memset(outBuf.contents(), 0, Self.totalCounters * MemoryLayout<UInt32>.stride)
                    enc.setComputePipelineState(pipeline)
                    enc.setTexture(tex0, index: 0)
                    if isNV12, let tex1 = mtlTex1 {
                        enc.setTexture(tex1, index: 1)
                    }
                    enc.setBuffer(outBuf, offset: 0, index: 0)
                    enc.setBytes(&uniforms, length: MemoryLayout<LaneScanUniforms>.stride, index: 1)

                    let tgW = 16
                    let tgH = 16
                    let threadsPerTG = MTLSize(width: tgW, height: tgH, depth: 1)
                    let tgCount = MTLSize(
                        width: (gridW + tgW - 1) / tgW,
                        height: (gridH + tgH - 1) / tgH,
                        depth: 1
                    )
                    enc.dispatchThreadgroups(tgCount, threadsPerThreadgroup: threadsPerTG)
                    enc.endEncoding()
                    cmdBuf.commit()
                    cmdBuf.waitUntilCompleted()
                    guard cmdBuf.status == .completed else { return false }

                    let srcPtr = outBuf.contents().bindMemory(to: UInt32.self, capacity: Self.totalCounters)
                    for i in 0..<Self.totalCounters {
                        bins[i] = srcPtr[i]
                    }

                    gpuFrameCounter &+= 1
                    if gpuFrameCounter % 60 == 0, let cache = textureCache {
                        CVMetalTextureCacheFlush(cache, 0)
                    }
                    gpuMs = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0
                    return true
                }
            }
        }

        if !ranMetal {
            Self.scanCPUFallback(
                pixelBuffer: pb,
                w: w, h: h,
                x0: x0, y0: y0,
                strideX: strideX, strideY: strideY,
                gridW: gridW, gridH: gridH,
                flankOffPx: flankOffPx,
                maskEgoCar: maskEgoCar,
                nightLiftBlend: nightLiftBlend,
                bins: &bins
            )
            gpuMs = 0.0
        }

        let expectedSamplesPerBin = max(16.0, Double(gridW * gridH) / Double(Self.numBins))
        return Self.fuseLaneHistogram(
            bins: bins,
            expectedSamplesPerBin: expectedSamplesPerBin,
            corridorRoad9: corridorRoad9,
            roadCenterX: roadCenterX,
            roadFrac: roadFrac,
            gpuMs: gpuMs,
            sectorRoadFrac: sectorRoadFrac,
            nightLiftBlend: nightLiftBlend
        )
    }

    // MARK: - Pure-CPU Fallback (Identical HSV + Contrast Classification)

    private static func rgbToHSV(_ r: Double, _ g: Double, _ b: Double) -> (h: Double, s: Double, v: Double) {
        let cmax = max(r, max(g, b))
        let cmin = min(r, min(g, b))
        let delta = cmax - cmin
        var h = 0.0
        if delta > 1e-4 {
            if cmax == r {
                h = 60.0 * (((g - b) / delta).truncatingRemainder(dividingBy: 6.0))
                if h < 0 { h += 360.0 }
            } else if cmax == g {
                h = 60.0 * (((b - r) / delta) + 2.0)
            } else {
                h = 60.0 * (((r - g) / delta) + 4.0)
            }
        }
        let s = cmax > 1e-4 ? (delta / cmax) : 0.0
        return (h, s, cmax)
    }

    private static func scanCPUFallback(
        pixelBuffer pb: CVPixelBuffer,
        w: Int, h: Int,
        x0: Int, y0: Int,
        strideX: Int, strideY: Int,
        gridW: Int, gridH: Int,
        flankOffPx: Int,
        maskEgoCar: Bool,
        nightLiftBlend: Double = 0.0,
        bins: inout [UInt32]
    ) {
        CVPixelBufferLockBaseAddress(pb, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pb, .readOnly) }

        let fmt = CVPixelBufferGetPixelFormatType(pb)
        let readRGB: (Int, Int) -> (Double, Double, Double)

        switch fmt {
        case kCVPixelFormatType_32BGRA, kCVPixelFormatType_32ARGB, kCVPixelFormatType_32RGBA:
            guard let base = CVPixelBufferGetBaseAddress(pb) else { return }
            let bpr = CVPixelBufferGetBytesPerRow(pb)
            let ptr = base.assumingMemoryBound(to: UInt8.self)
            let rOff = (fmt == kCVPixelFormatType_32BGRA) ? 2 : ((fmt == kCVPixelFormatType_32ARGB) ? 1 : 0)
            let gOff = (fmt == kCVPixelFormatType_32BGRA) ? 1 : ((fmt == kCVPixelFormatType_32ARGB) ? 2 : 1)
            let bOff = (fmt == kCVPixelFormatType_32BGRA) ? 0 : ((fmt == kCVPixelFormatType_32ARGB) ? 3 : 2)
            readRGB = { px, py in
                let cx = max(0, min(w - 1, px))
                let cy = max(0, min(h - 1, py))
                let off = cy * bpr + cx * 4
                return (Double(ptr[off + rOff]) / 255.0, Double(ptr[off + gOff]) / 255.0, Double(ptr[off + bOff]) / 255.0)
            }
        case kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange,
             kCVPixelFormatType_420YpCbCr8BiPlanarFullRange:
            guard CVPixelBufferGetPlaneCount(pb) >= 2,
                  let yBase = CVPixelBufferGetBaseAddressOfPlane(pb, 0),
                  let uvBase = CVPixelBufferGetBaseAddressOfPlane(pb, 1) else { return }
            let bprY = CVPixelBufferGetBytesPerRowOfPlane(pb, 0)
            let bprUV = CVPixelBufferGetBytesPerRowOfPlane(pb, 1)
            let yPtr = yBase.assumingMemoryBound(to: UInt8.self)
            let uvPtr = uvBase.assumingMemoryBound(to: UInt8.self)
            let fullRange = (fmt == kCVPixelFormatType_420YpCbCr8BiPlanarFullRange)
            readRGB = { px, py in
                let cx = max(0, min(w - 1, px))
                let cy = max(0, min(h - 1, py))
                let yRaw = Double(yPtr[cy * bprY + cx]) / 255.0
                let uvOff = (cy >> 1) * bprUV + (cx & ~1)
                let cb = Double(uvPtr[uvOff]) / 255.0 - 0.5
                let cr = Double(uvPtr[uvOff + 1]) / 255.0 - 0.5
                if fullRange {
                    return (
                        max(0.0, min(1.0, yRaw + 1.402 * cr)),
                        max(0.0, min(1.0, yRaw - 0.344136 * cb - 0.714136 * cr)),
                        max(0.0, min(1.0, yRaw + 1.772 * cb))
                    )
                } else {
                    let y = max(0.0, min(1.0, (yRaw - 16.0 / 255.0) * (255.0 / 219.0)))
                    return (
                        max(0.0, min(1.0, y + 1.5748 * cr)),
                        max(0.0, min(1.0, y - 0.1873 * cb - 0.4681 * cr)),
                        max(0.0, min(1.0, y + 1.8556 * cb))
                    )
                }
            }
        default:
            return
        }

        let invW = 1.0 / Double(w)
        let invH = 1.0 / Double(h)
        for gy in 0..<gridH {
            let py = y0 + gy * strideY
            if py >= h { break }
            let yNorm = Double(py) * invH
            for gx in 0..<gridW {
                let px = x0 + gx * strideX
                if px >= w { break }
                let xNorm = Double(px) * invW
                if xNorm < 0.24 && yNorm >= 0.68 { continue }
                if maskEgoCar && yNorm >= 0.55 {
                    let t = max(0.0, min(1.0, (yNorm - 0.55) / 0.29))
                    if abs(xNorm - 0.50) <= (0.14 + 0.08 * t) { continue }
                }
                let c = applyNightShadowLiftCPU(readRGB(px, py), blend: nightLiftBlend)
                let cL = applyNightShadowLiftCPU(readRGB(px - flankOffPx, py), blend: nightLiftBlend)
                let cR = applyNightShadowLiftCPU(readRGB(px + flankOffPx, py), blend: nightLiftBlend)
                let hsv = rgbToHSV(c.0, c.1, c.2)
                let hsvL = rgbToHSV(cL.0, cL.1, cL.2)
                let hsvR = rgbToHSV(cR.0, cR.1, cR.2)

                let isYellowColor = (hsv.h >= 30.0 && hsv.h <= 66.0 && hsv.s >= 0.30 && hsv.v >= 0.36
                                     && (c.0 - c.2) >= 0.22 && c.1 >= 0.26)
                // Stage-5.2: allow bright noon-sunlit asphalt flanks (V < 0.78) while keeping dual-flank low-sat rejection of canal water & warm stucco walls
                let leftNeutral = (hsvL.s < 0.26 && hsvL.v >= 0.08 && hsvL.v < 0.78)
                let rightNeutral = (hsvR.s < 0.26 && hsvR.v >= 0.08 && hsvR.v < 0.78)
                let isYellowLine = isYellowColor && leftNeutral && rightNeutral

                let minFlankV = min(hsvL.v, hsvR.v)
                let isWhiteLine = !isYellowLine && (hsv.v >= 0.78 && hsv.s <= 0.16)
                                  && ((hsv.v - minFlankV) >= 0.14) && (minFlankV <= 0.72)

                let isAsphalt = !isYellowLine && !isWhiteLine && (hsv.s <= 0.25 && hsv.v >= 0.10 && hsv.v <= 0.73)
                let isSidewalk = !isYellowLine && !isWhiteLine && (hsv.s <= 0.20 && hsv.v >= 0.74
                                 && hsvL.v >= 0.64 && hsvR.v >= 0.64)

                let b = max(0, min(63, Int(((xNorm - 0.04) / 0.92) * 64.0)))
                let base = b * 6
                if isYellowLine {
                    bins[base] &+= 1
                } else if isWhiteLine {
                    bins[base + 1] &+= 1
                } else if isAsphalt {
                    bins[base + 2] &+= 1
                    if yNorm >= 0.56 { bins[base + 4] &+= 1 }
                } else if isSidewalk {
                    bins[base + 3] &+= 1
                    if yNorm >= 0.56 { bins[base + 5] &+= 1 }
                }
            }
        }
    }

    // MARK: - 64-Bin GPU Histogram + SemSeg Road Fusion (< 0.01 ms CPU)

    public static func fuseLaneHistogram(
        bins: [UInt32],
        expectedSamplesPerBin: Double,
        corridorRoad9: [Double],
        roadCenterX: Double,
        roadFrac: Double,
        gpuMs: Double,
        sectorRoadFrac: [Double] = [],
        nightLiftBlend: Double = 0.0
    ) -> V3LaneSnapshot {
        guard bins.count == Self.totalCounters else { return V3LaneSnapshot(gpuMs: gpuMs, nightLiftBlend: nightLiftBlend) }
        let safeRoad9 = corridorRoad9.count == 9 ? corridorRoad9 : Array(repeating: 0.5, count: 9)
        let n = Self.numBins
        let denom = max(16.0, expectedSamplesPerBin)

        @inline(__always)
        func binXNorm(_ b: Int) -> Double {
            0.04 + (Double(b) + 0.5) / Double(n) * 0.92
        }
        @inline(__always)
        func binRoadSeg(_ b: Int) -> Double {
            let xn = binXNorm(b)
            let idx = max(0, min(8, Int(((xn - 0.05) / 0.90) * 9.0)))
            return safeRoad9[idx]
        }

        var yCnt = [Double](repeating: 0.0, count: n)
        var wCnt = [Double](repeating: 0.0, count: n)
        var aFrac = [Double](repeating: 0.0, count: n)
        var sFrac = [Double](repeating: 0.0, count: n)
        var roadMask = [Bool](repeating: false, count: n)

        var nearAsphaltFlank: Double = 0.0
        var nearSidewalkFlank: Double = 0.0
        var totalAsphaltBins = 0

        for b in 0..<n {
            let base = b * 6
            let yv = Double(bins[base])
            let wv = Double(bins[base + 1])
            let av = Double(bins[base + 2])
            let sv = Double(bins[base + 3])
            let nav = Double(bins[base + 4])
            let nsv = Double(bins[base + 5])

            yCnt[b] = yv
            wCnt[b] = wv
            aFrac[b] = min(1.0, av / denom)
            sFrac[b] = min(1.0, sv / denom)
            let rSeg = binRoadSeg(b)
            roadMask[b] = (aFrac[b] >= 0.22 || (rSeg >= 0.42 && aFrac[b] >= 0.08)) && (sFrac[b] < 0.55)
            if roadMask[b] { totalAsphaltBins += 1 }

            let xn = binXNorm(b)
            if xn >= 0.22 && xn <= 0.78 {
                nearAsphaltFlank += nav
                nearSidewalkFlank += nsv
            }
        }

        // 1. Double-Yellow Centerline Peak (`yellowLineX`, `yellowConf`)
        // Stage-5.1: require street context (`roadFrac >= 0.08 || totalAsphaltBins >= 8`) & local asphalt/road support >= 0.18
        var bestYB = -1
        var bestYScore = 0.0
        let yTarget = max(10.0, denom * 0.055)
        let hasStreetForYellow = (roadFrac >= 0.08 || totalAsphaltBins >= 8)
        if hasStreetForYellow {
            for b in 2..<(n - 2) {
                let smooth = 0.25 * yCnt[b - 1] + 0.50 * yCnt[b] + 0.25 * yCnt[b + 1]
                if smooth < 2.0 { continue }
                var localRoadSupport = binRoadSeg(b)
                for db in -3...3 {
                    let nb = max(0, min(n - 1, b + db))
                    if aFrac[nb] > localRoadSupport { localRoadSupport = aFrac[nb] }
                }
                guard localRoadSupport >= 0.18 else { continue }
                let supportWeight = min(1.0, localRoadSupport * 1.8)
                let score = smooth * supportWeight
                if score > bestYScore {
                    bestYScore = score
                    bestYB = b
                }
            }
        }

        let rawYellowConf = bestYB >= 0 ? min(1.0, bestYScore / yTarget) : 0.0
        let yellowConf = rawYellowConf >= 0.15 ? rawYellowConf : 0.0
        let yellowNorm: Double
        let yellowLineX: Double
        if yellowConf > 0.0 && bestYB >= 0 {
            // Sub-bin quadratic centroid around bestYB
            let bL = max(0, bestYB - 1)
            let bR = min(n - 1, bestYB + 1)
            let wSum = yCnt[bL] + yCnt[bestYB] + yCnt[bR]
            let centroidB = wSum > 1e-6
                ? (Double(bL) * yCnt[bL] + Double(bestYB) * yCnt[bestYB] + Double(bR) * yCnt[bR]) / wSum
                : Double(bestYB)
            yellowNorm = max(0.04, min(0.96, 0.04 + (centroidB + 0.5) / Double(n) * 0.92))
            yellowLineX = max(-1.0, min(1.0, (yellowNorm - 0.5) * 2.0))
        } else {
            yellowNorm = 0.0
            yellowLineX = -1.0
        }

        // 2. Right Edge White Line / Asphalt-to-Sidewalk Curb Transition
        let searchStartB: Int = (yellowConf >= 0.35)
            ? min(n - 3, max(2, bestYB + 4))
            : (n / 2)
        let wTarget = max(8.0, denom * 0.045)
        var bestWhiteB = -1
        var bestWhiteScore = 0.0
        for b in searchStartB..<(n - 1) {
            let smoothW = 0.25 * wCnt[max(0, b - 1)] + 0.50 * wCnt[b] + 0.25 * wCnt[min(n - 1, b + 1)]
            if smoothW > bestWhiteScore {
                bestWhiteScore = smoothW
                bestWhiteB = b
            }
        }
        let whiteBoundConf = bestWhiteB >= 0 ? min(1.0, bestWhiteScore / wTarget) : 0.0

        var curbRightB = -1
        for b in searchStartB..<(n - 1) {
            if roadMask[max(0, b - 1)] && sFrac[b] >= 0.35 {
                curbRightB = b
                break
            }
        }

        // Find contiguous asphalt/road corridor closest to center (or right of yellow)
        let seedCenterB = (yellowConf >= 0.35)
            ? min(n - 2, bestYB + 8)
            : max(0, min(n - 1, Int(((0.5 + 0.5 * max(-1.0, min(1.0, roadCenterX)) - 0.04) / 0.92) * Double(n))))
        var bandL = -1
        var bandR = -1
        var bestBandLen = 0
        var bestBandScore = -1.0
        var runStart = -1
        for b in 0...n {
            let active = (b < n) && roadMask[b]
            if active && runStart < 0 {
                runStart = b
            } else if !active && runStart >= 0 {
                let runEnd = b - 1
                let len = runEnd - runStart + 1
                let mid = 0.5 * Double(runStart + runEnd)
                let distPenalty = abs(mid - Double(seedCenterB)) / Double(n)
                let score = Double(len) * (1.2 - distPenalty)
                if len >= 4 && score > bestBandScore {
                    bestBandScore = score
                    bestBandLen = len
                    bandL = runStart
                    bandR = runEnd
                }
                runStart = -1
            }
        }

        var rightBoundNorm: Double? = nil
        if whiteBoundConf >= 0.35 && bestWhiteB >= searchStartB {
            rightBoundNorm = binXNorm(bestWhiteB)
        } else if curbRightB >= searchStartB {
            rightBoundNorm = binXNorm(curbRightB)
        } else if bandR >= searchStartB {
            rightBoundNorm = binXNorm(bandR)
        }

        // 3. Target Right-Hand Lane Center (`rightLaneX`), `laneWidth`, and `laneConf`
        let rightLaneNorm: Double
        let laneWidth: Double
        let asphaltConf = min(1.0, Double(totalAsphaltBins) / 20.0)

        if yellowConf >= 0.35 {
            if let rNorm = rightBoundNorm, rNorm > yellowNorm + 0.09 {
                let wClamped = max(0.12, min(0.65, rNorm - yellowNorm))
                laneWidth = wClamped
                rightLaneNorm = max(0.08, min(0.92, yellowNorm + 0.50 * wClamped))
            } else {
                laneWidth = 0.34
                rightLaneNorm = min(0.88, yellowNorm + 0.17)
            }
        } else if bandL >= 0 && bandR > bandL {
            let lNorm = binXNorm(bandL)
            let rNorm = binXNorm(bandR)
            let span = rNorm - lNorm
            laneWidth = span >= 0.38 ? min(0.55, span * 0.50) : max(0.12, min(0.55, span))
            let geomTarget = span >= 0.38 ? (lNorm + 0.64 * span) : (0.5 * (lNorm + rNorm))
            let semTarget = 0.5 + 0.5 * max(-1.0, min(1.0, roadCenterX))
            rightLaneNorm = (roadFrac >= 0.08) ? (0.78 * geomTarget + 0.22 * semTarget) : geomTarget
        } else {
            laneWidth = 0.0
            rightLaneNorm = 0.5 + 0.5 * max(-1.0, min(1.0, roadCenterX))
        }

        let rightLaneX = max(-1.0, min(1.0, (rightLaneNorm - 0.5) * 2.0))
        let laneConf = max(0.0, min(1.0, max(yellowConf, max(whiteBoundConf * 0.85, asphaltConf * (bestBandLen >= 6 ? 0.80 : 0.45)))))

        // 4. Sidewalk Intrusion Risk (`onSidewalkRisk`)
        // Stage-5.2: require street context (`roadFrac >= 0.04 || totalAsphaltBins >= 4`) AND suppress false sidewalk
        // risk on bright noon-sunlit asphalt when ANE VisionV31 `RoadSemSeg` confirms drivable road in the center lane!
        let minSidewalkHits = max(18.0, denom * 1.4)
        let centerRoadScore = (safeRoad9[3] + safeRoad9[4] + safeRoad9[5]) / 3.0
        let centerRawRoad = sectorRoadFrac.count == 3 ? sectorRoadFrac[1] : 0.0
        let hasStreetForSidewalk = (roadFrac >= 0.04 || totalAsphaltBins >= 4)
        var onSidewalkRisk = 0.0
        if hasStreetForSidewalk && nearSidewalkFlank >= minSidewalkHits {
            let flankTotal = nearSidewalkFlank + nearAsphaltFlank
            let flankRatio = nearSidewalkFlank / max(1.0, flankTotal)
            let coverageScale = min(1.0, nearSidewalkFlank / (minSidewalkHits * 2.5))
            var risk = flankRatio * (0.65 + 0.35 * coverageScale)
            if centerRawRoad >= 0.45 {
                // ANE VisionV31 confirms center driving lane is real road asphalt -> suppress sunlit glare FP!
                risk *= 0.25
            } else if centerRoadScore < 0.25 && centerRawRoad < 0.22 {
                risk += 0.22 * flankRatio
            } else if centerRoadScore >= 0.55 && nearAsphaltFlank >= nearSidewalkFlank {
                risk *= 0.45
            }
            onSidewalkRisk = max(0.0, min(1.0, risk))
        }

        return V3LaneSnapshot(
            rightLaneX: rightLaneX,
            yellowLineX: yellowLineX,
            yellowConf: yellowConf,
            laneWidth: laneWidth,
            laneConf: laneConf,
            onSidewalkRisk: onSidewalkRisk,
            gpuMs: gpuMs,
            nightLiftBlend: nightLiftBlend
        )
    }
}
