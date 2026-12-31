import Accelerate
import AVFoundation
import CLibChiaki
import CoreGraphics
import CoreImage
import CoreMedia
import CoreML
import CoreText
import CoreVideo
import Foundation
import QuartzCore

/// Weak sink protocol for zero-copy Metal 3D Occupancy Voxel live views (`V3MetalBEVVoxel3DView`).
public protocol V3BEVGridFrameSink: AnyObject {
    func didReceiveBEVGridFrame(_ frame: V3BEV25cmGridFrame)
}

/// Direct zero-SwiftUI-redraw 60 FPS `CALayer.contents` relay for V2.2 Depth & SemSeg previews + BEV 2D/3D Occupancy.
public final class V3PreviewLayerRelay: @unchecked Sendable {
    public enum Channel { case depth, semSeg, depthFog, semSegVivid, bev25cm }
    private struct WeakLayerBox { weak var layer: CALayer? }
    private struct WeakBEV3DSinkBox { weak var sink: V3BEVGridFrameSink? }

    private let lock = NSLock()
    private weak var depthLayer: CALayer?
    private weak var semSegLayer: CALayer?
    private weak var depthFogLayer: CALayer?
    private weak var semSegVividLayer: CALayer?
    private var bev25cmLayers: [WeakLayerBox] = []
    private var bev3DSinks: [WeakBEV3DSinkBox] = []
    private var lastDepth: CGImage?
    private var lastSemSeg: CGImage?
    private var lastDepthFog: CGImage?
    private var lastSemSegVivid: CGImage?
    private var lastBEV25cm: CGImage?
    private var lastBEVGridFrame: V3BEV25cmGridFrame?
    private var bev3DDrainScheduled: Bool = false
    private var previewTimestamps: [Double] = []

    public init() {}

    public var hasOverlaySubscribers: Bool {
        lock.withLock { depthFogLayer != nil || semSegVividLayer != nil }
    }

    public var hasBEVSubscriber: Bool {
        lock.withLock {
            bev25cmLayers.removeAll { $0.layer == nil }
            return !bev25cmLayers.isEmpty
        }
    }

    public var hasBEV3DSubscriber: Bool {
        lock.withLock {
            bev3DSinks.removeAll { $0.sink == nil }
            return !bev3DSinks.isEmpty
        }
    }

    /// True whenever ANY native Cockpit 3D Voxel or 2D BEV radar viewport is attached (`0 ms` passive throttle -> 30–60 FPS!).
    public var hasLivePreviewSubscriber: Bool {
        lock.withLock {
            bev3DSinks.removeAll { $0.sink == nil }
            bev25cmLayers.removeAll { $0.layer == nil }
            return !bev3DSinks.isEmpty || !bev25cmLayers.isEmpty
        }
    }

    public func attachBEV3DSink(_ sink: V3BEVGridFrameSink) {
        let initial: V3BEV25cmGridFrame? = lock.withLock {
            bev3DSinks.removeAll { $0.sink == nil }
            if !bev3DSinks.contains(where: { $0.sink === sink }) {
                bev3DSinks.append(WeakBEV3DSinkBox(sink: sink))
            }
            return lastBEVGridFrame
        }
        if let initial {
            DispatchQueue.main.async { [weak sink] in
                sink?.didReceiveBEVGridFrame(initial)
            }
        }
    }

    public func detachBEV3DSink(_ sink: V3BEVGridFrameSink) {
        lock.withLock {
            bev3DSinks.removeAll { $0.sink == nil || $0.sink === sink }
        }
    }

    /// Zero-pileup coalescing delivery to all attached native 3D Occupancy Voxel sinks (`30–60 FPS` butter-smooth!).
    public func publishBEVGridFrame(_ frame: V3BEV25cmGridFrame) {
        let shouldSchedule: Bool = lock.withLock {
            lastBEVGridFrame = frame
            bev3DSinks.removeAll { $0.sink == nil }
            guard !bev3DSinks.isEmpty else { return false }
            if bev3DDrainScheduled { return false }
            bev3DDrainScheduled = true
            return true
        }
        guard shouldSchedule else { return }
        DispatchQueue.main.async { [weak self] in
            guard let self else { return }
            let (latest, targets): (V3BEV25cmGridFrame?, [V3BEVGridFrameSink]) = self.lock.withLock {
                self.bev3DDrainScheduled = false
                self.bev3DSinks.removeAll { $0.sink == nil }
                return (self.lastBEVGridFrame, self.bev3DSinks.compactMap { $0.sink })
            }
            guard let latest else { return }
            for s in targets {
                s.didReceiveBEVGridFrame(latest)
            }
        }
    }

    public func attach(layer: CALayer, channel: Channel) {
        let initial: CGImage? = lock.withLock {
            switch channel {
            case .depth:
                depthLayer = layer
                return lastDepth
            case .semSeg:
                semSegLayer = layer
                return lastSemSeg
            case .depthFog:
                depthFogLayer = layer
                return lastDepthFog
            case .semSegVivid:
                semSegVividLayer = layer
                return lastSemSegVivid
            case .bev25cm:
                bev25cmLayers.removeAll { $0.layer == nil }
                if !bev25cmLayers.contains(where: { $0.layer === layer }) {
                    bev25cmLayers.append(WeakLayerBox(layer: layer))
                }
                return lastBEV25cm
            }
        }
        if let initial {
            DispatchQueue.main.async {
                CATransaction.begin()
                CATransaction.setDisableActions(true)
                layer.contents = initial
                CATransaction.commit()
            }
        }
    }

    public func detach(channel: Channel) {
        lock.withLock {
            switch channel {
            case .depth: depthLayer = nil
            case .semSeg: semSegLayer = nil
            case .depthFog: depthFogLayer = nil
            case .semSegVivid: semSegVividLayer = nil
            case .bev25cm: bev25cmLayers.removeAll()
            }
        }
    }

    public func detach(layer: CALayer, channel: Channel) {
        lock.withLock {
            switch channel {
            case .depth: if depthLayer === layer { depthLayer = nil }
            case .semSeg: if semSegLayer === layer { semSegLayer = nil }
            case .depthFog: if depthFogLayer === layer { depthFogLayer = nil }
            case .semSegVivid: if semSegVividLayer === layer { semSegVividLayer = nil }
            case .bev25cm: bev25cmLayers.removeAll { $0.layer == nil || $0.layer === layer }
            }
        }
    }

    public func publishBEV(_ image: CGImage) {
        let targets: [CALayer] = lock.withLock {
            lastBEV25cm = image
            bev25cmLayers.removeAll { $0.layer == nil }
            return bev25cmLayers.compactMap { $0.layer }
        }
        guard !targets.isEmpty else { return }
        DispatchQueue.main.async {
            CATransaction.begin()
            CATransaction.setDisableActions(true)
            for layer in targets {
                layer.contents = image
            }
            CATransaction.commit()
        }
    }

    public func publish(
        depth: CGImage?,
        semSeg: CGImage?,
        depthFog: CGImage? = nil,
        semSegVivid: CGImage? = nil
    ) {
        let now = Date().timeIntervalSinceReferenceDate
        let targets: (CALayer?, CALayer?, CALayer?, CALayer?) = lock.withLock {
            if let depth { lastDepth = depth }
            if let semSeg { lastSemSeg = semSeg }
            if let depthFog { lastDepthFog = depthFog }
            if let semSegVivid { lastSemSegVivid = semSegVivid }
            previewTimestamps.append(now)
            let cutoff = now - 2.0
            if let firstValid = previewTimestamps.firstIndex(where: { $0 >= cutoff }), firstValid > 0 {
                previewTimestamps.removeFirst(firstValid)
            }
            return (depthLayer, semSegLayer, depthFogLayer, semSegVividLayer)
        }
        guard targets.0 != nil || targets.1 != nil || targets.2 != nil || targets.3 != nil else { return }
        DispatchQueue.main.async {
            CATransaction.begin()
            CATransaction.setDisableActions(true)
            if let depth, let dLayer = targets.0 {
                dLayer.contents = depth
            }
            if let semSeg, let sLayer = targets.1 {
                sLayer.contents = semSeg
            }
            if let depthFog, let fLayer = targets.2 {
                fLayer.contents = depthFog
            }
            if let semSegVivid, let vLayer = targets.3 {
                vLayer.contents = semSegVivid
            }
            CATransaction.commit()
        }
    }

    public var livePreviewFPS: Double {
        let now = Date().timeIntervalSinceReferenceDate
        return lock.withLock {
            let cutoff = now - 2.0
            let cnt = previewTimestamps.reduce(0) { $0 + ($1 >= cutoff ? 1 : 0) }
            return Double(cnt) / 2.0
        }
    }
}

// MARK: - 1. S1 State, QTE, Detection & Perception Types

/// High-level semantic gameplay state judged from V2.2-Final's 13-class GameState head with EMA hysteresis.
public enum V3S1State: String, CaseIterable, Codable, Sendable {
    case inVehicle = "in_vehicle"
    case onFoot = "on_foot"
    case menu = "menu"
    case map = "map"
    case loading = "loading"
    case cutscene = "cutscene"
    case inWater = "in_water"
    case inCombat = "in_combat"
    case busted = "busted"
    case indoors = "indoors"
    case unknown = "unknown"

    public var displayNameZh: String {
        switch self {
        case .inVehicle: return "🚗 駕駛中"
        case .onFoot: return "🚶 步行中"
        case .menu: return "📋 選單畫面"
        case .map: return "🗺️ 全螢幕地圖"
        case .loading: return "⏳ 載入畫面"
        case .cutscene: return "🎬 劇情過場"
        case .inWater: return "🌊 水域游泳"
        case .inCombat: return "⚔️ 戰鬥交火"
        case .busted: return "🚔 落網/重來"
        case .indoors: return "🏠 室內空間"
        case .unknown: return "❓ 辨識中"
        }
    }
}

/// 4-class QTE / prompt detector from V2.2-Final `qte_logits [1, 4]`.
public enum V3QTEClass: String, CaseIterable, Codable, Sendable {
    case none = "none"
    case doorPrompt = "door_prompt"
    case lockpickHotwire = "lockpick_hotwire"
    case menuConfirm = "menu_confirm"

    public var displayNameZh: String {
        switch self {
        case .none: return "無"
        case .doorPrompt: return "車門互動(△)"
        case .lockpickHotwire: return "開鎖/接電(R搖桿)"
        case .menuConfirm: return "選單確認(✕/○)"
        }
    }
}

/// Pure-CPU bottom-left minimap navigation snapshot:
/// 1) Player arrow heading (`arrowHeadingDeg`: 0°=UP/camera forward, +90°=right, -90°=left, ±180°=facing camera)
/// 2) Top-down GPS route bearing (`gpsHeadingDeg`: aligned with camera Depth view)
/// 3) Heading-corrected relative steering angle (`correctedTurnDeg = wrap180(gpsHeadingDeg - arrowHeadingDeg)`).
public struct V3MinimapNavSnapshot: Codable, Equatable, Sendable {
    public let arrowDetected: Bool
    public let arrowHeadingDeg: Double
    public let arrowConfidence: Double
    public let arrowNormX: Double
    public let arrowNormY: Double
    public let gpsRouteDetected: Bool
    public let gpsRouteColor: String
    public let gpsConf: Double
    public let gpsHeadingDeg: Double
    public let correctedTurnDeg: Double
    public let correctedNavSteer: Double
    public let depthAlignedBias: Double
    /// True when the detected GPS route exits exclusively behind the player arrow (wrong-way / U-turn needed).
    public let gpsBehindVehicle: Bool
    /// True when a U-turn is required (`gpsBehindVehicle == true`), commanding strong `±0.95` turn steer.
    public let gpsUturnNeeded: Bool
    /// Dual-band Mint-Cyan GPS lookahead: NEAR band (`~6..19 px` @ 360p / `~15..38 px` @ 720p) steer in `[-1, +1]`.
    public let minimapNearSteer: Double
    /// Dual-band Mint-Cyan GPS lookahead: FAR band (`80–200 ft` upcoming turn) steer in `[-1, +1]`.
    public let minimapFarSteer: Double
    /// Upcoming turn severity in `[0, 1]` (`>= 0.35` signals an upcoming turn 2–3s early for pre-braking & lane pre-positioning).
    public let minimapTurnAhead: Double
    /// Stage-5 4-point lookahead + destination lock (`obs.route`).
    public let route: V3RouteSnapshot
    /// Stage-5.2 minimap water & road radar (`obs.minimapGeo`).
    public let minimapGeo: V3MinimapGeoSnapshot
    /// Stage-5.6.2: True when `route.destInMinimap` came from the post-arrival unringed `[spray]` fallback (keeps the 45s window strictly bounded to real 4-arc cyan ring arrivals!).
    public let destFromPostArrivalUnringed: Bool

    public init(
        arrowDetected: Bool,
        arrowHeadingDeg: Double,
        arrowConfidence: Double,
        arrowNormX: Double,
        arrowNormY: Double,
        gpsRouteDetected: Bool,
        gpsRouteColor: String,
        gpsConf: Double,
        gpsHeadingDeg: Double,
        correctedTurnDeg: Double,
        correctedNavSteer: Double,
        depthAlignedBias: Double,
        gpsBehindVehicle: Bool = false,
        gpsUturnNeeded: Bool = false,
        minimapNearSteer: Double = 0.0,
        minimapFarSteer: Double = 0.0,
        minimapTurnAhead: Double = 0.0,
        route: V3RouteSnapshot = .empty,
        minimapGeo: V3MinimapGeoSnapshot = .empty,
        destFromPostArrivalUnringed: Bool = false
    ) {
        self.arrowDetected = arrowDetected
        self.arrowHeadingDeg = arrowHeadingDeg
        self.arrowConfidence = arrowConfidence
        self.arrowNormX = arrowNormX
        self.arrowNormY = arrowNormY
        self.gpsRouteDetected = gpsRouteDetected
        self.gpsRouteColor = gpsRouteColor
        self.gpsConf = gpsConf
        self.gpsHeadingDeg = gpsHeadingDeg
        self.correctedTurnDeg = correctedTurnDeg
        self.correctedNavSteer = correctedNavSteer
        self.depthAlignedBias = depthAlignedBias
        self.gpsBehindVehicle = gpsBehindVehicle
        self.gpsUturnNeeded = gpsUturnNeeded
        self.minimapNearSteer = minimapNearSteer.isFinite ? max(-1.0, min(1.0, minimapNearSteer)) : 0.0
        self.minimapFarSteer = minimapFarSteer.isFinite ? max(-1.0, min(1.0, minimapFarSteer)) : 0.0
        self.minimapTurnAhead = minimapTurnAhead.isFinite ? max(0.0, min(1.0, minimapTurnAhead)) : 0.0
        self.route = route
        self.minimapGeo = minimapGeo
        self.destFromPostArrivalUnringed = destFromPostArrivalUnringed
    }

    private enum CodingKeys: String, CodingKey {
        case arrowDetected, arrowHeadingDeg, arrowConfidence, arrowNormX, arrowNormY
        case gpsRouteDetected, gpsRouteColor, gpsConf, gpsHeadingDeg
        case correctedTurnDeg, correctedNavSteer, depthAlignedBias
        case gpsBehindVehicle, gpsUturnNeeded
        case minimapNearSteer, minimapFarSteer, minimapTurnAhead
        case route, minimapGeo, destFromPostArrivalUnringed
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        self.arrowDetected = try c.decode(Bool.self, forKey: .arrowDetected)
        self.arrowHeadingDeg = try c.decode(Double.self, forKey: .arrowHeadingDeg)
        self.arrowConfidence = try c.decode(Double.self, forKey: .arrowConfidence)
        self.arrowNormX = try c.decode(Double.self, forKey: .arrowNormX)
        self.arrowNormY = try c.decode(Double.self, forKey: .arrowNormY)
        self.gpsRouteDetected = try c.decode(Bool.self, forKey: .gpsRouteDetected)
        self.gpsRouteColor = try c.decode(String.self, forKey: .gpsRouteColor)
        self.gpsConf = try c.decode(Double.self, forKey: .gpsConf)
        self.gpsHeadingDeg = try c.decode(Double.self, forKey: .gpsHeadingDeg)
        self.correctedTurnDeg = try c.decode(Double.self, forKey: .correctedTurnDeg)
        self.correctedNavSteer = try c.decode(Double.self, forKey: .correctedNavSteer)
        self.depthAlignedBias = try c.decode(Double.self, forKey: .depthAlignedBias)
        self.gpsBehindVehicle = try c.decodeIfPresent(Bool.self, forKey: .gpsBehindVehicle) ?? false
        self.gpsUturnNeeded = try c.decodeIfPresent(Bool.self, forKey: .gpsUturnNeeded) ?? false
        self.minimapNearSteer = try c.decodeIfPresent(Double.self, forKey: .minimapNearSteer) ?? 0.0
        self.minimapFarSteer = try c.decodeIfPresent(Double.self, forKey: .minimapFarSteer) ?? 0.0
        self.minimapTurnAhead = try c.decodeIfPresent(Double.self, forKey: .minimapTurnAhead) ?? 0.0
        self.route = try c.decodeIfPresent(V3RouteSnapshot.self, forKey: .route) ?? .empty
        self.minimapGeo = try c.decodeIfPresent(V3MinimapGeoSnapshot.self, forKey: .minimapGeo) ?? .empty
        self.destFromPostArrivalUnringed = try c.decodeIfPresent(Bool.self, forKey: .destFromPostArrivalUnringed) ?? false
    }

    public var arrowFacingCamera: Bool {
        arrowDetected && abs(arrowHeadingDeg) > 115.0
    }

    public static let empty = V3MinimapNavSnapshot(
        arrowDetected: false,
        arrowHeadingDeg: 0.0,
        arrowConfidence: 0.0,
        arrowNormX: 0.125,
        arrowNormY: 0.919,
        gpsRouteDetected: false,
        gpsRouteColor: "none",
        gpsConf: 0.0,
        gpsHeadingDeg: 0.0,
        correctedTurnDeg: 0.0,
        correctedNavSteer: 0.0,
        depthAlignedBias: 0.0,
        gpsBehindVehicle: false,
        gpsUturnNeeded: false
    )

    public static func directionLabelZh(_ deg: Double) -> String {
        let a = deg
        let signStr = String(format: "%+.0f°", a)
        if abs(a) <= 18 { return "↑ 正前 (\(signStr))" }
        if a > 18 && a <= 65 { return "↗ 前偏右 (\(signStr))" }
        if a > 65 && a <= 115 { return "→ 正右 (\(signStr))" }
        if a > 115 && a <= 155 { return "↘ 右後/面鏡 (\(signStr))" }
        if a < -18 && a >= -65 { return "↖ 前偏左 (\(signStr))" }
        if a < -65 && a >= -115 { return "← 正左 (\(signStr))" }
        if a < -115 && a >= -155 { return "↙ 左後/面鏡 (\(signStr))" }
        return "↓ 面向鏡頭 (\(signStr))"
    }

    public static func turnInstructionZh(_ deg: Double, hasGps: Bool) -> String {
        guard hasGps else { return "無導航路線" }
        let s = String(format: "%+.0f°", deg)
        if abs(deg) <= 12 { return "⬆️ 直行對齊 (\(s))" }
        if deg > 12 && deg <= 55 { return "↗️ 右轉修正 (\(s))" }
        if deg > 55 && deg <= 125 { return "➡️ 大幅右轉 (\(s))" }
        if deg < -12 && deg >= -55 { return "↖️ 左轉修正 (\(s))" }
        if deg < -55 && deg >= -125 { return "⬅️ 大幅左轉 (\(s))" }
        return "🔄 反向需迴轉 (\(s))"
    }

    public func toDictionary(depthClearanceLCR: [Double]? = nil) -> [String: Any] {
        let lcr = (depthClearanceLCR?.count == 3) ? depthClearanceLCR! : [0.85, 0.85, 0.85]
        let targetSectorIdx = depthAlignedBias < -0.22 ? 0 : (depthAlignedBias > 0.22 ? 2 : 1)
        let targetSectorClear = lcr[targetSectorIdx]
        let conflict = gpsRouteDetected && targetSectorClear < 0.30
        return [
            "arrowDetected": arrowDetected,
            "arrowHeadingDeg": (arrowHeadingDeg * 10.0).rounded() / 10.0,
            "arrowHeadingZh": arrowDetected ? Self.directionLabelZh(arrowHeadingDeg) : "未偵測小地圖箭頭",
            "arrowFacingCamera": arrowFacingCamera,
            "arrowConfidence": (arrowConfidence * 1000.0).rounded() / 1000.0,
            "arrowNormPos": [(arrowNormX * 1000.0).rounded() / 1000.0, (arrowNormY * 1000.0).rounded() / 1000.0],
            "gpsRouteDetected": gpsRouteDetected,
            "gpsRouteColor": gpsRouteColor,
            "gpsConf": (gpsConf * 1000.0).rounded() / 1000.0,
            "gpsHeadingDeg": (gpsHeadingDeg * 10.0).rounded() / 10.0,
            "gpsHeadingZh": gpsRouteDetected ? Self.directionLabelZh(gpsHeadingDeg) : "無導航路線",
            "correctedTurnDeg": (correctedTurnDeg * 10.0).rounded() / 10.0,
            "correctedTurnZh": Self.turnInstructionZh(correctedTurnDeg, hasGps: gpsRouteDetected),
            "correctedNavSteer": (correctedNavSteer * 1000.0).rounded() / 1000.0,
            "depthAlignedBias": (depthAlignedBias * 1000.0).rounded() / 1000.0,
            "gpsBehindVehicle": gpsBehindVehicle,
            "gpsUturnNeeded": gpsUturnNeeded,
            "minimapNearSteer": (minimapNearSteer * 1000.0).rounded() / 1000.0,
            "minimapFarSteer": (minimapFarSteer * 1000.0).rounded() / 1000.0,
            "minimapTurnAhead": (minimapTurnAhead * 1000.0).rounded() / 1000.0,
            "route": route.toDictionary(),
            "minimapGeo": minimapGeo.toDictionary(),
            "depthTargetSector": targetSectorIdx == 0 ? "L" : (targetSectorIdx == 2 ? "R" : "C"),
            "depthTargetClearance": (targetSectorClear * 1000.0).rounded() / 1000.0,
            "depthGpsConflict": conflict
        ]
    }
}

/// Decoded 2D CenterNet detection box from V2.2-Final `det_hm_logits [1,6,36,64]` + `det_wh [1,2,36,64]`.
public struct V3DetBox: Codable, Equatable, Sendable {
    public let label: String
    public let classIndex: Int
    public let cx: Double
    public let cy: Double
    public let w: Double
    public let h: Double
    public let confidence: Double
    /// True when this detection corresponds to the third-person protagonist (on-foot) or chase-cam ego vehicle (in-vehicle).
    public let isEgo: Bool

    public init(
        label: String,
        classIndex: Int,
        cx: Double,
        cy: Double,
        w: Double,
        h: Double,
        confidence: Double,
        isEgo: Bool = false
    ) {
        self.label = label
        self.classIndex = classIndex
        self.cx = cx
        self.cy = cy
        self.w = w
        self.h = h
        self.confidence = confidence
        self.isEgo = isEgo
    }

    private enum CodingKeys: String, CodingKey {
        case label, classIndex, cx, cy, w, h, confidence, isEgo
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        self.label = try c.decode(String.self, forKey: .label)
        self.classIndex = try c.decode(Int.self, forKey: .classIndex)
        self.cx = try c.decode(Double.self, forKey: .cx)
        self.cy = try c.decode(Double.self, forKey: .cy)
        self.w = try c.decode(Double.self, forKey: .w)
        self.h = try c.decode(Double.self, forKey: .h)
        self.confidence = try c.decode(Double.self, forKey: .confidence)
        self.isEgo = try c.decodeIfPresent(Bool.self, forKey: .isEgo) ?? false
    }
}

/// Optional lightweight CPU DirectCV hints passed into `WorldModelV3Pipeline.step(...)`
/// to power deterministic QTE lockpick/hotwire, minimap anti-FP cutscene guarding, and pause-menu recovery
/// with 0% Metal GPU overhead!
public struct V3RuleHints: Equatable, Codable, Sendable {
    public let redGlowRatio: Double
    /// Active CV/OCR QTE hint: `"lockpick_r"`, `"lockpick_l"`, `"key_cloner"`, `"mash_square"`, or `""` / `"none"`.
    public let activeQTEType: String
    public let minimapVisible: Bool
    public let cvIsPausedMenu: Bool
    /// Live 60Hz bottom-left minimap GPS detection & Pure-Pursuit / near-offset steering hint.
    public let gpsDetected: Bool
    public let navSteer: Double?
    /// Harness progress flags synced from `NativeChiakiSession`.
    public let hasMarkedSprayShop: Bool
    public let isMapSearchRunning: Bool
    public let isPayNSpraySellMenu: Bool
    /// GTA 6 smart-key car-door menu (`"△ 複製鑰匙"` + `"□ 破窗"`): must HOLD △, NEVER spin R-stick!
    public let isKeyClonerDoorMenu: Bool
    /// Any locked car-door prompt (`"複製鑰匙"` / `"勾門鎖"` / `"門鎖"` / `"破窗"`).
    public let isLockedDoorPrompt: Bool
    /// Front-hood / trunk `"打開"` / `"關閉"` prompt: sidestep to side door instead of popping hood.
    public let isHoodOrTrunkPrompt: Bool
    /// Passenger-seat `"換座位"` prompt: tap `dpad_right` to slide into driver's seat.
    public let isPassengerSeatPrompt: Bool
    /// BEV V3.8j (#2647): GTA VI on-foot NPC interaction focus prompt (`平息 / 警告 / 遊客 / 問候 / 挑釁 / 威脅 / 對峙 / 搶劫`) — impossible while seated inside a car!
    public let isOnFootNpcPrompt: Bool
    /// BEV V3.8k (#2769): Water swimming / diving OCR prompt (`潛水` / `潜水`) — corroborates dark-pier immersion.
    public let isWaterSwimPrompt: Bool
    /// BEV V3.8o (#2861/#2863 P0 #2): Pause/Map menu OCR (`地圖`/`遊戲`/`設定`/`攝影工坊`/`返回`) — prevents pause-fade `s1=on_foot` from wiping `physEngineActive`!
    public let isPauseOrMapMenuPrompt: Bool

    public init(
        redGlowRatio: Double = 0.0,
        activeQTEType: String = "",
        minimapVisible: Bool = false,
        cvIsPausedMenu: Bool = false,
        gpsDetected: Bool = false,
        navSteer: Double? = nil,
        hasMarkedSprayShop: Bool = false,
        isMapSearchRunning: Bool = false,
        isPayNSpraySellMenu: Bool = false,
        isKeyClonerDoorMenu: Bool = false,
        isLockedDoorPrompt: Bool = false,
        isHoodOrTrunkPrompt: Bool = false,
        isPassengerSeatPrompt: Bool = false,
        isOnFootNpcPrompt: Bool = false,
        isWaterSwimPrompt: Bool = false,
        isPauseOrMapMenuPrompt: Bool = false
    ) {
        self.redGlowRatio = redGlowRatio
        self.activeQTEType = activeQTEType
        self.minimapVisible = minimapVisible
        self.cvIsPausedMenu = cvIsPausedMenu
        self.gpsDetected = gpsDetected
        self.navSteer = navSteer
        self.hasMarkedSprayShop = hasMarkedSprayShop
        self.isMapSearchRunning = isMapSearchRunning
        self.isPayNSpraySellMenu = isPayNSpraySellMenu
        self.isKeyClonerDoorMenu = isKeyClonerDoorMenu
        self.isLockedDoorPrompt = isLockedDoorPrompt
        self.isHoodOrTrunkPrompt = isHoodOrTrunkPrompt
        self.isPassengerSeatPrompt = isPassengerSeatPrompt
        self.isOnFootNpcPrompt = isOnFootNpcPrompt
        self.isWaterSwimPrompt = isWaterSwimPrompt
        self.isPauseOrMapMenuPrompt = isPauseOrMapMenuPrompt
    }

    public static let empty = V3RuleHints()
}

/// Compile-safe zero-cost retired facade for the legacy 13-rule S0 engine (all policy & safety rules now execute in MinimalFSM GF/SF).
public struct V3RetiredRuleEngineFacade: Sendable {
    public init() {}
    public func attachProjectConfig(projectDir: String) {}
    public func resetSession() {}
    public func resetStats() {}
    @discardableResult
    public func setMode(ruleId: String, mode: V3RuleMode) -> Bool { false }
    public func statusEntries() -> [V3RuleStatusEntry] { [] }
    public func statusDictionary() -> [String: Any] {
        [
            "rules": [] as [[String: Any]],
            "totalEvalFrames": 0,
            "retiredToMinimalFSM": true
        ]
    }
}

/// Traffic-immune AND 1★+ police-flash-immune pure-CPU bottom-left minimap pixel odometer (`< 0.008 ms` CPU, 0% Metal GPU):
/// Samples a 4-tap `2×2`-averaged `32×18` (`576`-cell) luminance + police-flash chroma grid inside the bottom-left minimap ROI
/// (`x in [0.03..0.21], y in [0.78..0.94]`), matching `epoch_scoreboard_runner.py`'s `MinimapOdometer`.
/// Uses zero-mean per-frame luminance L1 diff (`abs((cur - mean_cur) - (ref - mean_ref))`) plus a street-edge gradient
/// correlation gate (`structGate = clamp((1 - edgeCorr - 0.025) / 0.080, 0, 1)`) whenever `1★+` police red/blue siren OR
/// `1★` dark-blue pulsing search-zone wave is detected (`flashFrac >= 0.10 || |Δ(meanR - meanB)| >= 12.0`).
/// Exposes `max(rolling05sMaxNonZeroAdjDiff, anchor05sDiff)` so:
///   1) 30fps-in-54Hz duplicate ticks NEVER alias `minimapDiff` to `0.0` while driving,
///   2) Slow creeping and straight-highway `0★` driving preserve full zero-mean L1 displacement,
///   3) Shimmering ocean waves, passing street traffic, tire smoke, uniform brightness flashes, AND `1★+` pulsing blue/red
///      police minimap overlays on a stationary wedged vehicle drop cleanly to `< 0.2` (`~0.0`),
///   4) Genuine `1★+` police evasion driving retains full displacement (`8..30+`)!
public struct V3MinimapOdometer: Sendable {
    public static let gridW: Int = 32
    public static let gridH: Int = 18
    public static let gridCount: Int = 32 * 18
    public static let gradCount: Int = (32 - 1) * (18 - 1)
    public static let roiX0: Double = 0.03
    public static let roiY0: Double = 0.78
    public static let roiX1: Double = 0.21
    public static let roiY1: Double = 0.94

    private struct AnchorSnapshot: Sendable {
        let ts: TimeInterval
        let grid: [Float]
        let mean: Float
        let grad: [Float]
        let gradMean: Float
        let flashFrac: Double
        let rbBias: Double
    }

    private var prevGrid = [Float](repeating: 0, count: 32 * 18)
    private var prevMean: Float = 0.0
    private var prevGrad = [Float](repeating: 0, count: (32 - 1) * (18 - 1))
    private var prevGradMean: Float = 0.0
    private var prevFlashFrac: Double = 0.0
    private var prevRBBias: Double = 0.0

    private var curGrid = [Float](repeating: 0, count: 32 * 18)
    private var curGrad = [Float](repeating: 0, count: (32 - 1) * (18 - 1))
    private var curFlashFrac: Double = 0.0
    private var curRBBias: Double = 0.0

    private var hasPrev: Bool = false
    private var lastTs: TimeInterval = 0.0
    private var nonzeroWindow: [(ts: TimeInterval, diff: Double)] = []
    private var anchorRing: [AnchorSnapshot] = []
    public private(set) var latestDiff: Double = 0.0

    public init() {}

    public mutating func reset() {
        hasPrev = false
        lastTs = 0.0
        prevMean = 0.0
        prevGradMean = 0.0
        prevFlashFrac = 0.0
        prevRBBias = 0.0
        curFlashFrac = 0.0
        curRBBias = 0.0
        nonzeroWindow.removeAll(keepingCapacity: true)
        anchorRing.removeAll(keepingCapacity: true)
        latestDiff = 0.0
    }

    /// Unified GTA VI police red/blue active siren + `1★` pulsing dark-blue search-zone predicate
    /// (strictly disjoint from Stage-5.2 cyan-teal ocean water where `b - g <= 34`).
    @inline(__always)
    private static func isPoliceTintRGB(r: Float, g: Float, b: Float) -> Bool {
        if r >= 130.0 && (r - g) >= 40.0 && (r - b) >= 40.0 { return true }
        if b >= 70.0 && (b - r) >= 40.0 && (b - g) >= 26.0 && (b - g) > (g - r) * 0.90 { return true }
        return false
    }

    public mutating func updateFromBGRA(
        _ bgra: [UInt8],
        width: Int,
        height: Int,
        bytesPerRow: Int,
        nowTs: TimeInterval
    ) -> Double {
        guard width >= 32, height >= 32, bytesPerRow >= width * 4, bgra.count >= bytesPerRow * height else {
            return latestDiff
        }
        let x0 = max(0, min(width - 2, Int((Double(width) * Self.roiX0).rounded())))
        let y0 = max(0, min(height - 2, Int((Double(height) * Self.roiY0).rounded())))
        let x1 = max(x0 + 2, min(width, Int((Double(width) * Self.roiX1).rounded())))
        let y1 = max(y0 + 2, min(height, Int((Double(height) * Self.roiY1).rounded())))
        let spanW = x1 - x0
        let spanH = y1 - y0
        var flashCount = 0
        var rbSum: Float = 0.0
        bgra.withUnsafeBufferPointer { buf in
            guard let ptr = buf.baseAddress else { return }
            var idx = 0
            for gy in 0..<Self.gridH {
                let py0 = min(height - 1, y0 + ((gy * 4 + 1) * spanH) / (Self.gridH * 4))
                let py1 = min(height - 1, y0 + ((gy * 4 + 3) * spanH) / (Self.gridH * 4))
                let row0 = py0 * bytesPerRow
                let row1 = py1 * bytesPerRow
                for gx in 0..<Self.gridW {
                    let px0 = min(width - 1, x0 + ((gx * 4 + 1) * spanW) / (Self.gridW * 4))
                    let px1 = min(width - 1, x0 + ((gx * 4 + 3) * spanW) / (Self.gridW * 4))
                    let o00 = row0 + px0 * 4
                    let o01 = row0 + px1 * 4
                    let o10 = row1 + px0 * 4
                    let o11 = row1 + px1 * 4
                    let b = 0.25 * (Float(ptr[o00]) + Float(ptr[o01]) + Float(ptr[o10]) + Float(ptr[o11]))
                    let g = 0.25 * (Float(ptr[o00 + 1]) + Float(ptr[o01 + 1]) + Float(ptr[o10 + 1]) + Float(ptr[o11 + 1]))
                    let r = 0.25 * (Float(ptr[o00 + 2]) + Float(ptr[o01 + 2]) + Float(ptr[o10 + 2]) + Float(ptr[o11 + 2]))
                    curGrid[idx] = 0.299 * r + 0.587 * g + 0.114 * b
                    if Self.isPoliceTintRGB(r: r, g: g, b: b) { flashCount &+= 1 }
                    rbSum += (r - b)
                    idx &+= 1
                }
            }
        }
        curFlashFrac = Double(flashCount) / Double(Self.gridCount)
        curRBBias = Double(rbSum) / Double(Self.gridCount)
        return finishStep(nowTs: nowTs)
    }

    /// Zero-scan fast path consuming the 32x18 grid + police tint counters computed on Apple M4 Metal GPU.
    public mutating func updateFromPrecomputedGrid(
        grid: [Float],
        flashFrac: Double,
        rbBias: Double,
        nowTs: TimeInterval
    ) -> Double {
        guard grid.count == Self.gridCount else { return latestDiff }
        for i in 0..<Self.gridCount { curGrid[i] = grid[i] }
        curFlashFrac = flashFrac.isFinite ? max(0.0, min(1.0, flashFrac)) : 0.0
        curRBBias = rbBias.isFinite ? rbBias : 0.0
        return finishStep(nowTs: nowTs)
    }

    public mutating func updateFromPixelBuffer(_ pixelBuffer: CVPixelBuffer?, nowTs: TimeInterval) -> Double {
        guard let pb = pixelBuffer else { return latestDiff }
        CVPixelBufferLockBaseAddress(pb, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pb, .readOnly) }
        let width = CVPixelBufferGetWidth(pb)
        let height = CVPixelBufferGetHeight(pb)
        guard width >= 32, height >= 32 else { return latestDiff }
        let x0 = max(0, min(width - 2, Int((Double(width) * Self.roiX0).rounded())))
        let y0 = max(0, min(height - 2, Int((Double(height) * Self.roiY0).rounded())))
        let x1 = max(x0 + 2, min(width, Int((Double(width) * Self.roiX1).rounded())))
        let y1 = max(y0 + 2, min(height, Int((Double(height) * Self.roiY1).rounded())))
        let spanW = x1 - x0
        let spanH = y1 - y0
        let fmt = CVPixelBufferGetPixelFormatType(pb)
        var flashCount = 0
        var rbSum: Float = 0.0

        switch fmt {
        case kCVPixelFormatType_32BGRA, kCVPixelFormatType_32ARGB, kCVPixelFormatType_32RGBA:
            guard let base = CVPixelBufferGetBaseAddress(pb) else { return latestDiff }
            let bpr = CVPixelBufferGetBytesPerRow(pb)
            let ptr = base.assumingMemoryBound(to: UInt8.self)
            let rOff = (fmt == kCVPixelFormatType_32BGRA) ? 2 : ((fmt == kCVPixelFormatType_32ARGB) ? 1 : 0)
            let gOff = (fmt == kCVPixelFormatType_32BGRA) ? 1 : ((fmt == kCVPixelFormatType_32ARGB) ? 2 : 1)
            let bOff = (fmt == kCVPixelFormatType_32BGRA) ? 0 : ((fmt == kCVPixelFormatType_32ARGB) ? 3 : 2)
            var idx = 0
            for gy in 0..<Self.gridH {
                let py0 = min(height - 1, y0 + ((gy * 4 + 1) * spanH) / (Self.gridH * 4))
                let py1 = min(height - 1, y0 + ((gy * 4 + 3) * spanH) / (Self.gridH * 4))
                let row0 = py0 * bpr
                let row1 = py1 * bpr
                for gx in 0..<Self.gridW {
                    let px0 = min(width - 1, x0 + ((gx * 4 + 1) * spanW) / (Self.gridW * 4))
                    let px1 = min(width - 1, x0 + ((gx * 4 + 3) * spanW) / (Self.gridW * 4))
                    let o00 = row0 + px0 * 4
                    let o01 = row0 + px1 * 4
                    let o10 = row1 + px0 * 4
                    let o11 = row1 + px1 * 4
                    let r = 0.25 * (Float(ptr[o00 + rOff]) + Float(ptr[o01 + rOff]) + Float(ptr[o10 + rOff]) + Float(ptr[o11 + rOff]))
                    let g = 0.25 * (Float(ptr[o00 + gOff]) + Float(ptr[o01 + gOff]) + Float(ptr[o10 + gOff]) + Float(ptr[o11 + gOff]))
                    let b = 0.25 * (Float(ptr[o00 + bOff]) + Float(ptr[o01 + bOff]) + Float(ptr[o10 + bOff]) + Float(ptr[o11 + bOff]))
                    curGrid[idx] = 0.299 * r + 0.587 * g + 0.114 * b
                    if Self.isPoliceTintRGB(r: r, g: g, b: b) { flashCount &+= 1 }
                    rbSum += (r - b)
                    idx &+= 1
                }
            }
        case kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange,
             kCVPixelFormatType_420YpCbCr8BiPlanarFullRange,
             kCVPixelFormatType_420YpCbCr8Planar,
             kCVPixelFormatType_420YpCbCr8PlanarFullRange:
            guard CVPixelBufferGetPlaneCount(pb) >= 1,
                  let yBase = CVPixelBufferGetBaseAddressOfPlane(pb, 0) else { return latestDiff }
            let bprY = CVPixelBufferGetBytesPerRowOfPlane(pb, 0)
            let yPtr = yBase.assumingMemoryBound(to: UInt8.self)
            let isBiPlanar = (fmt == kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange || fmt == kCVPixelFormatType_420YpCbCr8BiPlanarFullRange)
            let isVideoRange = (fmt == kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange || fmt == kCVPixelFormatType_420YpCbCr8Planar)
            var uvPtr: UnsafePointer<UInt8>? = nil
            if isBiPlanar && CVPixelBufferGetPlaneCount(pb) >= 2,
               let uvBase = CVPixelBufferGetBaseAddressOfPlane(pb, 1) {
                uvPtr = UnsafePointer<UInt8>(uvBase.assumingMemoryBound(to: UInt8.self))
            }
            let bprUV = uvPtr != nil ? CVPixelBufferGetBytesPerRowOfPlane(pb, 1) : 0
            let uvW = uvPtr != nil ? CVPixelBufferGetWidthOfPlane(pb, 1) : 0
            let uvH = uvPtr != nil ? CVPixelBufferGetHeightOfPlane(pb, 1) : 0
            var idx = 0
            for gy in 0..<Self.gridH {
                let py0 = min(height - 1, y0 + ((gy * 4 + 1) * spanH) / (Self.gridH * 4))
                let py1 = min(height - 1, y0 + ((gy * 4 + 3) * spanH) / (Self.gridH * 4))
                let row0 = py0 * bprY
                let row1 = py1 * bprY
                for gx in 0..<Self.gridW {
                    let px0 = min(width - 1, x0 + ((gx * 4 + 1) * spanW) / (Self.gridW * 4))
                    let px1 = min(width - 1, x0 + ((gx * 4 + 3) * spanW) / (Self.gridW * 4))
                    let yRaw = 0.25 * (Float(yPtr[row0 + px0]) + Float(yPtr[row0 + px1]) + Float(yPtr[row1 + px0]) + Float(yPtr[row1 + px1]))
                    let yVal = isVideoRange ? max(0.0, min(255.0, (yRaw - 16.0) * 1.1643835)) : yRaw
                    curGrid[idx] = yVal
                    if let uvp = uvPtr, uvW > 0, uvH > 0 {
                        let cx = min(uvW - 1, ((px0 + px1) >> 2))
                        let cy = min(uvH - 1, ((py0 + py1) >> 2))
                        let uvOff = cy * bprUV + cx * 2
                        let cb = Float(uvp[uvOff]) - 128.0
                        let cr = Float(uvp[uvOff + 1]) - 128.0
                        let r = max(0.0, min(255.0, yVal + 1.5748 * cr))
                        let g = max(0.0, min(255.0, yVal - 0.1873 * cb - 0.4681 * cr))
                        let b = max(0.0, min(255.0, yVal + 1.8556 * cb))
                        if Self.isPoliceTintRGB(r: r, g: g, b: b) { flashCount &+= 1 }
                        rbSum += (r - b)
                    }
                    idx &+= 1
                }
            }
        default:
            return latestDiff
        }
        curFlashFrac = Double(flashCount) / Double(Self.gridCount)
        curRBBias = Double(rbSum) / Double(Self.gridCount)
        return finishStep(nowTs: nowTs)
    }

    /// Zero-mean per-frame luminance L1 diff, gated by street-edge gradient correlation during `1★+` police siren/search-zone flashes.
    private static func computePairDiff(
        cur: [Float], curMean: Float, curGrad: [Float], curGradMean: Float, curFlash: Double, curRB: Double,
        ref: [Float], refMean: Float, refGrad: [Float], refGradMean: Float, refFlash: Double, refRB: Double
    ) -> Double {
        var zmSum: Float = 0.0
        for i in 0..<Self.gridCount {
            zmSum += abs((cur[i] - curMean) - (ref[i] - refMean))
        }
        let zmDiff = Double(zmSum) / Double(Self.gridCount)

        let isPoliceFlash = (curFlash >= 0.10)
            || (refFlash >= 0.10)
            || (abs(curRB - refRB) >= 12.0)
            || (abs(Double(curMean - refMean)) >= 12.0)
        if !isPoliceFlash {
            return zmDiff
        }

        var cov: Double = 0.0
        var varC: Double = 0.0
        var varR: Double = 0.0
        for i in 0..<Self.gradCount {
            let dc = Double(curGrad[i] - curGradMean)
            let dr = Double(refGrad[i] - refGradMean)
            cov += dc * dr
            varC += dc * dc
            varR += dr * dr
        }
        let edgeCorr: Double
        if varC <= 1e-6 && varR <= 1e-6 {
            edgeCorr = 1.0
        } else if varC <= 1e-6 || varR <= 1e-6 {
            edgeCorr = 0.0
        } else {
            edgeCorr = max(-1.0, min(1.0, cov / sqrt(varC * varR)))
        }
        let structGate = max(0.0, min(1.0, (1.0 - edgeCorr - 0.025) / 0.080))
        return zmDiff * structGate
    }

    private mutating func finishStep(nowTs: TimeInterval) -> Double {
        let ts = nowTs.isFinite ? nowTs : (lastTs + 0.0167)
        if hasPrev && ts < lastTs - 1.0 {
            reset()
        }
        lastTs = ts

        var meanSum: Float = 0.0
        for i in 0..<Self.gridCount {
            meanSum += curGrid[i]
        }
        let curMean = meanSum / Float(Self.gridCount)

        var gradSum: Float = 0.0
        var gIdx = 0
        for y in 0..<(Self.gridH - 1) {
            let row = y * Self.gridW
            let nextRow = (y + 1) * Self.gridW
            for x in 0..<(Self.gridW - 1) {
                let c = curGrid[row + x]
                let gm = abs(curGrid[row + x + 1] - c) + abs(curGrid[nextRow + x] - c)
                curGrad[gIdx] = gm
                gradSum += gm
                gIdx &+= 1
            }
        }
        let curGradMean = gradSum / Float(Self.gradCount)

        var adjDiff = 0.0
        if hasPrev {
            adjDiff = Self.computePairDiff(
                cur: curGrid, curMean: curMean, curGrad: curGrad, curGradMean: curGradMean, curFlash: curFlashFrac, curRB: curRBBias,
                ref: prevGrid, refMean: prevMean, refGrad: prevGrad, refGradMean: prevGradMean, refFlash: prevFlashFrac, refRB: prevRBBias
            )
        }
        for i in 0..<Self.gridCount {
            prevGrid[i] = curGrid[i]
        }
        for i in 0..<Self.gradCount {
            prevGrad[i] = curGrad[i]
        }
        prevMean = curMean
        prevGradMean = curGradMean
        prevFlashFrac = curFlashFrac
        prevRBBias = curRBBias

        // 1. Rolling 0.50s max of non-duplicate adjacent frame zero-mean diffs (30fps-in-54Hz duplicate immune!)
        let windowCutoff = ts - 0.50
        if !nonzeroWindow.isEmpty {
            nonzeroWindow.removeAll { $0.ts < windowCutoff }
        }
        if hasPrev && adjDiff >= 0.05 {
            nonzeroWindow.append((ts: ts, diff: adjDiff))
            if nonzeroWindow.count > 64 {
                nonzeroWindow.removeFirst(nonzeroWindow.count - 64)
            }
        }
        var rollingMax05s = 0.0
        for item in nonzeroWindow where item.diff > rollingMax05s {
            rollingMax05s = item.diff
        }

        // 2. Rolling 0.50s temporal anchor zero-mean diff (matches Python MinimapOdometer scale & catches slow creeping!)
        var anchorDiff05s = 0.0
        if !anchorRing.isEmpty {
            var bestIdx: Int? = nil
            var bestErr = Double.greatestFiniteMagnitude
            for (idx, snap) in anchorRing.enumerated() {
                let age = ts - snap.ts
                if age >= 0.40 && age <= 0.90 {
                    let err = abs(age - 0.55)
                    if err < bestErr {
                        bestErr = err
                        bestIdx = idx
                    }
                }
            }
            if let bi = bestIdx {
                let ref = anchorRing[bi]
                anchorDiff05s = Self.computePairDiff(
                    cur: curGrid, curMean: curMean, curGrad: curGrad, curGradMean: curGradMean, curFlash: curFlashFrac, curRB: curRBBias,
                    ref: ref.grid, refMean: ref.mean, refGrad: ref.grad, refGradMean: ref.gradMean, refFlash: ref.flashFrac, refRB: ref.rbBias
                )
            }
        }
        if anchorRing.isEmpty || (ts - anchorRing[anchorRing.count - 1].ts) >= 0.25 {
            anchorRing.append(AnchorSnapshot(
                ts: ts,
                grid: curGrid,
                mean: curMean,
                grad: curGrad,
                gradMean: curGradMean,
                flashFrac: curFlashFrac,
                rbBias: curRBBias
            ))
            let anchorCutoff = ts - 1.25
            anchorRing.removeAll { $0.ts < anchorCutoff }
            if anchorRing.count > 8 {
                anchorRing.removeFirst(anchorRing.count - 8)
            }
        }

        hasPrev = true
        let combined = max(rollingMax05s, anchorDiff05s)
        latestDiff = combined.isFinite ? max(0.0, min(100.0, combined)) : 0.0
        return latestDiff
    }
}

/// Stage-5.6.7b Zero-Bias 2-Frame 1D Horizon Visual Gyro (`< 0.02 ms` CPU, `0%` GPU, zero neural prior!).
/// Extracts a vertically-averaged 1D distant skyline luminance profile (`y in [12%..36%]`, zero near-road traffic parallax),
/// applies a 15-tap O(N) horizontal high-pass filter, and runs zero-mean normalized cross-correlation (`lag ±12` bins = `±24 px`
/// on 512p) with parabolic sub-pixel refinement (`corr >= 0.70` quality gate, dup-frame immune).
/// Sign convention: `yawRate > 0` = skyline shifted LEFT = vehicle yawing RIGHT (matching `lx > 0`), `0.000` when parked!
public struct V3HorizonVisualGyro: Sendable {
    public static let profW: Int = 256
    public static let maxLag: Int = 12       // ±12 bins = ±24 px on 512p width
    private static let x0: Int = 24
    private static let x1: Int = 232         // 208 interior bins
    private static let hpHalf: Int = 7       // 15-tap moving-average high-pass

    private var rawBand = [Float](repeating: 0, count: 256)
    private var prefixSum = [Float](repeating: 0, count: 257)
    private var curProf = [Float](repeating: 0, count: 256)
    private var prevProf = [Float](repeating: 0, count: 256)
    private var corrs = [Double](repeating: 0, count: 25)
    private var hasPrev: Bool = false
    private var lastFreshTs: TimeInterval = 0.0
    private var lastTs: TimeInterval = 0.0

    public private(set) var latestYawRate: Double = 0.0
    public private(set) var lastCorr: Double = 0.0
    public private(set) var lastShiftPx512: Double = 0.0

    public init() {}

    public mutating func reset() {
        hasPrev = false
        lastFreshTs = 0.0
        lastTs = 0.0
        latestYawRate = 0.0
        lastCorr = 0.0
        lastShiftPx512 = 0.0
    }

    @discardableResult
    public mutating func updateFromBGRA(
        _ bgra: [UInt8],
        width: Int,
        height: Int,
        bytesPerRow: Int,
        isDup: Bool = false,
        nowTs: TimeInterval
    ) -> Double {
        guard width >= 64, height >= 64, bytesPerRow >= width * 4, bgra.count >= height * bytesPerRow else {
            return latestYawRate
        }
        return bgra.withUnsafeBufferPointer { buf in
            guard let base = buf.baseAddress else { return latestYawRate }
            return updateFromRGBAPtr(
                base, width: width, height: height, bytesPerRow: bytesPerRow,
                rOff: 2, gOff: 1, bOff: 0, isDup: isDup, nowTs: nowTs
            )
        }
    }

    @discardableResult
    public mutating func updateFromPixelBuffer(
        _ pixelBuffer: CVPixelBuffer?,
        isDup: Bool = false,
        nowTs: TimeInterval
    ) -> Double {
        guard let pb = pixelBuffer else { return latestYawRate }
        let width = CVPixelBufferGetWidth(pb)
        let height = CVPixelBufferGetHeight(pb)
        guard width >= 64, height >= 64 else { return latestYawRate }
        CVPixelBufferLockBaseAddress(pb, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pb, .readOnly) }
        let fmt = CVPixelBufferGetPixelFormatType(pb)
        switch fmt {
        case kCVPixelFormatType_32BGRA, kCVPixelFormatType_32ARGB, kCVPixelFormatType_32RGBA:
            guard let base = CVPixelBufferGetBaseAddress(pb) else { return latestYawRate }
            let ptr = base.assumingMemoryBound(to: UInt8.self)
            let bpr = CVPixelBufferGetBytesPerRow(pb)
            let rOff = (fmt == kCVPixelFormatType_32BGRA) ? 2 : ((fmt == kCVPixelFormatType_32ARGB) ? 1 : 0)
            let gOff = (fmt == kCVPixelFormatType_32BGRA) ? 1 : ((fmt == kCVPixelFormatType_32ARGB) ? 2 : 1)
            let bOff = (fmt == kCVPixelFormatType_32BGRA) ? 0 : ((fmt == kCVPixelFormatType_32ARGB) ? 3 : 2)
            return updateFromRGBAPtr(
                ptr, width: width, height: height, bytesPerRow: bpr,
                rOff: rOff, gOff: gOff, bOff: bOff, isDup: isDup, nowTs: nowTs
            )
        default:
            return latestYawRate
        }
    }

    /// Zero-scan fast path consuming the 256-bin skyline luma band computed on Apple M4 Metal GPU.
    @discardableResult
    public mutating func updateFromPrecomputedBand(
        _ band256: [Float],
        isDup: Bool = false,
        nowTs: TimeInterval
    ) -> Double {
        guard band256.count == Self.profW else { return latestYawRate }
        let ts = nowTs.isFinite ? nowTs : (lastTs + 0.0333)
        if hasPrev && ts < lastTs - 1.0 {
            reset()
        }
        lastTs = ts
        if isDup && hasPrev {
            let dupAge = max(0.0, ts - lastFreshTs)
            latestYawRate *= (dupAge < 0.080) ? 0.92 : 0.65
            if abs(latestYawRate) < 0.004 { latestYawRate = 0.0 }
            return latestYawRate
        }
        for i in 0..<Self.profW { rawBand[i] = band256[i] }
        return finishHorizonBand(ts: ts)
    }

    private mutating func updateFromRGBAPtr(
        _ ptr: UnsafePointer<UInt8>,
        width: Int,
        height: Int,
        bytesPerRow: Int,
        rOff: Int,
        gOff: Int,
        bOff: Int,
        isDup: Bool,
        nowTs: TimeInterval
    ) -> Double {
        let ts = nowTs.isFinite ? nowTs : (lastTs + 0.0333)
        if hasPrev && ts < lastTs - 1.0 {
            reset()
        }
        lastTs = ts

        // Dup-frame immunity (30fps stream sampled at 54-60Hz): hold gently for <80ms, then decay rapidly to exact 0.000 when parked!
        if isDup && hasPrev {
            let dupAge = max(0.0, ts - lastFreshTs)
            latestYawRate *= (dupAge < 0.080) ? 0.92 : 0.65
            if abs(latestYawRate) < 0.004 { latestYawRate = 0.0 }
            return latestYawRate
        }

        // 1) Extract 256-bin vertical-mean distant skyline luma (`y in [12%..36%]`, stride-2 rows)
        let y0 = max(0, min(height - 2, Int(Double(height) * 0.12)))
        let y1 = max(y0 + 1, min(height, Int(Double(height) * 0.36)))
        let rowStep = (y1 - y0) >= 32 ? 2 : 1
        var rowCount = 0
        for i in 0..<Self.profW { rawBand[i] = 0 }
        var py = y0
        while py < y1 {
            let rowOff = py * bytesPerRow
            for bx in 0..<Self.profW {
                let px = min(width - 1, (bx * width + (width >> 1)) / Self.profW)
                let off = rowOff + px * 4
                let lum = 0.2126 * Float(ptr[off + rOff]) + 0.7152 * Float(ptr[off + gOff]) + 0.0722 * Float(ptr[off + bOff])
                rawBand[bx] += lum
            }
            rowCount &+= 1
            py &+= rowStep
        }
        guard rowCount > 0 else { return latestYawRate }
        let invRows = 1.0 / Float(rowCount)
        for i in 0..<Self.profW {
            rawBand[i] *= invRows
        }
        return finishHorizonBand(ts: ts)
    }

    private mutating func finishHorizonBand(ts: TimeInterval) -> Double {
        prefixSum[0] = 0
        for i in 0..<Self.profW {
            prefixSum[i + 1] = prefixSum[i] + rawBand[i]
        }

        // 2) O(N) 15-tap horizontal high-pass subtraction (eliminates lighting/vignette bias!)
        for i in 0..<Self.profW {
            let lo = max(0, i - Self.hpHalf)
            let hi = min(Self.profW - 1, i + Self.hpHalf)
            let avg = (prefixSum[hi + 1] - prefixSum[lo]) / Float(hi - lo + 1)
            curProf[i] = rawBand[i] - avg
        }

        if !hasPrev {
            for i in 0..<Self.profW { prevProf[i] = curProf[i] }
            hasPrev = true
            lastFreshTs = ts
            latestYawRate = 0.0
            lastCorr = 1.0
            lastShiftPx512 = 0.0
            return 0.0
        }

        let dt = ts - lastFreshTs
        guard dt >= 0.006 && dt <= 0.30 else {
            for i in 0..<Self.profW { prevProf[i] = curProf[i] }
            lastFreshTs = ts
            latestYawRate = 0.0
            lastCorr = 0.0
            lastShiftPx512 = 0.0
            return 0.0
        }

        // 3) Zero-mean normalized 1D cross-correlation over lag d in [-12..+12] (`cur[x - d]` vs `prev[x]`)
        //    Right turn -> landmarks shift LEFT -> cur[x - k] matches prev[x] at d = +k > 0!
        let nWin = Self.x1 - Self.x0
        var refMean = 0.0
        for x in Self.x0..<Self.x1 { refMean += Double(prevProf[x]) }
        refMean /= Double(nWin)
        var refVar = 0.0
        for x in Self.x0..<Self.x1 {
            let d = Double(prevProf[x]) - refMean
            refVar += d * d
        }
        if refVar < 1.5 {
            // Blank / uniform low-texture sky -> decay cleanly to 0.000
            for i in 0..<Self.profW { prevProf[i] = curProf[i] }
            lastFreshTs = ts
            lastCorr = 0.0
            lastShiftPx512 = 0.0
            latestYawRate *= 0.80
            if abs(latestYawRate) < 0.004 { latestYawRate = 0.0 }
            return latestYawRate
        }
        let refNorm = sqrt(refVar)

        var bestIdx = Self.maxLag
        var bestCorr = -2.0
        let nLags = Self.maxLag * 2 + 1
        for li in 0..<nLags {
            let lag = li - Self.maxLag
            var segMean = 0.0
            for x in Self.x0..<Self.x1 { segMean += Double(curProf[x - lag]) }
            segMean /= Double(nWin)
            var dot = 0.0
            var segVar = 0.0
            for x in Self.x0..<Self.x1 {
                let a = Double(prevProf[x]) - refMean
                let b = Double(curProf[x - lag]) - segMean
                dot += a * b
                segVar += b * b
            }
            let c = segVar > 1.5 ? (dot / (refNorm * sqrt(segVar))) : 0.0
            corrs[li] = c
            if c > bestCorr {
                bestCorr = c
                bestIdx = li
            }
        }

        // Save current profile for next step
        for i in 0..<Self.profW { prevProf[i] = curProf[i] }
        lastFreshTs = ts
        lastCorr = max(0.0, min(1.0, bestCorr))

        if bestCorr < 0.70 {
            lastShiftPx512 = 0.0
            latestYawRate *= 0.80
            if abs(latestYawRate) < 0.004 { latestYawRate = 0.0 }
            return latestYawRate
        }

        // 4) Parabolic sub-pixel peak refinement
        var dSub = Double(bestIdx - Self.maxLag)
        if bestIdx > 0 && bestIdx < nLags - 1 {
            let cM = corrs[bestIdx - 1]
            let c0 = corrs[bestIdx]
            let cP = corrs[bestIdx + 1]
            let denom = cM - 2.0 * c0 + cP
            if abs(denom) > 1e-6 {
                let delta = max(-0.5, min(0.5, 0.5 * (cM - cP) / denom))
                dSub += delta
            }
        }

        // Stationary sub-pixel deadband (< 0.12 px on 512p -> exact 0.000!)
        let shiftPx512 = abs(dSub) < 0.06 ? 0.0 : (dSub * 2.0)
        lastShiftPx512 = shiftPx512
        let rawYaw = max(-1.0, min(1.0, (shiftPx512 / dt) / 220.0))
        latestYawRate = 0.60 * latestYawRate + 0.40 * rawYaw
        if abs(latestYawRate) < 0.004 { latestYawRate = 0.0 }
        return latestYawRate
    }
}

/// Complete S1 perception snapshot from `VisionV2_2_ConvNeXtFemto.mlmodelc` (288x512 RGB FP16 on M4 ANE).
/// First-principles Vehicle-Frame Depth & Corridor projection (`#1419/#1421`):
/// Transforms camera-space 9-bin depth/road/pole corridors and 3-zone clearances into the vehicle's actual nose
/// heading frame (`minimapNav.arrowHeadingDeg`, camera-up `0°`, `+` = right, `-` = left) using chase-cam pinhole
/// projection (`HFOV = 72°`, `tan(36°) ≈ 0.72654`). Explicitly invalidates out-of-FOV bins (`carBinVisible9[k] = false`)
/// and drops `carHeadingDepthTrust` to `0.0` when `|θ| > 42°` so side/facing-camera views never trigger phantom braking.
public struct V3VehicleFrameDepthSnapshot: Codable, Equatable, Sendable {
    public let arrowDetected: Bool
    public let arrowHeadingDeg: Double
    public let arrowConfidence: Double
    public let arrowFacingCamera: Bool
    public let cameraFriendlyForward: Bool
    public let carHeadingDepthValid: Bool
    public let carHeadingDepthTrust: Double
    public let carNoseNormX: Double
    public let carDepth9: [Double]
    public let carRoad9: [Double]
    public let carPoleProx9: [Double]
    public let carBinVisible9: [Bool]
    public let carClearanceLCR: [Double]
    public let carUpperClearC: Double
    public let carPillarCenterProx: Double

    public init(
        arrowDetected: Bool = false,
        arrowHeadingDeg: Double = 0.0,
        arrowConfidence: Double = 0.0,
        arrowFacingCamera: Bool = false,
        cameraFriendlyForward: Bool = false,
        carHeadingDepthValid: Bool = true,
        carHeadingDepthTrust: Double = 1.0,
        carNoseNormX: Double = 0.5,
        carDepth9: [Double] = Array(repeating: 0.85, count: 9),
        carRoad9: [Double] = Array(repeating: 0.5, count: 9),
        carPoleProx9: [Double] = Array(repeating: 0.0, count: 9),
        carBinVisible9: [Bool] = Array(repeating: true, count: 9),
        carClearanceLCR: [Double] = [0.85, 0.85, 0.85],
        carUpperClearC: Double = 0.85,
        carPillarCenterProx: Double = 0.0
    ) {
        self.arrowDetected = arrowDetected
        self.arrowHeadingDeg = arrowHeadingDeg.isFinite ? max(-180.0, min(180.0, arrowHeadingDeg)) : 0.0
        self.arrowConfidence = arrowConfidence.isFinite ? max(0.0, min(1.0, arrowConfidence)) : 0.0
        self.arrowFacingCamera = arrowFacingCamera
        self.cameraFriendlyForward = cameraFriendlyForward
        self.carHeadingDepthValid = carHeadingDepthValid
        self.carHeadingDepthTrust = carHeadingDepthTrust.isFinite ? max(0.0, min(1.0, carHeadingDepthTrust)) : 0.0
        self.carNoseNormX = carNoseNormX.isFinite ? max(-2.0, min(3.0, carNoseNormX)) : 0.5
        self.carDepth9 = (carDepth9.count == 9 ? carDepth9 : Array(repeating: 0.85, count: 9)).map { $0.isFinite ? max(0.0, min(1.0, $0)) : 0.5 }
        self.carRoad9 = (carRoad9.count == 9 ? carRoad9 : Array(repeating: 0.5, count: 9)).map { $0.isFinite ? max(0.0, min(1.0, $0)) : 0.0 }
        self.carPoleProx9 = (carPoleProx9.count == 9 ? carPoleProx9 : Array(repeating: 0.0, count: 9)).map { $0.isFinite ? max(0.0, min(1.0, $0)) : 0.0 }
        self.carBinVisible9 = carBinVisible9.count == 9 ? carBinVisible9 : Array(repeating: true, count: 9)
        self.carClearanceLCR = (carClearanceLCR.count == 3 ? carClearanceLCR : [0.85, 0.85, 0.85]).map { $0.isFinite ? max(0.0, min(1.0, $0)) : 0.5 }
        self.carUpperClearC = carUpperClearC.isFinite ? max(0.0, min(1.0, carUpperClearC)) : 0.5
        self.carPillarCenterProx = carPillarCenterProx.isFinite ? max(0.0, min(1.0, carPillarCenterProx)) : 0.0
    }

    public func toDictionary() -> [String: Any] {
        let r3: (Double) -> Double = { $0.isFinite ? ($0 * 1000.0).rounded() / 1000.0 : 0.0 }
        return [
            "arrowDetected": arrowDetected,
            "arrowHeadingDeg": (arrowHeadingDeg * 10.0).rounded() / 10.0,
            "arrowConfidence": r3(arrowConfidence),
            "arrowFacingCamera": arrowFacingCamera,
            "cameraFriendlyForward": cameraFriendlyForward,
            "carHeadingDepthValid": carHeadingDepthValid,
            "carHeadingDepthTrust": r3(carHeadingDepthTrust),
            "carNoseNormX": r3(carNoseNormX),
            "carDepth9": carDepth9.map(r3),
            "carRoad9": carRoad9.map(r3),
            "carPoleProx9": carPoleProx9.map(r3),
            "carBinVisible9": carBinVisible9,
            "carClearanceLCR": carClearanceLCR.map(r3),
            "carUpperClearC": r3(carUpperClearC),
            "carPillarCenterProx": r3(carPillarCenterProx)
        ]
    }

    public static let empty = V3VehicleFrameDepthSnapshot()
}

public struct V3S1Perception: Codable, Equatable, Sendable {
    public static let semClassNames8: [String] = [
        "Other", "Sky", "Road", "Vehicle", "Wall/Bldg", "Vegetation", "Water", "Person"
    ]

    public static let gameStateNames13: [String] = [
        "is_menu", "is_map", "is_loading", "is_in_vehicle", "is_on_foot",
        "is_in_water", "is_wanted", "is_low_hp", "is_busted",
        "is_cutscene", "is_in_combat", "is_indoors", "is_unknown"
    ]

    public let state: V3S1State
    public let stateProbs13: [Double]
    public let activeStates: [String]
    public let qte: V3QTEClass
    public let qteConfidence: Double
    /// 3-zone forward depth clearance in [0, 1] (0.0 = imminent obstacle, 1.0 = wide open / far).
    public let depthClearanceLeft: Double
    public let depthClearanceCenter: Double
    public let depthClearanceRight: Double
    /// Upper-Hood 3-sector depth clearance (`y in [30%..55%]`, strictly above ego car roof; 85th percentile).
    public let upperHoodClearanceLeft: Double
    public let upperHoodClearanceCenter: Double
    public let upperHoodClearanceRight: Double
    /// Pure-CPU 9-bin upper-hood depth clearance (`y in [30%..55%]`, `x in [5%..95%]`, 85th percentile `1 - nearness` in [0, 1]).
    public let corridorDepth9: [Double]
    /// Stage-5.6.3: Pure-CPU 2-wing lower front-fender corner depth clearance (`y in [50%..72%]`, `x in [4%..28%]` & `[72%..96%]`, 85th percentile `1 - nearness` in [0, 1]; avoids center hood `x in [28%..72%]` and minimap `y >= 75.8%`).
    public let lowerWingDepthLR: [Double]
    /// Pure-CPU 9-bin SemSeg road-minus-obstacle score (`y in [38%..78%]`, `x in [5%..95%]`, clamped to [0, 1]).
    public let corridorRoad9: [Double]
    /// Pure-CPU 9-bin thin-pole / concrete-pillar detector (`y in [28%..62%]`, `x in [10%..90%]`, 95th-pct nearness of `!roadSeg` pixels in [0, 1]).
    public let poleProx9: [Double]
    /// Central-strip (`x in [42%..58%]`) thin-pole / concrete-pillar near-depth proximity in [0, 1].
    public let pillarCenterProx: Double
    /// Pure-CPU bottom-left minimap magenta/purple GPS route lookahead steer in [-1, +1] and confidence in [0, 1].
    public let minimapNavSteer: Double
    public let minimapGpsConf: Double
    /// Full bottom-left minimap player arrow heading + top-down GPS direction + heading-corrected turn snapshot.
    public let minimapNav: V3MinimapNavSnapshot
    /// Raw 64x36 center-crop per-frame luminance diff (useful for `rawFrameDiff > 35.0` crash-cam cut detection).
    public let rawFrameDiff: Double
    /// Traffic-immune bottom-left minimap pixel odometer (`32×18` L1 diff, rolling 0.5s max-of-nonzero + 0.5s anchor; 30fps-in-54Hz duplicate immune).
    public let minimapDiff: Double
    /// Stage-5 Metal GPU 720p Lane & Curb geometry (`obs.lane`).
    public let lane: V3LaneSnapshot
    /// Stage-5 SemSeg `Vehicle` + Depth Traffic Sensor (`obs.traffic`).
    public let traffic: V3TrafficSnapshot
    /// Stage-5 Minimap 4-Point Lookahead + Destination Lock (`obs.route`).
    public let route: V3RouteSnapshot
    /// Stage-5.2 Minimap Water & Road Radar (`obs.minimapGeo`).
    public let minimapGeo: V3MinimapGeoSnapshot
    /// Semantic segmentation road center X in [-1, 1] (-1 = far left, 0 = center, +1 = far right).
    public let roadCenterX: Double
    public let hasRoad: Bool
    /// Fraction of non-minimap SemSeg pixels classified as class 2 (`Road`) in [0, 1].
    public let roadFrac: Double
    /// Fraction of non-minimap SemSeg pixels classified as class 3 (`Vehicle`) in [0, 1].
    public let vehFrac: Double
    /// Fraction of lower-center (`y in 50%..95%, x in 25%..80%`) pixels classified as class 3 (`Vehicle`) in [0, 1].
    public let lowerCenterVehFrac: Double
    /// Fraction of non-minimap SemSeg pixels classified as class 6 (`Water`) in [0, 1].
    public let waterFrac: Double
    /// BEV V3.8k (#2769): Class 1 (`Sky`) fraction & standing-protagonist detector flags carried into Tier-2 `V3DynamicTruth`.
    public let skyFrac: Double
    public let protagonistStandingVisible: Bool
    /// Fraction of bright near-white pixels (R>210, G>210, B>210) in bottom-right contextual HUD prompt zone (x:84..99%, y:90..99%).
    public let bottomRightPromptBrightFrac: Double
    /// Vision nav_aux head outputs: [nav_steer, has_gps, road_cx, stuck_prob].
    public let navSteerAux: Double
    public let hasGpsAux: Bool
    public let visionStuckProb: Double
    /// Nearest non-minimap vehicle detection box (ignoring minimap corner cx < 0.24 && cy > 0.68).
    public let nearestVehicle: V3DetBox?
    public let detections: [V3DetBox]
    public let motionEma: Double
    public let isDuplicateFrame: Bool
    public let visionMs: Double
    public let preprocessGpuMs: Double
    public let vehicleFrameDepth: V3VehicleFrameDepthSnapshot

    public var isWanted: Bool { stateProbs13.count > 6 && stateProbs13[6] >= 0.50 }
    public var isLowHP: Bool { stateProbs13.count > 7 && stateProbs13[7] >= 0.50 }

    public init(
        state: V3S1State,
        stateProbs13: [Double],
        activeStates: [String],
        qte: V3QTEClass,
        qteConfidence: Double,
        depthClearanceLeft: Double,
        depthClearanceCenter: Double,
        depthClearanceRight: Double,
        upperHoodClearanceLeft: Double = 0.85,
        upperHoodClearanceCenter: Double = 0.85,
        upperHoodClearanceRight: Double = 0.85,
        corridorDepth9: [Double] = Array(repeating: 0.85, count: 9),
        lowerWingDepthLR: [Double] = [0.85, 0.85],
        corridorRoad9: [Double] = Array(repeating: 0.5, count: 9),
        poleProx9: [Double] = Array(repeating: 0.0, count: 9),
        pillarCenterProx: Double = 0.0,
        minimapNavSteer: Double = 0.0,
        minimapGpsConf: Double = 0.0,
        minimapNav: V3MinimapNavSnapshot = .empty,
        rawFrameDiff: Double = 0.0,
        minimapDiff: Double = 0.0,
        lane: V3LaneSnapshot = .empty,
        traffic: V3TrafficSnapshot = .empty,
        route: V3RouteSnapshot = .empty,
        minimapGeo: V3MinimapGeoSnapshot = .empty,
        roadCenterX: Double,
        hasRoad: Bool,
        roadFrac: Double,
        vehFrac: Double,
        lowerCenterVehFrac: Double,
        waterFrac: Double,
        skyFrac: Double = 0.0,
        protagonistStandingVisible: Bool = false,
        bottomRightPromptBrightFrac: Double,
        navSteerAux: Double,
        hasGpsAux: Bool,
        visionStuckProb: Double,
        nearestVehicle: V3DetBox?,
        detections: [V3DetBox],
        motionEma: Double,
        isDuplicateFrame: Bool,
        visionMs: Double,
        preprocessGpuMs: Double = 0.0,
        vehicleFrameDepth: V3VehicleFrameDepthSnapshot = .empty
    ) {
        self.state = state
        self.stateProbs13 = stateProbs13
        self.activeStates = activeStates
        self.qte = qte
        self.qteConfidence = qteConfidence
        self.depthClearanceLeft = depthClearanceLeft
        self.depthClearanceCenter = depthClearanceCenter
        self.depthClearanceRight = depthClearanceRight
        self.upperHoodClearanceLeft = upperHoodClearanceLeft
        self.upperHoodClearanceCenter = upperHoodClearanceCenter
        self.upperHoodClearanceRight = upperHoodClearanceRight
        self.corridorDepth9 = corridorDepth9.count == 9 ? corridorDepth9 : Array(repeating: 0.85, count: 9)
        self.lowerWingDepthLR = (lowerWingDepthLR.count == 2 ? lowerWingDepthLR : [0.85, 0.85]).map {
            $0.isFinite ? max(0.0, min(1.0, $0)) : 0.85
        }
        self.corridorRoad9 = corridorRoad9.count == 9 ? corridorRoad9 : Array(repeating: 0.5, count: 9)
        self.poleProx9 = (poleProx9.count == 9 ? poleProx9 : Array(repeating: 0.0, count: 9)).map {
            $0.isFinite ? max(0.0, min(1.0, $0)) : 0.0
        }
        self.pillarCenterProx = pillarCenterProx.isFinite ? max(0.0, min(1.0, pillarCenterProx)) : 0.0
        self.minimapNavSteer = minimapNavSteer.isFinite ? max(-1.0, min(1.0, minimapNavSteer)) : 0.0
        self.minimapGpsConf = minimapGpsConf.isFinite ? max(0.0, min(1.0, minimapGpsConf)) : 0.0
        self.minimapNav = minimapNav
        self.rawFrameDiff = rawFrameDiff
        self.minimapDiff = minimapDiff.isFinite ? max(0.0, min(100.0, minimapDiff)) : 0.0
        self.lane = lane
        self.traffic = traffic
        self.route = route
        self.minimapGeo = minimapGeo
        self.roadCenterX = roadCenterX
        self.hasRoad = hasRoad
        self.roadFrac = roadFrac
        self.vehFrac = vehFrac
        self.lowerCenterVehFrac = lowerCenterVehFrac
        self.waterFrac = waterFrac
        self.skyFrac = skyFrac.isFinite ? max(0.0, min(1.0, skyFrac)) : 0.0
        self.protagonistStandingVisible = protagonistStandingVisible
        self.bottomRightPromptBrightFrac = bottomRightPromptBrightFrac
        self.navSteerAux = navSteerAux
        self.hasGpsAux = hasGpsAux
        self.visionStuckProb = visionStuckProb
        self.nearestVehicle = nearestVehicle
        self.detections = detections
        self.motionEma = motionEma
        self.isDuplicateFrame = isDuplicateFrame
        self.visionMs = visionMs
        self.preprocessGpuMs = preprocessGpuMs.isFinite ? max(0.0, preprocessGpuMs) : 0.0
        self.vehicleFrameDepth = vehicleFrameDepth
    }

    public static let empty = V3S1Perception(
        state: .unknown,
        stateProbs13: [Double](repeating: 0.0, count: 13),
        activeStates: [],
        qte: .none,
        qteConfidence: 0.0,
        depthClearanceLeft: 0.85,
        depthClearanceCenter: 0.85,
        depthClearanceRight: 0.85,
        roadCenterX: 0.0,
        hasRoad: false,
        roadFrac: 0.0,
        vehFrac: 0.0,
        lowerCenterVehFrac: 0.0,
        waterFrac: 0.0,
        bottomRightPromptBrightFrac: 0.0,
        navSteerAux: 0.0,
        hasGpsAux: false,
        visionStuckProb: 0.0,
        nearestVehicle: nil,
        detections: [],
        motionEma: 0.0,
        isDuplicateFrame: false,
        visionMs: 0.0
    )
}

// MARK: - 2. S2 Intent Chain Planner

public enum V3IntentProgress: String, Codable, Sendable {
    case `continue` = "continue"
    case done = "done"
    case abandon = "abandon"
}

public struct V3IntentNode: Identifiable, Equatable, Codable, Sendable {
    public let id: String
    public let titleZh: String
    public let intentBankKey: String
    public let timeoutSec: Double
    public let stallLimitSec: Double

    public init(
        id: String,
        titleZh: String,
        intentBankKey: String,
        timeoutSec: Double,
        stallLimitSec: Double
    ) {
        self.id = id
        self.titleZh = titleZh
        self.intentBankKey = intentBankKey
        self.timeoutSec = timeoutSec
        self.stallLimitSec = stallLimitSec
    }
}

public struct V3S2PlanSnapshot: Equatable, Codable, Sendable {
    public let goalText: String
    public let presetKey: String
    public let chain: [V3IntentNode]
    public let activeIndex: Int
    public let activeNode: V3IntentNode
    public let elapsedInNodeSec: Double
    public let stallSec: Double
    public let lastProgress: V3IntentProgress
    public let cycleCount: Int
    public let statusNoteZh: String

    public static let initial = V3S2PlanSnapshot(
        goalText: "steal_and_sell_car",
        presetKey: "steal_and_sell_car",
        chain: V3S2IntentPlanner.chainForPreset("steal_and_sell_car"),
        activeIndex: 0,
        activeNode: V3S2IntentPlanner.chainForPreset("steal_and_sell_car")[0],
        elapsedInNodeSec: 0,
        stallSec: 0,
        lastProgress: .continue,
        cycleCount: 0,
        statusNoteZh: "待命啟動 V3 偷車→勾鎖→點火→標記→開車→賣車 Harness"
    )
}

/// Recorded S2 stage transition event for live audit & anti-regression verification.
public struct V3StageTransitionEvent: Codable, Equatable, Sendable {
    public let ts: Double
    public let fromIndex: Int
    public let fromNode: String
    public let toIndex: Int
    public let toNode: String
    public let isRegression: Bool
    public let reason: String

    public func toDictionary() -> [String: Any] {
        [
            "ts": (ts * 100.0).rounded() / 100.0,
            "fromIndex": fromIndex,
            "fromNode": fromNode,
            "toIndex": toIndex,
            "toNode": toNode,
            "isRegression": isRegression,
            "reason": reason
        ]
    }
}

/// Dynamic S2 Intent Chain Planner that decomposes a user goal or preset into executable intent nodes,
/// evaluates S1 completion / stall / abandonment criteria, enforces anti-regression stage locking,
/// auto-skips on-foot steps when already driving, and resolves the active 512-D CLIP `intent_vec`.
public final class V3S2IntentPlanner: @unchecked Sendable {
    public static let availablePresets: [(key: String, titleZh: String)] = [
        ("steal_and_sell_car", "💰 偷車→標記噴漆店→開車→賣車 (預設 Harness)"),
        ("find_car_and_cruise", "🚗 找車上車並巡航"),
        ("drive_cruise", "🛣️ 道路巡航駕駛"),
        ("on_foot_explore", "🚶 步行自由探索"),
        ("safe_stop", "🛑 安全停車待命")
    ]

    private let lock = NSLock()
    private var goalText: String = "steal_and_sell_car"
    private var presetKey: String = "steal_and_sell_car"
    private var chain: [V3IntentNode] = V3S2IntentPlanner.chainForPreset("steal_and_sell_car")
    private var activeIndex: Int = 0
    private var nodeEnteredTs: TimeInterval = 0
    private var lastUpdateTs: TimeInterval = 0
    private var stallSec: Double = 0
    private var lostVehicleSec: Double = 0
    private var onFootWhileDrivingSec: Double = 0
    private var inVehicleStableSec: Double = 0
    private var sellMenuClearedSec: Double = 0
    private var cycleCount: Int = 0
    private var lastProgress: V3IntentProgress = .continue
    private var statusNoteZh: String = "準備啟動 V3 偷車賣車 Harness"
    /// Anti-regression stage lock (default `true`): requires continuous >= 4.5s confirmed on_foot before regressing from Stage 4/5!
    private var intentStageLockFlag: Bool = true
    private var stageTransitionsLog: [V3StageTransitionEvent] = []
    private var stageRegressionCounter: Int = 0

    public var intentStageLockEnabled: Bool {
        get { lock.withLock { intentStageLockFlag } }
        set { lock.withLock { intentStageLockFlag = newValue } }
    }

    public func stageAuditSnapshot() -> (transitions: [V3StageTransitionEvent], regressionCount: Int) {
        lock.withLock { (stageTransitionsLog, stageRegressionCounter) }
    }

    private func recordTransitionLocked(
        fromIdx: Int,
        toIdx: Int,
        reason: String,
        nowTs: TimeInterval,
        isCycleWrap: Bool = false
    ) {
        guard fromIdx != toIdx, chain.indices.contains(fromIdx), chain.indices.contains(toIdx) else { return }
        let isReg = (!isCycleWrap) && (toIdx < fromIdx)
        if isReg {
            stageRegressionCounter += 1
        }
        let ev = V3StageTransitionEvent(
            ts: nowTs,
            fromIndex: fromIdx,
            fromNode: chain[fromIdx].id,
            toIndex: toIdx,
            toNode: chain[toIdx].id,
            isRegression: isReg,
            reason: reason
        )
        stageTransitionsLog.append(ev)
        if stageTransitionsLog.count > 60 {
            stageTransitionsLog.removeFirst(stageTransitionsLog.count - 60)
        }
    }

    /// Explicitly advances S2 chain to `targetId` (e.g., Stage 4 `mark_paynspray_map` -> Stage 5 `drive_to_paynspray`) without regression!
    public func advanceToNode(id targetId: String, reason: String, nowTs: TimeInterval) {
        lock.withLock {
            guard let tIdx = chain.firstIndex(where: { $0.id == targetId }) else { return }
            let prevIdx = max(0, min(chain.count - 1, activeIndex))
            if tIdx > prevIdx {
                recordTransitionLocked(fromIdx: prevIdx, toIdx: tIdx, reason: reason, nowTs: nowTs)
                activeIndex = tIdx
                nodeEnteredTs = nowTs
                stallSec = 0
                onFootWhileDrivingSec = 0
                lastProgress = .done
                statusNoteZh = reason
            }
        }
    }

    public init(initialGoal: String = "steal_and_sell_car") {
        setGoal(initialGoal)
    }

    public static func chainForPreset(_ preset: String) -> [V3IntentNode] {
        switch preset {
        case "steal_and_sell_car":
            return [
                V3IntentNode(id: "find_car", titleZh: "1. 找車", intentBankKey: "scan_surroundings", timeoutSec: 20.0, stallLimitSec: 12.0),
                V3IntentNode(id: "approach_car", titleZh: "2. 貼近車門", intentBankKey: "approach_car", timeoutSec: 18.0, stallLimitSec: 9.0),
                V3IntentNode(id: "enter_and_hotwire", titleZh: "3. 上車/勾鎖/點火", intentBankKey: "interact_unlock", timeoutSec: 30.0, stallLimitSec: 18.0),
                V3IntentNode(id: "mark_paynspray_map", titleZh: "4. 地圖標記噴漆店", intentBankKey: "hold_position", timeoutSec: 75.0, stallLimitSec: 999.0),
                V3IntentNode(id: "drive_to_paynspray", titleZh: "5. 開車赴噴漆店", intentBankKey: "drive_straight", timeoutSec: 180.0, stallLimitSec: 18.0),
                V3IntentNode(id: "sell_car_menu", titleZh: "6. 噴漆店賣車", intentBankKey: "hold_position", timeoutSec: 30.0, stallLimitSec: 999.0)
            ]
        case "drive_cruise":
            return [
                V3IntentNode(id: "drive_cruise", titleZh: "道路巡航", intentBankKey: "drive_straight", timeoutSec: 45.0, stallLimitSec: 12.0),
                V3IntentNode(id: "explore_next", titleZh: "持續探索路段", intentBankKey: "cruise_highway", timeoutSec: 45.0, stallLimitSec: 12.0)
            ]
        case "on_foot_explore":
            return [
                V3IntentNode(id: "on_foot_explore", titleZh: "步行街區探索", intentBankKey: "walk_explore", timeoutSec: 30.0, stallLimitSec: 10.0),
                V3IntentNode(id: "scan_area", titleZh: "環顧周遭環境", intentBankKey: "scan_surroundings", timeoutSec: 10.0, stallLimitSec: 8.0)
            ]
        case "safe_stop":
            return [
                V3IntentNode(id: "safe_stop", titleZh: "減速安全煞停", intentBankKey: "brake_stop", timeoutSec: 8.0, stallLimitSec: 999.0),
                V3IntentNode(id: "hold_position", titleZh: "原地安全待命", intentBankKey: "hold_position", timeoutSec: 999.0, stallLimitSec: 999.0)
            ]
        default: // "find_car_and_cruise"
            return [
                V3IntentNode(id: "find_car", titleZh: "搜尋附近車輛", intentBankKey: "scan_surroundings", timeoutSec: 18.0, stallLimitSec: 10.0),
                V3IntentNode(id: "approach_car", titleZh: "靠近目標車門", intentBankKey: "approach_car", timeoutSec: 18.0, stallLimitSec: 8.0),
                V3IntentNode(id: "enter_car", titleZh: "按△上車/開門", intentBankKey: "interact_unlock", timeoutSec: 12.0, stallLimitSec: 9.0),
                V3IntentNode(id: "drive_cruise", titleZh: "道路巡航駕駛", intentBankKey: "drive_straight", timeoutSec: 45.0, stallLimitSec: 14.0),
                V3IntentNode(id: "explore_next", titleZh: "探索下個路段", intentBankKey: "cruise_highway", timeoutSec: 45.0, stallLimitSec: 14.0)
            ]
        }
    }

    public static func resolvePresetKey(from rawGoal: String) -> String {
        let trimmed = rawGoal.trimmingCharacters(in: .whitespacesAndNewlines)
        let lower = trimmed.lowercased()
        if lower.isEmpty || lower == "steal_and_sell_car" { return "steal_and_sell_car" }
        if lower == "find_car_and_cruise" || lower == "drive_cruise" || lower == "on_foot_explore" || lower == "safe_stop" { return lower }

        if lower.contains("sell") || lower.contains("spray") || lower.contains("pay") || lower.contains("1000")
            || trimmed.contains("賣車") || trimmed.contains("噴漆") || trimmed.contains("烤漆") || trimmed.contains("偷車") {
            return "steal_and_sell_car"
        }

        if lower.contains("stop") || lower.contains("brake") || lower.contains("hold")
            || trimmed.contains("停車") || trimmed.contains("煞停") || trimmed.contains("待命") || trimmed.contains("停下") {
            return "safe_stop"
        }
        if lower.contains("foot") || lower.contains("walk") || lower.contains("stroll")
            || trimmed.contains("步行") || trimmed.contains("走路") || trimmed.contains("散步") || trimmed.contains("徒步") {
            return "on_foot_explore"
        }
        if lower.contains("find") || lower.contains("car") || lower.contains("steal") || lower.contains("enter")
            || trimmed.contains("找車") || trimmed.contains("上車") || trimmed.contains("搶車") {
            return "find_car_and_cruise"
        }
        if lower.contains("drive") || lower.contains("cruise") || lower.contains("highway") || lower.contains("road")
            || trimmed.contains("開車") || trimmed.contains("巡航") || trimmed.contains("駕駛") || trimmed.contains("高速") {
            return "drive_cruise"
        }
        return "find_car_and_cruise"
    }

    /// Dynamically replaces the active S2 chain with Pause-to-Plan steps (Item 1) and aligns `activeIndex` to current `S1`.
    public func applyPausePlan(goalText rawGoal: String, steps: [V3PausePlanStep], currentS1: V3S1Perception, nowTs: TimeInterval) {
        lock.withLock {
            let trimmed = rawGoal.trimmingCharacters(in: .whitespacesAndNewlines)
            let effectiveGoal = trimmed.isEmpty ? V3PausePlanStep.defaultGoalPrompt : trimmed
            let mappedNodes: [V3IntentNode] = steps.map { st in
                let lowerIntent = st.intentPrompt.lowercased()
                let nodeId: String
                let bankKey: String
                if lowerIntent.contains("mark_paynspray") || st.label.contains("標記") || st.label.contains("地圖") {
                    nodeId = "mark_paynspray_map"; bankKey = "hold_position"
                } else if lowerIntent.contains("sell_car") || st.label.contains("賣車") {
                    nodeId = "sell_car_menu"; bankKey = "hold_position"
                } else if lowerIntent.contains("drive_to_paynspray") || (st.label.contains("噴漆") && st.label.contains("開")) {
                    nodeId = "drive_to_paynspray"; bankKey = "drive_straight"
                } else if lowerIntent.contains("interact_unlock") || st.label.contains("上車") || st.label.contains("點火") || st.label.contains("發動") {
                    nodeId = "enter_and_hotwire"; bankKey = "interact_unlock"
                } else if lowerIntent.contains("approach_car") || st.label.contains("貼近") || st.label.contains("靠近") {
                    nodeId = "approach_car"; bankKey = "approach_car"
                } else if lowerIntent.contains("scan") || st.label.contains("找車") || st.label.contains("尋找") {
                    nodeId = "find_car"; bankKey = "scan_surroundings"
                } else if lowerIntent.contains("drive") || lowerIntent.contains("cruise") || st.label.contains("巡航") || st.label.contains("駕駛") || st.label.contains("開車") {
                    nodeId = "drive_cruise"; bankKey = "drive_straight"
                } else if lowerIntent.contains("brake") || lowerIntent.contains("stop") || st.label.contains("停車") {
                    nodeId = "safe_stop"; bankKey = "brake_stop"
                } else {
                    nodeId = "on_foot_explore"; bankKey = "walk_explore"
                }
                return V3IntentNode(
                    id: nodeId,
                    titleZh: "\(st.stepId). \(st.label)",
                    intentBankKey: bankKey,
                    timeoutSec: (nodeId == "drive_to_paynspray" || nodeId == "drive_cruise") ? 90.0 : (nodeId == "mark_paynspray_map" ? 75.0 : 24.0),
                    stallLimitSec: (nodeId == "mark_paynspray_map" || nodeId == "sell_car_menu") ? 999.0 : 12.0
                )
            }
            guard !mappedNodes.isEmpty else { return }
            self.goalText = effectiveGoal
            self.presetKey = Self.resolvePresetKey(from: effectiveGoal)
            self.chain = mappedNodes

            // Step 4 Alignment: align `activeIndex` immediately to current S1 gameplay state!
            var alignedIdx = 0
            if currentS1.state == .inVehicle {
                if let idx = mappedNodes.firstIndex(where: { $0.id == "mark_paynspray_map" || $0.id == "drive_to_paynspray" || $0.id == "drive_cruise" }) {
                    alignedIdx = idx
                }
            } else if currentS1.qte == .doorPrompt {
                if let idx = mappedNodes.firstIndex(where: { $0.id == "enter_and_hotwire" || $0.id == "enter_car" }) {
                    alignedIdx = idx
                }
            } else if currentS1.roadFrac >= 0.25, mappedNodes.first?.id == "on_foot_explore", mappedNodes.count > 1 {
                alignedIdx = 1
            }

            self.activeIndex = alignedIdx
            self.nodeEnteredTs = nowTs
            self.lastUpdateTs = nowTs
            self.stallSec = 0
            self.lostVehicleSec = 0
            self.onFootWhileDrivingSec = 0
            self.inVehicleStableSec = 0
            self.sellMenuClearedSec = 0
            self.lastProgress = .continue
            self.statusNoteZh = "🎯 Pause-to-Plan 對齊第 \(alignedIdx + 1)/\(mappedNodes.count) 步：\(mappedNodes[alignedIdx].titleZh)"
        }
    }

    public func setGoal(_ rawGoal: String) {
        lock.withLock {
            let trimmed = rawGoal.trimmingCharacters(in: .whitespacesAndNewlines)
            let resolvedGoal = trimmed.isEmpty ? "find_car_and_cruise" : trimmed
            let preset = Self.resolvePresetKey(from: resolvedGoal)
            self.goalText = resolvedGoal
            self.presetKey = preset
            self.chain = Self.chainForPreset(preset)
            self.activeIndex = 0
            self.nodeEnteredTs = 0
            self.lastUpdateTs = 0
            self.stallSec = 0
            self.lostVehicleSec = 0
            self.onFootWhileDrivingSec = 0
            self.inVehicleStableSec = 0
            self.sellMenuClearedSec = 0
            self.cycleCount = 0
            self.lastProgress = .continue
            self.stageTransitionsLog.removeAll(keepingCapacity: true)
            self.stageRegressionCounter = 0
            self.statusNoteZh = "已設定目標：\(resolvedGoal) (\(preset))"
        }
    }

    public func reset(preserveStage: Bool = false) {
        lock.withLock {
            if !preserveStage {
                self.activeIndex = 0
                self.nodeEnteredTs = 0
                self.cycleCount = 0
                self.stageTransitionsLog.removeAll(keepingCapacity: true)
                self.stageRegressionCounter = 0
                self.statusNoteZh = "已重設 S2 意圖鏈"
            } else {
                self.statusNoteZh = "保留 S2 階段：\(chain[max(0, min(chain.count - 1, activeIndex))].titleZh)"
            }
            self.lastUpdateTs = 0
            self.stallSec = 0
            self.lostVehicleSec = 0
            self.onFootWhileDrivingSec = 0
            self.inVehicleStableSec = 0
            self.sellMenuClearedSec = 0
            self.lastProgress = .continue
        }
    }

    public var currentGoalText: String {
        lock.withLock { goalText }
    }

    public func snapshot(nowTs: TimeInterval = Date().timeIntervalSinceReferenceDate) -> V3S2PlanSnapshot {
        lock.withLock {
            let idx = max(0, min(chain.count - 1, activeIndex))
            let elapsed = nodeEnteredTs > 0 ? max(0, nowTs - nodeEnteredTs) : 0
            return V3S2PlanSnapshot(
                goalText: goalText,
                presetKey: presetKey,
                chain: chain,
                activeIndex: idx,
                activeNode: chain[idx],
                elapsedInNodeSec: elapsed,
                stallSec: stallSec,
                lastProgress: lastProgress,
                cycleCount: cycleCount,
                statusNoteZh: statusNoteZh
            )
        }
    }

    /// Judge S2 intent progress from S1 perception and advance/cycle/skip intent nodes automatically.
    public func update(s1: V3S1Perception, nowTs: TimeInterval, ruleHints: V3RuleHints = .empty) -> V3S2PlanSnapshot {
        lock.withLock {
            if nodeEnteredTs <= 0 {
                nodeEnteredTs = nowTs
            }
            let dt = lastUpdateTs > 0 ? max(0.0, min(0.25, nowTs - lastUpdateTs)) : 0.033
            lastUpdateTs = nowTs

            let preCurId = chain[max(0, min(chain.count - 1, activeIndex))].id
            // Pause S2 timers during non-interactive screens (EXCEPT while actively marking map or selling car!)
            let isHarnessMapOrSell = (preCurId == "mark_paynspray_map" || preCurId == "sell_car_menu")
            if !isHarnessMapOrSell && (s1.state == .loading || s1.state == .cutscene || s1.state == .menu || s1.state == .map) {
                let idx = max(0, min(chain.count - 1, activeIndex))
                return V3S2PlanSnapshot(
                    goalText: goalText,
                    presetKey: presetKey,
                    chain: chain,
                    activeIndex: idx,
                    activeNode: chain[idx],
                    elapsedInNodeSec: max(0, nowTs - nodeEnteredTs),
                    stallSec: stallSec,
                    lastProgress: .continue,
                    cycleCount: cycleCount,
                    statusNoteZh: "暫停意圖計時 (\(s1.state.displayNameZh))"
                )
            }

            // Auto-skip directly into vehicle stage if S1 verified `is_in_vehicle`!
            let isInVehicle = (s1.state == .inVehicle)
            if isInVehicle {
                inVehicleStableSec += dt
            } else {
                inVehicleStableSec = 0
            }
            if isInVehicle && presetKey == "find_car_and_cruise" {
                if let driveIdx = chain.firstIndex(where: { $0.id == "drive_cruise" }), activeIndex < driveIdx {
                    let prevIdx = activeIndex
                    recordTransitionLocked(fromIdx: prevIdx, toIdx: driveIdx, reason: "S1已在車內跳至道路巡航", nowTs: nowTs)
                    activeIndex = driveIdx
                    nodeEnteredTs = nowTs
                    stallSec = 0
                    lostVehicleSec = 0
                    lastProgress = .done
                    statusNoteZh = "S1 偵測已在車內 → 自動跳至道路巡航"
                }
            } else if isInVehicle && presetKey == "steal_and_sell_car" {
                let hotwirePending = (s1.qte == .lockpickHotwire
                    || ruleHints.activeQTEType == "lockpick_r"
                    || (ruleHints.activeQTEType == "key_cloner" && !ruleHints.isKeyClonerDoorMenu)
                    || ruleHints.redGlowRatio > 0.015)
                if let enterIdx = chain.firstIndex(where: { $0.id == "enter_and_hotwire" }), activeIndex < enterIdx {
                    let prevIdx = activeIndex
                    if hotwirePending {
                        // Seated inside car but still needs (R) hotwire ignition -> land on enter_and_hotwire first!
                        recordTransitionLocked(fromIdx: prevIdx, toIdx: enterIdx, reason: "已入座待點火", nowTs: nowTs)
                        activeIndex = enterIdx
                        nodeEnteredTs = nowTs
                        stallSec = 0
                        lostVehicleSec = 0
                        lastProgress = .done
                        statusNoteZh = "已入座待點火 → 執行 (R) 勾鎖點火"
                    } else {
                        // Already seated inside a running vehicle -> skip straight to map/drive!
                        let targetId = (ruleHints.gpsDetected || ruleHints.hasMarkedSprayShop) ? "drive_to_paynspray" : "mark_paynspray_map"
                        if let tIdx = chain.firstIndex(where: { $0.id == targetId }) {
                            recordTransitionLocked(fromIdx: prevIdx, toIdx: tIdx, reason: targetId == "drive_to_paynspray" ? "車內且已有GPS直接開車" : "車內進入標記噴漆店", nowTs: nowTs)
                            activeIndex = tIdx
                            nodeEnteredTs = nowTs
                            stallSec = 0
                            lostVehicleSec = 0
                            lastProgress = .done
                            statusNoteZh = (targetId == "drive_to_paynspray")
                                ? "已在車內且已有 GPS → 直接開往噴漆店"
                                : "已在車內 → 進入地圖標記噴漆店"
                        }
                    }
                }
            }

            let curIdx = max(0, min(chain.count - 1, activeIndex))
            let node = chain[curIdx]
            let elapsed = max(0, nowTs - nodeEnteredTs)

            // Track low-motion stall time
            if s1.motionEma < 0.85 && node.id != "hold_position" && node.id != "safe_stop" && node.id != "mark_paynspray_map" && node.id != "sell_car_menu" {
                stallSec += dt
            } else {
                stallSec = max(0.0, stallSec - dt * 1.5)
            }

            var progress: V3IntentProgress = .continue
            var note = "執行中：\(node.titleZh)"

            switch node.id {
            case "find_car":
                if let veh = s1.nearestVehicle, veh.confidence >= 0.36 {
                    progress = .done
                    note = String(format: "鎖定車輛 (cx=%.2f w=%.0f%%) → 靠近車門", veh.cx, veh.w * 100)
                } else if s1.qte == .doorPrompt || ruleHints.isLockedDoorPrompt || ruleHints.isKeyClonerDoorMenu {
                    progress = .done
                    if let enterIdx = chain.firstIndex(where: { $0.id == "enter_car" || $0.id == "enter_and_hotwire" }) {
                        recordTransitionLocked(fromIdx: curIdx, toIdx: enterIdx, reason: "偵測車門提示直進上車", nowTs: nowTs)
                        activeIndex = enterIdx
                        nodeEnteredTs = nowTs
                        stallSec = 0
                        lastProgress = .done
                        statusNoteZh = "偵測車門提示 → 直接按△上車/解鎖"
                        return makeSnapshotLocked(nowTs: nowTs)
                    }
                } else if elapsed >= node.timeoutSec || stallSec >= node.stallLimitSec {
                    progress = .abandon
                    note = "搜尋逾時 → 換方位重搜車輛"
                    nodeEnteredTs = nowTs
                    stallSec = 0
                    cycleCount += 1
                }

            case "approach_car":
                if s1.qte == .doorPrompt || ruleHints.isLockedDoorPrompt || ruleHints.isKeyClonerDoorMenu {
                    progress = .done
                    note = "已靠近車門提示 → 進入上車/解鎖階段"
                } else if let veh = s1.nearestVehicle {
                    lostVehicleSec = 0
                    let vehArea = veh.w * veh.h
                    let centerNearDepth = 1.0 - s1.depthClearanceCenter
                    if vehArea >= 0.16 && centerNearDepth >= 0.72 {
                        progress = .done
                        note = String(format: "車門貼近 (area=%.2f depth=%.2f) → 切換按△上車", vehArea, centerNearDepth)
                    }
                } else {
                    lostVehicleSec += dt
                    if lostVehicleSec >= 3.5 {
                        progress = .abandon
                        note = "目標車輛消失 → 返回搜尋車輛"
                        recordTransitionLocked(fromIdx: curIdx, toIdx: 0, reason: "目標車輛消失返回找車", nowTs: nowTs)
                        activeIndex = 0
                        nodeEnteredTs = nowTs
                        stallSec = 0
                        lostVehicleSec = 0
                        cycleCount += 1
                        lastProgress = .abandon
                        statusNoteZh = note
                        return makeSnapshotLocked(nowTs: nowTs)
                    }
                }
                if progress == .continue && (elapsed >= node.timeoutSec || stallSec >= node.stallLimitSec) {
                    progress = .abandon
                    note = "靠近車輛受阻 → 放棄並重尋車輛"
                    recordTransitionLocked(fromIdx: curIdx, toIdx: 0, reason: "靠近車輛受阻返回找車", nowTs: nowTs)
                    activeIndex = 0
                    nodeEnteredTs = nowTs
                    stallSec = 0
                    lostVehicleSec = 0
                    cycleCount += 1
                    lastProgress = .abandon
                    statusNoteZh = note
                    return makeSnapshotLocked(nowTs: nowTs)
                }

            case "enter_car", "enter_and_hotwire":
                let hotwirePending = (s1.qte == .lockpickHotwire
                    || ruleHints.activeQTEType == "lockpick_r"
                    || ruleHints.activeQTEType == "lockpick_l"
                    || ruleHints.activeQTEType == "mash_square"
                    || (ruleHints.activeQTEType == "key_cloner" && !ruleHints.isKeyClonerDoorMenu)
                    || ruleHints.redGlowRatio >= 0.007
                    || (!ruleHints.minimapVisible && !isInVehicle && s1.state != .menu && s1.state != .map && s1.state != .loading && s1.state != .cutscene))
                if hotwirePending {
                    // Pause Stage-3 timeout & stall countdown while lockpick / key-cloner QTE is actively running (#216)!
                    nodeEnteredTs += dt
                    stallSec = 0
                }
                if isInVehicle && (!hotwirePending && (s1.motionEma >= 1.3 || inVehicleStableSec >= 2.2)) {
                    progress = .done
                    note = (node.id == "enter_and_hotwire")
                        ? "上車並完成點火 → 前往地圖標記噴漆店"
                        : "成功上車 → 進入道路巡航"
                } else if isInVehicle && hotwirePending {
                    note = "已入座，正在執行 (R) 勾鎖/遙控點火..."
                } else if hotwirePending {
                    note = ruleHints.activeQTEType == "key_cloner"
                        ? "執行遙控器複製訊號對齊 QTE..."
                        : "執行車門勾鎖 (R) QTE..."
                } else if elapsed >= node.timeoutSec {
                    progress = .abandon
                    note = "上車/點火逾時 → 重新找車"
                    recordTransitionLocked(fromIdx: curIdx, toIdx: 0, reason: "上車點火逾時返回找車", nowTs: nowTs)
                    activeIndex = 0
                    nodeEnteredTs = nowTs
                    stallSec = 0
                    cycleCount += 1
                    lastProgress = .abandon
                    statusNoteZh = note
                    return makeSnapshotLocked(nowTs: nowTs)
                }

            case "mark_paynspray_map":
                let onFootConfirmedForLock = !isInVehicle
                    && !ruleHints.isMapSearchRunning
                    && s1.state == .onFoot
                    && (!intentStageLockFlag || (s1.lowerCenterVehFrac < 0.10 && (s1.stateProbs13.count < 5 || s1.stateProbs13[4] >= 0.55)))
                let regressThresholdSec = intentStageLockFlag ? 4.5 : 2.5
                if onFootConfirmedForLock {
                    onFootWhileDrivingSec += dt
                    if onFootWhileDrivingSec >= regressThresholdSec {
                        recordTransitionLocked(fromIdx: curIdx, toIdx: 0, reason: String(format: "標記階段連續步行%.1fs退回找車", onFootWhileDrivingSec), nowTs: nowTs)
                        activeIndex = 0
                        nodeEnteredTs = nowTs
                        onFootWhileDrivingSec = 0
                        lastProgress = .abandon
                        statusNoteZh = "標記前確定已下車 → 重新找車"
                        return makeSnapshotLocked(nowTs: nowTs)
                    }
                } else {
                    onFootWhileDrivingSec = 0
                }
                if (ruleHints.gpsDetected || ruleHints.hasMarkedSprayShop) && !ruleHints.isMapSearchRunning && s1.state != .map && s1.state != .menu {
                    progress = .done
                    note = "已鎖定噴漆店 GPS 導航 → 開始駕駛赴店！"
                } else if ruleHints.isMapSearchRunning {
                    note = "🗺️ VLM 正在搜尋並標記最近「給點顏色噴漆店」..."
                } else if !ruleHints.isMapSearchRunning && elapsed >= node.timeoutSec {
                    progress = .done
                    note = "地圖標記逾時 → 先行上路巡航並待重試"
                }

            case "drive_to_paynspray":
                // Pitfall C fix: ONLY enter `sell_car_menu` on verified Pay 'n' Spray sell menu signal!
                // Never falsely jump to `sell_car_menu` from a generic pause/photo menu during driving!
                if ruleHints.isPayNSpraySellMenu {
                    progress = .done
                    note = "抵達噴漆店進入賣車選單 → 啟動賣車！"
                } else {
                    let onFootConfirmedForLock = s1.state == .onFoot
                        && !isInVehicle
                        && (!intentStageLockFlag || (s1.lowerCenterVehFrac < 0.10 && (s1.stateProbs13.count < 5 || s1.stateProbs13[4] >= 0.55)))
                    let regressThresholdSec = intentStageLockFlag ? 4.5 : 2.5
                    if onFootConfirmedForLock {
                        onFootWhileDrivingSec += dt
                        if onFootWhileDrivingSec >= regressThresholdSec {
                            recordTransitionLocked(fromIdx: curIdx, toIdx: 0, reason: String(format: "開車階段連續步行%.1fs退回找車", onFootWhileDrivingSec), nowTs: nowTs)
                            activeIndex = 0
                            nodeEnteredTs = nowTs
                            stallSec = 0
                            onFootWhileDrivingSec = 0
                            cycleCount += 1
                            lastProgress = .abandon
                            statusNoteZh = "開往噴漆店途中確定下車 → 重新找車"
                            return makeSnapshotLocked(nowTs: nowTs)
                        }
                    } else {
                        onFootWhileDrivingSec = max(0, onFootWhileDrivingSec - dt * 2.0)
                        if elapsed >= node.timeoutSec {
                            if intentStageLockFlag && (ruleHints.gpsDetected || ruleHints.hasMarkedSprayShop) {
                                // Stage-locked with active GPS: reset timer and keep driving instead of regressing!
                                nodeEnteredTs = nowTs
                                note = "GPS 導航仍有效 → 維持赴噴漆店駕駛（防倒退鎖）"
                            } else if let mIdx = chain.firstIndex(where: { $0.id == "mark_paynspray_map" }) {
                                progress = .abandon
                                note = "駕駛逾時且無 GPS → 重新標記噴漆店"
                                recordTransitionLocked(fromIdx: curIdx, toIdx: mIdx, reason: "駕駛逾時重標噴漆店", nowTs: nowTs)
                                activeIndex = mIdx
                                nodeEnteredTs = nowTs
                                stallSec = 0
                                lastProgress = .abandon
                                statusNoteZh = note
                                return makeSnapshotLocked(nowTs: nowTs)
                            }
                        }
                    }
                }

            case "sell_car_menu":
                if s1.state == .menu || ruleHints.isPayNSpraySellMenu {
                    sellMenuClearedSec = 0
                    note = "💰 VLM 選單賣車中（尋找「出售載具」按 ✕）..."
                } else if elapsed >= 3.0 && (s1.state == .onFoot || s1.state == .inVehicle) {
                    sellMenuClearedSec += dt
                    if sellMenuClearedSec >= 2.2 {
                        progress = .done
                        sellMenuClearedSec = 0
                        note = "✅ 賣車流程完成 → 開始下一台循環！"
                    }
                } else if elapsed >= node.timeoutSec {
                    progress = .done
                    note = "賣車選單逾時 → 回到實戰重新循環"
                }

            case "drive_cruise", "explore_next":
                let onFootConfirmedForLock = s1.state == .onFoot
                    && !isInVehicle
                    && (!intentStageLockFlag || (s1.lowerCenterVehFrac < 0.10 && (s1.stateProbs13.count < 5 || s1.stateProbs13[4] >= 0.55)))
                let regressThresholdSec = intentStageLockFlag ? 4.5 : 2.2
                if onFootConfirmedForLock {
                    onFootWhileDrivingSec += dt
                } else {
                    onFootWhileDrivingSec = max(0, onFootWhileDrivingSec - dt * 2.0)
                }
                if onFootWhileDrivingSec >= regressThresholdSec && presetKey == "find_car_and_cruise" {
                    progress = .abandon
                    note = "偵測已下車 → 循環回找車意圖"
                    recordTransitionLocked(fromIdx: curIdx, toIdx: 0, reason: "巡航途中下車返回找車", nowTs: nowTs)
                    activeIndex = 0
                    nodeEnteredTs = nowTs
                    stallSec = 0
                    onFootWhileDrivingSec = 0
                    cycleCount += 1
                    lastProgress = .abandon
                    statusNoteZh = note
                    return makeSnapshotLocked(nowTs: nowTs)
                } else if elapsed >= node.timeoutSec {
                    progress = .done
                    note = "階段巡航完成 → 循環下一路段"
                } else if stallSec >= node.stallLimitSec {
                    progress = .abandon
                    note = "巡航卡滯逾時 → 切換探索節點"
                }

            case "on_foot_explore", "scan_area":
                if elapsed >= node.timeoutSec || stallSec >= node.stallLimitSec {
                    progress = elapsed >= node.timeoutSec ? .done : .abandon
                    note = progress == .done ? "步行探索階段完成 → 切換下階段" : "步行卡滯 → 轉向重新探索"
                }

            case "safe_stop":
                if s1.motionEma < 0.7 || elapsed >= node.timeoutSec {
                    progress = .done
                    note = "已安全減速停妥 → 進入原地待命"
                }

            case "hold_position":
                progress = .continue
                note = "原地安全待命中"

            default:
                if elapsed >= node.timeoutSec {
                    progress = .done
                }
            }

            if progress == .done || progress == .abandon {
                let prevIdx = activeIndex
                let nextIdx = activeIndex + 1
                if nextIdx < chain.count {
                    recordTransitionLocked(fromIdx: prevIdx, toIdx: nextIdx, reason: note, nowTs: nowTs)
                    activeIndex = nextIdx
                } else {
                    // Cycle smoothly instead of stalling at end of chain
                    cycleCount += 1
                    let targetIdx: Int
                    if presetKey == "find_car_and_cruise",
                       let driveIdx = chain.firstIndex(where: { $0.id == "drive_cruise" }),
                       isInVehicle {
                        targetIdx = driveIdx
                    } else if presetKey == "safe_stop" {
                        targetIdx = chain.count - 1
                    } else {
                        targetIdx = 0
                    }
                    recordTransitionLocked(fromIdx: prevIdx, toIdx: targetIdx, reason: note, nowTs: nowTs, isCycleWrap: true)
                    activeIndex = targetIdx
                }
                nodeEnteredTs = nowTs
                stallSec = 0
            }

            lastProgress = progress
            statusNoteZh = note
            return makeSnapshotLocked(nowTs: nowTs)
        }
    }

    /// Resolve the best 512-D CLIP intent bank key for the active S2 node + S1 context.
    public func resolveIntentBankKey(
        plan: V3S2PlanSnapshot,
        s1: V3S1Perception,
        navHint: Double,
        availableKeys: Set<String>
    ) -> String {
        let candidate: String
        switch plan.activeNode.id {
        case "drive_cruise", "explore_next", "drive_to_paynspray":
            if s1.depthClearanceCenter < 0.30 {
                candidate = "overtake_avoid"
            } else if navHint < -0.25 {
                candidate = "turn_left"
            } else if navHint > 0.25 {
                candidate = "turn_right"
            } else if plan.activeNode.id == "explore_next" && s1.depthClearanceCenter > 0.58 {
                candidate = "cruise_highway"
            } else {
                candidate = "drive_straight"
            }
        case "find_car":
            candidate = (Int(plan.elapsedInNodeSec / 4.0) % 2 == 0) ? "scan_surroundings" : "walk_explore"
        case "approach_car":
            candidate = "approach_car"
        case "enter_car", "enter_and_hotwire":
            candidate = "interact_unlock"
        case "mark_paynspray_map", "sell_car_menu":
            candidate = "hold_position"
        case "on_foot_explore":
            candidate = "walk_explore"
        case "scan_area":
            candidate = "scan_surroundings"
        case "safe_stop":
            candidate = "brake_stop"
        case "hold_position":
            candidate = "hold_position"
        default:
            candidate = plan.activeNode.intentBankKey
        }
        if s1.state == .inCombat && availableKeys.contains("combat_evade") {
            return "combat_evade"
        }
        if availableKeys.contains(candidate) { return candidate }
        if availableKeys.contains(plan.activeNode.intentBankKey) { return plan.activeNode.intentBankKey }
        return availableKeys.contains("drive_straight") ? "drive_straight" : (availableKeys.first ?? "drive_straight")
    }

    private func makeSnapshotLocked(nowTs: TimeInterval) -> V3S2PlanSnapshot {
        let idx = max(0, min(chain.count - 1, activeIndex))
        return V3S2PlanSnapshot(
            goalText: goalText,
            presetKey: presetKey,
            chain: chain,
            activeIndex: idx,
            activeNode: chain[idx],
            elapsedInNodeSec: max(0, nowTs - nodeEnteredTs),
            stallSec: stallSec,
            lastProgress: lastProgress,
            cycleCount: cycleCount,
            statusNoteZh: statusNoteZh
        )
    }
}

// MARK: - 3. S0 World Model Policy Output & Unified Pipeline Output

public struct V3S0PolicyOutput: Codable, Equatable, Sendable {
    /// Exact 10-button index mapping trained in V2.2-Final (`manifest.json` `button_names_10`).
    public static let buttonNames10: [String] = [
        "cross", "circle", "square", "triangle",
        "r1", "l1", "dpad_up", "dpad_down", "dpad_left", "dpad_right"
    ]

    /// Canonical 12-SF Skill Router class order matching `models_v40.py:SKILL_NAMES_12` (`0..11`).
    public static let skillNames12: [String] = [
        "opt_a_driving_shield",
        "lock_and_approach_target",
        "steal_car",
        "qte_lockpick",
        "qte_mash_square",
        "switch_seat",
        "k3_hotwire",
        "set_paynspray_waypoint",
        "navigate_menu_atlas",
        "sell_car_menu",
        "qte_prompt_guard",
        "steal_and_sell_car"
    ]

    public let valid: Bool
    public let rawLx: Double
    public let rawLy: Double
    public let rawRx: Double
    public let rawRy: Double
    public let rawR2: Double
    public let rawL2: Double
    public let btnProbs10: [Double]
    public let actConf: Double
    public let riskProbCal: Double
    public let rawActConf: Double
    public let rawNeuralRiskProb: Double
    public let stuckProb: Double
    public let oodConf: Double
    public let latentRmse: Double
    public let traj5: [[Double]]
    public let intentBankKey: String
    public let validFrames: Int
    public let wmMs: Double
    /// V3 World Model outputs (`mem_target_bearing [sin, cos]`, `mem_hit_prob`, `stage_done_prob`, `cam_pose [pitch, horizon, topdownProb]`).
    public let memTargetBearing: [Double]
    public let memHitProb: Double
    public let stageDoneProb: Double
    public let camPose: [Double]
    /// V3.3 Flow-Warp + 11D Exogenous PhysRisk telemetry outputs (`ego_speed [1, 2]`, `depth_cue [1, 6]`, `flow_1f [1, 2, 18, 32]`).
    public let egoSpeed: Double
    public let closingRateC: Double
    public let depthCue6: [Double]
    public let flowMagMean: Double
    /// Stage-5.6.7: Signed horizon optical-flow yaw rate in `[-1, +1]` (`> 0` yawing RIGHT matching `lx > 0`; empirically verified on backward `flow_1f`).
    public let flowYawRate: Double
    /// Stage-5.6.7: Normalized horizontal Focus of Expansion in `[-1, +1]` (`> 0` right, `< 0` left, `0` straight/stopped).
    public let flowFoeX: Double
    /// Stage-5.6.7: Radial optical-flow forward expansion / closing divergence in `[-1, +1]` (`> 0` forward looming/closing, `< 0` reversing).
    public let flowDiv: Double
    /// V4.0 H=4 Continuous Action Chunking (`act_chunk [1, 4, 6]`; empty `[]` on V3.3).
    public let actChunk: [[Double]]
    /// V4.0 12-SF Skill Router softmax probabilities (`softmax(skill_logits / temp_skill)`; empty `[]` on V3.3).
    public let skillProbs: [Double]
    public let topSkillIdx: Int
    public let topSkillName: String
    public let topSkillProb: Double
    /// V4.0 Neural Exogenous Flow Yaw Rate head (`flow_yaw_rate [1, 1]` in `[-2, +2]`, kept strictly separate from 1D gyro `flowYawRate`).
    public let neuralFlowYawRate: Double
    /// True when the active CoreML model emitted V4.0 heads (`act_chunk`, `skill_logits`, or `flow_yaw_rate`).
    public let hasV4Heads: Bool

    /// Canonical live World Model prediction surprise (`||z_real - z_hat_prev||_2 / sqrt(N)` matched at `dt_next = 0.066s`).
    public var wmSurprise: Double { latentRmse }

    public init(
        valid: Bool,
        rawLx: Double, rawLy: Double, rawRx: Double, rawRy: Double, rawR2: Double, rawL2: Double,
        btnProbs10: [Double],
        actConf: Double, riskProbCal: Double, stuckProb: Double, oodConf: Double, latentRmse: Double,
        traj5: [[Double]],
        intentBankKey: String, validFrames: Int, wmMs: Double,
        memTargetBearing: [Double] = [0.0, 1.0],
        memHitProb: Double = 0.0,
        stageDoneProb: Double = 0.0,
        camPose: [Double] = [0.0, 0.4, 0.0],
        rawActConf: Double? = nil,
        rawNeuralRiskProb: Double? = nil,
        egoSpeed: Double = 0.0,
        closingRateC: Double = 0.0,
        depthCue6: [Double] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        flowMagMean: Double = 0.0,
        flowYawRate: Double = 0.0,
        flowFoeX: Double = 0.0,
        flowDiv: Double = 0.0,
        actChunk: [[Double]] = [],
        skillProbs: [Double] = [],
        topSkillIdx: Int = -1,
        topSkillName: String = "",
        topSkillProb: Double = 0.0,
        neuralFlowYawRate: Double = 0.0,
        hasV4Heads: Bool = false
    ) {
        self.valid = valid
        self.rawLx = rawLx; self.rawLy = rawLy; self.rawRx = rawRx; self.rawRy = rawRy
        self.rawR2 = rawR2; self.rawL2 = rawL2
        self.btnProbs10 = btnProbs10
        self.actConf = actConf; self.riskProbCal = riskProbCal; self.stuckProb = stuckProb
        self.rawActConf = rawActConf ?? actConf
        self.rawNeuralRiskProb = rawNeuralRiskProb ?? riskProbCal
        self.oodConf = oodConf; self.latentRmse = latentRmse
        self.traj5 = traj5
        self.intentBankKey = intentBankKey; self.validFrames = validFrames; self.wmMs = wmMs
        self.memTargetBearing = memTargetBearing
        self.memHitProb = memHitProb
        self.stageDoneProb = stageDoneProb
        self.camPose = camPose
        self.egoSpeed = egoSpeed.isFinite ? egoSpeed : 0.0
        self.closingRateC = closingRateC.isFinite ? closingRateC : 0.0
        self.depthCue6 = depthCue6.count == 6
            ? depthCue6.map { $0.isFinite ? $0 : 0.0 }
            : [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        self.flowMagMean = flowMagMean.isFinite ? flowMagMean : 0.0
        self.flowYawRate = flowYawRate.isFinite ? max(-1.0, min(1.0, flowYawRate)) : 0.0
        self.flowFoeX = flowFoeX.isFinite ? max(-1.0, min(1.0, flowFoeX)) : 0.0
        self.flowDiv = flowDiv.isFinite ? max(-1.0, min(1.0, flowDiv)) : 0.0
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
        self.topSkillIdx = (topSkillIdx >= 0 && topSkillIdx < Self.skillNames12.count) ? topSkillIdx : -1
        self.topSkillName = topSkillName
        self.topSkillProb = topSkillProb.isFinite ? max(0.0, min(1.0, topSkillProb)) : 0.0
        self.neuralFlowYawRate = neuralFlowYawRate.isFinite ? max(-2.0, min(2.0, neuralFlowYawRate)) : 0.0
        self.hasV4Heads = hasV4Heads
    }

    public static let empty = V3S0PolicyOutput(
        valid: false,
        rawLx: 0, rawLy: 0, rawRx: 0, rawRy: 0, rawR2: 0, rawL2: 0,
        btnProbs10: [Double](repeating: 0.0, count: 10),
        actConf: 1.0,
        riskProbCal: 0.0,
        stuckProb: 0.0,
        oodConf: 1.0,
        latentRmse: 0.0,
        traj5: [],
        intentBankKey: "drive_straight",
        validFrames: 0,
        wmMs: 0.0
    )
}

/// Unified per-tick output of `WorldModelV3Pipeline` combining S2 Intent, S1 Perception,
/// S0 World Model Policy, Hybrid FSM Arbiter, and final DualSense command.
public struct V3PipelineOutput: Codable, Equatable, Sendable {
    public let valid: Bool
    public let lx: Int16
    public let ly: Int16
    public let rx: Int16
    public let ry: Int16
    public let r2: UInt8
    public let l2: UInt8
    public let buttons: UInt32
    public let activeKeys: [String]
    public let s2: V3S2PlanSnapshot
    public let s1: V3S1Perception
    public let s0: V3S0PolicyOutput
    public let fsmOverride: String
    public let safetyBrakeActive: Bool
    public let lowConfCaution: Bool
    public let fullSFTakeoverActive: Bool
    public let needsVLMMenuAssist: Bool
    public let humanTakeover: Bool
    public let totalAneMs: Double
    public let rewardProxy: Double
    public let explanationZh: String
    public let timestampSec: Double
    public let v3: V3TelemetrySnapshot
    public let ruleAudit: V3RuleAuditSnapshot
    public let modelVersion: String
    public let bev25cm: V3BEV25cmSnapshot
    /// BEV V3.8k (`GPU > ML`): Canonical Tier-2 GPU Dynamic Physical Truth overriding raw ML hallucinations.
    public let dynamicTruth: V3DynamicTruth
    /// BEV V3.8m/V3.8n (#2825/#2826/#2828/#2845): Optional live 35-node deep HFSM telemetry (`phase`, `code`, `label`, `retreatTo`, `advanceTo`, `transition`, `reason`, `callStack`, `returnTo`, `depth`, `triedPlaybooks`, `loopAlert`).
    public let hfsmPhase: Int?
    public let hfsmCode: String?
    public let hfsmLabel: String?
    public let hfsmRetreatTo: String?
    public let hfsmAdvanceTo: String?
    public let hfsmTransition: String?
    public let hfsmReason: String?
    public let hfsmCallStack: [String]
    public let hfsmReturnTo: String?
    public let hfsmDepth: Int
    public let hfsmTriedPlaybooks: [String]
    public let hfsmLoopAlert: V3HFSMLoopAlert?

    public var hfsm: V3HFSMState? {
        if let code = hfsmCode, !code.isEmpty {
            return V3HFSMState(
                phase: hfsmPhase ?? 0,
                code: code,
                label: hfsmLabel ?? "",
                retreatTo: hfsmRetreatTo,
                advanceTo: hfsmAdvanceTo,
                transition: hfsmTransition,
                reason: hfsmReason,
                callStack: hfsmCallStack,
                returnTo: hfsmReturnTo,
                depth: hfsmDepth,
                triedPlaybooks: hfsmTriedPlaybooks,
                loopAlert: hfsmLoopAlert
            )
        }
        if let label = hfsmLabel, !label.isEmpty, let phase = hfsmPhase {
            return V3HFSMState(
                phase: phase,
                code: "",
                label: label,
                retreatTo: hfsmRetreatTo,
                advanceTo: hfsmAdvanceTo,
                transition: hfsmTransition,
                reason: hfsmReason,
                callStack: hfsmCallStack,
                returnTo: hfsmReturnTo,
                depth: hfsmDepth,
                triedPlaybooks: hfsmTriedPlaybooks,
                loopAlert: hfsmLoopAlert
            )
        }
        return nil
    }

    /// Convenience forwarding accessors for SharpDepthM4_V2 Pure-ANE metric depth telemetry (`#3034`).
    public var sharpDepthV2Active: Bool { bev25cm.sharpDepthV2Active }
    public var activeDepthEngine: String { bev25cm.activeDepthEngine }
    public var sharpDepthV2Ms: Double { bev25cm.sharpDepthV2Ms }
    public var sharpDepthV2Hz: Double { bev25cm.sharpDepthV2Hz }
    public var sharpDepthV2ValidRatio: Double { bev25cm.sharpDepthV2ValidRatio }
    public var sharpDepthV2ConfThresh: Double { bev25cm.sharpDepthV2ConfThresh }

    /// Convenience forwarding accessors for V3.3/V4.0 exogenous physics & action-chunking telemetry (`s0`).
    public var egoSpeed: Double { s0.egoSpeed }
    public var closingRateC: Double { s0.closingRateC }
    public var depthCue6: [Double] { s0.depthCue6 }
    public var flowMagMean: Double { s0.flowMagMean }
    public var flowYawRate: Double { s0.flowYawRate }
    public var flowFoeX: Double { s0.flowFoeX }
    public var flowDiv: Double { s0.flowDiv }
    public var neuralFlowYawRate: Double { s0.neuralFlowYawRate }
    public var wmSurprise: Double { s0.wmSurprise }
    public var stageDoneProb: Double { s0.stageDoneProb }
    public var actChunk: [[Double]] { s0.actChunk }
    public var skillProbs: [Double] { s0.skillProbs }
    public var topSkillIdx: Int { s0.topSkillIdx }
    public var topSkillName: String { s0.topSkillName }
    public var topSkillProb: Double { s0.topSkillProb }
    public var hasV4Heads: Bool { s0.hasV4Heads }

    public init(
        valid: Bool,
        lx: Int16, ly: Int16, rx: Int16, ry: Int16,
        r2: UInt8, l2: UInt8,
        buttons: UInt32,
        activeKeys: [String],
        s2: V3S2PlanSnapshot,
        s1: V3S1Perception,
        s0: V3S0PolicyOutput,
        fsmOverride: String,
        safetyBrakeActive: Bool,
        lowConfCaution: Bool,
        fullSFTakeoverActive: Bool = false,
        needsVLMMenuAssist: Bool,
        humanTakeover: Bool,
        totalAneMs: Double,
        rewardProxy: Double,
        explanationZh: String,
        timestampSec: Double,
        v3: V3TelemetrySnapshot = .empty,
        ruleAudit: V3RuleAuditSnapshot = .mlOnly,
        modelVersion: String = "",
        bev25cm: V3BEV25cmSnapshot = .empty,
        dynamicTruth: V3DynamicTruth = .empty,
        hfsmPhase: Int? = nil,
        hfsmCode: String? = nil,
        hfsmLabel: String? = nil,
        hfsmRetreatTo: String? = nil,
        hfsmAdvanceTo: String? = nil,
        hfsmTransition: String? = nil,
        hfsmReason: String? = nil,
        hfsmCallStack: [String] = [],
        hfsmReturnTo: String? = nil,
        hfsmDepth: Int = 0,
        hfsmTriedPlaybooks: [String] = [],
        hfsmLoopAlert: V3HFSMLoopAlert? = nil
    ) {
        self.valid = valid
        self.lx = lx; self.ly = ly; self.rx = rx; self.ry = ry
        self.r2 = r2; self.l2 = l2
        self.buttons = buttons
        self.activeKeys = activeKeys
        self.s2 = s2; self.s1 = s1; self.s0 = s0
        self.fsmOverride = fsmOverride
        self.safetyBrakeActive = safetyBrakeActive
        self.lowConfCaution = lowConfCaution
        self.fullSFTakeoverActive = fullSFTakeoverActive
        self.needsVLMMenuAssist = needsVLMMenuAssist
        self.humanTakeover = humanTakeover
        self.totalAneMs = totalAneMs
        self.rewardProxy = rewardProxy
        self.explanationZh = explanationZh
        self.timestampSec = timestampSec
        self.v3 = v3
        self.ruleAudit = ruleAudit
        self.modelVersion = modelVersion
        self.bev25cm = bev25cm
        self.dynamicTruth = dynamicTruth
        self.hfsmPhase = hfsmPhase
        self.hfsmCode = hfsmCode
        self.hfsmLabel = hfsmLabel
        self.hfsmRetreatTo = hfsmRetreatTo
        self.hfsmAdvanceTo = hfsmAdvanceTo
        self.hfsmTransition = hfsmTransition
        self.hfsmReason = hfsmReason
        self.hfsmCallStack = hfsmCallStack
        self.hfsmReturnTo = hfsmReturnTo
        self.hfsmDepth = hfsmDepth
        self.hfsmTriedPlaybooks = hfsmTriedPlaybooks
        self.hfsmLoopAlert = hfsmLoopAlert
    }

    public static let empty = V3PipelineOutput(
        valid: false,
        lx: 0, ly: 0, rx: 0, ry: 0,
        r2: 0, l2: 0,
        buttons: 0,
        activeKeys: [],
        s2: .initial,
        s1: .empty,
        s0: .empty,
        fsmOverride: "IDLE",
        safetyBrakeActive: false,
        lowConfCaution: false,
        needsVLMMenuAssist: false,
        humanTakeover: false,
        totalAneMs: 0.0,
        rewardProxy: 0.0,
        explanationZh: "V3 世界模型待命中",
        timestampSec: 0.0,
        v3: .empty
    )
}

// MARK: - 4. RL / BC Rollout & HUD Video Recorder (`V3RolloutRecorder`)

public struct V3RolloutFrameRecord: Codable, Sendable {
    public struct FinalCmd: Codable, Sendable {
        public let lx: Int16
        public let ly: Int16
        public let rx: Int16
        public let ry: Int16
        public let r2: UInt8
        public let l2: UInt8
        public let buttons: UInt32
        public let activeKeys: [String]
        public let act16Norm: [Double]
    }

    public let frameIndex: Int
    public let timestampSec: Double
    public let monotonicNs: UInt64
    public let humanTakeover: Bool
    public let s2Goal: String
    public let s2Preset: String
    public let s2ActiveNode: String
    public let s2ActiveIndex: Int
    public let s2IntentBankKey: String
    public let s2Progress: String
    public let s1State: String
    public let s1StateProbs13: [Double]
    public let s1QTE: String
    public let s1DepthClearanceLCR: [Double]
    public let s1RoadCenterX: Double
    public let s1HasRoad: Bool
    public let s1RoadFrac: Double
    public let s1VehFrac: Double
    public let s1LowerCenterVehFrac: Double
    public let s1WaterFrac: Double
    public let s1BottomRightPromptBrightFrac: Double
    public let s1MotionEma: Double
    public let s1NearestVehicle: V3DetBox?
    public let s0ActCont6: [Double]
    public let s0BtnProbs10: [Double]
    public let s0Traj5: [[Double]]
    public let riskProbCal: Double
    public let stuckProb: Double
    public let actConf: Double
    public let oodConf: Double
    public let latentRmse: Double
    public let lowConfCaution: Bool
    public let safetyBrakeActive: Bool
    public let needsVLMMenuAssist: Bool
    public let fsmOverride: String
    public let totalAneMs: Double
    public let finalCmd: FinalCmd
    public let rewardProxy: Double
    // Item 5: V3 Offline-RL / Continuous-Time RoPE / Watchdog / Pose / 32-Slot Memory Training Fields
    public let frameId: UInt64
    public let dtSec: Double
    public let zDelta: Float
    public let zSurprise: Float
    public let badInputStall: Bool
    public let highSurpriseOOD: Bool
    public let badLoop: Bool
    public let cameraSpinLoop: Bool
    public let isTopDown45: Bool
    public let camPitchEst: Float
    public let skyTopFrac: Float
    public let depthVertRatio: Float
    public let pausePlanStepIndex: Int
    public let pausePlanStepLabel: String
    public let objMemActiveCount: Int
    public let objMemTargetBearingDeg: Float?
    // Modular Rule Engine DAgger / Distillation Audit Fields
    public let firedRules: [String]
    public let shadowRules: [String]
    public let actionSource: String
}

public struct V3RolloutSummary: Codable, Equatable, Sendable {
    public let runId: String
    public let folderPath: String
    public let videoPath: String
    public let jsonlPath: String
    public let metaPath: String
    public let goalText: String
    public let createdAtISO: String
    public let fps: Int
    public let width: Int
    public let height: Int
    public let frameCount: Int
    public let durationSeconds: Double
    public let humanTakeoverFrames: Int
    public let lowConfFrames: Int
    public let safetyBrakeFrames: Int
    public let meanAneMs: Double
    public let meanActConf: Double
    public let meanOodConf: Double
    public let meanRiskProb: Double
    public let meanRewardProxy: Double
}

/// Hardware-accelerated H.264 640x360 HUD Video + Offline-RL/DAgger JSONL Rollout Recorder.
/// Writes `live_hud.mp4`, `rollout.jsonl`, and `meta.json` under `world_model/v3_live_runs/<timestamp>_<id>/`.
public final class V3RolloutRecorder: @unchecked Sendable {
    private let queue = DispatchQueue(label: "ps5.v3.rollout.recorder", qos: .userInitiated)
    private let stateLock = NSLock()
    /// Metal-backed shared CIContext for fast zero-CPU video frame scaling during rollout recording.
    private let ciContext = V3MetalJPEGEncoder.makeSharedCIContext()
    private let colorSpace = CGColorSpaceCreateDeviceRGB()

    public let targetWidth = 640
    public let targetHeight = 360
    public let targetFPS = 60
    /// Minimum interval between recorded rollout frames (0.0s = lock 1:1 to every new H.264 frame up to 60 FPS!).
    public var minRecordIntervalSec: TimeInterval = 0.0

    private var writer: AVAssetWriter?
    private var videoInput: AVAssetWriterInput?
    private var adaptor: AVAssetWriterInputPixelBufferAdaptor?
    private var jsonlHandle: FileHandle?

    private var activeRunDir: URL?
    private var activeRunId: String = ""
    private var activeGoalText: String = "find_car_and_cruise"
    private var createdAtISO: String = ""
    private var isRecordingFlag: Bool = false
    private var frameIndex: Int = 0
    private var recordStartTs: TimeInterval = 0
    private var lastFrameTs: TimeInterval = 0
    private var lastPtsSeconds: Double = -1.0
    private var appendInFlight: Bool = false

    // Running summary accumulators
    private var humanTakeoverFrames: Int = 0
    private var lowConfFrames: Int = 0
    private var safetyBrakeFrames: Int = 0
    private var sumAneMs: Double = 0
    private var sumActConf: Double = 0
    private var sumOodConf: Double = 0
    private var sumRiskProb: Double = 0
    private var sumRewardProxy: Double = 0

    // Atomic telemetry mirrors
    private var atomicIsRecording: Bool = false
    private var atomicFrameCount: Int = 0
    private var atomicHumanTakeoverFrames: Int = 0
    private var atomicLowConfFrames: Int = 0
    private var atomicSafetyBrakeFrames: Int = 0
    private var atomicRunPath: String? = nil
    private var atomicLastSummary: V3RolloutSummary? = nil

    public init() {}

    public var isRecording: Bool { stateLock.withLock { atomicIsRecording } }
    public var currentFrameCount: Int { stateLock.withLock { atomicFrameCount } }
    public var currentHumanTakeoverFrames: Int { stateLock.withLock { atomicHumanTakeoverFrames } }
    public var currentLowConfFrames: Int { stateLock.withLock { atomicLowConfFrames } }
    public var currentSafetyBrakeFrames: Int { stateLock.withLock { atomicSafetyBrakeFrames } }
    public var currentRunFolderPath: String? { stateLock.withLock { atomicRunPath } }
    public var lastSummary: V3RolloutSummary? { stateLock.withLock { atomicLastSummary } }

    public func startRecording(projectDir: String, goalText: String) throws -> String {
        try queue.sync {
            if isRecordingFlag, let existing = activeRunDir {
                return existing.path
            }
            let fm = FileManager.default
            let projURL = URL(fileURLWithPath: projectDir)
            let wmRoot = projURL.appendingPathComponent("world_model", isDirectory: true)
            let legacyWmRoot = projURL.appendingPathComponent("world_model_v1", isDirectory: true)
            let chosenRoot = (fm.fileExists(atPath: wmRoot.path) || !fm.fileExists(atPath: legacyWmRoot.path)) ? wmRoot : legacyWmRoot
            let runsRoot = chosenRoot.appendingPathComponent("v3_live_runs", isDirectory: true)
            try fm.createDirectory(at: runsRoot, withIntermediateDirectories: true)

            let df = DateFormatter()
            df.dateFormat = "yyyyMMdd_HHmmss"
            let stamp = df.string(from: Date())
            let shortId = String(UUID().uuidString.prefix(8)).lowercased()
            let folderName = "\(stamp)_\(shortId)"
            let runDir = runsRoot.appendingPathComponent(folderName, isDirectory: true)
            try fm.createDirectory(at: runDir, withIntermediateDirectories: true)

            let videoURL = runDir.appendingPathComponent("live_hud.mp4")
            let jsonlURL = runDir.appendingPathComponent("rollout.jsonl")
            fm.createFile(atPath: jsonlURL.path, contents: nil)
            let fh = try FileHandle(forWritingTo: jsonlURL)

            let w = try AVAssetWriter(outputURL: videoURL, fileType: .mp4)
            let vSettings: [String: Any] = [
                AVVideoCodecKey: AVVideoCodecType.h264,
                AVVideoWidthKey: targetWidth,
                AVVideoHeightKey: targetHeight,
                AVVideoCompressionPropertiesKey: [
                    AVVideoAverageBitRateKey: 3_200_000,
                    AVVideoExpectedSourceFrameRateKey: targetFPS,
                    AVVideoMaxKeyFrameIntervalKey: targetFPS
                ]
            ]
            let vIn = AVAssetWriterInput(mediaType: .video, outputSettings: vSettings)
            vIn.expectsMediaDataInRealTime = true
            let attrs: [String: Any] = [
                kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA,
                kCVPixelBufferWidthKey as String: targetWidth,
                kCVPixelBufferHeightKey as String: targetHeight
            ]
            let adp = AVAssetWriterInputPixelBufferAdaptor(
                assetWriterInput: vIn,
                sourcePixelBufferAttributes: attrs
            )
            guard w.canAdd(vIn) else {
                throw NSError(domain: "V3RolloutRecorder", code: 1, userInfo: [NSLocalizedDescriptionKey: "Cannot attach H.264 video input to AVAssetWriter"])
            }
            w.add(vIn)
            w.startWriting()
            w.startSession(atSourceTime: .zero)

            self.writer = w
            self.videoInput = vIn
            self.adaptor = adp
            self.jsonlHandle = fh
            self.activeRunDir = runDir
            self.activeRunId = folderName
            self.activeGoalText = goalText
            self.createdAtISO = ISO8601DateFormatter().string(from: Date())
            self.isRecordingFlag = true
            self.frameIndex = 0
            self.recordStartTs = 0
            self.lastFrameTs = 0
            self.lastPtsSeconds = -1.0
            self.appendInFlight = false
            self.humanTakeoverFrames = 0
            self.lowConfFrames = 0
            self.safetyBrakeFrames = 0
            self.sumAneMs = 0
            self.sumActConf = 0
            self.sumOodConf = 0
            self.sumRiskProb = 0
            self.sumRewardProxy = 0

            self.stateLock.withLock {
                self.atomicIsRecording = true
                self.atomicFrameCount = 0
                self.atomicHumanTakeoverFrames = 0
                self.atomicLowConfFrames = 0
                self.atomicSafetyBrakeFrames = 0
                self.atomicRunPath = runDir.path
            }
            return runDir.path
        }
    }

    /// Record one frame + full V2.2 telemetry into `live_hud.mp4` (with HUD overlay) and `rollout.jsonl` at up to 60 FPS.
    /// Non-blocking drop-if-busy guard guarantees recorder encoding NEVER queues backpressure or stalls `step()`!
    public func appendIfDue(pixelBuffer srcPB: CVPixelBuffer, output: V3PipelineOutput, nowTs: TimeInterval) {
        let canEnqueue: Bool = stateLock.withLock {
            guard atomicIsRecording, !appendInFlight else { return false }
            appendInFlight = true
            return true
        }
        guard canEnqueue else { return }
        let minInterval = minRecordIntervalSec
        queue.async { [weak self] in
            guard let self else { return }
            defer { self.stateLock.withLock { self.appendInFlight = false } }
            guard self.isRecordingFlag else { return }
            if minInterval > 0 && self.lastFrameTs > 0 && (nowTs - self.lastFrameTs) < minInterval {
                return
            }
            guard let vIn = self.videoInput,
                  let adp = self.adaptor,
                  vIn.isReadyForMoreMediaData,
                  let pool = adp.pixelBufferPool else {
                return
            }

            var pbOut: CVPixelBuffer?
            guard CVPixelBufferPoolCreatePixelBuffer(nil, pool, &pbOut) == kCVReturnSuccess,
                  let pb = pbOut else {
                return
            }

            let srcW = CVPixelBufferGetWidth(srcPB)
            let srcH = CVPixelBufferGetHeight(srcPB)
            guard srcW > 1, srcH > 1 else { return }
            let pixFmt = CVPixelBufferGetPixelFormatType(srcPB)
            if pixFmt == kCVPixelFormatType_32BGRA {
                CVPixelBufferLockBaseAddress(srcPB, .readOnly)
                CVPixelBufferLockBaseAddress(pb, [])
                if let srcBase = CVPixelBufferGetBaseAddress(srcPB),
                   let dstBase = CVPixelBufferGetBaseAddress(pb) {
                    var srcBuf = vImage_Buffer(
                        data: srcBase,
                        height: vImagePixelCount(srcH),
                        width: vImagePixelCount(srcW),
                        rowBytes: CVPixelBufferGetBytesPerRow(srcPB)
                    )
                    var dstBuf = vImage_Buffer(
                        data: dstBase,
                        height: vImagePixelCount(self.targetHeight),
                        width: vImagePixelCount(self.targetWidth),
                        rowBytes: CVPixelBufferGetBytesPerRow(pb)
                    )
                    vImageScale_ARGB8888(&srcBuf, &dstBuf, nil, vImage_Flags(kvImageNoFlags))
                }
                CVPixelBufferUnlockBaseAddress(pb, [])
                CVPixelBufferUnlockBaseAddress(srcPB, .readOnly)
            } else {
                let scaledCI = CIImage(cvPixelBuffer: srcPB).transformed(
                    by: CGAffineTransform(
                        scaleX: Double(self.targetWidth) / Double(srcW),
                        y: Double(self.targetHeight) / Double(srcH)
                    )
                )
                self.ciContext.render(
                    scaledCI,
                    to: pb,
                    bounds: CGRect(x: 0, y: 0, width: self.targetWidth, height: self.targetHeight),
                    colorSpace: self.colorSpace
                )
            }

            // Draw clean, crisp HUD overlay directly into the 640x360 BGRA frame
            CVPixelBufferLockBaseAddress(pb, [])
            if let base = CVPixelBufferGetBaseAddress(pb),
               let ctx = CGContext(
                data: base,
                width: self.targetWidth,
                height: self.targetHeight,
                bitsPerComponent: 8,
                bytesPerRow: CVPixelBufferGetBytesPerRow(pb),
                space: self.colorSpace,
                bitmapInfo: CGImageAlphaInfo.premultipliedFirst.rawValue | CGBitmapInfo.byteOrder32Little.rawValue
               ) {
                Self.drawHUDOverlay(ctx: ctx, width: self.targetWidth, height: self.targetHeight, output: output)
            }
            CVPixelBufferUnlockBaseAddress(pb, [])

            let idx = self.frameIndex
            if self.recordStartTs <= 0 { self.recordStartTs = nowTs }
            let rawSec = max(0.0, nowTs - self.recordStartTs)
            let monoSec = (self.lastPtsSeconds >= 0) ? max(self.lastPtsSeconds + (1.0 / 600.0), rawSec) : 0.0
            self.lastPtsSeconds = monoSec
            let pts = CMTime(seconds: monoSec, preferredTimescale: 600)
            guard adp.append(pb, withPresentationTime: pts) else { return }

            let act16Norm = WorldModelV3Pipeline.packAct16(
                lx: output.lx, ly: output.ly, rx: output.rx, ry: output.ry,
                r2: output.r2, l2: output.l2, buttons: output.buttons
            ).map { Double($0) }

            let rec = V3RolloutFrameRecord(
                frameIndex: idx,
                timestampSec: monoSec,
                monotonicNs: clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW),
                humanTakeover: output.humanTakeover,
                s2Goal: output.s2.goalText,
                s2Preset: output.s2.presetKey,
                s2ActiveNode: output.s2.activeNode.id,
                s2ActiveIndex: output.s2.activeIndex,
                s2IntentBankKey: output.s0.intentBankKey,
                s2Progress: output.s2.lastProgress.rawValue,
                s1State: output.s1.state.rawValue,
                s1StateProbs13: output.s1.stateProbs13,
                s1QTE: output.s1.qte.rawValue,
                s1DepthClearanceLCR: [output.s1.depthClearanceLeft, output.s1.depthClearanceCenter, output.s1.depthClearanceRight],
                s1RoadCenterX: output.s1.roadCenterX,
                s1HasRoad: output.s1.hasRoad,
                s1RoadFrac: output.s1.roadFrac,
                s1VehFrac: output.s1.vehFrac,
                s1LowerCenterVehFrac: output.s1.lowerCenterVehFrac,
                s1WaterFrac: output.s1.waterFrac,
                s1BottomRightPromptBrightFrac: output.s1.bottomRightPromptBrightFrac,
                s1MotionEma: output.s1.motionEma,
                s1NearestVehicle: output.s1.nearestVehicle,
                s0ActCont6: [output.s0.rawLx, output.s0.rawLy, output.s0.rawRx, output.s0.rawRy, output.s0.rawR2, output.s0.rawL2],
                s0BtnProbs10: output.s0.btnProbs10,
                s0Traj5: output.s0.traj5,
                riskProbCal: output.s0.riskProbCal,
                stuckProb: output.s0.stuckProb,
                actConf: output.s0.actConf,
                oodConf: output.s0.oodConf,
                latentRmse: output.s0.latentRmse,
                lowConfCaution: output.lowConfCaution,
                safetyBrakeActive: output.safetyBrakeActive,
                needsVLMMenuAssist: output.needsVLMMenuAssist,
                fsmOverride: output.fsmOverride,
                totalAneMs: output.totalAneMs,
                finalCmd: V3RolloutFrameRecord.FinalCmd(
                    lx: output.lx, ly: output.ly, rx: output.rx, ry: output.ry,
                    r2: output.r2, l2: output.l2, buttons: output.buttons,
                    activeKeys: output.activeKeys, act16Norm: act16Norm
                ),
                rewardProxy: output.rewardProxy,
                frameId: output.v3.frameId,
                dtSec: output.v3.dtSec,
                zDelta: output.v3.zDelta,
                zSurprise: output.v3.zSurprise,
                badInputStall: output.v3.badInputStall,
                highSurpriseOOD: output.v3.highSurpriseOOD,
                badLoop: output.v3.badLoop,
                cameraSpinLoop: output.v3.cameraSpinLoop,
                isTopDown45: output.v3.isTopDown45,
                camPitchEst: output.v3.camPitchEst,
                skyTopFrac: output.v3.skyTopFrac,
                depthVertRatio: output.v3.depthVertRatio,
                pausePlanStepIndex: output.v3.pausePlanStepIndex,
                pausePlanStepLabel: output.v3.pausePlanStepLabel,
                objMemActiveCount: output.v3.objMemActiveCount,
                objMemTargetBearingDeg: output.v3.objMemTargetBearingDeg,
                firedRules: output.ruleAudit.firedRules,
                shadowRules: output.ruleAudit.shadowRules,
                actionSource: output.ruleAudit.actionSource
            )
            if let data = try? JSONEncoder().encode(rec), let fh = self.jsonlHandle {
                fh.write(data)
                fh.write(Data([0x0A]))
            }

            self.frameIndex += 1
            self.lastFrameTs = nowTs
            if output.humanTakeover { self.humanTakeoverFrames += 1 }
            if output.lowConfCaution { self.lowConfFrames += 1 }
            if output.safetyBrakeActive { self.safetyBrakeFrames += 1 }
            self.sumAneMs += output.totalAneMs
            self.sumActConf += output.s0.actConf
            self.sumOodConf += output.s0.oodConf
            self.sumRiskProb += output.s0.riskProbCal
            self.sumRewardProxy += output.rewardProxy

            let newCount = self.frameIndex
            let newHuman = self.humanTakeoverFrames
            let newLow = self.lowConfFrames
            let newBrake = self.safetyBrakeFrames
            self.stateLock.withLock {
                self.atomicFrameCount = newCount
                self.atomicHumanTakeoverFrames = newHuman
                self.atomicLowConfFrames = newLow
                self.atomicSafetyBrakeFrames = newBrake
            }
        }
    }

    public func stopRecording() async -> V3RolloutSummary? {
        struct CapturedState {
            let writer: AVAssetWriter?
            let vIn: AVAssetWriterInput?
            let fh: FileHandle?
            let runDir: URL?
            let runId: String
            let goalText: String
            let createdAtISO: String
            let frames: Int
            let durationSec: Double
            let humanFrames: Int
            let lowConfFrames: Int
            let brakeFrames: Int
            let sumAne: Double
            let sumActConf: Double
            let sumOodConf: Double
            let sumRisk: Double
            let sumReward: Double
        }

        let st: CapturedState = queue.sync {
            guard isRecordingFlag else {
                return CapturedState(
                    writer: nil, vIn: nil, fh: nil, runDir: nil, runId: "", goalText: "",
                    createdAtISO: "", frames: 0, durationSec: 0, humanFrames: 0, lowConfFrames: 0, brakeFrames: 0,
                    sumAne: 0, sumActConf: 0, sumOodConf: 0, sumRisk: 0, sumReward: 0
                )
            }
            isRecordingFlag = false
            stateLock.withLock { atomicIsRecording = false }
            let cap = CapturedState(
                writer: writer, vIn: videoInput, fh: jsonlHandle, runDir: activeRunDir,
                runId: activeRunId, goalText: activeGoalText, createdAtISO: createdAtISO,
                frames: frameIndex,
                durationSec: max(0.0, lastPtsSeconds > 0 ? lastPtsSeconds : Double(frameIndex) / Double(targetFPS)),
                humanFrames: humanTakeoverFrames, lowConfFrames: lowConfFrames,
                brakeFrames: safetyBrakeFrames, sumAne: sumAneMs, sumActConf: sumActConf,
                sumOodConf: sumOodConf, sumRisk: sumRiskProb, sumReward: sumRewardProxy
            )
            writer = nil
            videoInput = nil
            adaptor = nil
            jsonlHandle = nil
            activeRunDir = nil
            return cap
        }

        guard let w = st.writer, let vIn = st.vIn, let runDir = st.runDir else {
            return nil
        }

        try? st.fh?.close()
        vIn.markAsFinished()
        await withCheckedContinuation { cont in
            w.finishWriting { cont.resume() }
        }

        let denom = Double(max(1, st.frames))
        let videoURL = runDir.appendingPathComponent("live_hud.mp4")
        let jsonlURL = runDir.appendingPathComponent("rollout.jsonl")
        let metaURL = runDir.appendingPathComponent("meta.json")
        let summary = V3RolloutSummary(
            runId: st.runId,
            folderPath: runDir.path,
            videoPath: videoURL.path,
            jsonlPath: jsonlURL.path,
            metaPath: metaURL.path,
            goalText: st.goalText,
            createdAtISO: st.createdAtISO,
            fps: targetFPS,
            width: targetWidth,
            height: targetHeight,
            frameCount: st.frames,
            durationSeconds: (st.durationSec * 100.0).rounded() / 100.0,
            humanTakeoverFrames: st.humanFrames,
            lowConfFrames: st.lowConfFrames,
            safetyBrakeFrames: st.brakeFrames,
            meanAneMs: (st.sumAne / denom * 100.0).rounded() / 100.0,
            meanActConf: (st.sumActConf / denom * 1000.0).rounded() / 1000.0,
            meanOodConf: (st.sumOodConf / denom * 1000.0).rounded() / 1000.0,
            meanRiskProb: (st.sumRisk / denom * 1000.0).rounded() / 1000.0,
            meanRewardProxy: (st.sumReward / denom * 1000.0).rounded() / 1000.0
        )

        let enc = JSONEncoder()
        enc.outputFormatting = [.prettyPrinted, .sortedKeys]
        if let metaData = try? enc.encode(summary) {
            try? metaData.write(to: metaURL)
        }

        stateLock.withLock {
            atomicLastSummary = summary
            atomicRunPath = runDir.path
        }
        return summary
    }

    // MARK: - HUD Overlay Rendering (Pure CoreGraphics + CoreText, Thread-Safe)

    private static func drawHUDOverlay(ctx: CGContext, width: Int, height: Int, output: V3PipelineOutput) {
        let W = CGFloat(width)
        let H = CGFloat(height)

        ctx.saveGState()
        // Flip to top-left origin (0,0) -> (W,H)
        ctx.translateBy(x: 0, y: H)
        ctx.scaleBy(x: 1, y: -1)

        // 1. Optional Vehicle Detection Box + 5-Point Future Trajectory Polyline
        if let veh = output.s1.nearestVehicle {
            let bx = CGFloat(veh.cx - veh.w * 0.5) * W
            let by = CGFloat(veh.cy - veh.h * 0.5) * H
            let bw = max(10, CGFloat(veh.w) * W)
            let bh = max(10, CGFloat(veh.h) * H)
            ctx.setStrokeColor(rgba(0.20, 0.96, 0.72, 0.90))
            ctx.setLineWidth(1.8)
            ctx.stroke(CGRect(x: bx, y: by, width: bw, height: bh))
            drawText(String(format: "VEH %.0f%%", veh.confidence * 100),
                     at: CGPoint(x: max(4, bx), y: max(36, by - 12)),
                     size: 8.5, bold: true, color: rgba(0.25, 1.0, 0.75, 1.0),
                     bgColor: rgba(0, 0, 0, 0.65), ctx: ctx)
        }

        if output.s0.traj5.count >= 2 && output.s1.state == .inVehicle {
            ctx.setStrokeColor(rgba(0.18, 0.96, 0.68, 0.90))
            ctx.setLineWidth(2.0)
            ctx.beginPath()
            for (i, pt) in output.s0.traj5.enumerated() where pt.count >= 2 {
                let px = CGFloat(max(0.02, min(0.98, pt[0] * 0.5 + 0.5))) * W
                let py = CGFloat(max(0.15, min(0.86, pt[1] * 0.5 + 0.5))) * H
                if i == 0 { ctx.move(to: CGPoint(x: px, y: py)) } else { ctx.addLine(to: CGPoint(x: px, y: py)) }
            }
            ctx.strokePath()
        }

        // 2. Top Banner (34px): S2 Goal & Intent Chain + ANE ms + Human Takeover Badge
        ctx.setFillColor(rgba(0.05, 0.07, 0.11, 0.80))
        ctx.fill(CGRect(x: 0, y: 0, width: W, height: 34))

        let chainSummary = output.s2.chain.enumerated().map { idx, node in
            idx == output.s2.activeIndex ? "[\(node.id)]" : node.id
        }.joined(separator: "->")
        let topLeft = "V3 S2: \(output.s2.goalText) | \(chainSummary)"
        drawText(String(topLeft.prefix(68)),
                 at: CGPoint(x: 8, y: 4),
                 size: 9.0, bold: true, color: rgba(0.98, 0.86, 0.36, 1.0), ctx: ctx)

        let s1Line = String(
            format: "S1: %@ | QTE:%@ | Dep L:%.0f%% C:%.0f%% R:%.0f%% | Mot:%.1f",
            output.s1.state.rawValue.uppercased(),
            output.s1.qte.rawValue,
            output.s1.depthClearanceLeft * 100,
            output.s1.depthClearanceCenter * 100,
            output.s1.depthClearanceRight * 100,
            output.s1.motionEma
        )
        drawText(s1Line,
                 at: CGPoint(x: 8, y: 19),
                 size: 8.5, bold: false, color: rgba(0.75, 0.94, 1.0, 1.0), ctx: ctx)

        // Top-right ANE latency pill
        let aneStr = String(format: "ANE %.1fms", output.totalAneMs)
        drawText(aneStr,
                 at: CGPoint(x: W - 82, y: 5),
                 size: 9.0, bold: true, color: rgba(0.35, 1.0, 0.62, 1.0),
                 bgColor: rgba(0.06, 0.16, 0.12, 0.88), borderColor: rgba(0.25, 0.92, 0.55, 0.85), ctx: ctx)

        // 3. Prominent Alert Badges (Human Takeover / Safety Brake / Low Conf / FSM Override)
        var badgeY: CGFloat = 40
        if output.humanTakeover {
            drawText("HUMAN TAKEOVER (DAgger RL DATA)",
                     at: CGPoint(x: W - 216, y: badgeY),
                     size: 9.5, bold: true, color: rgba(1, 1, 1, 1),
                     bgColor: rgba(0.86, 0.38, 0.06, 0.92), borderColor: rgba(1.0, 0.85, 0.30, 1.0), ctx: ctx)
            badgeY += 18
        }
        if output.safetyBrakeActive {
            drawText("SAFETY BRAKE GATE ACTIVE",
                     at: CGPoint(x: W - 180, y: badgeY),
                     size: 9.5, bold: true, color: rgba(1, 1, 1, 1),
                     bgColor: rgba(0.88, 0.12, 0.16, 0.92), borderColor: rgba(1.0, 0.70, 0.70, 1.0), ctx: ctx)
            badgeY += 18
        }
        if output.fullSFTakeoverActive {
            drawText("100% SF TAKEOVER (V3.3 PERCEPTION ONLY)",
                     at: CGPoint(x: W - 252, y: badgeY),
                     size: 9.0, bold: true, color: rgba(0.88, 0.98, 1.0, 1.0),
                     bgColor: rgba(0.06, 0.24, 0.34, 0.92), borderColor: rgba(0.25, 0.85, 1.0, 0.90), ctx: ctx)
            badgeY += 18
        } else if output.lowConfCaution {
            drawText("LOW_CONF_CAUTION (0.55x R2)",
                     at: CGPoint(x: W - 188, y: badgeY),
                     size: 9.0, bold: true, color: rgba(0.10, 0.08, 0.02, 1),
                     bgColor: rgba(0.98, 0.82, 0.18, 0.92), borderColor: rgba(1, 1, 1, 0.85), ctx: ctx)
            badgeY += 18
        }
        if output.fsmOverride.hasPrefix("RULE_LOOP_BREAKER:") {
            let broken = output.fsmOverride.replacingOccurrences(of: "RULE_LOOP_BREAKER:", with: "")
            drawText("LOOP BREAKER: \(broken)",
                     at: CGPoint(x: W - 216, y: badgeY),
                     size: 9.5, bold: true, color: rgba(1, 1, 1, 1),
                     bgColor: rgba(0.76, 0.12, 0.58, 0.94), borderColor: rgba(1.0, 0.80, 0.95, 1.0), ctx: ctx)
        }

        // 4. Bottom Telemetry Strip (62px): S0 Sticks/R2/L2 + Risk/ActConf/OODConf Bars + FSM Override
        let botY = H - 62
        ctx.setFillColor(rgba(0.05, 0.07, 0.11, 0.84))
        ctx.fill(CGRect(x: 0, y: botY, width: W, height: 62))

        let lxNorm = Double(output.lx) / 32767.0
        let lyNorm = Double(output.ly) / 32767.0
        let rxNorm = Double(output.rx) / 32767.0
        let r2Norm = Double(output.r2) / 255.0
        let l2Norm = Double(output.l2) / 255.0
        let btnText = output.activeKeys.isEmpty ? "none" : output.activeKeys.joined(separator: "+")

        let cmdLine = String(
            format: "CMD: LX=%+.2f LY=%+.2f RX=%+.2f | R2=%3d%% L2=%3d%% | BTN=[%@]",
            lxNorm, lyNorm, rxNorm, Int((r2Norm * 100).rounded()), Int((l2Norm * 100).rounded()), btnText
        )
        drawText(cmdLine,
                 at: CGPoint(x: 8, y: botY + 4),
                 size: 8.8, bold: true, color: rgba(0.55, 1.0, 0.68, 1.0), ctx: ctx)

        let fsmCol = output.fsmOverride == "NONE" ? rgba(0.65, 0.82, 0.98, 1.0) : rgba(1.0, 0.68, 0.25, 1.0)
        drawText("FSM: \(output.fsmOverride) | Intent: \(output.s0.intentBankKey) | Rwd: \(String(format: "%+.2f", output.rewardProxy))",
                 at: CGPoint(x: 8, y: botY + 18),
                 size: 8.4, bold: true, color: fsmCol, ctx: ctx)

        // Compact metric bars on bottom row
        drawBar(label: "R2", value: r2Norm, x: 8, y: botY + 34, w: 92, color: rgba(0.22, 0.90, 0.45, 0.95), ctx: ctx)
        drawBar(label: "L2", value: l2Norm, x: 112, y: botY + 34, w: 92, color: rgba(0.95, 0.34, 0.30, 0.95), ctx: ctx)
        drawBar(label: "RISK", value: output.s0.riskProbCal, x: 216, y: botY + 34, w: 122,
                color: output.s0.riskProbCal > 0.52 ? rgba(0.98, 0.20, 0.24, 0.98) : rgba(0.95, 0.65, 0.22, 0.92), ctx: ctx)
        drawBar(label: "ACT", value: output.s0.actConf, x: 350, y: botY + 34, w: 132,
                color: output.s0.actConf < 0.78 ? rgba(0.98, 0.78, 0.18, 0.95) : rgba(0.74, 0.45, 1.0, 0.95), ctx: ctx)
        drawBar(label: "OOD", value: output.s0.oodConf, x: 494, y: botY + 34, w: 136,
                color: output.s0.oodConf < 0.55 ? rgba(0.98, 0.45, 0.20, 0.95) : rgba(0.24, 0.86, 0.98, 0.95), ctx: ctx)

        ctx.restoreGState()
    }

    private static func drawBar(label: String, value: Double, x: CGFloat, y: CGFloat, w: CGFloat, color: CGColor, ctx: CGContext) {
        let v = max(0.0, min(1.0, value))
        drawText(String(format: "%@ %2d%%", label, Int((v * 100).rounded())),
                 at: CGPoint(x: x, y: y),
                 size: 8.0, bold: true, color: rgba(0.90, 0.94, 0.98, 1.0), ctx: ctx)
        let barRect = CGRect(x: x, y: y + 12, width: w, height: 8)
        ctx.setFillColor(rgba(0.18, 0.21, 0.28, 1.0))
        ctx.fill(barRect)
        ctx.setFillColor(color)
        ctx.fill(CGRect(x: barRect.minX, y: barRect.minY, width: barRect.width * CGFloat(v), height: barRect.height))
    }

    private static func drawText(
        _ text: String,
        at origin: CGPoint,
        size: CGFloat,
        bold: Bool,
        color: CGColor,
        bgColor: CGColor? = nil,
        borderColor: CGColor? = nil,
        ctx: CGContext
    ) {
        let fontName: CFString = (bold ? "Menlo-Bold" : "Menlo-Regular") as CFString
        let font = CTFontCreateWithName(fontName, size, nil)
        let attrs: [NSAttributedString.Key: Any] = [
            NSAttributedString.Key(kCTFontAttributeName as String): font,
            NSAttributedString.Key(kCTForegroundColorAttributeName as String): color
        ]
        guard let attrStr = CFAttributedStringCreate(kCFAllocatorDefault, text as CFString, attrs as CFDictionary) else { return }
        let line = CTLineCreateWithAttributedString(attrStr)
        var ascent: CGFloat = 0
        var descent: CGFloat = 0
        var leading: CGFloat = 0
        let tw = CGFloat(CTLineGetTypographicBounds(line, &ascent, &descent, &leading))
        let th = ascent + descent

        if let bgColor {
            let pill = CGRect(x: origin.x - 4, y: origin.y - 1.5, width: tw + 8, height: th + 3)
            ctx.saveGState()
            ctx.setFillColor(bgColor)
            ctx.fill(pill)
            if let borderColor {
                ctx.setStrokeColor(borderColor)
                ctx.setLineWidth(1.0)
                ctx.stroke(pill)
            }
            ctx.restoreGState()
        }

        ctx.saveGState()
        ctx.translateBy(x: origin.x, y: origin.y + ascent)
        ctx.scaleBy(x: 1, y: -1)
        ctx.textMatrix = .identity
        ctx.textPosition = .zero
        CTLineDraw(line, ctx)
        ctx.restoreGState()
    }

    private static func rgba(_ r: CGFloat, _ g: CGFloat, _ b: CGFloat, _ a: CGFloat) -> CGColor {
        CGColor(red: r, green: g, blue: b, alpha: a)
    }
}

// MARK: - 5. Standalone V2.2-Final Local ML Decision Pipeline (S2 -> S1 -> S0 -> Hybrid FSM)

/// Capability flags exposed on `ctx.obs.caps`, `/api/v3/status`, and `/api/v3/config`
/// so JS SF/GF and UI check capabilities instead of hardcoding `"V3.3"` modelVersion strings.
public struct V3EngineCapabilities: Codable, Equatable, Sendable {
    public let egoSpeedV33: Bool
    public let actChunk4: Bool
    public let skillRouter12: Bool
    public let neuralFlowYaw: Bool
    public let wmSurprise: Bool
    public let jepaGlobal: Bool
    public let audio8: Bool
    public let navCond8: Bool
    public let singleAxisPedal: Bool

    public static let empty = V3EngineCapabilities(
        egoSpeedV33: false,
        actChunk4: false,
        skillRouter12: false,
        neuralFlowYaw: false,
        wmSurprise: false,
        jepaGlobal: false,
        audio8: false,
        navCond8: false,
        singleAxisPedal: false
    )

    public init(
        egoSpeedV33: Bool = false,
        actChunk4: Bool = false,
        skillRouter12: Bool = false,
        neuralFlowYaw: Bool = false,
        wmSurprise: Bool = false,
        jepaGlobal: Bool = false,
        audio8: Bool = false,
        navCond8: Bool = false,
        singleAxisPedal: Bool = false
    ) {
        self.egoSpeedV33 = egoSpeedV33
        self.actChunk4 = actChunk4
        self.skillRouter12 = skillRouter12
        self.neuralFlowYaw = neuralFlowYaw
        self.wmSurprise = wmSurprise
        self.jepaGlobal = jepaGlobal
        self.audio8 = audio8
        self.navCond8 = navCond8
        self.singleAxisPedal = singleAxisPedal
    }

    public func toDictionary() -> [String: Any] {
        [
            "egoSpeedV33": egoSpeedV33,
            "actChunk4": actChunk4,
            "skillRouter12": skillRouter12,
            "neuralFlowYaw": neuralFlowYaw,
            "wmSurprise": wmSurprise,
            "jepaGlobal": jepaGlobal,
            "audio8": audio8,
            "navCond8": navCond8,
            "singleAxisPedal": singleAxisPedal
        ]
    }
}

/// Optional per-engine manifest (`engine_manifest.json`) enforcing `latentSpaceId` safety fuse
/// across V3.3 (`vis_v31_64x18x32`), V4.0 (`vis_v31_64x18x32`), and V5.0 JEPA (`jepa_v50_64x18x32`).
public struct WorldModelEngineManifest: Codable, Equatable, Sendable {
    public let schemaVersion: Int?
    public let engineId: String
    public let modelVersion: String?
    public let latentSpaceId: String
    public let latentShape: [Int]?
    public let visionLatentSpaceId: String?
    public let worldModelLatentSpaceId: String?
    public let visionModel: String?
    public let visionStateful: Bool?
    public let visionDropResetDtSec: Double?
    public let worldModel: String?
    public let worldModelB3: String?
    public let temperatures: [String: Double]?
    public let calibration: [String: Double]?
    public let capabilities: [String: Bool]?

    public var resolvedVisionLatentSpaceId: String {
        let v = visionLatentSpaceId?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        return v.isEmpty ? latentSpaceId : v
    }

    public var resolvedWorldModelLatentSpaceId: String {
        let w = worldModelLatentSpaceId?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        return w.isEmpty ? latentSpaceId : w
    }
}

/// User-selectable World Model Engine family (`auto` prefers newest valid engine V5 -> V4 -> V3 and falls back safely).
public enum WorldModelEngineSelection: String, CaseIterable, Codable, Identifiable, Sendable {
    case auto = "auto"
    case v3 = "v3"
    case v4 = "v4"
    case v5 = "v5"

    public var id: String { rawValue }

    public var shortTag: String {
        switch self {
        case .auto: return "自動"
        case .v3: return "V3.3"
        case .v4: return "V4.0"
        case .v5: return "V5.0"
        }
    }

    public var displayNameZh: String {
        switch self {
        case .auto: return "自動（優先最新 V5/V4，缺少時退回 V3.3）"
        case .v3: return "V3.3 FlowWarp + 11D PhysRisk"
        case .v4: return "V4.0 CausalFlow + ActionChunk"
        case .v5: return "V5.0 JEPA Stateful Vision + WorldModel"
        }
    }

    public static func parse(_ raw: String?) -> WorldModelEngineSelection? {
        guard let trimmed = raw?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased(), !trimmed.isEmpty else {
            return nil
        }
        switch trimmed {
        case "auto", "default": return .auto
        case "v3", "v3.3", "v33", "v3.1", "v3.0": return .v3
        case "v4", "v4.0", "v40", "v4.1", "v41": return .v4
        case "v5", "v5.0", "v50", "jepa", "v5_jepa", "v50_jepa": return .v5
        default: return nil
        }
    }
}

/// Availability snapshot for V4.0 CoreML bundles on disk (reuses frozen `VisionV31_ConvNeXtFemto.mlmodelc`, or optional BEV V3 P4 `coreml_v33_depth_v2/` when present).
public struct V4ModelAvailability: Equatable, Sendable {
    public let v4Available: Bool
    public let v4B3Available: Bool
    public let visionURL: URL?
    public let worldModelURL: URL?
    public let worldModelB3URL: URL?
    public let manifest: WorldModelEngineManifest?
    public let latentSpaceError: String?
    public let modelDepthVersion: String

    public init(
        v4Available: Bool,
        v4B3Available: Bool,
        visionURL: URL?,
        worldModelURL: URL?,
        worldModelB3URL: URL?,
        manifest: WorldModelEngineManifest? = nil,
        latentSpaceError: String? = nil,
        modelDepthVersion: String = "v31_baseline"
    ) {
        self.v4Available = v4Available
        self.v4B3Available = v4B3Available
        self.visionURL = visionURL
        self.worldModelURL = worldModelURL
        self.worldModelB3URL = worldModelB3URL
        self.manifest = manifest
        self.latentSpaceError = latentSpaceError
        self.modelDepthVersion = modelDepthVersion
    }
}

/// Availability snapshot for V5.0 JEPA CoreML bundles on disk (`latentSpaceId` safety-fuse validated!).
public struct V5ModelAvailability: Equatable, Sendable {
    public let v5Available: Bool
    public let visionURL: URL?
    public let worldModelURL: URL?
    public let manifest: WorldModelEngineManifest?
    public let latentSpaceId: String
    public let latentSpaceError: String?
}

/// Resolved CoreML model bundle selected by priority: V5.0 JEPA -> V4.0 -> V3.3 -> V3.1 -> V3.0 -> V2.2.
public struct V3ResolvedModelBundle: Equatable, Sendable {
    public let modelVersion: String
    public let tier: String
    public let isV3Architecture: Bool
    public let visionURL: URL
    public let worldModelURL: URL
    public let intentBankURL: URL
    public let requestedEngine: WorldModelEngineSelection
    public let activeEngine: String
    public let fallbackReason: String?
    public let v4Available: Bool
    public let v4B3Available: Bool
    public let v5Available: Bool
    public let worldModelB3URL: URL?
    public let latentSpaceId: String
    public let visionLatentSpaceId: String
    public let worldModelLatentSpaceId: String
    public let modelDepthVersion: String

    public var isV4Architecture: Bool { activeEngine == "v4" }
    public var isV5Architecture: Bool { activeEngine == "v5" }

    public init(
        modelVersion: String,
        tier: String,
        isV3Architecture: Bool,
        visionURL: URL,
        worldModelURL: URL,
        intentBankURL: URL,
        requestedEngine: WorldModelEngineSelection = .auto,
        activeEngine: String = "v3",
        fallbackReason: String? = nil,
        v4Available: Bool = false,
        v4B3Available: Bool = false,
        v5Available: Bool = false,
        worldModelB3URL: URL? = nil,
        latentSpaceId: String = "vis_v31_64x18x32",
        visionLatentSpaceId: String? = nil,
        worldModelLatentSpaceId: String? = nil,
        modelDepthVersion: String = "v31_baseline"
    ) {
        self.modelVersion = modelVersion
        self.tier = tier
        self.isV3Architecture = isV3Architecture
        self.visionURL = visionURL
        self.worldModelURL = worldModelURL
        self.intentBankURL = intentBankURL
        self.requestedEngine = requestedEngine
        self.activeEngine = activeEngine
        self.fallbackReason = fallbackReason
        self.v4Available = v4Available
        self.v4B3Available = v4B3Available
        self.v5Available = v5Available
        self.worldModelB3URL = worldModelB3URL
        self.latentSpaceId = latentSpaceId
        self.visionLatentSpaceId = visionLatentSpaceId ?? latentSpaceId
        self.worldModelLatentSpaceId = worldModelLatentSpaceId ?? latentSpaceId
        self.modelDepthVersion = modelDepthVersion
    }
}

/// Standalone Apple M4 ANE V3.3 / V3.1 / V3.0 / V2.2 Local ML Decision Pipeline:
/// - **VisionV31_ConvNeXtFemto.mlmodelc** (288x512 RGB FP16 -> z_wm, sem, depth, det, clip, game_state13, qte4, nav_aux, cam_pose)
/// - **WorldModelV33_FlowWarp_PhysRisk.mlmodelc** (8-frame causal RoPE + EgoMemory + Flow-Warp + 11D Exogenous PhysRisk -> act_cont, act_conf, btn_prob_cal, risk_prob_cal, stuck_logit, traj5, z_next_pred, flow_1f, mem_target_bearing, mem_hit_prob, stage_done_prob, ego_speed)
/// - **S2 Intent Chain Planner + S1 State Judge + Hybrid Rule-Based FSM Arbiter + V3RolloutRecorder**
/// Zero dependency on legacy DepthAnythingV2 / YOLO / CLIP / CleanSellCarController / V1 WorldModelS0Driver!
public final class WorldModelV3Pipeline: @unchecked Sendable {

    private struct RingEntry {
        let ts: TimeInterval
        let z: [Float16]     // 64 * 18 * 32 = 36,864
        let prevAct16: [Float] // strictly causal a[t-1]
    }

    private struct PendingLatentPred {
        let targetTs: TimeInterval
        let zPred: [Float16]
    }

    // Core constants matching V2.2-Final CoreML compiled models
    private static let imgW = 512
    private static let imgH = 288
    private static let zCh = 64
    private static let zH = 18
    private static let zW = 32
    private static let zCount = 64 * 18 * 32 // 36,864
    private static let semC = 8
    private static let semH = 144
    private static let semW = 256
    private static let detH = 36
    private static let detW = 64
    private static let tempStuck: Double = 0.50 // Fitted Val calibration temperature for stuck_logit
    /// Concept C post-hoc variance temperature calibration (`T_var = 12.478`) on `act_conf`.
    public static let actConfTempScale: Double = 12.478

    private let lock = NSLock()
    private var visionModel: MLModel? = nil
    private var worldModel: MLModel? = nil
    private var loadedVisionURL: URL? = nil
    private var loadedWorldModelURL: URL? = nil
    private var isV3ModelLoadedFlag: Bool = false
    private var loadedModelVersionTag: String = "V2.2-Final"
    private var loadedModelDepthVersionTag: String = "v31_baseline"
    private var enginePreference: WorldModelEngineSelection = .auto
    private var activeEngineTag: String = "v3"
    private var activeLatentSpaceTag: String = "vis_v31_64x18x32"
    private var fallbackReasonMsg: String? = nil
    private var v4AvailableFlag: Bool = false
    private var v4B3AvailableFlag: Bool = false
    private var v5AvailableFlag: Bool = false
    private var wmExpectsDepthCueFlag: Bool = false
    private var wmDepthCueDataType: MLMultiArrayDataType = .float16
    private var wmExpectsAudioFeat8Flag: Bool = false
    private var wmAudioFeat8DataType: MLMultiArrayDataType = .float16
    private var wmExpectsNavCond8Flag: Bool = false
    private var wmNavCond8DataType: MLMultiArrayDataType = .float16
    private var wmSingleAxisPedalFlag: Bool = false
    private var wmHasV4HeadsFlag: Bool = false
    private var visExpectsPrevZJepaFlag: Bool = false
    private var visPrevZJepaDataType: MLMultiArrayDataType = .float16
    private var visDtPrevDataType: MLMultiArrayDataType = .float16
    private var visPrevValidDataType: MLMultiArrayDataType = .float16
    private var visOutputsZJepaGlobalFlag: Bool = false
    private var activeCapabilities: V3EngineCapabilities = .empty
    private var tempSkillScale: Double = 1.0
    private var modelSwapGeneration: UInt64 = 0
    private var intentBank: [String: [Float16]] = [:]
    private var isLoadingFlag: Bool = false
    private var loadErrorMsg: String? = nil
    private var loadedProjectDir: String = ""
    /// Strictly `.cpuAndNeuralEngine` by default so 100% of Apple M4 Metal GPU stays reserved for MLX VLM!
    private var computeUnitsConfig: MLComputeUnits = .cpuAndNeuralEngine

    public let planner = V3S2IntentPlanner()
    public let recorder = V3RolloutRecorder()

    // Metal GPU-accelerated vision preprocessor + shared Metal CIContext fallback
    private let ciContext = V3MetalJPEGEncoder.makeSharedCIContext()
    private let colorSpace = CGColorSpaceCreateDeviceRGB()
    private let metalVisionPreprocessor = V3MetalVisionPreprocessor()
    private var nativePreviewActiveFlag: Bool = false
    private var webPreviewLeaseUntilTs: TimeInterval = 0.0
    private var bgraScratch = [UInt8](repeating: 0, count: 512 * 288 * 4)
    private var prevCenterGray = [Float](repeating: 0, count: 64 * 36)
    private var hasPrevGray: Bool = false
    private var prevMotionTs: TimeInterval = 0.0
    private var motionEma: Double = 0.0
    private var minimapOdometer = V3MinimapOdometer()
    private var horizonVisualGyro = V3HorizonVisualGyro()
    private let metalLaneSensor = V3MetalLaneCurbSensor()
    private let metalBEVSensor = V3MetalBEVOccupancySensor()
    private let aneSidecarArbiter: ANESidecarArbiter
    private let flashOccSidecar: FlashOccM4Sidecar
    private let sharpDepthSidecar: SharpDepthM4V2Sidecar
    private var sharpDepthV2EnabledFlag: Bool = true
    private var lastBEVRadarPublishTs: TimeInterval = 0
    private var trafficTracker = V3TrafficTracker()

    /// Whether the BEV V3.8a Pure-ANE FlashOcc-M4 sidecar model is loaded and active (`0%` Metal GPU).
    public var isFlashOccSidecarLoaded: Bool {
        flashOccSidecar.isLoaded
    }

    /// Whether `SharpDepthM4_V2` Pure-ANE metric depth sidecar is enabled (`true` by default; seamless V1_SHARP/DAV2 fallback when `false`).
    public var sharpDepthV2Enabled: Bool {
        get { lock.withLock { sharpDepthV2EnabledFlag } }
        set {
            lock.withLock { sharpDepthV2EnabledFlag = newValue }
            if !newValue {
                sharpDepthSidecar.reset()
            }
        }
    }

    /// Whether `SharpDepthM4_V2.mlmodelc` is loaded on Pure-ANE (`0%` Metal GPU).
    public var isSharpDepthV2Loaded: Bool {
        sharpDepthSidecar.isLoaded
    }

    /// Active canonical depth engine tag (`"V2_SHARP"` / `"V1_SHARP"` / `"DAV2"` / `"V31"`).
    public var activeDepthEngineTag: String {
        let (enabled, baseVer) = lock.withLock { (sharpDepthV2EnabledFlag, loadedModelDepthVersionTag) }
        if enabled && sharpDepthSidecar.isLoaded {
            return "V2_SHARP"
        }
        let low = baseVer.lowercased()
        if low.contains("v1_sharp") || low.contains("sharp") { return "V1_SHARP" }
        if low.contains("dav2") { return "DAV2" }
        return "V31"
    }

    public var sharpDepthV2LiveHz: Double {
        guard sharpDepthV2Enabled else { return 0.0 }
        return sharpDepthSidecar.liveHz
    }

    public var sharpDepthV2LatestSnapshot: SharpDepthM4V2Snapshot? {
        guard sharpDepthV2Enabled else { return nil }
        return sharpDepthSidecar.latestSnapshot
    }

    /// Strictly gates Pure-ANE sidecars (`SharpDepthM4_V2` + `FlashOccM4`) on `perceptionRunning` (`false` -> 0 Hz / 0% ANE!).
    public func setPerceptionRunning(_ running: Bool) {
        sharpDepthSidecar.setPerceptionAllowed(running)
        flashOccSidecar.setPerceptionAllowed(running)
    }

    public func setSharpDepthProfilerCallback(_ callback: ((Double) -> Void)?) {
        sharpDepthSidecar.setOnInferenceComplete(callback)
    }

    /// Latest 48x48 25cm Dual-Layer BEV Occupancy grid + shadow summary for `/api/v3/bev25cm` & Dashboard Radar.
    public var latestBEVGridFrame: V3BEV25cmGridFrame {
        metalBEVSensor.currentGridFrame
    }

    /// BEV V3.8g (`#2584`): Live runtime-tunable BEV static confirmation & minimum cluster volume config.
    public func bevConfigDictionary() -> [String: Any] {
        metalBEVSensor.configDictionary()
    }

    @discardableResult
    public func updateBEVConfig(staticConfirmFrames: Int? = nil, minStaticClusterCells: Int? = nil) -> [String: Any] {
        metalBEVSensor.applyConfig(
            staticConfirmFrames: staticConfirmFrames,
            minStaticClusterCells: minStaticClusterCells
        )
    }
    /// Stage-5.6.2: Timestamp of last real 4-arc Mint-Cyan ring / GPS terminus arrival lock (bounds post-arrival unringed `[spray]` tracking to 45s!).
    private var lastRingedDestAtTs: TimeInterval = 0
    /// 25 Hz minimap scan cache (<36ms freshness matches 30fps GTA VI stream while cutting 60Hz redundant minimap scans in half!).
    private var lastMinimapNavSnap: V3MinimapNavSnapshot = .empty
    private var lastMinimapNavTs: TimeInterval = 0
    private var lastMinimapNavCameraUp: Bool = false
    private var lastMinimapNavAllowUnringed: Bool = false
    /// BEV V3.8c: Last committed ±180° rear-GPS U-turn sign (`-1.0`, `+1.0`, or `0.0` when unset) for ±15° Schmitt hysteresis.
    private var lastMinimapUturnSign: Double = 0.0
    /// BEV V3.8e (#2521): Latest FSM-emitted locked target beacon (1.5s TTL) for Native 3D BEV + Web `/bev3d`.
    private var fsmBevTarget: V3BEVLockedTarget = .empty
    private var fsmBevTargetTs: TimeInterval = -999.0
    /// BEV V3.8g (#2575): Latest FSM-emitted planned path ribbon (1.5s TTL) for Native 3D BEV + Web `/bev3d`.
    private var fsmBevPath: V3BEVPlannedPath = .empty
    private var fsmBevPathTs: TimeInterval = -999.0

    /// Records the latest FSM-emitted locked 3D BEV target beacon (`{ fwdM, latM, kind, label }`).
    public func setFSMBevTarget(_ target: V3BEVLockedTarget?, nowTs: TimeInterval = Date().timeIntervalSinceReferenceDate) {
        lock.withLock {
            if let t = target, t.active {
                fsmBevTarget = t
                fsmBevTargetTs = nowTs
            } else if target == nil {
                // Allow brief 1.5s hold across non-publishing sub-ticks; explicit inactive clears immediately.
            } else {
                fsmBevTarget = .empty
                fsmBevTargetTs = -999.0
            }
        }
    }

    /// Records the latest FSM-emitted ego-frame planned path (`[[fwdM, latM], ...]`, max 16 pts).
    public func setFSMBevPath(_ path: V3BEVPlannedPath?, nowTs: TimeInterval = Date().timeIntervalSinceReferenceDate) {
        lock.withLock {
            if let p = path, p.active {
                fsmBevPath = p
                fsmBevPathTs = nowTs
            } else if path == nil {
                // Hold brief 1.5s TTL across non-publishing sub-ticks; explicit empty clears immediately.
            } else {
                fsmBevPath = .empty
                fsmBevPathTs = -999.0
            }
        }
    }

    private func currentEffectiveFSMPlannedPath(nowTs: TimeInterval) -> V3BEVPlannedPath? {
        lock.withLock {
            (fsmBevPath.active && nowTs >= fsmBevPathTs && (nowTs - fsmBevPathTs) <= 1.5) ? fsmBevPath : nil
        }
    }

    /// BEV V3.8u (#2964 P1 #3) + BEV V3.8w (#2989 P0 #1): Returns true when a `"car"` target at signed horizontal position
    /// `targetCxSigned` (`[-1, +1]`) overlaps a towering commercial rig (`isOversizedCommercial && topY <= 0.05 && heightFrac >= 0.42`),
    /// EXCEPT when live door-unlock OCR (`hasDoorUnlockOcr`) proves the close vehicle is stealable OR steep `topDownActive`
    /// views a close SUV/sedan roof (`c.dist < 0.35 && c.area >= 0.15`, `E341 c05` Silver Macan)!
    private static func isCarTargetBlockedByToweringCommercial(
        targetCxSigned: Double,
        trafficCars: [V3CarBlobSnapshot],
        topDownActive: Bool = false,
        hasDoorUnlockOcr: Bool = false
    ) -> Bool {
        guard !hasDoorUnlockOcr, !trafficCars.isEmpty, targetCxSigned.isFinite else { return false }
        for c in trafficCars where c.isOversizedCommercial && c.topY <= 0.05 && c.heightFrac >= 0.42 {
            if topDownActive && c.dist < 0.35 && c.area >= 0.15 {
                continue
            }
            // `c.cx` is in `[-1, +1]`; `c.w` is normalized frame width `[0, 1]` (= half-width in `[-1, +1]` coordinates).
            let halfSpan = max(0.12, c.w) + 0.15
            if abs(targetCxSigned - c.cx) <= halfSpan {
                return true
            }
        }
        return false
    }

    /// Pure deterministic BEV V3.8e / V3.8j / V3.8u / V3.8w target beacon resolver:
    ///   1. Explicit active FSM `bevTarget` (within 1.5s TTL) always wins, EXCEPT stale on-foot `"car"` targets are suppressed
    ///      while `.inVehicle` (`#2647`) AND `"car"` locks overlapping towering commercial rigs (`topY <= 0.05 && heightFrac >= 0.42`,
    ///      exempting live door-unlock OCR & close top-down SUV roofs `#2989`) are vetoed (`#2964`)!
    ///   2. In-vehicle fallback: Pay 'n' Spray `destInMinimap` (`paynspray`) -> active GPS (`waypoint`) -> `.empty` (NEVER fall through to `"car"`!).
    ///   3. On-foot / general fallback: visible `nearestVehicle` (`car`, `w * h >= 0.015` to reject tiny wall vents `#2989`), also vetoed if overlapping a towering commercial rig.
    public static func resolveFallbackLockedTarget(
        fsmTarget: V3BEVLockedTarget?,
        s1State: V3S1State,
        route: V3RouteSnapshot,
        hasGps: Bool,
        minimapNavSteer: Double,
        nearestVehicle: V3DetBox?,
        trafficCars: [V3CarBlobSnapshot] = [],
        topDownActive: Bool = false,
        hasDoorUnlockOcr: Bool = false
    ) -> V3BEVLockedTarget {
        if let t = fsmTarget, t.active {
            if !(s1State == .inVehicle && t.kind == "car") {
                if t.kind == "car" {
                    let targetCxSigned = max(-1.0, min(1.0, t.latM / (max(1.0, t.fwdM) * 0.65)))
                    if isCarTargetBlockedByToweringCommercial(
                        targetCxSigned: targetCxSigned,
                        trafficCars: trafficCars,
                        topDownActive: topDownActive,
                        hasDoorUnlockOcr: hasDoorUnlockOcr
                    ) {
                        return .empty
                    }
                }
                return t
            }
        }
        if s1State == .inVehicle {
            if route.destInMinimap && route.destBearing.isFinite {
                let distN = route.destDistNorm.isFinite ? max(0.08, min(1.0, route.destDistNorm)) : 0.45
                let rangeM = max(4.0, min(26.0, distN * 24.0))
                let ang = max(-1.35, min(1.35, route.destBearing))
                return V3BEVLockedTarget(
                    active: true,
                    fwdM: cos(ang) * rangeM,
                    latM: sin(ang) * rangeM,
                    kind: "paynspray",
                    label: "Pay 'n' Spray"
                )
            }
            if hasGps && minimapNavSteer.isFinite {
                let ang = max(-1.15, min(1.15, minimapNavSteer * 1.15))
                let rangeM = 14.0
                return V3BEVLockedTarget(
                    active: true,
                    fwdM: cos(ang) * rangeM,
                    latM: sin(ang) * rangeM,
                    kind: "waypoint",
                    label: "GPS 路線"
                )
            }
            // BEV V3.8j (#2647): Never fall through to on-foot `nearestVehicle` (`"car"`) while driving!
            return .empty
        }
        if let nv = nearestVehicle, nv.confidence >= 0.35, nv.cx.isFinite, nv.w.isFinite, nv.h.isFinite, (nv.w * nv.h) >= 0.015 {
            let nvCxSigned = max(-1.0, min(1.0, (nv.cx - 0.5) * 2.0))
            if isCarTargetBlockedByToweringCommercial(
                targetCxSigned: nvCxSigned,
                trafficCars: trafficCars,
                topDownActive: topDownActive,
                hasDoorUnlockOcr: hasDoorUnlockOcr
            ) {
                return .empty
            }
            let estRange = max(3.0, min(22.0, 2.2 / max(0.08, nv.w)))
            let latM = max(-10.0, min(10.0, (nv.cx - 0.5) * 2.0 * estRange * 0.65))
            let fwdM = max(2.2, min(24.0, estRange))
            return V3BEVLockedTarget(
                active: true,
                fwdM: fwdM,
                latM: latM,
                kind: "car",
                label: "目標車輛"
            )
        }
        return .empty
    }

    private func currentEffectiveLockedTarget(
        s1: V3S1Perception,
        nowTs: TimeInterval,
        topDownActive: Bool = false,
        hasDoorUnlockOcr: Bool = false
    ) -> V3BEVLockedTarget {
        let freshFsm: V3BEVLockedTarget? = lock.withLock {
            (fsmBevTarget.active && nowTs >= fsmBevTargetTs && (nowTs - fsmBevTargetTs) <= 1.5) ? fsmBevTarget : nil
        }
        return Self.resolveFallbackLockedTarget(
            fsmTarget: freshFsm,
            s1State: s1.state,
            route: s1.route,
            hasGps: s1.hasGpsAux || s1.minimapGpsConf >= 0.35,
            minimapNavSteer: s1.minimapNavSteer,
            nearestVehicle: s1.nearestVehicle,
            trafficCars: s1.traffic.cars,
            topDownActive: topDownActive,
            hasDoorUnlockOcr: hasDoorUnlockOcr
        )
    }

    // Preallocated reusable CoreML Float16 input buffers (eliminates ~1.5 MB/frame heap allocation!)
    private var cachedImgArray: MLMultiArray? = nil
    private var cachedZSeq: MLMultiArray? = nil
    private var cachedAHist: MLMultiArray? = nil
    private var cachedDtSeq: MLMultiArray? = nil
    private var cachedRopeCos: MLMultiArray? = nil
    private var cachedRopeSin: MLMultiArray? = nil
    private var cachedVmArr: MLMultiArray? = nil
    private var cachedIvArr: MLMultiArray? = nil
    private var cachedNhArr: MLMultiArray? = nil
    private var cachedNh4Arr: MLMultiArray? = nil
    private var cachedDnArr: MLMultiArray? = nil
    private var cachedObjMemSlots: MLMultiArray? = nil
    private var cachedObjMemMask: MLMultiArray? = nil
    private var cachedDepthCueArr: MLMultiArray? = nil
    private var cachedNavCond8Arr: MLMultiArray? = nil
    private var cachedAudioFeat8Arr: MLMultiArray? = nil
    // V5.0 Stateful JEPA Vision reusable input buffers (`prev_z_jepa`, `dt_prev`, `prev_valid`)
    private var cachedPrevZJepaArr: MLMultiArray? = nil
    private var cachedDtPrevArr: MLMultiArray? = nil
    private var cachedPrevValidArr: MLMultiArray? = nil
    private var prevZJepaFlat: [Float16]? = nil
    private var prevVisTs: TimeInterval = 0.0
    /// Causal previous-frame 3-sector upper-hood inverse depth p85 `[uL, uC, uR]` for V3.3 `depth_cue [1, 6]`.
    private var prevDepthCueU3: [Double]? = nil
    private var prevDepthCueTs: TimeInterval = 0.0

    /// Exact V3 Continuous-Time RoPE angular frequencies (`models_v3.py` line 168: logspace(0.5 Hz .. 16.0 Hz, 32) * 2π).
    private static let ropeAngFreqs32: [Double] = (0..<32).map { i in
        0.5 * pow(32.0, Double(i) / 31.0) * 2.0 * Double.pi
    }

    // Precomputed L1-cached UInt8 -> Float16 [0,1] LUT for 5x faster BGRA->NCHW FP16 packing!
    private static let u8ToF16LUT: [Float16] = (0..<256).map { Float16(Float($0) / 255.0) }

    // Event-driven H.264 frame deduplication & live FPS meter (no fixed 32ms throttle!)
    private var lastProcessedFrameKey: UInt64 = 0
    private var hasProcessedFrameKey: Bool = false
    private var inferTimestamps: [TimeInterval] = []

    // Background CPU-only preview renderer queue (0% Metal GPU, never blocks hot 60 FPS control tick!)
    private let previewQueue = DispatchQueue(label: "ps5.v3.preview.cpu", qos: .userInteractive)
    public let previewRelay = V3PreviewLayerRelay()
    private var previewInFlight: Bool = false

    // S1 EMA hysteresis state
    private var stateProbsEma = [Double](repeating: 0.0, count: 13)
    private var hasStateEma: Bool = false
    private var currentS1State: V3S1State = .unknown
    private var candidateS1State: V3S1State? = nil
    private var candidateS1Streak: Int = 0
    private var waterSustainedFrames: Int = 0

    // High-rate ring (up to 48 frames / ~0.8s @ 60 FPS) -> resampled at ~66.7ms intervals into 8-slot WorldModel window
    private var ring: [RingEntry] = []
    // BEV V3.6b.1: Dedicated uncontended lock for causal executed DualSense packet (`~0 µs` on 60 Hz packet thread; NEVER nested with `lock`!)
    private let execActLock = NSLock()
    private var lastExecAct16 = [Float](repeating: 0.0, count: 16)
    private var lastExecButtonsMask: UInt32 = 0
    private var lastExternalExecActionTs: TimeInterval = -999.0
    /// BEV V3.8k (`GPU > ML`): Canonical Tier-2 GPU Dynamic Physical Truth stateful refiner.
    private let dynamicTruthRefiner = V3DynamicTruthRefiner()
    private var pendingZPreds: [PendingLatentPred] = []
    private var lastPredictTs: TimeInterval = 0
    private var lastOutput: V3PipelineOutput = .empty

    // Throttled CPU-only live preview images (0% Metal GPU, updated every 3rd inference tick ~10Hz)
    private var depthPreviewImage: CGImage? = nil
    private var semSegPreviewImage: CGImage? = nil
    private var previewTickCounter: Int = 0

    // Pure perception state & compile-safe retired ruleEngine facade (zero 60Hz legacy rule evaluation)
    private var vehicleEngineConfirmedRunning: Bool = false
    private var lastMinimapVisibleFlag: Bool = true
    private var minimalFSMFullSFTakeoverActiveFlag: Bool = false
    /// Single Chain-of-Thought purity switches (exposed via GET /api/v3/status & POST /api/v3/config)
    private var vlmAssistEnabledFlag: Bool = true
    private var vlmMapAndSellOnlyFlag: Bool = true
    /// K1–K5 runtime hard-invariant watchdog (§6.1)
    private var watchdogK1K5 = V3RuntimeWatchdogK1K5()
    /// Pure-CPU 1 Hz Live Expected-Score Sparkline tracker (`V(t) ∈ [0, 100]`, 0% GPU)
    public let liveVitalityTracker = V3LiveVitalityScoreTracker()
    private var liveVitalityActiveTag: String = ""
    private var liveVitalityCallStack: [String] = []
    private var liveVitalityIntentionalHold: Bool = false
    private var liveVitalityHasQTEOrMenuStep: Bool = false
    /// Zero-cost compile-safe retired facade for untouched `NativeLANWebServer.swift` (`/api/v3/rules`).
    public let ruleEngine = V3RetiredRuleEngineFacade()
    private var latentWatchdog = V3LatentWatchdog()
    private var cameraPoseGuard = V3CameraPoseGuard()
    private var objectMemoryPool = V3ObjectMemoryPool32()
    private var pausePlanSteps: [V3PausePlanStep] = []
    private var invertCameraPitchYFlag: Bool = false
    private var lastVLMAssistRequestTs: TimeInterval = 0
    private var vlmAssistTriggerCount: Int = 0
    private var lastMapMarkRequestTs: TimeInterval = 0
    private var sprayShopMarkedUntilTs: TimeInterval = 0
    /// BEV V3.8r (#2916 P1 #2): Last timestamp seeing dry tarmac (`mgRoadAhead >= 0.50`, `mgWaterMax <= 0.05`, `waterFrac < 0.05`, `bevWaterCells == 0`).
    private var lastDryRoadAheadTs: TimeInterval = -999.0

    public init() {
        let arbiter = ANESidecarArbiter(minGapSec: 0.005)
        self.aneSidecarArbiter = arbiter
        self.flashOccSidecar = FlashOccM4Sidecar(minIntervalSec: 0.125, arbiter: arbiter)
        self.sharpDepthSidecar = SharpDepthM4V2Sidecar(minIntervalSec: 0.070, arbiter: arbiter)
    }

    // MARK: - Public Status & Configuration Properties

    public var isLoaded: Bool {
        lock.withLock { visionModel != nil && worldModel != nil }
    }

    public var isLoading: Bool {
        lock.withLock { isLoadingFlag }
    }

    public var loadError: String? {
        lock.withLock { loadErrorMsg }
    }

    public var isV3ModelLoaded: Bool {
        lock.withLock { isV3ModelLoadedFlag }
    }

    public var isVehicleEngineConfirmedRunning: Bool {
        lock.withLock { vehicleEngineConfirmedRunning }
    }

    public func setMinimalFSMFullSFTakeoverActive(_ active: Bool) {
        lock.withLock { minimalFSMFullSFTakeoverActiveFlag = active }
    }

    public var isMinimalFSMFullSFTakeoverActive: Bool {
        lock.withLock { minimalFSMFullSFTakeoverActiveFlag }
    }

    public var modelVersionTag: String {
        lock.withLock { loadedModelVersionTag }
    }

    public var modelDepthVersionTag: String {
        lock.withLock { loadedModelDepthVersionTag }
    }

    public var requestedEnginePreference: WorldModelEngineSelection {
        get { lock.withLock { enginePreference } }
        set { lock.withLock { enginePreference = newValue } }
    }

    public var activeEngine: String {
        lock.withLock { activeEngineTag }
    }

    public var fallbackReason: String? {
        lock.withLock { fallbackReasonMsg }
    }

    public var isV4ModelAvailable: Bool {
        lock.withLock { v4AvailableFlag }
    }

    public var isV4B3ModelAvailable: Bool {
        lock.withLock { v4B3AvailableFlag }
    }

    public var isV5ModelAvailable: Bool {
        lock.withLock { v5AvailableFlag }
    }

    public var latentSpaceId: String {
        lock.withLock { activeLatentSpaceTag }
    }

    public var visExpectsPrevZJepa: Bool {
        lock.withLock { visExpectsPrevZJepaFlag }
    }

    public var capabilities: V3EngineCapabilities {
        lock.withLock { activeCapabilities }
    }

    public var wmExpectsDepthCue: Bool {
        lock.withLock { wmExpectsDepthCueFlag }
    }

    public var wmExpectsAudioFeat8: Bool {
        lock.withLock { wmExpectsAudioFeat8Flag }
    }

    public var wmHasV4Heads: Bool {
        lock.withLock { wmHasV4HeadsFlag }
    }

    public var skillTemperatureScale: Double {
        lock.withLock { tempSkillScale }
    }

    public var statusSummary: String {
        lock.withLock {
            if visionModel != nil && worldModel != nil {
                if let fb = fallbackReasonMsg, !fb.isEmpty {
                    return "ready [\(loadedModelVersionTag) · fallback: \(fb)] (\(intentBank.count) intents)"
                }
                return "ready [\(loadedModelVersionTag)] (\(intentBank.count) intents)"
            }
            if isLoadingFlag { return "loading CoreML (\(enginePreference.shortTag))..." }
            if let err = loadErrorMsg { return "error: \(err)" }
            return "idle"
        }
    }

    public var latestOutput: V3PipelineOutput {
        lock.withLock { lastOutput }
    }

    public var currentGoalText: String {
        planner.currentGoalText
    }

    public var isRecordingRollout: Bool {
        recorder.isRecording
    }

    public var recordedFrameCount: Int {
        recorder.currentFrameCount
    }

    public var currentRunFolderPath: String? {
        recorder.currentRunFolderPath
    }

    public var lastRolloutSummary: V3RolloutSummary? {
        recorder.lastSummary
    }

    /// Throttled CPU-only 144x256 Turbo-colormap Depth preview image (0% Metal GPU, updated every 3rd tick).
    public var latestDepthPreview: CGImage? {
        lock.withLock { depthPreviewImage }
    }

    /// Throttled CPU-only 144x256 8-class SemSeg preview image (0% Metal GPU, updated every 3rd tick).
    public var latestSemSegPreview: CGImage? {
        lock.withLock { semSegPreviewImage }
    }

    /// CoreML compute units used for Vision + WorldModel. Defaults strictly to `.cpuAndNeuralEngine` (0% Metal GPU).
    public var preferredComputeUnits: MLComputeUnits {
        get { lock.withLock { computeUnitsConfig } }
        set { lock.withLock { computeUnitsConfig = newValue } }
    }

    public var computeUnitsLabel: String {
        switch preferredComputeUnits {
        case .cpuAndNeuralEngine: return "cpuAndNeuralEngine"
        case .cpuOnly: return "cpuOnly"
        case .cpuAndGPU: return "cpuAndGPU"
        case .all: return "all"
        @unknown default: return "cpuAndNeuralEngine"
        }
    }

    // MARK: - Model Loading & Session Lifecycle

    public func ensureLoadedAsync(projectDir: String) {
        ruleEngine.attachProjectConfig(projectDir: projectDir)
        let (shouldStart, pref, gen): (Bool, WorldModelEngineSelection, UInt64) = lock.withLock {
            if (visionModel != nil && worldModel != nil && loadedProjectDir == projectDir) || isLoadingFlag {
                return (false, enginePreference, modelSwapGeneration)
            }
            isLoadingFlag = true
            loadErrorMsg = nil
            loadedProjectDir = projectDir
            modelSwapGeneration &+= 1
            return (true, enginePreference, modelSwapGeneration)
        }
        guard shouldStart else { return }

        DispatchQueue.global(qos: .userInitiated).async { [weak self] in
            guard let self else { return }
            do {
                try self.loadModelsInternal(projectDir: projectDir, preference: pref, expectedGeneration: gen)
            } catch {
                self.lock.withLock {
                    if self.modelSwapGeneration == gen {
                        self.isLoadingFlag = false
                        self.loadErrorMsg = error.localizedDescription
                    }
                }
                print("[WorldModelV3Pipeline] ❌ Failed to load CoreML models: \(error.localizedDescription)")
            }
        }
    }

    /// Thread-safe live engine hot-swap (`auto` / `v3` / `v4`). Compiles/loads candidate CoreML bundle off-lock,
    /// reuses frozen `VisionV31_ConvNeXtFemto.mlmodelc` when unchanged, safely falls back to V3.3 if V4 is missing or
    /// fails to compile, and resets temporal latent-surprise queues to prevent cross-model OOD spikes!
    public func switchEngine(
        preference: WorldModelEngineSelection,
        projectDir: String,
        completion: (@Sendable (Bool, String?) -> Void)? = nil
    ) {
        ruleEngine.attachProjectConfig(projectDir: projectDir)
        let gen: UInt64 = lock.withLock {
            enginePreference = preference
            isLoadingFlag = true
            loadErrorMsg = nil
            loadedProjectDir = projectDir
            modelSwapGeneration &+= 1
            return modelSwapGeneration
        }
        DispatchQueue.global(qos: .userInitiated).async { [weak self] in
            guard let self else {
                completion?(false, "pipeline_deallocated")
                return
            }
            do {
                try self.loadModelsInternal(projectDir: projectDir, preference: preference, expectedGeneration: gen)
                completion?(true, self.fallbackReason)
            } catch {
                self.lock.withLock {
                    if self.modelSwapGeneration == gen {
                        self.isLoadingFlag = false
                        self.loadErrorMsg = error.localizedDescription
                    }
                }
                print("[WorldModelV3Pipeline] ❌ Failed engine switch to \(preference.rawValue): \(error.localizedDescription)")
                completion?(false, error.localizedDescription)
            }
        }
    }

    /// Synchronous engine switch for unit tests or CLI verification.
    public func switchEngineSync(preference: WorldModelEngineSelection, projectDir: String) throws {
        ruleEngine.attachProjectConfig(projectDir: projectDir)
        let gen: UInt64 = lock.withLock {
            enginePreference = preference
            isLoadingFlag = true
            loadErrorMsg = nil
            loadedProjectDir = projectDir
            modelSwapGeneration &+= 1
            return modelSwapGeneration
        }
        do {
            try loadModelsInternal(projectDir: projectDir, preference: preference, expectedGeneration: gen)
        } catch {
            lock.withLock {
                if self.modelSwapGeneration == gen {
                    isLoadingFlag = false
                    loadErrorMsg = error.localizedDescription
                }
            }
            throw error
        }
    }

    /// Refreshes disk availability flags (`v4Available`, `v4B3Available`, `v5Available`) without reloading loaded CoreML models.
    @discardableResult
    public func refreshV4Availability(projectDir: String) -> V4ModelAvailability {
        let avail4 = Self.probeV4Availability(projectDir: projectDir)
        let avail5 = Self.probeV5Availability(projectDir: projectDir)
        lock.withLock {
            v4AvailableFlag = avail4.v4Available
            v4B3AvailableFlag = avail4.v4B3Available
            v5AvailableFlag = avail5.v5Available
        }
        return avail4
    }

    /// Synchronous loader for tests or CLI smoke verification.
    public func loadSyncIfNeeded(projectDir: String) throws {
        let already = lock.withLock { visionModel != nil && worldModel != nil && loadedProjectDir == projectDir }
        if already { return }
        let (pref, gen): (WorldModelEngineSelection, UInt64) = lock.withLock {
            isLoadingFlag = true
            loadErrorMsg = nil
            loadedProjectDir = projectDir
            modelSwapGeneration &+= 1
            return (enginePreference, modelSwapGeneration)
        }
        do {
            try loadModelsInternal(projectDir: projectDir, preference: pref, expectedGeneration: gen)
        } catch {
            lock.withLock {
                if self.modelSwapGeneration == gen {
                    isLoadingFlag = false
                    loadErrorMsg = error.localizedDescription
                }
            }
            throw error
        }
    }

    /// Loads optional `engine_manifest.json` from an exported CoreML directory (`coreml_v33/`, `coreml_v40/`, `coreml_v50_jepa/`).
    public static func loadEngineManifest(in directory: URL) -> WorldModelEngineManifest? {
        let manifestURL = directory.appendingPathComponent("engine_manifest.json", isDirectory: false)
        guard let data = try? Data(contentsOf: manifestURL) else { return nil }
        return try? JSONDecoder().decode(WorldModelEngineManifest.self, from: data)
    }

    /// Safety fuse: Vision encoder latent space MUST match WorldModel latent space identically (`vis_v31_64x18x32` vs `jepa_v50_64x18x32`).
    public static func validateLatentSpaceCompatibility(
        visionLatentSpaceId: String,
        worldModelLatentSpaceId: String
    ) -> Bool {
        let v = visionLatentSpaceId.trimmingCharacters(in: .whitespacesAndNewlines)
        let w = worldModelLatentSpaceId.trimmingCharacters(in: .whitespacesAndNewlines)
        return !v.isEmpty && !w.isEmpty && v == w
    }

    /// Probes `world_model/v41_trained/coreml_v41/` (preferred when present & valid) and falls back to
    /// `world_model/v40_trained/coreml_v40/` for V4.x (`B=1` + optional `B=3` MPC) + frozen `VisionV31_ConvNeXtFemto.mlmodelc`.
    public static func probeV4Availability(projectDir: String) -> V4ModelAvailability {
        let fm = FileManager.default
        let projURL = URL(fileURLWithPath: projectDir, isDirectory: true)
        func preferredBase(_ relSubpath: String) -> URL {
            let primary = projURL.appendingPathComponent("world_model/\(relSubpath)", isDirectory: true)
            let legacy = projURL.appendingPathComponent("world_model_v1/\(relSubpath)", isDirectory: true)
            return fm.fileExists(atPath: primary.path) ? primary : legacy
        }
        let v41Base = preferredBase("v41_trained/coreml_v41")
        let v40Base = preferredBase("v40_trained/coreml_v40")
        let v33SharpV1Base = preferredBase("v33_trained/coreml_v33_depth_sharp_v1")
        let v33DepthV2Base = preferredBase("v33_trained/coreml_v33_depth_v2")
        let v33Base = preferredBase("v33_trained/coreml_v33")
        let v31Base = preferredBase("v31_trained/coreml_v31")

        func detectDepthVersion(for visURL: URL?) -> String {
            guard let visURL else { return "v31_baseline" }
            let low = visURL.path.lowercased()
            if low.contains("depth_sharp_v1") || low.contains("v1_sharp") || low.contains("sharp_v1") {
                return "v1_sharp"
            }
            if low.contains("coreml_v33_depth_v2") || low.contains("depth_v2") || low.contains("depthv2") || low.contains("dav2") {
                return "dav2_distilled_v2"
            }
            return "v31_baseline"
        }

        func probeDir(
            _ base: URL,
            defaultB1Names: [String],
            defaultB3Names: [String]
        ) -> V4ModelAvailability {
            let manifest = loadEngineManifest(in: base)
            let b1Candidates: [URL] = {
                var cands: [URL] = []
                if let mName = manifest?.worldModel, !mName.isEmpty {
                    cands.append(base.appendingPathComponent(mName, isDirectory: true))
                }
                for n in defaultB1Names {
                    cands.append(base.appendingPathComponent(n, isDirectory: true))
                }
                return cands
            }()
            let b3Candidates: [URL] = {
                var cands: [URL] = []
                if let mName = manifest?.worldModelB3, !mName.isEmpty {
                    cands.append(base.appendingPathComponent(mName, isDirectory: true))
                }
                for n in defaultB3Names {
                    cands.append(base.appendingPathComponent(n, isDirectory: true))
                }
                return cands
            }()
            let foundB1 = b1Candidates.first(where: { fm.fileExists(atPath: $0.path) })
            let foundB3 = b3Candidates.first(where: { fm.fileExists(atPath: $0.path) })
            let visName = manifest?.visionModel ?? "VisionV31_ConvNeXtFemto.mlmodelc"
            // BEV V3 Pillar #4 + Red-Team R1 P1 #2 (`#3040`): Keep calibrated `coreml_v33_depth_v2/` (`DAV2`, 1.33x) FIRST
            // so `V3TrafficTracker`/`depthCue6` keep exact calibrated disparity AND `sharpDepthV2Enabled == false` falls back
            // 100% unchanged to legacy `DAV2` (`#3037`); fall back to `coreml_v33_depth_sharp_v1/` (`V1_SHARP`) only if `depth_v2` is absent!
            let visCandidates = [
                v33DepthV2Base.appendingPathComponent("VisionV31_ConvNeXtFemto_DepthV2.mlmodelc", isDirectory: true),
                v33DepthV2Base.appendingPathComponent("VisionV31_ConvNeXtFemto.mlmodelc", isDirectory: true),
                v33SharpV1Base.appendingPathComponent("VisionV31_ConvNeXtFemto.mlmodelc", isDirectory: true),
                base.appendingPathComponent(visName, isDirectory: true),
                v40Base.appendingPathComponent(visName, isDirectory: true),
                v33Base.appendingPathComponent("VisionV31_ConvNeXtFemto.mlmodelc", isDirectory: true),
                v31Base.appendingPathComponent("VisionV31_ConvNeXtFemto.mlmodelc", isDirectory: true)
            ]
            let foundVis = visCandidates.first(where: { fm.fileExists(atPath: $0.path) })

            var latentErr: String? = nil
            if let manifest {
                let vSpace = manifest.resolvedVisionLatentSpaceId
                let wSpace = manifest.resolvedWorldModelLatentSpaceId
                if !validateLatentSpaceCompatibility(visionLatentSpaceId: vSpace, worldModelLatentSpaceId: wSpace) {
                    latentErr = "latent_space_mismatch: \(vSpace) != \(wSpace)"
                }
            }
            let hasB1 = (foundB1 != nil)
            let hasB3 = (foundB3 != nil)
            let available = hasB1 && (foundVis != nil) && (latentErr == nil)
            return V4ModelAvailability(
                v4Available: available,
                v4B3Available: hasB3 && (foundVis != nil) && (latentErr == nil),
                visionURL: foundVis,
                worldModelURL: foundB1,
                worldModelB3URL: foundB3,
                manifest: manifest,
                latentSpaceError: latentErr,
                modelDepthVersion: detectDepthVersion(for: foundVis)
            )
        }

        // Prefer V4.1 (`coreml_v41/`) when present on disk; fall back seamlessly to V4.0 (`coreml_v40/`)
        if fm.fileExists(atPath: v41Base.path) {
            let v41Probe = probeDir(
                v41Base,
                defaultB1Names: ["V41WorldModel.mlmodelc", "WorldModelV41_CausalFlow_ActionChunk.mlmodelc"],
                defaultB3Names: ["V41WorldModel_B3.mlmodelc", "WorldModelV41_CausalFlow_ActionChunk_B3.mlmodelc"]
            )
            if v41Probe.v4Available || v41Probe.latentSpaceError != nil {
                return v41Probe
            }
        }
        return probeDir(
            v40Base,
            defaultB1Names: ["WorldModelV40_CausalFlow_ActionChunk.mlmodelc"],
            defaultB3Names: ["WorldModelV40_CausalFlow_ActionChunk_B3.mlmodelc"]
        )
    }

    /// Probes `world_model/v50_trained/coreml_v50_jepa/` (and `coreml_v50/`) for V5.0 JEPA Vision + WorldModel,
    /// enforcing the `latentSpaceId` safety fuse so JEPA latents are NEVER cross-fed into a V3/V4 WorldModel!
    public static func probeV5Availability(projectDir: String) -> V5ModelAvailability {
        let fm = FileManager.default
        let projURL = URL(fileURLWithPath: projectDir, isDirectory: true)
        let candidates = [
            projURL.appendingPathComponent("world_model/v50_trained/coreml_v50_jepa", isDirectory: true),
            projURL.appendingPathComponent("world_model/v50_trained/coreml_v50", isDirectory: true)
        ]
        let base = candidates.first(where: { fm.fileExists(atPath: $0.path) }) ?? candidates[0]
        let manifest = loadEngineManifest(in: base)
        let visSpace = manifest?.resolvedVisionLatentSpaceId ?? "jepa_v50_64x18x32"
        let wmSpace = manifest?.resolvedWorldModelLatentSpaceId ?? "jepa_v50_64x18x32"

        let visName = manifest?.visionModel ?? "VisionV50_JEPADistilled.mlmodelc"
        let visURL = base.appendingPathComponent(visName, isDirectory: true)
        let hasVis = fm.fileExists(atPath: visURL.path)

        var wmURL: URL? = nil
        if let explicitWm = manifest?.worldModel, !explicitWm.isEmpty {
            let cand = base.appendingPathComponent(explicitWm, isDirectory: true)
            if fm.fileExists(atPath: cand.path) { wmURL = cand }
        }
        if wmURL == nil {
            let defaultNames = [
                "WorldModelV50_JEPA.mlmodelc",
                "WorldModelV50_CausalFlow_JEPA.mlmodelc"
            ]
            for n in defaultNames {
                let cand = base.appendingPathComponent(n, isDirectory: true)
                if fm.fileExists(atPath: cand.path) { wmURL = cand; break }
            }
        }
        if wmURL == nil, let entries = try? fm.contentsOfDirectory(atPath: base.path) {
            if let match = entries.sorted().first(where: { $0.hasPrefix("WorldModelV50") && $0.hasSuffix(".mlmodelc") }) {
                wmURL = base.appendingPathComponent(match, isDirectory: true)
            }
        }

        if !validateLatentSpaceCompatibility(visionLatentSpaceId: visSpace, worldModelLatentSpaceId: wmSpace) {
            return V5ModelAvailability(
                v5Available: false,
                visionURL: hasVis ? visURL : nil,
                worldModelURL: wmURL,
                manifest: manifest,
                latentSpaceId: visSpace,
                latentSpaceError: "latent_space_mismatch: \(visSpace) != \(wmSpace)"
            )
        }
        let avail = hasVis && (wmURL != nil)
        return V5ModelAvailability(
            v5Available: avail,
            visionURL: hasVis ? visURL : nil,
            worldModelURL: wmURL,
            manifest: manifest,
            latentSpaceId: visSpace,
            latentSpaceError: nil
        )
    }

    /// Reads optional post-hoc `temp_skill` calibration temperature from `engine_manifest.json` / `v40_manifest.json` / `manifest.json`.
    public static func loadSkillTemperature(near worldModelURL: URL) -> Double {
        let dir = worldModelURL.deletingLastPathComponent()
        if let eng = loadEngineManifest(in: dir) {
            if let t = eng.temperatures?["temp_skill"], t.isFinite {
                return max(0.25, min(10.0, t))
            }
            if let t = eng.calibration?["temp_skill"], t.isFinite {
                return max(0.25, min(10.0, t))
            }
        }
        for name in ["v40_manifest.json", "manifest.json"] {
            let cand = dir.appendingPathComponent(name, isDirectory: false)
            guard let data = try? Data(contentsOf: cand),
                  let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else {
                continue
            }
            if let t = obj["temp_skill"] as? Double, t.isFinite {
                return max(0.25, min(10.0, t))
            }
            if let cal = obj["calibration"] as? [String: Any],
               let t = cal["temp_skill"] as? Double, t.isFinite {
                return max(0.25, min(10.0, t))
            }
            if let temps = obj["temperatures"] as? [String: Any],
               let t = temps["temp_skill"] as? Double, t.isFinite {
                return max(0.25, min(10.0, t))
            }
        }
        return 1.0
    }

    /// Resolves CoreML model directory & filenames by engine preference and priority:
    /// - `v5` / `auto`: V5.0 JEPA (`world_model/v50_trained/coreml_v50_jepa/`, only if Vision+WM present & `latentSpaceId` matches!)
    /// - `v4` / `auto`: V4.0 (`world_model/v40_trained/coreml_v40/WorldModelV40_CausalFlow_ActionChunk.mlmodelc` + shared frozen `VisionV31_ConvNeXtFemto.mlmodelc`)
    /// - Safe fallback (and `v3` pinned): V3.3 -> V3.1 -> V3.0 -> V2.2 legacy.
    public static func resolveModelBundle(
        projectDir: String,
        preference: WorldModelEngineSelection = .auto
    ) -> V3ResolvedModelBundle {
        let fm = FileManager.default
        let projURL = URL(fileURLWithPath: projectDir, isDirectory: true)

        func preferredBase(_ relSubpath: String) -> URL {
            let primary = projURL.appendingPathComponent("world_model/\(relSubpath)", isDirectory: true)
            let legacy = projURL.appendingPathComponent("world_model_v1/\(relSubpath)", isDirectory: true)
            return fm.fileExists(atPath: primary.path) ? primary : legacy
        }

        func resolveIntentBank(in bases: [URL]) -> URL {
            for base in bases {
                let candidate = base.appendingPathComponent("intent_bank_clip512.json", isDirectory: false)
                if fm.fileExists(atPath: candidate.path) {
                    return candidate
                }
            }
            return bases[0].appendingPathComponent("intent_bank_clip512.json", isDirectory: false)
        }

        let v50Base = preferredBase("v50_trained/coreml_v50_jepa")
        let v50AltBase = preferredBase("v50_trained/coreml_v50")
        let v41Base = preferredBase("v41_trained/coreml_v41")
        let v40Base = preferredBase("v40_trained/coreml_v40")
        let v33SharpV1Base = preferredBase("v33_trained/coreml_v33_depth_sharp_v1")
        let v33DepthV2Base = preferredBase("v33_trained/coreml_v33_depth_v2")
        let v33Base = preferredBase("v33_trained/coreml_v33")
        let v31Base = preferredBase("v31_trained/coreml_v31")
        let v30Base = preferredBase("v3_trained/coreml_v3")
        let v22Base = preferredBase("v2_1_trained/coreml_v2_2")

        func resolveOptionalDepthV2Vision(fallback: URL) -> (URL, String) {
            let depthV2Cands = [
                v33DepthV2Base.appendingPathComponent("VisionV31_ConvNeXtFemto_DepthV2.mlmodelc", isDirectory: true),
                v33DepthV2Base.appendingPathComponent("VisionV31_ConvNeXtFemto.mlmodelc", isDirectory: true)
            ]
            if let found = depthV2Cands.first(where: { fm.fileExists(atPath: $0.path) }) {
                return (found, "dav2_distilled_v2")
            }
            let sharpV1Cand = v33SharpV1Base.appendingPathComponent("VisionV31_ConvNeXtFemto.mlmodelc", isDirectory: true)
            if fm.fileExists(atPath: sharpV1Cand.path) {
                return (sharpV1Cand, "v1_sharp")
            }
            return (fallback, "v31_baseline")
        }

        let v5Avail = probeV5Availability(projectDir: projectDir)
        let v4Avail = probeV4Availability(projectDir: projectDir)

        if (preference == .v5 || preference == .auto),
           v5Avail.v5Available,
           let v5Vis = v5Avail.visionURL,
           let v5Wm = v5Avail.worldModelURL {
            let v5Ver = v5Avail.manifest?.modelVersion ?? "V5.0-JEPA-CausalFlow"
            return V3ResolvedModelBundle(
                modelVersion: v5Ver,
                tier: "v5.0",
                isV3Architecture: true,
                visionURL: v5Vis,
                worldModelURL: v5Wm,
                intentBankURL: resolveIntentBank(in: [v50Base, v50AltBase, v40Base, v33Base, v31Base, v30Base, v22Base]),
                requestedEngine: preference,
                activeEngine: "v5",
                fallbackReason: nil,
                v4Available: v4Avail.v4Available,
                v4B3Available: v4Avail.v4B3Available,
                v5Available: true,
                worldModelB3URL: nil,
                latentSpaceId: v5Avail.latentSpaceId
            )
        }

        let v5FallbackWhy: String? = (preference == .v5)
            ? (v5Avail.latentSpaceError ?? "v5_model_not_found")
            : nil

        if preference != .v3, v4Avail.v4Available, let v4Vis = v4Avail.visionURL, let v4Wm = v4Avail.worldModelURL {
            let wmDirName = v4Wm.deletingLastPathComponent().lastPathComponent.lowercased()
            let isV41Bundle = wmDirName.contains("v41") || v4Wm.lastPathComponent.lowercased().contains("v41")
            let v4Ver = v4Avail.manifest?.modelVersion ?? (isV41Bundle ? "V4.1-NavCond-SinglePedal" : "V4.0-CausalFlow-ActionChunk")
            let v4Space = v4Avail.manifest?.latentSpaceId ?? "vis_v31_64x18x32"
            return V3ResolvedModelBundle(
                modelVersion: v4Ver,
                tier: isV41Bundle ? "v4.1" : "v4.0",
                isV3Architecture: true,
                visionURL: v4Vis,
                worldModelURL: v4Wm,
                intentBankURL: resolveIntentBank(in: [v41Base, v40Base, v33Base, v31Base, v30Base, v22Base]),
                requestedEngine: preference,
                activeEngine: "v4",
                fallbackReason: v5FallbackWhy,
                v4Available: true,
                v4B3Available: v4Avail.v4B3Available,
                v5Available: v5Avail.v5Available,
                worldModelB3URL: v4Avail.worldModelB3URL,
                latentSpaceId: v4Space,
                modelDepthVersion: v4Avail.modelDepthVersion
            )
        }

        // If user explicitly requested V5/V4 but bundle is absent or failed latentSpaceId fuse, cleanly fall back to V3.3..V2.2!
        let fallbackWhy: String? = {
            if preference == .v5 { return v5Avail.latentSpaceError ?? "v5_model_not_found" }
            if preference == .v4 { return v4Avail.latentSpaceError ?? "v4_model_not_found" }
            return nil
        }()

        // Priority 1 (V3 tier): V3.3 Flow-Warp + 11D Exogenous PhysRisk (with optional P4 `coreml_v33_depth_v2/` upgrade!)
        let v33VisDefault = v33Base.appendingPathComponent("VisionV31_ConvNeXtFemto.mlmodelc", isDirectory: true)
        let (v33Vis, v33DepthVer) = resolveOptionalDepthV2Vision(fallback: v33VisDefault)
        let v33Wm = v33Base.appendingPathComponent("WorldModelV33_FlowWarp_PhysRisk.mlmodelc", isDirectory: true)
        if fm.fileExists(atPath: v33Vis.path) && fm.fileExists(atPath: v33Wm.path) {
            let v33Space = loadEngineManifest(in: v33Base)?.latentSpaceId ?? "vis_v31_64x18x32"
            return V3ResolvedModelBundle(
                modelVersion: "V3.3-FlowWarp-PhysRisk",
                tier: "v3.3",
                isV3Architecture: true,
                visionURL: v33Vis,
                worldModelURL: v33Wm,
                intentBankURL: resolveIntentBank(in: [v33Base, v31Base, v30Base, v22Base]),
                requestedEngine: preference,
                activeEngine: "v3",
                fallbackReason: fallbackWhy,
                v4Available: v4Avail.v4Available,
                v4B3Available: v4Avail.v4B3Available,
                v5Available: v5Avail.v5Available,
                worldModelB3URL: v4Avail.worldModelB3URL,
                latentSpaceId: v33Space,
                modelDepthVersion: v33DepthVer
            )
        }

        // Priority 2: V3.1 fallback
        let v31Vis = v31Base.appendingPathComponent("VisionV31_ConvNeXtFemto.mlmodelc", isDirectory: true)
        if fm.fileExists(atPath: v31Vis.path) {
            let preferredV31WmNames = [
                "WorldModelV31_EgoMemory_RoPE.mlmodelc",
                "WorldModelV31_FlowWarp.mlmodelc",
                "WorldModelV3_EgoMemory_RoPE.mlmodelc"
            ]
            var v31Wm: URL? = nil
            for name in preferredV31WmNames {
                let cand = v31Base.appendingPathComponent(name, isDirectory: true)
                if fm.fileExists(atPath: cand.path) {
                    v31Wm = cand
                    break
                }
            }
            if v31Wm == nil, let entries = try? fm.contentsOfDirectory(atPath: v31Base.path) {
                if let match = entries.sorted().first(where: { $0.hasPrefix("WorldModelV31") && $0.hasSuffix(".mlmodelc") }) {
                    v31Wm = v31Base.appendingPathComponent(match, isDirectory: true)
                }
            }
            if let v31Wm {
                return V3ResolvedModelBundle(
                    modelVersion: "V3.1-EgoMemory-RoPE",
                    tier: "v3.1",
                    isV3Architecture: true,
                    visionURL: v31Vis,
                    worldModelURL: v31Wm,
                    intentBankURL: resolveIntentBank(in: [v31Base, v30Base, v22Base]),
                    requestedEngine: preference,
                    activeEngine: "v3",
                    fallbackReason: fallbackWhy,
                    v4Available: v4Avail.v4Available,
                    v4B3Available: v4Avail.v4B3Available,
                    v5Available: v5Avail.v5Available,
                    worldModelB3URL: v4Avail.worldModelB3URL,
                    latentSpaceId: "vis_v31_64x18x32"
                )
            }
        }

        // Priority 3: V3.0 fallback (preserved intact)
        let v30Vis = v30Base.appendingPathComponent("VisionV3_ConvNeXtFemto.mlmodelc", isDirectory: true)
        let v30Wm = v30Base.appendingPathComponent("WorldModelV3_EgoMemory_RoPE.mlmodelc", isDirectory: true)
        if fm.fileExists(atPath: v30Vis.path) && fm.fileExists(atPath: v30Wm.path) {
            return V3ResolvedModelBundle(
                modelVersion: "V3-EgoMemory-RoPE",
                tier: "v3.0",
                isV3Architecture: true,
                visionURL: v30Vis,
                worldModelURL: v30Wm,
                intentBankURL: resolveIntentBank(in: [v30Base, v22Base]),
                requestedEngine: preference,
                activeEngine: "v3",
                fallbackReason: fallbackWhy,
                v4Available: v4Avail.v4Available,
                v4B3Available: v4Avail.v4B3Available,
                v5Available: v5Avail.v5Available,
                worldModelB3URL: v4Avail.worldModelB3URL,
                latentSpaceId: "vis_v30_64x18x32"
            )
        }

        // Priority 4: V2.2 legacy fallback (preserved intact)
        let v22Vis = v22Base.appendingPathComponent("VisionV2_2_ConvNeXtFemto.mlmodelc", isDirectory: true)
        let v22Wm = v22Base.appendingPathComponent("WorldModelV2_2_CalibratedConf.mlmodelc", isDirectory: true)
        return V3ResolvedModelBundle(
            modelVersion: "V2.2-Final",
            tier: "v2.2",
            isV3Architecture: false,
            visionURL: v22Vis,
            worldModelURL: v22Wm,
            intentBankURL: resolveIntentBank(in: [v22Base]),
            requestedEngine: preference,
            activeEngine: "v2.2",
            fallbackReason: fallbackWhy,
            v4Available: v4Avail.v4Available,
            v4B3Available: v4Avail.v4B3Available,
            v5Available: v5Avail.v5Available,
            worldModelB3URL: v4Avail.worldModelB3URL,
            latentSpaceId: "vis_v22_64x18x32"
        )
    }

    private func loadModelsInternal(
        projectDir: String,
        preference: WorldModelEngineSelection? = nil,
        expectedGeneration: UInt64? = nil
    ) throws {
        let effectivePref = preference ?? lock.withLock { enginePreference }
        var resolved = Self.resolveModelBundle(projectDir: projectDir, preference: effectivePref)
        var runtimeFallbackReason = resolved.fallbackReason

        let cfg = MLModelConfiguration()
        let (selectedUnits, existingVis, existingVisURL): (MLComputeUnits, MLModel?, URL?) = lock.withLock {
            (computeUnitsConfig, visionModel, loadedVisionURL)
        }
        cfg.computeUnits = selectedUnits

        func compileBundle(_ bundle: V3ResolvedModelBundle) throws -> (MLModel, MLModel) {
            guard Self.validateLatentSpaceCompatibility(
                visionLatentSpaceId: bundle.visionLatentSpaceId,
                worldModelLatentSpaceId: bundle.worldModelLatentSpaceId
            ) else {
                throw NSError(
                    domain: "WorldModelV3Pipeline",
                    code: 409,
                    userInfo: [NSLocalizedDescriptionKey: "latent_space_mismatch: \(bundle.visionLatentSpaceId) != \(bundle.worldModelLatentSpaceId)"]
                )
            }
            let vis: MLModel
            if let existingVis, existingVisURL == bundle.visionURL {
                vis = existingVis
            } else {
                vis = try MLModel(contentsOf: bundle.visionURL, configuration: cfg)
            }
            let wm = try MLModel(contentsOf: bundle.worldModelURL, configuration: cfg)
            return (vis, wm)
        }

        let vis: MLModel
        let wm: MLModel
        do {
            (vis, wm) = try compileBundle(resolved)
        } catch {
            // If V5.0 or V4.0 bundle fails to load/compile, automatically fall back safely to V3.3!
            if resolved.isV5Architecture || resolved.isV4Architecture {
                let v3Bundle = Self.resolveModelBundle(projectDir: projectDir, preference: .v3)
                let failedPrefix = resolved.isV5Architecture ? "v5_load_error" : "v4_load_error"
                runtimeFallbackReason = "\(failedPrefix): \(error.localizedDescription)"
                resolved = V3ResolvedModelBundle(
                    modelVersion: v3Bundle.modelVersion,
                    tier: v3Bundle.tier,
                    isV3Architecture: v3Bundle.isV3Architecture,
                    visionURL: v3Bundle.visionURL,
                    worldModelURL: v3Bundle.worldModelURL,
                    intentBankURL: v3Bundle.intentBankURL,
                    requestedEngine: effectivePref,
                    activeEngine: v3Bundle.activeEngine,
                    fallbackReason: runtimeFallbackReason,
                    v4Available: resolved.v4Available,
                    v4B3Available: resolved.v4B3Available,
                    v5Available: resolved.v5Available,
                    worldModelB3URL: resolved.worldModelB3URL,
                    latentSpaceId: v3Bundle.latentSpaceId,
                    modelDepthVersion: v3Bundle.modelDepthVersion
                )
                (vis, wm) = try compileBundle(resolved)
            } else {
                throw error
            }
        }

        let visInDescs = vis.modelDescription.inputDescriptionsByName
        let visOutDescs = vis.modelDescription.outputDescriptionsByName
        let prevZJepaDesc = visInDescs["prev_z_jepa"]
        let expectsPrevZJepa = (prevZJepaDesc != nil)
        let prevZJepaType = prevZJepaDesc?.multiArrayConstraint?.dataType ?? .float16
        let dtPrevType = visInDescs["dt_prev"]?.multiArrayConstraint?.dataType ?? .float16
        let prevValidType = visInDescs["prev_valid"]?.multiArrayConstraint?.dataType ?? .float16
        let outputsZJepaGlobal = (visOutDescs["z_jepa_global"] != nil)

        let inputDescs = wm.modelDescription.inputDescriptionsByName
        let outputDescs = wm.modelDescription.outputDescriptionsByName
        let depthCueDesc = inputDescs["depth_cue"]
        let expectsDepthCue = (depthCueDesc != nil)
        let depthCueType = depthCueDesc?.multiArrayConstraint?.dataType ?? .float16
        let audioFeat8Desc = inputDescs["audio_feat8"]
        let expectsAudioFeat8 = (audioFeat8Desc != nil)
        let audioFeat8Type = audioFeat8Desc?.multiArrayConstraint?.dataType ?? .float16
        let navCondDesc = inputDescs["nav_cond"]
        let expectsNavCond8 = (navCondDesc != nil)
        let navCondType = navCondDesc?.multiArrayConstraint?.dataType ?? .float16
        let actContLastDim = outputDescs["act_cont"]?.multiArrayConstraint?.shape.last?.intValue ?? 6
        let loadedManifest = Self.loadEngineManifest(in: resolved.worldModelURL.deletingLastPathComponent())
        let usesSingleAxisPedal = (actContLastDim == 5) || (loadedManifest?.capabilities?["singleAxisPedal"] == true)
        let hasActChunk = (outputDescs["act_chunk"] != nil)
        let hasSkillRouter = (outputDescs["skill_logits"] != nil || outputDescs["skill_probs"] != nil)
        let hasNeuralYaw = (outputDescs["flow_yaw_rate"] != nil)
        let hasEgoSpeedHead = (outputDescs["ego_speed"] != nil)
        let hasV4Heads = (hasActChunk || hasSkillRouter || hasNeuralYaw)
        let loadedTempSkill = (resolved.isV4Architecture || resolved.isV5Architecture)
            ? Self.loadSkillTemperature(near: resolved.worldModelURL)
            : 1.0
        let computedCaps = V3EngineCapabilities(
            egoSpeedV33: hasEgoSpeedHead || resolved.tier == "v3.3" || resolved.isV4Architecture || resolved.isV5Architecture,
            actChunk4: hasActChunk,
            skillRouter12: hasSkillRouter,
            neuralFlowYaw: hasNeuralYaw,
            wmSurprise: resolved.isV3Architecture && (outputDescs["z_next_pred"] != nil),
            jepaGlobal: outputsZJepaGlobal,
            audio8: expectsAudioFeat8,
            navCond8: expectsNavCond8,
            singleAxisPedal: usesSingleAxisPedal
        )

        var parsedBank: [String: [Float16]] = [:]
        if let data = try? Data(contentsOf: resolved.intentBankURL),
           let raw = try? JSONSerialization.jsonObject(with: data) as? [String: [Double]] {
            for (k, vec) in raw where vec.count == 512 {
                parsedBank[k] = vec.map { Float16($0) }
            }
        }
        if parsedBank.isEmpty {
            parsedBank["drive_straight"] = [Float16](repeating: 0, count: 512)
        }

        let committed: Bool = lock.withLock {
            if let expectedGeneration, self.modelSwapGeneration != expectedGeneration {
                return false
            }
            let engineChanged = (
                (self.loadedWorldModelURL != nil && self.loadedWorldModelURL != resolved.worldModelURL)
                || (self.loadedVisionURL != nil && self.loadedVisionURL != resolved.visionURL)
            )
            self.visionModel = vis
            self.worldModel = wm
            self.loadedVisionURL = resolved.visionURL
            self.loadedWorldModelURL = resolved.worldModelURL
            self.isV3ModelLoadedFlag = resolved.isV3Architecture
            self.loadedModelVersionTag = resolved.modelVersion
            self.loadedModelDepthVersionTag = resolved.modelDepthVersion
            self.activeEngineTag = resolved.activeEngine
            self.activeLatentSpaceTag = resolved.latentSpaceId
            self.fallbackReasonMsg = runtimeFallbackReason
            self.v4AvailableFlag = resolved.v4Available
            self.v4B3AvailableFlag = resolved.v4B3Available
            self.v5AvailableFlag = resolved.v5Available
            self.wmExpectsDepthCueFlag = expectsDepthCue
            self.wmDepthCueDataType = depthCueType
            self.wmExpectsAudioFeat8Flag = expectsAudioFeat8
            self.wmAudioFeat8DataType = audioFeat8Type
            self.wmExpectsNavCond8Flag = expectsNavCond8
            self.wmNavCond8DataType = navCondType
            self.wmSingleAxisPedalFlag = usesSingleAxisPedal
            self.wmHasV4HeadsFlag = hasV4Heads
            self.visExpectsPrevZJepaFlag = expectsPrevZJepa
            self.visPrevZJepaDataType = prevZJepaType
            self.visDtPrevDataType = dtPrevType
            self.visPrevValidDataType = prevValidType
            self.visOutputsZJepaGlobalFlag = outputsZJepaGlobal
            self.activeCapabilities = computedCaps
            self.tempSkillScale = loadedTempSkill
            self.cachedDepthCueArr = nil
            self.cachedAudioFeat8Arr = nil
            self.cachedNavCond8Arr = nil
            self.cachedPrevZJepaArr = nil
            self.cachedDtPrevArr = nil
            self.cachedPrevValidArr = nil
            self.intentBank = parsedBank
            self.isLoadingFlag = false
            self.loadErrorMsg = nil
            if engineChanged {
                // Atomic reset on ANY engine switch: clears 8-frame ring, surprise queue, and sets V5 JEPA prev_valid = 0.0!
                self.pendingZPreds.removeAll(keepingCapacity: true)
                self.latentWatchdog.reset()
                self.ring.removeAll(keepingCapacity: true)
                self.prevZJepaFlat = nil
                self.prevVisTs = 0.0
            }
            return true
        }
        if committed {
            // BEV V3.8a: Load optional Pure-ANE FP16 FlashOcc-M4 sidecar asynchronously (0% Metal GPU, CI-safe graceful fallback!)
            flashOccSidecar.loadAsyncIfAvailable(projectDir: projectDir)
            // SharpDepthM4_V2 (#3034): Load Pure-ANE FP16 metric depth sidecar asynchronously (0% Metal GPU, CI-safe fallback!)
            sharpDepthSidecar.loadAsyncIfAvailable(projectDir: projectDir)
            let fbTag = runtimeFallbackReason.map { " fallback=\($0)" } ?? ""
            print("[WorldModelV3Pipeline] ✅ Loaded \(resolved.modelVersion) [\(resolved.latentSpaceId)] (\(resolved.visionURL.lastPathComponent) + \(resolved.worldModelURL.lastPathComponent), \(computeUnitsLabel), 0% GPU, depth_cue=\(expectsDepthCue), audio_feat8=\(expectsAudioFeat8), nav_cond=\(expectsNavCond8), singlePedal=\(usesSingleAxisPedal), prev_z_jepa=\(expectsPrevZJepa), v4Heads=\(hasV4Heads), tempSkill=\(loadedTempSkill), \(parsedBank.count) intents)\(fbTag)")
        }
    }

    public func setGoal(_ goalText: String) {
        planner.setGoal(goalText)
    }

    public var isMetalVisionPreprocessActive: Bool {
        metalVisionPreprocessor.isMetalActive
    }

    public func setNativePreviewActive(_ active: Bool) {
        lock.withLock { nativePreviewActiveFlag = active }
    }

    public func touchPreviewDemand(seconds: TimeInterval = 6.0) {
        let until = CFAbsoluteTimeGetCurrent() + max(1.0, min(60.0, seconds))
        lock.withLock {
            if until > webPreviewLeaseUntilTs {
                webPreviewLeaseUntilTs = until
            }
        }
    }

    public func resetSession(preserveIntentStage: Bool = false) {
        planner.reset(preserveStage: preserveIntentStage)
        execActLock.withLock {
            lastExecAct16 = [Float](repeating: 0.0, count: 16)
            lastExecButtonsMask = 0
            lastExternalExecActionTs = -999.0
        }
        dynamicTruthRefiner.reset()
        lock.withLock {
            ring.removeAll(keepingCapacity: true)
            pendingZPreds.removeAll(keepingCapacity: true)
            prevZJepaFlat = nil
            prevVisTs = 0.0
            prevDepthCueU3 = nil
            prevDepthCueTs = 0.0
            hasPrevGray = false
            prevMotionTs = 0.0
            motionEma = 0.0
            minimapOdometer.reset()
            horizonVisualGyro.reset()
            trafficTracker.reset()
            lastRingedDestAtTs = 0
            lastMinimapNavSnap = .empty
            lastMinimapNavTs = 0
            lastMinimapNavCameraUp = false
            lastMinimapNavAllowUnringed = false
            lastMinimapUturnSign = 0.0
            metalLaneSensor.resetCache()
            metalBEVSensor.reset()
            flashOccSidecar.reset()
            sharpDepthSidecar.reset()
            lastBEVRadarPublishTs = 0
            metalVisionPreprocessor.resetCache()
            lastProcessedFrameKey = 0
            hasProcessedFrameKey = false
            inferTimestamps.removeAll(keepingCapacity: true)
            stateProbsEma = [Double](repeating: 0.0, count: 13)
            hasStateEma = false
            currentS1State = .unknown
            lastDryRoadAheadTs = -999.0
            candidateS1State = nil
            candidateS1Streak = 0
            waterSustainedFrames = 0
            vehicleEngineConfirmedRunning = false
            lastMinimapVisibleFlag = true
            ruleEngine.resetSession()
            latentWatchdog.reset()
            cameraPoseGuard.reset()
            objectMemoryPool.reset()
            watchdogK1K5.reset()
            if !preserveIntentStage {
                liveVitalityTracker.reset()
                liveVitalityActiveTag = ""
                liveVitalityCallStack = []
                liveVitalityIntentionalHold = false
                liveVitalityHasQTEOrMenuStep = false
            }
            lastVLMAssistRequestTs = 0
            vlmAssistTriggerCount = 0
            if !preserveIntentStage {
                lastMapMarkRequestTs = 0
            }
            lastPredictTs = 0
            lastOutput = .empty
            depthPreviewImage = nil
            semSegPreviewImage = nil
            previewTickCounter = 0
        }
    }

    public func startRolloutRecording(projectDir: String) throws -> String {
        try recorder.startRecording(projectDir: projectDir, goalText: planner.currentGoalText)
    }

    public func stopRolloutRecording() async -> V3RolloutSummary? {
        await recorder.stopRecording()
    }

    public var ruleLoopBreakerCount: Int { 0 }

    public var lastBrokenRule: String { "" }

    /// Feeds the actual DualSense packet dispatched to the PS5 (`MinimalFSM`, `/api/control`, physical DualSense, manual UI, or neutral idle)
    /// back into `lastExecAct16` via a dedicated uncontended lock (`~0 µs` on the 60 Hz packet thread) so V3.3 `a_hist` & BEV V3.6b odometry stay strictly causal.
    public func recordExecutedAction(
        lx: Int16,
        ly: Int16,
        rx: Int16,
        ry: Int16,
        r2: UInt8,
        l2: UInt8,
        buttons: UInt32,
        nowTs: TimeInterval = Date().timeIntervalSinceReferenceDate
    ) {
        let act16 = Self.packAct16(lx: lx, ly: ly, rx: rx, ry: ry, r2: r2, l2: l2, buttons: buttons)
        execActLock.withLock {
            lastExecAct16 = act16
            lastExecButtonsMask = buttons
            lastExternalExecActionTs = nowTs
        }
    }

    /// Thread-safe snapshot of the most recent causally executed 16-dim DualSense packet `[lx, ly, rx, ry, r2, l2, ...]`.
    public var latestExecutedAction16: [Float] {
        execActLock.withLock { lastExecAct16 }
    }

    /// BEV V3.6b.1: Commits pure-neural `execAct16` into `lastExecAct16` ONLY when the neural policy actually owns PS5 execution —
    /// NEVER during `humanTakeover` (passive preview / `/api/control` / DualSense takeover), NEVER during 100% SF takeover,
    /// and NEVER overriding a fresh 60 Hz hardware packet recorded via `recordExecutedAction(...)` within the last `0.25s`.
    public func commitStepExecutedActionIfOwned(
        execAct16: [Float],
        nowTs: TimeInterval,
        humanTakeover: Bool,
        fullSFTakeover: Bool
    ) {
        guard !humanTakeover && !fullSFTakeover else { return }
        execActLock.withLock {
            let extAge = nowTs - lastExternalExecActionTs
            let hasFreshExternalExec = (extAge >= -0.05 && extAge <= 0.25)
            if !hasFreshExternalExec {
                lastExecAct16 = execAct16
            }
        }
    }

    public struct VLMAssistRequest: Sendable, Equatable {
        public let isMenuAssist: Bool
        public let brokenRule: String
        public let consecutiveBreaks: Int
        public let s1State: V3S1State
        public let activeGoal: String
        public let activeNodeId: String
        public let reasonZh: String
    }

    public func setInvertCameraPitchY(_ invert: Bool) {
        lock.withLock { invertCameraPitchYFlag = invert }
    }

    public var invertCameraPitchY: Bool {
        lock.withLock { invertCameraPitchYFlag }
    }

    public var vlmAssistEnabled: Bool {
        get { lock.withLock { vlmAssistEnabledFlag } }
        set { lock.withLock { vlmAssistEnabledFlag = newValue } }
    }

    public var vlmMapAndSellOnly: Bool {
        get { lock.withLock { vlmMapAndSellOnlyFlag } }
        set { lock.withLock { vlmMapAndSellOnlyFlag = newValue } }
    }

    public var intentStageLockEnabled: Bool {
        get { planner.intentStageLockEnabled }
        set { planner.intentStageLockEnabled = newValue }
    }

    public func updateConfig(
        vlmAssistEnabled: Bool? = nil,
        vlmMapAndSellOnly: Bool? = nil,
        intentStageLockEnabled: Bool? = nil,
        invertCameraPitchY: Bool? = nil,
        sharpDepthV2Enabled: Bool? = nil
    ) {
        lock.withLock {
            if let v = vlmAssistEnabled { vlmAssistEnabledFlag = v }
            if let v = vlmMapAndSellOnly { vlmMapAndSellOnlyFlag = v }
            if let v = invertCameraPitchY { invertCameraPitchYFlag = v }
            if let v = sharpDepthV2Enabled { sharpDepthV2EnabledFlag = v }
        }
        if let v = sharpDepthV2Enabled, !v {
            sharpDepthSidecar.reset()
        }
        if let v = intentStageLockEnabled {
            planner.intentStageLockEnabled = v
        }
    }

    public func configDictionary() -> [String: Any] {
        let (vlmEn, mapSellOnly, invPitch, reqEng, actEng, latSpace, fbReason, v4Avail, v4B3Avail, v5Avail, audIn, navIn, singlePedal, v4Heads, visPrevJepa, caps) = lock.withLock {
            (
                vlmAssistEnabledFlag,
                vlmMapAndSellOnlyFlag,
                invertCameraPitchYFlag,
                enginePreference.rawValue,
                activeEngineTag,
                activeLatentSpaceTag,
                fallbackReasonMsg,
                v4AvailableFlag,
                v4B3AvailableFlag,
                v5AvailableFlag,
                wmExpectsAudioFeat8Flag,
                wmExpectsNavCond8Flag,
                wmSingleAxisPedalFlag,
                wmHasV4HeadsFlag,
                visExpectsPrevZJepaFlag,
                activeCapabilities
            )
        }
        var dict: [String: Any] = [
            "vlmAssistEnabled": vlmEn,
            "vlmMapAndSellOnly": mapSellOnly,
            "intentStageLockEnabled": planner.intentStageLockEnabled,
            "invertCameraPitchY": invPitch,
            "worldModelEngine": reqEng,
            "requestedEngine": reqEng,
            "activeEngine": actEng,
            "latentSpaceId": latSpace,
            "v4Available": v4Avail,
            "v4B3Available": v4B3Avail,
            "v5Available": v5Avail,
            "audioInputEnabled": audIn,
            "navCondInputEnabled": navIn,
            "singleAxisPedalEnabled": singlePedal,
            "hasV4Heads": v4Heads,
            "visExpectsPrevZJepa": visPrevJepa,
            "caps": caps.toDictionary(),
            "sharpDepthV2Enabled": sharpDepthV2Enabled,
            "sharpDepthV2Loaded": sharpDepthSidecar.isLoaded,
            "activeDepthEngine": activeDepthEngineTag
        ]
        if let fbReason, !fbReason.isEmpty {
            dict["fallbackReason"] = fbReason
        } else {
            dict["fallbackReason"] = NSNull()
        }
        return dict
    }

    public var latestWatchdogK1K5: V3RuntimeWatchdogK1K5.Snapshot {
        lock.withLock { watchdogK1K5.latest }
    }

    public var latestLiveVitality: V3LiveVitalitySnapshot {
        liveVitalityTracker.latest
    }

    /// Feeds 60 Hz session + MinimalFSM context into the 1 Hz `V3LiveVitalityScoreTracker` (<0.05 ms CPU, 0% GPU).
    @discardableResult
    public func updateLiveVitalityFromSession(
        nowSec: TimeInterval = Date().timeIntervalSinceReferenceDate,
        output: V3PipelineOutput? = nil,
        activeTag: String,
        activeCallStack: [String],
        isTriLeak: Bool = false,
        isWasted: Bool = false,
        isBustedOCR: Bool = false,
        isIntentionalBrakeOrMenu: Bool = false,
        hasActiveQTEOrMenuStep: Bool = false
    ) -> V3LiveVitalitySnapshot {
        let out: V3PipelineOutput = lock.withLock {
            liveVitalityActiveTag = activeTag
            liveVitalityCallStack = activeCallStack
            liveVitalityIntentionalHold = isIntentionalBrakeOrMenu
            liveVitalityHasQTEOrMenuStep = hasActiveQTEOrMenuStep
            return output ?? lastOutput
        }
        guard out.valid else {
            return liveVitalityTracker.latest
        }
        let s1 = out.s1
        let gpsDetected = s1.hasGpsAux || s1.minimapGpsConf >= 0.35
        let isWanted = s1.isWanted || s1.activeStates.contains("is_wanted")
        let isLowHP = s1.isLowHP || s1.activeStates.contains("is_low_hp")
        let isInWater = out.dynamicTruth.physInWater
        let isBusted = isBustedOCR
            || s1.state == .busted
            || s1.activeStates.contains("is_busted")
            || (s1.stateProbs13.count > 8 && s1.stateProbs13[8] >= 0.50)
        let qteStep = hasActiveQTEOrMenuStep || (s1.qte != .none)
        let resolvedTag = activeTag.isEmpty ? out.fsmOverride : activeTag
        let input = V3VitalityTelemetryInput(
            s1State: s1.state,
            motion: s1.motionEma,
            rawNeuralRiskProb: out.s0.rawNeuralRiskProb,
            uC: s1.upperHoodClearanceCenter,
            gpsDetected: gpsDetected,
            activeTag: resolvedTag,
            activeCallStack: activeCallStack,
            isWanted: isWanted,
            isLowHP: isLowHP,
            isInWater: isInWater,
            isBusted: isBusted,
            isWasted: isWasted,
            isTriLeak: isTriLeak,
            isIntentionalBrakeOrMenu: isIntentionalBrakeOrMenu,
            isUnintendedPauseMenu: (s1.state == .menu && !isIntentionalBrakeOrMenu),
            hasActiveQTEOrMenuStep: qteStep
        )
        return liveVitalityTracker.tick(nowSec: nowSec, input: input)
    }

    /// Applies Pause-to-Plan generated steps to S2 planner and aligns immediately with current S1 state.
    public func applyPausePlan(goalText: String, steps: [V3PausePlanStep], nowTs: TimeInterval = Date().timeIntervalSinceReferenceDate) {
        let curS1 = lock.withLock { () -> V3S1Perception in
            pausePlanSteps = steps
            return lastOutput.s1
        }
        planner.applyPausePlan(goalText: goalText, steps: steps, currentS1: curS1, nowTs: nowTs)
    }

    public func currentPausePlanSteps() -> [V3PausePlanStep] {
        lock.withLock { pausePlanSteps }
    }

    /// Exposes 32-Slot Egocentric Object Memory target query (Item 4) to S2 / FSM / UI.
    public func queryObjectMemoryTarget(classId: Int, nowTs: TimeInterval = Date().timeIntervalSinceReferenceDate) -> V3ObjectMemoryPool32.QueryResult? {
        lock.withLock { objectMemoryPool.queryTarget(classId: classId, nowTs: nowTs) }
    }

    /// Event-driven VLM escalation check (0% GPU during normal play!):
    /// Strictly gated by Single Chain-of-Thought purity switches:
    /// - If `vlmAssistEnabled == false`: ALWAYS returns `nil` (100% VLM disconnected).
    /// - If `vlmMapAndSellOnly == true` (default): wakes ONLY inside `sell_car_menu` (or `mark_paynspray_map`),
    ///   guaranteeing ZERO VLM interference during everyday driving/on-foot/QTE!
    public func consumeVLMAssistRequest(
        nowTs: TimeInterval,
        cooldownSec: Double = 6.5
    ) -> VLMAssistRequest? {
        lock.withLock {
            guard vlmAssistEnabledFlag else { return nil }
            guard lastOutput.valid, !lastOutput.humanTakeover else { return nil }
            let nodeId = lastOutput.s2.activeNode.id
            if vlmMapAndSellOnlyFlag {
                guard nodeId == "sell_car_menu" || nodeId == "mark_paynspray_map" else {
                    return nil
                }
            }
            let menuNeed = lastOutput.needsVLMMenuAssist
            // Only wake VLM on frozen stall if minimap is gone (photo mode / sub-menu) OR truly dead-frozen (motion < 0.35)!
            let frozenStall = !vlmMapAndSellOnlyFlag
                && lastOutput.v3.badInputStall
                && lastOutput.v3.zDelta < 0.010
                && lastOutput.s1.motionEma < 0.35
                && !lastMinimapVisibleFlag
            let effectiveCooldown = (menuNeed || frozenStall) ? 4.5 : cooldownSec
            guard (nowTs - lastVLMAssistRequestTs) >= effectiveCooldown else { return nil }

            let consecBreaks = 0
            let latentBadLoop = vlmMapAndSellOnlyFlag ? false : lastOutput.v3.badLoop
            guard menuNeed || frozenStall || latentBadLoop else { return nil }

            let broken = frozenStall ? "FROZEN_STALL_CHECK_MENU" : (latentBadLoop ? "LATENT_CYCLE_LOOP" : "MENU_ASSIST")
            lastVLMAssistRequestTs = nowTs
            vlmAssistTriggerCount += 1
            let reasonZh = menuNeed
                ? (nodeId == "sell_car_menu"
                    ? "抵達噴漆店賣車選單 (HARNESS_SELL_CAR_MENU)"
                    : "選單停滯 >3.5s (needsVLMMenuAssist)")
                : (frozenStall
                    ? "畫面完全凍結停滯 (STALL+zDelta≈0)，喚醒 VLM 確認是否卡在選單/攝影工坊"
                    : (latentBadLoop
                        ? "15s 潛空間鬼打牆迴圈 (BAD_LOOP)"
                        : "規則防卡死連續觸發 \(consecBreaks) 次 (\(broken))"))
            return VLMAssistRequest(
                isMenuAssist: menuNeed || frozenStall,
                brokenRule: broken,
                consecutiveBreaks: consecBreaks,
                s1State: lastOutput.s1.state,
                activeGoal: lastOutput.s2.goalText,
                activeNodeId: nodeId,
                reasonZh: reasonZh
            )
        }
    }

    /// Fires when the `steal_and_sell_car` harness is inside `mark_paynspray_map` and needs VLM Map Search to mark Pay 'n' Spray.
    public func consumeMapMarkSprayShopRequest(nowTs: TimeInterval, cooldownSec: Double = 25.0) -> Bool {
        lock.withLock {
            guard vlmAssistEnabledFlag else { return false }
            guard lastOutput.valid, !lastOutput.humanTakeover else { return false }
            guard lastOutput.s2.activeNode.id == "mark_paynspray_map" else { return false }
            guard nowTs >= sprayShopMarkedUntilTs else { return false }
            guard (nowTs - lastMapMarkRequestTs) >= cooldownSec else { return false }
            lastMapMarkRequestTs = nowTs
            return true
        }
    }

    /// Called by `NativeChiakiSession` after VLM Map Search marks Pay 'n' Spray so the harness advances smoothly to driving.
    public func notifySprayShopMarked(nowTs: TimeInterval) {
        lock.withLock {
            sprayShopMarkedUntilTs = nowTs + 180.0
            lastMapMarkRequestTs = nowTs
        }
        planner.advanceToNode(id: "drive_to_paynspray", reason: "已標記噴漆店 → 進入開車赴噴漆店", nowTs: nowTs)
    }

    /// Called when Pay 'n' Spray rejects the current vehicle ("沒有興趣" / personal car): exits car & restarts `steal_and_sell_car`.
    public func notifyUnsellableVehicle(nowTs: TimeInterval) {
        lock.withLock {
            sprayShopMarkedUntilTs = 0
        }
        planner.setGoal("steal_and_sell_car")
    }

    public func isSprayShopMarked(nowTs: TimeInterval) -> Bool {
        lock.withLock { nowTs < sprayShopMarkedUntilTs }
    }

    /// True rolling 1-second V2.2 inference FPS (tracks real H.264-locked execution rate up to 60 FPS!).
    public var liveInferenceFPS: Double {
        let nowTs = Date().timeIntervalSinceReferenceDate
        return lock.withLock {
            let cutoff = nowTs - 1.0
            if let firstKeep = inferTimestamps.firstIndex(where: { $0 >= cutoff }), firstKeep > 0 {
                inferTimestamps.removeFirst(firstKeep)
            } else if let last = inferTimestamps.last, last < cutoff {
                inferTimestamps.removeAll(keepingCapacity: true)
            }
            return Double(inferTimestamps.count)
        }
    }

    /// Compact JSON-serializable status dictionary ready for `GET /api/v3/status`.
    public func statusDictionary() -> [String: Any] {
        let out = latestOutput
        let plan = out.valid ? out.s2 : planner.snapshot()
        let (vlmTrigCnt, cfgTuple, engTuple, jepaTuple, wdK1K5): (
            Int,
            (Bool, Bool, Bool),
            (String, String, String?, Bool, Bool, Bool, Bool),
            (String, Bool, Bool, V3EngineCapabilities),
            V3RuntimeWatchdogK1K5.Snapshot
        ) = lock.withLock {
            (
                vlmAssistTriggerCount,
                (vlmAssistEnabledFlag, vlmMapAndSellOnlyFlag, invertCameraPitchYFlag),
                (
                    enginePreference.rawValue,
                    activeEngineTag,
                    fallbackReasonMsg,
                    v4AvailableFlag,
                    v4B3AvailableFlag,
                    wmExpectsAudioFeat8Flag,
                    wmHasV4HeadsFlag
                ),
                (
                    activeLatentSpaceTag,
                    v5AvailableFlag,
                    visExpectsPrevZJepaFlag,
                    activeCapabilities
                ),
                watchdogK1K5.latest
            )
        }
        let stageAudit = planner.stageAuditSnapshot()
        let stageLockOn = planner.intentStageLockEnabled
        let sharpSnapNow = sharpDepthV2LatestSnapshot
        let sharpHzNow = sharpDepthV2LiveHz
        var dict: [String: Any] = [
            "ready": isLoaded,
            "isLoading": isLoading,
            "appBuildVersion": AppBuildInfo.versionTag,
            "appBuildTimestamp": AppBuildInfo.buildTimestamp,
            "appBuildBadge": AppBuildInfo.badgeText,
            "modelVersion": modelVersionTag,
            "modelDepthVersion": modelDepthVersionTag,
            "sharpDepthV2Enabled": sharpDepthV2Enabled,
            "sharpDepthV2Loaded": sharpDepthSidecar.isLoaded,
            "activeDepthEngine": activeDepthEngineTag,
            "sharpDepthV2Ms": ((sharpSnapNow?.latencyMs ?? out.bev25cm.sharpDepthV2Ms) * 1000.0).rounded() / 1000.0,
            "sharpDepthV2Hz": (sharpHzNow * 100.0).rounded() / 100.0,
            "sharpDepthV2ValidRatio": ((sharpSnapNow?.validRatio ?? out.bev25cm.sharpDepthV2ValidRatio) * 1000.0).rounded() / 1000.0,
            "sharpDepthV2ConfThresh": (Double(sharpSnapNow?.appliedConfThresh ?? Float(out.bev25cm.sharpDepthV2ConfThresh)) * 1000.0).rounded() / 1000.0,
            "isV3": isV3ModelLoaded,
            "worldModelEngine": engTuple.0,
            "requestedEngine": engTuple.0,
            "activeEngine": engTuple.1,
            "latentSpaceId": jepaTuple.0,
            "fallbackReason": engTuple.2 ?? NSNull(),
            "v4Available": engTuple.3,
            "v4B3Available": engTuple.4,
            "v5Available": jepaTuple.1,
            "audioInputEnabled": engTuple.5,
            "hasV4Heads": engTuple.6,
            "visExpectsPrevZJepa": jepaTuple.2,
            "caps": jepaTuple.3.toDictionary(),
            "status": statusSummary,
            "computeUnits": computeUnitsLabel,
            "vlmAssistEnabled": cfgTuple.0,
            "vlmMapAndSellOnly": cfgTuple.1,
            "intentStageLockEnabled": stageLockOn,
            "config": [
                "vlmAssistEnabled": cfgTuple.0,
                "vlmMapAndSellOnly": cfgTuple.1,
                "intentStageLockEnabled": stageLockOn,
                "invertCameraPitchY": cfgTuple.2,
                "worldModelEngine": engTuple.0,
                "requestedEngine": engTuple.0,
                "activeEngine": engTuple.1,
                "latentSpaceId": jepaTuple.0,
                "v4Available": engTuple.3,
                "v4B3Available": engTuple.4,
                "v5Available": jepaTuple.1,
                "caps": jepaTuple.3.toDictionary()
            ],
            "stageRegressionCount": stageAudit.regressionCount,
            "stageTransitions": stageAudit.transitions.map { $0.toDictionary() },
            "watchdogK1K5": wdK1K5.toDictionary(),
            "goal": plan.goalText,
            "preset": plan.presetKey,
            "activeIntentNode": plan.activeNode.id,
            "activeIntentTitleZh": plan.activeNode.titleZh,
            "activeIntentIndex": plan.activeIndex,
            "intentChain": plan.chain.map { ["id": $0.id, "titleZh": $0.titleZh, "bankKey": $0.intentBankKey] },
            "intentProgress": plan.lastProgress.rawValue,
            "s1State": out.s1.state.rawValue,
            "s1StateZh": out.s1.state.displayNameZh,
            "s1ActiveStates": out.s1.activeStates,
            "s1QTE": out.s1.qte.rawValue,
            "depthClearanceLCR": [out.s1.depthClearanceLeft, out.s1.depthClearanceCenter, out.s1.depthClearanceRight],
            "upperHoodLCR": [out.s1.upperHoodClearanceLeft, out.s1.upperHoodClearanceCenter, out.s1.upperHoodClearanceRight],
            "minimapNav": out.s1.minimapNav.toDictionary(depthClearanceLCR: [out.s1.depthClearanceLeft, out.s1.depthClearanceCenter, out.s1.depthClearanceRight]),
            "corridorDepth9": out.s1.corridorDepth9.map { $0.isFinite ? ($0 * 1000.0).rounded() / 1000.0 : 0.85 },
            "lowerWingDepthLR": out.s1.lowerWingDepthLR.map { $0.isFinite ? ($0 * 1000.0).rounded() / 1000.0 : 0.85 },
            "corridorRoad9": out.s1.corridorRoad9.map { $0.isFinite ? ($0 * 1000.0).rounded() / 1000.0 : 0.5 },
            "poleProx9": out.s1.poleProx9.map { $0.isFinite ? ($0 * 1000.0).rounded() / 1000.0 : 0.0 },
            "pillarCenterProx": out.s1.pillarCenterProx.isFinite ? (out.s1.pillarCenterProx * 1000.0).rounded() / 1000.0 : 0.0,
            "minimapNavSteer": out.s1.minimapNavSteer.isFinite ? (out.s1.minimapNavSteer * 1000.0).rounded() / 1000.0 : 0.0,
            "minimapNearSteer": out.s1.minimapNav.minimapNearSteer.isFinite ? (out.s1.minimapNav.minimapNearSteer * 1000.0).rounded() / 1000.0 : 0.0,
            "minimapFarSteer": out.s1.minimapNav.minimapFarSteer.isFinite ? (out.s1.minimapNav.minimapFarSteer * 1000.0).rounded() / 1000.0 : 0.0,
            "minimapTurnAhead": out.s1.minimapNav.minimapTurnAhead.isFinite ? (out.s1.minimapNav.minimapTurnAhead * 1000.0).rounded() / 1000.0 : 0.0,
            "minimapGpsConf": out.s1.minimapGpsConf.isFinite ? (out.s1.minimapGpsConf * 1000.0).rounded() / 1000.0 : 0.0,
            "gpsDetected": out.s1.hasGpsAux || out.s1.minimapGpsConf >= 0.35,
            "gpsBehindVehicle": out.s1.minimapNav.gpsBehindVehicle,
            "gpsUturnNeeded": out.s1.minimapNav.gpsUturnNeeded,
            "navSteerAux": out.s1.navSteerAux.isFinite ? (out.s1.navSteerAux * 1000.0).rounded() / 1000.0 : 0.0,
            "rawFrameDiff": out.s1.rawFrameDiff,
            "minimapDiff": out.s1.minimapDiff.isFinite ? (out.s1.minimapDiff * 1000.0).rounded() / 1000.0 : 0.0,
            "lane": out.s1.lane.toDictionary(),
            "traffic": out.s1.traffic.toDictionary(),
            "route": out.s1.route.toDictionary(),
            "minimapGeo": out.s1.minimapGeo.toDictionary(),
            "bev25cm": out.bev25cm.toDictionary(),
            "dynamicTruth": out.dynamicTruth.toDictionary(),
            "vehicleFrameDepth": out.s1.vehicleFrameDepth.toDictionary(),
            "arrowDetected": out.s1.vehicleFrameDepth.arrowDetected,
            "arrowHeadingDeg": (out.s1.vehicleFrameDepth.arrowHeadingDeg * 10.0).rounded() / 10.0,
            "arrowConfidence": (out.s1.vehicleFrameDepth.arrowConfidence * 1000.0).rounded() / 1000.0,
            "arrowFacingCamera": out.s1.vehicleFrameDepth.arrowFacingCamera,
            "cameraFriendlyForward": out.s1.vehicleFrameDepth.cameraFriendlyForward,
            "carHeadingDepthValid": out.s1.vehicleFrameDepth.carHeadingDepthValid,
            "carHeadingDepthTrust": (out.s1.vehicleFrameDepth.carHeadingDepthTrust * 1000.0).rounded() / 1000.0,
            "carNoseNormX": (out.s1.vehicleFrameDepth.carNoseNormX * 1000.0).rounded() / 1000.0,
            "carDepth9": out.s1.vehicleFrameDepth.carDepth9.map { ($0 * 1000.0).rounded() / 1000.0 },
            "carRoad9": out.s1.vehicleFrameDepth.carRoad9.map { ($0 * 1000.0).rounded() / 1000.0 },
            "carPoleProx9": out.s1.vehicleFrameDepth.carPoleProx9.map { ($0 * 1000.0).rounded() / 1000.0 },
            "carBinVisible9": out.s1.vehicleFrameDepth.carBinVisible9,
            "carClearanceLCR": out.s1.vehicleFrameDepth.carClearanceLCR.map { ($0 * 1000.0).rounded() / 1000.0 },
            "carUpperClearC": (out.s1.vehicleFrameDepth.carUpperClearC * 1000.0).rounded() / 1000.0,
            "carPillarCenterProx": (out.s1.vehicleFrameDepth.carPillarCenterProx * 1000.0).rounded() / 1000.0,
            "roadCenterX": out.s1.roadCenterX,
            "roadFrac": out.s1.roadFrac,
            "vehFrac": out.s1.vehFrac,
            "lowerCenterVehFrac": out.s1.lowerCenterVehFrac,
            "waterFrac": out.s1.waterFrac,
            "bottomRightPromptBrightFrac": out.s1.bottomRightPromptBrightFrac,
            "motionEma": out.s1.motionEma,
            "actCont": [
                "lx": out.lx, "ly": out.ly, "rx": out.rx, "ry": out.ry,
                "r2": out.r2, "l2": out.l2, "buttons": out.buttons, "activeKeys": out.activeKeys
            ],
            "riskProbCal": out.s0.riskProbCal.isFinite ? out.s0.riskProbCal : 0.0,
            "rawNeuralRiskProb": out.s0.rawNeuralRiskProb.isFinite ? out.s0.rawNeuralRiskProb : 0.0,
            "egoSpeed": out.s0.egoSpeed.isFinite ? out.s0.egoSpeed : 0.0,
            "closingRateC": out.s0.closingRateC.isFinite ? out.s0.closingRateC : 0.0,
            "depthCue6": out.s0.depthCue6.count == 6 ? out.s0.depthCue6.map { $0.isFinite ? $0 : 0.0 } : [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            "flowMagMean": out.s0.flowMagMean.isFinite ? out.s0.flowMagMean : 0.0,
            "flowYawRate": out.s0.flowYawRate.isFinite ? out.s0.flowYawRate : 0.0,
            "flowFoeX": out.s0.flowFoeX.isFinite ? out.s0.flowFoeX : 0.0,
            "flowDiv": out.s0.flowDiv.isFinite ? out.s0.flowDiv : 0.0,
            "neuralFlowYawRate": out.s0.neuralFlowYawRate.isFinite ? out.s0.neuralFlowYawRate : 0.0,
            "stageDoneProb": out.s0.stageDoneProb.isFinite ? out.s0.stageDoneProb : 0.0,
            "actChunk": out.s0.actChunk,
            "skillProbs": out.s0.skillProbs,
            "skillNames12": V3S0PolicyOutput.skillNames12,
            "topSkillIdx": out.s0.topSkillIdx,
            "topSkillName": out.s0.topSkillName,
            "topSkillProb": out.s0.topSkillProb.isFinite ? out.s0.topSkillProb : 0.0,
            "stuckProb": out.s0.stuckProb.isFinite ? out.s0.stuckProb : 0.0,
            "actConf": out.s0.actConf.isFinite ? out.s0.actConf : 0.0,
            "rawActConf": out.s0.rawActConf.isFinite ? out.s0.rawActConf : 0.0,
            "oodConf": out.s0.oodConf.isFinite ? out.s0.oodConf : 1.0,
            "latentRmse": out.s0.latentRmse.isFinite ? out.s0.latentRmse : 0.0,
            "wmSurprise": out.s0.wmSurprise.isFinite ? out.s0.wmSurprise : 0.0,
            "zSurprise": out.v3.zSurprise.isFinite ? Double(out.v3.zSurprise) : 0.0,
            "highSurpriseOOD": out.v3.highSurpriseOOD,
            "aneMs": out.totalAneMs.isFinite ? out.totalAneMs : 0.0,
            "visionMs": out.s1.visionMs.isFinite ? out.s1.visionMs : 0.0,
            "preprocessGpuMs": out.s1.preprocessGpuMs.isFinite ? out.s1.preprocessGpuMs : 0.0,
            "laneGpuMs": out.s1.lane.gpuMs.isFinite ? out.s1.lane.gpuMs : 0.0,
            "metalVisionPreprocessActive": metalVisionPreprocessor.isMetalActive,
            "wmMs": out.s0.wmMs.isFinite ? out.s0.wmMs : 0.0,
            "liveInferenceFPS": liveInferenceFPS,
            "fsmOverride": out.fsmOverride,
            "safetyBrakeActive": out.safetyBrakeActive,
            "lowConfCaution": (out.fullSFTakeoverActive || isMinimalFSMFullSFTakeoverActive) ? false : out.lowConfCaution,
            "fullSFTakeover": (out.fullSFTakeoverActive || isMinimalFSMFullSFTakeoverActive),
            "shadowLowConfDiagnostic": (out.s0.actConf < 0.78 || out.s0.oodConf < 0.55 || out.v3.highSurpriseOOD),
            "needsVLMMenuAssist": out.needsVLMMenuAssist,
            "humanTakeover": out.humanTakeover,
            "rewardProxy": out.rewardProxy,
            "explanationZh": out.explanationZh,
            "ruleLoopBreakerCount": 0,
            "consecutiveBreakCount": 0,
            "lastBrokenRule": "",
            "mutedRules": [:] as [String: Double],
            "vlmAssistTriggerCount": vlmTrigCnt,
            "ruleLoopBreaker": [
                "enabled": false,
                "retiredToMinimalFSM": true,
                "active": false,
                "count": 0,
                "consecutiveCount": 0,
                "lastBrokenRule": "",
                "mutedRules": [:] as [String: Double]
            ],
            "recording": isRecordingRollout,
            "recordedFrames": recordedFrameCount,
            "currentRunPath": currentRunFolderPath ?? "",
            "v3Telemetry": [
                "frameId": out.v3.frameId,
                "dtSec": out.v3.dtSec,
                "zDelta": out.v3.zDelta,
                "zSurprise": out.v3.zSurprise,
                "badInputStall": out.v3.badInputStall,
                "highSurpriseOOD": out.v3.highSurpriseOOD,
                "badLoop": out.v3.badLoop,
                "cameraSpinLoop": out.v3.cameraSpinLoop,
                "isTopDown45": out.v3.isTopDown45,
                "camPitchEst": out.v3.camPitchEst,
                "skyTopFrac": out.v3.skyTopFrac,
                "depthVertRatio": out.v3.depthVertRatio,
                "watchdog": out.v3.watchdogBadgeText,
                "pausePlanStepIndex": out.v3.pausePlanStepIndex,
                "pausePlanStepCount": out.v3.pausePlanStepCount,
                "pausePlanStepLabel": out.v3.pausePlanStepLabel,
                "objMemActiveCount": out.v3.objMemActiveCount,
                "objMemTargetBearingDeg": out.v3.objMemTargetBearingDeg as Any,
                "v3MemHitProb": out.s0.memHitProb,
                "v3MemTargetBearing": out.s0.memTargetBearing,
                "v3StageDoneProb": out.s0.stageDoneProb,
                "v3CamPoseRaw": out.s0.camPose,
                "egoSpeed": out.s0.egoSpeed,
                "closingRateC": out.s0.closingRateC,
                "depthCue6": out.s0.depthCue6,
                "flowMagMean": out.s0.flowMagMean,
                "flowYawRate": out.s0.flowYawRate,
                "flowFoeX": out.s0.flowFoeX,
                "flowDiv": out.s0.flowDiv,
                "neuralFlowYawRate": out.s0.neuralFlowYawRate,
                "wmSurprise": out.s0.wmSurprise,
                "actChunk": out.s0.actChunk,
                "skillProbs": out.s0.skillProbs,
                "topSkillName": out.s0.topSkillName,
                "topSkillProb": out.s0.topSkillProb,
                "wmExpectsDepthCue": wmExpectsDepthCue,
                "wmExpectsAudioFeat8": wmExpectsAudioFeat8
            ],
            "ruleAudit": [
                "firedRules": out.ruleAudit.firedRules,
                "shadowRules": out.ruleAudit.shadowRules,
                "actionSource": out.ruleAudit.actionSource
            ],
            "ruleEngine": ruleEngine.statusDictionary()
        ]
        if let err = loadError {
            dict["error"] = err
        }
        if let hfsm = out.hfsm {
            dict["hfsm"] = hfsm.toDictionary()
            dict["hfsmPhase"] = hfsm.phase
            dict["hfsmCode"] = hfsm.code
            dict["hfsmLabel"] = hfsm.label
        }
        if let last = lastRolloutSummary {
            dict["lastRunPath"] = last.folderPath
            dict["lastVideoPath"] = last.videoPath
            dict["lastJsonlPath"] = last.jsonlPath
            dict["lastFrameCount"] = last.frameCount
        }
        for (k, v) in liveVitalityTracker.latest.toStatusFields() {
            dict[k] = v
        }
        return dict
    }

    // MARK: - Main Step Entry Point (Event-Driven 1:1 on New H.264 Frames up to 60 FPS!)

    public func step(
        pixelBuffer: CVPixelBuffer,
        nowTs: TimeInterval = Date().timeIntervalSinceReferenceDate,
        navHint: Double? = nil,
        humanTakeover: Bool = false,
        projectDir: String,
        ruleHints: V3RuleHints = .empty,
        frameId: UInt64? = nil,
        audioSnapshot: V3AudioSnapshot = .empty
    ) -> V3PipelineOutput {
        ensureLoadedAsync(projectDir: projectDir)

        // Strictly deduplicate by NEW H.264 frame (`frameId` or `CVPixelBuffer` identity) — ZERO artificial 32ms/24ms cap!
        let frameKey = frameId ?? UInt64(bitPattern: Int64(ObjectIdentifier(pixelBuffer).hashValue))
        let cachedCheck: (MLModel?, MLModel?, V3PipelineOutput?) = lock.withLock {
            if lastOutput.valid && hasProcessedFrameKey && frameKey == lastProcessedFrameKey {
                return (nil, nil, lastOutput)
            }
            return (visionModel, worldModel, nil)
        }
        if let cached = cachedCheck.2 {
            return cached
        }
        guard let vis = cachedCheck.0, let wm = cachedCheck.1 else {
            return .empty
        }

        let tStart = CFAbsoluteTimeGetCurrent()

        // 1. Preprocess CVPixelBuffer -> 288x512 RGB FP16 [1,3,288,512] + dt-normalized Motion EMA + Bottom-Right HUD Prompt Frac + Raw Frame Diff + Minimap Odometer (Metal GPU fast path!)
        guard let (imgArray, isDup, curMotionEma, brPromptFrac, rawFrameDiffNow, minimapDiffNow, horizonYawNow, preprocessGpuMsNow) = buildVisionInput(pixelBuffer: pixelBuffer, nowTs: nowTs) else {
            return .empty
        }

        // 2. Run S1 Vision (Stateless V3/V4 ConvNeXtFemto OR Stateful V5.0 JEPA with dynamic `prev_z_jepa`) on M4 ANE
        let tVis0 = CFAbsoluteTimeGetCurrent()
        let visFeatures = buildVisionFeatureDictionary(
            imgArray: imgArray,
            nowTs: nowTs,
            rawFrameDiff: rawFrameDiffNow
        )
        guard let visIn = try? MLDictionaryFeatureProvider(dictionary: visFeatures),
              let visOut = try? vis.prediction(from: visIn),
              let zArr = (visOut.featureValue(for: "z_jepa")?.multiArrayValue ?? visOut.featureValue(for: "z_wm")?.multiArrayValue) else {
            return .empty
        }
        let visionMs = (CFAbsoluteTimeGetCurrent() - tVis0) * 1000.0
        let zVec = Self.readFloat16Array3D(zArr, d0: Self.zCh, d1: Self.zH, d2: Self.zW)
        guard zVec.count == Self.zCount else { return .empty }
        recordVisionLatentForJEPA(zVec: zVec, nowTs: nowTs)

        let prePlanSnap = planner.snapshot()
        let isDrivingGoalHint = (
            prePlanSnap.presetKey == "drive_cruise"
            || prePlanSnap.activeNode.id == "drive_cruise"
            || prePlanSnap.activeNode.id == "drive_to_paynspray"
            || prePlanSnap.activeNode.id == "explore_next"
            || prePlanSnap.activeNode.intentBankKey.hasPrefix("drive_")
            || prePlanSnap.activeNode.intentBankKey.hasPrefix("cruise_")
        )

        let allowPostArrivalUnringed: Bool = lock.withLock {
            lastRingedDestAtTs > 0 && (nowTs - lastRingedDestAtTs) <= 45.0
        }
        // Stage-5.6.6: When on-foot / swimming / non-vehicle, PS5 Left Stick (lx, ly) is 100% camera-relative
        // (minimap rotates with camera so camera-forward = minimap UP 0°), so scan minimapGeo in camera-up frame!
        let preGeoCameraUp: Bool = {
            let logits = Self.readFloat16Array1D(visOut.featureValue(for: "game_state_logits")?.multiArrayValue, count: 13)
            if logits.count >= 6 {
                let pVeh = Self.sigmoid(logits[3])
                let pFoot = Self.sigmoid(logits[4])
                let pWater = Self.sigmoid(logits[5])
                return !(pVeh >= 0.50 && pVeh > pFoot && pVeh > pWater)
            }
            return latestOutput.s1.state != .inVehicle
        }()
        let cachedMinimap: V3MinimapNavSnapshot? = lock.withLock {
            if lastMinimapNavTs > 0
                && (nowTs - lastMinimapNavTs) >= 0.0
                && (nowTs - lastMinimapNavTs) < 0.036
                && lastMinimapNavCameraUp == preGeoCameraUp
                && lastMinimapNavAllowUnringed == allowPostArrivalUnringed
                && rawFrameDiffNow < 12.0 {
                return lastMinimapNavSnap
            }
            return nil
        }
        let minimapNav: V3MinimapNavSnapshot
        if let cached = cachedMinimap {
            minimapNav = cached
        } else {
            let prevUturnSign: Double = lock.withLock { lastMinimapUturnSign }
            let fresh = Self.scanMinimapNavigation(
                pixelBuffer,
                allowPostArrivalUnringedPayNSpray: allowPostArrivalUnringed,
                minimapGeoCameraUp: preGeoCameraUp,
                prevUturnSign: prevUturnSign
            )
            minimapNav = fresh
            lock.withLock {
                lastMinimapNavSnap = fresh
                lastMinimapNavTs = nowTs
                lastMinimapNavCameraUp = preGeoCameraUp
                lastMinimapNavAllowUnringed = allowPostArrivalUnringed
                lastMinimapUturnSign = fresh.gpsUturnNeeded ? (fresh.correctedNavSteer < 0.0 ? -1.0 : 1.0) : 0.0
            }
        }
        if minimapNav.route.destInMinimap && !minimapNav.destFromPostArrivalUnringed {
            lock.withLock { lastRingedDestAtTs = nowTs }
        }
        let minimapNavSteer = Self.resolveMinimapNavSteer(minimapNav)
        let minimapGpsConf = minimapNav.gpsConf

        let s1 = parseS1Perception(
            visOut: visOut,
            pixelBuffer: pixelBuffer,
            motionEma: curMotionEma,
            rawFrameDiff: rawFrameDiffNow,
            minimapDiff: minimapDiffNow,
            isDup: isDup,
            visionMs: visionMs,
            preprocessGpuMs: preprocessGpuMsNow,
            bottomRightPromptBrightFrac: brPromptFrac,
            minimapNavSteer: minimapNavSteer,
            minimapGpsConf: minimapGpsConf,
            minimapNav: minimapNav,
            nowTs: nowTs,
            isDrivingGoalHint: isDrivingGoalHint,
            ruleHints: ruleHints
        )
        maybeUpdateCPUPreviews(visOut: visOut)

        // 3. Update S2 Intent Chain Planner from S1 state + Harness rule hints
        let s2 = planner.update(s1: s1, nowTs: nowTs, ruleHints: ruleHints)
        let effectiveNavHint = max(-1.0, min(1.0, navHint ?? ruleHints.navSteer ?? (s1.hasGpsAux ? s1.navSteerAux : (s1.hasRoad ? s1.roadCenterX * 0.65 : 0.0))))

        // 3b. Pure-CPU (<0.10ms, 0% GPU) Latent Watchdog, Camera Geometry & 32-Slot Ego Object Memory
        let depthArrNow = visOut.featureValue(for: "depth")?.multiArrayValue
        let semArrNow = visOut.featureValue(for: "sem_logits")?.multiArrayValue
        let camGeom = V3CameraPoseGuard.analyzeGeometry(depthArr: depthArrNow, semArr: semArrNow)
        let snapExecAct3b = execActLock.withLock { lastExecAct16 }
        let (v3Snap, _, camSpinRateNow, s2TargetClsNow): (V3TelemetrySnapshot, Double, Double, Int?) = lock.withLock {
            let dtReal = lastPredictTs > 0 ? max(0.004, min(0.50, nowTs - lastPredictTs)) : 0.016
            let prevLx = Double(snapExecAct3b[0])
            let prevLy = Double(snapExecAct3b[1])
            let prevRx = Double(snapExecAct3b[2])
            let prevR2 = Double(snapExecAct3b[4])

            let wd = latentWatchdog.update(
                zFlat: zVec,
                nowTs: nowTs,
                dtSec: dtReal,
                commandedLx: prevLx,
                commandedLy: prevLy,
                commandedR2: prevR2,
                motionEma: s1.motionEma,
                s1State: s1.state
            )
            let pose = cameraPoseGuard.update(
                geometry: camGeom,
                executedRxNorm: prevRx,
                zDelta: wd.zDelta,
                motionEma: s1.motionEma,
                badLoop: wd.badLoop,
                minimapVisible: ruleHints.minimapVisible,
                s1State: s1.state,
                invertPitchY: invertCameraPitchYFlag,
                nowTs: nowTs,
                dtSec: dtReal
            )

            // Resolve active S2 target class (0 = vehicle default for find_car / approach_car / steal_and_sell_car)
            let activePauseStep: V3PausePlanStep? = (s2.activeIndex >= 0 && s2.activeIndex < pausePlanSteps.count)
                ? pausePlanSteps[s2.activeIndex]
                : nil
            let s2TargetCls: Int? = activePauseStep?.targetClassIndex
                ?? ((s2.activeNode.id == "find_car" || s2.activeNode.id == "approach_car" || s2.activeNode.id == "enter_and_hotwire") ? 0 : nil)

            objectMemoryPool.stepYawAndExpire(rxNorm: prevRx, dtSec: dtReal, nowTs: nowTs)
            objectMemoryPool.ingestIfDue(
                detections: s1.detections.filter { !$0.isEgo },
                depthArr: depthArrNow,
                zFlat: zVec,
                camPitchEst: pose.camPitchEst,
                s2TargetClassIndex: s2TargetCls,
                nowTs: nowTs
            )
            let memQuery = objectMemoryPool.queryTarget(classId: s2TargetCls ?? 0, nowTs: nowTs)
            let stepCount = pausePlanSteps.isEmpty ? s2.chain.count : pausePlanSteps.count
            let stepLabel = activePauseStep?.label ?? s2.activeNode.titleZh
            let snap = V3TelemetrySnapshot(
                frameId: frameKey,
                dtSec: dtReal,
                zDelta: wd.zDelta,
                zSurprise: wd.zSurprise,
                badInputStall: wd.badInputStall,
                highSurpriseOOD: wd.highSurpriseOOD,
                badLoop: wd.badLoop,
                cameraSpinLoop: pose.cameraSpinLoop,
                isTopDown45: pose.isTopDown45,
                camPitchEst: pose.camPitchEst,
                skyTopFrac: pose.skyTopFrac,
                depthVertRatio: pose.depthVertRatio,
                horizonScore: pose.horizonScore,
                pitchCorrecting: pose.pitchCorrecting,
                pausePlanStepIndex: s2.activeIndex,
                pausePlanStepCount: stepCount,
                pausePlanStepLabel: stepLabel,
                objMemActiveCount: objectMemoryPool.activeCount,
                objMemTargetBearingDeg: memQuery?.bearingDeg,
                objMemTargetDistNorm: memQuery?.distNorm,
                objMemTargetAgeSec: memQuery?.ageSec
            )
            return (snap, pose.pitchLiftRY, Double(pose.camSpinRate), s2TargetCls)
        }

        // Read VisionV3 cam_pose [1,3] for telemetry only (Red-Team audit: do NOT trust for top-down RY override!)
        let visionCamPose3: [Double] = {
            guard let cpArr = visOut.featureValue(for: "cam_pose")?.multiArrayValue else { return [0.0, 0.4, 0.0] }
            let raw = Self.readFloat16Array1D(cpArr, count: 3)
            return [max(-1.0, min(1.0, raw[0])), max(0.0, min(1.0, raw[1])), Self.sigmoid(raw[2])]
        }()

        let availableKeys: Set<String> = lock.withLock { Set(intentBank.keys) }
        let intentBankKey = planner.resolveIntentBankKey(
            plan: s2,
            s1: s1,
            navHint: effectiveNavHint,
            availableKeys: availableKeys
        )

        // 4. Compute OOD Confidence matching exact `dt_next = 0.066s` prediction horizon even at 60 FPS!
        let (latentRmse, oodConf): (Double, Double) = lock.withLock {
            // Find the pending prediction whose `targetTs` is closest to `nowTs` (pruning expired ones)
            var bestIdx: Int? = nil
            var bestErr = Double.greatestFiniteMagnitude
            for (idx, item) in pendingZPreds.enumerated() {
                let err = abs(nowTs - item.targetTs)
                if err < bestErr {
                    bestErr = err
                    bestIdx = idx
                }
            }
            guard let bIdx = bestIdx, bestErr <= 0.080, pendingZPreds[bIdx].zPred.count == Self.zCount else {
                return (0.0, 1.0)
            }
            let pred = pendingZPreds[bIdx].zPred
            // Drop predictions older than matched horizon
            if bIdx > 0 { pendingZPreds.removeFirst(bIdx) }
            var sqSum: Double = 0.0
            pred.withUnsafeBufferPointer { pBuf in
                zVec.withUnsafeBufferPointer { zBuf in
                    guard let p = pBuf.baseAddress, let z = zBuf.baseAddress else { return }
                    var i = 0
                    while i < Self.zCount {
                        let d = Double(p[i]) - Double(z[i])
                        sqSum += d * d
                        i &+= 2
                    }
                }
            }
            let rmse = sqrt(sqSum / Double(Self.zCount / 2))
            let conf = exp(-2.5 * rmse)
            return (rmse, max(0.0, min(1.0, conf)))
        }

        // 5. Run S0 WorldModel (V3.3 FlowWarp+PhysRisk / V3.1 / V3.0 / V2.2) with 0.5s-horizon resampled 8-frame causal ring!
        let depthCue6 = computeAndAdvanceDepthCue6(depthArr: depthArrNow, nowTs: nowTs)
        let tWm0 = CFAbsoluteTimeGetCurrent()
        let v3CamPitchNorm = max(-1.0, min(1.0, Double(v3Snap.camPitchEst) / 45.0))
        let v3LoopAlert = (abs(camSpinRateNow) > 0.65 || v3Snap.cameraSpinLoop || v3Snap.badLoop)
        let (wmInputs, validFrames) = buildWorldModelInputs(
            zVec: zVec,
            isDup: isDup,
            nowTs: nowTs,
            intentBankKey: intentBankKey,
            navHint: effectiveNavHint,
            camPitchNorm: v3CamPitchNorm,
            camSpinRate: camSpinRateNow,
            loopAlert: v3LoopAlert,
            s2TargetClassIndex: s2TargetClsNow,
            depthCue6: depthCue6,
            audioSnapshot: audioSnapshot,
            minimapNav: minimapNav
        )
        guard let wmInputs,
              let wmProv = try? MLDictionaryFeatureProvider(dictionary: wmInputs),
              let wmOut = try? wm.prediction(from: wmProv) else {
            return .empty
        }
        let wmMs = (CFAbsoluteTimeGetCurrent() - tWm0) * 1000.0

        let isStationaryNow = (minimapDiffNow < 0.35 && curMotionEma < 0.45 && rawFrameDiffNow < 0.35)
        let s0 = parseS0Output(
            wmOut: wmOut,
            oodConf: oodConf,
            latentRmse: latentRmse,
            intentBankKey: intentBankKey,
            validFrames: validFrames,
            wmMs: wmMs,
            camPose: visionCamPose3,
            depthCue6: depthCue6,
            horizonYawRate: horizonYawNow,
            isStationaryScene: isStationaryNow
        )

        // Queue z_next_pred targeting `nowTs + 0.066s` for temporally exact OOD check at up to 60 FPS!
        if let zNextArr = wmOut.featureValue(for: "z_next_pred")?.multiArrayValue {
            let nextPred = Self.readFloat16Array3D(zNextArr, d0: Self.zCh, d1: Self.zH, d2: Self.zW)
            if nextPred.count == Self.zCount {
                lock.withLock {
                    latentWatchdog.recordNextPrediction(zNextPredFlat: nextPred, nowTs: nowTs)
                    pendingZPreds.append(PendingLatentPred(targetTs: nowTs + 0.066, zPred: nextPred))
                    if pendingZPreds.count > 10 {
                        pendingZPreds.removeFirst(pendingZPreds.count - 10)
                    }
                }
            }
        }

        // 5b. BEV V3.2 Apple M4 Metal GPU 25cm 48x48x8 Local 3D Occupancy Voxels + Curved-Arc TTC + L5 Contact (STRICTLY SHADOW / ADVISORY ONLY!)
        let (snapExecActBEVForDT, prevButtonsMaskBEV) = execActLock.withLock { (lastExecAct16, lastExecButtonsMask) }
        let prevEngineConfirmedForBEV = dynamicTruthRefiner.currentTruth.physEngineActive
        let bev25cmSnap: V3BEV25cmSnapshot = {
            if s1.state == .menu || s1.state == .map || s1.state == .loading || s1.state == .cutscene {
                return metalBEVSensor.currentGridFrame.snapshot
            }
            let prevLxN = Double(snapExecActBEVForDT[0])
            let prevLyN = Double(snapExecActBEVForDT[1])
            let prevRxN = Double(snapExecActBEVForDT[2])
            let prevRyN = Double(snapExecActBEVForDT[3])
            let prevR2N = Double(snapExecActBEVForDT[4])
            let prevL2N = Double(snapExecActBEVForDT[5])
            let (depthVerNow, activeTagNow): (String, String) = lock.withLock {
                (loadedModelDepthVersionTag, liveVitalityActiveTag)
            }
            let gpsTarget = abs(s1.minimapNavSteer) > 0.05
                ? s1.minimapNavSteer
                : (s1.route.destInMinimap ? s1.route.destBearing : 0.0)
            let minimapVisNow = ruleHints.minimapVisible || minimapNav.arrowDetected || s1.hasGpsAux || s1.minimapGpsConf >= 0.35
            let isWantedNow = s1.isWanted || s1.activeStates.contains("is_wanted")
            let hasWaterGeoNow = ((max(s1.minimapGeo.waterAhead, max(s1.minimapGeo.waterLeft, s1.minimapGeo.waterRight)) >= 0.25 && s1.minimapGeo.landConf < 0.80) || s1.waterFrac >= 0.08)
            let latestFlashOverlay = flashOccSidecar.latestOverlay
            let sharpEnabledNow = sharpDepthV2Enabled
            let latestSharpSnap = sharpEnabledNow ? sharpDepthSidecar.latestFreshSnapshot(nowTs: nowTs) : nil
            let sharpHzNow = sharpEnabledNow ? sharpDepthSidecar.liveHz : 0.0
            let activeDepthEngNow = activeDepthEngineTag
            let canopyHoldInVeh = dynamicTruthRefiner.currentTruth.physSeatedInCar && (latestSharpSnap?.validRatio ?? 1.0) < 0.25
            let bevInVehicleNow = (s1.state == .inVehicle) || canopyHoldInVeh
            let snap = metalBEVSensor.update(
                depthArr: depthArrNow,
                semArr: semArrNow,
                detHmArr: visOut.featureValue(for: "det_hm_logits")?.multiArrayValue,
                detWhArr: visOut.featureValue(for: "det_wh")?.multiArrayValue,
                camPitchNorm: visionCamPose3[0],
                egoSpeed: s0.egoSpeed,
                flowMagMean: s0.flowMagMean,
                flowYawRate: s0.flowYawRate,
                flowDiv: s0.flowDiv,
                r2Norm: prevR2N,
                l2Norm: prevL2N,
                gpsTarget: gpsTarget,
                dtSec: v3Snap.dtSec,
                nowTs: nowTs,
                pixelBuffer: pixelBuffer,
                minimapVisible: minimapVisNow,
                arrowHeadingDeg: minimapNav.arrowHeadingDeg,
                arrowDetected: minimapNav.arrowDetected,
                modelDepthVersion: depthVerNow,
                isWanted: isWantedNow,
                hasMinimapWaterHint: hasWaterGeoNow,
                destInMinimap: s1.route.destInMinimap,
                destDistNorm: s1.route.destDistNorm,
                destBearing: s1.route.destBearing,
                lxNorm: prevLxN,
                crashImpact: audioSnapshot.crashImpact,
                isStuckRev: activeTagNow.contains("ego_stuck_rev"),
                lyNorm: prevLyN,
                rxNorm: prevRxN,
                ryNorm: prevRyN,
                camPitchEstDeg: Double(v3Snap.camPitchEst),
                topdownProb: visionCamPose3[2],
                isOnFoot: (s1.state == .onFoot || s1.state == .inCombat) && !canopyHoldInVeh,
                flashOccOverlay: latestFlashOverlay,
                minimapDiff: minimapVisNow ? minimapDiffNow : nil,
                engineRpm: audioSnapshot.active ? audioSnapshot.engineRpm : nil,
                engineRunning: bevInVehicleNow ? prevEngineConfirmedForBEV : nil,
                inVehicle: bevInVehicleNow,
                lockedTarget: currentEffectiveLockedTarget(
                    s1: s1,
                    nowTs: nowTs,
                    topDownActive: metalBEVSensor.currentGridFrame.snapshot.topDownActive,
                    hasDoorUnlockOcr: ruleHints.isKeyClonerDoorMenu || ruleHints.isLockedDoorPrompt
                ),
                fsmPlannedPath: currentEffectiveFSMPlannedPath(nowTs: nowTs),
                sharpDepthSnapshot: latestSharpSnap,
                sharpDepthHz: sharpHzNow,
                activeDepthEngine: activeDepthEngNow
            )
            // BEV V3.8a/V3.8e/V3.8x: Non-blocking Pure-ANE sidecars (`FlashOccM4` ~8 Hz + `SharpDepthM4_V2` ~14 Hz) staggered via `aneSidecarArbiter` (0% overlap + 5ms gap, 0% GPU!)
            let bevPoseNow = metalBEVSensor.currentEgoWorldPose
            flashOccSidecar.submitIfDue(
                rgbArray512x288: imgArray,
                cumulativeYawDeg: snap.cumulativeYawDeg,
                egoSpeedMps: snap.egoSpeedMps,
                egoWorldX: bevPoseNow.x,
                egoWorldY: bevPoseNow.y,
                nowTs: nowTs,
                isOnFoot: snap.isOnFootMode
            )
            if sharpEnabledNow {
                sharpDepthSidecar.submitIfDue(rgbArray512x288: imgArray, nowTs: nowTs)
            }
            let has3DSub = previewRelay.hasBEV3DSubscriber
            let has2DSub = previewRelay.hasBEVSubscriber
            if has3DSub || has2DSub {
                let gridFrame = metalBEVSensor.currentGridFrame
                if has3DSub {
                    // BEV V3.7 P0: Deliver EVERY 3D Voxel frame immediately (0 ms throttle, coalesced latest-frame on main)!
                    previewRelay.publishBEVGridFrame(gridFrame)
                }
                if has2DSub {
                    let shouldPub2D: Bool = lock.withLock {
                        if nowTs - lastBEVRadarPublishTs >= 0.05 {
                            lastBEVRadarPublishTs = nowTs
                            return true
                        }
                        return false
                    }
                    if shouldPub2D,
                       let img = V3MetalBEVOccupancySensor.renderRadarCGImage(frame: gridFrame, pixelSize: 256) {
                        previewRelay.publishBEV(img)
                    }
                }
            }
            return snap
        }()

        // 5c. BEV V3.8k (`ML → 提供狀態 → GPU 修飾 → CPU 決定`): Compute canonical Tier-2 GPU `V3DynamicTruth`!
        let minimapVisForDT = ruleHints.minimapVisible || minimapNav.arrowDetected || s1.hasGpsAux || s1.minimapGpsConf >= 0.35
        let nearVehAreaForDT = s1.nearestVehicle.map { $0.w * $0.h } ?? 0.0
        let dynTruthNow = dynamicTruthRefiner.update(V3DynamicTruthRefiner.Input(
            dtSec: v3Snap.dtSec,
            s1State: s1.state,
            probsOnFoot: s1.stateProbs13.count > 4 ? s1.stateProbs13[4] : 0.0,
            minimapVisible: minimapVisForDT,
            minimapDiff: minimapDiffNow,
            motionEma: s1.motionEma,
            mlEgoSpeed: s0.egoSpeed,
            flowMagMean: s0.flowMagMean,
            flowYawRate: s0.flowYawRate,
            flowDiv: s0.flowDiv,
            r2Norm: Double(snapExecActBEVForDT[4]),
            l2Norm: Double(snapExecActBEVForDT[5]),
            lxNorm: Double(snapExecActBEVForDT[0]),
            lyNorm: Double(snapExecActBEVForDT[1]),
            rxNorm: Double(snapExecActBEVForDT[2]),
            r3Pressed: (prevButtonsMaskBEV & UInt32(CB_BTN_R3)) != 0,
            protagonistStandingVisible: s1.protagonistStandingVisible,
            isOnFootNpcPrompt: ruleHints.isOnFootNpcPrompt,
            isWaterSwimOcr: ruleHints.isWaterSwimPrompt,
            isPauseOrMapMenuOcr: ruleHints.isPauseOrMapMenuPrompt || ruleHints.cvIsPausedMenu || ruleHints.isMapSearchRunning,
            lowerCenterVehFrac: s1.lowerCenterVehFrac,
            nearestVehArea: nearVehAreaForDT,
            waterFrac: s1.waterFrac,
            skyFrac: s1.skyFrac,
            depthClearanceCenter: s1.depthClearanceCenter,
            corridorDepthCenter: s1.corridorDepth9.count > 4 ? s1.corridorDepth9[4] : s1.depthClearanceCenter,
            rawCamPitchEstDeg: Double(v3Snap.camPitchEst),
            bevPitchDeg: bev25cmSnap.pitchDeg,
            bevVHorPx: bev25cmSnap.vHorPx,
            bevEgoSpeedMps: bev25cmSnap.egoSpeedMps,
            bevEgoMaskActiveCells: bev25cmSnap.egoMaskActiveCells,
            bevL5ContactLocked: bev25cmSnap.l5ContactLocked,
            bevBestArcSteer: bev25cmSnap.bestArcSteer,
            bevBestFwdClearM: bev25cmSnap.bestFwdClearM,
            bevBestRevDir: bev25cmSnap.bestRevDir,
            audioActive: audioSnapshot.active,
            audioEngineRpm: audioSnapshot.engineRpm,
            egoCarVisible: s1.traffic.egoCarVisible,
            egoCarCoverage: s1.traffic.egoCarCoverage,
            minimapGeoWaterMax: max(s1.minimapGeo.waterAhead, max(s1.minimapGeo.waterLeft, s1.minimapGeo.waterRight)),
            minimapGeoRoadAhead: s1.minimapGeo.roadAhead,
            minimapGeoLandConf: s1.minimapGeo.landConf,
            bevWaterCells: bev25cmSnap.waterCells,
            minimapGeoWaterAhead: s1.minimapGeo.waterAhead,
            minimapGeoWaterLeft: s1.minimapGeo.waterLeft,
            minimapGeoWaterRight: s1.minimapGeo.waterRight,
            isSeatedVehicleOcr: ruleHints.isPassengerSeatPrompt,
            isDoorExteriorPrompt: ruleHints.isLockedDoorPrompt || ruleHints.isKeyClonerDoorMenu || ruleHints.isHoodOrTrunkPrompt,
            isTrianglePressed: (prevButtonsMaskBEV & UInt32(CB_BTN_TRIANGLE)) != 0,
            bevTopDownActive: bev25cmSnap.topDownActive,
            vehFrac: s1.vehFrac,
            sharpDepthV2Active: bev25cmSnap.sharpDepthV2Active,
            sharpDepthV2ValidRatio: bev25cmSnap.sharpDepthV2ValidRatio,
            gpsRouteActive: s1.hasGpsAux || s1.minimapGpsConf >= 0.35 || s1.route.active || s1.route.destInMinimap
        ))

        // 6. Pure V3.3 CoreML Neural Policy Output + Pure 60 Hz Perception (0 legacy S0 rules; SF/GF runs in MinimalFSM)
        let totalAneMs = (CFAbsoluteTimeGetCurrent() - tStart) * 1000.0
        let output = buildPureNeuralOutput(
            s2: s2,
            s1: s1,
            s0: s0,
            v3: v3Snap,
            nowTs: nowTs,
            humanTakeover: humanTakeover,
            totalAneMs: totalAneMs,
            ruleHints: ruleHints,
            bev25cm: bev25cmSnap,
            dynamicTruth: dynTruthNow
        )

        // Commit pure perception state + default causal action `a[t]` (ONLY when pure neural owns PS5 execution!) + rolling FPS meter
        let execAct16 = Self.packAct16(
            lx: output.lx, ly: output.ly, rx: output.rx, ry: output.ry,
            r2: output.r2, l2: output.l2, buttons: output.buttons
        )
        let (vitInputFromStep, fullSFNowForExecAct): (V3VitalityTelemetryInput, Bool) = lock.withLock {
            lastMinimapVisibleFlag = ruleHints.minimapVisible
            // BEV V3.8k (`GPU > ML`): Engine confirmation strictly follows Tier-2 GPU `physEngineActive`
            // (NEVER latched by raw `motionEma` on Map fades/R3 peeks or phantom ML `s0.egoSpeed`!).
            vehicleEngineConfirmedRunning = dynTruthNow.physEngineActive
            lastPredictTs = nowTs
            lastProcessedFrameKey = frameKey
            hasProcessedFrameKey = true
            lastOutput = output
            _ = watchdogK1K5.update(
                nowTs: nowTs,
                dtSec: v3Snap.dtSec,
                isDuplicateFrame: s1.isDuplicateFrame,
                s1State: s1.state,
                motionEma: s1.motionEma,
                zDelta: v3Snap.zDelta,
                waterFrac: s1.waterFrac,
                isInVehicle: dynTruthNow.physSeatedInCar,
                engineConfirmedRunning: vehicleEngineConfirmedRunning,
                activeNodeId: s2.activeNode.id,
                fsmOverride: output.fsmOverride,
                humanTakeover: humanTakeover
            )
            let vitTag = liveVitalityActiveTag.isEmpty ? output.fsmOverride : liveVitalityActiveTag
            let vitStack = liveVitalityCallStack
            let vitIntentional = liveVitalityIntentionalHold
                || ruleHints.isMapSearchRunning
                || ruleHints.isPayNSpraySellMenu
                || output.safetyBrakeActive
            let vitQteStep = liveVitalityHasQTEOrMenuStep
                || (s1.qte != .none)
                || !ruleHints.activeQTEType.isEmpty
                || ruleHints.isPayNSpraySellMenu
                || ruleHints.isKeyClonerDoorMenu
                || ruleHints.isPassengerSeatPrompt
            let vitBusted = s1.state == .busted
                || s1.activeStates.contains("is_busted")
                || (s1.stateProbs13.count > 8 && s1.stateProbs13[8] >= 0.50)
            let vitInput = V3VitalityTelemetryInput(
                s1State: s1.state,
                motion: s1.motionEma,
                rawNeuralRiskProb: s0.rawNeuralRiskProb,
                uC: s1.upperHoodClearanceCenter,
                gpsDetected: s1.hasGpsAux || s1.minimapGpsConf >= 0.35,
                activeTag: vitTag,
                activeCallStack: vitStack,
                isWanted: s1.isWanted || s1.activeStates.contains("is_wanted"),
                isLowHP: s1.isLowHP || s1.activeStates.contains("is_low_hp"),
                isInWater: dynTruthNow.physInWater,
                isBusted: vitBusted,
                isWasted: false,
                isTriLeak: false,
                isIntentionalBrakeOrMenu: vitIntentional,
                isUnintendedPauseMenu: (s1.state == .menu && !vitIntentional),
                hasActiveQTEOrMenuStep: vitQteStep
            )
            inferTimestamps.append(nowTs)
            let cutoff = nowTs - 1.0
            if let firstKeep = inferTimestamps.firstIndex(where: { $0 >= cutoff }), firstKeep > 0 {
                inferTimestamps.removeFirst(firstKeep)
            }
            return (vitInput, minimalFSMFullSFTakeoverActiveFlag)
        }
        commitStepExecutedActionIfOwned(
            execAct16: execAct16,
            nowTs: nowTs,
            humanTakeover: humanTakeover,
            fullSFTakeover: fullSFNowForExecAct
        )
        _ = liveVitalityTracker.tick(nowSec: nowTs, input: vitInputFromStep)

        // 7. Record into V3RolloutRecorder if recording is active (async drop-if-busy, 0ms stall!)
        if recorder.isRecording {
            recorder.appendIfDue(pixelBuffer: pixelBuffer, output: output, nowTs: nowTs)
        }
        return output
    }

    /// Record a P0 human takeover frame (human DualSense overrides AI) so corrections become high-value DAgger/RL samples,
    /// while keeping S1/S0 perception & causal `a_hist` aligned for seamless handback!
    @discardableResult
    public func recordHumanTakeoverFrame(
        pixelBuffer: CVPixelBuffer,
        nowTs: TimeInterval = Date().timeIntervalSinceReferenceDate,
        lx: Int16,
        ly: Int16,
        rx: Int16,
        ry: Int16,
        r2: UInt8,
        l2: UInt8,
        buttons: UInt32,
        activeKeys: [String] = [],
        projectDir: String,
        frameId: UInt64? = nil,
        audioSnapshot: V3AudioSnapshot = .empty
    ) -> V3PipelineOutput {
        // Update causal action history immediately with human's true control
        let humanAct16 = Self.packAct16(lx: lx, ly: ly, rx: rx, ry: ry, r2: r2, l2: l2, buttons: buttons)
        let frameKey = frameId ?? UInt64(bitPattern: Int64(ObjectIdentifier(pixelBuffer).hashValue))
        execActLock.withLock {
            lastExecAct16 = humanAct16
            lastExternalExecActionTs = nowTs
        }
        let prev = lock.withLock { lastOutput }

        // Run shadow perception on every NEW H.264 frame (keeps 0.5s ring & S1 fresh!)
        let shadow: V3PipelineOutput
        if isLoaded {
            let needsTick = lock.withLock { !hasProcessedFrameKey || frameKey != lastProcessedFrameKey }
            if needsTick {
                shadow = stepShadowPerceptionOnly(pixelBuffer: pixelBuffer, nowTs: nowTs, projectDir: projectDir, frameKey: frameKey, audioSnapshot: audioSnapshot)
            } else {
                shadow = prev
            }
        } else {
            ensureLoadedAsync(projectDir: projectDir)
            shadow = prev
        }

        let keys = activeKeys.isEmpty ? Self.buttonNamesFromBitmask(buttons) : activeKeys
        let reward = computeRewardProxy(s1: shadow.s1, s0: shadow.s0, safetyBrake: false, humanTakeover: true)
        let out = V3PipelineOutput(
            valid: true,
            lx: lx, ly: ly, rx: rx, ry: ry,
            r2: r2, l2: l2,
            buttons: buttons,
            activeKeys: keys,
            s2: shadow.s2,
            s1: shadow.s1,
            s0: shadow.s0,
            fsmOverride: "HUMAN_TAKEOVER",
            safetyBrakeActive: false,
            lowConfCaution: shadow.lowConfCaution,
            needsVLMMenuAssist: false,
            humanTakeover: true,
            totalAneMs: shadow.totalAneMs,
            rewardProxy: reward,
            explanationZh: "🎮 P0 人類手把接管中（已同步寫入 V3 DAgger/RL 軌跡）",
            timestampSec: nowTs,
            modelVersion: shadow.modelVersion.isEmpty ? modelVersionTag : shadow.modelVersion
        )

        execActLock.withLock {
            lastExecAct16 = humanAct16
            lastExternalExecActionTs = nowTs
        }
        lock.withLock {
            lastOutput = out
        }

        if recorder.isRecording {
            recorder.appendIfDue(pixelBuffer: pixelBuffer, output: out, nowTs: nowTs)
        }
        return out
    }

    // MARK: - Internal Shadow Tick During Human Takeover

    private func stepShadowPerceptionOnly(pixelBuffer: CVPixelBuffer, nowTs: TimeInterval, projectDir: String, frameKey: UInt64, audioSnapshot: V3AudioSnapshot = .empty) -> V3PipelineOutput {
        let models: (MLModel?, MLModel?) = lock.withLock { (visionModel, worldModel) }
        guard let vis = models.0, let wm = models.1 else { return latestOutput }
        let t0 = CFAbsoluteTimeGetCurrent()
        guard let (imgArray, isDup, curMotion, brPromptFrac, rawDiffShadow, minimapDiffShadow, shadowHorizonYaw, shadowPreprocessGpuMs) = buildVisionInput(pixelBuffer: pixelBuffer, nowTs: nowTs),
              let visIn = try? MLDictionaryFeatureProvider(dictionary: buildVisionFeatureDictionary(imgArray: imgArray, nowTs: nowTs, rawFrameDiff: rawDiffShadow)),
              let visOut = try? vis.prediction(from: visIn),
              let zArr = (visOut.featureValue(for: "z_jepa")?.multiArrayValue ?? visOut.featureValue(for: "z_wm")?.multiArrayValue) else {
            return latestOutput
        }
        let visionMs = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0
        let zVec = Self.readFloat16Array3D(zArr, d0: Self.zCh, d1: Self.zH, d2: Self.zW)
        guard zVec.count == Self.zCount else { return latestOutput }
        recordVisionLatentForJEPA(zVec: zVec, nowTs: nowTs)

        let allowShadowUnringed: Bool = lock.withLock {
            lastRingedDestAtTs > 0 && (nowTs - lastRingedDestAtTs) <= 45.0
        }
        let preShadowGeoCameraUp: Bool = {
            let logits = Self.readFloat16Array1D(visOut.featureValue(for: "game_state_logits")?.multiArrayValue, count: 13)
            if logits.count >= 6 {
                let pVeh = Self.sigmoid(logits[3])
                let pFoot = Self.sigmoid(logits[4])
                let pWater = Self.sigmoid(logits[5])
                return !(pVeh >= 0.50 && pVeh > pFoot && pVeh > pWater)
            }
            return latestOutput.s1.state != .inVehicle
        }()
        let prevShadowUturnSign: Double = lock.withLock { lastMinimapUturnSign }
        let shadowMinimapNav = Self.scanMinimapNavigation(
            pixelBuffer,
            allowPostArrivalUnringedPayNSpray: allowShadowUnringed,
            minimapGeoCameraUp: preShadowGeoCameraUp,
            prevUturnSign: prevShadowUturnSign
        )
        lock.withLock {
            if shadowMinimapNav.route.destInMinimap && !shadowMinimapNav.destFromPostArrivalUnringed {
                lastRingedDestAtTs = nowTs
            }
            lastMinimapUturnSign = shadowMinimapNav.gpsUturnNeeded ? (shadowMinimapNav.correctedNavSteer < 0.0 ? -1.0 : 1.0) : 0.0
        }
        let shadowMinimapSteer = Self.resolveMinimapNavSteer(shadowMinimapNav)
        let shadowMinimapConf = shadowMinimapNav.gpsConf
        let s1 = parseS1Perception(
            visOut: visOut,
            pixelBuffer: pixelBuffer,
            motionEma: curMotion,
            rawFrameDiff: rawDiffShadow,
            minimapDiff: minimapDiffShadow,
            isDup: isDup,
            visionMs: visionMs,
            preprocessGpuMs: shadowPreprocessGpuMs,
            bottomRightPromptBrightFrac: brPromptFrac,
            minimapNavSteer: shadowMinimapSteer,
            minimapGpsConf: shadowMinimapConf,
            minimapNav: shadowMinimapNav,
            nowTs: nowTs,
            ruleHints: .empty
        )
        maybeUpdateCPUPreviews(visOut: visOut)
        let s2 = planner.update(s1: s1, nowTs: nowTs)
        let navHint = s1.hasGpsAux ? s1.navSteerAux : (s1.hasRoad ? s1.roadCenterX * 0.65 : 0.0)
        let availKeys = lock.withLock { Set(intentBank.keys) }
        let intentKey = planner.resolveIntentBankKey(plan: s2, s1: s1, navHint: navHint, availableKeys: availKeys)

        let (rmse, ood): (Double, Double) = lock.withLock {
            var bestIdx: Int? = nil
            var bestErr = Double.greatestFiniteMagnitude
            for (idx, item) in pendingZPreds.enumerated() {
                let err = abs(nowTs - item.targetTs)
                if err < bestErr { bestErr = err; bestIdx = idx }
            }
            guard let bIdx = bestIdx, bestErr <= 0.080, pendingZPreds[bIdx].zPred.count == Self.zCount else {
                return (0.0, 1.0)
            }
            let pred = pendingZPreds[bIdx].zPred
            if bIdx > 0 { pendingZPreds.removeFirst(bIdx) }
            var sq = 0.0
            pred.withUnsafeBufferPointer { pBuf in
                zVec.withUnsafeBufferPointer { zBuf in
                    guard let p = pBuf.baseAddress, let z = zBuf.baseAddress else { return }
                    var i = 0
                    while i < Self.zCount {
                        let d = Double(p[i]) - Double(z[i])
                        sq += d * d
                        i &+= 2
                    }
                }
            }
            let r = sqrt(sq / Double(Self.zCount / 2))
            return (r, max(0.0, min(1.0, exp(-2.5 * r))))
        }

        let shadowCamPose3: [Double] = {
            guard let cpArr = visOut.featureValue(for: "cam_pose")?.multiArrayValue else { return [0.0, 0.4, 0.0] }
            let raw = Self.readFloat16Array1D(cpArr, count: 3)
            return [max(-1.0, min(1.0, raw[0])), max(0.0, min(1.0, raw[1])), Self.sigmoid(raw[2])]
        }()
        let shadowDepthArr = visOut.featureValue(for: "depth")?.multiArrayValue
        let prevRxShadow = execActLock.withLock { Double(lastExecAct16[2]) }
        lock.withLock {
            let dtReal = lastPredictTs > 0 ? max(0.004, min(0.50, nowTs - lastPredictTs)) : 0.016
            objectMemoryPool.stepYawAndExpire(rxNorm: prevRxShadow, dtSec: dtReal, nowTs: nowTs)
            objectMemoryPool.ingestIfDue(
                detections: s1.detections.filter { !$0.isEgo },
                depthArr: shadowDepthArr,
                zFlat: zVec,
                camPitchEst: 0.0,
                s2TargetClassIndex: 0,
                nowTs: nowTs
            )
        }
        let shadowDepthCue6 = computeAndAdvanceDepthCue6(depthArr: shadowDepthArr, nowTs: nowTs)
        let tWm = CFAbsoluteTimeGetCurrent()
        let (wmIn, validFrames) = buildWorldModelInputs(
            zVec: zVec,
            isDup: isDup,
            nowTs: nowTs,
            intentBankKey: intentKey,
            navHint: navHint,
            camPitchNorm: 0.0,
            camSpinRate: 0.0,
            loopAlert: false,
            s2TargetClassIndex: 0,
            depthCue6: shadowDepthCue6,
            audioSnapshot: audioSnapshot,
            minimapNav: shadowMinimapNav
        )
        var s0 = V3S0PolicyOutput.empty
        if let wmIn,
           let wmProv = try? MLDictionaryFeatureProvider(dictionary: wmIn),
           let wmOut = try? wm.prediction(from: wmProv) {
            let wmMs = (CFAbsoluteTimeGetCurrent() - tWm) * 1000.0
            let isShadowStationary = (minimapDiffShadow < 0.35 && curMotion < 0.45 && rawDiffShadow < 0.35)
            s0 = parseS0Output(
                wmOut: wmOut,
                oodConf: ood,
                latentRmse: rmse,
                intentBankKey: intentKey,
                validFrames: validFrames,
                wmMs: wmMs,
                camPose: shadowCamPose3,
                depthCue6: shadowDepthCue6,
                horizonYawRate: shadowHorizonYaw,
                isStationaryScene: isShadowStationary
            )
            if let zn = wmOut.featureValue(for: "z_next_pred")?.multiArrayValue {
                let zp = Self.readFloat16Array3D(zn, d0: Self.zCh, d1: Self.zH, d2: Self.zW)
                if zp.count == Self.zCount {
                    lock.withLock {
                        pendingZPreds.append(PendingLatentPred(targetTs: nowTs + 0.066, zPred: zp))
                        if pendingZPreds.count > 10 { pendingZPreds.removeFirst(pendingZPreds.count - 10) }
                    }
                }
            }
        }
        let shadowBEVSnap: V3BEV25cmSnapshot = {
            if s1.state == .menu || s1.state == .map || s1.state == .loading || s1.state == .cutscene {
                return metalBEVSensor.currentGridFrame.snapshot
            }
            let snapExecActSh = execActLock.withLock { lastExecAct16 }
            let shLx = Double(snapExecActSh[0])
            let shLy = Double(snapExecActSh[1])
            let shRx = Double(snapExecActSh[2])
            let shRy = Double(snapExecActSh[3])
            let shR2 = Double(snapExecActSh[4])
            let shL2 = Double(snapExecActSh[5])
            let (dtShadow, depthVerNow): (Double, String) = lock.withLock {
                (lastPredictTs > 0 ? max(0.004, min(0.25, nowTs - lastPredictTs)) : 0.033,
                 loadedModelDepthVersionTag)
            }
            let shCamGeom = V3CameraPoseGuard.analyzeGeometry(depthArr: shadowDepthArr, semArr: visOut.featureValue(for: "sem_logits")?.multiArrayValue)
            let shPitchEstDeg: Double = {
                let ratioScore = max(0.0, min(1.0, (1.65 - Double(shCamGeom.depthVertRatio)) / 0.55))
                let skyPenalty = shCamGeom.skyTopFrac < 0.08 ? 1.0 : max(0.0, (0.20 - Double(shCamGeom.skyTopFrac)) / 0.12)
                return -(ratioScore * 0.65 + skyPenalty * 0.35) * 42.0
            }()
            let gpsTarget = abs(s1.minimapNavSteer) > 0.05
                ? s1.minimapNavSteer
                : (s1.route.destInMinimap ? s1.route.destBearing : 0.0)
            let shadowMinimapVis = shadowMinimapNav.arrowDetected || s1.hasGpsAux || s1.minimapGpsConf >= 0.35
            let shadowWanted = s1.isWanted || s1.activeStates.contains("is_wanted")
            let shadowWaterGeo = ((max(s1.minimapGeo.waterAhead, max(s1.minimapGeo.waterLeft, s1.minimapGeo.waterRight)) >= 0.25 && s1.minimapGeo.landConf < 0.80) || s1.waterFrac >= 0.08)
            let latestShadowFlashOverlay = flashOccSidecar.latestOverlay
            let shadowSharpEnabled = sharpDepthV2Enabled
            let latestShadowSharp = shadowSharpEnabled ? sharpDepthSidecar.latestFreshSnapshot(nowTs: nowTs) : nil
            let shadowSharpHz = shadowSharpEnabled ? sharpDepthSidecar.liveHz : 0.0
            let shadowDepthEng = activeDepthEngineTag
            let shadowCanopyHoldInVeh = dynamicTruthRefiner.currentTruth.physSeatedInCar && (latestShadowSharp?.validRatio ?? 1.0) < 0.25
            let shadowBevInVehicleNow = (s1.state == .inVehicle) || shadowCanopyHoldInVeh
            let snap = metalBEVSensor.update(
                depthArr: shadowDepthArr,
                semArr: visOut.featureValue(for: "sem_logits")?.multiArrayValue,
                detHmArr: visOut.featureValue(for: "det_hm_logits")?.multiArrayValue,
                detWhArr: visOut.featureValue(for: "det_wh")?.multiArrayValue,
                camPitchNorm: shadowCamPose3[0],
                egoSpeed: s0.egoSpeed,
                flowMagMean: s0.flowMagMean,
                flowYawRate: s0.flowYawRate,
                flowDiv: s0.flowDiv,
                r2Norm: shR2,
                l2Norm: shL2,
                gpsTarget: gpsTarget,
                dtSec: dtShadow,
                nowTs: nowTs,
                pixelBuffer: pixelBuffer,
                minimapVisible: shadowMinimapVis,
                arrowHeadingDeg: shadowMinimapNav.arrowHeadingDeg,
                arrowDetected: shadowMinimapNav.arrowDetected,
                modelDepthVersion: depthVerNow,
                isWanted: shadowWanted,
                hasMinimapWaterHint: shadowWaterGeo,
                destInMinimap: s1.route.destInMinimap,
                destDistNorm: s1.route.destDistNorm,
                destBearing: s1.route.destBearing,
                lxNorm: shLx,
                crashImpact: audioSnapshot.crashImpact,
                isStuckRev: false,
                lyNorm: shLy,
                rxNorm: shRx,
                ryNorm: shRy,
                camPitchEstDeg: shPitchEstDeg,
                topdownProb: shadowCamPose3[2],
                isOnFoot: (s1.state == .onFoot || s1.state == .inCombat) && !shadowCanopyHoldInVeh,
                flashOccOverlay: latestShadowFlashOverlay,
                minimapDiff: shadowMinimapVis ? minimapDiffShadow : nil,
                engineRpm: audioSnapshot.active ? audioSnapshot.engineRpm : nil,
                inVehicle: shadowBevInVehicleNow,
                lockedTarget: currentEffectiveLockedTarget(
                    s1: s1,
                    nowTs: nowTs,
                    topDownActive: metalBEVSensor.currentGridFrame.snapshot.topDownActive
                ),
                fsmPlannedPath: currentEffectiveFSMPlannedPath(nowTs: nowTs),
                sharpDepthSnapshot: latestShadowSharp,
                sharpDepthHz: shadowSharpHz,
                activeDepthEngine: shadowDepthEng
            )
            // BEV V3.8a/V3.8e/V3.8x: Non-blocking Pure-ANE sidecars (`FlashOccM4` ~8 Hz + `SharpDepthM4_V2` ~14 Hz) staggered via `aneSidecarArbiter` during shadow perception as well!
            let shadowBevPose = metalBEVSensor.currentEgoWorldPose
            flashOccSidecar.submitIfDue(
                rgbArray512x288: imgArray,
                cumulativeYawDeg: snap.cumulativeYawDeg,
                egoSpeedMps: snap.egoSpeedMps,
                egoWorldX: shadowBevPose.x,
                egoWorldY: shadowBevPose.y,
                nowTs: nowTs,
                isOnFoot: snap.isOnFootMode
            )
            if shadowSharpEnabled {
                sharpDepthSidecar.submitIfDue(rgbArray512x288: imgArray, nowTs: nowTs)
            }
            let has3DSub = previewRelay.hasBEV3DSubscriber
            let has2DSub = previewRelay.hasBEVSubscriber
            if has3DSub || has2DSub {
                let gridFrame = metalBEVSensor.currentGridFrame
                if has3DSub {
                    // BEV V3.7 P0: Deliver EVERY 3D Voxel frame immediately (0 ms throttle, coalesced latest-frame on main)!
                    previewRelay.publishBEVGridFrame(gridFrame)
                }
                if has2DSub {
                    let shouldPub2D: Bool = lock.withLock {
                        if nowTs - lastBEVRadarPublishTs >= 0.05 {
                            lastBEVRadarPublishTs = nowTs
                            return true
                        }
                        return false
                    }
                    if shouldPub2D,
                       let img = V3MetalBEVOccupancySensor.renderRadarCGImage(frame: gridFrame, pixelSize: 256) {
                        previewRelay.publishBEV(img)
                    }
                }
            }
            return snap
        }()
        let (shExecDT, shButtonsDT) = execActLock.withLock { (lastExecAct16, lastExecButtonsMask) }
        let dtShadowForDT = lock.withLock { lastPredictTs > 0 ? max(0.004, min(0.25, nowTs - lastPredictTs)) : 0.033 }
        let shadowMinimapVisForDT = shadowMinimapNav.arrowDetected || s1.hasGpsAux || s1.minimapGpsConf >= 0.35
        let shadowDynTruth = dynamicTruthRefiner.update(V3DynamicTruthRefiner.Input(
            dtSec: dtShadowForDT,
            s1State: s1.state,
            probsOnFoot: s1.stateProbs13.count > 4 ? s1.stateProbs13[4] : 0.0,
            minimapVisible: shadowMinimapVisForDT,
            minimapDiff: minimapDiffShadow,
            motionEma: s1.motionEma,
            mlEgoSpeed: s0.egoSpeed,
            flowMagMean: s0.flowMagMean,
            flowYawRate: s0.flowYawRate,
            flowDiv: s0.flowDiv,
            r2Norm: Double(shExecDT[4]),
            l2Norm: Double(shExecDT[5]),
            lxNorm: Double(shExecDT[0]),
            lyNorm: Double(shExecDT[1]),
            rxNorm: Double(shExecDT[2]),
            r3Pressed: (shButtonsDT & UInt32(CB_BTN_R3)) != 0,
            protagonistStandingVisible: s1.protagonistStandingVisible,
            isOnFootNpcPrompt: false,
            isWaterSwimOcr: false,
            lowerCenterVehFrac: s1.lowerCenterVehFrac,
            nearestVehArea: s1.nearestVehicle.map { $0.w * $0.h } ?? 0.0,
            waterFrac: s1.waterFrac,
            skyFrac: s1.skyFrac,
            depthClearanceCenter: s1.depthClearanceCenter,
            corridorDepthCenter: s1.corridorDepth9.count > 4 ? s1.corridorDepth9[4] : s1.depthClearanceCenter,
            rawCamPitchEstDeg: shadowBEVSnap.camPitchEst,
            bevPitchDeg: shadowBEVSnap.pitchDeg,
            bevVHorPx: shadowBEVSnap.vHorPx,
            bevEgoSpeedMps: shadowBEVSnap.egoSpeedMps,
            bevEgoMaskActiveCells: shadowBEVSnap.egoMaskActiveCells,
            bevL5ContactLocked: shadowBEVSnap.l5ContactLocked,
            bevBestArcSteer: shadowBEVSnap.bestArcSteer,
            bevBestFwdClearM: shadowBEVSnap.bestFwdClearM,
            bevBestRevDir: shadowBEVSnap.bestRevDir,
            audioActive: audioSnapshot.active,
            audioEngineRpm: audioSnapshot.engineRpm,
            egoCarVisible: s1.traffic.egoCarVisible,
            egoCarCoverage: s1.traffic.egoCarCoverage,
            minimapGeoWaterMax: max(s1.minimapGeo.waterAhead, max(s1.minimapGeo.waterLeft, s1.minimapGeo.waterRight)),
            minimapGeoRoadAhead: s1.minimapGeo.roadAhead,
            minimapGeoLandConf: s1.minimapGeo.landConf,
            bevWaterCells: shadowBEVSnap.waterCells,
            minimapGeoWaterAhead: s1.minimapGeo.waterAhead,
            minimapGeoWaterLeft: s1.minimapGeo.waterLeft,
            minimapGeoWaterRight: s1.minimapGeo.waterRight,
            isTrianglePressed: (shButtonsDT & UInt32(CB_BTN_TRIANGLE)) != 0,
            bevTopDownActive: shadowBEVSnap.topDownActive,
            vehFrac: s1.vehFrac,
            sharpDepthV2Active: shadowBEVSnap.sharpDepthV2Active,
            sharpDepthV2ValidRatio: shadowBEVSnap.sharpDepthV2ValidRatio,
            gpsRouteActive: s1.hasGpsAux || s1.minimapGpsConf >= 0.35 || s1.route.active || s1.route.destInMinimap
        ))
        let totalMs = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0
        lock.withLock {
            vehicleEngineConfirmedRunning = shadowDynTruth.physEngineActive
            lastPredictTs = nowTs
            lastProcessedFrameKey = frameKey
            hasProcessedFrameKey = true
            inferTimestamps.append(nowTs)
            let cutoff = nowTs - 1.0
            if let firstKeep = inferTimestamps.firstIndex(where: { $0 >= cutoff }), firstKeep > 0 {
                inferTimestamps.removeFirst(firstKeep)
            }
        }
        let fullSFNow = lock.withLock { minimalFSMFullSFTakeoverActiveFlag }
        return V3PipelineOutput(
            valid: true, lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0, buttons: 0, activeKeys: [],
            s2: s2, s1: s1, s0: s0, fsmOverride: "HUMAN_TAKEOVER",
            safetyBrakeActive: false, lowConfCaution: fullSFNow ? false : (s0.actConf < 0.78 || s0.oodConf < 0.55),
            fullSFTakeoverActive: fullSFNow,
            needsVLMMenuAssist: false, humanTakeover: true, totalAneMs: totalMs,
            rewardProxy: 0.0, explanationZh: "shadow", timestampSec: nowTs,
            modelVersion: modelVersionTag,
            bev25cm: shadowBEVSnap,
            dynamicTruth: shadowDynTruth
        )
    }

    // MARK: - Preprocessing (CVPixelBuffer -> [1, 3, 288, 512] FP16 RGB in [0, 1])

    private func buildVisionInput(pixelBuffer: CVPixelBuffer, nowTs: TimeInterval) -> (MLMultiArray, Bool, Double, Double, Double, Double, Double, Double)? {
        let srcW = CVPixelBufferGetWidth(pixelBuffer)
        let srcH = CVPixelBufferGetHeight(pixelBuffer)
        guard srcW > 1, srcH > 1 else { return nil }
        let pixFmt = CVPixelBufferGetPixelFormatType(pixelBuffer)

        // Fast path: Fused Apple M4 Metal GPU compute shader (zero-copy IOSurface CVMetalTexture -> shared MTLBuffer FP16 NCHW + 64x36 gray + BR white + 256-bin Horizon Gyro + 32x18 Minimap Grid!)
        if let gpuRes = metalVisionPreprocessor.preprocess(pixelBuffer: pixelBuffer) {
            return lock.withLock {
                var diffSum: Float = 0
                let curGray = gpuRes.centerGray64x36
                if curGray.count == prevCenterGray.count {
                    for idx in 0..<curGray.count {
                        let lum = curGray[idx]
                        if hasPrevGray {
                            diffSum += abs(lum - prevCenterGray[idx])
                        }
                        prevCenterGray[idx] = lum
                    }
                }
                let meanDiff = Double(diffSum) / Double(64 * 36)
                let dtFrame = prevMotionTs > 0 ? max(0.008, min(0.50, nowTs - prevMotionTs)) : 0.0333
                prevMotionTs = nowTs
                let normDiff = min(60.0, meanDiff * (0.0333 / dtFrame))
                let isDup = hasPrevGray && (meanDiff < 0.14)
                if hasPrevGray {
                    motionEma = 0.55 * motionEma + 0.45 * normDiff
                }
                hasPrevGray = true

                let minimapDiffNow = minimapOdometer.updateFromPrecomputedGrid(
                    grid: gpuRes.minimapGrid576,
                    flashFrac: gpuRes.minimapFlashFrac,
                    rbBias: gpuRes.minimapRBBias,
                    nowTs: nowTs
                )
                let horizonYawNow = horizonVisualGyro.updateFromPrecomputedBand(
                    gpuRes.horizonRawBand256,
                    isDup: isDup,
                    nowTs: nowTs
                )
                return (gpuRes.imgArray, isDup, motionEma, gpuRes.brPromptFrac, meanDiff, minimapDiffNow, horizonYawNow, gpuRes.gpuMs)
            }
        }

        return lock.withLock {
            // CPU fallback when Metal device/texture is unavailable: Accelerate vImageScale_ARGB8888 for BGRA, CIContext fallback for YUV/NV12
            if pixFmt == kCVPixelFormatType_32BGRA {
                CVPixelBufferLockBaseAddress(pixelBuffer, .readOnly)
                if let srcBase = CVPixelBufferGetBaseAddress(pixelBuffer) {
                    var srcBuf = vImage_Buffer(
                        data: srcBase,
                        height: vImagePixelCount(srcH),
                        width: vImagePixelCount(srcW),
                        rowBytes: CVPixelBufferGetBytesPerRow(pixelBuffer)
                    )
                    bgraScratch.withUnsafeMutableBytes { rawBuf in
                        guard let dstBase = rawBuf.baseAddress else { return }
                        var dstBuf = vImage_Buffer(
                            data: dstBase,
                            height: vImagePixelCount(Self.imgH),
                            width: vImagePixelCount(Self.imgW),
                            rowBytes: Self.imgW * 4
                        )
                        vImageScale_ARGB8888(&srcBuf, &dstBuf, nil, vImage_Flags(kvImageNoFlags))
                    }
                }
                CVPixelBufferUnlockBaseAddress(pixelBuffer, .readOnly)
            } else {
                let scaled = CIImage(cvPixelBuffer: pixelBuffer).transformed(
                    by: CGAffineTransform(
                        scaleX: Double(Self.imgW) / Double(srcW),
                        y: Double(Self.imgH) / Double(srcH)
                    )
                )
                bgraScratch.withUnsafeMutableBytes { rawBuf in
                    guard let basePtr = rawBuf.baseAddress else { return }
                    ciContext.render(
                        scaled,
                        toBitmap: basePtr,
                        rowBytes: Self.imgW * 4,
                        bounds: CGRect(x: 0, y: 0, width: Self.imgW, height: Self.imgH),
                        format: .BGRA8,
                        colorSpace: colorSpace
                    )
                }
            }

            // Fast 64x36 center-crop luminance motion difference (Remote Play dup-frame detection)
            var diffSum: Float = 0
            var idx = 0
            for gy in 0..<36 {
                let y = 48 + gy * 4
                let rowOff = y * Self.imgW * 4
                for gx in 0..<64 {
                    let x = 56 + gx * 6
                    let off = rowOff + x * 4
                    let b = Float(bgraScratch[off])
                    let g = Float(bgraScratch[off + 1])
                    let r = Float(bgraScratch[off + 2])
                    let lum = 0.299 * r + 0.587 * g + 0.114 * b
                    if hasPrevGray {
                        diffSum += abs(lum - prevCenterGray[idx])
                    }
                    prevCenterGray[idx] = lum
                    idx += 1
                }
            }
            let meanDiff = Double(diffSum) / Double(64 * 36)
            // Rate-normalize motion difference to 30Hz reference cadence (0.0333s) so 60 FPS and 2 FPS have identical velocity units!
            let dtFrame = prevMotionTs > 0 ? max(0.008, min(0.50, nowTs - prevMotionTs)) : 0.0333
            prevMotionTs = nowTs
            let normDiff = min(60.0, meanDiff * (0.0333 / dtFrame))
            let isDup = hasPrevGray && (meanDiff < 0.14)
            if hasPrevGray {
                motionEma = 0.55 * motionEma + 0.45 * normDiff
            }
            hasPrevGray = true

            // Fast bottom-right contextual HUD prompt bright-white detector (x: 84%..99%, y: 90%..99%, ~0.01ms CPU)
            let brX0 = Int(Double(Self.imgW) * 0.84) // 430
            let brX1 = Int(Double(Self.imgW) * 0.99) // 506
            let brY0 = Int(Double(Self.imgH) * 0.90) // 259
            let brY1 = Int(Double(Self.imgH) * 0.99) // 285
            var brWhite = 0
            var brTotal = 0
            bgraScratch.withUnsafeBufferPointer { srcBuf in
                guard let src = srcBuf.baseAddress else { return }
                for y in brY0..<brY1 {
                    let rowOff = y * Self.imgW * 4
                    for x in brX0..<brX1 {
                        let off = rowOff + x * 4
                        if src[off] > 210 && src[off + 1] > 210 && src[off + 2] > 210 {
                            brWhite &+= 1
                        }
                        brTotal &+= 1
                    }
                }
            }
            let brPromptFrac = brTotal > 0 ? Double(brWhite) / Double(brTotal) : 0.0

            // Traffic-immune bottom-left minimap pixel odometer (< 0.005 ms CPU straight from L1-cached 512x288 BGRA)
            let minimapDiffNow = minimapOdometer.updateFromBGRA(
                bgraScratch,
                width: Self.imgW,
                height: Self.imgH,
                bytesPerRow: Self.imgW * 4,
                nowTs: nowTs
            )
            // Stage-5.6.7b Zero-Bias 2-Frame 1D Horizon Visual Gyro (< 0.02 ms CPU, 0% GPU, 0.000 parked bias!)
            let horizonYawNow = horizonVisualGyro.updateFromBGRA(
                bgraScratch,
                width: Self.imgW,
                height: Self.imgH,
                bytesPerRow: Self.imgW * 4,
                isDup: isDup,
                nowTs: nowTs
            )

            // Reusable preallocated [1,3,288,512] FP16 buffer + L1-cached UInt8->Float16 LUT (~0.12ms CPU, 0% GPU!)
            let arr: MLMultiArray
            if let existing = cachedImgArray {
                arr = existing
            } else if let created = try? MLMultiArray(shape: [1, 3, NSNumber(value: Self.imgH), NSNumber(value: Self.imgW)], dataType: .float16) {
                cachedImgArray = created
                arr = created
            } else {
                return nil
            }
            let planeSize = Self.imgH * Self.imgW
            let dstR = arr.dataPointer.bindMemory(to: Float16.self, capacity: 3 * planeSize)
            let dstG = dstR + planeSize
            let dstB = dstR + 2 * planeSize
            Self.u8ToF16LUT.withUnsafeBufferPointer { lutBuf in
                bgraScratch.withUnsafeBufferPointer { srcBuf in
                    guard let lut = lutBuf.baseAddress, let src = srcBuf.baseAddress else { return }
                    var off = 0
                    for p in 0..<planeSize {
                        dstB[p] = lut[Int(src[off])]
                        dstG[p] = lut[Int(src[off + 1])]
                        dstR[p] = lut[Int(src[off + 2])]
                        off &+= 4
                    }
                }
            }
            return (arr, isDup, motionEma, brPromptFrac, meanDiff, minimapDiffNow, horizonYawNow, 0.0)
        }
    }

    // MARK: - S1 Perception Parser (GameState13 + QTE4 + 3-Zone Depth + Upper-Hood Depth + SemSeg RoadCX + Det)

    private func parseS1Perception(
        visOut: MLFeatureProvider,
        pixelBuffer: CVPixelBuffer? = nil,
        motionEma: Double,
        rawFrameDiff: Double = 0.0,
        minimapDiff: Double = 0.0,
        isDup: Bool,
        visionMs: Double,
        preprocessGpuMs: Double = 0.0,
        bottomRightPromptBrightFrac: Double,
        minimapNavSteer: Double = 0.0,
        minimapGpsConf: Double = 0.0,
        minimapNav: V3MinimapNavSnapshot = .empty,
        nowTs: TimeInterval = Date().timeIntervalSinceReferenceDate,
        isDrivingGoalHint: Bool = false,
        ruleHints: V3RuleHints
    ) -> V3S1Perception {
        // Compute SemSeg stats (RoadCX, roadFrac, vehFrac, lowerCenterVehFrac, waterFrac),
        // 3-zone Depth clearance (with 3rd-person ego-protagonist exclusion when on-foot!),
        // Upper-Hood clearance (`y in [30%..55%]`), and CenterNet Detections!
        let semArr = visOut.featureValue(for: "sem_logits")?.multiArrayValue
        let semStats = Self.computeSemSegStats(semArr)
        let depthArr = visOut.featureValue(for: "depth")?.multiArrayValue
        let (rawDetections, nearestVeh) = Self.parseDetections(
            hmArr: visOut.featureValue(for: "det_hm_logits")?.multiArrayValue,
            whArr: visOut.featureValue(for: "det_wh")?.multiArrayValue
        )
        let nearestVehArea: Double = nearestVeh.map { $0.w * $0.h } ?? 0.0
        let egoVehCenteredBottom: Bool = rawDetections.contains { Self.isChaseCamEgoVehicleBox($0) }

        // 1. GameState13 sigmoid + EMA hysteresis (with minimap cutscene guard, geometric water guard & lower-center vehicle guard!)
        let rawStateLogits = Self.readFloat16Array1D(visOut.featureValue(for: "game_state_logits")?.multiArrayValue, count: 13)
        let rawProbs = rawStateLogits.map { Self.sigmoid($0) }

        let (prevR2ForS1, prevL2ForS1): (Double, Double) = execActLock.withLock {
            (Double(lastExecAct16[4]), Double(lastExecAct16[5]))
        }
        let prevBevSnapForS1 = metalBEVSensor.currentGridFrame.snapshot
        let prevBevPitchDeg = Double(prevBevSnapForS1.pitchDeg)
        let prevBevWaterCellsForS1 = prevBevSnapForS1.waterCells
        let prevFlowMagForS1: Double = lock.withLock { lastOutput.flowMagMean }
        let prevTruthForS1 = dynamicTruthRefiner.currentTruth
        let mgWaterAheadForS1 = minimapNav.minimapGeo.waterAhead
        let mgWaterLeftForS1 = minimapNav.minimapGeo.waterLeft
        let mgWaterRightForS1 = minimapNav.minimapGeo.waterRight
        let mgWaterMaxForS1 = max(mgWaterAheadForS1, max(mgWaterLeftForS1, mgWaterRightForS1))
        let mgWaterAllFullForS1 = (mgWaterAheadForS1 >= 0.98 && mgWaterLeftForS1 >= 0.98 && mgWaterRightForS1 >= 0.98)
        let mgRoadAheadForS1 = minimapNav.minimapGeo.roadAhead
        let mgLandConfForS1 = minimapNav.minimapGeo.landConf
        // BEV V3.8j (#2647) / V3.8l (#2810): Detect foreground standing protagonist (`人` box OR SemSeg torso+legs in ego ROI)
        // independent of `lowerCenterVehFrac` — NEVER override at highway speed (`minimapRoadScroll` / `prevPhysSpeedMps >= 8.0`)!
        let protagonistStandingVisible = Self.isStandingProtagonistVisible(
            detections: rawDetections,
            egoPersonFrac: semStats.egoPersonFrac,
            lowerEgoPersonFrac: semStats.lowerEgoPersonFrac
        )
        let highSpeedFlowOrScrollForS1 = (prevR2ForS1 >= 0.25 && prevL2ForS1 < 0.10 && minimapDiff >= 3.2 && motionEma >= 5.5
            && (prevFlowMagForS1 >= 0.035 || (ruleHints.minimapVisible && prevFlowMagForS1 >= 0.0022)))
        let verifiedHighSpeedForEgo = highSpeedFlowOrScrollForS1
            || (prevTruthForS1.physSeatedInCar && prevTruthForS1.physSpeedMps >= 8.0 && prevL2ForS1 < 0.10)
        let hardOnFootNow = (protagonistStandingVisible || ruleHints.isOnFootNpcPrompt) && !verifiedHighSpeedForEgo

        let excludeEgoProtagonist = hardOnFootNow
            || (!egoVehCenteredBottom
                && semStats.lowerCenterVehFrac < 0.12
                && (rawProbs[4] >= 0.35 || rawProbs[4] >= rawProbs[3]))
        let egoProtagonistBox: V3DetBox? = excludeEgoProtagonist
            ? rawDetections.first { Self.isThirdPersonProtagonistBox($0) }
            : nil
        let (clearL, clearC, clearR) = Self.compute3ZoneDepthClearance(
            depthArr,
            semArr: semArr,
            excludeEgoProtagonist: excludeEgoProtagonist,
            egoProtagonistBox: egoProtagonistBox
        )
        let (uClearL, uClearC, uClearR) = Self.computeUpperHoodDepthClearance(depthArr)
        let corridorDepth9 = Self.computeCorridorDepth9(depthArr)
        let lowerWingDepthLR = Self.computeLowerWingDepthLR(depthArr)
        let corridorRoad9 = Self.computeCorridorRoad9(semArr)
        let (poleProx9, pillarCenterProx) = Self.computePoleProx9(
            depthArr,
            semArr: semArr,
            excludeEgoProtagonist: excludeEgoProtagonist
        )
        let (emaProbs, judgedState, recentDryRoadForS1): ([Double], V3S1State, Bool) = lock.withLock {
            if !hasStateEma {
                stateProbsEma = rawProbs
                hasStateEma = true
            } else {
                let alpha = 0.38
                for i in 0..<13 {
                    stateProbsEma[i] = (1.0 - alpha) * stateProbsEma[i] + alpha * rawProbs[i]
                }
            }
            if stateProbsEma[5] >= 0.72 {
                waterSustainedFrames = min(60, waterSustainedFrames + 1)
            } else if stateProbsEma[5] < 0.65 {
                waterSustainedFrames = 0
            }
            if semStats.waterFrac >= 0.15 || prevBevWaterCellsForS1 > 0 || ruleHints.isWaterSwimPrompt {
                lastDryRoadAheadTs = -999.0
            } else if mgRoadAheadForS1 >= 0.50 && mgWaterMaxForS1 <= 0.05 && semStats.waterFrac < 0.05 && prevBevWaterCellsForS1 == 0 {
                lastDryRoadAheadTs = nowTs
            }
            let recentDryRoadNow = (nowTs - lastDryRoadAheadTs) >= 0.0 && (nowTs - lastDryRoadAheadTs) <= 1.5

            let candidate = Self.classifyPrimaryS1State(
                probs: stateProbsEma,
                waterSustainedFrames: waterSustainedFrames,
                roadFrac: semStats.roadFrac,
                vehFrac: semStats.vehFrac,
                lowerCenterVehFrac: semStats.lowerCenterVehFrac,
                nearestVehArea: nearestVehArea,
                depthClearanceCenter: clearC,
                wasInVehicle: (currentS1State == .inVehicle),
                ruleHints: ruleHints,
                protagonistStandingVisible: protagonistStandingVisible,
                minimapDiff: minimapDiff,
                motionEma: motionEma,
                flowMagMean: prevFlowMagForS1,
                r2Norm: prevR2ForS1,
                l2Norm: prevL2ForS1,
                cameraPitchDeg: prevBevPitchDeg,
                skyFrac: semStats.skyFrac,
                waterFrac: semStats.waterFrac,
                prevPhysSpeedMps: prevTruthForS1.physSpeedMps,
                minimapGeoWaterMax: mgWaterMaxForS1,
                minimapGeoRoadAhead: mgRoadAheadForS1,
                minimapGeoLandConf: mgLandConfForS1,
                minimapGeoWaterAllFull: mgWaterAllFullForS1,
                recentDryRoadOnTarmac: recentDryRoadNow,
                bevWaterCells: prevBevWaterCellsForS1
            )
            if candidate == currentS1State {
                candidateS1State = nil
                candidateS1Streak = 0
            } else {
                if candidateS1State == candidate {
                    candidateS1Streak += 1
                } else {
                    candidateS1State = candidate
                    candidateS1Streak = 1
                }
                // Fast 2-frame switch for safety-critical states; 18-frame (~300ms) debounce for `on_foot -> in_vehicle` unless clean R2 throttle!
                let reqFrames = Self.requiredS1HysteresisFrames(
                    from: currentS1State,
                    to: candidate,
                    r2Norm: prevR2ForS1,
                    l2Norm: prevL2ForS1
                )
                if candidateS1Streak >= reqFrames || currentS1State == .unknown {
                    currentS1State = candidate
                    candidateS1State = nil
                    candidateS1Streak = 0
                    if currentS1State == .inVehicle && fsmBevTarget.active && fsmBevTarget.kind == "car" {
                        fsmBevTarget = .empty
                        fsmBevTargetTs = -999.0
                    }
                }
            }
            return (stateProbsEma, currentS1State, recentDryRoadNow)
        }

        let maskEgoCarForTraffic = !excludeEgoProtagonist || (minimapGpsConf >= 0.45)
        let egoVisMask = Self.resolveEgoVehicleVisibilityMask(
            hasPixelBuffer: pixelBuffer != nil,
            ruleMinimapVisible: ruleHints.minimapVisible,
            cvIsPausedMenu: ruleHints.cvIsPausedMenu,
            isMapSearchRunning: ruleHints.isMapSearchRunning,
            judgedState: judgedState,
            rawProbs: rawProbs,
            arrowDetected: minimapNav.arrowDetected,
            minimapGpsConf: minimapGpsConf,
            roadFrac: semStats.roadFrac
        )
        let (trafficSnap, sectorRoadFrac): (V3TrafficSnapshot, [Double]) = lock.withLock {
            let snap = trafficTracker.update(
                depthArr: depthArr,
                semArr: semArr,
                poleProx9: poleProx9,
                corridorDepth9: corridorDepth9,
                corridorRoad9: corridorRoad9,
                nowTs: nowTs,
                maskEgoVehicle: maskEgoCarForTraffic,
                pixelBuffer: pixelBuffer,
                minimapVisible: egoVisMask.minimapVisible,
                cvIsPausedMenu: egoVisMask.menuMasked,
                topDownActive: prevBevSnapForS1.topDownActive,
                hasDoorUnlockOcr: ruleHints.isKeyClonerDoorMenu || ruleHints.isLockedDoorPrompt
            )
            return (snap, trafficTracker.lastSectorRoadFrac)
        }
        let laneSnap: V3LaneSnapshot = metalLaneSensor.analyze(
            pixelBuffer: pixelBuffer,
            corridorRoad9: corridorRoad9,
            roadCenterX: semStats.roadCx,
            roadFrac: semStats.roadFrac,
            maskEgoCar: !excludeEgoProtagonist,
            sectorRoadFrac: sectorRoadFrac
        )

        let wantedBlueFlashNotWaterNow = !ruleHints.isWaterSwimPrompt
            && (semStats.waterFrac < 0.05)
            && (prevBevWaterCellsForS1 == 0)
            && (mgWaterAllFullForS1 || (recentDryRoadForS1 && (mgWaterMaxForS1 <= 0.05 || mgRoadAheadForS1 < 0.15)))
        let corroboratedWaterForS1 = ruleHints.isWaterSwimPrompt || (!wantedBlueFlashNotWaterNow && mgWaterMaxForS1 >= 0.40)
        let skyZenithNotWaterNow = !corroboratedWaterForS1
            && ((prevBevPitchDeg >= 10.0) || (clearC <= 0.15) || (semStats.skyFrac >= 0.55 && semStats.waterFrac < 0.05))
        let dryLandNotWaterNow = !ruleHints.isWaterSwimPrompt
            && (semStats.waterFrac < 0.03)
            && (mgWaterMaxForS1 <= 0.01)
            && ((mgRoadAheadForS1 >= 0.15) || (mgLandConfForS1 >= 0.40))
        let activeStates: [String] = V3DynamicTruth.sanitizeActiveStates(
            emaProbs: emaProbs,
            judgedState: judgedState,
            hardOnFootNow: hardOnFootNow,
            skyZenithNotWaterNow: skyZenithNotWaterNow || dryLandNotWaterNow || wantedBlueFlashNotWaterNow
        )

        // 2. QTE 4-class softmax: ["none", "door_prompt", "lockpick_hotwire", "menu_confirm"]
        let qteLogits = Self.readFloat16Array1D(visOut.featureValue(for: "qte_logits")?.multiArrayValue, count: 4)
        let qteProbs = Self.softmax(qteLogits)
        var bestQteIdx = 0
        var bestQteProb = qteProbs[0]
        for i in 1..<4 where qteProbs[i] > bestQteProb {
            bestQteProb = qteProbs[i]
            bestQteIdx = i
        }
        let qteClass: V3QTEClass
        if bestQteIdx > 0 && bestQteProb >= 0.45 {
            switch bestQteIdx {
            case 1: qteClass = .doorPrompt
            case 2: qteClass = .lockpickHotwire
            case 3: qteClass = .menuConfirm
            default: qteClass = .none
            }
        } else {
            qteClass = .none
        }

        // 3. Vision nav_aux [nav_steer, has_gps, road_cx, stuck_prob]
        let navAux = Self.readFloat16Array1D(visOut.featureValue(for: "nav_aux")?.multiArrayValue, count: 4)
        let navSteerAux = max(-1.0, min(1.0, navAux[0]))
        let hasGpsAux = navAux[1] > 0.5
        let visionStuckProb = Self.sigmoid(navAux[3])

        let detections: [V3DetBox] = rawDetections.map { box in
            let egoFlag: Bool
            if judgedState == .inVehicle {
                egoFlag = Self.isChaseCamEgoVehicleBox(box)
            } else {
                egoFlag = Self.isThirdPersonProtagonistBox(box)
            }
            guard egoFlag else { return box }
            return V3DetBox(
                label: box.label,
                classIndex: box.classIndex,
                cx: box.cx, cy: box.cy, w: box.w, h: box.h,
                confidence: box.confidence,
                isEgo: true
            )
        }

        let vehicleFrameDepth = Self.projectToVehicleFrame(
            arrowDetected: minimapNav.arrowDetected,
            arrowHeadingDeg: minimapNav.arrowHeadingDeg,
            arrowConfidence: minimapNav.arrowConfidence,
            corridorDepth9: corridorDepth9,
            corridorRoad9: corridorRoad9,
            poleProx9: poleProx9,
            depthClearanceLCR: [clearL, clearC, clearR],
            upperHoodLCR: [uClearL, uClearC, uClearR],
            pillarCenterProx: pillarCenterProx,
            depthArr: depthArr
        )

        return V3S1Perception(
            state: judgedState,
            stateProbs13: emaProbs,
            activeStates: activeStates,
            qte: qteClass,
            qteConfidence: bestQteProb,
            depthClearanceLeft: clearL,
            depthClearanceCenter: clearC,
            depthClearanceRight: clearR,
            upperHoodClearanceLeft: uClearL,
            upperHoodClearanceCenter: uClearC,
            upperHoodClearanceRight: uClearR,
            corridorDepth9: corridorDepth9,
            lowerWingDepthLR: lowerWingDepthLR,
            corridorRoad9: corridorRoad9,
            poleProx9: poleProx9,
            pillarCenterProx: pillarCenterProx,
            minimapNavSteer: minimapNavSteer,
            minimapGpsConf: minimapGpsConf,
            minimapNav: minimapNav,
            rawFrameDiff: rawFrameDiff,
            minimapDiff: minimapDiff,
            lane: laneSnap,
            traffic: trafficSnap,
            route: minimapNav.route,
            minimapGeo: minimapNav.minimapGeo,
            roadCenterX: semStats.roadCx,
            hasRoad: semStats.hasRoad,
            roadFrac: semStats.roadFrac,
            vehFrac: semStats.vehFrac,
            lowerCenterVehFrac: semStats.lowerCenterVehFrac,
            waterFrac: semStats.waterFrac,
            skyFrac: semStats.skyFrac,
            protagonistStandingVisible: protagonistStandingVisible,
            bottomRightPromptBrightFrac: bottomRightPromptBrightFrac,
            navSteerAux: navSteerAux,
            hasGpsAux: hasGpsAux,
            visionStuckProb: visionStuckProb,
            nearestVehicle: nearestVeh,
            detections: detections,
            motionEma: motionEma,
            isDuplicateFrame: isDup,
            visionMs: visionMs,
            preprocessGpuMs: preprocessGpuMs,
            vehicleFrameDepth: vehicleFrameDepth
        )
    }

    /// Chase-cam horizontal FOV (`72°` -> half-FOV `36°`, `tan(36°) ≈ 0.7265425`).
    public static let chaseCamHalfFovDeg: Double = 36.0
    public static let chaseCamTanHalfFov: Double = tan(36.0 * Double.pi / 180.0)

    /// Exact camera-bin azimuth offsets (`atan((u_j - 0.5) * 2 * tan(36°))`) for camera 9-bin centers `u_j = 0.10 + 0.10 * j`:
    /// guarantees exact identity at `θ = 0°` (`u_k == u_j`) and exact center-ray pinhole projection `u_4 = 0.5 + tan(θ)/(2*tan(36°))`!
    private static let vehicleBinPhiDeg9: [Double] = (0..<9).map { k in
        let u = 0.10 + 0.10 * Double(k)
        return atan((u - 0.5) * 2.0 * tan(36.0 * Double.pi / 180.0)) * 180.0 / Double.pi
    }

    /// Projects camera-frame 9-bin corridors and 3-zone clearances into the vehicle's actual nose heading frame
    /// (`arrowHeadingDeg`: camera-up `0°`, `+` = right of screen center, `-` = left of screen center, `|θ| > 115°` = facing camera).
    public static func projectToVehicleFrame(
        arrowDetected: Bool,
        arrowHeadingDeg: Double,
        arrowConfidence: Double,
        corridorDepth9: [Double],
        corridorRoad9: [Double],
        poleProx9: [Double],
        depthClearanceLCR: [Double],
        upperHoodLCR: [Double],
        pillarCenterProx: Double,
        depthArr: MLMultiArray? = nil
    ) -> V3VehicleFrameDepthSnapshot {
        let safeCamDepth9: [Double] = (corridorDepth9.count == 9 ? corridorDepth9 : Array(repeating: 0.85, count: 9)).map {
            $0.isFinite ? max(0.0, min(1.0, $0)) : 0.85
        }
        let safeCamRoad9: [Double] = (corridorRoad9.count == 9 ? corridorRoad9 : Array(repeating: 0.5, count: 9)).map {
            $0.isFinite ? max(0.0, min(1.0, $0)) : 0.5
        }
        let safeCamPole9: [Double] = (poleProx9.count == 9 ? poleProx9 : Array(repeating: 0.0, count: 9)).map {
            $0.isFinite ? max(0.0, min(1.0, $0)) : 0.0
        }
        let safeClearLCR: [Double] = (depthClearanceLCR.count == 3 ? depthClearanceLCR : [0.85, 0.85, 0.85]).map {
            $0.isFinite ? max(0.0, min(1.0, $0)) : 0.85
        }
        let safeUpperLCR: [Double] = (upperHoodLCR.count == 3 ? upperHoodLCR : [0.85, 0.85, 0.85]).map {
            $0.isFinite ? max(0.0, min(1.0, $0)) : 0.85
        }
        let safePillarC = pillarCenterProx.isFinite ? max(0.0, min(1.0, pillarCenterProx)) : 0.0

        let cleanConf = arrowConfidence.isFinite ? max(0.0, min(1.0, arrowConfidence)) : 0.0
        let cleanHeading = arrowHeadingDeg.isFinite ? Self.wrapDegrees180(arrowHeadingDeg) : 0.0
        let trustedArrow = arrowDetected && cleanConf >= 0.40
        let thetaEff = trustedArrow ? cleanHeading : 0.0
        let absTheta = abs(thetaEff)
        let facingCamera = trustedArrow && absTheta > 115.0
        let friendlyForward = trustedArrow && absTheta <= 22.0

        // Smooth trust ramp: 1.0 for |θ| <= 22°, linear 1.0 -> 0.0 over 22°..42°, 0.0 for |θ| > 42°
        let trust: Double
        if absTheta <= 22.0 {
            trust = 1.0
        } else if absTheta >= 42.0 {
            trust = 0.0
        } else {
            trust = (42.0 - absTheta) / 20.0
        }
        let depthValid = trust >= 0.35

        let tanHalf = Self.chaseCamTanHalfFov
        let halfFov = Self.chaseCamHalfFovDeg
        let noseNormX: Double = {
            if absTheta < 80.0 {
                let raw = 0.5 + tan(thetaEff * Double.pi / 180.0) / (2.0 * tanHalf)
                return raw.isFinite ? max(-2.0, min(3.0, raw)) : 0.5
            }
            return thetaEff >= 0.0 ? 3.0 : -2.0
        }()

        // Exact zero-heading fast path (bit-exact identity with camera frame!)
        if !trustedArrow || absTheta < 0.25 {
            return V3VehicleFrameDepthSnapshot(
                arrowDetected: arrowDetected,
                arrowHeadingDeg: cleanHeading,
                arrowConfidence: cleanConf,
                arrowFacingCamera: facingCamera,
                cameraFriendlyForward: friendlyForward,
                carHeadingDepthValid: true,
                carHeadingDepthTrust: 1.0,
                carNoseNormX: 0.5,
                carDepth9: safeCamDepth9,
                carRoad9: safeCamRoad9,
                carPoleProx9: safeCamPole9,
                carBinVisible9: Array(repeating: true, count: 9),
                carClearanceLCR: safeClearLCR,
                carUpperClearC: safeUpperLCR[1],
                carPillarCenterProx: safePillarC
            )
        }

        @inline(__always)
        func sampleLinear9(_ arr: [Double], u: Double, xMin: Double, xMax: Double) -> Double {
            let binW = (xMax - xMin) / 9.0
            let firstCenter = xMin + 0.5 * binW
            let pos = max(0.0, min(8.0, (u - firstCenter) / binW))
            let lo = Int(floor(pos))
            let hi = min(8, lo + 1)
            let frac = pos - Double(lo)
            let v = arr[lo] * (1.0 - frac) + arr[hi] * frac
            return v.isFinite ? max(0.0, min(1.0, v)) : 0.5
        }

        var carDepth9 = Array(repeating: 0.5, count: 9)
        var carRoad9 = Array(repeating: 0.0, count: 9)
        var carPole9 = Array(repeating: 0.0, count: 9)
        var carVis9 = Array(repeating: false, count: 9)

        for k in 0..<9 {
            let alpha = Self.wrapDegrees180(thetaEff + Self.vehicleBinPhiDeg9[k])
            // Strict front-hemisphere & FOV check (`abs(alpha) <= halfFov` prevents `tan(180°)=0` back-projection aliasing!)
            if abs(alpha) <= halfFov {
                let u = max(0.0, min(1.0, 0.5 + tan(alpha * Double.pi / 180.0) / (2.0 * tanHalf)))
                carDepth9[k] = sampleLinear9(safeCamDepth9, u: u, xMin: 0.05, xMax: 0.95)
                carRoad9[k] = sampleLinear9(safeCamRoad9, u: u, xMin: 0.05, xMax: 0.95)
                carPole9[k] = sampleLinear9(safeCamPole9, u: u, xMin: 0.10, xMax: 0.90)
                carVis9[k] = true
            }
        }

        var carClearLCR: [Double] = [0.5, 0.5, 0.5]
        var carUpperC: Double = 0.5
        var carPillarC: Double = 0.0

        if depthValid {
            if let dArr = depthArr, dArr.dataType == .float16, dArr.shape.count >= 2 {
                let rank = dArr.shape.count
                let dh = dArr.shape[rank - 2].intValue
                let dw = dArr.shape[rank - 1].intValue
                if dh >= 16, dw >= 32 {
                    let sH = dArr.strides[rank - 2].intValue
                    let sW = dArr.strides[rank - 1].intValue
                    let dPtr = dArr.dataPointer.bindMemory(to: Float16.self, capacity: dArr.count)
                    // Exact match to `compute3ZoneDepthClearance`: y in [46%..76%], 0.72*mean + 0.28*max, x-width 0.24 around carNoseNormX!
                    // Guarantees 100% continuity across |θ| = 0.25° and avoids ego bumper/trunk (y >= 0.77).
                    @inline(__always)
                    func sampleZoneMeanMax(u0: Double, u1: Double, yFrac0: Double, yFrac1: Double) -> Double? {
                        let cu0 = max(0.0, min(1.0, u0))
                        let cu1 = max(0.0, min(1.0, u1))
                        guard cu1 - cu0 >= 0.04 else { return nil }
                        let ix0 = max(0, min(dw - 1, Int(cu0 * Double(dw))))
                        let ix1 = max(ix0 + 1, min(dw, Int(cu1 * Double(dw))))
                        let iy0 = max(0, min(dh - 1, Int(yFrac0 * Double(dh))))
                        let iy1 = max(iy0 + 1, min(dh, Int(yFrac1 * Double(dh))))
                        var sum = 0.0
                        var maxV = 0.0
                        var cnt = 0
                        var y = iy0
                        while y < iy1 {
                            let row = y * sH
                            var x = ix0
                            while x < ix1 {
                                let raw = Double(dPtr[row + x * sW])
                                let c = raw.isFinite ? max(0.0, min(1.0, raw)) : 0.0
                                sum += c
                                if c > maxV { maxV = c }
                                cnt &+= 1
                                x &+= 2
                            }
                            y &+= 2
                        }
                        guard cnt >= 4 else { return nil }
                        let effDisp = 0.72 * (sum / Double(cnt)) + 0.28 * maxV
                        return max(0.0, min(1.0, 1.0 - effDisp))
                    }
                    // Exact match to `computeUpperHoodDepthClearance`: y in [30%..55%], 85th percentile disparity!
                    @inline(__always)
                    func sampleUpperHoodP85(u0: Double, u1: Double) -> Double? {
                        let cu0 = max(0.0, min(1.0, u0))
                        let cu1 = max(0.0, min(1.0, u1))
                        guard cu1 - cu0 >= 0.04 else { return nil }
                        let ix0 = max(0, min(dw - 1, Int(cu0 * Double(dw))))
                        let ix1 = max(ix0 + 1, min(dw, Int(cu1 * Double(dw))))
                        let iy0 = max(0, min(dh - 1, Int(0.30 * Double(dh))))
                        let iy1 = max(iy0 + 1, min(dh, Int(0.55 * Double(dh))))
                        var hist = [Int](repeating: 0, count: 256)
                        var cnt = 0
                        var y = iy0
                        while y < iy1 {
                            let row = y * sH
                            var x = ix0
                            while x < ix1 {
                                let raw = Float(dPtr[row + x * sW])
                                let c = raw.isFinite ? (raw < 0 ? 0 : (raw > 1 ? 1 : raw)) : 0
                                hist[min(255, Int(c * 255.0 + 0.5))] &+= 1
                                cnt &+= 1
                                x &+= 2
                            }
                            y &+= 2
                        }
                        guard cnt >= 4 else { return nil }
                        let target = min(cnt - 1, (cnt * 85) / 100)
                        var acc = 0
                        for b in 0..<256 {
                            acc &+= hist[b]
                            if acc > target {
                                return max(0.0, min(1.0, 1.0 - Double(b) / 255.0))
                            }
                        }
                        return 0.5
                    }
                    let uN = noseNormX
                    let cL = sampleZoneMeanMax(u0: uN - 0.36, u1: uN - 0.12, yFrac0: 0.46, yFrac1: 0.76)
                    let cC = sampleZoneMeanMax(u0: uN - 0.12, u1: uN + 0.12, yFrac0: 0.46, yFrac1: 0.76)
                    let cR = sampleZoneMeanMax(u0: uN + 0.12, u1: uN + 0.36, yFrac0: 0.46, yFrac1: 0.76)
                    let uC = sampleUpperHoodP85(u0: uN - 0.12, u1: uN + 0.12)
                    carClearLCR = [cL ?? 0.5, cC ?? 0.5, cR ?? 0.5]
                    carUpperC = uC ?? 0.5
                }
            } else {
                func meanVisible(_ range: ClosedRange<Int>) -> Double {
                    var sum = 0.0, cnt = 0
                    for idx in range where carVis9[idx] { sum += carDepth9[idx]; cnt += 1 }
                    return cnt > 0 ? (sum / Double(cnt)) : 0.5
                }
                let cC: Double = {
                    var sum = 0.0, w = 0.0
                    if carVis9[4] { sum += carDepth9[4] * 2.0; w += 2.0 }
                    if carVis9[3] { sum += carDepth9[3]; w += 1.0 }
                    if carVis9[5] { sum += carDepth9[5]; w += 1.0 }
                    return w > 0 ? (sum / w) : 0.5
                }()
                carClearLCR = [meanVisible(0...2), cC, meanVisible(6...8)]
                let posU = max(0.0, min(2.0, (noseNormX - 0.20) / 0.30))
                let loU = Int(floor(posU))
                let hiU = min(2, loU + 1)
                let fU = posU - Double(loU)
                carUpperC = max(0.0, min(1.0, safeUpperLCR[loU] * (1.0 - fU) + safeUpperLCR[hiU] * fU))
            }

            let p4 = carVis9[4] ? carPole9[4] : 0.0
            let p3 = carVis9[3] ? carPole9[3] * 0.85 : 0.0
            let p5 = carVis9[5] ? carPole9[5] * 0.85 : 0.0
            carPillarC = max(p4, max(p3, p5))
        }

        return V3VehicleFrameDepthSnapshot(
            arrowDetected: arrowDetected,
            arrowHeadingDeg: cleanHeading,
            arrowConfidence: cleanConf,
            arrowFacingCamera: facingCamera,
            cameraFriendlyForward: friendlyForward,
            carHeadingDepthValid: depthValid,
            carHeadingDepthTrust: trust,
            carNoseNormX: noseNormX,
            carDepth9: carDepth9,
            carRoad9: carRoad9,
            carPoleProx9: carPole9,
            carBinVisible9: carVis9,
            carClearanceLCR: carClearLCR,
            carUpperClearC: carUpperC,
            carPillarCenterProx: carPillarC
        )
    }

    /// BEV V3.8j (#2647): High-confidence standing 3rd-person protagonist bounding box in center foreground
    /// (e.g. `人 96`, `cx∈[0.35..0.55], y∈[0.30..0.99]`) — physically impossible while seated inside a car cabin!
    public static func isStandingProtagonistBox(_ box: V3DetBox) -> Bool {
        let isPerson = (box.classIndex == 1 || box.label.lowercased() == "person")
        guard isPerson,
              box.confidence.isFinite, box.cx.isFinite, box.cy.isFinite, box.h.isFinite else {
            return false
        }
        let y2 = box.cy + 0.5 * box.h
        return box.confidence >= 0.50
            && box.h >= 0.35
            && abs(box.cx - 0.50) <= 0.25
            && y2 >= 0.72
    }

    /// BEV V3.8j (#2647): Combined standing-protagonist detector fusing CenterNet/YOLO `person` box
    /// and SemSeg `Person` (class 7) torso + lower-ego hips/legs coverage (`x∈[30%..70%], y∈[32%..96%]` & `y∈[58%..96%]`).
    public static func isStandingProtagonistVisible(
        detections: [V3DetBox],
        egoPersonFrac: Double = 0.0,
        lowerEgoPersonFrac: Double = 0.0
    ) -> Bool {
        if detections.contains(where: { Self.isStandingProtagonistBox($0) }) {
            return true
        }
        let ep = egoPersonFrac.isFinite ? egoPersonFrac : 0.0
        let lep = lowerEgoPersonFrac.isFinite ? lowerEgoPersonFrac : 0.0
        return ep >= 0.16 && lep >= 0.12
    }

    public static func classifyPrimaryS1State(
        probs: [Double],
        waterSustainedFrames: Int,
        roadFrac: Double,
        vehFrac: Double,
        lowerCenterVehFrac: Double,
        nearestVehArea: Double,
        depthClearanceCenter: Double,
        wasInVehicle: Bool = false,
        ruleHints: V3RuleHints,
        protagonistStandingVisible: Bool = false,
        minimapDiff: Double = 0.0,
        motionEma: Double = 0.0,
        flowMagMean: Double = 0.0,
        r2Norm: Double = 0.0,
        l2Norm: Double = 0.0,
        cameraPitchDeg: Double = 0.0,
        skyFrac: Double = 0.0,
        waterFrac: Double = 0.0,
        prevPhysSpeedMps: Double = 0.0,
        minimapGeoWaterMax: Double = 0.0,
        minimapGeoRoadAhead: Double = 0.0,
        minimapGeoLandConf: Double = 0.0,
        minimapGeoWaterAllFull: Bool = false,
        recentDryRoadOnTarmac: Bool = false,
        bevWaterCells: Int = 0
    ) -> V3S1State {
        guard probs.count >= 13 else { return .unknown }
        // Priority hierarchy: non-interactive / critical overlays first
        if probs[2] >= 0.55 { return .loading }
        // Anti-FP Cutscene Guard: real GTA 6 cutscenes NEVER display the bottom-left minimap!
        if probs[9] >= 0.55 && !ruleHints.minimapVisible { return .cutscene }
        if probs[8] >= 0.55 { return .busted }
        // Anti-FP Menu/Map Guard (#79/#80): if live gameplay minimap is visible & DirectCV says NOT paused menu, never hijack as menu!
        // Exception: overwhelming full-screen menu/map confidence (>=88% with in_vehicle<15% & on_foot<15%) ALWAYS wins
        // over false-positive green icons in the bottom-left of the Explore/Map screen!
        let overwhelmingMap = (probs[1] >= 0.88 && probs[3] < 0.15 && probs[4] < 0.15)
        let overwhelmingMenu = (probs[0] >= 0.88 && probs[3] < 0.15 && probs[4] < 0.15)
        let liveGameplayMinimapGuard = ruleHints.minimapVisible && !ruleHints.cvIsPausedMenu
        if overwhelmingMap || (probs[1] >= 0.52 && !liveGameplayMinimapGuard) { return .map }
        if overwhelmingMenu || (probs[0] >= 0.52 && !liveGameplayMinimapGuard) || (ruleHints.cvIsPausedMenu && !ruleHints.minimapVisible) { return .menu }
        if probs[10] >= 0.55 { return .inCombat }

        // BEV V3.8j (#2647/#2652) / V3.8l (#2810): Hard On-Foot Protagonist-Standing & NPC-Interaction OCR Veto against false `.inVehicle`!
        // High-speed driving accepts `minimapRoadScroll` (`minimapVisible && flowMag >= 0.0022`) OR `prevPhysSpeedMps >= 8.0`
        // (NEVER requires `flowMag >= 0.035` on uniform sunlit concrete where E329 c02 hit `23.7 m/s` with `flowMag=0.0103`!).
        let mmD = minimapDiff.isFinite ? minimapDiff : 0.0
        let motE = motionEma.isFinite ? motionEma : 0.0
        let flowM = flowMagMean.isFinite ? flowMagMean : 0.0
        let r2N = r2Norm.isFinite ? r2Norm : 0.0
        let l2N = l2Norm.isFinite ? l2Norm : 0.0
        let prevSpd = prevPhysSpeedMps.isFinite ? max(0.0, prevPhysSpeedMps) : 0.0
        let highSpeedFlowOrScroll = (r2N >= 0.25 && l2N < 0.10 && mmD >= 3.2 && motE >= 5.5
            && (flowM >= 0.035 || (ruleHints.minimapVisible && flowM >= 0.0022)))
        let verifiedHighSpeedDriving = highSpeedFlowOrScroll || (wasInVehicle && prevSpd >= 8.0 && l2N < 0.10)
        let hardOnFootVeto = (protagonistStandingVisible || ruleHints.isOnFootNpcPrompt) && !verifiedHighSpeedDriving

        // Verified In-Vehicle Guard (Base S1 + Hysteresis + Stage-1 Modular RuleEngine Perception Overrides!)
        // Require `minimapVisible` (or strong neural `in_vehicle >= 0.65`) so Photo Mode / sub-menus with a car in the background NEVER hijack as driving!
        let strongLowerEgoCar = ruleHints.minimapVisible && (lowerCenterVehFrac >= 0.22 && roadFrac >= 0.25 && probs[3] >= 0.42 && probs[3] >= probs[4])
        let stayInVehicleHysteresis = ruleHints.minimapVisible && wasInVehicle && (probs[3] >= 0.28 || lowerCenterVehFrac >= 0.08) && probs[4] < 0.65
        let verifiedInVehicle = !hardOnFootVeto && (
            strongLowerEgoCar
            || stayInVehicleHysteresis
            || (ruleHints.minimapVisible && (probs[3] >= 0.52) && (probs[3] >= probs[4]) && (lowerCenterVehFrac >= 0.08 || nearestVehArea >= 0.04))
        )
        if verifiedInVehicle { return .inVehicle }
        if ruleHints.isOnFootNpcPrompt && !verifiedHighSpeedDriving { return .onFoot }

        // Verified In-Water Guard (Fixes SegFormer 0-water class while blocking dry-wall/street, sky-zenith, & dry-concrete minimap FPs!):
        // BEV V3.8j (#2652) + V3.8l (#2810): Sky zenith (`camPitch>=10°` / `depth<=0.15` / `sky>=0.55 & water<0.05`)
        // OR dry city pavement (`waterFrac<0.03 && mgWaterMax<=0.01 && mgRoadAhead>=0.50 && mgLandConf>=0.70` w/o swim OCR) is NEVER ocean water!
        let camPitch = cameraPitchDeg.isFinite ? cameraPitchDeg : 0.0
        let skyF = skyFrac.isFinite ? skyFrac : 0.0
        let waterF = waterFrac.isFinite ? waterFrac : 0.0
        let mgWatMax = minimapGeoWaterMax.isFinite ? max(0.0, min(1.0, minimapGeoWaterMax)) : 0.0
        let mgRdAhead = minimapGeoRoadAhead.isFinite ? max(0.0, min(1.0, minimapGeoRoadAhead)) : 0.0
        let mgLConf = minimapGeoLandConf.isFinite ? max(0.0, min(1.0, minimapGeoLandConf)) : 0.0
        let wantedBlueFlashNotWater = !ruleHints.isWaterSwimPrompt
            && (waterF < 0.05)
            && (bevWaterCells == 0)
            && (minimapGeoWaterAllFull || (recentDryRoadOnTarmac && (mgWatMax <= 0.05 || mgRdAhead < 0.15)))
        let corroboratedWaterEvidence = ruleHints.isWaterSwimPrompt || (!wantedBlueFlashNotWater && mgWatMax >= 0.40)
        let skyZenithNotWater = !corroboratedWaterEvidence
            && ((camPitch >= 10.0) || (depthClearanceCenter <= 0.15) || (skyF >= 0.55 && waterF < 0.05))
        let dryLandNotWater = !ruleHints.isWaterSwimPrompt
            && (waterF < 0.03)
            && (mgWatMax <= 0.01)
            && ((mgRdAhead >= 0.15) || (mgLConf >= 0.40))
        if !skyZenithNotWater
            && !dryLandNotWater
            && !wantedBlueFlashNotWater
            && probs[5] >= 0.72
            && waterSustainedFrames >= 5
            && roadFrac < 0.06
            && vehFrac < 0.08
            && depthClearanceCenter > 0.28 {
            return .inWater
        }

        if probs[4] >= 0.45 { return .onFoot }
        if probs[11] >= 0.55 { return .indoors }
        return .onFoot
    }

    /// BEV V3.8c / V3.8j (#2647): State-switch debounce hysteresis (`frames` @ 60Hz):
    /// - Fast 2-frame switch for safety-critical overlays (`loading`/`cutscene`/`busted`/`menu`/`map`)
    /// - On foot, `L2` is Aim/Focus on NPC (NEVER car brake/reverse!): NEVER fast-track `on_foot -> in_vehicle` on `L2`!
    ///   Require clean forward throttle (`r2 >= 0.25 && l2 < 0.15`) for 3-frame boarding confirmation, or sustained `18` frames (`~300ms`).
    /// - Standard 3-frame switch for all other transitions.
    public static func requiredS1HysteresisFrames(
        from current: V3S1State,
        to candidate: V3S1State,
        r2Norm: Double = 0.0,
        l2Norm: Double = 0.0
    ) -> Int {
        if candidate == .loading || candidate == .cutscene || candidate == .busted || candidate == .menu || candidate == .map {
            return 2
        }
        let r2 = r2Norm.isFinite ? r2Norm : 0.0
        let l2 = l2Norm.isFinite ? l2Norm : 0.0
        if current == .onFoot && candidate == .inVehicle {
            let cleanThrottleActive = (r2 >= 0.25 && l2 < 0.15)
            return cleanThrottleActive ? 3 : 18
        }
        return 3
    }

    /// BEV V3.8c: ±15° Schmitt hysteresis around the ±180° rear-facing GPS seam (`|turnDeg| > 165°`)
    /// so rear Pay 'n' Spray bearings jittering `-179° <-> +179°` never oscillate `-0.95 <-> +0.95`!
    public static func resolveUturnSign(correctedTurnDeg: Double, prevSign: Double) -> Double {
        let deg = correctedTurnDeg.isFinite ? correctedTurnDeg : 180.0
        if prevSign.isFinite && abs(prevSign) >= 0.5 && abs(deg) > 165.0 {
            return prevSign < 0.0 ? -1.0 : 1.0
        }
        return (deg < -1.0) ? -1.0 : 1.0
    }

    /// BEV V3.8c: Strict Pause/Map/Overlay mask for Stage-5.6.1 `egoOwnRedSuvRisk` (`#2486`).
    /// Prevents stale `ruleHints.minimapVisible == true` on GTA VI's translucent crimson Pause Menu (`E304 c01`: 188 frames,
    /// `arrowDetected=false, gpsConf=0, roadFrac=0.079`) from leaking `egoOwnRedSuvRisk = true`!
    public static func resolveEgoVehicleVisibilityMask(
        hasPixelBuffer: Bool,
        ruleMinimapVisible: Bool,
        cvIsPausedMenu: Bool,
        isMapSearchRunning: Bool,
        judgedState: V3S1State,
        rawProbs: [Double],
        arrowDetected: Bool,
        minimapGpsConf: Double,
        roadFrac: Double
    ) -> (minimapVisible: Bool, menuMasked: Bool) {
        let pMenu = rawProbs.count > 0 && rawProbs[0].isFinite ? rawProbs[0] : 0.0
        let pMap = rawProbs.count > 1 && rawProbs[1].isFinite ? rawProbs[1] : 0.0
        let gpsC = minimapGpsConf.isFinite ? minimapGpsConf : 0.0
        let rdF = roadFrac.isFinite ? roadFrac : 0.0
        let menuMasked = cvIsPausedMenu
            || isMapSearchRunning
            || judgedState == .menu
            || judgedState == .map
            || judgedState == .loading
            || judgedState == .cutscene
            || pMenu >= 0.52
            || pMap >= 0.52
        let minimapVisible: Bool
        if hasPixelBuffer {
            let livePixelMinimap = arrowDetected || gpsC >= 0.25
            let clearRoadGameplay = ruleMinimapVisible && rdF >= 0.12 && pMenu < 0.40 && pMap < 0.40
            minimapVisible = livePixelMinimap || clearRoadGameplay
        } else {
            minimapVisible = ruleMinimapVisible
        }
        return (minimapVisible, menuMasked)
    }

    /// BEV V3.8c: Export `route.destBearing` fallback into `s1.minimapNavSteer` when `destInMinimap && !gpsRouteDetected`
    /// so final ~30m Pay 'n' Spray bay approaches never drop steering to `0.0` when the Mint-Cyan GPS tail shortens!
    public static func resolveMinimapNavSteer(_ minimapNav: V3MinimapNavSnapshot) -> Double {
        if minimapNav.gpsRouteDetected {
            return minimapNav.correctedNavSteer
        }
        if minimapNav.route.destInMinimap && minimapNav.route.destBearing.isFinite {
            return max(-1.0, min(1.0, minimapNav.route.destBearing))
        }
        return 0.0
    }

    /// Identifies a third-person on-foot protagonist detection centered in the lower-middle frame.
    public static func isThirdPersonProtagonistBox(_ box: V3DetBox) -> Bool {
        box.classIndex == 1
            && box.cx >= 0.30 && box.cx <= 0.68
            && box.cy >= 0.42 && box.cy <= 0.92
            && box.h >= 0.18
    }

    /// Identifies the chase-cam ego vehicle centered in the bottom frame.
    public static func isChaseCamEgoVehicleBox(_ box: V3DetBox) -> Bool {
        box.classIndex == 0
            && box.confidence >= 0.35
            && box.cx >= 0.34 && box.cx <= 0.66
            && box.cy >= 0.60
            && (box.w * box.h) >= 0.075
    }

    public static func compute3ZoneDepthClearance(
        _ depthArr: MLMultiArray?,
        semArr: MLMultiArray? = nil,
        excludeEgoProtagonist: Bool = false,
        egoProtagonistBox: V3DetBox? = nil
    ) -> (Double, Double, Double) {
        guard let arr = depthArr else { return (0.85, 0.85, 0.85) }
        let ptr = arr.dataPointer.bindMemory(to: Float16.self, capacity: arr.count)
        let sH = arr.strides.count >= 4 ? arr.strides[2].intValue : Self.semW
        let sW = arr.strides.count >= 4 ? arr.strides[3].intValue : 1

        let hasSem = excludeEgoProtagonist && (semArr?.strides.count ?? 0) >= 4
        let semPtr = hasSem ? semArr!.dataPointer.bindMemory(to: Float16.self, capacity: semArr!.count) : nil
        let semSC = hasSem ? semArr!.strides[1].intValue : 0
        let semSH = hasSem ? semArr!.strides[2].intValue : 0
        let semSW = hasSem ? semArr!.strides[3].intValue : 1

        // Third-person protagonist silhouette window (center-lower camera body)
        let egoX0 = Int(Double(Self.semW) * 0.30)
        let egoX1 = Int(Double(Self.semW) * 0.68)
        let egoY0 = Int(Double(Self.semH) * 0.42)
        let egoY1 = Int(Double(Self.semH) * 0.88)

        // Optional CenterNet protagonist torso mask (inner 84% of detected protagonist box)
        let boxX0: Int
        let boxX1: Int
        let boxY0: Int
        let boxY1: Int
        if excludeEgoProtagonist, let b = egoProtagonistBox {
            boxX0 = max(egoX0, Int(Double(Self.semW) * (b.cx - b.w * 0.42)))
            boxX1 = min(egoX1, Int(Double(Self.semW) * (b.cx + b.w * 0.42)))
            boxY0 = max(egoY0, Int(Double(Self.semH) * (b.cy - b.h * 0.44)))
            boxY1 = min(egoY1, Int(Double(Self.semH) * (b.cy + b.h * 0.44)))
        } else {
            boxX0 = 0; boxX1 = 0; boxY0 = 0; boxY1 = 0
        }

        // Forward hazard band: y in [46% .. 76%] of frame (above ego hood/bumper, below sky)
        let y0 = Int(Double(Self.semH) * 0.46) // 66
        let y1 = Int(Double(Self.semH) * 0.76) // 109
        // Sample every 2nd pixel for blazing speed (~0.05ms on CPU)
        func zoneClearance(xStart: Int, xEnd: Int) -> Double {
            var closeSum = 0.0
            var count = 0
            var maxClose = 0.0
            var rawSum = 0.0
            var rawCount = 0
            var rawMax = 0.0
            var y = y0
            while y < y1 {
                let rowBase = y * sH
                let sRowBase = y * semSH
                var x = xStart
                while x < xEnd {
                    let v = max(0.0, min(1.0, Double(ptr[rowBase + x * sW])))
                    rawSum += v
                    if v > rawMax { rawMax = v }
                    rawCount += 1

                    var isEgoPixel = false
                    if excludeEgoProtagonist && x >= egoX0 && x < egoX1 && y >= egoY0 && y < egoY1 {
                        if boxX1 > boxX0 && x >= boxX0 && x < boxX1 && y >= boxY0 && y < boxY1 {
                            isEgoPixel = true
                        } else if let sp = semPtr {
                            let pxBase = sRowBase + x * semSW
                            var bestC = 0
                            var bestV = sp[pxBase]
                            for c in 1..<Self.semC {
                                let sv = sp[c * semSC + pxBase]
                                if sv > bestV {
                                    bestV = sv
                                    bestC = c
                                }
                            }
                            if bestC == 7 { // Person class inside 3rd-person protagonist zone
                                isEgoPixel = true
                            }
                        }
                    }

                    if !isEgoPixel {
                        closeSum += v
                        if v > maxClose { maxClose = v }
                        count += 1
                    }
                    x += 2
                }
                y += 2
            }
            // Use unmasked pixels whenever at least 15% of the zone remains outside the protagonist silhouette
            if count >= max(8, rawCount / 7) {
                let meanDisp = closeSum / Double(count)
                let effDisp = 0.72 * meanDisp + 0.28 * maxClose
                return max(0.0, min(1.0, 1.0 - effDisp))
            }
            guard rawCount > 0 else { return 0.85 }
            let meanDisp = rawSum / Double(rawCount)
            let effDisp = 0.72 * meanDisp + 0.28 * rawMax
            return max(0.0, min(1.0, 1.0 - effDisp))
        }

        // Left [14%..38%], Center [38%..62%], Right [62%..86%]
        let xL0 = Int(Double(Self.semW) * 0.14)
        let xL1 = Int(Double(Self.semW) * 0.38)
        let xC1 = Int(Double(Self.semW) * 0.62)
        let xR1 = Int(Double(Self.semW) * 0.86)
        return (
            zoneClearance(xStart: xL0, xEnd: xL1),
            zoneClearance(xStart: xL1, xEnd: xC1),
            zoneClearance(xStart: xC1, xEnd: xR1)
        )
    }

    /// Pure-CPU Upper-Hood 3-Sector Depth Clearance (`y in [30%..55%]`, 85th percentile disparity).
    /// Strictly above ego vehicle roof so chase-cam car bodies never contaminate forward clearance.
    public static func computeUpperHoodDepthClearance(_ depthArr: MLMultiArray?) -> (Double, Double, Double) {
        guard let arr = depthArr else { return (0.85, 0.85, 0.85) }
        let ptr = arr.dataPointer.bindMemory(to: Float16.self, capacity: arr.count)
        let sH = arr.strides.count >= 4 ? arr.strides[2].intValue : Self.semW
        let sW = arr.strides.count >= 4 ? arr.strides[3].intValue : 1

        let y0 = Int(Double(Self.semH) * 0.30) // 43
        let y1 = Int(Double(Self.semH) * 0.55) // 79
        func zoneP85Clearance(xStart: Int, xEnd: Int) -> Double {
            var vals: [Double] = []
            vals.reserveCapacity(400)
            var y = y0
            while y < y1 {
                let rowBase = y * sH
                var x = xStart
                while x < xEnd {
                    vals.append(max(0.0, min(1.0, Double(ptr[rowBase + x * sW]))))
                    x += 2
                }
                y += 2
            }
            guard !vals.isEmpty else { return 0.85 }
            vals.sort()
            let idx = min(vals.count - 1, (vals.count * 85) / 100)
            return max(0.0, min(1.0, 1.0 - vals[idx]))
        }

        let x0 = Int(Double(Self.semW) * 0.10)
        let x1 = Int(Double(Self.semW) * 0.37)
        let x2 = Int(Double(Self.semW) * 0.63)
        let x3 = Int(Double(Self.semW) * 0.90)
        return (
            zoneP85Clearance(xStart: x0, xEnd: x1),
            zoneP85Clearance(xStart: x1, xEnd: x2),
            zoneP85Clearance(xStart: x2, xEnd: x3)
        )
    }

    // MARK: - 3-in-1 Corridor Fusion Sensors (Pure CPU, 0% Metal GPU)

    /// Pure-CPU 9-bin upper-hood depth clearance (`y in [30%..55%]`, 9 equal horizontal bins spanning `x in [5%..95%]`).
    /// For each bin computes 85th-percentile clearance `clamp(1.0 - p85_nearness, 0.0, 1.0)`.
    /// Returns `9 × 0.85` when `depthArr` is nil or malformed.
    public static func computeCorridorDepth9(_ depthArr: MLMultiArray?) -> [Double] {
        let fallback = Array(repeating: 0.85, count: 9)
        guard let arr = depthArr else { return fallback }
        let rank = arr.shape.count
        guard rank >= 2 else { return fallback }
        let h = arr.shape[rank - 2].intValue
        let w = arr.shape[rank - 1].intValue
        guard h >= 8, w >= 18 else { return fallback }
        let sH = arr.strides[rank - 2].intValue
        let sW = arr.strides[rank - 1].intValue

        let y0 = max(0, min(h - 1, Int(Double(h) * 0.30)))
        let y1 = max(y0 + 1, min(h, Int(Double(h) * 0.55)))
        let xMin = max(0, min(w - 9, Int(Double(w) * 0.05)))
        let xMax = max(xMin + 9, min(w, Int(Double(w) * 0.95)))
        let spanX = xMax - xMin
        let stepY = h >= 64 ? 2 : 1
        let stepX = w >= 90 ? 2 : 1

        func evalBins(_ readValue: (Int) -> Double) -> [Double] {
            var out = Array(repeating: 0.85, count: 9)
            var vals: [Double] = []
            vals.reserveCapacity(256)
            for b in 0..<9 {
                let bx0 = xMin + (b * spanX) / 9
                let bx1 = max(bx0 + 1, xMin + ((b + 1) * spanX) / 9)
                vals.removeAll(keepingCapacity: true)
                var y = y0
                while y < y1 {
                    let rowBase = y * sH
                    var x = bx0
                    while x < bx1 {
                        let raw = readValue(rowBase + x * sW)
                        let nearness = raw.isFinite ? max(0.0, min(1.0, raw)) : 0.0
                        vals.append(nearness)
                        x += stepX
                    }
                    y += stepY
                }
                if !vals.isEmpty {
                    vals.sort()
                    let p85Idx = min(vals.count - 1, (vals.count * 85) / 100)
                    let clearance = 1.0 - vals[p85Idx]
                    out[b] = clearance.isFinite ? max(0.0, min(1.0, clearance)) : 0.85
                }
            }
            return out
        }

        switch arr.dataType {
        case .float16:
            let ptr = arr.dataPointer.bindMemory(to: Float16.self, capacity: arr.count)
            return evalBins { Double(ptr[$0]) }
        case .float32:
            let ptr = arr.dataPointer.bindMemory(to: Float.self, capacity: arr.count)
            return evalBins { Double(ptr[$0]) }
        case .double:
            let ptr = arr.dataPointer.bindMemory(to: Double.self, capacity: arr.count)
            return evalBins { ptr[$0] }
        default:
            return fallback
        }
    }

    /// Stage-5.6.3: Pure-CPU 2-wing lower front-fender corner depth clearance (`< 0.04 ms`, 0% GPU).
    /// Samples `y in [50%..72%]` on outer left wing `x in [4%..28%]` and outer right wing `x in [72%..96%]`
    /// (staying 100% clear of the center ego hood `x in [28%..72%]` and strictly above the bottom-left minimap `y >= 75.8%`).
    /// Computes `clamp(1.0 - p85_nearness, 0.0, 1.0)` for `[leftFenderClearance, rightFenderClearance]`; fallback `[0.85, 0.85]`.
    public static func computeLowerWingDepthLR(_ depthArr: MLMultiArray?) -> [Double] {
        let fallback = [0.85, 0.85]
        guard let arr = depthArr else { return fallback }
        let rank = arr.shape.count
        guard rank >= 2 else { return fallback }
        let h = arr.shape[rank - 2].intValue
        let w = arr.shape[rank - 1].intValue
        guard h >= 8, w >= 18 else { return fallback }
        let sH = arr.strides[rank - 2].intValue
        let sW = arr.strides[rank - 1].intValue

        let y0 = max(0, min(h - 1, Int(Double(h) * 0.50)))
        let y1 = max(y0 + 1, min(h, Int(Double(h) * 0.72)))
        let lx0 = max(0, min(w - 1, Int(Double(w) * 0.04)))
        let lx1 = max(lx0 + 1, min(w, Int(Double(w) * 0.28)))
        let rx0 = max(0, min(w - 1, Int(Double(w) * 0.72)))
        let rx1 = max(rx0 + 1, min(w, Int(Double(w) * 0.96)))
        let stepY = h >= 64 ? 2 : 1
        let stepX = w >= 90 ? 2 : 1
        let ranges = [(lx0, lx1), (rx0, rx1)]

        func evalWings(_ readValue: (Int) -> Double) -> [Double] {
            var out = [0.85, 0.85]
            var vals: [Double] = []
            vals.reserveCapacity(512)
            for (wi, r) in ranges.enumerated() {
                vals.removeAll(keepingCapacity: true)
                var y = y0
                while y < y1 {
                    let rowBase = y * sH
                    var x = r.0
                    while x < r.1 {
                        let raw = readValue(rowBase + x * sW)
                        let nearness = raw.isFinite ? max(0.0, min(1.0, raw)) : 0.0
                        vals.append(nearness)
                        x += stepX
                    }
                    y += stepY
                }
                if !vals.isEmpty {
                    vals.sort()
                    let p85Idx = min(vals.count - 1, (vals.count * 85) / 100)
                    let clearance = 1.0 - vals[p85Idx]
                    out[wi] = clearance.isFinite ? max(0.0, min(1.0, clearance)) : 0.85
                }
            }
            return out
        }

        switch arr.dataType {
        case .float16:
            let ptr = arr.dataPointer.bindMemory(to: Float16.self, capacity: arr.count)
            return evalWings { Double(ptr[$0]) }
        case .float32:
            let ptr = arr.dataPointer.bindMemory(to: Float.self, capacity: arr.count)
            return evalWings { Double(ptr[$0]) }
        case .double:
            let ptr = arr.dataPointer.bindMemory(to: Double.self, capacity: arr.count)
            return evalWings { ptr[$0] }
        default:
            return fallback
        }
    }

    /// Pure-CPU 9-bin SemSeg road-minus-obstacle score (`y in [38%..78%]`, 9 equal horizontal bins spanning `x in [5%..95%]`).
    /// Uses exact VisionV2_2 8-class SemSeg labels (`0=Other, 1=Sky, 2=Road, 3=Vehicle, 4=Wall/Bldg, 5=Vegetation, 6=Water, 7=Person`):
    /// `score = clamp(roadFrac - 0.8 * (vehicleFrac + sidewalkPenalty), 0.0, 1.0)` (masking bottom-left minimap `x < 24%, y >= 68%`).
    /// Returns `9 × 0.5` when `semArr` is nil or malformed.
    public static func computeCorridorRoad9(_ semArr: MLMultiArray?) -> [Double] {
        let fallback = Array(repeating: 0.5, count: 9)
        guard let arr = semArr else { return fallback }
        let rank = arr.shape.count
        guard rank >= 3 else { return fallback }
        let cCount = arr.shape[rank - 3].intValue
        let h = arr.shape[rank - 2].intValue
        let w = arr.shape[rank - 1].intValue
        guard cCount >= 4, h >= 8, w >= 18 else { return fallback }
        let numClasses = min(Self.semC, cCount)
        let sC = arr.strides[rank - 3].intValue
        let sH = arr.strides[rank - 2].intValue
        let sW = arr.strides[rank - 1].intValue

        let y0 = max(0, min(h - 1, Int(Double(h) * 0.38)))
        let y1 = max(y0 + 1, min(h, Int(Double(h) * 0.78)))
        let xMin = max(0, min(w - 9, Int(Double(w) * 0.05)))
        let xMax = max(xMin + 9, min(w, Int(Double(w) * 0.95)))
        let spanX = xMax - xMin
        let miniX = Int(Double(w) * 0.24)
        let miniY = Int(Double(h) * 0.68)
        let stepY = h >= 64 ? 2 : 1
        let stepX = w >= 90 ? 2 : 1

        func evalBins(_ argmaxClass: (Int) -> Int) -> [Double] {
            var out = Array(repeating: 0.5, count: 9)
            for b in 0..<9 {
                let bx0 = xMin + (b * spanX) / 9
                let bx1 = max(bx0 + 1, xMin + ((b + 1) * spanX) / 9)
                var roadHits = 0
                var vehicleHits = 0
                var obstacleHits = 0
                var otherHits = 0
                var total = 0
                var y = y0
                while y < y1 {
                    let rowBase = y * sH
                    var x = bx0
                    while x < bx1 {
                        if !(x < miniX && y >= miniY) {
                            let cls = argmaxClass(rowBase + x * sW)
                            total += 1
                            switch cls {
                            case 2: // Road
                                roadHits += 1
                            case 3: // Vehicle
                                vehicleHits += 1
                            case 4, 5, 6, 7: // Wall/Bldg, Vegetation, Water, Person
                                obstacleHits += 1
                            case 0: // Other (sidewalk/curb/median)
                                otherHits += 1
                            default: // 1 = Sky
                                break
                            }
                        }
                        x += stepX
                    }
                    y += stepY
                }
                if total > 0 {
                    let denom = Double(total)
                    let roadFrac = Double(roadHits) / denom
                    let vehicleFrac = Double(vehicleHits) / denom
                    let sidewalkPenalty = (Double(obstacleHits) + 0.25 * Double(otherHits)) / denom
                    let rawScore = roadFrac - 0.8 * (vehicleFrac + sidewalkPenalty)
                    out[b] = rawScore.isFinite ? max(0.0, min(1.0, rawScore)) : 0.5
                }
            }
            return out
        }

        switch arr.dataType {
        case .float16:
            let ptr = arr.dataPointer.bindMemory(to: Float16.self, capacity: arr.count)
            return evalBins { pxBase in
                var bestC = 0
                var bestV = ptr[pxBase]
                for c in 1..<numClasses {
                    let v = ptr[c * sC + pxBase]
                    if v > bestV { bestV = v; bestC = c }
                }
                return bestC
            }
        case .float32:
            let ptr = arr.dataPointer.bindMemory(to: Float.self, capacity: arr.count)
            return evalBins { pxBase in
                var bestC = 0
                var bestV = ptr[pxBase]
                for c in 1..<numClasses {
                    let v = ptr[c * sC + pxBase]
                    if v > bestV { bestV = v; bestC = c }
                }
                return bestC
            }
        case .double:
            let ptr = arr.dataPointer.bindMemory(to: Double.self, capacity: arr.count)
            return evalBins { pxBase in
                var bestC = 0
                var bestV = ptr[pxBase]
                for c in 1..<numClasses {
                    let v = ptr[c * sC + pxBase]
                    if v > bestV { bestV = v; bestC = c }
                }
                return bestC
            }
        default:
            return fallback
        }
    }

    /// Pure-CPU 9-bin thin-pole / concrete-pillar depth+roadSeg detector (`< 0.05 ms` CPU, 0% Metal GPU):
    /// Scans the windshield corridor (`y in [28%..62%]`, `x in [10%..90%]`) at full horizontal resolution (`stepX = 1`, `stepY = 2`)
    /// so thin 12px utility poles (`2..3 px` wide on `[144×256]` depth) are never skipped.
    /// Computes per-bin 95th-percentile near-depth proximity of NON-ROAD pixels (`softmax(sem)[2] < 0.35`, excluding ego SUV roof
    /// `class 3` at `y >= 54%, x in [34%..66%]` and on-foot protagonist torso `class 7`), plus `pillarCenterProx` across `[42%..58%]`.
    /// Returns `(9 × 0.0, 0.0)` when `depthArr` or `semArr` is nil or malformed.
    public static func computePoleProx9(
        _ depthArr: MLMultiArray?,
        semArr: MLMultiArray?,
        excludeEgoProtagonist: Bool = false
    ) -> (poleProx9: [Double], pillarCenterProx: Double) {
        let fallback = (Array(repeating: 0.0, count: 9), 0.0)
        guard let dArr = depthArr, let sArr = semArr else { return fallback }
        let dRank = dArr.shape.count
        let sRank = sArr.shape.count
        guard dRank >= 2, sRank >= 3 else { return fallback }

        let dH = dArr.shape[dRank - 2].intValue
        let dW = dArr.shape[dRank - 1].intValue
        let sC = sArr.shape[sRank - 3].intValue
        let sH = sArr.shape[sRank - 2].intValue
        let sW = sArr.shape[sRank - 1].intValue
        guard dH >= 8, dW >= 18, sC >= 4, sH >= 8, sW >= 18 else { return fallback }

        let numClasses = min(Self.semC, sC)
        let dSH = dArr.strides[dRank - 2].intValue
        let dSW = dArr.strides[dRank - 1].intValue
        let sSC = sArr.strides[sRank - 3].intValue
        let sSH = sArr.strides[sRank - 2].intValue
        let sSW = sArr.strides[sRank - 1].intValue
        let sameDims = (dH == sH && dW == sW)

        let y0 = max(0, min(dH - 1, Int(Double(dH) * 0.28)))
        let y1 = max(y0 + 1, min(dH, Int(Double(dH) * 0.62)))
        let xMin = max(0, min(dW - 9, Int(Double(dW) * 0.10)))
        let xMax = max(xMin + 9, min(dW, Int(Double(dW) * 0.90)))
        let spanX = xMax - xMin
        let stepY = dH >= 64 ? 2 : 1
        let stepX = 1 // Full horizontal resolution so thin 2px utility poles are never aliased out

        // Ego SUV roof mask (`class 3 = Vehicle` at bottom-center `y >= 54%, x in [34%..66%]`)
        let roofY0 = Int(Double(dH) * 0.54)
        let roofX0 = Int(Double(dW) * 0.34)
        let roofX1 = Int(Double(dW) * 0.66)
        // On-foot protagonist head/torso mask (`class 7 = Person` at `y >= 42%, x in [30%..68%]`)
        let egoPY0 = Int(Double(dH) * 0.42)
        let egoPX0 = Int(Double(dW) * 0.30)
        let egoPX1 = Int(Double(dW) * 0.68)
        // Central pillar strip (`x in [42%..58%]`)
        let centerStripX0 = Int(Double(dW) * 0.42)
        let centerStripX1 = Int(Double(dW) * 0.58)
        let minNonRoadHits = 3

        // Ultra-fast zero-closure `.float16` + `.float16` path (100% of live CoreML ANE frames: 0 escaping closures, 0 Array.sort!)
        if dArr.dataType == .float16 && sArr.dataType == .float16 {
            let dPtr = dArr.dataPointer.bindMemory(to: Float16.self, capacity: dArr.count)
            let sPtr = sArr.dataPointer.bindMemory(to: Float16.self, capacity: sArr.count)
            let roadThresholdSum: Float = (1.0 - 0.35) / 0.35
            let fastHighDiff: Float = logf(roadThresholdSum)
            let fastLowDiff: Float = logf(roadThresholdSum / Float(max(1, numClasses - 1)))

            var poleProx9 = Array(repeating: 0.0, count: 9)
            var binHist = [Int](repeating: 0, count: 256)
            var centerHist = [Int](repeating: 0, count: 256)
            var centerCount = 0

            binHist.withUnsafeMutableBufferPointer { bH in
                centerHist.withUnsafeMutableBufferPointer { cH in
                    guard let bPtr = bH.baseAddress, let cPtr = cH.baseAddress else { return }
                    for b in 0..<9 {
                        let bx0 = xMin + (b * spanX) / 9
                        let bx1 = max(bx0 + 1, xMin + ((b + 1) * spanX) / 9)
                        for k in 0..<256 { bPtr[k] = 0 }
                        var binCount = 0
                        var y = y0
                        while y < y1 {
                            let dRow = y * dSH
                            let sy = sameDims ? y : min(sH - 1, (y * sH) / dH)
                            let sRow = sy * sSH
                            var x = bx0
                            while x < bx1 {
                                let sx = sameDims ? x : min(sW - 1, (x * sW) / dW)
                                let pxBase = sRow + sx * sSW
                                let roadL = Float(sPtr[2 * sSC + pxBase])
                                var bestC = 2
                                var bestL = roadL
                                var maxOtherDiff: Float = -Float.greatestFiniteMagnitude
                                for c in 0..<numClasses where c != 2 {
                                    let v = Float(sPtr[c * sSC + pxBase])
                                    if v > bestL { bestL = v; bestC = c }
                                    let diff = v - roadL
                                    if diff > maxOtherDiff { maxOtherDiff = diff }
                                }
                                let isNonRoad: Bool
                                if maxOtherDiff > fastHighDiff {
                                    isNonRoad = true
                                } else if maxOtherDiff < fastLowDiff {
                                    isNonRoad = false
                                } else {
                                    var sumExp: Float = 0.0
                                    for c in 0..<numClasses where c != 2 {
                                        sumExp += expf(Float(sPtr[c * sSC + pxBase]) - roadL)
                                    }
                                    isNonRoad = (sumExp > roadThresholdSum)
                                }
                                if isNonRoad {
                                    let isEgoRoof = (bestC == 3 && y >= roofY0 && x >= roofX0 && x < roofX1)
                                    let isEgoPerson = (excludeEgoProtagonist && bestC == 7 && y >= egoPY0 && x >= egoPX0 && x < egoPX1)
                                    if !isEgoRoof && !isEgoPerson {
                                        let raw = Float(dPtr[dRow + x * dSW])
                                        let clamped = raw.isFinite ? (raw < 0.0 ? 0.0 : (raw > 1.0 ? 1.0 : raw)) : 0.0
                                        let bucket = min(255, Int(clamped * 255.0 + 0.5))
                                        bPtr[bucket] &+= 1
                                        binCount &+= 1
                                        if x >= centerStripX0 && x < centerStripX1 {
                                            cPtr[bucket] &+= 1
                                            centerCount &+= 1
                                        }
                                    }
                                }
                                x &+= stepX
                            }
                            y &+= stepY
                        }
                        if binCount >= minNonRoadHits {
                            let target = min(binCount - 1, (binCount * 95) / 100)
                            var acc = 0
                            for k in 0..<256 {
                                acc &+= bPtr[k]
                                if acc > target {
                                    poleProx9[b] = Double(k) / 255.0
                                    break
                                }
                            }
                        }
                    }
                    var centerStripProx = 0.0
                    if centerCount >= minNonRoadHits {
                        let target = min(centerCount - 1, (centerCount * 95) / 100)
                        var acc = 0
                        for k in 0..<256 {
                            acc &+= cPtr[k]
                            if acc > target {
                                centerStripProx = Double(k) / 255.0
                                break
                            }
                        }
                    }
                    poleProx9[4] = max(poleProx9[4], 0.0)
                    _ = centerStripProx
                }
            }
            var centerStripProx = 0.0
            if centerCount >= minNonRoadHits {
                let target = min(centerCount - 1, (centerCount * 95) / 100)
                var acc = 0
                for k in 0..<256 {
                    acc &+= centerHist[k]
                    if acc > target {
                        centerStripProx = Double(k) / 255.0
                        break
                    }
                }
            }
            let pillarCenterProx = max(poleProx9[4], centerStripProx)
            return (poleProx9, pillarCenterProx)
        }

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
            return fallback
        }

        // Exact softmax roadProb < 0.35 check (`sum_{c != 2} exp(L_c - L_2) > 1.857142857`), with fast bounds skipping exp() on >95% of pixels!
        // Also returns argmax class for ego SUV roof / ego protagonist filtering.
        let readSemClassAndIsNonRoad: (Int) -> (cls: Int, isNonRoad: Bool)
        let makeSemEval: (@escaping (Int) -> Double) -> ((Int) -> (Int, Bool)) = { readLogit in
            let roadThresholdSum = (1.0 - 0.35) / 0.35 // 1.857142857
            let fastHighDiff = log(roadThresholdSum) // +0.61904
            let fastLowDiff = log(roadThresholdSum / Double(max(1, numClasses - 1))) // ~ -1.327
            return { pxBase in
                let roadL = readLogit(2 * sSC + pxBase)
                var bestC = 2
                var bestL = roadL
                var maxOtherDiff = -Double.greatestFiniteMagnitude
                for c in 0..<numClasses where c != 2 {
                    let v = readLogit(c * sSC + pxBase)
                    if v > bestL { bestL = v; bestC = c }
                    let diff = v - roadL
                    if diff > maxOtherDiff { maxOtherDiff = diff }
                }
                if maxOtherDiff > fastHighDiff {
                    return (bestC, true)
                }
                if maxOtherDiff < fastLowDiff {
                    return (bestC, false)
                }
                var sumExp = 0.0
                for c in 0..<numClasses where c != 2 {
                    sumExp += exp(readLogit(c * sSC + pxBase) - roadL)
                }
                return (bestC, sumExp > roadThresholdSum)
            }
        }

        switch sArr.dataType {
        case .float16:
            let p = sArr.dataPointer.bindMemory(to: Float16.self, capacity: sArr.count)
            readSemClassAndIsNonRoad = makeSemEval { Double(p[$0]) }
        case .float32:
            let p = sArr.dataPointer.bindMemory(to: Float.self, capacity: sArr.count)
            readSemClassAndIsNonRoad = makeSemEval { Double(p[$0]) }
        case .double:
            let p = sArr.dataPointer.bindMemory(to: Double.self, capacity: sArr.count)
            readSemClassAndIsNonRoad = makeSemEval { p[$0] }
        default:
            return fallback
        }

        var poleProx9 = Array(repeating: 0.0, count: 9)
        var binVals: [Double] = []
        binVals.reserveCapacity(768)
        var centerVals: [Double] = []
        centerVals.reserveCapacity(1024)

        for b in 0..<9 {
            let bx0 = xMin + (b * spanX) / 9
            let bx1 = max(bx0 + 1, xMin + ((b + 1) * spanX) / 9)
            binVals.removeAll(keepingCapacity: true)
            var y = y0
            while y < y1 {
                let dRow = y * dSH
                let sy = sameDims ? y : min(sH - 1, (y * sH) / dH)
                let sRow = sy * sSH
                var x = bx0
                while x < bx1 {
                    let sx = sameDims ? x : min(sW - 1, (x * sW) / dW)
                    let (cls, isNonRoad) = readSemClassAndIsNonRoad(sRow + sx * sSW)
                    if isNonRoad {
                        let isEgoRoof = (cls == 3 && y >= roofY0 && x >= roofX0 && x < roofX1)
                        let isEgoPerson = (excludeEgoProtagonist && cls == 7 && y >= egoPY0 && x >= egoPX0 && x < egoPX1)
                        if !isEgoRoof && !isEgoPerson {
                            let raw = readDepth(dRow + x * dSW)
                            let nearness = raw.isFinite ? max(0.0, min(1.0, raw)) : 0.0
                            binVals.append(nearness)
                            if x >= centerStripX0 && x < centerStripX1 {
                                centerVals.append(nearness)
                            }
                        }
                    }
                    x += stepX
                }
                y += stepY
            }
            if binVals.count >= minNonRoadHits {
                binVals.sort()
                let p95Idx = min(binVals.count - 1, (binVals.count * 95) / 100)
                let v = binVals[p95Idx]
                poleProx9[b] = v.isFinite ? max(0.0, min(1.0, v)) : 0.0
            }
        }

        var centerStripProx = 0.0
        if centerVals.count >= minNonRoadHits {
            centerVals.sort()
            let p95Idx = min(centerVals.count - 1, (centerVals.count * 95) / 100)
            let v = centerVals[p95Idx]
            centerStripProx = v.isFinite ? max(0.0, min(1.0, v)) : 0.0
        }
        let pillarCenterProx = max(poleProx9[4], centerStripProx)
        return (poleProx9, pillarCenterProx)
    }

    // Precomputed 120-angle (3° step) unit vectors for blazing <0.05ms minimap arrow template matching
    private static let minimapAngleLUT120: [(deg: Double, ux: Double, uy: Double)] = (-60..<60).map { k in
        let deg = Double(k * 3)
        let rad = deg * Double.pi / 180.0
        return (deg, sin(rad), -cos(rad))
    }

    public static func wrapDegrees180(_ deg: Double) -> Double {
        var a = deg.truncatingRemainder(dividingBy: 360.0)
        if a > 180.0 { a -= 360.0 }
        if a <= -180.0 { a += 360.0 }
        return a
    }

    /// Pure-CPU Anti-Pool-Spoof geometric filter (`< 0.08 ms` CPU, 0% Metal GPU):
    /// Separates thin linear GPS route ribbons (`< 12%` minimap area, small inscribed thickness) from wide solid
    /// hotel swimming pools / ocean harbors using a 2-pass `(2, 3)` Chamfer distance transform morphological opening
    /// plus 4-connected component solidity/aspect filtering.
    private static func filterThinLinearGPSMask(
        _ rawMask: [UInt8],
        gw: Int,
        gh: Int,
        stridePx: Int,
        roiH: Int,
        minPts: Int,
        maxAreaFrac: Double = 0.12
    ) -> [(gx: Int, gy: Int)] {
        let n = gw * gh
        guard n > 0, rawMask.count == n else { return [] }

        var mask = rawMask
        let inf = 1_000_000

        // 1. 2-pass (2, 3) Chamfer distance transform to nearest interior background cell (unsafe pointer fast path: 0 bounds/CoW checks!).
        var dt = [Int](repeating: inf, count: n)
        mask.withUnsafeMutableBufferPointer { mBuf in
            dt.withUnsafeMutableBufferPointer { dBuf in
                guard let mP = mBuf.baseAddress, let dP = dBuf.baseAddress else { return }
                for i in 0..<n {
                    if mP[i] == 0 { dP[i] = 0 }
                }
                for y in 0..<gh {
                    let row = y * gw
                    for x in 0..<gw {
                        let idx = row + x
                        var v = dP[idx]
                        if v == 0 { continue }
                        if y > 0 {
                            let up = dP[idx - gw] &+ 2
                            if up < v { v = up }
                            if x > 0 {
                                let ul = dP[idx - gw - 1] &+ 3
                                if ul < v { v = ul }
                            }
                            if x + 1 < gw {
                                let ur = dP[idx - gw + 1] &+ 3
                                if ur < v { v = ur }
                            }
                        }
                        if x > 0 {
                            let lf = dP[idx - 1] &+ 2
                            if lf < v { v = lf }
                        }
                        dP[idx] = v
                    }
                }
                var yBack = gh - 1
                while yBack >= 0 {
                    let row = yBack * gw
                    var xBack = gw - 1
                    while xBack >= 0 {
                        let idx = row + xBack
                        var v = dP[idx]
                        if v != 0 {
                            if yBack + 1 < gh {
                                let dn = dP[idx + gw] &+ 2
                                if dn < v { v = dn }
                                if xBack > 0 {
                                    let dl = dP[idx + gw - 1] &+ 3
                                    if dl < v { v = dl }
                                }
                                if xBack + 1 < gw {
                                    let dr = dP[idx + gw + 1] &+ 3
                                    if dr < v { v = dr }
                                }
                            }
                            if xBack + 1 < gw {
                                let rt = dP[idx + 1] &+ 2
                                if rt < v { v = rt }
                            }
                            dP[idx] = v
                        }
                        xBack &-= 1
                    }
                    yBack &-= 1
                }
            }
        }

        // Maximum allowed linear ribbon inscribed width (~14.5% of minimap ROI height: ~10px @360p, ~22px @720p max zoom).
        let coreThresh = max(5, Int((0.145 * Double(roiH) / Double(max(1, stridePx)) + 1.0).rounded()))
        var hasBlobCore = false
        for i in 0..<n {
            if mask[i] != 0 && dt[i] > coreThresh {
                hasBlobCore = true
                break
            }
        }

        // 2. Morphological opening blob peel: dilate blob cores back out (including 90° rectangular corners) and erase them.
        if hasBlobCore {
            var bd = [Int](repeating: inf, count: n)
            let dilateR = Int(ceil(Double(coreThresh) * 1.45)) + 2
            mask.withUnsafeMutableBufferPointer { mBuf in
                dt.withUnsafeBufferPointer { dBuf in
                    bd.withUnsafeMutableBufferPointer { bBuf in
                        guard let mP = mBuf.baseAddress, let dP = dBuf.baseAddress, let bP = bBuf.baseAddress else { return }
                        for i in 0..<n {
                            if mP[i] != 0 && dP[i] > coreThresh { bP[i] = 0 }
                        }
                        for y in 0..<gh {
                            let row = y * gw
                            for x in 0..<gw {
                                let idx = row + x
                                var v = bP[idx]
                                if v == 0 { continue }
                                if y > 0 {
                                    let up = bP[idx - gw] &+ 2
                                    if up < v { v = up }
                                    if x > 0 {
                                        let ul = bP[idx - gw - 1] &+ 3
                                        if ul < v { v = ul }
                                    }
                                    if x + 1 < gw {
                                        let ur = bP[idx - gw + 1] &+ 3
                                        if ur < v { v = ur }
                                    }
                                }
                                if x > 0 {
                                    let lf = bP[idx - 1] &+ 2
                                    if lf < v { v = lf }
                                }
                                bP[idx] = v
                            }
                        }
                        var yb = gh - 1
                        while yb >= 0 {
                            let row = yb * gw
                            var xb = gw - 1
                            while xb >= 0 {
                                let idx = row + xb
                                var v = bP[idx]
                                if v != 0 {
                                    if yb + 1 < gh {
                                        let dn = bP[idx + gw] &+ 2
                                        if dn < v { v = dn }
                                        if xb > 0 {
                                            let dl = bP[idx + gw - 1] &+ 3
                                            if dl < v { v = dl }
                                        }
                                        if xb + 1 < gw {
                                            let dr = bP[idx + gw + 1] &+ 3
                                            if dr < v { v = dr }
                                        }
                                    }
                                    if xb + 1 < gw {
                                        let rt = bP[idx + 1] &+ 2
                                        if rt < v { v = rt }
                                    }
                                    bP[idx] = v
                                }
                                xb &-= 1
                            }
                            yb &-= 1
                        }
                        for i in 0..<n {
                            if mP[i] != 0 && bP[i] <= dilateR {
                                mP[i] = 0
                            }
                        }
                    }
                }
            }
        }

        // 3. 4-connected component validation: drop tiny residual corner specks, huge blobs (>= 12%), and compact solid pools.
        var visited = [UInt8](repeating: 0, count: n)
        var queue = [Int]()
        queue.reserveCapacity(256)
        var compPts = [Int]()
        compPts.reserveCapacity(256)
        var kept = [(gx: Int, gy: Int)]()
        kept.reserveCapacity(256)

        let minCompArea = max(4, minPts / 2)
        let minSolidDimPx = max(10, Int((0.135 * Double(roiH)).rounded()))

        for i in 0..<n {
            if mask[i] == 0 || visited[i] != 0 { continue }
            visited[i] = 1
            queue.removeAll(keepingCapacity: true)
            compPts.removeAll(keepingCapacity: true)
            queue.append(i)

            var qHead = 0
            var minX = gw, maxX = 0, minY = gh, maxY = 0
            while qHead < queue.count {
                let u = queue[qHead]
                qHead += 1
                compPts.append(u)
                let uy = u / gw
                let ux = u - uy * gw
                if ux < minX { minX = ux }
                if ux > maxX { maxX = ux }
                if uy < minY { minY = uy }
                if uy > maxY { maxY = uy }

                if uy > 0 {
                    let ni = u - gw
                    if mask[ni] != 0 && visited[ni] == 0 { visited[ni] = 1; queue.append(ni) }
                }
                if uy + 1 < gh {
                    let ni = u + gw
                    if mask[ni] != 0 && visited[ni] == 0 { visited[ni] = 1; queue.append(ni) }
                }
                if ux > 0 {
                    let ni = u - 1
                    if mask[ni] != 0 && visited[ni] == 0 { visited[ni] = 1; queue.append(ni) }
                }
                if ux + 1 < gw {
                    let ni = u + 1
                    if mask[ni] != 0 && visited[ni] == 0 { visited[ni] = 1; queue.append(ni) }
                }
            }

            let area = compPts.count
            if area < minCompArea { continue }
            if Double(area) / Double(n) >= maxAreaFrac { continue }

            let bwCells = maxX - minX + 1
            let bhCells = maxY - minY + 1
            let bwPx = bwCells * stridePx
            let bhPx = bhCells * stridePx
            let minDimPx = min(bwPx, bhPx)
            let maxDimPx = max(bwPx, bhPx)
            let fillRatio = Double(area) / Double(max(1, bwCells * bhCells))
            if fillRatio >= 0.62 && minDimPx >= minSolidDimPx && Double(maxDimPx) < Double(minDimPx) * 2.2 {
                continue
            }

            for u in compPts {
                let uy = u / gw
                let ux = u - uy * gw
                kept.append((gx: ux, gy: uy))
            }
        }

        if Double(kept.count) / Double(n) >= maxAreaFrac {
            return []
        }
        return kept
    }

    /// Pure-CPU bottom-left minimap navigation scanner (<0.25ms CPU, 0% Metal GPU, BGRA & YUV420 safe):
    /// 1) Detects the player arrow inside the circular black disc at norm `(0.125, 0.919)` using closed-form
    ///    `z^3 + I_2 + V-notch` 360° heading estimation (eliminating `±120°` chevron symmetry aliasing).
    /// 2) Detects GTA VI Mint-Cyan Pay 'n' Spray (`RGB ≈ (82, 216, 206)`), legacy Purple, and Yellow GPS route
    ///    lines relative to the player arrow center, with Chamfer morphological Anti-Pool-Spoof filtering that
    ///    rejects wide solid swimming pools / ocean harbors (`0% FP`).
    /// 3) Computes heading-corrected lookahead steering `correctedNavSteer ∈ [-1, +1]` and detects exclusively
    ///    behind-arrow routes (`gpsBehindVehicle` / `gpsUturnNeeded -> ±0.95` strong U-turn steer).
    public static func scanMinimapNavigation(
        _ pixelBuffer: CVPixelBuffer?,
        allowPostArrivalUnringedPayNSpray: Bool = false,
        minimapGeoCameraUp: Bool = false,
        prevUturnSign: Double = 0.0
    ) -> V3MinimapNavSnapshot {
        guard let pb = pixelBuffer else { return .empty }
        CVPixelBufferLockBaseAddress(pb, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pb, .readOnly) }

        let w = CVPixelBufferGetWidth(pb)
        let h = CVPixelBufferGetHeight(pb)
        guard w >= 64, h >= 64 else { return .empty }

        // Stack-allocated zero-closure RGB pixel reader (inlines direct ARM64 LDRB on BGRA/RGBA — eliminates 100% escaping closure overhead!)
        struct MinimapRGBSampler {
            let mode: Int // 0 = 32-bit packed, 1 = NV12 bi-planar, 2 = YUV420 planar
            let ptr0: UnsafePointer<UInt8>
            let ptr1: UnsafePointer<UInt8>?
            let ptr2: UnsafePointer<UInt8>?
            let bpr0: Int
            let bpr1: Int
            let bpr2: Int
            let rOff: Int
            let gOff: Int
            let bOff: Int
            let isFull: Bool

            @inline(__always)
            func callAsFunction(_ x: Int, _ y: Int) -> (Int, Int, Int) {
                if mode == 0 {
                    let off = y &* bpr0 &+ (x &<< 2)
                    return (Int(ptr0[off &+ rOff]), Int(ptr0[off &+ gOff]), Int(ptr0[off &+ bOff]))
                } else if mode == 1 {
                    let yRaw = Double(ptr0[y &* bpr0 &+ x])
                    let yf = isFull ? yRaw : max(0.0, (yRaw - 16.0) * 1.164)
                    let uvOff = (y >> 1) &* bpr1 &+ (x & ~1)
                    let uvP = ptr1!
                    let cb = Double(uvP[uvOff]) - 128.0
                    let cr = Double(uvP[uvOff &+ 1]) - 128.0
                    let r = max(0, min(255, Int((yf + 1.596 * cr).rounded())))
                    let g = max(0, min(255, Int((yf - 0.392 * cb - 0.813 * cr).rounded())))
                    let b = max(0, min(255, Int((yf + 2.017 * cb).rounded())))
                    return (r, g, b)
                } else {
                    let yRaw = Double(ptr0[y &* bpr0 &+ x])
                    let yf = isFull ? yRaw : max(0.0, (yRaw - 16.0) * 1.164)
                    let cy = y >> 1
                    let cx = x >> 1
                    let cb = Double(ptr1![cy &* bpr1 &+ cx]) - 128.0
                    let cr = Double(ptr2![cy &* bpr2 &+ cx]) - 128.0
                    let r = max(0, min(255, Int((yf + 1.596 * cr).rounded())))
                    let g = max(0, min(255, Int((yf - 0.392 * cb - 0.813 * cr).rounded())))
                    let b = max(0, min(255, Int((yf + 2.017 * cb).rounded())))
                    return (r, g, b)
                }
            }
        }

        let fmt = CVPixelBufferGetPixelFormatType(pb)
        let sampleRGB: MinimapRGBSampler
        switch fmt {
        case kCVPixelFormatType_32BGRA, kCVPixelFormatType_32ARGB, kCVPixelFormatType_32RGBA:
            guard let base = CVPixelBufferGetBaseAddress(pb) else { return .empty }
            let bpr = CVPixelBufferGetBytesPerRow(pb)
            let ptr = base.assumingMemoryBound(to: UInt8.self)
            let rOff = (fmt == kCVPixelFormatType_32BGRA) ? 2 : ((fmt == kCVPixelFormatType_32ARGB) ? 1 : 0)
            let gOff = (fmt == kCVPixelFormatType_32BGRA) ? 1 : ((fmt == kCVPixelFormatType_32ARGB) ? 2 : 1)
            let bOff = (fmt == kCVPixelFormatType_32BGRA) ? 0 : ((fmt == kCVPixelFormatType_32ARGB) ? 3 : 2)
            sampleRGB = MinimapRGBSampler(
                mode: 0, ptr0: ptr, ptr1: nil, ptr2: nil,
                bpr0: bpr, bpr1: 0, bpr2: 0,
                rOff: rOff, gOff: gOff, bOff: bOff, isFull: true
            )
        case kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange,
             kCVPixelFormatType_420YpCbCr8BiPlanarFullRange:
            guard CVPixelBufferGetPlaneCount(pb) >= 2,
                  let yBase = CVPixelBufferGetBaseAddressOfPlane(pb, 0),
                  let uvBase = CVPixelBufferGetBaseAddressOfPlane(pb, 1) else { return .empty }
            sampleRGB = MinimapRGBSampler(
                mode: 1,
                ptr0: yBase.assumingMemoryBound(to: UInt8.self),
                ptr1: uvBase.assumingMemoryBound(to: UInt8.self),
                ptr2: nil,
                bpr0: CVPixelBufferGetBytesPerRowOfPlane(pb, 0),
                bpr1: CVPixelBufferGetBytesPerRowOfPlane(pb, 1),
                bpr2: 0,
                rOff: 0, gOff: 0, bOff: 0,
                isFull: (fmt == kCVPixelFormatType_420YpCbCr8BiPlanarFullRange)
            )
        case kCVPixelFormatType_420YpCbCr8Planar,
             kCVPixelFormatType_420YpCbCr8PlanarFullRange:
            guard CVPixelBufferGetPlaneCount(pb) >= 3,
                  let yBase = CVPixelBufferGetBaseAddressOfPlane(pb, 0),
                  let cbBase = CVPixelBufferGetBaseAddressOfPlane(pb, 1),
                  let crBase = CVPixelBufferGetBaseAddressOfPlane(pb, 2) else { return .empty }
            sampleRGB = MinimapRGBSampler(
                mode: 2,
                ptr0: yBase.assumingMemoryBound(to: UInt8.self),
                ptr1: cbBase.assumingMemoryBound(to: UInt8.self),
                ptr2: crBase.assumingMemoryBound(to: UInt8.self),
                bpr0: CVPixelBufferGetBytesPerRowOfPlane(pb, 0),
                bpr1: CVPixelBufferGetBytesPerRowOfPlane(pb, 1),
                bpr2: CVPixelBufferGetBytesPerRowOfPlane(pb, 2),
                rOff: 0, gOff: 0, bOff: 0,
                isFull: (fmt == kCVPixelFormatType_420YpCbCr8PlanarFullRange)
            )
        default:
            return .empty
        }

        // --- 1. Player Arrow Disc Detection & Polarity-Invariant Closed-Form z^3 + I_2 + V-Notch 360° Heading ---
        // Stage-5.5.2: GTA VI renders BOTH polarities of the minimap player arrow:
        //   (A) Normal (dark disc + white chevron inside, ~45 white px vs ~150+ dark px)
        //   (B) Inverted (solid white disc + black chevron inside, ~225 white px vs ~45 inner dark px — e.g. E86 30s..36s!)
        let estCX = Int((Double(w) * 0.125).rounded())
        let estCY = Int((Double(h) * 0.919).rounded())
        let rMax = max(5.0, Double(h) * 0.0155)
        let ri = Int(rMax.rounded())
        let searchPad = max(2, ri / 3)
        let searchR2 = (rMax * 1.18) * (rMax * 1.18)

        var darkWeightSum = 0.0
        var darkXSum = 0.0
        var darkYSum = 0.0
        var darkCount = 0
        var whiteDiscWeightSum = 0.0
        var whiteDiscXSum = 0.0
        var whiteDiscYSum = 0.0
        var whiteDiscCount = 0
        for dy in -(ri + searchPad)...(ri + searchPad) {
            let py = estCY + dy
            if py < 0 || py >= h { continue }
            for dx in -(ri + searchPad)...(ri + searchPad) {
                if Double(dx * dx + dy * dy) > searchR2 { continue }
                let px = estCX + dx
                if px < 0 || px >= w { continue }
                let (r, g, b) = sampleRGB(px, py)
                let lum = 0.299 * Double(r) + 0.587 * Double(g) + 0.114 * Double(b)
                let sat = max(r, max(g, b)) - min(r, min(g, b))
                if lum < 85.0 {
                    let wt = 90.0 - lum
                    darkXSum += Double(dx) * wt
                    darkYSum += Double(dy) * wt
                    darkWeightSum += wt
                    darkCount += 1
                }
                if lum > 185.0 && sat < 45 {
                    let wt = lum - 150.0
                    whiteDiscXSum += Double(dx) * wt
                    whiteDiscYSum += Double(dy) * wt
                    whiteDiscWeightSum += wt
                    whiteDiscCount += 1
                }
            }
        }

        var arrowDetected = false
        var arrowHeadingDeg = 0.0
        var arrowConf = 0.0
        var discCX = Double(estCX)
        var discCY = Double(estCY)

        let minWhiteDiscArea = max(20, Int((rMax * rMax * 0.95).rounded()))
        let isInvertedWhiteDisc = (whiteDiscWeightSum >= 40.0) && (whiteDiscCount >= minWhiteDiscArea) && (whiteDiscCount > darkCount)
        let hasValidDisc = isInvertedWhiteDisc || (darkWeightSum >= 40.0 && darkCount >= 12)

        if hasValidDisc {
            if isInvertedWhiteDisc {
                discCX = Double(estCX) + (whiteDiscXSum / whiteDiscWeightSum)
                discCY = Double(estCY) + (whiteDiscYSum / whiteDiscWeightSum)
            } else {
                discCX = Double(estCX) + (darkXSum / darkWeightSum)
                discCY = Double(estCY) + (darkYSum / darkWeightSum)
            }

            let chevronR2 = isInvertedWhiteDisc ? ((rMax * 0.72) * (rMax * 0.72)) : ((rMax * 0.85) * (rMax * 0.85))
            var chevronPts: [(x: Double, y: Double, wt: Double)] = []
            chevronPts.reserveCapacity(96)
            let centerPX = Int(discCX.rounded())
            let centerPY = Int(discCY.rounded())
            for dy in -ri...ri {
                let py = centerPY + dy
                if py < 0 || py >= h { continue }
                for dx in -ri...ri {
                    let px = centerPX + dx
                    if px < 0 || px >= w { continue }
                    let rx = Double(px) - discCX
                    let ry = Double(py) - discCY
                    if rx * rx + ry * ry <= chevronR2 {
                        let (r, g, b) = sampleRGB(px, py)
                        let lum = 0.299 * Double(r) + 0.587 * Double(g) + 0.114 * Double(b)
                        if isInvertedWhiteDisc {
                            if lum < 105.0 {
                                chevronPts.append((Double(px), Double(py), 120.0 - lum))
                            }
                        } else {
                            let sat = max(r, max(g, b)) - min(r, min(g, b))
                            if lum > 140.0 && sat < 48 {
                                chevronPts.append((Double(px), Double(py), lum - 125.0))
                            }
                        }
                    }
                }
            }

            if chevronPts.count >= 5 {
                var wSum = 0.0
                var wxSum = 0.0
                var wySum = 0.0
                for p in chevronPts {
                    wSum += p.wt
                    wxSum += p.x * p.wt
                    wySum += p.y * p.wt
                }
                if wSum > 1.0 {
                    let wcx = wxSum / wSum
                    let wcy = wySum / wSum
                    var c3Re = 0.0
                    var c3Im = 0.0
                    for p in chevronPts {
                        let a = (p.x - wcx) / rMax
                        let bUp = -(p.y - wcy) / rMax
                        c3Re += p.wt * (bUp * bUp * bUp - 3.0 * bUp * a * a)
                        c3Im += p.wt * (3.0 * bUp * bUp * a - a * a * a)
                    }
                    let theta0 = (atan2(c3Im, c3Re) * 180.0 / Double.pi) / 3.0

                    let bilerpLum: (Double, Double) -> Double = { fx, fy in
                        let bx0 = max(0, min(w - 2, Int(floor(fx))))
                        let by0 = max(0, min(h - 2, Int(floor(fy))))
                        let tx = max(0.0, min(1.0, fx - Double(bx0)))
                        let ty = max(0.0, min(1.0, fy - Double(by0)))
                        let pl: (Int, Int) -> Double = { qx, qy in
                            let (r, g, b) = sampleRGB(qx, qy)
                            return 0.299 * Double(r) + 0.587 * Double(g) + 0.114 * Double(b)
                        }
                        return (1.0 - tx) * (1.0 - ty) * pl(bx0, by0)
                            + tx * (1.0 - ty) * pl(bx0 + 1, by0)
                            + (1.0 - tx) * ty * pl(bx0, by0 + 1)
                            + tx * ty * pl(bx0 + 1, by0 + 1)
                    }

                    var bestCand = theta0
                    var bestScore = -Double.greatestFiniteMagnitude
                    var secondScore = -Double.greatestFiniteMagnitude
                    for offDeg in [0.0, 120.0, -120.0] {
                        let cand = Self.wrapDegrees180(theta0 + offDeg)
                        let rad = cand * Double.pi / 180.0
                        let ux = sin(rad), uy = -cos(rad)
                        let vx = -uy, vy = ux
                        var i2Sum = 0.0
                        for p in chevronPts {
                            let sx = (p.x - wcx) / rMax
                            let sy = (p.y - wcy) / rMax
                            let du = sx * ux + sy * uy
                            let dv = sx * vx + sy * vy
                            i2Sum += p.wt * (du * du - dv * dv)
                        }
                        let i2 = i2Sum / wSum
                        let tipL = bilerpLum(wcx + 0.34 * rMax * ux, wcy + 0.34 * rMax * uy)
                        let notchL = bilerpLum(wcx - 0.24 * rMax * ux, wcy - 0.24 * rMax * uy)
                        let tipNotchTerm = isInvertedWhiteDisc ? (notchL - 1.25 * tipL) : (tipL - 1.25 * notchL)
                        let sc = i2 * 8000.0 + tipNotchTerm
                        if sc > bestScore {
                            secondScore = bestScore
                            bestScore = sc
                            bestCand = cand
                        } else if sc > secondScore {
                            secondScore = sc
                        }
                    }
                    arrowDetected = true
                    arrowHeadingDeg = bestCand
                    arrowConf = max(0.35, min(1.0, 0.45 + (bestScore - secondScore) / 120.0))
                }
            }
        }

        // --- 2. Inner Minimap Card ROI (`x in [0.022..0.228], y in [0.758..0.972]`) ---
        // Strictly excludes the top turn-by-turn cyan box (`y <= 0.752`) and side circular badges,
        // while keeping room below `(0.125, 0.919)` to catch behind-arrow U-turn GPS routes.
        let x0 = max(0, min(w - 1, Int(Double(w) * 0.022)))
        let x1 = max(x0 + 1, min(w, Int(Double(w) * 0.228)))
        let y0 = max(0, min(h - 1, Int(Double(h) * 0.758)))
        let y1 = max(y0 + 1, min(h, Int(Double(h) * 0.972)))
        let roiW = x1 - x0
        let roiH = y1 - y0
        guard roiW >= 8, roiH >= 8 else {
            return V3MinimapNavSnapshot(
                arrowDetected: arrowDetected, arrowHeadingDeg: arrowHeadingDeg, arrowConfidence: arrowConf,
                arrowNormX: discCX / Double(w), arrowNormY: discCY / Double(h),
                gpsRouteDetected: false, gpsRouteColor: "none", gpsConf: 0.0,
                gpsHeadingDeg: 0.0, correctedTurnDeg: 0.0, correctedNavSteer: 0.0, depthAlignedBias: 0.0,
                gpsBehindVehicle: false, gpsUturnNeeded: false
            )
        }

        let refArrowAll = arrowDetected ? arrowHeadingDeg : 0.0
        let fwdSpanAll = max(24.0, Double(h) * 0.161)

        // --- 1B. Stage-5.6.1 / #1910 Personal Vehicle Minimap Icon Radar (`< 0.03 ms` CPU) ---
        // Run BEFORE GPS route & destination scan so Jason's own cyan personal-car icon (`±14px` @ 720p)
        // is masked out and NEVER spoofs `minimapGpsConf`, `route.active`, or `route.destInMinimap`!
        // Detects BOTH:
        //   (A) Real GTA VI unframed black-outlined personal vehicle glyph (`🚗`, 25x21 / 31x26 at 720p)
        //   (B) Cyan-green (`青綠色`) personal vehicle glyph variant.
        var personalCarVisible = false
        var personalCarDistNorm = 1.0
        var personalCarBearing = 0.0
        var personalCarCenter: (Double, Double)? = nil
        let personalCarMaskR = max(10.0, 14.0 * Double(h) / 720.0)
        let personalCarMaskR2 = personalCarMaskR * personalCarMaskR
        if roiW >= 48 && roiH >= 32 {
            let pX0 = max(0, x0 - max(2, Int((Double(roiW) * 0.04).rounded())))
            let pX1 = min(w, x1 + max(2, Int((Double(roiW) * 0.05).rounded())))
            let pY0 = max(0, y0 - max(2, Int((Double(roiH) * 0.04).rounded())))
            let pY1 = min(h, y1 + max(2, Int((Double(roiH) * 0.06).rounded())))
            let pw = pX1 - pX0
            let ph = pY1 - pY0
            if pw >= 24 && ph >= 24 {
                let strideW = pw + 1
                var iDark = [Int32](repeating: 0, count: (ph + 1) * strideW)
                var iHood = [Int32](repeating: 0, count: (ph + 1) * strideW)
                var iCyan = [Int32](repeating: 0, count: (ph + 1) * strideW)
                var iBad = [Int32](repeating: 0, count: (ph + 1) * strideW)

                for ry in 0..<ph {
                    let rowBase = (ry + 1) * strideW
                    let prevBase = ry * strideW
                    var rowD: Int32 = 0
                    var rowH: Int32 = 0
                    var rowC: Int32 = 0
                    var rowB: Int32 = 0
                    let py = pY0 + ry
                    for rx in 0..<pw {
                        let (r, g, b) = sampleRGB(pX0 + rx, py)
                        let lum = (r * 77 + g * 150 + b * 29) >> 8
                        let isDark = lum < 65
                        // Only vivid neon pink/purple side-mission badges (NOT muted 1★ red minimap flash!)
                        let isPP = ((r - g >= 72) && (r >= 180)) || ((b - g >= 30) && (r - g >= 20) && (b >= 150))
                        let isYel = (r - b >= 55) && (g - b >= 42) && (r >= 145)
                        let isCG = (g >= 120) && (b >= 105) && (g - r >= 24)
                        let isHood = ((lum >= 125) && !isPP && !isYel) || isCG
                        if isDark { rowD &+= 1 }
                        if isHood { rowH &+= 1 }
                        if isCG { rowC &+= 1 }
                        if isPP || isYel { rowB &+= 1 }
                        let idx = rowBase + rx + 1
                        let prevIdx = prevBase + rx + 1
                        iDark[idx] = iDark[prevIdx] &+ rowD
                        iHood[idx] = iHood[prevIdx] &+ rowH
                        iCyan[idx] = iCyan[prevIdx] &+ rowC
                        iBad[idx] = iBad[prevIdx] &+ rowB
                    }
                }

                @inline(__always)
                func boxMean(_ tbl: [Int32], _ bx0: Int, _ by0: Int, _ bx1: Int, _ by1: Int) -> Double {
                    let cx0 = max(0, min(pw, bx0))
                    let cx1 = max(cx0, min(pw, bx1))
                    let cy0 = max(0, min(ph, by0))
                    let cy1 = max(cy0, min(ph, by1))
                    let area = (cx1 - cx0) * (cy1 - cy0)
                    guard area > 0 else { return 0.0 }
                    let s = tbl[cy1 * strideW + cx1] - tbl[cy0 * strideW + cx1] - tbl[cy1 * strideW + cx0] + tbl[cy0 * strideW + cx0]
                    return Double(s) / Double(area)
                }

                let scaleX = Double(w) / 1280.0
                let scaleY = Double(h) / 720.0
                let scales: [(Int, Int)] = [
                    (max(12, Int((25.0 * scaleX).rounded())), max(10, Int((21.0 * scaleY).rounded()))),
                    (max(15, Int((31.0 * scaleX).rounded())), max(13, Int((26.0 * scaleY).rounded())))
                ]
                let stepX = max(1, Int((2.0 * scaleX).rounded()))
                let stepY = 1
                let arrowMinDist2 = (rMax * 0.85) * (rMax * 0.85)

                var bestScore = 0.0
                var bestCX = 0.0
                var bestCY = 0.0
                for (bw, bh) in scales {
                    guard bw + 4 < pw && bh + 4 < ph else { continue }
                    let maxY = ph - bh - 2
                    let maxX = pw - bw - 2
                    var ry = 2
                    while ry <= maxY {
                        var rx = 2
                        while rx <= maxX {
                            // 0) Reject purple/pink/yellow side-mission badges immediately
                            if boxMean(iBad, rx, ry, rx + bw, ry + bh) <= 0.12 {
                                // 1) Top roof center border must be dark
                                let roofD = boxMean(iDark, rx + (bw * 24) / 100, ry, rx + (bw * 76) / 100, ry + max(2, (bh * 16) / 100))
                                if roofD >= 0.28 {
                                    // 2) Unframed sloped roof: top-left & top-right corners must NOT both be square-badge borders!
                                    let tlD = boxMean(iDark, rx, ry, rx + max(2, (bw * 18) / 100), ry + max(2, (bh * 18) / 100))
                                    let trD = boxMean(iDark, rx + (bw * 82) / 100, ry, rx + bw, ry + max(2, (bh * 18) / 100))
                                    if min(tlD, trD) <= 0.14 && (tlD + trD) <= 0.40 {
                                        // 3) Dark trapezoid windshield block (upper-center)
                                        let windD = boxMean(iDark, rx + (bw * 24) / 100, ry + (bh * 20) / 100, rx + (bw * 76) / 100, ry + (bh * 42) / 100)
                                        if windD >= 0.45 {
                                            // 4) Bright neutral OR cyan-green hood fill
                                            let hoodB = boxMean(iHood, rx + (bw * 16) / 100, ry + (bh * 45) / 100, rx + (bw * 84) / 100, ry + (bh * 76) / 100)
                                            let cyanB = boxMean(iCyan, rx + (bw * 16) / 100, ry + (bh * 45) / 100, rx + (bw * 84) / 100, ry + (bh * 76) / 100)
                                            if hoodB >= 0.45 || cyanB >= 0.30 {
                                                // 5) Open bottom-center axle gap (rejects solid bottom borders of Car Wash / Shop square badges!)
                                                let gapD = boxMean(iDark, rx + (bw * 32) / 100, ry + (bh * 88) / 100, rx + (bw * 68) / 100, ry + bh)
                                                if gapD <= 0.22 {
                                                    // 6) Left & right bottom tire nubs
                                                    let ltD = boxMean(iDark, rx, ry + (bh * 84) / 100, rx + max(2, (bw * 26) / 100), ry + bh)
                                                    let rtD = boxMean(iDark, rx + (bw * 74) / 100, ry + (bh * 84) / 100, rx + bw, ry + bh)
                                                    if ltD >= 0.22 && rtD >= 0.22 {
                                                        // 7) Dark horizontal bumper bar right above the axle gap
                                                        let bumpD = boxMean(iDark, rx + (bw * 28) / 100, ry + (bh * 78) / 100, rx + (bw * 72) / 100, ry + (bh * 91) / 100)
                                                        if bumpD >= 0.22 {
                                                            let candCX = Double(pX0 + rx) + Double(bw) * 0.5
                                                            let candCY = Double(pY0 + ry) + Double(bh) * 0.5
                                                            let adx = candCX - discCX
                                                            let ady = candCY - discCY
                                                            if (adx * adx + ady * ady) >= arrowMinDist2 {
                                                                let sc = windD + max(hoodB, cyanB * 1.35) + 0.5 * (ltD + rtD) + 0.5 * roofD - (tlD + trD + gapD)
                                                                if sc > bestScore {
                                                                    bestScore = sc
                                                                    bestCX = candCX
                                                                    bestCY = candCY
                                                                }
                                                            }
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                            rx += stepX
                        }
                        ry += stepY
                    }
                }

                if bestScore >= 1.85 {
                    personalCarVisible = true
                    personalCarCenter = (bestCX, bestCY)
                    let pdx = bestCX - discCX
                    let pdy = bestCY - discCY
                    let pDist = sqrt(pdx * pdx + pdy * pdy)
                    personalCarDistNorm = max(0.0, min(1.0, pDist / fwdSpanAll))
                    let pHeadingDeg = atan2(pdx, -pdy) * 180.0 / Double.pi
                    let pRelDeg = Self.wrapDegrees180(pHeadingDeg - refArrowAll)
                    personalCarBearing = max(-1.0, min(1.0, pRelDeg / 55.0))
                }
            }
        }

        let stridePx = (roiW >= 40 && roiH >= 40) ? 2 : 1
        let gw = (roiW + stridePx - 1) / stridePx
        let gh = (roiH + stridePx - 1) / stridePx
        let sampledCount = gw * gh
        let exclR2 = (rMax * 1.38) * (rMax * 1.38)
        // Stage-5.5: Mint-Cyan cannot alias neutral black/white player arrow pixels (g-r > 55 && b-r > 55),
        // so tightening cyan's inner radius preserves final 6..15px (5-20m) curb stubs right into the Pay 'n' Spray apron!
        let cyanExclR2 = (rMax * 0.55) * (rMax * 0.55)
        let minPts = max(6, Int(Double(sampledCount) * 0.0022))

        var cyanMask = [UInt8](repeating: 0, count: sampledCount)
        var rawCyanPts = [(px: Int, py: Int)]()
        rawCyanPts.reserveCapacity(128)
        var purplePts = [(px: Int, py: Int)]()
        var yellowPts = [(px: Int, py: Int)]()
        purplePts.reserveCapacity(128)
        yellowPts.reserveCapacity(128)
        var rawCyanCount = 0

        for gy in 0..<gh {
            let py = y0 + gy * stridePx
            let dy = Double(py) - discCY
            let gRow = gy * gw
            for gx in 0..<gw {
                let px = x0 + gx * stridePx
                let dx = Double(px) - discCX
                let r2 = dx * dx + dy * dy
                if r2 <= cyanExclR2 { continue }
                // #1910: Mask out detected personal-car icon (`±14px` @ 720p) before GPS/route scan so Jason's cyan
                // personal-car icon in Vic's Slot-6 lot NEVER spoofs `minimapGpsConf` or `route.active`!
                if let pc = personalCarCenter {
                    let pdx = Double(px) - pc.0
                    let pdy = Double(py) - pc.1
                    if (pdx * pdx + pdy * pdy) <= personalCarMaskR2 { continue }
                }
                let (r, g, b) = sampleRGB(px, py)
                // 2) Calibrated Mint-Cyan Pay 'n' Spray GPS route (`RGB ≈ (82, 216, 206)`, zero FP on slate roads/canals)
                if g > 170 && b > 150 && (g - r) > 55 && (b - r) > 55 && abs(g - b) <= 45 && (b - g) < 42 {
                    cyanMask[gRow + gx] = 1
                    rawCyanPts.append((px, py))
                    rawCyanCount += 1
                } else if r2 > exclR2 {
                    // 1) Legacy Purple/Magenta mission GPS route
                    if r > 130 && b > 140 && Double(g) < Double(min(r, b)) * 0.72 && (r - g) > 45 && (b - g) > 55 {
                        purplePts.append((px, py))
                    }
                    // 3) Yellow mission GPS route
                    else if r > 195 && g > 165 && b < 105 && (r - b) > 95 {
                        yellowPts.append((px, py))
                    }
                }
            }
        }

        // Apply Anti-Pool-Spoof geometric filter to Mint-Cyan candidates (rejects swimming pools & ocean harbors).
        var cyanPts = [(px: Int, py: Int)]()
        if rawCyanCount >= minPts {
            let keptGrid = Self.filterThinLinearGPSMask(
                cyanMask,
                gw: gw,
                gh: gh,
                stridePx: stridePx,
                roiH: roiH,
                minPts: minPts,
                maxAreaFrac: 0.12
            )
            if !keptGrid.isEmpty {
                cyanPts.reserveCapacity(keptGrid.count)
                for cell in keptGrid {
                    cyanPts.append((x0 + cell.gx * stridePx, y0 + cell.gy * stridePx))
                }
            }
        }

        // Guard purple/yellow against full-screen flash/map artifacts (> 14% area)
        let pCount = (Double(purplePts.count) / Double(max(1, sampledCount)) < 0.14) ? purplePts.count : 0
        let cCount = cyanPts.count
        let yCount = (Double(yellowPts.count) / Double(max(1, sampledCount)) < 0.14) ? yellowPts.count : 0

        // Stage-5.5.3: Thin-linear Mint-Cyan Pay 'n' Spray GPS (already geometrically filtered by filterThinLinearGPSMask)
        // ALWAYS takes priority over unfiltered yellow/purple side-mission icons (e.g. YJ$, rooster badges on minimap border)!
        let useCyan = cCount >= minPts
        let usePurple = !useCyan && pCount >= minPts && pCount >= yCount
        let useYellow = !useCyan && !usePurple && yCount >= minPts
        let gpsDetected = useCyan || usePurple || useYellow
        let gpsColor = useCyan ? "cyan" : (usePurple ? "purple" : (useYellow ? "yellow" : "none"))
        let activePts: [(px: Int, py: Int)] = useCyan ? cyanPts : (usePurple ? purplePts : (useYellow ? yellowPts : []))
        let matchedCnt = activePts.count
        let confDenom = max(10.0, Double(sampledCount) * 0.011)
        let gpsConf = gpsDetected ? max(0.0, min(1.0, Double(matchedCnt) / confDenom)) : 0.0

        var gpsHeadingDeg = 0.0
        var correctedTurnDeg = 0.0
        var correctedNavSteer = 0.0
        var depthAlignedBias = 0.0
        var gpsBehindVehicle = false
        var gpsUturnNeeded = false
        var minimapNearSteer = 0.0
        var minimapFarSteer = 0.0
        var minimapTurnAhead = 0.0
        var routeSteer4: [Double] = [0.0, 0.0, 0.0, 0.0]
        var routeTurnAheadDeg = 0.0
        var destInMinimap = false
        var destBearing = 0.0
        var destDistNorm = 1.0
        var destBadgeCenter: (Double, Double)? = nil

        // Stage-5.5: Lower final-approach inner cutoff from rMax*1.25 (~14px / 10-25m blind spot!) down to max(2.5, rMax*0.25)
        // and keep destInMinimap=true (destDistNorm=0.0, destBearing=0.0) when directly on top of the Pay 'n' Spray icon!
        let minDestDist = max(2.5, rMax * 0.25)
        let onTopBadgeDist = max(minDestDist, rMax * 0.38)

        // Precompute strict-interior minimap bounds & whether an active GPS route exits the minimap border
        let edgeMarginX = max(6.0, Double(roiW) * 0.085)
        let edgeMarginY = max(6.0, Double(roiH) * 0.095)
        let innerX0 = Double(x0) + edgeMarginX
        let innerX1 = Double(x1) - edgeMarginX
        let innerY0 = Double(y0) + edgeMarginY
        let innerY1 = Double(y1) - edgeMarginY
        var preEdgeTouches = 0
        if gpsDetected && !activePts.isEmpty {
            for pt in activePts {
                let pxd = Double(pt.px)
                let pyd = Double(pt.py)
                if pxd <= innerX0 || pxd >= innerX1 || pyd <= innerY0 || pyd >= innerY1 {
                    preEdgeTouches += 1
                }
            }
        }
        let maxAllowedEdgeTouches = max(2, activePts.count / 14)
        // Stage-5.5.3: Border yellow/purple side-mission icons must NOT suppress close-range Mint-Cyan curb-stub lock!
        let longRouteExitingEdge = useCyan && !activePts.isEmpty && preEdgeTouches > maxAllowedEdgeTouches
        let arrowProbeExclR2 = (rMax * 1.15) * (rMax * 1.15)

        // Stage-5.5.1: Coarse 6x4 minimap police-flash probe (< 0.001 ms CPU) detecting 1★+ red/blue siren
        // or dark-blue search-zone overlay that washes out the perspective-tapered top end of a distant GPS line!
        let isPoliceFlashingMinimap: Bool = {
            var flashHits = 0
            for gy in 0..<4 {
                let py = y0 + ((gy * 2 + 1) * roiH) / 8
                for gx in 0..<6 {
                    let px = x0 + ((gx * 2 + 1) * roiW) / 12
                    let (r, g, b) = sampleRGB(px, py)
                    let isRed = (r >= 130 && (r - g) >= 40 && (r - b) >= 40)
                    let isBlue = (b >= 70 && (b - r) >= 40 && (b - g) >= 26 && Double(b - g) > Double(g - r) * 0.90)
                    if isRed || isBlue { flashHits += 1 }
                }
            }
            return flashHits >= 4
        }()

        // Stage-5.5.2 Destination Lock Priority 1A: Real GTA VI 4-Arc Pulsing Mint-Cyan Pay 'n' Spray Targeting Ring
        // Calibrated directly against real 1280x720 E86 Delgado & Sons frames (193ft -> 159ft -> 123ft -> 65ft -> 36ft):
        //   - 4 symmetric cardinal Mint-Cyan arcs (r ≈ 15..27 px @ 720p, RGB ≈ [72, 214, 195])
        //   - Enclosing a black-outlined peach/cream spray-can square (bright core [222, 198, 201] + dark [29, 16, 16])
        //   - Strictly interior bounds reject outer-rim pinned badges (0.00% FP across E84/E85 negative clips!).
        do {
            let scale = Double(h) / 720.0
            let padX = max(8, Int((18.0 * scale).rounded()))
            let padTop = max(6, Int((14.0 * scale).rounded()))
            let padBot = max(6, Int((10.0 * scale).rounded()))
            let cx0 = x0 + padX
            let cx1 = x1 - padX
            let cy0 = y0 + padTop
            let cy1 = y1 - padBot
            if cx1 > cx0 + 4 && cy1 > cy0 + 4 {
                let step = max(2, Int((3.0 * scale).rounded()))
                let rLo = max(8, Int((15.0 * scale).rounded()))
                let rHi = max(14, Int((27.0 * scale).rounded()))
                let rStep = max(1, Int((2.0 * scale).rounded()))
                let coreOff = max(2, Int((6.0 * scale).rounded()))
                let tanOff = max(1, Int((2.0 * scale).rounded()))
                let radTol = max(3, Int((6.0 * scale).rounded()))

                @inline(__always)
                func isMintArc(_ px: Int, _ py: Int) -> Bool {
                    guard px >= x0 && px < x1 && py >= y0 && py < y1 else { return false }
                    let (r, g, b) = sampleRGB(px, py)
                    return g > 160 && b > 135 && (g - r) > 48 && (b - r) > 40 && abs(g - b) <= 65
                }
                @inline(__always)
                func isBrightCore(_ px: Int, _ py: Int) -> Bool {
                    guard px >= x0 && px < x1 && py >= y0 && py < y1 else { return false }
                    let (r, g, b) = sampleRGB(px, py)
                    return r >= 180 && g >= 160 && b >= 155 && (r + g + b) >= 530
                }
                @inline(__always)
                func isDarkCore(_ px: Int, _ py: Int) -> Bool {
                    guard px >= x0 && px < x1 && py >= y0 && py < y1 else { return false }
                    let (r, g, b) = sampleRGB(px, py)
                    return r < 65 && g < 65 && b < 65
                }

                var hits3X = 0.0, hits3Y = 0.0, hits3Count = 0
                var hits4X = 0.0, hits4Y = 0.0, hits4Count = 0
                var cy = cy0
                while cy < cy1 {
                    var cx = cx0
                    while cx < cx1 {
                        let hasDark = isDarkCore(cx, cy)
                            || isDarkCore(cx - coreOff, cy) || isDarkCore(cx + coreOff, cy)
                            || isDarkCore(cx, cy - coreOff) || isDarkCore(cx, cy + coreOff)
                        if hasDark {
                            let hasBright = isBrightCore(cx, cy)
                                || isBrightCore(cx - coreOff, cy) || isBrightCore(cx + coreOff, cy)
                                || isBrightCore(cx, cy - coreOff) || isBrightCore(cx, cy + coreOff)
                            if hasBright {
                                var nR = 0, sR = 0, wR = 0, eR = 0
                                var rad = rLo
                                while rad <= rHi {
                                    if nR == 0 && (isMintArc(cx, cy - rad) || isMintArc(cx - tanOff, cy - rad) || isMintArc(cx + tanOff, cy - rad)) { nR = rad }
                                    if sR == 0 && (isMintArc(cx, cy + rad) || isMintArc(cx - tanOff, cy + rad) || isMintArc(cx + tanOff, cy + rad)) { sR = rad }
                                    if wR == 0 && (isMintArc(cx - rad, cy) || isMintArc(cx - rad, cy - tanOff) || isMintArc(cx - rad, cy + tanOff)) { wR = rad }
                                    if eR == 0 && (isMintArc(cx + rad, cy) || isMintArc(cx + rad, cy - tanOff) || isMintArc(cx + rad, cy + tanOff)) { eR = rad }
                                    rad += rStep
                                }
                                let arcCnt = (nR > 0 ? 1 : 0) + (sR > 0 ? 1 : 0) + (wR > 0 ? 1 : 0) + (eR > 0 ? 1 : 0)
                                if arcCnt >= 3 {
                                    let nsOk = (nR == 0 || sR == 0 || abs(nR - sR) <= radTol)
                                    let weOk = (wR == 0 || eR == 0 || abs(wR - eR) <= radTol)
                                    if nsOk && weOk {
                                        let avgR = Double(nR + sR + wR + eR) / Double(arcCnt)
                                        let diagR = Int((avgR * 0.72).rounded())
                                        var diagMint = 0
                                        if isMintArc(cx - diagR, cy - diagR) { diagMint += 1 }
                                        if isMintArc(cx + diagR, cy - diagR) { diagMint += 1 }
                                        if isMintArc(cx - diagR, cy + diagR) { diagMint += 1 }
                                        if isMintArc(cx + diagR, cy + diagR) { diagMint += 1 }
                                        if diagMint < 3 {
                                            hits3X += Double(cx)
                                            hits3Y += Double(cy)
                                            hits3Count += 1
                                            if arcCnt == 4 {
                                                hits4X += Double(cx)
                                                hits4Y += Double(cy)
                                                hits4Count += 1
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        cx += step
                    }
                    cy += step
                }

                if hits3Count >= 3 && hits4Count >= 1 {
                    let bcx = hits4X / Double(hits4Count)
                    let bcy = hits4Y / Double(hits4Count)
                    let bdx = bcx - discCX
                    let bdy = bcy - discCY
                    let bDist = sqrt(bdx * bdx + bdy * bdy)
                    destInMinimap = true
                    destBadgeCenter = (bcx, bcy)
                    if bDist >= onTopBadgeDist {
                        let destHeadingDeg = atan2(bdx, -bdy) * 180.0 / Double.pi
                        let destRelDeg = Self.wrapDegrees180(destHeadingDeg - refArrowAll)
                        destBearing = max(-1.0, min(1.0, destRelDeg / 55.0))
                        destDistNorm = max(0.0, min(1.0, bDist / fwdSpanAll))
                    } else {
                        destBearing = 0.0
                        destDistNorm = 0.0
                    }
                }
            }
        }

        // Stage-5.5 Destination Lock Priority 1B: Compact Interior Pay 'n' Spray Mint-Emerald/Cyan Icon Badge fallback
        // Locks onto compact 18x18 badges continuously from 25m -> 10m -> 5m -> 0m (on top of icon!),
        // while guarding probes against the player arrow disc whenever a long highway route exits the minimap edge.
        if !destInMinimap {
            let marginX = max(6, Int(Double(roiW) * 0.10))
            let marginY = max(6, Int(Double(roiH) * 0.10))
            let ix0 = x0 + marginX
            let ix1 = x1 - marginX
            let iy0 = y0 + marginY
            let iy1 = y1 - marginY
            if ix1 > ix0 + 8 && iy1 > iy0 + 8 {
                let badgeStep = max(2, stridePx)
                let probeOff = max(3, min(7, Int((Double(h) * 0.007).rounded())))
                var badgeXSum = 0.0
                var badgeYSum = 0.0
                var badgeHits = 0
                var minBX = Int.max, maxBX = 0, minBY = Int.max, maxBY = 0
                var py = iy0
                while py < iy1 {
                    let dy = Double(py) - discCY
                    var px = ix0
                    while px < ix1 {
                        let dx = Double(px) - discCX
                        let pR2 = dx * dx + dy * dy
                        let insidePersonalCar: Bool = {
                            guard let pc = personalCarCenter else { return false }
                            let pdx = Double(px) - pc.0
                            let pdy = Double(py) - pc.1
                            return (pdx * pdx + pdy * pdy) <= personalCarMaskR2
                        }()
                        if !insidePersonalCar && (!longRouteExitingEdge || pR2 > exclR2) {
                            let (r, g, b) = sampleRGB(px, py)
                            if g > 180 && (g - r) > 55 && b >= 105 && b <= 235 {
                                var hasWhite = false
                                var hasDark = false
                                let probes: [(Int, Int)] = [
                                    (px - probeOff, py), (px + probeOff, py),
                                    (px, py - probeOff), (px, py + probeOff),
                                    (px - probeOff, py - probeOff), (px + probeOff, py + probeOff)
                                ]
                                for (qx, qy) in probes {
                                    if qx >= x0 && qx < x1 && qy >= y0 && qy < y1 {
                                        if longRouteExitingEdge {
                                            let qdx = Double(qx) - discCX
                                            let qdy = Double(qy) - discCY
                                            if (qdx * qdx + qdy * qdy) <= arrowProbeExclR2 { continue }
                                        }
                                        let (qr, qg, qb) = sampleRGB(qx, qy)
                                        if qr > 215 && qg > 215 && qb > 215 { hasWhite = true }
                                        if qr < 65 && qg < 65 && qb < 65 { hasDark = true }
                                    }
                                }
                                if hasWhite && hasDark {
                                    badgeXSum += Double(px)
                                    badgeYSum += Double(py)
                                    badgeHits += 1
                                    if px < minBX { minBX = px }
                                    if px > maxBX { maxBX = px }
                                    if py < minBY { minBY = py }
                                    if py > maxBY { maxBY = py }
                                }
                            }
                        }
                        px += badgeStep
                    }
                    py += badgeStep
                }
                let spanW = maxBX >= minBX ? (maxBX - minBX) : 0
                let spanH = maxBY >= minBY ? (maxBY - minBY) : 0
                if badgeHits >= 4 && badgeHits <= 80
                    && Double(spanW) <= Double(roiW) * 0.24
                    && Double(spanH) <= Double(roiH) * 0.28 {
                    let bcx = 0.5 * (badgeXSum / Double(badgeHits) + 0.5 * Double(minBX + maxBX))
                    let bcy = 0.5 * (badgeYSum / Double(badgeHits) + 0.5 * Double(minBY + maxBY))
                    let bdx = bcx - discCX
                    let bdy = bcy - discCY
                    let bDist = sqrt(bdx * bdx + bdy * bdy)
                    // Stage-5.5.1: Reject outer-rim pinned badges (bDist > 0.78 * fwdSpanAll) so 0.25+ mi icons never spoof arrival!
                    if bDist <= fwdSpanAll * 0.78 {
                        destInMinimap = true
                        destBadgeCenter = (bcx, bcy)
                        if bDist >= onTopBadgeDist {
                            let destHeadingDeg = atan2(bdx, -bdy) * 180.0 / Double.pi
                            let destRelDeg = Self.wrapDegrees180(destHeadingDeg - refArrowAll)
                            destBearing = max(-1.0, min(1.0, destRelDeg / 55.0))
                            destDistNorm = max(0.0, min(1.0, bDist / fwdSpanAll))
                        } else {
                            // Directly on top of the Pay 'n' Spray icon (< ~4px / < 3m) -> hold arrival lock!
                            destBearing = 0.0
                            destDistNorm = 0.0
                        }
                    }
                }
            }
        }

        if gpsDetected && !activePts.isEmpty {
            let refArrow = refArrowAll
            let refRad = refArrow * Double.pi / 180.0
            let fwdX = sin(refRad)
            let fwdY = -cos(refRad)

            let lookPeak = max(10.0, Double(roiH) * 0.38)
            let lookSigma = max(14.0, Double(roiH) * 0.44)

            // Resolution-scaled Dual-Band Mint-Cyan Lookahead:
            // At 360p (fwdSpan≈58px): NEAR ≈ [6..19px], FAR ≈ [19..67px]
            // At 720p (fwdSpan≈116px): NEAR ≈ [12..38px], FAR ≈ [38..133px] (80–200+ ft upcoming intersection!)
            let fwdSpan = fwdSpanAll
            let nearMaxDist = fwdSpan * 0.33
            let farMaxDist = fwdSpan * 1.15
            let farPeakDist = fwdSpan * 0.58
            let farSigmaDist = max(12.0, fwdSpan * 0.42)

            // Stage-5 4-Point Lookahead Rings ([s10, s25, s50, s80]): radial bands as fraction of fwdSpan
            let ringMinFrac: [Double] = [0.06, 0.20, 0.40, 0.66]
            let ringMaxFrac: [Double] = [0.22, 0.42, 0.68, 1.18]
            var ringVecX = [0.0, 0.0, 0.0, 0.0]
            var ringVecY = [0.0, 0.0, 0.0, 0.0]
            var ringPosX = [0.0, 0.0, 0.0, 0.0]
            var ringPosY = [0.0, 0.0, 0.0, 0.0]
            var ringCount = [0, 0, 0, 0]

            // Edge touch counter & farthest points for strict-interior destination terminus detection
            var edgeTouches = 0
            var distPts: [(dist: Double, px: Double, py: Double)] = []
            distPts.reserveCapacity(activePts.count)

            var allVecX = 0.0, allVecY = 0.0, allWt = 0.0
            var aheadVecX = 0.0, aheadVecY = 0.0, aheadWt = 0.0
            var aheadCount = 0
            var behindCount = 0

            var nearVecX = 0.0, nearVecY = 0.0, nearWt = 0.0
            var nearPosX = 0.0, nearPosY = 0.0
            var nearCount = 0
            var farVecX = 0.0, farVecY = 0.0, farWt = 0.0
            var farPosX = 0.0, farPosY = 0.0
            var farCount = 0

            for pt in activePts {
                let pxd = Double(pt.px)
                let pyd = Double(pt.py)
                let dx = pxd - discCX
                let dy = pyd - discCY
                let dist = sqrt(dx * dx + dy * dy)
                guard dist > 1e-4 else { continue }
                if pxd <= innerX0 || pxd >= innerX1 || pyd <= innerY0 || pyd >= innerY1 {
                    edgeTouches += 1
                }
                distPts.append((dist: dist, px: pxd, py: pyd))

                let ux = dx / dist
                let uy = dy / dist
                let along = dx * fwdX + dy * fwdY
                let dWt = exp(-pow((dist - lookPeak) / lookSigma, 2.0))
                let wt = dWt * (along >= 0.0 ? 1.5 : 0.85)
                allVecX += ux * wt
                allVecY += uy * wt
                allWt += wt

                if along > 0.10 * rMax {
                    aheadVecX += ux * dWt
                    aheadVecY += uy * dWt
                    aheadWt += dWt
                    aheadCount += 1

                    let dFrac = dist / fwdSpan
                    for rk in 0..<4 {
                        if dFrac >= ringMinFrac[rk] && dFrac <= ringMaxFrac[rk] {
                            ringVecX[rk] += ux
                            ringVecY[rk] += uy
                            ringPosX[rk] += dx
                            ringPosY[rk] += dy
                            ringCount[rk] += 1
                        }
                    }

                    if dist <= nearMaxDist {
                        nearVecX += ux
                        nearVecY += uy
                        nearPosX += dx
                        nearPosY += dy
                        nearWt += 1.0
                        nearCount += 1
                    } else if dist <= farMaxDist {
                        let fWt = exp(-pow((dist - farPeakDist) / farSigmaDist, 2.0))
                        farVecX += ux * fWt
                        farVecY += uy * fWt
                        farPosX += dx * fWt
                        farPosY += dy * fWt
                        farWt += fWt
                        farCount += 1
                    }
                } else if along < -0.20 * rMax {
                    behindCount += 1
                }
            }

            if allWt > 1e-5 {
                let rawGpsHeadingDeg = atan2(allVecX, -allVecY) * 180.0 / Double.pi
                let rawTurnDeg = Self.wrapDegrees180(rawGpsHeadingDeg - refArrow)
                let aheadFrac = Double(aheadCount) / Double(matchedCnt)
                let behindFrac = Double(behindCount) / Double(matchedCnt)

                gpsBehindVehicle = (
                    behindCount >= max(4, minPts / 2)
                    && aheadFrac <= 0.18
                    && behindFrac >= 0.70
                    && abs(rawTurnDeg) >= 115.0
                )
                gpsUturnNeeded = gpsBehindVehicle

                if gpsUturnNeeded {
                    gpsHeadingDeg = rawGpsHeadingDeg
                    correctedTurnDeg = rawTurnDeg
                    let uturnSign = Self.resolveUturnSign(correctedTurnDeg: correctedTurnDeg, prevSign: prevUturnSign)
                    correctedNavSteer = uturnSign * 0.95
                    minimapNearSteer = correctedNavSteer
                    minimapFarSteer = correctedNavSteer
                    minimapTurnAhead = 1.0
                    routeSteer4 = [correctedNavSteer, correctedNavSteer, correctedNavSteer, correctedNavSteer]
                    routeTurnAheadDeg = correctedTurnDeg
                } else {
                    if aheadCount >= max(4, minPts / 2) && aheadWt > 0.01 {
                        gpsHeadingDeg = atan2(aheadVecX, -aheadVecY) * 180.0 / Double.pi
                    } else {
                        gpsHeadingDeg = rawGpsHeadingDeg
                    }
                    correctedTurnDeg = Self.wrapDegrees180(gpsHeadingDeg - refArrow)
                    correctedNavSteer = max(-1.0, min(1.0, correctedTurnDeg / 55.0))

                    let minBandPts = max(3, minPts / 3)
                    let hasNear = nearCount >= minBandPts && nearWt > 0.01
                    let hasFar = farCount >= minBandPts && farWt > 0.01

                    var nearHeadingDeg = gpsHeadingDeg
                    if hasNear {
                        nearHeadingDeg = atan2(nearVecX, -nearVecY) * 180.0 / Double.pi
                        let nearTurnDeg = Self.wrapDegrees180(nearHeadingDeg - refArrow)
                        minimapNearSteer = max(-1.0, min(1.0, nearTurnDeg / 55.0))
                    } else {
                        minimapNearSteer = correctedNavSteer
                    }

                    if hasFar {
                        let farOriginHeadingDeg = atan2(farVecX, -farVecY) * 180.0 / Double.pi
                        let farOriginTurnDeg = Self.wrapDegrees180(farOriginHeadingDeg - refArrow)
                        if hasNear {
                            let ncx = nearPosX / nearWt
                            let ncy = nearPosY / nearWt
                            let fcx = farPosX / farWt
                            let fcy = farPosY / farWt
                            let bdx = fcx - ncx
                            let bdy = fcy - ncy
                            let bendDist = sqrt(bdx * bdx + bdy * bdy)
                            if bendDist >= fwdSpan * 0.10 {
                                let bendHeadingDeg = atan2(bdx, -bdy) * 180.0 / Double.pi
                                let bendTurnDeg = Self.wrapDegrees180(bendHeadingDeg - refArrow)
                                let bendDeltaDeg = Self.wrapDegrees180(bendHeadingDeg - nearHeadingDeg)
                                let farEffDeg = 0.45 * farOriginTurnDeg + 0.55 * bendTurnDeg
                                minimapFarSteer = max(-1.0, min(1.0, farEffDeg / 55.0))
                                minimapTurnAhead = max(0.0, min(1.0, max(abs(bendDeltaDeg) / 45.0, abs(farEffDeg) / 50.0)))
                            } else {
                                minimapFarSteer = max(-1.0, min(1.0, farOriginTurnDeg / 55.0))
                                minimapTurnAhead = max(0.0, min(1.0, abs(farOriginTurnDeg) / 50.0))
                            }
                        } else {
                            minimapFarSteer = max(-1.0, min(1.0, farOriginTurnDeg / 55.0))
                            minimapTurnAhead = max(0.0, min(1.0, abs(farOriginTurnDeg) / 50.0))
                        }
                    } else if hasNear {
                        minimapFarSteer = minimapNearSteer
                        minimapTurnAhead = max(0.0, min(1.0, abs(minimapNearSteer)))
                    }

                    // Stage-5 4-Point Lookahead (`steer4 = [s10, s25, s50, s80]` + signed `turnAheadDeg`)
                    let minRingPts = 2
                    var ringValid = [false, false, false, false]
                    var ringTurnDegs = [0.0, 0.0, 0.0, 0.0]
                    var ringCX = [0.0, 0.0, 0.0, 0.0]
                    var ringCY = [0.0, 0.0, 0.0, 0.0]
                    for rk in 0..<4 {
                        if ringCount[rk] >= minRingPts {
                            ringValid[rk] = true
                            let rh = atan2(ringVecX[rk], -ringVecY[rk]) * 180.0 / Double.pi
                            ringTurnDegs[rk] = Self.wrapDegrees180(rh - refArrow)
                            routeSteer4[rk] = max(-1.0, min(1.0, ringTurnDegs[rk] / 55.0))
                            ringCX[rk] = ringPosX[rk] / Double(ringCount[rk])
                            ringCY[rk] = ringPosY[rk] / Double(ringCount[rk])
                        }
                    }
                    // Fill any sparse/empty ring smoothly from nearest valid ring (or fallback to near/far)
                    for rk in 0..<4 where !ringValid[rk] {
                        var filled = false
                        for d in 1...3 {
                            if rk - d >= 0 && ringValid[rk - d] {
                                routeSteer4[rk] = routeSteer4[rk - d]
                                ringTurnDegs[rk] = ringTurnDegs[rk - d]
                                filled = true
                                break
                            }
                            if rk + d < 4 && ringValid[rk + d] {
                                routeSteer4[rk] = routeSteer4[rk + d]
                                ringTurnDegs[rk] = ringTurnDegs[rk + d]
                                filled = true
                                break
                            }
                        }
                        if !filled {
                            routeSteer4[rk] = rk <= 1 ? minimapNearSteer : minimapFarSteer
                            ringTurnDegs[rk] = routeSteer4[rk] * 55.0
                        }
                    }

                    // Signed upcoming bend angle (`turnAheadDeg` in [-180, +180]): max-magnitude of far ring turn & chord bend
                    var bestSignedDeg = 0.0
                    for rk in 1..<4 where ringValid[rk] {
                        if abs(ringTurnDegs[rk]) > abs(bestSignedDeg) {
                            bestSignedDeg = ringTurnDegs[rk]
                        }
                    }
                    // Chord tangent from earliest valid near ring (0 or 1) to latest valid far ring (2 or 3)
                    let nearIdx: Int? = ringValid[1] ? 1 : (ringValid[0] ? 0 : nil)
                    let farIdx: Int? = ringValid[3] ? 3 : (ringValid[2] ? 2 : nil)
                    if let ni = nearIdx, let fi = farIdx, fi > ni {
                        let bdx = ringCX[fi] - ringCX[ni]
                        let bdy = ringCY[fi] - ringCY[ni]
                        let bDist = sqrt(bdx * bdx + bdy * bdy)
                        if bDist >= fwdSpan * 0.10 {
                            let chordHeadingDeg = atan2(bdx, -bdy) * 180.0 / Double.pi
                            let chordTurnDeg = Self.wrapDegrees180(chordHeadingDeg - refArrow)
                            if abs(chordTurnDeg) > abs(bestSignedDeg) {
                                bestSignedDeg = chordTurnDeg
                            }
                        }
                    }
                    routeTurnAheadDeg = max(-180.0, min(180.0, bestSignedDeg))
                }

                // Stage-5.5 Destination Lock Priority 2: Active GPS route terminates strictly inside the minimap card
                // Keeps destInMinimap & destBearing continuous all the way down to the shop curb (< 10-25m)!
                if !destInMinimap && edgeTouches <= maxAllowedEdgeTouches && !distPts.isEmpty {
                    distPts.sort { $0.dist > $1.dist }
                    let topK = max(1, min(6, distPts.count / 12))
                    var tipX = 0.0
                    var tipY = 0.0
                    for i in 0..<topK {
                        tipX += distPts[i].px
                        tipY += distPts[i].py
                    }
                    tipX /= Double(topK)
                    tipY /= Double(topK)
                    let tdx = tipX - discCX
                    let tdy = tipY - discCY
                    let tipDist = sqrt(tdx * tdx + tdy * tdy)
                    let strictlyInside = (tipX > innerX0 && tipX < innerX1 && tipY > innerY0 && tipY < innerY1)
                    // Stage-5.5.1: Without a Priority-1 interior badge, reject perspective-tapered horizon tips
                    // (top 26% of 3D minimap or > 0.52*fwdSpan; tightened to <= 0.38*fwdSpan while 1★+ siren flashes wash out distant cyan!).
                    let horizonFloorY = Double(y0) + Double(roiH) * 0.26
                    let maxTerminusDist = isPoliceFlashingMinimap ? (fwdSpan * 0.38) : (fwdSpan * 0.52)
                    if strictlyInside && tipY > horizonFloorY && tipDist <= maxTerminusDist {
                        destInMinimap = true
                        if tipDist >= minDestDist {
                            let destHeadingDeg = atan2(tdx, -tdy) * 180.0 / Double.pi
                            let destRelDeg = Self.wrapDegrees180(destHeadingDeg - refArrow)
                            destBearing = max(-1.0, min(1.0, destRelDeg / 55.0))
                            destDistNorm = max(0.0, min(1.0, tipDist / fwdSpan))
                        } else {
                            destBearing = 0.0
                            destDistNorm = 0.0
                        }
                    }
                }
                depthAlignedBias = max(-1.0, min(1.0, gpsHeadingDeg / 60.0))
            }
        }

        // Stage-5.5 Destination Lock Priority 3 (Close-Range 5-25m Curb-Stub Fallback):
        // Within ~25m of the Pay 'n' Spray curb, the trailing Mint-Cyan GPS stub shrinks below full-route `minPts` (~22 cells at 720p),
        // dropping `gpsDetected` to false. If 4..48 strictly-interior, zero-edge-touch Mint-Cyan cells remain clustered within 0.40*fwdSpan,
        // keep `destInMinimap` & `destBearing` locked smoothly all the way into the garage bay!
        if !destInMinimap && !longRouteExitingEdge && rawCyanPts.count >= 4 && rawCyanPts.count <= 48 {
            var stubEdgeTouches = 0
            var minSX = Int.max, maxSX = 0, minSY = Int.max, maxSY = 0
            var stubDistPts: [(dist: Double, px: Double, py: Double)] = []
            stubDistPts.reserveCapacity(rawCyanPts.count)
            var maxStubDist = 0.0
            for pt in rawCyanPts {
                let pxd = Double(pt.px)
                let pyd = Double(pt.py)
                if pxd <= innerX0 || pxd >= innerX1 || pyd <= innerY0 || pyd >= innerY1 {
                    stubEdgeTouches += 1
                    break
                }
                let dx = pxd - discCX
                let dy = pyd - discCY
                let d = sqrt(dx * dx + dy * dy)
                if d > maxStubDist { maxStubDist = d }
                if pt.px < minSX { minSX = pt.px }
                if pt.px > maxSX { maxSX = pt.px }
                if pt.py < minSY { minSY = pt.py }
                if pt.py > maxSY { maxSY = pt.py }
                stubDistPts.append((dist: d, px: pxd, py: pyd))
            }
            let stubW = maxSX >= minSX ? (maxSX - minSX) : 0
            let stubH = maxSY >= minSY ? (maxSY - minSY) : 0
            let maxStubSpan = max(24.0, Double(roiH) * 0.28)
            if stubEdgeTouches == 0
                && !stubDistPts.isEmpty
                && maxStubDist <= fwdSpanAll * 0.42
                && Double(stubW) <= maxStubSpan
                && Double(stubH) <= maxStubSpan {
                stubDistPts.sort { $0.dist > $1.dist }
                let topK = max(1, min(4, stubDistPts.count / 2))
                var tipX = 0.0
                var tipY = 0.0
                for i in 0..<topK {
                    tipX += stubDistPts[i].px
                    tipY += stubDistPts[i].py
                }
                tipX /= Double(topK)
                tipY /= Double(topK)
                let tdx = tipX - discCX
                let tdy = tipY - discCY
                let tipDist = sqrt(tdx * tdx + tdy * tdy)
                destInMinimap = true
                if tipDist >= minDestDist {
                    let destHeadingDeg = atan2(tdx, -tdy) * 180.0 / Double.pi
                    let destRelDeg = Self.wrapDegrees180(destHeadingDeg - refArrowAll)
                    destBearing = max(-1.0, min(1.0, destRelDeg / 55.0))
                    destDistNorm = max(0.0, min(1.0, tipDist / fwdSpanAll))
                } else {
                    destBearing = 0.0
                    destDistNorm = 0.0
                }
            }
        }

        // Stage-5.2 + Stage-5.6.4 Minimap Water & Road Radar (< 0.03 ms CPU, 24 rays x 5 radii around player arrow):
        // Separates GTA VI cyan-blue water vs neutral light-gray roads & dry land in BOTH normal mode AND during
        // 1★+ semi-transparent red wanted overlays (linear alpha un-mixing against C_red=(235,35,45) + uniform
        // dark-maroon river detection), while still zeroing landConf on extreme solid neon-red/royal-blue siren flashes!
        let minimapGeoSnap: V3MinimapGeoSnapshot = {
            let scale = max(0.45, Double(h) / 720.0)
            let radii: [Double] = [16.0, 24.0, 32.0, 40.0, 48.0].map { max(rMax * 1.40, $0 * scale) }
            let nRays = 24
            var totalSamples = 0
            var flashSamples = 0
            var redTintVotes = 0

            struct GeoProbe {
                let relDeg: Double
                let uxRel: Double
                let uyRel: Double
                let proxWt: Double
                let r: Int
                let g: Int
                let b: Int
                let lum: Int
            }
            var probes: [GeoProbe] = []
            probes.reserveCapacity(nRays * radii.count)
            var rgVals: [Int] = []
            var rbVals: [Int] = []
            var brValsAll: [Int] = []
            var lumVals: [Int] = []
            var lumValsBright: [Int] = []
            rgVals.reserveCapacity(nRays * radii.count)
            rbVals.reserveCapacity(nRays * radii.count)
            brValsAll.reserveCapacity(nRays * radii.count)
            lumVals.reserveCapacity(nRays * radii.count)
            lumValsBright.reserveCapacity(nRays * radii.count)

            // Stage-5.6.6: When on-foot (`minimapGeoCameraUp == true`), use camera-up (`0°`) instead of Jason's
            // sideways body chevron (`refArrowAll`) so `waterAhead/Left/Right` & `landBearing` match PS5 camera-space Left Stick 1:1!
            let geoRefHeading = minimapGeoCameraUp ? 0.0 : refArrowAll

            for ri in 0..<nRays {
                let relDeg = -180.0 + (Double(ri) + 0.5) * (360.0 / Double(nRays))
                let absDeg = geoRefHeading + relDeg
                let absRad = absDeg * Double.pi / 180.0
                let uxAbs = sin(absRad)
                let uyAbs = -cos(absRad)
                let relRad = relDeg * Double.pi / 180.0
                let uxRel = sin(relRad)
                let uyRel = -cos(relRad)

                for (rIdx, rad) in radii.enumerated() {
                    let px = Int((discCX + uxAbs * rad).rounded())
                    let py = Int((discCY + uyAbs * rad).rounded())
                    if px < x0 || px >= x1 || py < y0 || py >= y1 { continue }
                    totalSamples += 1
                    let (r, g, b) = sampleRGB(px, py)

                    // 1) Extreme solid neon-red / royal-blue police siren flash detection (still zeros landConf!)
                    let isExtremePoliceFlash = (r >= 195 && (r - g) >= 105 && (r - b) >= 105)
                        || (b >= 165 && (b - r) >= 60 && (b - g) >= 35)
                    if isExtremePoliceFlash {
                        flashSamples += 1
                        continue
                    }

                    // 2) Skip active GPS route lines (bright Mint-Cyan / Purple / Yellow) so GPS never aliases as water/land
                    let isCyanGPS = (g > 170 && b > 150 && (g - r) > 55 && (b - r) > 55 && abs(g - b) <= 45 && (b - g) < 42)
                    let isPurpleGPS = (r > 130 && b > 140 && Double(g) < Double(min(r, b)) * 0.72 && (r - g) > 45 && (b - g) > 55)
                    let isYellowGPS = (r > 195 && g > 165 && b < 105 && (r - b) > 95)
                    if isCyanGPS || isPurpleGPS || isYellowGPS { continue }

                    let lum = (r + g + b) / 3
                    if lum < 12 { continue } // skip pure-black borders/letterbox while retaining GTA VI nighttime dark-theme land (lum~25..35)
                    lumVals.append(lum)
                    brValsAll.append(b - r)
                    if lum >= 45 {
                        let rg = r - g
                        let rb = r - b
                        if rg >= 22 && rb >= 18 {
                            redTintVotes += 1
                        }
                        rgVals.append(rg)
                        rbVals.append(rb)
                        lumValsBright.append(lum)
                    }
                    let rFrac = Double(rIdx) / Double(max(1, radii.count - 1))
                    let proxWt = 1.35 - 0.50 * rFrac
                    probes.append(GeoProbe(relDeg: relDeg, uxRel: uxRel, uyRel: uyRel, proxWt: proxWt, r: r, g: g, b: b, lum: lum))
                }
            }

            let flashFrac = Double(flashSamples) / Double(max(1, totalSamples))
            if totalSamples < 24 || probes.count < 20 || flashFrac >= 0.14 {
                return .empty
            }

            lumVals.sort()
            brValsAll.sort()
            let nAll = probes.count
            let p85LumAll = lumVals[min(nAll - 1, (nAll * 85) / 100)]
            let p85BRAll = brValsAll[min(nAll - 1, (nAll * 85) / 100)]

            var isRedWantedMode = false
            var redAlpha = 0.0
            var invOneMinusAlpha = 1.0
            var isAllDarkMaroonWater = false
            var medRG = 0
            if lumValsBright.count >= 20 {
                rgVals.sort()
                rbVals.sort()
                lumValsBright.sort()
                let nB = lumValsBright.count
                medRG = rgVals[nB / 2]
                let medRB = rbVals[nB / 2]
                let p85RG = rgVals[min(nB - 1, (nB * 85) / 100)]
                let p15LumB = lumValsBright[(nB * 15) / 100]
                let p85LumB = lumValsBright[min(nB - 1, (nB * 85) / 100)]
                let redTintFrac = Double(redTintVotes) / Double(nB)
                isRedWantedMode = (redTintFrac >= 0.55 && medRG >= 22 && medRB >= 18)
                redAlpha = isRedWantedMode ? max(0.10, min(0.55, Double(p85RG) / 200.0)) : 0.0
                invOneMinusAlpha = 1.0 / max(0.35, 1.0 - redAlpha)
                isAllDarkMaroonWater = (isRedWantedMode && p85LumB <= 98 && (p85LumB - p15LumB) <= 14 && medRG >= 36)
            }
            // Stage-5.6.8 (E200 P0 Fix): GTA VI Nighttime Dark-Theme Minimap (dry land RGB~(23,23,35) lum~27 B-R~+12;
            // bay water RGB~(40,40,63) lum~45 B-R~+24). Require `p85BRAll >= 8` so flat neutral-gray pause/loading screens stay `.empty`!
            let isNightDarkTheme = (!isRedWantedMode && p85LumAll >= 24 && p85LumAll <= 78 && p85BRAll >= 8)
            if !isNightDarkTheme && lumValsBright.count < 20 {
                return .empty
            }

            var validGeo = 0
            var frontValid = 0, frontWater = 0, frontRoad = 0
            var leftValid = 0, leftWater = 0
            var rightValid = 0, rightWater = 0
            var landVecX = 0.0, landVecY = 0.0
            var totalWater = 0, totalLand = 0

            for p in probes {
                let r = p.r, g = p.g, b = p.b, lum = p.lum
                if !isNightDarkTheme && lum < 45 { continue }
                let isWater: Bool
                let isRoad: Bool
                let isLand: Bool
                if isNightDarkTheme {
                    let cmax = max(r, max(g, b))
                    let cmin = min(r, min(g, b))
                    // Nighttime bay water (`RGB ≈ (40, 40, 63)`, `B-R >= 18, B-G >= 17, B in [48..105], R <= 65, |G-R| <= 14`)
                    isWater = (b - r) >= 18 && (b - g) >= 17 && b >= 48 && b <= 105 && r <= 65 && abs(g - r) <= 14
                    // Nighttime road & dry land (`RGB ≈ (23, 23, 35)`, `lum in [14..72], B-R <= 17`)
                    isRoad = !isWater && lum >= 44 && lum <= 115 && (cmax - cmin) <= 22
                    isLand = isRoad || (!isWater && lum >= 14 && lum <= 72 && (b - r) <= 17)
                } else if !isRedWantedMode {
                    let cmax = max(r, max(g, b))
                    let cmin = min(r, min(g, b))
                    // 3) Calibrated GTA VI daytime minimap cyan-blue water (Vice River / Canal / Biscayne Bay)
                    isWater = (g - r) >= 22 && (b - r) >= 26 && (b - g) >= -8 && (b - g) <= 34
                        && r <= 150 && g >= 75 && g <= 192 && b >= 85 && b <= 212
                    // 4) Calibrated GTA VI neutral light-gray drivable road vs broader dry land/buildings/parks
                    isRoad = !isWater && lum >= 105 && lum <= 225 && (cmax - cmin) <= 24
                    let isPark = !isWater && lum >= 70 && (g - r) >= 10 && (g - b) >= 8
                    isLand = isRoad || isPark || (!isWater && lum >= 70 && (b - r) < 20 && (cmax - cmin) <= 32)
                } else {
                    // Stage-5.6.4: Linear red-wanted alpha un-mixing (`C_orig = (C_obs - alpha * C_red) / (1 - alpha)`)
                    // Require raw red-tint `(r-g)>=22 && (r-b)>=16` on water pixels so HUD icons drawn ON TOP of the
                    // wanted tint can never un-mix into false cyan water!
                    let r0 = max(0.0, min(255.0, (Double(r) - redAlpha * 235.0) * invOneMinusAlpha))
                    let g0 = max(0.0, min(255.0, (Double(g) - redAlpha * 35.0) * invOneMinusAlpha))
                    let b0 = max(0.0, min(255.0, (Double(b) - redAlpha * 45.0) * invOneMinusAlpha))
                    let lum0 = (r0 + g0 + b0) / 3.0
                    let hasRawRedTint = ((r - g) >= 22 && (r - b) >= 16)
                    isWater = hasRawRedTint && (
                        (b0 >= r0 + 20.0 && g0 >= r0 + 10.0 && b0 >= g0 + 1.0 && lum0 <= 125.0)
                        || (isAllDarkMaroonWater && lum <= 98 && (r - g) >= 36)
                    )
                    isRoad = !isWater && lum0 >= 122.0 && abs(g0 - r0) <= 24.0
                    isLand = isRoad || (!isWater && lum0 >= 55.0 && abs(g0 - r0) <= 32.0)
                }

                if isWater || isLand {
                    validGeo += 1
                    if abs(p.relDeg) <= 45.0 {
                        frontValid += 1
                        if isWater { frontWater += 1 }
                        if isRoad { frontRoad += 1 }
                    } else if p.relDeg < -45.0 && p.relDeg >= -135.0 {
                        leftValid += 1
                        if isWater { leftWater += 1 }
                    } else if p.relDeg > 45.0 && p.relDeg <= 135.0 {
                        rightValid += 1
                        if isWater { rightWater += 1 }
                    }

                    if isWater {
                        totalWater += 1
                        landVecX -= p.uxRel * 1.20 * p.proxWt
                        landVecY -= p.uyRel * 1.20 * p.proxWt
                    } else {
                        totalLand += 1
                        let lw = isRoad ? 1.40 : 1.00
                        landVecX += p.uxRel * lw * p.proxWt
                        landVecY += p.uyRel * lw * p.proxWt
                    }
                }
            }

            if validGeo < 20 {
                return .empty
            }

            let waterAhead = frontValid > 0 ? Double(frontWater) / Double(frontValid) : 0.0
            let waterLeft = leftValid > 0 ? Double(leftWater) / Double(leftValid) : 0.0
            let waterRight = rightValid > 0 ? Double(rightWater) / Double(rightValid) : 0.0
            let roadAhead = frontValid > 0 ? Double(frontRoad) / Double(frontValid) : 0.0

            var landBearing = 0.0
            let vecMag = sqrt(landVecX * landVecX + landVecY * landVecY)
            if vecMag > 1e-4 && (totalWater > 0 || totalLand > 0) {
                let relDeg = atan2(landVecX, -landVecY) * 180.0 / Double.pi
                if abs(relDeg) > 115.0 {
                    landBearing = (relDeg < -1.0) ? -0.95 : 0.95
                } else {
                    landBearing = max(-1.0, min(1.0, relDeg / 60.0))
                }
            }

            let knownFrac = Double(validGeo) / Double(max(1, totalSamples))
            let flashPenalty = max(0.0, min(1.0, 1.0 - flashFrac / 0.14))
            let landConf = max(0.0, min(1.0, knownFrac * flashPenalty))

            return V3MinimapGeoSnapshot(
                waterAhead: waterAhead,
                waterLeft: waterLeft,
                waterRight: waterRight,
                roadAhead: roadAhead,
                landBearing: landBearing,
                landConf: landConf
            )
        }()

        // (Step 4B Personal Vehicle Minimap Icon Radar runs earlier in Step 1B so its `±14px` cyan mask protects GPS/route & destInMinimap!)

        // --- 4C. Stage-5.6.2 Priority 1B: Post-Arrival Unringed Pay 'n' Spray `[spray]` Courtyard Tracker (`< 0.03 ms` CPU) ---
        // Strictly event-gated (`allowPostArrivalUnringedPayNSpray == true` ONLY within 45s of seeing a real 4-arc Mint-Cyan ring!).
        // When GTA VI auto-clears the waypoint & 4-arc ring at < 30 ft outside an open bay (E98 c06 24s..38s & E86 36s!),
        // this locks onto the distinctive asymmetric 30x30 peach/cream `[spray]` badge (lower-left black spray can, upper-right
        // black spray cone, lower-right 100% pure peach — 0% FP on symmetric `[shirt]` / `[basket]` / `[carwash]` icons!).
        var destFromPostArrivalUnringed = false
        if allowPostArrivalUnringedPayNSpray && !destInMinimap && roiW >= 48 && roiH >= 32 {
            let sX0 = max(0, x0 - max(2, Int((Double(roiW) * 0.025).rounded())))
            let sX1 = min(w, x1 + max(2, Int((Double(roiW) * 0.025).rounded())))
            let sY0 = max(0, y0 - max(2, Int((Double(roiH) * 0.025).rounded())))
            let sY1 = min(h, y1 + max(2, Int((Double(roiH) * 0.035).rounded())))
            let sw = sX1 - sX0
            let sh = sY1 - sY0
            let scaleX = Double(w) / 1280.0
            let scaleY = Double(h) / 720.0
            let bw = max(12, Int((30.0 * scaleX).rounded()))
            let bh = max(12, Int((30.0 * scaleY).rounded()))
            if sw > bw + 2 && sh > bh + 2 {
                let strideW = sw + 1
                var iDark = [Int32](repeating: 0, count: (sh + 1) * strideW)
                var iPeach = [Int32](repeating: 0, count: (sh + 1) * strideW)
                var iBad = [Int32](repeating: 0, count: (sh + 1) * strideW)

                for ry in 0..<sh {
                    let rowBase = (ry + 1) * strideW
                    let prevBase = ry * strideW
                    var rowD: Int32 = 0
                    var rowP: Int32 = 0
                    var rowB: Int32 = 0
                    let py = sY0 + ry
                    for rx in 0..<sw {
                        let (r, g, b) = sampleRGB(sX0 + rx, py)
                        let lum = (r * 77 + g * 150 + b * 29) >> 8
                        let isD = lum < 65
                        let rg = r - g
                        let rb = r - b
                        let isP = (r >= 192 && g >= 166 && b >= 166 && rg >= 6 && rg <= 46 && rb >= 4 && rb <= 46 && abs(g - b) <= 20)
                        let isB = ((rg >= 55 && r >= 170)
                            || (b - g >= 25 && b >= 145)
                            || (g - r >= 25 && g >= 130)
                            || (rb >= 55 && g - b >= 42 && r >= 145))
                        if isD { rowD &+= 1 }
                        if isP { rowP &+= 1 }
                        if isB { rowB &+= 1 }
                        let idx = rowBase + rx + 1
                        let prevIdx = prevBase + rx + 1
                        iDark[idx] = iDark[prevIdx] &+ rowD
                        iPeach[idx] = iPeach[prevIdx] &+ rowP
                        iBad[idx] = iBad[prevIdx] &+ rowB
                    }
                }

                @inline(__always)
                func sprayBoxMean(_ tbl: [Int32], _ bx0: Int, _ by0: Int, _ bx1: Int, _ by1: Int) -> Double {
                    let cx0 = max(0, min(sw, bx0))
                    let cx1 = max(cx0, min(sw, bx1))
                    let cy0 = max(0, min(sh, by0))
                    let cy1 = max(cy0, min(sh, by1))
                    let area = (cx1 - cx0) * (cy1 - cy0)
                    guard area > 0 else { return 0.0 }
                    let s = tbl[cy1 * strideW + cx1] - tbl[cy0 * strideW + cx1] - tbl[cy1 * strideW + cx0] + tbl[cy0 * strideW + cx0]
                    return Double(s) / Double(area)
                }

                let maxDist = fwdSpanAll * 0.72
                let maxDist2 = maxDist * maxDist
                let sepDist = max(10.0, 20.0 * min(scaleX, scaleY))
                let sepDist2 = sepDist * sepDist
                let b4 = max(2, (bw * 13) / 100)
                let b5 = max(2, (bw * 17) / 100)
                let h4 = max(2, (bh * 13) / 100)
                let h5 = max(2, (bh * 17) / 100)

                var bestScore = 0.0
                var bestCX = 0.0
                var bestCY = 0.0
                let maxY = sh - bh
                let maxX = sw - bw
                for ry in 0..<maxY {
                    let candCY = Double(sY0 + ry) + Double(bh) * 0.5
                    let dy = candCY - discCY
                    if dy * dy > maxDist2 { continue }
                    for rx in 0..<maxX {
                        let candCX = Double(sX0 + rx) + Double(bw) * 0.5
                        let dx = candCX - discCX
                        let dist2 = dx * dx + dy * dy
                        if dist2 > maxDist2 { continue }
                        if sprayBoxMean(iBad, rx, ry, rx + bw, ry + bh) > 0.08 { continue }
                        let pTot = sprayBoxMean(iPeach, rx, ry, rx + bw, ry + bh)
                        if pTot < 0.20 { continue }

                        // Rounded-square dark border (top, bottom, left; right may be occluded when arrow overlaps!)
                        let topB = sprayBoxMean(iDark, rx + b5, ry, rx + bw - b5, ry + h4)
                        if topB < 0.20 { continue }
                        let botB = sprayBoxMean(iDark, rx + b5, ry + bh - h4, rx + bw - b5, ry + bh)
                        if botB < 0.20 { continue }
                        let leftB = sprayBoxMean(iDark, rx, ry + h5, rx + b4, ry + bh - h5)
                        if leftB < 0.20 { continue }

                        // Lower-left solid black spray-can body (`x: 13..47%, y: 50..83%`)
                        let blD = sprayBoxMean(iDark, rx + (bw * 13) / 100, ry + (bh * 50) / 100, rx + (bw * 47) / 100, ry + (bh * 83) / 100)
                        if blD < 0.55 { continue }
                        // Upper-left peach margin around nozzle (`x: 13..50%, y: 10..47%`)
                        let ulP = sprayBoxMean(iPeach, rx + (bw * 13) / 100, ry + (bh * 10) / 100, rx + (bw * 50) / 100, ry + (bh * 47) / 100)
                        if ulP < 0.45 { continue }
                        // Upper-right black spray cone (`x: 47..87%, y: 17..47%`)
                        // Stage-5.6.4b: When a white cooldown clock badge (`🕒`) sits on the top-right corner, it can
                        // partially occlude the spray cone (`urD` drops into `0.28..0.44`); allow it only if white clock
                        // pixels are present in the top-right corner!
                        let urD = sprayBoxMean(iDark, rx + (bw * 47) / 100, ry + (bh * 17) / 100, rx + (bw * 87) / 100, ry + (bh * 47) / 100)
                        if urD < 0.28 { continue }
                        if urD < 0.45 {
                            let ckX0 = max(0, sX0 + rx + (bw * 50) / 100)
                            let ckX1 = min(w, sX0 + rx + (bw * 118) / 100)
                            let ckY0 = max(0, sY0 + ry - (bh * 18) / 100)
                            let ckY1 = min(h, sY0 + ry + (bh * 48) / 100)
                            var wCk = 0, tCk = 0
                            if ckX1 > ckX0 && ckY1 > ckY0 {
                                var qy = ckY0
                                while qy < ckY1 {
                                    var qx = ckX0
                                    while qx < ckX1 {
                                        let (cr, cg, cb) = sampleRGB(qx, qy)
                                        let cl = (cr + cg + cb) / 3
                                        let cch = max(cr, max(cg, cb)) - min(cr, min(cg, cb))
                                        tCk += 1
                                        if cl >= 215 && cch <= 18 { wCk += 1 }
                                        qx += 2
                                    }
                                    qy += 2
                                }
                            }
                            if tCk == 0 || Double(wCk) / Double(tCk) < 0.105 { continue }
                        }

                        var sc = 0.0
                        if dist2 >= sepDist2 {
                            // Separated from player arrow -> strictly enforce Pay 'n' Spray asymmetric pure-peach lower-right!
                            let brP = sprayBoxMean(iPeach, rx + (bw * 53) / 100, ry + (bh * 53) / 100, rx + (bw * 87) / 100, ry + (bh * 87) / 100)
                            let brD = sprayBoxMean(iDark, rx + (bw * 53) / 100, ry + (bh * 53) / 100, rx + (bw * 87) / 100, ry + (bh * 87) / 100)
                            if brP < 0.72 || brD > 0.12 || pTot < 0.34 { continue }
                            sc = pTot + blD + ulP + brP + urD - brD
                        } else {
                            // Player arrow directly overlaps right side of `[spray]` (literally touching the open bay door!)
                            let leftP = sprayBoxMean(iPeach, rx + 2, ry + 2, rx + bw / 2, ry + bh - 2)
                            if leftP < 0.32 || topB < 0.30 || leftB < 0.30 { continue }
                            sc = pTot + blD + ulP + urD + leftP
                        }
                        if sc > bestScore {
                            bestScore = sc
                            bestCX = candCX
                            bestCY = candCY
                        }
                    }
                }

                if bestScore >= 2.40 {
                    destInMinimap = true
                    destFromPostArrivalUnringed = true
                    destBadgeCenter = (bestCX, bestCY)
                    let bdx = bestCX - discCX
                    let bdy = bestCY - discCY
                    let bDist = sqrt(bdx * bdx + bdy * bdy)
                    if bDist >= onTopBadgeDist {
                        let destHeadingDeg = atan2(bdx, -bdy) * 180.0 / Double.pi
                        let destRelDeg = Self.wrapDegrees180(destHeadingDeg - refArrowAll)
                        destBearing = max(-1.0, min(1.0, destRelDeg / 55.0))
                        destDistNorm = max(0.0, min(1.0, bDist / fwdSpanAll))
                    } else {
                        destBearing = 0.0
                        destDistNorm = 0.0
                    }
                }
            }
        }

        // --- 4D. Stage-5.6.4b: Pay 'n' Spray Cooldown Clock Badge (`🕒`) Detector (`< 0.005 ms` CPU) ---
        // When a Pay 'n' Spray branch is on cooldown, GTA VI overlays a bright white circular clock disc
        // (`lum >= 215, chroma <= 18`) with dark clock hands & border (`lum <= 85`) on the top-right corner
        // of the `[spray]` badge. Exclude player arrow disc pixels so driving over an open `[spray]` never spoofs cooldown!
        var destOnCooldown = false
        if destInMinimap, let (bcx, bcy) = destBadgeCenter {
            let scaleX = Double(w) / 1280.0
            let scaleY = Double(h) / 720.0
            let bw = max(12.0, 30.0 * scaleX)
            let bh = max(12.0, 30.0 * scaleY)
            let ckX0 = max(0, Int(bcx.rounded()))
            let ckX1 = min(w, Int((bcx + bw * 0.68).rounded()))
            let ckY0 = max(0, Int((bcy - bh * 0.68).rounded()))
            let ckY1 = min(h, Int((bcy - bh * 0.02).rounded()))
            if ckX1 > ckX0 + 4 && ckY1 > ckY0 + 4 {
                let arrowExclR = max(10.0, 12.0 * min(scaleX, scaleY))
                let arrowExclR2 = arrowExclR * arrowExclR
                let clockCX = bcx + bw * 0.34
                let clockCY = bcy - bh * 0.34
                let innerR2 = (bw * 0.18) * (bw * 0.18)
                var tot = 0
                var whiteCnt = 0
                var darkCnt = 0
                var innerDarkCnt = 0
                for py in ckY0..<ckY1 {
                    let ady = Double(py) - discCY
                    let cdy = Double(py) - clockCY
                    for px in ckX0..<ckX1 {
                        let adx = Double(px) - discCX
                        if (adx * adx + ady * ady) <= arrowExclR2 { continue }
                        let (r, g, b) = sampleRGB(px, py)
                        let lum = (r + g + b) / 3
                        let chroma = max(r, max(g, b)) - min(r, min(g, b))
                        tot += 1
                        if lum >= 215 && chroma <= 18 {
                            whiteCnt += 1
                        } else if lum <= 85 {
                            darkCnt += 1
                            let cdx = Double(px) - clockCX
                            if (cdx * cdx + cdy * cdy) <= innerR2 {
                                innerDarkCnt += 1
                            }
                        }
                    }
                }
                if tot >= 40 {
                    let wFrac = Double(whiteCnt) / Double(tot)
                    let dFrac = Double(darkCnt) / Double(tot)
                    if wFrac >= 0.105 && dFrac >= 0.16 && innerDarkCnt >= 3 {
                        destOnCooldown = true
                    }
                }
            }
        }

        let routeSnap = V3RouteSnapshot(
            active: gpsDetected,
            steer4: routeSteer4,
            turnAheadDeg: routeTurnAheadDeg,
            destInMinimap: destInMinimap,
            destBearing: destBearing,
            destDistNorm: destDistNorm,
            destOnCooldown: destOnCooldown,
            personalCarVisible: personalCarVisible,
            personalCarDistNorm: personalCarDistNorm,
            personalCarBearing: personalCarBearing
        )

        return V3MinimapNavSnapshot(
            arrowDetected: arrowDetected,
            arrowHeadingDeg: arrowHeadingDeg,
            arrowConfidence: arrowConf,
            arrowNormX: discCX / Double(w),
            arrowNormY: discCY / Double(h),
            gpsRouteDetected: gpsDetected,
            gpsRouteColor: gpsColor,
            gpsConf: gpsConf,
            gpsHeadingDeg: gpsHeadingDeg,
            correctedTurnDeg: correctedTurnDeg,
            correctedNavSteer: correctedNavSteer,
            depthAlignedBias: depthAlignedBias,
            gpsBehindVehicle: gpsBehindVehicle,
            gpsUturnNeeded: gpsUturnNeeded,
            minimapNearSteer: minimapNearSteer,
            minimapFarSteer: minimapFarSteer,
            minimapTurnAhead: minimapTurnAhead,
            route: routeSnap,
            minimapGeo: minimapGeoSnap,
            destFromPostArrivalUnringed: destFromPostArrivalUnringed
        )
    }

    /// Pure-CPU bottom-left minimap magenta/purple GPS route scanner (<0.2ms CPU, 0% Metal GPU).
    /// Inspects bottom-left minimap ROI (`x in [0.02..0.22], y in [0.72..0.96]`, stride 2 px, BGRA & YUV-safe).
    /// Detects GTA VI purple/magenta route pixels (`R > 130 && B > 140 && G < min(R, B) * 0.72 && (R - G) > 45 && (B - G) > 55`)
    /// and computes a lookahead-weighted centroid relative to the minimap center (favoring the upper half above the player arrow).
    public static func scanMinimapPurpleGPS(_ pixelBuffer: CVPixelBuffer?) -> (steer: Double, conf: Double) {
        guard let pb = pixelBuffer else { return (0.0, 0.0) }
        CVPixelBufferLockBaseAddress(pb, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pb, .readOnly) }

        let w = CVPixelBufferGetWidth(pb)
        let h = CVPixelBufferGetHeight(pb)
        guard w >= 32, h >= 32 else { return (0.0, 0.0) }

        let x0 = max(0, min(w - 1, Int(Double(w) * 0.02)))
        let x1 = max(x0 + 1, min(w, Int(Double(w) * 0.22)))
        let y0 = max(0, min(h - 1, Int(Double(h) * 0.72)))
        let y1 = max(y0 + 1, min(h, Int(Double(h) * 0.96)))
        let roiW = x1 - x0
        let roiH = y1 - y0
        guard roiW >= 4, roiH >= 4 else { return (0.0, 0.0) }

        let anchorX = 0.5 * Double(x0 + x1)
        let anchorY = 0.5 * Double(y0 + y1)
        let halfW = max(1.0, 0.5 * Double(roiW))
        let halfH = max(1.0, 0.5 * Double(roiH))
        let stridePx = (roiW >= 24 && roiH >= 24) ? 2 : 1

        var weightedUSum = 0.0
        var weightSum = 0.0
        var matchedCount = 0
        var sampledCount = 0

        @inline(__always)
        func accumulate(x: Int, y: Int, r: Int, g: Int, b: Int) {
            sampledCount &+= 1
            if r > 130 && b > 140 && Double(g) < Double(min(r, b)) * 0.72 && (r - g) > 45 && (b - g) > 55 {
                let u = (Double(x) - anchorX) / halfW
                let v = (Double(y) - anchorY) / halfH
                // Favor upper half of minimap (lookahead ahead of player arrow at center)
                let lookaheadWeight: Double = (v < 0.0) ? (2.5 - 0.5 * max(-1.0, v)) : 0.35
                weightedUSum += u * lookaheadWeight
                weightSum += lookaheadWeight
                matchedCount &+= 1
            }
        }

        let fmt = CVPixelBufferGetPixelFormatType(pb)
        switch fmt {
        case kCVPixelFormatType_32BGRA, kCVPixelFormatType_32ARGB, kCVPixelFormatType_32RGBA:
            guard let base = CVPixelBufferGetBaseAddress(pb) else { return (0.0, 0.0) }
            let bpr = CVPixelBufferGetBytesPerRow(pb)
            let ptr = base.assumingMemoryBound(to: UInt8.self)
            let rOff: Int
            let gOff: Int
            let bOff: Int
            switch fmt {
            case kCVPixelFormatType_32BGRA:
                bOff = 0; gOff = 1; rOff = 2
            case kCVPixelFormatType_32ARGB:
                rOff = 1; gOff = 2; bOff = 3
            default: // 32RGBA
                rOff = 0; gOff = 1; bOff = 2
            }
            var y = y0
            while y < y1 {
                let row = y * bpr
                var x = x0
                while x < x1 {
                    let off = row + x * 4
                    accumulate(
                        x: x,
                        y: y,
                        r: Int(ptr[off + rOff]),
                        g: Int(ptr[off + gOff]),
                        b: Int(ptr[off + bOff])
                    )
                    x &+= stridePx
                }
                y &+= stridePx
            }

        case kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange,
             kCVPixelFormatType_420YpCbCr8BiPlanarFullRange:
            guard CVPixelBufferGetPlaneCount(pb) >= 2,
                  let yBase = CVPixelBufferGetBaseAddressOfPlane(pb, 0),
                  let uvBase = CVPixelBufferGetBaseAddressOfPlane(pb, 1) else {
                return (0.0, 0.0)
            }
            let bprY = CVPixelBufferGetBytesPerRowOfPlane(pb, 0)
            let bprUV = CVPixelBufferGetBytesPerRowOfPlane(pb, 1)
            let yPtr = yBase.assumingMemoryBound(to: UInt8.self)
            let uvPtr = uvBase.assumingMemoryBound(to: UInt8.self)
            let isFullRange = (fmt == kCVPixelFormatType_420YpCbCr8BiPlanarFullRange)
            var y = y0
            while y < y1 {
                let yRow = y * bprY
                let uvRow = (y >> 1) * bprUV
                var x = x0
                while x < x1 {
                    let yRaw = Double(yPtr[yRow + x])
                    let yf = isFullRange ? yRaw : max(0.0, (yRaw - 16.0) * 1.164)
                    let uvOff = uvRow + (x & ~1)
                    let cb = Double(uvPtr[uvOff]) - 128.0
                    let cr = Double(uvPtr[uvOff + 1]) - 128.0
                    let r = max(0, min(255, Int((yf + 1.596 * cr).rounded())))
                    let g = max(0, min(255, Int((yf - 0.392 * cb - 0.813 * cr).rounded())))
                    let b = max(0, min(255, Int((yf + 2.017 * cb).rounded())))
                    accumulate(x: x, y: y, r: r, g: g, b: b)
                    x &+= stridePx
                }
                y &+= stridePx
            }

        case kCVPixelFormatType_420YpCbCr8Planar,
             kCVPixelFormatType_420YpCbCr8PlanarFullRange:
            guard CVPixelBufferGetPlaneCount(pb) >= 3,
                  let yBase = CVPixelBufferGetBaseAddressOfPlane(pb, 0),
                  let cbBase = CVPixelBufferGetBaseAddressOfPlane(pb, 1),
                  let crBase = CVPixelBufferGetBaseAddressOfPlane(pb, 2) else {
                return (0.0, 0.0)
            }
            let bprY = CVPixelBufferGetBytesPerRowOfPlane(pb, 0)
            let bprCb = CVPixelBufferGetBytesPerRowOfPlane(pb, 1)
            let bprCr = CVPixelBufferGetBytesPerRowOfPlane(pb, 2)
            let yPtr = yBase.assumingMemoryBound(to: UInt8.self)
            let cbPtr = cbBase.assumingMemoryBound(to: UInt8.self)
            let crPtr = crBase.assumingMemoryBound(to: UInt8.self)
            let isFullRange = (fmt == kCVPixelFormatType_420YpCbCr8PlanarFullRange)
            var y = y0
            while y < y1 {
                let yRow = y * bprY
                let cRowY = y >> 1
                let cbRow = cRowY * bprCb
                let crRow = cRowY * bprCr
                var x = x0
                while x < x1 {
                    let yRaw = Double(yPtr[yRow + x])
                    let yf = isFullRange ? yRaw : max(0.0, (yRaw - 16.0) * 1.164)
                    let cx = x >> 1
                    let cb = Double(cbPtr[cbRow + cx]) - 128.0
                    let cr = Double(crPtr[crRow + cx]) - 128.0
                    let r = max(0, min(255, Int((yf + 1.596 * cr).rounded())))
                    let g = max(0, min(255, Int((yf - 0.392 * cb - 0.813 * cr).rounded())))
                    let b = max(0, min(255, Int((yf + 2.017 * cb).rounded())))
                    accumulate(x: x, y: y, r: r, g: g, b: b)
                    x &+= stridePx
                }
                y &+= stridePx
            }

        default:
            return (0.0, 0.0)
        }

        guard matchedCount >= 4, weightSum > 1e-6, sampledCount > 0 else {
            return (0.0, 0.0)
        }
        let weightedU = weightedUSum / weightSum
        let steer = max(-1.0, min(1.0, weightedU * 1.25))
        let purpleFrac = Double(matchedCount) / Double(sampledCount)
        let fracConf = min(1.0, purpleFrac / 0.008)
        let countGate = min(1.0, Double(matchedCount) / 14.0)
        let conf = max(0.0, min(1.0, fracConf * countGate))
        return (steer, conf)
    }

    // MARK: - V3.3 Exact Exogenous Depth Cue (`depth_cue [1, 6]`) & Flow Magnitude Helpers

    /// Linear-interpolated 85th percentile matching `np.percentile(patch, 85.0)` / `torch.quantile(patch, 0.85)`,
    /// clamped to `[0.0, 1.0]` AFTER interpolation (`models_v32.py`).
    private static func linearPercentile85Clamped(_ values: inout [Double]) -> Double {
        guard !values.isEmpty else { return 0.0 }
        values.sort()
        let pos = 0.85 * Double(values.count - 1)
        let lo = Int(floor(pos))
        let hi = min(lo + 1, values.count - 1)
        let frac = pos - Double(lo)
        let p85 = values[lo] * (1.0 - frac) + values[hi] * frac
        guard p85.isFinite else { return 0.0 }
        return max(0.0, min(1.0, p85))
    }

    /// Extracts V3.3 exact 3-sector upper-hood inverse depth p85 `[uL, uC, uR]` from a flat row-major depth map (`[144 * 256]`),
    /// matching `world_model/v3_pipeline/models_v32.py` (`y in [43, 79)`, `x in [38, 97) / [97, 159) / [159, 218)`, stride 1, larger = closer).
    public static func extractDepthUpperHoodP85(
        depthMap: [Float],
        height: Int = 144,
        width: Int = 256
    ) -> [Double] {
        guard height >= 79, width >= 218, depthMap.count >= height * width else {
            return [0.0, 0.0, 0.0]
        }
        func bandP85(xStart: Int, xEnd: Int) -> Double {
            var vals: [Double] = []
            vals.reserveCapacity((79 - 43) * (xEnd - xStart))
            for y in 43..<79 {
                let rowBase = y * width
                for x in xStart..<xEnd {
                    let v = Double(depthMap[rowBase + x])
                    vals.append(v.isFinite ? v : 0.0)
                }
            }
            return linearPercentile85Clamped(&vals)
        }
        return [
            bandP85(xStart: 38, xEnd: 97),
            bandP85(xStart: 97, xEnd: 159),
            bandP85(xStart: 159, xEnd: 218)
        ]
    }

    /// Extracts V3.3 exact 3-sector upper-hood inverse depth p85 `[uL, uC, uR]` from a CoreML `MLMultiArray`
    /// (`[1, 1, 144, 256]`, `[1, 144, 256]`, or `[144, 256]`, Float16 / Float32 / Float64).
    public static func extractDepthUpperHoodP85(_ depthArr: MLMultiArray?) -> [Double]? {
        guard let arr = depthArr else { return nil }
        let rank = arr.shape.count
        guard rank >= 2 else { return nil }
        let h = arr.shape[rank - 2].intValue
        let w = arr.shape[rank - 1].intValue
        guard h >= 79, w >= 218 else { return nil }
        let sH = arr.strides[rank - 2].intValue
        let sW = arr.strides[rank - 1].intValue

        // Fast exact Accelerate vDSP_vsort Float path for Float16/Float32 (10x faster than Swift Array<Double>.sort(), exact bit-for-bit p85!)
        if arr.dataType == .float16 || arr.dataType == .float32 {
            let nL = 36 * 59
            let nC = 36 * 62
            let nR = 36 * 59
            var lBuf = [Float](repeating: 0, count: nL)
            var cBuf = [Float](repeating: 0, count: nC)
            var rBuf = [Float](repeating: 0, count: nR)
            if arr.dataType == .float16 {
                let ptr = arr.dataPointer.bindMemory(to: Float16.self, capacity: arr.count)
                var iL = 0, iC = 0, iR = 0
                for y in 43..<79 {
                    let rowBase = y * sH
                    for x in 38..<97 {
                        let v = Float(ptr[rowBase + x * sW])
                        lBuf[iL] = v.isFinite ? v : 0.0; iL &+= 1
                    }
                    for x in 97..<159 {
                        let v = Float(ptr[rowBase + x * sW])
                        cBuf[iC] = v.isFinite ? v : 0.0; iC &+= 1
                    }
                    for x in 159..<218 {
                        let v = Float(ptr[rowBase + x * sW])
                        rBuf[iR] = v.isFinite ? v : 0.0; iR &+= 1
                    }
                }
            } else {
                let ptr = arr.dataPointer.bindMemory(to: Float.self, capacity: arr.count)
                var iL = 0, iC = 0, iR = 0
                for y in 43..<79 {
                    let rowBase = y * sH
                    for x in 38..<97 {
                        let v = ptr[rowBase + x * sW]
                        lBuf[iL] = v.isFinite ? v : 0.0; iL &+= 1
                    }
                    for x in 97..<159 {
                        let v = ptr[rowBase + x * sW]
                        cBuf[iC] = v.isFinite ? v : 0.0; iC &+= 1
                    }
                    for x in 159..<218 {
                        let v = ptr[rowBase + x * sW]
                        rBuf[iR] = v.isFinite ? v : 0.0; iR &+= 1
                    }
                }
            }
            @inline(__always)
            func vdspP85(_ buf: inout [Float]) -> Double {
                let n = buf.count
                guard n > 0 else { return 0.0 }
                vDSP_vsort(&buf, vDSP_Length(n), 1)
                let pos = 0.85 * Double(n - 1)
                let lo = Int(floor(pos))
                let hi = min(n - 1, lo + 1)
                let frac = pos - Double(lo)
                let v = Double(buf[lo]) * (1.0 - frac) + Double(buf[hi]) * frac
                return v.isFinite ? max(0.0, min(1.0, v)) : 0.0
            }
            return [vdspP85(&lBuf), vdspP85(&cBuf), vdspP85(&rBuf)]
        }

        var leftVals: [Double] = []
        var centerVals: [Double] = []
        var rightVals: [Double] = []
        leftVals.reserveCapacity(36 * 59)
        centerVals.reserveCapacity(36 * 62)
        rightVals.reserveCapacity(36 * 59)

        switch arr.dataType {
        case .float16:
            let ptr = arr.dataPointer.bindMemory(to: Float16.self, capacity: arr.count)
            for y in 43..<79 {
                let rowBase = y * sH
                for x in 38..<97 {
                    let v = Double(ptr[rowBase + x * sW])
                    leftVals.append(v.isFinite ? v : 0.0)
                }
                for x in 97..<159 {
                    let v = Double(ptr[rowBase + x * sW])
                    centerVals.append(v.isFinite ? v : 0.0)
                }
                for x in 159..<218 {
                    let v = Double(ptr[rowBase + x * sW])
                    rightVals.append(v.isFinite ? v : 0.0)
                }
            }
        case .float32:
            let ptr = arr.dataPointer.bindMemory(to: Float.self, capacity: arr.count)
            for y in 43..<79 {
                let rowBase = y * sH
                for x in 38..<97 {
                    let v = Double(ptr[rowBase + x * sW])
                    leftVals.append(v.isFinite ? v : 0.0)
                }
                for x in 97..<159 {
                    let v = Double(ptr[rowBase + x * sW])
                    centerVals.append(v.isFinite ? v : 0.0)
                }
                for x in 159..<218 {
                    let v = Double(ptr[rowBase + x * sW])
                    rightVals.append(v.isFinite ? v : 0.0)
                }
            }
        case .double:
            let ptr = arr.dataPointer.bindMemory(to: Double.self, capacity: arr.count)
            for y in 43..<79 {
                let rowBase = y * sH
                for x in 38..<97 {
                    let v = ptr[rowBase + x * sW]
                    leftVals.append(v.isFinite ? v : 0.0)
                }
                for x in 97..<159 {
                    let v = ptr[rowBase + x * sW]
                    centerVals.append(v.isFinite ? v : 0.0)
                }
                for x in 159..<218 {
                    let v = ptr[rowBase + x * sW]
                    rightVals.append(v.isFinite ? v : 0.0)
                }
            }
        default:
            return nil
        }

        return [
            linearPercentile85Clamped(&leftVals),
            linearPercentile85Clamped(&centerVals),
            linearPercentile85Clamped(&rightVals)
        ]
    }

    /// Assembles causal 6D `depth_cue = [uL, uC, uR, duL, duC, duR]` matching `models_v32.py::assemble_depth_cue_6d`.
    /// - First frame / post-reset (`prevU == nil`): `du = [0, 0, 0]`.
    /// - Subsequent frames: `dt = min(max(dtLastSec, 0.015), 0.35)`, `du[b] = clamp((u[b] - prevU[b]) / dt, -3.0, 3.0) / 3.0`.
    public static func assembleDepthCue6(
        uNow: [Double],
        prevU: [Double]?,
        dtLastSec: Double
    ) -> [Double] {
        let u0 = (uNow.count > 0 && uNow[0].isFinite) ? max(0.0, min(1.0, uNow[0])) : 0.0
        let u1 = (uNow.count > 1 && uNow[1].isFinite) ? max(0.0, min(1.0, uNow[1])) : 0.0
        let u2 = (uNow.count > 2 && uNow[2].isFinite) ? max(0.0, min(1.0, uNow[2])) : 0.0
        guard let prev = prevU, prev.count >= 3 else {
            return [u0, u1, u2, 0.0, 0.0, 0.0]
        }
        let p0 = prev[0].isFinite ? max(0.0, min(1.0, prev[0])) : u0
        let p1 = prev[1].isFinite ? max(0.0, min(1.0, prev[1])) : u1
        let p2 = prev[2].isFinite ? max(0.0, min(1.0, prev[2])) : u2
        let dt = dtLastSec.isFinite ? min(max(dtLastSec, 0.015), 0.35) : 0.066
        let du0 = max(-3.0, min(3.0, (u0 - p0) / dt)) / 3.0
        let du1 = max(-3.0, min(3.0, (u1 - p1) / dt)) / 3.0
        let du2 = max(-3.0, min(3.0, (u2 - p2) / dt)) / 3.0
        return [u0, u1, u2, du0, du1, du2]
    }

    /// End-to-end V3.3 `depth_cue [6]` helper from a flat row-major `[144 * 256]` Float depth map.
    public static func computeDepthCue6(
        depthMap: [Float],
        prevU: [Double]?,
        dtLastSec: Double,
        height: Int = 144,
        width: Int = 256
    ) -> [Double] {
        let uNow = extractDepthUpperHoodP85(depthMap: depthMap, height: height, width: width)
        return assembleDepthCue6(uNow: uNow, prevU: prevU, dtLastSec: dtLastSec)
    }

    /// End-to-end V3.3 `depth_cue [6]` helper from a CoreML `MLMultiArray` depth tensor (`[1, 1, 144, 256]` or `[144, 256]`).
    public static func computeDepthCue6(
        depthArr: MLMultiArray?,
        prevU: [Double]?,
        dtLastSec: Double
    ) -> [Double] {
        guard let uNow = extractDepthUpperHoodP85(depthArr) else {
            return [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        }
        return assembleDepthCue6(uNow: uNow, prevU: prevU, dtLastSec: dtLastSec)
    }

    /// Stage-5.6.7 2D Optical-Flow Summary extracted from existing V3.3 ANE `flow_1f [1, 2, 18, 32]` (< 0.03 ms CPU, 0 extra ANE cost).
    /// Note on sign convention (empirically verified on real E145 90-deg left turns):
    /// `flow_1f` is backward normalized flow (`u = x_src - x_tgt`), so turning RIGHT (`lx > 0`) shifts stationary
    /// horizon landmarks leftward (`x_tgt < x_src`), yielding `u > 0` (`flowYawRate > 0` matches `lx > 0`!).
    public struct V3FlowMetrics: Sendable, Equatable {
        public let flowMagMean: Double
        public let flowYawRate: Double
        public let flowFoeX: Double
        public let flowDiv: Double
        public static let empty = V3FlowMetrics(flowMagMean: 0.0, flowYawRate: 0.0, flowFoeX: 0.0, flowDiv: 0.0)
    }

    /// Computes `(flowMagMean, flowYawRate, flowFoeX, flowDiv)` from V3.3 backward optical flow `flow_1f [1, 2, 18, 32]` in < 0.03 ms CPU.
    public static func computeFlowMetrics(_ flowArr: MLMultiArray?, dtNextSec: Double = 0.066) -> V3FlowMetrics {
        guard let arr = flowArr else { return .empty }
        let rank = arr.shape.count
        guard rank >= 3 else { return .empty }
        let c = arr.shape[rank - 3].intValue
        let h = arr.shape[rank - 2].intValue
        let w = arr.shape[rank - 1].intValue
        guard c >= 2, h >= 4, w >= 4 else { return .empty }
        let sC = arr.strides[rank - 3].intValue
        let sH = arr.strides[rank - 2].intValue
        let sW = arr.strides[rank - 1].intValue

        var uGrid = [Double](repeating: 0.0, count: h * w)
        var vGrid = [Double](repeating: 0.0, count: h * w)
        var magSum = 0.0
        var validCount = 0

        @inline(__always)
        func storeUV(_ idx: Int, _ u: Double, _ v: Double) {
            if u.isFinite && v.isFinite {
                uGrid[idx] = u
                vGrid[idx] = v
                magSum += hypot(u, v)
                validCount += 1
            }
        }

        switch arr.dataType {
        case .float16:
            let ptr = arr.dataPointer.bindMemory(to: Float16.self, capacity: arr.count)
            for y in 0..<h {
                let rowBase = y * sH
                let gRow = y * w
                for x in 0..<w {
                    let off = rowBase + x * sW
                    storeUV(gRow + x, Double(ptr[off]), Double(ptr[sC + off]))
                }
            }
        case .float32:
            let ptr = arr.dataPointer.bindMemory(to: Float.self, capacity: arr.count)
            for y in 0..<h {
                let rowBase = y * sH
                let gRow = y * w
                for x in 0..<w {
                    let off = rowBase + x * sW
                    storeUV(gRow + x, Double(ptr[off]), Double(ptr[sC + off]))
                }
            }
        case .double:
            let ptr = arr.dataPointer.bindMemory(to: Double.self, capacity: arr.count)
            for y in 0..<h {
                let rowBase = y * sH
                let gRow = y * w
                for x in 0..<w {
                    let off = rowBase + x * sW
                    storeUV(gRow + x, ptr[off], ptr[sC + off])
                }
            }
        default:
            return .empty
        }

        guard validCount > 0 else { return .empty }
        let flowMagMean = magSum / Double(validCount)
        let dtEff = max(0.020, min(0.50, dtNextSec.isFinite ? dtNextSec : 0.066))

        // 1) Horizon-band (`y in [3..9]` on 18x32) signed horizontal yaw rate (normalized by dtNext -> [-1, +1], + = yawing RIGHT matching lx > 0!)
        let yYaw0 = min(h - 1, max(0, (h * 3) / 18))
        let yYaw1 = min(h, max(yYaw0 + 1, (h * 10 + 17) / 18))
        var uHorizSum = 0.0
        var uHorizCnt = 0
        for y in yYaw0..<yYaw1 {
            let gRow = y * w
            for x in 0..<w {
                uHorizSum += uGrid[gRow + x]
                uHorizCnt += 1
            }
        }
        let uHorizMean = uHorizCnt > 0 ? (uHorizSum / Double(uHorizCnt)) : 0.0
        let flowYawRate = max(-1.0, min(1.0, (uHorizMean / dtEff) * 6.0))

        // 2) Focus of Expansion `flowFoeX` in `[-1, +1]` via linear fit `u_col(x) = a * x + b` on horizon band `y in [3..10]`
        let yFoe1 = min(h, max(yYaw0 + 1, (h * 11 + 17) / 18))
        let nFoeRows = Double(max(1, yFoe1 - yYaw0))
        var sumXU = 0.0
        var sumXX = 0.0
        var sumUCol = 0.0
        let wD = Double(w)
        for x in 0..<w {
            var colSum = 0.0
            for y in yYaw0..<yFoe1 {
                colSum += uGrid[y * w + x]
            }
            let uCol = colSum / nFoeRows
            let xn = -1.0 + (2.0 * Double(x) + 1.0) / wD
            sumXU += xn * uCol
            sumXX += xn * xn
            sumUCol += uCol
        }
        let slopeA = sumXX > 1e-9 ? (sumXU / sumXX) : 0.0
        let interceptB = sumUCol / wD
        // In backward flow (`u = x_src - x_tgt`), forward expansion yields negative slope `a < 0`, so `u(x_foe)=0 => x_foe = -b/a`
        let flowFoeX: Double = (slopeA < -0.004)
            ? max(-1.0, min(1.0, -interceptB / slopeA))
            : 0.0

        // 3) Radial forward expansion / closing divergence `flowDiv = -(du/dx + dv/dy)` matching `models_v33.py:compute_flow_looming_3band`
        let dy0 = min(h - 2, max(1, (h * 3) / 18))
        let dy1 = min(h - 1, max(dy0 + 1, (h * 14) / 18))
        let dx0 = min(w - 2, max(1, (w * 3) / 32))
        let dx1 = min(w - 1, max(dx0 + 1, (w * 29) / 32))
        let halfW = wD * 0.5
        let halfH = Double(h) * 0.5
        var divSum = 0.0
        var divCnt = 0
        if dy1 > dy0 && dx1 > dx0 {
            for y in dy0..<dy1 {
                let gRow = y * w
                let gPrev = (y - 1) * w
                let gNext = (y + 1) * w
                for x in dx0..<dx1 {
                    let duDx = 0.5 * (uGrid[gRow + x + 1] - uGrid[gRow + x - 1]) * halfW
                    let dvDy = 0.5 * (vGrid[gNext + x] - vGrid[gPrev + x]) * halfH
                    divSum += -(duDx + dvDy)
                    divCnt += 1
                }
            }
        }
        let rawDiv = divCnt > 0 ? (divSum / Double(divCnt)) : 0.0
        let flowDiv = max(-1.0, min(1.0, rawDiv / dtEff))

        return V3FlowMetrics(
            flowMagMean: flowMagMean.isFinite ? flowMagMean : 0.0,
            flowYawRate: flowYawRate.isFinite ? flowYawRate : 0.0,
            flowFoeX: flowFoeX.isFinite ? flowFoeX : 0.0,
            flowDiv: flowDiv.isFinite ? flowDiv : 0.0
        )
    }

    /// Computes mean optical-flow magnitude `mean(sqrt(u^2 + v^2))` across all grid cells of V3.3 `flow_1f [1, 2, 18, 32]`.
    public static func computeFlowMagMean(_ flowArr: MLMultiArray?) -> Double {
        computeFlowMetrics(flowArr).flowMagMean
    }

    /// Computes causal 6D `depth_cue` for the live frame and advances `prevDepthCueU3` / `prevDepthCueTs`.
    private func computeAndAdvanceDepthCue6(depthArr: MLMultiArray?, nowTs: TimeInterval) -> [Double] {
        guard let uNow = Self.extractDepthUpperHoodP85(depthArr) else {
            return [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        }
        return lock.withLock {
            let dt = (prevDepthCueTs > 0) ? (nowTs - prevDepthCueTs) : 0.066
            let cue6 = Self.assembleDepthCue6(uNow: uNow, prevU: prevDepthCueU3, dtLastSec: dt)
            prevDepthCueU3 = [cue6[0], cue6[1], cue6[2]]
            prevDepthCueTs = nowTs
            return cue6
        }
    }

    /// Concept C post-hoc variance temperature calibration (`T_var = 12.478`) on `act_conf`.
    public static func calibrateActConf(_ rawActConf: Double) -> Double {
        let clamped = max(1e-6, min(1.0, rawActConf))
        return max(0.0, min(1.0, pow(clamped, Self.actConfTempScale)))
    }

    public struct SemSegStats {
        public let roadCx: Double
        public let hasRoad: Bool
        public let roadFrac: Double
        public let vehFrac: Double
        public let lowerCenterVehFrac: Double
        public let waterFrac: Double
        /// BEV V3.8j (#2652): Class 1 (`Sky`) fraction across valid non-minimap frame (catches sky-zenith false `in_water`).
        public let skyFrac: Double
        /// BEV V3.8j (#2647): Class 7 (`Person`) fraction in center 3rd-person protagonist ROI (`x∈[30%..70%], y∈[32%..96%]`).
        public let egoPersonFrac: Double
        /// BEV V3.8j (#2647): Class 7 (`Person`) fraction in lower-ego trunk/legs ROI (`x∈[32%..68%], y∈[58%..96%]`).
        public let lowerEgoPersonFrac: Double
    }

    /// Single-pass 4x-strided SemSeg analysis (0% GPU, ~0.04ms CPU):
    /// computes `roadCx`, `hasRoad`, `roadFrac` (class 2), `vehFrac` (class 3), `lowerCenterVehFrac` (y=50..95%, x=25..80%),
    /// `waterFrac` (class 6), `skyFrac` (class 1), and standing protagonist `egoPersonFrac` / `lowerEgoPersonFrac` (class 7),
    /// masking out bottom-left minimap (`x < 24%, y > 68%`).
    public static func computeSemSegStats(_ semArr: MLMultiArray?) -> SemSegStats {
        guard let arr = semArr, arr.strides.count >= 4 else {
            return SemSegStats(roadCx: 0.0, hasRoad: false, roadFrac: 0.0, vehFrac: 0.0, lowerCenterVehFrac: 0.0, waterFrac: 0.0, skyFrac: 0.0, egoPersonFrac: 0.0, lowerEgoPersonFrac: 0.0)
        }
        let ptr = arr.dataPointer.bindMemory(to: Float16.self, capacity: arr.count)
        let sC = arr.strides[1].intValue
        let sH = arr.strides[2].intValue
        let sW = arr.strides[3].intValue

        // RoadCX band: y in [45%..78%], class 2 = Road; Lower-center ego vehicle box: y in [50%..95%], x in [25%..80%], class 3 = Vehicle
        let roadY0 = Int(Double(Self.semH) * 0.45)
        let roadY1 = Int(Double(Self.semH) * 0.78)
        let lcY0 = Int(Double(Self.semH) * 0.50)
        let lcY1 = Int(Double(Self.semH) * 0.95)
        let lcX0 = Int(Double(Self.semW) * 0.25)
        let lcX1 = Int(Double(Self.semW) * 0.80)
        // Standing protagonist ROIs (class 7 = Person): full torso+legs & lower hips/legs where seated car trunk sits
        let epY0 = Int(Double(Self.semH) * 0.32)
        let epY1 = Int(Double(Self.semH) * 0.96)
        let epX0 = Int(Double(Self.semW) * 0.30)
        let epX1 = Int(Double(Self.semW) * 0.70)
        let lepY0 = Int(Double(Self.semH) * 0.58)
        let lepY1 = Int(Double(Self.semH) * 0.96)
        let lepX0 = Int(Double(Self.semW) * 0.32)
        let lepX1 = Int(Double(Self.semW) * 0.68)
        let miniY = Int(Double(Self.semH) * 0.68)
        let miniX = Int(Double(Self.semW) * 0.24)

        var xSum = 0.0
        var roadBandCount = 0
        var roadTotalCount = 0
        var vehTotalCount = 0
        var lcVehCount = 0
        var lcTotalCount = 0
        var skyCount = 0
        var egoPersonCount = 0
        var egoPersonTotal = 0
        var lowerEgoPersonCount = 0
        var lowerEgoPersonTotal = 0
        var waterCount = 0
        var validCount = 0

        var y = 0
        while y < Self.semH {
            let rowBase = y * sH
            let inRoadBand = (y >= roadY0 && y < roadY1)
            let inLcY = (y >= lcY0 && y < lcY1)
            let inEpY = (y >= epY0 && y < epY1)
            let inLepY = (y >= lepY0 && y < lepY1)
            var x = 0
            while x < Self.semW {
                if !(x < miniX && y >= miniY) {
                    let pxBase = rowBase + x * sW
                    var bestC = 0
                    var bestV = ptr[pxBase]
                    for c in 1..<Self.semC {
                        let v = ptr[c * sC + pxBase]
                        if v > bestV {
                            bestV = v
                            bestC = c
                        }
                    }
                    validCount += 1
                    let inLc = inLcY && (x >= lcX0 && x < lcX1)
                    let inEp = inEpY && (x >= epX0 && x < epX1)
                    let inLep = inLepY && (x >= lepX0 && x < lepX1)
                    if inLc { lcTotalCount += 1 }
                    if inEp { egoPersonTotal += 1 }
                    if inLep { lowerEgoPersonTotal += 1 }
                    if bestC == 1 {
                        skyCount += 1
                    } else if bestC == 2 {
                        roadTotalCount += 1
                        if inRoadBand {
                            xSum += Double(x)
                            roadBandCount += 1
                        }
                    } else if bestC == 3 {
                        vehTotalCount += 1
                        if inLc { lcVehCount += 1 }
                    } else if bestC == 6 {
                        waterCount += 1
                    } else if bestC == 7 {
                        if inEp { egoPersonCount += 1 }
                        if inLep { lowerEgoPersonCount += 1 }
                    }
                }
                x += 4
            }
            y += 4
        }

        let denom = Double(max(1, validCount))
        let roadFrac = Double(roadTotalCount) / denom
        let vehFrac = Double(vehTotalCount) / denom
        let lowerCenterVehFrac = lcTotalCount > 0 ? Double(lcVehCount) / Double(lcTotalCount) : 0.0
        let waterFrac = Double(waterCount) / denom
        let skyFrac = Double(skyCount) / denom
        let egoPersonFrac = egoPersonTotal > 0 ? Double(egoPersonCount) / Double(egoPersonTotal) : 0.0
        let lowerEgoPersonFrac = lowerEgoPersonTotal > 0 ? Double(lowerEgoPersonCount) / Double(lowerEgoPersonTotal) : 0.0
        guard roadBandCount >= 6 else {
            return SemSegStats(roadCx: 0.0, hasRoad: false, roadFrac: roadFrac, vehFrac: vehFrac, lowerCenterVehFrac: lowerCenterVehFrac, waterFrac: waterFrac, skyFrac: skyFrac, egoPersonFrac: egoPersonFrac, lowerEgoPersonFrac: lowerEgoPersonFrac)
        }
        let meanX = xSum / Double(roadBandCount)
        let normCx = max(-1.0, min(1.0, (meanX / Double(Self.semW - 1)) * 2.0 - 1.0))
        return SemSegStats(roadCx: normCx, hasRoad: true, roadFrac: roadFrac, vehFrac: vehFrac, lowerCenterVehFrac: lowerCenterVehFrac, waterFrac: waterFrac, skyFrac: skyFrac, egoPersonFrac: egoPersonFrac, lowerEgoPersonFrac: lowerEgoPersonFrac)
    }

    private static func parseDetections(hmArr: MLMultiArray?, whArr: MLMultiArray?) -> ([V3DetBox], V3DetBox?) {
        guard let hm = hmArr, let wh = whArr,
              hm.strides.count >= 4, wh.strides.count >= 4 else {
            return ([], nil)
        }
        let hmPtr = hm.dataPointer.bindMemory(to: Float16.self, capacity: hm.count)
        let whPtr = wh.dataPointer.bindMemory(to: Float16.self, capacity: wh.count)
        let hmSC = hm.strides[1].intValue
        let hmSH = hm.strides[2].intValue
        let hmSW = hm.strides[3].intValue
        let whSC = wh.strides[1].intValue
        let whSH = wh.strides[2].intValue
        let whSW = wh.strides[3].intValue

        let classNames = ["vehicle", "person", "prop", "door", "obstacle", "target"]
        let numClasses = min(classNames.count, hm.shape.count >= 2 ? hm.shape[1].intValue : 3)
        var boxes: [V3DetBox] = []
        boxes.reserveCapacity(12)

        // Active CenterNet classes (V2.2: 0..2, V3: 0..5) with 3x3 local-max NMS
        for ci in 0..<numClasses {
            let cBase = ci * hmSC
            for gy in 0..<Self.detH {
                let rowBase = cBase + gy * hmSH
                for gx in 0..<Self.detW {
                    let logit = Double(hmPtr[rowBase + gx * hmSW])
                    if logit < -0.55 { continue } // sigmoid(-0.55) ~= 0.366
                    let prob = sigmoid(logit)
                    if prob < 0.38 { continue }

                    // 3x3 local peak check
                    var isPeak = true
                    let yMin = max(0, gy - 1), yMax = min(Self.detH - 1, gy + 1)
                    let xMin = max(0, gx - 1), xMax = min(Self.detW - 1, gx + 1)
                    outer: for ny in yMin...yMax {
                        let nRow = cBase + ny * hmSH
                        for nx in xMin...xMax {
                            if ny == gy && nx == gx { continue }
                            if Double(hmPtr[nRow + nx * hmSW]) > logit {
                                isPeak = false
                                break outer
                            }
                        }
                    }
                    if !isPeak { continue }

                    let cx = (Double(gx) + 0.5) / Double(Self.detW)
                    let cy = (Double(gy) + 0.5) / Double(Self.detH)
                    // Strictly ignore bottom-left minimap corner!
                    if cx < 0.24 && cy > 0.68 { continue }

                    let bw = max(0.02, min(0.95, Double(whPtr[gy * whSH + gx * whSW])))
                    let bh = max(0.02, min(0.95, Double(whPtr[whSC + gy * whSH + gx * whSW])))
                    boxes.append(V3DetBox(
                        label: classNames[ci],
                        classIndex: ci,
                        cx: cx, cy: cy, w: bw, h: bh,
                        confidence: prob
                    ))
                }
            }
        }

        boxes.sort { $0.confidence > $1.confidence }
        if boxes.count > 12 { boxes = Array(boxes.prefix(12)) }

        // Nearest non-minimap vehicle: favor larger area (closer) & centered in view
        let nearestVeh = boxes
            .filter { $0.classIndex == 0 && !($0.cx < 0.24 && $0.cy > 0.68) }
            .max { a, b in
                let scoreA = (a.w * a.h) * (1.0 - 0.35 * abs(a.cx - 0.5)) * a.confidence
                let scoreB = (b.w * b.h) * (1.0 - 0.35 * abs(b.cx - 0.5)) * b.confidence
                return scoreA < scoreB
            }

        return (boxes, nearestVeh)
    }

    /// Evaluates stateful V5.0 JEPA `prev_valid` reset gate: returns `false` (`prev_valid = 0.0`) on engine switch / first frame,
    /// dropped frames (`dt > 0.25s`), scene cuts (`rawFrameDiff > 35.0`), or non-interactive menu/map/loading/cutscene states!
    public static func shouldPreserveJEPAPrevState(
        hasPrevLatent: Bool,
        dtPrevSec: Double,
        rawFrameDiff: Double,
        prevS1State: V3S1State
    ) -> Bool {
        guard hasPrevLatent, dtPrevSec.isFinite, dtPrevSec > 0.0, dtPrevSec <= 0.25 else {
            return false
        }
        if rawFrameDiff.isFinite && rawFrameDiff > 35.0 {
            return false
        }
        switch prevS1State {
        case .menu, .map, .loading, .cutscene, .busted:
            return false
        default:
            return true
        }
    }

    /// Builds Vision CoreML feature dictionary:
    /// - Stateless V3/V4 Vision: `["image": imgArray]` only.
    /// - Stateful V5.0 JEPA Vision (`prev_z_jepa` declared): adds `prev_z_jepa [1,64,18,32]`, `dt_prev [1,1]`, `prev_valid [1,1]`
    ///   with exact `prev_valid = 0.0` + zeroed `prev_z_jepa` on engine switch / drop frame / menu / scene cut!
    internal func buildVisionFeatureDictionary(
        imgArray: MLMultiArray,
        nowTs: TimeInterval,
        rawFrameDiff: Double,
        forceStatefulForTest: Bool = false
    ) -> [String: MLFeatureValue] {
        var features: [String: MLFeatureValue] = ["image": MLFeatureValue(multiArray: imgArray)]
        lock.withLock {
            guard visExpectsPrevZJepaFlag || forceStatefulForTest else { return }

            if cachedPrevZJepaArr == nil || cachedPrevZJepaArr?.dataType != visPrevZJepaDataType {
                cachedPrevZJepaArr = try? MLMultiArray(shape: [1, Self.zCh as NSNumber, Self.zH as NSNumber, Self.zW as NSNumber], dataType: visPrevZJepaDataType)
            }
            if cachedDtPrevArr == nil || cachedDtPrevArr?.dataType != visDtPrevDataType {
                cachedDtPrevArr = try? MLMultiArray(shape: [1, 1], dataType: visDtPrevDataType)
            }
            if cachedPrevValidArr == nil || cachedPrevValidArr?.dataType != visPrevValidDataType {
                cachedPrevValidArr = try? MLMultiArray(shape: [1, 1], dataType: visPrevValidDataType)
            }
            guard let prevArr = cachedPrevZJepaArr,
                  let dtArr = cachedDtPrevArr,
                  let pvArr = cachedPrevValidArr else { return }

            let dtRaw = (prevVisTs > 0.0) ? (nowTs - prevVisTs) : -1.0
            let preserve = Self.shouldPreserveJEPAPrevState(
                hasPrevLatent: (prevZJepaFlat?.count == Self.zCount),
                dtPrevSec: dtRaw,
                rawFrameDiff: rawFrameDiff,
                prevS1State: currentS1State
            )
            let dtFill = preserve ? max(0.01, min(0.25, dtRaw)) : 0.04
            let pvFill = preserve ? 1.0 : 0.0

            switch prevArr.dataType {
            case .float16:
                let ptr = prevArr.dataPointer.bindMemory(to: Float16.self, capacity: Self.zCount)
                if preserve, let src = prevZJepaFlat {
                    src.withUnsafeBufferPointer { buf in
                        if let base = buf.baseAddress { ptr.update(from: base, count: Self.zCount) }
                    }
                } else {
                    ptr.initialize(repeating: Float16(0.0), count: Self.zCount)
                }
            case .float32:
                let ptr = prevArr.dataPointer.bindMemory(to: Float.self, capacity: Self.zCount)
                if preserve, let src = prevZJepaFlat {
                    for i in 0..<Self.zCount { ptr[i] = Float(src[i]) }
                } else {
                    ptr.initialize(repeating: 0.0, count: Self.zCount)
                }
            default:
                for i in 0..<Self.zCount {
                    prevArr[i] = NSNumber(value: (preserve ? Double(prevZJepaFlat?[i] ?? 0) : 0.0))
                }
            }

            @inline(__always)
            func writeScalar(_ arr: MLMultiArray, _ val: Double) {
                switch arr.dataType {
                case .float16: arr.dataPointer.bindMemory(to: Float16.self, capacity: 1)[0] = Float16(val)
                case .float32: arr.dataPointer.bindMemory(to: Float.self, capacity: 1)[0] = Float(val)
                case .double: arr.dataPointer.bindMemory(to: Double.self, capacity: 1)[0] = val
                default: arr[0] = NSNumber(value: val)
                }
            }
            writeScalar(dtArr, dtFill)
            writeScalar(pvArr, pvFill)

            features["prev_z_jepa"] = MLFeatureValue(multiArray: prevArr)
            features["dt_prev"] = MLFeatureValue(multiArray: dtArr)
            features["prev_valid"] = MLFeatureValue(multiArray: pvArr)
        }
        return features
    }

    internal func recordVisionLatentForJEPA(zVec: [Float16], nowTs: TimeInterval) {
        lock.withLock {
            guard visExpectsPrevZJepaFlag else { return }
            prevZJepaFlat = zVec
            prevVisTs = nowTs
        }
    }

    // MARK: - S0 World Model Input Builder & Output Parser

    /// Builds 8-slot WorldModel inputs preserving the exact **~0.5s temporal horizon** at ANY frame rate (2..60 FPS!):
    /// Slot 7 = current live frame; slots 6..0 = nearest historical frames at `-66.7ms, -133.3ms, ..., -466.7ms`!
    private func buildWorldModelInputs(
        zVec: [Float16],
        isDup: Bool,
        nowTs: TimeInterval,
        intentBankKey: String,
        navHint: Double,
        camPitchNorm: Double = 0.0,
        camSpinRate: Double = 0.0,
        loopAlert: Bool = false,
        s2TargetClassIndex: Int? = 0,
        depthCue6: [Double] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        audioSnapshot: V3AudioSnapshot = .empty,
        minimapNav: V3MinimapNavSnapshot = .empty
    ) -> ([String: MLFeatureValue]?, Int) {
        let snapExecActRing = execActLock.withLock { lastExecAct16 }
        return lock.withLock {
            // Keep up to 48 high-rate entries (~0.8s at 60 FPS) so 0.5s resampling always has exact targets!
            ring.append(RingEntry(ts: nowTs, z: zVec, prevAct16: snapExecActRing))
            if ring.count > 48 {
                ring.removeFirst(ring.count - 48)
            }

            let tNewest = ring.last!.ts
            let stepSec = 0.0667 // 15 Hz training cadence (~0.467s across 8 slots)
            // Select strictly ordered indices from newest (slot 7) backward to oldest (slot 0)
            var chosenIdx = [Int](repeating: -1, count: 8)
            chosenIdx[7] = ring.count - 1
            var maxSearchIdx = ring.count - 2
            var nValid = 1
            for slot in stride(from: 6, through: 0, by: -1) {
                guard maxSearchIdx >= 0 else { break }
                let k = 7 - slot
                let targetTs = tNewest - Double(k) * stepSec
                var bestIdx = maxSearchIdx
                var bestErr = abs(ring[maxSearchIdx].ts - targetTs)
                var j = maxSearchIdx - 1
                while j >= 0 {
                    let err = abs(ring[j].ts - targetTs)
                    if err <= bestErr {
                        bestErr = err
                        bestIdx = j
                    } else {
                        break // timestamps are monotonically increasing
                    }
                    j -= 1
                }
                chosenIdx[slot] = bestIdx
                maxSearchIdx = bestIdx - 1
                nValid += 1
            }

            if cachedZSeq == nil {
                cachedZSeq = try? MLMultiArray(shape: [1, 8, 64, 18, 32], dataType: .float16)
                cachedAHist = try? MLMultiArray(shape: [1, 8, 16], dataType: .float16)
                cachedDtSeq = try? MLMultiArray(shape: [1, 8], dataType: .float16)
                cachedRopeCos = try? MLMultiArray(shape: [1, 8, 32], dataType: .float16)
                cachedRopeSin = try? MLMultiArray(shape: [1, 8, 32], dataType: .float16)
                cachedVmArr = try? MLMultiArray(shape: [1, 8], dataType: .float16)
                cachedIvArr = try? MLMultiArray(shape: [1, 512], dataType: .float16)
                cachedNhArr = try? MLMultiArray(shape: [1, 1], dataType: .float16)
                cachedNh4Arr = try? MLMultiArray(shape: [1, 4], dataType: .float16)
                cachedDnArr = try? MLMultiArray(shape: [1, 1], dataType: .float16)
                cachedObjMemSlots = try? MLMultiArray(shape: [1, 32, 32], dataType: .float16)
                cachedObjMemMask = try? MLMultiArray(shape: [1, 32], dataType: .float16)
            }
            guard let zSeq = cachedZSeq,
                  let aHist = cachedAHist,
                  let dtSeq = cachedDtSeq,
                  let vmArr = cachedVmArr,
                  let ivArr = cachedIvArr,
                  let nhArr = cachedNhArr,
                  let dnArr = cachedDnArr else {
                return (nil, nValid)
            }

            let zPtr = zSeq.dataPointer.bindMemory(to: Float16.self, capacity: 8 * Self.zCount)
            let aPtr = aHist.dataPointer.bindMemory(to: Float16.self, capacity: 8 * 16)
            let dtPtr = dtSeq.dataPointer.bindMemory(to: Float16.self, capacity: 8)
            let vmPtr = vmArr.dataPointer.bindMemory(to: Float16.self, capacity: 8)
            let ivPtr = ivArr.dataPointer.bindMemory(to: Float16.self, capacity: 512)
            let nhPtr = nhArr.dataPointer.bindMemory(to: Float16.self, capacity: 1)
            let dnPtr = dnArr.dataPointer.bindMemory(to: Float16.self, capacity: 1)

            var dtDoubles = [Double](repeating: 0.0, count: 8)
            let fallbackEntry = ring.first!
            for t in 0..<8 {
                let idx = chosenIdx[t]
                let isValidSlot = (idx >= 0)
                let entry = isValidSlot ? ring[idx] : fallbackEntry
                let vmVal: Float = isValidSlot ? 1.0 : 0.0
                let dtVal = min(2.0, max(0.0, tNewest - entry.ts))
                dtDoubles[t] = dtVal
                vmPtr[t] = Float16(vmVal)
                dtPtr[t] = Float16(dtVal)
                entry.z.withUnsafeBufferPointer { src in
                    if let base = src.baseAddress {
                        (zPtr + t * Self.zCount).update(from: base, count: Self.zCount)
                    }
                }
                for k in 0..<16 {
                    aPtr[t * 16 + k] = Float16(entry.prevAct16[k] * vmVal)
                }
            }

            let emb = intentBank[intentBankKey]
                ?? intentBank["drive_straight"]
                ?? [Float16](repeating: 0, count: 512)
            emb.withUnsafeBufferPointer { src in
                if let base = src.baseAddress {
                    ivPtr.update(from: base, count: min(512, src.count))
                }
            }
            let clampedNav = max(-1.0, min(1.0, navHint))
            nhPtr[0] = Float16(clampedNav)
            dnPtr[0] = Float16(0.066)

            if isV3ModelLoadedFlag,
               let rCos = cachedRopeCos,
               let rSin = cachedRopeSin,
               let nh4 = cachedNh4Arr,
               let memSlots = cachedObjMemSlots,
               let memMask = cachedObjMemMask {
                let cosPtr = rCos.dataPointer.bindMemory(to: Float16.self, capacity: 8 * 32)
                let sinPtr = rSin.dataPointer.bindMemory(to: Float16.self, capacity: 8 * 32)
                for t in 0..<8 {
                    let dt = dtDoubles[t]
                    let row = t * 32
                    for f in 0..<32 {
                        let ang = dt * Self.ropeAngFreqs32[f]
                        cosPtr[row + f] = Float16(cos(ang))
                        sinPtr[row + f] = Float16(sin(ang))
                    }
                }
                let nh4Ptr = nh4.dataPointer.bindMemory(to: Float16.self, capacity: 4)
                nh4Ptr[0] = Float16(clampedNav)
                nh4Ptr[1] = Float16(max(-1.0, min(1.0, camPitchNorm)))
                nh4Ptr[2] = Float16(max(-1.0, min(1.0, camSpinRate)))
                nh4Ptr[3] = Float16(loopAlert ? 1.0 : 0.0)

                let slotsPtr = memSlots.dataPointer.bindMemory(to: Float16.self, capacity: 32 * 32)
                let maskPtr = memMask.dataPointer.bindMemory(to: Float16.self, capacity: 32)
                objectMemoryPool.fillCoreMLBuffers(
                    slotsPtr: slotsPtr,
                    maskPtr: maskPtr,
                    s2TargetClassIndex: s2TargetClassIndex,
                    nowTs: nowTs
                )

                var inputs: [String: MLFeatureValue] = [
                    "z_seq": MLFeatureValue(multiArray: zSeq),
                    "a_hist": MLFeatureValue(multiArray: aHist),
                    "dt_seq": MLFeatureValue(multiArray: dtSeq),
                    "rope_cos": MLFeatureValue(multiArray: rCos),
                    "rope_sin": MLFeatureValue(multiArray: rSin),
                    "valid_mask": MLFeatureValue(multiArray: vmArr),
                    "intent_vec": MLFeatureValue(multiArray: ivArr),
                    "nav_hint": MLFeatureValue(multiArray: nh4),
                    "dt_next": MLFeatureValue(multiArray: dnArr),
                    "obj_mem_slots": MLFeatureValue(multiArray: memSlots),
                    "obj_mem_mask": MLFeatureValue(multiArray: memMask)
                ]

                // Dynamically pass V3.3 input #12 `depth_cue [1, 6]` ONLY when declared by the loaded WM model;
                // keep the exact 11-tensor contract for V3.0 / V3.1!
                if wmExpectsDepthCueFlag {
                    if cachedDepthCueArr == nil || cachedDepthCueArr?.dataType != wmDepthCueDataType {
                        cachedDepthCueArr = try? MLMultiArray(shape: [1, 6], dataType: wmDepthCueDataType)
                    }
                    if let dcArr = cachedDepthCueArr {
                        switch dcArr.dataType {
                        case .float16:
                            let dcPtr = dcArr.dataPointer.bindMemory(to: Float16.self, capacity: 6)
                            for i in 0..<6 {
                                let v = (i < depthCue6.count && depthCue6[i].isFinite) ? depthCue6[i] : 0.0
                                dcPtr[i] = Float16(v)
                            }
                        case .float32:
                            let dcPtr = dcArr.dataPointer.bindMemory(to: Float.self, capacity: 6)
                            for i in 0..<6 {
                                let v = (i < depthCue6.count && depthCue6[i].isFinite) ? depthCue6[i] : 0.0
                                dcPtr[i] = Float(v)
                            }
                        case .double:
                            let dcPtr = dcArr.dataPointer.bindMemory(to: Double.self, capacity: 6)
                            for i in 0..<6 {
                                let v = (i < depthCue6.count && depthCue6[i].isFinite) ? depthCue6[i] : 0.0
                                dcPtr[i] = v
                            }
                        default:
                            for i in 0..<6 {
                                let v = (i < depthCue6.count && depthCue6[i].isFinite) ? depthCue6[i] : 0.0
                                dcArr[i] = NSNumber(value: v)
                            }
                        }
                        inputs["depth_cue"] = MLFeatureValue(multiArray: dcArr)
                    }
                }

                // Dynamically pass V4.0 optional 13th input `audio_feat8 [1, 8]` ONLY when declared by the loaded WM model!
                // Exact channel order matches `pack_v40_memmap_shard.py:642-657` & `ZeroAtZeroAudioEncoder` (`[0x8]` when !active).
                if wmExpectsAudioFeat8Flag {
                    if cachedAudioFeat8Arr == nil || cachedAudioFeat8Arr?.dataType != wmAudioFeat8DataType {
                        cachedAudioFeat8Arr = try? MLMultiArray(shape: [1, 8], dataType: wmAudioFeat8DataType)
                    }
                    if let audArr = cachedAudioFeat8Arr {
                        let feat8 = Self.packAudioFeat8(audioSnapshot)
                        switch audArr.dataType {
                        case .float16:
                            let aPtr = audArr.dataPointer.bindMemory(to: Float16.self, capacity: 8)
                            for i in 0..<8 { aPtr[i] = Float16(feat8[i]) }
                        case .float32:
                            let aPtr = audArr.dataPointer.bindMemory(to: Float.self, capacity: 8)
                            for i in 0..<8 { aPtr[i] = feat8[i] }
                        case .double:
                            let aPtr = audArr.dataPointer.bindMemory(to: Double.self, capacity: 8)
                            for i in 0..<8 { aPtr[i] = Double(feat8[i]) }
                        default:
                            for i in 0..<8 { audArr[i] = NSNumber(value: feat8[i]) }
                        }
                        inputs["audio_feat8"] = MLFeatureValue(multiArray: audArr)
                    }
                }

                // Dynamically pass V4.1 optional 14th input `nav_cond [1, 8]` ONLY when declared by the loaded WM model!
                // Exact channel order locked in #1704/#1705 (`[0x8]` Zero-at-Zero when `nav_valid == 0`).
                if wmExpectsNavCond8Flag {
                    if cachedNavCond8Arr == nil || cachedNavCond8Arr?.dataType != wmNavCond8DataType {
                        cachedNavCond8Arr = try? MLMultiArray(shape: [1, 8], dataType: wmNavCond8DataType)
                    }
                    if let navArr = cachedNavCond8Arr {
                        let nav8 = Self.packNavCond8(minimapNav)
                        switch navArr.dataType {
                        case .float16:
                            let nPtr = navArr.dataPointer.bindMemory(to: Float16.self, capacity: 8)
                            for i in 0..<8 { nPtr[i] = Float16(nav8[i]) }
                        case .float32:
                            let nPtr = navArr.dataPointer.bindMemory(to: Float.self, capacity: 8)
                            for i in 0..<8 { nPtr[i] = nav8[i] }
                        case .double:
                            let nPtr = navArr.dataPointer.bindMemory(to: Double.self, capacity: 8)
                            for i in 0..<8 { nPtr[i] = Double(nav8[i]) }
                        default:
                            for i in 0..<8 { navArr[i] = NSNumber(value: nav8[i]) }
                        }
                        inputs["nav_cond"] = MLFeatureValue(multiArray: navArr)
                    }
                }

                return (inputs, nValid)
            }

            return ([
                "z_seq": MLFeatureValue(multiArray: zSeq),
                "a_hist": MLFeatureValue(multiArray: aHist),
                "dt_seq": MLFeatureValue(multiArray: dtSeq),
                "valid_mask": MLFeatureValue(multiArray: vmArr),
                "intent_vec": MLFeatureValue(multiArray: ivArr),
                "nav_hint": MLFeatureValue(multiArray: nhArr),
                "dt_next": MLFeatureValue(multiArray: dnArr)
            ], nValid)
        }
    }

    /// Exact V4.0 `audio_feat8 [8]` packing matching `pack_v40_memmap_shard.py:642-657` & `models_v40.py:276`:
    /// `[rmsDbNorm, engineRpm, crashImpact, scrape, tireScreech, siren, horn, npcYell]`.
    /// Strictly returns `[0, 0, 0, 0, 0, 0, 0, 0]` when `!audio.active` (Zero-at-Zero invariant).
    public static func packAudioFeat8(_ audio: V3AudioSnapshot) -> [Float] {
        guard audio.active else {
            return [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        }
        @inline(__always)
        func clamp01(_ v: Double) -> Float {
            guard v.isFinite else { return 0.0 }
            return Float(max(0.0, min(1.0, v)))
        }
        let rmsNorm: Float = {
            let db = audio.rmsDb.isFinite ? audio.rmsDb : -60.0
            return clamp01((db + 60.0) / 60.0)
        }()
        return [
            rmsNorm,
            clamp01(audio.engineRpm),
            clamp01(audio.crashImpact),
            clamp01(audio.scrape),
            clamp01(audio.tireScreech),
            clamp01(audio.siren),
            clamp01(audio.horn),
            clamp01(audio.npcYell)
        ]
    }

    /// Exact V4.1 `nav_cond [8]` packing locked in #1704/#1705 matching `extract_v41_delta40.py` & `models_v41.py`:
    /// `[nav_valid, gps_conf, nav_steer, near_steer, far_steer, turn_ahead_sev, turn_ahead_signed, dest_prox]`.
    /// Strictly returns `[0, 0, 0, 0, 0, 0, 0, 0]` when `nav_valid == 0` (`gpsConf < 0.25 && !route.active`).
    public static func packNavCond8(_ minimapNav: V3MinimapNavSnapshot) -> [Float] {
        let gpsConfRaw = minimapNav.gpsConf.isFinite ? minimapNav.gpsConf : 0.0
        let isValid = (gpsConfRaw >= 0.25) || minimapNav.route.active
        guard isValid else {
            return [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        }
        @inline(__always)
        func clamp01(_ v: Double) -> Float {
            guard v.isFinite else { return 0.0 }
            return Float(max(0.0, min(1.0, v)))
        }
        @inline(__always)
        func clampM11(_ v: Double) -> Float {
            guard v.isFinite else { return 0.0 }
            return Float(max(-1.0, min(1.0, v)))
        }
        let navSteer = minimapNav.gpsRouteDetected ? minimapNav.correctedNavSteer : 0.0
        let turnSigned = minimapNav.route.turnAheadDeg / 90.0
        let destProx = minimapNav.route.destInMinimap ? (1.0 - minimapNav.route.destDistNorm) : 0.0
        return [
            1.0,
            clamp01(gpsConfRaw),
            clampM11(navSteer),
            clampM11(minimapNav.minimapNearSteer),
            clampM11(minimapNav.minimapFarSteer),
            clamp01(minimapNav.minimapTurnAhead),
            clampM11(turnSigned),
            clamp01(destProx)
        ]
    }

    /// Exact V4.1 single-axis `pedal ∈ [-1, +1]` decoder: `r2 = max(0, pedal)`, `l2 = max(0, -pedal)`.
    /// Mathematically guarantees `r2 * l2 === 0.0` (0.0000% simultaneous throttle+brake burnout!).
    public static func decodeSingleAxisPedal(_ pedal: Double) -> (r2: Double, l2: Double) {
        let p = pedal.isFinite ? max(-1.0, min(1.0, pedal)) : 0.0
        return (r2: max(0.0, p), l2: max(0.0, -p))
    }

    /// Numerically stable softmax on V4.0 `skill_logits [12]` with post-hoc `temp_skill` calibration (`>= 0.25`).
    public static func softmaxSkillLogits(
        _ logits: [Double],
        temperature: Double = 1.0
    ) -> (probs: [Double], topIdx: Int, topName: String, topProb: Double) {
        let count = V3S0PolicyOutput.skillNames12.count
        guard logits.count >= count else {
            return ([], -1, "", 0.0)
        }
        let temp = (temperature.isFinite && temperature >= 0.25) ? temperature : 1.0
        var scaled = [Double](repeating: 0.0, count: count)
        var maxVal = -Double.infinity
        for i in 0..<count {
            let v = logits[i].isFinite ? (logits[i] / temp) : 0.0
            scaled[i] = v
            if v > maxVal { maxVal = v }
        }
        var exps = [Double](repeating: 0.0, count: count)
        var sumExp = 0.0
        for i in 0..<count {
            let e = exp(scaled[i] - maxVal)
            exps[i] = e.isFinite ? e : 0.0
            sumExp += exps[i]
        }
        let invSum = sumExp > 1e-12 ? (1.0 / sumExp) : (1.0 / Double(count))
        var probs = [Double](repeating: 0.0, count: count)
        var bestIdx = 0
        var bestProb = -1.0
        for i in 0..<count {
            let p = sumExp > 1e-12 ? (exps[i] * invSum) : invSum
            probs[i] = p
            if p > bestProb {
                bestProb = p
                bestIdx = i
            }
        }
        return (probs, bestIdx, V3S0PolicyOutput.skillNames12[bestIdx], max(0.0, min(1.0, bestProb)))
    }

    internal func parseS0Output(
        wmOut: MLFeatureProvider,
        oodConf: Double,
        latentRmse: Double,
        intentBankKey: String,
        validFrames: Int,
        wmMs: Double,
        camPose: [Double] = [0.0, 0.4, 0.0],
        depthCue6: [Double] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        horizonYawRate: Double = 0.0,
        isStationaryScene: Bool = false,
        skillTempOverride: Double? = nil
    ) -> V3S0PolicyOutput {
        let actContArr = wmOut.featureValue(for: "act_cont")?.multiArrayValue
        let isActCont5D = (actContArr != nil) && ((actContArr!.shape.last?.intValue == 5) || actContArr!.count == 5)
        let (decodedLx, decodedLy, decodedRx, decodedRy, decodedR2, decodedL2): (Double, Double, Double, Double, Double, Double) = {
            if isActCont5D {
                let act5 = Self.readFloatArray1D(actContArr, count: 5)
                let (r2, l2) = Self.decodeSingleAxisPedal(act5[4])
                return (
                    act5[0].isFinite ? max(-1.0, min(1.0, act5[0])) : 0.0,
                    act5[1].isFinite ? max(-1.0, min(1.0, act5[1])) : 0.0,
                    act5[2].isFinite ? max(-1.0, min(1.0, act5[2])) : 0.0,
                    act5[3].isFinite ? max(-1.0, min(1.0, act5[3])) : 0.0,
                    r2,
                    l2
                )
            }
            let act6 = Self.readFloatArray1D(actContArr, count: 6)
            var r2 = act6[4].isFinite ? max(0.0, min(1.0, act6[4])) : 0.0
            var l2 = act6[5].isFinite ? max(0.0, min(1.0, act6[5])) : 0.0
            if lock.withLock({ wmSingleAxisPedalFlag }) && r2 > 0.0 && l2 > 0.0 {
                if r2 >= l2 { l2 = 0.0 } else { r2 = 0.0 }
            }
            return (
                act6[0].isFinite ? max(-1.0, min(1.0, act6[0])) : 0.0,
                act6[1].isFinite ? max(-1.0, min(1.0, act6[1])) : 0.0,
                act6[2].isFinite ? max(-1.0, min(1.0, act6[2])) : 0.0,
                act6[3].isFinite ? max(-1.0, min(1.0, act6[3])) : 0.0,
                r2,
                l2
            )
        }()
        let btn10 = Self.readFloatArray1D(wmOut.featureValue(for: "btn_prob_cal")?.multiArrayValue, count: 10)
            .map { $0.isFinite ? max(0.0, min(1.0, $0)) : 0.0 }
        let rawActConfRaw = Self.readFloatScalar(wmOut.featureValue(for: "act_conf")?.multiArrayValue, fallback: 0.85)
        let rawActConf = rawActConfRaw.isFinite ? max(0.0, min(1.0, rawActConfRaw)) : 0.85
        let actConf = Self.calibrateActConf(rawActConf)
        let rawRiskRaw = Self.readFloatScalar(wmOut.featureValue(for: "risk_prob_cal")?.multiArrayValue, fallback: 0.0)
        let rawNeuralRiskProb = rawRiskRaw.isFinite ? max(0.0, min(1.0, rawRiskRaw)) : 0.0
        let riskProb = rawNeuralRiskProb
        let stuckLogitRaw = Self.readFloatScalar(wmOut.featureValue(for: "stuck_logit")?.multiArrayValue, fallback: -4.0)
        let stuckLogit = stuckLogitRaw.isFinite ? stuckLogitRaw : -4.0
        let stuckProb = Self.sigmoid(stuckLogit / Self.tempStuck)
        let memBearing = Self.readFloatArray1D(wmOut.featureValue(for: "mem_target_bearing")?.multiArrayValue, count: 2)
        let memHitRaw = Self.readFloatScalar(wmOut.featureValue(for: "mem_hit_prob")?.multiArrayValue, fallback: 0.0)
        let memHitProb = memHitRaw.isFinite ? max(0.0, min(1.0, memHitRaw)) : 0.0
        let stageDoneRaw = Self.readFloatScalar(wmOut.featureValue(for: "stage_done_prob")?.multiArrayValue, fallback: 0.0)
        let stageDoneProb = stageDoneRaw.isFinite ? max(0.0, min(1.0, stageDoneRaw)) : 0.0

        // V3.3 / Stage-5.6.7 outputs #11 & #12: `ego_speed [1, 2]` and `flow_1f [1, 2, 18, 32]` (default 0.0 on V3.0 / V3.1)
        let egoSpeedPair = Self.readFloatArray1D(wmOut.featureValue(for: "ego_speed")?.multiArrayValue, count: 2)
        let egoSpeed = egoSpeedPair[0].isFinite ? egoSpeedPair[0] : 0.0
        let closingRateC = egoSpeedPair[1].isFinite ? egoSpeedPair[1] : 0.0
        let flowMetrics = Self.computeFlowMetrics(wmOut.featureValue(for: "flow_1f")?.multiArrayValue, dtNextSec: 0.066)
        let flowMagMean = flowMetrics.flowMagMean

        // V4.0 / V4.1 optional outputs #13, #14, #15 (`act_chunk [1, 4, 6]` or V4.1 `[1, 4, 5]` single-axis pedal, `skill_logits [1, 12]`, `flow_yaw_rate [1, 1]`)
        let actChunkArr = wmOut.featureValue(for: "act_chunk")?.multiArrayValue
        let actChunk: [[Double]] = {
            guard let arr = actChunkArr else { return [] }
            let isChunk5D = (arr.shape.last?.intValue == 5) || (arr.count == 20)
            if isChunk5D {
                let rawMat5 = Self.readFloatMatrix2D(arr, rows: 4, cols: 5)
                return rawMat5.map { row in
                    let (r2, l2) = Self.decodeSingleAxisPedal(row[4])
                    return [
                        max(-1.0, min(1.0, row[0])),
                        max(-1.0, min(1.0, row[1])),
                        max(-1.0, min(1.0, row[2])),
                        max(-1.0, min(1.0, row[3])),
                        r2,
                        l2
                    ]
                }
            }
            let rawMat = Self.readFloatMatrix2D(arr, rows: 4, cols: 6)
            return rawMat.map { row in
                [
                    max(-1.0, min(1.0, row[0])),
                    max(-1.0, min(1.0, row[1])),
                    max(-1.0, min(1.0, row[2])),
                    max(-1.0, min(1.0, row[3])),
                    max(0.0, min(1.0, row[4])),
                    max(0.0, min(1.0, row[5]))
                ]
            }
        }()

        let skillLogitsArr = wmOut.featureValue(for: "skill_logits")?.multiArrayValue
        let skillProbsDirectArr = wmOut.featureValue(for: "skill_probs")?.multiArrayValue
        let skillTemp = skillTempOverride ?? lock.withLock { tempSkillScale }
        let skillDecoded: (probs: [Double], topIdx: Int, topName: String, topProb: Double) = {
            if let lArr = skillLogitsArr {
                let rawLogits = Self.readFloatArray1D(lArr, count: V3S0PolicyOutput.skillNames12.count)
                return Self.softmaxSkillLogits(rawLogits, temperature: skillTemp)
            }
            if let pArr = skillProbsDirectArr {
                let rawProbs = Self.readFloatArray1D(pArr, count: V3S0PolicyOutput.skillNames12.count)
                    .map { $0.isFinite ? max(0.0, min(1.0, $0)) : 0.0 }
                let sumP = rawProbs.reduce(0.0, +)
                let normProbs = sumP > 1e-9 ? rawProbs.map { $0 / sumP } : rawProbs
                var bestIdx = -1
                var bestProb = -1.0
                for (i, p) in normProbs.enumerated() where p > bestProb {
                    bestProb = p
                    bestIdx = i
                }
                let bestName = (bestIdx >= 0 && bestIdx < V3S0PolicyOutput.skillNames12.count)
                    ? V3S0PolicyOutput.skillNames12[bestIdx]
                    : ""
                return (normProbs, bestIdx, bestName, max(0.0, min(1.0, bestProb)))
            }
            return ([], -1, "", 0.0)
        }()

        let flowYawHeadArr = wmOut.featureValue(for: "flow_yaw_rate")?.multiArrayValue
        let neuralFlowYawRate: Double = {
            guard let fyArr = flowYawHeadArr else { return 0.0 }
            let v = Self.readFloatScalar(fyArr, fallback: 0.0)
            return v.isFinite ? max(-2.0, min(2.0, v)) : 0.0
        }()
        let hasV4Heads = (actChunkArr != nil || skillLogitsArr != nil || skillProbsDirectArr != nil || flowYawHeadArr != nil)

        // Decode traj5 [1, 5, 2]
        var traj5: [[Double]] = []
        if let tArr = wmOut.featureValue(for: "traj5")?.multiArrayValue {
            let rawTraj = Self.readFloatMatrix2D(tArr, rows: 5, cols: 2)
            traj5 = rawTraj.map { [max(-1.0, min(1.0, $0[0])), max(-1.0, min(1.0, $0[1]))] }
        }

        return V3S0PolicyOutput(
            valid: true,
            rawLx: decodedLx,
            rawLy: decodedLy,
            rawRx: decodedRx,
            rawRy: decodedRy,
            rawR2: decodedR2,
            rawL2: decodedL2,
            btnProbs10: btn10,
            actConf: actConf,
            riskProbCal: riskProb,
            stuckProb: stuckProb,
            oodConf: oodConf,
            latentRmse: latentRmse,
            traj5: traj5,
            intentBankKey: intentBankKey,
            validFrames: validFrames,
            wmMs: wmMs,
            memTargetBearing: memBearing,
            memHitProb: memHitProb,
            stageDoneProb: stageDoneProb,
            camPose: camPose,
            rawActConf: rawActConf,
            rawNeuralRiskProb: rawNeuralRiskProb,
            egoSpeed: egoSpeed,
            closingRateC: closingRateC,
            depthCue6: depthCue6,
            flowMagMean: flowMagMean,
            flowYawRate: horizonYawRate.isFinite ? max(-1.0, min(1.0, horizonYawRate)) : 0.0,
            flowFoeX: isStationaryScene ? 0.0 : flowMetrics.flowFoeX,
            flowDiv: isStationaryScene ? 0.0 : flowMetrics.flowDiv,
            actChunk: actChunk,
            skillProbs: skillDecoded.probs,
            topSkillIdx: skillDecoded.topIdx,
            topSkillName: skillDecoded.topName,
            topSkillProb: skillDecoded.topProb,
            neuralFlowYawRate: neuralFlowYawRate,
            hasV4Heads: hasV4Heads
        )
    }

    // MARK: - Pure V3.3 Neural Policy Output Builder (Zero Legacy 60Hz Rule Evaluation)

    private func buildPureNeuralOutput(
        s2: V3S2PlanSnapshot,
        s1: V3S1Perception,
        s0: V3S0PolicyOutput,
        v3: V3TelemetrySnapshot,
        nowTs: TimeInterval,
        humanTakeover: Bool,
        totalAneMs: Double,
        ruleHints: V3RuleHints,
        bev25cm: V3BEV25cmSnapshot = .empty,
        dynamicTruth: V3DynamicTruth = .empty
    ) -> V3PipelineOutput {
        let neuralBtnMasks: [UInt32] = [
            UInt32(CB_BTN_CROSS),
            UInt32(CB_BTN_CIRCLE),
            UInt32(CB_BTN_SQUARE),
            UInt32(CB_BTN_TRIANGLE),
            UInt32(CB_BTN_R1),
            UInt32(CB_BTN_L1),
            UInt32(CB_BTN_DPAD_UP),
            UInt32(CB_BTN_DPAD_DOWN),
            UInt32(CB_BTN_DPAD_LEFT),
            UInt32(CB_BTN_DPAD_RIGHT)
        ]
        var buttonsMask: UInt32 = 0
        for i in 0..<min(10, s0.btnProbs10.count) where s0.btnProbs10[i] >= 0.58 {
            buttonsMask |= neuralBtnMasks[i]
        }

        let safeClamp: (Double, Double, Double) -> Double = { v, lo, hi in
            v.isFinite ? max(lo, min(hi, v)) : 0.0
        }
        let rawLx = safeClamp(s0.rawLx, -1.0, 1.0)
        let rawLy = safeClamp(s0.rawLy, -1.0, 1.0)
        let rawRx = safeClamp(s0.rawRx, -1.0, 1.0)
        let rawRy = safeClamp(s0.rawRy, -1.0, 1.0)
        let rawR2 = safeClamp(s0.rawR2, 0.0, 1.0)
        let rawL2 = safeClamp(s0.rawL2, 0.0, 1.0)

        let lxInt = Int16(max(-32767.0, min(32767.0, (rawLx * 32767.0).rounded())))
        let lyInt = Int16(max(-32767.0, min(32767.0, (rawLy * 32767.0).rounded())))
        let rxInt = Int16(max(-32767.0, min(32767.0, (rawRx * 32767.0).rounded())))
        let ryInt = Int16(max(-32767.0, min(32767.0, (rawRy * 32767.0).rounded())))
        let r2Byte = UInt8(max(0.0, min(255.0, (rawR2 * 255.0).rounded())))
        let l2Byte = UInt8(max(0.0, min(255.0, (rawL2 * 255.0).rounded())))
        let activeKeys = Self.buttonNamesFromBitmask(buttonsMask)

        let fullSFNow = lock.withLock { minimalFSMFullSFTakeoverActiveFlag }
        let lowConfCaution = fullSFNow ? false : (s0.actConf < 0.78 || s0.oodConf < 0.55 || v3.highSurpriseOOD)
        let needsVLMMenuAssist = (s2.activeNode.id == "sell_car_menu" && (s1.state == .menu || ruleHints.isPayNSpraySellMenu))
        let verTag = modelVersionTag
        let rewardProxy = computeRewardProxy(s1: s1, s0: s0, safetyBrake: false, humanTakeover: humanTakeover)

        let explain = String(
            format: "%@[%@] %.1fms | Ego=%.2f Risk=%.0f%% ActC=%.0f%% OOD=%.0f%% → LX=%+d%% R2=%d%% L2=%d%%",
            verTag, s1.state.rawValue, totalAneMs,
            s0.egoSpeed, s0.rawNeuralRiskProb * 100, s0.actConf * 100, s0.oodConf * 100,
            Int((rawLx * 100).rounded()),
            Int((rawR2 * 100).rounded()),
            Int((rawL2 * 100).rounded())
        )

        return V3PipelineOutput(
            valid: true,
            lx: lxInt, ly: lyInt, rx: rxInt, ry: ryInt,
            r2: r2Byte, l2: l2Byte,
            buttons: buttonsMask,
            activeKeys: activeKeys,
            s2: s2,
            s1: s1,
            s0: s0,
            fsmOverride: "NONE",
            safetyBrakeActive: false,
            lowConfCaution: lowConfCaution,
            fullSFTakeoverActive: fullSFNow,
            needsVLMMenuAssist: needsVLMMenuAssist,
            humanTakeover: humanTakeover,
            totalAneMs: totalAneMs,
            rewardProxy: rewardProxy,
            explanationZh: explain,
            timestampSec: nowTs,
            v3: v3,
            ruleAudit: .mlOnly,
            modelVersion: verTag,
            bev25cm: bev25cm,
            dynamicTruth: dynamicTruth
        )
    }

    /// Dense offline-RL reward proxy for `rollout.jsonl`:
    /// rewards forward progress & road centering; penalizes high collision risk, low clearance, stuck, or human intervention.
    private func computeRewardProxy(
        s1: V3S1Perception,
        s0: V3S0PolicyOutput,
        safetyBrake: Bool,
        humanTakeover: Bool
    ) -> Double {
        var r = 0.0
        if s1.state == .inVehicle {
            r += min(0.50, s1.motionEma * 0.06)
            if s1.hasRoad { r += max(-0.20, 0.20 * (1.0 - abs(s1.roadCenterX))) }
        } else if s1.state == .onFoot {
            r += min(0.25, s1.motionEma * 0.04)
        }
        r -= 0.70 * s0.riskProbCal
        r -= 0.40 * s0.stuckProb
        if s1.depthClearanceCenter < 0.20 { r -= 0.45 }
        if safetyBrake { r -= 0.35 }
        if humanTakeover { r -= 0.60 }
        return max(-2.0, min(1.0, (r * 1000.0).rounded() / 1000.0))
    }

    // MARK: - Action & Tensor Utility Helpers

    /// Pack DualSense controls into V2.2-Final's exact 16-dim `a_hist` layout:
    /// `[lx, ly, rx, ry, r2, l2, cross, circle, square, triangle, r1, l1, dpad_up, dpad_down, dpad_left, dpad_right]`
    public static func packAct16(
        lx: Int16, ly: Int16, rx: Int16, ry: Int16,
        r2: UInt8, l2: UInt8, buttons: UInt32
    ) -> [Float] {
        func b(_ mask: Int) -> Float { (buttons & UInt32(mask)) != 0 ? 1.0 : 0.0 }
        return [
            Float(lx) / 32767.0,
            Float(ly) / 32767.0,
            Float(rx) / 32767.0,
            Float(ry) / 32767.0,
            Float(r2) / 255.0,
            Float(l2) / 255.0,
            b(CB_BTN_CROSS),
            b(CB_BTN_CIRCLE),
            b(CB_BTN_SQUARE),
            b(CB_BTN_TRIANGLE),
            b(CB_BTN_R1),
            b(CB_BTN_L1),
            b(CB_BTN_DPAD_UP),
            b(CB_BTN_DPAD_DOWN),
            b(CB_BTN_DPAD_LEFT),
            b(CB_BTN_DPAD_RIGHT)
        ]
    }

    public static func buttonNamesFromBitmask(_ buttons: UInt32) -> [String] {
        let pairs: [(Int, String)] = [
            (CB_BTN_CROSS, "cross"),
            (CB_BTN_CIRCLE, "circle"),
            (CB_BTN_SQUARE, "square"),
            (CB_BTN_TRIANGLE, "triangle"),
            (CB_BTN_R1, "r1"),
            (CB_BTN_L1, "l1"),
            (CB_BTN_DPAD_UP, "dpad_up"),
            (CB_BTN_DPAD_DOWN, "dpad_down"),
            (CB_BTN_DPAD_LEFT, "dpad_left"),
            (CB_BTN_DPAD_RIGHT, "dpad_right"),
            (CB_BTN_OPTIONS, "options")
        ]
        var names: [String] = []
        for (mask, name) in pairs where (buttons & UInt32(mask)) != 0 {
            names.append(name)
        }
        return names
    }

    private static func sigmoid(_ x: Double) -> Double {
        1.0 / (1.0 + exp(-max(-20.0, min(20.0, x))))
    }

    private static func softmax(_ logits: [Double]) -> [Double] {
        guard let maxV = logits.max() else { return [] }
        let exps = logits.map { exp(max(-30.0, $0 - maxV)) }
        let sum = max(1e-9, exps.reduce(0.0, +))
        return exps.map { $0 / sum }
    }

    private static func readFloat16Scalar(_ arr: MLMultiArray?, fallback: Double) -> Double {
        readFloatScalar(arr, fallback: fallback)
    }

    /// Dtype-safe, finite-guarded scalar CoreML tensor reader supporting Float16, Float32, and Float64.
    private static func readFloatScalar(_ arr: MLMultiArray?, fallback: Double) -> Double {
        guard let arr, arr.count > 0 else { return fallback }
        let val: Double
        switch arr.dataType {
        case .float16:
            val = Double(arr.dataPointer.bindMemory(to: Float16.self, capacity: arr.count)[0])
        case .float32:
            val = Double(arr.dataPointer.bindMemory(to: Float.self, capacity: arr.count)[0])
        case .double:
            val = arr.dataPointer.bindMemory(to: Double.self, capacity: arr.count)[0]
        default:
            val = arr[0].doubleValue
        }
        return val.isFinite ? val : fallback
    }

    /// Dtype-safe 2D/3D trailing `[rows, cols]` CoreML tensor reader (supports `[1, rows, cols]` and `[rows, cols]`).
    private static func readFloatMatrix2D(_ arr: MLMultiArray?, rows: Int, cols: Int) -> [[Double]] {
        guard let arr else { return [] }
        let rank = arr.shape.count
        guard rank >= 2 else { return [] }
        let rDim = min(rows, arr.shape[rank - 2].intValue)
        let cDim = min(cols, arr.shape[rank - 1].intValue)
        guard rDim > 0, cDim > 0 else { return [] }
        let sR = arr.strides[rank - 2].intValue
        let sC = arr.strides[rank - 1].intValue
        var out: [[Double]] = []
        out.reserveCapacity(rDim)
        switch arr.dataType {
        case .float16:
            let ptr = arr.dataPointer.bindMemory(to: Float16.self, capacity: arr.count)
            for r in 0..<rDim {
                var row = [Double](repeating: 0.0, count: cols)
                let base = r * sR
                for c in 0..<cDim {
                    let v = Double(ptr[base + c * sC])
                    row[c] = v.isFinite ? v : 0.0
                }
                out.append(row)
            }
        case .float32:
            let ptr = arr.dataPointer.bindMemory(to: Float.self, capacity: arr.count)
            for r in 0..<rDim {
                var row = [Double](repeating: 0.0, count: cols)
                let base = r * sR
                for c in 0..<cDim {
                    let v = Double(ptr[base + c * sC])
                    row[c] = v.isFinite ? v : 0.0
                }
                out.append(row)
            }
        case .double:
            let ptr = arr.dataPointer.bindMemory(to: Double.self, capacity: arr.count)
            for r in 0..<rDim {
                var row = [Double](repeating: 0.0, count: cols)
                let base = r * sR
                for c in 0..<cDim {
                    let v = ptr[base + c * sC]
                    row[c] = v.isFinite ? v : 0.0
                }
                out.append(row)
            }
        default:
            for r in 0..<rDim {
                var row = [Double](repeating: 0.0, count: cols)
                let base = r * sR
                for c in 0..<cDim {
                    let v = arr[base + c * sC].doubleValue
                    row[c] = v.isFinite ? v : 0.0
                }
                out.append(row)
            }
        }
        return out
    }

    private static func readFloat16Array1D(_ arr: MLMultiArray?, count: Int) -> [Double] {
        guard let arr else { return [Double](repeating: 0.0, count: count) }
        let ptr = arr.dataPointer.bindMemory(to: Float16.self, capacity: arr.count)
        let stride = arr.strides.last?.intValue ?? 1
        var out = [Double](repeating: 0.0, count: count)
        let n = min(count, arr.count)
        for i in 0..<n {
            out[i] = Double(ptr[i * stride])
        }
        return out
    }

    /// Dtype-safe, finite-guarded 1D CoreML tensor reader supporting Float16, Float32, and Float64.
    private static func readFloatArray1D(_ arr: MLMultiArray?, count: Int) -> [Double] {
        guard let arr else { return [Double](repeating: 0.0, count: count) }
        let stride = arr.strides.last?.intValue ?? 1
        var out = [Double](repeating: 0.0, count: count)
        let n = min(count, arr.count)
        switch arr.dataType {
        case .float16:
            let ptr = arr.dataPointer.bindMemory(to: Float16.self, capacity: arr.count)
            for i in 0..<n {
                let v = Double(ptr[i * stride])
                out[i] = v.isFinite ? v : 0.0
            }
        case .float32:
            let ptr = arr.dataPointer.bindMemory(to: Float.self, capacity: arr.count)
            for i in 0..<n {
                let v = Double(ptr[i * stride])
                out[i] = v.isFinite ? v : 0.0
            }
        case .double:
            let ptr = arr.dataPointer.bindMemory(to: Double.self, capacity: arr.count)
            for i in 0..<n {
                let v = ptr[i * stride]
                out[i] = v.isFinite ? v : 0.0
            }
        default:
            for i in 0..<n {
                let v = arr[i * stride].doubleValue
                out[i] = v.isFinite ? v : 0.0
            }
        }
        return out
    }

    /// Stride-safe Float16 reader for `[1, C, H, W]` CoreML outputs (uses fast `update(from:)` when packed!).
    private static func readFloat16Array3D(_ arr: MLMultiArray, d0: Int, d1: Int, d2: Int) -> [Float16] {
        let total = d0 * d1 * d2
        var out = [Float16](repeating: 0, count: total)
        let src = arr.dataPointer.bindMemory(to: Float16.self, capacity: arr.count)

        if arr.strides.count >= 4 {
            let s0 = arr.strides[1].intValue
            let s1 = arr.strides[2].intValue
            let s2 = arr.strides[3].intValue
            if s2 == 1 && s1 == d2 && s0 == d1 * d2 {
                out.withUnsafeMutableBufferPointer { dst in
                    dst.baseAddress?.update(from: src, count: total)
                }
                return out
            }
            var idx = 0
            for c in 0..<d0 {
                let cOff = c * s0
                for y in 0..<d1 {
                    let rowOff = cOff + y * s1
                    if s2 == 1 {
                        out.withUnsafeMutableBufferPointer { dst in
                            (dst.baseAddress! + idx).update(from: src + rowOff, count: d2)
                        }
                        idx += d2
                    } else {
                        for x in 0..<d2 {
                            out[idx] = src[rowOff + x * s2]
                            idx += 1
                        }
                    }
                }
            }
            return out
        }

        out.withUnsafeMutableBufferPointer { dst in
            dst.baseAddress?.update(from: src, count: min(total, arr.count))
        }
        return out
    }

    // MARK: - Throttled CPU-Only Depth (Turbo LUT) & SemSeg (8-Class LUT) Previews (0% Metal GPU)

    /// 256-entry Google Turbo colormap RGB LUT (0 = dark navy/far, 255 = bright crimson/close).
    private static let turboRGBLUT: [(UInt8, UInt8, UInt8)] = {
        let stops: [(Double, Double, Double, Double)] = [
            (0.000,  48,  18,  59),
            (0.125,  70,  98, 216),
            (0.250,  53, 171, 248),
            (0.375,  27, 229, 181),
            (0.500, 116, 254,  93),
            (0.625, 201, 239,  52),
            (0.750, 251, 185,  56),
            (0.875, 245, 105,  24),
            (1.000, 122,   4,   3)
        ]
        var lut: [(UInt8, UInt8, UInt8)] = []
        lut.reserveCapacity(256)
        for i in 0..<256 {
            let t = Double(i) / 255.0
            var lo = stops[0]
            var hi = stops[stops.count - 1]
            for s in 0..<(stops.count - 1) {
                if t >= stops[s].0 && t <= stops[s + 1].0 {
                    lo = stops[s]
                    hi = stops[s + 1]
                    break
                }
            }
            let span = max(1e-6, hi.0 - lo.0)
            let f = max(0.0, min(1.0, (t - lo.0) / span))
            let r = UInt8(max(0, min(255, Int((lo.1 + (hi.1 - lo.1) * f).rounded()))))
            let g = UInt8(max(0, min(255, Int((lo.2 + (hi.2 - lo.2) * f).rounded()))))
            let b = UInt8(max(0, min(255, Int((lo.3 + (hi.3 - lo.3) * f).rounded()))))
            lut.append((r, g, b))
        }
        return lut
    }()

    /// 8-class SemSeg RGB palette: Other, Sky, Road, Vehicle, Wall/Bldg, Vegetation, Water, Person.
    private static let semSegRGBLUT: [(UInt8, UInt8, UInt8)] = [
        ( 72,  76,  88), // 0: Other
        (105, 188, 240), // 1: Sky
        (146,  82, 184), // 2: Road
        ( 32, 168, 245), // 3: Vehicle
        (134, 118, 108), // 4: Wall/Bldg
        ( 74, 178,  86), // 5: Vegetation
        ( 36, 186, 224), // 6: Water
        (238,  66,  82)  // 7: Person
    ]

    /// Demand-gated 128x72 Depth/SemSeg preview renderer:
    /// - 0% CPU & 0% GPU work when running headless with no active Web preview lease or overlay subscribers!
    /// - Metal GPU compute kernel (`render_depth_semseg_preview`) when Web preview or native window is active without HUD overlays.
    /// - CPU LUT fallback when native AR overlays (`depthFog` / `semSegVivid`) are subscribed or Metal is unavailable.
    private func maybeUpdateCPUPreviews(visOut: MLFeatureProvider) {
        let wantOverlay = previewRelay.hasOverlaySubscribers
        let nowMono = CFAbsoluteTimeGetCurrent()
        let shouldRender: Bool = lock.withLock {
            previewTickCounter += 1
            let hasDemand = nativePreviewActiveFlag || wantOverlay || (nowMono < webPreviewLeaseUntilTs)
            guard hasDemand, !previewInFlight else { return false }
            previewInFlight = true
            return true
        }
        guard shouldRender else { return }

        let sharpDispArr: MLMultiArray? = sharpDepthV2Enabled
            ? sharpDepthSidecar.latestFreshSnapshot(nowTs: Date().timeIntervalSinceReferenceDate)?.makeDispCompatMultiArray()
            : nil
        let depArr = sharpDispArr ?? visOut.featureValue(for: "depth")?.multiArrayValue
        let semArr = visOut.featureValue(for: "sem_logits")?.multiArrayValue
        let cs = colorSpace

        if !wantOverlay && metalVisionPreprocessor.isMetalActive {
            previewQueue.async { [weak self] in
                guard let self else { return }
                if let res = self.metalVisionPreprocessor.renderDepthAndSemSegPreviews(
                    depthArr: depArr,
                    semArr: semArr,
                    colorSpace: cs
                ) {
                    self.lock.withLock {
                        if let depImg = res.depth { self.depthPreviewImage = depImg }
                        if let semImg = res.semSeg { self.semSegPreviewImage = semImg }
                        self.previewInFlight = false
                    }
                    self.previewRelay.publish(depth: res.depth, semSeg: res.semSeg, depthFog: nil, semSegVivid: nil)
                    return
                }
                self.lock.withLock { self.previewInFlight = false }
            }
            return
        }

        // Full native 256x144 CPU fallback (#2544: matches Metal GPU 4x sharper preview resolution!)
        let pw = Self.semW // 256
        let ph = Self.semH // 144
        let count = pw * ph

        var depBytes = [UInt8](repeating: 0, count: count)
        if let arr = depArr {
            let ptr = arr.dataPointer.bindMemory(to: Float16.self, capacity: arr.count)
            let sH = arr.strides.count >= 4 ? arr.strides[2].intValue : Self.semW
            let sW = arr.strides.count >= 4 ? arr.strides[3].intValue : 1
            var outIdx = 0
            var y = 0
            while y < Self.semH {
                let rowBase = y * sH
                var x = 0
                while x < Self.semW {
                    let v = Float(ptr[rowBase + x * sW])
                    let clamped = v < 0 ? 0 : (v > 1 ? 1 : v)
                    depBytes[outIdx] = UInt8(clamped * 255.0)
                    outIdx &+= 1
                    x &+= 1
                }
                y &+= 1
            }
        }

        var semClasses = [UInt8](repeating: 0, count: count)
        let hasSem = (semArr != nil && (semArr?.strides.count ?? 0) >= 4)
        if let arr = semArr, hasSem {
            let ptr = arr.dataPointer.bindMemory(to: Float16.self, capacity: arr.count)
            let sC = arr.strides[1].intValue
            let sH = arr.strides[2].intValue
            let sW = arr.strides[3].intValue
            var outIdx = 0
            var y = 0
            while y < Self.semH {
                let rowBase = y * sH
                var x = 0
                while x < Self.semW {
                    let pxBase = rowBase + x * sW
                    var bestC = 0
                    var bestV = ptr[pxBase]
                    for c in 1..<Self.semC {
                        let v = ptr[c * sC + pxBase]
                        if v > bestV {
                            bestV = v
                            bestC = c
                        }
                    }
                    semClasses[outIdx] = UInt8(bestC)
                    outIdx &+= 1
                    x &+= 1
                }
                y &+= 1
            }
        }

        let hasDep = (depArr != nil)
        let isInVehNow: Bool = lock.withLock { currentS1State == .inVehicle }
        previewQueue.async { [weak self] in
            guard let self else { return }
            let depImg = hasDep ? Self.buildLUTImageCPU(indices: depBytes, width: pw, height: ph, lut: Self.turboRGBLUT, colorSpace: cs) : nil
            let semImg = hasSem ? Self.buildLUTImageCPU(indices: semClasses, width: pw, height: ph, lut: Self.semSegRGBLUT, colorSpace: cs) : nil
            let fogImg = (wantOverlay && hasDep) ? Self.buildDepthFogOverlayCPU(nearBytes: depBytes, width: pw, height: ph, colorSpace: cs) : nil
            let vividImg = (wantOverlay && hasSem) ? Self.buildSemSegVividOverlayCPU(semClasses: semClasses, width: pw, height: ph, isInVehicle: isInVehNow, colorSpace: cs) : nil
            self.lock.withLock {
                if let depImg { self.depthPreviewImage = depImg }
                if let semImg { self.semSegPreviewImage = semImg }
                self.previewInFlight = false
            }
            self.previewRelay.publish(depth: depImg, semSeg: semImg, depthFog: fogImg, semSegVivid: vividImg)
        }
    }

    /// Precomputed 256-entry smoothstep Depth Fog alpha LUT (near 0..35% depth -> 0 transparent,
    /// deeper/farther 35..100% -> smooth S-curve up to solid pure midnight navy `#071022`).
    private static let depthFogAlphaLUT: [UInt8] = {
        let knee = 0.35
        return (0..<256).map { nearByte in
            let farness = 1.0 - Double(nearByte) / 255.0
            if farness <= knee { return 0 }
            let u = min(1.0, (farness - knee) / (1.0 - knee))
            let smooth = u * u * (3.0 - 2.0 * u)
            return UInt8(min(250, Int((pow(smooth, 0.85) * 250.0).rounded())))
        }
    }()

    private static func buildDepthFogOverlayCPU(
        nearBytes: [UInt8],
        width: Int,
        height: Int,
        colorSpace: CGColorSpace
    ) -> CGImage? {
        let n = width * height
        guard nearBytes.count >= n else { return nil }
        var rgba = Data(count: n * 4)
        let miniX = Int(Double(width) * 0.24)
        let miniY = Int(Double(height) * 0.68)
        let lut = depthFogAlphaLUT
        rgba.withUnsafeMutableBytes { rawBuf in
            guard let dst = rawBuf.bindMemory(to: UInt8.self).baseAddress else { return }
            var i = 0
            for y in 0..<height {
                for x in 0..<width {
                    if !(x < miniX && y >= miniY) {
                        let a = Int(lut[Int(nearBytes[i])])
                        if a > 0 {
                            let off = i &* 4
                            // Premultiplied RGBA for pure midnight navy (7, 16, 34)
                            dst[off]     = UInt8((7  &* a) / 255)
                            dst[off + 1] = UInt8((16 &* a) / 255)
                            dst[off + 2] = UInt8((34 &* a) / 255)
                            dst[off + 3] = UInt8(a)
                        }
                    }
                    i &+= 1
                }
            }
        }
        guard let provider = CGDataProvider(data: rgba as CFData) else { return nil }
        let bitmapInfo = CGBitmapInfo(rawValue: CGImageAlphaInfo.premultipliedLast.rawValue)
        return CGImage(
            width: width, height: height,
            bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: width * 4,
            space: colorSpace, bitmapInfo: bitmapInfo,
            provider: provider, decode: nil, shouldInterpolate: true, intent: .defaultIntent
        )
    }

    private static func buildSemSegVividOverlayCPU(
        semClasses: [UInt8],
        width: Int,
        height: Int,
        isInVehicle: Bool,
        colorSpace: CGColorSpace
    ) -> CGImage? {
        let n = width * height
        guard semClasses.count >= n else { return nil }
        var rgba = Data(count: n * 4)
        let miniX = Int(Double(width) * 0.24)
        let miniY = Int(Double(height) * 0.68)
        // Third-person protagonist / chase-cam ego car exclusion windows (keep 100% crisp original video!)
        let egoPX0 = Int(Double(width) * 0.30), egoPX1 = Int(Double(width) * 0.68)
        let egoPY0 = Int(Double(height) * 0.42), egoPY1 = Int(Double(height) * 0.94)
        let egoCX0 = Int(Double(width) * 0.30), egoCX1 = Int(Double(width) * 0.70)
        let egoCY0 = Int(Double(height) * 0.56)

        // Premultiplied vivid high-separation colors matching Web Gateway `_SEM_VIVID_FILL`
        let vividPremul: [(UInt8, UInt8, UInt8, UInt8)] = [
            (0, 0, 0, 0),          // 0: Other (transparent)
            (0, 0, 0, 0),          // 1: Sky (handled by Depth Fog)
            (63, 32, 93, 96),      // 2: Road (vivid purple)
            (8, 98, 139, 152),     // 3: Vehicle (bright sky-azure)
            (0, 0, 0, 0),          // 4: Wall/Bldg (handled by Depth Fog)
            (14, 80, 38, 104),     // 5: Vegetation (vivid emerald)
            (3, 106, 123, 148),    // 6: Water (electric cyan)
            (153, 40, 59, 160)     // 7: Person (vivid coral-rose)
        ]

        rgba.withUnsafeMutableBytes { rawBuf in
            guard let dst = rawBuf.bindMemory(to: UInt8.self).baseAddress else { return }
            var i = 0
            for y in 0..<height {
                for x in 0..<width {
                    if !(x < miniX && y >= miniY) {
                        let cls = Int(semClasses[i])
                        if cls < vividPremul.count {
                            let isEgoProtag = !isInVehicle && cls == 7 && x >= egoPX0 && x < egoPX1 && y >= egoPY0 && y < egoPY1
                            let isEgoCar = isInVehicle && cls == 3 && x >= egoCX0 && x < egoCX1 && y >= egoCY0
                            if !isEgoProtag && !isEgoCar {
                                let c = vividPremul[cls]
                                if c.3 > 0 {
                                    let off = i &* 4
                                    dst[off]     = c.0
                                    dst[off + 1] = c.1
                                    dst[off + 2] = c.2
                                    dst[off + 3] = c.3
                                }
                            }
                        }
                    }
                    i &+= 1
                }
            }
        }
        guard let provider = CGDataProvider(data: rgba as CFData) else { return nil }
        let bitmapInfo = CGBitmapInfo(rawValue: CGImageAlphaInfo.premultipliedLast.rawValue)
        return CGImage(
            width: width, height: height,
            bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: width * 4,
            space: colorSpace, bitmapInfo: bitmapInfo,
            provider: provider, decode: nil, shouldInterpolate: true, intent: .defaultIntent
        )
    }

    private static func buildLUTImageCPU(
        indices: [UInt8],
        width: Int,
        height: Int,
        lut: [(UInt8, UInt8, UInt8)],
        colorSpace: CGColorSpace
    ) -> CGImage? {
        let n = width * height
        guard indices.count >= n, !lut.isEmpty else { return nil }
        var rgba = Data(count: n * 4)
        let maxIdx = lut.count - 1
        rgba.withUnsafeMutableBytes { rawBuf in
            guard let dst = rawBuf.bindMemory(to: UInt8.self).baseAddress else { return }
            var outOff = 0
            for i in 0..<n {
                let c = lut[min(maxIdx, Int(indices[i]))]
                dst[outOff] = c.0
                dst[outOff + 1] = c.1
                dst[outOff + 2] = c.2
                dst[outOff + 3] = 255
                outOff &+= 4
            }
        }
        guard let provider = CGDataProvider(data: rgba as CFData) else { return nil }
        let bitmapInfo = CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipLast.rawValue)
        return CGImage(
            width: width, height: height,
            bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: width * 4,
            space: colorSpace, bitmapInfo: bitmapInfo,
            provider: provider, decode: nil, shouldInterpolate: true, intent: .defaultIntent
        )
    }
}
