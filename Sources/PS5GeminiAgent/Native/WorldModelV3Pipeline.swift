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

/// Direct zero-SwiftUI-redraw 60 FPS `CALayer.contents` relay for V2.2 Depth & SemSeg previews.
public final class V3PreviewLayerRelay: @unchecked Sendable {
    public enum Channel { case depth, semSeg, depthFog, semSegVivid }
    private let lock = NSLock()
    private weak var depthLayer: CALayer?
    private weak var semSegLayer: CALayer?
    private weak var depthFogLayer: CALayer?
    private weak var semSegVividLayer: CALayer?
    private var lastDepth: CGImage?
    private var lastSemSeg: CGImage?
    private var lastDepthFog: CGImage?
    private var lastSemSegVivid: CGImage?
    private var previewTimestamps: [Double] = []

    public init() {}

    public var hasOverlaySubscribers: Bool {
        lock.withLock { depthFogLayer != nil || semSegVividLayer != nil }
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
            }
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
        depthAlignedBias: 0.0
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
        isPassengerSeatPrompt: Bool = false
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
    }

    public static let empty = V3RuleHints()
}

/// Deterministic dt-aware 4-phase circular stick QTE solver (search -> fineApproach -> backtrackToPeak -> lockedHold),
/// matching `LockpickPrecisionController` for GTA 6 Slim-Jim door lockpicking, Key-Cloner signal alignment & `(R)` hotwire ignition!
public struct V3CircularStickQTE: Sendable {
    public enum Phase: String, Sendable {
        case search
        case fineApproach
        case backtrackToPeak
        case lockedHold
    }

    public private(set) var phase: Phase = .search
    public private(set) var angle: Double = 0.0
    public private(set) var peakAngle: Double = 0.0
    public private(set) var peakGlow: Double = 0.0
    public private(set) var noGlowSweepRad: Double = 0.0
    public private(set) var sweetSpotHoldSec: Double = 0.0
    public private(set) var postGlowDropSec: Double = 0.0
    public private(set) var elapsedSec: Double = 0.0
    private var lostGlowSec: Double = 0.0
    private var direction: Double = 1.0

    // ~100°/s fast sweep -> instant 5x brake to ~19°/s on warm red/pink glow -> exact peak lock!
    private let searchRadPerSec: Double
    private let fineRadPerSec: Double
    private let stickMagnitude: Double
    private let approachThreshold: Double = 0.007
    private let lockThreshold: Double = 0.024
    private let lostSecToResume: Double = 0.40

    public init(searchRadPerSec: Double = 1.75, fineRadPerSec: Double = 0.33, stickMagnitude: Double = 0.96) {
        self.searchRadPerSec = searchRadPerSec
        self.fineRadPerSec = fineRadPerSec
        self.stickMagnitude = stickMagnitude
    }

    /// True when sweet spot was locked >= 0.40s and ring glow cleanly disappeared for >= 0.22s (unlock/ignition success!).
    public var unlockedNow: Bool {
        sweetSpotHoldSec >= 0.40 && postGlowDropSec >= 0.22
    }

    /// Hard circuit breaker: empty >666° (1.85 rev) sweep OR stuck false glow >= 4.2s OR total duration >= 12.5s.
    public var shouldAbort: Bool {
        noGlowSweepRad > (Double.pi * 2.0 * 1.85) || sweetSpotHoldSec >= 4.2 || elapsedSec >= 12.5
    }

    public mutating func reset(startingAngle: Double = 0.0) {
        phase = .search
        angle = Self.normalizeAngle(startingAngle)
        peakAngle = angle
        peakGlow = 0.0
        noGlowSweepRad = 0.0
        sweetSpotHoldSec = 0.0
        postGlowDropSec = 0.0
        elapsedSec = 0.0
        lostGlowSec = 0.0
        direction = 1.0
    }

    public mutating func step(dt: Double, redGlow: Double) -> (x: Double, y: Double, phase: Phase, angleDeg: Int) {
        let clampedDt = max(0.010, min(0.10, dt))
        elapsedSec += clampedDt
        let searchStep = searchRadPerSec * clampedDt
        let fineStep = fineRadPerSec * clampedDt

        if redGlow >= 0.015 {
            sweetSpotHoldSec += clampedDt
            postGlowDropSec = 0.0
        } else if sweetSpotHoldSec >= 0.40 && redGlow < 0.005 {
            postGlowDropSec += clampedDt
        }

        switch phase {
        case .search:
            if redGlow >= lockThreshold {
                peakGlow = redGlow
                peakAngle = angle
                lostGlowSec = 0.0
                noGlowSweepRad = 0.0
                phase = .lockedHold
            } else if redGlow >= approachThreshold {
                peakGlow = redGlow
                peakAngle = angle
                lostGlowSec = 0.0
                noGlowSweepRad = 0.0
                phase = .fineApproach
                angle = Self.normalizeAngle(angle + direction * fineStep)
            } else {
                if redGlow < 0.004 {
                    noGlowSweepRad += searchStep
                }
                angle = Self.normalizeAngle(angle + direction * searchStep)
            }

        case .fineApproach:
            if redGlow >= peakGlow {
                peakGlow = redGlow
                peakAngle = angle
                lostGlowSec = 0.0
                if redGlow >= lockThreshold {
                    phase = .lockedHold
                } else {
                    angle = Self.normalizeAngle(angle + direction * fineStep)
                }
            } else if peakGlow >= approachThreshold * 1.4 && redGlow < peakGlow * 0.80 {
                phase = .backtrackToPeak
            } else if redGlow < approachThreshold * 0.5 {
                lostGlowSec += clampedDt
                if lostGlowSec >= 0.18 {
                    peakGlow = 0.0
                    lostGlowSec = 0.0
                    phase = .search
                } else {
                    angle = Self.normalizeAngle(angle + direction * fineStep)
                }
            } else {
                angle = Self.normalizeAngle(angle + direction * fineStep)
            }

        case .backtrackToPeak:
            let diff = Self.shortestSignedAngleDiff(from: angle, to: peakAngle)
            if abs(diff) <= fineStep * 1.5 || redGlow >= lockThreshold {
                angle = peakAngle
                if redGlow > peakGlow { peakGlow = redGlow }
                lostGlowSec = 0.0
                phase = .lockedHold
            } else {
                let delta = diff > 0 ? fineStep : -fineStep
                angle = Self.normalizeAngle(angle + delta)
            }

        case .lockedHold:
            angle = peakAngle
            if redGlow >= approachThreshold * 0.8 {
                lostGlowSec = 0.0
                if redGlow > peakGlow { peakGlow = redGlow }
            } else {
                lostGlowSec += clampedDt
                if lostGlowSec >= lostSecToResume {
                    peakGlow = 0.0
                    lostGlowSec = 0.0
                    phase = .search
                    angle = Self.normalizeAngle(angle + direction * searchStep)
                }
            }
        }

        let x = cos(angle) * stickMagnitude
        let y = sin(angle) * stickMagnitude
        let deg = Int(((angle * 180.0 / .pi).rounded()).truncatingRemainder(dividingBy: 360.0))
        return (x, y, phase, deg < 0 ? deg + 360 : deg)
    }

    private static func normalizeAngle(_ a: Double) -> Double {
        let twoPi = Double.pi * 2.0
        var v = a.truncatingRemainder(dividingBy: twoPi)
        if v < 0 { v += twoPi }
        return v
    }

    private static func shortestSignedAngleDiff(from a: Double, to b: Double) -> Double {
        var diff = (b - a).truncatingRemainder(dividingBy: Double.pi * 2.0)
        if diff > Double.pi { diff -= Double.pi * 2.0 }
        if diff < -Double.pi { diff += Double.pi * 2.0 }
        return diff
    }
}

/// Meta-Watchdog Anti-Rule-Loop Guard (`V3RuleLoopBreaker`):
/// Monitors a rolling 15s window of active FSM rule overrides. If ANY rule holds control for >= 12.0s continuously
/// OR >= 80% of the last 15.0s while scene progress stalls (`meanMotion < 2.8` or S1 state hasn't exited the trigger),
/// blacklists/mutes that rule for 18.0s and executes a 2.5s escape perturbation (`RULE_LOOP_BREAKER:<ruleName>`),
/// preventing any single heuristic rule from hijacking an episode!
public struct V3RuleLoopBreaker: Sendable {
    public struct Sample: Sendable {
        public let ts: TimeInterval
        public let rule: String
        public let motionEma: Double
        public let s1State: V3S1State
    }

    public static let monitoredRules: Set<String> = [
        "IN_WATER_SWIM",
        "MENU_ESCAPE",
        "MENU_NEEDS_VLM",
        "ENTER_CAR_TRIANGLE",
        "QTE_HOTWIRE_R",
        "QTE_KEY_CLONER",
        "QTE_LOCKPICK_L",
        "QTE_MASH_SQUARE",
        "STUCK_REVERSE",
        "STUCK_ONFOOT_UNSTUCK",
        "CUTSCENE_HOLD",
        "RISK_BRAKE_GATE",
        "DEPTH_BRAKE_GATE",
        "PULLOUT_CREEP_GUARD",
        "HUD_PROMPT_SQUARE",
        "CAMERA_SPIN_LOOP",
        "CAM_PITCH_TOPDOWN",
        "BAD_INPUT_STALL",
        "WALK_FORWARD_CAM_ALIGN",
        "STATIC_WALK_NUDGE",
        "DRIVE_LAUNCH_NUDGE"
    ]

    public let windowSec: Double = 15.0
    public let continuousLimitSec: Double = 12.0
    public let occupancyRatioLimit: Double = 0.80
    public let muteDurationSec: Double = 18.0
    public let escapeDurationSec: Double = 2.5

    private var samples: [Sample] = []
    private var continuousRule: String = ""
    private var continuousSinceTs: TimeInterval = 0
    private var continuousStartState: V3S1State = .unknown
    private var mutedRules: [String: TimeInterval] = [:]

    public private(set) var activeEscapeRule: String = ""
    public private(set) var escapeUntilTs: TimeInterval = 0
    public private(set) var escapeStartedTs: TimeInterval = 0
    public private(set) var escapeOpenSteerSign: Double = 1.0
    public private(set) var breakCount: Int = 0
    public private(set) var consecutiveBreakCount: Int = 0
    public private(set) var lastBrokenRule: String = ""
    private var lastBreakTs: TimeInterval = 0

    public init() {}

    public mutating func reset() {
        samples.removeAll(keepingCapacity: true)
        continuousRule = ""
        continuousSinceTs = 0
        continuousStartState = .unknown
        mutedRules.removeAll(keepingCapacity: true)
        activeEscapeRule = ""
        escapeUntilTs = 0
        escapeStartedTs = 0
        escapeOpenSteerSign = 1.0
        breakCount = 0
        consecutiveBreakCount = 0
        lastBrokenRule = ""
        lastBreakTs = 0
    }

    public mutating func acknowledgeVLMEscalation() {
        consecutiveBreakCount = 0
    }

    /// Normalize sub-phase FSM names into canonical monitored rule buckets so alternating sub-phases
    /// (e.g. `ENTER_CAR_HOLD_TRI` / `ENTER_CAR_RELEASE_TRI` or `MENU_ESCAPE` / `MENU_NEEDS_VLM`) cannot evade detection!
    public static func canonicalRule(_ fsmOverride: String) -> String? {
        switch fsmOverride {
        case "ENTER_CAR_TRIANGLE", "ENTER_CAR_HOLD_TRI", "ENTER_CAR_RELEASE_TRI", "ENTER_CAR_UNWEDGE", "ENTER_CAR_CLOSE_GAP":
            return "ENTER_CAR_TRIANGLE"
        case "MENU_ESCAPE", "MENU_NEEDS_VLM", "MENU_OBSERVE", "NO_MINIMAP_MENU_ESCAPE", "NO_MINIMAP_MENU_VLM":
            return "MENU_ESCAPE"
        default:
            return monitoredRules.contains(fsmOverride) ? fsmOverride : nil
        }
    }

    public mutating func pruneExpiredMutes(nowTs: TimeInterval) {
        mutedRules = mutedRules.filter { $0.value > nowTs }
    }

    public func isMuted(_ rule: String, nowTs: TimeInterval) -> Bool {
        let key = Self.canonicalRule(rule) ?? rule
        if let until = mutedRules[key], nowTs < until {
            return true
        }
        return false
    }

    public func activeMutedRemaining(nowTs: TimeInterval) -> [String: Double] {
        var out: [String: Double] = [:]
        for (k, until) in mutedRules where until > nowTs {
            out[k] = ((until - nowTs) * 10.0).rounded() / 10.0
        }
        return out
    }

    public func isEscapeActive(nowTs: TimeInterval) -> Bool {
        !activeEscapeRule.isEmpty && nowTs < escapeUntilTs
    }

    /// Record the chosen rule for this tick and check whether it has looped/stalled.
    /// Returns the rule name if a new loop-break was just triggered (or is currently in its 2.5s escape perturbation).
    public mutating func observeAndCheck(
        fsmOverride: String,
        motionEma: Double,
        s1State: V3S1State,
        openSteerSign: Double,
        nowTs: TimeInterval
    ) -> String? {
        pruneExpiredMutes(nowTs: nowTs)

        // If already executing a 2.5s escape perturbation, keep running it to completion!
        if isEscapeActive(nowTs: nowTs) {
            return activeEscapeRule
        } else if !activeEscapeRule.isEmpty {
            activeEscapeRule = ""
        }

        // Ignore NONE, HUMAN_TAKEOVER, S2_SAFE_STOP, LOW_CONF_CAUTION, etc.
        let canon = Self.canonicalRule(fsmOverride)
        samples.append(Sample(ts: nowTs, rule: canon ?? "OTHER", motionEma: motionEma, s1State: s1State))
        let cutoff = nowTs - windowSec
        if let firstKeep = samples.firstIndex(where: { $0.ts >= cutoff }), firstKeep > 0 {
            samples.removeFirst(firstKeep)
        }

        guard let rule = canon else {
            continuousRule = ""
            continuousSinceTs = 0
            return nil
        }

        if rule == continuousRule {
            // keep accumulating
        } else {
            continuousRule = rule
            continuousSinceTs = nowTs
            continuousStartState = s1State
        }

        let contSec = max(0.0, nowTs - continuousSinceTs)
        let windowSpan = samples.count >= 2 ? (samples.last!.ts - samples.first!.ts) : 0.0
        let ruleCount = samples.reduce(0) { $0 + ($1.rule == rule ? 1 : 0) }
        let occRatio = samples.isEmpty ? 0.0 : Double(ruleCount) / Double(samples.count)
        let meanMotion = samples.isEmpty ? motionEma : (samples.reduce(0.0) { $0 + $1.motionEma } / Double(samples.count))
        let stateUnchanged = (s1State == continuousStartState)

        let triggeredByContinuous = (contSec >= continuousLimitSec)
        let triggeredByOccupancy = (windowSpan >= continuousLimitSec && occRatio >= occupancyRatioLimit)
        let stalledProgress = (meanMotion < 2.8) || stateUnchanged

        if (triggeredByContinuous || triggeredByOccupancy) && stalledProgress {
            // Blacklist this rule for 18.0s and launch a 2.5s escape perturbation!
            mutedRules[rule] = nowTs + muteDurationSec
            activeEscapeRule = rule
            escapeStartedTs = nowTs
            escapeUntilTs = nowTs + escapeDurationSec
            escapeOpenSteerSign = (openSteerSign >= 0) ? 1.0 : -1.0
            breakCount += 1
            if lastBreakTs > 0 && (nowTs - lastBreakTs) <= 60.0 {
                consecutiveBreakCount += 1
            } else {
                consecutiveBreakCount = 1
            }
            lastBreakTs = nowTs
            lastBrokenRule = rule
            continuousRule = ""
            continuousSinceTs = 0
            samples.removeAll(keepingCapacity: true)
            return rule
        }
        return nil
    }
}

/// Complete S1 perception snapshot from `VisionV2_2_ConvNeXtFemto.mlmodelc` (288x512 RGB FP16 on M4 ANE).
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
    /// Pure-CPU 9-bin SemSeg road-minus-obstacle score (`y in [38%..78%]`, `x in [5%..95%]`, clamped to [0, 1]).
    public let corridorRoad9: [Double]
    /// Pure-CPU bottom-left minimap magenta/purple GPS route lookahead steer in [-1, +1] and confidence in [0, 1].
    public let minimapNavSteer: Double
    public let minimapGpsConf: Double
    /// Full bottom-left minimap player arrow heading + top-down GPS direction + heading-corrected turn snapshot.
    public let minimapNav: V3MinimapNavSnapshot
    /// Raw 64x36 center-crop per-frame luminance diff (useful for `rawFrameDiff > 35.0` crash-cam cut detection).
    public let rawFrameDiff: Double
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
        corridorRoad9: [Double] = Array(repeating: 0.5, count: 9),
        minimapNavSteer: Double = 0.0,
        minimapGpsConf: Double = 0.0,
        minimapNav: V3MinimapNavSnapshot = .empty,
        rawFrameDiff: Double = 0.0,
        roadCenterX: Double,
        hasRoad: Bool,
        roadFrac: Double,
        vehFrac: Double,
        lowerCenterVehFrac: Double,
        waterFrac: Double,
        bottomRightPromptBrightFrac: Double,
        navSteerAux: Double,
        hasGpsAux: Bool,
        visionStuckProb: Double,
        nearestVehicle: V3DetBox?,
        detections: [V3DetBox],
        motionEma: Double,
        isDuplicateFrame: Bool,
        visionMs: Double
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
        self.corridorRoad9 = corridorRoad9.count == 9 ? corridorRoad9 : Array(repeating: 0.5, count: 9)
        self.minimapNavSteer = minimapNavSteer.isFinite ? max(-1.0, min(1.0, minimapNavSteer)) : 0.0
        self.minimapGpsConf = minimapGpsConf.isFinite ? max(0.0, min(1.0, minimapGpsConf)) : 0.0
        self.minimapNav = minimapNav
        self.rawFrameDiff = rawFrameDiff
        self.roadCenterX = roadCenterX
        self.hasRoad = hasRoad
        self.roadFrac = roadFrac
        self.vehFrac = vehFrac
        self.lowerCenterVehFrac = lowerCenterVehFrac
        self.waterFrac = waterFrac
        self.bottomRightPromptBrightFrac = bottomRightPromptBrightFrac
        self.navSteerAux = navSteerAux
        self.hasGpsAux = hasGpsAux
        self.visionStuckProb = visionStuckProb
        self.nearestVehicle = nearestVehicle
        self.detections = detections
        self.motionEma = motionEma
        self.isDuplicateFrame = isDuplicateFrame
        self.visionMs = visionMs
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
        flowMagMean: Double = 0.0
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
    public let needsVLMMenuAssist: Bool
    public let humanTakeover: Bool
    public let totalAneMs: Double
    public let rewardProxy: Double
    public let explanationZh: String
    public let timestampSec: Double
    public let v3: V3TelemetrySnapshot
    public let ruleAudit: V3RuleAuditSnapshot
    public let modelVersion: String

    /// Convenience forwarding accessors for V3.3 exogenous physics telemetry (`s0`).
    public var egoSpeed: Double { s0.egoSpeed }
    public var closingRateC: Double { s0.closingRateC }
    public var depthCue6: [Double] { s0.depthCue6 }
    public var flowMagMean: Double { s0.flowMagMean }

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
        needsVLMMenuAssist: Bool,
        humanTakeover: Bool,
        totalAneMs: Double,
        rewardProxy: Double,
        explanationZh: String,
        timestampSec: Double,
        v3: V3TelemetrySnapshot = .empty,
        ruleAudit: V3RuleAuditSnapshot = .mlOnly,
        modelVersion: String = ""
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
        self.needsVLMMenuAssist = needsVLMMenuAssist
        self.humanTakeover = humanTakeover
        self.totalAneMs = totalAneMs
        self.rewardProxy = rewardProxy
        self.explanationZh = explanationZh
        self.timestampSec = timestampSec
        self.v3 = v3
        self.ruleAudit = ruleAudit
        self.modelVersion = modelVersion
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
    /// Strictly software renderer so zero Metal GPU command buffers compete with MLX VLM!
    private let ciContext = CIContext(options: [.useSoftwareRenderer: true])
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
        if output.lowConfCaution {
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

/// Resolved CoreML model bundle selected by priority: V3.3 -> V3.1 -> V3.0 -> V2.2.
public struct V3ResolvedModelBundle: Equatable, Sendable {
    public let modelVersion: String
    public let tier: String
    public let isV3Architecture: Bool
    public let visionURL: URL
    public let worldModelURL: URL
    public let intentBankURL: URL

    public init(
        modelVersion: String,
        tier: String,
        isV3Architecture: Bool,
        visionURL: URL,
        worldModelURL: URL,
        intentBankURL: URL
    ) {
        self.modelVersion = modelVersion
        self.tier = tier
        self.isV3Architecture = isV3Architecture
        self.visionURL = visionURL
        self.worldModelURL = worldModelURL
        self.intentBankURL = intentBankURL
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
    private var isV3ModelLoadedFlag: Bool = false
    private var loadedModelVersionTag: String = "V2.2-Final"
    private var wmExpectsDepthCueFlag: Bool = false
    private var wmDepthCueDataType: MLMultiArrayDataType = .float16
    private var intentBank: [String: [Float16]] = [:]
    private var isLoadingFlag: Bool = false
    private var loadErrorMsg: String? = nil
    private var loadedProjectDir: String = ""
    /// Strictly `.cpuAndNeuralEngine` by default so 100% of Apple M4 Metal GPU stays reserved for MLX VLM!
    private var computeUnitsConfig: MLComputeUnits = .cpuAndNeuralEngine

    public let planner = V3S2IntentPlanner()
    public let recorder = V3RolloutRecorder()

    // Zero-Metal-GPU image conversion & pixel-motion scratch buffers (vImage fast path + CPU CIContext fallback)
    private let ciContext = CIContext(options: [.useSoftwareRenderer: true])
    private let colorSpace = CGColorSpaceCreateDeviceRGB()
    private var bgraScratch = [UInt8](repeating: 0, count: 512 * 288 * 4)
    private var prevCenterGray = [Float](repeating: 0, count: 64 * 36)
    private var hasPrevGray: Bool = false
    private var prevMotionTs: TimeInterval = 0.0
    private var motionEma: Double = 0.0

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
    private var lastExecAct16 = [Float](repeating: 0.0, count: 16)
    private var pendingZPreds: [PendingLatentPred] = []
    private var lastPredictTs: TimeInterval = 0
    private var lastOutput: V3PipelineOutput = .empty

    // Throttled CPU-only live preview images (0% Metal GPU, updated every 3rd inference tick ~10Hz)
    private var depthPreviewImage: CGImage? = nil
    private var semSegPreviewImage: CGImage? = nil
    private var previewTickCounter: Int = 0

    // Hybrid FSM Arbiter state & over-damped control filter
    private var riskStreak: Int = 0
    private var menuEnteredTs: TimeInterval = 0
    private var stuckLowMotionSec: Double = 0
    private var reverseUntilTs: TimeInterval = 0
    private var reverseSteerSign: Double = 1.0
    // Marathon-verified deterministic QTE / Key-Cloner / Hotwire / Door-Hold state
    private var rightStickQTE = V3CircularStickQTE(searchRadPerSec: 1.75, fineRadPerSec: 0.33, stickMagnitude: 0.96)
    private var leftStickQTE = V3CircularStickQTE(searchRadPerSec: 1.75, fineRadPerSec: 0.33, stickMagnitude: 0.96)
    private var keyClonerQTE = V3CircularStickQTE(searchRadPerSec: 1.80, fineRadPerSec: 0.33, stickMagnitude: 0.85)
    private var keyClonerActiveLastTick: Bool = false
    private var keyClonerCooldownUntilTs: TimeInterval = 0.0
    private var hotwireActiveLastTick: Bool = false
    private var hotwireCameraLiftUntilTs: TimeInterval = 0.0
    private var seatSlideUntilTs: TimeInterval = 0.0
    private var seatSlideCooldownUntilTs: TimeInterval = 0.0
    private var unignitedLowMotionSec: Double = 0.0
    private var hotwireUntilTs: TimeInterval = 0.0
    private var hotwireCooldownUntilTs: TimeInterval = 0.0
    private var vehicleEngineConfirmedRunning: Bool = false
    private var lastMinimapVisibleFlag: Bool = true
    private var mashSquareTickToggle: Bool = false
    private var doorHoldElapsedSec: Double = 0.0
    private var doorHoldSawPrompt: Bool = false
    private var doorTriCompletedTs: TimeInterval = 0.0
    private var doorHoldCycleCount: Int = 0
    private var doorUnwedgeUntilTs: TimeInterval = 0.0
    private var doorUnwedgeSign: Double = 1.0
    /// Single Chain-of-Thought purity switches (exposed via GET /api/v3/status & POST /api/v3/config)
    private var vlmAssistEnabledFlag: Bool = true
    private var vlmMapAndSellOnlyFlag: Bool = true
    /// K1–K5 runtime hard-invariant watchdog (§6.1)
    private var watchdogK1K5 = V3RuntimeWatchdogK1K5()
    // Car transition window state fed into modular `V3RuleEngine`
    private var carTransitionTriBlockUntilTs: TimeInterval = 0.0
    private var prevIsInVehicleForShield: Bool = false
    private var lastInVehicleTs: TimeInterval = 0.0
    private var lastPerceptionRuleFired: [String] = []
    private var lastPerceptionRuleShadowed: [String] = []
    /// Pluggable, hot-switchable 3-stage rule stack (`active` / `shadow` / `off`) with graduation stats.
    public let ruleEngine = V3RuleEngine()
    // Bottom-right contextual HUD prompt (`駛離 (□)` etc.) dwell/press/cooldown timers
    private var hudPromptDwellSec: Double = 0.0
    private var hudPromptPressUntilTs: TimeInterval = 0.0
    private var hudPromptCooldownUntilTs: TimeInterval = 0.0
    private var ruleLoopBreaker = V3RuleLoopBreaker()
    private var latentWatchdog = V3LatentWatchdog()
    private var cameraPoseGuard = V3CameraPoseGuard()
    private var objectMemoryPool = V3ObjectMemoryPool32()
    private var pausePlanSteps: [V3PausePlanStep] = []
    private var invertCameraPitchYFlag: Bool = false
    private var lastVLMAssistRequestTs: TimeInterval = 0
    private var vlmAssistTriggerCount: Int = 0
    private var lastMapMarkRequestTs: TimeInterval = 0
    private var sprayShopMarkedUntilTs: TimeInterval = 0
    private var bailUnsellableUntilTs: TimeInterval = 0
    private var lastFilterTs: TimeInterval = 0
    private var smoothedLx: Double = 0.0
    private var smoothedLy: Double = 0.0
    private var smoothedRx: Double = 0.0
    private var smoothedRy: Double = 0.0
    private var smoothedR2: Double = 0.0
    private var smoothedL2: Double = 0.0

    public init() {}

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

    public var modelVersionTag: String {
        lock.withLock { loadedModelVersionTag }
    }

    public var wmExpectsDepthCue: Bool {
        lock.withLock { wmExpectsDepthCueFlag }
    }

    public var statusSummary: String {
        lock.withLock {
            if visionModel != nil && worldModel != nil {
                return "ready [\(loadedModelVersionTag)] (\(intentBank.count) intents)"
            }
            if isLoadingFlag { return "loading V3 CoreML..." }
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
        let shouldStart: Bool = lock.withLock {
            if (visionModel != nil && worldModel != nil && loadedProjectDir == projectDir) || isLoadingFlag {
                return false
            }
            isLoadingFlag = true
            loadErrorMsg = nil
            loadedProjectDir = projectDir
            return true
        }
        guard shouldStart else { return }

        DispatchQueue.global(qos: .userInitiated).async { [weak self] in
            guard let self else { return }
            do {
                try self.loadModelsInternal(projectDir: projectDir)
            } catch {
                self.lock.withLock {
                    self.isLoadingFlag = false
                    self.loadErrorMsg = error.localizedDescription
                }
                print("[WorldModelV3Pipeline] ❌ Failed to load V3 CoreML models: \(error.localizedDescription)")
            }
        }
    }

    /// Synchronous loader for tests or CLI smoke verification.
    public func loadSyncIfNeeded(projectDir: String) throws {
        let already = lock.withLock { visionModel != nil && worldModel != nil && loadedProjectDir == projectDir }
        if already { return }
        lock.withLock {
            isLoadingFlag = true
            loadErrorMsg = nil
            loadedProjectDir = projectDir
        }
        do {
            try loadModelsInternal(projectDir: projectDir)
        } catch {
            lock.withLock {
                isLoadingFlag = false
                loadErrorMsg = error.localizedDescription
            }
            throw error
        }
    }

    /// Resolves CoreML model directory & filenames by priority:
    /// 1. V3.3 (`world_model/v33_trained/coreml_v33/`): `VisionV31_ConvNeXtFemto.mlmodelc` + `WorldModelV33_FlowWarp_PhysRisk.mlmodelc`
    /// 2. V3.1 (`world_model/v31_trained/coreml_v31/`): `VisionV31_ConvNeXtFemto.mlmodelc` + V3.1/V3 WM `.mlmodelc`
    /// 3. V3.0 (`world_model/v3_trained/coreml_v3/`): `VisionV3_ConvNeXtFemto.mlmodelc` + `WorldModelV3_EgoMemory_RoPE.mlmodelc`
    /// 4. V2.2 legacy (`world_model/v2_1_trained/coreml_v2_2/`): `VisionV2_2_ConvNeXtFemto.mlmodelc` + `WorldModelV2_2_CalibratedConf.mlmodelc`
    public static func resolveModelBundle(projectDir: String) -> V3ResolvedModelBundle {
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

        let v33Base = preferredBase("v33_trained/coreml_v33")
        let v31Base = preferredBase("v31_trained/coreml_v31")
        let v30Base = preferredBase("v3_trained/coreml_v3")
        let v22Base = preferredBase("v2_1_trained/coreml_v2_2")

        // Priority 1: V3.3 Flow-Warp + 11D Exogenous PhysRisk
        let v33Vis = v33Base.appendingPathComponent("VisionV31_ConvNeXtFemto.mlmodelc", isDirectory: true)
        let v33Wm = v33Base.appendingPathComponent("WorldModelV33_FlowWarp_PhysRisk.mlmodelc", isDirectory: true)
        if fm.fileExists(atPath: v33Vis.path) && fm.fileExists(atPath: v33Wm.path) {
            return V3ResolvedModelBundle(
                modelVersion: "V3.3-FlowWarp-PhysRisk",
                tier: "v3.3",
                isV3Architecture: true,
                visionURL: v33Vis,
                worldModelURL: v33Wm,
                intentBankURL: resolveIntentBank(in: [v33Base, v31Base, v30Base, v22Base])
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
                    intentBankURL: resolveIntentBank(in: [v31Base, v30Base, v22Base])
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
                intentBankURL: resolveIntentBank(in: [v30Base, v22Base])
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
            intentBankURL: resolveIntentBank(in: [v22Base])
        )
    }

    private func loadModelsInternal(projectDir: String) throws {
        let resolved = Self.resolveModelBundle(projectDir: projectDir)

        let cfg = MLModelConfiguration()
        let selectedUnits = lock.withLock { computeUnitsConfig }
        cfg.computeUnits = selectedUnits

        let vis = try MLModel(contentsOf: resolved.visionURL, configuration: cfg)
        let wm = try MLModel(contentsOf: resolved.worldModelURL, configuration: cfg)
        let depthCueDesc = wm.modelDescription.inputDescriptionsByName["depth_cue"]
        let expectsDepthCue = (depthCueDesc != nil)
        let depthCueType = depthCueDesc?.multiArrayConstraint?.dataType ?? .float16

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

        lock.withLock {
            self.visionModel = vis
            self.worldModel = wm
            self.isV3ModelLoadedFlag = resolved.isV3Architecture
            self.loadedModelVersionTag = resolved.modelVersion
            self.wmExpectsDepthCueFlag = expectsDepthCue
            self.wmDepthCueDataType = depthCueType
            self.cachedDepthCueArr = nil
            self.intentBank = parsedBank
            self.isLoadingFlag = false
            self.loadErrorMsg = nil
        }
        print("[WorldModelV3Pipeline] ✅ Loaded \(resolved.modelVersion) (\(resolved.visionURL.lastPathComponent) + \(resolved.worldModelURL.lastPathComponent), \(computeUnitsLabel), 0% GPU, depth_cue=\(expectsDepthCue), \(parsedBank.count) intents)")
    }

    public func setGoal(_ goalText: String) {
        planner.setGoal(goalText)
    }

    public func resetSession(preserveIntentStage: Bool = false) {
        planner.reset(preserveStage: preserveIntentStage)
        lock.withLock {
            ring.removeAll(keepingCapacity: true)
            lastExecAct16 = [Float](repeating: 0.0, count: 16)
            pendingZPreds.removeAll(keepingCapacity: true)
            prevDepthCueU3 = nil
            prevDepthCueTs = 0.0
            hasPrevGray = false
            prevMotionTs = 0.0
            motionEma = 0.0
            lastProcessedFrameKey = 0
            hasProcessedFrameKey = false
            inferTimestamps.removeAll(keepingCapacity: true)
            stateProbsEma = [Double](repeating: 0.0, count: 13)
            hasStateEma = false
            currentS1State = .unknown
            candidateS1State = nil
            candidateS1Streak = 0
            waterSustainedFrames = 0
            riskStreak = 0
            menuEnteredTs = 0
            stuckLowMotionSec = 0
            reverseUntilTs = 0
            rightStickQTE.reset()
            leftStickQTE.reset()
            keyClonerQTE.reset()
            keyClonerActiveLastTick = false
            keyClonerCooldownUntilTs = 0
            hotwireActiveLastTick = false
            hotwireCameraLiftUntilTs = 0
            seatSlideUntilTs = 0
            seatSlideCooldownUntilTs = 0
            unignitedLowMotionSec = 0
            hotwireUntilTs = 0
            hotwireCooldownUntilTs = 0
            vehicleEngineConfirmedRunning = false
            lastMinimapVisibleFlag = true
            mashSquareTickToggle = false
            doorHoldElapsedSec = 0
            doorHoldSawPrompt = false
            doorTriCompletedTs = 0
            doorHoldCycleCount = 0
            doorUnwedgeUntilTs = 0
            doorUnwedgeSign = 1.0
            carTransitionTriBlockUntilTs = 0
            prevIsInVehicleForShield = false
            lastInVehicleTs = 0
            lastPerceptionRuleFired = []
            lastPerceptionRuleShadowed = []
            ruleEngine.resetSession()
            hudPromptDwellSec = 0
            hudPromptPressUntilTs = 0
            hudPromptCooldownUntilTs = 0
            ruleLoopBreaker.reset()
            latentWatchdog.reset()
            cameraPoseGuard.reset()
            objectMemoryPool.reset()
            watchdogK1K5.reset()
            lastVLMAssistRequestTs = 0
            vlmAssistTriggerCount = 0
            if !preserveIntentStage {
                lastMapMarkRequestTs = 0
            }
            bailUnsellableUntilTs = 0
            lastFilterTs = 0
            smoothedLx = 0
            smoothedLy = 0
            smoothedRx = 0
            smoothedRy = 0
            smoothedR2 = 0
            smoothedL2 = 0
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

    public var ruleLoopBreakerCount: Int {
        lock.withLock { ruleLoopBreaker.breakCount }
    }

    public var lastBrokenRule: String {
        lock.withLock { ruleLoopBreaker.lastBrokenRule }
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
        invertCameraPitchY: Bool? = nil
    ) {
        lock.withLock {
            if let v = vlmAssistEnabled { vlmAssistEnabledFlag = v }
            if let v = vlmMapAndSellOnly { vlmMapAndSellOnlyFlag = v }
            if let v = invertCameraPitchY { invertCameraPitchYFlag = v }
        }
        if let v = intentStageLockEnabled {
            planner.intentStageLockEnabled = v
        }
    }

    public func configDictionary() -> [String: Any] {
        let (vlmEn, mapSellOnly, invPitch) = lock.withLock {
            (vlmAssistEnabledFlag, vlmMapAndSellOnlyFlag, invertCameraPitchYFlag)
        }
        return [
            "vlmAssistEnabled": vlmEn,
            "vlmMapAndSellOnly": mapSellOnly,
            "intentStageLockEnabled": planner.intentStageLockEnabled,
            "invertCameraPitchY": invPitch
        ]
    }

    public var latestWatchdogK1K5: V3RuntimeWatchdogK1K5.Snapshot {
        lock.withLock { watchdogK1K5.latest }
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

            let consecBreaks = vlmMapAndSellOnlyFlag ? 0 : ruleLoopBreaker.consecutiveBreakCount
            let latentBadLoop = vlmMapAndSellOnlyFlag ? false : lastOutput.v3.badLoop
            guard menuNeed || frozenStall || consecBreaks >= 2 || latentBadLoop else { return nil }

            let broken = frozenStall ? "FROZEN_STALL_CHECK_MENU" : (latentBadLoop ? "LATENT_CYCLE_LOOP" : ruleLoopBreaker.lastBrokenRule)
            if !menuNeed && !frozenStall {
                ruleLoopBreaker.acknowledgeVLMEscalation()
            }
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
            bailUnsellableUntilTs = nowTs + 1.4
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
        let nowTs = Date().timeIntervalSinceReferenceDate
        let (lbInfo, cfgTuple, wdK1K5): ((Int, Int, String, [String: Double], Bool, Int), (Bool, Bool, Bool), V3RuntimeWatchdogK1K5.Snapshot) = lock.withLock {
            (
                (
                    ruleLoopBreaker.breakCount,
                    ruleLoopBreaker.consecutiveBreakCount,
                    ruleLoopBreaker.lastBrokenRule,
                    ruleLoopBreaker.activeMutedRemaining(nowTs: nowTs),
                    ruleLoopBreaker.isEscapeActive(nowTs: nowTs),
                    vlmAssistTriggerCount
                ),
                (vlmAssistEnabledFlag, vlmMapAndSellOnlyFlag, invertCameraPitchYFlag),
                watchdogK1K5.latest
            )
        }
        let stageAudit = planner.stageAuditSnapshot()
        let stageLockOn = planner.intentStageLockEnabled
        var dict: [String: Any] = [
            "ready": isLoaded,
            "isLoading": isLoading,
            "modelVersion": modelVersionTag,
            "isV3": isV3ModelLoaded,
            "status": statusSummary,
            "computeUnits": computeUnitsLabel,
            "vlmAssistEnabled": cfgTuple.0,
            "vlmMapAndSellOnly": cfgTuple.1,
            "intentStageLockEnabled": stageLockOn,
            "config": [
                "vlmAssistEnabled": cfgTuple.0,
                "vlmMapAndSellOnly": cfgTuple.1,
                "intentStageLockEnabled": stageLockOn,
                "invertCameraPitchY": cfgTuple.2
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
            "corridorRoad9": out.s1.corridorRoad9.map { $0.isFinite ? ($0 * 1000.0).rounded() / 1000.0 : 0.5 },
            "minimapNavSteer": out.s1.minimapNavSteer.isFinite ? (out.s1.minimapNavSteer * 1000.0).rounded() / 1000.0 : 0.0,
            "minimapGpsConf": out.s1.minimapGpsConf.isFinite ? (out.s1.minimapGpsConf * 1000.0).rounded() / 1000.0 : 0.0,
            "gpsDetected": out.s1.hasGpsAux || out.s1.minimapGpsConf >= 0.35,
            "navSteerAux": out.s1.navSteerAux.isFinite ? (out.s1.navSteerAux * 1000.0).rounded() / 1000.0 : 0.0,
            "rawFrameDiff": out.s1.rawFrameDiff,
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
            "stuckProb": out.s0.stuckProb.isFinite ? out.s0.stuckProb : 0.0,
            "actConf": out.s0.actConf.isFinite ? out.s0.actConf : 0.0,
            "rawActConf": out.s0.rawActConf.isFinite ? out.s0.rawActConf : 0.0,
            "oodConf": out.s0.oodConf.isFinite ? out.s0.oodConf : 1.0,
            "latentRmse": out.s0.latentRmse.isFinite ? out.s0.latentRmse : 0.0,
            "aneMs": out.totalAneMs.isFinite ? out.totalAneMs : 0.0,
            "visionMs": out.s1.visionMs.isFinite ? out.s1.visionMs : 0.0,
            "wmMs": out.s0.wmMs.isFinite ? out.s0.wmMs : 0.0,
            "liveInferenceFPS": liveInferenceFPS,
            "fsmOverride": out.fsmOverride,
            "safetyBrakeActive": out.safetyBrakeActive,
            "lowConfCaution": out.lowConfCaution,
            "needsVLMMenuAssist": out.needsVLMMenuAssist,
            "humanTakeover": out.humanTakeover,
            "rewardProxy": out.rewardProxy,
            "explanationZh": out.explanationZh,
            "ruleLoopBreakerCount": lbInfo.0,
            "consecutiveBreakCount": lbInfo.1,
            "lastBrokenRule": lbInfo.2,
            "mutedRules": lbInfo.3,
            "vlmAssistTriggerCount": lbInfo.5,
            "ruleLoopBreaker": [
                "enabled": true,
                "active": lbInfo.4,
                "count": lbInfo.0,
                "consecutiveCount": lbInfo.1,
                "lastBrokenRule": lbInfo.2,
                "mutedRules": lbInfo.3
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
                "wmExpectsDepthCue": wmExpectsDepthCue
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
        if let last = lastRolloutSummary {
            dict["lastRunPath"] = last.folderPath
            dict["lastVideoPath"] = last.videoPath
            dict["lastJsonlPath"] = last.jsonlPath
            dict["lastFrameCount"] = last.frameCount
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
        frameId: UInt64? = nil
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

        // 1. Preprocess CVPixelBuffer -> 288x512 RGB FP16 [1,3,288,512] + dt-normalized Motion EMA + Bottom-Right HUD Prompt Frac + Raw Frame Diff
        guard let (imgArray, isDup, curMotionEma, brPromptFrac, rawFrameDiffNow) = buildVisionInput(pixelBuffer: pixelBuffer, nowTs: nowTs) else {
            return .empty
        }

        // 2. Run S1 VisionV2_2_ConvNeXtFemto on M4 ANE
        let tVis0 = CFAbsoluteTimeGetCurrent()
        guard let visIn = try? MLDictionaryFeatureProvider(dictionary: ["image": MLFeatureValue(multiArray: imgArray)]),
              let visOut = try? vis.prediction(from: visIn),
              let zArr = visOut.featureValue(for: "z_wm")?.multiArrayValue else {
            return .empty
        }
        let visionMs = (CFAbsoluteTimeGetCurrent() - tVis0) * 1000.0
        let zVec = Self.readFloat16Array3D(zArr, d0: Self.zCh, d1: Self.zH, d2: Self.zW)
        guard zVec.count == Self.zCount else { return .empty }

        let prePlanSnap = planner.snapshot()
        let isDrivingGoalHint = (
            prePlanSnap.presetKey == "drive_cruise"
            || prePlanSnap.activeNode.id == "drive_cruise"
            || prePlanSnap.activeNode.id == "drive_to_paynspray"
            || prePlanSnap.activeNode.id == "explore_next"
            || prePlanSnap.activeNode.intentBankKey.hasPrefix("drive_")
            || prePlanSnap.activeNode.intentBankKey.hasPrefix("cruise_")
        )

        let minimapNav = Self.scanMinimapNavigation(pixelBuffer)
        let minimapNavSteer = minimapNav.gpsRouteDetected ? minimapNav.correctedNavSteer : 0.0
        let minimapGpsConf = minimapNav.gpsConf

        let s1 = parseS1Perception(
            visOut: visOut,
            motionEma: curMotionEma,
            rawFrameDiff: rawFrameDiffNow,
            isDup: isDup,
            visionMs: visionMs,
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

        // 3b. Pure-CPU (<0.12ms, 0% GPU) Items 2, 3, 4 + 7-Sector Road/Depth Driving Corridor Scan!
        let depthArrNow = visOut.featureValue(for: "depth")?.multiArrayValue
        let semArrNow = visOut.featureValue(for: "sem_logits")?.multiArrayValue
        let drivingCorridor = Self.computeDrivingCorridor(depthArr: depthArrNow, semArr: semArrNow)
        let camGeom = V3CameraPoseGuard.analyzeGeometry(depthArr: depthArrNow, semArr: semArrNow)
        let (v3Snap, pitchLiftRY, camSpinRateNow, s2TargetClsNow): (V3TelemetrySnapshot, Double, Double, Int?) = lock.withLock {
            let dtReal = lastPredictTs > 0 ? max(0.004, min(0.50, nowTs - lastPredictTs)) : 0.016
            let prevLx = Double(lastExecAct16[0])
            let prevLy = Double(lastExecAct16[1])
            let prevRx = Double(lastExecAct16[2])
            let prevR2 = Double(lastExecAct16[4])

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
            depthCue6: depthCue6
        )
        guard let wmInputs,
              let wmProv = try? MLDictionaryFeatureProvider(dictionary: wmInputs),
              let wmOut = try? wm.prediction(from: wmProv) else {
            return .empty
        }
        let wmMs = (CFAbsoluteTimeGetCurrent() - tWm0) * 1000.0

        let s0 = parseS0Output(
            wmOut: wmOut,
            oodConf: oodConf,
            latentRmse: latentRmse,
            intentBankKey: intentBankKey,
            validFrames: validFrames,
            wmMs: wmMs,
            camPose: visionCamPose3,
            depthCue6: depthCue6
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

        // 6. Hybrid Rule-Based FSM Arbiter & Over-Damped DualSense Shaping
        let totalAneMs = (CFAbsoluteTimeGetCurrent() - tStart) * 1000.0
        let output = arbitrateFSM(
            s2: s2,
            s1: s1,
            s0: s0,
            navHint: effectiveNavHint,
            v3: v3Snap,
            corridor: drivingCorridor,
            pitchLiftRY: pitchLiftRY,
            nowTs: nowTs,
            humanTakeover: humanTakeover,
            totalAneMs: totalAneMs,
            ruleHints: ruleHints
        )

        // Commit strictly causal executed action `a[t]` + frameKey + rolling FPS meter
        let execAct16 = Self.packAct16(
            lx: output.lx, ly: output.ly, rx: output.rx, ry: output.ry,
            r2: output.r2, l2: output.l2, buttons: output.buttons
        )
        lock.withLock {
            lastExecAct16 = execAct16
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
                isInVehicle: (s1.state == .inVehicle),
                engineConfirmedRunning: vehicleEngineConfirmedRunning,
                activeNodeId: s2.activeNode.id,
                fsmOverride: output.fsmOverride,
                humanTakeover: humanTakeover
            )
            inferTimestamps.append(nowTs)
            let cutoff = nowTs - 1.0
            if let firstKeep = inferTimestamps.firstIndex(where: { $0 >= cutoff }), firstKeep > 0 {
                inferTimestamps.removeFirst(firstKeep)
            }
        }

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
        frameId: UInt64? = nil
    ) -> V3PipelineOutput {
        // Update causal action history immediately with human's true control
        let humanAct16 = Self.packAct16(lx: lx, ly: ly, rx: rx, ry: ry, r2: r2, l2: l2, buttons: buttons)
        let frameKey = frameId ?? UInt64(bitPattern: Int64(ObjectIdentifier(pixelBuffer).hashValue))
        let prev = lock.withLock { () -> V3PipelineOutput in
            lastExecAct16 = humanAct16
            return lastOutput
        }

        // Run shadow perception on every NEW H.264 frame (keeps 0.5s ring & S1 fresh!)
        let shadow: V3PipelineOutput
        if isLoaded {
            let needsTick = lock.withLock { !hasProcessedFrameKey || frameKey != lastProcessedFrameKey }
            if needsTick {
                shadow = stepShadowPerceptionOnly(pixelBuffer: pixelBuffer, nowTs: nowTs, projectDir: projectDir, frameKey: frameKey)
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

        lock.withLock {
            lastExecAct16 = humanAct16
            lastOutput = out
        }

        if recorder.isRecording {
            recorder.appendIfDue(pixelBuffer: pixelBuffer, output: out, nowTs: nowTs)
        }
        return out
    }

    // MARK: - Internal Shadow Tick During Human Takeover

    private func stepShadowPerceptionOnly(pixelBuffer: CVPixelBuffer, nowTs: TimeInterval, projectDir: String, frameKey: UInt64) -> V3PipelineOutput {
        let models: (MLModel?, MLModel?) = lock.withLock { (visionModel, worldModel) }
        guard let vis = models.0, let wm = models.1 else { return latestOutput }
        let t0 = CFAbsoluteTimeGetCurrent()
        guard let (imgArray, isDup, curMotion, brPromptFrac, rawDiffShadow) = buildVisionInput(pixelBuffer: pixelBuffer, nowTs: nowTs),
              let visIn = try? MLDictionaryFeatureProvider(dictionary: ["image": MLFeatureValue(multiArray: imgArray)]),
              let visOut = try? vis.prediction(from: visIn),
              let zArr = visOut.featureValue(for: "z_wm")?.multiArrayValue else {
            return latestOutput
        }
        let visionMs = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0
        let zVec = Self.readFloat16Array3D(zArr, d0: Self.zCh, d1: Self.zH, d2: Self.zW)
        guard zVec.count == Self.zCount else { return latestOutput }

        let shadowMinimapNav = Self.scanMinimapNavigation(pixelBuffer)
        let shadowMinimapSteer = shadowMinimapNav.gpsRouteDetected ? shadowMinimapNav.correctedNavSteer : 0.0
        let shadowMinimapConf = shadowMinimapNav.gpsConf
        let s1 = parseS1Perception(
            visOut: visOut,
            motionEma: curMotion,
            rawFrameDiff: rawDiffShadow,
            isDup: isDup,
            visionMs: visionMs,
            bottomRightPromptBrightFrac: brPromptFrac,
            minimapNavSteer: shadowMinimapSteer,
            minimapGpsConf: shadowMinimapConf,
            minimapNav: shadowMinimapNav,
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
        lock.withLock {
            let dtReal = lastPredictTs > 0 ? max(0.004, min(0.50, nowTs - lastPredictTs)) : 0.016
            let prevRx = Double(lastExecAct16[2])
            objectMemoryPool.stepYawAndExpire(rxNorm: prevRx, dtSec: dtReal, nowTs: nowTs)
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
            depthCue6: shadowDepthCue6
        )
        var s0 = V3S0PolicyOutput.empty
        if let wmIn,
           let wmProv = try? MLDictionaryFeatureProvider(dictionary: wmIn),
           let wmOut = try? wm.prediction(from: wmProv) {
            let wmMs = (CFAbsoluteTimeGetCurrent() - tWm) * 1000.0
            s0 = parseS0Output(
                wmOut: wmOut,
                oodConf: ood,
                latentRmse: rmse,
                intentBankKey: intentKey,
                validFrames: validFrames,
                wmMs: wmMs,
                camPose: shadowCamPose3,
                depthCue6: shadowDepthCue6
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
        let totalMs = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0
        lock.withLock {
            lastPredictTs = nowTs
            lastProcessedFrameKey = frameKey
            hasProcessedFrameKey = true
            inferTimestamps.append(nowTs)
            let cutoff = nowTs - 1.0
            if let firstKeep = inferTimestamps.firstIndex(where: { $0 >= cutoff }), firstKeep > 0 {
                inferTimestamps.removeFirst(firstKeep)
            }
        }
        return V3PipelineOutput(
            valid: true, lx: 0, ly: 0, rx: 0, ry: 0, r2: 0, l2: 0, buttons: 0, activeKeys: [],
            s2: s2, s1: s1, s0: s0, fsmOverride: "HUMAN_TAKEOVER",
            safetyBrakeActive: false, lowConfCaution: (s0.actConf < 0.78 || s0.oodConf < 0.55),
            needsVLMMenuAssist: false, humanTakeover: true, totalAneMs: totalMs,
            rewardProxy: 0.0, explanationZh: "shadow", timestampSec: nowTs,
            modelVersion: modelVersionTag
        )
    }

    // MARK: - Preprocessing (CVPixelBuffer -> [1, 3, 288, 512] FP16 RGB in [0, 1])

    private func buildVisionInput(pixelBuffer: CVPixelBuffer, nowTs: TimeInterval) -> (MLMultiArray, Bool, Double, Double, Double)? {
        let srcW = CVPixelBufferGetWidth(pixelBuffer)
        let srcH = CVPixelBufferGetHeight(pixelBuffer)
        guard srcW > 1, srcH > 1 else { return nil }
        let pixFmt = CVPixelBufferGetPixelFormatType(pixelBuffer)

        return lock.withLock {
            // Fast 0%-Metal-GPU CPU resize: Accelerate vImageScale_ARGB8888 for BGRA, software CIContext fallback for YUV/NV12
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
            return (arr, isDup, motionEma, brPromptFrac, meanDiff)
        }
    }

    // MARK: - S1 Perception Parser (GameState13 + QTE4 + 3-Zone Depth + Upper-Hood Depth + SemSeg RoadCX + Det)

    private func parseS1Perception(
        visOut: MLFeatureProvider,
        motionEma: Double,
        rawFrameDiff: Double = 0.0,
        isDup: Bool,
        visionMs: Double,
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

        let excludeEgoProtagonist = !egoVehCenteredBottom
            && semStats.lowerCenterVehFrac < 0.12
            && (rawProbs[4] >= 0.35 || rawProbs[4] >= rawProbs[3])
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
        let corridorRoad9 = Self.computeCorridorRoad9(semArr)

        let (emaProbs, judgedState): ([Double], V3S1State) = lock.withLock {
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

            // Evaluate Stage 1 modular Perception Fix rules (open-top UTV, night top-down car, causal R2 latch)
            let percInput = V3PerceptionRuleInput(
                probs: stateProbsEma,
                roadFrac: semStats.roadFrac,
                vehFrac: semStats.vehFrac,
                lowerCenterVehFrac: semStats.lowerCenterVehFrac,
                nearestVehArea: nearestVehArea,
                depthClearanceCenter: clearC,
                wasInVehicle: (currentS1State == .inVehicle),
                isDrivingGoalHint: isDrivingGoalHint,
                egoVehCenteredBottom: egoVehCenteredBottom,
                gpsDetected: ruleHints.gpsDetected,
                minimapVisible: ruleHints.minimapVisible,
                motionEma: motionEma,
                nowTs: nowTs
            )
            let percEval = ruleEngine.evaluateInVehiclePerception(input: percInput)
            lastPerceptionRuleFired = percEval.firedIds
            lastPerceptionRuleShadowed = percEval.shadowIds

            let candidate = Self.classifyPrimaryS1State(
                probs: stateProbsEma,
                waterSustainedFrames: waterSustainedFrames,
                roadFrac: semStats.roadFrac,
                vehFrac: semStats.vehFrac,
                lowerCenterVehFrac: semStats.lowerCenterVehFrac,
                nearestVehArea: nearestVehArea,
                depthClearanceCenter: clearC,
                wasInVehicle: (currentS1State == .inVehicle),
                ruleEngineInVehicleOverride: percEval.overrideInVehicle,
                ruleHints: ruleHints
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
                // Fast 2-frame switch for safety-critical states (loading/cutscene/menu/busted), 3-frame for driving/on-foot
                let reqFrames = (candidate == .loading || candidate == .cutscene || candidate == .busted || candidate == .menu || candidate == .map) ? 2 : 3
                if candidateS1Streak >= reqFrames || currentS1State == .unknown {
                    currentS1State = candidate
                    candidateS1State = nil
                    candidateS1Streak = 0
                }
            }
            return (stateProbsEma, currentS1State)
        }

        var activeStates: [String] = []
        for i in 0..<13 where emaProbs[i] >= 0.48 {
            activeStates.append(V3S1Perception.gameStateNames13[i])
        }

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
            corridorRoad9: corridorRoad9,
            minimapNavSteer: minimapNavSteer,
            minimapGpsConf: minimapGpsConf,
            minimapNav: minimapNav,
            rawFrameDiff: rawFrameDiff,
            roadCenterX: semStats.roadCx,
            hasRoad: semStats.hasRoad,
            roadFrac: semStats.roadFrac,
            vehFrac: semStats.vehFrac,
            lowerCenterVehFrac: semStats.lowerCenterVehFrac,
            waterFrac: semStats.waterFrac,
            bottomRightPromptBrightFrac: bottomRightPromptBrightFrac,
            navSteerAux: navSteerAux,
            hasGpsAux: hasGpsAux,
            visionStuckProb: visionStuckProb,
            nearestVehicle: nearestVeh,
            detections: detections,
            motionEma: motionEma,
            isDuplicateFrame: isDup,
            visionMs: visionMs
        )
    }

    private static func classifyPrimaryS1State(
        probs: [Double],
        waterSustainedFrames: Int,
        roadFrac: Double,
        vehFrac: Double,
        lowerCenterVehFrac: Double,
        nearestVehArea: Double,
        depthClearanceCenter: Double,
        wasInVehicle: Bool = false,
        ruleEngineInVehicleOverride: Bool = false,
        ruleHints: V3RuleHints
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

        // Verified In-Vehicle Guard (Base S1 + Hysteresis + Stage-1 Modular RuleEngine Perception Overrides!)
        // Require `minimapVisible` (or strong neural `in_vehicle >= 0.65`) so Photo Mode / sub-menus with a car in the background NEVER hijack as driving!
        let strongLowerEgoCar = ruleHints.minimapVisible && (lowerCenterVehFrac >= 0.22 && roadFrac >= 0.25 && probs[3] >= 0.42 && probs[3] >= probs[4])
        let stayInVehicleHysteresis = ruleHints.minimapVisible && wasInVehicle && (probs[3] >= 0.28 || lowerCenterVehFrac >= 0.08) && probs[4] < 0.65
        let verifiedInVehicle = ruleEngineInVehicleOverride
            || strongLowerEgoCar
            || stayInVehicleHysteresis
            || (ruleHints.minimapVisible && (probs[3] >= 0.52) && (probs[3] >= probs[4]) && (lowerCenterVehFrac >= 0.08 || nearestVehArea >= 0.04))
        if verifiedInVehicle { return .inVehicle }

        // Verified In-Water Guard (Fixes SegFormer 0-water class while blocking dry-wall/street FPs!):
        // Require sustained high `is_in_water` EMA (>= 0.72 for >= 5 frames) + no road (< 6%) + no vehicle (< 8%) + open water depth (> 28%)!
        if probs[5] >= 0.72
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

    /// Pure-CPU bottom-left minimap navigation scanner (<0.15ms CPU, 0% Metal GPU, BGRA & YUV420 safe):
    /// 1) Detects the player arrow inside the circular black disc at norm `(0.125, 0.919)` and estimates exact 360°
    ///    heading `arrowHeadingDeg` (0°=UP/camera forward, +90°=right, -90°=left, ±180°=facing camera).
    /// 2) Detects purple/magenta & yellow GPS route pixels relative to the player arrow center, returning top-down
    ///    camera-aligned `gpsHeadingDeg` and heading-corrected `correctedTurnDeg = wrap180(gpsHeadingDeg - arrowHeadingDeg)`.
    public static func scanMinimapNavigation(_ pixelBuffer: CVPixelBuffer?) -> V3MinimapNavSnapshot {
        guard let pb = pixelBuffer else { return .empty }
        CVPixelBufferLockBaseAddress(pb, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pb, .readOnly) }

        let w = CVPixelBufferGetWidth(pb)
        let h = CVPixelBufferGetHeight(pb)
        guard w >= 64, h >= 64 else { return .empty }

        let fmt = CVPixelBufferGetPixelFormatType(pb)
        var readRGB: ((Int, Int) -> (Int, Int, Int))? = nil
        switch fmt {
        case kCVPixelFormatType_32BGRA, kCVPixelFormatType_32ARGB, kCVPixelFormatType_32RGBA:
            guard let base = CVPixelBufferGetBaseAddress(pb) else { return .empty }
            let bpr = CVPixelBufferGetBytesPerRow(pb)
            let ptr = base.assumingMemoryBound(to: UInt8.self)
            let rOff = (fmt == kCVPixelFormatType_32BGRA) ? 2 : ((fmt == kCVPixelFormatType_32ARGB) ? 1 : 0)
            let gOff = (fmt == kCVPixelFormatType_32BGRA) ? 1 : ((fmt == kCVPixelFormatType_32ARGB) ? 2 : 1)
            let bOff = (fmt == kCVPixelFormatType_32BGRA) ? 0 : ((fmt == kCVPixelFormatType_32ARGB) ? 3 : 2)
            readRGB = { x, y in
                let off = y * bpr + x * 4
                return (Int(ptr[off + rOff]), Int(ptr[off + gOff]), Int(ptr[off + bOff]))
            }
        case kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange,
             kCVPixelFormatType_420YpCbCr8BiPlanarFullRange:
            guard CVPixelBufferGetPlaneCount(pb) >= 2,
                  let yBase = CVPixelBufferGetBaseAddressOfPlane(pb, 0),
                  let uvBase = CVPixelBufferGetBaseAddressOfPlane(pb, 1) else { return .empty }
            let bprY = CVPixelBufferGetBytesPerRowOfPlane(pb, 0)
            let bprUV = CVPixelBufferGetBytesPerRowOfPlane(pb, 1)
            let yPtr = yBase.assumingMemoryBound(to: UInt8.self)
            let uvPtr = uvBase.assumingMemoryBound(to: UInt8.self)
            let isFull = (fmt == kCVPixelFormatType_420YpCbCr8BiPlanarFullRange)
            readRGB = { x, y in
                let yRaw = Double(yPtr[y * bprY + x])
                let yf = isFull ? yRaw : max(0.0, (yRaw - 16.0) * 1.164)
                let uvOff = (y >> 1) * bprUV + (x & ~1)
                let cb = Double(uvPtr[uvOff]) - 128.0
                let cr = Double(uvPtr[uvOff + 1]) - 128.0
                let r = max(0, min(255, Int((yf + 1.596 * cr).rounded())))
                let g = max(0, min(255, Int((yf - 0.392 * cb - 0.813 * cr).rounded())))
                let b = max(0, min(255, Int((yf + 2.017 * cb).rounded())))
                return (r, g, b)
            }
        case kCVPixelFormatType_420YpCbCr8Planar,
             kCVPixelFormatType_420YpCbCr8PlanarFullRange:
            guard CVPixelBufferGetPlaneCount(pb) >= 3,
                  let yBase = CVPixelBufferGetBaseAddressOfPlane(pb, 0),
                  let cbBase = CVPixelBufferGetBaseAddressOfPlane(pb, 1),
                  let crBase = CVPixelBufferGetBaseAddressOfPlane(pb, 2) else { return .empty }
            let bprY = CVPixelBufferGetBytesPerRowOfPlane(pb, 0)
            let bprCb = CVPixelBufferGetBytesPerRowOfPlane(pb, 1)
            let bprCr = CVPixelBufferGetBytesPerRowOfPlane(pb, 2)
            let yPtr = yBase.assumingMemoryBound(to: UInt8.self)
            let cbPtr = cbBase.assumingMemoryBound(to: UInt8.self)
            let crPtr = crBase.assumingMemoryBound(to: UInt8.self)
            let isFull = (fmt == kCVPixelFormatType_420YpCbCr8PlanarFullRange)
            readRGB = { x, y in
                let yRaw = Double(yPtr[y * bprY + x])
                let yf = isFull ? yRaw : max(0.0, (yRaw - 16.0) * 1.164)
                let cy = y >> 1
                let cx = x >> 1
                let cb = Double(cbPtr[cy * bprCb + cx]) - 128.0
                let cr = Double(crPtr[cy * bprCr + cx]) - 128.0
                let r = max(0, min(255, Int((yf + 1.596 * cr).rounded())))
                let g = max(0, min(255, Int((yf - 0.392 * cb - 0.813 * cr).rounded())))
                let b = max(0, min(255, Int((yf + 2.017 * cb).rounded())))
                return (r, g, b)
            }
        default:
            return .empty
        }
        guard let sampleRGB = readRGB else { return .empty }

        // --- 1. Player Arrow Disc Detection & 360° Template Matching (norm center ~ 0.125, 0.919) ---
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
        for dy in -(ri + searchPad)...(ri + searchPad) {
            let py = estCY + dy
            if py < 0 || py >= h { continue }
            for dx in -(ri + searchPad)...(ri + searchPad) {
                if Double(dx * dx + dy * dy) > searchR2 { continue }
                let px = estCX + dx
                if px < 0 || px >= w { continue }
                let (r, g, b) = sampleRGB(px, py)
                let lum = 0.299 * Double(r) + 0.587 * Double(g) + 0.114 * Double(b)
                if lum < 85.0 {
                    let wt = 90.0 - lum
                    darkXSum += Double(dx) * wt
                    darkYSum += Double(dy) * wt
                    darkWeightSum += wt
                    darkCount += 1
                }
            }
        }

        var arrowDetected = false
        var arrowHeadingDeg = 0.0
        var arrowConf = 0.0
        var discCX = Double(estCX)
        var discCY = Double(estCY)

        if darkWeightSum >= 40.0 && darkCount >= 12 {
            let dcx = darkXSum / darkWeightSum
            let dcy = darkYSum / darkWeightSum
            discCX = Double(estCX) + dcx
            discCY = Double(estCY) + dcy

            let innerR2 = (rMax * 0.90) * (rMax * 0.90)
            var samples: [(sx: Double, sy: Double, val: Double)] = []
            samples.reserveCapacity(140)
            var whiteCnt = 0
            let sampleStride = (ri >= 11) ? 2 : 1
            var dy = -ri
            while dy <= ri {
                let py = estCY + dy
                if py >= 0 && py < h {
                    var dx = -ri
                    while dx <= ri {
                        let px = estCX + dx
                        if px >= 0 && px < w {
                            let rx = Double(dx) - dcx
                            let ry = Double(dy) - dcy
                            if rx * rx + ry * ry <= innerR2 {
                                let (r, g, b) = sampleRGB(px, py)
                                let lum = 0.299 * Double(r) + 0.587 * Double(g) + 0.114 * Double(b)
                                let sat = Double(max(r, max(g, b)) - min(r, min(g, b)))
                                if lum > 150.0 && sat < 45.0 { whiteCnt += 1 }
                                let val = (sat < 45.0) ? max(-1.0, min(1.0, (lum - 115.0) / 115.0)) : -0.6
                                samples.append((rx / rMax, ry / rMax, val))
                            }
                        }
                        dx += sampleStride
                    }
                }
                dy += sampleStride
            }

            let minWhite = (sampleStride == 2) ? 4 : 6
            if whiteCnt >= minWhite && !samples.isEmpty {
                var bestScore = -Double.greatestFiniteMagnitude
                var secondScore = -Double.greatestFiniteMagnitude
                var bestDeg = 0.0
                for entry in Self.minimapAngleLUT120 {
                    let ux = entry.ux, uy = entry.uy
                    let vx = -uy, vy = ux
                    var sc = 0.0
                    for s in samples {
                        let du = s.sx * ux + s.sy * uy
                        let dv = abs(s.sx * vx + s.sy * vy)
                        let inTri = (du >= -0.22 && du <= 0.66) && (dv <= 0.56 * (0.66 - du) / 0.88)
                        let tmpl: Double = inTri ? 1.4 : (du < -0.22 ? -1.2 : -0.7)
                        sc += s.val * tmpl
                    }
                    if sc > bestScore {
                        secondScore = bestScore
                        bestScore = sc
                        bestDeg = entry.deg
                    } else if sc > secondScore {
                        secondScore = sc
                    }
                }
                if bestScore > 10.0 {
                    arrowDetected = true
                    arrowHeadingDeg = bestDeg
                    let margin = max(0.0, bestScore - max(0.0, secondScore))
                    arrowConf = max(0.35, min(1.0, bestScore / max(25.0, Double(samples.count) * 0.55) + margin * 0.02))
                }
            }
        }

        // --- 2. Top-Down GPS Route Direction relative to Player Arrow Center `(discCX, discCY)` ---
        let x0 = max(0, min(w - 1, Int(Double(w) * 0.017)))
        let x1 = max(x0 + 1, min(w, Int(Double(w) * 0.235)))
        let y0 = max(0, min(h - 1, Int(Double(h) * 0.755)))
        let y1 = max(y0 + 1, min(h, Int(Double(h) * 0.974)))
        let roiW = x1 - x0
        let roiH = y1 - y0
        guard roiW >= 8, roiH >= 8 else {
            return V3MinimapNavSnapshot(
                arrowDetected: arrowDetected, arrowHeadingDeg: arrowHeadingDeg, arrowConfidence: arrowConf,
                arrowNormX: discCX / Double(w), arrowNormY: discCY / Double(h),
                gpsRouteDetected: false, gpsRouteColor: "none", gpsConf: 0.0,
                gpsHeadingDeg: 0.0, correctedTurnDeg: 0.0, correctedNavSteer: 0.0, depthAlignedBias: 0.0
            )
        }

        let stridePx = (roiW >= 40 && roiH >= 40) ? 2 : 1
        let exclR2 = (rMax * 1.45) * (rMax * 1.45)
        let lookDistScale = max(12.0, Double(roiH) * 0.45)

        var pVecX = 0.0, pVecY = 0.0, pWeight = 0.0
        var pCount = 0
        var yVecX = 0.0, yVecY = 0.0, yWeight = 0.0
        var yCount = 0
        var sampledCount = 0

        var py = y0
        while py < y1 {
            var px = x0
            while px < x1 {
                sampledCount += 1
                let dx = Double(px) - discCX
                let dy = Double(py) - discCY
                let r2 = dx * dx + dy * dy
                if r2 > exclR2 {
                    let (r, g, b) = sampleRGB(px, py)
                    // Purple/magenta waypoint GPS route
                    if r > 130 && b > 140 && Double(g) < Double(min(r, b)) * 0.72 && (r - g) > 45 && (b - g) > 55 {
                        let dist = sqrt(r2)
                        // Near-to-mid lookahead weight peaks around 15..55% of minimap height above arrow
                        let wt = exp(-pow((dist - lookDistScale * 0.55) / (lookDistScale * 0.65), 2.0)) * (dy < 0 ? 1.5 : 0.65)
                        pVecX += (dx / dist) * wt
                        pVecY += (dy / dist) * wt
                        pWeight += wt
                        pCount += 1
                    } else if r > 195 && g > 165 && b < 105 && (r - b) > 95 {
                        // Yellow mission GPS route
                        let dist = sqrt(r2)
                        let wt = exp(-pow((dist - lookDistScale * 0.55) / (lookDistScale * 0.65), 2.0)) * (dy < 0 ? 1.5 : 0.65)
                        yVecX += (dx / dist) * wt
                        yVecY += (dy / dist) * wt
                        yWeight += wt
                        yCount += 1
                    }
                }
                px += stridePx
            }
            py += stridePx
        }

        let minPts = max(6, Int(Double(sampledCount) * 0.0025))
        let usePurple = pCount >= minPts && pWeight > 0.01 && (pCount >= yCount || yCount < minPts)
        let useYellow = !usePurple && yCount >= minPts && yWeight > 0.01
        let gpsDetected = usePurple || useYellow
        let gpsColor = usePurple ? "purple" : (useYellow ? "yellow" : "none")
        let matchedCnt = usePurple ? pCount : (useYellow ? yCount : 0)
        let gpsConf = gpsDetected
            ? max(0.0, min(1.0, Double(matchedCnt) / max(10.0, Double(sampledCount) * 0.015)))
            : 0.0

        var gpsHeadingDeg = 0.0
        var correctedTurnDeg = 0.0
        var correctedNavSteer = 0.0
        var depthAlignedBias = 0.0

        if gpsDetected {
            let vx = usePurple ? pVecX : yVecX
            let vy = usePurple ? pVecY : yVecY
            // 0° = UP (camera forward), +90° = right, -90° = left, ±180° = behind
            gpsHeadingDeg = atan2(vx, -vy) * 180.0 / Double.pi
            let refArrow = arrowDetected ? arrowHeadingDeg : 0.0
            correctedTurnDeg = Self.wrapDegrees180(gpsHeadingDeg - refArrow)
            correctedNavSteer = max(-1.0, min(1.0, correctedTurnDeg / 55.0))
            depthAlignedBias = max(-1.0, min(1.0, gpsHeadingDeg / 60.0))
        }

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
            depthAlignedBias: depthAlignedBias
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

    /// Computes mean optical-flow magnitude `mean(sqrt(u^2 + v^2))` across all grid cells of V3.3 `flow_1f [1, 2, 18, 32]`.
    public static func computeFlowMagMean(_ flowArr: MLMultiArray?) -> Double {
        guard let arr = flowArr else { return 0.0 }
        let rank = arr.shape.count
        guard rank >= 3 else { return 0.0 }
        let c = arr.shape[rank - 3].intValue
        let h = arr.shape[rank - 2].intValue
        let w = arr.shape[rank - 1].intValue
        guard c >= 2, h > 0, w > 0 else { return 0.0 }
        let sC = arr.strides[rank - 3].intValue
        let sH = arr.strides[rank - 2].intValue
        let sW = arr.strides[rank - 1].intValue

        var magSum = 0.0
        var validCount = 0
        switch arr.dataType {
        case .float16:
            let ptr = arr.dataPointer.bindMemory(to: Float16.self, capacity: arr.count)
            for y in 0..<h {
                let rowBase = y * sH
                for x in 0..<w {
                    let off = rowBase + x * sW
                    let u = Double(ptr[off])
                    let v = Double(ptr[sC + off])
                    if u.isFinite && v.isFinite {
                        magSum += hypot(u, v)
                        validCount += 1
                    }
                }
            }
        case .float32:
            let ptr = arr.dataPointer.bindMemory(to: Float.self, capacity: arr.count)
            for y in 0..<h {
                let rowBase = y * sH
                for x in 0..<w {
                    let off = rowBase + x * sW
                    let u = Double(ptr[off])
                    let v = Double(ptr[sC + off])
                    if u.isFinite && v.isFinite {
                        magSum += hypot(u, v)
                        validCount += 1
                    }
                }
            }
        case .double:
            let ptr = arr.dataPointer.bindMemory(to: Double.self, capacity: arr.count)
            for y in 0..<h {
                let rowBase = y * sH
                for x in 0..<w {
                    let off = rowBase + x * sW
                    let u = ptr[off]
                    let v = ptr[sC + off]
                    if u.isFinite && v.isFinite {
                        magSum += hypot(u, v)
                        validCount += 1
                    }
                }
            }
        default:
            return 0.0
        }
        guard validCount > 0 else { return 0.0 }
        let mean = magSum / Double(validCount)
        return mean.isFinite ? mean : 0.0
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

    /// Pure-CPU (<0.03ms, 0% GPU) 7-sector horizontal driving corridor scanner combining:
    /// - VisionV2_2 `sem_logits` (class 2 Road vs class 3 Vehicle / 4 Wall / 5 Vegetation / 7 Person)
    /// - VisionV2_2 `depth` (inverse disparity: lower = farther deep-horizon corridor; higher = imminent obstacle)
    private static func computeDrivingCorridor(depthArr: MLMultiArray?, semArr: MLMultiArray?) -> V3DrivingCorridor {
        guard let dArr = depthArr else { return .empty }
        let dPtr = dArr.dataPointer.bindMemory(to: Float16.self, capacity: dArr.count)
        let dSH = dArr.strides.count >= 4 ? dArr.strides[2].intValue : Self.semW
        let dSW = dArr.strides.count >= 4 ? dArr.strides[3].intValue : 1

        let hasSem = (semArr != nil && (semArr?.strides.count ?? 0) >= 4)
        let sPtr = hasSem ? semArr!.dataPointer.bindMemory(to: Float16.self, capacity: semArr!.count) : nil
        let sSC = hasSem ? semArr!.strides[1].intValue : 0
        let sSH = hasSem ? semArr!.strides[2].intValue : 0
        let sSW = hasSem ? semArr!.strides[3].intValue : 1

        // 7 horizontal steering sectors across x in [10%..90%]
        let nBins = 7
        let binAngles: [Double] = [-0.84, -0.56, -0.28, 0.0, 0.28, 0.56, 0.84]
        let xMin = Int(Double(Self.semW) * 0.10) // 25
        let xMax = Int(Double(Self.semW) * 0.90) // 230
        let y0 = Int(Double(Self.semH) * 0.42)   // 60 (below sky)
        let y1 = Int(Double(Self.semH) * 0.74)   // 106 (above ego hood)
        let binW = max(1, (xMax - xMin) / nBins)

        var scores = [Double](repeating: 0.0, count: nBins)
        var frontSamples: [Double] = []
        frontSamples.reserveCapacity(64)

        for b in 0..<nBins {
            let bx0 = xMin + b * binW
            let bx1 = (b == nBins - 1) ? xMax : (bx0 + binW)
            var farSum = 0.0
            var roadHits = 0
            var hazHits = 0
            var cnt = 0
            var y = y0
            while y < y1 {
                let dRow = y * dSH
                let sRow = y * sSH
                var x = bx0
                while x < bx1 {
                    // Exclude bottom-left minimap box
                    if !(x < 64 && y >= 96) {
                        let disp = max(0.0, min(1.0, Double(dPtr[dRow + x * dSW])))
                        farSum += (1.0 - disp)
                        cnt += 1
                        if b >= 2 && b <= 4 && y >= 78 {
                            frontSamples.append(disp)
                        }
                        if let sp = sPtr {
                            let base = sRow + x * sSW
                            var bestC = 0
                            var bestV = sp[base]
                            for c in 1..<8 {
                                let v = sp[c * sSC + base]
                                if v > bestV { bestV = v; bestC = c }
                            }
                            if bestC == 2 {
                                roadHits += 1
                            } else if (bestC == 3 || bestC == 4 || bestC == 5 || bestC == 7) && disp > 0.52 {
                                hazHits += 1
                            }
                        }
                    }
                    x += 4
                }
                y += 4
            }
            if cnt > 0 {
                let farScore = farSum / Double(cnt)
                let roadFrac = Double(roadHits) / Double(cnt)
                let hazFrac = Double(hazHits) / Double(cnt)
                scores[b] = 0.54 * farScore + 0.46 * roadFrac - 0.90 * hazFrac - 0.05 * abs(binAngles[b])
            }
        }

        var bestBin = 3
        var bestScore = scores[3]
        for b in 0..<nBins where scores[b] > bestScore {
            bestScore = scores[b]
            bestBin = b
        }
        // Smooth sub-bin aim using winning bin + immediate neighbors
        let lo = max(0, bestBin - 1)
        let hi = min(nBins - 1, bestBin + 1)
        var wSum = 0.0
        var aSum = 0.0
        for b in lo...hi {
            let w = max(0.01, scores[b] + 0.5)
            wSum += w
            aSum += w * binAngles[b]
        }
        let aimX = max(-0.85, min(0.85, aSum / max(1e-6, wSum)))
        let leftAvg = (scores[0] + scores[1] + scores[2]) / 3.0
        let rightAvg = (scores[4] + scores[5] + scores[6]) / 3.0
        let openSideSign: Double = (leftAvg >= rightAvg) ? -1.0 : 1.0

        frontSamples.sort()
        let p85Idx = frontSamples.isEmpty ? 0 : min(frontSamples.count - 1, (frontSamples.count * 85) / 100)
        let frontImpactDisp = frontSamples.isEmpty ? 0.30 : frontSamples[p85Idx]
        let frontBlocked = frontImpactDisp > 0.78

        return V3DrivingCorridor(
            aimX: aimX,
            bestScore: max(0.0, min(1.0, bestScore)),
            frontImpactDisp: frontImpactDisp,
            frontBlocked: frontBlocked,
            openSideSign: openSideSign,
            valid: true
        )
    }

    private struct SemSegStats {
        let roadCx: Double
        let hasRoad: Bool
        let roadFrac: Double
        let vehFrac: Double
        let lowerCenterVehFrac: Double
        let waterFrac: Double
    }

    /// Single-pass 4x-strided SemSeg analysis (0% GPU, ~0.04ms CPU):
    /// computes `roadCx`, `hasRoad`, `roadFrac` (class 2), `vehFrac` (class 3), `lowerCenterVehFrac` (y=50..95%, x=25..80%),
    /// and `waterFrac` (class 6), masking out bottom-left minimap (`x < 24%, y > 68%`).
    private static func computeSemSegStats(_ semArr: MLMultiArray?) -> SemSegStats {
        guard let arr = semArr, arr.strides.count >= 4 else {
            return SemSegStats(roadCx: 0.0, hasRoad: false, roadFrac: 0.0, vehFrac: 0.0, lowerCenterVehFrac: 0.0, waterFrac: 0.0)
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
        let miniY = Int(Double(Self.semH) * 0.68)
        let miniX = Int(Double(Self.semW) * 0.24)

        var xSum = 0.0
        var roadBandCount = 0
        var roadTotalCount = 0
        var vehTotalCount = 0
        var lcVehCount = 0
        var lcTotalCount = 0
        var waterCount = 0
        var validCount = 0

        var y = 0
        while y < Self.semH {
            let rowBase = y * sH
            let inRoadBand = (y >= roadY0 && y < roadY1)
            let inLcY = (y >= lcY0 && y < lcY1)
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
                    if inLc { lcTotalCount += 1 }
                    if bestC == 2 {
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
        guard roadBandCount >= 6 else {
            return SemSegStats(roadCx: 0.0, hasRoad: false, roadFrac: roadFrac, vehFrac: vehFrac, lowerCenterVehFrac: lowerCenterVehFrac, waterFrac: waterFrac)
        }
        let meanX = xSum / Double(roadBandCount)
        let normCx = max(-1.0, min(1.0, (meanX / Double(Self.semW - 1)) * 2.0 - 1.0))
        return SemSegStats(roadCx: normCx, hasRoad: true, roadFrac: roadFrac, vehFrac: vehFrac, lowerCenterVehFrac: lowerCenterVehFrac, waterFrac: waterFrac)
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
        depthCue6: [Double] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    ) -> ([String: MLFeatureValue]?, Int) {
        lock.withLock {
            // Keep up to 48 high-rate entries (~0.8s at 60 FPS) so 0.5s resampling always has exact targets!
            ring.append(RingEntry(ts: nowTs, z: zVec, prevAct16: lastExecAct16))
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

    private func parseS0Output(
        wmOut: MLFeatureProvider,
        oodConf: Double,
        latentRmse: Double,
        intentBankKey: String,
        validFrames: Int,
        wmMs: Double,
        camPose: [Double] = [0.0, 0.4, 0.0],
        depthCue6: [Double] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    ) -> V3S0PolicyOutput {
        let act6 = Self.readFloat16Array1D(wmOut.featureValue(for: "act_cont")?.multiArrayValue, count: 6)
        let btn10 = Self.readFloat16Array1D(wmOut.featureValue(for: "btn_prob_cal")?.multiArrayValue, count: 10)
            .map { $0.isFinite ? max(0.0, min(1.0, $0)) : 0.0 }
        let rawActConfRaw = Self.readFloat16Scalar(wmOut.featureValue(for: "act_conf")?.multiArrayValue, fallback: 0.85)
        let rawActConf = rawActConfRaw.isFinite ? max(0.0, min(1.0, rawActConfRaw)) : 0.85
        let actConf = Self.calibrateActConf(rawActConf)
        let rawRiskRaw = Self.readFloat16Scalar(wmOut.featureValue(for: "risk_prob_cal")?.multiArrayValue, fallback: 0.0)
        let rawNeuralRiskProb = rawRiskRaw.isFinite ? max(0.0, min(1.0, rawRiskRaw)) : 0.0
        let riskProb = rawNeuralRiskProb
        let stuckLogitRaw = Self.readFloat16Scalar(wmOut.featureValue(for: "stuck_logit")?.multiArrayValue, fallback: -4.0)
        let stuckLogit = stuckLogitRaw.isFinite ? stuckLogitRaw : -4.0
        let stuckProb = Self.sigmoid(stuckLogit / Self.tempStuck)
        let memBearing = Self.readFloat16Array1D(wmOut.featureValue(for: "mem_target_bearing")?.multiArrayValue, count: 2)
        let memHitRaw = Self.readFloat16Scalar(wmOut.featureValue(for: "mem_hit_prob")?.multiArrayValue, fallback: 0.0)
        let memHitProb = memHitRaw.isFinite ? max(0.0, min(1.0, memHitRaw)) : 0.0
        let stageDoneRaw = Self.readFloat16Scalar(wmOut.featureValue(for: "stage_done_prob")?.multiArrayValue, fallback: 0.0)
        let stageDoneProb = stageDoneRaw.isFinite ? max(0.0, min(1.0, stageDoneRaw)) : 0.0

        // V3.3 outputs #11 & #12: `ego_speed [1, 2]` and `flow_1f [1, 2, 18, 32]` (default 0.0 on V3.0 / V3.1)
        let egoSpeedPair = Self.readFloatArray1D(wmOut.featureValue(for: "ego_speed")?.multiArrayValue, count: 2)
        let egoSpeed = egoSpeedPair[0].isFinite ? egoSpeedPair[0] : 0.0
        let closingRateC = egoSpeedPair[1].isFinite ? egoSpeedPair[1] : 0.0
        let flowMagMean = Self.computeFlowMagMean(wmOut.featureValue(for: "flow_1f")?.multiArrayValue)

        // Decode traj5 [1, 5, 2]
        var traj5: [[Double]] = []
        if let tArr = wmOut.featureValue(for: "traj5")?.multiArrayValue {
            let ptr = tArr.dataPointer.bindMemory(to: Float16.self, capacity: tArr.count)
            let s1 = tArr.strides.count >= 3 ? tArr.strides[1].intValue : 2
            let s2 = tArr.strides.count >= 3 ? tArr.strides[2].intValue : 1
            traj5.reserveCapacity(5)
            for i in 0..<5 {
                let uRaw = Double(ptr[i * s1])
                let vRaw = Double(ptr[i * s1 + s2])
                let u = uRaw.isFinite ? max(-1.0, min(1.0, uRaw)) : 0.0
                let v = vRaw.isFinite ? max(-1.0, min(1.0, vRaw)) : 0.0
                traj5.append([u, v])
            }
        }

        return V3S0PolicyOutput(
            valid: true,
            rawLx: act6[0].isFinite ? max(-1.0, min(1.0, act6[0])) : 0.0,
            rawLy: act6[1].isFinite ? max(-1.0, min(1.0, act6[1])) : 0.0,
            rawRx: act6[2].isFinite ? max(-1.0, min(1.0, act6[2])) : 0.0,
            rawRy: act6[3].isFinite ? max(-1.0, min(1.0, act6[3])) : 0.0,
            rawR2: act6[4].isFinite ? max(0.0, min(1.0, act6[4])) : 0.0,
            rawL2: act6[5].isFinite ? max(0.0, min(1.0, act6[5])) : 0.0,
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
            flowMagMean: flowMagMean
        )
    }

    // MARK: - Hybrid Rule-Based FSM Arbiter + Safety Gate + Over-Damped Filter

    internal func arbitrateFSM(
        s2: V3S2PlanSnapshot,
        s1: V3S1Perception,
        s0: V3S0PolicyOutput,
        navHint: Double,
        v3: V3TelemetrySnapshot,
        corridor: V3DrivingCorridor = .empty,
        pitchLiftRY: Double,
        nowTs: TimeInterval,
        humanTakeover: Bool,
        totalAneMs: Double,
        ruleHints: V3RuleHints
    ) -> V3PipelineOutput {
        let dtStep: Double = lock.withLock {
            let d = lastFilterTs > 0 ? max(0.015, min(0.12, nowTs - lastFilterTs)) : 0.033
            lastFilterTs = nowTs
            return d
        }

        // Open side direction from 3-zone forward depth clearance: -1.0 = left more open, +1.0 = right more open
        let openSideSteer: Double = (s1.depthClearanceLeft >= s1.depthClearanceRight) ? -0.78 : 0.78
        // Strictly use verified S1 `.inVehicle` (already gated by lowerCenterVehFrac >= 8% or det area >= 4%!)
        let isInVehicle = (s1.state == .inVehicle)
        let isActiveMotionGoal = (s2.activeNode.id != "hold_position" && s2.activeNode.id != "safe_stop")
            && (isInVehicle || s1.state == .onFoot)

        // Track menu/map dwell duration
        let menuDwellSec: Double = lock.withLock {
            if s1.state == .menu || s1.state == .map {
                if menuEnteredTs <= 0 { menuEnteredTs = nowTs }
                return max(0.0, nowTs - menuEnteredTs)
            } else {
                menuEnteredTs = 0
                return 0.0
            }
        }

        // Track 2-frame high-risk streak
        let riskStreakNow: Int = lock.withLock {
            if s0.riskProbCal > 0.52 {
                riskStreak = min(10, riskStreak + 1)
            } else {
                riskStreak = 0
            }
            return riskStreak
        }

        // Deterministic QTE Activation:
        // 1) Key Cloner signal alignment (`activeQTEType == "key_cloner"` AND strictly NOT door menu `isKeyClonerDoorMenu`!)
        // 2) Stage-1 Door Lockpick (`0.0 rad`) & Stage-2 In-Vehicle Ignition Hotwire (`0.35 rad ≈ 20°` bottom half-moon)
        //    Once the vehicle has moved (`motionEma >= 2.8`), latch `vehicleEngineConfirmedRunning = true` so bumping a curb
        //    later NEVER triggers a fake hotwire sweep that locks R2/L2=0!
        let explicitKeyCloner = (ruleHints.activeQTEType == "key_cloner") && !ruleHints.isKeyClonerDoorMenu
        let explicitHotwireR = !explicitKeyCloner && (
            (ruleHints.activeQTEType == "lockpick_r")
            || (ruleHints.redGlowRatio > 0.015)
            || (s1.qte == .lockpickHotwire)
        )
        let (keyClonerActive, hotwireRActive, seatSlideActive, hotwireCamLiftActive): (Bool, Bool, Bool, Bool) = lock.withLock {
            lastMinimapVisibleFlag = ruleHints.minimapVisible
            if !isInVehicle {
                vehicleEngineConfirmedRunning = false
            } else {
                doorTriCompletedTs = 0.0
                if s1.motionEma >= 2.8 {
                    vehicleEngineConfirmedRunning = true
                }
            }

            // Passenger-seat auto-slide ("換座位 →"): pulse dpad_right to move into driver's seat!
            var seatNow = (nowTs < seatSlideUntilTs)
            if !seatNow && isInVehicle && ruleHints.isPassengerSeatPrompt && nowTs >= seatSlideCooldownUntilTs {
                seatSlideUntilTs = nowTs + 0.24
                seatSlideCooldownUntilTs = nowTs + 2.0
                seatNow = true
            }

            // Key Cloner QTE state + circuit breaker reset on entry
            var clonerNow = false
            if explicitKeyCloner && nowTs >= keyClonerCooldownUntilTs {
                if !keyClonerActiveLastTick {
                    keyClonerQTE.reset(startingAngle: 0.0)
                }
                clonerNow = true
            }
            keyClonerActiveLastTick = clonerNow

            // Causal post-△ door-lockpick probe (#219):
            // Even when minimap stays visible, OCR is empty, and Vision s1.qte == .none (e.g. dark garage `(R)` ring on door),
            // 0.80s..6.50s after completing `ENTER_CAR_HOLD_TRI` (or immediately if minimap hides!), sweep `(R)` clockwise at
            // full radius with LX=0/LY=0/buttons=0! Does NOT interrupt normal unlocked-car entry, and automatically locks on
            // as soon as `redGlowRatio >= 0.007`.
            let sinceDoorTri = (doorTriCompletedTs > 0 && nowTs >= doorTriCompletedTs) ? (nowTs - doorTriCompletedTs) : -1.0
            let recentVehNow = isInVehicle || (lastInVehicleTs > 0 && (nowTs - lastInVehicleTs) <= 2.5)
            let safeNonMenuOnFoot = !isInVehicle && !recentVehNow
                && s1.state != .menu && s1.state != .map && s1.state != .loading && s1.state != .cutscene
            let doorPromptStillVisible = ruleHints.isLockedDoorPrompt || ruleHints.isKeyClonerDoorMenu
            let postTriDoorLockpickProbe = safeNonMenuOnFoot && !doorPromptStillVisible && (
                (sinceDoorTri >= 0.80 && sinceDoorTri <= 6.50)
                || (sinceDoorTri >= 0.0 && sinceDoorTri < 0.80 && !ruleHints.minimapVisible)
                || (hotwireActiveLastTick && sinceDoorTri > 6.50 && sinceDoorTri <= 13.5
                    && (rightStickQTE.phase != .search || ruleHints.redGlowRatio >= 0.007 || !ruleHints.minimapVisible))
            )

            // Stage-1 / Stage-2 (R) Lockpick / Hotwire state
            var hotwireNow = false
            if !clonerNow {
                if (explicitHotwireR || postTriDoorLockpickProbe) && nowTs >= hotwireCooldownUntilTs {
                    if !hotwireActiveLastTick {
                        // Stage-2 in-vehicle ignition starts on bottom half-moon `0.35 rad (≈20°)`; Stage-1 door starts at `0.0 rad`!
                        rightStickQTE.reset(startingAngle: isInVehicle ? 0.35 : 0.0)
                    }
                    unignitedLowMotionSec = 0.0
                    hotwireNow = true
                } else if nowTs < hotwireUntilTs {
                    if s1.motionEma >= 2.0 {
                        hotwireUntilTs = 0.0
                        unignitedLowMotionSec = 0.0
                        vehicleEngineConfirmedRunning = true
                        hotwireNow = false
                    } else {
                        hotwireNow = true
                    }
                } else if isInVehicle && !vehicleEngineConfirmedRunning && isActiveMotionGoal && s1.motionEma < 1.0 && nowTs >= hotwireCooldownUntilTs {
                    unignitedLowMotionSec += dtStep
                    let k3Triggered = watchdogK1K5.latest.k3UnignitedSec >= 8.0
                    if unignitedLowMotionSec > 2.5 || k3Triggered {
                        unignitedLowMotionSec = 0.0
                        hotwireUntilTs = nowTs + 4.5
                        hotwireCooldownUntilTs = nowTs + 4.5 + 12.0
                        rightStickQTE.reset(startingAngle: 0.35) // Bottom half-moon 20°..160°!
                        stuckLowMotionSec = 0.0
                        hotwireNow = true
                    }
                } else {
                    unignitedLowMotionSec = max(0.0, unignitedLowMotionSec - dtStep * 2.0)
                }
            }
            if hotwireActiveLastTick && !hotwireNow && !isInVehicle && !recentVehNow {
                hotwireCameraLiftUntilTs = max(hotwireCameraLiftUntilTs, nowTs + 0.65)
            }
            hotwireActiveLastTick = hotwireNow
            let liftNow = (!isInVehicle && nowTs < hotwireCameraLiftUntilTs)
            return (clonerNow, hotwireNow, seatNow, liftNow)
        }

        // Track stuck duration (>2.5s low motion while trying to move; paused during QTE!)
        let (reverseActive, revSteer): (Bool, Double) = lock.withLock {
            if keyClonerActive || hotwireRActive || seatSlideActive || ruleHints.activeQTEType == "lockpick_l" || ruleHints.activeQTEType == "mash_square" {
                return (false, openSideSteer)
            }
            if nowTs < reverseUntilTs {
                return (true, reverseSteerSign)
            }
            if isActiveMotionGoal && (s1.motionEma < 0.75 || s0.stuckProb > 0.75) {
                stuckLowMotionSec += dtStep
            } else {
                stuckLowMotionSec = max(0.0, stuckLowMotionSec - dtStep * 2.0)
            }
            if stuckLowMotionSec > 2.5 {
                stuckLowMotionSec = 0.0
                reverseUntilTs = nowTs + 1.8
                reverseSteerSign = openSideSteer
                return (true, reverseSteerSign)
            }
            return (false, openSideSteer)
        }

        var tgtLx = s0.rawLx
        var tgtLy = s0.rawLy
        var tgtRx = s0.rawRx
        var tgtRy = s0.rawRy
        var tgtR2 = s0.rawR2
        var tgtL2 = s0.rawL2
        var buttonsMask: UInt32 = 0
        var fsmOverride = "NONE"
        var safetyBrakeActive = false
        var lowConfCaution = false
        var needsVLMMenuAssist = false
        var bypassStickLPF = false

        // Map neural calibrated button probabilities (>0.58 threshold) first; FSM rules refine/gate below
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
        for i in 0..<min(10, s0.btnProbs10.count) where s0.btnProbs10[i] >= 0.58 {
            buttonsMask |= neuralBtnMasks[i]
        }

        // Track vehicle entry/exit transitions for the 12.0s Anti-Bailout Triangle Shield (§6.3)!
        // Boarding a vehicle (`false -> true`) immediately locks out △ for 12.0s (emergency flipped/trunk bail still authorized!).
        let (triTransitionBlocked, recentlyInVehicle): (Bool, Bool) = lock.withLock {
            if isInVehicle != prevIsInVehicleForShield {
                let shieldSec: Double = isInVehicle ? 12.0 : 3.5
                carTransitionTriBlockUntilTs = max(carTransitionTriBlockUntilTs, nowTs + shieldSec)
                prevIsInVehicleForShield = isInVehicle
            }
            if isInVehicle {
                lastInVehicleTs = nowTs
            }
            let recentVeh = isInVehicle || (lastInVehicleTs > 0 && (nowTs - lastInVehicleTs) <= 2.5)
            return (nowTs < carTransitionTriBlockUntilTs, recentVeh)
        }

        let bailingUnsellableCar = lock.withLock { nowTs < bailUnsellableUntilTs } && isInVehicle

        // Strict "No-Exit While Driving" intent check (Rule 4):
        // ONLY allow Triangle inside a vehicle if explicitly bailing unsellable car OR explicit exit_vehicle/arrived destination node!
        let allowExitVehicleByIntent: Bool = {
            if bailingUnsellableCar { return true }
            let nid = s2.activeNode.id.lowercased()
            let lbl = s2.activeNode.titleZh
            if nid == "exit_vehicle" || nid == "arrived_destination" || lbl.contains("下車") {
                return true
            }
            return false
        }()

        // Reset door-hold cycle state whenever we are inside a vehicle or no longer attempting car entry
        let tryingCarEntry = (s1.qte == .doorPrompt
            || ruleHints.isKeyClonerDoorMenu
            || ruleHints.isLockedDoorPrompt
            || s2.activeNode.id == "enter_car"
            || s2.activeNode.id == "enter_and_hotwire")
            && !isInVehicle
            && !recentlyInVehicle
        if !tryingCarEntry {
            lock.withLock {
                doorHoldElapsedSec = 0.0
                doorHoldSawPrompt = false
                doorHoldCycleCount = 0
                doorUnwedgeUntilTs = 0.0
            }
        }

        // Check current rule-mute state from V3RuleLoopBreaker (18s blacklist after any rule loop!)
        let isMuted: (String) -> Bool = { rule in
            self.lock.withLock { self.ruleLoopBreaker.isMuted(rule, nowTs: nowTs) }
        }

        // Bottom-Right Contextual HUD Prompt (`駛離 (□)` on docked yacht/boat) detector:
        // Triggers 0.35s `CB_BTN_SQUARE` press with 6.0s cooldown + V3RuleLoopBreaker protection!
        let hudPromptInBand = (s1.bottomRightPromptBrightFrac >= 0.015 && s1.bottomRightPromptBrightFrac <= 0.22)
            && (s1.motionEma < 1.5)
            && (s1.state != .cutscene && s1.state != .loading && s1.state != .busted && s1.state != .menu && s1.state != .map)
        let hudPromptSquareActive: Bool = lock.withLock {
            if ruleLoopBreaker.isMuted("HUD_PROMPT_SQUARE", nowTs: nowTs) {
                hudPromptDwellSec = 0.0
                hudPromptPressUntilTs = 0.0
                return false
            }
            if nowTs < hudPromptPressUntilTs {
                return true
            }
            if hudPromptInBand && nowTs >= hudPromptCooldownUntilTs {
                hudPromptDwellSec += dtStep
                if hudPromptDwellSec >= 2.0 {
                    hudPromptDwellSec = 0.0
                    hudPromptPressUntilTs = nowTs + 0.35
                    hudPromptCooldownUntilTs = nowTs + 0.35 + 6.0 // 6.0s cooldown after press!
                    return true
                }
            } else {
                hudPromptDwellSec = max(0.0, hudPromptDwellSec - dtStep * 2.0)
            }
            return false
        }

        let activeEscapeBeforeArb: (String?, Double, Double) = lock.withLock {
            if ruleLoopBreaker.isEscapeActive(nowTs: nowTs) {
                return (
                    ruleLoopBreaker.activeEscapeRule,
                    ruleLoopBreaker.escapeOpenSteerSign,
                    max(0.0, nowTs - ruleLoopBreaker.escapeStartedTs)
                )
            }
            return (nil, openSideSteer >= 0 ? 1.0 : -1.0, 0.0)
        }

        // --- Priority 0: Active 2.5s Rule-Loop Breaker Escape Perturbation ---
        if let brokenRule = activeEscapeBeforeArb.0 {
            let escSign = activeEscapeBeforeArb.1
            let escElapsed = activeEscapeBeforeArb.2
            buttonsMask = 0 // Release ALL buttons immediately!
            if isInVehicle {
                tgtLx = escSign * 0.85
                tgtLy = 0.0
                tgtRx = escSign * 0.45
                tgtRy = 0.0
                if s1.depthClearanceCenter < 0.30 && escElapsed < 1.25 {
                    tgtR2 = 0.0
                    tgtL2 = 0.62 // gentle reverse out of pocket
                } else {
                    tgtR2 = 0.42
                    tgtL2 = 0.0
                }
            } else {
                tgtLx = escSign * 0.78
                tgtLy = (s1.depthClearanceCenter < 0.22 && escElapsed < 1.2) ? 0.55 : -0.82
                tgtRx = 0.0 // Let GTA follow-cam align naturally by walking instead of spinning R-stick!
                tgtRy = 0.0
                tgtR2 = 0.0
                tgtL2 = 0.0
            }
            fsmOverride = "RULE_LOOP_BREAKER:\(brokenRule)"
        }
        // --- Priority 1: Cutscene (with minimap Anti-FP Guard & mute check!) / Loading / Busted -> STRICT ZERO OUTPUTS ---
        else if (s1.state == .cutscene && !ruleHints.minimapVisible && !isMuted("CUTSCENE_HOLD")) || s1.state == .loading || s1.state == .busted {
            tgtLx = 0; tgtLy = 0; tgtRx = 0; tgtRy = 0; tgtR2 = 0; tgtL2 = 0
            buttonsMask = 0
            fsmOverride = s1.state == .cutscene ? "CUTSCENE_HOLD" : (s1.state == .loading ? "LOADING_HOLD" : "BUSTED_HOLD")
        }
        // --- Priority 2: Menu / Map (>0.6s, guarded by !minimapVisible unless cvIsPausedMenu!) OR Harness Sell-Car Menu ---
        else if s2.activeNode.id == "sell_car_menu" && (s1.state == .menu || ruleHints.isPayNSpraySellMenu) {
            tgtLx = 0; tgtLy = 0; tgtRx = 0; tgtRy = 0; tgtR2 = 0; tgtL2 = 0
            buttonsMask = 0
            needsVLMMenuAssist = true
            fsmOverride = "HARNESS_SELL_CAR_MENU"
        }
        else if s2.activeNode.id == "mark_paynspray_map" && isInVehicle && (ruleHints.isMapSearchRunning || s2.elapsedInNodeSec < 4.0) {
            // Pause throttle ONLY while VLM map search is actively running (or initial 4s handshake); never deadlock car!
            tgtLx = 0; tgtLy = 0; tgtRx = 0; tgtRy = 0; tgtR2 = 0; tgtL2 = (s1.motionEma > 1.2) ? 0.55 : 0.0
            buttonsMask = 0
            fsmOverride = "HARNESS_MARK_SPRAY_MAP"
        }
        else if bailingUnsellableCar {
            // Unsellable vehicle rejected by Pay 'n' Spray -> tap Triangle to exit and steal another car!
            tgtLx = 0; tgtLy = 0; tgtRx = 0; tgtRy = 0; tgtR2 = 0; tgtL2 = 0.6
            buttonsMask = UInt32(CB_BTN_TRIANGLE)
            bypassStickLPF = true
            fsmOverride = "HARNESS_BAIL_UNSELLABLE"
        }
        else if (s1.state == .menu || s1.state == .map)
            && (!(ruleHints.minimapVisible && !ruleHints.cvIsPausedMenu)
                || (s1.stateProbs13.count >= 5 && (s1.stateProbs13[0] >= 0.88 || s1.stateProbs13[1] >= 0.88) && s1.stateProbs13[3] < 0.15 && s1.stateProbs13[4] < 0.15))
            && !isMuted("MENU_ESCAPE") {
            tgtLx = 0; tgtLy = 0; tgtRx = 0; tgtRy = 0; tgtR2 = 0; tgtL2 = 0
            buttonsMask = 0
            if menuDwellSec > 3.5 {
                needsVLMMenuAssist = true
                fsmOverride = "MENU_NEEDS_VLM"
                // Deterministic 3.0s multi-key escape cycle: 0.4s ○ -> Options tap -> ○ tap
                let phase = (menuDwellSec - 3.5).truncatingRemainder(dividingBy: 3.0)
                if phase < 0.40 {
                    buttonsMask |= UInt32(CB_BTN_CIRCLE)
                } else if phase >= 1.10 && phase < 1.35 {
                    buttonsMask |= UInt32(CB_BTN_OPTIONS)
                } else if phase >= 2.10 && phase < 2.35 {
                    buttonsMask |= UInt32(CB_BTN_CIRCLE)
                }
            } else if menuDwellSec > 0.6 {
                let phase = menuDwellSec.truncatingRemainder(dividingBy: 0.80)
                if phase < 0.25 {
                    buttonsMask |= UInt32(CB_BTN_CIRCLE)
                }
                fsmOverride = "MENU_ESCAPE"
            } else {
                fsmOverride = "MENU_OBSERVE"
            }
        }
        // --- Priority 3: Deterministic QTE Solvers (`mash_square` / `lockpick_l` / `key_cloner` / `seat_slide` / `HUD_PROMPT_SQUARE` / `QTE_HOTWIRE_R`) ---
        else if ruleHints.activeQTEType == "mash_square" && !isMuted("QTE_MASH_SQUARE") {
            let pressNow: Bool = lock.withLock {
                mashSquareTickToggle.toggle()
                return mashSquareTickToggle
            }
            tgtLx = 0; tgtLy = 0; tgtRx = 0; tgtRy = 0; tgtR2 = 0; tgtL2 = 0
            buttonsMask = pressNow ? UInt32(CB_BTN_SQUARE) : 0
            bypassStickLPF = true
            fsmOverride = "QTE_MASH_SQUARE"
        }
        else if ruleHints.activeQTEType == "lockpick_l" && !isMuted("QTE_LOCKPICK_L") {
            let qteOut = lock.withLock { leftStickQTE.step(dt: dtStep, redGlow: ruleHints.redGlowRatio) }
            tgtLx = qteOut.x
            tgtLy = qteOut.y
            tgtRx = 0; tgtRy = 0; tgtR2 = 0; tgtL2 = 0
            buttonsMask = 0
            bypassStickLPF = true
            fsmOverride = "QTE_LOCKPICK_L"
        }
        else if keyClonerActive && !isMuted("QTE_KEY_CLONER") {
            let (qteOut, unlocked, aborted): ((x: Double, y: Double, phase: V3CircularStickQTE.Phase, angleDeg: Int), Bool, Bool) = lock.withLock {
                let res = keyClonerQTE.step(dt: dtStep, redGlow: ruleHints.redGlowRatio)
                let u = keyClonerQTE.unlockedNow
                let a = keyClonerQTE.shouldAbort
                if u || a {
                    keyClonerCooldownUntilTs = nowTs + (u ? 4.0 : 12.0)
                    keyClonerActiveLastTick = false
                    if a && !isInVehicle {
                        hotwireCameraLiftUntilTs = nowTs + 0.55
                    }
                    keyClonerQTE.reset(startingAngle: 0.0)
                }
                return (res, u, a)
            }
            tgtLx = 0; tgtLy = 0; tgtR2 = 0; tgtL2 = 0
            tgtRx = (unlocked || aborted) ? 0.0 : qteOut.x
            tgtRy = (unlocked || aborted) ? 0.0 : qteOut.y
            buttonsMask = 0 // Strictly block △ / ○ / □ / ✕ during key-cloner signal alignment!
            bypassStickLPF = true
            fsmOverride = "QTE_KEY_CLONER"
        }
        else if seatSlideActive {
            // Passenger-seat "換座位 →": tap D-Pad Right cleanly to slide into driver's seat!
            tgtLx = 0; tgtLy = 0; tgtRx = 0; tgtRy = 0; tgtR2 = 0; tgtL2 = 0
            buttonsMask = UInt32(CB_BTN_DPAD_RIGHT)
            bypassStickLPF = true
            fsmOverride = "QTE_SEAT_SLIDE"
        }
        else if hudPromptSquareActive {
            // Docked boat/yacht bottom-right `駛離 (□)` contextual action prompt -> clean 0.35s □ press (6s cooldown!)
            tgtLx = 0; tgtLy = 0; tgtRx = 0; tgtRy = 0; tgtR2 = 0; tgtL2 = 0
            buttonsMask = UInt32(CB_BTN_SQUARE)
            bypassStickLPF = true
            fsmOverride = "HUD_PROMPT_SQUARE"
        }
        else if hotwireRActive && !isMuted("QTE_HOTWIRE_R") {
            let (qteOut, unlocked, aborted): ((x: Double, y: Double, phase: V3CircularStickQTE.Phase, angleDeg: Int), Bool, Bool) = lock.withLock {
                let res = rightStickQTE.step(dt: dtStep, redGlow: ruleHints.redGlowRatio)
                let u = rightStickQTE.unlockedNow
                let a = rightStickQTE.shouldAbort
                if u || a {
                    hotwireUntilTs = 0.0
                    doorTriCompletedTs = 0.0
                    hotwireActiveLastTick = false
                    if u {
                        hotwireCooldownUntilTs = nowTs + (isInVehicle ? 15.0 : 3.2)
                        if isInVehicle { vehicleEngineConfirmedRunning = true }
                    } else {
                        hotwireCooldownUntilTs = nowTs + 12.0
                        if !isInVehicle {
                            hotwireCameraLiftUntilTs = nowTs + 0.55
                        }
                    }
                    rightStickQTE.reset(startingAngle: isInVehicle ? 0.35 : 0.0)
                }
                return (res, u, a)
            }
            tgtLx = 0; tgtLy = 0; tgtR2 = 0; tgtL2 = 0
            tgtRx = (unlocked || aborted) ? 0.0 : qteOut.x
            tgtRy = (unlocked || aborted) ? 0.0 : qteOut.y
            buttonsMask = 0 // Strictly block △ / ○ / □ / ✕ during lockpick / hotwire!
            bypassStickLPF = true
            fsmOverride = "QTE_HOTWIRE_R"
        }
        else if hotwireCamLiftActive {
            // Post-abort on-foot camera recovery: lift pitch back toward eye-level horizon!
            let liftSign: Double = lock.withLock { invertCameraPitchYFlag ? 1.0 : -1.0 }
            tgtLx = 0; tgtLy = -0.55; tgtRx = 0; tgtRy = liftSign * 0.72; tgtR2 = 0; tgtL2 = 0
            buttonsMask = 0
            fsmOverride = "QTE_ABORT_CAM_LIFT"
        }
        // --- Priority 4: In Water (Geometric/Semantic Guard: !inVehicle, roadFrac<6%, vehFrac<8%, open water >28%, !muted!) ---
        else if s1.state == .inWater
            && !isInVehicle
            && s1.roadFrac < 0.06
            && s1.vehFrac < 0.08
            && s1.depthClearanceCenter > 0.28
            && !isMuted("IN_WATER_SWIM") {
            // Swim forward toward LOWER depth clearance (nearest pier / seawall / shoreline to climb out!)
            let pierSteer: Double
            if s1.depthClearanceLeft < s1.depthClearanceRight - 0.04 {
                pierSteer = -0.42
            } else if s1.depthClearanceRight < s1.depthClearanceLeft - 0.04 {
                pierSteer = 0.42
            } else {
                pierSteer = 0.0
            }
            tgtLx = pierSteer
            tgtLy = -0.95 // sprint-swim forward toward nearest shoreline/pier
            tgtRx = pierSteer * 0.40
            tgtRy = 0.0
            tgtR2 = 0.0; tgtL2 = 0.0
            // Hold Cross (sprint-swim) continuously + tap Square every 1.2s to climb ladders/seawalls!
            let phase = nowTs.truncatingRemainder(dividingBy: 1.2)
            buttonsMask = UInt32(CB_BTN_CROSS) | ((phase < 0.25) ? UInt32(CB_BTN_SQUARE) : 0)
            fsmOverride = "IN_WATER_SWIM"
        }
        // --- Priority 5: Rule-Based Car Entry (`△` 1.15s–1.25s Continuous Hold for Normal/Locked/Key-Cloner Door Menu) ---
        // Tightened distance gate + hood/trunk sidestep guard + zero □ window smash!
        else if tryingCarEntry && !isMuted("ENTER_CAR_TRIANGLE") {
            tgtR2 = 0.0; tgtL2 = 0.0
            let nearestArea = s1.nearestVehicle.map { $0.w * $0.h } ?? 0.0
            let centerNearDepth = 1.0 - s1.depthClearanceCenter
            let isLockedDoorMenuNow = ruleHints.isKeyClonerDoorMenu || ruleHints.isLockedDoorPrompt
            let holdAlreadyActive = lock.withLock { doorHoldElapsedSec > 0.10 }
            let vehClose = (s1.qte == .doorPrompt)
                || isLockedDoorMenuNow
                || (nearestArea >= 0.28 && centerNearDepth >= 0.78)
                || holdAlreadyActive
            if ruleHints.isHoodOrTrunkPrompt && !isLockedDoorMenuNow && !holdAlreadyActive {
                // Standing at hood/trunk ("打開"/"關閉") -> sidestep laterally to side door instead of popping hood!
                lock.withLock {
                    doorHoldElapsedSec = 0.0
                    doorHoldSawPrompt = false
                }
                tgtLx = openSideSteer * 0.72
                tgtLy = -0.35
                tgtRx = 0.0; tgtRy = 0.0
                buttonsMask = 0
                fsmOverride = "ENTER_CAR_SIDESTEP_HOOD"
            } else if vehClose {
                let (holdTri, waitingAnim, unwedgeNow, unwedgeSign): (Bool, Bool, Bool, Double) = lock.withLock {
                    // Rule 2B: While inside the car-entry animation / 12s shield, NEVER re-press △ (prevents get-in -> get-out loop!).
                    // Exception: if `△ 勾門鎖` is STILL visibly on screen >=1.2s after our previous △ release, the prior hold missed!
                    let promptStillWaitingRetry = isLockedDoorMenuNow && (doorTriCompletedTs > 0 && (nowTs - doorTriCompletedTs) >= 1.2)
                    if promptStillWaitingRetry {
                        carTransitionTriBlockUntilTs = 0.0
                        doorTriCompletedTs = 0.0
                    }
                    if nowTs < carTransitionTriBlockUntilTs {
                        doorHoldElapsedSec = 0.0
                        doorHoldSawPrompt = false
                        return (false, true, false, doorUnwedgeSign)
                    }
                    if nowTs < doorUnwedgeUntilTs {
                        return (false, false, true, doorUnwedgeSign)
                    }
                    doorHoldElapsedSec += dtStep
                    if isLockedDoorMenuNow || s1.qte == .doorPrompt {
                        doorHoldSawPrompt = true
                    }
                    let ringAppearedEarly = (doorHoldElapsedSec >= 0.25 && ruleHints.redGlowRatio >= 0.010)
                    // When GTA 6 accepts `△ 勾門鎖` (~0.50-0.85s), the prompt text vanishes as Slim-Jim pull-out begins!
                    // Only trigger early completion if we ACTUALLY saw the door prompt during this hold.
                    let rawPromptGoneAfterHold = doorHoldSawPrompt && (doorHoldElapsedSec >= 0.50)
                        && !isLockedDoorMenuNow && (s1.qte != .doorPrompt)
                    let targetHoldSec: Double = isLockedDoorMenuNow ? 1.15 : 1.25
                    if doorHoldElapsedSec < targetHoldSec && !ringAppearedEarly && !rawPromptGoneAfterHold {
                        return (true, false, false, doorUnwedgeSign)
                    } else {
                        // Completed full △ hold -> record `doorTriCompletedTs` & arm 6.5s guard window (#219):
                        // 0.80s later (or immediately if minimap hides), `QTE_HOTWIRE_R` proactively probes `(R)`!
                        doorHoldElapsedSec = 0.0
                        doorHoldSawPrompt = false
                        doorTriCompletedTs = nowTs
                        hotwireCooldownUntilTs = 0.0
                        carTransitionTriBlockUntilTs = max(carTransitionTriBlockUntilTs, nowTs + 6.5)
                        doorHoldCycleCount += 1
                        if doorHoldCycleCount >= 2 {
                            doorHoldCycleCount = 0
                            doorUnwedgeSign = -doorUnwedgeSign
                            doorUnwedgeUntilTs = nowTs + 6.5 + 0.60
                        }
                        return (false, true, false, doorUnwedgeSign)
                    }
                }
                if waitingAnim {
                    // Wait calmly with ZERO movement & ZERO △ during GTA car-door entry animation!
                    tgtLx = 0.0; tgtLy = 0.0
                    tgtRx = 0.0; tgtRy = 0.0
                    buttonsMask = 0
                    bypassStickLPF = true
                    fsmOverride = "ENTER_CAR_WAIT_ANIM"
                } else if unwedgeNow {
                    // Short 0.6s lateral step to clear open car doors before next hold cycle!
                    tgtLx = unwedgeSign * 0.60
                    tgtLy = -0.40
                    tgtRx = 0.0; tgtRy = 0.0
                    buttonsMask = 0
                    fsmOverride = "ENTER_CAR_UNWEDGE"
                } else {
                    // Freeze LX=0, LY=0, RX=0, RY=0 & NEVER press □ so GTA 6 radial △ hold completes cleanly!
                    tgtLx = 0.0; tgtLy = 0.0
                    tgtRx = 0.0; tgtRy = 0.0
                    buttonsMask = holdTri ? UInt32(CB_BTN_TRIANGLE) : 0
                    bypassStickLPF = true
                    fsmOverride = holdTri ? "ENTER_CAR_HOLD_TRI" : "ENTER_CAR_RELEASE_TRI"
                }
            } else {
                // Vehicle is still too far (~15m) -> reset △ hold timer and sprint closer (`ONFOOT_APPROACH_CAR`)!
                lock.withLock {
                    doorHoldElapsedSec = 0.0
                }
                if let veh = s1.nearestVehicle {
                    let aimErr = max(-1.0, min(1.0, (veh.cx - 0.5) * 2.0))
                    tgtLx = max(-0.80, min(0.80, aimErr * 0.80))
                    tgtRx = max(-0.28, min(0.28, aimErr * 0.28))
                    tgtLy = -0.92
                    buttonsMask = UInt32(CB_BTN_CROSS) // Sprint toward car door!
                } else {
                    tgtLx = (s1.depthClearanceCenter < 0.26) ? openSideSteer * 0.65 : 0.0
                    tgtRx = 0.0 // Walk forward so follow-cam naturally aligns instead of spinning R-stick!
                    tgtLy = -0.84
                    buttonsMask = 0
                }
                fsmOverride = "ONFOOT_APPROACH_CAR"
            }
        }
        // --- Priority 6: Stuck Recovery (>2.5s low motion) -> Launch Forward if Clear, else Reverse L2 + Steer Open ---
        else if reverseActive && !isMuted(isInVehicle ? "STUCK_REVERSE" : "STUCK_ONFOOT_UNSTUCK") {
            if isInVehicle {
                let liftSign: Double = lock.withLock { invertCameraPitchYFlag ? 1.0 : -1.0 }
                if s1.depthClearanceCenter >= 0.26 {
                    // Forward path is clear (e.g. parked on road/shoulder with top-down camera) -> press R2 gas to roll & auto-align chase cam!
                    tgtLx = ruleHints.gpsDetected ? max(-0.85, min(0.85, navHint)) : (revSteer * 0.45)
                    tgtLy = 0.0
                    tgtRx = 0.0
                    tgtRy = liftSign * 0.45
                    tgtR2 = 0.78
                    tgtL2 = 0.0
                } else {
                    tgtLx = revSteer
                    tgtLy = 0.0
                    tgtRx = 0.0
                    tgtRy = 0.0
                    tgtR2 = 0.0
                    tgtL2 = 0.86 // reverse out of front obstacle
                }
                buttonsMask = 0
                fsmOverride = "STUCK_REVERSE"
            } else {
                // On foot stuck/wedged at wall corner (#208): NEVER trust near-depth `clearC < 0.22` (low-contrast wall false clearC=0.56..0.67);
                // unconditionally walk backward + strafe + turn camera toward open side to break free within 1.2s!
                tgtLx = openSideSteer * 0.80
                tgtLy = 0.85
                tgtRx = openSideSteer * 0.35
                tgtRy = 0.0
                tgtR2 = 0.0
                tgtL2 = 0.0
                buttonsMask = 0
                fsmOverride = "STUCK_ONFOOT_UNSTUCK"
            }
        }
        // --- Priority 7: Safe Stop / Hold Position S2 Goal ---
        else if s2.activeNode.id == "safe_stop" || s2.activeNode.id == "hold_position" {
            tgtLx = 0.0; tgtLy = 0.0; tgtRx = 0.0; tgtRy = 0.0
            tgtR2 = 0.0
            tgtL2 = (s2.activeNode.id == "safe_stop" && isInVehicle && s1.motionEma > 0.9) ? 0.72 : 0.0
            buttonsMask = 0
            fsmOverride = "S2_SAFE_STOP"
        }
        // --- Priority 8: Normal S0 Neural Policy + Safety Gates + Mode Guards ---
        else {
            if isInVehicle {
                // Rule 4: ALWAYS block Triangle inside a vehicle unless explicit destination-exit/bail intent!
                if !allowExitVehicleByIntent {
                    buttonsMask &= ~UInt32(CB_BTN_TRIANGLE)
                }
                // Never fire weapon (R1) while cruising
                if s1.state != .inCombat {
                    buttonsMask &= ~UInt32(CB_BTN_R1)
                }

                // Confidence & Risk Safety Gate (Driving) with Upgrade #5: 0-mph Pull-Out Brake Guard!
                // V3 Red-Team calibration: Risk head showed Val overfit (AUROC 0.666); require corroborating near depth
                // (`<0.45`) or extreme risk (`>0.72`) so open highways never suffer phantom hard-brakes!
                let riskGateTriggered = (riskStreakNow >= 3)
                    && (s1.depthClearanceCenter < 0.45 || s0.riskProbCal > 0.72)
                    && !isMuted("RISK_BRAKE_GATE")
                let depthGateTriggered = (s1.depthClearanceCenter < 0.15) && !isMuted("DEPTH_BRAKE_GATE")
                if riskGateTriggered || depthGateTriggered {
                    if s1.motionEma < 2.6 {
                        if !isMuted("PULLOUT_CREEP_GUARD") {
                            // Parked / pulling out of stall: NEVER freeze car with L2! Gently creep & steer open!
                            tgtR2 = min(max(tgtR2, 0.34), 0.42)
                            tgtL2 = 0.0
                            tgtLx = max(-0.92, min(0.92, tgtLx * 0.30 + openSideSteer * 0.70))
                            safetyBrakeActive = false
                            fsmOverride = "PULLOUT_CREEP_GUARD"
                        }
                    } else {
                        // Actively moving vehicle: engage hard L2 >= 210 collision brake!
                        tgtR2 = 0.0
                        tgtL2 = max(tgtL2, 215.0 / 255.0)
                        tgtLx = max(-0.92, min(0.92, tgtLx * 0.35 + openSideSteer * 0.65))
                        safetyBrakeActive = true
                        fsmOverride = riskGateTriggered ? "RISK_BRAKE_GATE" : "DEPTH_BRAKE_GATE"
                    }
                } else {
                    // Low-confidence / High-Surprise OOD caution gate: scale throttle 0.65x & tag high-value RL sample!
                    if s0.actConf < 0.78 || s0.oodConf < 0.55 || v3.highSurpriseOOD {
                        tgtR2 *= 0.65
                        lowConfCaution = true
                        fsmOverride = v3.highSurpriseOOD ? "HIGH_SURPRISE_OOD" : "LOW_CONF_CAUTION"
                    }
                    // Fuse live 60Hz GPS navigation steering (`navHint`) with S0 world-model steering when driving!
                    if ruleHints.gpsDetected {
                        let navSteerClamped = max(-0.92, min(0.92, navHint))
                        tgtLx = max(-0.92, min(0.92, tgtLx * 0.42 + navSteerClamped * 0.58))
                    } else if s1.hasRoad && abs(tgtLx) < 0.14 && abs(s1.roadCenterX) > 0.22 {
                        tgtLx = max(-0.68, min(0.68, tgtLx + s1.roadCenterX * 0.30))
                    }
                    // Note: Spurious low-speed L2 reverse filter & R2 cruise throttle floor now live cleanly in
                    // `V3RuleEngine` (`assist.anti_spurious_reverse` & `assist.cruise_throttle_floor`)!
                }
            } else {
                // On-foot / indoors: STRICTLY lock R2 & L2 unless actively in combat (prevents shooting civilians!)
                if s1.state != .inCombat {
                    tgtR2 = 0.0
                    tgtL2 = 0.0
                    buttonsMask &= ~UInt32(CB_BTN_R1)
                }
                // Assist on-foot find_car / approach_car goals using S1 vehicle box + S0 neural sticks
                if s2.activeNode.id == "approach_car", let veh = s1.nearestVehicle {
                    let aimErr = max(-1.0, min(1.0, (veh.cx - 0.5) * 2.0))
                    tgtLx = max(-0.80, min(0.80, tgtLx * 0.35 + aimErr * 0.65))
                    tgtLy = -0.86
                    tgtRx = max(-0.26, min(0.26, aimErr * 0.26))
                    fsmOverride = "ONFOOT_APPROACH_CAR"
                } else if s2.activeNode.id == "find_car" {
                    // Use V3 Neural Memory Bearing (`mem_hit_prob >= 0.55`) or CPU 32-Slot Object Memory to steer toward remembered car!
                    let v3NeuralBearingDeg: Double? = {
                        guard s0.memHitProb >= 0.55, s0.memTargetBearing.count == 2 else { return nil }
                        return atan2(s0.memTargetBearing[0], s0.memTargetBearing[1]) * 180.0 / Double.pi
                    }()
                    let bestBearingDeg: Double? = v3NeuralBearingDeg
                        ?? ((v3.objMemTargetAgeSec ?? 99) <= 8.0 ? v3.objMemTargetBearingDeg.map(Double.init) : nil)
                    if let bearingDeg = bestBearingDeg {
                        let turnDir = max(-0.75, min(0.75, bearingDeg / 45.0))
                        tgtLx = (s1.depthClearanceCenter < 0.26) ? openSideSteer * 0.65 : turnDir * 0.65
                        tgtLy = (s1.depthClearanceCenter < 0.22) ? 0.0 : -0.82
                        tgtRx = max(-0.28, min(0.28, turnDir * 0.35))
                        fsmOverride = (v3NeuralBearingDeg != nil) ? "ONFOOT_FIND_CAR_V3MEM" : "ONFOOT_FIND_CAR_MEM"
                    } else {
                        // Rule 1: Walk forward 2.6s (RX=0 -> natural follow-cam alignment) + brief gentle 0.8s glance!
                        let cycle = nowTs.truncatingRemainder(dividingBy: 3.4)
                        let glanceSign: Double = (Int(nowTs / 3.4) % 2 == 0) ? 1.0 : -1.0
                        tgtLx = (s1.depthClearanceCenter < 0.26) ? openSideSteer * 0.70 : 0.0
                        tgtLy = (s1.depthClearanceCenter < 0.20) ? -0.35 : -0.86
                        tgtRx = (cycle >= 2.6) ? (glanceSign * 0.26) : 0.0
                        fsmOverride = "ONFOOT_FIND_CAR"
                    }
                } else if s1.depthClearanceCenter < 0.16 {
                    tgtLx = openSideSteer * 0.72
                    tgtLy = -0.35
                    tgtRx = 0.0
                    fsmOverride = "DEPTH_AVOID_ONFOOT"
                } else if s0.actConf < 0.78 || s0.oodConf < 0.55 || v3.highSurpriseOOD {
                    tgtLy *= 0.75
                    lowConfCaution = true
                    fsmOverride = v3.highSurpriseOOD ? "HIGH_SURPRISE_OOD" : "LOW_CONF_CAUTION"
                }
            }
        }

        // --- Item 2 & 3 Core Watchdog Guards + Modular V3RuleEngine Stack (Stage 2 Policy Assist + Stage 3 Hardware Shields) ---
        let isBlockingInteractive = (fsmOverride == "CUTSCENE_HOLD" || fsmOverride == "LOADING_HOLD" || fsmOverride == "BUSTED_HOLD"
            || fsmOverride == "MENU_ESCAPE" || fsmOverride == "MENU_NEEDS_VLM" || fsmOverride == "HARNESS_MARK_SPRAY_MAP"
            || fsmOverride == "HARNESS_SELL_CAR_MENU" || fsmOverride.hasPrefix("QTE_")
            || fsmOverride == "ENTER_CAR_HOLD_TRI" || fsmOverride == "ENTER_CAR_WAIT_ANIM"
            || fsmOverride == "S2_SAFE_STOP")

        if !humanTakeover && !isBlockingInteractive {
            // Item 2a: BAD_INPUT_STALL (pushing against wall / dead input >= 2.5s) -> launch forward if clear, else reverse!
            if v3.badInputStall && !isMuted("BAD_INPUT_STALL") && activeEscapeBeforeArb.0 == nil {
                if isInVehicle {
                    tgtRx = 0.0
                    tgtRy = 0.0
                    if s1.depthClearanceCenter >= 0.24 {
                        tgtLx = ruleHints.gpsDetected ? max(-0.85, min(0.85, navHint)) : (openSideSteer * 0.45)
                        tgtR2 = 0.78
                        tgtL2 = 0.0
                    } else {
                        tgtLx = openSideSteer
                        tgtR2 = 0.0
                        tgtL2 = 0.80
                    }
                } else {
                    // On foot bad-input stall (#208): NEVER trust near-depth `clearC < 0.22`; unconditionally back out + strafe + turn!
                    tgtLx = openSideSteer * 0.80
                    tgtLy = 0.85
                    tgtRx = openSideSteer * 0.35
                    tgtRy = 0.0
                    tgtR2 = 0.0
                    tgtL2 = 0.0
                    buttonsMask = 0
                }
                fsmOverride = "BAD_INPUT_STALL"
            }
            // Item 3a: CAMERA_SPIN_LOOP fallback if walk-align rule is turned off
            if v3.cameraSpinLoop && !isMuted("CAMERA_SPIN_LOOP") {
                tgtRx = 0.0
                if !isInVehicle && s1.depthClearanceCenter > 0.22 {
                    tgtLy = -0.84
                }
                if fsmOverride == "NONE" || fsmOverride == "ONFOOT_FIND_CAR" {
                    fsmOverride = "CAMERA_SPIN_LOOP"
                }
            }
            // Item 3b: CAM_PITCH_TOPDOWN -> smooth RY lift back to flat horizon (on-foot only if driving rear-cam lock active)
            if v3.pitchCorrecting && !isMuted("CAM_PITCH_TOPDOWN") {
                tgtRy = pitchLiftRY
                if fsmOverride == "NONE" {
                    fsmOverride = "CAM_PITCH_TOPDOWN"
                }
            }
        }

        // --- Meta-Watchdog Anti-Rule-Loop Guard (`V3RuleLoopBreaker`) ---
        if !humanTakeover && activeEscapeBeforeArb.0 == nil {
            let newlyBroken: String? = lock.withLock {
                ruleLoopBreaker.observeAndCheck(
                    fsmOverride: fsmOverride,
                    motionEma: s1.motionEma,
                    s1State: s1.state,
                    openSteerSign: openSideSteer,
                    nowTs: nowTs
                )
            }
            if let broken = newlyBroken {
                let escSign = openSideSteer >= 0 ? 1.0 : -1.0
                buttonsMask = 0
                safetyBrakeActive = false
                bypassStickLPF = false
                if isInVehicle {
                    tgtLx = escSign * 0.85
                    tgtLy = 0.0
                    tgtRx = 0.0
                    tgtRy = 0.0
                    tgtR2 = (s1.depthClearanceCenter < 0.30) ? 0.0 : 0.55
                    tgtL2 = (s1.depthClearanceCenter < 0.30) ? 0.68 : 0.0
                } else {
                    tgtLx = escSign * 0.78
                    tgtLy = (s1.depthClearanceCenter < 0.22) ? 0.55 : -0.82
                    tgtRx = 0.0
                    tgtRy = 0.0
                    tgtR2 = 0.0
                    tgtL2 = 0.0
                }
                fsmOverride = "RULE_LOOP_BREAKER:\(broken)"
            }
        }

        // --- MODULAR PLUGGABLE RULE ENGINE (Stage 1 Action Probes + Stage 2 Policy Assists + Stage 3 Hardware Shields) ---
        let isKeyClonerNow = (fsmOverride == "QTE_KEY_CLONER" || keyClonerActive)
        let isLockpickRightNow = !isKeyClonerNow && (fsmOverride == "QTE_HOTWIRE_R" || hotwireRActive
            || s1.qte == .lockpickHotwire || ruleHints.activeQTEType == "lockpick_r" || ruleHints.redGlowRatio > 0.015)
        let (prevExecLyNow, percFired, percShadowed): (Double, [String], [String]) = lock.withLock {
            (Double(lastExecAct16[1]), lastPerceptionRuleFired, lastPerceptionRuleShadowed)
        }
        var ruleAudit: V3RuleAuditSnapshot = .mlOnly
        var zeroRightStickLPF = false
        if !humanTakeover {
            var ruleCtx = V3RuleContext(
                nowTs: nowTs,
                dtStep: dtStep,
                s1: s1,
                s2: s2,
                s0: s0,
                v3: v3,
                corridor: corridor,
                ruleHints: ruleHints,
                navHint: navHint,
                openSideSteer: openSideSteer,
                isInVehicle: isInVehicle,
                isActiveMotionGoal: isActiveMotionGoal,
                isBlockingInteractive: isBlockingInteractive,
                isLockpickHotwire: isLockpickRightNow,
                isLockpickLeft: (fsmOverride == "QTE_LOCKPICK_L"),
                isKeyCloner: isKeyClonerNow,
                allowExitVehicleByIntent: allowExitVehicleByIntent,
                triTransitionBlocked: triTransitionBlocked,
                recentlyInVehicle: recentlyInVehicle,
                lowConfCaution: lowConfCaution,
                safetyBrakeActive: safetyBrakeActive,
                prevExecLy: prevExecLyNow,
                isMuted: isMuted
            )
            var envelope = V3ActionEnvelope(
                lx: tgtLx, ly: tgtLy, rx: tgtRx, ry: tgtRy,
                r2: tgtR2, l2: tgtL2,
                buttonsMask: buttonsMask,
                fsmOverride: fsmOverride,
                bypassStickLPF: bypassStickLPF,
                zeroRightStickLPF: false,
                needsVLMMenuAssist: needsVLMMenuAssist
            )
            ruleAudit = ruleEngine.evaluateActionPipeline(
                context: &ruleCtx,
                action: &envelope,
                perceptionFired: percFired,
                perceptionShadowed: percShadowed
            )
            tgtLx = envelope.lx
            tgtLy = envelope.ly
            tgtRx = envelope.rx
            tgtRy = envelope.ry
            tgtR2 = envelope.r2
            tgtL2 = envelope.l2
            buttonsMask = envelope.buttonsMask
            fsmOverride = envelope.fsmOverride
            bypassStickLPF = envelope.bypassStickLPF
            zeroRightStickLPF = envelope.zeroRightStickLPF
            needsVLMMenuAssist = needsVLMMenuAssist || envelope.needsVLMMenuAssist
        }

        // --- Over-Damped Steering / Stick / Trigger Low-Pass Filter ---
        let (fLx, fLy, fRx, fRy, fR2, fL2): (Double, Double, Double, Double, Double, Double) = lock.withLock {
            // Bypass LPF for immediate zero-hold!
            if fsmOverride == "CUTSCENE_HOLD" || fsmOverride == "LOADING_HOLD" || fsmOverride == "BUSTED_HOLD" || fsmOverride == "MENU_ESCAPE" || fsmOverride == "MENU_NEEDS_VLM" {
                smoothedLx = 0; smoothedLy = 0; smoothedRx = 0; smoothedRy = 0; smoothedR2 = 0; smoothedL2 = 0
                return (0, 0, 0, 0, 0, 0)
            }
            // Bypass LPF for precision QTE circular lockpick / hotwire / zero-drift door hold!
            if bypassStickLPF {
                smoothedLx = tgtLx; smoothedLy = tgtLy; smoothedRx = tgtRx; smoothedRy = tgtRy
                smoothedR2 = tgtR2; smoothedL2 = tgtL2
                return (tgtLx, tgtLy, tgtRx, tgtRy, tgtR2, tgtL2)
            }
            let alphaStick = 1.0 - exp(-dtStep / 0.14)
            let slewStick = (safetyBrakeActive ? 4.2 : 2.8) * dtStep
            func stepStick(_ cur: inout Double, _ tgt: Double) -> Double {
                let lpf = cur + (tgt - cur) * alphaStick
                cur += max(-slewStick, min(slewStick, lpf - cur))
                return max(-1.0, min(1.0, cur))
            }
            let outLx = stepStick(&smoothedLx, tgtLx)
            let outLy = stepStick(&smoothedLy, tgtLy)
            let outRx: Double
            let outRy: Double
            if zeroRightStickLPF {
                smoothedRx = 0.0
                smoothedRy = 0.0
                outRx = 0.0
                outRy = 0.0
            } else {
                outRx = stepStick(&smoothedRx, tgtRx)
                outRy = stepStick(&smoothedRy, tgtRy)
            }

            if safetyBrakeActive {
                smoothedR2 = 0.0
                smoothedL2 = max(smoothedL2, tgtL2) // instant brake engagement!
            } else {
                let alphaT = 1.0 - exp(-dtStep / 0.10)
                smoothedR2 += (tgtR2 - smoothedR2) * alphaT
                let maxBrakeStep = (tgtL2 > smoothedL2 ? 5.5 : 8.5) * dtStep
                smoothedL2 += max(-maxBrakeStep, min(maxBrakeStep, tgtL2 - smoothedL2))
                if smoothedL2 < 0.04 { smoothedL2 = 0.0 }
                if smoothedL2 > 0.08 { smoothedR2 = 0.0 }
            }
            return (outLx, outLy, outRx, outRy, max(0.0, min(1.0, smoothedR2)), max(0.0, min(1.0, smoothedL2)))
        }

        let lxInt = Int16(max(-32767.0, min(32767.0, (fLx * 32767.0).rounded())))
        let lyInt = Int16(max(-32767.0, min(32767.0, (fLy * 32767.0).rounded())))
        let rxInt = Int16(max(-32767.0, min(32767.0, (fRx * 32767.0).rounded())))
        let ryInt = Int16(max(-32767.0, min(32767.0, (fRy * 32767.0).rounded())))
        let r2Byte = UInt8(max(0.0, min(255.0, (fR2 * 255.0).rounded())))
        let l2Byte = UInt8(max(0.0, min(255.0, (fL2 * 255.0).rounded())))
        let activeKeys = Self.buttonNamesFromBitmask(buttonsMask)
        let rewardProxy = computeRewardProxy(s1: s1, s0: s0, safetyBrake: safetyBrakeActive, humanTakeover: humanTakeover)

        let explain = String(
            format: "V3[%@|%@] %.1fms | Risk=%.0f%% ActC=%.0f%% OOD=%.0f%% | FSM=%@ → LX=%+d%% R2=%d%% L2=%d%%",
            s2.activeNode.id, s1.state.rawValue, totalAneMs,
            s0.riskProbCal * 100, s0.actConf * 100, s0.oodConf * 100,
            fsmOverride,
            Int((fLx * 100).rounded()),
            Int((fR2 * 100).rounded()),
            Int((fL2 * 100).rounded())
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
            fsmOverride: fsmOverride,
            safetyBrakeActive: safetyBrakeActive,
            lowConfCaution: lowConfCaution,
            needsVLMMenuAssist: needsVLMMenuAssist,
            humanTakeover: humanTakeover,
            totalAneMs: totalAneMs,
            rewardProxy: rewardProxy,
            explanationZh: explain,
            timestampSec: nowTs,
            v3: v3,
            ruleAudit: ruleAudit,
            modelVersion: modelVersionTag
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
        guard let arr, arr.count > 0 else { return fallback }
        return Double(arr.dataPointer.bindMemory(to: Float16.self, capacity: arr.count)[0])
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

    /// Generates lightweight 72x128 CPU-only `CGImage` previews ASYNCHRONOUSLY on a userInteractive queue
    /// on EVERY ANE inference frame (~50–60 FPS, guarded solely by `!previewInFlight`, 0% Metal GPU)
    /// and pushes directly to `CALayer.contents` via `previewRelay` with ZERO SwiftUI redraw storm!
    private func maybeUpdateCPUPreviews(visOut: MLFeatureProvider) {
        let shouldRender: Bool = lock.withLock {
            previewTickCounter += 1
            guard !previewInFlight else { return false }
            previewInFlight = true
            return true
        }
        guard shouldRender else { return }

        let depArr = visOut.featureValue(for: "depth")?.multiArrayValue
        let semArr = visOut.featureValue(for: "sem_logits")?.multiArrayValue
        let pw = Self.semW / 2 // 128
        let ph = Self.semH / 2 // 72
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
                    x &+= 2
                }
                y &+= 2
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
                    x &+= 2
                }
                y &+= 2
            }
        }

        let hasDep = (depArr != nil)
        let cs = colorSpace
        let wantOverlay = previewRelay.hasOverlaySubscribers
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
