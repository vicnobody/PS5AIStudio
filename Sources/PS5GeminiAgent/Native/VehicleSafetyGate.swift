import Foundation

/// Minimal Jev snapshot fields consumed by the vehicle safety gate.
public struct VehicleGateJev: Sendable {
    public var sceneState: String
    public var routeChoice: String
    public init(sceneState: String, routeChoice: String) {
        self.sceneState = sceneState
        self.routeChoice = routeChoice
    }
}

/// Every piece of external state `NativeChiakiSession.evaluateVehicleSafetyEvidence()` reads, as plain values.
/// `lastJev == nil` is represented by `lastJev: nil`.
public struct VehicleGateInputs: Sendable {
    public var lockedBranchID: String = "auto"
    public var nowTs: TimeInterval = 0
    public var redGlowRatio: Double = 0
    public var squarePinkRatio: Double = 0
    public var curriculumEngineStarted: Bool = false
    public var curriculumLastSeatedAt: TimeInterval = 0
    public var isQTEActive: Bool = false
    public var leftCrackingActive: Bool = false    // leftCrackingMode != .none
    public var rightCrackingActive: Bool = false   // rightCrackingMode != .none
    public var cachedVisionScene: String = "unknown"
    public var lastANE: ANEPerceptionResult = .empty
    public var localMetaObservation: String = ""
    public var lastFreshVisionSceneTime: TimeInterval = 0
    public var lastJev: VehicleGateJev? = nil
    public var swiftS0Mode: String = "standby"
    public var swiftS0ModeConf: Double = 0
    public var currentSituation: GameplaySituation = .roaming
    public var lastDrivingLatched: Bool = false
    public var lastConfirmedDrivingTime: TimeInterval = 0
    public var latestSwiftS0MotionEnergy: Double = 0.05
    public var moduleToggles: ModuleToggleConfig = ModuleToggleConfig()

    public init() {}
}

public enum VehicleSafetyGate {
    /// Pure, logic-for-logic extraction of `NativeChiakiSession.evaluateVehicleSafetyEvidence()`.
    @_optimize(none)
    public static func evaluate(_ i: VehicleGateInputs) -> (score: Double, confirmedDriving: Bool, summary: String) {
        let lockedBranchID = i.lockedBranchID
        let nowTs = i.nowTs
        let lastANE = i.lastANE
        let cachedVisionScene = i.cachedVisionScene
        let localMetaObservation = i.localMetaObservation
        let lastJev = i.lastJev
        let moduleToggles = i.moduleToggles
        let currentSituation = i.currentSituation
        let curriculumEngineStarted = i.curriculumEngineStarted
        let curriculumLastSeatedAt = i.curriculumLastSeatedAt
        let isQTEActive = i.isQTEActive
        let leftCrackingActive = i.leftCrackingActive
        let rightCrackingActive = i.rightCrackingActive
        let lastFreshVisionSceneTime = i.lastFreshVisionSceneTime
        let latestSwiftS0MotionEnergy = i.latestSwiftS0MotionEnergy
        let swiftS0Mode = i.swiftS0Mode
        let swiftS0ModeConf = i.swiftS0ModeConf
        let lastDrivingLatched = i.lastDrivingLatched
        let lastConfirmedDrivingTime = i.lastConfirmedDrivingTime
        if lockedBranchID == AgentBranch.driving.rawValue || lockedBranchID == AgentBranch.wantedEvasion.rawValue {
            return (1.0, true, "手動鎖定載具")
        }
        if lockedBranchID == AgentBranch.onFootCV.rawValue {
            return (-1.0, false, "手動鎖定步行")
        }
        var score: Double = 0.0
        var reasons: [String] = []

        // 1. Strict centered ego-vehicle check (calibrated to GTA 6 3rd-person car + large truck/van geometry)
        //    NEVER treat a truck being lockpicked from outside as "already driving"!
        let liveCVNow = (redGlowRatio: i.redGlowRatio, squarePinkRatio: i.squarePinkRatio)
        let recentlySeatedOrRunning = curriculumEngineStarted || (curriculumLastSeatedAt > 0 && (nowTs - curriculumLastSeatedAt) <= 8.0)
        let alreadyDriving = lastDrivingLatched || (lastConfirmedDrivingTime > 0 && (nowTs - lastConfirmedDrivingTime) <= 4.5)
        let isStationaryScene = latestSwiftS0MotionEnergy < 0.025
        let obsLower = localMetaObservation.lowercased()
        let vlmSaysQTEOrUnlocking = obsLower.contains("解鎖") || obsLower.contains("旋轉右搖桿") || obsLower.contains("轉動右搖桿")
            || obsLower.contains("勾鎖") || obsLower.contains("開鎖") || obsLower.contains("撬鎖")
            || obsLower.contains("lockpick") || obsLower.contains("slim jim") || obsLower.contains("hotwire")
            || obsLower.contains("方塊") || obsLower.contains("按□") || obsLower.contains("掙脫")
        let obsEarly = localMetaObservation
        let vlmDrivingEarly = obsEarly.contains("正在駕駛") || obsEarly.contains("正駕駛")
            || obsEarly.contains("駕駛一輛") || obsEarly.contains("駕駛汽車")
            || obsEarly.contains("正在開車") || obsEarly.contains("駕駛座")
            || obsEarly.contains("方向盤") || obsEarly.contains("車內")
        let vlmConfirmsInCarDriving = vlmDrivingEarly && !lastANE.characterDetected && !vlmSaysQTEOrUnlocking
        let lockpickingOutside = isQTEActive
            || leftCrackingActive
            || rightCrackingActive
            || cachedVisionScene == "cracking_minigame"
            || (isStationaryScene && vlmSaysQTEOrUnlocking)
            || (!vlmConfirmsInCarDriving && (!recentlySeatedOrRunning && (!alreadyDriving || isStationaryScene)) && liveCVNow.redGlowRatio >= 0.010)
            || ((!recentlySeatedOrRunning && (!alreadyDriving || isStationaryScene)) && liveCVNow.squarePinkRatio >= 0.009)
        if lockpickingOutside {
            return (-1.0, false, "🔓 撬車門開鎖/QTE 中（專心解鎖，禁切駕駛/禁R2L2）")
        }
        let hasCenteredEgoCar = lastANE.detectedObjects.contains { obj in
            let cx = obj.x + obj.w * 0.5
            let standardCar = obj.isVehicle && obj.w >= 0.22 && obj.w <= 0.74 && obj.h >= 0.16 && cx >= 0.34 && cx <= 0.66 && obj.y >= 0.42 && obj.y2 >= 0.84
            let largeTruckOrVan = obj.isVehicle && obj.w >= 0.38 && obj.w <= 0.90 && obj.h >= 0.48 && cx >= 0.30 && cx <= 0.70 && obj.y2 >= 0.88
            // Off-axis 90° sideways camera protection: when already seated/driving, a broadside car fills w=0.44..0.98!
            let sidewaysSeatedCar = (alreadyDriving || recentlySeatedOrRunning)
                && obj.isVehicle && obj.w >= 0.44 && obj.h >= 0.24 && cx >= 0.20 && cx <= 0.80 && obj.y2 >= 0.72
            return standardCar || largeTruckOrVan || sidewaysSeatedCar
        }
        if hasCenteredEgoCar {
            score += 0.52
            reasons.append("YOLO載具")
        }

        // 2. Standing protagonist check (Vision human + YOLO person near center)
        // HARD VETO: If the standing protagonist is clearly visible outside in the center frame,
        // we are ON FOOT even if a giant bus/SUV fills the background behind Jason!
        // When a large centered ego car IS present, tighten the center band (0.38..0.62, h>=0.36) so
        // companion Lucia entering the passenger door or sidewalk pedestrians never false-veto driving!
        let standingProtagonist = lastANE.characterDetected
            && (hasCenteredEgoCar
                ? (lastANE.characterBoxH >= 0.36 && lastANE.characterCenterX >= 0.38 && lastANE.characterCenterX <= 0.62)
                : (lastANE.characterBoxH >= 0.24 && lastANE.characterCenterX >= 0.28 && lastANE.characterCenterX <= 0.72))
        if standingProtagonist {
            score -= 0.75
            reasons.append("站立主角硬否決")
        }

        // S1 Semantic Veto against parked-truck false-driving:
        // When Jason is standing behind/beside a parked truck (occluded from YOLO), YOLO sees a huge truck
        // and reports cvMode="driving", while BOTH S1 models (d1-omni-600M + Qwen2.5-VL-3B) clearly see he is
        // on foot outside a parked vehicle! Let S1 veto false "driving" so he walks around & presses △ to board!
        let vlmSaysOutsideParkedCar = !vlmDrivingEarly && (
            obsEarly.contains("停著的") || obsEarly.contains("停着的") || obsEarly.contains("靠近車門")
            || obsEarly.contains("按△上車") || obsEarly.contains("步行時") || obsEarly.contains("步行狀態")
            || obsEarly.contains("正在步行")
        )
        if (lastANE.cvMode == "driving" || hasCenteredEgoCar)
            && (lastANE.characterDetected || isStationaryScene)
            && vlmSaysOutsideParkedCar
            && (lastJev?.sceneState == "on_foot" || lastJev == nil) {
            return (-0.85, false, "👁️ S1否決停放車輛誤判駕駛（實為車外步行）")
        }

        // 3. ANE CV mode
        if lastANE.cvMode == "driving" {
            score += 0.28
            reasons.append("ANE駕駛")
        } else if moduleToggles.enableMenuCutsceneGate && lastANE.cvMode == "menu_or_cutscene" {
            let isLetterbox = (lastANE.cvModeReason == "cinematic_letterbox")
            let aneMenuFalsePositive = !isLetterbox && (lastANE.detectedObjects.count >= 2 || latestSwiftS0MotionEnergy > 0.015)
            if !aneMenuFalsePositive {
                score -= 0.45
                reasons.append(isLetterbox ? "電影黑邊" : "選單畫面")
            }
        }

        // 4. Swift S0 mode classifier (causal-optimized)
        if moduleToggles.enableSwiftS0 {
            if swiftS0Mode == "driving" && swiftS0ModeConf >= 0.60 {
                score += 0.28
                reasons.append("S0駕駛")
            } else if swiftS0Mode == "on_foot" && swiftS0ModeConf >= 0.65 {
                score -= 0.28
                reasons.append("S0步行")
            }
        }

        // 5. Jev & cached vision scene
        let freshVisionDriving = (nowTs - lastFreshVisionSceneTime) < 4.5 && cachedVisionScene == "driving"
        let jevDrivingSignal = (currentSituation == .drivingCruising)
            || (lastJev?.sceneState == "driving")
            || (lastJev?.routeChoice == "fast_driving_cv")
        if freshVisionDriving || jevDrivingSignal {
            score += 0.22
            reasons.append("Jev駕駛")
        }

        // 6. Local VLM semantic confirmation (Qwen2.5-VL-3B updates every ~5s)
        // CRITICAL: While already latched in driving, ignore stale VLM on-foot text unless real-time 60Hz standingProtagonist is also seen!
        let obs = localMetaObservation
        let vlmDrivingSignal = obs.contains("正在駕駛") || obs.contains("正駕駛")
            || obs.contains("駕駛一輛") || obs.contains("駕駛汽車")
            || obs.contains("正在開車") || obs.contains("駕駛座")
            || obs.contains("方向盤") || obs.contains("車內")
        let vlmOnFootSignal = !vlmDrivingSignal && (obs.contains("步行") || obs.contains("走路") || obs.contains("站") || obs.contains("人行道") || obs.contains("牆邊") || obs.contains("徒步"))
        if vlmDrivingSignal {
            score += 0.34
            reasons.append("VLM駕駛")
        } else if vlmOnFootSignal && (!lastDrivingLatched || standingProtagonist) {
            score -= 0.34
            reasons.append("VLM步行")
        }

        // Asymmetric hysteresis: enter driving >= +0.55 (NEVER if standingProtagonist!), stay driving while score >= -0.32 && !standingProtagonist
        let recentlyConfirmed = lastConfirmedDrivingTime > 0 && (nowTs - lastConfirmedDrivingTime) < 4.5
        let confirmed: Bool
        if standingProtagonist {
            confirmed = false
        } else if lastDrivingLatched || recentlyConfirmed {
            confirmed = score >= -0.32
        } else {
            confirmed = score >= 0.55
        }
        let summary = reasons.isEmpty ? "無明確載具訊號" : reasons.prefix(3).joined(separator: "+")
        return (score, confirmed, summary)
    }
}
