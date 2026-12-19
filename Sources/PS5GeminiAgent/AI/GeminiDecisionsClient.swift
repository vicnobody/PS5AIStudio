import Foundation

public struct JevDebugSnapshot: Identifiable, Sendable {
    public let id: UUID
    public let step: Int
    public let timestamp: String
    public let isLocal: Bool
    public let endpoint: String
    public let model: String
    public let latencyMs: Int
    public let sentImageCount: Int
    public let sentImageBytes: Int
    public let questionCount: Int
    public let questionNames: [String]
    public let inputPromptText: String
    public let inputQuestionsJSON: String
    public let inputImageJPEG: Data
    public let rawResponseJSON: String
}

public struct JevDecisionMetadata: Codable, Equatable, Sendable {
    public let sceneState: String
    public let throttleChoice: String
    public let throttleConfidence: Double
    public let steerChoice: String
    public let steerConfidence: Double
    public let obstacleChoice: String
    public let obstacleConfidence: Double
    public let situationChoice: String
    public let situationLabel: String
    public let situationConfidence: Double
    public let intentChoice: String
    public let intentLabel: String
    public let intentConfidence: Double
    public let expectedBenefitChoice: String
    public let expectedBenefitLabel: String
    public let expectedBenefitConfidence: Double
    public let routeChoice: String          // "fast_driving_cv" | "local_general_cv" | "combat_action" | "qte_reflex" | "ps5_home_nav" | "escalate_cloud"
    public let routeConfidence: Double
    public let activityChoice: String       // GameplaySituation.rawValue
    public let activityConfidence: Double
    public let perceptionHzChoice: String   // "30hz_urgent" | "10hz_normal" | "5hz_idle" | "0hz_menu_ocr"
    public let moveChoice: String
    public let moveConfidence: Double
    public let buttonChoice: String
    public let buttonConfidence: Double
    public let holdChoice: String
    public let moveProbabilities: [String: Double]
    public let buttonProbabilities: [String: Double]
    public let dynamicAnswers: [DynamicJevAnswer]
    public let analogOutput: DrivingPhysicsGuard.AnalogControllerOutput
    // Multi-Tier Hierarchical Jev Decision Tree (Jev L1 -> Jev L2 Cascade)
    public let activeCLChoice: String
    public let activeCLConfidence: Double
    public let protagonistVisibleChoice: String   // "on_foot_visible" | "inside_vehicle" | "not_visible_menu"
    public let protagonistVisibleConfidence: Double
    public let jevL2Domain: String
    public let jevL2QuestionSummary: String
    public let jevL2ActionChoice: String
    public let jevL2Confidence: Double
    public let jevL2LatencyMs: Int
    // 4-Layer Architecture: Jev Target FSM & Canonical Preset Micro-Goal (dynamically pruned by UI toggles)
    public let targetFSMChoice: String
    public let microGoalID: String
    public let microGoalLabelZh: String

    public init(
        sceneState: String,
        throttleChoice: String,
        throttleConfidence: Double,
        steerChoice: String,
        steerConfidence: Double,
        obstacleChoice: String,
        obstacleConfidence: Double,
        situationChoice: String,
        situationLabel: String,
        situationConfidence: Double,
        intentChoice: String,
        intentLabel: String,
        intentConfidence: Double,
        expectedBenefitChoice: String,
        expectedBenefitLabel: String,
        expectedBenefitConfidence: Double,
        routeChoice: String,
        routeConfidence: Double,
        activityChoice: String,
        activityConfidence: Double,
        perceptionHzChoice: String,
        moveChoice: String,
        moveConfidence: Double,
        buttonChoice: String,
        buttonConfidence: Double,
        holdChoice: String,
        moveProbabilities: [String: Double],
        buttonProbabilities: [String: Double],
        dynamicAnswers: [DynamicJevAnswer],
        analogOutput: DrivingPhysicsGuard.AnalogControllerOutput,
        activeCLChoice: String = ContextLibraryID.gta6OnFoot.rawValue,
        activeCLConfidence: Double = 0.0,
        protagonistVisibleChoice: String = "on_foot_visible",
        protagonistVisibleConfidence: Double = 0.0,
        jevL2Domain: String = ContextLibraryID.gta6OnFoot.jevL2DomainZh,
        jevL2QuestionSummary: String = "move+interact_button",
        jevL2ActionChoice: String = "none",
        jevL2Confidence: Double = 0.0,
        jevL2LatencyMs: Int = 0,
        targetFSMChoice: String = "on_foot",
        microGoalID: String = "walk_scan_for_car",
        microGoalLabelZh: String = "轉動視角尋找路邊車輛"
    ) {
        self.sceneState = sceneState
        self.throttleChoice = throttleChoice
        self.throttleConfidence = throttleConfidence
        self.steerChoice = steerChoice
        self.steerConfidence = steerConfidence
        self.obstacleChoice = obstacleChoice
        self.obstacleConfidence = obstacleConfidence
        self.situationChoice = situationChoice
        self.situationLabel = situationLabel
        self.situationConfidence = situationConfidence
        self.intentChoice = intentChoice
        self.intentLabel = intentLabel
        self.intentConfidence = intentConfidence
        self.expectedBenefitChoice = expectedBenefitChoice
        self.expectedBenefitLabel = expectedBenefitLabel
        self.expectedBenefitConfidence = expectedBenefitConfidence
        self.routeChoice = routeChoice
        self.routeConfidence = routeConfidence
        self.activityChoice = activityChoice
        self.activityConfidence = activityConfidence
        self.perceptionHzChoice = perceptionHzChoice
        self.moveChoice = moveChoice
        self.moveConfidence = moveConfidence
        self.buttonChoice = buttonChoice
        self.buttonConfidence = buttonConfidence
        self.holdChoice = holdChoice
        self.moveProbabilities = moveProbabilities
        self.buttonProbabilities = buttonProbabilities
        self.dynamicAnswers = dynamicAnswers
        self.analogOutput = analogOutput
        self.activeCLChoice = activeCLChoice
        self.activeCLConfidence = activeCLConfidence
        self.protagonistVisibleChoice = protagonistVisibleChoice
        self.protagonistVisibleConfidence = protagonistVisibleConfidence
        self.jevL2Domain = jevL2Domain
        self.jevL2QuestionSummary = jevL2QuestionSummary
        self.jevL2ActionChoice = jevL2ActionChoice
        self.jevL2Confidence = jevL2Confidence
        self.jevL2LatencyMs = jevL2LatencyMs
        self.targetFSMChoice = targetFSMChoice
        self.microGoalID = microGoalID
        self.microGoalLabelZh = microGoalLabelZh
    }
}

/// Canonical Preset Micro-Goals selectable by Local Jev (replaces free-text VLM micro-goal hallucinations).
public struct JevPresetMicroGoal: Sendable {
    public let id: String
    public let fsm: String      // "on_foot" | "driving" | "interact_qte" | "menu_cutscene" | "combat" | "wanted_evasion"
    public let labelZh: String
    public let criterion: String

    public static let catalog: [JevPresetMicroGoal] = [
        // on_foot
        JevPresetMicroGoal(id: "walk_scan_for_car", fsm: "on_foot", labelZh: "轉動視角尋找路邊車輛", criterion: "On foot, no nearby car visible -> pan camera to find a roadside vehicle"),
        JevPresetMicroGoal(id: "walk_approach_car_left", fsm: "on_foot", labelZh: "往左前方靠近車門", criterion: "On foot, target parked car is to the left -> walk left toward door"),
        JevPresetMicroGoal(id: "walk_approach_car_right", fsm: "on_foot", labelZh: "往右前方靠近車門", criterion: "On foot, target parked car is to the right -> walk right toward door"),
        JevPresetMicroGoal(id: "walk_approach_car_center", fsm: "on_foot", labelZh: "往前直走靠近車門", criterion: "On foot, target parked car is straight ahead -> walk forward to door"),
        JevPresetMicroGoal(id: "walk_board_vehicle", fsm: "on_foot", labelZh: "已到車旁準備按△上車", criterion: "On foot right next to car door -> press Triangle to enter vehicle"),
        JevPresetMicroGoal(id: "walk_follow_gps", fsm: "on_foot", labelZh: "步行沿小地圖導航線前進", criterion: "On foot with active GPS route -> walk along minimap route"),
        JevPresetMicroGoal(id: "walk_detour_obstacle", fsm: "on_foot", labelZh: "繞開前方障礙物或圍欄", criterion: "On foot blocked by wall, fence, or stuck -> step aside and detour"),
        // driving
        JevPresetMicroGoal(id: "drive_follow_gps", fsm: "driving", labelZh: "沿小地圖導航線穩健行駛", criterion: "Inside vehicle with GPS route -> drive smoothly following minimap route"),
        JevPresetMicroGoal(id: "drive_cruise_forward", fsm: "driving", labelZh: "沿主幹道直線巡航", criterion: "Inside vehicle, road ahead clear -> cruise forward safely"),
        JevPresetMicroGoal(id: "drive_avoid_left", fsm: "driving", labelZh: "向左閃避前方車輛／障礙", criterion: "Inside vehicle, obstacle ahead and left open -> steer left to avoid"),
        JevPresetMicroGoal(id: "drive_avoid_right", fsm: "driving", labelZh: "向右閃避前方車輛／障礙", criterion: "Inside vehicle, obstacle ahead and right open -> steer right to avoid"),
        JevPresetMicroGoal(id: "drive_reverse_unstuck", fsm: "driving", labelZh: "倒車轉向脫困", criterion: "Inside vehicle blocked/stuck against wall -> reverse and turn"),
        JevPresetMicroGoal(id: "drive_stop_hold", fsm: "driving", labelZh: "減速停車等待", criterion: "Inside vehicle, imminent traffic/intersection hazard -> brake and hold"),
        // interact_qte
        JevPresetMicroGoal(id: "qte_mash_square", fsm: "interact_qte", labelZh: "連按□互動／拉路人", criterion: "Center prompt requires mashing Square"),
        JevPresetMicroGoal(id: "qte_lockpick_r", fsm: "interact_qte", labelZh: "右搖桿360°勾鎖找紅光", criterion: "Lockpick / ignition ring visible -> sweep R-stick to find red glow"),
        JevPresetMicroGoal(id: "qte_press_prompt", fsm: "interact_qte", labelZh: "依畫面中間提示按下互動鍵", criterion: "Center interactive button prompt visible -> press suggested button"),
        // menu_cutscene
        JevPresetMicroGoal(id: "menu_close_return", fsm: "menu_cutscene", labelZh: "關閉選單返回遊戲", criterion: "Inside pause/map/PS5 menu -> back out safely to gameplay"),
        JevPresetMicroGoal(id: "menu_set_waypoint", fsm: "menu_cutscene", labelZh: "開地圖設定導航點", criterion: "Full-screen map open -> place GPS waypoint and exit"),
        JevPresetMicroGoal(id: "cutscene_wait_mute", fsm: "menu_cutscene", labelZh: "過場動畫靜音等待", criterion: "Cutscene or dialogue active -> zero all controls and wait"),
        // combat (pruned when enableFSMCombat == false)
        JevPresetMicroGoal(id: "combat_take_cover", fsm: "combat", labelZh: "找掩體規避槍火", criterion: "Under gunfire -> press R1 for cover"),
        JevPresetMicroGoal(id: "combat_engage", fsm: "combat", labelZh: "舉槍反擊威脅目標", criterion: "Active combat sightline -> aim and shoot threat"),
        // wanted_evasion (pruned when enableFSMWantedEvasion == false)
        JevPresetMicroGoal(id: "wanted_escape_high_speed", fsm: "wanted_evasion", labelZh: "高速甩開警車視線", criterion: "Wanted stars active -> speed away from police search radius")
    ]

    public static func label(for id: String) -> String {
        catalog.first(where: { $0.id == id })?.labelZh ?? id
    }

    public static func defaultGoal(for fsm: String) -> JevPresetMicroGoal {
        catalog.first(where: { $0.fsm == fsm }) ?? catalog[0]
    }
}

public final class GeminiDecisionsClient: @unchecked Sendable {
    public let apiKey: String
    public let model: String
    public let resolution: String
    public let endpointURL: URL?
    private let session: URLSession

    public var isLocalEndpoint: Bool {
        model.lowercased().hasPrefix("local-") || model.lowercased().contains("d1-omni")
    }

    public init(
        apiKey: String = "",
        model: String = "gemini-decision-2",
        resolution: String = "medium",
        endpointURL: URL? = nil,
        session: URLSession = .shared
    ) {
        self.apiKey = apiKey
        self.model = model
        self.resolution = resolution
        self.endpointURL = endpointURL
        self.session = session
    }

    /// Parallel Multi-Question Jev (`gemini-decision-2` Cloud OR `local-d1-omni-600m` Local Apple M4 MLX) call:
    /// Asks `scene`, `throttle`, `steer`, `obstacle`, `button`, `situation`, `intent`, and `expected_benefit` IN PARALLEL
    /// in ONE single forward pass (0 output tokens).
    /// Dynamically prunes Jev choice options based on persistent UI `ModuleToggleConfig` so disabled FSMs/Cloud
    /// can NEVER be chosen by Jev, and injects canonical `target_fsm` + `micro_goal` questions.
    public static func applyTogglePruning(to base: [String: Any], toggles: ModuleToggleConfig, preferredFSM: String? = nil) -> [String: Any] {
        var out = base

        func filterCriteria(key: String, allow: (String) -> Bool) {
            guard var q = out[key] as? [String: Any],
                  let crit = q["criteria"] as? [String: String] else { return }
            let kept = crit.filter { allow($0.key) }
            if kept.count >= 2 {
                q["criteria"] = kept
                out[key] = q
            } else {
                out.removeValue(forKey: key)
            }
        }

        filterCriteria(key: "active_cl") { choice in
            switch choice {
            case "gta6_driving": return toggles.enableFSMDriving
            case "gta6_on_foot": return toggles.enableFSMOnFoot
            case "gta6_combat": return toggles.enableFSMCombat
            case "gta6_qte_lockpick": return toggles.enableFSMInteractQTE && toggles.enableP1QTE
            case "gta6_map_menu", "ps5_home_menu": return toggles.enableFSMMenuCutscene && toggles.enableMenuCutsceneGate
            default: return true
            }
        }
        filterCriteria(key: "route") { choice in
            switch choice {
            case "fast_driving_cv": return toggles.enableFSMDriving
            case "local_general_cv": return toggles.enableFSMOnFoot
            case "combat_action": return toggles.enableFSMCombat
            case "qte_reflex": return toggles.enableFSMInteractQTE && toggles.enableP1QTE
            case "ps5_home_nav": return toggles.enableFSMMenuCutscene && toggles.enableMenuCutsceneGate
            case "escalate_cloud": return toggles.enableCloudS3Auditor
            default: return true
            }
        }
        filterCriteria(key: "scene") { choice in
            switch choice {
            case "driving", "flying": return toggles.enableFSMDriving
            case "on_foot": return toggles.enableFSMOnFoot
            case "combat": return toggles.enableFSMCombat
            case "cracking_minigame": return toggles.enableFSMInteractQTE && toggles.enableP1QTE
            case "menu_or_cutscene": return toggles.enableFSMMenuCutscene && toggles.enableMenuCutsceneGate
            default: return true
            }
        }
        filterCriteria(key: "activity") { choice in
            switch choice {
            case "driving_cruising": return toggles.enableFSMDriving
            case "combat_engagement": return toggles.enableFSMCombat
            case "fleeing_pursuit": return toggles.enableFSMWantedEvasion
            case "menu_planning", "cutscene_watching": return toggles.enableFSMMenuCutscene && toggles.enableMenuCutsceneGate
            default: return true
            }
        }

        // Canonical 4-Layer `target_fsm` question (only enabled FSMs!)
        var fsmCriteria: [String: String] = [:]
        if toggles.enableFSMOnFoot {
            fsmCriteria["on_foot"] = "Walking, running, approaching parked car, or exploring on foot"
        }
        if toggles.enableFSMDriving {
            fsmCriteria["driving"] = "Sitting inside car/bike/truck driving along road"
        }
        if toggles.enableFSMInteractQTE && toggles.enableP1QTE {
            fsmCriteria["interact_qte"] = "Center-screen button prompt or lockpick/ignition ring visible"
        }
        if toggles.enableFSMMenuCutscene && toggles.enableMenuCutsceneGate {
            fsmCriteria["menu_cutscene"] = "Full-screen map, pause menu, PS5 Home, or cutscene"
        }
        if toggles.enableFSMCombat {
            fsmCriteria["combat"] = "Active shootout, gunfire threat, or melee combat"
        }
        if toggles.enableFSMWantedEvasion {
            fsmCriteria["wanted_evasion"] = "Police pursuit / wanted stars evasion"
        }
        if fsmCriteria.count >= 2 {
            out["target_fsm"] = [
                "type": "choice",
                "instructions": "Select the single active S0 FSM matching [VLM_OBS] & sensors (only enabled FSMs listed):",
                "criteria": fsmCriteria
            ]
        }

        // Canonical Preset `micro_goal` question (scoped to enabled FSMs; narrowed to preferredFSM if unambiguous!)
        let enabledSet = Set(toggles.enabledFSMNames)
        var goalPool = JevPresetMicroGoal.catalog.filter { enabledSet.contains($0.fsm) }
        if let pref = preferredFSM, enabledSet.contains(pref) {
            let scoped = goalPool.filter { $0.fsm == pref }
            if scoped.count >= 2 {
                goalPool = scoped
            }
        }
        if goalPool.count >= 2 {
            var mgCriteria: [String: String] = [:]
            for item in goalPool.prefix(10) {
                mgCriteria[item.id] = item.criterion
            }
            out["micro_goal"] = [
                "type": "choice",
                "instructions": "Select the single best canonical preset micro-goal for the next 4 seconds:",
                "criteria": mgCriteria
            ]
        }
        return out
    }

    public func decideFast(
        jpegData: Data,
        previousJPEGData: Data? = nil,
        telemetry: DrivingTelemetry? = nil,
        anePerception: ANEPerceptionResult? = nil,
        directCV: DirectCVFrame? = nil,
        acousticSummary: String = "",
        isCompositeImage: Bool = false,
        hasDepthPanel: Bool = false,
        fastMode: Bool = false,
        stepNumber: Int = 0,
        goal: String,
        shortTermGoal: String? = nil,
        microGoal: String? = nil,
        skill: GameSkill? = nil,
        availableKeys: [String],
        history: [StepRecord],
        extraQuestions: [DynamicJevQuestion] = [],
        moduleToggles: ModuleToggleConfig = ModuleToggleConfig(),
        richContextLines: [String] = [],
        preferredFSMHint: String? = nil,
        onDebugSnapshot: (@Sendable (JevDebugSnapshot) -> Void)? = nil
    ) async throws -> (DecisionWithUsage, JevDecisionMetadata) {
        let defaultEndpoint = isLocalEndpoint
            ? "http://127.0.0.1:8787/v1/decisions"
            : "https://generativelanguage.googleapis.com/v1beta/decisions"
        guard let url = endpointURL ?? URL(string: defaultEndpoint) else {
            throw GeminiClientError.invalidEndpoint(model: model)
        }

        let historySummary: String
        if history.isEmpty {
            historySummary = "None"
        } else {
            historySummary = history.suffix(4).map { rec in
                let k = rec.keys.isEmpty ? "wait" : rec.keys.joined(separator: "+")
                return "S\(rec.step):\(k)"
            }.joined(separator: "->")
        }

        // --- LAYER 1: Full Decomposed Scene Graph + 3D Spatial Physics Tensor (ALWAYS AT TOP!) ---
        func depthTag(_ v: Double) -> String {
            if v < 0.34 { return "BLOCKED" }
            if v < 0.58 { return "TIGHT" }
            return "OPEN"
        }

        var physicsLines: [String] = []
        if !richContextLines.isEmpty {
            physicsLines.append(contentsOf: richContextLines)
        }

        if let ane = anePerception, ane.cvMode != "unknown" {
            physicsLines.append("[MODE_CV] \(ane.cvMode)(conf=\(Int((ane.cvModeConfidence * 100).rounded()))%, reason=\(ane.cvModeReason))")
        }

        if let ane = anePerception, ane.depthAvailable {
            let fPct = Int((ane.depthCenterOpen * 100).rounded())
            let lPct = Int((ane.depthLeftOpen * 100).rounded())
            let rPct = Int((ane.depthRightOpen * 100).rounded())
            let clearest: String
            if ane.depthSteerBias <= -0.15 {
                clearest = "LEFT(\(String(format: "%.2f", ane.depthSteerBias)))"
            } else if ane.depthSteerBias >= 0.15 {
                clearest = "RIGHT(\(String(format: "+%.2f", ane.depthSteerBias)))"
            } else {
                clearest = "CENTER(0.00)"
            }
            let collisionTag = ane.frontCollisionRisk ? "IMMINENT" : (ane.depthCenterOpen < 0.45 ? "CAUTION" : "SAFE")
            physicsLines.append("[3D_DEPTH] FRONT=\(depthTag(ane.depthCenterOpen))(\(fPct)%) LEFT=\(depthTag(ane.depthLeftOpen))(\(lPct)%) RIGHT=\(depthTag(ane.depthRightOpen))(\(rPct)%) CLEAREST=\(clearest) COLLISION=\(collisionTag)")
            if ane.depthGrid3x3.count == 9 {
                let g = ane.depthGrid3x3.map { Int(($0 * 100).rounded()) }
                physicsLines.append("[DEPTH_3x3] TOP=[\(g[0]),\(g[1]),\(g[2])] MID=[\(g[3]),\(g[4]),\(g[5])] BOT=[\(g[6]),\(g[7]),\(g[8])]")
            }
        } else if let cv = directCV {
            let fPct = Int((cv.forwardCenterOpen * 100).rounded())
            let lPct = Int((cv.forwardLeftOpen * 100).rounded())
            let rPct = Int((cv.forwardRightOpen * 100).rounded())
            physicsLines.append("[3D_DEPTH] FRONT=\(depthTag(cv.forwardCenterOpen))(\(fPct)%) LEFT=\(depthTag(cv.forwardLeftOpen))(\(lPct)%) RIGHT=\(depthTag(cv.forwardRightOpen))(\(rPct)%) CLEAREST=\(cv.bestOpenDirection.uppercased())")
        }

        if let ane = anePerception, !ane.detectedObjects.isEmpty {
            let maxObj = isLocalEndpoint ? 5 : 10
            let objSummary = ane.detectedObjects.prefix(maxObj).map { o in
                String(format: "%@[%d,%d,%d,%d]%@,%@%d",
                       o.label,
                       Int((o.x * 100).rounded()), Int((o.y * 100).rounded()),
                       Int((o.x2 * 100).rounded()), Int((o.y2 * 100).rounded()),
                       o.zone, o.distanceTag.prefix(1).description, o.depthOpenPct)
            }.joined(separator: " ")
            physicsLines.append("[OBJ_BBOX%] \(objSummary)")
        } else if let ane = anePerception, ane.humanCount > 0 {
            physicsLines.append(String(format: "[OBJ_BBOX%%] person[%d,%d,%d,%d](n=%d)",
                                       Int((ane.characterBoxX * 100).rounded()),
                                       Int((ane.characterBoxY * 100).rounded()),
                                       Int((min(1.0, ane.characterBoxX + ane.characterBoxW) * 100).rounded()),
                                       Int((min(1.0, ane.characterBoxY + ane.characterBoxH) * 100).rounded()),
                                       ane.humanCount))
        }

        if let ane = anePerception {
            var lineTokens: [String] = []
            if ane.horizonDetected {
                lineTokens.append(String(format: "horizon_roll=%+.1fdeg", ane.horizonAngleDeg))
            }
            if !ane.saliencyPOIs.isEmpty {
                let poiStr = ane.saliencyPOIs.prefix(3).map { p in
                    String(format: "%@[%.2f,%.2f,%.2f,%.2f]", p.label, p.x, p.y, min(1.0, p.x + p.w), min(1.0, p.y + p.h))
                }.joined(separator: " ")
                lineTokens.append("POIS: \(poiStr)")
            }
            if !lineTokens.isEmpty {
                physicsLines.append("[LINES_POI_BBOX] \(lineTokens.joined(separator: " | "))")
            }
        }

        if let cv = directCV {
            let flowWord = cv.lateralFlow <= -0.35 ? "PAN_RIGHT" : (cv.lateralFlow >= 0.35 ? "PAN_LEFT" : "STEADY")
            let skyPct = Int((cv.skyRatio * 100).rounded())
            let envSky = skyPct >= 42 ? "WIDE_SKY" : (skyPct <= 8 ? "INDOOR_OR_TUNNEL" : "OUTDOOR")
            let dmgTag = cv.damageVignette >= 0.14 ? "TAKING_FIRE(\(Int(cv.damageVignette * 100))%)" : "NONE"
            let slowMoTag = cv.isSlowMoDesaturated ? "ACTIVE_DESAT" : "OFF"
            physicsLines.append("[FLOW_HUD] FLOW=\(flowWord)(\(String(format: "%+.2f", cv.lateralFlow))) SKY=\(envSky)(\(skyPct)%) DAMAGE=\(dmgTag) SLOWMO=\(slowMoTag) BRIGHT=\(Int(cv.avgBrightness * 100))%")
        }

        if let t = telemetry {
            let motionTag: String
            if t.watchdogActive || t.pixelDiffLowSeconds >= 1.0 {
                motionTag = "STUCK"
            } else if t.pixelDiff < 0.020 {
                motionTag = "SLOW"
            } else {
                motionTag = "MOVING"
            }
            physicsLines.append("[PHYSICS] MOTION=\(motionTag)(diff=\(String(format: "%.3f", t.pixelDiff)),stuck=\(String(format: "%.1f", t.pixelDiffLowSeconds))s) THROTTLE=\(t.lastThrottle) STEER=\(t.lastSteer)")
        }

        if let cv = directCV {
            let bearingDir: String
            if !cv.gpsDetected {
                bearingDir = "NONE"
            } else if cv.nearOffset <= -0.30 {
                bearingDir = "HARD_LEFT"
            } else if cv.nearOffset <= -0.10 {
                bearingDir = "LEFT"
            } else if cv.nearOffset >= 0.30 {
                bearingDir = "HARD_RIGHT"
            } else if cv.nearOffset >= 0.10 {
                bearingDir = "RIGHT"
            } else {
                bearingDir = "STRAIGHT"
            }
            let curveTag = abs(cv.curvature) >= 0.35 ? "SHARP" : (abs(cv.curvature) >= 0.15 ? "MOD" : "STRAIGHT")
            physicsLines.append("[GPS_NAV] LINE=\(cv.gpsDetected ? "YES" : "NO") BEARING=\(bearingDir)(\(String(format: "%+.2f", cv.nearOffset))) FAR=\(String(format: "%+.2f", cv.farOffset)) CURVE=\(curveTag) POLICE=\(cv.policeAlert ? "ALERT" : "NO")")
        }

        if let ane = anePerception {
            let charPos: String
            if !ane.characterDetected {
                charPos = "UNKNOWN"
            } else if ane.characterCenterX < 0.31 {
                charPos = "LEFT(\(String(format: "%.2f", ane.characterCenterX)))"
            } else if ane.characterCenterX > 0.53 {
                charPos = "RIGHT(\(String(format: "%.2f", ane.characterCenterX)))"
            } else {
                charPos = "CENTER(\(String(format: "%.2f", ane.characterCenterX)))"
            }
            let promptStr = ane.promptDetected ? "\"\(ane.promptText.prefix(36))\"->\(ane.promptSuggestedButton)" : "NONE"
            let redGlow = (directCV?.redGlowRatio ?? 0) > 0.04 ? "YES" : "NO"
            physicsLines.append("[ENTITY] CHAR=\(charPos) OCR_BLOCKS=\(ane.ocrTextCount) PROMPT=\(promptStr) RED_GLOW=\(redGlow)")
        }

        let shortPart = shortTermGoal.flatMap { $0.isEmpty ? nil : "SHORT=\($0)" } ?? ""
        let microPart = microGoal.flatMap { $0.isEmpty ? nil : "MICRO=\($0.prefix(120))" } ?? ""
        physicsLines.append("[GOAL] \(shortPart) | \(microPart) | LT=\(goal.prefix(60))")
        physicsLines.append("[HISTORY] \(historySummary)")

        let imageLayoutNote: String
        if isCompositeImage && hasDepthPanel {
            imageLayoutNote = "[IMG] TOP-LEFT=Minimap/Zoom | BOTTOM-LEFT=DepthAnything 3D(RED/YELLOW=CLOSE WALL,BLUE=OPEN) | RIGHT=Forward View"
        } else if isCompositeImage {
            imageLayoutNote = "[IMG] LEFT=2.5x Zoomed Minimap/ROI | RIGHT=Forward View"
        } else {
            imageLayoutNote = "[IMG] Fullscreen PS5 View"
        }
        physicsLines.append(imageLayoutNote)

        let effectiveSkill = skill ?? GameSkill.allLoadedUnified
        do {
            let sceneHint = anePerception?.cvMode != "unknown" ? (anePerception?.cvMode ?? "driving") : (microPart.contains("driving") ? "driving" : (microPart.contains("cracking") ? "cracking_minigame" : "on_foot"))
            let rawSkill = effectiveSkill.dynamicSkillPrompt(scene: sceneHint, query: "\(goal) \(shortTermGoal ?? "") \(microGoal ?? "")", maxChars: isLocalEndpoint ? 180 : 520)
            let oneLine = rawSkill.replacingOccurrences(of: "\n", with: " ")
            physicsLines.append("[SKILL] \(oneLine)")
        }

        if let dcv = directCV {
            let trHUD = anePerception?.topRightStatusTexts.prefix(5).joined(separator: " | ") ?? ""
            let trPart = trHUD.isEmpty ? "" : " TOP_RIGHT_HUD=[\(trHUD)]"
            let audioPart = acousticSummary.isEmpty ? "" : " ENV_AUDIO=\(acousticSummary)"
            physicsLines.append("[SURVIVAL] HP=\(dcv.topLeftHealthPct)% STAMINA=\(dcv.topLeftStaminaPct)% WANTED_STARS=\(dcv.topRightWantedStars) EDGE_ENV=\(dcv.edgeThreatDirection) POLICE_EDGE=\(dcv.edgePoliceFlash ? "YES" : "NO")\(trPart)\(audioPart)")
        }
        let promptText = physicsLines.joined(separator: "\n")

        var inputBlocks: [[String: Any]] = [
            ["type": "text", "text": promptText]
        ]
        var sentImageCount = 0
        var sentImageBytes = 0
        if !isLocalEndpoint, let prev = previousJPEGData {
            inputBlocks.append(["type": "text", "text": "Frame 1 (0.3s AGO):"])
            inputBlocks.append([
                "type": "image",
                "data": prev.base64EncodedString(),
                "mime_type": "image/jpeg",
                "resolution": "low"
            ])
            sentImageCount += 1
            sentImageBytes += prev.count
        }
        let frameCaption = (isCompositeImage && hasDepthPanel)
            ? "Frame NOW (TOP-LEFT: Zoom/GPS | BOT-LEFT: 3D Depth | RIGHT: View):"
            : (isCompositeImage ? "Frame NOW (LEFT: Zoom/GPS | RIGHT: View):" : "Frame NOW:")
        inputBlocks.append(["type": "text", "text": frameCaption])
        inputBlocks.append([
            "type": "image",
            "data": jpegData.base64EncodedString(),
            "mime_type": "image/jpeg",
            "resolution": resolution
        ])
        sentImageCount += 1
        sentImageBytes += jpegData.count

        // --- LAYER 2: Physics-Grounded Choice Criteria (Stage L1: Context Library & Route Classifier) ---
        var questionsDict: [String: Any] = [
            "active_cl": [
                "type": "choice",
                "instructions": "Which Context Library (CL) ruleset matches the screen NOW?",
                "criteria": [
                    "ps5_home_menu": "ONLY PS5 Home dashboard (OCR>=3, not gameplay)",
                    "gta6_driving": "Inside a car, bike, or boat driving on road/water",
                    "gta6_on_foot": "Walking, running, exploring, or interacting on foot",
                    "gta6_combat": "Active shootout, aiming gun, taking gunfire, or melee fight",
                    "gta6_qte_lockpick": "QTE button mash prompt or L/R stick lockpicking/cracking ring",
                    "gta6_map_menu": "In-game pause menu, full-screen map, waypoint setup, or phone UI"
                ]
            ],
            "protagonist_visible": [
                "type": "choice",
                "instructions": "ROOT QUESTION: Is the human protagonist visible on screen right now?",
                "criteria": [
                    "on_foot_visible": "YES — human protagonist standing, walking, running, or fighting on foot",
                    "inside_vehicle": "IN VEHICLE — protagonist is sitting inside a car, bike, or boat",
                    "not_visible_menu": "NO — PS5 Home menu, full-screen map, pause menu, or cutscene"
                ]
            ],
            "activity": [
                "type": "choice",
                "instructions": "Current high-level situation?",
                "criteria": [
                    "roaming": "Free roaming / exploring casually",
                    "driving_cruising": "Driving vehicle along road",
                    "completing_objective": "Actively progressing mission goal",
                    "fleeing_pursuit": "Escaping police or chasing enemies",
                    "hiding_stealth": "Hiding in alley/cover waiting out alert",
                    "need_disguise_swap": "Need clothing disguise or vehicle swap",
                    "combat_engagement": "Active shootout or melee fight",
                    "menu_planning": "Paused menu / map waypoint setup",
                    "cutscene_watching": "Cutscene or dialogue"
                ]
            ],
            "perception_hz": [
                "type": "choice",
                "instructions": "Required vision Hz for next 2s?",
                "criteria": [
                    "30hz_urgent": "High-speed driving, combat, or fleeing",
                    "10hz_normal": "Normal walking or moderate cruising",
                    "5hz_idle": "Standing still or slow movement",
                    "0hz_menu_ocr": "Paused menu, map, or cutscene (OCR only)"
                ]
            ],
            "route": [
                "type": "choice",
                "instructions": "Which controller should handle NOW?",
                "criteria": [
                    "fast_driving_cv": "ONLY when sitting INSIDE a car/bike driving on a road",
                    "local_general_cv": "On foot walking, exploring, or interacting",
                    "combat_action": "Active shootout, aiming weapon, fighting, or under gunfire",
                    "qte_reflex": "Lockpick L/R or mash square QTE prompt",
                    "ps5_home_nav": "ONLY PS5 Home menu (OCR>=3, not gameplay)",
                    "escalate_cloud": "Paused menu, dialog, stuck, or complex puzzle"
                ]
            ],
            "scene": [
                "type": "choice",
                "instructions": "Current game mode (check [MODE_CV])?",
                "criteria": [
                    "driving": "Inside car/bike/boat",
                    "flying": "Helicopter / airplane in sky",
                    "on_foot": "Walking/running on foot",
                    "cracking_minigame": "Lockpick L/R ring puzzle",
                    "combat": "Active shootout/fight",
                    "menu_or_cutscene": "Menu/loading/cutscene"
                ]
            ],
            "throttle": [
                "type": "choice",
                "instructions": "Throttle from [3D_DEPTH]?",
                "criteria": [
                    "full_gas": "FRONT=OPEN & SAFE",
                    "cruise_half": "TIGHT / curve / default",
                    "tap_brake": "IMMINENT / SHARP",
                    "reverse": "ONLY BLOCKED & STUCK",
                    "none": "Stop / cutscene"
                ]
            ],
            "steer": [
                "type": "choice",
                "instructions": "Steer from [GPS_NAV] & [3D_DEPTH]?",
                "criteria": [
                    "straight": "FRONT=OPEN & BEARING=STRAIGHT",
                    "slight_left": "BEARING=LEFT or CLEAREST=LEFT",
                    "hard_left": "HARD_LEFT or FRONT=BLOCKED&LEFT=OPEN",
                    "slight_right": "BEARING=RIGHT or CLEAREST=RIGHT",
                    "hard_right": "HARD_RIGHT or FRONT=BLOCKED&RIGHT=OPEN",
                    "l_sweep_cw": "Lockpick L RED_GLOW=NO",
                    "l_hold_here": "Lockpick L RED_GLOW=YES"
                ]
            ],
            "obstacle": [
                "type": "choice",
                "instructions": "3D Obstacle status?",
                "criteria": [
                    "clear": "FRONT=OPEN & COLLISION=SAFE",
                    "blocked_wall": "FRONT=BLOCKED or MOTION=STUCK",
                    "veering_off_road": "Off road / sidewalk / off GPS"
                ]
            ],
            "button": [
                "type": "choice",
                "instructions": "Face button? Default: none",
                "criteria": [
                    "none": "DEFAULT: no button (driving/walking/normal)",
                    "triangle": "ONLY on PROMPT=triangle or stopped to enter car",
                    "cross": "Jump / climb / handbrake / confirm (if needed)",
                    "circle": "Crouch / duck / cancel (if needed)",
                    "square": "Melee / QTE mash (if needed)",
                    "r_rotate_cw": "Lockpick R RED_GLOW=NO",
                    "r_hold_here": "Lockpick R RED_GLOW=YES"
                ]
            ],
            "situation": [
                "type": "choice",
                "instructions": "Cognitive spatial situation?",
                "criteria": [
                    "clear_road_driving": "Driving & FRONT=OPEN",
                    "approaching_turn": "CURVE=SHARP or GPS turn",
                    "obstacle_or_stuck": "FRONT=BLOCKED or MOTION=STUCK",
                    "off_route_or_sidewalk": "Off road / off GPS",
                    "on_foot_exploring": "Walking on foot",
                    "interact_prompt": "PROMPT detected on screen",
                    "lockpick_searching": "Lockpick RED_GLOW=NO",
                    "lockpick_red_sweetspot": "Lockpick RED_GLOW=YES",
                    "combat_threat": "Active combat",
                    "menu_or_cutscene": "Menu or cutscene"
                ]
            ],
            "intent": [
                "type": "choice",
                "instructions": "Action intent?",
                "criteria": [
                    "accelerate_follow_gps": "Accelerate along open road",
                    "slow_and_steer_turn": "Brake & steer into open gap",
                    "brake_or_reverse_unstuck": "Reverse away from wall",
                    "walk_toward_objective": "Walk toward open path/goal",
                    "trigger_interaction": "Press PROMPT button",
                    "sweep_stick_find_red": "Sweep stick for red glow",
                    "freeze_stick_on_red": "Hold stick on red glow",
                    "engage_or_take_cover": "Fight or take cover",
                    "wait_and_observe": "Wait / observe"
                ]
            ],
            "expected_benefit": [
                "type": "choice",
                "instructions": "Expected benefit?",
                "criteria": [
                    "closer_to_destination": "Closer to goal",
                    "avoid_crash_stay_on_road": "Stay in lane",
                    "escape_stuck_state": "Escape wall",
                    "complete_interaction_or_enter": "Enter car / interact",
                    "unlock_safe_or_door": "Unlock target",
                    "survive_or_eliminate_threat": "Survive / fight",
                    "prevent_misclick_during_cutscene": "Avoid misclick"
                ]
            ],
            "environment": [
                "type": "choice",
                "instructions": "Environment (check [FLOW_HUD] SKY & [DEPTH_3x3])?",
                "criteria": [
                    "city_street": "Urban road / buildings / traffic",
                    "highway_open": "Wide open highway",
                    "indoor_tunnel": "INDOOR_OR_TUNNEL / garage / interior",
                    "offroad_beach": "Dirt / beach / grass / sidewalk",
                    "sky_air": "WIDE_SKY / helicopter / plane",
                    "menu_ui": "Menu / map / pause UI"
                ]
            ],
            "threat_level": [
                "type": "choice",
                "instructions": "Threat level (check DAMAGE & POLICE)?",
                "criteria": [
                    "safe": "DAMAGE=NONE & POLICE=NO",
                    "traffic_hazard": "NEAR car/wall in [OBJECTS_BBOX]",
                    "police_pursuit": "POLICE=ALERT / sirens",
                    "taking_fire": "DAMAGE=TAKING_FIRE / combat",
                    "stuck_danger": "MOTION=STUCK or FRONT=BLOCKED"
                ]
            ],
            "target_priority": [
                "type": "choice",
                "instructions": "Top priority from [OBJECTS_BBOX] & [GOAL]?",
                "criteria": [
                    "follow_gps": "Follow GPS road route",
                    "enter_nearby_car": "Car NEAR in bbox / on foot",
                    "interact_prompt": "PROMPT detected -> press button",
                    "explore_poi": "Move toward POI1 / open space",
                    "evade_danger": "Avoid crash / flee police",
                    "unlock_puzzle": "Lockpick / safe minigame"
                ]
            ],
            "vehicle_maneuver": [
                "type": "choice",
                "instructions": "Maneuver from [3D_DEPTH] & [OBJECTS_BBOX]?",
                "criteria": [
                    "cruise_straight": "Center open, no near obstacle",
                    "overtake_left": "Car@C NEAR & LEFT=OPEN",
                    "overtake_right": "Car@C NEAR & RIGHT=OPEN",
                    "brake_corner": "CURVE=SHARP or COLLISION=IMMINENT",
                    "reverse_3pt_turn": "FRONT=BLOCKED & MOTION=STUCK",
                    "hover_or_climb": "Flying / adjust altitude"
                ]
            ],
            "camera_action": [
                "type": "choice",
                "instructions": "Camera pan from [ENTITY] CHAR & [FLOW_HUD]?",
                "criteria": [
                    "keep_steady": "CHAR=CENTER or driving straight",
                    "pan_left": "Look left / CHAR=LEFT",
                    "pan_right": "Look right / CHAR=RIGHT",
                    "recenter_behind": "Reset camera behind player"
                ]
            ],
            "slowmo_check": [
                "type": "choice",
                "instructions": "Slow-mo Focus state (check [FLOW_HUD] SLOWMO)?",
                "criteria": [
                    "keep_normal": "SLOWMO=OFF & normal play",
                    "exit_slowmo_now": "SLOWMO=ACTIVE_DESAT & no combat",
                    "activate_focus_scan": "Need scan for loot/safe"
                ]
            ]
        ]

        // Tier-2 Branch-Specific Pruning: NEVER ask driving throttle/steer questions when NOT driving!
        let isLikelyDriving = moduleToggles.enableFSMDriving && (anePerception?.cvMode == "driving" || preferredFSMHint == "driving")
        if !isLikelyDriving {
            questionsDict.removeValue(forKey: "throttle")
            questionsDict.removeValue(forKey: "steer")
            questionsDict.removeValue(forKey: "obstacle")
        }

        // Dynamic UI-Toggle Pruning + Canonical `target_fsm` & `micro_goal` Injection
        questionsDict = Self.applyTogglePruning(to: questionsDict, toggles: moduleToggles, preferredFSM: preferredFSMHint)

        // Merge dynamic questions generated by the Google API Meta-Agent (cap to 3 on local M4 to stay <800ms!)
        let limitedExtra = isLocalEndpoint ? Array(extraQuestions.prefix(3)) : extraQuestions
        for dq in limitedExtra where dq.criteria.count >= 2 && questionsDict[dq.name] == nil {
            questionsDict[dq.name] = [
                "type": "choice",
                "instructions": dq.instructions,
                "criteria": dq.criteria
            ]
        }

        var payload: [String: Any] = [
            "model": model,
            "input": inputBlocks,
            "questions": questionsDict
        ]
        if isLocalEndpoint && fastMode {
            payload["fast_mode"] = true
        }

        var request = URLRequest(url: url)
        request.httpMethod = "POST"
        if !isLocalEndpoint && !apiKey.isEmpty {
            request.setValue(apiKey, forHTTPHeaderField: "x-goog-api-key")
        }
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.timeoutInterval = isLocalEndpoint ? 10.0 : 15.0
        request.httpBody = try JSONSerialization.data(withJSONObject: payload, options: [])

        let startedAt = Date()
        let (data, response) = try await session.data(for: request)
        guard let httpResponse = response as? HTTPURLResponse else {
            throw GeminiClientError.httpError(statusCode: -1, message: "非預期的回應類型")
        }
        guard (200...299).contains(httpResponse.statusCode) else {
            let bodyText = String(data: data, encoding: .utf8) ?? "<binary>"
            throw GeminiClientError.httpError(statusCode: httpResponse.statusCode, message: bodyText)
        }

        let latencyMs = max(1, Int((Date().timeIntervalSince(startedAt) * 1000).rounded()))

        if let onDebugSnapshot {
            let questionsDict = (payload["questions"] as? [String: Any]) ?? [:]
            let qNames = questionsDict.keys.sorted()
            let prettyQuestions = Self.prettyJSONString(fromObject: questionsDict)
            let prettyResponse = Self.prettyJSONString(fromData: data)
            let df = DateFormatter()
            df.dateFormat = "HH:mm:ss.SSS"
            onDebugSnapshot(JevDebugSnapshot(
                id: UUID(),
                step: stepNumber,
                timestamp: df.string(from: Date()),
                isLocal: isLocalEndpoint,
                endpoint: url.absoluteString,
                model: model,
                latencyMs: latencyMs,
                sentImageCount: sentImageCount,
                sentImageBytes: sentImageBytes,
                questionCount: qNames.count,
                questionNames: qNames,
                inputPromptText: promptText,
                inputQuestionsJSON: prettyQuestions,
                inputImageJPEG: jpegData,
                rawResponseJSON: prettyResponse
            ))
        }

        let decoded = try JSONDecoder().decode(DecisionsAPIResponse.self, from: data)

        let activeCLAns = decoded.answers["active_cl"]
        let routeAns = decoded.answers["route"]
        let sceneAns = decoded.answers["scene"]
        let activityAns = decoded.answers["activity"]
        let hzAns = decoded.answers["perception_hz"]
        let throttleAns = decoded.answers["throttle"]
        let steerAns = decoded.answers["steer"]
        let obstacleAns = decoded.answers["obstacle"]
        let buttonAns = decoded.answers["button"]
        let situationAns = decoded.answers["situation"]
        let intentAns = decoded.answers["intent"]
        let benefitAns = decoded.answers["expected_benefit"]

        let protagAns = decoded.answers["protagonist_visible"]
        let defaultProtag = (anePerception?.cvMode == "driving") ? "inside_vehicle" : ((anePerception?.cvMode == "menu_or_cutscene") ? "not_visible_menu" : "on_foot_visible")
        var (protagChoice, protagConf) = Self.topAnswer(from: protagAns, fallback: defaultProtag)

        var sceneChoice = sceneAns?.choice ?? (anePerception?.cvMode == "driving" ? "driving" : "on_foot")
        // Hard Standing-Protagonist Driving Veto + Root `protagonist_visible` Gate:
        let standingProtagonistVeto: Bool = {
            if protagChoice == "on_foot_visible" && protagConf >= 0.55 { return true }
            guard let ane = anePerception else { return false }
            let hasCenteredEgoCar = ane.detectedObjects.contains { obj in
                let cx = obj.x + obj.w * 0.5
                return obj.isVehicle && obj.w >= 0.24 && obj.h >= 0.18 && cx >= 0.36 && cx <= 0.64 && obj.y >= 0.45 && obj.y2 >= 0.72
            }
            let standingCenterPerson = ane.characterDetected
                && ane.characterBoxH >= 0.18
                && ane.characterCenterX >= 0.25 && ane.characterCenterX <= 0.75
            return standingCenterPerson && !hasCenteredEgoCar && ane.cvMode != "driving"
        }()
        if standingProtagonistVeto {
            protagChoice = "on_foot_visible"
            if sceneChoice == "driving" { sceneChoice = "on_foot" }
        }
        let defaultActivity = sceneChoice == "driving" ? "driving_cruising" : (sceneChoice == "menu_or_cutscene" ? "menu_planning" : "roaming")
        let (activityChoice, activityConf) = Self.topAnswer(from: activityAns, fallback: defaultActivity)
        let defaultHz = sceneChoice == "driving" ? "30hz_urgent" : (sceneChoice == "menu_or_cutscene" ? "0hz_menu_ocr" : "10hz_normal")
        let (hzChoice, _) = Self.topAnswer(from: hzAns, fallback: defaultHz)
        let defaultRoute: String
        if sceneChoice == "combat" || activityChoice == "combat" || activityChoice == "combat_engagement" {
            defaultRoute = "combat_action"
        } else if sceneChoice == "driving" {
            defaultRoute = "fast_driving_cv"
        } else if sceneChoice == "cracking_minigame" {
            defaultRoute = "qte_reflex"
        } else if sceneChoice == "menu_or_cutscene" {
            defaultRoute = "escalate_cloud"
        } else {
            defaultRoute = "local_general_cv"
        }
        var (routeChoice, routeConf) = Self.topAnswer(from: routeAns, fallback: defaultRoute)
        if standingProtagonistVeto && routeChoice == "fast_driving_cv" {
            routeChoice = "local_general_cv"
        }
        // Never allow ps5_home_nav during active gameplay when OCR text count < 3 and scene != menu_or_cutscene
        let isActiveGameplayNoMenu = (sceneChoice != "menu_or_cutscene") && ((anePerception?.ocrTextCount ?? 0) < 3)
        if isActiveGameplayNoMenu && routeChoice == "ps5_home_nav" {
            routeChoice = defaultRoute
        }
        var throttleChoice = throttleAns?.choice ?? "none"
        let throttleConf = throttleAns?.confidence ?? 0.0
        let steerChoice = steerAns?.choice ?? "straight"
        let steerConf = steerAns?.confidence ?? 0.0
        let obstacleChoice = obstacleAns?.choice ?? "clear"
        let obstacleConf = obstacleAns?.confidence ?? 0.0
        // Prevent d1 reverse bias unless actually blocked or stuck
        let isBlockedOrStuck = (obstacleChoice == "blocked_wall")
            || (anePerception?.frontCollisionRisk == true)
            || (telemetry?.watchdogActive == true)
            || ((telemetry?.pixelDiffLowSeconds ?? 0.0) >= 1.0)
        if throttleChoice == "reverse" && !isBlockedOrStuck {
            let frontOpen = anePerception?.depthCenterOpen ?? directCV?.forwardCenterOpen ?? 0.7
            throttleChoice = frontOpen >= 0.58 ? "full_gas" : "cruise_half"
        }
        var buttonChoice = buttonAns?.choice ?? "none"
        let buttonConf = buttonAns?.confidence ?? 0.0
        // Gate triangle spam: require confidence >= 0.72 AND never jump out of a moving car unless explicitly requested
        if buttonChoice == "triangle" {
            let combinedGoalLower = "\(goal) \(shortTermGoal ?? "") \(microGoal ?? "")".lowercased()
            let explicitExitCarRequested = combinedGoalLower.contains("exit car")
                || combinedGoalLower.contains("exit vehicle")
                || combinedGoalLower.contains("get out")
                || combinedGoalLower.contains("leave car")
                || combinedGoalLower.contains("leave vehicle")
                || combinedGoalLower.contains("下車")
                || combinedGoalLower.contains("離開車")
                || combinedGoalLower.contains("跳車")
            let isInVehicle = (sceneChoice == "driving" || protagChoice == "inside_vehicle")
            let isMovingAtSpeed = (telemetry?.pixelDiff ?? 0.0) >= 0.020
                || (directCV?.pixelDiff ?? 0.0) >= 0.020
                || throttleChoice == "full_gas"
                || throttleChoice == "cruise_half"
                || telemetry?.lastThrottle == "full_gas"
                || telemetry?.lastThrottle == "cruise_half"
            if buttonConf < 0.72 || (isInVehicle && isMovingAtSpeed && !explicitExitCarRequested) {
                buttonChoice = "none"
            }
        }

        let (sitChoice, sitConf) = Self.topAnswer(from: situationAns, fallback: "clear_road_driving")
        let (intChoice, intConf) = Self.topAnswer(from: intentAns, fallback: "wait_and_observe")
        let (benChoice, benConf) = Self.topAnswer(from: benefitAns, fallback: "closer_to_destination")

        // Resolve Stage L1 Active Context Library (CL)
        let defaultActiveCL: String
        if routeChoice == "ps5_home_nav" {
            defaultActiveCL = ContextLibraryID.ps5HomeMenu.rawValue
        } else if sceneChoice == "combat" || routeChoice == "combat_action" || activityChoice == "combat_engagement" {
            defaultActiveCL = ContextLibraryID.gta6Combat.rawValue
        } else if sceneChoice == "cracking_minigame" || routeChoice == "qte_reflex" {
            defaultActiveCL = ContextLibraryID.gta6QTELockpick.rawValue
        } else if sceneChoice == "driving" || routeChoice == "fast_driving_cv" {
            defaultActiveCL = ContextLibraryID.gta6Driving.rawValue
        } else if sceneChoice == "menu_or_cutscene" || activityChoice == "menu_planning" {
            defaultActiveCL = ContextLibraryID.gta6MapMenu.rawValue
        } else {
            defaultActiveCL = ContextLibraryID.gta6OnFoot.rawValue
        }
        var (activeCLChoice, activeCLConf) = Self.topAnswer(from: activeCLAns, fallback: defaultActiveCL)
        if standingProtagonistVeto && activeCLChoice == ContextLibraryID.gta6Driving.rawValue {
            activeCLChoice = ContextLibraryID.gta6OnFoot.rawValue
        }
        if isActiveGameplayNoMenu && activeCLChoice == ContextLibraryID.ps5HomeMenu.rawValue {
            activeCLChoice = defaultActiveCL
        }
        // Removed `cl_cascade:active_cl->ps5_home_menu` override:
        // Never overwrite `activeCLChoice` to `ps5_home_menu` just because `routeChoice == "ps5_home_nav"`
        // (pure-vision route collapses to ps5_home_nav during gameplay and caused D3 regressions).
        let resolvedCL = ContextLibraryID(rawValue: activeCLChoice)
        let jevL2Domain = resolvedCL?.jevL2DomainZh ?? "通用控制子樹"

        let effectiveObstacleForGuard = (throttleChoice == "reverse" && isBlockedOrStuck) ? "blocked_wall" : obstacleChoice
        var analog = DrivingPhysicsGuard.computeOutput(
            scene: sceneChoice,
            throttle: throttleChoice,
            steer: steerChoice,
            obstacle: effectiveObstacleForGuard,
            button: buttonChoice
        )

        // --- STAGE L2: Dynamic Follow-Up Jev Cascade ---
        let jevL2QuestionSummary: String
        let jevL2ActionChoice: String
        let jevL2Confidence: Double
        let jevL2LatencyMs: Int

        if activeCLChoice == ContextLibraryID.ps5HomeMenu.rawValue || routeChoice == "ps5_home_nav" {
            jevL2QuestionSummary = "home_action"
            let ocrSnip = anePerception?.topRightStatusTexts.prefix(4).joined(separator: " | ") ?? ""
            let promptSnip = (anePerception?.promptDetected == true) ? (anePerception?.promptText ?? "") : ""
            let l2Prompt = """
            [CL_RULES] \(GameSkill.contextRules(for: ContextLibraryID.ps5HomeMenu.rawValue))
            [GOAL] \(shortPart) | LT=\(goal.prefix(60))
            [OCR] \(ocrSnip.isEmpty ? "none" : ocrSnip) | PROMPT=\(promptSnip.isEmpty ? "none" : promptSnip)
            [HISTORY] \(historySummary)
            Navigate PS5 Home / system menu to launch or resume the target game. NEVER purchase in PS Store or delete saves.
            """
            let l2Questions: [String: Any] = [
                "home_action": [
                    "type": "choice",
                    "instructions": "Best PS5 Home / system menu button right now?",
                    "criteria": [
                        "launch_game_cross": "Target game icon highlighted, or Start/Continue/Profile ready -> press Cross (X)",
                        "move_right_dpad": "Browse right across PS5 Home icons to find game -> press D-Pad Right",
                        "move_left_dpad": "Browse left across PS5 Home icons to find game -> press D-Pad Left",
                        "back_circle": "Inside PS Store, Settings, or unwanted submenu -> press Circle (O) to back out",
                        "wait_loading": "Loading screen or transition -> wait without pressing"
                    ]
                ]
            ]
            let fallbackHome = (buttonChoice == "cross") ? "launch_game_cross" : ((buttonChoice == "circle") ? "back_circle" : "wait_loading")
            let l2Res = await self.decideL2FollowUp(
                url: url,
                promptText: l2Prompt,
                questionKey: "home_action",
                questions: l2Questions,
                fallbackChoice: fallbackHome,
                timeoutSeconds: 1.2
            )
            jevL2ActionChoice = l2Res.choice
            jevL2Confidence = l2Res.confidence > 0 ? l2Res.confidence : activeCLConf
            jevL2LatencyMs = l2Res.latencyMs

            let mappedButtons: [String]
            switch l2Res.choice {
            case "launch_game_cross": mappedButtons = ["cross"]
            case "move_right_dpad": mappedButtons = ["dpad_right"]
            case "move_left_dpad": mappedButtons = ["dpad_left"]
            case "back_circle": mappedButtons = ["circle"]
            default: mappedButtons = []
            }
            analog = DrivingPhysicsGuard.AnalogControllerOutput(
                r2State: 0,
                l2State: 0,
                leftX: 0,
                leftY: 0,
                rightX: 0,
                rightY: 0,
                buttons: mappedButtons,
                pulseTimeout: mappedButtons.isEmpty ? 0.30 : 0.24,
                corneringCapped: false
            )
        } else if activeCLChoice == ContextLibraryID.gta6Combat.rawValue {
            jevL2QuestionSummary = "combat_action"
            let hp = directCV?.topLeftHealthPct ?? 100
            let stam = directCV?.topLeftStaminaPct ?? 100
            let dmg = Int(((directCV?.damageVignette ?? 0) * 100).rounded())
            let edgeThreat = directCV?.edgeThreatDirection ?? "NONE"
            let l2Prompt = """
            [CL_RULES] \(GameSkill.contextRules(for: ContextLibraryID.gta6Combat.rawValue))
            [COMBAT_HUD] HP=\(hp)% STAMINA=\(stam)% DAMAGE=\(dmg)% EDGE_THREAT=\(edgeThreat)
            [GOAL] \(shortPart) | \(microPart)
            [HISTORY] \(historySummary)
            Choose the best immediate GTA 6 combat action.
            """
            let l2Questions: [String: Any] = [
                "combat_action": [
                    "type": "choice",
                    "instructions": "Best immediate GTA 6 combat tactical action?",
                    "criteria": [
                        "take_cover_r1": "Under gunfire or exposed -> snap to cover with R1",
                        "aim_and_shoot_l2_r2": "Clear sightline on threat & healthy -> aim L2 + shoot R2",
                        "heal_pills_l1_square": "HP critical (<45%) -> open wheel L1 + Square to take healing pills",
                        "sprint_evade_l3": "Flanked or need rapid reposition -> sprint evade with L3"
                    ]
                ]
            ]
            let fallbackCombat: String
            if hp < 45 {
                fallbackCombat = "heal_pills_l1_square"
            } else if dmg >= 14 {
                fallbackCombat = "take_cover_r1"
            } else {
                fallbackCombat = "aim_and_shoot_l2_r2"
            }
            let l2Res = await self.decideL2FollowUp(
                url: url,
                promptText: l2Prompt,
                questionKey: "combat_action",
                questions: l2Questions,
                fallbackChoice: fallbackCombat,
                timeoutSeconds: 1.2
            )
            jevL2ActionChoice = l2Res.choice
            jevL2Confidence = l2Res.confidence > 0 ? l2Res.confidence : activeCLConf
            jevL2LatencyMs = l2Res.latencyMs

            switch l2Res.choice {
            case "take_cover_r1":
                analog = DrivingPhysicsGuard.AnalogControllerOutput(
                    r2State: 0, l2State: 0,
                    leftX: 0, leftY: 0, rightX: 0, rightY: 0,
                    buttons: ["r1"], pulseTimeout: 0.25, corneringCapped: false
                )
            case "aim_and_shoot_l2_r2":
                analog = DrivingPhysicsGuard.AnalogControllerOutput(
                    r2State: 255, l2State: 255,
                    leftX: 0, leftY: 0, rightX: analog.rightX, rightY: analog.rightY,
                    buttons: [], pulseTimeout: 0.24, corneringCapped: false
                )
            case "heal_pills_l1_square":
                analog = DrivingPhysicsGuard.AnalogControllerOutput(
                    r2State: 0, l2State: 0,
                    leftX: 0, leftY: 0, rightX: 0, rightY: 0,
                    buttons: ["square"], pulseTimeout: 0.25, corneringCapped: false
                )
            case "sprint_evade_l3":
                analog = DrivingPhysicsGuard.AnalogControllerOutput(
                    r2State: 0, l2State: 0,
                    leftX: analog.leftX, leftY: -30000, rightX: 0, rightY: 0,
                    buttons: ["l3"], pulseTimeout: 0.35, corneringCapped: false
                )
            default:
                break
            }
        } else if activeCLChoice == ContextLibraryID.gta6MapMenu.rawValue {
            jevL2QuestionSummary = "map_menu_action"
            jevL2LatencyMs = 0
            if buttonChoice == "cross" || intChoice == "trigger_interaction" {
                jevL2ActionChoice = "confirm_waypoint_cross"
                jevL2Confidence = max(buttonConf, intConf, activeCLConf)
                analog = DrivingPhysicsGuard.AnalogControllerOutput(
                    r2State: 0, l2State: 0,
                    leftX: 0, leftY: 0, rightX: 0, rightY: 0,
                    buttons: ["cross"], pulseTimeout: 0.24, corneringCapped: false
                )
            } else if buttonChoice == "circle" || intChoice == "wait_and_observe" {
                jevL2ActionChoice = "close_map_circle"
                jevL2Confidence = max(buttonConf, intConf, activeCLConf)
                analog = DrivingPhysicsGuard.AnalogControllerOutput(
                    r2State: 0, l2State: 0,
                    leftX: 0, leftY: 0, rightX: 0, rightY: 0,
                    buttons: ["circle"], pulseTimeout: 0.24, corneringCapped: false
                )
            } else {
                jevL2ActionChoice = "pan_cursor"
                jevL2Confidence = max(steerConf, activeCLConf)
                analog = DrivingPhysicsGuard.AnalogControllerOutput(
                    r2State: 0, l2State: 0,
                    leftX: analog.leftX, leftY: analog.leftY, rightX: 0, rightY: 0,
                    buttons: [], pulseTimeout: 0.25, corneringCapped: false
                )
            }
        } else if activeCLChoice == ContextLibraryID.gta6Driving.rawValue {
            jevL2QuestionSummary = "throttle+steer+obstacle"
            jevL2ActionChoice = "\(throttleChoice)+\(steerChoice)"
            let avgConf = (throttleConf + steerConf) / 2.0
            jevL2Confidence = avgConf > 0 ? avgConf : activeCLConf
            jevL2LatencyMs = 0
        } else if activeCLChoice == ContextLibraryID.gta6QTELockpick.rawValue {
            jevL2QuestionSummary = "qte_lockpick_reflex"
            if steerChoice == "l_hold_here" || buttonChoice == "r_hold_here" {
                jevL2ActionChoice = "lock_red_sweetspot"
            } else if steerChoice == "l_sweep_cw" || buttonChoice == "r_rotate_cw" {
                jevL2ActionChoice = "sweep_stick_find_red"
            } else if buttonChoice == "square" {
                jevL2ActionChoice = "mash_square_qte"
            } else {
                jevL2ActionChoice = (buttonChoice != "none") ? buttonChoice : steerChoice
            }
            jevL2Confidence = max(buttonConf, steerConf, activeCLConf)
            jevL2LatencyMs = 0
        } else {
            // gta6_on_foot (default)
            jevL2QuestionSummary = "move+interact_button"
            if buttonChoice != "none" {
                jevL2ActionChoice = "interact_\(buttonChoice)"
            } else {
                jevL2ActionChoice = "walk_\(steerChoice)"
            }
            jevL2Confidence = max(buttonConf, intConf, activeCLConf)
            jevL2LatencyMs = 0
        }

        let totalLatencyMs = latencyMs + jevL2LatencyMs

        // Human-readable key summary for logs / history / Web fallback
        var displayKeys: [String] = []
        if analog.r2State > 0 {
            let pct = Int((Double(analog.r2State) / 255.0 * 100).rounded())
            displayKeys.append("r2(\(pct)%)")
        }
        if analog.l2State > 0 {
            let pct = Int((Double(analog.l2State) / 255.0 * 100).rounded())
            displayKeys.append("l2(\(pct)%)")
        }
        if analog.leftX < -5000 { displayKeys.append(analog.leftX < -20000 ? "steer_L++" : "steer_L") }
        if analog.leftX > 5000 { displayKeys.append(analog.leftX > 20000 ? "steer_R++" : "steer_R") }
        if analog.leftY < -5000 { displayKeys.append("move_forward") }
        if analog.leftY > 5000 { displayKeys.append("move_back") }
        if analog.rightX < -5000 { displayKeys.append("r_left") }
        if analog.rightX > 5000 { displayKeys.append("r_right") }
        displayKeys.append(contentsOf: analog.buttons)

        let capTag = analog.corneringCapped ? " [過彎限速]" : ""
        let clDisplay = resolvedCL?.displayNameZh ?? activeCLChoice
        let sitLabel = Self.localizeSituation(sitChoice)
        let intLabel = Self.localizeIntent(intChoice)
        let benLabel = Self.localizeBenefit(benChoice)
        let obs = "📚 \(clDisplay) → \(jevL2ActionChoice) • 🧠 \(sitLabel) (\(Int((sitConf * 100).rounded()))%) • 🎯 \(intLabel) (\(Int((intConf * 100).rounded()))%) • 📈 \(benLabel) (\(Int((benConf * 100).rounded()))%)\(capTag)"
        let l2LatTag = jevL2LatencyMs > 0 ? " + L2:\(jevL2LatencyMs)ms" : ""
        let reasoning = displayKeys.isEmpty
            ? "等待／觀察（0 output tokens，L1:\(latencyMs)ms\(l2LatTag)）"
            : "並行控制 [\(displayKeys.joined(separator: " + "))]（脈衝 \(Int(analog.pulseTimeout * 1000))ms，L1:\(latencyMs)ms\(l2LatTag)）"

        let decision = GameDecision(
            observation: obs,
            reasoning: reasoning,
            keys: displayKeys,
            duration: analog.pulseTimeout
        )

        let usage = TokenUsage(
            promptTokens: decoded.usage?.total_input_tokens ?? 0,
            outputTokens: decoded.usage?.total_output_tokens ?? 0,
            thoughtTokens: 0,
            totalTokens: decoded.usage?.total_tokens
        )

        // Merge throttle + steer probabilities for UI bar display
        var moveProbs: [String: Double] = [:]
        if let tp = throttleAns?.probabilities {
            for (k, v) in tp where k != "none" { moveProbs["⛽ \(k)"] = v }
        }
        if let sp = steerAns?.probabilities {
            for (k, v) in sp where k != "straight" { moveProbs["🛞 \(k)"] = v }
        }
        var btnProbs: [String: Double] = [:]
        if let bp = buttonAns?.probabilities {
            for (k, v) in bp where k != "none" { btnProbs[k] = v }
        }

        var dynamicAnswers: [DynamicJevAnswer] = []
        let builtInTactical: [(String, String)] = [
            ("environment", "🌍環境空間"),
            ("threat_level", "⚠️威脅等級"),
            ("target_priority", "🎯目標優先"),
            ("vehicle_maneuver", "🏎️機動策略"),
            ("camera_action", "🎥鏡頭建議"),
            ("slowmo_check", "⏱️慢動作檢核")
        ]
        for (qName, qLabel) in builtInTactical {
            if let ans = decoded.answers[qName] {
                let (ansChoice, ansConf) = Self.topAnswer(from: ans, fallback: "none")
                dynamicAnswers.append(DynamicJevAnswer(
                    name: qName,
                    labelZh: qLabel,
                    choice: ansChoice,
                    confidence: ansConf
                ))
            }
        }
        for dq in extraQuestions {
            let (ansChoice, ansConf) = Self.topAnswer(from: decoded.answers[dq.name], fallback: dq.criteria.keys.sorted().first ?? "none")
            dynamicAnswers.append(DynamicJevAnswer(
                name: dq.name,
                labelZh: dq.labelZh,
                choice: ansChoice,
                confidence: ansConf
            ))
        }

        let defaultEnabledFSM = moduleToggles.enabledFSMNames.first ?? "on_foot"
        let (rawTargetFSM, _) = Self.topAnswer(from: decoded.answers["target_fsm"], fallback: preferredFSMHint ?? defaultEnabledFSM)
        let targetFSMChoice = moduleToggles.isFSMEnabled(rawTargetFSM) ? rawTargetFSM : defaultEnabledFSM
        let defaultMG = JevPresetMicroGoal.defaultGoal(for: targetFSMChoice)
        let (rawMGID, _) = Self.topAnswer(from: decoded.answers["micro_goal"], fallback: defaultMG.id)
        let resolvedMGID = JevPresetMicroGoal.catalog.contains(where: { $0.id == rawMGID && moduleToggles.isFSMEnabled($0.fsm) })
            ? rawMGID
            : defaultMG.id
        let resolvedMGLabel = JevPresetMicroGoal.label(for: resolvedMGID)

        let meta = JevDecisionMetadata(
            sceneState: sceneChoice,
            throttleChoice: throttleChoice,
            throttleConfidence: throttleConf,
            steerChoice: steerChoice,
            steerConfidence: steerConf,
            obstacleChoice: obstacleChoice,
            obstacleConfidence: obstacleConf,
            situationChoice: sitChoice,
            situationLabel: Self.localizeSituation(sitChoice),
            situationConfidence: sitConf,
            intentChoice: intChoice,
            intentLabel: Self.localizeIntent(intChoice),
            intentConfidence: intConf,
            expectedBenefitChoice: benChoice,
            expectedBenefitLabel: Self.localizeBenefit(benChoice),
            expectedBenefitConfidence: benConf,
            routeChoice: routeChoice,
            routeConfidence: routeConf,
            activityChoice: activityChoice,
            activityConfidence: activityConf,
            perceptionHzChoice: hzChoice,
            moveChoice: "\(throttleChoice) + \(steerChoice)",
            moveConfidence: (throttleConf + steerConf) / 2.0,
            buttonChoice: buttonChoice,
            buttonConfidence: buttonConf,
            holdChoice: "\(Int(analog.pulseTimeout * 1000))ms",
            moveProbabilities: moveProbs,
            buttonProbabilities: btnProbs,
            dynamicAnswers: dynamicAnswers,
            analogOutput: analog,
            activeCLChoice: activeCLChoice,
            activeCLConfidence: activeCLConf,
            protagonistVisibleChoice: protagChoice,
            protagonistVisibleConfidence: protagConf,
            jevL2Domain: jevL2Domain,
            jevL2QuestionSummary: jevL2QuestionSummary,
            jevL2ActionChoice: jevL2ActionChoice,
            jevL2Confidence: jevL2Confidence,
            jevL2LatencyMs: jevL2LatencyMs,
            targetFSMChoice: targetFSMChoice,
            microGoalID: resolvedMGID,
            microGoalLabelZh: resolvedMGLabel
        )

        return (DecisionWithUsage(decision: decision, usage: usage, latencyMs: totalLatencyMs), meta)
    }

    /// Ultra-fast text-only Stage L2 follow-up Jev query for specialized branches (`ps5_home_menu`, `gta6_combat`).
    /// Enforces a strict timeout (default 1.2s) and never throws so the real-time control loop NEVER blocks.
    private func decideL2FollowUp(
        url: URL,
        promptText: String,
        questionKey: String,
        questions: [String: Any],
        fallbackChoice: String,
        timeoutSeconds: TimeInterval = 1.2
    ) async -> (choice: String, confidence: Double, latencyMs: Int) {
        let payload: [String: Any] = [
            "model": model,
            "input": [["type": "text", "text": promptText]],
            "questions": questions
        ]
        guard let body = try? JSONSerialization.data(withJSONObject: payload, options: []) else {
            return (fallbackChoice, 0.0, 0)
        }
        var request = URLRequest(url: url)
        request.httpMethod = "POST"
        if !isLocalEndpoint && !apiKey.isEmpty {
            request.setValue(apiKey, forHTTPHeaderField: "x-goog-api-key")
        }
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.timeoutInterval = timeoutSeconds
        request.httpBody = body

        let startedAt = Date()
        do {
            let (data, response) = try await session.data(for: request)
            let latMs = max(1, Int((Date().timeIntervalSince(startedAt) * 1000).rounded()))
            guard let http = response as? HTTPURLResponse, (200...299).contains(http.statusCode),
                  let decoded = try? JSONDecoder().decode(DecisionsAPIResponse.self, from: data) else {
                return (fallbackChoice, 0.0, latMs)
            }
            let (choice, conf) = Self.topAnswer(from: decoded.answers[questionKey], fallback: fallbackChoice)
            return (choice, conf, latMs)
        } catch {
            let latMs = max(1, Int((Date().timeIntervalSince(startedAt) * 1000).rounded()))
            return (fallbackChoice, 0.0, latMs)
        }
    }

    /// Ultra-fast 20–40 FPS TEXT-ONLY decision call for local 4-bit `d1-omni-600M` (skips the 155ms ViT encoder!).
    /// Consumes `<1ms` Swift `FastCVTelemetry` text + cached high-level scene from the background vision loop.
    public func decideFastTextOnly(
        cv: FastCVTelemetry,
        cachedScene: String,
        stuckSeconds: Double,
        shortTermGoal: String,
        stepNumber: Int,
        onDebugSnapshot: (@Sendable (JevDebugSnapshot) -> Void)? = nil
    ) async throws -> (throttle: String, steer: String, analog: DrivingPhysicsGuard.AnalogControllerOutput, latencyMs: Int) {
        let defaultEndpoint = "http://127.0.0.1:8787/v1/decisions"
        guard let url = endpointURL ?? URL(string: defaultEndpoint) else {
            throw GeminiClientError.invalidEndpoint(model: model)
        }

        let stateText = cv.compactStateLine(scene: cachedScene, stuckSeconds: stuckSeconds, shortGoal: shortTermGoal)
        let isDrivingScene = (cachedScene == "driving")
        let questions: [String: Any] = isDrivingScene ? [
            "throttle": [
                "type": "choice",
                "instructions": "Gas?",
                "criteria": [
                    "full_gas": "open road straight",
                    "cruise_half": "turning or careful",
                    "tap_brake": "slow down",
                    "reverse": "stuck_s>=1.0 or blocked",
                    "none": "stop/menu"
                ]
            ],
            "steer": [
                "type": "choice",
                "instructions": "Steer toward gps?",
                "criteria": [
                    "straight": "gps straight or none",
                    "slight_left": "gps slight_left",
                    "hard_left": "gps hard_left or avoid right",
                    "slight_right": "gps slight_right",
                    "hard_right": "gps hard_right or avoid left"
                ]
            ]
        ] : [
            "steer": [
                "type": "choice",
                "instructions": "Walk direction?",
                "criteria": [
                    "straight": "walk forward",
                    "slight_left": "turn left",
                    "slight_right": "turn right"
                ]
            ]
        ]

        let payload: [String: Any] = [
            "model": model,
            "input": [["type": "text", "text": stateText]],
            "questions": questions
        ]

        var request = URLRequest(url: url)
        request.httpMethod = "POST"
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.timeoutInterval = 3.0
        request.httpBody = try JSONSerialization.data(withJSONObject: payload, options: [])

        let startedAt = Date()
        let (data, response) = try await session.data(for: request)
        guard let httpResponse = response as? HTTPURLResponse, (200...299).contains(httpResponse.statusCode) else {
            let bodyText = String(data: data, encoding: .utf8)?.trimmingCharacters(in: .whitespacesAndNewlines)
            let detail = (bodyText?.isEmpty == false) ? "Local d1 fast text error: \(bodyText!)" : "Local d1 fast text error"
            throw GeminiClientError.httpError(statusCode: (response as? HTTPURLResponse)?.statusCode ?? -1, message: detail)
        }

        let latencyMs = max(1, Int((Date().timeIntervalSince(startedAt) * 1000).rounded()))
        let decoded = try JSONDecoder().decode(DecisionsAPIResponse.self, from: data)
        var throttleChoice = decoded.answers["throttle"]?.choice ?? "cruise_half"
        let steerChoice = decoded.answers["steer"]?.choice ?? "straight"
        let obstacleChoice = stuckSeconds >= 1.2 ? "blocked_wall" : "clear"
        if throttleChoice == "reverse" && obstacleChoice != "blocked_wall" {
            throttleChoice = "cruise_half"
        }

        var analog = DrivingPhysicsGuard.computeOutput(
            scene: cachedScene,
            throttle: throttleChoice,
            steer: steerChoice,
            obstacle: obstacleChoice,
            button: "none"
        )

        // Smooth proportional GPS steering fusion when driving with confident minimap GPS route
        if cachedScene == "driving" && cv.gpsConfidence >= 0.10 && obstacleChoice == "clear" {
            let propLX = Int16(max(-30500, min(30500, (cv.gpsOffset * 32000.0).rounded())))
            let blendedLX = Int16((Double(analog.leftX) * 0.45 + Double(propLX) * 0.55).rounded())
            let cappedR2: UInt8 = abs(blendedLX) > 22000 ? min(analog.r2State, DrivingPhysicsGuard.hardTurnMaxR2) : analog.r2State
            analog = DrivingPhysicsGuard.AnalogControllerOutput(
                r2State: cappedR2,
                l2State: analog.l2State,
                leftX: blendedLX,
                leftY: analog.leftY,
                rightX: analog.rightX,
                rightY: analog.rightY,
                buttons: analog.buttons,
                pulseTimeout: max(0.18, analog.pulseTimeout),
                corneringCapped: analog.corneringCapped || (cappedR2 < analog.r2State)
            )
        }

        if let onDebugSnapshot {
            let df = DateFormatter()
            df.dateFormat = "HH:mm:ss.SSS"
            onDebugSnapshot(JevDebugSnapshot(
                id: UUID(),
                step: stepNumber,
                timestamp: df.string(from: Date()),
                isLocal: true,
                endpoint: url.absoluteString,
                model: "\(model) [30FPS 純文字快通道]",
                latencyMs: latencyMs,
                sentImageCount: 0,
                sentImageBytes: 0,
                questionCount: 2,
                questionNames: ["steer", "throttle"],
                inputPromptText: stateText,
                inputQuestionsJSON: Self.prettyJSONString(fromObject: questions),
                inputImageJPEG: Data(),
                rawResponseJSON: Self.prettyJSONString(fromData: data)
            ))
        }

        return (throttleChoice, steerChoice, analog, latencyMs)
    }

    /// Dedicated PS5 Menu Navigation Skill for Local Jev (`d1-omni-600M` at $0):
    /// Replaces driving questions with PS5 Home / Profile / Title / Pause / Phone menu questions
    /// + ANE OCR text so Local Jev can navigate menus and enter GTA 6 autonomously!
    public func decideMenuWithLocalJev(
        fullFrameJPEG: Data,
        ocrText: String,
        targetGameTitle: String,
        stepNumber: Int,
        onDebugSnapshot: (@Sendable (JevDebugSnapshot) -> Void)? = nil
    ) async throws -> (screenType: String, actionKey: String?, confidence: Double, latencyMs: Int, inGameplay: Bool) {
        let defaultEndpoint = "http://127.0.0.1:8787/v1/decisions"
        guard let url = endpointURL ?? URL(string: defaultEndpoint) else {
            return ("loading_or_cutscene", nil, 0, 0, false)
        }

        let ocrPart = ocrText.isEmpty ? "none" : String(ocrText.prefix(160))
        let stateText = "PS5 Menu Skill. Target game: \(targetGameTitle). Visible OCR text: [\(ocrPart)]. Navigate into active gameplay. NEVER buy in PS Store or delete saves (press circle to back out)."

        let questions: [String: Any] = [
            "menu_screen": [
                "type": "choice",
                "instructions": "What PS5/game screen is shown?",
                "criteria": [
                    "ps5_home_or_profile": "PS5 Home icon bar or User Profile login",
                    "game_title_or_start": "Game title screen, Story Mode, Continue, Resume",
                    "pause_or_phone_or_map": "In-game Pause menu, Map, or Smartphone UI",
                    "store_or_danger": "PS Store, Purchase, Checkout, Settings, or Delete prompt",
                    "loading_or_cutscene": "Loading screen, black transition, or cutscene",
                    "active_gameplay": "Character walking or driving in live game world"
                ]
            ],
            "menu_action": [
                "type": "choice",
                "instructions": "Best PS5 menu button right now?",
                "criteria": [
                    "cross": "Confirm / Login / Launch game / Story / Continue",
                    "circle": "Back / Close pause, phone, map, or exit Store",
                    "move_right": "Move cursor RIGHT to find game",
                    "move_left": "Move cursor LEFT to find game",
                    "move_down": "Move cursor DOWN in menu",
                    "move_up": "Move cursor UP in menu",
                    "wait": "Loading or cutscene, do not press"
                ]
            ]
        ]

        let payload: [String: Any] = [
            "model": model,
            "input": [
                ["type": "text", "text": stateText],
                ["type": "image", "data": fullFrameJPEG.base64EncodedString(), "mime_type": "image/jpeg", "resolution": "low"]
            ],
            "questions": questions
        ]

        var request = URLRequest(url: url)
        request.httpMethod = "POST"
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.timeoutInterval = 4.0
        request.httpBody = try JSONSerialization.data(withJSONObject: payload, options: [])

        let started = Date()
        let (data, response) = try await session.data(for: request)
        guard let http = response as? HTTPURLResponse, (200...299).contains(http.statusCode) else {
            throw GeminiClientError.httpError(statusCode: (response as? HTTPURLResponse)?.statusCode ?? -1, message: "Local Jev Menu Skill error")
        }
        let latencyMs = max(1, Int((Date().timeIntervalSince(started) * 1000).rounded()))
        let decoded = try JSONDecoder().decode(DecisionsAPIResponse.self, from: data)

        let screenType = decoded.answers["menu_screen"]?.choice ?? "loading_or_cutscene"
        var actionChoice = decoded.answers["menu_action"]?.choice ?? "wait"
        let conf = decoded.answers["menu_action"]?.confidence ?? 0.0

        // Hard safety guard: if Store/Danger screen detected, NEVER press cross — force circle back!
        if screenType == "store_or_danger" {
            actionChoice = "circle"
        }

        if let onDebugSnapshot {
            let df = DateFormatter()
            df.dateFormat = "HH:mm:ss.SSS"
            onDebugSnapshot(JevDebugSnapshot(
                id: UUID(),
                step: stepNumber,
                timestamp: df.string(from: Date()),
                isLocal: true,
                endpoint: url.absoluteString,
                model: "local-d1 [PS5 選單 Skill]",
                latencyMs: latencyMs,
                sentImageCount: 1,
                sentImageBytes: fullFrameJPEG.count,
                questionCount: 2,
                questionNames: ["menu_action", "menu_screen"],
                inputPromptText: stateText,
                inputQuestionsJSON: Self.prettyJSONString(fromObject: questions),
                inputImageJPEG: fullFrameJPEG,
                rawResponseJSON: Self.prettyJSONString(fromData: data)
            ))
        }

        let inGameplay = (screenType == "active_gameplay")
        let key: String? = (actionChoice == "wait" || inGameplay) ? nil : actionChoice
        return (screenType, key, conf, latencyMs, inGameplay)
    }

    /// Ultra-fast (~45ms TEXT-ONLY) Jev check when ANE OCR detects an on-screen button prompt:
    /// Decides whether pressing the detected prompt aligns with the user's current goals (and avoids store purchases/deletes).
    public func decidePromptGoalMatch(
        promptText: String,
        suggestedButton: String,
        longTermGoal: String,
        shortTermGoal: String
    ) async throws -> (shouldPress: Bool, confidence: Double, latencyMs: Int) {
        let defaultEndpoint = "http://127.0.0.1:8787/v1/decisions"
        guard let url = endpointURL ?? URL(string: defaultEndpoint) else {
            return (false, 0, 0)
        }
        let stateText = "Goal: \(longTermGoal) | ShortGoal: \(shortTermGoal) | OnScreenPrompt: \"\(promptText)\" (button=\(suggestedButton))"
        let payload: [String: Any] = [
            "model": model,
            "input": [["type": "text", "text": stateText]],
            "questions": [
                "prompt_action": [
                    "type": "choice",
                    "instructions": "Press this on-screen button?",
                    "criteria": [
                        "press_now": "Helps current goal (enter car, open door, loot, close phone)",
                        "ignore": "Unrelated, store purchase, delete save, or dangerous"
                    ]
                ]
            ]
        ]
        var request = URLRequest(url: url)
        request.httpMethod = "POST"
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.timeoutInterval = 2.0
        request.httpBody = try JSONSerialization.data(withJSONObject: payload, options: [])

        let started = Date()
        let (data, response) = try await session.data(for: request)
        guard let http = response as? HTTPURLResponse, (200...299).contains(http.statusCode) else {
            return (false, 0, 0)
        }
        let latencyMs = max(1, Int((Date().timeIntervalSince(started) * 1000).rounded()))
        let decoded = try JSONDecoder().decode(DecisionsAPIResponse.self, from: data)
        let ans = decoded.answers["prompt_action"]
        let choice = ans?.choice ?? "ignore"
        let conf = ans?.confidence ?? 0.0
        return (choice == "press_now" && conf >= 0.55, conf, latencyMs)
    }

    private static func prettyJSONString(fromObject obj: Any) -> String {
        guard JSONSerialization.isValidJSONObject(obj),
              let data = try? JSONSerialization.data(withJSONObject: obj, options: [.prettyPrinted, .sortedKeys]),
              let str = String(data: data, encoding: .utf8) else {
            return "{}"
        }
        return str
    }

    private static func prettyJSONString(fromData data: Data) -> String {
        if let obj = try? JSONSerialization.jsonObject(with: data),
           let pretty = try? JSONSerialization.data(withJSONObject: obj, options: [.prettyPrinted, .sortedKeys]),
           let str = String(data: pretty, encoding: .utf8) {
            return str
        }
        return String(data: data, encoding: .utf8) ?? "<binary>"
    }

    private static func topAnswer(from answer: DecisionsAPIResponse.Answer?, fallback: String) -> (String, Double) {
        if let probs = answer?.probabilities, let best = probs.max(by: { $0.value < $1.value }) {
            return (best.key, best.value)
        }
        return (answer?.choice ?? fallback, answer?.confidence ?? 0.0)
    }

    private static func localizeSituation(_ key: String) -> String {
        switch key {
        case "clear_road_driving": return "道路暢通・行駛中"
        case "approaching_turn": return "即將過彎・需依 GPS 轉向"
        case "obstacle_or_stuck": return "前方受阻・碰撞或卡牆"
        case "off_route_or_sidewalk": return "偏離車道／偏離 GPS 路線"
        case "on_foot_exploring": return "步行移動・探索中"
        case "interact_prompt": return "出現互動提示（△／✕）"
        case "lockpick_searching": return "破解開鎖・掃描尋找紅點"
        case "lockpick_red_sweetspot": return "開鎖出現紅點！鎖定方位"
        case "combat_threat": return "交戰狀態・發現威脅"
        case "menu_or_cutscene": return "選單／載入／過場畫面"
        default: return key
        }
    }

    private static func localizeIntent(_ key: String) -> String {
        switch key {
        case "accelerate_follow_gps": return "沿 GPS 路線加速前進"
        case "slow_and_steer_turn": return "減速控油門・穩定過彎"
        case "brake_or_reverse_unstuck": return "煞車／倒車脫困避障"
        case "walk_toward_objective": return "步行靠近目標點"
        case "rotate_camera_scan": return "轉動視角／Focus 偵察"
        case "trigger_interaction": return "觸發互動（上下車／開門）"
        case "sweep_stick_find_red": return "持續繞圈推動香菇頭找紅點"
        case "freeze_stick_on_red": return "定格按住香菇頭鎖定紅點"
        case "engage_or_take_cover": return "瞄準射擊或貼靠掩體"
        case "wait_and_observe": return "暫停輸入・觀察畫面"
        default: return key
        }
    }

    private static func localizeBenefit(_ key: String) -> String {
        switch key {
        case "closer_to_destination": return "穩定接近目標・縮短距離"
        case "avoid_crash_stay_on_road": return "避免撞牆推頭・維持車道"
        case "escape_stuck_state": return "脫離卡死狀態・恢復移動"
        case "complete_interaction_or_enter": return "成功上車／開門／推進提示"
        case "unlock_safe_or_door": return "推進破解進度・解鎖目標"
        case "survive_or_eliminate_threat": return "保全血量・壓制敵方威脅"
        case "prevent_misclick_during_cutscene": return "避免過場／選單誤觸"
        default: return key
        }
    }

    /// Pure Cloud Gemini Decision 2 (`gemini-decision-2`) direct DualSense button/stick evaluator (0 output tokens, ~120–170ms).
    /// Evaluates scene state, discrete buttons, left/right stick axes, and triggers in parallel in a single prefill pass.
    public func decideCloudDirectButtons(
        jpegData: Data,
        shortTermGoal: String,
        recentState: String
    ) async throws -> CloudActionChunk {
        let trimmedKey = apiKey.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmedKey.isEmpty else {
            throw URLError(.userAuthenticationRequired)
        }
        guard let url = endpointURL ?? URL(string: "https://generativelanguage.googleapis.com/v1beta/decisions") else {
            throw URLError(.badURL)
        }
        let decisionModel = isLocalEndpoint ? model : (model.lowercased().contains("decision") ? model : "gemini-decision-2")

        let contextText = """
        GTA 6 PS5 direct DualSense controller policy (Pure Cloud Gemini Decision 2).
        Cloud round-trip latency is ~300ms+. Choose `hold_duration_ms` carefully so running, sprinting, and driving stay smooth without stuttering between requests.
        Goal: \(shortTermGoal)
        State: \(recentState)
        Pick the best immediate button press, stick/trigger values, and hold duration to advance the goal safely.
        Never press PS button. On foot avoid shooting (R1/R2).
        """

        let questions: [String: Any] = [
            "scene_state": [
                "type": "choice",
                "instructions": "Current GTA 6 scene state shown in frame.",
                "criteria": [
                    "on_foot": "Walking or standing on foot",
                    "driving": "Driving a vehicle",
                    "in_car_off": "Seated in stationary car or hotwiring",
                    "swimming": "Swimming in water",
                    "menu": "Pause menu, map, or settings UI",
                    "cutscene": "Story cutscene or dialogue"
                ]
            ],
            "button": [
                "type": "choice",
                "instructions": "Single DualSense face/shoulder/dpad button to press right now.",
                "criteria": [
                    "none": "No button needed",
                    "cross": "Confirm / sprint / accept",
                    "square": "Interact / break window / climb / swim out",
                    "triangle": "Enter or exit vehicle",
                    "circle": "Back / cancel / melee",
                    "l1": "Weapon wheel / left bumper",
                    "r1": "Handbrake / cover / action",
                    "l3": "Focus / horn / stealth",
                    "dpad_up": "Phone / menu up",
                    "dpad_down": "Map zoom / menu down",
                    "dpad_left": "Menu left",
                    "dpad_right": "Menu right",
                    "options": "Pause menu"
                ]
            ],
            "move_y": [
                "type": "choice",
                "instructions": "Left stick vertical axis (forward/backward).",
                "criteria": [
                    "forward": "Push up (-1.0) to walk/move forward",
                    "neutral": "Neutral (0.0)",
                    "back": "Pull down (+1.0) to step back"
                ]
            ],
            "steer": [
                "type": "choice",
                "instructions": "Left stick horizontal axis (steer left/right).",
                "criteria": [
                    "hard_left": "Strong left (-0.85)",
                    "left": "Gentle left (-0.4)",
                    "center": "Straight (0.0)",
                    "right": "Gentle right (+0.4)",
                    "hard_right": "Strong right (+0.85)"
                ]
            ],
            "cam_x": [
                "type": "choice",
                "instructions": "Right stick horizontal camera pan.",
                "criteria": [
                    "left": "Look left (-0.5)",
                    "center": "No pan (0.0)",
                    "right": "Look right (+0.5)"
                ]
            ],
            "throttle": [
                "type": "choice",
                "instructions": "R2 trigger throttle (for driving only).",
                "criteria": [
                    "off": "0.0",
                    "half": "0.55",
                    "full": "0.95"
                ]
            ],
            "brake": [
                "type": "choice",
                "instructions": "L2 trigger brake/reverse (for driving only).",
                "criteria": [
                    "off": "0.0",
                    "light": "0.45",
                    "full": "0.90"
                ]
            ],
            "hold_duration_ms": [
                "type": "choice",
                "instructions": "How long to hold this button/stick/trigger action (cloud latency is ~300ms+). Use longer durations for smooth running and driving; short durations for taps/menus.",
                "criteria": [
                    "tap_200": "200ms - quick tap for menu/interact/prompt",
                    "short_450": "450ms - short nudge, micro-steer, or step",
                    "medium_850": "850ms - smooth walking, cornering, or acceleration",
                    "long_1400": "1400ms - sustained sprint or straight full-throttle driving",
                    "very_long_2000": "2000ms - long highway cruise or continuous straight run"
                ]
            ]
        ]

        let payload: [String: Any] = [
            "model": decisionModel,
            "input": [
                ["text": contextText],
                ["inline_data": [
                    "mime_type": "image/jpeg",
                    "data": jpegData.base64EncodedString()
                ]]
            ],
            "questions": questions
        ]

        var req = URLRequest(url: url)
        req.httpMethod = "POST"
        req.timeoutInterval = 4.0
        req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        req.setValue(trimmedKey, forHTTPHeaderField: "x-goog-api-key")
        req.httpBody = try JSONSerialization.data(withJSONObject: payload)

        let (data, resp) = try await session.data(for: req)
        if let http = resp as? HTTPURLResponse, !(200...299).contains(http.statusCode) {
            let bodySnippet = String(data: data.prefix(240), encoding: .utf8) ?? ""
            throw NSError(
                domain: "GeminiDecision2",
                code: http.statusCode,
                userInfo: [NSLocalizedDescriptionKey: "HTTP \(http.statusCode): \(bodySnippet)"]
            )
        }

        let decoded = try JSONDecoder().decode(DecisionsAPIResponse.self, from: data)
        func pick(_ key: String, _ fallback: String) -> String {
            decoded.answers[key]?.choice ?? fallback
        }

        let sceneState = pick("scene_state", "on_foot")
        let btn = pick("button", "none")
        let moveY = pick("move_y", "neutral")
        let steerKey = pick("steer", "center")
        let camKey = pick("cam_x", "center")
        let thrKey = pick("throttle", "off")
        let brkKey = pick("brake", "off")
        let durKey = pick("hold_duration_ms", "medium_850")

        let holdDurationMs: Int = {
            switch durKey {
            case "tap_200": return 200
            case "short_450": return 450
            case "medium_850": return 850
            case "long_1400": return 1400
            case "very_long_2000": return 2000
            default: return 850
            }
        }()

        let steerVal: Double = {
            switch steerKey {
            case "hard_left": return -0.85
            case "left": return -0.40
            case "right": return 0.40
            case "hard_right": return 0.85
            default: return 0.0
            }
        }()
        let lyVal: Double = (moveY == "forward") ? -0.9 : (moveY == "back" ? 0.85 : 0.0)
        let rxVal: Double = (camKey == "left") ? -0.5 : (camKey == "right" ? 0.5 : 0.0)
        let thrVal: Double = (sceneState == "driving") ? (thrKey == "full" ? 0.95 : (thrKey == "half" ? 0.55 : 0.0)) : 0.0
        let brkVal: Double = (sceneState == "driving") ? (brkKey == "full" ? 0.90 : (brkKey == "light" ? 0.45 : 0.0)) : 0.0
        let buttonsArr: [String] = (btn != "none" && btn != "ps") ? [btn] : []

        let btnDesc = buttonsArr.isEmpty ? "無鍵" : btn.uppercased()
        return CloudActionChunk(
            sceneState: sceneState,
            promptHint: "direct",
            skill: "direct",
            steer: steerVal,
            throttle: thrVal,
            brake: brkVal,
            holdButton: btn,
            durationMs: holdDurationMs,
            reasonZh: "D2直控:\(sceneState) \(btnDesc) \(holdDurationMs)ms",
            receivedAtEpochSec: Date().timeIntervalSince1970,
            buttons: buttonsArr,
            leftX: steerVal,
            leftY: (sceneState == "driving") ? 0.0 : lyVal,
            rightX: rxVal,
            rightY: 0.0,
            source: "decision2"
        )
    }

    /// Pure Cloud Flash Vision Action-Chunk (2–3Hz): sends a single JPEG frame + shortTermGoal + recentState
    /// to Gemini Flash (`gemini-2.5-flash` or configured Flash model) in JSON response mode and returns one
    /// structured `CloudActionChunk` with DIRECT DualSense buttons & stick axes for the local 60Hz Arbiter.
    public func decideCloudActionChunk(
        jpegData: Data,
        shortTermGoal: String,
        recentState: String
    ) async throws -> CloudActionChunk {
        let trimmedKey = apiKey.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmedKey.isEmpty else {
            throw URLError(.userAuthenticationRequired)
        }
        let flashModel: String
        if model.lowercased().contains("flash") {
            flashModel = model
        } else {
            flashModel = "gemini-2.5-flash"
        }
        guard let url = URL(string: "https://generativelanguage.googleapis.com/v1beta/models/\(flashModel):generateContent?key=\(trimmedKey)") else {
            throw URLError(.badURL)
        }

        let prompt = """
        You are a real-time GTA 6 PlayStation 5 direct DualSense controller agent (Pure Cloud). Inspect the game screenshot and return ONLY ONE compact JSON object matching this exact schema:
        {"scene_state":"on_foot|swimming|boarding|in_car_off|driving|menu|cutscene","prompt_hint":"none|lockpick|break_window|hotwire_r|dive_r1|interact","skill":"direct|walk_to_car|break_window|hotwire_r|swim_exit|drive_cruise|k_turn_escape|walk_forward|stop|menu_nav","buttons":["cross|square|triangle|circle|l1|r1|l3|r3|dpad_up|dpad_down|dpad_left|dpad_right|options"],"left_x":-1.0,"left_y":0.0,"right_x":0.0,"right_y":0.0,"steer":-1.0,"throttle":0.0,"brake":0.0,"hold_button":"none|triangle|square|cross|circle|l3","duration_ms":500,"reason_zh":"15字內繁中決策原因"}

        Rules:
        - Goal: \(shortTermGoal)
        - Recent state: \(recentState)
        - Prefer skill="direct" and directly fill `buttons`, `left_x`, `left_y` (-1=forward/up), `right_x`, `right_y`, `throttle` (R2), `brake` (L2). Never output "ps".
        - Cloud round-trip latency is ~300ms+. Set `duration_ms` (200–2500) to how long the buttons/sticks should stay held for smooth motion: ~200ms for menu/prompt taps, 450–700ms for small adjustments, 900–1500ms for running/sprinting/cornering, and 1500–2200ms for straight highway cruising.
        - If swimming / `潛水 R1` is visible: scene_state="swimming", prompt_hint="dive_r1", skill="swim_exit", hold_button="square", steer toward nearest pool edge.
        - If standing right beside a locked car showing `□ 破窗` / `△ 勾門鎖`: scene_state="on_foot", prompt_hint="break_window", skill="break_window", hold_button="square".
        - If seated inside car with `R` hotwire ring above roof and stationary: scene_state="in_car_off", prompt_hint="hotwire_r", skill="hotwire_r", throttle=0, brake=0.
        - If driving: scene_state="driving", skill="drive_cruise" (or "direct" with left_x/throttle/brake), steer in [-1,1], throttle in [0,1], brake in [0,1], avoid shooting (no R1).
        - Return raw JSON only, no markdown fences.
        """

        let payload: [String: Any] = [
            "contents": [[
                "parts": [
                    ["text": prompt],
                    ["inline_data": [
                        "mime_type": "image/jpeg",
                        "data": jpegData.base64EncodedString()
                    ]]
                ]
            ]],
            "generationConfig": [
                "temperature": 0.1,
                "maxOutputTokens": 300,
                "responseMimeType": "application/json",
                "thinkingConfig": [
                    "thinkingBudget": 0
                ]
            ]
        ]

        var req = URLRequest(url: url)
        req.httpMethod = "POST"
        req.timeoutInterval = 8.0
        req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        req.httpBody = try JSONSerialization.data(withJSONObject: payload)

        let (data, resp) = try await session.data(for: req)
        if let http = resp as? HTTPURLResponse, !(200...299).contains(http.statusCode) {
            let bodySnippet = String(data: data.prefix(240), encoding: .utf8) ?? ""
            throw NSError(
                domain: "GeminiCloudActionChunk",
                code: http.statusCode,
                userInfo: [NSLocalizedDescriptionKey: "HTTP \(http.statusCode): \(bodySnippet)"]
            )
        }

        // Extract text from Gemini generateContent JSON
        guard let root = try JSONSerialization.jsonObject(with: data) as? [String: Any],
              let candidates = root["candidates"] as? [[String: Any]],
              let first = candidates.first,
              let content = first["content"] as? [String: Any],
              let parts = content["parts"] as? [[String: Any]],
              let rawText = parts.compactMap({ $0["text"] as? String }).first else {
            throw URLError(.cannotParseResponse)
        }

        // Defensively strip markdown fences and locate JSON object
        var cleaned = rawText.trimmingCharacters(in: .whitespacesAndNewlines)
        if cleaned.hasPrefix("```") {
            cleaned = cleaned.replacingOccurrences(of: "```json", with: "")
                .replacingOccurrences(of: "```", with: "")
                .trimmingCharacters(in: .whitespacesAndNewlines)
        }
        if let firstBrace = cleaned.firstIndex(of: "{"), let lastBrace = cleaned.lastIndex(of: "}") {
            cleaned = String(cleaned[firstBrace...lastBrace])
        }

        guard let jsonData = cleaned.data(using: .utf8),
              let obj = try JSONSerialization.jsonObject(with: jsonData) as? [String: Any] else {
            throw URLError(.cannotParseResponse)
        }

        func doubleVal(_ key: String, fallback: Double) -> Double {
            if let d = obj[key] as? Double { return d }
            if let i = obj[key] as? Int { return Double(i) }
            if let s = obj[key] as? String, let d = Double(s) { return d }
            return fallback
        }
        func intVal(_ key: String, fallback: Int) -> Int {
            if let i = obj[key] as? Int { return i }
            if let d = obj[key] as? Double { return Int(d.rounded()) }
            if let s = obj[key] as? String, let i = Int(s) { return i }
            return fallback
        }

        let sceneState = (obj["scene_state"] as? String ?? "on_foot").trimmingCharacters(in: .whitespacesAndNewlines)
        let promptHint = (obj["prompt_hint"] as? String ?? "none").trimmingCharacters(in: .whitespacesAndNewlines)
        let skill = (obj["skill"] as? String ?? "stop").trimmingCharacters(in: .whitespacesAndNewlines)
        let steer = max(-1.0, min(1.0, doubleVal("steer", fallback: 0.0)))
        let leftX = max(-1.0, min(1.0, doubleVal("left_x", fallback: steer)))
        let leftY = max(-1.0, min(1.0, doubleVal("left_y", fallback: 0.0)))
        let rightX = max(-1.0, min(1.0, doubleVal("right_x", fallback: 0.0)))
        let rightY = max(-1.0, min(1.0, doubleVal("right_y", fallback: 0.0)))
        let throttle = max(0.0, min(1.0, doubleVal("throttle", fallback: 0.0)))
        let brake = max(0.0, min(1.0, doubleVal("brake", fallback: 0.0)))
        let holdButton = (obj["hold_button"] as? String ?? "none").trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        let allowedButtons: Set<String> = ["cross", "square", "triangle", "circle", "l1", "r1", "l3", "r3", "dpad_up", "dpad_down", "dpad_left", "dpad_right", "options", "touchpad"]
        let rawButtons = (obj["buttons"] as? [String]) ?? []
        var buttons = rawButtons.map { $0.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() }.filter { allowedButtons.contains($0) }
        if buttons.isEmpty && allowedButtons.contains(holdButton) {
            buttons = [holdButton]
        }
        let durationMs = max(150, min(2500, intVal("duration_ms", fallback: 500)))
        let reasonZh = (obj["reason_zh"] as? String ?? "").trimmingCharacters(in: .whitespacesAndNewlines)

        return CloudActionChunk(
            sceneState: sceneState,
            promptHint: promptHint,
            skill: skill,
            steer: steer,
            throttle: throttle,
            brake: brake,
            holdButton: holdButton,
            durationMs: durationMs,
            reasonZh: reasonZh,
            receivedAtEpochSec: Date().timeIntervalSince1970,
            buttons: buttons,
            leftX: leftX,
            leftY: leftY,
            rightX: rightX,
            rightY: rightY,
            source: "flash"
        )
    }
}

private struct DecisionsAPIResponse: Decodable {
    struct Answer: Decodable {
        let choice: String?
        let confidence: Double?
        let probabilities: [String: Double]?
    }
    struct Usage: Decodable {
        let total_tokens: Int?
        let total_input_tokens: Int?
        let total_output_tokens: Int?
    }
    let answers: [String: Answer]
    let usage: Usage?
}
