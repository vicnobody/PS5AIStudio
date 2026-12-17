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
    public let routeChoice: String          // "fast_driving_cv" | "local_general_cv" | "qte_reflex" | "escalate_cloud"
    public let routeConfidence: Double
    public let moveChoice: String
    public let moveConfidence: Double
    public let buttonChoice: String
    public let buttonConfidence: Double
    public let holdChoice: String
    public let moveProbabilities: [String: Double]
    public let buttonProbabilities: [String: Double]
    public let dynamicAnswers: [DynamicJevAnswer]
    public let analogOutput: DrivingPhysicsGuard.AnalogControllerOutput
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
        model: String = "gemini-decision-1",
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

    /// Parallel Multi-Question Jev (`gemini-decision-1` Cloud OR `local-d1-omni-600m` Local Apple M4 MLX) call:
    /// Asks `scene`, `throttle`, `steer`, `obstacle`, `button`, `situation`, `intent`, and `expected_benefit` IN PARALLEL
    /// in ONE single forward pass (0 output tokens).
    public func decideFast(
        jpegData: Data,
        previousJPEGData: Data? = nil,
        telemetry: DrivingTelemetry? = nil,
        anePerception: ANEPerceptionResult? = nil,
        directCV: DirectCVFrame? = nil,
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

        if let skill {
            let sceneHint = anePerception?.cvMode != "unknown" ? (anePerception?.cvMode ?? "driving") : (microPart.contains("driving") ? "driving" : (microPart.contains("cracking") ? "cracking_minigame" : "on_foot"))
            let rawSkill = skill.dynamicSkillPrompt(scene: sceneHint, query: "\(goal) \(shortTermGoal ?? "") \(microGoal ?? "")", maxChars: isLocalEndpoint ? 180 : 520)
            let oneLine = rawSkill.replacingOccurrences(of: "\n", with: " ")
            physicsLines.append("[SKILL] \(oneLine)")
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

        // --- LAYER 2: Physics-Grounded Choice Criteria (Local Jev as Smart System-One Router!) ---
        var questionsDict: [String: Any] = [
            "route": [
                "type": "choice",
                "instructions": "Which controller should handle NOW?",
                "criteria": [
                    "fast_driving_cv": "Driving car/bike on road -> 60fps CV",
                    "local_general_cv": "Walking/exploring/simple prompt -> local",
                    "qte_reflex": "Lockpick L/R or mash square QTE",
                    "escalate_cloud": "Menu/dialog/stuck/complex puzzle -> cloud"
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
                "instructions": "Throttle from [3D_DEPTH] & [PHYSICS]?",
                "criteria": [
                    "full_gas": "FRONT=OPEN & COLLISION=SAFE",
                    "cruise_half": "FRONT=TIGHT or CURVE=MOD/traffic",
                    "tap_brake": "COLLISION=IMMINENT or CURVE=SHARP",
                    "reverse": "FRONT=BLOCKED & MOTION=STUCK",
                    "none": "Stop / cutscene / lockpick"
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
                "instructions": "Button (check [ENTITY] PROMPT)?",
                "criteria": [
                    "none": "PROMPT=NONE / driving",
                    "triangle": "PROMPT triangle / enter car",
                    "cross": "PROMPT cross / confirm / jump",
                    "circle": "PROMPT circle / cancel",
                    "focus": "L3+R3 Focus scan",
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

        let routeAns = decoded.answers["route"]
        let sceneAns = decoded.answers["scene"]
        let throttleAns = decoded.answers["throttle"]
        let steerAns = decoded.answers["steer"]
        let obstacleAns = decoded.answers["obstacle"]
        let buttonAns = decoded.answers["button"]
        let situationAns = decoded.answers["situation"]
        let intentAns = decoded.answers["intent"]
        let benefitAns = decoded.answers["expected_benefit"]

        let sceneChoice = sceneAns?.choice ?? "driving"
        let defaultRoute = sceneChoice == "driving" ? "fast_driving_cv" : (sceneChoice == "menu_or_cutscene" ? "escalate_cloud" : "local_general_cv")
        let (routeChoice, routeConf) = Self.topAnswer(from: routeAns, fallback: defaultRoute)
        let throttleChoice = throttleAns?.choice ?? "none"
        let throttleConf = throttleAns?.confidence ?? 0.0
        let steerChoice = steerAns?.choice ?? "straight"
        let steerConf = steerAns?.confidence ?? 0.0
        let obstacleChoice = obstacleAns?.choice ?? "clear"
        let obstacleConf = obstacleAns?.confidence ?? 0.0
        let buttonChoice = buttonAns?.choice ?? "none"
        let buttonConf = buttonAns?.confidence ?? 0.0

        let (sitChoice, sitConf) = Self.topAnswer(from: situationAns, fallback: "clear_road_driving")
        let (intChoice, intConf) = Self.topAnswer(from: intentAns, fallback: "wait_and_observe")
        let (benChoice, benConf) = Self.topAnswer(from: benefitAns, fallback: "closer_to_destination")

        let analog = DrivingPhysicsGuard.computeOutput(
            scene: sceneChoice,
            throttle: throttleChoice,
            steer: steerChoice,
            obstacle: obstacleChoice,
            button: buttonChoice
        )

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
        let sitLabel = Self.localizeSituation(sitChoice)
        let intLabel = Self.localizeIntent(intChoice)
        let benLabel = Self.localizeBenefit(benChoice)
        let obs = "🧠 \(sitLabel) (\(Int((sitConf * 100).rounded()))%) • 🎯 \(intLabel) (\(Int((intConf * 100).rounded()))%) • 📈 \(benLabel) (\(Int((benConf * 100).rounded()))%)\(capTag)"
        let reasoning = displayKeys.isEmpty
            ? "等待／觀察（0 output tokens，\(latencyMs)ms）"
            : "並行控制 [\(displayKeys.joined(separator: " + "))]（脈衝 \(Int(analog.pulseTimeout * 1000))ms，\(latencyMs)ms）"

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
        if let op = obstacleAns?.probabilities {
            for (k, v) in op where k != "clear" { btnProbs["🚧 \(k)"] = v }
        }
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
            moveChoice: "\(throttleChoice) + \(steerChoice)",
            moveConfidence: (throttleConf + steerConf) / 2.0,
            buttonChoice: obstacleChoice == "clear" ? buttonChoice : obstacleChoice,
            buttonConfidence: obstacleChoice == "clear" ? buttonConf : obstacleConf,
            holdChoice: "\(Int(analog.pulseTimeout * 1000))ms",
            moveProbabilities: moveProbs,
            buttonProbabilities: btnProbs,
            dynamicAnswers: dynamicAnswers,
            analogOutput: analog
        )

        return (DecisionWithUsage(decision: decision, usage: usage, latencyMs: latencyMs), meta)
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
        let questions: [String: Any] = [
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
            throw GeminiClientError.httpError(statusCode: (response as? HTTPURLResponse)?.statusCode ?? -1, message: "Local d1 fast text error")
        }

        let latencyMs = max(1, Int((Date().timeIntervalSince(startedAt) * 1000).rounded()))
        let decoded = try JSONDecoder().decode(DecisionsAPIResponse.self, from: data)
        let throttleChoice = decoded.answers["throttle"]?.choice ?? "cruise_half"
        let steerChoice = decoded.answers["steer"]?.choice ?? "straight"
        let obstacleChoice = stuckSeconds >= 1.2 ? "blocked_wall" : "clear"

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
