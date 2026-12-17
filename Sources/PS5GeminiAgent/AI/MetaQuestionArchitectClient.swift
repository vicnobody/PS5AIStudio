import Foundation

public struct DynamicJevQuestion: Codable, Equatable, Identifiable, Sendable {
    public var id: String { name }
    public let name: String
    public let labelZh: String
    public let instructions: String
    public let criteria: [String: String]

    public init(name: String, labelZh: String, instructions: String, criteria: [String: String]) {
        self.name = name
        self.labelZh = labelZh
        self.instructions = instructions
        self.criteria = criteria
    }

    /// Rich starter questions so Jev immediately asks 12 parallel questions even before the first Meta-Agent tick.
    public static let defaultGTA6Pack: [DynamicJevQuestion] = [
        DynamicJevQuestion(
            name: "police_threat",
            labelZh: "警察威脅",
            instructions: "Are police cars, flashing red/blue lights, or wanted stars visible?",
            criteria: [
                "none": "No police or wanted level visible.",
                "nearby_patrol": "Police car nearby, drive calmly to avoid attention.",
                "active_chase": "Wanted stars active or cops chasing — evade immediately!"
            ]
        ),
        DynamicJevQuestion(
            name: "money_opportunity",
            labelZh: "賺錢機會",
            instructions: "Is there a money-making opportunity visible nearby?",
            criteria: [
                "none": "Just road/traffic, keep roaming to find targets.",
                "store_or_bank": "Convenience store, pawn shop, jewelry store, or bank nearby.",
                "high_value_vehicle": "Rare/sports car or armored truck nearby.",
                "loot_or_safe": "Cash, safe, duffel bag, or collectible prompt visible."
            ]
        ),
        DynamicJevQuestion(
            name: "road_hazard",
            labelZh: "前方路況風險",
            instructions: "What immediate driving/navigation hazard is ahead?",
            criteria: [
                "clear": "Open lane ahead, safe to cruise.",
                "traffic_or_peds": "Cars or pedestrians directly ahead — slow down or swerve.",
                "sharp_turn_or_wall": "Sharp corner, barrier, or wall directly in front."
            ]
        ),
        DynamicJevQuestion(
            name: "next_tactical_move",
            labelZh: "戰術切換",
            instructions: "Best tactical switch now?",
            criteria: [
                "keep_cruising": "Keep driving and scouting",
                "stop_and_exit": "Pull over and exit car △",
                "focus_scan_now": "Use L3+R3 Focus scan",
                "evade_and_hide": "Turn into alley to hide"
            ]
        ),
        DynamicJevQuestion(
            name: "indoor_or_doorway",
            labelZh: "室內與門口",
            instructions: "Indoor doorway or exit status?",
            criteria: [
                "outdoors": "Outdoors on street",
                "door_ahead": "Doorway/exit visible ahead",
                "wall_or_corner": "Facing indoor wall, turn cam"
            ]
        ),
        DynamicJevQuestion(
            name: "interact_target",
            labelZh: "互動目標",
            instructions: "Interactable car/NPC/object nearby?",
            criteria: [
                "none": "No prompt nearby",
                "enter_car_prompt": "Near car to enter (△)",
                "open_or_loot": "Door/safe/loot prompt",
                "phone_or_menu": "Phone or menu open (○)"
            ]
        )
    ]
}

public struct DynamicJevAnswer: Codable, Equatable, Sendable {
    public let name: String
    public let labelZh: String
    public let choice: String
    public let confidence: Double
}

public struct MetaAgentPlan: Codable, Equatable, Sendable {
    public let scene: String
    public let moveDirection: String
    public let attentionFocus: String
    public let diagnosis: String
    public let handlingAdvice: String
    public let microGoal: String
    public let speedPolicy: String
    public let recommendedButton: String
    public let dynamicQuestions: [DynamicJevQuestion]
}

/// Calls Google Gemini API (`gemini-3.5-flash-lite`) every ~1–2 seconds with the latest action/Jev logs
/// to dynamically decide: (1) what extra questions Jev should ask right now, and (2) how to handle the situation.
public final class MetaQuestionArchitectClient: @unchecked Sendable {
    public let apiKey: String
    public let model: String
    private let session: URLSession

    public init(
        apiKey: String,
        model: String = "gemini-3.5-flash-lite",
        session: URLSession = .shared
    ) {
        self.apiKey = apiKey
        self.model = model
        self.session = session
    }

    public func analyzeLogsAndDesignQuestions(
        longTermGoal: String,
        shortTermGoal: String,
        currentMicroGoal: String,
        currentScene: String,
        activeSkillContext: String = "",
        recentLogLines: [String],
        telemetrySummary: String,
        currentDynamicQuestionNames: [String],
        jpegData: Data? = nil,
        stepNumber: Int = 0,
        onDebugSnapshot: (@Sendable (JevDebugSnapshot) -> Void)? = nil
    ) async throws -> (MetaAgentPlan, TokenUsage, Int) {
        guard let url = URL(string: "https://generativelanguage.googleapis.com/v1beta/models/\(model):generateContent") else {
            throw GeminiClientError.invalidEndpoint(model: model)
        }

        let logsText = recentLogLines.isEmpty ? "（剛啟動，尚無歷史 log）" : recentLogLines.joined(separator: "\n")

        let systemPrompt = """
        You are the Live Meta-Agent Architect for a PS5 GTA VI autonomous player.
        Every ~1-2 seconds you receive the latest high-frequency Jev & controller logs.
        Your job is TWO-FOLD:
        1. Diagnose what is happening from the logs and decide HOW TO HANDLE IT (`handlingAdvice`, `microGoal`, `speedPolicy`, `recommendedButton`) without ever violating the user's Short-Term Goal.
        2. Design AT LEAST 3 (and up to 10 — be creative and unconstrained!) sharp, situational parallel `choice` questions (`dynamicQuestions`) that our fast local `d1-omni-600M` (Jev) model should ask RIGHT NOW on every frame to understand the scene deeply and play like a pro!
        Feel free to invent ANY helpful tactical questions (e.g. `police_distance`, `cop_line_of_sight`, `escape_alley`, `target_store`, `traffic_density`, `intersection_ahead`, `vehicle_damage`, `pedestrian_risk`, `loot_visibility`, `cover_nearby`, `wanted_heat`, `minimap_icon`, etc.).

        Rules for `dynamicQuestions`:
        - Generate between 3 and 10 questions (at least 3; feel free to add more whenever the scene is complex!).
        - Each question `name` must be short snake_case ASCII. Do NOT reuse core names: scene, throttle, steer, obstacle, button, situation, intent, expected_benefit (those 8 including 認知狀況/動作意圖/預期收益 are ALWAYS asked automatically).
        - `labelZh` must be a concise 2-6 char Traditional Chinese title (e.g. `警察距離`, `逃逸暗巷`, `路口幾何`, `車輛受損`).
        - `criteria` must have 2 to 4 concise options (key: short snake_case, value: concise 4-10 word visual/situational criterion).
        - Output `diagnosis`, `handlingAdvice`, and `microGoal` in concise Traditional Chinese (each under 28 chars).
        - `scene` MUST be the true visual scene you see in the screenshot: `driving`, `on_foot`, `combat`, `cracking_minigame`, or `menu_or_cutscene`. (Do NOT trust `menu_or_cutscene` if you see a character walking indoors or driving!)
        - MENU ENTRY RULE: If you see PS5 Home Screen, User Profile Select, GTA 6 Title/Start Screen, Story Mode menu, or a Resume button, IMMEDIATELY set `recommendedButton` to `cross` (and use `moveDirection` like `slight_left`/`slight_right`/`forward`/`back` to highlight GTA 6 or Story Mode!). If stuck in a Pause menu or Phone menu, set `recommendedButton` to `circle` to return to gameplay!
        - `attentionFocus` chooses WHERE our dynamic foveal zoom should look next: `minimap_gps` (driving GPS), `center_zoom` (car-door lockpick, safe cracking, doorway, target), `top_left_prompt` (tutorial/button hints), `bottom_right_hud` (phone/weapon HUD), `horizon_road` (distant traffic/intersections), or `auto`.
        - VEHICLE ACQUISITION RULE: If the Short-Term Goal involves driving (e.g. 開車 / 載具 / drive) and you are currently `on_foot` with cars visible on the road, set `microGoal` to approach the nearest car, steer toward the road (`slight_left` / `slight_right`), and set `recommendedButton: "triangle"` as soon as close to a car!
        - FOCUS SLOW-MOTION RULE: If the screen looks grey/desaturated with dark vignette (Focus slow-mo stuck ON while just walking/roaming outside), do NOT stay stuck in slow-motion — prefer normal movement and never spam `focus`.
        - CAR DOOR / SAFE LOCKPICK RULE: Whenever an `R` or `L` stick ring/lockpick minigame (such as unlocking a car door with Slim Jim or cracking a safe) is visible on screen, IMMEDIATELY set `scene: "cracking_minigame"`, `attentionFocus: "center_zoom"`, and `recommendedButton: "r_rotate_cw"` (if R stick is shown and NO red glow yet) or `"r_hold_here"` (as soon as RED glow appears!) — or `"l_rotate_cw"` / `"l_hold_here"` for L stick!
        - `moveDirection` tells the 30 FPS controller how to move right now (especially on foot / indoors / menus): `forward`, `slight_left`, `slight_right`, `back`, `turn_cam_left`, `turn_cam_right`, or `none`.
        - `speedPolicy` must be one of: `normal`, `careful`, `fast_evade`, `stop_interact`.
        - `recommendedButton` must be one of: `none`, `triangle`, `cross`, `circle`, `focus`, `r1`, `r_rotate_cw`, `r_hold_here`, `l_rotate_cw`, `l_hold_here`.
        """

        let skillBlock = activeSkillContext.isEmpty ? "" : "\n【目前動態掛載的 Skill 攻略規則】\n\(activeSkillContext)\n"
        let userPrompt = """
        【長期目標】\(longTermGoal)
        【短期目標（不可違反）】\(shortTermGoal)
        【目前超短期目標】\(currentMicroGoal)
        【目前場景】\(currentScene)
        【即時遙測】\(telemetrySummary)\(skillBlock)
        【目前動態題目】\(currentDynamicQuestionNames.joined(separator: ", "))
        【最近 Jev 與動作 Log】
        \(logsText)

        請立刻根據這些 log 回傳：
        1. 我們現在該怎麼處理？
        2. 除了固定的「認知狀況／動作意圖／預期收益」外，請自由發揮設計至少 3 題（最多 10 題）最有助於當下決策的 Jev 平行選擇題！
        """

        var parts: [[String: Any]] = [["text": userPrompt]]
        if let jpeg = jpegData {
            parts.append([
                "inline_data": [
                    "mime_type": "image/jpeg",
                    "data": jpeg.base64EncodedString()
                ]
            ])
        }

        let responseSchema: [String: Any] = [
            "type": "OBJECT",
            "properties": [
                "scene": [
                    "type": "STRING",
                    "enum": ["driving", "on_foot", "combat", "cracking_minigame", "menu_or_cutscene"]
                ],
                "moveDirection": [
                    "type": "STRING",
                    "enum": ["forward", "slight_left", "slight_right", "back", "turn_cam_left", "turn_cam_right", "none"]
                ],
                "attentionFocus": [
                    "type": "STRING",
                    "enum": ["auto", "minimap_gps", "center_zoom", "top_left_prompt", "bottom_right_hud", "horizon_road"]
                ],
                "diagnosis": ["type": "STRING"],
                "handlingAdvice": ["type": "STRING"],
                "microGoal": ["type": "STRING"],
                "speedPolicy": [
                    "type": "STRING",
                    "enum": ["normal", "careful", "fast_evade", "stop_interact"]
                ],
                "recommendedButton": [
                    "type": "STRING",
                    "enum": ["none", "triangle", "cross", "circle", "focus", "r1", "r_rotate_cw", "r_hold_here", "l_rotate_cw", "l_hold_here"]
                ],
                "dynamicQuestions": [
                    "type": "ARRAY",
                    "items": [
                        "type": "OBJECT",
                        "properties": [
                            "name": ["type": "STRING"],
                            "labelZh": ["type": "STRING"],
                            "instructions": ["type": "STRING"],
                            "options": [
                                "type": "ARRAY",
                                "items": [
                                    "type": "OBJECT",
                                    "properties": [
                                        "key": ["type": "STRING"],
                                        "description": ["type": "STRING"]
                                    ],
                                    "required": ["key", "description"]
                                ]
                            ]
                        ],
                        "required": ["name", "labelZh", "instructions", "options"]
                    ]
                ]
            ],
            "required": ["scene", "moveDirection", "attentionFocus", "diagnosis", "handlingAdvice", "microGoal", "speedPolicy", "recommendedButton", "dynamicQuestions"]
        ]

        let payload: [String: Any] = [
            "systemInstruction": ["parts": [["text": systemPrompt]]],
            "contents": [["role": "user", "parts": parts]],
            "generationConfig": [
                "responseMimeType": "application/json",
                "responseSchema": responseSchema,
                "temperature": 0.4,
                "maxOutputTokens": 900
            ]
        ]

        var request = URLRequest(url: url)
        request.httpMethod = "POST"
        request.setValue(apiKey, forHTTPHeaderField: "x-goog-api-key")
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.timeoutInterval = 10.0
        request.httpBody = try JSONSerialization.data(withJSONObject: payload, options: [])

        let started = Date()
        let (data, response) = try await session.data(for: request)
        let latencyMs = max(1, Int((Date().timeIntervalSince(started) * 1000).rounded()))
        let rawRespString = String(data: data, encoding: .utf8) ?? "<binary>"

        if let onDebugSnapshot {
            let df = DateFormatter()
            df.dateFormat = "HH:mm:ss.SSS"
            let prettyResp: String
            if let obj = try? JSONSerialization.jsonObject(with: data),
               let pretty = try? JSONSerialization.data(withJSONObject: obj, options: [.prettyPrinted, .sortedKeys]),
               let str = String(data: pretty, encoding: .utf8) {
                prettyResp = str
            } else {
                prettyResp = rawRespString
            }
            onDebugSnapshot(JevDebugSnapshot(
                id: UUID(),
                step: stepNumber,
                timestamp: df.string(from: Date()),
                isLocal: false,
                endpoint: url.absoluteString,
                model: "☁️ Meta-Agent (\(model))",
                latencyMs: latencyMs,
                sentImageCount: jpegData == nil ? 0 : 1,
                sentImageBytes: jpegData?.count ?? 0,
                questionCount: 1,
                questionNames: ["meta_plan(scene+move+attention+dynamicQuestions)"],
                inputPromptText: userPrompt,
                inputQuestionsJSON: systemPrompt,
                inputImageJPEG: jpegData ?? Data(),
                rawResponseJSON: prettyResp
            ))
        }

        guard let http = response as? HTTPURLResponse, (200...299).contains(http.statusCode) else {
            throw GeminiClientError.httpError(statusCode: (response as? HTTPURLResponse)?.statusCode ?? -1, message: rawRespString)
        }

        let rawResp = try JSONDecoder().decode(MetaGeminiEnvelope.self, from: data)
        let usage = TokenUsage(
            promptTokens: rawResp.usageMetadata?.promptTokenCount ?? 0,
            outputTokens: rawResp.usageMetadata?.candidatesTokenCount ?? 0,
            thoughtTokens: rawResp.usageMetadata?.thoughtsTokenCount ?? 0,
            totalTokens: rawResp.usageMetadata?.totalTokenCount
        )

        guard let text = rawResp.candidates?.first?.content?.parts?.first(where: { $0.thought != true && !($0.text ?? "").isEmpty })?.text,
              let jsonData = text.data(using: .utf8) else {
            throw GeminiClientError.httpError(statusCode: 200, message: "Meta-Agent 回應為空")
        }

        let rawPlan = try JSONDecoder().decode(RawMetaPlan.self, from: jsonData)
        let reserved: Set<String> = ["scene", "throttle", "steer", "obstacle", "button", "situation", "intent", "expected_benefit"]

        let sanitizedQuestions: [DynamicJevQuestion] = rawPlan.dynamicQuestions.compactMap { q in
            let cleanName = q.name
                .lowercased()
                .replacingOccurrences(of: " ", with: "_")
                .filter { $0.isLetter || $0.isNumber || $0 == "_" }
            guard !cleanName.isEmpty, !reserved.contains(cleanName) else { return nil }
            var criteria: [String: String] = [:]
            for opt in q.options.prefix(4) {
                let k = opt.key
                    .lowercased()
                    .replacingOccurrences(of: " ", with: "_")
                    .filter { $0.isLetter || $0.isNumber || $0 == "_" }
                if !k.isEmpty && !opt.description.isEmpty {
                    criteria[k] = opt.description
                }
            }
            guard criteria.count >= 2 else { return nil }
            return DynamicJevQuestion(
                name: cleanName,
                labelZh: q.labelZh.isEmpty ? cleanName : q.labelZh,
                instructions: q.instructions,
                criteria: criteria
            )
        }

        let finalQuestions = sanitizedQuestions.isEmpty ? DynamicJevQuestion.defaultGTA6Pack : Array(sanitizedQuestions.prefix(10))
        let plan = MetaAgentPlan(
            scene: rawPlan.scene,
            moveDirection: rawPlan.moveDirection,
            attentionFocus: rawPlan.attentionFocus,
            diagnosis: rawPlan.diagnosis,
            handlingAdvice: rawPlan.handlingAdvice,
            microGoal: rawPlan.microGoal,
            speedPolicy: rawPlan.speedPolicy,
            recommendedButton: rawPlan.recommendedButton,
            dynamicQuestions: finalQuestions
        )
        return (plan, usage, latencyMs)
    }
}

private struct RawMetaPlan: Decodable {
    struct OptionPair: Decodable {
        let key: String
        let description: String
    }
    struct RawQuestion: Decodable {
        let name: String
        let labelZh: String
        let instructions: String
        let options: [OptionPair]
    }
    let scene: String
    let moveDirection: String
    let attentionFocus: String
    let diagnosis: String
    let handlingAdvice: String
    let microGoal: String
    let speedPolicy: String
    let recommendedButton: String
    let dynamicQuestions: [RawQuestion]
}

private struct MetaGeminiEnvelope: Decodable {
    struct Candidate: Decodable {
        struct Content: Decodable {
            struct Part: Decodable {
                let text: String?
                let thought: Bool?
            }
            let parts: [Part]?
        }
        let content: Content?
    }
    struct UsageMetadata: Decodable {
        let promptTokenCount: Int?
        let candidatesTokenCount: Int?
        let thoughtsTokenCount: Int?
        let totalTokenCount: Int?
    }
    let candidates: [Candidate]?
    let usageMetadata: UsageMetadata?
}
