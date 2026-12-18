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

    // MARK: Full-State Fact-Checker & Multi-Question Audit Fields (6Q)
    public let isLocalSceneCorrect: Bool
    public let correctedScene: String
    public let isLocalWantedCorrect: Bool
    public let correctedWantedStars: Int?
    public let isLocalActivityCorrect: Bool
    public let correctedActivity: String
    public let isLocalBranchCorrect: Bool
    public let correctedBranch: String
    public let needsWaypointOnMap: Bool
    public let isLocalActionWrong: Bool
    public let wrongBehaviorReason: String
    public let auditSummaryZh: String

    public init(
        scene: String,
        moveDirection: String,
        attentionFocus: String,
        diagnosis: String,
        handlingAdvice: String,
        microGoal: String,
        speedPolicy: String,
        recommendedButton: String,
        dynamicQuestions: [DynamicJevQuestion],
        isLocalSceneCorrect: Bool = true,
        correctedScene: String = "",
        isLocalWantedCorrect: Bool = true,
        correctedWantedStars: Int? = nil,
        isLocalActivityCorrect: Bool = true,
        correctedActivity: String = "",
        isLocalBranchCorrect: Bool = true,
        correctedBranch: String = "",
        needsWaypointOnMap: Bool = false,
        isLocalActionWrong: Bool = false,
        wrongBehaviorReason: String = "",
        auditSummaryZh: String = ""
    ) {
        self.scene = scene
        self.moveDirection = moveDirection
        self.attentionFocus = attentionFocus
        self.diagnosis = diagnosis
        self.handlingAdvice = handlingAdvice
        self.microGoal = microGoal
        self.speedPolicy = speedPolicy
        self.recommendedButton = recommendedButton
        self.dynamicQuestions = dynamicQuestions
        self.isLocalSceneCorrect = isLocalSceneCorrect
        self.correctedScene = correctedScene
        self.isLocalWantedCorrect = isLocalWantedCorrect
        self.correctedWantedStars = correctedWantedStars
        self.isLocalActivityCorrect = isLocalActivityCorrect
        self.correctedActivity = correctedActivity
        self.isLocalBranchCorrect = isLocalBranchCorrect
        self.correctedBranch = correctedBranch
        self.needsWaypointOnMap = needsWaypointOnMap
        self.isLocalActionWrong = isLocalActionWrong
        self.wrongBehaviorReason = wrongBehaviorReason
        self.auditSummaryZh = auditSummaryZh
    }

    private enum CodingKeys: String, CodingKey {
        case scene, moveDirection, attentionFocus, diagnosis, handlingAdvice, microGoal, speedPolicy, recommendedButton, dynamicQuestions
        case isLocalSceneCorrect, correctedScene
        case isLocalWantedCorrect, correctedWantedStars
        case isLocalActivityCorrect, correctedActivity
        case isLocalBranchCorrect, correctedBranch
        case needsWaypointOnMap
        case isLocalActionWrong, wrongBehaviorReason
        case auditSummaryZh
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        self.scene = try c.decode(String.self, forKey: .scene)
        self.moveDirection = try c.decode(String.self, forKey: .moveDirection)
        self.attentionFocus = try c.decode(String.self, forKey: .attentionFocus)
        self.diagnosis = try c.decode(String.self, forKey: .diagnosis)
        self.handlingAdvice = try c.decode(String.self, forKey: .handlingAdvice)
        self.microGoal = try c.decode(String.self, forKey: .microGoal)
        self.speedPolicy = try c.decode(String.self, forKey: .speedPolicy)
        self.recommendedButton = try c.decode(String.self, forKey: .recommendedButton)
        self.dynamicQuestions = try c.decodeIfPresent([DynamicJevQuestion].self, forKey: .dynamicQuestions) ?? []
        self.isLocalSceneCorrect = try c.decodeIfPresent(Bool.self, forKey: .isLocalSceneCorrect) ?? true
        self.correctedScene = try c.decodeIfPresent(String.self, forKey: .correctedScene) ?? ""
        self.isLocalWantedCorrect = try c.decodeIfPresent(Bool.self, forKey: .isLocalWantedCorrect) ?? true
        self.correctedWantedStars = try c.decodeIfPresent(Int.self, forKey: .correctedWantedStars)
        self.isLocalActivityCorrect = try c.decodeIfPresent(Bool.self, forKey: .isLocalActivityCorrect) ?? true
        self.correctedActivity = try c.decodeIfPresent(String.self, forKey: .correctedActivity) ?? ""
        self.isLocalBranchCorrect = try c.decodeIfPresent(Bool.self, forKey: .isLocalBranchCorrect) ?? true
        self.correctedBranch = try c.decodeIfPresent(String.self, forKey: .correctedBranch) ?? ""
        self.needsWaypointOnMap = try c.decodeIfPresent(Bool.self, forKey: .needsWaypointOnMap) ?? false
        self.isLocalActionWrong = try c.decodeIfPresent(Bool.self, forKey: .isLocalActionWrong) ?? false
        self.wrongBehaviorReason = try c.decodeIfPresent(String.self, forKey: .wrongBehaviorReason) ?? ""
        self.auditSummaryZh = try c.decodeIfPresent(String.self, forKey: .auditSummaryZh) ?? ""
    }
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
        localAuditContext: String = "",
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
        You are the Live Cloud Meta-Agent **Full-State Fact-Checker, Multi-Question Auditor & Question Architect** for a PS5 GTA VI autonomous player.
        Every ~1-3 seconds you receive the latest screenshot + local AI claims (`localAuditContext`) + high-frequency Jev & controller logs.
        Your job is THREE-FOLD:
        1. **FACT-CHECK & AUDIT ALL 6 QUESTIONS** against the real screenshot (NEVER blindly trust local sensors — local CV/VLM/HUD can misread sky as wanted stars, misclassify walking as driving, or brake on an empty road!):
           - **Q1 (`isLocalSceneCorrect`, `correctedScene`)**: 本地場景判斷（開車/步行/戰鬥/選單/開鎖）是否正確？若錯請設 `isLocalSceneCorrect: false` 並給出真實 `correctedScene`（`driving` | `on_foot` | `combat` | `menu_or_cutscene` | `cracking_minigame`）；若正確則設 `true` 且 `correctedScene: ""`。
           - **Q2 (`isLocalWantedCorrect`, `correctedWantedStars`)**: 本地通緝星數是否正確（仔細看右上角 5 個星星槽位；白雲、明亮天空、建築或 `$` 金錢文字**不是**星星！）？若錯請設 `isLocalWantedCorrect: false` 並給出正確的 `correctedWantedStars`（0–5 整數）；若正確則設 `true` 且不填或設 `null`。
           - **Q3 (`isLocalActivityCorrect`, `correctedActivity`)**: 本地情境活動（漫遊/開車/執行目標/逃跑/躲藏/需要變裝/戰鬥/選單/過場）是否正確？若錯請設 `isLocalActivityCorrect: false` 並給出 `correctedActivity`（必須符合 `GameplaySituation.rawValue`：`roaming` | `driving_cruising` | `completing_objective` | `fleeing_pursuit` | `hiding_stealth` | `need_disguise_swap` | `combat_engagement` | `menu_planning` | `cutscene_watching`）；若正確則設 `true` 且 `""`。
           - **Q4 (`isLocalBranchCorrect`, `correctedBranch`)**: 本地路由分支是否正確？若錯請設 `isLocalBranchCorrect: false` 並給出 `correctedBranch`（必須符合 `AgentBranch.rawValue`：`driving` | `on_foot_cv` | `combat` | `menu_ocr` | `wanted_evasion` | `cutscene_dialogue`）；若正確則設 `true` 且 `""`。
           - **Q5 (`needsWaypointOnMap`)**: 目前是否需要按 Touchpad 開大地圖設定導航點（例如目標需要長途移動但小地圖沒有導航線）？需要設 `true`，否則 `false`。
           - **Q6 (`isLocalActionWrong`, `wrongBehaviorReason`)**: 本地 AI 剛才的按鍵／動作有沒有異常（例如：明明在走路卻誤判開車、前方沒障礙卻亂煞車、步行時誤開槍、原地卡死、不該停卻停著）？若有請設 `isLocalActionWrong: true`、用精簡繁體中文填 `wrongBehaviorReason`，並同時給出修正後的 `microGoal` 與 `handlingAdvice`！
           - **`auditSummaryZh`**: 一行精簡繁體中文總結本次雲端查核／糾錯結果（例如：`✅ 查核通過：步行漫遊、0星無異常` 或 `⚠️ 糾錯：通緝 3★→0★、步行誤判開車已切回 on_foot_cv`）。
        2. Diagnose what is happening and decide HOW TO HANDLE IT (`handlingAdvice`, `microGoal`, `speedPolicy`, `recommendedButton`) without ever violating the user's Short-Term Goal.
        3. Design AT LEAST 3 (and up to 10 — be creative and unconstrained!) sharp, situational parallel `choice` questions (`dynamicQuestions`) that our fast local `d1-omni-600M` (Jev) model should ask RIGHT NOW on every frame to understand the scene deeply and play like a pro!

        Rules for `dynamicQuestions`:
        - Generate between 3 and 10 questions (at least 3; feel free to add more whenever the scene is complex!).
        - Each question `name` must be short snake_case ASCII. Do NOT reuse core names: scene, throttle, steer, obstacle, button, situation, intent, expected_benefit (those 8 including 認知狀況/動作意圖/預期收益 are ALWAYS asked automatically).
        - `labelZh` must be a concise 2-6 char Traditional Chinese title (e.g. `警察距離`, `逃逸暗巷`, `路口幾何`, `車輛受損`).
        - `criteria` must have 2 to 4 concise options (key: short snake_case, value: concise 4-10 word visual/situational criterion).
        - Output `diagnosis`, `handlingAdvice`, `microGoal`, `wrongBehaviorReason`, and `auditSummaryZh` in concise Traditional Chinese (each under 36 chars).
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
        let auditBlock = localAuditContext.isEmpty ? "" : "\n【本地系統宣稱的完整狀態（請對照畫面逐項查核 Q1–Q6）】\n\(localAuditContext)\n"
        let userPrompt = """
        【長期目標】\(longTermGoal)
        【短期目標（不可違反）】\(shortTermGoal)
        【目前超短期目標】\(currentMicroGoal)
        【目前場景】\(currentScene)
        【即時遙測】\(telemetrySummary)\(auditBlock)\(skillBlock)
        【目前動態題目】\(currentDynamicQuestionNames.joined(separator: ", "))
        【最近 Jev 與動作 Log】
        \(logsText)

        請對照真實畫面完成以下 6 題查核與糾錯，並回傳處置與動態題目：
        - Q1：本地場景判斷（開車/步行/戰鬥/選單）是否正確？若錯請給 `correctedScene`。
        - Q2：本地通緝星數是否正確（看右上角星星，勿把白雲或金錢誤判）？若錯請給 `correctedWantedStars`（0–5）。
        - Q3：本地情境活動（漫遊/開車/逃跑/躲藏/戰鬥/需要變裝）是否正確？若錯請給 `correctedActivity`。
        - Q4：本地路由分支是否正確？若錯請給 `correctedBranch`。
        - Q5：目前是否需要按 Touchpad 開地圖設導航點（`needsWaypointOnMap`）？
        - Q6：本地 AI 剛才的按鍵／動作有沒有異常（亂煞車、誤開槍、卡死）？若有請設 `isLocalActionWrong: true` 並說明 `wrongBehaviorReason`，同時給出修正後的 `microGoal` 與 `handlingAdvice`！
        - 最後給出一行 `auditSummaryZh` 摘要，並設計至少 3 題（最多 10 題）最有助於當下決策的 Jev 平行選擇題。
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
                "isLocalSceneCorrect": ["type": "BOOLEAN"],
                "correctedScene": [
                    "type": "STRING",
                    "enum": ["", "driving", "on_foot", "combat", "cracking_minigame", "menu_or_cutscene"]
                ],
                "isLocalWantedCorrect": ["type": "BOOLEAN"],
                "correctedWantedStars": [
                    "type": "INTEGER",
                    "nullable": true
                ],
                "isLocalActivityCorrect": ["type": "BOOLEAN"],
                "correctedActivity": [
                    "type": "STRING",
                    "enum": [
                        "", "roaming", "driving_cruising", "completing_objective",
                        "fleeing_pursuit", "hiding_stealth", "need_disguise_swap",
                        "combat_engagement", "menu_planning", "cutscene_watching"
                    ]
                ],
                "isLocalBranchCorrect": ["type": "BOOLEAN"],
                "correctedBranch": [
                    "type": "STRING",
                    "enum": ["", "driving", "on_foot_cv", "combat", "menu_ocr", "wanted_evasion", "cutscene_dialogue"]
                ],
                "needsWaypointOnMap": ["type": "BOOLEAN"],
                "isLocalActionWrong": ["type": "BOOLEAN"],
                "wrongBehaviorReason": ["type": "STRING"],
                "auditSummaryZh": ["type": "STRING"],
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
            "required": [
                "scene", "moveDirection", "attentionFocus", "diagnosis", "handlingAdvice",
                "microGoal", "speedPolicy", "recommendedButton",
                "isLocalSceneCorrect", "correctedScene",
                "isLocalWantedCorrect",
                "isLocalActivityCorrect", "correctedActivity",
                "isLocalBranchCorrect", "correctedBranch",
                "needsWaypointOnMap",
                "isLocalActionWrong", "wrongBehaviorReason",
                "auditSummaryZh",
                "dynamicQuestions"
            ]
        ]

        let payload: [String: Any] = [
            "systemInstruction": ["parts": [["text": systemPrompt]]],
            "contents": [["role": "user", "parts": parts]],
            "generationConfig": [
                "responseMimeType": "application/json",
                "responseSchema": responseSchema,
                "temperature": 0.35,
                "maxOutputTokens": 1200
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
                questionCount: 6,
                questionNames: ["audit_6q(scene+wanted+activity+branch+map+action)", "meta_plan(dynamicQuestions)"],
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
        let isWantedCorrect = rawPlan.isLocalWantedCorrect ?? true
        let sanitizedWantedStars: Int? = {
            guard !isWantedCorrect, let rawStars = rawPlan.correctedWantedStars else { return nil }
            return max(0, min(5, rawStars))
        }()

        let plan = MetaAgentPlan(
            scene: rawPlan.scene,
            moveDirection: rawPlan.moveDirection,
            attentionFocus: rawPlan.attentionFocus,
            diagnosis: rawPlan.diagnosis,
            handlingAdvice: rawPlan.handlingAdvice,
            microGoal: rawPlan.microGoal,
            speedPolicy: rawPlan.speedPolicy,
            recommendedButton: rawPlan.recommendedButton,
            dynamicQuestions: finalQuestions,
            isLocalSceneCorrect: rawPlan.isLocalSceneCorrect ?? true,
            correctedScene: (rawPlan.isLocalSceneCorrect ?? true) ? "" : (rawPlan.correctedScene ?? ""),
            isLocalWantedCorrect: isWantedCorrect,
            correctedWantedStars: sanitizedWantedStars,
            isLocalActivityCorrect: rawPlan.isLocalActivityCorrect ?? true,
            correctedActivity: (rawPlan.isLocalActivityCorrect ?? true) ? "" : (rawPlan.correctedActivity ?? ""),
            isLocalBranchCorrect: rawPlan.isLocalBranchCorrect ?? true,
            correctedBranch: (rawPlan.isLocalBranchCorrect ?? true) ? "" : (rawPlan.correctedBranch ?? ""),
            needsWaypointOnMap: rawPlan.needsWaypointOnMap ?? false,
            isLocalActionWrong: rawPlan.isLocalActionWrong ?? false,
            wrongBehaviorReason: (rawPlan.isLocalActionWrong ?? false) ? (rawPlan.wrongBehaviorReason ?? "") : "",
            auditSummaryZh: rawPlan.auditSummaryZh ?? ""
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
    let isLocalSceneCorrect: Bool?
    let correctedScene: String?
    let isLocalWantedCorrect: Bool?
    let correctedWantedStars: Int?
    let isLocalActivityCorrect: Bool?
    let correctedActivity: String?
    let isLocalBranchCorrect: Bool?
    let correctedBranch: String?
    let needsWaypointOnMap: Bool?
    let isLocalActionWrong: Bool?
    let wrongBehaviorReason: String?
    let auditSummaryZh: String?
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
