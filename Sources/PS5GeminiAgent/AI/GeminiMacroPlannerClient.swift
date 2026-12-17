import Foundation

/// A single timed DualSense action step inside a multi-step Gemini Macro plan.
public struct MacroActionStep: Codable, Equatable, Sendable {
    public let lx: Double          // -1.0 (left) ... +1.0 (right)
    public let ly: Double          // -1.0 (up/forward) ... +1.0 (down/back)
    public let rx: Double          // -1.0 (cam left) ... +1.0 (cam right)
    public let ry: Double          // -1.0 (cam up) ... +1.0 (cam down)
    public let r2: Double          // 0.0 ... 1.0 (accelerate / shoot)
    public let l2: Double          // 0.0 ... 1.0 (brake / reverse / aim)
    public let buttons: [String]   // ["cross","circle","square","triangle","l1","r1","l3","r3","dpad_up","dpad_down","dpad_left","dpad_right","options","touchpad","r_rotate_cw","l_rotate_cw"]
    public let duration: Double    // 0.08 ... 1.8 seconds
    public let note: String?       // Brief explanation of this step

    public var summaryText: String {
        var parts: [String] = []
        if r2 > 0.05 { parts.append("R2:\(Int(r2 * 100))%") }
        if l2 > 0.05 { parts.append("L2:\(Int(l2 * 100))%") }
        if abs(lx) > 0.1 || abs(ly) > 0.1 { parts.append(String(format: "L(%.1f,%.1f)", lx, ly)) }
        if abs(rx) > 0.1 || abs(ry) > 0.1 { parts.append(String(format: "R(%.1f,%.1f)", rx, ry)) }
        if !buttons.isEmpty { parts.append(buttons.joined(separator: "+")) }
        if parts.isEmpty { parts.append("觀察等待") }
        return "\(parts.joined(separator: " ")) (\(String(format: "%.2f", duration))s)"
    }
}

/// Structured multi-step gameplay decision returned by Cloud Gemini (`gemini-2.5-flash`).
public struct MacroActionPlan: Codable, Equatable, Sendable {
    public let scene: String            // "driving" | "on_foot" | "cracking_minigame" | "combat" | "menu_or_cutscene" | "flying"
    public let observation: String      // What is clearly visible on screen right now
    public let plan: String             // Immediate tactical reasoning aligned with user goals
    public let steps: [MacroActionStep] // 1 to 4 sequential timed DualSense steps
}

/// Clean, high-IQ Cloud Gemini Macro Planner (Route 2):
/// Sends ONE crisp 960px PS5 frame + goals + active GTA 6 Skill + rolling history,
/// and receives a fluid 1–4 step analog DualSense action sequence (`MacroActionPlan`).
public final class GeminiMacroPlannerClient: @unchecked Sendable {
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

    public func planMacro(
        jpegData: Data,
        longTermGoal: String,
        shortTermGoal: String,
        skill: GameSkill,
        recentHistory: [StepRecord],
        stepNumber: Int,
        onDebugSnapshot: (@Sendable (JevDebugSnapshot) -> Void)? = nil
    ) async throws -> (plan: MacroActionPlan, usage: TokenUsage, latencyMs: Int) {
        guard let url = URL(string: "https://generativelanguage.googleapis.com/v1beta/models/\(model):generateContent") else {
            throw GeminiClientError.invalidEndpoint(model: model)
        }

        let histText: String
        if recentHistory.isEmpty {
            histText = "（剛啟動，尚無歷史步驟）"
        } else {
            histText = recentHistory.suffix(5).map { rec in
                "Step \(rec.step): \(rec.observation) → [\(rec.keys.joined(separator: ", "))]"
            }.joined(separator: "\n")
        }

        let skillContext = skill.dynamicSkillPrompt(
            scene: "general",
            query: "\(longTermGoal) \(shortTermGoal)",
            maxChars: 1200
        )

        let systemInstruction = """
        你是一位精通《\(skill.gameTitle)》的 PS5 DualSense 高階實戰 AI 玩家。
        你每次會看到一張清晰的 PS5 遊戲畫面，請輸出一段 **1 到 4 步的連貫手把動作序列（JSON）**，讓角色流暢且有智慧地達成使用者目標。

        【DualSense 座標與按鍵規範】
        - `lx`：左搖桿左右（-1.0 最左，0.0 居中，+1.0 最右）
        - `ly`：左搖桿上下（-1.0 往前走/跑，0.0 居中，+1.0 往後退）
        - `rx`, `ry`：右搖桿控制鏡頭（-1.0 左/上，+1.0 右/下）
        - `r2`：油門 / 開槍（0.0~1.0）；`l2`：煞車 / 倒車 / 瞄準（0.0~1.0）
        - `buttons` 可用按鍵：`cross`（✕ 確認/衝刺/跳）、`circle`（○ 取消/蹲下）、`square`（□ 攻擊/搶車掙脫）、`triangle`（△ 上下車/互動）、`l1`、`r1`、`l3`、`r3`、`dpad_up`、`dpad_down`、`dpad_left`、`dpad_right`、`options`、`touchpad`
        - **注意**：走路時用 `ly = -1.0`（可搭配 `buttons: ["cross"]` 跑步），**不要**按 `r2`；開車時用 `r2` 加速、`lx` 轉向、`l2` 煞車/倒車（過急彎時 `r2` 降到 `0.35~0.5`）。
        - 若在選單／標題畫面：用 `dpad_up/down/left/right` 與 `cross` 進入遊戲。
        - 若卡牆或撞到障礙物：開車就給 `l2 = 0.9` + `lx = ±0.9` 倒車轉向 `0.8s`；走路就給 `ly = 0.8` 退後並用 `rx` 轉鏡頭。
        - 若在過場動畫／讀取畫面：回傳 1 步全 0 的觀察步驟（`duration: 1.0`）。
        - 嚴格禁止：PS Store 結帳購買、刪除存檔、更改 PS5 主機系統設定。
        """

        let userPrompt = """
        【長期目標】\(longTermGoal)
        【短期目標（最高優先，必須遵守）】\(shortTermGoal)
        【相關遊戲攻略提示】
        \(skillContext)
        【最近 5 步行動紀錄（避免重複卡死）】
        \(histText)

        請仔細觀察這張 PS5 畫面（包含小地圖、前方道路/障礙、互動按鈕提示、選單或載具狀態），規劃接下來 1～4 步流暢的 DualSense 動作序列（總時長建議約 1.0～2.2 秒）。
        """

        let schema: [String: Any] = [
            "type": "OBJECT",
            "properties": [
                "scene": [
                    "type": "STRING",
                    "enum": ["driving", "on_foot", "cracking_minigame", "combat", "menu_or_cutscene", "flying"]
                ],
                "observation": ["type": "STRING"],
                "plan": ["type": "STRING"],
                "steps": [
                    "type": "ARRAY",
                    "items": [
                        "type": "OBJECT",
                        "properties": [
                            "lx": ["type": "NUMBER"],
                            "ly": ["type": "NUMBER"],
                            "rx": ["type": "NUMBER"],
                            "ry": ["type": "NUMBER"],
                            "r2": ["type": "NUMBER"],
                            "l2": ["type": "NUMBER"],
                            "buttons": ["type": "ARRAY", "items": ["type": "STRING"]],
                            "duration": ["type": "NUMBER"],
                            "note": ["type": "STRING"]
                        ],
                        "required": ["lx", "ly", "rx", "ry", "r2", "l2", "buttons", "duration"]
                    ]
                ]
            ],
            "required": ["scene", "observation", "plan", "steps"]
        ]

        let payload: [String: Any] = [
            "systemInstruction": [
                "parts": [["text": systemInstruction]]
            ],
            "contents": [
                [
                    "role": "user",
                    "parts": [
                        ["text": userPrompt],
                        [
                            "inlineData": [
                                "mimeType": "image/jpeg",
                                "data": jpegData.base64EncodedString()
                            ]
                        ]
                    ]
                ]
            ],
            "generationConfig": [
                "responseMimeType": "application/json",
                "responseSchema": schema,
                "temperature": 0.2,
                "maxOutputTokens": 600
            ]
        ]

        var req = URLRequest(url: url)
        req.httpMethod = "POST"
        req.setValue(apiKey, forHTTPHeaderField: "x-goog-api-key")
        req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        req.timeoutInterval = 18.0
        req.httpBody = try JSONSerialization.data(withJSONObject: payload, options: [])

        let t0 = Date()
        let (data, resp) = try await session.data(for: req)
        guard let http = resp as? HTTPURLResponse else {
            throw GeminiClientError.httpError(statusCode: -1, message: "非預期的 HTTP 回應")
        }
        guard (200...299).contains(http.statusCode) else {
            let body = String(data: data, encoding: .utf8) ?? "<binary>"
            throw GeminiClientError.httpError(statusCode: http.statusCode, message: body)
        }

        let latencyMs = max(1, Int((Date().timeIntervalSince(t0) * 1000.0).rounded()))

        struct Envelope: Decodable {
            struct Candidate: Decodable {
                struct Content: Decodable {
                    struct Part: Decodable { let text: String? }
                    let parts: [Part]?
                }
                let content: Content?
            }
            struct UsageMeta: Decodable {
                let promptTokenCount: Int?
                let candidatesTokenCount: Int?
                let thoughtsTokenCount: Int?
                let totalTokenCount: Int?
            }
            let candidates: [Candidate]?
            let usageMetadata: UsageMeta?
        }

        let env = try JSONDecoder().decode(Envelope.self, from: data)
        guard let rawJSON = env.candidates?.first?.content?.parts?.compactMap(\.text).joined(),
              let jsonData = rawJSON.data(using: .utf8) else {
            throw GeminiClientError.httpError(statusCode: 200, message: "Gemini 回傳空內容")
        }

        let decodedPlan = try JSONDecoder().decode(MacroActionPlan.self, from: jsonData)
        let usage = TokenUsage(
            promptTokens: env.usageMetadata?.promptTokenCount ?? 0,
            outputTokens: env.usageMetadata?.candidatesTokenCount ?? 0,
            thoughtTokens: env.usageMetadata?.thoughtsTokenCount ?? 0,
            totalTokens: env.usageMetadata?.totalTokenCount
        )

        if let onDebugSnapshot {
            let df = DateFormatter()
            df.dateFormat = "HH:mm:ss.SSS"
            onDebugSnapshot(JevDebugSnapshot(
                id: UUID(),
                step: stepNumber,
                timestamp: df.string(from: Date()),
                isLocal: false,
                endpoint: url.absoluteString,
                model: "☁️ Macro(\(model))",
                latencyMs: latencyMs,
                sentImageCount: 1,
                sentImageBytes: jpegData.count,
                questionCount: decodedPlan.steps.count,
                questionNames: [decodedPlan.scene],
                inputPromptText: userPrompt,
                inputQuestionsJSON: "{\"mode\":\"gemini_macro_planner\",\"steps\":\(decodedPlan.steps.count)}",
                inputImageJPEG: jpegData,
                rawResponseJSON: rawJSON
            ))
        }

        return (decodedPlan, usage, latencyMs)
    }
}
