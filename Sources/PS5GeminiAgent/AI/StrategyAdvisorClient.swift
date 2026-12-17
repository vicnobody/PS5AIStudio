import Foundation

public struct AIProposal: Codable, Equatable, Identifiable, Sendable {
    public let id: UUID
    public let timestamp: String
    public let observation: String
    public let thought: String
    public let microGoal: String
    public let proposedShortTermGoal: String?
    public let proposedLongTermGoal: String?

    public init(
        id: UUID = UUID(),
        timestamp: String,
        observation: String,
        thought: String,
        microGoal: String,
        proposedShortTermGoal: String? = nil,
        proposedLongTermGoal: String? = nil
    ) {
        self.id = id
        self.timestamp = timestamp
        self.observation = observation
        self.thought = thought
        self.microGoal = microGoal
        self.proposedShortTermGoal = proposedShortTermGoal
        self.proposedLongTermGoal = proposedLongTermGoal
    }

    public var requiresUserApproval: Bool {
        let hasShort = proposedShortTermGoal.map { !$0.isEmpty } ?? false
        let hasLong = proposedLongTermGoal.map { !$0.isEmpty } ?? false
        return hasShort || hasLong
    }
}

/// System-2 Thinking Agent:
/// Strict 4-tier hierarchy:
///   Long-Term Goal (User) > Short-Term Goal (User) > Micro-Goal (Agent auto, NEVER violates Short-Term Goal) > Actions (Jev)
public final class StrategyAdvisorClient: @unchecked Sendable {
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

    public func generateThinking(
        jpegData: Data,
        skill: GameSkill,
        longTermGoal: String,
        shortTermGoal: String,
        currentMicroGoal: String,
        recentHistory: [StepRecord]
    ) async throws -> (AIProposal, TokenUsage, Int) {
        let encodedModel = model.addingPercentEncoding(withAllowedCharacters: .urlPathAllowed) ?? model
        guard let url = URL(string: "https://generativelanguage.googleapis.com/v1beta/models/\(encodedModel):generateContent") else {
            throw GeminiClientError.invalidEndpoint(model: model)
        }

        let historyText = recentHistory.suffix(5).map { rec in
            let k = rec.keys.isEmpty ? "wait" : rec.keys.joined(separator: "+")
            return "Step \(rec.step): [\(k)]"
        }.joined(separator: ", ")

        let combinedQuery = "\(longTermGoal) \(shortTermGoal) \(currentMicroGoal)"
        let strategistGuide = skill.strategistGuide(forQuery: combinedQuery, maxModules: 2)

        let systemPrompt = """
        你是 PS5 遊戲《\(skill.gameTitle)》的戰術思考代理（Thinking Agent，繁體中文）。
        必須嚴格遵守四層目標階層：
        1. 長期目標（玩家輸入，最高優先）
        2. 短期目標（玩家輸入，不可違反）
        3. 超短期目標（microGoal，由你自動制定並立即執行，無需核准，但「絕對不可違反」玩家的短期目標與長期目標！）
        4. 即時動作（交由 Jev 引擎執行）

        只有當你認為玩家的「短期目標」或「長期目標」確實需要更改（例如短期目標已完成或遇到障礙）時，才填寫 proposedShortTermGoal 或 proposedLongTermGoal 供玩家核准；否則這兩欄留空字串 ""。
        若畫面處於保險箱、L/R香菇頭破解、載具、武器、消星或賺錢場景，請直接引用攻略知識庫中的密碼或操作技巧！

        \(strategistGuide)

        請全程使用簡潔繁體中文輸出嚴格 JSON。
        """

        let userPrompt = """
        長期目標（玩家）：\(longTermGoal)
        短期目標（玩家，不可違反）：\(shortTermGoal)
        目前超短期目標：\(currentMicroGoal)
        最近按鍵：\(historyText.isEmpty ? "尚無" : historyText)
        請看截圖輸出下一步具體「超短期目標 (microGoal)」與思考理由。
        """

        let schema: [String: Any] = [
            "type": "OBJECT",
            "properties": [
                "observation": ["type": "STRING", "description": "目前遊戲畫面簡短狀態（繁體中文，15字內）"],
                "thought": ["type": "STRING", "description": "思考推論（繁體中文，35字內）"],
                "microGoal": ["type": "STRING", "description": "立即自動執行的超短期目標，嚴格服從短期目標（繁體中文，25字內）"],
                "proposedShortTermGoal": ["type": "STRING", "description": "僅在建議更改玩家短期目標時填寫，否則留空字串"],
                "proposedLongTermGoal": ["type": "STRING", "description": "僅在建議更改玩家長期目標時填寫，否則留空字串"]
            ],
            "required": ["observation", "thought", "microGoal"]
        ]

        let payload: [String: Any] = [
            "systemInstruction": ["parts": [["text": systemPrompt]]],
            "contents": [[
                "role": "user",
                "parts": [
                    ["text": userPrompt],
                    ["inlineData": ["mimeType": "image/jpeg", "data": jpegData.base64EncodedString()]]
                ]
            ]],
            "generationConfig": [
                "temperature": 0.25,
                "responseMimeType": "application/json",
                "responseSchema": schema
            ]
        ]

        var request = URLRequest(url: url)
        request.httpMethod = "POST"
        request.setValue(apiKey, forHTTPHeaderField: "x-goog-api-key")
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.httpBody = try JSONSerialization.data(withJSONObject: payload)

        let startedAt = Date()
        let (data, response) = try await session.data(for: request)
        guard let http = response as? HTTPURLResponse, (200...299).contains(http.statusCode) else {
            let code = (response as? HTTPURLResponse)?.statusCode ?? -1
            let body = String(data: data, encoding: .utf8) ?? ""
            throw GeminiClientError.httpError(statusCode: code, message: body)
        }
        let latencyMs = max(1, Int((Date().timeIntervalSince(startedAt) * 1000).rounded()))

        let envelope = try JSONDecoder().decode(ProposalEnvelope.self, from: data)
        guard let text = envelope.candidates?
            .first?
            .content?
            .parts?
            .filter({ $0.thought != true })
            .compactMap(\.text)
            .joined()
            .trimmingCharacters(in: .whitespacesAndNewlines),
              !text.isEmpty else {
            throw GeminiClientError.emptyCandidateResponse
        }

        let decoded = try JSONDecoder().decode(ProposalPayload.self, from: Data(text.utf8))
        let fmt = DateFormatter()
        fmt.dateFormat = "HH:mm:ss"

        let shortProp = decoded.proposedShortTermGoal?.trimmingCharacters(in: .whitespacesAndNewlines)
        let longProp = decoded.proposedLongTermGoal?.trimmingCharacters(in: .whitespacesAndNewlines)

        let proposal = AIProposal(
            timestamp: fmt.string(from: Date()),
            observation: decoded.observation,
            thought: decoded.thought,
            microGoal: decoded.microGoal,
            proposedShortTermGoal: (shortProp?.isEmpty == false && shortProp != shortTermGoal) ? shortProp : nil,
            proposedLongTermGoal: (longProp?.isEmpty == false && longProp != longTermGoal) ? longProp : nil
        )
        let usage = TokenUsage(
            promptTokens: envelope.usageMetadata?.promptTokenCount ?? 0,
            outputTokens: envelope.usageMetadata?.candidatesTokenCount ?? 0,
            thoughtTokens: envelope.usageMetadata?.thoughtsTokenCount ?? 0,
            totalTokens: envelope.usageMetadata?.totalTokenCount
        )
        return (proposal, usage, latencyMs)
    }
}

private struct ProposalPayload: Decodable {
    let observation: String
    let thought: String
    let microGoal: String
    let proposedShortTermGoal: String?
    let proposedLongTermGoal: String?
}

private struct ProposalEnvelope: Decodable {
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
    struct Usage: Decodable {
        let promptTokenCount: Int?
        let candidatesTokenCount: Int?
        let thoughtsTokenCount: Int?
        let totalTokenCount: Int?
    }
    let candidates: [Candidate]?
    let usageMetadata: Usage?
}
