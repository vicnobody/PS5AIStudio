import Foundation

public enum GeminiClientError: Error, LocalizedError {
    case invalidEndpoint(model: String)
    case networkError(underlying: Error)
    case httpError(statusCode: Int, message: String)
    case emptyCandidateResponse
    case invalidDecisionJSON(rawText: String, underlying: Error)

    public var errorDescription: String? {
        switch self {
        case .invalidEndpoint(let model):
            return "無法組合 Gemini API 端點 URL（model: \(model)）。"
        case .networkError(let underlying):
            return "呼叫 Gemini API 時發生網路錯誤：\(underlying.localizedDescription)"
        case .httpError(let statusCode, let message):
            if statusCode == 401 || statusCode == 403 {
                return "Gemini API 驗證失敗（HTTP \(statusCode)），請檢查 GEMINI_API_KEY 是否正確或具備權限。回應：\(message)"
            }
            return "Gemini API 回傳錯誤（HTTP \(statusCode)）：\(message)"
        case .emptyCandidateResponse:
            return "Gemini API 未回傳任何有效的決策內容（candidates 為空）。"
        case .invalidDecisionJSON(let rawText, let underlying):
            return "無法解析 Gemini 回傳的 GameDecision JSON：\(underlying.localizedDescription)\n原始內容：\(rawText)"
        }
    }
}

public protocol GeminiDeciding: Sendable {
    func decideNextAction(
        jpegData: Data,
        goal: String,
        availableKeys: [String],
        history: [StepRecord]
    ) async throws -> GameDecision
}

public final class GeminiClient: GeminiDeciding, @unchecked Sendable {
    public let apiKey: String
    public let model: String
    public let maxRetries: Int
    public let baseRetryDelaySeconds: Double
    private let session: URLSession

    public init(
        apiKey: String,
        model: String = "gemini-3.5-flash-lite",
        session: URLSession = .shared,
        maxRetries: Int = 2,
        baseRetryDelaySeconds: Double = 1.0
    ) {
        self.apiKey = apiKey
        self.model = model
        self.session = session
        self.maxRetries = max(0, maxRetries)
        self.baseRetryDelaySeconds = max(0, baseRetryDelaySeconds)
    }

    public func decideNextAction(
        jpegData: Data,
        goal: String,
        availableKeys: [String],
        history: [StepRecord]
    ) async throws -> GameDecision {
        try await decideNextActionWithUsage(
            jpegData: jpegData,
            goal: goal,
            availableKeys: availableKeys,
            history: history
        ).decision
    }

    public func decideNextActionWithUsage(
        jpegData: Data,
        goal: String,
        availableKeys: [String],
        history: [StepRecord]
    ) async throws -> DecisionWithUsage {
        let request = try buildRequest(
            jpegData: jpegData,
            goal: goal,
            availableKeys: availableKeys,
            history: history
        )

        let startedAt = Date()
        var attempt = 0
        while true {
            do {
                let (data, response) = try await session.data(for: request)
                guard let httpResponse = response as? HTTPURLResponse else {
                    throw GeminiClientError.httpError(statusCode: -1, message: "非預期的回應類型")
                }

                if (200...299).contains(httpResponse.statusCode) {
                    let (decision, usage) = try Self.decodeDecisionAndUsage(fromAPIResponseData: data)
                    let latencyMs = max(1, Int((Date().timeIntervalSince(startedAt) * 1000).rounded()))
                    return DecisionWithUsage(decision: decision, usage: usage, latencyMs: latencyMs)
                }

                let shouldRetry = httpResponse.statusCode == 429 || (500...599).contains(httpResponse.statusCode)
                if shouldRetry && attempt < maxRetries {
                    let delay = baseRetryDelaySeconds * pow(2.0, Double(attempt))
                    attempt += 1
                    if delay > 0 {
                        try await Task.sleep(nanoseconds: UInt64((delay * 1_000_000_000).rounded()))
                    }
                    continue
                }

                let bodyText = String(data: data, encoding: .utf8) ?? "<binary>"
                throw GeminiClientError.httpError(statusCode: httpResponse.statusCode, message: bodyText)
            } catch let error as GeminiClientError {
                throw error
            } catch is CancellationError {
                throw CancellationError()
            } catch {
                if attempt < maxRetries {
                    let delay = baseRetryDelaySeconds * pow(2.0, Double(attempt))
                    attempt += 1
                    if delay > 0 {
                        try await Task.sleep(nanoseconds: UInt64((delay * 1_000_000_000).rounded()))
                    }
                    continue
                }
                throw GeminiClientError.networkError(underlying: error)
            }
        }
    }

    public func buildRequest(
        jpegData: Data,
        goal: String,
        availableKeys: [String],
        history: [StepRecord]
    ) throws -> URLRequest {
        let encodedModel = model.addingPercentEncoding(withAllowedCharacters: .urlPathAllowed) ?? model
        let urlString = "https://generativelanguage.googleapis.com/v1beta/models/\(encodedModel):generateContent"
        guard let url = URL(string: urlString) else {
            throw GeminiClientError.invalidEndpoint(model: model)
        }

        let payload = Self.buildPayload(
            jpegData: jpegData,
            goal: goal,
            availableKeys: availableKeys,
            history: history
        )

        var request = URLRequest(url: url)
        request.httpMethod = "POST"
        request.setValue(apiKey, forHTTPHeaderField: "x-goog-api-key")
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.httpBody = try JSONSerialization.data(withJSONObject: payload, options: [])
        return request
    }

    public static func buildSystemInstruction(goal: String, availableKeys: [String]) -> String {
        let keyList = availableKeys.joined(separator: ", ")
        return """
        You are an AI agent controlling a PlayStation 5 via Remote Play (chiaki-ng).
        Current Goal: \(goal)

        Allowed key names (ONLY use keys from this list, or return [] to wait/observe):
        [\(keyList)]

        Rules & Safety Guardrails:
        1. NEVER initiate PlayStation Store purchases, checkout, add payment methods, or spend currency.
        2. NEVER delete save data, uninstall games, format storage, or modify PS5 system/account settings.
        3. During loading screens, cutscenes, or transitions, return keys: [] and a short wait duration (e.g. 0.5).
        4. You may combine multiple keys simultaneously (e.g. ["move_forward", "cross"] to run and jump).
        5. Keep duration between 0.08 and 2.0 seconds.
        6. Review the recent action history to avoid repeating stuck actions or menu loops.
        7. Always respond strictly in JSON matching the required schema.
        """
    }

    public static func buildUserPrompt(goal: String, history: [StepRecord]) -> String {
        var lines: [String] = [
            "Goal: \(goal)",
            "Inspect the attached PS5 screenshot and choose the next controller action."
        ]

        if history.isEmpty {
            lines.append("Recent history: (none yet)")
        } else {
            lines.append("Recent history (last \(history.count) steps):")
            for record in history {
                let keysDesc = record.keys.isEmpty ? "wait" : record.keys.joined(separator: "+")
                let durStr = String(format: "%.2f", record.duration)
                lines.append("- Step \(record.step): obs=\"\(record.observation)\" | keys=[\(keysDesc)] | duration=\(durStr)s")
            }
        }

        return lines.joined(separator: "\n")
    }

    static func buildPayload(
        jpegData: Data,
        goal: String,
        availableKeys: [String],
        history: [StepRecord]
    ) -> [String: Any] {
        let systemText = buildSystemInstruction(goal: goal, availableKeys: availableKeys)
        let userText = buildUserPrompt(goal: goal, history: history)

        let responseSchema: [String: Any] = [
            "type": "OBJECT",
            "properties": [
                "observation": [
                    "type": "STRING",
                    "description": "Brief description of the current PS5 game screen state."
                ],
                "reasoning": [
                    "type": "STRING",
                    "description": "Brief reasoning for selecting the next action."
                ],
                "keys": [
                    "type": "ARRAY",
                    "items": ["type": "STRING"],
                    "description": "Array of key names to hold simultaneously; empty [] means wait."
                ],
                "duration": [
                    "type": "NUMBER",
                    "description": "Hold duration in seconds (0.08 to 2.0)."
                ]
            ],
            "required": ["observation", "reasoning", "keys", "duration"]
        ]

        return [
            "systemInstruction": [
                "parts": [
                    ["text": systemText]
                ]
            ],
            "contents": [
                [
                    "role": "user",
                    "parts": [
                        ["text": userText],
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
                "temperature": 0.2,
                "responseMimeType": "application/json",
                "responseSchema": responseSchema
            ]
        ]
    }

    public static func decodeDecision(fromAPIResponseData data: Data) throws -> GameDecision {
        try decodeDecisionAndUsage(fromAPIResponseData: data).0
    }

    public static func decodeDecisionAndUsage(fromAPIResponseData data: Data) throws -> (GameDecision, TokenUsage) {
        let envelope: GenerateContentResponse
        do {
            envelope = try JSONDecoder().decode(GenerateContentResponse.self, from: data)
        } catch {
            let raw = String(data: data, encoding: .utf8) ?? "<binary>"
            throw GeminiClientError.invalidDecisionJSON(rawText: raw, underlying: error)
        }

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

        let cleaned = stripMarkdownCodeFenceIfPresent(text)
        let decision: GameDecision
        do {
            decision = try JSONDecoder().decode(GameDecision.self, from: Data(cleaned.utf8))
        } catch {
            throw GeminiClientError.invalidDecisionJSON(rawText: text, underlying: error)
        }

        let usage: TokenUsage
        if let meta = envelope.usageMetadata {
            usage = TokenUsage(
                promptTokens: meta.promptTokenCount ?? 0,
                outputTokens: meta.candidatesTokenCount ?? 0,
                thoughtTokens: meta.thoughtsTokenCount ?? 0,
                totalTokens: meta.totalTokenCount
            )
        } else {
            usage = .zero
        }
        return (decision, usage)
    }

    private static func stripMarkdownCodeFenceIfPresent(_ text: String) -> String {
        guard text.hasPrefix("```") else { return text }
        var lines = text.components(separatedBy: .newlines)
        if !lines.isEmpty { lines.removeFirst() }
        if let last = lines.last, last.trimmingCharacters(in: .whitespaces) == "```" {
            lines.removeLast()
        }
        return lines.joined(separator: "\n").trimmingCharacters(in: .whitespacesAndNewlines)
    }
}

private struct GenerateContentResponse: Decodable {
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
