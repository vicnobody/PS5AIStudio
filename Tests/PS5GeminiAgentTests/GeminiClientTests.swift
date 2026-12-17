import Foundation
import Testing
@testable import PS5GeminiAgent

private final class MockURLProtocol: URLProtocol, @unchecked Sendable {
    private static let lock = NSLock()
    private static var handlers: [String: (URLRequest) throws -> (HTTPURLResponse, Data)] = [:]

    static func register(
        apiKey: String,
        handler: @escaping (URLRequest) throws -> (HTTPURLResponse, Data)
    ) {
        lock.withLock {
            handlers[apiKey] = handler
        }
    }

    static func unregister(apiKey: String) {
        _ = lock.withLock {
            handlers.removeValue(forKey: apiKey)
        }
    }

    override class func canInit(with request: URLRequest) -> Bool {
        true
    }

    override class func canonicalRequest(for request: URLRequest) -> URLRequest {
        request
    }

    override func startLoading() {
        let apiKey = request.value(forHTTPHeaderField: "x-goog-api-key") ?? ""
        let handler = Self.lock.withLock { Self.handlers[apiKey] }

        guard let handler else {
            client?.urlProtocol(self, didFailWithError: URLError(.badURL))
            return
        }

        do {
            let (response, data) = try handler(request)
            client?.urlProtocol(self, didReceive: response, cacheStoragePolicy: .notAllowed)
            client?.urlProtocol(self, didLoad: data)
            client?.urlProtocolDidFinishLoading(self)
        } catch {
            client?.urlProtocol(self, didFailWithError: error)
        }
    }

    override func stopLoading() {}
}

private func makeMockSession() -> URLSession {
    let config = URLSessionConfiguration.ephemeral
    config.protocolClasses = [MockURLProtocol.self]
    return URLSession(configuration: config)
}

private func readBodyData(from request: URLRequest) -> Data? {
    if let body = request.httpBody {
        return body
    }
    guard let stream = request.httpBodyStream else { return nil }
    stream.open()
    defer { stream.close() }
    var data = Data()
    var buffer = [UInt8](repeating: 0, count: 4096)
    while stream.hasBytesAvailable {
        let readCount = stream.read(&buffer, maxLength: buffer.count)
        if readCount <= 0 { break }
        data.append(buffer, count: readCount)
    }
    return data
}

@Suite("GeminiClient Tests")
struct GeminiClientTests {
    @Test("Builds valid Gemini REST request payload and decodes GameDecision")
    func sendsPayloadAndDecodesDecision() async throws {
        let key = "test-key-\(UUID().uuidString)"
        defer { MockURLProtocol.unregister(apiKey: key) }

        let sampleJPEG = Data([0xFF, 0xD8, 0x01, 0x02, 0xFF, 0xD9])
        let history = [
            StepRecord(step: 1, observation: "主選單畫面", keys: ["cross"], duration: 0.2)
        ]

        var capturedURL: String?
        var capturedContentType: String?
        var capturedPayload: [String: Any]?

        MockURLProtocol.register(apiKey: key) { request in
            capturedURL = request.url?.absoluteString
            capturedContentType = request.value(forHTTPHeaderField: "Content-Type")
            if let body = readBodyData(from: request) {
                capturedPayload = try JSONSerialization.jsonObject(with: body) as? [String: Any]
            }

            let decisionJSON = #"{"observation":"進入關卡","reasoning":"向前移動並跳躍","keys":["move_forward","cross"],"duration":0.35}"#
            let responseObj: [String: Any] = [
                "candidates": [
                    [
                        "content": [
                            "parts": [
                                ["text": decisionJSON]
                            ]
                        ]
                    ]
                ]
            ]
            let responseData = try JSONSerialization.data(withJSONObject: responseObj)
            let httpResponse = HTTPURLResponse(
                url: request.url!,
                statusCode: 200,
                httpVersion: nil,
                headerFields: ["Content-Type": "application/json"]
            )!
            return (httpResponse, responseData)
        }

        let client = GeminiClient(
            apiKey: key,
            model: "gemini-2.5-flash",
            session: makeMockSession(),
            maxRetries: 2,
            baseRetryDelaySeconds: 0.01
        )

        let decision = try await client.decideNextAction(
            jpegData: sampleJPEG,
            goal: "往前跳過懸崖",
            availableKeys: ["move_forward", "cross"],
            history: history
        )

        #expect(capturedURL == "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent")
        #expect(capturedContentType == "application/json")
        #expect(decision == GameDecision(
            observation: "進入關卡",
            reasoning: "向前移動並跳躍",
            keys: ["move_forward", "cross"],
            duration: 0.35
        ))

        let generationConfig = capturedPayload?["generationConfig"] as? [String: Any]
        #expect(generationConfig?["responseMimeType"] as? String == "application/json")
        #expect(generationConfig?["responseSchema"] != nil)

        let contents = capturedPayload?["contents"] as? [[String: Any]]
        let parts = contents?.first?["parts"] as? [[String: Any]]
        let inlineData = parts?.last?["inlineData"] as? [String: Any]
        #expect(inlineData?["mimeType"] as? String == "image/jpeg")
        #expect(inlineData?["data"] as? String == sampleJPEG.base64EncodedString())
    }

    @Test("Retries up to 2 times on HTTP 429 and succeeds on third attempt")
    func retriesOn429ThenSucceeds() async throws {
        let key = "retry-key-\(UUID().uuidString)"
        defer { MockURLProtocol.unregister(apiKey: key) }

        let counterLock = NSLock()
        var attempts = 0

        MockURLProtocol.register(apiKey: key) { request in
            let current = counterLock.withLock { () -> Int in
                attempts += 1
                return attempts
            }

            if current < 3 {
                let httpResponse = HTTPURLResponse(
                    url: request.url!,
                    statusCode: 429,
                    httpVersion: nil,
                    headerFields: nil
                )!
                return (httpResponse, Data("rate limited".utf8))
            }

            let responseObj: [String: Any] = [
                "candidates": [
                    ["content": ["parts": [["text": #"{"observation":"ok","reasoning":"retry ok","keys":[],"duration":0.2}"#]]]]
                ]
            ]
            let responseData = try JSONSerialization.data(withJSONObject: responseObj)
            let httpResponse = HTTPURLResponse(
                url: request.url!,
                statusCode: 200,
                httpVersion: nil,
                headerFields: nil
            )!
            return (httpResponse, responseData)
        }

        let client = GeminiClient(
            apiKey: key,
            session: makeMockSession(),
            maxRetries: 2,
            baseRetryDelaySeconds: 0.01
        )

        let decision = try await client.decideNextAction(
            jpegData: Data([0xFF, 0xD8]),
            goal: "測試重試",
            availableKeys: ["cross"],
            history: []
        )

        #expect(attempts == 3)
        #expect(decision.observation == "ok")
    }

    @Test("Does not retry on HTTP 401 unauthorized")
    func doesNotRetryOn401() async {
        let key = "unauth-key-\(UUID().uuidString)"
        defer { MockURLProtocol.unregister(apiKey: key) }

        let counterLock = NSLock()
        var attempts = 0

        MockURLProtocol.register(apiKey: key) { request in
            counterLock.withLock { attempts += 1 }
            let httpResponse = HTTPURLResponse(
                url: request.url!,
                statusCode: 401,
                httpVersion: nil,
                headerFields: nil
            )!
            return (httpResponse, Data("invalid api key".utf8))
        }

        let client = GeminiClient(
            apiKey: key,
            session: makeMockSession(),
            maxRetries: 2,
            baseRetryDelaySeconds: 0.01
        )

        do {
            _ = try await client.decideNextAction(
                jpegData: Data([0xFF, 0xD8]),
                goal: "測試 401",
                availableKeys: ["cross"],
                history: []
            )
            Issue.record("Expected GeminiClientError.httpError(401)")
        } catch let error as GeminiClientError {
            if case .httpError(let statusCode, _) = error {
                #expect(statusCode == 401)
            } else {
                Issue.record("Unexpected GeminiClientError: \(error)")
            }
        } catch {
            Issue.record("Unexpected error: \(error)")
        }

        #expect(attempts == 1)
    }
}
