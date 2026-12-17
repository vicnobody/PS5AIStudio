import Foundation

public final class MCPServer {
    public let keymap: Keymap
    private let frameProvider: any FrameProvider
    private let safetyGuard: SafetyGuard

    public init(
        keymap: Keymap,
        frameProvider: any FrameProvider = LiveFrameProvider(),
        safetyGuard: SafetyGuard
    ) {
        self.keymap = keymap
        self.frameProvider = frameProvider
        self.safetyGuard = safetyGuard
    }

    public func runStdioLoop() async {
        let modeNote = safetyGuard.isLive ? "LIVE" : "DRY-RUN"
        logError("[MCPServer] PS5GeminiAgent MCP Server 已啟動（模式：\(modeNote)，等待 stdin JSON-RPC 2.0 訊息）")

        while let line = readLine(strippingNewline: true) {
            if Task.isCancelled { break }
            let trimmed = line.trimmingCharacters(in: .whitespacesAndNewlines)
            if trimmed.isEmpty { continue }

            if let responseLine = await handleMessageLine(trimmed) {
                if let data = (responseLine + "\n").data(using: .utf8) {
                    FileHandle.standardOutput.write(data)
                }
            }
        }
    }

    public func handleMessageLine(_ line: String) async -> String? {
        guard let data = line.data(using: .utf8),
              let jsonObject = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            return encodeJSON(errorResponse(id: nil, code: -32700, message: "Parse error: 無效的 JSON"))
        }

        let id = jsonObject["id"]
        guard let method = jsonObject["method"] as? String else {
            // If it's a notification without id, ignore; otherwise invalid request
            guard id != nil else { return nil }
            return encodeJSON(errorResponse(id: id, code: -32600, message: "Invalid Request: 缺少 method"))
        }

        // Notifications have no "id" and expect no response.
        let isNotification = (id == nil)
        let params = jsonObject["params"] as? [String: Any] ?? [:]

        switch method {
        case "initialize":
            let result: [String: Any] = [
                "protocolVersion": "2024-11-05",
                "capabilities": [
                    "tools": [:]
                ],
                "serverInfo": [
                    "name": "PS5GeminiAgent",
                    "version": "1.0.0"
                ]
            ]
            return isNotification ? nil : encodeJSON(successResponse(id: id, result: result))

        case "notifications/initialized":
            return nil

        case "ping":
            return isNotification ? nil : encodeJSON(successResponse(id: id, result: [:]))

        case "tools/list":
            let result: [String: Any] = ["tools": toolDefinitions()]
            return isNotification ? nil : encodeJSON(successResponse(id: id, result: result))

        case "tools/call":
            guard let toolName = params["name"] as? String else {
                return isNotification ? nil : encodeJSON(errorResponse(id: id, code: -32602, message: "Invalid params: 缺少工具名稱 name"))
            }
            let arguments = params["arguments"] as? [String: Any] ?? [:]
            let result = await executeTool(name: toolName, arguments: arguments)
            return isNotification ? nil : encodeJSON(successResponse(id: id, result: result))

        default:
            return isNotification ? nil : encodeJSON(errorResponse(id: id, code: -32601, message: "Method not found: \(method)"))
        }
    }

    private func toolDefinitions() -> [[String: Any]] {
        let keyListDesc = keymap.availableKeyNames.joined(separator: ", ")
        return [
            [
                "name": "ps5_look",
                "description": "擷取目前 chiaki-ng 視窗的 PS5 遊戲畫面並回傳 Base64 JPEG 截圖。",
                "inputSchema": [
                    "type": "object",
                    "properties": [:],
                    "additionalProperties": false
                ]
            ],
            [
                "name": "ps5_press",
                "description": "在 PS5（chiaki-ng）上同時按住指定按鍵一段時間後釋放，並回傳最新截圖。可用按鍵：\(keyListDesc)",
                "inputSchema": [
                    "type": "object",
                    "properties": [
                        "keys": [
                            "type": "array",
                            "items": ["type": "string"],
                            "description": "要同時按住的按鍵名稱陣列，空陣列 [] 代表等待觀察。"
                        ],
                        "duration": [
                            "type": "number",
                            "description": "按住秒數（由 SafetyGuard 限幅在 0.08 ~ 2.0 秒之間）。"
                        ]
                    ],
                    "required": ["keys", "duration"]
                ]
            ],
            [
                "name": "ps5_play",
                "description": "依序執行一組定時動作序列 [{keys, duration, delayAfter}]，完成後回傳最終截圖。可用按鍵：\(keyListDesc)",
                "inputSchema": [
                    "type": "object",
                    "properties": [
                        "actions": [
                            "type": "array",
                            "items": [
                                "type": "object",
                                "properties": [
                                    "keys": [
                                        "type": "array",
                                        "items": ["type": "string"]
                                    ],
                                    "duration": [
                                        "type": "number"
                                    ],
                                    "delayAfter": [
                                        "type": "number",
                                        "description": "此動作結束後等待的秒數（0.0 ~ 5.0，選填）。"
                                    ]
                                ],
                                "required": ["keys", "duration"]
                            ]
                        ]
                    ],
                    "required": ["actions"]
                ]
            ]
        ]
    }

    private func executeTool(name: String, arguments: [String: Any]) async -> [String: Any] {
        do {
            switch name {
            case "ps5_look":
                let frame = try await frameProvider.captureFrame(ownerKeyword: keymap.windowOwnerKeyword)
                let summary = "已擷取視窗「\(frame.windowInfo.ownerName)」(\(Int(frame.windowInfo.frame.width))x\(Int(frame.windowInfo.frame.height)))，JPEG 大小 \(frame.jpegData.count) bytes。"
                return imageToolResult(summary: summary, jpegData: frame.jpegData)

            case "ps5_press":
                let keys = arguments["keys"] as? [String] ?? []
                let duration = (arguments["duration"] as? NSNumber)?.doubleValue ?? SafetyGuard.minDuration

                let beforeFrame = try await frameProvider.captureFrame(ownerKeyword: keymap.windowOwnerKeyword)
                let action = try await safetyGuard.executeAction(
                    keys: keys,
                    duration: duration,
                    keymap: keymap,
                    targetPID: beforeFrame.windowInfo.ownerPID
                )
                let afterFrame = try await frameProvider.captureFrame(ownerKeyword: keymap.windowOwnerKeyword)

                let mode = safetyGuard.isLive ? "LIVE" : "DRY-RUN"
                let keyText = action.validKeyNames.isEmpty ? "wait" : action.validKeyNames.joined(separator: "+")
                let summary = "[\(mode)] 已執行動作 [\(keyText)] 持續 \(String(format: "%.2f", action.clampedDuration))s。"
                return imageToolResult(summary: summary, jpegData: afterFrame.jpegData)

            case "ps5_play":
                guard let actionItems = arguments["actions"] as? [[String: Any]], !actionItems.isEmpty else {
                    return errorToolResult("參數錯誤：actions 必須為非空陣列。")
                }

                let initialFrame = try await frameProvider.captureFrame(ownerKeyword: keymap.windowOwnerKeyword)
                var summaries: [String] = []

                for (idx, item) in actionItems.enumerated() {
                    let keys = item["keys"] as? [String] ?? []
                    let duration = (item["duration"] as? NSNumber)?.doubleValue ?? SafetyGuard.minDuration
                    let rawDelay = (item["delayAfter"] as? NSNumber)?.doubleValue ?? 0.0
                    let delayAfter = min(max(rawDelay.isFinite ? rawDelay : 0.0, 0.0), 5.0)

                    let sanitized = try await safetyGuard.executeAction(
                        keys: keys,
                        duration: duration,
                        keymap: keymap,
                        targetPID: initialFrame.windowInfo.ownerPID
                    )
                    let keyText = sanitized.validKeyNames.isEmpty ? "wait" : sanitized.validKeyNames.joined(separator: "+")
                    summaries.append("#\(idx + 1): [\(keyText)] \(String(format: "%.2f", sanitized.clampedDuration))s")

                    if delayAfter > 0 && idx < actionItems.count - 1 {
                        let nanos = UInt64((delayAfter * 1_000_000_000).rounded())
                        try await Task.sleep(nanoseconds: nanos)
                    }
                }

                let finalFrame = try await frameProvider.captureFrame(ownerKeyword: keymap.windowOwnerKeyword)
                let mode = safetyGuard.isLive ? "LIVE" : "DRY-RUN"
                let summary = "[\(mode)] 已依序執行 \(actionItems.count) 個動作：\(summaries.joined(separator: ", "))"
                return imageToolResult(summary: summary, jpegData: finalFrame.jpegData)

            default:
                return errorToolResult("未知的工具名稱：\(name)")
            }
        } catch {
            return errorToolResult("執行工具 \(name) 失敗：\(error.localizedDescription)")
        }
    }

    private func imageToolResult(summary: String, jpegData: Data) -> [String: Any] {
        [
            "content": [
                [
                    "type": "text",
                    "text": summary
                ],
                [
                    "type": "image",
                    "data": jpegData.base64EncodedString(),
                    "mimeType": "image/jpeg"
                ]
            ],
            "isError": false
        ]
    }

    private func errorToolResult(_ message: String) -> [String: Any] {
        [
            "content": [
                [
                    "type": "text",
                    "text": message
                ]
            ],
            "isError": true
        ]
    }

    private func successResponse(id: Any?, result: [String: Any]) -> [String: Any] {
        var payload: [String: Any] = [
            "jsonrpc": "2.0",
            "result": result
        ]
        if let id { payload["id"] = id }
        return payload
    }

    private func errorResponse(id: Any?, code: Int, message: String) -> [String: Any] {
        var payload: [String: Any] = [
            "jsonrpc": "2.0",
            "error": [
                "code": code,
                "message": message
            ]
        ]
        payload["id"] = id ?? NSNull()
        return payload
    }

    private func encodeJSON(_ object: [String: Any]) -> String? {
        guard let data = try? JSONSerialization.data(withJSONObject: object, options: [.sortedKeys]) else {
            return nil
        }
        return String(data: data, encoding: .utf8)
    }

    private func logError(_ message: String) {
        if let data = (message + "\n").data(using: .utf8) {
            FileHandle.standardError.write(data)
        }
    }
}
