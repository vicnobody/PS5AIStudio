import Foundation
import Network

public final class WebServer: @unchecked Sendable {
    public let port: UInt16
    private let orchestrator: WebAgentOrchestrator
    private let queue = DispatchQueue(label: "com.ps5geminiagent.webserver", qos: .userInitiated)
    private var listener: NWListener?

    public init(port: UInt16 = 8765, orchestrator: WebAgentOrchestrator) {
        self.port = port
        self.orchestrator = orchestrator
    }

    public func start() throws {
        guard let nwPort = NWEndpoint.Port(rawValue: port) else {
            throw NSError(domain: "WebServer", code: 1, userInfo: [NSLocalizedDescriptionKey: "無效的連接埠：\(port)"])
        }

        let params = NWParameters.tcp
        params.allowLocalEndpointReuse = true
        let newListener = try NWListener(using: params, on: nwPort)

        newListener.stateUpdateHandler = { state in
            switch state {
            case .ready:
                print("=== PS5 Gemini Control Studio 已啟動 ===")
                print("請開啟瀏覽器前往：http://127.0.0.1:\(self.port)")
                print("按 Ctrl+C 可安全釋放所有按鍵並關閉伺服器。")
            case .failed(let error):
                FileHandle.standardError.write(Data("WebServer 啟動失敗：\(error.localizedDescription)\n".utf8))
            default:
                break
            }
        }

        newListener.newConnectionHandler = { [weak self] connection in
            self?.handleConnection(connection)
        }

        newListener.start(queue: queue)
        self.listener = newListener
    }

    public func stop() {
        listener?.cancel()
        listener = nil
    }

    private func handleConnection(_ connection: NWConnection) {
        connection.start(queue: queue)
        receiveHTTPRequest(on: connection, buffer: Data())
    }

    private func receiveHTTPRequest(on connection: NWConnection, buffer: Data) {
        connection.receive(minimumIncompleteLength: 1, maximumLength: 65536) { [weak self] data, _, isComplete, error in
            guard let self else {
                connection.cancel()
                return
            }
            if error != nil {
                connection.cancel()
                return
            }
            var accumulated = buffer
            if let data {
                accumulated.append(data)
            }

            let delimiter = Data("\r\n\r\n".utf8)
            if let headerEnd = accumulated.range(of: delimiter) {
                let headerData = accumulated[..<headerEnd.lowerBound]
                let bodyStart = headerEnd.upperBound
                let headerText = String(data: headerData, encoding: .utf8) ?? ""
                let contentLength = Self.parseContentLength(from: headerText)
                let currentBodyLength = accumulated.count - bodyStart

                if currentBodyLength >= contentLength {
                    let bodyData = accumulated[bodyStart..<(bodyStart + contentLength)]
                    self.routeRequest(headerText: headerText, bodyData: Data(bodyData), on: connection)
                    return
                }
            }

            if isComplete {
                connection.cancel()
                return
            }
            self.receiveHTTPRequest(on: connection, buffer: accumulated)
        }
    }

    private func routeRequest(headerText: String, bodyData: Data, on connection: NWConnection) {
        let lines = headerText.components(separatedBy: "\r\n")
        guard let requestLine = lines.first else {
            sendResponse(status: "400 Bad Request", contentType: "text/plain", body: Data("Bad Request".utf8), on: connection)
            return
        }

        let parts = requestLine.split(separator: " ")
        guard parts.count >= 2 else {
            sendResponse(status: "400 Bad Request", contentType: "text/plain", body: Data("Bad Request".utf8), on: connection)
            return
        }

        let method = String(parts[0]).uppercased()
        let rawPath = String(parts[1])
        let path = rawPath.split(separator: "?").first.map(String.init) ?? rawPath

        switch (method, path) {
        case ("GET", "/"), ("GET", "/index.html"):
            sendResponse(
                status: "200 OK",
                contentType: "text/html; charset=utf-8",
                body: Data(WebDashboardHTML.html.utf8),
                on: connection
            )

        case ("GET", "/stream.mjpeg"):
            startMJPEGStream(on: connection)

        case ("GET", "/events"):
            startSSEStream(on: connection)

        case ("GET", "/api/state"):
            sendJSON(orchestrator.snapshotState(), on: connection)

        case ("POST", "/api/start"):
            let req = decodeBody(StartRequest.self, from: bodyData)
            orchestrator.startAgent(
                goal: req?.goal,
                isLive: req?.live,
                model: req?.model,
                intervalSeconds: req?.interval
            )
            sendJSON(orchestrator.snapshotState(), on: connection)

        case ("POST", "/api/stop"):
            orchestrator.stopAgent()
            sendJSON(orchestrator.snapshotState(), on: connection)

        case ("POST", "/api/goal"):
            let req = decodeBody(StartRequest.self, from: bodyData)
            orchestrator.updateConfig(
                goal: req?.goal,
                isLive: req?.live,
                model: req?.model,
                intervalSeconds: req?.interval
            )
            sendJSON(orchestrator.snapshotState(), on: connection)

        case ("POST", "/api/reset-stats"):
            orchestrator.resetStats()
            sendJSON(orchestrator.snapshotState(), on: connection)

        case ("POST", "/api/reconnect"):
            Task { [weak self] in
                guard let self else { return }
                await self.orchestrator.reconnectStream()
                self.sendJSON(self.orchestrator.snapshotState(), on: connection)
            }

        case ("POST", "/api/press"):
            guard let req = decodeBody(PressRequest.self, from: bodyData) else {
                sendJSONError(status: "400 Bad Request", message: "無效的按鍵請求 JSON", on: connection)
                return
            }
            Task { [weak self] in
                guard let self else { return }
                do {
                    let action = try await self.orchestrator.manualPress(
                        keys: req.keys,
                        duration: req.duration ?? 0.15
                    )
                    self.sendJSON(
                        PressResponse(ok: true, keys: action.validKeyNames, duration: action.clampedDuration),
                        on: connection
                    )
                } catch {
                    self.sendJSONError(status: "400 Bad Request", message: error.localizedDescription, on: connection)
                }
            }

        case ("OPTIONS", _):
            let header = [
                "HTTP/1.1 204 No Content",
                "Access-Control-Allow-Origin: *",
                "Access-Control-Allow-Methods: GET, POST, OPTIONS",
                "Access-Control-Allow-Headers: Content-Type",
                "Connection: close"
            ].joined(separator: "\r\n") + "\r\n\r\n"
            connection.send(content: Data(header.utf8), contentContext: .finalMessage, isComplete: true, completion: .contentProcessed { _ in
                connection.cancel()
            })

        default:
            sendResponse(status: "404 Not Found", contentType: "text/plain; charset=utf-8", body: Data("Not Found".utf8), on: connection)
        }
    }

    // MARK: - 30 FPS MJPEG Stream

    private final class StreamClientState: @unchecked Sendable {
        let lock = NSLock()
        var isSending = false
        var isClosed = false
        var subscriptionID: UUID?
    }

    private func startMJPEGStream(on connection: NWConnection) {
        let header = [
            "HTTP/1.1 200 OK",
            "Content-Type: multipart/x-mixed-replace; boundary=frame",
            "Cache-Control: no-cache, no-store, must-revalidate",
            "Pragma: no-cache",
            "Connection: keep-alive"
        ].joined(separator: "\r\n") + "\r\n\r\n"
        let clientState = StreamClientState()

        connection.stateUpdateHandler = { [weak self] state in
            switch state {
            case .failed, .cancelled:
                let subID = clientState.lock.withLock { () -> UUID? in
                    clientState.isClosed = true
                    let id = clientState.subscriptionID
                    clientState.subscriptionID = nil
                    return id
                }
                if let subID {
                    self?.orchestrator.streamCapturer.unsubscribeFrames(subID)
                }
            default:
                break
            }
        }

        connection.send(content: Data(header.utf8), completion: .contentProcessed { [weak self] error in
            guard let self, error == nil else {
                connection.cancel()
                return
            }

            let subID = self.orchestrator.streamCapturer.subscribeFrames { jpegData in
                let canSend = clientState.lock.withLock { () -> Bool in
                    if clientState.isClosed || clientState.isSending { return false }
                    clientState.isSending = true
                    return true
                }
                guard canSend else { return }

                var packet = Data()
                let partHeader = "--frame\r\nContent-Type: image/jpeg\r\nContent-Length: \(jpegData.count)\r\n\r\n"
                packet.append(Data(partHeader.utf8))
                packet.append(jpegData)
                packet.append(Data("\r\n".utf8))

                connection.send(content: packet, completion: .contentProcessed { sendError in
                    clientState.lock.withLock {
                        clientState.isSending = false
                    }
                    if sendError != nil {
                        connection.cancel()
                    }
                })
            }

            let closedAlready = clientState.lock.withLock { () -> Bool in
                if clientState.isClosed { return true }
                clientState.subscriptionID = subID
                return false
            }
            if closedAlready {
                self.orchestrator.streamCapturer.unsubscribeFrames(subID)
            }
        })
    }

    // MARK: - Server-Sent Events (SSE)

    private func startSSEStream(on connection: NWConnection) {
        let header = [
            "HTTP/1.1 200 OK",
            "Content-Type: text/event-stream; charset=utf-8",
            "Cache-Control: no-cache",
            "Connection: keep-alive",
            "Access-Control-Allow-Origin: *"
        ].joined(separator: "\r\n") + "\r\n\r\n"
        let clientState = StreamClientState()

        connection.stateUpdateHandler = { [weak self] state in
            switch state {
            case .failed, .cancelled:
                let subID = clientState.lock.withLock { () -> UUID? in
                    clientState.isClosed = true
                    let id = clientState.subscriptionID
                    clientState.subscriptionID = nil
                    return id
                }
                if let subID {
                    self?.orchestrator.unsubscribeEvents(subID)
                }
            default:
                break
            }
        }

        connection.send(content: Data(header.utf8), completion: .contentProcessed { [weak self] error in
            guard let self, error == nil else {
                connection.cancel()
                return
            }

            let subID = self.orchestrator.subscribeEvents { sseText in
                let closed = clientState.lock.withLock { clientState.isClosed }
                guard !closed else { return }
                connection.send(content: Data(sseText.utf8), completion: .contentProcessed { sendError in
                    if sendError != nil {
                        connection.cancel()
                    }
                })
            }

            let closedAlready = clientState.lock.withLock { () -> Bool in
                if clientState.isClosed { return true }
                clientState.subscriptionID = subID
                return false
            }
            if closedAlready {
                self.orchestrator.unsubscribeEvents(subID)
            }
        })
    }

    // MARK: - Helpers

    private func sendJSON<T: Encodable>(_ value: T, on connection: NWConnection) {
        let encoder = JSONEncoder()
        let data = (try? encoder.encode(value)) ?? Data("{}".utf8)
        sendResponse(status: "200 OK", contentType: "application/json; charset=utf-8", body: data, on: connection)
    }

    private func sendJSONError(status: String, message: String, on connection: NWConnection) {
        let data = (try? JSONEncoder().encode(["error": message])) ?? Data("{\"error\":\"error\"}".utf8)
        sendResponse(status: status, contentType: "application/json; charset=utf-8", body: data, on: connection)
    }

    private func sendResponse(status: String, contentType: String, body: Data, on connection: NWConnection) {
        let header = [
            "HTTP/1.1 \(status)",
            "Content-Type: \(contentType)",
            "Content-Length: \(body.count)",
            "Cache-Control: no-cache",
            "Access-Control-Allow-Origin: *",
            "Connection: close"
        ].joined(separator: "\r\n") + "\r\n\r\n"
        var response = Data(header.utf8)
        response.append(body)
        connection.send(content: response, contentContext: .finalMessage, isComplete: true, completion: .contentProcessed { _ in
            connection.cancel()
        })
    }

    private func decodeBody<T: Decodable>(_ type: T.Type, from data: Data) -> T? {
        guard !data.isEmpty else { return nil }
        return try? JSONDecoder().decode(type, from: data)
    }

    private static func parseContentLength(from headerText: String) -> Int {
        for line in headerText.components(separatedBy: "\r\n") {
            let parts = line.split(separator: ":", maxSplits: 1)
            if parts.count == 2 && parts[0].lowercased().trimmingCharacters(in: .whitespaces) == "content-length" {
                return Int(parts[1].trimmingCharacters(in: .whitespaces)) ?? 0
            }
        }
        return 0
    }
}

private struct StartRequest: Decodable {
    let goal: String?
    let live: Bool?
    let model: String?
    let interval: Double?
}

private struct PressRequest: Decodable {
    let keys: [String]
    let duration: Double?
}

private struct PressResponse: Encodable {
    let ok: Bool
    let keys: [String]
    let duration: Double
}
