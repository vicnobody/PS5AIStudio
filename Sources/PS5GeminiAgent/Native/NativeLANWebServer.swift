import CoreGraphics
import Darwin
import Foundation
import Network

/// Lightweight zero-dependency LAN HTTP server embedded inside the native macOS PS5 Gemini Studio app.
/// Lets any phone, iPad, or computer on the same Wi-Fi/LAN view the live 16:9 PS5 stream,
/// DepthAnythingV2 3D heatmap, YOLO objects, Jev/Meta telemetry, and control AI/goals/buttons!
public final class NativeLANWebServer: @unchecked Sendable {
    public let port: UInt16
    private weak var model: NativePS5StudioModel?
    private var listener: NWListener?
    private let queue = DispatchQueue(label: "ps5.lan.webserver", qos: .userInitiated)
    private var cachedFrameJPEG: (data: Data, ts: TimeInterval)?
    private var cachedDepthJPEG: (data: Data, ts: TimeInterval)?

    public init(port: UInt16 = 8766, model: NativePS5StudioModel) {
        self.port = port
        self.model = model
    }

    public static func detectLANIPv4() -> String {
        var ifaddr: UnsafeMutablePointer<ifaddrs>?
        guard getifaddrs(&ifaddr) == 0, let firstAddr = ifaddr else { return "127.0.0.1" }
        defer { freeifaddrs(ifaddr) }

        var fallbackIP: String?
        var ptr: UnsafeMutablePointer<ifaddrs>? = firstAddr
        while let current = ptr {
            let flags = Int32(current.pointee.ifa_flags)
            let isUp = (flags & IFF_UP) != 0
            let isLoopback = (flags & IFF_LOOPBACK) != 0
            if isUp && !isLoopback, let addr = current.pointee.ifa_addr, addr.pointee.sa_family == UInt8(AF_INET) {
                var hostBuf = [CChar](repeating: 0, count: Int(NI_MAXHOST))
                if getnameinfo(addr, socklen_t(addr.pointee.sa_len), &hostBuf, socklen_t(hostBuf.count), nil, 0, NI_NUMERICHOST) == 0 {
                    let ip = hostBuf.withUnsafeBufferPointer { buf in
                        String(cString: buf.baseAddress!)
                    }
                    let name = String(cString: current.pointee.ifa_name)
                    if name == "en0" { return ip }
                    if fallbackIP == nil { fallbackIP = ip }
                }
            }
            ptr = current.pointee.ifa_next
        }
        return fallbackIP ?? "127.0.0.1"
    }

    public var lanURLString: String {
        "http://\(Self.detectLANIPv4()):\(port)"
    }

    public func start() {
        guard listener == nil, let nwPort = NWEndpoint.Port(rawValue: port) else { return }
        do {
            let params = NWParameters.tcp
            params.allowLocalEndpointReuse = true
            let l = try NWListener(using: params, on: nwPort)
            l.newConnectionHandler = { [weak self] conn in
                self?.handleConnection(conn)
            }
            l.start(queue: queue)
            self.listener = l
        } catch {
            // Silently ignore if port is already bound by another instance
        }
    }

    public func stop() {
        listener?.cancel()
        listener = nil
    }

    private func handleConnection(_ connection: NWConnection) {
        connection.start(queue: queue)
        receiveHTTPRequest(on: connection, accumulated: Data())
    }

    private func receiveHTTPRequest(on connection: NWConnection, accumulated: Data) {
        connection.receive(minimumIncompleteLength: 1, maximumLength: 65536) { [weak self] data, _, isComplete, error in
            guard let self else {
                connection.cancel()
                return
            }
            var buffer = accumulated
            if let data, !data.isEmpty {
                buffer.append(data)
            }
            if error != nil {
                connection.cancel()
                return
            }
            if let headerRange = buffer.range(of: Data("\r\n\r\n".utf8)) {
                let headerData = buffer[..<headerRange.lowerBound]
                let bodyStart = headerRange.upperBound
                let headerText = String(data: headerData, encoding: .utf8) ?? ""
                let contentLength = Self.parseContentLength(headerText)
                let currentBodyCount = buffer.count - bodyStart
                if currentBodyCount >= contentLength || isComplete {
                    let bodyData = Data(buffer[bodyStart..<min(buffer.count, bodyStart + max(0, contentLength))])
                    self.route(headerText: headerText, body: bodyData, connection: connection)
                    return
                }
            }
            if isComplete || buffer.count > 512 * 1024 {
                connection.cancel()
                return
            }
            self.receiveHTTPRequest(on: connection, accumulated: buffer)
        }
    }

    private static func parseContentLength(_ headerText: String) -> Int {
        for line in headerText.split(separator: "\r\n") {
            let lower = line.lowercased()
            if lower.hasPrefix("content-length:") {
                let val = line.dropFirst("content-length:".count).trimmingCharacters(in: .whitespaces)
                return Int(val) ?? 0
            }
        }
        return 0
    }

    private func route(headerText: String, body: Data, connection: NWConnection) {
        let firstLine = headerText.split(separator: "\r\n").first.map(String.init) ?? ""
        let parts = firstLine.split(separator: " ")
        guard parts.count >= 2 else {
            sendResponse(connection, status: "400 Bad Request", contentType: "text/plain", body: Data("Bad Request".utf8))
            return
        }
        let method = String(parts[0]).uppercased()
        let rawPath = String(parts[1])
        let path = rawPath.split(separator: "?").first.map(String.init) ?? rawPath

        if method == "OPTIONS" {
            sendResponse(connection, status: "204 No Content", contentType: "text/plain", body: Data())
            return
        }

        if method == "GET" && (path == "/" || path == "/index.html") {
            let html = Self.dashboardHTML(lanURL: lanURLString)
            sendResponse(connection, status: "200 OK", contentType: "text/html; charset=utf-8", body: Data(html.utf8))
            return
        }

        if method == "GET" && path == "/debug" {
            let html = Self.debugVerificationHTML(lanURL: lanURLString)
            sendResponse(connection, status: "200 OK", contentType: "text/html; charset=utf-8", body: Data(html.utf8))
            return
        }

        if method == "GET" && path == "/api/logs" {
            Task { @MainActor [weak self] in
                guard let self, let model = self.model else {
                    self?.sendResponse(connection, status: "503 Service Unavailable", contentType: "application/json", body: Data("{}".utf8))
                    return
                }
                let logsPayload: [String: Any] = [
                    "timestamp": Date().timeIntervalSince1970,
                    "activeRoute": model.activeRoute,
                    "cloudEscalationCount": model.cloudEscalationCount,
                    "errorMessage": model.errorMessage ?? "",
                    "localJevHealth": model.localJevHealthStatus,
                    "videoFPS": model.streamFPS,
                    "aiFPS": round(model.aiActionFPS * 10) / 10,
                    "slowLoopLatencyMs": model.slowLoopLatencyMs,
                    "redGlowRatio": round(model.lastDirectCV.redGlowRatio * 10000) / 10000,
                    "squarePinkRatio": round(model.lastDirectCV.squarePinkRatio * 10000) / 10000,
                    "localJevHistory": model.localJevDebugHistory.prefix(10).map { s in
                        ["step": s.step, "ts": s.timestamp, "ms": s.latencyMs, "q": s.questionCount, "prompt": String(s.inputPromptText.prefix(240)), "out": String(s.rawResponseJSON.prefix(320))] as [String: Any]
                    },
                    "cloudHistory": model.cloudDebugHistory.prefix(10).map { s in
                        ["step": s.step, "ts": s.timestamp, "ms": s.latencyMs, "model": s.model, "out": String(s.rawResponseJSON.prefix(320))] as [String: Any]
                    },
                    "timeline": model.unifiedTimeline.prefix(30).map { ev in
                        ["ts": ev.timestamp, "src": ev.source, "detail": ev.detail, "ms": ev.latencyMs] as [String: Any]
                    }
                ]
                let data = (try? JSONSerialization.data(withJSONObject: logsPayload, options: [])) ?? Data("{}".utf8)
                self.sendResponse(connection, status: "200 OK", contentType: "application/json; charset=utf-8", body: data)
            }
            return
        }

        if method == "GET" && path == "/api/frame.jpg" {
            Task { @MainActor [weak self] in
                guard let self, let model = self.model else {
                    self?.sendResponse(connection, status: "204 No Content", contentType: "image/jpeg", body: Data())
                    return
                }
                let now = Date().timeIntervalSinceReferenceDate
                if let cached = self.cachedFrameJPEG, (now - cached.ts) < 0.15 {
                    self.sendResponse(connection, status: "200 OK", contentType: "image/jpeg", body: cached.data)
                    return
                }
                guard let cg = model.decoder.latestCGImage(),
                      let jpeg = try? FrameCapturer.encodeJPEG(image: cg, maxDimension: 640, quality: 0.58) else {
                    self.sendResponse(connection, status: "204 No Content", contentType: "image/jpeg", body: Data())
                    return
                }
                self.cachedFrameJPEG = (jpeg, now)
                self.sendResponse(connection, status: "200 OK", contentType: "image/jpeg", body: jpeg)
            }
            return
        }

        if method == "GET" && path == "/api/depth.jpg" {
            Task { @MainActor [weak self] in
                guard let self, let model = self.model else {
                    self?.sendResponse(connection, status: "204 No Content", contentType: "image/jpeg", body: Data())
                    return
                }
                let now = Date().timeIntervalSinceReferenceDate
                if let cached = self.cachedDepthJPEG, (now - cached.ts) < 0.15 {
                    self.sendResponse(connection, status: "200 OK", contentType: "image/jpeg", body: cached.data)
                    return
                }
                guard let hm = model.anePerceptor.latestDepthHeatmap(),
                      let jpeg = try? FrameCapturer.encodeJPEG(image: hm, maxDimension: 384, quality: 0.72) else {
                    self.sendResponse(connection, status: "204 No Content", contentType: "image/jpeg", body: Data())
                    return
                }
                self.cachedDepthJPEG = (jpeg, now)
                self.sendResponse(connection, status: "200 OK", contentType: "image/jpeg", body: jpeg)
            }
            return
        }

        if method == "GET" && path.hasPrefix("/api/proof/") {
            let filename = String(path.dropFirst("/api/proof/".count))
            let rangeHeader = Self.parseRangeHeader(headerText)
            Task { @MainActor [weak self] in
                guard let self, let model = self.model,
                      let fileURL = AITuningStore.proofFileURL(projectDir: model.resolvedProjectDir(), filename: filename),
                      let data = try? Data(contentsOf: fileURL) else {
                    self?.sendResponse(connection, status: "404 Not Found", contentType: "text/plain", body: Data("Proof video not found".utf8))
                    return
                }
                self.sendVideoResponse(connection, data: data, rangeHeader: rangeHeader)
            }
            return
        }

        if method == "GET" && path == "/api/compute_timeline" {
            Task { @MainActor [weak self] in
                guard let self, let model = self.model else {
                    self?.sendResponse(connection, status: "503 Service Unavailable", contentType: "application/json", body: Data("{}".utf8))
                    return
                }
                let snap = model.computeProfiler.snapshotDictionary()
                let data = (try? JSONSerialization.data(withJSONObject: snap, options: [])) ?? Data("{}".utf8)
                self.sendResponse(connection, status: "200 OK", contentType: "application/json; charset=utf-8", body: data)
            }
            return
        }

        if method == "GET" && path == "/api/tuning" {
            Task { @MainActor [weak self] in
                guard let self, let model = self.model else {
                    self?.sendResponse(connection, status: "503 Service Unavailable", contentType: "application/json", body: Data("{}".utf8))
                    return
                }
                let data = (try? JSONSerialization.data(withJSONObject: model.tuningState.toDictionary(), options: [])) ?? Data("{}".utf8)
                self.sendResponse(connection, status: "200 OK", contentType: "application/json; charset=utf-8", body: data)
            }
            return
        }

        if method == "POST" && path == "/api/tuning" {
            let json = (try? JSONSerialization.jsonObject(with: body) as? [String: Any]) ?? [:]
            Task { @MainActor [weak self] in
                guard let self, let model = self.model else {
                    self?.sendResponse(connection, status: "503 Service Unavailable", contentType: "application/json", body: Data("{\"ok\":false}".utf8))
                    return
                }
                if (json["clear"] as? Bool) == true {
                    model.clearCurrentAITuningFields()
                } else {
                    if let author = json["currentAuthor"] as? String, !author.isEmpty {
                        model.tuningState.currentAuthor = author
                    }
                    if let g = json["currentGoal"] as? String {
                        model.tuningState.currentGoal = g
                    }
                    if let o = json["currentObservation"] as? String {
                        model.tuningState.currentObservation = o
                    }
                    if let f = json["currentProposedFix"] as? String {
                        model.tuningState.currentProposedFix = f
                    }
                    if let e = json["currentExpectedOutcome"] as? String {
                        model.tuningState.currentExpectedOutcome = e
                    }
                    model.saveAITuning()
                    if (json["archive"] as? Bool) == true {
                        let res = (json["resultSummary"] as? String) ?? model.tuningState.currentExpectedOutcome
                        let st = (json["status"] as? String) ?? "已驗證改善"
                        model.recordAITuningTrajectory(resultSummary: res, status: st)
                    }
                }
                var resp = model.tuningState.toDictionary()
                resp["ok"] = true
                let data = (try? JSONSerialization.data(withJSONObject: resp, options: [])) ?? Data("{\"ok\":true}".utf8)
                self.sendResponse(connection, status: "200 OK", contentType: "application/json; charset=utf-8", body: data)
            }
            return
        }

        if method == "GET" && path == "/api/status" {
            Task { @MainActor [weak self] in
                guard let self, let model = self.model else {
                    self?.sendResponse(connection, status: "503 Service Unavailable", contentType: "application/json", body: Data("{}".utf8))
                    return
                }
                let treePayload = Self.buildTreePayload(model: model)
                let payload: [String: Any] = [
                    "lanURL": self.lanURLString,
                    "activeRoute": model.activeRoute,
                    "cloudEscalationCount": model.cloudEscalationCount,
                    "errorMessage": model.errorMessage ?? "",
                    "connected": model.isConnected,
                    "connecting": model.isConnecting,
                    "aiRunning": model.isAIRunning,
                    "liveControl": model.isLiveControl,
                    "metaEnabled": model.isMetaAgentEnabled,
                    "qteActive": model.isQTEActive,
                    "qteType": model.activeQTEType,
                    "qteStatus": model.qteStatusText,
                    "decisionSource": model.currentDecisionSource,
                    "drivingExplanation": model.drivingControlExplanation,
                    "txSummary": model.lastTxSummary,
                    "videoFPS": model.streamFPS,
                    "videoRes": model.videoResolution,
                    "aiFPS": round(model.aiActionFPS * 10) / 10,
                    "slowFPS": round(model.slowLoopFPS * 10) / 10,
                    "slowLatencyMs": model.slowLoopLatencyMs,
                    "localJevHealth": model.localJevHealthStatus,
                    "longTermGoal": model.longTermGoal,
                    "shortTermGoal": model.shortTermGoal,
                    "microGoal": model.microGoal,
                    "mission": [
                        "currentWaypoint": model.currentMissionWaypointName,
                        "stationNumber": (model.currentMissionIndex % type(of: model).defaultMissionWaypoints.count) + 1,
                        "totalStations": type(of: model).defaultMissionWaypoints.count,
                        "elapsedSec": Int(model.missionElapsedSeconds.rounded()),
                        "completedCount": model.completedWaypoints.count,
                        "completed": model.completedWaypoints
                    ] as [String: Any],
                    "liveCurriculum": [
                        "level": model.curriculumLevel,
                        "title": model.curriculumTitle,
                        "progress": model.curriculumProgressText,
                        "elapsedSec": Int(model.curriculumElapsedSeconds.rounded()),
                        "timeoutSec": Int(model.curriculumTimeoutSeconds.rounded()),
                        "passed": model.curriculumPassedHistory,
                        "lastFailureDebug": model.curriculumLastFailureReport
                    ] as [String: Any],
                    "microThought": model.microThought,
                    "metaDiagnosis": model.lastMetaDiagnosis,
                    "metaHandling": model.lastMetaHandling,
                    "cvMode": model.lastANE.cvMode,
                    "tuning": model.tuningState.toDictionary(),
                    "proofRecording": [
                        "active": model.isRecordingProofVideo,
                        "elapsed": model.proofRecordingElapsedSec,
                        "max": model.proofRecordingMaxSec
                    ] as [String: Any],
                    "tuningCurriculum": [
                        "level": model.tuningState.activeLevel.rawValue,
                        "title": model.tuningState.activeLevel.titleZh,
                        "controls": model.tuningState.activeLevel.allowedControlsZh,
                        "targetSec": model.tuningState.activeLevel.targetSeconds,
                        "timeoutSec": model.tuningState.currentTimeoutSeconds,
                        "elapsedSec": model.curriculumElapsedSec,
                        "progressPct": model.curriculumProgressPct,
                        "status": model.curriculumStatusText,
                        "bestSec": model.tuningState.bestTimeByLevel[model.tuningState.activeLevel.rawValue] ?? -1.0
                    ] as [String: Any],
                    "tree": treePayload,
                    "depth": [
                        "available": model.lastANE.depthAvailable,
                        "left": Int((model.lastANE.depthLeftOpen * 100).rounded()),
                        "center": Int((model.lastANE.depthCenterOpen * 100).rounded()),
                        "right": Int((model.lastANE.depthRightOpen * 100).rounded()),
                        "collision": model.lastANE.frontCollisionRisk,
                        "ms": model.lastANE.depthLatencyMs
                    ],
                    "objects": model.lastANE.detectedObjects.prefix(8).map { o in
                        [
                            "label": o.label,
                            "conf": Int((o.confidence * 100).rounded()),
                            "zone": o.zone,
                            "dist": o.distanceTag,
                            "depthPct": o.depthOpenPct
                        ] as [String: Any]
                    },
                    "jev": model.lastJev.map { j in
                        [
                            "scene": j.sceneState,
                            "situation": j.situationLabel,
                            "intent": j.intentLabel,
                            "benefit": j.expectedBenefitLabel,
                            "throttle": j.throttleChoice,
                            "steer": j.steerChoice,
                            "button": j.buttonChoice
                        ] as [String: Any]
                    } ?? [:],
                    "timeline": model.unifiedTimeline.prefix(12).map { ev in
                        [
                            "ts": ev.timestamp,
                            "src": ev.source,
                            "detail": ev.detail,
                            "ms": ev.latencyMs
                        ] as [String: Any]
                    }
                ]
                let data = (try? JSONSerialization.data(withJSONObject: payload, options: [])) ?? Data("{}".utf8)
                self.sendResponse(connection, status: "200 OK", contentType: "application/json; charset=utf-8", body: data)
            }
            return
        }

        if method == "POST" && path == "/api/action" {
            let json = (try? JSONSerialization.jsonObject(with: body) as? [String: Any]) ?? [:]
            let action = (json["action"] as? String) ?? ""
            Task { @MainActor [weak self] in
                guard let self, let model = self.model else {
                    self?.sendResponse(connection, status: "503 Service Unavailable", contentType: "application/json", body: Data("{\"ok\":false}".utf8))
                    return
                }
                switch action {
                case "connect":
                    model.connect()
                case "disconnect":
                    model.disconnect()
                case "start_ai":
                    if !model.tuningState.isReadyForAI {
                        model.startAI()
                        let resp: [String: Any] = [
                            "ok": false,
                            "needsTuning": true,
                            "missing": model.tuningState.missingRequiredFields,
                            "error": model.errorMessage ?? "請先填寫 AI 調適必填欄位"
                        ]
                        let data = (try? JSONSerialization.data(withJSONObject: resp, options: [])) ?? Data("{\"ok\":false,\"needsTuning\":true}".utf8)
                        self.sendResponse(connection, status: "200 OK", contentType: "application/json; charset=utf-8", body: data)
                        return
                    }
                    model.startAI()
                case "stop_ai":
                    model.stopAI()
                case "toggle_live":
                    model.isLiveControl.toggle()
                case "toggle_meta":
                    model.isMetaAgentEnabled.toggle()
                case "restart_jev":
                    model.restartLocalJevManually()
                case "escalate_cloud":
                    let reason = (json["reason"] as? String) ?? "遠端 Debug 手動請教雲端"
                    Task { await model.escalateSingleShotToCloud(reason: reason) }
                case "clear_error":
                    model.errorMessage = nil
                case "set_stick":
                    let stick = (json["stick"] as? String) ?? "r"
                    let x = (json["x"] as? Double) ?? 0
                    let y = (json["y"] as? Double) ?? 0
                    let active = (json["active"] as? Bool) ?? false
                    if stick == "l" {
                        model.setManualLeftStick(x: x, y: y, active: active)
                    } else {
                        model.setManualRightStick(x: x, y: y, active: active)
                    }
                case "select_curriculum":
                    if let raw = json["level"] as? String {
                        model.selectCurriculumLevel(CurriculumLevel.resolve(raw), applyTemplate: true)
                    }
                case "set_timeout":
                    if let sec = json["seconds"] as? Double, sec >= 5 {
                        model.tuningState.currentTimeoutSeconds = sec
                        model.saveAITuning()
                    }
                case "mark_failed":
                    let why = (json["reason"] as? String) ?? ""
                    model.markCurrentCurriculumFailed(reason: why)
                case "start_proof_rec":
                    let dur = (json["duration"] as? Int) ?? 20
                    model.startProofRecording(durationSec: dur)
                case "stop_proof_rec":
                    model.stopProofRecording()
                case "press":
                    if let key = json["key"] as? String, !key.isEmpty {
                        let dur = (json["duration"] as? Double) ?? 0.30
                        model.pressManual(key, duration: dur)
                    }
                case "release":
                    if let key = json["key"] as? String, !key.isEmpty {
                        model.releaseManual(key)
                    }
                case "set_goals":
                    if let lt = json["longTermGoal"] as? String, !lt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                        model.longTermGoal = lt.trimmingCharacters(in: .whitespacesAndNewlines)
                    }
                    if let st = json["shortTermGoal"] as? String, !st.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                        model.shortTermGoal = st.trimmingCharacters(in: .whitespacesAndNewlines)
                    }
                default:
                    break
                }
                self.sendResponse(connection, status: "200 OK", contentType: "application/json", body: Data("{\"ok\":true}".utf8))
            }
            return
        }

        sendResponse(connection, status: "404 Not Found", contentType: "text/plain", body: Data("Not Found".utf8))
    }

    private static func parseRangeHeader(_ headerText: String) -> String? {
        for line in headerText.split(separator: "\r\n") {
            let lower = line.lowercased()
            if lower.hasPrefix("range:") {
                return line.dropFirst("range:".count).trimmingCharacters(in: .whitespaces)
            }
        }
        return nil
    }

    private func sendVideoResponse(_ connection: NWConnection, data: Data, rangeHeader: String?) {
        let total = data.count
        if let rangeHeader, rangeHeader.hasPrefix("bytes=") {
            let spec = rangeHeader.dropFirst("bytes=".count)
            let parts = spec.split(separator: "-", omittingEmptySubsequences: false)
            let start = max(0, Int(parts.first ?? "0") ?? 0)
            let endReq = (parts.count > 1 && !parts[1].isEmpty) ? (Int(parts[1]) ?? (total - 1)) : (total - 1)
            let end = min(total - 1, max(start, endReq))
            let chunk = data[start...end]
            let header = """
            HTTP/1.1 206 Partial Content\r
            Content-Type: video/mp4\r
            Accept-Ranges: bytes\r
            Content-Range: bytes \(start)-\(end)/\(total)\r
            Content-Length: \(chunk.count)\r
            Cache-Control: no-cache\r
            Access-Control-Allow-Origin: *\r
            Connection: close\r
            \r\n
            """
            var responseData = Data(header.utf8)
            responseData.append(chunk)
            connection.send(content: responseData, completion: .contentProcessed { _ in
                connection.cancel()
            })
            return
        }
        let header = """
        HTTP/1.1 200 OK\r
        Content-Type: video/mp4\r
        Accept-Ranges: bytes\r
        Content-Length: \(total)\r
        Cache-Control: no-cache\r
        Access-Control-Allow-Origin: *\r
        Connection: close\r
        \r\n
        """
        var responseData = Data(header.utf8)
        responseData.append(data)
        connection.send(content: responseData, completion: .contentProcessed { _ in
            connection.cancel()
        })
    }

    private func sendResponse(_ connection: NWConnection, status: String, contentType: String, body: Data) {
        let header = """
        HTTP/1.1 \(status)\r
        Content-Type: \(contentType)\r
        Content-Length: \(body.count)\r
        Cache-Control: no-store, no-cache, must-revalidate\r
        Access-Control-Allow-Origin: *\r
        Access-Control-Allow-Methods: GET, POST, OPTIONS\r
        Access-Control-Allow-Headers: Content-Type\r
        Connection: close\r
        \r\n
        """
        var responseData = Data(header.utf8)
        responseData.append(body)
        connection.send(content: responseData, completion: .contentProcessed { _ in
            connection.cancel()
        })
    }

    @MainActor
    private static func buildTreePayload(model: NativePS5StudioModel) -> [String: Any] {
        var s1: [String: Any] = [:]
        s1["videoFps"] = model.streamFPS
        s1["videoRes"] = model.videoResolution
        s1["s0Mode"] = model.swiftS0Mode
        s1["s0Conf"] = Int((model.swiftS0ModeConf * 100).rounded())
        s1["s0ExtractUs"] = Int(model.swiftS0ExtractMicros.rounded())
        s1["s0InferUs"] = Int(model.swiftS0InferMicros.rounded())
        s1["depthAvail"] = model.lastANE.depthAvailable
        s1["depthL"] = Int((model.lastANE.depthLeftOpen * 100).rounded())
        s1["depthC"] = Int((model.lastANE.depthCenterOpen * 100).rounded())
        s1["depthR"] = Int((model.lastANE.depthRightOpen * 100).rounded())
        s1["depthMs"] = model.lastANE.depthLatencyMs
        s1["depthHz"] = model.perceptionBudget.depthHz
        s1["depthEnabled"] = model.perceptionBudget.enableDepth
        s1["collision"] = model.lastANE.frontCollisionRisk
        s1["yoloCount"] = model.lastANE.detectedObjects.count
        s1["yoloMs"] = model.lastANE.objectLatencyMs
        s1["yoloHz"] = model.perceptionBudget.yoloHz
        s1["yoloEnabled"] = model.perceptionBudget.enableYOLO
        s1["charDetected"] = model.lastANE.characterDetected
        s1["healthPct"] = model.hudHealthPct
        s1["staminaPct"] = model.hudStaminaPct
        s1["wantedStars"] = model.hudWantedStars
        s1["edgeThreat"] = model.hudEdgeThreat
        s1["minimapHasDest"] = model.minimapHasDestination
        s1["minimapDest"] = model.minimapDestSummary
        s1["audioEnabled"] = model.isAudioEnabled
        s1["audioGunshot"] = model.acousticAlert.gunshotDetected
        s1["audioSiren"] = model.acousticAlert.sirenDetected
        s1["audioVoice"] = model.acousticAlert.voiceDetected
        s1["audioDir"] = model.acousticAlert.direction
        s1["audioSummary"] = model.acousticAlert.summaryZh

        var s2: [String: Any] = [:]
        s2["localVLMActive"] = model.shouldRunLocalMetaVLM && !model.localMetaObservation.isEmpty
        s2["localVLMStatus"] = model.localMetaVLMStatus
        s2["localVLMMs"] = model.localMetaLatencyMs
        s2["localVLMObs"] = model.localMetaObservation
        s2["localVLMInput"] = model.lastLocalMetaInputSummary
        s2["sys2Status"] = model.system2State.status
        s2["sys2Progress"] = model.system2State.goalProgressPct
        s2["sys2Stuck"] = Int((model.system2State.stuckScore * 100).rounded())
        s2["sys2Source"] = model.system2State.thinkingSource
        s2["sys2Count"] = model.system2History.count
        s2["cloudAllowed"] = model.enginePreset.allowsCloud
        s2["cloudCalls"] = model.cloudEscalationCount
        s2["cloudHandling"] = model.lastMetaHandling
        s2["cloudDiagnosis"] = model.lastMetaDiagnosis

        var s3: [String: Any] = [:]
        s3["qteActive"] = model.isQTEActive
        s3["qteType"] = model.activeQTEType
        s3["qteStatus"] = model.qteStatusText
        s3["watchdogActive"] = model.isWatchdogUnstuckActive
        s3["stuckSec"] = round(model.stuckLowDiffSeconds * 10) / 10
        s3["watchdogMsg"] = model.watchdogMessage
        s3["confirmedDriving"] = model.isConfirmedDriving
        s3["situationZh"] = model.parallelSnapshot.situation.displayZh
        s3["activeRoute"] = model.activeRoute
        s3["fastMs"] = model.fastLoopLatencyMs
        s3["slowMs"] = model.slowLoopLatencyMs
        s3["vlmFps"] = round(model.jevRequestedVLMFPS * 10) / 10
        s3["vlmFpsReason"] = model.jevVLMFPSReason

        var s4: [String: Any] = [:]
        s4["activeBranch"] = model.activeBranch.rawValue
        s4["activeBranchZh"] = model.activeBranch.displayNameZh
        s4["branchSummary"] = model.activeBranchOutputSummary
        s4["humanTakeover"] = model.isHumanTakingOver
        s4["physicalPad"] = model.physicalControllerConnected

        var s5: [String: Any] = [:]
        s5["decisionSource"] = model.currentDecisionSource
        s5["r2Blocked"] = model.r2GateBlocked
        s5["r2Reason"] = model.r2GateReason
        s5["lx"] = round(model.leftStickX * 100) / 100
        s5["ly"] = round(model.leftStickY * 100) / 100
        s5["rx"] = round(model.rightStickX * 100) / 100
        s5["ry"] = round(model.rightStickY * 100) / 100
        s5["l2"] = round((Double(model.lastAppliedL2) / 255.0) * 100) / 100
        s5["r2"] = round((Double(model.lastAppliedR2) / 255.0) * 100) / 100
        s5["appliedLx"] = round((Double(model.lastAppliedLX) / 32767.0) * 100) / 100
        s5["keys"] = Array(model.activeKeys).sorted()
        s5["txSummary"] = model.lastTxSummary

        return ["s1": s1, "s2": s2, "s3": s3, "s4": s4, "s5": s5]
    }

    private static func dashboardHTML(lanURL: String) -> String {
        """
        <!DOCTYPE html>
        <html lang="zh-Hant">
        <head>
        <meta charset="utf-8">
        <meta name="viewport" content="width=device-width, initial-scale=1, maximum-scale=1, viewport-fit=cover">
        <title>PS5 AI Studio — 即時決策樹與遠端控制台</title>
        <style>
          :root {
            --bg:#070b12; --surface:rgba(16,22,34,.84); --card:rgba(19,27,42,.86); --border:rgba(255,255,255,.085);
            --cyan:#38bdf8; --blue:#3b82f6; --green:#34d399; --mint:#2dd4bf;
            --red:#f87171; --orange:#fb923c; --yellow:#facc15; --purple:#c084fc;
            --text:#f8fafc; --muted:#94a3b8;
          }
          .ive-bar {
            background:var(--surface); backdrop-filter:blur(18px); -webkit-backdrop-filter:blur(18px);
            border:1px solid var(--border); border-radius:12px; margin-bottom:10px; overflow:hidden;
          }
          .ive-bar > summary {
            list-style:none; cursor:pointer; display:flex; align-items:center; gap:8px;
            padding:0 12px; height:36px; font-size:12px; user-select:none;
          }
          .ive-bar > summary::-webkit-details-marker { display:none; }
          .ive-bar .ive-badge {
            font-family:ui-monospace,monospace; font-size:10.5px; font-weight:700;
            padding:2px 7px; border-radius:6px; white-space:nowrap;
          }
          .ive-bar .ive-main { flex:1; min-width:0; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; font-weight:600; }
          .ive-bar .ive-meta { font-family:ui-monospace,monospace; font-size:11px; color:var(--muted); white-space:nowrap; }
          .ive-bar .ive-detail {
            border-top:1px solid var(--border); padding:9px 12px; font-size:12px; color:#cbd5e1;
            display:grid; gap:5px; background:rgba(0,0,0,.22);
          }
          .ive-dot { width:7px; height:7px; border-radius:50%; flex-shrink:0; }
          .video-grid.single-vid { grid-template-columns:minmax(0,1fr); }
          .video-grid.single-vid .depth-card { display:none; }
          * { box-sizing:border-box; -webkit-tap-highlight-color:transparent; }
          html, body {
            margin:0; padding:0; width:100%; max-width:100vw; overflow-x:hidden;
            font-family:-apple-system,BlinkMacSystemFont,"SF Pro Text","PingFang TC",sans-serif;
            background:var(--bg); color:var(--text);
          }
          body { padding:10px 12px 24px; }
          .mono { font-family:ui-monospace,SFMono-Regular,Menlo,monospace; }
          .qte { background:#dc2626; color:#fff; padding:8px 12px; border-radius:10px; font-weight:800; font-size:13px; margin-bottom:10px; display:none; }

          /* Top Header */
          .top {
            display:flex; flex-wrap:wrap; align-items:center; gap:8px;
            background:var(--card); border:1px solid var(--border); border-radius:14px;
            padding:10px 12px; margin-bottom:10px; width:100%; max-width:100%; overflow:hidden;
          }
          .brand { display:flex; align-items:center; gap:8px; margin-right:auto; min-width:0; }
          .brand-title { font-weight:800; font-size:15px; color:var(--cyan); white-space:nowrap; }
          .pills { display:flex; flex-wrap:wrap; gap:6px; align-items:center; min-width:0; max-width:100%; }
          .pill { font-size:11.5px; padding:4px 8px; border-radius:8px; background:#1b263b; border:1px solid #2a3b5a; font-family:ui-monospace,monospace; max-width:100%; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }
          .actions { display:flex; gap:6px; overflow-x:auto; width:100%; max-width:100%; padding-bottom:2px; scrollbar-width:none; }
          .actions::-webkit-scrollbar { display:none; }
          button {
            border:0; border-radius:9px; padding:7px 11px; font-weight:700; font-size:12px;
            cursor:pointer; color:#fff; background:#2563eb; white-space:nowrap; transition:transform .1s, opacity .15s;
          }
          button.red { background:var(--red); }
          button.green { background:#16a34a; }
          button.gray { background:#334155; }
          button.purple { background:#7c3aed; }
          button.ghost { background:#182236; border:1px solid var(--border); color:#cbd5e1; }
          button.ghost.on { background:rgba(34,211,238,.16); border-color:var(--cyan); color:var(--cyan); }
          button:active { transform:scale(0.96); }

          /* Cards & Video */
          .card { background:var(--card); border:1px solid var(--border); border-radius:14px; padding:11px; margin-bottom:10px; width:100%; max-width:100%; min-width:0; overflow:hidden; }
          .card-head { display:flex; align-items:center; justify-content:space-between; gap:8px; margin:0 0 8px; flex-wrap:wrap; min-width:0; }
          .card-title { font-size:13.5px; font-weight:800; color:var(--cyan); display:flex; align-items:center; gap:6px; min-width:0; flex-wrap:wrap; }
          .video-grid { display:grid; grid-template-columns:minmax(0,1fr) minmax(0,1fr); gap:10px; }
          .video-box { width:100%; aspect-ratio:16/9; max-height:34vh; background:#02040a; border-radius:10px; overflow:hidden; display:flex; align-items:center; justify-content:center; border:1px solid #1e293b; }
          .video-box img { width:100%; height:100%; object-fit:contain; }

          /* Unified Desktop Top Navigation Tabs (matches Mobile Bottom Tabs 1-to-1) */
          .desktop-nav {
            display:flex; align-items:center; justify-content:space-between; gap:8px; flex-wrap:wrap;
            background:var(--card); border:1px solid var(--border); border-radius:12px;
            padding:6px 8px; margin-bottom:10px;
          }
          .d-tabs { display:flex; gap:6px; flex-wrap:wrap; }
          .d-tab {
            display:inline-flex; align-items:center; gap:6px;
            padding:7px 13px; border-radius:9px;
            background:transparent; color:var(--muted); border:1px solid transparent;
            font-size:12.5px; font-weight:800;
          }
          .d-tab:hover { background:#182236; color:#e2e8f0; }
          .d-tab.on { background:rgba(34,211,238,.15); border-color:var(--cyan); color:var(--cyan); }
          .desktop-video-dock { margin-bottom:10px; }
          .desktop-video-dock.hidden { display:none; }

          /* Unified Tab Panel Switching (Applies to BOTH Desktop & Mobile!) */
          .m-panel { display:none; width:100%; }
          .m-panel.m-active { display:block; }

          /* Proof Video Player */
          .proof-video {
            width:100%; max-height:260px; border-radius:9px; background:#000;
            border:1px solid #2e4060; margin-top:6px; display:block;
          }

          /* Mobile sticky mini-video bar (hidden on desktop) */
          .mobile-video-dock { display:none; }
          .mobile-tabs { display:none; }

          /* 5-Stage Decision Tree */
          .tree-toolbar { display:flex; flex-wrap:wrap; align-items:center; gap:6px; max-width:100%; }
          .tree-flow {
            display:grid;
            grid-template-columns:repeat(5, minmax(0, 1fr));
            gap:10px;
            width:100%;
            max-width:100%;
            padding:2px 0 4px;
          }
          .stage-col {
            background:var(--surface);
            border:1px solid #1e2c45;
            border-radius:12px;
            padding:9px;
            position:relative;
            display:flex;
            flex-direction:column;
            gap:7px;
            min-width:0;
            max-width:100%;
            overflow:hidden;
          }
          .stage-head {
            display:flex; align-items:center; gap:6px; min-width:0;
            padding-bottom:6px; border-bottom:1px solid #1e2c45;
          }
          .stage-idx {
            font-size:10.5px; font-weight:900; padding:2px 6px; border-radius:6px;
            font-family:ui-monospace,monospace; color:#090d14; flex-shrink:0;
          }
          .stage-name { font-size:12.5px; font-weight:800; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
          .stage-sub { font-size:10px; color:var(--muted); margin-left:auto; white-space:nowrap; flex-shrink:0; }
          .stage-arrow {
            display:none;
            text-align:center; font-size:14px; font-weight:900; color:var(--cyan);
            margin:-2px 0 2px; opacity:.85;
          }

          .node {
            background:#101829;
            border:1px solid #22304a;
            border-radius:10px;
            padding:8px 9px;
            cursor:pointer;
            transition:border-color .18s, box-shadow .18s, opacity .18s, transform .1s;
            opacity:0.46;
            min-width:0;
            max-width:100%;
            overflow:hidden;
          }
          .node:hover { opacity:0.95; border-color:#475569; }
          .node.active {
            opacity:1;
            background:linear-gradient(180deg, rgba(255,255,255,0.035), rgba(16,24,41,0.98));
            border-color:var(--ntint, var(--cyan));
            box-shadow:0 0 0 1px var(--ntint, var(--cyan)) inset, 0 0 12px -4px var(--ntint, var(--cyan));
          }
          .node.selected {
            outline:2px solid #fff;
            outline-offset:1px;
            opacity:1;
          }
          .node-top { display:flex; align-items:center; justify-content:space-between; gap:6px; margin-bottom:3px; min-width:0; }
          .node-title { font-size:12px; font-weight:800; display:flex; align-items:center; gap:5px; min-width:0; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }
          .node-badge {
            font-size:10px; font-weight:800; padding:1.5px 6px; border-radius:999px;
            background:#1e293b; color:#cbd5e1; font-family:ui-monospace,monospace;
            white-space:nowrap; flex-shrink:0; max-width:46%; overflow:hidden; text-overflow:ellipsis;
          }
          .node.active .node-badge { background:var(--ntint, var(--cyan)); color:#06101c; }
          .node-l1 {
            font-size:11.5px; color:#e2e8f0; line-height:1.35;
            word-break:break-word; overflow-wrap:anywhere;
            display:-webkit-box; -webkit-line-clamp:2; -webkit-box-orient:vertical; overflow:hidden;
          }
          .node-l2 {
            font-size:10.5px; color:var(--muted); line-height:1.3; margin-top:2px;
            word-break:break-word; overflow-wrap:anywhere;
            display:-webkit-box; -webkit-line-clamp:2; -webkit-box-orient:vertical; overflow:hidden;
          }
          .node-bar { height:4px; background:#1e293b; border-radius:99px; overflow:hidden; margin-top:5px; }
          .node-bar > i { display:block; height:100%; background:var(--ntint, var(--purple)); border-radius:99px; }

          /* Inline expandable details inside tapped node */
          .node-inline-io {
            margin-top:7px; padding-top:7px; border-top:1px dashed #2e4060;
            display:grid; grid-template-columns:1fr; gap:6px;
          }
          .io-mini {
            background:#0a101d; border:1px solid #22304a; border-radius:8px;
            padding:6px 8px; font-size:11px; line-height:1.45;
            word-break:break-word; overflow-wrap:anywhere;
          }
          .io-mini b { display:block; font-size:10px; color:var(--cyan); margin-bottom:2px; }

          /* Desktop Inspector Drawer */
          .inspector {
            margin-top:10px; background:#0b1220; border:1px solid var(--cyan);
            border-radius:12px; padding:10px 12px; display:none;
          }
          .inspector.open { display:block; }
          .insp-head { display:flex; align-items:center; justify-content:space-between; margin-bottom:8px; gap:8px; }
          .insp-grid { display:grid; grid-template-columns:minmax(0,1fr) minmax(0,1fr); gap:10px; }
          .insp-box { background:#111a2d; border:1px solid #22304a; border-radius:9px; padding:8px 10px; font-size:11.5px; line-height:1.5; word-break:break-word; overflow-wrap:anywhere; }
          .insp-label { font-size:10.5px; font-weight:800; color:var(--cyan); margin-bottom:4px; text-transform:uppercase; letter-spacing:.4px; }

          /* Lower 2-column desktop panels */
          .lower-grid { display:grid; grid-template-columns:minmax(0,1fr) minmax(0,1fr); gap:10px; }
          .row { display:flex; gap:8px; flex-wrap:wrap; align-items:center; }
          input { background:#0a111f; color:#fff; border:1px solid var(--border); border-radius:9px; padding:8px 10px; font-size:13px; flex:1; min-width:120px; max-width:100%; }
          .pad { display:grid; grid-template-columns:repeat(4,minmax(0,1fr)); gap:6px; margin-top:8px; transition:opacity .18s; }
          .pad.locked { opacity:0.35; pointer-events:none; user-select:none; }
          .pad button { padding:12px 4px; font-size:13px; background:#1a253a; border:1px solid #2e4060; touch-action:none; user-select:none; }
          .pad button.holding { background:#2563eb; border-color:var(--cyan); transform:scale(0.95); }
          .pad-lock-bar { display:flex; align-items:center; justify-content:space-between; gap:8px; margin-top:8px; padding:7px 9px; border-radius:9px; background:#0d1525; border:1px solid #22304a; }
          .tune-alert { background:rgba(249,115,22,.14); border:1px solid var(--orange); color:#fed7aa; padding:8px 10px; border-radius:10px; font-size:12px; font-weight:700; margin-bottom:8px; display:none; }
          .tune-alert.show { display:block; }
          .tune-grid { display:grid; grid-template-columns:minmax(0,1.15fr) minmax(0,0.85fr); gap:12px; }
          .tune-field { margin-bottom:8px; }
          .tune-label { display:flex; align-items:center; gap:6px; font-size:12px; font-weight:800; margin-bottom:4px; }
          .req-tag { font-size:10px; font-weight:800; padding:1.5px 6px; border-radius:999px; background:rgba(239,68,68,.22); color:#fca5a5; }
          .req-tag.ok { background:rgba(34,197,94,.20); color:#86efac; }
          textarea.tune-in {
            width:100%; background:#0a111f; color:#f1f5f9; border:1px solid var(--border);
            border-radius:9px; padding:8px 10px; font-size:12.5px; line-height:1.45;
            font-family:inherit; resize:vertical; min-height:56px;
          }
          textarea.tune-in.missing { border-color:var(--red); }
          .traj-list { display:flex; flex-direction:column; gap:8px; max-height:420px; overflow-y:auto; }
          .traj-item { background:#0d1525; border:1px solid #22304a; border-radius:10px; padding:9px 10px; font-size:11.5px; line-height:1.45; word-break:break-word; }
          .traj-item.fail { background:rgba(239,68,68,.09); border-color:rgba(239,68,68,.48); }
          .traj-head { display:flex; flex-wrap:wrap; align-items:center; gap:6px; margin-bottom:5px; }
          .traj-badge { font-size:10px; font-weight:800; padding:2px 6px; border-radius:999px; background:#1e293b; color:var(--cyan); }
          .traj-st { font-size:10px; font-weight:800; padding:2px 6px; border-radius:999px; background:rgba(34,197,94,.2); color:#4ade80; margin-left:auto; }
          .traj-st.fail { background:rgba(239,68,68,.24); color:#fca5a5; }
          .hud-chips { display:grid; grid-template-columns:repeat(auto-fit, minmax(120px, 1fr)); gap:7px; margin-bottom:8px; }
          .hud-chip { background:#0d1525; border:1px solid #22304a; border-radius:9px; padding:7px 9px; min-width:0; overflow:hidden; }
          .hud-chip .k { font-size:10.5px; color:var(--muted); }
          .hud-chip .v { font-size:12.5px; font-weight:800; margin-top:2px; word-break:break-word; }
          .obj-tag { display:inline-block; padding:3px 7px; border-radius:6px; margin:2px; font-size:11px; font-weight:700; background:#1b263b; border:1px solid var(--orange); max-width:100%; }
          .timeline { max-height:260px; overflow-y:auto; overflow-x:hidden; font-size:11.5px; font-family:ui-monospace,monospace; }
          .tl-row { padding:5px 0; border-bottom:1px solid #1b263b; display:flex; gap:6px; flex-wrap:wrap; word-break:break-word; }
          .tl-src { color:var(--cyan); font-weight:700; }

          /* ==================== MOBILE ADAPTIVE LAYOUT (< 960px) ==================== */
          @media (max-width: 959px) {
            body { padding:8px 10px calc(76px + env(safe-area-inset-bottom)); }
            .top { padding:8px 10px; border-radius:12px; gap:6px; }
            .brand { width:100%; justify-content:space-between; }
            .brand-title { font-size:14px; }
            .pills { width:100%; }
            .pill { font-size:11px; padding:3px 7px; }
            .video-grid { display:none; }
            .desktop-nav { display:none; }
            .desktop-video-dock { display:none; }
            .lower-grid { display:block; }
            .tune-grid { grid-template-columns:minmax(0,1fr); }
            .inspector { display:none !important; }

            /* Sticky compact live preview dock on mobile */
            .mobile-video-dock {
              display:block;
              position:sticky; top:6px; z-index:30;
              background:rgba(15,22,36,0.96); backdrop-filter:blur(10px);
              border:1px solid var(--border); border-radius:12px;
              padding:7px 8px; margin-bottom:8px; width:100%; max-width:100%; overflow:hidden;
              box-shadow:0 6px 20px rgba(0,0,0,.45);
            }
            .dock-bar { display:flex; align-items:center; justify-content:space-between; gap:6px; min-width:0; }
            .dock-tabs { display:flex; gap:4px; flex-shrink:0; }
            .dock-tabs button { padding:4px 7px; font-size:11px; border-radius:7px; }
            #mQuickOut { min-width:0; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; text-align:right; }
            .dock-img-wrap { margin-top:6px; width:100%; aspect-ratio:16/9; max-height:26vh; background:#000; border-radius:8px; overflow:hidden; display:flex; align-items:center; justify-content:center; }
            .dock-img-wrap img { width:100%; height:100%; object-fit:contain; }
            .dock-img-wrap.hidden { display:none; }

            /* Mobile Vertical Single-Column 5-Stage Flow Tree */
            .tree-flow {
              display:flex;
              flex-direction:column;
              gap:8px;
              width:100%;
              padding:0;
            }
            .stage-arrow { display:block; }
            .stage-col { padding:9px; width:100%; }
            .stage-nodes-grid {
              display:grid;
              grid-template-columns:minmax(0, 1fr);
              gap:7px;
              width:100%;
            }
            .node { padding:9px 10px; width:100%; }
            .node-title { font-size:12.5px; }

            /* Tab visibility on mobile */
            .m-panel { display:none; width:100%; }
            .m-panel.m-active { display:block; }

            /* Fixed bottom tab bar */
            .mobile-tabs {
              display:grid;
              grid-template-columns:repeat(5, minmax(0, 1fr));
              position:fixed; left:0; right:0; bottom:0; z-index:50;
              width:100vw; max-width:100vw;
              background:rgba(11,17,29,0.97); backdrop-filter:blur(14px);
              border-top:1px solid var(--border);
              padding:6px 6px calc(6px + env(safe-area-inset-bottom));
              gap:4px;
            }
            .m-tab {
              display:flex; flex-direction:column; align-items:center; justify-content:center;
              gap:2px; padding:6px 2px; border-radius:10px;
              background:transparent; color:var(--muted); font-size:11px; font-weight:700;
            }
            .m-tab .ico { font-size:16px; line-height:1; }
            .m-tab.on { background:rgba(34,211,238,.14); color:var(--cyan); }
          }
          @media (min-width: 960px) {
            .stage-nodes-grid { display:flex; flex-direction:column; gap:7px; }
            .node-inline-io { display:none; }
          }
        </style>
        </head>
        <body>
        <div id="qteBanner" class="qte"></div>

        <!-- Top Control Bar -->
        <div class="top">
          <div class="brand">
            <span class="brand-title">🎮 PS5 AI Studio</span>
            <span class="pill" id="statConn">連線中...</span>
          </div>
          <div class="pills">
            <span class="pill" id="statFps">0 FPS</span>
            <span class="pill" id="statBranch">分支: -</span>
            <span class="pill" id="statJev">Jev: -</span>
          </div>
          <div class="actions">
            <button class="green" id="btnConn" onclick="toggleConn()">⚡ 連線</button>
            <button id="btnAI" onclick="toggleAI()">▶ AI</button>
            <button class="gray" id="btnLive" onclick="act('toggle_live')">Live</button>
            <button class="purple" id="btnMeta" onclick="act('toggle_meta')">🧠 Meta</button>
            <button class="gray" onclick="act('restart_jev')">🔄 重啟 Jev</button>
            <button class="ghost" onclick="location.href='/debug'">🛠️ Debug</button>
          </div>
        </div>

        <!-- Jony Ive Unified Top Goal Disclosure Bar (Desktop + Mobile, 36px fixed collapsed height, tap to expand!) -->
        <details class="ive-bar" id="iveGoalBar">
          <summary>
            <span class="ive-badge" id="iveLevelBadge" style="background:rgba(56,189,248,.18);color:var(--cyan);">L1</span>
            <span class="ive-main" id="iveGoalTitle">載入目標中...</span>
            <span class="ive-meta" id="iveGoalProgress">-</span>
          </summary>
          <div class="ive-detail">
            <div><strong>📍 當前站點：</strong><span id="iveWaypointDetail">-</span></div>
            <div><strong>🎯 微目標：</strong><span id="iveMicroGoalDetail">-</span></div>
            <div><strong>✅ 已通過：</strong><span id="ivePassedDetail">尚無</span></div>
          </div>
        </details>

        <!-- Jony Ive Local System-2 Thinking Disclosure Bar (Desktop + Mobile, tap to expand!) -->
        <details class="ive-bar" id="iveS2Bar">
          <summary>
            <span class="ive-dot" id="iveS2Dot" style="background:#64748b;"></span>
            <span class="ive-badge" style="background:rgba(192,132,252,.18);color:var(--purple);">地端 S2</span>
            <span class="ive-main" id="iveS2Summary">等待本地 System 2 思考...</span>
            <span class="ive-meta" id="iveS2Meta">-</span>
          </summary>
          <div class="ive-detail">
            <div><strong>🧭 距離與進度：</strong><span id="iveS2Dist">-</span></div>
            <div><strong>🔍 卡住診斷：</strong><span id="iveS2Diag">-</span></div>
            <div><strong>⚡ 推薦微目標：</strong><span id="iveS2Micro">-</span></div>
          </div>
        </details>

        <!-- Mobile Sticky Mini Video Preview -->
        <div class="mobile-video-dock">
          <div class="dock-bar">
            <div class="dock-tabs">
              <button class="ghost on" id="mVidPS5" onclick="setMobileVideo('ps5')">📺 PS5 畫面</button>
              <button class="ghost" id="mVidDepth" onclick="setMobileVideo('depth')">🛣️ 3D 深度</button>
              <button class="ghost" id="mVidHide" onclick="setMobileVideo('hide')">▲ 收折</button>
            </div>
            <span class="mono" style="font-size:11px;color:#4ade80;" id="mQuickOut">待命中</span>
          </div>
          <div class="dock-img-wrap" id="mDockWrap">
            <img id="mDockImg" alt="Live Stream">
          </div>
        </div>

        <!-- Unified Desktop Top Navigation Bar (same 5 tabs as Mobile!) -->
        <div class="desktop-nav">
          <div class="d-tabs">
            <button class="d-tab on" data-mtab="tree" onclick="switchMobileTab('tree')">🌳 決策樹</button>
            <button class="d-tab" data-mtab="tuning" onclick="switchMobileTab('tuning')">🧪 AI調適</button>
            <button class="d-tab" data-mtab="control" onclick="switchMobileTab('control')">🎮 操控</button>
            <button class="d-tab" data-mtab="hud" onclick="switchMobileTab('hud')">📡 感知HUD</button>
            <button class="d-tab" data-mtab="timeline" onclick="switchMobileTab('timeline')">📜 時間軸</button>
          </div>
          <div class="row" style="gap:6px;">
            <button class="ghost" id="btnDesktopDepthToggle" onclick="toggleDesktopDepth()">🛣️ 展開 3D 深度</button>
            <button class="ghost on" id="btnDesktopVideoToggle" onclick="toggleDesktopVideo()">📺 隱藏畫面</button>
          </div>
        </div>

        <!-- Desktop Collapsible 16:9 Video (Clean Single Stream by default; 3D Depth expands on demand!) -->
        <div class="desktop-video-dock" id="desktopVideoDock">
          <div class="video-grid single-vid" id="desktopVideoGrid">
            <div class="card" style="margin-bottom:0;">
              <div class="card-head">
                <div class="card-title">📺 PS5 即時畫面 (16:9)</div>
                <span id="resText" class="mono" style="font-size:11.5px;color:var(--muted)">-</span>
              </div>
              <div class="video-box"><img id="ps5Img" alt="PS5 Stream"></div>
            </div>
            <div class="card depth-card" style="margin-bottom:0;">
              <div class="card-head">
                <div class="card-title">🛣️ DepthAnythingV2 3D 熱力圖</div>
                <span id="depthText" class="mono" style="font-size:11.5px;color:var(--muted)">-</span>
              </div>
              <div class="video-box"><img id="depthImg" alt="3D Depth"></div>
            </div>
          </div>
        </div>

        <!-- TAB 1 (Mobile Default) & Full-Width Row 2 (Desktop): 5-STAGE DECISION TREE -->
        <section class="m-panel m-active" data-mpanel="tree">
          <div class="card">
            <div class="card-head">
              <div class="card-title">🌳 5 階段即時決策樹（點擊任一節點展開詳細 Input / Output）</div>
              <div class="tree-toolbar">
                <button class="ghost on" id="btnActiveOnly" onclick="toggleActiveOnly()">✨ 只看啟用節點</button>
                <span class="pill" id="treeRoutePill">路由: -</span>
              </div>
            </div>
            <div id="treeFlow" class="tree-flow"></div>
            <div id="inspector" class="inspector">
              <div class="insp-head">
                <strong id="inspTitle" style="color:var(--cyan);font-size:13px;">節點細節</strong>
                <button class="ghost" style="padding:3px 8px;font-size:11px;" onclick="closeInspector()">✕ 關閉</button>
              </div>
              <div class="insp-grid">
                <div class="insp-box">
                  <div class="insp-label">⬅️ 輸入 / 狀態 (Input)</div>
                  <div id="inspIn" class="mono">-</div>
                </div>
                <div class="insp-box">
                  <div class="insp-label">➡️ 輸出 / 決策 (Output)</div>
                  <div id="inspOut" class="mono">-</div>
                </div>
              </div>
            </div>
          </div>
        </section>

        <!-- TAB 2 (Mobile) / Full-Width Row (Desktop): AI TUNING MISSION & TRAJECTORY -->
        <section class="m-panel" data-mpanel="tuning">
          <div class="card">
            <div class="card-head">
              <div class="card-title">🧪 AI 調適任務與歷史改善軌跡（啟動 AI 必填）</div>
              <div class="tree-toolbar">
                <span class="pill" id="tuneReadyPill">檢查中...</span>
                <button class="ghost" id="btnProofRec" onclick="toggleProofRec()">🎥 錄製 20s 佐證片</button>
                <button class="ghost" onclick="clearTuningForm()">🧹 清空</button>
                <button class="green" onclick="saveTuning(false)">💾 儲存調適</button>
                <button onclick="saveTuningAndStartAI()">▶ 儲存並啟動 AI</button>
              </div>
            </div>
            <div id="tuneAlert" class="tune-alert"></div>
            <div style="background:rgba(250,204,21,.08);border:1px solid rgba(250,204,21,.35);border-radius:11px;padding:10px;margin-bottom:10px;">
              <div class="card-head" style="margin-bottom:6px;">
                <div class="card-title" style="color:var(--yellow);font-size:12.5px;">🎓 漸進式課程訓練（從小目標開始，越快完成越好）</div>
                <div class="row" style="gap:6px;">
                  <span class="pill" id="currBestPill" style="color:var(--yellow)">🏆 最佳: -</span>
                  <span class="pill" id="currTimePill" style="color:#4ade80">⏱ 0.0s</span>
                </div>
              </div>
              <div class="actions" id="currLevelBar" style="margin-bottom:6px;">
                <button class="ghost" data-lvl="L0a" onclick="selectLevel('L0a')">L0a 走5步</button>
                <button class="ghost" data-lvl="L0b" onclick="selectLevel('L0b')">L0b 走10步</button>
                <button class="ghost" data-lvl="L1a" onclick="selectLevel('L1a')">L1a 轉頭找車</button>
                <button class="ghost" data-lvl="L1b" onclick="selectLevel('L1b')">L1b 走到車旁</button>
                <button class="ghost" data-lvl="L2a" onclick="selectLevel('L2a')">L2a 按△坐進車</button>
                <button class="ghost" data-lvl="L2b" onclick="selectLevel('L2b')">L2b 車內坐穩3s</button>
                <button class="ghost" data-lvl="L3a" onclick="selectLevel('L3a')">L3a 油門前進3s</button>
                <button class="ghost" data-lvl="L3b" onclick="selectLevel('L3b')">L3b 平順開車5s</button>
                <button class="ghost" data-lvl="L4" onclick="selectLevel('L4')">L4 GPS 8s</button>
                <button class="ghost" data-lvl="L5" onclick="selectLevel('L5')">L5 衝刺10s</button>
              </div>
              <div class="actions" id="currTimeoutBar" style="margin-bottom:6px;align-items:center;">
                <span class="mono" style="font-size:11px;color:var(--muted)">⏳ 限時判失敗：</span>
                <button class="ghost" data-to="15" onclick="setTimeoutLimit(15)">15s</button>
                <button class="ghost" data-to="25" onclick="setTimeoutLimit(25)">25s</button>
                <button class="ghost" data-to="45" onclick="setTimeoutLimit(45)">45s</button>
                <button class="ghost" data-to="60" onclick="setTimeoutLimit(60)">60s</button>
                <button class="ghost" data-to="120" onclick="setTimeoutLimit(120)">120s</button>
                <button class="red" style="margin-left:auto;padding:5px 9px;font-size:11px;" onclick="act('mark_failed')">❌ 標記失敗並記錄</button>
              </div>
              <div class="mono" style="font-size:11.5px;color:var(--cyan);margin-bottom:4px;" id="currCtrlText">🔒 動作空間：-</div>
              <div class="mono" style="font-size:11.5px;color:#e2e8f0;margin-bottom:6px;" id="currStatusText">待命</div>
              <div class="node-bar" style="height:6px;"><i id="currProgBar" style="width:0%;background:var(--yellow)"></i></div>
            </div>
            <div class="tune-grid">
              <div>
                <div class="tune-field">
                  <div class="tune-label"><span>1. 調適任務目標</span><span class="req-tag" id="reqGoal">* 必填</span></div>
                  <textarea id="tuneGoal" class="tune-in" rows="2" placeholder="AGY 或使用者填寫本次調適目標..."></textarea>
                </div>
                <div class="tune-field">
                  <div class="tune-label"><span>2. 目前觀察 / 問題診斷</span><span class="req-tag" id="reqObs">* 必填</span></div>
                  <textarea id="tuneObs" class="tune-in" rows="3" placeholder="記錄畫面、決策樹或 log 觀察到的問題與根因..."></textarea>
                </div>
                <div class="tune-field">
                  <div class="tune-label"><span>3. 建議做法 / 本次修正</span><span class="req-tag" id="reqFix">* 必填</span></div>
                  <textarea id="tuneFix" class="tune-in" rows="3" placeholder="說明修正方案或驗證步驟..."></textarea>
                </div>
                <div class="tune-field">
                  <div class="tune-label"><span>4. 預期驗證指標（選填）</span></div>
                  <textarea id="tuneExp" class="tune-in" rows="2" placeholder="例如：3 分鐘無過場死鎖、誤開槍 0 次..."></textarea>
                </div>
                <div id="curProofBox" style="margin-bottom:8px;"></div>
                <div class="row" style="margin-top:6px;">
                  <input id="tuneArchiveRes" placeholder="輸入本次實測改善結果後歸檔...">
                  <select id="tuneArchiveSt" style="background:#0a111f;color:#fff;border:1px solid var(--border);border-radius:9px;padding:8px;font-size:12px;">
                    <option value="已驗證改善">✅ 已驗證改善</option>
                    <option value="達標成功">✅ 達標成功</option>
                    <option value="任務失敗">❌ 任務失敗</option>
                    <option value="改善中">🔄 改善中</option>
                    <option value="待觀察">⏳ 待觀察</option>
                  </select>
                  <button class="purple" onclick="saveTuning(true)">📌 寫入歷史軌跡</button>
                </div>
              </div>
              <div>
                <div class="card-head" style="margin-bottom:8px;">
                  <div class="card-title" style="font-size:12.5px;">📈 歷史成功與失敗軌跡</div>
                  <div class="row" style="gap:4px;">
                    <span class="pill" id="passCountPill" style="color:#4ade80">✅ 0</span>
                    <span class="pill" id="failCountPill" style="color:#fca5a5">❌ 0</span>
                    <button class="ghost on" data-hf="all" style="padding:3px 7px;font-size:11px;" onclick="setHistFilter('all')">全部</button>
                    <button class="ghost" data-hf="pass" style="padding:3px 7px;font-size:11px;" onclick="setHistFilter('pass')">✅ 成功組</button>
                    <button class="ghost" data-hf="fail" style="padding:3px 7px;font-size:11px;" onclick="setHistFilter('fail')">❌ 失敗組</button>
                  </div>
                </div>
                <div id="trajList" class="traj-list"></div>
              </div>
            </div>
          </div>
        </section>

        <!-- TAB 3: Controls & Goals -->
        <section class="m-panel" data-mpanel="control">
          <div class="card">
            <div class="card-head">
              <div class="card-title">🎯 目標設定與遠端操控</div>
              <span id="cvModeText" class="mono" style="font-size:11.5px;color:var(--muted)">-</span>
            </div>
            <div class="row" style="margin-bottom:8px;">
              <input id="ltInput" placeholder="長期目標">
              <input id="stInput" placeholder="短期目標">
              <button onclick="saveGoals()">套用</button>
            </div>
            <div class="mono" style="font-size:12px;color:#4ade80;margin-bottom:4px;" id="decSrc">決策來源：-</div>
            <div class="mono" style="font-size:12px;color:#facc15;margin-bottom:4px;" id="drvExp">-</div>
            <div class="mono" style="font-size:11.5px;color:#94a3b8;margin-bottom:6px;" id="txText">-</div>
            <div class="pad-lock-bar">
              <span class="mono" style="font-size:11.5px;color:var(--muted)" id="padLockLabel">🔒 遠端手把預設關閉（防誤觸）</span>
              <button class="ghost" id="btnPadLock" onclick="togglePadLock()">🔓 解鎖操控</button>
            </div>
            <div class="pad locked" id="remotePad">
              <button data-key="l2">L2</button>
              <button data-key="l1">L1</button>
              <button data-key="r1">R1</button>
              <button data-key="r2">R2</button>
              <button data-key="move_forward">↑</button>
              <button data-key="triangle" style="color:#4ade80">△</button>
              <button data-key="square" style="color:#f472b6">□</button>
              <button data-key="circle" style="color:#f87171">○</button>
              <button data-key="move_left">←</button>
              <button data-key="move_back">↓</button>
              <button data-key="move_right">→</button>
              <button data-key="cross" style="color:#60a5fa">✕</button>
              <button data-key="l3">L3</button>
              <button data-key="r3">R3</button>
              <button data-key="options">OPT</button>
              <button data-key="touchpad">PAD</button>
            </div>
          </div>
        </section>

        <!-- TAB 4: Perception HUD & YOLO -->
        <section class="m-panel" data-mpanel="hud">
          <div class="card">
            <div class="card-head">
              <div class="card-title">📡 感知 HUD / 音訊 / YOLO 偵測</div>
              <span class="mono" style="font-size:11px;color:var(--muted)">\(lanURL)</span>
            </div>
            <div class="hud-chips" id="hudChips"></div>
            <div class="mono" style="font-size:12px;margin-bottom:8px;color:#e2e8f0;" id="jevBox">-</div>
            <div id="objBox" style="margin-bottom:12px;"></div>

            <!-- 2-Minute 3-Lane Hardware XPU Contention Timeline (GPU / ANE / CPU) -->
            <div style="background:#0a101d;border:1px solid #22304a;border-radius:11px;padding:10px;">
              <div class="card-head" style="margin-bottom:6px;">
                <div class="card-title" style="font-size:12.5px;">⚡ XPU 搶佔與算力時間軸（2 分鐘 GPU / ANE / CPU 模型佔用圖）</div>
                <span class="pill" id="computeUtilPill">GPU -% • ANE -% • CPU -%</span>
              </div>
              <canvas id="computeCanvas" style="width:100%;height:215px;display:block;border-radius:8px;background:#070b14;cursor:crosshair;"></canvas>
              <div id="computeHoverInfo" class="mono" style="margin-top:5px;font-size:11px;color:#22d3ee;">滑鼠移到或點擊任一色塊可看精確時間與模型名稱</div>
              <div class="row mono" style="margin-top:5px;font-size:10.5px;color:#94a3b8;gap:10px;">
                <span><b style="color:#c084fc">■</b> GPU: Qwen2.5-VL (S2)</span>
                <span><b style="color:#3b82f6">■</b> GPU: d1-omni (S1)</span>
                <span><b style="color:#22d3ee">■</b> ANE: DepthV2</span>
                <span><b style="color:#fb923c">■</b> ANE: YOLO11n</span>
                <span><b style="color:#22c55e">■</b> CPU: SwiftS0</span>
                <span><b style="color:#ef4444">■</b> 同泳道搶佔衝突</span>
              </div>
            </div>
          </div>
        </section>

        <!-- TAB 4: Unified Timeline -->
        <section class="m-panel" data-mpanel="timeline">
          <div class="card">
            <div class="card-head">
              <div class="card-title">📜 全系統即時時間軸</div>
              <a href="/debug" style="color:var(--cyan);font-size:12px;text-decoration:none;">開啟完整 Debug 頁 →</a>
            </div>
            <div class="timeline" id="tlBox"></div>
          </div>
        </section>

        <!-- Mobile Bottom Navigation Bar -->
        <nav class="mobile-tabs">
          <button class="m-tab on" data-mtab="tree" onclick="switchMobileTab('tree')"><span class="ico">🌳</span><span>決策樹</span></button>
          <button class="m-tab" data-mtab="tuning" onclick="switchMobileTab('tuning')"><span class="ico">🧪</span><span>AI調適</span></button>
          <button class="m-tab" data-mtab="control" onclick="switchMobileTab('control')"><span class="ico">🎮</span><span>操控</span></button>
          <button class="m-tab" data-mtab="hud" onclick="switchMobileTab('hud')"><span class="ico">📡</span><span>感知</span></button>
          <button class="m-tab" data-mtab="timeline" onclick="switchMobileTab('timeline')"><span class="ico">📜</span><span>時間軸</span></button>
        </nav>

        <script>
        let state = {};
        let goalsInit = false;
        let selectedNodeId = null;
        let activeOnly = true;
        let mobileVideoMode = 'ps5'; // 'ps5' | 'depth' | 'hide'
        let lastNodesMap = {};

        async function act(action, extra={}) {
          const r = await fetch('/api/action', { method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({action, ...extra}) });
          let res = {};
          try { res = await r.json(); } catch(e) {}
          if (res && res.needsTuning) {
            const al = document.getElementById('tuneAlert');
            al.textContent = '⚠️ ' + (res.error || ('請先填寫必填欄位：' + (res.missing || []).join('、')));
            al.classList.add('show');
            switchMobileTab('tuning');
            document.querySelector('[data-mpanel="tuning"]')?.scrollIntoView({ behavior:'smooth', block:'start' });
          }
          pollStatus();
          return res;
        }
        let tuningInit = false;
        let lastTuningUpdatedAt = '';
        function syncTuningUI(tn) {
          if (!tn) return;
          const activeEl = document.activeElement;
          const isEditing = activeEl && ['tuneGoal','tuneObs','tuneFix','tuneExp'].includes(activeEl.id);
          const contentSig = `${tn.updatedAt||''}|${tn.currentGoal||''}|${tn.currentObservation||''}|${tn.currentProposedFix||''}|${tn.currentExpectedOutcome||''}`;
          if (!tuningInit || (!isEditing && contentSig !== lastTuningUpdatedAt)) {
            document.getElementById('tuneGoal').value = tn.currentGoal || '';
            document.getElementById('tuneObs').value = tn.currentObservation || '';
            document.getElementById('tuneFix').value = tn.currentProposedFix || '';
            document.getElementById('tuneExp').value = tn.currentExpectedOutcome || '';
            lastTuningUpdatedAt = contentSig;
            tuningInit = true;
          }
          const ready = !!tn.isReadyForAI;
          const pill = document.getElementById('tuneReadyPill');
          pill.textContent = ready ? `✅ 必填齊備 (${tn.currentAuthor || 'AGY'})` : `⚠️ 缺 ${(tn.missingRequiredFields||[]).length} 項必填`;
          pill.style.color = ready ? '#4ade80' : '#fb923c';
          const mark = (id, tagId, val) => {
            const ok = String(val || '').trim().length > 0;
            document.getElementById(id).classList.toggle('missing', !ok);
            const tag = document.getElementById(tagId);
            tag.textContent = ok ? '* 必填 ✓' : '* 必填（未填）';
            tag.classList.toggle('ok', ok);
          };
          mark('tuneGoal', 'reqGoal', document.getElementById('tuneGoal').value);
          mark('tuneObs', 'reqObs', document.getElementById('tuneObs').value);
          mark('tuneFix', 'reqFix', document.getElementById('tuneFix').value);
          if (ready) document.getElementById('tuneAlert').classList.remove('show');

          // Render current proof video only when filename changes (prevents resetting video playback on 450ms poll!)
          const curProof = tn.currentProofVideo || '';
          const curBox = document.getElementById('curProofBox');
          if (curBox && curBox.dataset.video !== curProof) {
            curBox.dataset.video = curProof;
            curBox.innerHTML = curProof
              ? `<div class="mono" style="font-size:11px;color:#4ade80;margin-bottom:4px;">🎬 本輪佐證影片：${esc(curProof)}</div><video class="proof-video" controls playsinline preload="metadata" src="/api/proof/${encodeURIComponent(curProof)}"></video>`
              : '';
          }

          // Render historical trajectory (pass + fail groups) only when data or filter changes
          document.getElementById('passCountPill').textContent = `✅ 成功 ${tn.passCount || 0}`;
          document.getElementById('failCountPill').textContent = `❌ 失敗 ${tn.failCount || 0}`;
          const rawHist = tn.history || [];
          const hist = rawHist.filter(h => {
            const isF = (h.status === '視覺審核駁回' || h.status === '任務失敗' || h.status === '未改善');
            if (histFilter === 'pass') return !isF && h.status !== '待視覺審核';
            if (histFilter === 'fail') return isF;
            return true;
          });
          const histSig = histFilter + '|' + JSON.stringify(hist);
          const trajEl = document.getElementById('trajList');
          if (trajEl && trajEl.dataset.sig !== histSig) {
            trajEl.dataset.sig = histSig;
            trajEl.innerHTML = hist.length
              ? hist.map((h, i) => {
                  const isF = (h.status === '視覺審核駁回' || h.status === '任務失敗' || h.status === '未改善');
                  const tBadge = (typeof h.completionTimeSec === 'number' && h.completionTimeSec >= 0)
                    ? `<span class="traj-badge" style="color:${isF ? '#fca5a5' : '#4ade80'}">⏱ ${Number(h.completionTimeSec).toFixed(1)}s</span>` : '';
                  const lvlBadge = h.curriculumLevel ? `<span class="traj-badge" style="color:#facc15">${esc(h.curriculumLevel)}</span>` : '';
                  return `<div class="traj-item ${isF ? 'fail' : ''}">
                    <div class="traj-head">
                      <span class="traj-badge">#${hist.length - i}</span>
                      ${lvlBadge}
                      <span class="traj-badge" style="color:#c084fc">${h.author === 'AGY' ? '🤖 AGY' : '👤 ' + esc(h.author)}</span>
                      ${tBadge}
                      <span style="font-size:10.5px;color:#64748b">${esc(h.timestamp)}</span>
                      <span class="traj-st ${isF ? 'fail' : ''}">${esc(h.status)}</span>
                    </div>
                    <div style="font-weight:800;margin-bottom:3px;">🎯 ${esc(h.missionGoal)}</div>
                    <div style="color:#cbd5e1;">🔍 觀察：${esc(h.observation)}</div>
                    <div style="color:#cbd5e1;">🛠️ ${isF ? '當時做法' : '成功做法'}：${esc(h.proposedFix)}</div>
                    ${h.resultSummary ? `<div style="color:${isF ? '#fca5a5' : '#4ade80'};font-weight:700;margin-top:3px;">${isF ? '❌ 失敗診斷' : '✅ 成功結果'}：${esc(h.resultSummary)}</div>` : ''}
                    ${h.proofVideo ? `<div style="margin-top:6px;"><div class="mono" style="font-size:10.5px;color:var(--cyan);">🎬 實機錄影佐證：${esc(h.proofVideo)}</div><video class="proof-video" controls playsinline preload="metadata" src="/api/proof/${encodeURIComponent(h.proofVideo)}"></video></div>` : ''}
                  </div>`;
                }).join('')
              : `<div class="mono" style="font-size:11.5px;color:#64748b">${histFilter === 'fail' ? '尚無失敗紀錄（超時未達標或按「❌ 標記失敗」將自動記錄原因與影片）' : '尚無歷史軌跡'}</div>`;
          }
        }
        let histFilter = 'all';
        function setHistFilter(f) {
          histFilter = f;
          document.querySelectorAll('[data-hf]').forEach(b => b.classList.toggle('on', b.dataset.hf === f));
          if (state.tuning) syncTuningUI(state.tuning);
        }
        function setTimeoutLimit(sec) {
          act('set_timeout', { seconds: sec });
        }
        function selectLevel(lvl) {
          lastTuningUpdatedAt = '';
          act('select_curriculum', { level: lvl });
        }
        function toggleProofRec() {
          const rec = state.proofRecording || {};
          act(rec.active ? 'stop_proof_rec' : 'start_proof_rec', { duration: 20 });
        }
        function toggleDesktopVideo() {
          const dock = document.getElementById('desktopVideoDock');
          const btn = document.getElementById('btnDesktopVideoToggle');
          const hidden = dock.classList.toggle('hidden');
          btn.classList.toggle('on', !hidden);
          btn.textContent = hidden ? '📺 顯示畫面' : '📺 隱藏畫面';
        }
        function toggleDesktopDepth() {
          const grid = document.getElementById('desktopVideoGrid');
          const btn = document.getElementById('btnDesktopDepthToggle');
          const isSingle = grid.classList.toggle('single-vid');
          btn.classList.toggle('on', !isSingle);
          btn.textContent = isSingle ? '🛣️ 展開 3D 深度' : '🛣️ 收折 3D 深度';
        }
        async function saveTuning(archive=false) {
          const payload = {
            currentAuthor: 'User',
            currentGoal: document.getElementById('tuneGoal').value,
            currentObservation: document.getElementById('tuneObs').value,
            currentProposedFix: document.getElementById('tuneFix').value,
            currentExpectedOutcome: document.getElementById('tuneExp').value,
            archive,
            resultSummary: document.getElementById('tuneArchiveRes').value,
            status: document.getElementById('tuneArchiveSt').value
          };
          const r = await fetch('/api/tuning', { method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(payload) });
          const tn = await r.json();
          if (archive) document.getElementById('tuneArchiveRes').value = '';
          syncTuningUI(tn);
          pollStatus();
          return tn;
        }
        async function saveTuningAndStartAI() {
          const tn = await saveTuning(false);
          if (tn && tn.isReadyForAI) {
            await act('start_ai');
          } else {
            const al = document.getElementById('tuneAlert');
            al.textContent = '⚠️ 請先填寫所有必填欄位（目標、觀察、建議修正）再啟動 AI！';
            al.classList.add('show');
          }
        }
        async function clearTuningForm() {
          const r = await fetch('/api/tuning', { method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({ clear:true }) });
          const tn = await r.json();
          lastTuningUpdatedAt = '';
          syncTuningUI(tn);
        }
        let padUnlocked = false;
        const holdTimers = {};

        function togglePadLock() {
          padUnlocked = !padUnlocked;
          const pad = document.getElementById('remotePad');
          const btn = document.getElementById('btnPadLock');
          const lbl = document.getElementById('padLockLabel');
          pad.classList.toggle('locked', !padUnlocked);
          btn.textContent = padUnlocked ? '🔒 鎖定手把' : '🔓 解鎖操控';
          btn.className = padUnlocked ? 'red' : 'ghost';
          lbl.textContent = padUnlocked ? '🟢 遠端操控已啟用（支援長按）' : '🔒 遠端手把預設關閉（防誤觸）';
          lbl.style.color = padUnlocked ? '#4ade80' : 'var(--muted)';
          if (!padUnlocked) {
            Object.keys(holdTimers).forEach(k => stopHoldKey(k));
          }
        }

        function startHoldKey(key, el) {
          if (!padUnlocked || !key) return;
          if (el) el.classList.add('holding');
          document.getElementById('padLockLabel').textContent = `🎮 送出按鍵: ${key}`;
          act('press', { key, duration: 0.45 });
          clearInterval(holdTimers[key]);
          holdTimers[key] = setInterval(() => {
            if (!padUnlocked) { stopHoldKey(key, el); return; }
            act('press', { key, duration: 0.45 });
          }, 220);
        }

        function stopHoldKey(key, el) {
          if (el) el.classList.remove('holding');
          if (holdTimers[key]) {
            clearInterval(holdTimers[key]);
            delete holdTimers[key];
            act('release', { key });
          }
          if (padUnlocked) {
            document.getElementById('padLockLabel').textContent = '🟢 遠端操控已啟用（支援長按）';
          }
        }

        function initRemotePad() {
          document.querySelectorAll('#remotePad button[data-key]').forEach(btn => {
            const key = btn.dataset.key;
            btn.addEventListener('pointerdown', e => { e.preventDefault(); startHoldKey(key, btn); });
            btn.addEventListener('pointerup', e => { e.preventDefault(); stopHoldKey(key, btn); });
            btn.addEventListener('pointerleave', () => stopHoldKey(key, btn));
            btn.addEventListener('pointercancel', () => stopHoldKey(key, btn));
          });
        }
        initRemotePad();

        function press(key) { if (padUnlocked) act('press', {key, duration: 0.30}); }
        function toggleConn() { act(state.connected ? 'disconnect' : 'connect'); }
        function toggleAI() { act(state.aiRunning ? 'stop_ai' : 'start_ai'); }
        function saveGoals() {
          act('set_goals', { longTermGoal: document.getElementById('ltInput').value, shortTermGoal: document.getElementById('stInput').value });
        }

        function switchMobileTab(tab) {
          document.querySelectorAll('.m-panel').forEach(el => {
            el.classList.toggle('m-active', el.dataset.mpanel === tab);
          });
          document.querySelectorAll('[data-mtab]').forEach(el => {
            el.classList.toggle('on', el.dataset.mtab === tab);
          });
        }

        function setMobileVideo(mode) {
          mobileVideoMode = mode;
          document.getElementById('mVidPS5').classList.toggle('on', mode === 'ps5');
          document.getElementById('mVidDepth').classList.toggle('on', mode === 'depth');
          document.getElementById('mVidHide').classList.toggle('on', mode === 'hide');
          document.getElementById('mDockWrap').classList.toggle('hidden', mode === 'hide');
          if (mode !== 'hide') refreshImages();
        }

        function toggleActiveOnly() {
          activeOnly = !activeOnly;
          document.getElementById('btnActiveOnly').classList.toggle('on', activeOnly);
          renderTree();
        }

        function selectNode(id) {
          selectedNodeId = (selectedNodeId === id) ? null : id;
          renderTree();
          updateInspector();
        }
        function closeInspector() {
          selectedNodeId = null;
          renderTree();
          updateInspector();
        }

        function esc(s) {
          return String(s ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
        }

        function buildStages(st) {
          const t = st.tree || {};
          const s1 = t.s1 || {};
          const s2 = t.s2 || {};
          const s3 = t.s3 || {};
          const s4 = t.s4 || {};
          const s5 = t.s5 || {};
          const j = st.jev || {};
          const br = s4.activeBranch || '';
          const hpText = (s1.healthPct >= 0) ? `HP ${s1.healthPct}% / SP ${s1.staminaPct >= 0 ? s1.staminaPct + '%' : '-'}` : 'HUD 隱藏';
          const starText = s1.wantedStars > 0 ? '★'.repeat(Math.min(6, s1.wantedStars)) : '無通緝';
          const audioAlert = s1.audioGunshot || s1.audioSiren || s1.audioVoice;
          const keysArr = s5.keys || [];

          return [
            {
              idx:'01', title:'感知輸入', sub:'Perception', tint:'#22d3ee',
              nodes:[
                {
                  id:'video', icon:'📺', title:'H.264 視訊流', tint:'#22d3ee',
                  active: !!st.connected && (s1.videoFps || 0) > 0,
                  badge: `${s1.videoFps || 0} FPS`,
                  l1: s1.videoRes || '待命',
                  l2: st.connected ? 'PS5 串流即時解碼' : '尚未連線 PS5',
                  inText: `連線狀態: ${st.connected ? '已連線' : '未連線'}\n解析度: ${s1.videoRes || '-'}`,
                  outText: `輸出幀率: ${s1.videoFps || 0} FPS\n提供給 Swift S0 / ANE Depth / YOLO / VLM`
                },
                {
                  id:'swiftS0', icon:'⚡', title:'Swift S0 狀態', tint:'#2dd4bf',
                  active: !!st.connected && (s1.s0ExtractUs || 0) > 0,
                  badge: `${s1.s0Mode || '-'} ${s1.s0Conf || 0}%`,
                  l1: `特徵 ${s1.s0ExtractUs || 0}µs • 推論 ${s1.s0InferUs || 0}µs`,
                  l2: s1.minimapHasDest ? `GPS: ${s1.minimapDest}` : '小地圖無導航線',
                  inText: `256×256 畫面 + 小地圖 ROI\n導航線: ${s1.minimapHasDest ? s1.minimapDest : '無'}`,
                  outText: `模式判斷: ${s1.s0Mode || '-'} (${s1.s0Conf || 0}%)\n延遲: ${(s1.s0ExtractUs||0)+(s1.s0InferUs||0)}µs`
                },
                {
                  id:'depth3d', icon:'🛣️', title:'Depth 3D (ANE)', tint:'#38bdf8',
                  active: !!s1.depthAvail && !!s1.depthEnabled,
                  badge: s1.depthAvail ? `${s1.depthMs || 0}ms` : '待命',
                  l1: s1.depthAvail ? `L:${s1.depthL}% C:${s1.depthC}% R:${s1.depthR}%` : '尚未啟用',
                  l2: s1.collision ? '⚠️ 前方高碰撞風險' : `排程 ${s1.depthHz || 0}Hz`,
                  inText: `動態排程: ${s1.depthEnabled ? (s1.depthHz + 'Hz') : '暫停'}`,
                  outText: `左/中/右暢通度: ${s1.depthL||0}% / ${s1.depthC||0}% / ${s1.depthR||0}%\n碰撞警示: ${s1.collision ? '高風險' : '安全'}`
                },
                {
                  id:'yolo', icon:'🎯', title:'YOLO11n 物件', tint:'#fb923c',
                  active: !!s1.yoloEnabled && (s1.yoloCount || 0) > 0,
                  badge: `${s1.yoloCount || 0} 件`,
                  l1: `延遲 ${s1.yoloMs || 0}ms • ${s1.yoloHz || 0}Hz`,
                  l2: s1.charDetected ? '✅ 主角在畫面中' : '未偵測到站立主角',
                  inText: `排程: ${s1.yoloEnabled ? (s1.yoloHz + 'Hz') : '暫停'}`,
                  outText: `偵測物件數: ${s1.yoloCount || 0}\n主角偵測: ${s1.charDetected ? '是' : '否'}`
                },
                {
                  id:'hud', icon:'❤️', title:'HUD / 通緝', tint:'#f43f5e',
                  active: !!st.connected && (s1.healthPct >= 0 || s1.wantedStars > 0 || s1.minimapHasDest),
                  badge: starText,
                  l1: hpText,
                  l2: s1.edgeThreat || '無邊緣威脅',
                  inText: `左上血條/精力 ROI + 右上通緝星 ROI`,
                  outText: `血量/精力: ${hpText}\n通緝星數: ${s1.wantedStars || 0}\n邊緣威脅: ${s1.edgeThreat || '無'}`
                },
                {
                  id:'audio', icon:'🔊', title:'3類環境音訊', tint:'#eab308',
                  active: !!s1.audioEnabled && audioAlert,
                  badge: audioAlert ? (s1.audioDir || '警示') : (s1.audioEnabled ? '監聽' : '靜音'),
                  l1: s1.audioSummary || '環境安靜',
                  l2: `槍聲:${s1.audioGunshot?'⚠️':'-'} 警笛:${s1.audioSiren?'🚨':'-'} 人聲:${s1.audioVoice?'🗣️':'-'}`,
                  inText: `Chiaki 48kHz 立體聲 Goertzel DFT`,
                  outText: `摘要: ${s1.audioSummary || '無'}\n方向: ${s1.audioDir || '無'}`
                }
              ]
            },
            {
              idx:'02', title:'語意與長期思考', sub:'VLM + S2/S3', tint:'#a855f7',
              nodes:[
                {
                  id:'localVLM', icon:'👁️', title:'本地 VLM (S2)', tint:'#c084fc',
                  active: !!s2.localVLMActive,
                  badge: s2.localVLMMs ? `${s2.localVLMMs}ms` : '待命',
                  l1: s2.localVLMObs || s2.localVLMStatus || '待命中',
                  l2: s2.localVLMInput || 'Qwen2.5-VL-3B-6bit',
                  inText: `輸入戰術圖: ${s2.localVLMInput || '4合1 戰術圖 (主畫面+小地圖+HUD+前幀)'}`,
                  outText: `狀態: ${s2.localVLMStatus || '-'}\n觀察: ${s2.localVLMObs || '尚無輸出'}`
                },
                {
                  id:'system2', icon:'🧠', title:'System 2 目標', tint:'#a855f7',
                  active: !!st.metaEnabled,
                  badge: `${s2.sys2Progress || 0}%`,
                  l1: st.microGoal || st.shortTermGoal || '尚無微目標',
                  l2: `${s2.sys2Status || '-'} • 卡住 ${s2.sys2Stuck || 0}%`,
                  progress: (s2.sys2Progress || 0) / 100,
                  inText: `長期: ${st.longTermGoal || '-'}\n短期: ${st.shortTermGoal || '-'}\n來源: ${s2.sys2Source || '-'}`,
                  outText: `微目標: ${st.microGoal || '-'}\n思考: ${st.microThought || '-'}\n進度: ${s2.sys2Progress || 0}%`
                },
                {
                  id:'cloudS3', icon:'☁️', title:'雲端稽核 (S3)', tint:'#60a5fa',
                  active: !!s2.cloudAllowed && (s2.cloudCalls || 0) > 0,
                  badge: s2.cloudAllowed ? `${s2.cloudCalls || 0} 次` : '純本地',
                  l1: s2.cloudHandling || (s2.cloudAllowed ? '待命稽核' : '已關閉雲端'),
                  l2: s2.cloudDiagnosis || '6 問事實核對器',
                  inText: `雲端模式: ${s2.cloudAllowed ? '啟用（限速保護）' : '停用（純本地）'}`,
                  outText: `診斷: ${s2.cloudDiagnosis || '-'}\n處置: ${s2.cloudHandling || '-'}`
                }
              ]
            },
            {
              idx:'03', title:'即時決策與路由', sub:'Fast Decision', tint:'#3b82f6',
              nodes:[
                {
                  id:'qte', icon:'🚨', title:'QTE 反射 (S0)', tint:'#ef4444',
                  active: !!s3.qteActive,
                  badge: s3.qteActive ? (s3.qteType || '觸發') : '待命',
                  l1: s3.qteActive ? (s3.qteStatus || 'QTE 執行中') : '無 QTE 提示',
                  l2: '最高優先級反射攔截',
                  inText: `畫面按鈕提示偵測 (□ / △ / ✕ / ○)`,
                  outText: s3.qteActive ? `立即觸發: ${s3.qteStatus}` : '未觸發'
                },
                {
                  id:'watchdog', icon:'🐕', title:'卡死看門狗', tint:'#f97316',
                  active: !!s3.watchdogActive,
                  badge: `${s3.stuckSec || 0}s`,
                  l1: s3.watchdogMsg || '移動正常',
                  l2: s3.watchdogActive ? '執行倒車／轉向脫困' : '監控畫面變化率',
                  inText: `低變化持續秒數: ${s3.stuckSec || 0}s`,
                  outText: s3.watchdogActive ? `脫困動作: ${s3.watchdogMsg}` : '正常通行'
                },
                {
                  id:'s0Judge', icon:'⚖️', title:'S0 駕駛判定', tint:'#2dd4bf',
                  active: !!s3.confirmedDriving || (s1.s0Conf || 0) > 60,
                  badge: s3.confirmedDriving ? '開車中' : '非開車',
                  l1: `Swift S0: ${s1.s0Mode || '-'} (${s1.s0Conf || 0}%)`,
                  l2: s3.confirmedDriving ? '已鎖定開車分支' : '站立主角否決保護',
                  inText: `S0 特徵 + 主角偵測(${s1.charDetected?'站立':'無'})`,
                  outText: `確認開車: ${s3.confirmedDriving ? '是' : '否'}`
                },
                {
                  id:'fsm', icon:'🧭', title:'情境路由 FSM', tint:'#60a5fa',
                  active: !!st.aiRunning || !!st.connected,
                  badge: s3.situationZh || '待命',
                  l1: `路由: ${s3.activeRoute || '-'}`,
                  l2: `S1 ${s3.fastMs || 0}ms • Jev ${s3.slowMs || 0}ms`,
                  inText: `多層感知匯流 + S2/S3 目標`,
                  outText: `目前情境: ${s3.situationZh || '-'}\n路由路徑: ${s3.activeRoute || '-'}`
                },
                {
                  id:'jevFast', icon:'⚡', title:'本地 Jev (S1)', tint:'#3b82f6',
                  active: !!j.situation || !!j.intent,
                  badge: `${s3.slowMs || 0}ms`,
                  l1: j.situation ? `[${j.scene || '-'}] ${j.situation}` : 'Jev 待命中',
                  l2: j.intent ? `→ ${j.intent} (${j.throttle}/${j.steer}/${j.button})` : st.localJevHealth || '-',
                  inText: `L1 場景 → L2 細分動作\n健康狀態: ${st.localJevHealth || '-'}`,
                  outText: `場景: ${j.scene || '-'}\n情勢: ${j.situation || '-'}\n意圖: ${j.intent || '-'}\n指令: 油門=${j.throttle||'-'} 轉向=${j.steer||'-'} 按鍵=${j.button||'-'}`
                },
                {
                  id:'hz', icon:'⏱️', title:'動態頻率調度', tint:'#818cf8',
                  active: (s3.vlmFps || 0) > 0,
                  badge: `${s3.vlmFps || 0} Hz`,
                  l1: s3.vlmFpsReason || '依緊急程度動態調頻',
                  l2: `Depth ${s1.depthHz||0}Hz / YOLO ${s1.yoloHz||0}Hz`,
                  inText: `當前緊急度與場景`,
                  outText: `VLM 目標頻率: ${s3.vlmFps || 0} Hz\n原因: ${s3.vlmFpsReason || '-'}`
                }
              ]
            },
            {
              idx:'04', title:'執行分支', sub:'Branches', tint:'#f97316',
              nodes:[
                { id:'br_human', icon:'🎮', title:'P0 實體手把接管', tint:'#22c55e', active: br === 'human_takeover' || !!s4.humanTakeover, badge: s4.physicalPad ? '已連接' : '無手把', l1: s4.humanTakeover ? '人類主控中' : '待機', l2: '實體按鍵優先覆寫', inText:'DualSense 藍牙/USB 狀態', outText: s4.humanTakeover ? '直接透傳人類操作並同步影子預測' : '待機' },
                { id:'br_reflex', icon:'⚡', title:'P1 反射中斷', tint:'#ef4444', active: br === 'reflex_interrupt', badge: br==='reflex_interrupt'?'啟用':'待機', l1: br==='reflex_interrupt' ? (s4.branchSummary || '執行反射') : '待機', l2: 'QTE / 脫困緊急接管', inText:'QTE + Watchdog 觸發信號', outText: br==='reflex_interrupt' ? s4.branchSummary : '未啟用' },
                { id:'br_driving', icon:'🚗', title:'開車專精', tint:'#f97316', active: br === 'driving', badge: br==='driving'?'主控':'待機', l1: br==='driving' ? (s4.branchSummary || 'S0+Depth 控車') : '待機', l2: '綠/青 GPS + 避障', inText:'小地圖 GPS + Depth 3D + S0', outText: br==='driving' ? (st.drivingExplanation || s4.branchSummary) : '待機' },
                { id:'br_onfoot', icon:'🚶', title:'步行與 CV 互動', tint:'#22d3ee', active: br === 'on_foot_cv', badge: br==='on_foot_cv'?'主控':'待機', l1: br==='on_foot_cv' ? (s4.branchSummary || '步行探索') : '待機', l2: '依導航／探索前進', inText:'Depth + YOLO + GPS + Jev', outText: br==='on_foot_cv' ? s4.branchSummary : '待機' },
                { id:'br_combat', icon:'🔫', title:'戰鬥閃避', tint:'#f43f5e', active: br === 'combat', badge: br==='combat'?'主控':'待機', l1: br==='combat' ? (s4.branchSummary || '戰鬥反應') : '待機', l2: '槍聲／威脅應對', inText:'槍聲偵測 + 敵人/血量', outText: br==='combat' ? s4.branchSummary : '待機' },
                { id:'br_wanted', icon:'🚓', title:'通緝逃脫', tint:'#eab308', active: br === 'wanted_evasion', badge: br==='wanted_evasion'?'主控':'待機', l1: br==='wanted_evasion' ? (s4.branchSummary || '甩開警車') : '待機', l2: '警笛／通緝星應對', inText:'通緝星數 + 警笛方位', outText: br==='wanted_evasion' ? s4.branchSummary : '待機' },
                { id:'br_menu', icon:'📋', title:'選單／地圖 VLM', tint:'#a855f7', active: br === 'menu_ocr', badge: br==='menu_ocr'?'主控':'待機', l1: br==='menu_ocr' ? (s4.branchSummary || '操作選單') : '待機', l2: '設定導航點／PS5選單', inText:'選單畫面 + 本地 VLM', outText: br==='menu_ocr' ? s4.branchSummary : '待機' },
                { id:'br_cutscene', icon:'🎬', title:'過場／對話', tint:'#64748b', active: br === 'cutscene_dialogue', badge: br==='cutscene_dialogue'?'主控':'待機', l1: br==='cutscene_dialogue' ? '觀賞過場／略過' : '待機', l2: '暫停移動避免誤觸', inText:'過場／對話偵測', outText: br==='cutscene_dialogue' ? s4.branchSummary : '待機' }
              ]
            },
            {
              idx:'05', title:'安全仲裁與輸出', sub:'Arbiter & Pad', tint:'#2dd4bf',
              nodes:[
                {
                  id:'arbiter', icon:'🛡️', title:'安全仲裁層', tint:'#2dd4bf',
                  active: !!st.aiRunning || !!st.liveControl,
                  badge: st.liveControl ? 'LIVE' : 'SHADOW',
                  l1: s5.decisionSource || '-',
                  l2: st.liveControl ? '實際送出至 PS5' : '影子預測（不送出）',
                  inText: `啟用分支: ${s4.activeBranchZh || '-'}\nAI 執行: ${st.aiRunning ? '是' : '否'}`,
                  outText: `模式: ${st.liveControl ? 'LIVE 真實操控' : 'DRY-RUN 影子預測'}\n來源: ${s5.decisionSource || '-'}`
                },
                {
                  id:'r2Gate', icon:'🚦', title:'R2/L2 防誤觸閘', tint: s5.r2Blocked ? '#ef4444' : '#22c55e',
                  active: !!s5.r2Blocked,
                  badge: s5.r2Blocked ? '攔截中' : '通過',
                  l1: s5.r2Blocked ? (s5.r2Reason || '非開車禁止 R2') : '允許油門／按鍵',
                  l2: '防止步行誤開槍',
                  inText: `分支與主角狀態檢查`,
                  outText: s5.r2Blocked ? `已攔截: ${s5.r2Reason}` : '正常放行'
                },
                {
                  id:'lstick', icon:'🕹️', title:'左類比搖桿 (L)', tint:'#38bdf8',
                  active: Math.abs(s5.lx || 0) > 0.08 || Math.abs(s5.ly || 0) > 0.08,
                  badge: `${s5.lx || 0}, ${s5.ly || 0}`,
                  l1: `X: ${s5.lx || 0}  Y: ${s5.ly || 0}`,
                  l2: `轉向套用: ${s5.appliedLx || 0}`,
                  inText: `移動 / 方向盤轉向輸出`,
                  outText: `LX=${s5.lx || 0}, LY=${s5.ly || 0} (applied=${s5.appliedLx || 0})`
                },
                {
                  id:'rstick', icon:'🎥', title:'右類比視角 (R)', tint:'#818cf8',
                  active: Math.abs(s5.rx || 0) > 0.08 || Math.abs(s5.ry || 0) > 0.08,
                  badge: `${s5.rx || 0}, ${s5.ry || 0}`,
                  l1: `X: ${s5.rx || 0}  Y: ${s5.ry || 0}`,
                  l2: '視角水平微調',
                  inText: `攝影機轉向控制`,
                  outText: `RX=${s5.rx || 0}, RY=${s5.ry || 0}`
                },
                {
                  id:'triggers', icon:'🏎️', title:'板機 L2 / R2', tint:'#f97316',
                  active: (s5.l2 || 0) > 0.05 || (s5.r2 || 0) > 0.05,
                  badge: `R2:${Math.round((s5.r2||0)*100)}%`,
                  l1: `L2 煞車: ${Math.round((s5.l2||0)*100)}%`,
                  l2: `R2 油門: ${Math.round((s5.r2||0)*100)}%`,
                  inText: `油門與煞車類比值`,
                  outText: `L2=${s5.l2 || 0}, R2=${s5.r2 || 0}`
                },
                {
                  id:'buttons', icon:'🎮', title:'DualSense 按鍵', tint:'#22c55e',
                  active: keysArr.length > 0,
                  badge: keysArr.length ? `${keysArr.length} 鍵` : '放開',
                  l1: keysArr.length ? keysArr.join(', ') : '無按鍵',
                  l2: s5.txSummary || '-',
                  inText: `60Hz Chiaki 手把封包`,
                  outText: `按鍵: ${keysArr.length ? keysArr.join(', ') : '無'}\n封包: ${s5.txSummary || '-'}`
                }
              ]
            }
          ];
        }

        function renderTree() {
          const stages = buildStages(state);
          lastNodesMap = {};
          let html = '';
          stages.forEach((st, idx) => {
            const visibleNodes = activeOnly ? st.nodes.filter(n => n.active) : st.nodes;
            const list = visibleNodes.length ? visibleNodes : [st.nodes[0]];
            html += `<div class="stage-col">
              <div class="stage-head">
                <span class="stage-idx" style="background:${st.tint}">${st.idx}</span>
                <span class="stage-name">${esc(st.title)}</span>
                <span class="stage-sub">${esc(st.sub)}</span>
              </div>
              <div class="stage-nodes-grid">`;
            list.forEach(n => {
              lastNodesMap[n.id] = n;
              const isSel = selectedNodeId === n.id;
              const cls = `node ${n.active ? 'active' : ''} ${isSel ? 'selected' : ''}`;
              const bar = (typeof n.progress === 'number')
                ? `<div class="node-bar"><i style="width:${Math.max(0, Math.min(100, Math.round(n.progress*100)))}%"></i></div>`
                : '';
              const inlineIO = isSel
                ? `<div class="node-inline-io">
                     <div class="io-mini mono"><b>⬅️ 輸入 / 狀態 (Input)</b>${esc(n.inText).replace(/\\n/g, '<br>')}</div>
                     <div class="io-mini mono"><b>➡️ 輸出 / 決策 (Output)</b>${esc(n.outText).replace(/\\n/g, '<br>')}</div>
                   </div>`
                : '';
              html += `<div class="${cls}" style="--ntint:${n.tint}" onclick="selectNode('${n.id}')">
                <div class="node-top">
                  <div class="node-title"><span>${n.icon}</span><span>${esc(n.title)}</span></div>
                  <span class="node-badge">${esc(n.badge)}</span>
                </div>
                <div class="node-l1">${esc(n.l1)}</div>
                <div class="node-l2">${esc(n.l2)}</div>
                ${bar}
                ${inlineIO}
              </div>`;
            });
            html += `</div></div>`;
            if (idx < stages.length - 1) {
              html += `<div class="stage-arrow">↓</div>`;
            }
          });
          document.getElementById('treeFlow').innerHTML = html;
          updateInspector();
        }

        function updateInspector() {
          const box = document.getElementById('inspector');
          if (!selectedNodeId || !lastNodesMap[selectedNodeId]) {
            box.classList.remove('open');
            return;
          }
          const n = lastNodesMap[selectedNodeId];
          document.getElementById('inspTitle').textContent = `${n.icon} ${n.title}（${n.badge}）`;
          document.getElementById('inspIn').innerHTML = esc(n.inText).replace(/\\n/g, '<br>');
          document.getElementById('inspOut').innerHTML = esc(n.outText).replace(/\\n/g, '<br>');
          box.classList.add('open');
        }

        function refreshImages() {
          if (document.hidden) return;
          const t = Date.now();
          const isMobile = window.innerWidth < 960;
          const deskHidden = !isMobile && document.getElementById('desktopVideoDock')?.classList.contains('hidden');
          if (deskHidden) return;
          if ((!isMobile && !deskHidden) || mobileVideoMode === 'ps5') {
            const f = new Image();
            f.onload = () => {
              const p = document.getElementById('ps5Img');
              if (p) p.src = f.src;
              if (isMobile && mobileVideoMode === 'ps5') {
                document.getElementById('mDockImg').src = f.src;
              }
            };
            f.src = '/api/frame.jpg?t=' + t;
          }
          if ((!isMobile && !deskHidden) || mobileVideoMode === 'depth') {
            const d = new Image();
            d.onload = () => {
              const dp = document.getElementById('depthImg');
              if (dp) dp.src = d.src;
              if (isMobile && mobileVideoMode === 'depth') {
                document.getElementById('mDockImg').src = d.src;
              }
            };
            d.src = '/api/depth.jpg?t=' + t;
          }
        }
        setInterval(refreshImages, 220);

        async function pollStatus() {
          try {
            const r = await fetch('/api/status');
            state = await r.json();
            const t = state.tree || {};
            const s1 = t.s1 || {};
            const s4 = t.s4 || {};

            document.getElementById('statConn').textContent = state.connected ? '🟢 已連線' : (state.connecting ? '🟡 連線中' : '⚪ 未連線');
            document.getElementById('statFps').textContent = `${state.videoFPS || 0} FPS • AI ${state.aiFPS || 0}`;
            document.getElementById('statBranch').textContent = s4.activeBranchZh || '待命';
            document.getElementById('statJev').textContent = `Jev: ${state.localJevHealth || '-'}`;
            document.getElementById('treeRoutePill').textContent = `路由: ${state.activeRoute || '-'}`;
            document.getElementById('mQuickOut').textContent = s4.activeBranchZh || state.decisionSource || '待命';

            // Sync Jony Ive Top Goal Bar & Local System-2 Bar (Desktop + Mobile)
            const lc = state.liveCurriculum || {};
            const ms = state.mission || {};
            const s2 = t.s2 || {};
            const lvNum = lc.level || 1;
            const elLv = document.getElementById('iveLevelBadge');
            if (elLv) elLv.textContent = `L${lvNum}`;
            const elTitle = document.getElementById('iveGoalTitle');
            if (elTitle) elTitle.textContent = lc.title || state.shortTermGoal || '準備中';
            const elProg = document.getElementById('iveGoalProgress');
            if (elProg) elProg.textContent = lc.progress || `📍 ${ms.currentWaypoint || '-'}`;
            const elWp = document.getElementById('iveWaypointDetail');
            if (elWp) elWp.textContent = `${ms.currentWaypoint || '-'}（第 ${ms.stationNumber || 1}/${ms.totalStations || 5} 站 • 已耗時 ${ms.elapsedSec || 0}s）`;
            const elMg = document.getElementById('iveMicroGoalDetail');
            if (elMg) elMg.textContent = state.microGoal || '-';
            const elPass = document.getElementById('ivePassedDetail');
            if (elPass) elPass.textContent = (lc.passed && lc.passed.length) ? lc.passed.join(' / ') : '尚無';

            const s2St = s2.sys2Status || 'idle';
            const s2Dot = document.getElementById('iveS2Dot');
            if (s2Dot) s2Dot.style.background = (s2St === 'progressing' || s2St === 'completed') ? '#34d399' : (s2St === 'stuck_loop' || s2St === 'blocked' ? '#fb923c' : '#facc15');
            const elS2Sum = document.getElementById('iveS2Summary');
            if (elS2Sum) elS2Sum.textContent = `${s2St} ${s2.sys2Progress || 0}% • ${s2.localVLMObs ? s2.localVLMObs.slice(0, 48) : (state.microGoal || '思考中...')}`;
            const elS2Meta = document.getElementById('iveS2Meta');
            if (elS2Meta) elS2Meta.textContent = `反思 ${s2.sys2Count || 0} 次`;
            const elS2Dist = document.getElementById('iveS2Dist');
            if (elS2Dist) elS2Dist.textContent = `狀態=${s2St} • 進度=${s2.sys2Progress || 0}% • 卡住=${s2.sys2Stuck || 0}%`;
            const elS2Diag = document.getElementById('iveS2Diag');
            if (elS2Diag) elS2Diag.textContent = state.metaDiagnosis || s2.localVLMObs || '-';
            const elS2Mic = document.getElementById('iveS2Micro');
            if (elS2Mic) elS2Mic.textContent = state.metaHandling || state.microGoal || '-';

            document.getElementById('resText').textContent = state.videoRes || '-';
            const btnConn = document.getElementById('btnConn');
            btnConn.textContent = state.connected ? '斷線' : '⚡ 連線';
            btnConn.className = state.connected ? 'gray' : 'green';
            const btnAI = document.getElementById('btnAI');
            btnAI.textContent = state.aiRunning ? '■ 停止 AI' : '▶ 開始 AI';
            btnAI.className = state.aiRunning ? 'red' : '';
            document.getElementById('btnLive').textContent = state.liveControl ? '🟢 LIVE' : '⚪ SHADOW';
            document.getElementById('btnMeta').textContent = state.metaEnabled ? '🧠 Meta 開' : '🧠 Meta 關';

            const qte = document.getElementById('qteBanner');
            if (state.qteActive) { qte.style.display='block'; qte.textContent = state.qteStatus; } else { qte.style.display='none'; }

            if (!goalsInit) {
              document.getElementById('ltInput').value = state.longTermGoal || '';
              document.getElementById('stInput').value = state.shortTermGoal || '';
              goalsInit = true;
            }
            document.getElementById('cvModeText').textContent = `CV: ${state.cvMode || '-'}`;
            document.getElementById('decSrc').textContent = `🎮 ${state.decisionSource || '-'}`;
            document.getElementById('drvExp').textContent = state.drivingExplanation || '-';
            document.getElementById('txText').textContent = state.txSummary || '-';

            const d = state.depth || {};
            document.getElementById('depthText').textContent = d.available ? `L:${d.left}% C:${d.center}% R:${d.right}% (${d.ms}ms)` : '待命';

            // HUD Chips
            document.getElementById('hudChips').innerHTML = [
              { k:'血量 / 精力', v: s1.healthPct >= 0 ? `${s1.healthPct}% / ${s1.staminaPct >= 0 ? s1.staminaPct + '%' : '-'}` : 'HUD 隱藏' },
              { k:'通緝星數', v: s1.wantedStars > 0 ? '★'.repeat(Math.min(6, s1.wantedStars)) : '0 ★' },
              { k:'GPS 導航', v: s1.minimapHasDest ? (s1.minimapDest || '有路線') : '無導航' },
              { k:'環境音訊', v: s1.audioSummary || '安靜' },
              { k:'3D 暢通 (L/C/R)', v: d.available ? `${d.left}/${d.center}/${d.right}%` : '待命' },
              { k:'Swift S0', v: `${s1.s0Mode || '-'} (${s1.s0Conf || 0}%)` }
            ].map(c => `<div class="hud-chip"><div class="k">${esc(c.k)}</div><div class="v">${esc(c.v)}</div></div>`).join('');

            const j = state.jev || {};
            document.getElementById('jevBox').textContent = j.situation
              ? `⚡ Jev: [${j.scene || '-'}] ${j.situation} → ${j.intent} (${j.throttle}/${j.steer}/${j.button})`
              : '⚡ Jev: 待命中';

            const objs = state.objects || [];
            document.getElementById('objBox').innerHTML = objs.length
              ? objs.map(o => `<span class="obj-tag">${esc(o.label)} ${o.conf}% ${esc(o.zone)} ${esc(o.dist)}(${o.depthPct}%)</span>`).join('')
              : '<span class="mono" style="font-size:11.5px;color:#64748b">無偵測物件</span>';

            const tl = state.timeline || [];
            document.getElementById('tlBox').innerHTML = tl.map(e =>
              `<div class="tl-row"><span style="color:#64748b">${esc(e.ts)}</span><span class="tl-src">${esc(e.src)}</span><span>${esc(e.detail)}</span></div>`
            ).join('');

            renderTree();
            syncTuningUI(state.tuning);
            const pr = state.proofRecording || {};
            const btnPr = document.getElementById('btnProofRec');
            if (btnPr) {
              btnPr.textContent = pr.active ? `⏹ 停止錄影 (${pr.elapsed||0}/${pr.max||20}s)` : '🎥 錄製 20s 佐證片';
              btnPr.className = pr.active ? 'red' : 'ghost';
            }
            const cur = state.tuningCurriculum || {};
            if (cur.level) {
              document.querySelectorAll('#currLevelBar button[data-lvl]').forEach(b => {
                b.classList.toggle('on', b.dataset.lvl === cur.level);
              });
              document.getElementById('currCtrlText').textContent = `🔒 動作空間：${cur.controls || '-'}`;
              document.getElementById('currStatusText').textContent = `${cur.status || '待命'}（進度 ${cur.progressPct || 0}%）`;
              document.getElementById('currTimePill').textContent = `⏱ ${Number(cur.elapsedSec || 0).toFixed(1)}s / 限時 ${Math.round(cur.timeoutSec || 15)}s`;
              document.querySelectorAll('#currTimeoutBar button[data-to]').forEach(b => {
                b.classList.toggle('on', Number(b.dataset.to) === Math.round(cur.timeoutSec || 15));
              });
              document.getElementById('currBestPill').textContent = (cur.bestSec >= 0) ? `🏆 ${cur.level} 最佳 ${Number(cur.bestSec).toFixed(1)}s` : `🏆 ${cur.level} 尚無紀錄`;
              const bar = document.getElementById('currProgBar');
              if (bar) {
                bar.style.width = `${Math.max(0, Math.min(100, cur.progressPct || 0))}%`;
                bar.style.background = (cur.progressPct >= 100) ? '#22c55e' : '#facc15';
              }
            }
          } catch(e) {}
        }
        let lastComputeData = null;
        let lastComputeBoxes = [];
        function fmtClock(epochSec) {
          const d = new Date(epochSec * 1000);
          return d.toTimeString().slice(0, 8);
        }
        async function pollComputeTimeline() {
          try {
            const r = await fetch('/api/compute_timeline');
            const ct = await r.json();
            lastComputeData = ct;
            const u = ct.utilizationPct || {};
            const ov = ct.overlapCount || 0;
            const pill = document.getElementById('computeUtilPill');
            if (pill) {
              pill.textContent = `GPU ${u.GPU||0}% • ANE ${u.ANE||0}% • CPU ${u.CPU||0}% • 搶佔 ${ov}次 • 略過 ${ct.skippedCount||0}次`;
              pill.style.color = ov > 0 ? '#f87171' : '#4ade80';
            }
            const canvas = document.getElementById('computeCanvas');
            if (!canvas) return;
            const dpr = window.devicePixelRatio || 1;
            const rect = canvas.getBoundingClientRect();
            const w = Math.max(300, Math.floor(rect.width));
            const h = 215;
            if (canvas.width !== Math.floor(w * dpr) || canvas.height !== Math.floor(h * dpr)) {
              canvas.width = Math.floor(w * dpr);
              canvas.height = Math.floor(h * dpr);
            }
            const ctx = canvas.getContext('2d');
            ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
            ctx.fillStyle = '#070b14';
            ctx.fillRect(0, 0, w, h);

            const padL = 46, padR = 12, padT = 16, padB = 28;
            const plotW = Math.max(100, w - padL - padR);
            const lanes = [
              { key:'GPU', label:'GPU', y: padT, h: 48, tint:'rgba(168,85,247,0.10)' },
              { key:'ANE', label:'ANE', y: padT + 56, h: 48, tint:'rgba(34,211,238,0.10)' },
              { key:'CPU', label:'CPU', y: padT + 112, h: 48, tint:'rgba(34,197,94,0.10)' }
            ];

            const winStart = ct.windowStartEpoch || ((Date.now()/1000) - 120);
            // Vertical time grid with actual HH:mm:ss clock timestamps
            ctx.strokeStyle = '#1b263b';
            ctx.lineWidth = 1;
            ctx.font = '10px ui-monospace, monospace';
            ctx.fillStyle = '#94a3b8';
            [0, 30, 60, 90, 120].forEach(sec => {
              const x = padL + (sec / 120) * plotW;
              ctx.beginPath(); ctx.moveTo(x, padT); ctx.lineTo(x, h - padB); ctx.stroke();
              const lbl = fmtClock(winStart + sec);
              ctx.fillText(lbl, Math.min(w - 50, Math.max(padL, x - 22)), h - 8);
            });

            lanes.forEach(ln => {
              ctx.fillStyle = ln.tint;
              ctx.fillRect(padL, ln.y, plotW, ln.h);
              ctx.fillStyle = '#e2e8f0';
              ctx.font = 'bold 11px ui-monospace, monospace';
              ctx.fillText(ln.label, 8, ln.y + 28);
            });

            const colorOf = (s) => {
              if (s.overlap) return '#ef4444';
              if (s.skipped) return 'rgba(148,163,184,0.32)';
              if (s.task.includes('Qwen') || s.task.includes('VLM')) return '#c084fc';
              if (s.task.includes('d1') || s.task.includes('Jev')) return '#3b82f6';
              if (s.task.includes('Depth')) return '#22d3ee';
              if (s.task.includes('YOLO')) return '#fb923c';
              return '#22c55e';
            };

            lastComputeBoxes = [];
            const spans = ct.spans || [];
            let lastLabelX = { GPU: -999, ANE: -999, CPU: -999 };
            spans.forEach(s => {
              const ln = lanes.find(l => l.key === s.lane);
              if (!ln) return;
              const x1 = padL + Math.max(0, Math.min(1, s.relStartSec / 120)) * plotW;
              const rawW = (s.durMs / 120000) * plotW;
              const bw = Math.max(s.skipped ? 1.5 : 2.6, rawW);
              const by = s.skipped ? (ln.y + 14) : (ln.y + 16);
              const bh = s.skipped ? (ln.h - 24) : (ln.h - 22);
              ctx.fillStyle = colorOf(s);
              ctx.fillRect(x1, by, bw, bh);
              lastComputeBoxes.push({ x1, x2: x1 + Math.max(8, bw), y1: ln.y, y2: ln.y + ln.h, s });
              if (!s.skipped && (x1 - lastLabelX[s.lane]) >= 58) {
                ctx.fillStyle = s.overlap ? '#fca5a5' : '#f1f5f9';
                ctx.font = 'bold 9.5px ui-monospace, monospace';
                ctx.fillText(s.task, Math.min(w - 52, x1), ln.y + 12);
                lastLabelX[s.lane] = x1;
              }
            });
          } catch(e) {}
        }
        (function bindComputeHover() {
          const c = document.getElementById('computeCanvas');
          if (!c) return;
          const inspect = (evt) => {
            const rect = c.getBoundingClientRect();
            const mx = evt.clientX - rect.left;
            const my = evt.clientY - rect.top;
            const hit = lastComputeBoxes.slice().reverse().find(b => mx >= b.x1 && mx <= b.x2 && my >= b.y1 && my <= b.y2);
            const el = document.getElementById('computeHoverInfo');
            if (!el) return;
            if (hit) {
              const s = hit.s;
              const t0 = fmtClock(s.startEpoch || 0);
              const t1 = fmtClock((s.startEpoch || 0) + (s.durMs / 1000));
              el.textContent = `[${s.lane}] 模型: ${s.task} | 時間: ${t0} ~ ${t1} | 耗時: ${s.durMs}ms${s.overlap ? ' ⚠️ 搶佔重疊' : (s.skipped ? ' (智慧略過)' : '')}`;
            }
          };
          c.addEventListener('mousemove', inspect);
          c.addEventListener('click', inspect);
        })();
        setInterval(() => {
          if (document.hidden) return;
          const hudPanel = document.querySelector('[data-mpanel="hud"]');
          if (hudPanel && hudPanel.classList.contains('m-active')) {
            pollComputeTimeline();
          }
        }, 1200);
        pollComputeTimeline();
        setInterval(() => {
          if (!document.hidden) pollStatus();
        }, 500);
        pollStatus();
        refreshImages();
        </script>
        </body>
        </html>
        """
    }

    private static func debugVerificationHTML(lanURL: String) -> String {
        """
        <!DOCTYPE html>
        <html lang="zh-Hant">
        <head>
        <meta charset="utf-8">
        <meta name="viewport" content="width=device-width, initial-scale=1">
        <title>PS5 Agent — 除錯與自我驗證介面</title>
        <style>
          body { margin:0; font-family:ui-monospace,-apple-system,monospace; background:#090d14; color:#e2e8f0; padding:14px; }
          .bar { display:flex; flex-wrap:wrap; gap:8px; align-items:center; background:#111827; border:1px solid #1f2937; padding:10px; border-radius:10px; margin-bottom:10px; }
          button { border:0; border-radius:6px; padding:6px 11px; font-weight:700; cursor:pointer; color:#fff; background:#2563eb; }
          button.purple { background:#7c3aed; } button.gray { background:#334155; } button.green { background:#16a34a; }
          .grid { display:grid; grid-template-columns:1fr 1fr; gap:10px; }
          .box { background:#111827; border:1px solid #1f2937; border-radius:10px; padding:10px; }
          pre { white-space:pre-wrap; word-break:break-word; font-size:11.5px; max-height:320px; overflow:auto; margin:6px 0 0; color:#a5f3fc; }
          .err { background:#450a0a; border:1px solid #ef4444; color:#fecaca; padding:8px; border-radius:8px; margin-bottom:10px; display:none; }
        </style>
        </head>
        <body>
        <div class="bar">
          <strong style="color:#22d3ee">🛠️ PS5 Agent 自我驗證 & Log 介面</strong>
          <span id="routeBadge" style="background:#1e293b;padding:4px 8px;border-radius:6px;">Route: -</span>
          <span id="healthBadge" style="background:#1e293b;padding:4px 8px;border-radius:6px;">-</span>
          <button class="purple" onclick="req('escalate_cloud')">☁️ 單發請教雲端</button>
          <button class="gray" onclick="req('restart_jev')">🔄 重啟本地 Jev</button>
          <button class="gray" onclick="req('clear_error')">🧹 清除錯誤</button>
          <button class="green" onclick="downloadLog()">💾 下載 JSONL Log</button>
          <a href="/" style="color:#38bdf8;margin-left:auto;">← 返回主控台</a>
        </div>
        <div id="errBox" class="err"></div>
        <div class="grid">
          <div class="box"><strong>⚡ 本地 Jev 最新紀錄 (/api/logs)</strong><pre id="localPre">-</pre></div>
          <div class="box"><strong>☁️ 雲端按需救援紀錄</strong><pre id="cloudPre">-</pre></div>
        </div>
        <div class="box" style="margin-top:10px;"><strong>📜 全系統時間軸 (最新 30 筆)</strong><pre id="tlPre">-</pre></div>
        <script>
        const captured = [];
        async function req(action, extra={}) {
          await fetch('/api/action', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({action, ...extra})});
          poll();
        }
        function downloadLog() {
          const blob = new Blob([captured.map(x => JSON.stringify(x)).join('\\n')], {type:'application/x-ndjson'});
          const a = document.createElement('a'); a.href = URL.createObjectURL(blob);
          a.download = 'ps5_self_verify_' + Date.now() + '.jsonl'; a.click();
        }
        async function poll() {
          try {
            const r = await fetch('/api/logs'); const d = await r.json();
            captured.push(d); if (captured.length > 300) captured.shift();
            document.getElementById('routeBadge').textContent = `🔀 Route: ${d.activeRoute} (雲端求助 ${d.cloudEscalationCount} 次)`;
            document.getElementById('healthBadge').textContent = `Video ${d.videoFPS}fps | AI ${d.aiFPS}fps | Jev ${d.slowLoopLatencyMs}ms (${d.localJevHealth})`;
            const eb = document.getElementById('errBox');
            if (d.errorMessage) { eb.style.display='block'; eb.textContent = '⚠️ ' + d.errorMessage; } else { eb.style.display='none'; }
            document.getElementById('localPre').textContent = JSON.stringify(d.localJevHistory, null, 2);
            document.getElementById('cloudPre').textContent = JSON.stringify(d.cloudHistory, null, 2);
            document.getElementById('tlPre').textContent = (d.timeline || []).map(e => `${e.ts} [${e.src}] ${e.detail} (${e.ms}ms)`).join('\\n');
          } catch(e) {}
        }
        setInterval(poll, 500); poll();
        </script>
        </body>
        </html>
        """
    }
}
