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
    private let cacheLock = NSLock()
    private var cachedFrameJPEG: (data: Data, ts: TimeInterval, imageID: ObjectIdentifier)?
    private var cachedDepthJPEG: (data: Data, ts: TimeInterval, imageID: ObjectIdentifier)?
    private let statusCacheLock = NSLock()
    private var cachedStatusJSON: (data: Data, ts: TimeInterval)?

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

        if method == "GET" && path == "/api/stream.h264" {
            Task { @MainActor [weak self] in
                guard let self, let model = self.model, model.isWebServerLiveStreaming else {
                    self?.sendResponse(connection, status: "204 No Content", contentType: "application/octet-stream", body: Data())
                    return
                }
                self.startH264Stream(connection: connection, decoder: model.decoder)
            }
            return
        }

        if method == "GET" && path == "/api/stream.mjpg" {
            Task { @MainActor [weak self] in
                guard let self, let model = self.model, model.isWebServerLiveStreaming else {
                    self?.sendResponse(connection, status: "204 No Content", contentType: "text/plain", body: Data())
                    return
                }
                model.decoder.touchWebFrameLease(seconds: 5.0)
                let header = "HTTP/1.1 200 OK\r\nContent-Type: multipart/x-mixed-replace; boundary=frame\r\nCache-Control: no-store, no-cache, must-revalidate, max-age=0\r\nPragma: no-cache\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n"
                connection.send(content: Data(header.utf8), completion: .contentProcessed { [weak self] err in
                    guard err == nil else {
                        connection.cancel()
                        return
                    }
                    self?.pumpMJPEGFrame(connection: connection, lastImageID: nil)
                })
            }
            return
        }

        if method == "GET" && path == "/api/frame.jpg" {
            Task { @MainActor [weak self] in
                guard let self, let model = self.model, model.isWebServerLiveStreaming else {
                    self?.sendResponse(connection, status: "204 No Content", contentType: "image/jpeg", body: Data())
                    return
                }
                model.decoder.touchWebFrameLease(seconds: 5.0)
                guard let cg = model.decoder.latestCGImage() else {
                    self.sendResponse(connection, status: "204 No Content", contentType: "image/jpeg", body: Data())
                    return
                }
                let imgID = ObjectIdentifier(cg)
                let now = Date().timeIntervalSinceReferenceDate
                if let cached = self.cacheLock.withLock({ self.cachedFrameJPEG }), cached.imageID == imgID || (now - cached.ts) < 0.028 {
                    self.sendResponse(connection, status: "200 OK", contentType: "image/jpeg", body: cached.data)
                    return
                }
                DispatchQueue.global(qos: .userInitiated).async { [weak self] in
                    guard let self else { return }
                    guard let jpeg = try? FrameCapturer.encodeJPEG(image: cg, maxDimension: 426, quality: 0.42) else {
                        self.sendResponse(connection, status: "204 No Content", contentType: "image/jpeg", body: Data())
                        return
                    }
                    self.cacheLock.withLock {
                        self.cachedFrameJPEG = (jpeg, Date().timeIntervalSinceReferenceDate, imgID)
                    }
                    self.sendResponse(connection, status: "200 OK", contentType: "image/jpeg", body: jpeg)
                }
            }
            return
        }

        if method == "GET" && path == "/api/depth.jpg" {
            Task { @MainActor [weak self] in
                guard let self, let model = self.model, model.isWebServerLiveStreaming else {
                    self?.sendResponse(connection, status: "204 No Content", contentType: "image/jpeg", body: Data())
                    return
                }
                model.decoder.touchWebFrameLease(seconds: 5.0)
                guard let hm = model.anePerceptor.latestDepthHeatmap() else {
                    self.sendResponse(connection, status: "204 No Content", contentType: "image/jpeg", body: Data())
                    return
                }
                let imgID = ObjectIdentifier(hm)
                let now = Date().timeIntervalSinceReferenceDate
                if let cached = self.cacheLock.withLock({ self.cachedDepthJPEG }), cached.imageID == imgID || (now - cached.ts) < 0.028 {
                    self.sendResponse(connection, status: "200 OK", contentType: "image/jpeg", body: cached.data)
                    return
                }
                DispatchQueue.global(qos: .userInitiated).async { [weak self] in
                    guard let self else { return }
                    guard let jpeg = try? FrameCapturer.encodeJPEG(image: hm, maxDimension: 256, quality: 0.45) else {
                        self.sendResponse(connection, status: "204 No Content", contentType: "image/jpeg", body: Data())
                        return
                    }
                    self.cacheLock.withLock {
                        self.cachedDepthJPEG = (jpeg, Date().timeIntervalSinceReferenceDate, imgID)
                    }
                    self.sendResponse(connection, status: "200 OK", contentType: "image/jpeg", body: jpeg)
                }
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

        if method == "GET" && path.hasPrefix("/api/evidence/") {
            let rawName = String(path.dropFirst("/api/evidence/".count))
            let filename = rawName.removingPercentEncoding ?? rawName
            Task { @MainActor [weak self] in
                guard let self, let model = self.model,
                      let fileURL = AITuningStore.evidenceFileURL(projectDir: model.resolvedProjectDir(), filename: filename),
                      let data = try? Data(contentsOf: fileURL) else {
                    self?.sendResponse(connection, status: "404 Not Found", contentType: "text/plain", body: Data("Evidence image not found".utf8))
                    return
                }
                let contentType = filename.lowercased().hasSuffix(".png") ? "image/png" : "image/jpeg"
                self.sendResponse(connection, status: "200 OK", contentType: contentType, body: data)
            }
            return
        }

        if method == "GET" && path == "/api/s0_selftest" {
            let report = SwiftSystem0Engine.runPresetScenarioSelfTest()
            let data = (try? JSONSerialization.data(withJSONObject: report, options: [.prettyPrinted])) ?? Data("{}".utf8)
            sendResponse(connection, status: "200 OK", contentType: "application/json; charset=utf-8", body: data)
            return
        }

        if method == "GET" && path == "/api/perception_selftest" {
            let report: [String: Any] = [
                "trackingAndFlow": SparseOpticalFlowAnalyzer.runSelfTest(),
                "traversability": TraversabilityAnalyzer.runSelfTest()
            ]
            let data = (try? JSONSerialization.data(withJSONObject: report, options: [.prettyPrinted])) ?? Data("{}".utf8)
            sendResponse(connection, status: "200 OK", contentType: "application/json; charset=utf-8", body: data)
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

        if method == "GET" && (path == "/api/intent_trace" || path.hasPrefix("/api/intent_trace?")) {
            var limit = 80
            var onlyTransitions = false
            if let qIdx = path.firstIndex(of: "?") {
                let qStr = String(path[path.index(after: qIdx)...])
                for pair in qStr.split(separator: "&") {
                    let kv = pair.split(separator: "=", maxSplits: 1)
                    if kv.count == 2 {
                        if kv[0] == "limit", let v = Int(kv[1]) { limit = max(1, min(300, v)) }
                        if kv[0] == "onlyTransitions" { onlyTransitions = (kv[1] == "1" || kv[1] == "true") }
                    }
                }
            }
            Task { @MainActor [weak self] in
                guard let self, let model = self.model else {
                    self?.sendResponse(connection, status: "503 Service Unavailable", contentType: "application/json", body: Data("{\"ok\":false}".utf8))
                    return
                }
                let events = model.intentTracer.recentEvents(limit: limit, onlyTransitions: onlyTransitions)
                let payload: [String: Any] = [
                    "ok": true,
                    "logPath": model.intentTracer.currentLogPath,
                    "count": events.count,
                    "events": events.map { $0.toDictionary() }
                ]
                let data = (try? JSONSerialization.data(withJSONObject: payload)) ?? Data("{\"ok\":false}".utf8)
                self.sendResponse(connection, status: "200 OK", contentType: "application/json; charset=utf-8", body: data)
            }
            return
        }

        if method == "GET" && path == "/api/map_catalog" {
            Task { @MainActor [weak self] in
                guard let self, let model = self.model else {
                    self?.sendResponse(connection, status: "503 Service Unavailable", contentType: "application/json", body: Data("{\"ok\":false}".utf8))
                    return
                }
                let enc = JSONEncoder()
                let catData = (try? enc.encode(model.menuShopCatalog)) ?? Data("{}".utf8)
                let stData = (try? enc.encode(model.mapSearchState)) ?? Data("{}".utf8)
                let catObj = (try? JSONSerialization.jsonObject(with: catData)) ?? [:]
                let stObj = (try? JSONSerialization.jsonObject(with: stData)) ?? [:]
                let payload: [String: Any] = [
                    "ok": true,
                    "catalogPath": model.menuCatalogFileURL.path,
                    "totalShopEntries": model.menuShopCatalog.totalShopEntries,
                    "catalog": catObj,
                    "searchState": stObj
                ]
                let data = (try? JSONSerialization.data(withJSONObject: payload)) ?? Data("{\"ok\":false}".utf8)
                self.sendResponse(connection, status: "200 OK", contentType: "application/json; charset=utf-8", body: data)
            }
            return
        }

        if method == "POST" && path == "/api/map_search" {
            let json = (try? JSONSerialization.jsonObject(with: body) as? [String: Any]) ?? [:]
            let target = ((json["target"] as? String) ?? (json["query"] as? String) ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
            let autoClose = (json["autoClose"] as? Bool) ?? true
            Task { @MainActor [weak self] in
                guard let self, let model = self.model else {
                    self?.sendResponse(connection, status: "503 Service Unavailable", contentType: "application/json", body: Data("{\"ok\":false}".utf8))
                    return
                }
                guard !target.isEmpty else {
                    self.sendResponse(connection, status: "400 Bad Request", contentType: "application/json", body: Data("{\"ok\":false,\"error\":\"target is required\"}".utf8))
                    return
                }
                let resolved = model.menuShopCatalog.resolveQuery(target)
                model.startVLMMapSearch(query: target, autoCloseMap: autoClose)
                let resp: [String: Any] = [
                    "ok": true,
                    "target": target,
                    "resolvedCategory": resolved.categoryTitleZh,
                    "resolvedItem": resolved.itemNameZh,
                    "displayLabel": resolved.displayLabelZh
                ]
                let data = (try? JSONSerialization.data(withJSONObject: resp)) ?? Data("{\"ok\":true}".utf8)
                self.sendResponse(connection, status: "200 OK", contentType: "application/json; charset=utf-8", body: data)
            }
            return
        }

        if method == "POST" && path == "/api/map_catalog_scan" {
            Task { @MainActor [weak self] in
                guard let self, let model = self.model else {
                    self?.sendResponse(connection, status: "503 Service Unavailable", contentType: "application/json", body: Data("{\"ok\":false}".utf8))
                    return
                }
                model.startVLMMenuCatalogScan()
                self.sendResponse(connection, status: "200 OK", contentType: "application/json; charset=utf-8", body: Data("{\"ok\":true,\"mode\":\"catalog_scan\"}".utf8))
            }
            return
        }

        if method == "POST" && path == "/api/return_to_gta6" {
            let json = (try? JSONSerialization.jsonObject(with: body) as? [String: Any]) ?? [:]
            let maxSteps = (json["maxSteps"] as? Int) ?? 22
            let resumeAI = (json["resumeAI"] as? Bool) ?? false
            Task { @MainActor [weak self] in
                guard let self, let model = self.model else {
                    self?.sendResponse(connection, status: "503 Service Unavailable", contentType: "application/json", body: Data("{\"ok\":false}".utf8))
                    return
                }
                model.startReturnToGTA6(maxSteps: maxSteps, resumeAIAfter: resumeAI)
                self.sendResponse(connection, status: "200 OK", contentType: "application/json; charset=utf-8", body: Data("{\"ok\":true,\"mode\":\"return_to_gta6\"}".utf8))
            }
            return
        }

        if method == "POST" && path == "/api/return_to_gta6_stop" {
            Task { @MainActor [weak self] in
                guard let self, let model = self.model else {
                    self?.sendResponse(connection, status: "503 Service Unavailable", contentType: "application/json", body: Data("{\"ok\":false}".utf8))
                    return
                }
                model.stopReturnToGTA6()
                self.sendResponse(connection, status: "200 OK", contentType: "application/json; charset=utf-8", body: Data("{\"ok\":true}".utf8))
            }
            return
        }

        if method == "POST" && path == "/api/map_search_stop" {
            Task { @MainActor [weak self] in
                guard let self, let model = self.model else {
                    self?.sendResponse(connection, status: "503 Service Unavailable", contentType: "application/json", body: Data("{\"ok\":false}".utf8))
                    return
                }
                model.stopVLMMapSearch()
                self.sendResponse(connection, status: "200 OK", contentType: "application/json; charset=utf-8", body: Data("{\"ok\":true}".utf8))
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
                        let dur = json["completionTimeSec"] as? Double
                        let vid = json["proofVideoFilename"] as? String
                        let img = json["annotatedEvidenceFilename"] as? String
                        let lvl = json["curriculumLevel"] as? String
                        model.recordAITuningTrajectory(
                            resultSummary: res,
                            status: st,
                            completionTimeSec: dur,
                            proofVideoFilename: vid,
                            annotatedEvidenceFilename: img,
                            curriculumLevel: lvl
                        )
                    }
                }
                var resp = model.tuningState.toDictionary()
                resp["ok"] = true
                let data = (try? JSONSerialization.data(withJSONObject: resp, options: [])) ?? Data("{\"ok\":true}".utf8)
                self.sendResponse(connection, status: "200 OK", contentType: "application/json; charset=utf-8", body: data)
            }
            return
        }

        if method == "GET" && path == "/api/toggles" {
            Task { @MainActor [weak self] in
                guard let self, let model = self.model else {
                    self?.sendResponse(connection, status: "503 Service Unavailable", contentType: "application/json", body: Data("{}".utf8))
                    return
                }
                let data = (try? JSONSerialization.data(withJSONObject: model.moduleToggles.toDictionary(), options: [.sortedKeys])) ?? Data("{}".utf8)
                self.sendResponse(connection, status: "200 OK", contentType: "application/json; charset=utf-8", body: data)
            }
            return
        }

        if method == "POST" && path == "/api/toggles" {
            let bodyData = body
            Task { @MainActor [weak self] in
                guard let self, let model = self.model else {
                    self?.sendResponse(connection, status: "503 Service Unavailable", contentType: "application/json", body: Data("{}".utf8))
                    return
                }
                if let json = try? JSONSerialization.jsonObject(with: bodyData) as? [String: Any] {
                    if let preset = json["preset"] as? String, !preset.isEmpty {
                        model.applyModuleTogglePreset(preset)
                    }
                    var patch: [String: Bool] = [:]
                    for (k, v) in json {
                        if let b = v as? Bool {
                            patch[k] = b
                        }
                    }
                    if !patch.isEmpty {
                        model.updateModuleToggles(patch)
                    }
                }
                let data = (try? JSONSerialization.data(withJSONObject: model.moduleToggles.toDictionary(), options: [.sortedKeys])) ?? Data("{}".utf8)
                self.sendResponse(connection, status: "200 OK", contentType: "application/json; charset=utf-8", body: data)
            }
            return
        }

        if method == "GET" && path == "/api/status" {
            let nowMono = Date().timeIntervalSinceReferenceDate
            if let cached = statusCacheLock.withLock({ cachedStatusJSON }), (nowMono - cached.ts) < 0.45 {
                sendResponse(connection, status: "200 OK", contentType: "application/json; charset=utf-8", body: cached.data)
                return
            }
            Task { @MainActor [weak self] in
                guard let self, let model = self.model else {
                    self?.sendResponse(connection, status: "503 Service Unavailable", contentType: "application/json", body: Data("{}".utf8))
                    return
                }
                let treePayload = Self.buildTreePayload(model: model)
                let payload: [String: Any] = [
                    "lanURL": self.lanURLString,
                    "webLiveEnabled": model.isWebServerLiveStreaming,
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
                    "faultInjection": model.lastFaultInjectionSummary,
                    "spinScore": model.spinScore,
                    "spinStatus": model.spinStatusText,
                    "spinBreakCount": model.spinBreakCount,
                    "minimapRoadSummary": model.minimapRoadSummary,
                    "minimapStoreCount": model.minimapStoreCount,
                    "compassCardinal": !model.decoder.latestDirectCV().compassCardinal.isEmpty ? model.decoder.latestDirectCV().compassCardinal : model.lastANE.compassCardinal,
                    "compassCardinalX": round((!model.decoder.latestDirectCV().compassCardinal.isEmpty ? model.decoder.latestDirectCV().compassCardinalX : model.lastANE.compassCardinalX) * 1000) / 1000,
                    "compassHeadingDeg": round(model.decoder.latestDirectCV().compassHeadingDeg * 10) / 10,
                    "targetCardinalHeading": model.targetCardinalHeading,
                    "gpsDistanceMeters": model.lastANE.gpsDistanceMeters ?? -1.0,
                    "activeDomain": model.activeLayerADomain.rawValue,
                    "activeAtomicIntent": model.activeAtomicIntent.rawValue,
                    "invariantOverrideReason": model.invariantOverrideReason,
                    "triggerGateProfile": model.activeTriggerGateProfile.rawValue,
                    "wantedStarState": model.hudPerception.starState.rawValue,
                    "heatFlags": model.hudPerception.heat.activeSummaryZh,
                    "inMinimapRedZone": model.hudPerception.inMinimapRedZone,
                    "v2GoalMode": model.v2GoalMode,
                    "intentTraceLogPath": model.intentTracer.currentLogPath,
                    "recentIntentEvents": model.intentTracer.recentEvents(limit: 30, onlyTransitions: false).map { $0.toDictionary() },
                    "actionChain": model.currentActionChainSnapshot.toDictionary(),
                    "mapCatalogCount": model.menuShopCatalog.totalShopEntries,
                    "mapCatalogCategories": model.menuShopCatalog.categories.count,
                    "cash": [
                        "startUSD": model.cashStartUSD,
                        "currentUSD": model.cashCurrentUSD,
                        "earnedUSD": model.cashEarnedUSD,
                        "targetUSD": model.cashTargetDeltaUSD,
                        "reached": model.cashGoalReached
                    ],
                    "robberyVLM": [
                        "location": model.vlmRobberyLocation,
                        "action": model.vlmRobberyAction,
                        "button": model.vlmRobberyButton,
                        "steerX": model.vlmRobberySteerX,
                        "reason": model.vlmRobberyReasonZh,
                        "gpsWaypointX": model.lastANE.gpsWaypointX ?? -1.0
                    ],
                    "sessionGuardian": [
                        "isRunning": model.isReturningToGTA6,
                        "domain": model.guardianScreenDomain,
                        "lastAction": model.guardianLastAction,
                        "reason": model.guardianReasonZh,
                        "stepCount": model.guardianStepCount,
                        "succeeded": model.guardianSucceeded,
                        "steps": model.guardianSteps.suffix(12).map { s in
                            [
                                "id": s.id,
                                "t": s.tSec,
                                "domain": s.domain,
                                "vlmScreen": s.vlmScreen,
                                "action": s.action,
                                "reason": s.reasonZh,
                                "ms": s.latencyMs
                            ]
                        }
                    ],
                    "mapSearch": [
                        "isRunning": model.mapSearchState.isRunning,
                        "mode": model.mapSearchState.mode,
                        "targetQuery": model.mapSearchState.targetQuery,
                        "resolvedLabel": model.mapSearchState.resolvedLabel,
                        "phase": model.mapSearchState.phase,
                        "phaseZh": model.mapSearchState.phaseZh,
                        "stepCount": model.mapSearchState.stepCount,
                        "maxSteps": model.mapSearchState.maxSteps,
                        "lastVLMObservation": model.mapSearchState.lastVLMObservation,
                        "lastAction": model.mapSearchState.lastAction,
                        "resultSummary": model.mapSearchState.resultSummary,
                        "waypointConfirmed": model.mapSearchState.waypointConfirmed,
                        "steps": model.mapSearchState.steps.suffix(12).map { s -> [String: Any] in
                            ["id": s.id, "t": s.elapsedSec, "phase": s.phase, "cat": s.categoryTitle, "hl": s.highlightedItem, "act": s.action, "reason": s.reasonZh, "ms": Int(s.latencyMs)]
                        }
                    ],
                    "depthOpenL": round(model.lastANE.depthLeftOpen * 1000) / 1000,
                    "depthOpenC": round(model.lastANE.depthCenterOpen * 1000) / 1000,
                    "depthOpenR": round(model.lastANE.depthRightOpen * 1000) / 1000,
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
                    "moduleToggles": model.moduleToggles.toDictionary(),
                    "pureCloudMode": (model.aiExecutionProfile == .cloudJevAndFlash),
                    "cloudActionChunk": model.latestCloudActionChunk?.toDictionary() ?? [:],
                    "cloudActionLatencyMs": model.cloudActionLatencyMs,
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
                    "blockStats": model.computeProfiler.blockStatsDictionary(),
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
                self.statusCacheLock.withLock {
                    self.cachedStatusJSON = (data, Date().timeIntervalSinceReferenceDate)
                }
                self.sendResponse(connection, status: "200 OK", contentType: "application/json; charset=utf-8", body: data)
            }
            return
        }

        if method == "POST" && path == "/api/fault_inject" {
            let json = (try? JSONSerialization.jsonObject(with: body) as? [String: Any]) ?? [:]
            let fault = (json["fault"] as? String) ?? ""
            Task { @MainActor [weak self] in
                guard let self, let model = self.model else {
                    self?.sendResponse(connection, status: "503 Service Unavailable", contentType: "application/json", body: Data("{\"ok\":false}".utf8))
                    return
                }
                let resultMsg = model.injectFault(fault)
                let resp: [String: Any] = [
                    "ok": !resultMsg.hasPrefix("unknown_fault"),
                    "fault": fault,
                    "detail": resultMsg,
                    "qteActive": model.isQTEActive,
                    "qteType": model.activeQTEType,
                    "committedFSM": model.committedMacroState.fsm,
                ]
                let data = (try? JSONSerialization.data(withJSONObject: resp, options: [])) ?? Data("{\"ok\":true}".utf8)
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
                case "set_heading_target":
                    let h = ((json["heading"] as? String) ?? "").trimmingCharacters(in: .whitespacesAndNewlines).uppercased()
                    model.targetCardinalHeading = ["N", "E", "S", "W"].contains(h) ? h : ""
                case "set_v2_goal":
                    let rawGoal = (json["goal"] as? String) ?? (json["goalId"] as? String) ?? "explore"
                    let gm = rawGoal.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
                    let resolvedGoal = ["explore", "rob_store", "sell_car", "evade_heat", "shop_disguise"].contains(gm) ? gm : "explore"
                    model.resetActionIntentChainForNewRun(newGoalMode: resolvedGoal)
                case "reset_cash_goal":
                    let targetUSD = (json["targetUSD"] as? Int) ?? 1000
                    model.resetCashGoal(targetUSD: targetUSD)
                case "set_far_waypoint":
                    model.triggerFarCruiseWaypoint()
                case "set_police_escape_waypoint":
                    model.triggerPoliceEscapeWaypoint()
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
                case "stick":
                    let which = (json["stick"] as? String) ?? "left"
                    let sx = (json["x"] as? Double) ?? 0.0
                    let sy = (json["y"] as? Double) ?? 0.0
                    let active = (json["active"] as? Bool) ?? false
                    if which == "right" {
                        model.setManualRightStick(x: sx, y: sy, active: active)
                    } else {
                        model.setManualLeftStick(x: sx, y: sy, active: active)
                    }
                case "release_all":
                    model.releaseAllManualControls()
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

    private func startH264Stream(connection: NWConnection, decoder: H264HardwareDecoder) {
        final class StreamGate: @unchecked Sendable {
            let lock = NSLock()
            var closed = false
            var sending = true
            var waitingForKey = false
            var queue: [(Data, Bool)] = []
            var subID: UUID?
        }
        let gate = StreamGate()

        func drainNext() {
            let nextPacket: Data? = gate.lock.withLock {
                if gate.closed || gate.sending || gate.queue.isEmpty { return nil }
                let (au, isKey) = gate.queue.removeFirst()
                gate.sending = true
                var frame = Data(capacity: 5 + au.count)
                frame.append(isKey ? 1 : 0)
                var lenBE = UInt32(au.count).bigEndian
                withUnsafeBytes(of: &lenBE) { frame.append(contentsOf: $0) }
                frame.append(au)
                return frame
            }
            guard let packet = nextPacket else { return }
            connection.send(content: packet, completion: .contentProcessed { err in
                let subToRemove: UUID? = gate.lock.withLock {
                    gate.sending = false
                    if err != nil && !gate.closed {
                        gate.closed = true
                        gate.queue.removeAll()
                        return gate.subID
                    }
                    return nil
                }
                if let sid = subToRemove {
                    decoder.unsubscribeH264(sid)
                    connection.cancel()
                    return
                }
                drainNext()
            })
        }

        let enqueueFrame: @Sendable (Data, Bool) -> Void = { au, isKey in
            let shouldDrain: Bool = gate.lock.withLock {
                if gate.closed { return false }
                if gate.waitingForKey {
                    if !isKey { return false }
                    gate.waitingForKey = false
                }
                if gate.queue.count >= 24 {
                    if isKey {
                        gate.queue.removeAll()
                    } else {
                        gate.waitingForKey = true
                        return false
                    }
                }
                gate.queue.append((au, isKey))
                return !gate.sending
            }
            if shouldDrain { drainNext() }
        }

        connection.stateUpdateHandler = { state in
            switch state {
            case .cancelled, .failed:
                let sid: UUID? = gate.lock.withLock {
                    guard !gate.closed else { return nil }
                    gate.closed = true
                    gate.queue.removeAll()
                    return gate.subID
                }
                if let sid { decoder.unsubscribeH264(sid) }
            default:
                break
            }
        }

        let sub = decoder.subscribeH264 { au, isKey in
            enqueueFrame(au, isKey)
        }
        gate.lock.withLock {
            gate.subID = sub.id
            // Prepend cached GOP so VideoDecoder renders frame 1 in <50ms!
            gate.queue = sub.gop + gate.queue
        }

        let header = "HTTP/1.1 200 OK\r\nContent-Type: multipart/x-mixed-replace; boundary=h264\r\nX-H264-Codec: \(sub.codecHex)\r\nCache-Control: no-store, no-cache, no-transform, must-revalidate, max-age=0\r\nPragma: no-cache\r\nX-Accel-Buffering: no\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Expose-Headers: X-H264-Codec\r\nConnection: close\r\n\r\n"
        connection.send(content: Data(header.utf8), completion: .contentProcessed { err in
            if err != nil {
                gate.lock.withLock {
                    gate.closed = true
                    gate.queue.removeAll()
                }
                decoder.unsubscribeH264(sub.id)
                connection.cancel()
                return
            }
            gate.lock.withLock { gate.sending = false }
            drainNext()
        })
    }

    private func pumpMJPEGFrame(connection: NWConnection, lastImageID: ObjectIdentifier?) {
        Task { @MainActor [weak self] in
            guard let self, let model = self.model, model.isWebServerLiveStreaming else {
                connection.cancel()
                return
            }
            model.decoder.touchWebFrameLease(seconds: 5.0)
            guard connection.state == .ready else {
                connection.cancel()
                return
            }
            guard let cg = model.decoder.latestCGImage() else {
                DispatchQueue.global(qos: .userInitiated).asyncAfter(deadline: .now() + 0.033) { [weak self] in
                    self?.pumpMJPEGFrame(connection: connection, lastImageID: lastImageID)
                }
                return
            }
            let imgID = ObjectIdentifier(cg)
            if imgID == lastImageID {
                DispatchQueue.global(qos: .userInitiated).asyncAfter(deadline: .now() + 0.016) { [weak self] in
                    self?.pumpMJPEGFrame(connection: connection, lastImageID: lastImageID)
                }
                return
            }
            let cachedData: Data? = self.cacheLock.withLock {
                (self.cachedFrameJPEG?.imageID == imgID) ? self.cachedFrameJPEG?.data : nil
            }
            DispatchQueue.global(qos: .userInitiated).async { [weak self] in
                guard let self else { return }
                let jpegData: Data?
                if let cachedData {
                    jpegData = cachedData
                } else if let encoded = try? FrameCapturer.encodeJPEG(image: cg, maxDimension: 426, quality: 0.42) {
                    self.cacheLock.withLock {
                        self.cachedFrameJPEG = (encoded, Date().timeIntervalSinceReferenceDate, imgID)
                    }
                    jpegData = encoded
                } else {
                    jpegData = nil
                }
                guard let jpeg = jpegData else {
                    DispatchQueue.global(qos: .userInitiated).asyncAfter(deadline: .now() + 0.033) { [weak self] in
                        self?.pumpMJPEGFrame(connection: connection, lastImageID: lastImageID)
                    }
                    return
                }
                var part = Data("--frame\r\nContent-Type: image/jpeg\r\nContent-Length: \(jpeg.count)\r\n\r\n".utf8)
                part.append(jpeg)
                part.append(Data("\r\n".utf8))
                connection.send(content: part, completion: .contentProcessed { [weak self] err in
                    guard err == nil else {
                        connection.cancel()
                        return
                    }
                    DispatchQueue.global(qos: .userInitiated).asyncAfter(deadline: .now() + 0.055) { [weak self] in
                        self?.pumpMJPEGFrame(connection: connection, lastImageID: imgID)
                    }
                })
            }
        }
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
        s1["healthBars"] = model.hudHealthBars
        s1["healthMaxBars"] = model.hudHealthMaxBars
        s1["healthBarsFloat"] = model.hudHealthBarsFloat >= 0 ? (model.hudHealthBarsFloat * 100).rounded() / 100 : -1
        s1["healthCritical"] = model.hudHealthCritical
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
        s1["hudEnabled"] = model.moduleToggles.enableOCRHudCV
        s1["hudActive"] = model.isConnected && model.streamFPS > 0 && model.moduleToggles.enableOCRHudCV && (model.isAIRunning || model.isRecordingEpisode || model.isShadowPredictionEnabled)
        s1["hudPromptBtn"] = model.screenHUDState.centerPromptButton
        s1["hudPromptText"] = model.screenHUDState.centerPromptText
        s1["audioActive"] = model.isConnected && model.isAudioEnabled && model.moduleToggles.enableAcousticClassifier && (model.acousticAlert.gunshotDetected || model.acousticAlert.sirenDetected || model.acousticAlert.voiceDetected)
        let camAlign = model.lastANE.cameraAlignment
        s1["cameraAlignment"] = (camAlign.cameraAlignment * 1000).rounded() / 1000
        s1["foeX"] = (camAlign.foeX * 1000).rounded() / 1000
        s1["flowTTC"] = camAlign.flowTTCSeconds.map { ($0 * 100).rounded() / 100 } ?? NSNull()
        s1["depthTrust"] = (camAlign.depthTrust * 1000).rounded() / 1000
        s1["trackedCount"] = model.lastANE.trackedObjects.count
        let trav = model.lastANE.traversability
        s1["traversability"] = [
            "action": trav.action.rawValue,
            "reasonZh": trav.reasonZh,
            "stairsScore": (trav.stairsScore * 1000).rounded() / 1000,
            "vaultScore": (trav.vaultScore * 1000).rounded() / 1000,
            "wallBlockScore": (trav.wallBlockScore * 1000).rounded() / 1000
        ] as [String: Any]

        var s2: [String: Any] = [:]
        s2["localVLMActive"] = model.shouldRunLocalMetaVLM && model.moduleToggles.enableLocalS2VLM && !model.localMetaObservation.isEmpty
        s2["localVLMStatus"] = model.localMetaVLMStatus
        s2["localVLMMs"] = model.localMetaLatencyMs
        s2["localVLMObs"] = model.localMetaObservation
        s2["localVLMSceneState"] = model.localMetaSceneState
        s2["localVLMCenterPrompt"] = model.localMetaCenterPrompt
        s2["localVLMInput"] = model.lastLocalMetaInputSummary
        s2["latestTransition"] = model.latestTransitionSummary
        s2["s0BodySummary"] = model.s0BodySummaryText
        s2["committedFSM"] = model.committedMacroState.fsm
        s2["committedMicroGoal"] = model.committedMacroState.microGoalLabelZh
        s2["committedSource"] = model.committedMacroState.source
        s2["decisionTreeEnabled"] = model.moduleToggles.enableDecisionTreeUI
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
        s5["r2GateEnabled"] = model.moduleToggles.enableVehicleSafetyGate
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
            --bg:#080c14; --surface:#0f1624; --card:#131c2e; --border:#23314c;
            --cyan:#22d3ee; --blue:#3b82f6; --green:#22c55e; --mint:#2dd4bf;
            --red:#ef4444; --orange:#f97316; --yellow:#facc15; --purple:#a855f7;
            --text:#f1f5f9; --muted:#94a3b8;
          }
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
          .video-grid { display:grid; grid-template-columns:minmax(0,1fr); gap:10px; }
          .video-box { width:100%; aspect-ratio:16/9; max-height:46vh; background:#02040a; border-radius:10px; overflow:hidden; display:flex; align-items:center; justify-content:center; border:1px solid #1e293b; }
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

          /* Proof Video Player & 3-Way Verification Evidence */
          .proof-video {
            width:100%; max-height:260px; border-radius:9px; background:#000;
            border:1px solid #2e4060; margin-top:6px; display:block;
          }
          .evidence-img {
            width:100%; max-height:280px; object-fit:contain; border-radius:9px; background:#050811;
            border:1px solid rgba(250,204,21,.45); margin-top:5px; display:block; cursor:pointer;
          }
          .ev-badges {
            display:flex; flex-direction:column; gap:4px; margin-top:6px;
          }
          .ev-badge {
            font-family:ui-monospace,SFMono-Regular,Menlo,monospace; font-size:10.5px; font-weight:700;
            padding:3px 7px; border-radius:6px; line-height:1.35; word-break:break-word;
          }
          .ev-badge.yolo { background:rgba(34,211,238,.14); color:#67e8f9; border:1px solid rgba(34,211,238,.28); }
          .ev-badge.flow { background:rgba(59,130,246,.16); color:#93c5fd; border:1px solid rgba(59,130,246,.30); }
          .ev-badge.vlm  { background:rgba(168,85,247,.16); color:#d8b4fe; border:1px solid rgba(168,85,247,.30); }
          /* Module & Decision-Node Toggles */
          .mtog-card {
            background:#0a101d; border:1px solid #22304a; border-radius:11px;
            padding:10px; margin-bottom:12px; max-width:100%; overflow:hidden;
          }
          .mtog-group-title {
            font-size:11px; font-weight:800; color:#94a3b8; margin:8px 0 5px 0;
          }
          .mtog-grid {
            display:grid; grid-template-columns:repeat(auto-fill, minmax(136px, 1fr));
            gap:6px; width:100%; min-width:0;
          }
          .mtog-pill {
            display:flex; align-items:center; justify-content:space-between; gap:6px;
            padding:6px 8px; border-radius:8px; font-size:11px; font-weight:700;
            cursor:pointer; border:1px solid #263550; background:#0f172a; color:#94a3b8;
            min-width:0; width:100%; text-align:left;
          }
          .mtog-pill.on {
            background:rgba(34,197,94,.14); border-color:rgba(34,197,94,.45); color:#e2e8f0;
          }
          .mtog-pill .dot {
            flex-shrink:0; font-family:ui-monospace,SFMono-Regular,Menlo,monospace; font-size:10px;
            padding:1px 5px; border-radius:999px; background:rgba(148,163,184,.16); color:#94a3b8;
          }
          .mtog-pill.on .dot { background:rgba(34,197,94,.24); color:#4ade80; }
          .mtog-lbl { overflow:hidden; text-overflow:ellipsis; white-space:nowrap; min-width:0; }

          /* Mobile sticky mini-video bar (hidden on desktop) */
          .mobile-video-dock { display:none; }
          .mobile-tabs { display:none; }

          /* 4-Layer Vertical Top→Bottom Decision Tree */
          .tree-toolbar { display:flex; flex-wrap:wrap; align-items:center; gap:6px; max-width:100%; margin-bottom:8px; }
          .tree-route-bar {
            display:flex; flex-wrap:wrap; align-items:center; gap:5px;
            background:#0b1220; border:1px solid #1e2d48; border-radius:10px;
            padding:6px 10px; margin-bottom:8px; font-size:11px; min-height:32px;
          }
          .route-chip {
            display:inline-flex; align-items:center; gap:4px;
            padding:2px 7px; border-radius:999px; cursor:pointer;
            background:rgba(30,41,59,.9); border:1px solid var(--rtint, var(--cyan));
            color:#f1f5f9; font-weight:700; font-size:10.5px; transition:transform .1s, background .15s;
          }
          .route-chip:hover { transform:translateY(-1px); background:rgba(51,65,85,.95); }
          .route-chip .rc-code {
            font-family:ui-monospace,SFMono-Regular,Menlo,monospace; font-size:9.5px;
            padding:0.5px 4px; border-radius:4px; background:var(--rtint, var(--cyan)); color:#06101c; font-weight:900;
          }
          .route-sep { color:#475569; font-weight:900; font-size:11px; }

          .tree-viewport {
            width:100%; max-width:100%; overflow:visible; position:relative;
            background:#080d18 radial-gradient(rgba(255,255,255,0.05) 1px, transparent 1px);
            background-size:20px 20px; border:1px solid #1d2b44; border-radius:14px;
            padding:14px 12px 16px;
          }
          #treeWireSvg {
            position:absolute; inset:0; width:100%; height:100%;
            pointer-events:none; z-index:1; overflow:visible;
          }
          @keyframes vflow {
            from { stroke-dashoffset:24; }
            to { stroke-dashoffset:0; }
          }
          .wire-path {
            fill:none; stroke-linecap:round; transition:opacity .2s, stroke-width .2s;
          }
          .wire-path.active {
            stroke-dasharray:6 6; animation:vflow 0.85s linear infinite;
          }
          .wire-path.feedback {
            stroke-dasharray:4 4; animation:vflow 1.4s linear infinite;
          }
          .tree-flow {
            position:relative; z-index:2;
            display:flex; flex-direction:column; gap:0; width:100%;
          }
          .stage-band {
            background:rgba(12,19,34,0.82);
            border:1px solid rgba(51,65,85,0.52);
            border-left:3.5px solid var(--stint, var(--cyan));
            border-radius:12px;
            padding:10px 11px 12px;
            position:relative;
            display:flex; flex-direction:column; gap:9px;
            min-width:0; width:100%;
          }
          .stage-band.decoupled {
            border-style:dashed;
            border-left-style:solid;
            border-color:rgba(192,132,252,.42);
            border-left-color:var(--stint, var(--purple));
          }
          .stage-head {
            display:flex; align-items:center; gap:7px; min-width:0;
            padding-bottom:6px; border-bottom:1px solid rgba(51,65,85,.42);
          }
          .stage-idx {
            font-size:10.5px; font-weight:900; padding:2px 6px; border-radius:6px;
            font-family:ui-monospace,monospace; color:#090d14; flex-shrink:0;
          }
          .stage-name { font-size:12.5px; font-weight:800; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
          .stage-count {
            font-size:10px; font-weight:800; padding:1.5px 6px; border-radius:999px;
            font-family:ui-monospace,monospace; background:#1b263b; color:#94a3b8; flex-shrink:0;
          }
          .stage-count.has-active { background:rgba(34,211,238,.16); color:var(--stint, var(--cyan)); }
          .stage-sub { font-size:10.5px; color:var(--muted); margin-left:auto; white-space:nowrap; flex-shrink:0; max-width:44%; overflow:hidden; text-overflow:ellipsis; }

          .stage-connector {
            height:32px; display:flex; align-items:center; justify-content:center;
            position:relative; z-index:2; pointer-events:none;
          }
          .stage-conn-pill {
            display:inline-flex; align-items:center; gap:5px;
            padding:2px 10px; border-radius:999px;
            background:rgba(11,18,32,0.92); border:1px solid rgba(51,65,85,0.65);
            font-size:10.5px; font-weight:700; color:#94a3b8;
            box-shadow:0 2px 8px rgba(0,0,0,.35);
          }
          .stage-conn-pill.active {
            border-color:var(--ctint, var(--cyan)); color:#e2e8f0;
          }
          .stage-conn-pill.decoupled {
            border-style:dashed; border-color:rgba(192,132,252,.55); color:#d8b4fe;
          }

          .stage-nodes-grid {
            display:grid;
            grid-template-columns:repeat(auto-fit, minmax(195px, 1fr));
            gap:10px;
            width:100%;
          }
          .node {
            position:relative;
            background:#101829;
            border:1px solid #22304a;
            border-radius:10px;
            padding:9px 10px;
            cursor:pointer;
            transition:border-color .18s, box-shadow .18s, opacity .18s, transform .12s;
            opacity:0.48;
            min-width:0;
            max-width:100%;
            overflow:visible;
          }
          .node.stage-hub {
            grid-column:1 / -1;
            margin-bottom:10px;
            background:linear-gradient(90deg, rgba(96,165,250,0.09), rgba(16,24,41,0.96));
          }
          .node:hover { opacity:0.96; border-color:#475569; transform:translateY(-1px); }
          .node.active {
            opacity:1;
            background:linear-gradient(180deg, rgba(255,255,255,0.04), rgba(16,24,41,0.98));
            border-color:var(--ntint, var(--cyan));
            box-shadow:0 0 0 1px var(--ntint, var(--cyan)) inset, 0 0 14px -4px var(--ntint, var(--cyan));
          }
          .node.selected {
            outline:2px solid #fff;
            outline-offset:1px;
            opacity:1;
          }
          .node-port {
            position:absolute; left:50%; transform:translateX(-50%);
            width:7px; height:7px; border-radius:999px;
            background:#1e293b; border:1.5px solid #475569; z-index:3; pointer-events:none;
          }
          .node-port.in { top:-4px; }
          .node-port.out { bottom:-4px; }
          .node.active .node-port {
            background:var(--ntint, var(--cyan)); border-color:#080d18;
            box-shadow:0 0 6px var(--ntint, var(--cyan));
          }
          .node-top { display:flex; align-items:center; justify-content:space-between; gap:5px; margin-bottom:4px; min-width:0; }
          .node-title { font-size:12px; font-weight:800; display:flex; align-items:center; gap:5px; min-width:0; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }
          .node-code {
            font-family:ui-monospace,SFMono-Regular,Menlo,monospace;
            font-size:9.5px; font-weight:900; padding:1px 4.5px; border-radius:4px;
            background:#1e293b; color:#94a3b8; flex-shrink:0; letter-spacing:.2px;
          }
          .node.active .node-code { background:rgba(255,255,255,0.12); color:var(--ntint, var(--cyan)); }
          .node-badge {
            font-size:10px; font-weight:800; padding:1.5px 6px; border-radius:999px;
            background:#1e293b; color:#cbd5e1; font-family:ui-monospace,monospace;
            white-space:nowrap; flex-shrink:0; max-width:44%; overflow:hidden; text-overflow:ellipsis;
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
          .node-foot {
            display:flex; align-items:center; justify-content:space-between; gap:6px; margin-top:5px;
          }
          .node-stat {
            display:inline-flex; align-items:center; gap:4px;
            padding:1.5px 6px; border-radius:5px;
            font-family:ui-monospace,SFMono-Regular,Menlo,monospace;
            font-size:10px; font-weight:700;
            color:#94a3b8; background:rgba(15,23,42,.72);
            border:1px solid rgba(148,163,184,.2);
            max-width:100%; overflow:hidden; text-overflow:ellipsis; white-space:nowrap;
          }
          .node.active .node-stat {
            color:#e2e8f0; border-color:rgba(56,189,248,.35); background:rgba(15,23,42,.92);
          }
          .node-next-cnt {
            font-size:9.5px; font-family:ui-monospace,monospace; color:#64748b; flex-shrink:0;
          }
          .node.active .node-next-cnt { color:#94a3b8; }
          .node-bar { height:4px; background:#1e293b; border-radius:99px; overflow:hidden; margin-top:5px; }
          .node-bar > i { display:block; height:100%; background:var(--ntint, var(--purple)); border-radius:99px; }

          /* Compact Vertical Mode */
          .tree-viewport.compact { padding:10px 9px 12px; }
          .tree-viewport.compact .stage-band { padding:7px 9px 9px; gap:6px; }
          .tree-viewport.compact .stage-connector { height:22px; }
          .tree-viewport.compact .stage-nodes-grid { gap:7px; }
          .tree-viewport.compact .node { padding:6px 8px; }
          .tree-viewport.compact .node.stage-hub { margin-bottom:6px; }
          .tree-viewport.compact .node-l2 { display:none; }
          .tree-viewport.compact .node-l1 { -webkit-line-clamp:1; font-size:11px; }
          .tree-viewport.compact .node-foot { margin-top:3px; }

          /* Inline expandable 3-box details inside tapped node (Mobile) */
          .node-inline-io {
            margin-top:8px; padding-top:8px; border-top:1px dashed #2e4060;
            display:grid; grid-template-columns:1fr; gap:6px;
          }
          .io-mini {
            background:#0a101d; border:1px solid #22304a; border-radius:8px;
            padding:6px 8px; font-size:11px; line-height:1.45;
            max-height:96px; overflow-y:auto;
            word-break:break-word; overflow-wrap:anywhere;
          }
          .io-mini b { display:block; font-size:10px; color:var(--cyan); margin-bottom:2px; }

          /* Desktop Fixed-Height 3-Box Inspector Drawer (Zero Layout Jitter) */
          .inspector {
            margin-top:10px; background:#0b1220; border:1px solid var(--cyan);
            border-radius:12px; padding:10px 12px; display:none;
          }
          .inspector.open { display:block; }
          .insp-head { display:flex; align-items:center; justify-content:space-between; margin-bottom:8px; gap:8px; }
          .insp-grid { display:grid; grid-template-columns:repeat(3, minmax(0,1fr)); gap:10px; }
          .insp-box {
            background:#111a2d; border:1px solid #22304a; border-radius:9px; padding:8px 10px;
            height:122px; display:flex; flex-direction:column; overflow:hidden;
          }
          .insp-label { font-size:10.5px; font-weight:800; color:var(--cyan); margin-bottom:4px; text-transform:uppercase; letter-spacing:.4px; flex-shrink:0; }
          .insp-scroll {
            flex:1; min-height:0; overflow-y:auto; font-size:11.5px; line-height:1.48;
            word-break:break-word; overflow-wrap:anywhere;
          }
          .next-pill {
            display:inline-flex; align-items:center; gap:5px; margin:2px 4px 3px 0;
            padding:3px 7px; border-radius:7px; border:1px solid #2e4060;
            background:#0a1222; color:#cbd5e1; font-size:10.5px; font-weight:700;
            cursor:pointer; text-align:left; max-width:100%;
          }
          .next-pill.active { border-color:var(--ntint, var(--cyan)); background:rgba(34,211,238,.12); color:#f8fafc; }
          .next-pill:hover { border-color:#fff; }
          .next-pill .np-code {
            font-family:ui-monospace,monospace; font-size:9.5px; font-weight:900;
            padding:1px 4px; border-radius:4px; background:#1e293b; color:var(--ntint, var(--cyan));
          }

          /* Lower 2-column desktop panels */
          .lower-grid { display:grid; grid-template-columns:minmax(0,1fr) minmax(0,1fr); gap:10px; }
          .row { display:flex; gap:8px; flex-wrap:wrap; align-items:center; }
          input { background:#0a111f; color:#fff; border:1px solid var(--border); border-radius:9px; padding:8px 10px; font-size:13px; flex:1; min-width:120px; max-width:100%; }
          /* Goal -> Intent Action Chain & Pipeline Progress Card */
          .ac-card {
            background:linear-gradient(180deg, rgba(16,25,44,.96), rgba(10,16,30,.98));
            border:1px solid rgba(34,211,238,.36); border-radius:13px;
            padding:10px 12px; margin-bottom:10px; width:100%; max-width:100%;
          }
          .ac-head { display:flex; flex-wrap:wrap; align-items:center; gap:7px; margin-bottom:7px; }
          .ac-mode {
            font-size:11px; font-weight:900; padding:2.5px 8px; border-radius:999px;
            background:rgba(34,211,238,.18); border:1px solid rgba(34,211,238,.5); color:#67e8f9;
          }
          .ac-goal { font-size:12px; font-weight:800; color:#f8fafc; min-width:0; word-break:break-word; }
          .ac-steps {
            display:flex; flex-wrap:wrap; align-items:center; gap:5px;
            padding:6px 8px; border-radius:10px; background:#080e1b; border:1px solid #1e2d48;
            margin-bottom:7px;
          }
          .ac-step {
            display:inline-flex; flex-direction:column; gap:1px;
            padding:5px 8px; border-radius:8px; border:1px solid #24344f;
            background:#0f172a; min-width:96px; max-width:185px;
          }
          .ac-step.done { border-color:rgba(34,211,238,.42); background:rgba(34,211,238,.10); }
          .ac-step.active {
            border-color:#22c55e; background:rgba(34,197,94,.18);
            box-shadow:0 0 0 1px rgba(34,197,94,.45) inset, 0 0 12px -4px #22c55e;
          }
          .ac-step.preempted {
            border-color:#f97316; background:rgba(249,115,22,.20);
            box-shadow:0 0 0 1px rgba(249,115,22,.5) inset, 0 0 12px -4px #f97316;
          }
          .ac-step-top { display:flex; align-items:center; justify-content:space-between; gap:5px; font-size:11px; font-weight:800; color:#f1f5f9; }
          .ac-step.pending .ac-step-top { color:#94a3b8; }
          .ac-step-type { font-size:9px; font-family:ui-monospace,monospace; color:#94a3b8; }
          .ac-step-det { font-size:10px; color:#cbd5e1; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
          .ac-step.active .ac-step-det { color:#fde047; font-weight:700; }
          .ac-step.preempted .ac-step-det { color:#fed7aa; font-weight:700; }
          .ac-arrow { color:#475569; font-weight:900; font-size:12px; }
          .ac-pipe {
            display:grid; grid-template-columns:repeat(auto-fit, minmax(135px, 1fr)); gap:6px;
            margin-bottom:7px;
          }
          .ac-stage {
            display:flex; flex-direction:column; gap:2px; padding:5px 8px;
            border-radius:8px; background:#0b1324; border:1px solid #1e2d48; min-width:0;
          }
          .ac-stage.on { border-color:var(--stcol, var(--cyan)); background:rgba(15,23,42,.95); }
          .ac-st-top { display:flex; align-items:center; gap:5px; font-size:10px; font-weight:800; color:#94a3b8; }
          .ac-stage.on .ac-st-top { color:var(--stcol, var(--cyan)); }
          .ac-dot { width:6px; height:6px; border-radius:999px; background:#475569; flex-shrink:0; }
          .ac-stage.on .ac-dot { background:var(--stcol, var(--cyan)); box-shadow:0 0 6px var(--stcol, var(--cyan)); }
          .ac-st-val { font-size:10.5px; font-family:ui-monospace,monospace; color:#e2e8f0; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
          .ac-flash {
            display:flex; flex-wrap:wrap; align-items:center; gap:6px;
            padding:6px 9px; border-radius:8px; background:rgba(249,115,22,.11);
            border:1px solid rgba(249,115,22,.42); font-size:11px; line-height:1.4;
            transition:background .25s;
          }
          .ac-flash.pulse { background:rgba(249,115,22,.28); }

          /* Full Authentic DualSense Remote Controller */
          .pad-lock-bar { display:flex; align-items:center; justify-content:space-between; gap:8px; margin-top:8px; padding:7px 9px; border-radius:9px; background:#0d1525; border:1px solid #22304a; }
          .ds-pad {
            margin-top:10px; background:linear-gradient(180deg, #121b2e, #0b1220);
            border:1px solid #263756; border-radius:16px; padding:12px;
            display:flex; flex-direction:column; gap:10px; transition:opacity .18s;
            user-select:none; -webkit-user-select:none;
          }
          .ds-pad.locked { opacity:0.38; pointer-events:none; }
          .ds-shoulders {
            display:grid; grid-template-columns:1fr 1fr 1.6fr 1fr 1fr; gap:6px; align-items:stretch;
          }
          .ds-btn {
            display:flex; align-items:center; justify-content:center; flex-direction:column; gap:1px;
            padding:10px 6px; font-size:12.5px; font-weight:800; color:#e2e8f0;
            background:#1a253b; border:1px solid #32466a; border-radius:10px;
            touch-action:none; cursor:pointer; transition:transform .08s, background .1s, border-color .1s, box-shadow .1s;
          }
          .ds-btn small { font-size:9px; font-weight:700; color:#94a3b8; }
          .ds-btn.trig { border-radius:12px 12px 6px 6px; background:#1e293b; }
          .ds-btn.touchpad {
            background:linear-gradient(180deg, #1b2842, #121c30);
            border:1.5px solid #3b527a; border-radius:10px; font-size:11px; letter-spacing:.5px;
          }
          .ds-btn.holding, .ds-btn.live-on {
            background:#2563eb; border-color:var(--cyan); color:#fff;
            box-shadow:0 0 10px rgba(34,211,238,.55); transform:scale(0.95);
          }
          .ds-btn.live-on:not(.holding) {
            background:rgba(34,197,94,.28); border-color:#4ade80; box-shadow:0 0 8px rgba(74,222,128,.45);
          }
          .ds-main {
            display:grid; grid-template-columns:minmax(0,1fr) minmax(110px,0.72fr) minmax(0,1fr);
            gap:10px; align-items:center;
          }
          .ds-dpad {
            display:grid; grid-template-columns:repeat(3, 1fr); grid-template-rows:repeat(3, 42px);
            gap:4px; max-width:168px; width:100%; margin:0 auto;
          }
          .ds-dpad .ds-btn { padding:0; font-size:15px; border-radius:8px; }
          .ds-dpad-mid {
            background:#0f172a; border:1px solid #1e2d48; border-radius:8px;
            display:flex; align-items:center; justify-content:center; font-size:9px; color:#475569; font-weight:800;
          }
          .ds-face {
            display:grid; grid-template-columns:repeat(3, 1fr); grid-template-rows:repeat(3, 42px);
            gap:4px; max-width:168px; width:100%; margin:0 auto;
          }
          .ds-face .ds-btn { padding:0; font-size:17px; border-radius:999px; }
          .ds-center-col {
            display:flex; flex-direction:column; gap:6px; align-items:stretch;
          }
          .ds-sys-row { display:grid; grid-template-columns:1fr 1fr; gap:6px; }
          .ds-btn.ps-home {
            border-radius:999px; padding:8px 10px; font-size:12px;
            background:#17223a; border-color:#60a5fa; color:#93c5fd;
          }
          .ds-sticks {
            display:grid; grid-template-columns:1fr 1fr; gap:12px; padding-top:4px;
            border-top:1px dashed #243554;
          }
          .ds-stick-wrap {
            display:flex; flex-direction:column; align-items:center; gap:6px;
          }
          .ds-stick-zone {
            width:116px; height:116px; border-radius:999px; position:relative;
            background:radial-gradient(circle, #17233b 0%, #0b1220 75%);
            border:2px solid #32466a; touch-action:none; cursor:grab;
            box-shadow:inset 0 0 18px rgba(0,0,0,.6);
          }
          .ds-stick-zone.active { border-color:var(--cyan); box-shadow:0 0 12px rgba(34,211,238,.35), inset 0 0 18px rgba(0,0,0,.6); }
          .ds-stick-cross-h, .ds-stick-cross-v { position:absolute; background:rgba(148,163,184,.16); pointer-events:none; }
          .ds-stick-cross-h { left:10px; right:10px; top:50%; height:1px; }
          .ds-stick-cross-v { top:10px; bottom:10px; left:50%; width:1px; }
          .ds-stick-knob {
            position:absolute; left:50%; top:50%; width:42px; height:42px;
            margin:-21px 0 0 -21px; border-radius:999px; pointer-events:none;
            background:radial-gradient(circle at 35% 30%, #475569, #1e293b);
            border:2px solid #94a3b8; display:flex; align-items:center; justify-content:center;
            font-size:11px; font-weight:900; color:#f8fafc; box-shadow:0 4px 10px rgba(0,0,0,.55);
          }
          .ds-stick-zone.active .ds-stick-knob { border-color:var(--cyan); background:radial-gradient(circle at 35% 30%, #2563eb, #1e3a8a); }
          .ds-stick-bar { display:flex; align-items:center; gap:6px; width:100%; justify-content:center; }
          .ds-stick-readout { font-size:10px; color:var(--muted); min-width:82px; text-align:center; }
          @media (max-width: 640px) {
            .ds-shoulders { grid-template-columns:repeat(2, 1fr); }
            .ds-btn.touchpad { grid-column:1 / -1; order:3; }
            .ds-main { grid-template-columns:1fr 1fr; }
            .ds-center-col { grid-column:1 / -1; order:3; }
            .ds-stick-zone { width:104px; height:104px; }
          }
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

            /* Mobile Vertical Flow Tree Tuning */
            .tree-viewport { padding:10px 8px 12px; }
            .stage-band { padding:8px 9px 10px; }
            .stage-nodes-grid {
              display:grid;
              grid-template-columns:minmax(0, 1fr);
              gap:8px;
              width:100%;
            }
            .tree-viewport.compact .stage-nodes-grid {
              grid-template-columns:repeat(2, minmax(0, 1fr));
              gap:6px;
            }
            .node { padding:9px 10px; width:100%; }
            .node-title { font-size:12px; }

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

        <!-- Mobile Sticky Mini Video Preview -->
        <div class="mobile-video-dock">
          <div class="dock-bar">
            <div class="dock-tabs">
              <button class="ghost on" id="mVidPS5" onclick="setMobileVideo('ps5')">📺 PS5 即時</button>
              <button class="ghost" id="mVidHide" onclick="setMobileVideo('hide')">▲ 收折</button>
            </div>
            <span class="mono" style="font-size:11px;color:#4ade80;" id="mQuickOut">待命中</span>
          </div>
          <div class="dock-img-wrap" id="mDockWrap">
            <canvas id="mDockCanvas" style="display:none;width:100%;height:100%;object-fit:contain;"></canvas>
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
            <button class="ghost on" id="btnDesktopVideoToggle" onclick="toggleDesktopVideo()">📺 隱藏畫面</button>
          </div>
        </div>

        <!-- Desktop Collapsible 16:9 Live Video (MJPEG 30fps, single persistent connection) -->
        <div class="desktop-video-dock" id="desktopVideoDock">
          <div class="video-grid">
            <div class="card" style="margin-bottom:0;">
              <div class="card-head">
                <div class="card-title" id="videoTitle">📺 PS5 即時畫面 (H.264 60fps)</div>
                <span id="resText" class="mono" style="font-size:11.5px;color:var(--muted)">-</span>
              </div>
              <div class="video-box">
                <canvas id="ps5Canvas" style="display:none;width:100%;height:100%;object-fit:contain;"></canvas>
                <img id="ps5Img" alt="PS5 Stream">
              </div>
            </div>
          </div>
        </div>

        <!-- TAB 1 (Mobile Default) & Full-Width Row 2 (Desktop): ACTION CHAIN + 4-LAYER VERTICAL DECISION TREE -->
        <section class="m-panel m-active" data-mpanel="tree">
          <!-- LIVE GOAL -> INTENT ACTION CHAIN & PIPELINE PROGRESS CARD -->
          <div id="actionChainCard" class="ac-card">
            <div class="ac-head">
              <span class="ac-mode" id="acGoalMode">🧭 動作鏈載入中</span>
              <span class="ac-goal" id="acGoalText">🎯 目標：-</span>
              <span class="pill" id="acStepPill" style="margin-left:auto;color:var(--yellow);">步進 -/-</span>
              <button class="ghost" style="padding:3px 8px;font-size:11px;" onclick="document.getElementById('intentTraceList')?.scrollIntoView({behavior:'smooth',block:'center'})">📜 看切換紀錄</button>
            </div>
            <div id="acSteps" class="ac-steps"></div>
            <div id="acPipe" class="ac-pipe"></div>
            <div id="acFlash" class="ac-flash">
              <span class="mono" style="color:var(--orange);font-weight:800;">🔄 最新意圖切換：</span>
              <span class="mono" style="color:#94a3b8;">等待啟動 AI 後即時追蹤...</span>
            </div>
          </div>

          <div style="margin-bottom:10px;">
            <div class="card-head">
              <div class="card-title">🌳 4 層垂直決策樹（由上往下流向 • 點節點看輸入 / 輸出 / 接續節點）</div>
              <div class="tree-toolbar" style="margin-bottom:0;">
                <button class="ghost on" id="btnActiveOnly" onclick="toggleActiveOnly()">✨ 只看啟用節點</button>
                <button class="ghost" id="btnTreeCompact" onclick="toggleTreeCompact()">📐 緊湊視圖</button>
                <button class="ghost on" id="btnTreeWires" onclick="cycleWireMode()">🔌 動態連線: 啟用</button>
                <button class="ghost" id="btnTreePermOff" onclick="toggleModuleSwitch('enableDecisionTreeUI')">🚫 永久關閉決策樹</button>
                <span class="pill" id="treeRoutePill">路由: -</span>
              </div>
            </div>
            <div id="treeDisabledBanner" style="display:none;padding:12px 14px;border-radius:10px;background:#0f172a;border:1px dashed #334155;color:#94a3b8;font-size:12.5px;align-items:center;justify-content:space-between;gap:10px;">
              <span>🌳 決策樹 UI 已永久關閉（已存檔，停止背景重繪）</span>
              <button class="green" style="padding:5px 10px;font-size:11.5px;" onclick="toggleModuleSwitch('enableDecisionTreeUI')">重新開啟決策樹</button>
            </div>
            <div id="treeRouteBar" class="tree-route-bar"></div>
            <div id="treeViewport" class="tree-viewport">
              <svg id="treeWireSvg"></svg>
              <div id="treeFlow" class="tree-flow"></div>
            </div>
            <div id="inspector" class="inspector">
              <div class="insp-head">
                <strong id="inspTitle" style="color:var(--cyan);font-size:13px;">節點細節</strong>
                <button class="ghost" style="padding:3px 8px;font-size:11px;" onclick="closeInspector()">✕ 關閉</button>
              </div>
              <div class="insp-grid">
                <div class="insp-box">
                  <div class="insp-label">📥 輸入 / 狀態 (Input)</div>
                  <div id="inspIn" class="insp-scroll mono">-</div>
                </div>
                <div class="insp-box">
                  <div class="insp-label">📤 輸出 / 決策 (Output)</div>
                  <div id="inspOut" class="insp-scroll mono">-</div>
                </div>
                <div class="insp-box">
                  <div class="insp-label">🔀 接續節點 (Next Nodes)</div>
                  <div id="inspNext" class="insp-scroll">-</div>
                </div>
              </div>
            </div>
          </div>

          <!-- INTENT & ACTION-CHANGE CAUSAL DEBUG TRACE CARD (Desktop & Mobile) -->
          <div class="card" style="margin-top:10px;">
            <div class="card-head">
              <div class="card-title">🧭 意圖與動作切換因果追蹤（Intent & Action-Change Trace）</div>
              <div class="tree-toolbar" style="gap:6px;">
                <span class="pill" id="intentTraceCount" style="color:var(--cyan)">0 筆</span>
                <button class="ghost" id="itFilterAll" onclick="setIntentFilter('all')">全部</button>
                <button class="ghost" id="itFilterMajor" onclick="setIntentFilter('major')">僅意圖/大類切換</button>
                <button class="ghost" id="itFilterS005" onclick="setIntentFilter('s005')">僅 S005 搶佔</button>
              </div>
            </div>
            <div class="mono" id="intentTracePath" style="font-size:10.5px;color:var(--muted);margin-bottom:6px;word-break:break-all;">JSONL 檔案：等待啟動 AI 後自動建立 logs/intent_trace_*.jsonl</div>
            <div id="intentTraceList" style="max-height:280px;overflow-y:auto;display:flex;flex-direction:column;gap:6px;">
              <div class="mono" style="font-size:11px;color:var(--muted);padding:8px;">啟動 AI 後，每次意圖（Layer A / Layer B）、分支、S0 動作或安全閘改變，會即時記錄「舊 → 新」、「觸發模組」與「切換原因」。</div>
            </div>
          </div>

          <!-- VLM MENU CATALOG & SLOW MAP SEARCH CARD (Desktop & Mobile) -->
          <div class="card" style="margin-top:10px;">
            <div class="card-head">
              <div class="card-title">🗺️ VLM 選單文字與商店圖鑑 ＋ 慢速搜尋標記</div>
              <div class="tree-toolbar" style="gap:6px;">
                <span class="pill" id="vlmCatalogBadge" style="color:var(--green)">9 類圖鑑</span>
                <button class="ghost" onclick="startVLMCatalogScan()">📚 VLM 掃描全圖鑑</button>
                <button class="ghost" id="btnStopMapSearch" style="display:none;color:var(--red)" onclick="stopVLMMapSearch()">⏹ 停止搜尋</button>
              </div>
            </div>
            <div style="display:flex;gap:6px;flex-wrap:wrap;margin-bottom:8px;">
              <input id="mapSearchInput" type="text" placeholder="輸入目標（例：理髮廳、服裝店、武器店、噴漆店、便利商店）" style="flex:1;min-width:190px;padding:7px 10px;border-radius:8px;border:1px solid var(--border);background:rgba(15,23,42,.7);color:var(--text);font-size:12px;">
              <button class="primary" onclick="runVLMMapSearch()">🔍 VLM 慢速搜尋並標記</button>
            </div>
            <div style="display:flex;gap:6px;flex-wrap:wrap;margin-bottom:8px;">
              <button class="ghost" onclick="runVLMMapSearch('理髮廳')">💈 標記理髮廳</button>
              <button class="ghost" onclick="runVLMMapSearch('服裝店')">👕 服裝店</button>
              <button class="ghost" onclick="runVLMMapSearch('給點顏色噴漆店')">🎨 噴漆店</button>
              <button class="ghost" onclick="runVLMMapSearch('改裝商店')">🔧 改車廠</button>
              <button class="ghost" onclick="runVLMMapSearch('武器店')">🔫 武裝國度</button>
              <button class="ghost" onclick="runVLMMapSearch('便利商店')">🏪 便利商店</button>
              <button class="ghost" onclick="runVLMMapSearch('加油站')">⛽ 加油站</button>
              <button class="ghost" onclick="runVLMMapSearch('刺青')">🖋️ 刺青</button>
            </div>
            <div class="mono" id="vlmMapSearchSummary" style="font-size:11px;color:var(--cyan);margin-bottom:6px;">待命：點選商店或輸入關鍵字，AI 會自動開啟地圖並用本地 VLM（Qwen2.5-VL-3B）慢速搜尋標記目的地。</div>
            <div id="vlmMapSearchSteps" style="max-height:200px;overflow-y:auto;display:flex;flex-direction:column;gap:4px;"></div>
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
                <div class="row" style="gap:6px;flex-wrap:wrap;">
                  <span class="pill" id="currRepeatPill" style="color:var(--cyan)">🔁 通過 0/0 · 連勝 0/10</span>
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
                <button class="ghost" data-lvl="L4_60s" onclick="selectLevel('L4_60s')">L4_60s 駕駛60s+</button>
                <button class="ghost" data-lvl="L5" onclick="selectLevel('L5')">L5 衝刺10s</button>
              </div>
              <div class="actions" id="currTimeoutBar" style="margin-bottom:6px;align-items:center;">
                <span class="mono" style="font-size:11px;color:var(--muted)">⏳ 限時判失敗：</span>
                <button class="ghost" data-to="15" onclick="setTimeoutLimit(15)">15s</button>
                <button class="ghost" data-to="25" onclick="setTimeoutLimit(25)">25s</button>
                <button class="ghost" data-to="45" onclick="setTimeoutLimit(45)">45s</button>
                <button class="ghost" data-to="60" onclick="setTimeoutLimit(60)">60s</button>
                <button class="ghost" data-to="95" onclick="setTimeoutLimit(95)">95s</button>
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
              <div class="row" style="gap:6px;">
                <button class="ghost" style="padding:5px 9px;font-size:11px;" onclick="releaseAllPad()">⏹ 全部放開</button>
                <button class="ghost" id="btnPadLock" onclick="togglePadLock()">🔓 解鎖操控</button>
              </div>
            </div>
            <div class="ds-pad locked" id="remotePad">
              <!-- Top Triggers, Bumpers & Touchpad -->
              <div class="ds-shoulders">
                <button class="ds-btn trig" data-key="l2">L2<small>煞車/瞄準</small></button>
                <button class="ds-btn" data-key="l1">L1<small>武器輪</small></button>
                <button class="ds-btn touchpad" data-key="touchpad">TOUCHPAD<small>視角 / 互動選單</small></button>
                <button class="ds-btn" data-key="r1">R1<small>掩體/手煞</small></button>
                <button class="ds-btn trig" data-key="r2">R2<small>油門/射擊</small></button>
              </div>

              <!-- Main Row: D-Pad + Center System Buttons + PlayStation Face Diamond -->
              <div class="ds-main">
                <div class="ds-dpad" aria-label="D-Pad">
                  <div></div>
                  <button class="ds-btn" data-key="dpad_up">▲</button>
                  <div></div>
                  <button class="ds-btn" data-key="dpad_left">◀</button>
                  <div class="ds-dpad-mid">D-PAD</div>
                  <button class="ds-btn" data-key="dpad_right">▶</button>
                  <div></div>
                  <button class="ds-btn" data-key="dpad_down">▼</button>
                  <div></div>
                </div>

                <div class="ds-center-col">
                  <div class="ds-sys-row">
                    <button class="ds-btn" data-key="share" style="padding:7px 4px;font-size:10.5px;">CREATE<small>截圖/錄影</small></button>
                    <button class="ds-btn" data-key="options" style="padding:7px 4px;font-size:10.5px;">OPTIONS<small>地圖/選單</small></button>
                  </div>
                  <button class="ds-btn ps-home" data-key="ps">PS 主頁鍵</button>
                  <button class="ds-btn" data-key="focus" style="padding:6px 4px;font-size:10.5px;border-color:#a855f7;color:#d8b4fe;">L3+R3 專注</button>
                </div>

                <div class="ds-face" aria-label="Face Buttons">
                  <div></div>
                  <button class="ds-btn" data-key="triangle" style="color:#4ade80;border-color:rgba(74,222,128,.45);">△</button>
                  <div></div>
                  <button class="ds-btn" data-key="square" style="color:#f472b6;border-color:rgba(244,114,182,.45);">□</button>
                  <div class="ds-dpad-mid" style="border-radius:999px;">BTN</div>
                  <button class="ds-btn" data-key="circle" style="color:#f87171;border-color:rgba(248,113,113,.45);">○</button>
                  <div></div>
                  <button class="ds-btn" data-key="cross" style="color:#60a5fa;border-color:rgba(96,165,250,.45);">✕</button>
                  <div></div>
                </div>
              </div>

              <!-- Bottom Row: Interactive 360° Left & Right Analog Sticks + L3 / R3 -->
              <div class="ds-sticks">
                <div class="ds-stick-wrap">
                  <div class="ds-stick-zone" id="stickZoneL" data-stick="left">
                    <div class="ds-stick-cross-h"></div>
                    <div class="ds-stick-cross-v"></div>
                    <div class="ds-stick-knob" id="stickKnobL">L</div>
                  </div>
                  <div class="ds-stick-bar">
                    <button class="ds-btn" data-key="l3" style="padding:5px 12px;font-size:11px;">L3 壓下</button>
                    <span class="mono ds-stick-readout" id="stickReadL">中立</span>
                  </div>
                </div>
                <div class="ds-stick-wrap">
                  <div class="ds-stick-zone" id="stickZoneR" data-stick="right">
                    <div class="ds-stick-cross-h"></div>
                    <div class="ds-stick-cross-v"></div>
                    <div class="ds-stick-knob" id="stickKnobR">R</div>
                  </div>
                  <div class="ds-stick-bar">
                    <button class="ds-btn" data-key="r3" style="padding:5px 12px;font-size:11px;">R3 壓下</button>
                    <span class="mono ds-stick-readout" id="stickReadR">中立</span>
                  </div>
                </div>
              </div>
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

            <!-- 13 Per-Model & Per-Decision-Node Independent Toggles -->
            <div class="mtog-card">
              <div class="card-head" style="margin-bottom:6px;flex-wrap:wrap;gap:6px;">
                <div class="card-title" style="font-size:12.5px;color:#5eead4;">🎛️ 模型與決策點獨立開關</div>
                <div class="row" style="gap:5px;flex-wrap:wrap;">
                  <button class="ghost" style="padding:3px 8px;font-size:11px;color:#4ade80;" onclick="applyTogglePreset('all_on')">全部開啟</button>
                  <button class="ghost" style="padding:3px 8px;font-size:11px;color:#f472b6;" onclick="applyTogglePreset('pure_vlm')">👁️ 純測 VLM</button>
                  <button class="ghost" style="padding:3px 8px;font-size:11px;color:#2dd4bf;" onclick="applyTogglePreset('core_4fsm')">🎯 核心4狀態機</button>
                  <button class="ghost" style="padding:3px 8px;font-size:11px;color:#38bdf8;" onclick="applyTogglePreset('pure_driving')">純開車隔離</button>
                  <button class="ghost" style="padding:3px 8px;font-size:11px;color:#fb923c;" onclick="applyTogglePreset('pure_on_foot')">純步行隔離</button>
                  <button class="ghost" style="padding:3px 8px;font-size:11px;color:#c084fc;" onclick="applyTogglePreset('pure_cloud')">☁️ 純雲端</button>
                </div>
              </div>
              <div id="moduleTogglesBox"></div>
            </div>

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

          // Update per-level Repeatability Badge
          const repPill = document.getElementById('currRepeatPill');
          if (repPill) {
            const curLvl = tn.curriculumLevel || 'L0a';
            const pMap = tn.passCountByLevel || {};
            const aMap = tn.attemptCountByLevel || {};
            const sMap = tn.streakByLevel || {};
            const pCnt = Number(pMap[curLvl] || 0);
            const aCnt = Number(aMap[curLvl] || 0);
            const sCnt = Number(sMap[curLvl] || 0);
            repPill.textContent = `🔁 ${curLvl} 通過 ${pCnt}/${aCnt} · 連勝 ${sCnt}/10`;
            repPill.style.color = sCnt >= 10 ? '#4ade80' : '#38bdf8';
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
                  const evBadges = (h.yoloSummary || h.flowSummary || h.vlmSummary)
                    ? `<div class="ev-badges">
                        ${h.yoloSummary ? `<div class="ev-badge yolo">🎯 YOLO：${esc(h.yoloSummary)}</div>` : ''}
                        ${h.flowSummary ? `<div class="ev-badge flow">🌊 光流：${esc(h.flowSummary)}</div>` : ''}
                        ${h.vlmSummary ? `<div class="ev-badge vlm">👁️ VLM：${esc(h.vlmSummary)}</div>` : ''}
                      </div>` : '';
                  const evFile = h.annotatedEvidenceFilename || h.annotatedEvidence || '';
                  const evImgHtml = evFile
                    ? `<div style="margin-top:6px;"><div class="mono" style="font-size:10.5px;color:var(--yellow);">🖼️ YOLO+光流+VLM 標註驗證圖（點擊放大）：${esc(evFile)}</div><a href="/api/evidence/${encodeURIComponent(evFile)}" target="_blank" rel="noopener"><img class="evidence-img" loading="lazy" src="/api/evidence/${encodeURIComponent(evFile)}" alt="${esc(evFile)}"></a></div>` : '';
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
                    ${evBadges}
                    ${evImgHtml}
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
        const MODULE_TOGGLE_GROUPS = [
          {
            title: '👁️ 感知模型（4 • 含合併 HUD+提示與音訊）',
            items: [
              ['enableYOLO', '🎯 YOLO11n'],
              ['enableDepthAnything', '🛣️ DepthV2'],
              ['enableOCRHudCV', '❤️ HUD/通緝/提示'],
              ['enableAcousticClassifier', '🔊 環境音訊']
            ]
          },
          {
            title: '🧠 決策大腦與顯示（5）',
            items: [
              ['enableSwiftS0', '⚡ Swift S0'],
              ['enableLocalS1Jev', '🤖 本地 S1 Jev'],
              ['enableLocalS2VLM', '👁️ 本地 VLM(純描述)'],
              ['enableCloudS3Auditor', '☁️ 雲端 S2/S3 反思'],
              ['enableDecisionTreeUI', '🌳 決策樹UI顯示']
            ]
          },
          {
            title: '🧭 S0 狀態機永久開關（6 • 關閉即從 Jev 移除）',
            items: [
              ['enableFSMOnFoot', '🚶 步行探索'],
              ['enableFSMDriving', '🚗 駕駛控車'],
              ['enableFSMInteractQTE', '⚡ 互動/QTE'],
              ['enableFSMMenuCutscene', '📋 選單/過場'],
              ['enableFSMCombat', '🔫 戰鬥交火'],
              ['enableFSMWantedEvasion', '🚓 通緝逃逸']
            ]
          },
          {
            title: '🚦 安全保護閘（5）',
            items: [
              ['enableP1QTE', '🔓 P1 QTE'],
              ['enableWatchdogUnstuck', '🐕 看門狗脫困'],
              ['enableVehicleSafetyGate', '🔒 載具安全閘'],
              ['enableMenuCutsceneGate', '🎬 選單過場閘'],
              ['enableAutoBoardVehicle', '🚗 自動上車']
            ]
          }
        ];
        let lastModuleTogglesSig = '';
        let currentModuleToggles = {};
        function renderModuleToggles(toggles) {
          if (!toggles) return;
          currentModuleToggles = toggles;
          const sig = JSON.stringify(toggles);
          const box = document.getElementById('moduleTogglesBox');
          if (!box || sig === lastModuleTogglesSig) return;
          lastModuleTogglesSig = sig;
          box.innerHTML = MODULE_TOGGLE_GROUPS.map(g => {
            const pills = g.items.map(([k, lbl]) => {
              const on = toggles[k] !== false;
              return `<button type="button" class="mtog-pill ${on ? 'on' : 'off'}" onclick="toggleModuleSwitch('${k}')"><span class="mtog-lbl">${esc(lbl)}</span><span class="dot">${on ? 'ON' : 'OFF'}</span></button>`;
            }).join('');
            return `<div class="mtog-group-title">${esc(g.title)}</div><div class="mtog-grid">${pills}</div>`;
          }).join('');
        }
        async function toggleModuleSwitch(key) {
          const nextVal = !(currentModuleToggles[key] !== false);
          try {
            const r = await fetch('/api/toggles', {
              method: 'POST',
              headers: { 'Content-Type': 'application/json' },
              body: JSON.stringify({ [key]: nextVal })
            });
            const updated = await r.json();
            renderModuleToggles(updated);
          } catch (e) {}
        }
        async function applyTogglePreset(preset) {
          try {
            const r = await fetch('/api/toggles', {
              method: 'POST',
              headers: { 'Content-Type': 'application/json' },
              body: JSON.stringify({ preset })
            });
            const updated = await r.json();
            renderModuleToggles(updated);
          } catch (e) {}
        }
        function toggleDesktopVideo() {
          const dock = document.getElementById('desktopVideoDock');
          const btn = document.getElementById('btnDesktopVideoToggle');
          const hidden = dock.classList.toggle('hidden');
          btn.classList.toggle('on', !hidden);
          btn.textContent = hidden ? '📺 顯示畫面' : '📺 隱藏畫面';
          syncLiveStream();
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
        const stickDragState = { left: { active: false, lastSent: 0 }, right: { active: false, lastSent: 0 } };

        function togglePadLock() {
          padUnlocked = !padUnlocked;
          const pad = document.getElementById('remotePad');
          const btn = document.getElementById('btnPadLock');
          const lbl = document.getElementById('padLockLabel');
          pad.classList.toggle('locked', !padUnlocked);
          btn.textContent = padUnlocked ? '🔒 鎖定手把' : '🔓 解鎖操控';
          btn.className = padUnlocked ? 'red' : 'ghost';
          lbl.textContent = padUnlocked ? '🟢 完整 DualSense 已啟用（全按鍵長按 + 雙搖桿拖曳）' : '🔒 遠端手把預設關閉（防誤觸）';
          lbl.style.color = padUnlocked ? '#4ade80' : 'var(--muted)';
          if (!padUnlocked) {
            releaseAllPad();
          }
        }

        function releaseAllPad() {
          Object.keys(holdTimers).forEach(k => stopHoldKey(k));
          ['left', 'right'].forEach(side => {
            stickDragState[side].active = false;
            const zone = document.getElementById(side === 'left' ? 'stickZoneL' : 'stickZoneR');
            const knob = document.getElementById(side === 'left' ? 'stickKnobL' : 'stickKnobR');
            if (zone) zone.classList.remove('active');
            if (knob) knob.style.transform = '';
          });
          act('release_all');
        }

        function sendStick(side, x, y, active, force = false) {
          const st = stickDragState[side];
          const now = performance.now();
          if (!force && active && (now - st.lastSent) < 42) return;
          st.lastSent = now;
          fetch('/api/action', {
            method:'POST',
            headers:{'Content-Type':'application/json'},
            body:JSON.stringify({ action:'stick', stick: side, x: Number(x.toFixed(3)), y: Number(y.toFixed(3)), active })
          }).catch(() => {});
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
            document.getElementById('padLockLabel').textContent = '🟢 完整 DualSense 已啟用（全按鍵長按 + 雙搖桿拖曳）';
          }
        }

        function initStickZone(zoneId, knobId, readId, side) {
          const zone = document.getElementById(zoneId);
          const knob = document.getElementById(knobId);
          const read = document.getElementById(readId);
          if (!zone || !knob) return;
          const maxR = 36;
          const updateFromEvent = (e) => {
            const rect = zone.getBoundingClientRect();
            const cx = rect.left + rect.width / 2;
            const cy = rect.top + rect.height / 2;
            let dx = e.clientX - cx;
            let dy = e.clientY - cy;
            const dist = Math.hypot(dx, dy);
            if (dist > maxR) {
              dx = dx / dist * maxR;
              dy = dy / dist * maxR;
            }
            knob.style.transform = `translate(${dx.toFixed(1)}px, ${dy.toFixed(1)}px)`;
            const nx = Math.max(-1, Math.min(1, dx / maxR));
            const ny = Math.max(-1, Math.min(1, dy / maxR));
            if (read) read.textContent = formatStickPolar(nx, -ny);
            sendStick(side, nx, ny, true);
          };
          zone.addEventListener('pointerdown', (e) => {
            if (!padUnlocked) return;
            e.preventDefault();
            stickDragState[side].active = true;
            zone.classList.add('active');
            try { zone.setPointerCapture(e.pointerId); } catch (_) {}
            updateFromEvent(e);
          });
          zone.addEventListener('pointermove', (e) => {
            if (!stickDragState[side].active) return;
            e.preventDefault();
            updateFromEvent(e);
          });
          const endStick = (e) => {
            if (!stickDragState[side].active) return;
            stickDragState[side].active = false;
            zone.classList.remove('active');
            knob.style.transform = '';
            if (read) read.textContent = '中立';
            sendStick(side, 0, 0, false, true);
            try { zone.releasePointerCapture(e.pointerId); } catch (_) {}
          };
          zone.addEventListener('pointerup', endStick);
          zone.addEventListener('pointercancel', endStick);
        }

        function syncLiveGamepadState(s5) {
          if (!s5) return;
          const liveKeys = new Set((s5.keys || []).map(k => String(k).toLowerCase()));
          if ((s5.l2 || 0) > 0.05) liveKeys.add('l2');
          if ((s5.r2 || 0) > 0.05) liveKeys.add('r2');
          document.querySelectorAll('#remotePad button[data-key]').forEach(btn => {
            const k = btn.dataset.key;
            const isOn = liveKeys.has(k) || (k === 'focus' && liveKeys.has('l3') && liveKeys.has('r3'));
            btn.classList.toggle('live-on', isOn);
          });
          const maxR = 34;
          if (!stickDragState.left.active) {
            const lx = Number(s5.lx || 0), ly = Number(s5.ly || 0);
            const knobL = document.getElementById('stickKnobL');
            const readL = document.getElementById('stickReadL');
            if (knobL) knobL.style.transform = `translate(${(lx * maxR).toFixed(1)}px, ${(ly * maxR).toFixed(1)}px)`;
            if (readL) readL.textContent = formatStickPolar(lx, -ly);
          }
          if (!stickDragState.right.active) {
            const rx = Number(s5.rx || 0), ry = Number(s5.ry || 0);
            const knobR = document.getElementById('stickKnobR');
            const readR = document.getElementById('stickReadR');
            if (knobR) knobR.style.transform = `translate(${(rx * maxR).toFixed(1)}px, ${(ry * maxR).toFixed(1)}px)`;
            if (readR) readR.textContent = formatStickPolar(rx, -ry);
          }
        }

        function initRemotePad() {
          document.querySelectorAll('#remotePad button[data-key]').forEach(btn => {
            const key = btn.dataset.key;
            btn.addEventListener('pointerdown', e => {
              e.preventDefault();
              try { btn.setPointerCapture(e.pointerId); } catch (_) {}
              startHoldKey(key, btn);
            });
            btn.addEventListener('pointerup', e => {
              e.preventDefault();
              stopHoldKey(key, btn);
              try { btn.releasePointerCapture(e.pointerId); } catch (_) {}
            });
            btn.addEventListener('pointercancel', () => stopHoldKey(key, btn));
          });
          initStickZone('stickZoneL', 'stickKnobL', 'stickReadL', 'left');
          initStickZone('stickZoneR', 'stickKnobR', 'stickReadR', 'right');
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
          if (tab === 'tree') {
            renderTree();
            requestAnimationFrame(drawVerticalWires);
          }
        }

        function setMobileVideo(mode) {
          mobileVideoMode = mode;
          document.getElementById('mVidPS5')?.classList.toggle('on', mode === 'ps5');
          document.getElementById('mVidHide')?.classList.toggle('on', mode === 'hide');
          document.getElementById('mDockWrap')?.classList.toggle('hidden', mode === 'hide');
          syncLiveStream();
        }

        let treeCompact = false;
        let wireMode = 'active'; // 'active' | 'all' | 'off'
        let lastStagesCache = [];

        function toggleActiveOnly() {
          activeOnly = !activeOnly;
          document.getElementById('btnActiveOnly').classList.toggle('on', activeOnly);
          renderTree();
        }

        function toggleTreeCompact() {
          treeCompact = !treeCompact;
          const btn = document.getElementById('btnTreeCompact');
          const vp = document.getElementById('treeViewport');
          if (btn) btn.classList.toggle('on', treeCompact);
          if (vp) vp.classList.toggle('compact', treeCompact);
          requestAnimationFrame(drawVerticalWires);
        }

        function cycleWireMode() {
          wireMode = (wireMode === 'active') ? 'all' : (wireMode === 'all' ? 'off' : 'active');
          const btn = document.getElementById('btnTreeWires');
          if (btn) {
            const lbl = wireMode === 'active' ? '啟用' : (wireMode === 'all' ? '全部' : '關閉');
            btn.textContent = `🔌 動態連線: ${lbl}`;
            btn.classList.toggle('on', wireMode !== 'off');
          }
          requestAnimationFrame(drawVerticalWires);
        }

        function selectNode(id) {
          selectedNodeId = (selectedNodeId === id) ? null : id;
          renderTree();
          updateInspector();
          requestAnimationFrame(drawVerticalWires);
        }

        function jumpToNode(id, ev) {
          if (ev) ev.stopPropagation();
          if (!id) return;
          if (activeOnly && (!lastNodesMap[id] || !lastNodesMap[id].active)) {
            activeOnly = false;
            document.getElementById('btnActiveOnly')?.classList.remove('on');
          }
          selectedNodeId = id;
          renderTree();
          updateInspector();
          requestAnimationFrame(() => {
            drawVerticalWires();
            const el = document.querySelector(`.node[data-nid="${id}"]`);
            if (el) el.scrollIntoView({ behavior:'smooth', block:'center' });
          });
        }

        function closeInspector() {
          selectedNodeId = null;
          renderTree();
          updateInspector();
          requestAnimationFrame(drawVerticalWires);
        }

        function esc(s) {
          return String(s ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
        }

        function formatStickPolar(x, y) {
          const fx = Number(x || 0), fy = Number(y || 0);
          const r = Math.min(1, Math.hypot(fx, fy));
          if (r < 0.03) return '中立 (r=0.00)';
          let deg = Math.round(Math.atan2(fx, fy) * 180 / Math.PI);
          if (deg < 0) deg += 360;
          return `${deg}° • r=${r.toFixed(2)}`;
        }

        function formatBlockStat(bs, statId, active) {
          const entry = (bs && statId) ? bs[statId] : null;
          const hz = entry ? Number(entry.hz || 0) : 0;
          const count = entry ? Number(entry.count || 0) : 0;
          if (!active && hz === 0) {
            return count > 0 ? `待機 • ${count}次` : '待機';
          }
          const hzStr = hz >= 1 ? hz.toFixed(1) : (hz > 0 ? hz.toFixed(2) : '0.0');
          return `${hzStr}Hz • ${count}次`;
        }

        function buildStages(st) {
          const t = st.tree || {};
          const bs = st.blockStats || {};
          const s1 = t.s1 || {};
          const s2 = t.s2 || {};
          const s3 = t.s3 || {};
          const s4 = t.s4 || {};
          const s5 = t.s5 || {};
          const j = st.jev || {};
          const br = s4.activeBranch || '';
          const hpBarStr = (typeof s1.healthBars === 'number' && s1.healthBars >= 0)
            ? `${'■'.repeat(Math.min(3, s1.healthBars))}${'□'.repeat(Math.max(0, (s1.healthMaxBars || 2) - s1.healthBars))} ${s1.healthBars}/${s1.healthMaxBars}格 (${Number(s1.healthBarsFloat || 0).toFixed(1)}格${s1.healthCritical ? ' 紅血' : ''})`
            : '滿血(隱藏)';
          const hpText = `HP ${hpBarStr} / SP ${s1.staminaPct >= 0 ? s1.staminaPct + '%' : '-'}`;
          const starText = s1.wantedStars > 0 ? '★'.repeat(Math.min(6, s1.wantedStars)) : '無通緝';
          const audioAlert = s1.audioGunshot || s1.audioSiren || s1.audioVoice;
          const keysArr = s5.keys || [];

          if (st.pureCloudMode) {
            const c = st.cloudActionChunk || {};
            const hasChunk = !!c.skill;
            const ageSec = hasChunk && c.receivedAtEpochSec ? Math.max(0, (Date.now() / 1000) - Number(c.receivedAtEpochSec)) : 999;
            const isFresh = hasChunk && ageSec <= 1.2;
            const latMs = Number(st.cloudActionLatencyMs || 0);
            const depthL = (typeof s1.depthLeft === 'number') ? s1.depthLeft.toFixed(2) : '-';
            const depthC = (typeof s1.depthCenter === 'number') ? s1.depthCenter.toFixed(2) : '-';
            const depthR = (typeof s1.depthRight === 'number') ? s1.depthRight.toFixed(2) : '-';
            return [
              {
                idx:'T1', title:'PS5 60Hz 串流 ＋ 極輕量安全感測', sub:'光流／Depth 緊急防撞', tint:'#22d3ee', decoupled:false,
                flowLabel:'↓ 壓縮關鍵幀送往 Cloud Flash 視覺路由',
                nodes:[
                  {
                    id:'pc_t1', code:'CL01', icon:'🎮', title:'PS5 串流 + 安全感測', badge: st.connected ? `${st.videoFPS||0} FPS` : '未連線',
                    l1: `Depth L=${depthL} C=${depthC} R=${depthR}`,
                    l2: s1.frontCollision ? '⚠️ 前方緊急防撞預警' : '通路開闊 • 已停用本地 S1/S2',
                    statText: `${st.videoRes || '-'} • YOLO ${s1.objCount || 0} 物件`,
                    tint:'#22d3ee', active: !!st.connected,
                    inText: `串流: ${st.videoRes||'-'} @ ${st.videoFPS||0} FPS\n連線: ${st.connected ? '已連線' : '未連線'}`,
                    outText: `Depth開闊度: L=${depthL} C=${depthC} R=${depthR}\n緊急防撞: ${s1.frontCollision ? '觸發' : '正常'}`,
                    next:[{ to:'pc_t2', cond:'2–3Hz 送圖推論', active: !!st.connected }, { to:'pc_t4', cond:'緊急防撞直通', active: !!s1.frontCollision }]
                  }
                ]
              },
              {
                idx:'T2', title:'Cloud Flash 視覺路由 (2–3Hz)', sub:'Gemini Flash Action Chunk', tint:'#3b82f6', decoupled:false,
                flowLabel:'↓ 輸出動作塊至 60Hz 仲裁層 • 異步同步反思',
                nodes:[
                  {
                    id:'pc_t2', code:'CL02', icon:'☁️', title:'Cloud Flash 動作塊', badge: `${latMs}ms`,
                    l1: hasChunk ? `scene=${c.sceneState||'-'} • hint=${c.promptHint||'-'} • skill=${c.skill||'-'}` : '等待雲端動作塊...',
                    l2: hasChunk ? `steer=${Number(c.steer||0).toFixed(2)} thr=${Number(c.throttle||0).toFixed(2)} brk=${Number(c.brake||0).toFixed(2)} btn=${c.holdButton||'none'}` : '尚未收到動作塊',
                    statText: c.reasonZh ? `💬 ${c.reasonZh}` : '2–3Hz 視覺路由待命',
                    tint:'#3b82f6', active: isFresh,
                    inText: `目標: ${st.shortTermGoal || '-'}\n狀態: ${s1.cvMode || '-'}`,
                    outText: `sceneState: ${c.sceneState||'-'}\npromptHint: ${c.promptHint||'-'}\nskill: ${c.skill||'-'}\nsteer=${c.steer||0} thr=${c.throttle||0} brk=${c.brake||0} btn=${c.holdButton||'none'}\nreason: ${c.reasonZh||'-'}`,
                    next:[{ to:'pc_t4', cond:'Action Chunk 執行', active: isFresh }, { to:'pc_t3', cond:'0.15Hz 戰略稽核', active: !!st.aiRunning }]
                  }
                ]
              },
              {
                idx:'T3', title:'Cloud Thinking 糾錯與長程規劃', sub:'0.15Hz 戰略反思', tint:'#a855f7', decoupled:true,
                flowLabel:'↓ 異步反思與糾錯建議回授',
                nodes:[
                  {
                    id:'pc_t3', code:'CL03', icon:'🧠', title:'Cloud Thinking 規劃', badge: '0.15Hz',
                    l1: `🎯 目標：${st.shortTermGoal || '自由探索'}`,
                    l2: `🧠 診斷：${st.metaDiagnosis || '監控中...'}`,
                    statText: st.metaHandling || '雲端長程規劃',
                    tint:'#a855f7', active: !!(st.metaDiagnosis || st.aiRunning),
                    inText: `長期目標: ${st.longTermGoal || '-'}\n短期目標: ${st.shortTermGoal || '-'}`,
                    outText: `診斷: ${st.metaDiagnosis || '-'}\n處置: ${st.metaHandling || '-'}`,
                    next:[{ to:'pc_t4', cond:'修正參數回授', active: !!st.metaDiagnosis }]
                  }
                ]
              },
              {
                idx:'T4', title:'本地 60Hz 執行仲裁層 (Arbiter)', sub:'EMA 平滑 + >1.2s 安全歸零', tint:'#34d399', decoupled:false,
                flowLabel:'',
                nodes:[
                  {
                    id:'pc_t4', code:'CL04', icon:'🛡️', title:'60Hz Arbiter 輸出', badge: `${st.aiFPS || 0}Hz`,
                    l1: isFresh ? `🟢 FRESH (${ageSec.toFixed(2)}s ≤ 1.2s • EMA 平滑)` : (hasChunk ? `🟠 STALE FALLBACK (${ageSec.toFixed(2)}s > 1.2s • 歸零)` : '⚪ 待命歸零'),
                    l2: `🎮 ${st.txSummary || '歸零待命'}`,
                    statText: keysArr.length ? `按鍵: ${keysArr.join(', ')}` : 'R1/步行安全閘保護中',
                    tint: isFresh ? '#34d399' : '#fb923c', active: !!st.aiRunning,
                    inText: `雲端動作塊新鮮度: ${isFresh ? 'FRESH' : 'STALE (>1.2s 歸零)'}\n年齡: ${hasChunk ? ageSec.toFixed(2) + 's' : '無'}`,
                    outText: `TX: ${st.txSummary || '歸零'}\n按鍵: ${keysArr.join(', ') || '無'}`,
                    next:[]
                  }
                ]
              }
            ];
          }

          const tg = st.moduleToggles || {};
          const fsmOn = (k) => tg[k] !== false;
          const promptBtn = s1.hudPromptBtn || 'none';
          const hasPrompt = promptBtn !== 'none';
          const aiActive = !!st.aiRunning && !s4.humanTakeover;
          const jevActive = aiActive && fsmOn('enableLocalS1Jev');
          const cloudActive = !!s2.cloudAllowed && fsmOn('enableCloudS3Auditor') && (s2.cloudCalls || 0) > 0;
          const fsmActive = aiActive && !!st.connected;
          const onFootAct = fsmOn('enableFSMOnFoot') && aiActive && br === 'on_foot_cv';
          const drivingAct = fsmOn('enableFSMDriving') && aiActive && br === 'driving';
          const reflexAct = fsmOn('enableFSMInteractQTE') && (br === 'reflex_interrupt' || !!s3.qteActive || !!s3.watchdogActive);
          const menuAct = fsmOn('enableFSMMenuCutscene') && aiActive && (br === 'menu_ocr' || br === 'cutscene_dialogue');
          const combatAct = fsmOn('enableFSMCombat') && aiActive && br === 'combat';
          const wantedAct = fsmOn('enableFSMWantedEvasion') && aiActive && br === 'wanted_evasion';
          const humanAct = br === 'human_takeover' || !!s4.humanTakeover;
          const r2GateAct = aiActive && !!s5.r2GateEnabled && (!!s5.r2Blocked || (s5.l2 || 0) > 0.02 || (s5.r2 || 0) > 0.02);
          const lstickAct = Math.abs(s5.lx || 0) > 0.031 || Math.abs(s5.ly || 0) > 0.031;
          const rstickAct = Math.abs(s5.rx || 0) > 0.031 || Math.abs(s5.ry || 0) > 0.031;
          const trigAct = (s5.l2 || 0) > 0.02 || (s5.r2 || 0) > 0.02;
          const btnAct = keysArr.length > 0;
          const anyActionOut = [
            { to:'r2Gate', cond:'R2/L2/R1 硬夾檢查', active: r2GateAct },
            { to:'lstick', cond:'左搖桿方向輸出', active: lstickAct },
            { to:'rstick', cond:'右搖桿視角/勾鎖', active: rstickAct },
            { to:'triggers', cond:'板機油門/煞車', active: trigAct },
            { to:'buttons', cond:'按鍵封包送出', active: btnAct }
          ];

          const rawStages = [
            {
              idx:'01', title:'感知匯流', sub:'ANE / CPU / VLM', tint:'#22d3ee', decoupled:false,
              flowLabel:'↓ 視覺特徵 / HUD / 音訊 / VLM 匯流至大腦',
              nodes:[
                {
                  id:'video', code:'IN01', statId:'video', icon:'📺', title:'H.264 視訊流', tint:'#22d3ee',
                  active: !!st.connected && (s1.videoFps || 0) > 0,
                  badge: `${s1.videoFps || 0} FPS`,
                  l1: s1.videoRes || '待命',
                  l2: st.connected ? 'PS5 串流零拷貝解碼' : '尚未連線 PS5',
                  inText: `連線狀態: ${st.connected ? '已連線' : '未連線'}\n解析度: ${s1.videoRes || '-'}`,
                  outText: `輸出幀率: ${s1.videoFps || 0} FPS`,
                  next:[{ to:'jevFast', cond:'零拷貝畫格特徵', active: !!st.connected && jevActive }]
                },
                {
                  id:'depth_yolo', code:'CV01', statId:'yolo', icon:'🎯', title:'Depth + YOLO (ANE)', tint:'#fb923c',
                  active: (!!s1.depthAvail && !!s1.depthEnabled) || (!!s1.yoloEnabled && (s1.yoloCount || 0) > 0),
                  badge: `${s1.yoloCount || 0}件 • D:${s1.depthHz||0}Hz`,
                  l1: s1.depthAvail ? `3D L:${s1.depthL}% C:${s1.depthC}% R:${s1.depthR}%` : 'Depth 0Hz/待命',
                  l2: `YOLO ${s1.yoloHz||0}Hz • ${s1.charDetected ? '主角在畫面中' : '無站立主角'}`,
                  inText: `狀態查表控頻: Depth ${s1.depthHz||0}Hz / YOLO ${s1.yoloHz||0}Hz`,
                  outText: `物件: ${s1.yoloCount||0} • 碰撞風險: ${s1.collision ? '高' : '安全'}`,
                  next:[
                    { to:'jevFast', cond:'物件 + 3D 開闊度', active: jevActive && ((!!s1.depthAvail && !!s1.depthEnabled) || !!s1.yoloEnabled) },
                    { to:'br_driving', cond:'E2 緊急防撞直通', active: drivingAct && !!s1.collision }
                  ]
                },
                {
                  id:'hud', code:'IN02', statId:'hud', icon:'❤️', title:'HUD / 通緝 / 互動提示', tint: hasPrompt ? '#ef4444' : '#f43f5e',
                  active: !!s1.hudActive || hasPrompt || (!!st.connected && (s1.healthPct >= 0 || s1.wantedStars > 0 || (s1.edgeThreat && s1.edgeThreat !== 'none'))),
                  badge: hasPrompt ? `⚡${promptBtn.toUpperCase()}` : starText,
                  l1: `${hpText} • 提示:${promptBtn}`,
                  l2: hasPrompt ? (s1.hudPromptText || '偵測到中間互動提示(E1)') : (s1.edgeThreat || '無邊緣威脅'),
                  inText: `合併原 HUD/通緝 + 畫面中間互動提示(QTE) ROI`,
                  outText: `血量/精力: ${hpText}\n通緝星: ${s1.wantedStars||0}★\n中間提示: ${promptBtn} (${s1.hudPromptText||'-'})`,
                  next:[
                    { to:'jevFast', cond:'血量/通緝/提示語意', active: jevActive && (!!s1.hudActive || hasPrompt) },
                    { to:'br_reflex', cond:'E1 互動/QTE 搶佔', active: hasPrompt && reflexAct }
                  ]
                },
                {
                  id:'audio', code:'IN03', statId:'audio', icon:'🔊', title:'環境音訊感知', tint:'#eab308',
                  active: !!s1.audioActive,
                  badge: audioAlert ? (s1.audioDir || '警示') : (s1.audioEnabled ? '監聽' : '靜音'),
                  l1: s1.audioSummary || '環境安靜',
                  l2: `槍聲:${s1.audioGunshot?'⚠️E3':'-'} 警笛:${s1.audioSiren?'🚨E3':'-'} 人聲:${s1.audioVoice?'🗣️':'-'}`,
                  inText: `Chiaki 48kHz 立體聲 Goertzel DFT（直通 Jev 與 E3 緊急中斷）`,
                  outText: `摘要: ${s1.audioSummary || '安靜'}\n方向: ${s1.audioDir || '無'}`,
                  next:[
                    { to:'jevFast', cond:'環境聲景語意', active: !!s1.audioActive && jevActive },
                    { to:'br_combat', cond:'E3 槍聲搶佔', active: !!s1.audioGunshot && combatAct },
                    { to:'br_wanted', cond:'E3 警笛逃逸', active: !!s1.audioSiren && wantedAct }
                  ]
                },
                {
                  id:'localVLM', code:'CV04', statId:'localVLM', icon:'👁️', title:'本地 VLM (純看圖描述)', tint:'#c084fc',
                  active: !!s2.localVLMActive,
                  badge: s2.localVLMSceneState ? `${s2.localVLMSceneState} ${Math.round(s2.localVLMMs||0)}ms` : '待命',
                  l1: s2.localVLMObs || s2.localVLMStatus || '待命中',
                  l2: `384px 純描述（不寫微目標）• 提示:${s2.localVLMCenterPrompt||'none'}`,
                  inText: `純主畫面 384px JPEG（無目標污染）`,
                  outText: `場景錨點: ${s2.localVLMSceneState||'-'}\n中間提示: ${s2.localVLMCenterPrompt||'none'}\n純描述: ${s2.localVLMObs||'尚無'}`,
                  next:[
                    { to:'jevFast', cond:'場景錨點 + 純視覺描述', active: !!s2.localVLMActive && jevActive },
                    { to:'cloudS3', cond:'Before/After 畫面記錄', active: !!s2.localVLMActive && cloudActive }
                  ]
                }
              ]
            },
            {
              idx:'02', title:'大腦整合與反思', sub:'Jev 總指揮 + Before/After', tint:'#3b82f6', decoupled:false,
              flowLabel:'↓ 鎖定 S0 狀態機 & 下發制式微目標',
              nodes:[
                {
                  id:'jevFast', code:'AI03', statId:'jevFast', icon:'⚡', title:'本地 Jev (S1 總指揮)', tint:'#3b82f6',
                  active: jevActive,
                  badge: fsmOn('enableLocalS1Jev') ? `${s3.slowMs || 0}ms` : '已關閉',
                  l1: `狀態: ${s2.committedFSM || '-'} • ${s2.committedMicroGoal || st.microGoal || '待命'}`,
                  l2: j.situation ? `認知:${j.situation} • 鍵:${j.button}` : (st.localJevHealth || '-'),
                  inText: `吃進: VLM純描述 + HUD/提示 + YOLO + 音訊 + 3s身體回報 + 上輪Before/After + 雲端建議`,
                  outText: `鎖定狀態機: ${s2.committedFSM || '-'}\n制式微目標: ${s2.committedMicroGoal || st.microGoal || '-'}\n來源: ${s2.committedSource || '-'}`,
                  next:[
                    { to:'fsm', cond:`鎖定 ${s2.committedFSM || '狀態機'}`, active: jevActive && fsmActive },
                    { to:'cloudS3', cond:'決策樣本送反思', active: jevActive && cloudActive }
                  ]
                },
                {
                  id:'cloudS3', code:'AI02', statId:'cloudS3', icon:'☁️', title:'雲端 / S2 Before→After 反思', tint:'#a855f7',
                  active: cloudActive,
                  badge: fsmOn('enableCloudS3Auditor') ? (s2.cloudAllowed ? `${s2.cloudCalls || 0} 次` : '純本地') : '已關閉',
                  l1: s2.latestTransition || s2.cloudHandling || '收集 (t秒VLM → 決策 → t+k秒VLM)',
                  l2: s2.cloudDiagnosis || '非同步反思並回授下一輪 Jev',
                  inText: `上輪對照: ${s2.latestTransition || '待收集'}\nS0身體: ${s2.s0BodySummary || '-'}`,
                  outText: `建議回授 Jev: ${s2.cloudHandling || '-'}\n診斷: ${s2.cloudDiagnosis || '-'}`,
                  next:[
                    { to:'jevFast', cond:'非同步反思回授 (Feedback)', active: cloudActive && jevActive, feedback:true }
                  ]
                }
              ]
            },
            {
              idx:'03', title:'S0 鎖定狀態機', sub:'跟 VLM 走 + E0~E3 插隊', tint:'#f97316', decoupled:false,
              flowLabel:'↓ 60Hz 控制向量送入安全硬夾與手把輸出',
              nodes:[
                {
                  id:'fsm', code:'FM00', statId:'fsm', icon:'🧭', title:'S0 鎖定器 & 3s 身體回報', tint:'#60a5fa',
                  isHub: true,
                  active: fsmActive,
                  badge: s2.committedFSM || s3.situationZh || '待命',
                  l1: `微目標: ${s2.committedMicroGoal || st.microGoal || '-'}`,
                  l2: s2.s0BodySummary || `鎖定來源: ${s2.committedSource || '-'}`,
                  inText: `大腦鎖定: ${s2.committedFSM||'-'} (${s2.committedSource||'-'})\n緊急插隊: E0手把 / E1中間提示 / E2急煞 / E3槍聲警笛`,
                  outText: `目前分支: ${s4.activeBranchZh || '-'}\n3秒回報: ${s2.s0BodySummary || '-'}`,
                  next:[
                    { to:'br_onfoot', cond:'on_foot_cv', active: onFootAct },
                    { to:'br_driving', cond:'driving', active: drivingAct },
                    { to:'br_reflex', cond:'E1 互動/QTE', active: reflexAct },
                    { to:'br_menu', cond:'menu/cutscene', active: menuAct },
                    { to:'br_combat', cond:'combat', active: combatAct },
                    { to:'br_wanted', cond:'wanted_evasion', active: wantedAct }
                  ]
                },
                { id:'br_onfoot', code:'FM01', statId:'br_onfoot', icon:'🚶', title:'步行探索 (on_foot)', tint:'#22d3ee', active: onFootAct, badge: !fsmOn('enableFSMOnFoot') ? '已關閉' : (br==='on_foot_cv'?'主控':'待機'), l1: !fsmOn('enableFSMOnFoot') ? '已永久關閉（從Jev移除）' : (br==='on_foot_cv' ? (s4.branchSummary || '步行探索') : '待機'), l2: 'Depth 5Hz / YOLO 8Hz • 禁R2', inText:'VLM鎖定 + 制式微目標', outText: br==='on_foot_cv' ? s4.branchSummary : '待機', next: anyActionOut.map(e => ({ ...e, active: onFootAct && e.active })) },
                { id:'br_driving', code:'FM02', statId:'br_driving', icon:'🚗', title:'駕駛控車 (driving)', tint:'#f97316', active: drivingAct, badge: !fsmOn('enableFSMDriving') ? '已關閉' : (br==='driving'?'主控':'待機'), l1: !fsmOn('enableFSMDriving') ? '已永久關閉（從Jev移除）' : (br==='driving' ? (s4.branchSummary || 'S0+Depth控車') : '待機'), l2: 'Depth 15Hz / YOLO 10Hz • E2急煞', inText:'GPS + Depth 3D + S0', outText: br==='driving' ? (st.drivingExplanation || s4.branchSummary) : '待機', next: anyActionOut.map(e => ({ ...e, active: drivingAct && e.active })) },
                { id:'br_reflex', code:'FM03', statId:'br_reflex', icon:'⚡', title:'互動 / QTE (E1)', tint:'#ef4444', active: reflexAct, badge: !fsmOn('enableFSMInteractQTE') ? '已關閉' : (reflexAct?'插隊中':'待機'), l1: !fsmOn('enableFSMInteractQTE') ? '已永久關閉（從Jev移除）' : (br==='reflex_interrupt' ? (s4.branchSummary || '執行互動/QTE') : '待機'), l2: 'Depth/YOLO 0Hz • 60Hz 獨佔', inText:'螢幕中間按鍵提示 / 勾鎖紅光 / 看門狗', outText: br==='reflex_interrupt' ? s4.branchSummary : '未觸發', next: anyActionOut.map(e => ({ ...e, active: reflexAct && e.active })) },
                { id:'br_menu', code:'FM04', statId:'br_menu', icon:'📋', title:'選單 / 過場靜音', tint:'#a855f7', active: menuAct, badge: !fsmOn('enableFSMMenuCutscene') ? '已關閉' : (menuAct?'主控':'待機'), l1: !fsmOn('enableFSMMenuCutscene') ? '已永久關閉（從Jev移除）' : (menuAct ? (s4.branchSummary || '選單/過場') : '待機'), l2: 'Depth/YOLO 0Hz • 防誤觸', inText:'VLM 選單/過場判定', outText: menuAct ? s4.branchSummary : '待機', next: [{ to:'buttons', cond:'選單導航鍵', active: menuAct && btnAct }] },
                { id:'br_combat', code:'FM05', statId:'br_combat', icon:'🔫', title:'戰鬥交火 (combat)', tint:'#f43f5e', active: combatAct, badge: !fsmOn('enableFSMCombat') ? '已關閉' : (combatAct?'主控':'待機'), l1: !fsmOn('enableFSMCombat') ? '已永久關閉（從Jev移除）' : (combatAct ? (s4.branchSummary || '戰鬥反應') : '待機'), l2: '預設關閉 • 可於開關啟用', inText:'槍聲偵測 + 威脅', outText: combatAct ? s4.branchSummary : '待機', next: anyActionOut.map(e => ({ ...e, active: combatAct && e.active })) },
                { id:'br_wanted', code:'FM06', statId:'br_wanted', icon:'🚓', title:'警星逃逸 (wanted)', tint:'#eab308', active: wantedAct, badge: !fsmOn('enableFSMWantedEvasion') ? '已關閉' : (wantedAct?'主控':'待機'), l1: !fsmOn('enableFSMWantedEvasion') ? '已永久關閉（從Jev移除）' : (wantedAct ? (s4.branchSummary || '甩開警車') : '待機'), l2: '預設關閉 • 可於開關啟用', inText:'通緝星數 + 警笛', outText: wantedAct ? s4.branchSummary : '待機', next: anyActionOut.map(e => ({ ...e, active: wantedAct && e.active })) }
              ]
            },
            {
              idx:'04', title:'安全硬夾與輸出', sub:'60Hz DualSense', tint:'#2dd4bf', decoupled:false,
              flowLabel:'',
              nodes:[
                { id:'br_human', code:'KY01', statId:'br_human', icon:'🎮', title:'E0 實體手把直通', tint:'#22c55e', active: humanAct, badge: s4.physicalPad ? (s4.humanTakeover ? '直通中' : '已連') : '無手把', l1: s4.humanTakeover ? '人類最高優先直通' : '待機', l2: '跳過 AI 直接送出至 PS5', inText:'DualSense 藍牙/USB', outText: s4.humanTakeover ? '直接透傳人類操作' : '待機', next:[] },
                {
                  id:'r2Gate', code:'KY02', statId:'r2Gate', icon:'🚦', title:'R2/L2/R1 防誤射硬夾', tint: s5.r2Blocked ? '#ef4444' : '#22c55e',
                  active: r2GateAct,
                  badge: s5.r2Blocked ? '攔截中' : '通過',
                  l1: s5.r2Blocked ? (s5.r2Reason || '非開車禁止 R2') : '允許油門／按鍵',
                  l2: '防止步行誤開槍與車窗 R1',
                  inText: `載具確認與戰鬥授權硬檢查`,
                  outText: s5.r2Blocked ? `已攔截: ${s5.r2Reason}` : '正常放行',
                  next:[]
                },
                {
                  id:'lstick', code:'KY03', statId:'out_lstick', icon:'🕹️', title:'左搖桿', tint:'#38bdf8',
                  active: lstickAct,
                  badge: formatStickPolar(s5.lx, s5.ly),
                  l1: `X: ${s5.lx || 0}  Y: ${s5.ly || 0} (${formatStickPolar(s5.lx, s5.ly)})`,
                  l2: `轉向套用: ${s5.appliedLx || 0}`,
                  inText: `移動 / 方向盤轉向輸出`,
                  outText: `極座標: ${formatStickPolar(s5.lx, s5.ly)}\nLX=${s5.lx || 0}, LY=${s5.ly || 0}`,
                  next:[]
                },
                {
                  id:'rstick', code:'KY04', statId:'out_rstick', icon:'🎥', title:'右搖桿', tint:'#818cf8',
                  active: rstickAct,
                  badge: formatStickPolar(s5.rx, s5.ry),
                  l1: `X: ${s5.rx || 0}  Y: ${s5.ry || 0} (${formatStickPolar(s5.rx, s5.ry)})`,
                  l2: '視角微調 / 勾鎖掃描',
                  inText: `攝影機與勾鎖控制`,
                  outText: `極座標: ${formatStickPolar(s5.rx, s5.ry)}\nRX=${s5.rx || 0}, RY=${s5.ry || 0}`,
                  next:[]
                },
                {
                  id:'triggers', code:'KY05', statId:'out_triggers', icon:'🏎️', title:'板機 (R2 / L2)', tint:'#f97316',
                  active: trigAct,
                  badge: `R2:${Math.round((s5.r2||0)*100)}%`,
                  l1: `L2 煞車: ${Math.round((s5.l2||0)*100)}%`,
                  l2: `R2 油門: ${Math.round((s5.r2||0)*100)}%`,
                  inText: `油門與煞車類比值`,
                  outText: `L2=${s5.l2 || 0}, R2=${s5.r2 || 0}`,
                  next:[]
                },
                {
                  id:'buttons', code:'KY06', statId:'out_buttons', icon:'🎮', title:'DualSense 按鍵', tint:'#22c55e',
                  active: btnAct,
                  badge: keysArr.length ? `${keysArr.length} 鍵` : '放開',
                  l1: keysArr.length ? keysArr.join(', ') : '無按鍵',
                  l2: s5.txSummary || '-',
                  inText: `60Hz Chiaki 手把封包`,
                  outText: `按鍵: ${keysArr.length ? keysArr.join(', ') : '無'}\n封包: ${s5.txSummary || '-'}`,
                  next:[]
                }
              ]
            }
          ];

          rawStages.forEach(stObj => {
            stObj.nodes.forEach(n => {
              n.statText = formatBlockStat(bs, n.statId, n.active);
            });
          });
          return rawStages;
        }

        function drawVerticalWires() {
          const svg = document.getElementById('treeWireSvg');
          const vp = document.getElementById('treeViewport');
          if (!svg || !vp) return;
          if (wireMode === 'off' || vp.style.display === 'none') {
            svg.innerHTML = '';
            return;
          }
          const vpRect = vp.getBoundingClientRect();
          if (vpRect.width < 10 || vpRect.height < 10) {
            svg.innerHTML = '';
            return;
          }
          const nodeRects = {};
          vp.querySelectorAll('.node[data-nid]').forEach(el => {
            const r = el.getBoundingClientRect();
            nodeRects[el.dataset.nid] = {
              cx: r.left - vpRect.left + r.width / 2,
              top: r.top - vpRect.top,
              bottom: r.bottom - vpRect.top,
              left: r.left - vpRect.left,
              right: r.right - vpRect.left,
              cy: r.top - vpRect.top + r.height / 2
            };
          });

          const paths = [];
          const allNodes = Object.values(lastNodesMap);
          allNodes.forEach(src => {
            const sr = nodeRects[src.id];
            if (!sr || !src.next || !src.next.length) return;
            src.next.forEach(edge => {
              const tr = nodeRects[edge.to];
              if (!tr) return;
              const isSelectedEdge = selectedNodeId && (selectedNodeId === src.id || selectedNodeId === edge.to);
              const isActive = !!edge.active;
              if (wireMode === 'active' && !isActive && !isSelectedEdge) return;

              let d = '';
              if (edge.feedback) {
                const sx = sr.left, sy = sr.cy;
                const tx = tr.right, ty = tr.cy;
                const midX = (sx + tx) / 2;
                d = `M ${sx.toFixed(1)} ${sy.toFixed(1)} C ${midX.toFixed(1)} ${(sy - 26).toFixed(1)}, ${midX.toFixed(1)} ${(ty - 26).toFixed(1)}, ${tx.toFixed(1)} ${ty.toFixed(1)}`;
              } else {
                const x1 = sr.cx, y1 = sr.bottom;
                const x2 = tr.cx, y2 = tr.top;
                const dy = Math.max(20, Math.abs(y2 - y1) * 0.52);
                d = `M ${x1.toFixed(1)} ${y1.toFixed(1)} C ${x1.toFixed(1)} ${(y1 + dy).toFixed(1)}, ${x2.toFixed(1)} ${(y2 - dy).toFixed(1)}, ${x2.toFixed(1)} ${y2.toFixed(1)}`;
              }
              const color = edge.feedback ? '#c084fc' : (src.tint || '#22d3ee');
              const op = isSelectedEdge ? 0.95 : (isActive ? 0.78 : 0.16);
              const sw = isSelectedEdge ? 2.4 : (isActive ? 1.9 : 1.1);
              const cls = `wire-path ${edge.feedback ? 'feedback' : (isActive ? 'active' : '')}`;
              if (isActive || isSelectedEdge) {
                paths.push(`<path d="${d}" fill="none" stroke="${color}" stroke-width="${(sw + 2.6).toFixed(1)}" opacity="${(op * 0.22).toFixed(2)}" stroke-linecap="round"/>`);
              }
              paths.push(`<path class="${cls}" d="${d}" stroke="${color}" stroke-width="${sw}" opacity="${op}"/>`);
              if (isActive || isSelectedEdge) {
                const dotX = edge.feedback ? tr.right : tr.cx;
                const dotY = edge.feedback ? tr.cy : tr.top;
                paths.push(`<circle cx="${dotX.toFixed(1)}" cy="${dotY.toFixed(1)}" r="3.2" fill="${color}" opacity="${op}"/>`);
              }
            });
          });
          svg.setAttribute('viewBox', `0 0 ${Math.round(vpRect.width)} ${Math.round(vpRect.height)}`);
          svg.innerHTML = paths.join('');
        }

        (function bindWireResize() {
          window.addEventListener('resize', () => requestAnimationFrame(drawVerticalWires));
          if (typeof ResizeObserver !== 'undefined') {
            const flow = document.getElementById('treeFlow');
            if (flow) {
              new ResizeObserver(() => requestAnimationFrame(drawVerticalWires)).observe(flow);
            }
          }
        })();

        function renderNextPills(node) {
          const list = node.next || [];
          if (!list.length) return `<span style="color:#64748b;font-size:11px;">終端輸出節點（直接送至 PS5 DualSense）</span>`;
          return list.map(e => {
            const target = lastNodesMap[e.to];
            const tCode = target ? target.code : e.to;
            const tTitle = target ? target.title : e.to;
            const tTint = target ? target.tint : '#22d3ee';
            return `<button class="next-pill ${e.active ? 'active' : ''}" style="--ntint:${tTint}" onclick="jumpToNode('${e.to}', event)">
              <span class="np-code">${esc(tCode)}</span>
              <span>${esc(tTitle)}</span>
              <span style="color:#94a3b8;font-weight:500;">· ${esc(e.cond)}</span>
            </button>`;
          }).join('');
        }

        function renderRouteBar(stages) {
          const bar = document.getElementById('treeRouteBar');
          if (!bar) return;
          const chips = [];
          stages.forEach((st) => {
            const actNodes = st.nodes.filter(n => n.active);
            if (!actNodes.length) return;
            const pick = actNodes.slice(0, 2);
            const groupHtml = pick.map(n =>
              `<span class="route-chip" style="--rtint:${n.tint}" onclick="jumpToNode('${n.id}', event)"><span class="rc-code">${esc(n.code)}</span>${esc(n.title)}</span>`
            ).join('');
            const more = actNodes.length > 2 ? `<span style="color:#64748b;font-size:10px;">+${actNodes.length - 2}</span>` : '';
            chips.push(groupHtml + more);
          });
          const html = chips.length
            ? `<span style="color:#64748b;font-weight:800;margin-right:2px;">即時流向:</span>` + chips.join(`<span class="route-sep">↓</span>`)
            : `<span style="color:#64748b;">⏸ 目前待機中（無啟用決策路徑）</span>`;
          if (bar.dataset.lastHtml !== html) {
            bar.dataset.lastHtml = html;
            bar.innerHTML = html;
          }
        }

        function renderTree() {
          const treeEnabled = !(state && state.moduleToggles && state.moduleToggles.enableDecisionTreeUI === false);
          const vpEl = document.getElementById('treeViewport');
          const rbEl = document.getElementById('treeRouteBar');
          const disEl = document.getElementById('treeDisabledBanner');
          const btnOff = document.getElementById('btnTreePermOff');
          if (vpEl) vpEl.style.display = treeEnabled ? '' : 'none';
          if (rbEl) rbEl.style.display = treeEnabled ? '' : 'none';
          if (disEl) disEl.style.display = treeEnabled ? 'none' : 'flex';
          if (btnOff) btnOff.textContent = treeEnabled ? '🚫 永久關閉決策樹' : '🌳 開啟決策樹';
          if (!treeEnabled) return;

          const treePanel = document.querySelector('[data-mpanel="tree"]');
          if (treePanel && !treePanel.classList.contains('m-active')) return;

          const stages = buildStages(state);
          lastStagesCache = stages;
          lastNodesMap = {};
          stages.forEach(st => st.nodes.forEach(n => { lastNodesMap[n.id] = n; }));
          renderRouteBar(stages);

          let html = '';
          stages.forEach((st, idx) => {
            const activeCnt = st.nodes.filter(n => n.active).length;
            const visibleNodes = activeOnly ? st.nodes.filter(n => n.active || n.id === selectedNodeId) : st.nodes;
            const list = visibleNodes.length ? visibleNodes : [st.nodes[0]];
            html += `<div class="stage-band ${st.decoupled ? 'decoupled' : ''}" style="--stint:${st.tint}">
              <div class="stage-head">
                <span class="stage-idx" style="background:${st.tint}">${st.idx}</span>
                <span class="stage-name">${esc(st.title)}</span>
                <span class="stage-count ${activeCnt > 0 ? 'has-active' : ''}">${activeCnt}/${st.nodes.length} 啟用</span>
                <span class="stage-sub">${esc(st.sub)}</span>
              </div>
              <div class="stage-nodes-grid">`;
            list.forEach(n => {
              const isSel = selectedNodeId === n.id;
              const cls = `node ${n.active ? 'active' : ''} ${isSel ? 'selected' : ''} ${n.isHub ? 'stage-hub' : ''}`;
              const bar = (typeof n.progress === 'number')
                ? `<div class="node-bar"><i style="width:${Math.max(0, Math.min(100, Math.round(n.progress*100)))}%"></i></div>`
                : '';
              const nextCnt = (n.next || []).filter(e => e.active).length;
              const nextBadge = (n.next && n.next.length)
                ? `<span class="node-next-cnt">↓ ${nextCnt}/${n.next.length}</span>`
                : `<span class="node-next-cnt">OUT</span>`;
              const inlineIO = isSel
                ? `<div class="node-inline-io">
                     <div class="io-mini mono"><b>📥 輸入 / 狀態 (Input)</b>${esc(n.inText).replace(/\\n/g, '<br>')}</div>
                     <div class="io-mini mono"><b>📤 輸出 / 決策 (Output)</b>${esc(n.outText).replace(/\\n/g, '<br>')}</div>
                     <div class="io-mini"><b>🔀 接續節點 (Next Nodes)</b>${renderNextPills(n)}</div>
                   </div>`
                : '';
              const topPort = idx > 0 ? '<span class="node-port in"></span>' : '';
              const botPort = idx < stages.length - 1 ? '<span class="node-port out"></span>' : '';
              html += `<div class="${cls}" data-nid="${n.id}" style="--ntint:${n.tint}" onclick="selectNode('${n.id}')">
                ${topPort}${botPort}
                <div class="node-top">
                  <div class="node-title"><span class="node-code">${esc(n.code || '')}</span><span>${n.icon}</span><span>${esc(n.title)}</span></div>
                  <span class="node-badge">${esc(n.badge)}</span>
                </div>
                <div class="node-l1">${esc(n.l1)}</div>
                <div class="node-l2">${esc(n.l2)}</div>
                <div class="node-foot">
                  <div class="node-stat">${esc(n.statText)}</div>
                  ${nextBadge}
                </div>
                ${bar}
                ${inlineIO}
              </div>`;
            });
            html += `</div></div>`;
            if (idx < stages.length - 1) {
              const nextSt = stages[idx + 1];
              const nextActive = nextSt.nodes.some(n => n.active);
              const flowActive = activeCnt > 0 && nextActive;
              const pillCls = `stage-conn-pill ${nextSt.decoupled ? 'decoupled' : (flowActive ? 'active' : '')}`;
              html += `<div class="stage-connector">
                <span class="${pillCls}" style="--ctint:${st.tint}">${esc(st.flowLabel || '↓')}</span>
              </div>`;
            }
          });
          const treeEl = document.getElementById('treeFlow');
          if (treeEl && treeEl.dataset.lastHtml !== html) {
            treeEl.dataset.lastHtml = html;
            treeEl.innerHTML = html;
            requestAnimationFrame(drawVerticalWires);
          }
          updateInspector();
        }

        function updateInspector() {
          const box = document.getElementById('inspector');
          if (!selectedNodeId || !lastNodesMap[selectedNodeId]) {
            box.classList.remove('open');
            return;
          }
          const n = lastNodesMap[selectedNodeId];
          document.getElementById('inspTitle').textContent = `[${n.code || '-'}] ${n.icon} ${n.title}（${n.badge} • ${n.statText}）`;
          document.getElementById('inspIn').innerHTML = esc(n.inText).replace(/\\n/g, '<br>');
          document.getElementById('inspOut').innerHTML = esc(n.outText).replace(/\\n/g, '<br>');
          const inspNext = document.getElementById('inspNext');
          if (inspNext) inspNext.innerHTML = renderNextPills(n);
          box.classList.add('open');
        }

        let streamEpoch = 0;
        let statusInFlight = false;
        let h264Abort = null;
        let h264Decoder = null;
        let h264ActiveCanvasId = null;
        let h264FallbackToMjpeg = false;
        let h264FrameCount = 0;
        let h264FpsLastTs = performance.now();

        function detachStreamImg(el) {
          if (!el) return;
          if (el.dataset.streaming) {
            delete el.dataset.streaming;
            el.removeAttribute('src');
          }
        }

        function attachStreamImg(el) {
          if (!el || el.dataset.streaming) return;
          el.style.display = '';
          el.dataset.streaming = '1';
          el.onerror = () => {
            delete el.dataset.streaming;
          };
          el.src = '/api/stream.mjpg?s=' + (++streamEpoch);
        }

        function stopH264Stream() {
          if (h264Abort) { try { h264Abort.abort(); } catch (_) {} h264Abort = null; }
          if (h264Decoder) { try { h264Decoder.close(); } catch (_) {} h264Decoder = null; }
          h264ActiveCanvasId = null;
        }

        async function startH264Stream(canvasEl, imgEl) {
          if (!canvasEl) return;
          if (h264ActiveCanvasId === canvasEl.id && h264Abort) return;
          stopH264Stream();
          detachStreamImg(imgEl);
          h264ActiveCanvasId = canvasEl.id;
          const ac = new AbortController();
          h264Abort = ac;
          const ctx = canvasEl.getContext('2d', { alpha: false, desynchronized: true });
          let waitingKey = true;
          let frameTsUs = 0;
          let pendingFrame = null;
          let rafScheduled = false;

          function paintLatestFrame() {
            rafScheduled = false;
            const frame = pendingFrame;
            pendingFrame = null;
            if (!frame) return;
            if (canvasEl.width !== frame.displayWidth || canvasEl.height !== frame.displayHeight) {
              canvasEl.width = frame.displayWidth;
              canvasEl.height = frame.displayHeight;
            }
            if (canvasEl.style.display === 'none') {
              canvasEl.style.display = 'block';
              if (imgEl) imgEl.style.display = 'none';
            }
            ctx.drawImage(frame, 0, 0);
            frame.close();
            h264FrameCount++;
            const now = performance.now();
            if (now - h264FpsLastTs >= 1000) {
              const fps = Math.round(h264FrameCount * 1000 / (now - h264FpsLastTs));
              const vt = document.getElementById('videoTitle');
              if (vt) vt.textContent = `📺 PS5 即時畫面 (⚡ H.264 ${fps} fps)`;
              h264FrameCount = 0;
              h264FpsLastTs = now;
            }
          }

          try {
            const resp = await fetch('/api/stream.h264?s=' + (++streamEpoch), { signal: ac.signal, cache: 'no-store' });
            if (!resp.ok || resp.status === 204 || !resp.body) {
              throw new Error('H264 HTTP ' + resp.status);
            }
            const codecStr = resp.headers.get('X-H264-Codec') || 'avc1.4d0028';
            const dec = new VideoDecoder({
              output: (frame) => {
                if (pendingFrame) { try { pendingFrame.close(); } catch (_) {} }
                pendingFrame = frame;
                if (!rafScheduled) {
                  rafScheduled = true;
                  requestAnimationFrame(paintLatestFrame);
                }
              },
              error: (err) => {
                console.warn('WebCodecs decode error, falling back to MJPEG:', err);
                h264FallbackToMjpeg = true;
                stopH264Stream();
                syncLiveStream();
              }
            });
            dec.configure({ codec: codecStr, optimizeForLatency: true, hardwareAcceleration: 'prefer-hardware' });
            h264Decoder = dec;

            const reader = resp.body.getReader();
            let buf = new Uint8Array(0);
            while (!ac.signal.aborted) {
              const { value, done } = await reader.read();
              if (done) break;
              if (!value || !value.length) continue;
              const next = new Uint8Array(buf.length + value.length);
              next.set(buf, 0);
              next.set(value, buf.length);
              buf = next;

              while (buf.length >= 5) {
                const isKey = buf[0] === 1;
                const len = ((buf[1] << 24) | (buf[2] << 16) | (buf[3] << 8) | buf[4]) >>> 0;
                if (len === 0 || len > 4_000_000) { throw new Error('Invalid H264 frame len ' + len); }
                if (buf.length < 5 + len) break;
                const payload = buf.subarray(5, 5 + len);
                buf = buf.subarray(5 + len);
                if (waitingKey) {
                  if (!isKey) continue;
                  waitingKey = false;
                }
                if (dec.state === 'configured') {
                  if (dec.decodeQueueSize > 8 && !isKey) {
                    waitingKey = true;
                    continue;
                  }
                  frameTsUs += 16667;
                  dec.decode(new EncodedVideoChunk({
                    type: isKey ? 'key' : 'delta',
                    timestamp: frameTsUs,
                    data: payload
                  }));
                }
              }
            }
          } catch (e) {
            if (!ac.signal.aborted) {
              console.warn('H264 stream fallback:', e);
              h264FallbackToMjpeg = true;
              stopH264Stream();
              syncLiveStream();
            }
          }
        }

        function syncLiveStream() {
          const enabled = !document.hidden && !!(state && state.connected && state.webLiveEnabled === true);
          const isMobile = window.innerWidth < 960;
          const deskEl = document.getElementById('ps5Img');
          const mobEl = document.getElementById('mDockImg');
          const deskCanvas = document.getElementById('ps5Canvas');
          const mobCanvas = document.getElementById('mDockCanvas');
          const deskHidden = document.getElementById('desktopVideoDock')?.classList.contains('hidden');
          const wantDesktop = enabled && !isMobile && !deskHidden;
          const wantMobile = enabled && isMobile && mobileVideoMode !== 'hide';
          const canH264 = !h264FallbackToMjpeg && typeof window.VideoDecoder === 'function' && typeof window.EncodedVideoChunk === 'function';

          if (!wantDesktop && !wantMobile) {
            stopH264Stream();
            detachStreamImg(deskEl);
            detachStreamImg(mobEl);
            return;
          }

          if (canH264) {
            if (wantDesktop) {
              detachStreamImg(mobEl);
              if (mobCanvas) mobCanvas.style.display = 'none';
              startH264Stream(deskCanvas, deskEl);
            } else if (wantMobile) {
              detachStreamImg(deskEl);
              if (deskCanvas) deskCanvas.style.display = 'none';
              startH264Stream(mobCanvas, mobEl);
            }
          } else {
            stopH264Stream();
            if (deskCanvas) deskCanvas.style.display = 'none';
            if (mobCanvas) mobCanvas.style.display = 'none';
            const vt = document.getElementById('videoTitle');
            if (vt) vt.textContent = '📺 PS5 即時畫面 (MJPEG)';
            if (wantDesktop) attachStreamImg(deskEl); else detachStreamImg(deskEl);
            if (wantMobile) attachStreamImg(mobEl); else detachStreamImg(mobEl);
          }
        }
        function refreshImages() { syncLiveStream(); }
        document.addEventListener('visibilitychange', syncLiveStream);
        window.addEventListener('resize', syncLiveStream);

        let intentTraceFilter = 'all';
        async function runVLMMapSearch(preset) {
          const inp = document.getElementById('mapSearchInput');
          const target = (preset || (inp ? inp.value : '') || '').trim();
          if (!target) return;
          if (inp && preset) inp.value = preset;
          try {
            await fetch('/api/map_search', { method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({ target, autoClose: true }) });
          } catch (e) {}
        }
        async function startVLMCatalogScan() {
          try { await fetch('/api/map_catalog_scan', { method:'POST' }); } catch (e) {}
        }
        async function stopVLMMapSearch() {
          try { await fetch('/api/map_search_stop', { method:'POST' }); } catch (e) {}
        }
        function renderVLMMapSearch(ms, cats, cnt) {
          const badge = document.getElementById('vlmCatalogBadge');
          if (badge) badge.textContent = `${cats} 大類 / ${cnt} 商店圖示`;
          const stopBtn = document.getElementById('btnStopMapSearch');
          if (stopBtn) stopBtn.style.display = ms.isRunning ? '' : 'none';
          const sum = document.getElementById('vlmMapSearchSummary');
          if (sum && (ms.resultSummary || ms.isRunning)) {
            const prog = ms.isRunning ? `⏳ [${ms.stepCount}/${ms.maxSteps}] ${ms.phaseZh}｜${ms.resolvedLabel}｜${ms.lastVLMObservation || ''}` : (ms.resultSummary || '');
            sum.textContent = prog;
          }
          const box = document.getElementById('vlmMapSearchSteps');
          const steps = ms.steps || [];
          if (box && steps.length) {
            const html = steps.slice().reverse().map(s => `<div class="mono" style="font-size:10.5px;padding:4px 7px;border-radius:6px;background:rgba(15,23,42,.55);border:1px solid rgba(148,163,184,.16);"><span style="color:var(--cyan)">#${s.id} [${s.t}s]</span> <span style="color:var(--amber)">${esc(s.act)}</span> <span style="color:var(--green)">${esc(s.cat || '-')}</span> → ${esc(s.reason)} <span style="color:var(--muted)">(${s.ms}ms)</span></div>`).join('');
            if (box.dataset.lastHtml !== html) { box.dataset.lastHtml = html; box.innerHTML = html; }
          }
        }
        let lastFlashKey = '';
        function renderActionChain(ac) {
          if (!ac) return;
          const modeEl = document.getElementById('acGoalMode');
          const goalEl = document.getElementById('acGoalText');
          const stepPill = document.getElementById('acStepPill');
          const stepsEl = document.getElementById('acSteps');
          const pipeEl = document.getElementById('acPipe');
          const flashEl = document.getElementById('acFlash');
          if (modeEl) modeEl.textContent = ac.goalModeZh || '🧭 動作鏈';
          if (goalEl) {
            const stg = ac.shortTermGoal || '自由探索';
            const mg = ac.microGoal ? ` ｜ 微目標：${ac.microGoal}` : '';
            goalEl.textContent = `🎯 ${stg}${mg}`;
          }
          if (stepPill) {
            const cur = Math.min((ac.currentStepIndex || 0) + 1, Math.max(1, ac.totalSteps || 1));
            stepPill.textContent = ac.isPreempted ? `⚡ 插隊中 (${cur}/${ac.totalSteps || 1})` : `步進 ${cur}/${ac.totalSteps || 1}`;
            stepPill.style.color = ac.isPreempted ? '#fb923c' : '#facc15';
          }
          const steps = ac.steps || [];
          if (stepsEl) {
            const stepsHtml = steps.map((s, idx) => {
              const icon = s.status === 'preempted' ? '⚡' : (s.status === 'active' ? '▶' : (s.status === 'done' ? '✓' : '○'));
              const box = `<div class="ac-step ${esc(s.status)}" title="${esc(s.intentId)}">
                <div class="ac-step-top"><span>${icon} ${esc(s.titleZh)}</span><span class="ac-step-type">${esc(s.s0Type)}</span></div>
                <div class="ac-step-det">${esc(s.detailZh || s.intentId)}</div>
              </div>`;
              return idx < steps.length - 1 ? `${box}<span class="ac-arrow">→</span>` : box;
            }).join('');
            if (stepsEl.dataset.lastHtml !== stepsHtml) {
              stepsEl.dataset.lastHtml = stepsHtml;
              stepsEl.innerHTML = stepsHtml;
            }
          }
          const tintMap = { cyan:'#22d3ee', blue:'#60a5fa', orange:'#fb923c', red:'#f87171', purple:'#c084fc', green:'#4ade80', gray:'#64748b' };
          const pipe = ac.pipelineStages || [];
          if (pipeEl) {
            const pipeHtml = pipe.map(st => {
              const col = tintMap[st.tint] || '#22d3ee';
              return `<div class="ac-stage ${st.active ? 'on' : ''}" style="--stcol:${col}">
                <div class="ac-st-top"><span class="ac-dot"></span><span>${esc(st.code)} ${esc(st.titleZh)}</span></div>
                <div class="ac-st-val">${esc(st.valueZh)}</div>
              </div>`;
            }).join('');
            if (pipeEl.dataset.lastHtml !== pipeHtml) {
              pipeEl.dataset.lastHtml = pipeHtml;
              pipeEl.innerHTML = pipeHtml;
            }
          }
          if (flashEl) {
            const ageStr = (typeof ac.lastTransitionAgeSec === 'number' && ac.lastTransitionAgeSec >= 0)
              ? ` (${Number(ac.lastTransitionAgeSec).toFixed(1)}s前)` : '';
            const key = `${ac.lastTransitionSource}|${ac.lastTransitionSummary}|${ac.lastTransitionReason}`;
            const html = `<span class="mono" style="color:var(--orange);font-weight:800;">🔄 最新切換 [${esc(ac.lastTransitionSource || '-')}]${esc(ageStr)}：</span>
              <span class="mono" style="color:#fde047;font-weight:700;">${esc(ac.lastTransitionSummary || '-')}</span>
              ${ac.lastTransitionReason ? `<span style="color:#e2e8f0;">— ${esc(ac.lastTransitionReason)}</span>` : ''}`;
            if (flashEl.dataset.lastHtml !== html) {
              flashEl.dataset.lastHtml = html;
              flashEl.innerHTML = html;
              if (lastFlashKey && lastFlashKey !== key) {
                flashEl.classList.add('pulse');
                setTimeout(() => flashEl.classList.remove('pulse'), 550);
              }
              lastFlashKey = key;
            }
          }
        }

        function setIntentFilter(f) {
          intentTraceFilter = f;
          if (state) renderIntentTrace(state.recentIntentEvents || [], state.intentTraceLogPath || '');
        }
        function renderIntentTrace(events, logPath) {
          const pathEl = document.getElementById('intentTracePath');
          const cntEl = document.getElementById('intentTraceCount');
          const listEl = document.getElementById('intentTraceList');
          if (!listEl) return;
          if (pathEl && logPath) pathEl.textContent = `📄 JSONL 紀錄檔：${logPath}（API: /api/intent_trace）`;
          const filtered = (events || []).filter(ev => {
            if (intentTraceFilter === 'major') return (ev.changedFields || []).some(c => c === 'domain' || c === 'intent' || c === 'gate' || c === 'branch');
            if (intentTraceFilter === 's005') return String(ev.triggerSource || '').includes('S005');
            return true;
          });
          if (cntEl) cntEl.textContent = `${filtered.length} 筆`;
          if (!filtered.length) return;
          const esc = s => String(s ?? '').replace(/[&<>]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]));
          listEl.innerHTML = filtered.slice(0, 25).map(ev => {
            const isHB = ev.eventType === 'heartbeat';
            const s = ev.sensors || {};
            const ch = (ev.changedFields || []).join(',');
            const borderCol = isHB ? 'rgba(148,163,184,.25)' : (String(ev.triggerSource || '').includes('S005') ? 'rgba(249,115,22,.6)' : 'rgba(56,189,248,.45)');
            const diffTags = [];
            if ((ev.changedFields || []).includes('domain')) diffTags.push(`<span style="color:#facc15">大類: ${esc(ev.fromDomain)} → ${esc(ev.toDomain)}</span>`);
            if ((ev.changedFields || []).includes('intent')) diffTags.push(`<span style="color:#38bdf8">意圖: ${esc(ev.fromIntent)} → ${esc(ev.toIntent)}</span>`);
            if ((ev.changedFields || []).includes('branch')) diffTags.push(`<span style="color:#c084fc">分支: ${esc(ev.fromBranch)} → ${esc(ev.toBranch)}</span>`);
            if ((ev.changedFields || []).includes('action')) diffTags.push(`<span style="color:#4ade80">動作: ${esc(ev.fromAction)} → ${esc(ev.toAction)}</span>`);
            if ((ev.changedFields || []).includes('gate')) diffTags.push(`<span style="color:#fb7185">安全閘: ${esc(ev.fromGate)} → ${esc(ev.toGate)}</span>`);
            const headLine = diffTags.length ? diffTags.join(' · ') : `<span style="color:var(--muted)">心跳維持：${esc(ev.toDomain)} / ${esc(ev.toIntent)}</span>`;
            const gpsStr = (s.gpsDistanceMeters && s.gpsDistanceMeters > 0) ? `${Math.round(s.gpsDistanceMeters)}m` : '-';
            return `<div style="background:rgba(15,23,42,.72);border:1px solid ${borderCol};border-radius:9px;padding:7px 9px;font-size:11px;">
              <div style="display:flex;justify-content:space-between;gap:8px;flex-wrap:wrap;margin-bottom:3px;">
                <span class="mono" style="color:var(--cyan);font-weight:700;">#${ev.id} t=${Number(ev.elapsedSec||0).toFixed(1)}s (${esc(ev.timestamp)})</span>
                <span class="pill" style="padding:1px 7px;font-size:10px;color:#fbbf24;">${esc(ev.triggerSource)}${ch ? ' · ' + esc(ch) : ''}</span>
              </div>
              <div class="mono" style="font-size:11px;margin-bottom:3px;">${headLine}</div>
              <div style="color:#e2e8f0;margin-bottom:3px;">💡 <b>原因：</b>${esc(ev.reasonZh)}</div>
              <div class="mono" style="font-size:10px;color:var(--muted);">📊 Depth=${s.depthL}/${s.depthC}/${s.depthR}% · ★=${s.wantedStars}(${esc(s.starState)}) · Heat=${esc(s.heatFlags)} · Comp=${esc(s.compassCardinal||'-')}(${s.compassHeadingDeg}°) · GPS=${gpsStr} · diff=${s.pixelDiff} · TX: ${esc(s.txSummary)}</div>
            </div>`;
          }).join('');
        }

        async function pollStatus() {
          if (statusInFlight) return;
          statusInFlight = true;
          try {
            const r = await fetch('/api/status');
            state = await r.json();
            const t = state.tree || {};
            const s1 = t.s1 || {};
            const s4 = t.s4 || {};

            document.getElementById('statConn').textContent = state.connected ? '🟢 已連線' : (state.connecting ? '🟡 連線中' : '⚪ 未連線');
            document.getElementById('statFps').textContent = state.webLiveEnabled === false
              ? `⏸ 網頁串流已暫停 • AI ${state.aiFPS || 0}`
              : `${state.videoFPS || 0} FPS • AI ${state.aiFPS || 0}`;
            document.getElementById('statBranch').textContent = s4.activeBranchZh || '待命';
            document.getElementById('statJev').textContent = `Jev: ${state.localJevHealth || '-'}`;
            document.getElementById('treeRoutePill').textContent = `路由: ${state.activeRoute || '-'}`;
            document.getElementById('mQuickOut').textContent = s4.activeBranchZh || state.decisionSource || '待命';

            document.getElementById('resText').textContent = state.videoRes || '-';
            const btnConn = document.getElementById('btnConn');
            btnConn.textContent = state.connected ? '斷線' : '⚡ 連線';
            btnConn.className = state.connected ? 'gray' : 'green';
            const btnAI = document.getElementById('btnAI');
            btnAI.textContent = state.aiRunning ? '■ 停止 AI' : '▶ 開始 AI';
            btnAI.className = state.aiRunning ? 'red' : '';
            document.getElementById('btnLive').textContent = state.liveControl ? '🟢 LIVE' : '⚪ SHADOW';
            document.getElementById('btnMeta').textContent = state.metaEnabled ? '🧠 Meta 開' : '🧠 Meta 關';
            if (state.moduleToggles) renderModuleToggles(state.moduleToggles);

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
            const depthEl = document.getElementById('depthText');
            if (depthEl) depthEl.textContent = d.available ? `L:${d.left}% C:${d.center}% R:${d.right}% (${d.ms}ms)` : '待命';
            renderActionChain(state.actionChain);
            renderIntentTrace(state.recentIntentEvents || [], state.intentTraceLogPath || '');
            syncLiveGamepadState((state.tree || {}).s5);
            renderVLMMapSearch(state.mapSearch || {}, state.mapCatalogCategories || 9, state.mapCatalogCount || 0);
            syncLiveStream();

            const isMobView = window.innerWidth < 960;
            const hudVisible = !isMobView || document.querySelector('[data-mpanel="hud"]')?.classList.contains('m-active');
            const timelineVisible = !isMobView || document.querySelector('[data-mpanel="timeline"]')?.classList.contains('m-active');
            if (hudVisible) {
              // HUD Chips (diffed to avoid mobile DOM churn)
              const hudEl = document.getElementById('hudChips');
              const hudHtml = [
                { k:'血量(3格量化) / 精力', v: `${(typeof s1.healthBars === 'number' && s1.healthBars >= 0) ? `${'■'.repeat(Math.min(3, s1.healthBars))}${'□'.repeat(Math.max(0, (s1.healthMaxBars || 2) - s1.healthBars))} ${s1.healthBars}/${s1.healthMaxBars}格 (${Number(s1.healthBarsFloat || 0).toFixed(1)}格${s1.healthCritical ? ' 紅血' : ''})` : '滿血(HUD隱藏)'} / ${s1.staminaPct >= 0 ? s1.staminaPct + '%' : '-'}` },
                { k:'通緝星數', v: s1.wantedStars > 0 ? '★'.repeat(Math.min(6, s1.wantedStars)) : '0 ★' },
                { k:'GPS 導航', v: s1.minimapHasDest ? (s1.minimapDest || '有路線') : '無導航' },
                { k:'環境音訊', v: s1.audioSummary || '安靜' },
                { k:'3D 暢通 (L/C/R)', v: d.available ? `${d.left}/${d.center}/${d.right}%` : '待命' },
                { k:'Swift S0', v: `${s1.s0Mode || '-'} (${s1.s0Conf || 0}%)` }
              ].map(c => `<div class="hud-chip"><div class="k">${esc(c.k)}</div><div class="v">${esc(c.v)}</div></div>`).join('');
              if (hudEl && hudEl.dataset.lastHtml !== hudHtml) {
                hudEl.dataset.lastHtml = hudHtml;
                hudEl.innerHTML = hudHtml;
              }

              const j = state.jev || {};
              document.getElementById('jevBox').textContent = j.situation
                ? `⚡ Jev: [${j.scene || '-'}] ${j.situation} → ${j.intent} (${j.throttle}/${j.steer}/${j.button})`
                : '⚡ Jev: 待命中';

              const objs = state.objects || [];
              const objEl = document.getElementById('objBox');
              const objHtml = objs.length
                ? objs.map(o => `<span class="obj-tag">${esc(o.label)} ${o.conf}% ${esc(o.zone)} ${esc(o.dist)}(${o.depthPct}%)</span>`).join('')
                : '<span class="mono" style="font-size:11.5px;color:#64748b">無偵測物件</span>';
              if (objEl && objEl.dataset.lastHtml !== objHtml) {
                objEl.dataset.lastHtml = objHtml;
                objEl.innerHTML = objHtml;
              }
            }
            if (timelineVisible) {
              const tl = state.timeline || [];
              const tlEl = document.getElementById('tlBox');
              const tlHtml = tl.map(e =>
                `<div class="tl-row"><span style="color:#64748b">${esc(e.ts)}</span><span class="tl-src">${esc(e.src)}</span><span>${esc(e.detail)}</span></div>`
              ).join('');
              if (tlEl && tlEl.dataset.lastHtml !== tlHtml) {
                tlEl.dataset.lastHtml = tlHtml;
                tlEl.innerHTML = tlHtml;
              }
            }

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
          } catch(e) {} finally {
            statusInFlight = false;
          }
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
        }, 1000);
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
