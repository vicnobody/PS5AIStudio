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
    private var cachedV3DepthJPEG: (data: Data, ts: TimeInterval, imageID: ObjectIdentifier)?
    private var cachedV3SemSegJPEG: (data: Data, ts: TimeInterval, imageID: ObjectIdentifier)?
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

        if (method == "GET" || method == "HEAD") && (path == "/" || path == "/index.html" || path == "/debug") {
            let location = Self.gatewayRedirectURL(headerText: headerText, rawPath: rawPath)
            sendRedirect(connection, location: location, headOnly: method == "HEAD")
            return
        }

        // MARK: - Self-Documenting API Help (`/help`, `/help/control`, `/help/fsm`, `/help/status`)

        if method == "GET" && (path == "/help" || path == "/help/") {
            let wantsJSON = rawPath.lowercased().contains("format=json") || headerText.lowercased().contains("accept: application/json")
            if wantsJSON {
                let data = (try? JSONSerialization.data(withJSONObject: WebControllerHelpDocs.indexJSON(port: port), options: [.prettyPrinted])) ?? Data("{\"ok\":true}".utf8)
                sendResponse(connection, status: "200 OK", contentType: "application/json; charset=utf-8", body: data)
            } else {
                sendResponse(connection, status: "200 OK", contentType: "text/markdown; charset=utf-8", body: Data(WebControllerHelpDocs.indexMarkdown(port: port).utf8))
            }
            return
        }

        if method == "GET" && (path == "/help/control" || path == "/help/control/") {
            let wantsJSON = rawPath.lowercased().contains("format=json") || headerText.lowercased().contains("accept: application/json")
            if wantsJSON {
                let data = (try? JSONSerialization.data(withJSONObject: WebControllerHelpDocs.controlJSON(port: port), options: [.prettyPrinted])) ?? Data("{\"ok\":true}".utf8)
                sendResponse(connection, status: "200 OK", contentType: "application/json; charset=utf-8", body: data)
            } else {
                sendResponse(connection, status: "200 OK", contentType: "text/markdown; charset=utf-8", body: Data(WebControllerHelpDocs.controlMarkdown(port: port).utf8))
            }
            return
        }

        if method == "GET" && (path == "/help/fsm" || path == "/help/fsm/") {
            let wantsJSON = rawPath.lowercased().contains("format=json") || headerText.lowercased().contains("accept: application/json")
            if wantsJSON {
                let data = (try? JSONSerialization.data(withJSONObject: WebControllerHelpDocs.fsmJSON(port: port), options: [.prettyPrinted])) ?? Data("{\"ok\":true}".utf8)
                sendResponse(connection, status: "200 OK", contentType: "application/json; charset=utf-8", body: data)
            } else {
                sendResponse(connection, status: "200 OK", contentType: "text/markdown; charset=utf-8", body: Data(WebControllerHelpDocs.fsmMarkdown(port: port).utf8))
            }
            return
        }

        if method == "GET" && (path == "/help/status" || path == "/help/status/") {
            let wantsJSON = rawPath.lowercased().contains("format=json") || headerText.lowercased().contains("accept: application/json")
            if wantsJSON {
                let data = (try? JSONSerialization.data(withJSONObject: WebControllerHelpDocs.statusJSON(port: port), options: [.prettyPrinted])) ?? Data("{\"ok\":true}".utf8)
                sendResponse(connection, status: "200 OK", contentType: "application/json; charset=utf-8", body: data)
            } else {
                sendResponse(connection, status: "200 OK", contentType: "text/markdown; charset=utf-8", body: Data(WebControllerHelpDocs.statusMarkdown(port: port).utf8))
            }
            return
        }

        // MARK: - Public Web DualSense Controller API (`/api/control`)

        if method == "GET" && path == "/api/control/status" {
            Task { @MainActor [weak self] in
                guard let self, let model = self.model else {
                    self?.sendResponse(connection, status: "503 Service Unavailable", contentType: "application/json", body: Data("{\"ok\":false}".utf8))
                    return
                }
                var payload = model.webControllerStatusDictionary()
                payload["ok"] = true
                let data = (try? JSONSerialization.data(withJSONObject: payload)) ?? Data("{\"ok\":true}".utf8)
                self.sendResponse(connection, status: "200 OK", contentType: "application/json; charset=utf-8", body: data)
            }
            return
        }

        if (method == "POST" && path == "/api/control/release") || (method == "DELETE" && path == "/api/control") {
            Task { @MainActor [weak self] in
                guard let self, let model = self.model else {
                    self?.sendResponse(connection, status: "503 Service Unavailable", contentType: "application/json", body: Data("{\"ok\":false}".utf8))
                    return
                }
                model.releaseAllManualControls()
                var payload = model.webControllerStatusDictionary()
                payload["ok"] = true
                payload["released"] = true
                let data = (try? JSONSerialization.data(withJSONObject: payload)) ?? Data("{\"ok\":true}".utf8)
                self.sendResponse(connection, status: "200 OK", contentType: "application/json; charset=utf-8", body: data)
            }
            return
        }

        if method == "POST" && path == "/api/control" {
            let json = (try? JSONSerialization.jsonObject(with: body) as? [String: Any]) ?? [:]
            let mode = ((json["mode"] as? String) ?? "replace").lowercased()
            let replace = (mode != "append")
            let rawDur = (json["duration"] as? NSNumber)?.doubleValue ?? (json["durationSec"] as? NSNumber)?.doubleValue

            Task { @MainActor [weak self] in
                guard let self, let model = self.model else {
                    self?.sendResponse(connection, status: "503 Service Unavailable", contentType: "application/json", body: Data("{\"ok\":false}".utf8))
                    return
                }
                if let rawDur, rawDur <= 0, json["steps"] == nil {
                    model.releaseAllManualControls()
                    var payload = model.webControllerStatusDictionary()
                    payload["ok"] = true
                    payload["released"] = true
                    let data = (try? JSONSerialization.data(withJSONObject: payload)) ?? Data("{\"ok\":true}".utf8)
                    self.sendResponse(connection, status: "200 OK", contentType: "application/json; charset=utf-8", body: data)
                    return
                }
                var steps: [WebControllerStep] = []
                if let rawSteps = json["steps"] as? [[String: Any]], !rawSteps.isEmpty {
                    steps = rawSteps.map { WebControllerStep.parse(from: $0) }
                } else {
                    steps = [WebControllerStep.parse(from: json)]
                }
                let res = model.applyWebControllerSteps(steps, replace: replace)
                var payload: [String: Any] = [
                    "ok": true,
                    "mode": replace ? "replace" : "append",
                    "acceptedSteps": res.accepted,
                    "totalDurationSec": (res.totalDurationSec * 1000).rounded() / 1000,
                    "status": model.webControllerStatusDictionary()
                ]
                let data = (try? JSONSerialization.data(withJSONObject: payload)) ?? Data("{\"ok\":true}".utf8)
                self.sendResponse(connection, status: "200 OK", contentType: "application/json; charset=utf-8", body: data)
            }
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

        if method == "GET" && path == "/api/frame_hd.jpg" {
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
                DispatchQueue.global(qos: .userInitiated).async { [weak self] in
                    guard let self else { return }
                    guard let jpeg = try? FrameCapturer.encodeJPEG(image: cg, maxDimension: 960, quality: 0.84) else {
                        self.sendResponse(connection, status: "204 No Content", contentType: "image/jpeg", body: Data())
                        return
                    }
                    self.sendResponse(connection, status: "200 OK", contentType: "image/jpeg", body: jpeg)
                }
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

        if method == "GET" && path == "/api/depth.mjpg" {
            Task { @MainActor [weak self] in
                guard let self, let model = self.model, model.isWebServerLiveStreaming else {
                    self?.sendResponse(connection, status: "204 No Content", contentType: "text/plain", body: Data())
                    return
                }
                let perceptor = model.anePerceptor
                let decoder = model.decoder
                decoder.touchWebFrameLease(seconds: 5.0)
                let header = "HTTP/1.1 200 OK\r\nContent-Type: multipart/x-mixed-replace; boundary=frame\r\nCache-Control: no-store, no-cache, must-revalidate, max-age=0\r\nPragma: no-cache\r\nX-Accel-Buffering: no\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n"
                connection.send(content: Data(header.utf8), completion: .contentProcessed { [weak self] err in
                    guard err == nil else {
                        connection.cancel()
                        return
                    }
                    self?.pumpDepthMJPEGFrame(connection: connection, perceptor: perceptor, decoder: decoder, lastImageID: nil)
                })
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

        if (method == "GET" || method == "HEAD") && path.hasPrefix("/api/proof/") {
            let filename = String(path.dropFirst("/api/proof/".count))
            let rangeHeader = Self.parseRangeHeader(headerText)
            let isHead = (method == "HEAD")
            Task { @MainActor [weak self] in
                guard let self, let model = self.model,
                      let fileURL = AITuningStore.proofFileURL(projectDir: model.resolvedProjectDir(), filename: filename),
                      let data = try? Data(contentsOf: fileURL) else {
                    self?.sendResponse(connection, status: "404 Not Found", contentType: "text/plain", body: Data("Proof video not found".utf8))
                    return
                }
                self.sendVideoResponse(connection, data: data, rangeHeader: rangeHeader, headOnly: isHead)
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

        if method == "GET" && path == "/api/bev_tuning" {
            let cfg = BEVTuningStore.shared.current
            let data = (try? JSONSerialization.data(withJSONObject: ["ok": true, "config": cfg.toDictionary(), "file": BEVTuningStore.defaultFilePath], options: [.prettyPrinted])) ?? Data("{}".utf8)
            sendResponse(connection, status: "200 OK", contentType: "application/json; charset=utf-8", body: data)
            return
        }

        if method == "POST" && path == "/api/bev_tuning" {
            let json = (try? JSONSerialization.jsonObject(with: body) as? [String: Any]) ?? [:]
            let updated: BEVTuningConfig
            if (json["reset"] as? Bool) == true {
                updated = BEVTuningStore.shared.resetToDefaults()
            } else {
                updated = BEVTuningStore.shared.update(from: json)
            }
            let data = (try? JSONSerialization.data(withJSONObject: ["ok": true, "config": updated.toDictionary()], options: [.prettyPrinted])) ?? Data("{\"ok\":true}".utf8)
            sendResponse(connection, status: "200 OK", contentType: "application/json; charset=utf-8", body: data)
            return
        }

        if method == "GET" && path == "/api/bev_snapshot" {
            Task { @MainActor [weak self] in
                guard let self, let model = self.model else {
                    self?.sendResponse(connection, status: "503 Service Unavailable", contentType: "application/json", body: Data("{\"ok\":false}".utf8))
                    return
                }
                let snap = model.bevRenderSnapshot
                let enc = JSONEncoder()
                let data = (try? enc.encode(snap)) ?? Data("{}".utf8)
                self.sendResponse(connection, status: "200 OK", contentType: "application/json; charset=utf-8", body: data)
            }
            return
        }

        if method == "GET" && path == "/api/perception_selftest" {
            let report: [String: Any] = [
                "trackingAndFlow": SparseOpticalFlowAnalyzer.runSelfTest(),
                "traversability": TraversabilityAnalyzer.runSelfTest(),
                "sceneFingerprint": SceneFingerprintAnalyzer.runSelfTest(),
                "multiTileVision": MultiTileVisionEncoder.runSelfTest(),
                "worldMemory": EgoWorldMemory.runSelfTest(),
                "policyArbiter": PolicyArbiter.runSelfTest()
            ]
            let data = (try? JSONSerialization.data(withJSONObject: report, options: [.prettyPrinted])) ?? Data("{}".utf8)
            sendResponse(connection, status: "200 OK", contentType: "application/json; charset=utf-8", body: data)
            return
        }

        if method == "GET" && path == "/api/compute_timeline" {
            var windowSec: Double = 10.0
            if let qIdx = rawPath.firstIndex(of: "?") {
                let qStr = String(rawPath[rawPath.index(after: qIdx)...])
                for pair in qStr.split(separator: "&") {
                    let kv = pair.split(separator: "=", maxSplits: 1)
                    if kv.count == 2 && kv[0] == "window", let v = Double(kv[1]) {
                        windowSec = max(2.0, min(600.0, v))
                    }
                }
            }
            Task { @MainActor [weak self] in
                guard let self, let model = self.model else {
                    self?.sendResponse(connection, status: "503 Service Unavailable", contentType: "application/json", body: Data("{}".utf8))
                    return
                }
                model.touchWebComputeProfilingLease(seconds: 20.0)
                var snap = model.computeProfiler.snapshotDictionary(windowSec: windowSec)
                let stacked = model.resourceSampler.webStackedSummaryDictionary()
                for (k, v) in stacked {
                    snap[k] = v
                }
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

        if method == "GET" && path == "/api/tail_lock" {
            Task { @MainActor [weak self] in
                guard let self, let model = self.model else {
                    self?.sendResponse(connection, status: "503 Service Unavailable", contentType: "application/json", body: Data("{}".utf8))
                    return
                }
                let cv = model.decoder.latestDirectCV()
                let payload: [String: Any] = [
                    "ts": Date().timeIntervalSinceReferenceDate,
                    "connected": model.isConnected,
                    "aiRunning": model.isAIRunning,
                    "videoFPS": model.streamFPS,
                    "minimapArrowDeg": round(cv.purePursuitArrowDeg * 10) / 10,
                    "minimapArrowDetected": cv.purePursuitArrowDetected,
                    "cameraTailLockActive": model.liveTailLockActive,
                    "cameraTailLockRx": Int(model.liveTailLockRx),
                    "lx": round(model.leftStickX * 1000) / 1000,
                    "r2": Int(model.lastAppliedR2),
                    "l2": Int(model.lastAppliedL2),
                    "decisionSource": model.currentDecisionSource
                ]
                let data = (try? JSONSerialization.data(withJSONObject: payload, options: [])) ?? Data("{}".utf8)
                self.sendResponse(connection, status: "200 OK", contentType: "application/json; charset=utf-8", body: data)
            }
            return
        }

        if method == "GET" && path == "/api/fsd_hud" {
            Task { @MainActor [weak self] in
                guard let self, let model = self.model else {
                    self?.sendResponse(connection, status: "503 Service Unavailable", contentType: "application/json", body: Data("{}".utf8))
                    return
                }
                let payload: [String: Any] = [
                    "enabled": model.fsdLiveHUDEnabled,
                    "enableBEVFeedback": model.moduleToggles.enableBEVFeedback,
                    "depthBins15": model.lastANE.depthBins15,
                    "driving": model.isConfirmedDriving || model.activeBranch == .driving || model.activeBranch == .wantedEvasion,
                    "aiRunning": model.isAIRunning,
                    "fsd": model.lastANE.fsd.toDictionary(),
                    "vision": model.lastANE.multiTileVision.toDictionary(),
                    "semanticScene": model.lastANE.semanticScene.toDictionary(),
                    "occupancyGrid": model.lastANE.occupancyGrid.toDictionary(),
                    "horizonAim": model.lastANE.horizonAim.toDictionary(),
                    "intentTarget": model.liveIntentTargetLock.toDictionary(),
                    "gyroYawDeg": round(model.liveCarGyroYawDeg * 10) / 10,
                    "turnSignal": model.liveTurnSignal,
                    "rearAnchored": model.liveRearAnchored,
                    "lx": round(model.leftStickX * 1000) / 1000,
                    "r2": round((Double(model.lastAppliedR2) / 255.0) * 1000) / 1000,
                    "l2": round((Double(model.lastAppliedL2) / 255.0) * 1000) / 1000
                ]
                let data = (try? JSONSerialization.data(withJSONObject: payload, options: [])) ?? Data("{}".utf8)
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
                    "enginePreset": model.enginePreset.rawValue,
                    "enginePresetTag": model.enginePreset.shortTag,
                    "webLiveEnabled": model.isWebServerLiveStreaming,
                    "fsdHudEnabled": model.fsdLiveHUDEnabled,
                    "depthCompositeFPS": round(model.anePerceptor.latestCompositeDepthFPS * 10) / 10,
                    "fsdHud": model.lastANE.fsd.toDictionary(),
                    "intentTarget": model.liveIntentTargetLock.toDictionary(),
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
                    "minimapArrowDeg": round(model.decoder.latestDirectCV().purePursuitArrowDeg * 10) / 10,
                    "minimapArrowDetected": model.decoder.latestDirectCV().purePursuitArrowDetected,
                    "cameraTailLockActive": model.liveTailLockActive,
                    "cameraTailLockRx": Int(model.liveTailLockRx),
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
                    "isPausedForVLM": model.isPausedForVLM,
                    "pauseForVLMStatus": model.pauseForVLMStatus,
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
                    "worldModelDriving": [
                        "enabled": model.moduleToggles.enableWorldModelDriving,
                        "ready": model.worldModelS0Driver.isLoaded,
                        "status": model.worldModelS0Driver.statusSummary,
                        "active": model.moduleToggles.enableWorldModelDriving && model.lastWorldModelDriverOutput.valid,
                        "intent": model.lastWorldModelDriverOutput.intentKey,
                        "inferenceMs": round(model.lastWorldModelDriverOutput.inferenceMs * 100) / 100,
                        "risk05s": round(model.lastWorldModelDriverOutput.risk05s * 1000) / 1000,
                        "safetyBrake": model.lastWorldModelDriverOutput.safetyBrakeActive,
                        "validFrames": model.lastWorldModelDriverOutput.validFrames,
                        "explanation": model.lastWorldModelDriverOutput.explanationZh
                    ] as [String: Any],
                    "v3WorldModel": model.worldModelV3.statusDictionary(),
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
                    if model.enginePreset != .localWorldModelV2 && !model.tuningState.isReadyForAI {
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
                case "set_fsd_hud":
                    let en = (json["enabled"] as? Bool) ?? !model.fsdLiveHUDEnabled
                    model.setFSDLiveHUDEnabled(en)
                case "restart_jev":
                    model.restartLocalJevManually()
                case "escalate_cloud":
                    let reason = (json["reason"] as? String) ?? "遠端 Debug 手動請教雲端"
                    Task { await model.escalateSingleShotToCloud(reason: reason) }
                case "pause_vlm_analyze":
                    let reason = (json["reason"] as? String) ?? "使用者手動暫停診斷"
                    model.triggerPauseForVLMAnalysis(reason: reason)
                case "double_tap_r3":
                    let reason = (json["reason"] as? String) ?? "手動測試雙按 R3 回正"
                    model.triggerDoubleTapR3CameraRecenter(reason: reason, forceManual: true)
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
                    let resolvedGoal = ["explore", "rob_store", "sell_car", "city_cruise", "evade_heat", "shop_disguise"].contains(gm) ? gm : "explore"
                    model.resetActionIntentChainForNewRun(newGoalMode: resolvedGoal)
                case "reset_cash_goal":
                    let targetUSD = (json["targetUSD"] as? Int) ?? 1000
                    model.resetCashGoal(targetUSD: targetUSD)
                case "set_far_waypoint":
                    model.triggerFarCruiseWaypoint()
                case "set_custom_waypoint":
                    let px = Int16(max(-32000, min(32000, Int((json["panX"] as? Double) ?? 20000))))
                    let py = Int16(max(-32000, min(32000, Int((json["panY"] as? Double) ?? -18000))))
                    let ps = max(0.35, min(4.5, (json["panSec"] as? Double) ?? 1.85))
                    let lbl = (json["label"] as? String) ?? "城市遠距導航點 (>1mi)"
                    model.triggerCustomCityWaypoint(panX: px, panY: py, panSec: ps, label: lbl)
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

        if method == "POST" && path == "/api/engine_preset" {
            let json = (try? JSONSerialization.jsonObject(with: body) as? [String: Any]) ?? [:]
            let presetRaw = ((json["preset"] as? String) ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
            Task { @MainActor [weak self] in
                guard let self, let model = self.model else {
                    self?.sendResponse(connection, status: "503 Service Unavailable", contentType: "application/json", body: Data("{\"ok\":false}".utf8))
                    return
                }
                guard let preset = StudioEnginePreset(rawValue: presetRaw) else {
                    let allowed = StudioEnginePreset.allCases.map(\.rawValue)
                    let errObj: [String: Any] = [
                        "ok": false,
                        "error": "invalid preset '\(presetRaw)'",
                        "allowed": allowed
                    ]
                    let data = (try? JSONSerialization.data(withJSONObject: errObj, options: [])) ?? Data("{\"ok\":false}".utf8)
                    self.sendResponse(connection, status: "400 Bad Request", contentType: "application/json; charset=utf-8", body: data)
                    return
                }
                model.applyEnginePreset(preset)
                self.statusCacheLock.withLock { self.cachedStatusJSON = nil }
                let resp: [String: Any] = [
                    "ok": true,
                    "preset": preset.rawValue,
                    "displayName": preset.displayNameZh,
                    "shortTag": preset.shortTag,
                    "allowsCloud": preset.allowsCloud,
                    "usesLocalJev": preset.usesLocalJev,
                    "v3Ready": model.worldModelV3.isLoaded,
                    "v3Loading": model.worldModelV3.isLoading,
                    "statusMessage": model.statusMessage
                ]
                let data = (try? JSONSerialization.data(withJSONObject: resp, options: [])) ?? Data("{\"ok\":true}".utf8)
                self.sendResponse(connection, status: "200 OK", contentType: "application/json; charset=utf-8", body: data)
            }
            return
        }

        if method == "GET" && (path == "/api/v3/depth.jpg" || path == "/api/v22/depth.jpg") {
            guard let model = self.model else {
                self.sendResponse(connection, status: "204 No Content", contentType: "image/jpeg", body: Data())
                return
            }
            let wm = model.worldModelV3
            DispatchQueue.global(qos: .userInitiated).async { [weak self] in
                guard let self else { return }
                guard let img = wm.latestDepthPreview else {
                    self.sendResponse(connection, status: "204 No Content", contentType: "image/jpeg", body: Data())
                    return
                }
                let imgID = ObjectIdentifier(img)
                let now = Date().timeIntervalSinceReferenceDate
                if let cached = self.cacheLock.withLock({ self.cachedV3DepthJPEG }), cached.imageID == imgID || (now - cached.ts) < 0.020 {
                    self.sendResponse(connection, status: "200 OK", contentType: "image/jpeg", body: cached.data)
                    return
                }
                guard let jpeg = try? FrameCapturer.encodeJPEG(image: img, maxDimension: 320, quality: 0.72) else {
                    self.sendResponse(connection, status: "204 No Content", contentType: "image/jpeg", body: Data())
                    return
                }
                self.cacheLock.withLock { self.cachedV3DepthJPEG = (jpeg, Date().timeIntervalSinceReferenceDate, imgID) }
                self.sendResponse(connection, status: "200 OK", contentType: "image/jpeg", body: jpeg)
            }
            return
        }

        if method == "GET" && (path == "/api/v3/semseg.jpg" || path == "/api/v22/semseg.jpg") {
            guard let model = self.model else {
                self.sendResponse(connection, status: "204 No Content", contentType: "image/jpeg", body: Data())
                return
            }
            let wm = model.worldModelV3
            DispatchQueue.global(qos: .userInitiated).async { [weak self] in
                guard let self else { return }
                guard let img = wm.latestSemSegPreview else {
                    self.sendResponse(connection, status: "204 No Content", contentType: "image/jpeg", body: Data())
                    return
                }
                let imgID = ObjectIdentifier(img)
                let now = Date().timeIntervalSinceReferenceDate
                if let cached = self.cacheLock.withLock({ self.cachedV3SemSegJPEG }), cached.imageID == imgID || (now - cached.ts) < 0.020 {
                    self.sendResponse(connection, status: "200 OK", contentType: "image/jpeg", body: cached.data)
                    return
                }
                guard let jpeg = try? FrameCapturer.encodeJPEG(image: img, maxDimension: 320, quality: 0.76) else {
                    self.sendResponse(connection, status: "204 No Content", contentType: "image/jpeg", body: Data())
                    return
                }
                self.cacheLock.withLock { self.cachedV3SemSegJPEG = (jpeg, Date().timeIntervalSinceReferenceDate, imgID) }
                self.sendResponse(connection, status: "200 OK", contentType: "image/jpeg", body: jpeg)
            }
            return
        }

        if method == "GET" && (path == "/api/v3/status" || path == "/api/v22/status") {
            Task { @MainActor [weak self] in
                guard let self, let model = self.model else {
                    self?.sendResponse(connection, status: "503 Service Unavailable", contentType: "application/json", body: Data("{\"ok\":false}".utf8))
                    return
                }
                var payload = model.worldModelV3.statusDictionary()
                let out = model.worldModelV3.latestOutput
                payload["ok"] = true
                payload["valid"] = out.valid
                payload["enginePreset"] = model.enginePreset.rawValue
                payload["isV3Mode"] = (model.enginePreset == .localWorldModelV2)
                let nowTs = Date().timeIntervalSinceReferenceDate
                let liveCV = model.decoder.latestDirectCV()
                let directGpsDetected = liveCV.purePursuitDetected || liveCV.gpsDetected
                let directMinimapVisible = liveCV.purePursuitArrowDetected || liveCV.gpsDetected
                let vlmTuningActive = model.mapSearchState.isRunning || model.v3VLMAssistInFlight
                payload["connected"] = model.isConnected
                payload["aiRunning"] = model.isAIRunning
                payload["vlmTuningActive"] = vlmTuningActive
                payload["mapSearchRunning"] = model.mapSearchState.isRunning
                payload["waypointConfirmed"] = model.mapSearchState.waypointConfirmed
                payload["gpsDetected"] = directGpsDetected
                payload["minimapVisible"] = directMinimapVisible
                payload["hasMarkedSprayShop"] = model.worldModelV3.isSprayShopMarked(nowTs: nowTs)
                payload["fsdHudEnabled"] = model.fsdLiveHUDEnabled
                payload["liveControl"] = model.isLiveControl
                payload["streamFPS"] = model.streamFPS
                payload["s1StateProbs13"] = out.s1.stateProbs13
                payload["s1StateNames13"] = V3S1Perception.gameStateNames13
                payload["qteConfidence"] = out.s1.qteConfidence
                payload["hasRoad"] = out.s1.hasRoad
                payload["navSteerAux"] = out.s1.navSteerAux
                payload["hasGpsAux"] = out.s1.hasGpsAux
                payload["visionStuckProb"] = out.s1.visionStuckProb
                payload["detections"] = out.s1.detections.prefix(8).map { d -> [String: Any] in
                    [
                        "label": d.label,
                        "cx": round(d.cx * 1000) / 1000,
                        "cy": round(d.cy * 1000) / 1000,
                        "w": round(d.w * 1000) / 1000,
                        "h": round(d.h * 1000) / 1000,
                        "conf": round(d.confidence * 1000) / 1000
                    ]
                }
                payload["traj5"] = out.s0.traj5
                payload["btnProbs10"] = out.s0.btnProbs10
                payload["btnNames10"] = V3S0PolicyOutput.buttonNames10
                payload["rawAct"] = [
                    "lx": round(out.s0.rawLx * 1000) / 1000,
                    "ly": round(out.s0.rawLy * 1000) / 1000,
                    "rx": round(out.s0.rawRx * 1000) / 1000,
                    "ry": round(out.s0.rawRy * 1000) / 1000,
                    "r2": round(out.s0.rawR2 * 1000) / 1000,
                    "l2": round(out.s0.rawL2 * 1000) / 1000
                ]
                payload["hasDepthPreview"] = (model.worldModelV3.latestDepthPreview ?? model.v3DepthPreview) != nil
                payload["hasSemSegPreview"] = (model.worldModelV3.latestSemSegPreview ?? model.v3SemSegPreview) != nil
                payload["previewFPS"] = Int(model.worldModelV3.previewRelay.livePreviewFPS.rounded())
                payload["v3LiveOCRCount"] = model.v3LiveOCRLines.count
                payload["v3LiveOCRSample"] = Array(model.v3LiveOCRLines.prefix(3))
                payload["v3LiveOCRQTEType"] = model.v3LiveOCRQTEType
                payload["minimalFSM"] = model.minimalFSM.statusDictionary()
                if (payload["lastRunPath"] as? String ?? "").isEmpty && !model.v3LastRunPath.isEmpty {
                    payload["lastRunPath"] = model.v3LastRunPath
                }
                let data = (try? JSONSerialization.data(withJSONObject: payload, options: [])) ?? Data("{\"ok\":true}".utf8)
                self.sendResponse(connection, status: "200 OK", contentType: "application/json; charset=utf-8", body: data)
            }
            return
        }

        if method == "GET" && (path == "/api/v3/config" || path == "/api/v22/config") {
            Task { @MainActor [weak self] in
                guard let self, let model = self.model else {
                    self?.sendResponse(connection, status: "503 Service Unavailable", contentType: "application/json", body: Data("{\"ok\":false}".utf8))
                    return
                }
                var payload = model.worldModelV3.configDictionary()
                payload["ok"] = true
                let data = (try? JSONSerialization.data(withJSONObject: payload, options: [])) ?? Data("{\"ok\":true}".utf8)
                self.sendResponse(connection, status: "200 OK", contentType: "application/json; charset=utf-8", body: data)
            }
            return
        }

        if method == "POST" && (path == "/api/v3/config" || path == "/api/v22/config") {
            let json = (try? JSONSerialization.jsonObject(with: body) as? [String: Any]) ?? [:]
            let vlmAssist = json["vlmAssistEnabled"] as? Bool
            let vlmMapSellOnly = json["vlmMapAndSellOnly"] as? Bool
            let stageLock = json["intentStageLockEnabled"] as? Bool
            let invertPitch = json["invertCameraPitchY"] as? Bool
            Task { @MainActor [weak self] in
                guard let self, let model = self.model else {
                    self?.sendResponse(connection, status: "503 Service Unavailable", contentType: "application/json", body: Data("{\"ok\":false}".utf8))
                    return
                }
                model.setV3PipelineConfig(
                    vlmAssistEnabled: vlmAssist,
                    vlmMapAndSellOnly: vlmMapSellOnly,
                    intentStageLockEnabled: stageLock,
                    invertCameraPitchY: invertPitch
                )
                var payload = model.worldModelV3.configDictionary()
                payload["ok"] = true
                payload["modelVersion"] = model.worldModelV3.modelVersionTag
                payload["isV3"] = model.worldModelV3.isV3ModelLoaded
                let data = (try? JSONSerialization.data(withJSONObject: payload, options: [])) ?? Data("{\"ok\":true}".utf8)
                self.sendResponse(connection, status: "200 OK", contentType: "application/json; charset=utf-8", body: data)
            }
            return
        }

        // MARK: - Minimal Core v0.1 Dual-Slot JavaScriptCore FSM Endpoints (0% Metal GPU)

        if method == "GET" && path == "/api/v3/fsm/status" {
            Task { @MainActor [weak self] in
                guard let self, let model = self.model else {
                    self?.sendResponse(connection, status: "503 Service Unavailable", contentType: "application/json", body: Data("{\"ok\":false}".utf8))
                    return
                }
                model.minimalFSM.ensureInitialized(projectDir: model.resolvedProjectDir())
                var payload = model.minimalFSM.statusDictionary()
                payload["ok"] = true
                let data = (try? JSONSerialization.data(withJSONObject: payload, options: [])) ?? Data("{\"ok\":true}".utf8)
                self.sendResponse(connection, status: "200 OK", contentType: "application/json; charset=utf-8", body: data)
            }
            return
        }

        if method == "POST" && path == "/api/v3/fsm/load" {
            let json = (try? JSONSerialization.jsonObject(with: body) as? [String: Any]) ?? [:]
            let entrySkill = (json["entrySkill"] as? String)?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
            let entryCfg = (json["entryCfg"] as? [String: Any]) ?? [:]
            let activate = (json["active"] as? Bool) ?? true
            let dryRun = (json["dryRun"] as? Bool) ?? false
            let inlineScripts = json["scripts"] as? [String]
            let inlineSingle = json["script"] as? String
            let scriptPaths = json["scriptPaths"] as? [String]
            let scriptPathSingle = json["scriptPath"] as? String

            Task { @MainActor [weak self] in
                guard let self, let model = self.model else {
                    self?.sendResponse(connection, status: "503 Service Unavailable", contentType: "application/json", body: Data("{\"ok\":false}".utf8))
                    return
                }
                let projDir = model.resolvedProjectDir()
                var sources: [String] = []
                if let arr = inlineScripts, !arr.isEmpty {
                    sources.append(contentsOf: arr)
                } else if let s = inlineSingle, !s.isEmpty {
                    sources.append(s)
                }
                var pathsToLoad: [String] = []
                if let arr = scriptPaths { pathsToLoad.append(contentsOf: arr) }
                if let p = scriptPathSingle, !p.isEmpty { pathsToLoad.append(p) }
                let fsmDir = URL(fileURLWithPath: projDir).appendingPathComponent("config/fsm", isDirectory: true).standardizedFileURL
                for rawPath in pathsToLoad {
                    let candidate: URL
                    if rawPath.hasPrefix("/") {
                        candidate = URL(fileURLWithPath: rawPath).standardizedFileURL
                    } else if rawPath.contains("/") {
                        candidate = URL(fileURLWithPath: projDir).appendingPathComponent(rawPath).standardizedFileURL
                    } else {
                        candidate = fsmDir.appendingPathComponent(rawPath).standardizedFileURL
                    }
                    guard candidate.path.hasPrefix(URL(fileURLWithPath: projDir).standardizedFileURL.path) else {
                        let errObj: [String: Any] = ["ok": false, "error": "scriptPath outside project directory: \(rawPath)"]
                        let data = (try? JSONSerialization.data(withJSONObject: errObj)) ?? Data("{\"ok\":false}".utf8)
                        self.sendResponse(connection, status: "400 Bad Request", contentType: "application/json; charset=utf-8", body: data)
                        return
                    }
                    guard let txt = try? String(contentsOf: candidate, encoding: .utf8), !txt.isEmpty else {
                        let errObj: [String: Any] = ["ok": false, "error": "Failed to read scriptPath: \(candidate.path)"]
                        let data = (try? JSONSerialization.data(withJSONObject: errObj)) ?? Data("{\"ok\":false}".utf8)
                        self.sendResponse(connection, status: "404 Not Found", contentType: "application/json; charset=utf-8", body: data)
                        return
                    }
                    sources.append(txt)
                }

                guard !entrySkill.isEmpty, !sources.isEmpty else {
                    let errObj: [String: Any] = ["ok": false, "error": "Requires non-empty entrySkill and scripts/script/scriptPath"]
                    let data = (try? JSONSerialization.data(withJSONObject: errObj)) ?? Data("{\"ok\":false}".utf8)
                    self.sendResponse(connection, status: "400 Bad Request", contentType: "application/json; charset=utf-8", body: data)
                    return
                }

                let res = model.minimalFSM.hotReload(
                    projectDir: projDir,
                    taskScripts: sources,
                    entrySkill: entrySkill,
                    entryCfg: entryCfg,
                    activate: activate,
                    dryRun: dryRun
                )
                var payload = model.minimalFSM.statusDictionary()
                switch res {
                case .success:
                    payload["ok"] = true
                    model.appendTimeline(source: "⚡ MinimalFSM", detail: "熱載入成功：\(entrySkill) (active=\(activate), dryRun=\(dryRun))")
                    let data = (try? JSONSerialization.data(withJSONObject: payload)) ?? Data("{\"ok\":true}".utf8)
                    self.sendResponse(connection, status: "200 OK", contentType: "application/json; charset=utf-8", body: data)
                case .failure(let err):
                    payload["ok"] = false
                    payload["error"] = err.localizedDescription
                    let data = (try? JSONSerialization.data(withJSONObject: payload)) ?? Data("{\"ok\":false}".utf8)
                    self.sendResponse(connection, status: "400 Bad Request", contentType: "application/json; charset=utf-8", body: data)
                }
            }
            return
        }

        if method == "POST" && path == "/api/v3/fsm/rollback" {
            let json = (try? JSONSerialization.jsonObject(with: body) as? [String: Any]) ?? [:]
            let entrySkill = (json["entrySkill"] as? String)?.trimmingCharacters(in: .whitespacesAndNewlines)
            let activate = (json["active"] as? Bool) ?? true
            Task { @MainActor [weak self] in
                guard let self, let model = self.model else {
                    self?.sendResponse(connection, status: "503 Service Unavailable", contentType: "application/json", body: Data("{\"ok\":false}".utf8))
                    return
                }
                let res = model.minimalFSM.rollback(projectDir: model.resolvedProjectDir(), entrySkill: entrySkill, activate: activate)
                var payload = model.minimalFSM.statusDictionary()
                switch res {
                case .success:
                    payload["ok"] = true
                    model.appendTimeline(source: "↩️ MinimalFSM", detail: "已回滾至上一版動態腳本：\(model.minimalFSM.currentEntrySkill)")
                    let data = (try? JSONSerialization.data(withJSONObject: payload)) ?? Data("{\"ok\":true}".utf8)
                    self.sendResponse(connection, status: "200 OK", contentType: "application/json; charset=utf-8", body: data)
                case .failure(let err):
                    payload["ok"] = false
                    payload["error"] = err.localizedDescription
                    let data = (try? JSONSerialization.data(withJSONObject: payload)) ?? Data("{\"ok\":false}".utf8)
                    self.sendResponse(connection, status: "400 Bad Request", contentType: "application/json; charset=utf-8", body: data)
                }
            }
            return
        }

        if method == "POST" && path == "/api/v3/fsm/stop" {
            Task { @MainActor [weak self] in
                guard let self, let model = self.model else {
                    self?.sendResponse(connection, status: "503 Service Unavailable", contentType: "application/json", body: Data("{\"ok\":false}".utf8))
                    return
                }
                model.minimalFSM.stop()
                var payload = model.minimalFSM.statusDictionary()
                payload["ok"] = true
                let data = (try? JSONSerialization.data(withJSONObject: payload)) ?? Data("{\"ok\":true}".utf8)
                self.sendResponse(connection, status: "200 OK", contentType: "application/json; charset=utf-8", body: data)
            }
            return
        }

        if method == "POST" && path == "/api/v3/fsm/match" {
            let json = (try? JSONSerialization.jsonObject(with: body) as? [String: Any]) ?? [:]
            let sig = (json["sig"] as? [String: Any]) ?? [:]
            let roi: [Double] = {
                if let arr = json["roi"] as? [NSNumber] { return arr.map { $0.doubleValue } }
                if let arr = sig["roi"] as? [NSNumber] { return arr.map { $0.doubleValue } }
                if let arr = sig["defaultRoi"] as? [NSNumber] { return arr.map { $0.doubleValue } }
                return [0.35, 0.35, 0.65, 0.65]
            }()
            Task { @MainActor [weak self] in
                guard let self, let model = self.model else {
                    self?.sendResponse(connection, status: "503 Service Unavailable", contentType: "application/json", body: Data("{\"ok\":false}".utf8))
                    return
                }
                let pb = model.decoder.latestPixelBuffer()
                let detail = model.minimalFSM.probeMatch(frame: pb, roi: roi, sig: sig)
                var payload = detail.toDictionary()
                payload["ok"] = (pb != nil)
                payload["hasFrame"] = (pb != nil)
                let data = (try? JSONSerialization.data(withJSONObject: payload)) ?? Data("{\"ok\":false}".utf8)
                self.sendResponse(connection, status: "200 OK", contentType: "application/json; charset=utf-8", body: data)
            }
            return
        }

        if method == "GET" && (path == "/api/v3/rules" || path == "/api/v22/rules") {
            Task { @MainActor [weak self] in
                guard let self, let model = self.model else {
                    self?.sendResponse(connection, status: "503 Service Unavailable", contentType: "application/json", body: Data("{\"ok\":false}".utf8))
                    return
                }
                var payload = model.worldModelV3.ruleEngine.statusDictionary()
                payload["ok"] = true
                let data = (try? JSONSerialization.data(withJSONObject: payload, options: [])) ?? Data("{\"ok\":true}".utf8)
                self.sendResponse(connection, status: "200 OK", contentType: "application/json; charset=utf-8", body: data)
            }
            return
        }

        if method == "POST" && (path == "/api/v3/rules" || path == "/api/v22/rules") {
            let json = (try? JSONSerialization.jsonObject(with: body) as? [String: Any]) ?? [:]
            let action = ((json["action"] as? String) ?? "").trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
            let ruleId = ((json["id"] as? String) ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
            let modeRaw = ((json["mode"] as? String) ?? "").trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
            Task { @MainActor [weak self] in
                guard let self, let model = self.model else {
                    self?.sendResponse(connection, status: "503 Service Unavailable", contentType: "application/json", body: Data("{\"ok\":false}".utf8))
                    return
                }
                if action == "reset_stats" {
                    model.resetV3RuleStats()
                } else {
                    guard !ruleId.isEmpty, let mode = V3RuleMode(rawValue: modeRaw) else {
                        self.sendResponse(connection, status: "400 Bad Request", contentType: "application/json; charset=utf-8", body: Data("{\"ok\":false,\"error\":\"id and valid mode (active|shadow|off) are required\"}".utf8))
                        return
                    }
                    model.setV3RuleMode(ruleId: ruleId, mode: mode)
                }
                var payload = model.worldModelV3.ruleEngine.statusDictionary()
                payload["ok"] = true
                let data = (try? JSONSerialization.data(withJSONObject: payload, options: [])) ?? Data("{\"ok\":true}".utf8)
                self.sendResponse(connection, status: "200 OK", contentType: "application/json; charset=utf-8", body: data)
            }
            return
        }

        if method == "POST" && (path == "/api/v3/goal" || path == "/api/v22/goal") {
            let json = (try? JSONSerialization.jsonObject(with: body) as? [String: Any]) ?? [:]
            let goalRaw = ((json["goal"] as? String) ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
            Task { @MainActor [weak self] in
                guard let self, let model = self.model else {
                    self?.sendResponse(connection, status: "503 Service Unavailable", contentType: "application/json", body: Data("{\"ok\":false}".utf8))
                    return
                }
                guard !goalRaw.isEmpty else {
                    self.sendResponse(connection, status: "400 Bad Request", contentType: "application/json; charset=utf-8", body: Data("{\"ok\":false,\"error\":\"goal is required\"}".utf8))
                    return
                }
                model.setV3Goal(goalRaw)
                let snap = model.worldModelV3.planner.snapshot()
                let resp: [String: Any] = [
                    "ok": true,
                    "goal": snap.goalText,
                    "preset": snap.presetKey,
                    "activeIntentNode": snap.activeNode.id,
                    "activeIntentTitleZh": snap.activeNode.titleZh,
                    "intentChain": snap.chain.map { ["id": $0.id, "titleZh": $0.titleZh, "bankKey": $0.intentBankKey] }
                ]
                let data = (try? JSONSerialization.data(withJSONObject: resp, options: [])) ?? Data("{\"ok\":true}".utf8)
                self.sendResponse(connection, status: "200 OK", contentType: "application/json; charset=utf-8", body: data)
            }
            return
        }

        if method == "POST" && (path == "/api/v3/record/start" || path == "/api/v22/record/start") {
            Task { @MainActor [weak self] in
                guard let self, let model = self.model else {
                    self?.sendResponse(connection, status: "503 Service Unavailable", contentType: "application/json", body: Data("{\"ok\":false}".utf8))
                    return
                }
                if let runDir = model.startV3RolloutRecording() {
                    let resp: [String: Any] = [
                        "ok": true,
                        "recording": true,
                        "runDir": runDir,
                        "videoPath": "\(runDir)/live_hud.mp4",
                        "jsonlPath": "\(runDir)/rollout.jsonl",
                        "frameCount": model.worldModelV3.recordedFrameCount
                    ]
                    let data = (try? JSONSerialization.data(withJSONObject: resp, options: [])) ?? Data("{\"ok\":true}".utf8)
                    self.sendResponse(connection, status: "200 OK", contentType: "application/json; charset=utf-8", body: data)
                } else {
                    let resp: [String: Any] = [
                        "ok": false,
                        "recording": model.isV3RolloutRecording,
                        "error": model.errorMessage ?? "failed to start V3 rollout recording"
                    ]
                    let data = (try? JSONSerialization.data(withJSONObject: resp, options: [])) ?? Data("{\"ok\":false}".utf8)
                    self.sendResponse(connection, status: "500 Internal Server Error", contentType: "application/json; charset=utf-8", body: data)
                }
            }
            return
        }

        if method == "POST" && (path == "/api/v3/record/stop" || path == "/api/v22/record/stop") {
            Task { @MainActor [weak self] in
                guard let self, let model = self.model else {
                    self?.sendResponse(connection, status: "503 Service Unavailable", contentType: "application/json", body: Data("{\"ok\":false}".utf8))
                    return
                }
                let summary = await model.stopV3RolloutRecording()
                var resp: [String: Any] = [
                    "ok": true,
                    "recording": false,
                    "runDir": summary?.folderPath ?? model.v3LastRunPath,
                    "videoPath": summary?.videoPath ?? "",
                    "jsonlPath": summary?.jsonlPath ?? "",
                    "metaPath": summary?.metaPath ?? "",
                    "frameCount": summary?.frameCount ?? 0,
                    "durationSeconds": summary?.durationSeconds ?? 0.0
                ]
                if let s = summary {
                    resp["runId"] = s.runId
                    resp["goalText"] = s.goalText
                    resp["humanTakeoverFrames"] = s.humanTakeoverFrames
                    resp["lowConfFrames"] = s.lowConfFrames
                    resp["safetyBrakeFrames"] = s.safetyBrakeFrames
                    resp["meanAneMs"] = round(s.meanAneMs * 100) / 100
                    resp["meanActConf"] = round(s.meanActConf * 1000) / 1000
                    resp["meanOodConf"] = round(s.meanOodConf * 1000) / 1000
                    resp["meanRiskProb"] = round(s.meanRiskProb * 1000) / 1000
                    resp["meanRewardProxy"] = round(s.meanRewardProxy * 1000) / 1000
                }
                let data = (try? JSONSerialization.data(withJSONObject: resp, options: [])) ?? Data("{\"ok\":true}".utf8)
                self.sendResponse(connection, status: "200 OK", contentType: "application/json; charset=utf-8", body: data)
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

    /// Zero-MainActor 30–60 FPS multipart MJPEG stream of the fused 4Hz ANE + Metal GPU FlowDepth heatmap (~1.4KB/frame).
    private func pumpDepthMJPEGFrame(
        connection: NWConnection,
        perceptor: ANEPerceptor,
        decoder: H264HardwareDecoder,
        lastImageID: ObjectIdentifier?
    ) {
        guard connection.state == .ready else {
            connection.cancel()
            return
        }
        decoder.touchWebFrameLease(seconds: 5.0)
        guard let hm = perceptor.latestDepthHeatmap() else {
            DispatchQueue.global(qos: .userInteractive).asyncAfter(deadline: .now() + 0.025) { [weak self] in
                self?.pumpDepthMJPEGFrame(connection: connection, perceptor: perceptor, decoder: decoder, lastImageID: lastImageID)
            }
            return
        }
        let imgID = ObjectIdentifier(hm)
        if imgID == lastImageID {
            DispatchQueue.global(qos: .userInteractive).asyncAfter(deadline: .now() + 0.008) { [weak self] in
                self?.pumpDepthMJPEGFrame(connection: connection, perceptor: perceptor, decoder: decoder, lastImageID: lastImageID)
            }
            return
        }
        DispatchQueue.global(qos: .userInteractive).async { [weak self] in
            guard let self else { return }
            let cachedData: Data? = self.cacheLock.withLock {
                (self.cachedDepthJPEG?.imageID == imgID) ? self.cachedDepthJPEG?.data : nil
            }
            let jpegData: Data?
            if let cachedData {
                jpegData = cachedData
            } else if let encoded = try? FrameCapturer.encodeJPEG(image: hm, maxDimension: 256, quality: 0.45) {
                self.cacheLock.withLock {
                    self.cachedDepthJPEG = (encoded, Date().timeIntervalSinceReferenceDate, imgID)
                }
                jpegData = encoded
            } else {
                jpegData = nil
            }
            guard let jpeg = jpegData else {
                DispatchQueue.global(qos: .userInteractive).asyncAfter(deadline: .now() + 0.020) { [weak self] in
                    self?.pumpDepthMJPEGFrame(connection: connection, perceptor: perceptor, decoder: decoder, lastImageID: lastImageID)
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
                // Pace at ~32 FPS (30ms) so browser WebCodecs 60fps H.264 video NEVER loses compositor priority!
                DispatchQueue.global(qos: .userInitiated).asyncAfter(deadline: .now() + 0.030) { [weak self] in
                    self?.pumpDepthMJPEGFrame(connection: connection, perceptor: perceptor, decoder: decoder, lastImageID: imgID)
                }
            })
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

    private func sendVideoResponse(_ connection: NWConnection, data: Data, rangeHeader: String?, headOnly: Bool = false) {
        let total = data.count
        if !headOnly, let rangeHeader, rangeHeader.hasPrefix("bytes=") {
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
        if !headOnly {
            responseData.append(data)
        }
        connection.send(content: responseData, completion: .contentProcessed { _ in
            connection.cancel()
        })
    }

    private static func parseHostHeader(_ headerText: String) -> String? {
        for line in headerText.split(separator: "\r\n") {
            let lower = line.lowercased()
            if lower.hasPrefix("host:") {
                let raw = line.dropFirst("host:".count).trimmingCharacters(in: .whitespaces)
                guard !raw.isEmpty, !raw.contains("\r"), !raw.contains("\n"), !raw.contains(" ") else { return nil }
                if raw.hasPrefix("["), let closeBracket = raw.firstIndex(of: "]") {
                    return String(raw[...closeBracket])
                }
                if let colon = raw.firstIndex(of: ":") {
                    let h = String(raw[..<colon])
                    return h.isEmpty ? nil : h
                }
                return raw
            }
        }
        return nil
    }

    private static func gatewayRedirectURL(headerText: String, rawPath: String) -> String {
        let gatewayPort = ProcessInfo.processInfo.environment["PS5_GATEWAY_PORT"]
            .flatMap { UInt16($0.trimmingCharacters(in: .whitespaces)) } ?? 8767
        let host = parseHostHeader(headerText) ?? detectLANIPv4()
        let querySuffix: String
        if let qIdx = rawPath.firstIndex(of: "?") {
            let q = String(rawPath[qIdx...])
            querySuffix = (!q.contains("\r") && !q.contains("\n")) ? q : ""
        } else {
            querySuffix = ""
        }
        return "http://\(host):\(gatewayPort)/\(querySuffix)"
    }

    private func sendRedirect(_ connection: NWConnection, location: String, headOnly: Bool = false) {
        let body = Data("<a href=\"\(location)\">Redirecting to \(location)</a>".utf8)
        let header = """
        HTTP/1.1 302 Found\r
        Location: \(location)\r
        Content-Type: text/html; charset=utf-8\r
        Content-Length: \(body.count)\r
        Cache-Control: no-store, no-cache, must-revalidate\r
        Access-Control-Allow-Origin: *\r
        Connection: close\r
        \r\n
        """
        var responseData = Data(header.utf8)
        if !headOnly {
            responseData.append(body)
        }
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
        s1["depthHz"] = (model.lastANE.depthFPS * 10.0).rounded() / 10.0
        s1["depthBudgetHz"] = model.perceptionBudget.depthHz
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
        s1["sceneFingerprint"] = model.lastANE.sceneFingerprint.toDictionary()
        s1["multiTileVision"] = model.lastANE.multiTileVision.toDictionary()
        s1["semanticScene"] = model.lastANE.semanticScene.toDictionary()
        s1["occupancyGrid"] = model.lastANE.occupancyGrid.toDictionary()
        s1["yoloModelName"] = model.anePerceptor.activeYoloModelName
        s1["clipHz"] = (model.computeProfiler.blockStat("clip").hz * 10).rounded() / 10
        s1["vitHz"] = (model.computeProfiler.blockStat("vit").hz * 10).rounded() / 10
        s1["semSegHz"] = (model.computeProfiler.blockStat("semSeg").hz * 10).rounded() / 10
        let minObsTTC = model.lastANE.fsd.obstacles.compactMap { $0.ttcSeconds }.filter { $0 > 0 && $0 < 20 }.min()
        s1["minObstacleTTC"] = minObsTTC.map { ($0 * 100).rounded() / 100 } ?? NSNull()
        s1["worldMemory"] = model.lastANE.worldMemory.map { $0.toDictionary() }
        s1["cameraRecenter"] = [
            "status": model.cameraRecenterStatus,
            "count": model.cameraRecenterCount,
            "succeeded": model.lastCameraRecenterSucceeded ?? NSNull(),
            "needsRecenter": camAlign.needsRecenter,
            "alignment": (camAlign.cameraAlignment * 1000).rounded() / 1000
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
}
