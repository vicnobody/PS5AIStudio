import CoreGraphics
import Darwin
import Foundation
import Network

/// Lightweight zero-dependency LAN HTTP server embedded inside the native macOS PS5 AI Studio app (port :8766).
/// Serves V3 World Model APIs, Minimal Core v0.1 Dual-Slot JS FSM APIs, Public Web DualSense Controller API (`/api/control`),
/// self-documenting `/help*` docs, live H.264/MJPEG/Depth/SemSeg streams, and 302 redirects `/` -> `:8767`.
public final class NativeLANWebServer: @unchecked Sendable {
    public let port: UInt16
    private weak var model: NativePS5StudioModel?
    private var listener: NWListener?
    private let queue = DispatchQueue(label: "ps5.lan.webserver", qos: .userInitiated)
    private let cacheLock = NSLock()
    private var cachedFrameJPEG: (data: Data, ts: TimeInterval, imageID: ObjectIdentifier)?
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
            let tcpOptions = NWProtocolTCP.Options()
            tcpOptions.noDelay = true
            let params = NWParameters(tls: nil, tcp: tcpOptions)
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
            if error != nil || (isComplete && buffer.isEmpty) {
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

        // Preserve 302 redirect to Web Gateway (:8767)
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
                let payload: [String: Any] = [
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

        // MARK: - Live Video, Raw Frames & Fast Depth/SemSeg Streams

        if method == "GET" && path == "/api/logs" {
            Task { @MainActor [weak self] in
                guard let self, let model = self.model else {
                    self?.sendResponse(connection, status: "503 Service Unavailable", contentType: "application/json", body: Data("{}".utf8))
                    return
                }
                let logsPayload: [String: Any] = [
                    "timestamp": Date().timeIntervalSince1970,
                    "errorMessage": model.errorMessage ?? "",
                    "videoFPS": model.streamFPS,
                    "aiFPS": round(model.aiActionFPS * 10) / 10,
                    "v3Status": model.v3StatusText,
                    "minimalFSM": model.minimalFSMStatusWithRunnerDictionary(),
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
                let decoder = model.decoder
                decoder.touchWebFrameLease(seconds: 5.0)
                let header = "HTTP/1.1 200 OK\r\nContent-Type: multipart/x-mixed-replace; boundary=frame\r\nCache-Control: no-store, no-cache, must-revalidate, max-age=0\r\nPragma: no-cache\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n"
                connection.send(content: Data(header.utf8), completion: .contentProcessed { [weak self] err in
                    guard err == nil else {
                        connection.cancel()
                        return
                    }
                    self?.pumpMJPEGFrame(connection: connection, decoder: decoder, lastImageID: nil)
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
                let pb = model.decoder.latestPixelBuffer()
                let fallbackCG = (pb == nil) ? model.decoder.latestCGImage() : nil
                let profiler = model.computeProfiler
                guard pb != nil || fallbackCG != nil else {
                    self.sendResponse(connection, status: "204 No Content", contentType: "image/jpeg", body: Data())
                    return
                }
                DispatchQueue.global(qos: .userInitiated).async { [weak self] in
                    guard let self else { return }
                    let jpeg: Data?
                    if let pb, let gpuRes = H264HardwareDecoder.encodeJPEG(pixelBuffer: pb, maxDimension: 960, quality: 0.84) {
                        profiler.record(lane: "GPU", task: "Web推流 (Metal)", durationMs: gpuRes.gpuMs)
                        jpeg = gpuRes.data
                    } else if let cg = fallbackCG {
                        jpeg = H264HardwareDecoder.encodeJPEG(image: cg, maxDimension: 960, quality: 0.84)
                    } else {
                        jpeg = nil
                    }
                    guard let jpeg else {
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
                let pb = model.decoder.latestPixelBuffer()
                let fallbackCG = (pb == nil) ? model.decoder.latestCGImage() : nil
                guard pb != nil || fallbackCG != nil else {
                    self.sendResponse(connection, status: "204 No Content", contentType: "image/jpeg", body: Data())
                    return
                }
                let frameID: ObjectIdentifier = pb.map { ObjectIdentifier($0) } ?? ObjectIdentifier(fallbackCG!)
                let now = Date().timeIntervalSinceReferenceDate
                if let cached = self.cacheLock.withLock({ self.cachedFrameJPEG }), cached.imageID == frameID || (now - cached.ts) < 0.028 {
                    self.sendResponse(connection, status: "200 OK", contentType: "image/jpeg", body: cached.data)
                    return
                }
                let profiler = model.computeProfiler
                DispatchQueue.global(qos: .userInitiated).async { [weak self] in
                    guard let self else { return }
                    let jpeg: Data?
                    if let pb, let gpuRes = H264HardwareDecoder.encodeJPEG(pixelBuffer: pb, maxDimension: 426, quality: 0.42) {
                        profiler.record(lane: "GPU", task: "Web推流 (Metal)", durationMs: gpuRes.gpuMs)
                        jpeg = gpuRes.data
                    } else if let cg = fallbackCG {
                        jpeg = H264HardwareDecoder.encodeJPEG(image: cg, maxDimension: 426, quality: 0.42)
                    } else {
                        jpeg = nil
                    }
                    guard let jpeg else {
                        self.sendResponse(connection, status: "204 No Content", contentType: "image/jpeg", body: Data())
                        return
                    }
                    self.cacheLock.withLock {
                        self.cachedFrameJPEG = (jpeg, Date().timeIntervalSinceReferenceDate, frameID)
                    }
                    self.sendResponse(connection, status: "200 OK", contentType: "image/jpeg", body: jpeg)
                }
            }
            return
        }

        if method == "GET" && path == "/api/depth.mjpg" {
            guard let model = self.model else {
                sendResponse(connection, status: "204 No Content", contentType: "text/plain", body: Data())
                return
            }
            let wm = model.worldModelV3
            let decoder = model.decoder
            wm.touchPreviewDemand(seconds: 6.0)
            decoder.touchWebFrameLease(seconds: 5.0)
            let header = "HTTP/1.1 200 OK\r\nContent-Type: multipart/x-mixed-replace; boundary=frame\r\nCache-Control: no-store, no-cache, must-revalidate, max-age=0\r\nPragma: no-cache\r\nX-Accel-Buffering: no\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n"
            connection.send(content: Data(header.utf8), completion: .contentProcessed { [weak self] err in
                guard err == nil else {
                    connection.cancel()
                    return
                }
                self?.pumpV3DepthMJPEGFrame(connection: connection, worldModel: wm, decoder: decoder, lastImageID: nil)
            })
            return
        }

        if method == "GET" && (path == "/api/depth.jpg" || path == "/api/v3/depth.jpg" || path == "/api/v22/depth.jpg") {
            guard let model = self.model else {
                sendResponse(connection, status: "204 No Content", contentType: "image/jpeg", body: Data())
                return
            }
            model.touchWebV3PreviewLease()
            let wm = model.worldModelV3
            wm.touchPreviewDemand(seconds: 6.0)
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
                guard let jpeg = H264HardwareDecoder.encodeJPEG(image: img, maxDimension: 320, quality: 0.72) else {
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
                sendResponse(connection, status: "204 No Content", contentType: "image/jpeg", body: Data())
                return
            }
            model.touchWebV3PreviewLease()
            let wm = model.worldModelV3
            wm.touchPreviewDemand(seconds: 6.0)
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
                guard let jpeg = H264HardwareDecoder.encodeJPEG(image: img, maxDimension: 320, quality: 0.76) else {
                    self.sendResponse(connection, status: "204 No Content", contentType: "image/jpeg", body: Data())
                    return
                }
                self.cacheLock.withLock { self.cachedV3SemSegJPEG = (jpeg, Date().timeIntervalSinceReferenceDate, imgID) }
                self.sendResponse(connection, status: "200 OK", contentType: "image/jpeg", body: jpeg)
            }
            return
        }

        // MARK: - Compute Timeline, Map Search & Gateway Compatibility Endpoints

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

        if method == "GET" && path == "/api/fsd_hud" {
            Task { @MainActor [weak self] in
                guard let self, let model = self.model else {
                    self?.sendResponse(connection, status: "503 Service Unavailable", contentType: "application/json", body: Data("{}".utf8))
                    return
                }
                let out = model.worldModelV3.latestOutput
                let payload: [String: Any] = [
                    "enabled": true,
                    "driving": out.s1.state == .inVehicle,
                    "aiRunning": model.isAIRunning,
                    "perceptionRunning": model.isPerceptionRunning,
                    "lx": round(model.leftStickX * 1000) / 1000,
                    "r2": round((Double(model.lastAppliedR2) / 255.0) * 1000) / 1000,
                    "l2": round((Double(model.lastAppliedL2) / 255.0) * 1000) / 1000,
                    "s1State": out.s1.state.rawValue
                ]
                let data = (try? JSONSerialization.data(withJSONObject: payload, options: [])) ?? Data("{}".utf8)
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
                let out = model.worldModelV3.latestOutput
                let payload: [String: Any] = [
                    "lanURL": self.lanURLString,
                    "enginePreset": model.enginePreset.rawValue,
                    "enginePresetTag": model.enginePreset.shortTag,
                    "webLiveEnabled": model.isWebServerLiveStreaming,
                    "errorMessage": model.errorMessage ?? "",
                    "connected": model.isConnected,
                    "connecting": model.isConnecting,
                    "aiRunning": model.isAIRunning,
                    "perceptionRunning": model.isPerceptionRunning,
                    "sharpDepthV2Enabled": model.worldModelV3.sharpDepthV2Enabled,
                    "activeDepthEngine": model.worldModelV3.activeDepthEngineTag,
                    "sharpDepthV2Ms": round(out.sharpDepthV2Ms * 1000) / 1000,
                    "sharpDepthV2Hz": round(model.worldModelV3.sharpDepthV2LiveHz * 100) / 100,
                    "sharpDepthV2ValidRatio": round(out.sharpDepthV2ValidRatio * 1000) / 1000,
                    "sharpDepthV2ConfThresh": round(out.sharpDepthV2ConfThresh * 1000) / 1000,
                    "liveControl": model.isLiveControl,
                    "pureTrainingMode": model.isPureTrainingMode,
                    "recordingEpisode": model.isRecordingEpisode,
                    "videoFPS": model.streamFPS,
                    "videoRes": model.videoResolution,
                    "aiFPS": round(model.aiActionFPS * 10) / 10,
                    "isPausedForVLM": model.isPausedForVLM,
                    "pauseForVLMStatus": model.pauseForVLMStatus,
                    "longTermGoal": model.longTermGoal,
                    "shortTermGoal": model.shortTermGoal,
                    "microGoal": model.microGoal,
                    "microThought": model.microThought,
                    "decisionSource": model.currentDecisionSource,
                    "txSummary": model.lastTxSummary,
                    "depthCompositeFPS": Int(model.worldModelV3.previewRelay.livePreviewFPS.rounded()),
                    "mapCatalogCount": model.menuShopCatalog.totalShopEntries,
                    "mapCatalogCategories": model.menuShopCatalog.categories.count,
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
                    ] as [String: Any],
                    "v3WorldModel": model.worldModelV3.statusDictionary(),
                    "minimalFSM": model.minimalFSMStatusWithRunnerDictionary(),
                    "blockStats": model.computeProfiler.blockStatsDictionary(),
                    "tree": [
                        "s1": [
                            "videoFps": model.streamFPS,
                            "videoRes": model.videoResolution,
                            "s1State": out.s1.state.rawValue,
                            "audioEnabled": model.isAudioEnabled
                        ],
                        "s4": [
                            "humanTakeover": model.isHumanTakingOver,
                            "physicalPad": model.physicalControllerConnected
                        ],
                        "s5": [
                            "decisionSource": model.currentDecisionSource,
                            "lx": round(model.leftStickX * 100) / 100,
                            "ly": round(model.leftStickY * 100) / 100,
                            "rx": round(model.rightStickX * 100) / 100,
                            "ry": round(model.rightStickY * 100) / 100,
                            "l2": round((Double(model.lastAppliedL2) / 255.0) * 100) / 100,
                            "r2": round((Double(model.lastAppliedR2) / 255.0) * 100) / 100,
                            "keys": Array(model.activeKeys).sorted(),
                            "txSummary": model.lastTxSummary
                        ]
                    ] as [String: Any],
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
                    model.startAI()
                case "stop_ai":
                    model.stopAI()
                case "start_perception":
                    model.startPerception()
                case "stop_perception":
                    model.stopPerception()
                case "toggle_live":
                    model.isLiveControl.toggle()
                case "toggle_audio":
                    model.toggleAudio()
                case "set_audio":
                    if let enabled = json["enabled"] as? Bool {
                        model.isAudioEnabled = enabled
                        model.audioPlayer.setEnabled(enabled)
                    }
                case "clear_error":
                    model.errorMessage = nil
                case "set_stick", "stick":
                    let stick = (json["stick"] as? String) ?? "left"
                    let x = (json["x"] as? Double) ?? 0
                    let y = (json["y"] as? Double) ?? 0
                    let active = (json["active"] as? Bool) ?? false
                    if stick == "l" || stick == "left" {
                        model.setManualLeftStick(x: x, y: y, active: active)
                    } else {
                        model.setManualRightStick(x: x, y: y, active: active)
                    }
                case "press":
                    if let key = json["key"] as? String, !key.isEmpty {
                        let dur = (json["duration"] as? Double) ?? 0.30
                        model.pressManual(key, duration: dur)
                    }
                case "release":
                    if let key = json["key"] as? String, !key.isEmpty {
                        model.releaseManual(key)
                    }
                case "release_all":
                    model.releaseAllManualControls()
                case "set_goals":
                    if let lt = json["longTermGoal"] as? String, !lt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                        model.setV3Goal(lt.trimmingCharacters(in: .whitespacesAndNewlines))
                    }
                    if let st = json["shortTermGoal"] as? String, !st.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                        model.shortTermGoal = st.trimmingCharacters(in: .whitespacesAndNewlines)
                    }
                default:
                    break
                }
                self.statusCacheLock.withLock { self.cachedStatusJSON = nil }
                let resp: [String: Any] = [
                    "ok": true,
                    "action": action,
                    "connected": model.isConnected,
                    "aiRunning": model.isAIRunning,
                    "perceptionRunning": model.isPerceptionRunning
                ]
                let data = (try? JSONSerialization.data(withJSONObject: resp, options: [])) ?? Data("{\"ok\":true}".utf8)
                self.sendResponse(connection, status: "200 OK", contentType: "application/json; charset=utf-8", body: data)
            }
            return
        }

        if method == "POST" && (path == "/api/v3/perception/start" || path == "/api/v3/perception/stop") {
            let startFlag = (path == "/api/v3/perception/start")
            Task { @MainActor [weak self] in
                guard let self, let model = self.model else {
                    self?.sendResponse(connection, status: "503 Service Unavailable", contentType: "application/json", body: Data("{\"ok\":false}".utf8))
                    return
                }
                if startFlag {
                    model.startPerception()
                } else {
                    model.stopPerception()
                }
                self.statusCacheLock.withLock { self.cachedStatusJSON = nil }
                let resp: [String: Any] = [
                    "ok": true,
                    "connected": model.isConnected,
                    "perceptionRunning": model.isPerceptionRunning,
                    "aiRunning": model.isAIRunning,
                    "statusMessage": model.statusMessage
                ]
                let data = (try? JSONSerialization.data(withJSONObject: resp, options: [])) ?? Data("{\"ok\":true}".utf8)
                self.sendResponse(connection, status: "200 OK", contentType: "application/json; charset=utf-8", body: data)
            }
            return
        }

        if method == "POST" && path == "/api/engine_preset" {
            let json = (try? JSONSerialization.jsonObject(with: body) as? [String: Any]) ?? [:]
            let presetRaw = ((json["preset"] as? String) ?? "local-world-model-v2").trimmingCharacters(in: .whitespacesAndNewlines)
            Task { @MainActor [weak self] in
                guard let self, let model = self.model else {
                    self?.sendResponse(connection, status: "503 Service Unavailable", contentType: "application/json", body: Data("{\"ok\":false}".utf8))
                    return
                }
                guard let preset = StudioEnginePreset(rawValue: presetRaw) else {
                    let errObj: [String: Any] = [
                        "ok": false,
                        "error": "invalid preset '\(presetRaw)'",
                        "allowed": StudioEnginePreset.allCases.map(\.rawValue)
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
                    "allowsCloud": false,
                    "usesLocalJev": false,
                    "v3Ready": model.worldModelV3.isLoaded,
                    "v3Loading": model.worldModelV3.isLoading,
                    "statusMessage": model.statusMessage
                ]
                let data = (try? JSONSerialization.data(withJSONObject: resp, options: [])) ?? Data("{\"ok\":true}".utf8)
                self.sendResponse(connection, status: "200 OK", contentType: "application/json; charset=utf-8", body: data)
            }
            return
        }

        // MARK: - V3 World Model Telemetry, Config, Rules, Goals & Recording

        if method == "GET" && path == "/api/v3/minimap_nav" {
            self.model?.touchWebV3PreviewLease()
            Task { @MainActor [weak self] in
                guard let self, let model = self.model else {
                    self?.sendResponse(connection, status: "503 Service Unavailable", contentType: "application/json", body: Data("{\"ok\":false}".utf8))
                    return
                }
                let out = model.worldModelV3.latestOutput
                let lcr = [out.s1.depthClearanceLeft, out.s1.depthClearanceCenter, out.s1.depthClearanceRight]
                var resp = out.s1.minimapNav.toDictionary(depthClearanceLCR: lcr)
                resp["ok"] = true
                resp["s1State"] = out.s1.state.rawValue
                resp["s1StateZh"] = out.s1.state.displayNameZh
                resp["depthClearanceLCR"] = lcr.map { ( $0 * 1000.0 ).rounded() / 1000.0 }
                resp["upperHoodLCR"] = [
                    (out.s1.upperHoodClearanceLeft * 1000.0).rounded() / 1000.0,
                    (out.s1.upperHoodClearanceCenter * 1000.0).rounded() / 1000.0,
                    (out.s1.upperHoodClearanceRight * 1000.0).rounded() / 1000.0
                ]
                resp["corridorDepth9"] = out.s1.corridorDepth9.map { ($0 * 1000.0).rounded() / 1000.0 }
                resp["lowerWingDepthLR"] = out.s1.lowerWingDepthLR.map { ($0 * 1000.0).rounded() / 1000.0 }
                resp["corridorRoad9"] = out.s1.corridorRoad9.map { ($0 * 1000.0).rounded() / 1000.0 }
                resp["poleProx9"] = out.s1.poleProx9.map { ($0 * 1000.0).rounded() / 1000.0 }
                resp["pillarCenterProx"] = (out.s1.pillarCenterProx * 1000.0).rounded() / 1000.0
                resp["minimapDiff"] = (out.s1.minimapDiff * 1000.0).rounded() / 1000.0
                resp["lane"] = out.s1.lane.toDictionary()
                resp["traffic"] = out.s1.traffic.toDictionary()
                resp["route"] = out.s1.route.toDictionary()
                resp["minimapGeo"] = out.s1.minimapGeo.toDictionary()
                resp["bev25cm"] = out.bev25cm.toDictionary()
                resp["audio"] = model.audioEventAnalyzer.currentSnapshot().toDictionary()
                resp["roadCenterX"] = (out.s1.roadCenterX * 1000.0).rounded() / 1000.0
                resp["hasRoad"] = out.s1.hasRoad
                let data = (try? JSONSerialization.data(withJSONObject: resp, options: [.sortedKeys])) ?? Data("{\"ok\":false}".utf8)
                self.sendResponse(connection, status: "200 OK", contentType: "application/json; charset=utf-8", body: data)
            }
            return
        }

        if (method == "GET" || method == "POST") && path == "/api/v3/bev/config" {
            guard let wm = self.model?.worldModelV3 else {
                self.sendResponse(connection, status: "503 Service Unavailable", contentType: "application/json; charset=utf-8", body: Data("{\"ok\":false}".utf8))
                return
            }
            var cfg: [String: Any]
            if method == "POST" {
                let json = (try? JSONSerialization.jsonObject(with: body) as? [String: Any]) ?? [:]
                let parseNonBoolInt: (Any?) -> Int? = { raw in
                    guard let raw else { return nil }
                    if let n = raw as? NSNumber {
                        if CFGetTypeID(n) == CFBooleanGetTypeID() { return nil }
                        let d = n.doubleValue
                        return d.isFinite ? Int(d.rounded()) : nil
                    }
                    return raw as? Int
                }
                let rawConfirm = parseNonBoolInt(json["staticConfirmFrames"])
                let rawCluster = parseNonBoolInt(json["minStaticClusterCells"])
                cfg = wm.updateBEVConfig(staticConfirmFrames: rawConfirm, minStaticClusterCells: rawCluster)
            } else {
                cfg = wm.bevConfigDictionary()
            }
            cfg["ok"] = true
            let data = (try? JSONSerialization.data(withJSONObject: cfg, options: [.sortedKeys])) ?? Data("{\"ok\":false}".utf8)
            self.sendResponse(connection, status: "200 OK", contentType: "application/json; charset=utf-8", body: data)
            return
        }

        if method == "GET" && (path == "/api/v3/bev25cm" || path == "/api/v3/bev25cm.png") {
            self.model?.touchWebV3PreviewLease()
            let lowerRaw = rawPath.lowercased()
            let wantPNG = (path == "/api/v3/bev25cm.png") || lowerRaw.contains("format=png")
            let wantSlim = lowerRaw.contains("slim=1")
            if wantSlim && !wantPNG, let wm = self.model?.worldModelV3 {
                // BEV V3.7 Fast-Path (>= 25-30 Hz live sync capture): zero @MainActor hop, single-shot slim payload + status fields!
                let frame = wm.latestBEVGridFrame
                let out = wm.latestOutput
                var obj = frame.toEndpointDictionary(slim: true)
                obj["s1State"] = out.s1.state.rawValue
                obj["egoSpeed"] = out.egoSpeed.isFinite ? out.egoSpeed : 0.0
                obj["flowYawRate"] = out.flowYawRate.isFinite ? max(-1.0, min(1.0, out.flowYawRate)) : 0.0
                let data = (try? JSONSerialization.data(withJSONObject: obj, options: [])) ?? Data("{\"ok\":false}".utf8)
                self.sendResponse(connection, status: "200 OK", contentType: "application/json; charset=utf-8", body: data)
                return
            }
            Task { @MainActor [weak self] in
                guard let self, let model = self.model else {
                    self?.sendResponse(connection, status: "503 Service Unavailable", contentType: "application/json", body: Data("{\"ok\":false}".utf8))
                    return
                }
                let frame = model.worldModelV3.latestBEVGridFrame
                if wantPNG {
                    if let png = V3MetalBEVOccupancySensor.renderRadarPNGData(frame: frame, pixelSize: 240) {
                        self.sendResponse(connection, status: "200 OK", contentType: "image/png", body: png)
                    } else {
                        self.sendResponse(connection, status: "500 Internal Server Error", contentType: "application/json", body: Data("{\"ok\":false}".utf8))
                    }
                } else {
                    let obj = frame.toEndpointDictionary(slim: false)
                    let data = (try? JSONSerialization.data(withJSONObject: obj, options: [.sortedKeys])) ?? Data("{\"ok\":false}".utf8)
                    self.sendResponse(connection, status: "200 OK", contentType: "application/json; charset=utf-8", body: data)
                }
            }
            return
        }

        if method == "GET" && (path == "/api/v3/status" || path == "/api/v22/status") {
            self.model?.touchWebV3PreviewLease()
            Task { @MainActor [weak self] in
                guard let self, let model = self.model else {
                    self?.sendResponse(connection, status: "503 Service Unavailable", contentType: "application/json", body: Data("{\"ok\":false}".utf8))
                    return
                }
                var payload = model.worldModelV3.statusDictionary()
                let out = model.worldModelV3.latestOutput
                let nowTs = Date().timeIntervalSinceReferenceDate
                let vlmTuningActive = model.mapSearchState.isRunning || model.v3VLMAssistInFlight
                let safeFinite: (Double) -> Double = { $0.isFinite ? $0 : 0.0 }
                let safeDepthCue6: [Double] = (out.depthCue6.count == 6 ? out.depthCue6 : [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]).map(safeFinite)
                let resolvedModelVersion = !out.modelVersion.isEmpty ? out.modelVersion : model.worldModelV3.modelVersionTag
                payload["ok"] = true
                payload["valid"] = out.valid
                payload["modelVersion"] = resolvedModelVersion
                payload["modelDepthVersion"] = model.worldModelV3.modelDepthVersionTag
                payload["sharpDepthV2Enabled"] = model.worldModelV3.sharpDepthV2Enabled
                payload["sharpDepthV2Loaded"] = model.worldModelV3.isSharpDepthV2Loaded
                payload["activeDepthEngine"] = model.worldModelV3.activeDepthEngineTag
                payload["sharpDepthV2Ms"] = safeFinite(out.sharpDepthV2Ms)
                payload["sharpDepthV2Hz"] = safeFinite(model.worldModelV3.sharpDepthV2LiveHz)
                payload["sharpDepthV2ValidRatio"] = safeFinite(out.sharpDepthV2ValidRatio)
                payload["sharpDepthV2ConfThresh"] = safeFinite(out.sharpDepthV2ConfThresh)
                payload["egoSpeed"] = safeFinite(out.egoSpeed)
                payload["closingRateC"] = safeFinite(out.closingRateC)
                payload["depthCue6"] = safeDepthCue6
                payload["flowMagMean"] = safeFinite(out.flowMagMean)
                payload["flowYawRate"] = max(-1.0, min(1.0, safeFinite(out.flowYawRate)))
                payload["flowFoeX"] = max(-1.0, min(1.0, safeFinite(out.flowFoeX)))
                payload["flowDiv"] = max(-1.0, min(1.0, safeFinite(out.flowDiv)))
                payload["neuralFlowYawRate"] = max(-2.0, min(2.0, safeFinite(out.neuralFlowYawRate)))
                payload["wmSurprise"] = max(0.0, safeFinite(out.wmSurprise))
                payload["zSurprise"] = max(0.0, safeFinite(Double(out.v3.zSurprise)))
                payload["highSurpriseOOD"] = out.v3.highSurpriseOOD
                payload["stageDoneProb"] = max(0.0, min(1.0, safeFinite(out.stageDoneProb)))
                payload["actChunk"] = out.actChunk
                payload["skillProbs"] = out.skillProbs
                payload["skillNames12"] = V3S0PolicyOutput.skillNames12
                payload["topSkillIdx"] = out.topSkillIdx
                payload["topSkillName"] = out.topSkillName
                payload["topSkillProb"] = max(0.0, min(1.0, safeFinite(out.topSkillProb)))
                payload["worldModelEngine"] = model.worldModelV3.requestedEnginePreference.rawValue
                payload["requestedEngine"] = model.worldModelV3.requestedEnginePreference.rawValue
                payload["activeEngine"] = model.worldModelV3.activeEngine
                payload["latentSpaceId"] = model.worldModelV3.latentSpaceId
                payload["v4Available"] = model.worldModelV3.isV4ModelAvailable
                payload["v4B3Available"] = model.worldModelV3.isV4B3ModelAvailable
                payload["v5Available"] = model.worldModelV3.isV5ModelAvailable
                payload["fallbackReason"] = model.worldModelV3.fallbackReason ?? NSNull()
                payload["audioInputEnabled"] = model.worldModelV3.wmExpectsAudioFeat8
                payload["hasV4Heads"] = model.worldModelV3.wmHasV4Heads
                payload["visExpectsPrevZJepa"] = model.worldModelV3.visExpectsPrevZJepa
                payload["caps"] = model.worldModelV3.capabilities.toDictionary()
                payload["bev25cm"] = out.bev25cm.toDictionary()
                payload["rawNeuralRiskProb"] = safeFinite(out.s0.rawNeuralRiskProb)
                payload["visionMs"] = safeFinite(out.s1.visionMs)
                payload["wmMs"] = safeFinite(out.s0.wmMs)
                payload["enginePreset"] = model.enginePreset.rawValue
                payload["isV3Mode"] = true
                payload["connected"] = model.isConnected
                payload["aiRunning"] = model.isAIRunning
                payload["perceptionRunning"] = model.isPerceptionRunning
                payload["vlmTuningActive"] = vlmTuningActive
                payload["mapSearchRunning"] = model.mapSearchState.isRunning
                payload["waypointConfirmed"] = model.mapSearchState.waypointConfirmed
                payload["gpsDetected"] = out.s1.hasGpsAux || out.s1.minimapGpsConf >= 0.35
                payload["gpsBehindVehicle"] = out.s1.minimapNav.gpsBehindVehicle
                payload["gpsUturnNeeded"] = out.s1.minimapNav.gpsUturnNeeded
                payload["minimapVisible"] = out.s1.hasGpsAux || out.s1.minimapGpsConf >= 0.35 || (out.s1.state != .menu && out.s1.state != .map)
                payload["hasMarkedSprayShop"] = model.worldModelV3.isSprayShopMarked(nowTs: nowTs)
                payload["liveControl"] = model.isLiveControl
                payload["streamFPS"] = model.streamFPS
                payload["s1StateProbs13"] = out.s1.stateProbs13
                payload["s1StateNames13"] = V3S1Perception.gameStateNames13
                payload["qteConfidence"] = out.s1.qteConfidence
                payload["hasRoad"] = out.s1.hasRoad
                payload["navSteerAux"] = out.s1.navSteerAux
                payload["hasGpsAux"] = out.s1.hasGpsAux
                payload["minimapNav"] = out.s1.minimapNav.toDictionary(depthClearanceLCR: [
                    out.s1.depthClearanceLeft, out.s1.depthClearanceCenter, out.s1.depthClearanceRight
                ])
                payload["visionStuckProb"] = out.s1.visionStuckProb
                payload["detections"] = out.s1.detections.prefix(8).map { d -> [String: Any] in
                    [
                        "label": d.label,
                        "classIndex": d.classIndex,
                        "isEgo": d.isEgo,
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
                payload["v3LiveOCRSample"] = Array(model.v3LiveOCRLines.prefix(20))
                payload["v3LiveOCRQTEType"] = model.v3LiveOCRQTEType
                payload["audio"] = model.audioEventAnalyzer.currentSnapshot().toDictionary()
                payload["minimalFSM"] = model.minimalFSMStatusWithRunnerDictionary()
                if let liveHFSM = model.minimalFSM.latestHFSM ?? model.v3Output.hfsm ?? out.hfsm {
                    var hDict = liveHFSM.toDictionary()
                    let comp = model.minimalFSM.hfsmCompletedCodes
                    let hist = model.minimalFSM.hfsmHistory.map { $0.toDictionary() }
                    let hs = model.minimalFSM.hfsmHotspots
                    hDict["completedCodes"] = comp
                    hDict["history"] = hist
                    if let hs { hDict["hotspots"] = hs.toDictionary() }
                    payload["hfsm"] = hDict
                    payload["hfsmPhase"] = liveHFSM.phase
                    payload["hfsmCode"] = liveHFSM.code
                    payload["hfsmLabel"] = liveHFSM.label
                    if !liveHFSM.callStack.isEmpty { payload["hfsmCallStack"] = liveHFSM.callStack }
                    if let rt = liveHFSM.returnTo { payload["hfsmReturnTo"] = rt }
                    if !liveHFSM.triedPlaybooks.isEmpty { payload["hfsmTriedPlaybooks"] = liveHFSM.triedPlaybooks }
                    if let la = liveHFSM.loopAlert { payload["hfsmLoopAlert"] = la.toDictionary() }
                    if !comp.isEmpty { payload["hfsmCompletedCodes"] = comp }
                    if !hist.isEmpty { payload["hfsmHistory"] = hist }
                    if let hs { payload["hfsmHotspots"] = hs.toDictionary() }
                }
                payload["autoStartMinimalFSM"] = model.autoStartMinimalFSM
                payload["defaultMinimalFSMEntrySkill"] = model.defaultMinimalFSMEntrySkill
                payload["legacyRuleBasedEnabled"] = model.legacyRuleBasedEnabled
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
                model.refreshWorldModelEngineAvailability()
                var payload = model.worldModelV3.configDictionary()
                payload["ok"] = true
                payload["modelVersion"] = model.worldModelV3.modelVersionTag
                payload["isV3"] = model.worldModelV3.isV3ModelLoaded
                payload["autoStartMinimalFSM"] = model.autoStartMinimalFSM
                payload["eventROIOcrEnabled"] = model.eventROIOcrEnabled
                payload["continuousEventROIEnabled"] = model.continuousEventROIEnabled
                payload["defaultMinimalFSMEntrySkill"] = model.defaultMinimalFSMEntrySkill
                payload["legacyRuleBasedEnabled"] = model.legacyRuleBasedEnabled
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
            let sharpDepthV2 = json["sharpDepthV2Enabled"] as? Bool
            let rawEngine = (json["worldModelEngine"] as? String) ?? (json["engine"] as? String)
            let parsedEngine = WorldModelEngineSelection.parse(rawEngine)
            if let rawEngine, !rawEngine.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty, parsedEngine == nil {
                let errData = (try? JSONSerialization.data(withJSONObject: [
                    "ok": false,
                    "error": "invalid worldModelEngine '\(rawEngine)'; allowed: auto, v3, v4, v5"
                ], options: [])) ?? Data("{\"ok\":false}".utf8)
                self.sendResponse(connection, status: "400 Bad Request", contentType: "application/json; charset=utf-8", body: errData)
                return
            }
            let autoStartMinimalFSM = json["autoStartMinimalFSM"] as? Bool
            let eventROIOcrEnabled = json["eventROIOcrEnabled"] as? Bool
            let continuousEventROIEnabled = json["continuousEventROIEnabled"] as? Bool
            let defaultMinimalFSMEntrySkill = (json["defaultMinimalFSMEntrySkill"] as? String)?
                .trimmingCharacters(in: .whitespacesAndNewlines)
            let legacyRuleBasedEnabled = json["legacyRuleBasedEnabled"] as? Bool
            Task { @MainActor [weak self] in
                guard let self, let model = self.model else {
                    self?.sendResponse(connection, status: "503 Service Unavailable", contentType: "application/json", body: Data("{\"ok\":false}".utf8))
                    return
                }
                model.setV3PipelineConfig(
                    vlmAssistEnabled: vlmAssist,
                    vlmMapAndSellOnly: vlmMapSellOnly,
                    intentStageLockEnabled: stageLock,
                    invertCameraPitchY: invertPitch,
                    worldModelEngine: parsedEngine,
                    sharpDepthV2Enabled: sharpDepthV2
                )
                if parsedEngine != nil {
                    // Wait briefly (up to 1.5s) for off-lock hot-swap so response reports resolved activeEngine & fallbackReason immediately.
                    for _ in 0..<30 {
                        if !model.isSwitchingWorldModelEngine { break }
                        try? await Task.sleep(nanoseconds: 50_000_000)
                    }
                }
                if let autoStartMinimalFSM {
                    model.autoStartMinimalFSM = autoStartMinimalFSM
                }
                if let eventROIOcrEnabled {
                    model.eventROIOcrEnabled = eventROIOcrEnabled
                }
                if let continuousEventROIEnabled {
                    model.continuousEventROIEnabled = continuousEventROIEnabled
                }
                if let defaultMinimalFSMEntrySkill, !defaultMinimalFSMEntrySkill.isEmpty {
                    model.defaultMinimalFSMEntrySkill = defaultMinimalFSMEntrySkill
                }
                if let legacyRuleBasedEnabled {
                    model.legacyRuleBasedEnabled = legacyRuleBasedEnabled
                }
                var payload = model.worldModelV3.configDictionary()
                payload["ok"] = true
                payload["modelVersion"] = model.worldModelV3.modelVersionTag
                payload["isV3"] = model.worldModelV3.isV3ModelLoaded
                payload["isSwitchingEngine"] = model.isSwitchingWorldModelEngine
                payload["autoStartMinimalFSM"] = model.autoStartMinimalFSM
                payload["eventROIOcrEnabled"] = model.eventROIOcrEnabled
                payload["continuousEventROIEnabled"] = model.continuousEventROIEnabled
                payload["defaultMinimalFSMEntrySkill"] = model.defaultMinimalFSMEntrySkill
                payload["legacyRuleBasedEnabled"] = model.legacyRuleBasedEnabled
                let data = (try? JSONSerialization.data(withJSONObject: payload, options: [])) ?? Data("{\"ok\":true}".utf8)
                self.sendResponse(connection, status: "200 OK", contentType: "application/json; charset=utf-8", body: data)
            }
            return
        }

        // MARK: - Metal GPU ROI Feature Registry (`/api/v3/gpu/features`, persisted to `config/fsm/gpu_roi_features.json`)

        if method == "GET" && path == "/api/v3/gpu/features" {
            Task { @MainActor [weak self] in
                guard let self, let model = self.model else {
                    self?.sendResponse(connection, status: "503 Service Unavailable", contentType: "application/json", body: Data("{\"ok\":false}".utf8))
                    return
                }
                let payload = model.gpuFeatureRegistry.statusDictionary(
                    matcher: model.minimalFSM.matcher,
                    liveFrame: model.decoder.latestPixelBuffer()
                )
                let data = (try? JSONSerialization.data(withJSONObject: payload, options: [.sortedKeys])) ?? Data("{\"ok\":false}".utf8)
                self.sendResponse(connection, status: "200 OK", contentType: "application/json; charset=utf-8", body: data)
            }
            return
        }

        if method == "POST" && path == "/api/v3/gpu/features" {
            let json = (try? JSONSerialization.jsonObject(with: body) as? [String: Any]) ?? [:]
            let rawId = (json["id"] as? String) ?? ""
            let label = (json["label"] as? String)
            let roiRaw = (json["roi"] as? [NSNumber])?.map { $0.doubleValue }
                ?? (json["roi"] as? [Double])
                ?? [0.35, 0.35, 0.65, 0.65]
            let threshold = (json["threshold"] as? Double)
                ?? (json["threshold"] as? NSNumber)?.doubleValue
                ?? 0.68
            let enabled = (json["enabled"] as? Bool) ?? true
            let explicitSig = json["signature"] as? [String: Any]
            Task { @MainActor [weak self] in
                guard let self, let model = self.model else {
                    self?.sendResponse(connection, status: "503 Service Unavailable", contentType: "application/json", body: Data("{\"ok\":false}".utf8))
                    return
                }
                let cleanId = V3GPUFeatureRegistry.sanitizeID(rawId)
                guard !cleanId.isEmpty else {
                    self.sendResponse(connection, status: "400 Bad Request", contentType: "application/json; charset=utf-8", body: Data("{\"ok\":false,\"error\":\"missing or invalid id\"}".utf8))
                    return
                }
                let pb = model.decoder.latestPixelBuffer()
                let resolvedSig: [String: Any]
                if let explicitSig, !explicitSig.isEmpty {
                    resolvedSig = explicitSig
                } else if let pb, let extracted = model.minimalFSM.matcher.extractSignature(frame: pb, roi: roiRaw, sigId: cleanId) {
                    resolvedSig = extracted
                } else {
                    self.sendResponse(connection, status: "409 Conflict", contentType: "application/json; charset=utf-8", body: Data("{\"ok\":false,\"error\":\"no live PS5 frame available to extract signature (or pass explicit signature)\"}".utf8))
                    return
                }
                guard let entry = model.gpuFeatureRegistry.upsertFeature(
                    id: cleanId,
                    label: label,
                    roi: roiRaw,
                    threshold: threshold,
                    enabled: enabled,
                    signature: resolvedSig
                ) else {
                    self.sendResponse(connection, status: "400 Bad Request", contentType: "application/json; charset=utf-8", body: Data("{\"ok\":false,\"error\":\"invalid ROI bounds\"}".utf8))
                    return
                }
                let liveDet = pb.map { model.minimalFSM.matcher.matchDetailed(frame: $0, roi: entry.roi, sig: entry.signature) }
                let resp: [String: Any] = [
                    "ok": true,
                    "isMetalActive": model.minimalFSM.matcher.isMetalGPUActive,
                    "feature": [
                        "id": entry.id,
                        "label": entry.label,
                        "roi": entry.roi,
                        "threshold": entry.threshold,
                        "enabled": entry.enabled,
                        "jsSnippet": entry.jsSnippet,
                        "createdAt": entry.createdAt
                    ],
                    "liveScore": liveDet.map { ($0.score * 10000.0).rounded() / 10000.0 } ?? 0.0,
                    "computeMs": liveDet.map { ($0.computeMs * 100.0).rounded() / 100.0 } ?? 0.0,
                    "jsSnippet": entry.jsSnippet
                ]
                let data = (try? JSONSerialization.data(withJSONObject: resp, options: [.sortedKeys])) ?? Data("{\"ok\":true}".utf8)
                self.sendResponse(connection, status: "200 OK", contentType: "application/json; charset=utf-8", body: data)
            }
            return
        }

        if method == "DELETE" && (path == "/api/v3/gpu/features" || path.hasPrefix("/api/v3/gpu/features/")) {
            let json = (try? JSONSerialization.jsonObject(with: body) as? [String: Any]) ?? [:]
            var targetId = (json["id"] as? String) ?? ""
            if targetId.isEmpty && path.hasPrefix("/api/v3/gpu/features/") {
                targetId = String(path.dropFirst("/api/v3/gpu/features/".count))
            }
            if targetId.isEmpty, let qIdx = rawPath.firstIndex(of: "?") {
                let qStr = String(rawPath[rawPath.index(after: qIdx)...])
                for pair in qStr.split(separator: "&") {
                    let kv = pair.split(separator: "=", maxSplits: 1)
                    if kv.count == 2 && kv[0] == "id" {
                        targetId = String(kv[1]).removingPercentEncoding ?? String(kv[1])
                    }
                }
            }
            let finalId = targetId
            Task { @MainActor [weak self] in
                guard let self, let model = self.model else {
                    self?.sendResponse(connection, status: "503 Service Unavailable", contentType: "application/json", body: Data("{\"ok\":false}".utf8))
                    return
                }
                let deleted = model.gpuFeatureRegistry.deleteFeature(id: finalId)
                let status = model.gpuFeatureRegistry.statusDictionary(matcher: model.minimalFSM.matcher)
                let resp: [String: Any] = [
                    "ok": true,
                    "deleted": deleted,
                    "deletedId": V3GPUFeatureRegistry.sanitizeID(finalId),
                    "remainingCount": status["count"] ?? 0
                ]
                let data = (try? JSONSerialization.data(withJSONObject: resp, options: [.sortedKeys])) ?? Data("{\"ok\":true}".utf8)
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
                var payload = model.minimalFSMStatusWithRunnerDictionary()
                payload["ok"] = true
                let data = (try? JSONSerialization.data(withJSONObject: payload, options: [])) ?? Data("{\"ok\":true}".utf8)
                self.sendResponse(connection, status: "200 OK", contentType: "application/json; charset=utf-8", body: data)
            }
            return
        }

        if method == "GET" && path == "/api/v3/fsm/graph" {
            Task { @MainActor [weak self] in
                guard let self, let model = self.model else {
                    self?.sendResponse(connection, status: "503 Service Unavailable", contentType: "application/json", body: Data("{\"ok\":false}".utf8))
                    return
                }
                let projDir = model.resolvedProjectDir()
                model.minimalFSM.ensureInitialized(projectDir: projDir)
                let fsmStatus = model.minimalFSM.statusDictionary()
                let graphURL = URL(fileURLWithPath: projDir)
                    .appendingPathComponent("config/fsm/fsm_call_graph.json")

                let active = (fsmStatus["active"] as? Bool) ?? false
                let dryRun = (fsmStatus["dryRun"] as? Bool) ?? false
                let entrySkill = (fsmStatus["entrySkill"] as? String) ?? ""
                let activeCallStack = (fsmStatus["activeCallStack"] as? [String]) ?? []
                let registeredSkills = (fsmStatus["registeredSkills"] as? [String]) ?? []
                let lastTag = (fsmStatus["lastTag"] as? String) ?? ""
                let guardFlags = (fsmStatus["guardFlags"] as? [String: Any]) ?? [:]
                let emergencyStop = (fsmStatus["emergencyStop"] as? Bool) ?? false
                let stopReason = (fsmStatus["stopReason"] as? String) ?? ""

                var payload: [String: Any]
                var graphSource = "live_fallback"
                if let fileData = try? Data(contentsOf: graphURL),
                   let parsed = (try? JSONSerialization.jsonObject(with: fileData)) as? [String: Any] {
                    payload = parsed
                    graphSource = "file"
                } else {
                    var fallbackNodes: [[String: Any]] = [
                        [
                            "id": "static_guards",
                            "name": "static_guards",
                            "kind": "gf",
                            "slot": 1,
                            "file": "config/fsm/static_guards.js"
                        ]
                    ]
                    var seen = Set<String>()
                    let skillNames = registeredSkills.isEmpty ? (entrySkill.isEmpty ? [] : [entrySkill]) : registeredSkills
                    for skill in skillNames {
                        guard seen.insert(skill).inserted else { continue }
                        fallbackNodes.append([
                            "id": skill,
                            "name": skill,
                            "kind": "sf",
                            "slot": 2,
                            "tier": skill == entrySkill ? "orchestrator" : "skill"
                        ])
                    }
                    payload = [
                        "generatedAt": Date().timeIntervalSince1970,
                        "nodes": fallbackNodes,
                        "edges": [] as [[String: Any]],
                        "toggles": [] as [[String: Any]]
                    ]
                }

                let activeSet = Set(activeCallStack)
                let triggeredGuardKeys = Set(guardFlags.compactMap { key, val -> String? in
                    if let b = val as? Bool, b { return key }
                    if let n = val as? NSNumber, CFGetTypeID(n) != CFBooleanGetTypeID(), n.doubleValue != 0 { return key }
                    return nil
                })

                if var nodes = payload["nodes"] as? [[String: Any]] {
                    for i in nodes.indices {
                        let nodeId = (nodes[i]["id"] as? String) ?? (nodes[i]["name"] as? String) ?? ""
                        let nodeName = (nodes[i]["name"] as? String) ?? nodeId
                        let inStack = active && (activeSet.contains(nodeId) || activeSet.contains(nodeName))
                        let isEntry = active && !entrySkill.isEmpty && (nodeId == entrySkill || nodeName == entrySkill)
                        let isGuardTriggered = emergencyStop
                            || (!stopReason.isEmpty && (stopReason.contains(nodeId) || stopReason.contains(nodeName)))
                            || triggeredGuardKeys.contains(where: { $0.localizedCaseInsensitiveContains(nodeId) || nodeId.localizedCaseInsensitiveContains($0) })
                        nodes[i]["isEntry"] = isEntry
                        nodes[i]["inCallStack"] = inStack
                        nodes[i]["isActive"] = inStack || isEntry
                        nodes[i]["isGuardTriggered"] = isGuardTriggered
                    }
                    payload["nodes"] = nodes
                }

                let liveOverlay: [String: Any] = [
                    "active": active,
                    "dryRun": dryRun,
                    "entrySkill": entrySkill,
                    "activeCallStack": activeCallStack,
                    "registeredSkills": registeredSkills,
                    "lastTag": lastTag,
                    "guardFlags": guardFlags,
                    "emergencyStop": emergencyStop,
                    "stopReason": stopReason,
                    "stepCount": (fsmStatus["stepCount"] as? Int) ?? 0,
                    "aiRunning": model.isAIRunning,
                    "perceptionRunning": model.isPerceptionRunning,
                    "autoStartMinimalFSM": model.autoStartMinimalFSM,
                    "defaultMinimalFSMEntrySkill": model.defaultMinimalFSMEntrySkill
                ]

                payload["ok"] = true
                payload["graphSource"] = graphSource
                payload["graphPath"] = graphURL.path
                payload["live"] = liveOverlay
                payload["active"] = active
                payload["dryRun"] = dryRun
                payload["entrySkill"] = entrySkill
                payload["activeCallStack"] = activeCallStack
                payload["registeredSkills"] = registeredSkills
                payload["lastTag"] = lastTag
                payload["guardFlags"] = guardFlags
                payload["emergencyStop"] = emergencyStop
                payload["stopReason"] = stopReason

                let data = (try? JSONSerialization.data(withJSONObject: payload, options: [])) ?? Data("{\"ok\":true}".utf8)
                self.sendResponse(connection, status: "200 OK", contentType: "application/json; charset=utf-8", body: data)
            }
            return
        }

        if method == "GET" && path == "/api/v3/fsm/graph.html" {
            Task { @MainActor [weak self] in
                guard let self, let model = self.model else {
                    self?.sendResponse(connection, status: "503 Service Unavailable", contentType: "text/plain; charset=utf-8", body: Data("Service Unavailable".utf8))
                    return
                }
                let htmlURL = URL(fileURLWithPath: model.resolvedProjectDir())
                    .appendingPathComponent("world_model/v3_live_audit/fsm_call_graph.html")
                DispatchQueue.global(qos: .userInitiated).async { [weak self] in
                    guard let self else { return }
                    if let htmlData = try? Data(contentsOf: htmlURL), !htmlData.isEmpty {
                        self.sendResponse(connection, status: "200 OK", contentType: "text/html; charset=utf-8", body: htmlData)
                    } else {
                        let msg = "fsm_call_graph.html not found at \(htmlURL.path). Run: python3 world_model/v3_live_audit/generate_fsm_call_graph.py"
                        self.sendResponse(connection, status: "404 Not Found", contentType: "text/plain; charset=utf-8", body: Data(msg.utf8))
                    }
                }
            }
            return
        }

        if method == "GET" && path == "/api/v3/fsm/overrides" {
            Task { @MainActor [weak self] in
                guard let self, let model = self.model else {
                    self?.sendResponse(connection, status: "503 Service Unavailable", contentType: "application/json; charset=utf-8", body: Data("{\"ok\":false}".utf8))
                    return
                }
                let projDir = model.resolvedProjectDir()
                let projURL = URL(fileURLWithPath: projDir)
                model.minimalFSM.ensureInitialized(projectDir: projDir)
                let overrides = model.minimalFSM.currentOverridesDictionary(projectDir: projURL)
                var payload = overrides
                payload["ok"] = true
                let data = (try? JSONSerialization.data(withJSONObject: payload, options: [])) ?? Data("{\"ok\":true}".utf8)
                self.sendResponse(connection, status: "200 OK", contentType: "application/json; charset=utf-8", body: data)
            }
            return
        }

        if method == "POST" && path == "/api/v3/fsm/overrides" {
            guard let rawObj = (try? JSONSerialization.jsonObject(with: body)) as? [String: Any] else {
                self.sendResponse(
                    connection,
                    status: "400 Bad Request",
                    contentType: "application/json; charset=utf-8",
                    body: Data("{\"ok\":false,\"error\":\"Request body must be a valid JSON object\"}".utf8)
                )
                return
            }
            let overridesInput: [String: Any] = {
                if let wrapped = rawObj["overrides"] as? [String: Any] {
                    return wrapped
                }
                var cleaned = rawObj
                cleaned.removeValue(forKey: "ok")
                cleaned.removeValue(forKey: "minimalFSM")
                return cleaned
            }()
            Task { @MainActor [weak self] in
                guard let self, let model = self.model else {
                    self?.sendResponse(connection, status: "503 Service Unavailable", contentType: "application/json; charset=utf-8", body: Data("{\"ok\":false}".utf8))
                    return
                }
                let projDir = model.resolvedProjectDir()
                let projURL = URL(fileURLWithPath: projDir)
                model.minimalFSM.ensureInitialized(projectDir: projDir)
                let res = model.minimalFSM.applyOverrides(overridesInput, projectDir: projURL)
                if res.ok {
                    model.appendTimeline(source: "🎛️ FSM Overrides", detail: "已即時熱更新節點門檻 / 動作遮罩 / 自訂條件")
                    let payload: [String: Any] = [
                        "ok": true,
                        "overrides": res.overrides,
                        "minimalFSM": model.minimalFSM.statusDictionary()
                    ]
                    let data = (try? JSONSerialization.data(withJSONObject: payload, options: [])) ?? Data("{\"ok\":true}".utf8)
                    self.sendResponse(connection, status: "200 OK", contentType: "application/json; charset=utf-8", body: data)
                } else {
                    let payload: [String: Any] = [
                        "ok": false,
                        "error": res.error ?? "Failed to apply FSM overrides",
                        "overrides": res.overrides,
                        "minimalFSM": model.minimalFSM.statusDictionary()
                    ]
                    let data = (try? JSONSerialization.data(withJSONObject: payload, options: [])) ?? Data("{\"ok\":false}".utf8)
                    self.sendResponse(connection, status: "400 Bad Request", contentType: "application/json; charset=utf-8", body: data)
                }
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
                model.stopAI()
                self.statusCacheLock.withLock { self.cachedStatusJSON = nil }
                var payload = model.minimalFSM.statusDictionary()
                payload["ok"] = true
                payload["aiRunning"] = model.isAIRunning
                payload["perceptionRunning"] = model.isPerceptionRunning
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
                model.decoder.touchWebFrameLease(seconds: 5.0)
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

        if method == "POST" && path == "/api/v3/fsm/extract" {
            let json = (try? JSONSerialization.jsonObject(with: body) as? [String: Any]) ?? [:]
            let sigId = ((json["id"] as? String) ?? "qte_feature_v1").trimmingCharacters(in: .whitespacesAndNewlines)
            let roi: [Double] = {
                if let arr = json["roi"] as? [NSNumber], arr.count >= 4 {
                    return arr.prefix(4).map { $0.doubleValue }
                }
                return [0.35, 0.35, 0.65, 0.65]
            }()
            Task { @MainActor [weak self] in
                guard let self, let model = self.model else {
                    self?.sendResponse(connection, status: "503 Service Unavailable", contentType: "application/json", body: Data("{\"ok\":false}".utf8))
                    return
                }
                model.decoder.touchWebFrameLease(seconds: 5.0)
                let decoder = model.decoder
                let matcher = model.minimalFSM.matcher
                DispatchQueue.global(qos: .userInitiated).async { [weak self] in
                    guard let self else { return }
                    let pb = decoder.latestPixelBuffer()
                    guard let sig = matcher.extractSignature(frame: pb, roi: roi, sigId: sigId) else {
                        let err: [String: Any] = ["ok": false, "hasFrame": (pb != nil), "error": "No live CVPixelBuffer available for signature extraction"]
                        let data = (try? JSONSerialization.data(withJSONObject: err)) ?? Data("{\"ok\":false}".utf8)
                        self.sendResponse(connection, status: "200 OK", contentType: "application/json; charset=utf-8", body: data)
                        return
                    }
                    let payload: [String: Any] = [
                        "ok": true,
                        "hasFrame": true,
                        "sig": sig
                    ]
                    let data = (try? JSONSerialization.data(withJSONObject: payload)) ?? Data("{\"ok\":false}".utf8)
                    self.sendResponse(connection, status: "200 OK", contentType: "application/json; charset=utf-8", body: data)
                }
            }
            return
        }

        if method == "POST" && path == "/api/v3/fsm/extract_image" {
            guard let json = (try? JSONSerialization.jsonObject(with: body)) as? [String: Any] else {
                self.sendResponse(
                    connection,
                    status: "400 Bad Request",
                    contentType: "application/json; charset=utf-8",
                    body: Data("{\"ok\":false,\"error\":\"Request body must be a valid JSON object\"}".utf8)
                )
                return
            }
            Task { @MainActor [weak self] in
                guard let self, let model = self.model else {
                    self?.sendResponse(connection, status: "503 Service Unavailable", contentType: "application/json; charset=utf-8", body: Data("{\"ok\":false}".utf8))
                    return
                }
                let matcher = model.minimalFSM.matcher
                let projDir = model.resolvedProjectDir()
                DispatchQueue.global(qos: .userInitiated).async { [weak self] in
                    guard let self else { return }
                    do {
                        let payload = try V3OfflineImageFeatureAPI.extractFromDisk(json: json, matcher: matcher, projectDir: projDir)
                        let data = (try? JSONSerialization.data(withJSONObject: payload)) ?? Data("{\"ok\":false}".utf8)
                        self.sendResponse(connection, status: "200 OK", contentType: "application/json; charset=utf-8", body: data)
                    } catch let err as V3OfflineImageFeatureError {
                        let errObj: [String: Any] = ["ok": false, "error": err.localizedDescription]
                        let data = (try? JSONSerialization.data(withJSONObject: errObj)) ?? Data("{\"ok\":false}".utf8)
                        self.sendResponse(connection, status: err.httpStatus, contentType: "application/json; charset=utf-8", body: data)
                    } catch {
                        let errObj: [String: Any] = ["ok": false, "error": error.localizedDescription]
                        let data = (try? JSONSerialization.data(withJSONObject: errObj)) ?? Data("{\"ok\":false}".utf8)
                        self.sendResponse(connection, status: "400 Bad Request", contentType: "application/json; charset=utf-8", body: data)
                    }
                }
            }
            return
        }

        if method == "POST" && path == "/api/v3/fsm/match_image" {
            guard let json = (try? JSONSerialization.jsonObject(with: body)) as? [String: Any] else {
                self.sendResponse(
                    connection,
                    status: "400 Bad Request",
                    contentType: "application/json; charset=utf-8",
                    body: Data("{\"ok\":false,\"error\":\"Request body must be a valid JSON object\"}".utf8)
                )
                return
            }
            Task { @MainActor [weak self] in
                guard let self, let model = self.model else {
                    self?.sendResponse(connection, status: "503 Service Unavailable", contentType: "application/json; charset=utf-8", body: Data("{\"ok\":false}".utf8))
                    return
                }
                let matcher = model.minimalFSM.matcher
                let projDir = model.resolvedProjectDir()
                DispatchQueue.global(qos: .userInitiated).async { [weak self] in
                    guard let self else { return }
                    do {
                        let payload = try V3OfflineImageFeatureAPI.matchOnDisk(json: json, matcher: matcher, projectDir: projDir)
                        let data = (try? JSONSerialization.data(withJSONObject: payload)) ?? Data("{\"ok\":false}".utf8)
                        self.sendResponse(connection, status: "200 OK", contentType: "application/json; charset=utf-8", body: data)
                    } catch let err as V3OfflineImageFeatureError {
                        let errObj: [String: Any] = ["ok": false, "error": err.localizedDescription]
                        let data = (try? JSONSerialization.data(withJSONObject: errObj)) ?? Data("{\"ok\":false}".utf8)
                        self.sendResponse(connection, status: err.httpStatus, contentType: "application/json; charset=utf-8", body: data)
                    } catch {
                        let errObj: [String: Any] = ["ok": false, "error": error.localizedDescription]
                        let data = (try? JSONSerialization.data(withJSONObject: errObj)) ?? Data("{\"ok\":false}".utf8)
                        self.sendResponse(connection, status: "400 Bad Request", contentType: "application/json; charset=utf-8", body: data)
                    }
                }
            }
            return
        }

        if method == "POST" && path == "/api/v3/fsm/run_skill" {
            guard let json = (try? JSONSerialization.jsonObject(with: body)) as? [String: Any] else {
                self.sendResponse(
                    connection,
                    status: "400 Bad Request",
                    contentType: "application/json; charset=utf-8",
                    body: Data("{\"ok\":false,\"error\":\"Request body must be a valid JSON object\"}".utf8)
                )
                return
            }
            let skill = ((json["skill"] as? String) ?? (json["entrySkill"] as? String) ?? "")
                .trimmingCharacters(in: .whitespacesAndNewlines)
            let cfg = (json["cfg"] as? [String: Any]) ?? (json["entryCfg"] as? [String: Any]) ?? [:]
            let timeoutSec = (json["timeoutSec"] as? NSNumber)?.doubleValue
                ?? (json["durationSec"] as? NSNumber)?.doubleValue
                ?? 20.0
            let clipLabel = (json["record60fpsLabel"] as? String) ?? (json["clipLabel"] as? String)
            let dryRun = (json["dryRun"] as? Bool) ?? false
            let waitUntilDone: Bool = {
                if let w = json["wait"] as? Bool { return w }
                if let asyncFlag = json["async"] as? Bool { return !asyncFlag }
                return true
            }()

            Task { @MainActor [weak self] in
                guard let self, let model = self.model else {
                    self?.sendResponse(connection, status: "503 Service Unavailable", contentType: "application/json; charset=utf-8", body: Data("{\"ok\":false}".utf8))
                    return
                }
                do {
                    let started = try await model.startSingleFSMSkillRun(
                        skill: skill,
                        cfg: cfg,
                        timeoutSec: timeoutSec,
                        record60fpsLabel: clipLabel,
                        dryRun: dryRun
                    )
                    let respPayload: [String: Any]
                    if waitUntilDone {
                        respPayload = await model.awaitSingleFSMSkillRun(runId: started.runId)
                    } else {
                        respPayload = started.initialPayload
                    }
                    let data = (try? JSONSerialization.data(withJSONObject: respPayload)) ?? Data("{\"ok\":true}".utf8)
                    self.sendResponse(connection, status: "200 OK", contentType: "application/json; charset=utf-8", body: data)
                } catch let err as NativePS5StudioModel.SingleSkillRunError {
                    let errObj: [String: Any] = [
                        "ok": false,
                        "error": err.localizedDescription,
                        "minimalFSM": model.minimalFSMStatusWithRunnerDictionary()
                    ]
                    let data = (try? JSONSerialization.data(withJSONObject: errObj)) ?? Data("{\"ok\":false}".utf8)
                    self.sendResponse(connection, status: err.httpStatus, contentType: "application/json; charset=utf-8", body: data)
                } catch {
                    let errObj: [String: Any] = [
                        "ok": false,
                        "error": error.localizedDescription,
                        "minimalFSM": model.minimalFSMStatusWithRunnerDictionary()
                    ]
                    let data = (try? JSONSerialization.data(withJSONObject: errObj)) ?? Data("{\"ok\":false}".utf8)
                    self.sendResponse(connection, status: "500 Internal Server Error", contentType: "application/json; charset=utf-8", body: data)
                }
            }
            return
        }

        if method == "POST" && path == "/api/v3/fixture/load_ai_slot" {
            guard let json = (try? JSONSerialization.jsonObject(with: body)) as? [String: Any] else {
                self.sendResponse(
                    connection,
                    status: "400 Bad Request",
                    contentType: "application/json; charset=utf-8",
                    body: Data("{\"ok\":false,\"error\":\"Request body must be a valid JSON object\"}".utf8)
                )
                return
            }
            let validatedSlot: Int
            do {
                validatedSlot = try AIFixtureSlotLoader.validateJSON(json)
            } catch let guardErr as AIFixtureSlotGuardError {
                let errObj: [String: Any] = [
                    "ok": false,
                    "error": guardErr.localizedDescription,
                    "allowedSlots": Array(AIFixtureSlotLoader.allowedSlots)
                ]
                let data = (try? JSONSerialization.data(withJSONObject: errObj)) ?? Data("{\"ok\":false}".utf8)
                self.sendResponse(connection, status: guardErr.httpStatus, contentType: "application/json; charset=utf-8", body: data)
                return
            } catch {
                let errObj: [String: Any] = ["ok": false, "error": error.localizedDescription]
                let data = (try? JSONSerialization.data(withJSONObject: errObj)) ?? Data("{\"ok\":false}".utf8)
                self.sendResponse(connection, status: "400 Bad Request", contentType: "application/json; charset=utf-8", body: data)
                return
            }

            Task { @MainActor [weak self] in
                guard let self, let model = self.model else {
                    self?.sendResponse(connection, status: "503 Service Unavailable", contentType: "application/json; charset=utf-8", body: Data("{\"ok\":false}".utf8))
                    return
                }
                do {
                    let payload = try model.loadAIFixtureSlot(validatedSlot)
                    let data = (try? JSONSerialization.data(withJSONObject: payload)) ?? Data("{\"ok\":true}".utf8)
                    self.sendResponse(connection, status: "200 OK", contentType: "application/json; charset=utf-8", body: data)
                } catch let guardErr as AIFixtureSlotGuardError {
                    let errObj: [String: Any] = [
                        "ok": false,
                        "error": guardErr.localizedDescription,
                        "allowedSlots": Array(AIFixtureSlotLoader.allowedSlots)
                    ]
                    let data = (try? JSONSerialization.data(withJSONObject: errObj)) ?? Data("{\"ok\":false}".utf8)
                    self.sendResponse(connection, status: guardErr.httpStatus, contentType: "application/json; charset=utf-8", body: data)
                } catch {
                    let errObj: [String: Any] = ["ok": false, "error": error.localizedDescription]
                    let data = (try? JSONSerialization.data(withJSONObject: errObj)) ?? Data("{\"ok\":false}".utf8)
                    self.sendResponse(connection, status: "500 Internal Server Error", contentType: "application/json; charset=utf-8", body: data)
                }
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

        // MARK: - Native 0%-HUD Live Clip Recorder (`/api/v3/clip/*`, 0% Metal GPU)

        if method == "GET" && path == "/api/v3/clip/status" {
            Task { @MainActor [weak self] in
                guard let self, let model = self.model else {
                    self?.sendResponse(connection, status: "503 Service Unavailable", contentType: "application/json", body: Data("{\"ok\":false}".utf8))
                    return
                }
                let payload = model.liveClipRecorder.statusDictionary()
                let data = (try? JSONSerialization.data(withJSONObject: payload, options: [])) ?? Data("{\"ok\":true}".utf8)
                self.sendResponse(connection, status: "200 OK", contentType: "application/json; charset=utf-8", body: data)
            }
            return
        }

        if method == "POST" && path == "/api/v3/clip/record" {
            let json = (try? JSONSerialization.jsonObject(with: body) as? [String: Any]) ?? [:]
            let durationSec = (json["durationSec"] as? NSNumber)?.doubleValue
                ?? (json["duration"] as? NSNumber)?.doubleValue
                ?? 10.0
            let fps = (json["fps"] as? NSNumber)?.intValue ?? 60
            let label = (json["label"] as? String) ?? "clip"
            let sampleMode = (json["sampleMode"] as? String) ?? "audit"
            let stepMode = (json["stepMode"] as? Bool) ?? false
            let config = V3LiveClipConfig(
                durationSec: durationSec,
                fps: fps,
                label: label,
                sampleMode: sampleMode,
                stepMode: stepMode
            )

            Task { @MainActor [weak self] in
                guard let self, let model = self.model else {
                    self?.sendResponse(connection, status: "503 Service Unavailable", contentType: "application/json", body: Data("{\"ok\":false}".utf8))
                    return
                }
                do {
                    let started = try model.startLiveClipRecording(config: config)
                    let resp: [String: Any] = [
                        "ok": true,
                        "recording": true,
                        "clipDir": started.clipDir,
                        "clipPath": started.clipPath,
                        "telemetryPath": started.telemetryPath,
                        "metaPath": started.metaPath,
                        "targetDurationSec": V3LiveClipRecorder.safeRound(started.config.durationSec, decimals: 3),
                        "fps": started.config.fps,
                        "label": started.config.label,
                        "sampleMode": started.config.sampleMode,
                        "stepMode": started.config.stepMode,
                        "aiRunning": model.isAIRunning,
                        "fsmActive": model.minimalFSM.isActive
                    ]
                    let data = (try? JSONSerialization.data(withJSONObject: resp, options: [])) ?? Data("{\"ok\":true}".utf8)
                    self.sendResponse(connection, status: "200 OK", contentType: "application/json; charset=utf-8", body: data)
                } catch let err as V3LiveClipRecorderError {
                    var resp = model.liveClipRecorder.statusDictionary()
                    resp["ok"] = false
                    resp["error"] = err.localizedDescription
                    let status = {
                        switch err {
                        case .alreadyRecording: return "409 Conflict"
                        case .directoryCreationFailed: return "500 Internal Server Error"
                        }
                    }()
                    let data = (try? JSONSerialization.data(withJSONObject: resp, options: [])) ?? Data("{\"ok\":false}".utf8)
                    self.sendResponse(connection, status: status, contentType: "application/json; charset=utf-8", body: data)
                } catch {
                    let resp: [String: Any] = [
                        "ok": false,
                        "recording": model.liveClipRecorder.isRecording,
                        "error": error.localizedDescription
                    ]
                    let data = (try? JSONSerialization.data(withJSONObject: resp, options: [])) ?? Data("{\"ok\":false}".utf8)
                    self.sendResponse(connection, status: "500 Internal Server Error", contentType: "application/json; charset=utf-8", body: data)
                }
            }
            return
        }

        if method == "POST" && path == "/api/v3/clip/stop" {
            Task { @MainActor [weak self] in
                guard let self, let model = self.model else {
                    self?.sendResponse(connection, status: "503 Service Unavailable", contentType: "application/json", body: Data("{\"ok\":false}".utf8))
                    return
                }
                let result = await model.stopLiveClipRecording(stopReason: "manual_stop")
                var resp: [String: Any] = [
                    "ok": result.wasRecording ? (result.meta?.ok ?? false) : true,
                    "recording": false,
                    "wasRecording": result.wasRecording,
                    "stepModeStoppedAI": result.wasStepMode,
                    "clipPath": result.meta?.clipPath ?? "",
                    "telemetryPath": result.meta?.telemetryPath ?? "",
                    "metaPath": result.meta?.metaPath ?? "",
                    "frameCount": result.meta?.frameCount ?? 0,
                    "durationSec": V3LiveClipRecorder.safeRound(result.meta?.durationSec ?? 0.0, decimals: 3),
                    "label": result.meta?.label ?? "",
                    "sampleMode": result.meta?.sampleMode ?? "audit",
                    "divergenceFrames": result.meta?.divergenceFrames ?? 0,
                    "stateCounts": result.meta?.stateCounts ?? [:],
                    "meta": result.meta?.toDictionary() ?? NSNull(),
                    "lastMeta": result.meta?.toDictionary() ?? NSNull()
                ]
                if let err = result.meta?.error, !err.isEmpty {
                    resp["error"] = err
                }
                let data = (try? JSONSerialization.data(withJSONObject: resp, options: [])) ?? Data("{\"ok\":true}".utf8)
                self.sendResponse(connection, status: "200 OK", contentType: "application/json; charset=utf-8", body: data)
            }
            return
        }

        // MARK: - 30s Sliding-Window Debug Ring Buffer (`/api/v3/debug/window*`, 0% Metal GPU)

        if method == "GET" && path == "/api/v3/debug/window" {
            var lastSec: Double = 30.0
            if let qIdx = rawPath.firstIndex(of: "?") {
                let qStr = String(rawPath[rawPath.index(after: qIdx)...])
                for pair in qStr.split(separator: "&") {
                    let kv = pair.split(separator: "=", maxSplits: 1)
                    if kv.count == 2 && (kv[0] == "sec" || kv[0] == "window" || kv[0] == "lastSeconds"),
                       let v = Double(kv[1]), v.isFinite {
                        lastSec = max(0.5, min(300.0, v))
                    }
                }
            }
            Task { @MainActor [weak self] in
                guard let self, let model = self.model else {
                    self?.sendResponse(connection, status: "503 Service Unavailable", contentType: "application/json", body: Data("{\"ok\":false}".utf8))
                    return
                }
                let buffer = model.slidingWindowBuffer
                DispatchQueue.global(qos: .userInitiated).async { [weak self] in
                    guard let self else { return }
                    let payload = buffer.snapshotDictionary(lastSeconds: lastSec)
                    let data = (try? JSONSerialization.data(withJSONObject: payload, options: [])) ?? Data("{\"ok\":true}".utf8)
                    self.sendResponse(connection, status: "200 OK", contentType: "application/json; charset=utf-8", body: data)
                }
            }
            return
        }

        if method == "POST" && path == "/api/v3/debug/window/dump" {
            let json = (try? JSONSerialization.jsonObject(with: body) as? [String: Any]) ?? [:]
            let rawSec = (json["sec"] as? NSNumber)?.doubleValue
                ?? (json["window"] as? NSNumber)?.doubleValue
                ?? (json["lastSeconds"] as? NSNumber)?.doubleValue
                ?? 30.0
            let lastSec = max(0.5, min(300.0, rawSec.isFinite ? rawSec : 30.0))
            let reason = ((json["reason"] as? String) ?? "").trimmingCharacters(in: .whitespacesAndNewlines)

            Task { @MainActor [weak self] in
                guard let self, let model = self.model else {
                    self?.sendResponse(connection, status: "503 Service Unavailable", contentType: "application/json", body: Data("{\"ok\":false}".utf8))
                    return
                }
                let buffer = model.slidingWindowBuffer
                let outputRoot = URL(fileURLWithPath: model.resolvedProjectDir())
                    .appendingPathComponent("world_model/v3_live_audit/debug_windows", isDirectory: true)
                DispatchQueue.global(qos: .utility).async { [weak self] in
                    guard let self else { return }
                    let result = buffer.dumpToDisk(lastSeconds: lastSec, outputRoot: outputRoot, reason: reason)
                    let ok = (result["ok"] as? Bool) ?? false
                    let status = ok ? "200 OK" : "500 Internal Server Error"
                    let data = (try? JSONSerialization.data(withJSONObject: result, options: [])) ?? Data("{\"ok\":false}".utf8)
                    self.sendResponse(connection, status: status, contentType: "application/json; charset=utf-8", body: data)
                }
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
            var waitingForKey = true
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
            let (shouldDrain, shouldRequestIDR): (Bool, Bool) = gate.lock.withLock {
                if gate.closed { return (false, false) }
                if gate.waitingForKey {
                    if !isKey { return (false, false) }
                    gate.waitingForKey = false
                }
                if gate.queue.count >= 60 {
                    if isKey {
                        gate.queue.removeAll()
                    } else {
                        gate.queue.removeAll()
                        gate.waitingForKey = true
                        return (false, true)
                    }
                }
                gate.queue.append((au, isKey))
                return (!gate.sending, false)
            }
            if shouldRequestIDR { decoder.requestIDRNow() }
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
            if !sub.gop.isEmpty && gate.waitingForKey {
                gate.waitingForKey = false
                gate.queue = sub.gop + gate.queue
            }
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

    /// Zero-MainActor ~30–35 FPS 720p MJPEG stream (Metal GPU direct `CVPixelBuffer` -> JPEG!).
    private func pumpMJPEGFrame(connection: NWConnection, decoder: H264HardwareDecoder, lastImageID: ObjectIdentifier?) {
        guard connection.state == .ready else {
            connection.cancel()
            return
        }
        decoder.touchWebFrameLease(seconds: 5.0)
        let pb = decoder.latestPixelBuffer()
        let fallbackCG = (pb == nil) ? decoder.latestCGImage() : nil
        guard pb != nil || fallbackCG != nil else {
            DispatchQueue.global(qos: .userInitiated).asyncAfter(deadline: .now() + 0.020) { [weak self] in
                self?.pumpMJPEGFrame(connection: connection, decoder: decoder, lastImageID: lastImageID)
            }
            return
        }
        let imgID: ObjectIdentifier = pb.map { ObjectIdentifier($0) } ?? ObjectIdentifier(fallbackCG!)
        if imgID == lastImageID {
            DispatchQueue.global(qos: .userInitiated).asyncAfter(deadline: .now() + 0.008) { [weak self] in
                self?.pumpMJPEGFrame(connection: connection, decoder: decoder, lastImageID: lastImageID)
            }
            return
        }
        let profiler = self.model?.computeProfiler
        DispatchQueue.global(qos: .userInitiated).async { [weak self] in
            guard let self else { return }
            let cachedData: Data? = self.cacheLock.withLock {
                (self.cachedFrameJPEG?.imageID == imgID) ? self.cachedFrameJPEG?.data : nil
            }
            let jpegData: Data?
            if let cachedData {
                jpegData = cachedData
            } else if let pb, let gpuRes = H264HardwareDecoder.encodeJPEG(pixelBuffer: pb, maxDimension: 720, quality: 0.56) {
                profiler?.record(lane: "GPU", task: "Web推流 (Metal)", durationMs: gpuRes.gpuMs)
                self.cacheLock.withLock {
                    self.cachedFrameJPEG = (gpuRes.data, Date().timeIntervalSinceReferenceDate, imgID)
                }
                jpegData = gpuRes.data
            } else if let cg = fallbackCG, let encoded = H264HardwareDecoder.encodeJPEG(image: cg, maxDimension: 720, quality: 0.56) {
                self.cacheLock.withLock {
                    self.cachedFrameJPEG = (encoded, Date().timeIntervalSinceReferenceDate, imgID)
                }
                jpegData = encoded
            } else {
                jpegData = nil
            }
            guard let jpeg = jpegData else {
                DispatchQueue.global(qos: .userInitiated).asyncAfter(deadline: .now() + 0.020) { [weak self] in
                    self?.pumpMJPEGFrame(connection: connection, decoder: decoder, lastImageID: lastImageID)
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
                DispatchQueue.global(qos: .userInitiated).asyncAfter(deadline: .now() + 0.016) { [weak self] in
                    self?.pumpMJPEGFrame(connection: connection, decoder: decoder, lastImageID: imgID)
                }
            })
        }
    }

    private func pumpV3DepthMJPEGFrame(
        connection: NWConnection,
        worldModel: WorldModelV3Pipeline,
        decoder: H264HardwareDecoder,
        lastImageID: ObjectIdentifier?
    ) {
        guard connection.state == .ready else {
            connection.cancel()
            return
        }
        decoder.touchWebFrameLease(seconds: 5.0)
        guard let hm = worldModel.latestDepthPreview else {
            DispatchQueue.global(qos: .userInteractive).asyncAfter(deadline: .now() + 0.025) { [weak self] in
                self?.pumpV3DepthMJPEGFrame(connection: connection, worldModel: worldModel, decoder: decoder, lastImageID: lastImageID)
            }
            return
        }
        let imgID = ObjectIdentifier(hm)
        if imgID == lastImageID {
            DispatchQueue.global(qos: .userInteractive).asyncAfter(deadline: .now() + 0.008) { [weak self] in
                self?.pumpV3DepthMJPEGFrame(connection: connection, worldModel: worldModel, decoder: decoder, lastImageID: lastImageID)
            }
            return
        }
        DispatchQueue.global(qos: .userInteractive).async { [weak self] in
            guard let self else { return }
            let cachedData: Data? = self.cacheLock.withLock {
                (self.cachedV3DepthJPEG?.imageID == imgID) ? self.cachedV3DepthJPEG?.data : nil
            }
            let jpegData: Data?
            if let cachedData {
                jpegData = cachedData
            } else if let encoded = H264HardwareDecoder.encodeJPEG(image: hm, maxDimension: 320, quality: 0.72) {
                self.cacheLock.withLock {
                    self.cachedV3DepthJPEG = (encoded, Date().timeIntervalSinceReferenceDate, imgID)
                }
                jpegData = encoded
            } else {
                jpegData = nil
            }
            guard let jpeg = jpegData else {
                DispatchQueue.global(qos: .userInteractive).asyncAfter(deadline: .now() + 0.020) { [weak self] in
                    self?.pumpV3DepthMJPEGFrame(connection: connection, worldModel: worldModel, decoder: decoder, lastImageID: lastImageID)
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
                DispatchQueue.global(qos: .userInitiated).asyncAfter(deadline: .now() + 0.030) { [weak self] in
                    self?.pumpV3DepthMJPEGFrame(connection: connection, worldModel: worldModel, decoder: decoder, lastImageID: imgID)
                }
            })
        }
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
        Access-Control-Allow-Methods: GET, POST, DELETE, OPTIONS\r
        Access-Control-Allow-Headers: Content-Type, Accept\r
        Connection: keep-alive\r
        Keep-Alive: timeout=15, max=200\r
        \r\n
        """
        var responseData = Data(header.utf8)
        responseData.append(body)
        connection.send(content: responseData, completion: .contentProcessed { [weak self] err in
            guard let self, err == nil, connection.state == .ready else {
                connection.cancel()
                return
            }
            self.receiveHTTPRequest(on: connection, accumulated: Data())
        })
    }
}
