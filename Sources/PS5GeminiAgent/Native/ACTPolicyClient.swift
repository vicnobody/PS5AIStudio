import CLibChiaki
import CoreGraphics
import Foundation
import ImageIO
import UniformTypeIdentifiers

/// Decoded 19-dim DualSense controller output returned by local LeRobot ACT (`http://127.0.0.1:8788/v1/act_step`).
public struct ACTActionOutput: Sendable {
    public let buttons: UInt32
    public let activeKeyNames: Set<String>
    public let l2State: UInt8
    public let r2State: UInt8
    public let leftX: Int16
    public let leftY: Int16
    public let rightX: Int16
    public let rightY: Int16
    public let serverLatencyMs: Double
    public let roundTripMs: Int
    public let effectiveBackend: String?
    public let usedFallback: Bool
    public let shadowSummary: String?
}

/// Ultra-fast HTTP client for the local Apple M4 MPS LeRobot ACT 30Hz policy server (`lerobot_ps5/act_server.py`).
public final class ACTPolicyClient: @unchecked Sendable {
    public let baseURL: URL
    private let session: URLSession

    public init(baseURLString: String = "http://127.0.0.1:8788") {
        self.baseURL = URL(string: baseURLString)!
        let cfg = URLSessionConfiguration.ephemeral
        cfg.timeoutIntervalForRequest = 0.8
        cfg.timeoutIntervalForResource = 1.5
        cfg.httpMaximumConnectionsPerHost = 2
        self.session = URLSession(configuration: cfg)
    }

    public func isReady() async -> Bool {
        let url = baseURL.appendingPathComponent("health")
        var req = URLRequest(url: url)
        req.timeoutInterval = 1.0
        do {
            let (data, resp) = try await session.data(for: req)
            guard let http = resp as? HTTPURLResponse, (200...299).contains(http.statusCode) else { return false }
            if let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
               let ready = obj["ready"] as? Bool {
                return ready
            }
            return true
        } catch {
            return false
        }
    }

    public func resetQueue() async {
        let url = baseURL.appendingPathComponent("v1/reset")
        var req = URLRequest(url: url)
        req.httpMethod = "POST"
        req.timeoutInterval = 1.0
        _ = try? await session.data(for: req)
    }

    public func switchBackend(active: String? = nil, shadow: String? = nil) async -> Bool {
        let url = baseURL.appendingPathComponent("v1/backend/switch")
        var req = URLRequest(url: url)
        req.httpMethod = "POST"
        req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        req.timeoutInterval = 1.5
        var body: [String: Any] = [:]
        if let active { body["active_backend"] = active }
        if let shadow { body["shadow_backend"] = shadow }
        req.httpBody = try? JSONSerialization.data(withJSONObject: body, options: [])
        do {
            let (_, resp) = try await session.data(for: req)
            return (resp as? HTTPURLResponse).map { (200...299).contains($0.statusCode) } ?? false
        } catch {
            return false
        }
    }

    public func reloadDistilled() async -> Bool {
        let url = baseURL.appendingPathComponent("v1/backend/reload_distilled")
        var req = URLRequest(url: url)
        req.httpMethod = "POST"
        req.timeoutInterval = 1.5
        do {
            let (_, resp) = try await session.data(for: req)
            return (resp as? HTTPURLResponse).map { (200...299).contains($0.statusCode) } ?? false
        } catch {
            return false
        }
    }

    public func predictStep(
        cgImage: CGImage,
        speedProxy: Double,
        scene: String
    ) async throws -> ACTActionOutput {
        let t0 = Date().timeIntervalSinceReferenceDate
        guard let jpegData = Self.encode256JPEG(from: cgImage, quality: 0.65) else {
            throw NSError(domain: "ACTPolicyClient", code: 1, userInfo: [NSLocalizedDescriptionKey: "無法編碼 256×256 影像"])
        }

        let url = baseURL.appendingPathComponent("v1/act_step")
        var req = URLRequest(url: url)
        req.httpMethod = "POST"
        req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        req.timeoutInterval = 0.6

        let body: [String: Any] = [
            "image_b64": jpegData.base64EncodedString(),
            "speed_proxy": speedProxy,
            "scene": scene
        ]
        req.httpBody = try JSONSerialization.data(withJSONObject: body, options: [])

        let (data, resp) = try await session.data(for: req)
        guard let http = resp as? HTTPURLResponse, (200...299).contains(http.statusCode) else {
            let msg = String(data: data, encoding: .utf8) ?? "HTTP error"
            throw NSError(domain: "ACTPolicyClient", code: 2, userInfo: [NSLocalizedDescriptionKey: msg])
        }

        struct ShadowPayload: Decodable {
            let shadow_backend: String?
            let samples: Int?
            let mae_steer: Double?
            let mae_throttle: Double?
            let shadow_jerk: Double?
            let shadow_p99_ms: Double?
        }
        struct RawResp: Decodable {
            let action: [Double]
            let latency_ms: Double
            let effective_backend: String?
            let used_fallback: Bool?
            let shadow: ShadowPayload?
        }
        let decoded = try JSONDecoder().decode(RawResp.self, from: data)
        let a = decoded.action
        func val(_ idx: Int) -> Double { idx < a.count ? a[idx] : 0.0 }
        func clamp(_ v: Double, _ lo: Double, _ hi: Double) -> Double { max(lo, min(hi, v)) }

        let lx = Int16((clamp(val(0), -1.0, 1.0) * 32767.0).rounded())
        let ly = Int16((clamp(val(1), -1.0, 1.0) * 32767.0).rounded())
        let rx = Int16((clamp(val(2), -1.0, 1.0) * 32767.0).rounded())
        let ry = Int16((clamp(val(3), -1.0, 1.0) * 32767.0).rounded())
        let r2 = UInt8(clamping: Int((clamp(val(4), 0.0, 1.0) * 255.0).rounded()))
        let l2 = UInt8(clamping: Int((clamp(val(5), 0.0, 1.0) * 255.0).rounded()))

        let buttonSpecs: [(Int, Int, String)] = [
            (6, CB_BTN_CROSS, "cross"),
            (7, CB_BTN_CIRCLE, "circle"),
            (8, CB_BTN_SQUARE, "square"),
            (9, CB_BTN_TRIANGLE, "triangle"),
            (10, CB_BTN_L1, "l1"),
            (11, CB_BTN_R1, "r1"),
            (12, CB_BTN_L3, "l3"),
            (13, CB_BTN_R3, "r3"),
            (14, CB_BTN_DPAD_UP, "dpad_up"),
            (15, CB_BTN_DPAD_DOWN, "dpad_down"),
            (16, CB_BTN_DPAD_LEFT, "dpad_left"),
            (17, CB_BTN_DPAD_RIGHT, "dpad_right"),
            (18, CB_BTN_OPTIONS, "options")
        ]

        var buttons: UInt32 = 0
        var keys = Set<String>()
        for (idx, mask, name) in buttonSpecs where val(idx) >= 0.50 {
            buttons |= UInt32(mask)
            keys.insert(name)
        }
        if r2 > 12 { keys.insert("r2") }
        if l2 > 12 { keys.insert("l2") }

        let rttMs = max(1, Int(((Date().timeIntervalSinceReferenceDate - t0) * 1000.0).rounded()))
        var shadowSummary: String? = nil
        if let sh = decoded.shadow, let name = sh.shadow_backend, name != "off" {
            let maeS = String(format: "%.3f", sh.mae_steer ?? 0.0)
            let maeT = String(format: "%.3f", sh.mae_throttle ?? 0.0)
            let jerk = String(format: "%.3f", sh.shadow_jerk ?? 0.0)
            let p99 = String(format: "%.2f", sh.shadow_p99_ms ?? 0.0)
            shadowSummary = "👻 Shadow[\(name)] n=\(sh.samples ?? 0) ΔSteer=\(maeS) ΔGas=\(maeT) Jerk=\(jerk) P99=\(p99)ms"
        }
        return ACTActionOutput(
            buttons: buttons,
            activeKeyNames: keys,
            l2State: l2,
            r2State: r2,
            leftX: lx,
            leftY: ly,
            rightX: rx,
            rightY: ry,
            serverLatencyMs: decoded.latency_ms,
            roundTripMs: rttMs,
            effectiveBackend: decoded.effective_backend,
            usedFallback: decoded.used_fallback ?? false,
            shadowSummary: shadowSummary
        )
    }

    private static func encode256JPEG(from cgImage: CGImage, quality: Double) -> Data? {
        let w = 256, h = 256
        guard let ctx = CGContext(
            data: nil,
            width: w,
            height: h,
            bitsPerComponent: 8,
            bytesPerRow: w * 4,
            space: CGColorSpaceCreateDeviceRGB(),
            bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue
        ) else { return nil }
        ctx.interpolationQuality = .low
        ctx.draw(cgImage, in: CGRect(x: 0, y: 0, width: w, height: h))
        guard let resized = ctx.makeImage() else { return nil }
        let out = NSMutableData()
        guard let dest = CGImageDestinationCreateWithData(out as CFMutableData, UTType.jpeg.identifier as CFString, 1, nil) else {
            return nil
        }
        let opts: [CFString: Any] = [kCGImageDestinationLossyCompressionQuality: quality]
        CGImageDestinationAddImage(dest, resized, opts as CFDictionary)
        guard CGImageDestinationFinalize(dest) else { return nil }
        return out as Data
    }
}
